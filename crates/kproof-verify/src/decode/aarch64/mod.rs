#![forbid(unsafe_code)]

//! Pure-Rust, fail-closed AArch64 (ARMv8-A / ARMv8.2+ NEON & FP16)
//! fixed-32-bit instruction decoder and static CFI verifier.
//!
//! Zero external decoder crate dependencies, `#![forbid(unsafe_code)]`.
//! Every unwhitelisted 32-bit word is rejected fail-closed with `DiagCode::ForbiddenInsn`.

use super::{AluOp, Cond, DecodedInsn, DecodedProgram, MemAddr, MemSize, RegWidth, SafeOp};
use kproof_spec::{
    Contract, CpuFeature, DiagCode, Diagnostic, Gpr, ProofMap, MAX_XMM_SAVES,
};
use std::collections::{BTreeMap, BTreeSet};

#[inline]
fn err_at(code: DiagCode, offset: usize, text: &str, msg: impl Into<String>) -> Diagnostic {
    Diagnostic::at_insn(code, offset, text, msg, None, Some(text.to_string()), None)
}

fn require_feature(
    contract: &Contract,
    feat: CpuFeature,
    offset: usize,
    text: &str,
) -> Result<(), Diagnostic> {
    if !contract.has_feature(feat) {
        return Err(Diagnostic::at_insn(
            DiagCode::MissingCpuFeature,
            offset,
            text,
            format!("instruction requires CpuFeature::{feat:?} which is not declared in contract"),
            Some(format!("CpuFeature::{feat:?}")),
            Some(format!("{:?}", contract.required_features)),
            Some("add the required ARM64 CPU feature to contract.required_features"),
        ));
    }
    Ok(())
}

#[inline]
fn decode_gpr_opt(idx: u8) -> Option<Gpr> {
    Gpr::from_aarch64_reg(idx, false)
}

#[inline]
fn check_writable_gpr(idx: u8, offset: usize, text: &str) -> Result<Gpr, Diagnostic> {
    if idx == 18 || idx == 30 {
        let role = if idx == 18 {
            "platform register x18"
        } else {
            "link register x30 (return address)"
        };
        return Err(Diagnostic::at_insn(
            DiagCode::CalleeSavedClobber,
            offset,
            text,
            format!("writing to {role} is strictly forbidden in verified leaf AArch64 kernels"),
            Some("volatile scratch GPR x0..=x17 or saved callee-saved x19..=x28".into()),
            Some(format!("x{idx}")),
            Some("use volatile scratch registers x0..=x17 or save/restore x19..=x28"),
        ));
    }
    Gpr::from_aarch64_reg(idx, false).ok_or_else(|| {
        err_at(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "destination register 31 (xzr/sp) is not allowed for this instruction",
        )
    })
}

#[inline]
fn reg_name(idx: u8, w: RegWidth) -> String {
    if idx == 31 {
        if w == RegWidth::W64 {
            "xzr".into()
        } else {
            "wzr".into()
        }
    } else if w == RegWidth::W64 {
        format!("x{idx}")
    } else {
        format!("w{idx}")
    }
}

#[inline]
fn map_aarch64_cond(code: u32) -> Option<(Cond, &'static str)> {
    match code & 0xF {
        0x0 => Some((Cond::E, "eq")),
        0x1 => Some((Cond::Ne, "ne")),
        0x2 => Some((Cond::Ae, "hs")),
        0x3 => Some((Cond::B, "lo")),
        0x4 => Some((Cond::S, "mi")),
        0x5 => Some((Cond::Ns, "pl")),
        0x6 => Some((Cond::O, "vs")),
        0x7 => Some((Cond::No, "vc")),
        0x8 => Some((Cond::A, "hi")),
        0x9 => Some((Cond::Be, "ls")),
        0xA => Some((Cond::Ge, "ge")),
        0xB => Some((Cond::L, "lt")),
        0xC => Some((Cond::G, "gt")),
        0xD => Some((Cond::Le, "le")),
        _ => None, // 0xE (al) and 0xF (nv) rejected
    }
}

/// Exact ARMv8 `DecodeBitMasks(N, imms, immr)` for 32/64-bit logical immediates.
fn decode_bitmask_imm(sf: u32, n: u32, immr: u32, imms: u32) -> Option<u64> {
    if sf == 0 && n != 0 {
        return None;
    }
    let len_input = (n << 6) | (!imms & 0x3F);
    if len_input == 0 {
        return None;
    }
    let len = 31 - len_input.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let welem = (1u64 << (s + 1)) - 1;
    let emask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let rot = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut res = rot;
    let mut step = esize;
    while step < 64 {
        res |= res << step;
        step <<= 1;
    }
    if sf == 0 {
        res &= u32::MAX as u64;
    }
    Some(res)
}

#[inline]
fn resolve_rel_target(
    offset: usize,
    rel_bytes: i64,
    code_end: usize,
    text: &str,
) -> Result<usize, Diagnostic> {
    let tgt_i = (offset as i128) + (rel_bytes as i128);
    if tgt_i < 0 || tgt_i >= (code_end as i128) {
        return Err(Diagnostic::at_insn(
            DiagCode::JumpOutOfBounds,
            offset,
            text,
            format!("branch target 0x{tgt_i:x} is outside executable code [0, 0x{code_end:x})"),
            Some(format!("target in [0x0, 0x{code_end:x})")),
            Some(format!("0x{tgt_i:x}")),
            None,
        ));
    }
    if (tgt_i % 4) != 0 {
        return Err(Diagnostic::at_insn(
            DiagCode::MidInsnJump,
            offset,
            text,
            format!("branch target 0x{tgt_i:x} is not 4-byte instruction aligned"),
            Some("4-byte aligned instruction offset".into()),
            Some(format!("0x{tgt_i:x}")),
            None,
        ));
    }
    Ok(tgt_i as usize)
}

fn classify_word(
    word: u32,
    offset: usize,
    contract: &Contract,
    code_end: usize,
    total_len: usize,
) -> Result<(SafeOp, String), Diagnostic> {
    let raw_text = format!(".word 0x{word:08x}");

    // 1. Canonical NOP, store-ordering shareable DMB/DSB, and leaf RET (x30 ONLY)
    if word == 0xD503_201F {
        return Ok((SafeOp::Nop, "nop".into()));
    }
    if (word & 0xFFFF_F0FF) == 0xD503_30BF || (word & 0xFFFF_F0FF) == 0xD503_309F {
        let crm = (word >> 8) & 0xF;
        let is_dmb = (word & 0x20) != 0;
        let mnem = if is_dmb { "dmb" } else { "dsb" };
        // Whitelist only shareable store-ordering barriers (`oshst`, `osh`, `ishst`, `ish`, `st`, `sy`).
        // Reject `ssbb`/`pssbb`, reserved CRm values (`(crm & 3) == 0`), load-only `*ld`, and non-shareable `nsh*`.
        let Some(opt_name) = (match crm {
            0x2 => Some("oshst"),
            0x3 => Some("osh"),
            0xA => Some("ishst"),
            0xB => Some("ish"),
            0xE => Some("st"),
            0xF => Some("sy"),
            _ => None,
        }) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                format!(
                    "unsupported {mnem} barrier option CRm=0x{crm:x}; only shareable store-ordering barriers (oshst/osh/ishst/ish/st/sy) are whitelisted"
                ),
            ));
        };
        return Ok((SafeOp::Sfence, format!("{mnem} {opt_name}")));
    }
    if word == 0xD65F_03C0 {
        return Ok((SafeOp::Ret, "ret".into()));
    }

    // 2. Unconditional PC-relative branch `B imm26` (BL has bit31=1 and is rejected)
    if (word & 0xFC00_0000) == 0x1400_0000 {
        let simm26 = (((word & 0x03FF_FFFF) as i32) << 6) >> 6;
        let rel = (simm26 as i64) * 4;
        let text = format!("b {:+#x}", rel);
        let target = resolve_rel_target(offset, rel, code_end, &text)?;
        return Ok((SafeOp::Jmp { target }, format!("b 0x{target:x}")));
    }

    // 3. Conditional branch `B.<cond> imm19`
    if (word & 0xFF00_0010) == 0x5400_0000 {
        let Some((cond, cname)) = map_aarch64_cond(word & 0xF) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "b.al / b.nv condition code is forbidden; use canonical `b`",
            ));
        };
        let simm19 = ((((word >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
        let rel = (simm19 as i64) * 4;
        let text = format!("b.{cname} {:+#x}", rel);
        let target = resolve_rel_target(offset, rel, code_end, &text)?;
        return Ok((
            SafeOp::Jcc { cond, target },
            format!("b.{cname} 0x{target:x}"),
        ));
    }

    // 4. Compare and Branch on Zero / Non-Zero (`CBZ` / `CBNZ`)
    if (word & 0x7E00_0000) == 0x3400_0000 {
        let sf = (word >> 31) & 1;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let is_nz = ((word >> 24) & 1) != 0;
        let rt = (word & 0x1F) as u8;
        let Some(reg) = decode_gpr_opt(rt) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "cbz/cbnz on zero register xzr/wzr is forbidden",
            ));
        };
        let simm19 = ((((word >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
        let rel = (simm19 as i64) * 4;
        let mnem = if is_nz { "cbnz" } else { "cbz" };
        let rname = reg_name(rt, width);
        let text = format!("{mnem} {rname}, {:+#x}", rel);
        let target = resolve_rel_target(offset, rel, code_end, &text)?;
        return Ok((
            SafeOp::Cbz {
                reg,
                is_nz,
                width,
                target,
            },
            format!("{mnem} {rname}, 0x{target:x}"),
        ));
    }

    // 5. Move wide immediate (`MOVZ` / `MOVN` / `MOVK`)
    if (word & 0x1F80_0000) == 0x1280_0000 {
        let sf = (word >> 31) & 1;
        let opc = (word >> 29) & 3;
        let hw = ((word >> 21) & 3) as u8;
        let imm16 = ((word >> 5) & 0xFFFF) as u16;
        let rd = (word & 0x1F) as u8;
        if (sf == 0 && hw >= 2) || opc == 1 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "unallocated move-wide encoding",
            ));
        }
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let shift = hw * 16;
        let mnem = match opc {
            0 => "movn",
            2 => "movz",
            3 => "movk",
            _ => unreachable!(),
        };
        let text = format!("{mnem} {}, #0x{imm16:x}, lsl #{shift}", reg_name(rd, width));
        let dst = check_writable_gpr(rd, offset, &text)?;
        let op = match opc {
            2 => SafeOp::MovImm {
                dst,
                imm: (imm16 as u64) << shift,
                width,
            },
            0 => {
                let raw = !((imm16 as u64) << shift);
                SafeOp::MovImm {
                    dst,
                    imm: if sf == 1 { raw } else { (raw as u32) as u64 },
                    width,
                }
            }
            3 => SafeOp::Movk {
                dst,
                imm16,
                shift,
                width,
            },
            _ => unreachable!(),
        };
        return Ok((op, text));
    }

    // 6. Add / Subtract immediate (`ADD`/`ADDS`/`SUB`/`SUBS`/`CMP`, plus fixed SP frame `sub/add sp, sp, #16*N`)
    if (word & 0x1F80_0000) == 0x1100_0000 {
        let sf = (word >> 31) & 1;
        let is_sub = ((word >> 30) & 1) != 0;
        let sets_flags = ((word >> 29) & 1) != 0;
        let sh = ((word >> 22) & 1) != 0;
        let imm = (((word >> 10) & 0xFFF) as u64) << (if sh { 12 } else { 0 });
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let mnem = match (is_sub, sets_flags) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        // Fixed callee-saved FP/SIMD stack frame: `sub sp, sp, #(16*N)` / `add sp, sp, #(16*N)`
        if sf == 1 && !sets_flags && rn == 31 && rd == 31 {
            let text = format!("{mnem} sp, sp, #{imm}");
            let max_slots = contract.abi.callee_saved_vec().len().min(MAX_XMM_SAVES) as u64;
            if imm == 0 || (imm % 16) != 0 || (imm / 16) > max_slots {
                return Err(err_at(
                    DiagCode::StackMutationForbidden,
                    offset,
                    &text,
                    format!(
                        "stack frame adjustment #{imm} must be a 16-byte multiple in 16..={}",
                        max_slots * 16
                    ),
                ));
            }
            let slots = (imm / 16) as u8;
            return Ok((
                if is_sub {
                    SafeOp::SubRspFrame { slots }
                } else {
                    SafeOp::AddRspFrame { slots }
                },
                text,
            ));
        }
        // `cmp xn/wn, #imm` (`subs xzr/wzr, xn/wn, #imm`)
        if is_sub && sets_flags && rd == 31 && rn != 31 {
            let text = format!("cmp {}, #{imm}", reg_name(rn, width));
            return Ok((
                SafeOp::CmpRI {
                    lhs: decode_gpr_opt(rn).unwrap(),
                    imm,
                    width,
                },
                text,
            ));
        }
        if rn == 31 || (!sets_flags && rd == 31) {
            let text = format!("{mnem} r{rd}, r{rn}, #{imm}");
            return Err(err_at(
                DiagCode::StackMutationForbidden,
                offset,
                &text,
                "arbitrary SP arithmetic is forbidden; only fixed 16-byte frame `sub/add sp, sp, #16*N` is allowed",
            ));
        }
        if sets_flags && rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "`cmn` (adds xzr, ...) is not in the verified AArch64 instruction subset",
            ));
        }
        let text = format!("{mnem} {}, {}, #{imm}", reg_name(rd, width), reg_name(rn, width));
        let dst = check_writable_gpr(rd, offset, &text)?;
        let src = decode_gpr_opt(rn).unwrap();
        return Ok((
            SafeOp::BinOp3RI {
                op: if is_sub { AluOp::Sub } else { AluOp::Add },
                dst,
                src,
                imm,
                width,
                sets_flags,
            },
            text,
        ));
    }

    // 7. Logical immediate (`AND`/`ORR`/`EOR`/`ANDS`, including `MOV xd, #bitmask`)
    if (word & 0x1F80_0000) == 0x1200_0000 {
        let sf = (word >> 31) & 1;
        let opc = (word >> 29) & 3;
        let n = (word >> 22) & 1;
        let immr = (word >> 16) & 0x3F;
        let imms = (word >> 10) & 0x3F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let Some(imm) = decode_bitmask_imm(sf, n, immr, imms) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "invalid/reserved AArch64 bitmask immediate encoding",
            ));
        };
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let (mnem, op, sets_flags) = match opc {
            0 => ("and", AluOp::And, false),
            1 => ("orr", AluOp::Or, false),
            2 => ("eor", AluOp::Xor, false),
            3 => ("ands", AluOp::And, true),
            _ => unreachable!(),
        };
        if rd == 31 {
            let code = if opc == 3 {
                DiagCode::ForbiddenInsn
            } else {
                DiagCode::StackMutationForbidden
            };
            return Err(err_at(
                code,
                offset,
                &raw_text,
                "logical immediate writing to SP/XZR is not in the verified subset",
            ));
        }
        let text = format!("{mnem} {}, {}, #0x{imm:x}", reg_name(rd, width), reg_name(rn, width));
        let dst = check_writable_gpr(rd, offset, &text)?;
        if rn == 31 {
            if sets_flags {
                return Err(err_at(
                    DiagCode::ForbiddenInsn,
                    offset,
                    &text,
                    "ands with xzr source is not in the verified subset",
                ));
            }
            let cval = if op == AluOp::And { 0 } else { imm };
            return Ok((
                SafeOp::MovImm {
                    dst,
                    imm: cval,
                    width,
                },
                text,
            ));
        }
        return Ok((
            SafeOp::BinOp3RI {
                op,
                dst,
                src: decode_gpr_opt(rn).unwrap(),
                imm,
                width,
                sets_flags,
            },
            text,
        ));
    }

    // 8. Bitfield (`UBFM` / `SBFM`: immediate `LSL`/`LSR`/`ASR`, `UXTB`/`UXTH`, `SXTB`/`SXTH`/`SXTW`)
    if (word & 0x1F80_0000) == 0x1300_0000 {
        let sf = (word >> 31) & 1;
        let opc = (word >> 29) & 3;
        let n = (word >> 22) & 1;
        let immr = ((word >> 16) & 0x3F) as u8;
        let imms = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let max_bit = if sf == 1 { 63u8 } else { 31u8 };
        if n != sf || (sf == 0 && (immr >= 32 || imms >= 32)) || rn == 31 || rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "unallocated or unsupported bitfield instruction",
            ));
        }
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let src = decode_gpr_opt(rn).unwrap();
        if opc == 2 {
            // UBFM
            if imms == max_bit {
                let text = format!("lsr {}, {}, #{immr}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((
                    SafeOp::BinOp3RI {
                        op: AluOp::Shr,
                        dst,
                        src,
                        imm: immr as u64,
                        width,
                        sets_flags: false,
                    },
                    text,
                ));
            }
            if imms.wrapping_add(1) == immr {
                let shift = (max_bit + 1 - immr) as u64;
                let text = format!("lsl {}, {}, #{shift}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((
                    SafeOp::BinOp3RI {
                        op: AluOp::Shl,
                        dst,
                        src,
                        imm: shift,
                        width,
                        sets_flags: false,
                    },
                    text,
                ));
            }
            if immr == 0 && imms < max_bit {
                let mask = (1u64 << (imms + 1)) - 1;
                let text = format!(
                    "ubfx {}, {}, #0, #{}",
                    reg_name(rd, width),
                    reg_name(rn, width),
                    imms + 1
                );
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((
                    SafeOp::BinOp3RI {
                        op: AluOp::And,
                        dst,
                        src,
                        imm: mask,
                        width,
                        sets_flags: false,
                    },
                    text,
                ));
            }
        } else if opc == 0 {
            // SBFM
            if imms == max_bit {
                let text = format!("asr {}, {}, #{immr}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((
                    SafeOp::BinOp3RI {
                        op: AluOp::Sar,
                        dst,
                        src,
                        imm: immr as u64,
                        width,
                        sets_flags: false,
                    },
                    text,
                ));
            }
            if immr == 0 && matches!(imms, 7 | 15 | 31) {
                let mnem = match imms {
                    7 => "sxtb",
                    15 => "sxth",
                    _ => "sxtw",
                };
                let text = format!("{mnem} {}, {}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((SafeOp::SignExtReg { dst, src, width }, text));
            }
        }
        return Err(err_at(
            DiagCode::ForbiddenInsn,
            offset,
            &raw_text,
            "unsupported bitfield form; use canonical lsl/lsr/asr/uxtb/uxth/sxtb/sxth/sxtw",
        ));
    }

    // 9. Add / Subtract shifted register (`ADD`/`ADDS`/`SUB`/`SUBS`/`CMP` + `add dst, rn, rm, lsl #1..3`)
    if (word & 0x1F20_0000) == 0x0B00_0000 {
        let sf = (word >> 31) & 1;
        let is_sub = ((word >> 30) & 1) != 0;
        let sets_flags = ((word >> 29) & 1) != 0;
        let shift = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let imm6 = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        if shift == 3 || (sf == 0 && imm6 >= 32) {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "reserved shifted-register encoding",
            ));
        }
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let mnem = match (is_sub, sets_flags) {
            (false, false) => "add",
            (false, true) => "adds",
            (true, false) => "sub",
            (true, true) => "subs",
        };
        if !is_sub && !sets_flags && shift == 0 && matches!(imm6, 1 | 2 | 3) && rn != 31 && rm != 31 && rd != 31 {
            let text = format!(
                "add {}, {}, {}, lsl #{imm6}",
                reg_name(rd, width),
                reg_name(rn, width),
                reg_name(rm, width)
            );
            let dst = check_writable_gpr(rd, offset, &text)?;
            return Ok((
                SafeOp::Lea {
                    dst,
                    mem: MemAddr {
                        base: decode_gpr_opt(rn).unwrap(),
                        index: Some((decode_gpr_opt(rm).unwrap(), 1u64 << imm6)),
                        disp: 0,
                    },
                    width,
                },
                text,
            ));
        }
        if shift != 0 || imm6 != 0 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "non-canonical or non-zero shift on add/sub register only supported for `add rd, rn, rm, lsl #1..3`",
            ));
        }
        if is_sub && sets_flags && rd == 31 && rn != 31 {
            if rm != 31 {
                let text = format!("cmp {}, {}", reg_name(rn, width), reg_name(rm, width));
                return Ok((
                    SafeOp::CmpRR {
                        lhs: decode_gpr_opt(rn).unwrap(),
                        rhs: decode_gpr_opt(rm).unwrap(),
                        width,
                    },
                    text,
                ));
            } else {
                let text = format!("cmp {}, {}", reg_name(rn, width), reg_name(31, width));
                return Ok((
                    SafeOp::CmpRI {
                        lhs: decode_gpr_opt(rn).unwrap(),
                        imm: 0,
                        width,
                    },
                    text,
                ));
            }
        }
        if rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "add/sub writing to xzr is only supported as `cmp` (`subs xzr, rn, rm`)",
            ));
        }
        let text = format!(
            "{mnem} {}, {}, {}",
            reg_name(rd, width),
            reg_name(rn, width),
            reg_name(rm, width)
        );
        let dst = check_writable_gpr(rd, offset, &text)?;
        if rn == 31 && rm == 31 && !sets_flags {
            return Ok((SafeOp::MovImm { dst, imm: 0, width }, text));
        }
        if !is_sub && !sets_flags && rn == 31 {
            return Ok((
                SafeOp::MovRR {
                    dst,
                    src: decode_gpr_opt(rm).unwrap(),
                    width,
                },
                text,
            ));
        }
        if !sets_flags && rm == 31 {
            return Ok((
                SafeOp::MovRR {
                    dst,
                    src: decode_gpr_opt(rn).unwrap(),
                    width,
                },
                text,
            ));
        }
        if is_sub && !sets_flags && rn == 31 && rd == rm {
            return Ok((
                SafeOp::Neg { dst, width },
                format!("neg {}, {}", reg_name(rd, width), reg_name(rm, width)),
            ));
        }
        if rn == 31 || rm == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "unsupported xzr operand in add/sub register",
            ));
        }
        return Ok((
            SafeOp::BinOp3RR {
                op: if is_sub { AluOp::Sub } else { AluOp::Add },
                dst,
                src1: decode_gpr_opt(rn).unwrap(),
                src2: decode_gpr_opt(rm).unwrap(),
                width,
                sets_flags,
            },
            text,
        ));
    }

    // 10. Logical shifted register (`AND`/`ORR`/`EOR`/`ANDS`/`MOV`/`TST`/`MVN`)
    if (word & 0x1F00_0000) == 0x0A00_0000 {
        let sf = (word >> 31) & 1;
        let opc = (word >> 29) & 3;
        let shift = (word >> 22) & 3;
        let invert = ((word >> 21) & 1) != 0;
        let rm = ((word >> 16) & 0x1F) as u8;
        let imm6 = ((word >> 10) & 0x3F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        if shift != 0 || imm6 != 0 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "shifted logical register instructions are not in the verified subset",
            ));
        }
        if invert && opc == 1 && rn == 31 && rd == rm && rd != 31 {
            let text = format!("mvn {}, {}", reg_name(rd, width), reg_name(rm, width));
            let dst = check_writable_gpr(rd, offset, &text)?;
            return Ok((SafeOp::Not { dst, width }, text));
        }
        if invert {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "inverted logical register ops (bic/orn/eon) are not in the verified subset",
            ));
        }
        if opc == 3 && rd == 31 && rn != 31 && rm != 31 {
            let text = format!("tst {}, {}", reg_name(rn, width), reg_name(rm, width));
            return Ok((
                SafeOp::TestRR {
                    lhs: decode_gpr_opt(rn).unwrap(),
                    rhs: decode_gpr_opt(rm).unwrap(),
                    width,
                },
                text,
            ));
        }
        if rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "logical register op writing to xzr is only supported as `tst`",
            ));
        }
        let (mnem, op, sets_flags) = match opc {
            0 => ("and", AluOp::And, false),
            1 => ("orr", AluOp::Or, false),
            2 => ("eor", AluOp::Xor, false),
            3 => ("ands", AluOp::And, true),
            _ => unreachable!(),
        };
        let text = if opc == 1 && rn == 31 && rm != 31 {
            format!("mov {}, {}", reg_name(rd, width), reg_name(rm, width))
        } else {
            format!(
                "{mnem} {}, {}, {}",
                reg_name(rd, width),
                reg_name(rn, width),
                reg_name(rm, width)
            )
        };
        let dst = check_writable_gpr(rd, offset, &text)?;
        if rn == 31 && rm == 31 && !sets_flags {
            return Ok((SafeOp::MovImm { dst, imm: 0, width }, text));
        }
        if opc == 1 && rn == 31 && rm != 31 {
            return Ok((
                SafeOp::MovRR {
                    dst,
                    src: decode_gpr_opt(rm).unwrap(),
                    width,
                },
                text,
            ));
        }
        if (opc == 1 || opc == 2) && rm == 31 && rn != 31 {
            return Ok((
                SafeOp::MovRR {
                    dst,
                    src: decode_gpr_opt(rn).unwrap(),
                    width,
                },
                text,
            ));
        }
        if opc == 0 && (rn == 31 || rm == 31) {
            return Ok((SafeOp::MovImm { dst, imm: 0, width }, text));
        }
        if rn == 31 || rm == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "unsupported xzr operand in logical register instruction",
            ));
        }
        return Ok((
            SafeOp::BinOp3RR {
                op,
                dst,
                src1: decode_gpr_opt(rn).unwrap(),
                src2: decode_gpr_opt(rm).unwrap(),
                width,
                sets_flags,
            },
            text,
        ));
    }

    // 11. Variable register shifts (`LSLV`/`LSRV`/`ASRV`)
    if (word & 0x7FE0_F000) == 0x1AC0_2000 {
        let sf = (word >> 31) & 1;
        let op2 = (word >> 10) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let Some((mnem, op)) = (match op2 {
            0 => Some(("lslv", AluOp::Shl)),
            1 => Some(("lsrv", AluOp::Shr)),
            2 => Some(("asrv", AluOp::Sar)),
            _ => None,
        }) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "rorv is not in the verified AArch64 subset",
            ));
        };
        if rn == 31 || rm == 31 || rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "xzr not supported in variable shift",
            ));
        }
        let text = format!(
            "{mnem} {}, {}, {}",
            reg_name(rd, width),
            reg_name(rn, width),
            reg_name(rm, width)
        );
        let dst = check_writable_gpr(rd, offset, &text)?;
        return Ok((
            SafeOp::BinOp3RR {
                op,
                dst,
                src1: decode_gpr_opt(rn).unwrap(),
                src2: decode_gpr_opt(rm).unwrap(),
                width,
                sets_flags: false,
            },
            text,
        ));
    }

    // 12. Data-processing 1-source (`CLZ`, `REV`)
    if (word & 0x7FFF_0000) == 0x5AC0_0000 {
        let sf = (word >> 31) & 1;
        let opcode = (word >> 10) & 0x3F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        if rn != 31 && rd != 31 {
            if opcode == 0b000100 {
                let text = format!("clz {}, {}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((
                    SafeOp::BitScan {
                        dst,
                        src: decode_gpr_opt(rn).unwrap(),
                        width,
                    },
                    text,
                ));
            }
            if ((sf == 1 && opcode == 0b000011) || (sf == 0 && opcode == 0b000010)) && rd == rn {
                let text = format!("rev {}, {}", reg_name(rd, width), reg_name(rn, width));
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok((SafeOp::Bswap { dst, width }, text));
            }
        }
    }

    // 13. Multiply `MUL dst, rn, rm` (`MADD dst, rn, rm, xzr`)
    if (word & 0x7FE0_FC00) == 0x1B00_7C00 {
        let sf = (word >> 31) & 1;
        let rm = ((word >> 16) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        if rn == 31 || rm == 31 || rd == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "xzr operand not supported in mul",
            ));
        }
        let text = format!(
            "mul {}, {}, {}",
            reg_name(rd, width),
            reg_name(rn, width),
            reg_name(rm, width)
        );
        let dst = check_writable_gpr(rd, offset, &text)?;
        return Ok((
            SafeOp::BinOp3RR {
                op: AluOp::Imul,
                dst,
                src1: decode_gpr_opt(rn).unwrap(),
                src2: decode_gpr_opt(rm).unwrap(),
                width,
                sets_flags: false,
            },
            text,
        ));
    }

    // 14. Conditional Select `CSEL dst, rn, rm, cond`
    if (word & 0x7FE0_0C00) == 0x1A80_0000 {
        let sf = (word >> 31) & 1;
        let rm = ((word >> 16) & 0x1F) as u8;
        let cbits = (word >> 12) & 0xF;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let Some((cond, cname)) = map_aarch64_cond(cbits) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "csel with al/nv condition is forbidden",
            ));
        };
        let text = format!(
            "csel {}, {}, {}, {cname}",
            reg_name(rd, width),
            reg_name(rn, width),
            reg_name(rm, width)
        );
        let dst = check_writable_gpr(rd, offset, &text)?;
        return Ok((
            SafeOp::Csel {
                cond,
                dst,
                src_true: decode_gpr_opt(rn),
                src_false: decode_gpr_opt(rm),
                width,
            },
            text,
        ));
    }

    // 15. Prologue/Epilogue GPR Push/Pop (`STR Xk, [SP, #-16]!` / `LDR Xk, [SP], #16`)
    if (word & 0xFFFF_FFE0) == 0xF81F_0FE0 {
        let rt = (word & 0x1F) as u8;
        let text = format!("str x{rt}, [sp, #-16]!");
        let reg = check_writable_gpr(rt, offset, &text)?;
        return Ok((SafeOp::PushReg { reg }, text));
    }
    if (word & 0xFFFF_FFE0) == 0xF841_07E0 {
        let rt = (word & 0x1F) as u8;
        let text = format!("ldr x{rt}, [sp], #16");
        let reg = check_writable_gpr(rt, offset, &text)?;
        return Ok((SafeOp::PopReg { reg }, text));
    }

    // 16. Prefetch `PRFM <prfop>, [Xn, #pimm]`
    if (word & 0xFFC0_0000) == 0xF980_0000 {
        let imm = (((word >> 10) & 0xFFF) as i64) * 8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let prfop = word & 0x1F;
        let Some(base) = decode_gpr_opt(rn) else {
            return Err(err_at(
                DiagCode::StackMutationForbidden,
                offset,
                &raw_text,
                "prefetch relative to SP is forbidden",
            ));
        };
        let text = format!("prfm #0x{prfop:x}, [x{rn}, #{imm}]");
        return Ok((
            SafeOp::Prefetch {
                mem: MemAddr {
                    base,
                    index: None,
                    disp: imm,
                },
            },
            text,
        ));
    }

    // 17. GPR Load / Store (unsigned scaled offset)
    if (word & 0x3F00_0000) == 0x3900_0000 {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let disp = (((word >> 10) & 0xFFF) as i64) << size;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        if rn == 31 {
            return Err(err_at(
                DiagCode::StackMutationForbidden,
                offset,
                &raw_text,
                "arbitrary GPR stack load/store is forbidden; use canonical prologue `str xK, [sp, #-16]!` / `ldr xK, [sp], #16`",
            ));
        }
        let base = decode_gpr_opt(rn).unwrap();
        let mem = MemAddr {
            base,
            index: None,
            disp,
        };
        return classify_gpr_mem(size, opc, rt, mem, offset, &raw_text);
    }

    // 18. GPR Load / Store (unscaled signed 9-bit offset `LDUR`/`STUR`)
    if (word & 0x3F20_0C00) == 0x3800_0000 {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let simm9 = ((((word >> 12) & 0x1FF) as i32) << 23) >> 23;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        if rn == 31 {
            return Err(err_at(
                DiagCode::StackMutationForbidden,
                offset,
                &raw_text,
                "arbitrary SP load/store (ldur/stur) is forbidden",
            ));
        }
        let base = decode_gpr_opt(rn).unwrap();
        let mem = MemAddr {
            base,
            index: None,
            disp: simm9 as i64,
        };
        return classify_gpr_mem(size, opc, rt, mem, offset, &raw_text);
    }

    // 19. GPR Load / Store (register-indexed `[Xn, Xm]` / `[Xn, Xm, lsl #size]`, UXTX/LSL only)
    if (word & 0x3F20_0C00) == 0x3820_0800 {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = (word >> 13) & 7;
        let s_bit = (word >> 12) & 1;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        if option != 0b011 || rn == 31 || rm == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "register-indexed load/store requires 64-bit unsigned index (LSL/UXTX) and non-SP/XZR base/index",
            ));
        }
        let scale = if s_bit == 1 { 1u64 << size } else { 1u64 };
        let mem = MemAddr {
            base: decode_gpr_opt(rn).unwrap(),
            index: Some((decode_gpr_opt(rm).unwrap(), scale)),
            disp: 0,
        };
        return classify_gpr_mem(size, opc, rt, mem, offset, &raw_text);
    }

    // 20. SIMD/FP PC-relative `.rodata` literal load (`LDR St/Dt/Qt, #imm19`)
    if (word & 0x3F00_0000) == 0x1C00_0000 {
        let opc = (word >> 30) & 3;
        let simm19 = ((((word >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
        let rt = (word & 0x1F) as u8;
        let Some((pfx, width_bytes)) = (match opc {
            0 => Some(("s", 4usize)),
            1 => Some(("d", 8usize)),
            2 => Some(("q", 16usize)),
            _ => None,
        }) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "unallocated SIMD/FP literal load opc=3",
            ));
        };
        let target_i = (offset as i128) + (simm19 as i128) * 4;
        let text = format!("ldr {pfx}{rt}, 0x{target_i:x}");
        require_feature(contract, CpuFeature::Neon, offset, &text)?;
        if target_i < (code_end as i128)
            || (target_i % (width_bytes as i128)) != 0
            || (target_i as usize)
                .checked_add(width_bytes)
                .map_or(true, |end| end > total_len)
        {
            return Err(Diagnostic::at_insn(
                DiagCode::OutOfBoundsAccess,
                offset,
                &text,
                format!(
                    "PC-relative literal load target 0x{target_i:x} (+{width_bytes}B) must lie inside immutable .rodata [0x{code_end:x}, 0x{total_len:x})"
                ),
                Some("aligned offset inside proof_map.rodata_offset..code.len()".into()),
                Some(format!("0x{target_i:x}")),
                Some("declare proof_map.rodata_offset pointing at the embedded constant pool after code"),
            ));
        }
        return Ok((SafeOp::VecZero { dst: rt }, text));
    }

    // 21. SIMD/FP Load / Store (unsigned scaled offset, including callee-saved `[sp, #16*slot]` save/restore)
    if (word & 0x3F00_0000) == 0x3D00_0000 {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let imm12 = ((word >> 10) & 0xFFF) as i64;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let Some((is_load, msize, shift, pfx)) = decode_fp_mem_kind(size, opc) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "unsupported SIMD/FP memory operand size",
            ));
        };
        let disp = imm12 << shift;
        let mnem = if is_load { "ldr" } else { "str" };
        if rn == 31 {
            let text = format!("{mnem} {pfx}{rt}, [sp, #{disp}]");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            let max_slots = contract.abi.callee_saved_vec().len().min(MAX_XMM_SAVES) as i64;
            let is_valid_save_width = matches!(msize, MemSize::U64 | MemSize::U128);
            if !is_valid_save_width
                || !contract.abi.callee_saved_vec().contains(&rt)
                || disp < 0
                || (disp % 16) != 0
                || (disp / 16) >= max_slots
            {
                return Err(err_at(
                    DiagCode::StackMutationForbidden,
                    offset,
                    &text,
                    "stack FP/SIMD loads/stores are only allowed for callee-saved d8..=d15 / q8..=q15 at 16-byte slots [sp, #16*slot]",
                ));
            }
            let slot = (disp / 16) as u8;
            let bytes = msize.bytes() as u8;
            return Ok((
                if is_load {
                    SafeOp::RestoreXmmSlot {
                        slot,
                        dst: rt,
                        bytes,
                    }
                } else {
                    SafeOp::SaveXmmSlot {
                        slot,
                        src: rt,
                        bytes,
                    }
                },
                text,
            ));
        }
        let text = format!("{mnem} {pfx}{rt}, [x{rn}, #{disp}]");
        require_feature(contract, CpuFeature::Neon, offset, &text)?;
        let mem = MemAddr {
            base: decode_gpr_opt(rn).unwrap(),
            index: None,
            disp,
        };
        return Ok((
            if is_load {
                SafeOp::VecLoad {
                    dst: rt,
                    mem,
                    size: msize,
                    allow_ctx_f32: msize == MemSize::U32,
                }
            } else {
                SafeOp::VecStore {
                    mem,
                    src: rt,
                    size: msize,
                    require_aligned: false,
                    is_non_temporal: false,
                }
            },
            text,
        ));
    }

    // 22. SIMD/FP Load / Store (register-indexed `[Xn, Xm, lsl #scale]`)
    if (word & 0x3F20_0C00) == 0x3C20_0800 {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let option = (word >> 13) & 7;
        let s_bit = (word >> 12) & 1;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rt = (word & 0x1F) as u8;
        let Some((is_load, msize, shift, pfx)) = decode_fp_mem_kind(size, opc) else {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "unsupported indexed SIMD/FP memory operand size",
            ));
        };
        if option != 0b011 || rn == 31 || rm == 31 {
            return Err(err_at(
                DiagCode::ForbiddenInsn,
                offset,
                &raw_text,
                "indexed SIMD/FP load/store requires 64-bit unsigned index (LSL/UXTX)",
            ));
        }
        let scale = if s_bit == 1 { 1u64 << shift } else { 1u64 };
        let mnem = if is_load { "ldr" } else { "str" };
        let text = format!(
            "{mnem} {pfx}{rt}, [x{rn}, x{rm}, lsl #{}]",
            if s_bit == 1 { shift } else { 0 }
        );
        require_feature(contract, CpuFeature::Neon, offset, &text)?;
        let mem = MemAddr {
            base: decode_gpr_opt(rn).unwrap(),
            index: Some((decode_gpr_opt(rm).unwrap(), scale)),
            disp: 0,
        };
        return Ok((
            if is_load {
                SafeOp::VecLoad {
                    dst: rt,
                    mem,
                    size: msize,
                    allow_ctx_f32: false,
                }
            } else {
                SafeOp::VecStore {
                    mem,
                    src: rt,
                    size: msize,
                    require_aligned: false,
                    is_non_temporal: false,
                }
            },
            text,
        ));
    }

    // 23. Scalar FP & NEON / ARMv8.2+ SIMD register-only ALU
    if let Some(res) = classify_simd_fp(word, offset, contract, &raw_text)? {
        return Ok(res);
    }

    Err(Diagnostic::at_insn(
        DiagCode::ForbiddenInsn,
        offset,
        &raw_text,
        format!("AArch64 instruction 0x{word:08x} is not in the verified kproof-policy-v0.15.0 allowlist"),
        Some("whitelisted AArch64 scalar, branch, memory, or NEON/FP16 instruction".into()),
        Some(raw_text.clone()),
        Some("remove privileged, indirect-branch, syscall, atomic, or unsupported instructions"),
    ))
}

fn classify_gpr_mem(
    size: u32,
    opc: u32,
    rt: u8,
    mem: MemAddr,
    offset: usize,
    raw_text: &str,
) -> Result<(SafeOp, String), Diagnostic> {
    let msize = match size {
        0 => MemSize::U8,
        1 => MemSize::U16,
        2 => MemSize::U32,
        3 => MemSize::U64,
        _ => unreachable!(),
    };
    let addr_str = match mem.index {
        None => format!("[{}, #{}]", mem.base, mem.disp),
        Some((idx, scale)) => format!("[{}, {}*{scale}]", mem.base, idx),
    };
    match (size, opc) {
        (_, 0) => {
            let Some(src) = decode_gpr_opt(rt) else {
                return Err(err_at(
                    DiagCode::ForbiddenInsn,
                    offset,
                    raw_text,
                    "str from xzr/wzr is not in the verified subset",
                ));
            };
            let w = if size == 3 { RegWidth::W64 } else { RegWidth::W32 };
            let mnem = match size {
                0 => "strb",
                1 => "strh",
                _ => "str",
            };
            let text = format!("{mnem} {}, {addr_str}", reg_name(rt, w));
            Ok((
                SafeOp::Store {
                    mem,
                    src,
                    size: msize,
                },
                text,
            ))
        }
        (_, 1) => {
            let w = if size == 3 { RegWidth::W64 } else { RegWidth::W32 };
            let mnem = match size {
                0 => "ldrb",
                1 => "ldrh",
                _ => "ldr",
            };
            let text = format!("{mnem} {}, {addr_str}", reg_name(rt, w));
            let dst = check_writable_gpr(rt, offset, &text)?;
            Ok((
                SafeOp::Load {
                    dst,
                    mem,
                    size: msize,
                },
                text,
            ))
        }
        (0, 2) | (0, 3) | (1, 2) | (1, 3) | (2, 2) => {
            let width = if opc == 2 { RegWidth::W64 } else { RegWidth::W32 };
            let mnem = match size {
                0 => "ldrsb",
                1 => "ldrsh",
                _ => "ldrsw",
            };
            let text = format!("{mnem} {}, {addr_str}", reg_name(rt, width));
            let dst = check_writable_gpr(rt, offset, &text)?;
            Ok((
                SafeOp::LoadSignExt {
                    dst,
                    mem,
                    size: msize,
                    width,
                },
                text,
            ))
        }
        _ => Err(err_at(
            DiagCode::ForbiddenInsn,
            offset,
            raw_text,
            "unallocated GPR load/store opc",
        )),
    }
}

#[inline]
fn decode_fp_mem_kind(size: u32, opc: u32) -> Option<(bool, MemSize, u32, &'static str)> {
    match (size, opc) {
        (2, 0) => Some((false, MemSize::U32, 2, "s")),
        (2, 1) => Some((true, MemSize::U32, 2, "s")),
        (3, 0) => Some((false, MemSize::U64, 3, "d")),
        (3, 1) => Some((true, MemSize::U64, 3, "d")),
        (0, 2) => Some((false, MemSize::U128, 4, "q")),
        (0, 3) => Some((true, MemSize::U128, 4, "q")),
        _ => None,
    }
}

fn classify_simd_fp(
    word: u32,
    offset: usize,
    contract: &Contract,
    raw_text: &str,
) -> Result<Option<(SafeOp, String)>, Diagnostic> {
    // A. AdvSIMD FP16 3-same (`ArmFp16`)
    if (word & 0x9F60_0400) == 0x0E40_0400 {
        let u = (word >> 29) & 1;
        let a = (word >> 23) & 1;
        let rm = ((word >> 16) & 0x1F) as u8;
        let op = (word >> 11) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let matched = match (u, a, op) {
            (0, 0, 0b00010) => Some(("fadd.h", false)),
            (0, 1, 0b00010) => Some(("fsub.h", false)),
            (1, 0, 0b00011) => Some(("fmul.h", false)),
            (1, 0, 0b00111) => Some(("fdiv.h", false)),
            (0, 0, 0b00110) => Some(("fmax.h", false)),
            (0, 1, 0b00110) => Some(("fmin.h", false)),
            (0, 0, 0b00001) => Some(("fmla.h", true)),
            (0, 1, 0b00001) => Some(("fmls.h", true)),
            _ => None,
        };
        if let Some((mnem, is_fma)) = matched {
            let text = format!("{mnem} v{rd}, v{rn}, v{rm}");
            require_feature(contract, CpuFeature::ArmFp16, offset, &text)?;
            let safe_op = if is_fma {
                SafeOp::VecFmaRR {
                    dst: rd,
                    src1: rn,
                    src2: rm,
                }
            } else {
                SafeOp::VecAlu3 {
                    dst: rd,
                    src1: rn,
                    src2: rm,
                }
            };
            return Ok(Some((safe_op, text)));
        }
    }

    // C. Scalar FP 2-source
    if (word & 0xFF20_0C00) == 0x1E20_0800 {
        let ftype = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let op = (word >> 12) & 0xF;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let Some(pfx) = (match ftype {
            0 => Some("s"),
            1 => Some("d"),
            3 => Some("h"),
            _ => None,
        }) else {
            return Ok(None);
        };
        let Some(mnem) = (match op {
            0 => Some("fmul"),
            1 => Some("fdiv"),
            2 => Some("fadd"),
            3 => Some("fsub"),
            4 => Some("fmax"),
            5 => Some("fmin"),
            6 => Some("fmaxnm"),
            7 => Some("fminnm"),
            _ => None,
        }) else {
            return Ok(None);
        };
        let text = format!("{mnem} {pfx}{rd}, {pfx}{rn}, {pfx}{rm}");
        if ftype == 3 {
            require_feature(contract, CpuFeature::ArmFp16, offset, &text)?;
        } else {
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
        }
        return Ok(Some((
            SafeOp::VecAlu3 {
                dst: rd,
                src1: rn,
                src2: rm,
            },
            text,
        )));
    }

    // D. Scalar FP 1-source
    if (word & 0xFF20_7C00) == 0x1E20_4000 {
        let ftype = (word >> 22) & 3;
        let op = (word >> 15) & 0x3F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let Some(pfx) = (match ftype {
            0 => Some("s"),
            1 => Some("d"),
            3 => Some("h"),
            _ => None,
        }) else {
            return Ok(None);
        };
        let Some(mnem) = (match op {
            0b000000 => Some("fmov"),
            0b000001 => Some("fabs"),
            0b000010 => Some("fneg"),
            0b000011 => Some("fsqrt"),
            0b001000 => Some("frintn"),
            0b001001 => Some("frintp"),
            0b001010 => Some("frintm"),
            0b001011 => Some("frintz"),
            0b001100 => Some("frinta"),
            _ => None,
        }) else {
            return Ok(None);
        };
        let text = format!("{mnem} {pfx}{rd}, {pfx}{rn}");
        if ftype == 3 {
            require_feature(contract, CpuFeature::ArmFp16, offset, &text)?;
        } else {
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
        }
        return Ok(Some((SafeOp::VecAlu2 { dst: rd, src: rn }, text)));
    }

    // E. Scalar FP 3-source (`FMADD`/`FMSUB`/`FNMADD`/`FNMSUB`)
    if (word & 0xFF00_0000) == 0x1F00_0000 {
        let ftype = (word >> 22) & 3;
        let o1 = (word >> 21) & 1;
        let rm = ((word >> 16) & 0x1F) as u8;
        let o0 = (word >> 15) & 1;
        let ra = ((word >> 10) & 0x1F) as u8;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let Some(pfx) = (match ftype {
            0 => Some("s"),
            1 => Some("d"),
            3 => Some("h"),
            _ => None,
        }) else {
            return Ok(None);
        };
        let mnem = match (o1, o0) {
            (0, 0) => "fmadd",
            (0, 1) => "fmsub",
            (1, 0) => "fnmadd",
            _ => "fnmsub",
        };
        let text = format!("{mnem} {pfx}{rd}, {pfx}{rn}, {pfx}{rm}, {pfx}{ra}");
        if ftype == 3 {
            require_feature(contract, CpuFeature::ArmFp16, offset, &text)?;
        } else {
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
        }
        return Ok(Some((
            SafeOp::VecAlu4 {
                dst: rd,
                src1: rn,
                src2: rm,
                src3: ra,
            },
            text,
        )));
    }

    // F. Scalar FP <-> GPR (`FMOV`, `SCVTF`, `UCVTF`, `FCVTZS`, `FCVTZU`)
    if (word & 0x7F20_FC00) == 0x1E20_0000 {
        let sf = (word >> 31) & 1;
        let ftype = (word >> 22) & 3;
        let rmode = (word >> 19) & 3;
        let op = (word >> 16) & 7;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let width = if sf == 1 { RegWidth::W64 } else { RegWidth::W32 };
        let max_u64 = if sf == 1 { u64::MAX } else { u32::MAX as u64 };
        match (sf, ftype, rmode, op) {
            (0, 0, 0, 6) | (1, 1, 0, 6) | (_, 0 | 1, 3, 0 | 1) => {
                let mnem = if op == 6 {
                    "fmov"
                } else if op == 0 {
                    "fcvtzs"
                } else {
                    "fcvtzu"
                };
                let pfx = if ftype == 0 { "s" } else { "d" };
                let text = format!("{mnem} {}, {pfx}{rn}", reg_name(rd, width));
                require_feature(contract, CpuFeature::Neon, offset, &text)?;
                let dst = check_writable_gpr(rd, offset, &text)?;
                return Ok(Some((
                    SafeOp::VecToGpr {
                        dst,
                        src: rn,
                        max_u64,
                    },
                    text,
                )));
            }
            (0, 0, 0, 7) | (1, 1, 0, 7) | (_, 0 | 1, 0, 2 | 3) => {
                let mnem = if op == 7 {
                    "fmov"
                } else if op == 2 {
                    "scvtf"
                } else {
                    "ucvtf"
                };
                let pfx = if ftype == 0 { "s" } else { "d" };
                let text = format!("{mnem} {pfx}{rd}, {}", reg_name(rn, width));
                require_feature(contract, CpuFeature::Neon, offset, &text)?;
                let Some(src) = decode_gpr_opt(rn) else {
                    return Err(err_at(
                        DiagCode::ForbiddenInsn,
                        offset,
                        raw_text,
                        "xzr source not supported in scalar FP transfer",
                    ));
                };
                return Ok(Some((SafeOp::GprToVec { dst: rd, src }, text)));
            }
            _ => {}
        }
    }

    // G. AdvSIMD Modified Immediate (overwrite-only `MOVI` / `MVNI` / `FMOV` — NEVER `ORR`/`BIC`)
    if (word & 0x9FF8_0C00) == 0x0F00_0400 {
        let q = (word >> 30) & 1;
        let op = (word >> 29) & 1;
        let cmode = (word >> 12) & 0xF;
        let rd = (word & 0x1F) as u8;
        let is_overwrite =
            ((cmode & 1) == 0 || cmode >= 12) && !(op == 1 && cmode == 15 && q == 0);
        if is_overwrite {
            let text = format!("movi v{rd}, #imm");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            return Ok(Some((SafeOp::VecZero { dst: rd }, text)));
        }
    }

    // H. AdvSIMD Copy: `DUP Vd, Rn`, `DUP Vd, Vn[i]`, `UMOV Rd, Vn[i]`
    if (word & 0xBFE0_FC00) == 0x0E00_0C00 {
        let q = (word >> 30) & 1;
        let imm5 = (word >> 16) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let valid_imm5 = matches!(imm5, 0b00001 | 0b00010 | 0b00100) || (q == 1 && imm5 == 0b01000);
        if valid_imm5 && rn != 31 {
            let text = format!("dup v{rd}, r{rn}");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            return Ok(Some((
                SafeOp::GprToVec {
                    dst: rd,
                    src: decode_gpr_opt(rn).unwrap(),
                },
                text,
            )));
        }
    }
    if (word & 0xBFE0_FC00) == 0x0E00_0400 {
        let q = (word >> 30) & 1;
        let imm5 = (word >> 16) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        if (imm5 & 0xF) != 0 && !(q == 0 && (imm5 & 0xF) == 0b1000) {
            let text = format!("dup v{rd}, v{rn}[idx]");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            return Ok(Some((SafeOp::VecAlu2 { dst: rd, src: rn }, text)));
        }
    }
    if (word & 0xBFE0_FC00) == 0x0E00_3C00 {
        let q = (word >> 30) & 1;
        let imm5 = (word >> 16) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let max_u64 = if q == 0 && (imm5 & 1) == 1 {
            Some(u8::MAX as u64)
        } else if q == 0 && (imm5 & 3) == 2 {
            Some(u16::MAX as u64)
        } else if q == 0 && (imm5 & 7) == 4 {
            Some(u32::MAX as u64)
        } else if q == 1 && (imm5 & 15) == 8 {
            Some(u64::MAX)
        } else {
            None
        };
        if let Some(max_val) = max_u64 {
            let text = format!("umov r{rd}, v{rn}[idx]");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            let dst = check_writable_gpr(rd, offset, &text)?;
            return Ok(Some((
                SafeOp::VecToGpr {
                    dst,
                    src: rn,
                    max_u64: max_val,
                },
                text,
            )));
        }
    }

    // I. AdvSIMD Across-Lanes Reductions (`ADDV` and scalar `FADDP`)
    if (word & 0xBF3F_FC00) == 0x0E31_B800 {
        let q = (word >> 30) & 1;
        let size = (word >> 22) & 3;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        if size <= 1 || (size == 2 && q == 1) {
            let text = format!("addv v{rd}, v{rn}");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            return Ok(Some((SafeOp::VecAlu2 { dst: rd, src: rn }, text)));
        }
    }
    if (word & 0xFFBF_FC00) == 0x7E30_D800 {
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let text = format!("faddp s/d{rd}, v{rn}");
        require_feature(contract, CpuFeature::Neon, offset, &text)?;
        return Ok(Some((SafeOp::VecAlu2 { dst: rd, src: rn }, text)));
    }

    // J. AdvSIMD Two-Register Misc
    if (word & 0x9F3E_0C00) == 0x0E20_0800 {
        let q = (word >> 30) & 1;
        let u = (word >> 29) & 1;
        let size = (word >> 22) & 3;
        let op = (word >> 12) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;
        let fp_sz_ok = (size & 1) == 0 || q == 1;
        let mnem = match (u, size, op) {
            (0, 2 | 3, 0b01111) if fp_sz_ok => Some("fabs"),
            (1, 2 | 3, 0b01111) if fp_sz_ok => Some("fneg"),
            (1, 2 | 3, 0b11111) if fp_sz_ok => Some("fsqrt"),
            (0, 0 | 1, 0b11000) if fp_sz_ok => Some("frintn"),
            (0, 2 | 3, 0b11000) if fp_sz_ok => Some("frintp"),
            (0, 0 | 1, 0b11001) if fp_sz_ok => Some("frintm"),
            (0, 2 | 3, 0b11001) if fp_sz_ok => Some("frintz"),
            (1, 0 | 1, 0b11000) if fp_sz_ok => Some("frinta"),
            (0, 0 | 1, 0b11101) if fp_sz_ok => Some("scvtf"),
            (1, 0 | 1, 0b11101) if fp_sz_ok => Some("ucvtf"),
            (0, 2 | 3, 0b11011) if fp_sz_ok => Some("fcvtzs"),
            (1, 2 | 3, 0b11011) if fp_sz_ok => Some("fcvtzu"),
            (0, 0..=3, 0b01011) if size != 3 || q == 1 => Some("abs"),
            (1, 0..=3, 0b01011) if size != 3 || q == 1 => Some("neg"),
            (1, 0, 0b00101) => Some("not"),
            (0, 0, 0b00101) => Some("cnt"),
            _ => None,
        };
        if let Some(m) = mnem {
            let text = format!("{m} v{rd}, v{rn}");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            return Ok(Some((SafeOp::VecAlu2 { dst: rd, src: rn }, text)));
        }
    }

    // K. AdvSIMD Three-Same
    if (word & 0x9F20_0400) == 0x0E20_0400 {
        let q = (word >> 30) & 1;
        let u = (word >> 29) & 1;
        let size = (word >> 22) & 3;
        let rm = ((word >> 16) & 0x1F) as u8;
        let op = (word >> 11) & 0x1F;
        let rn = ((word >> 5) & 0x1F) as u8;
        let rd = (word & 0x1F) as u8;

        if op == 0b00011 {
            let text = match (u, size) {
                (0, 0) => format!("and v{rd}, v{rn}, v{rm}"),
                (0, 1) => format!("bic v{rd}, v{rn}, v{rm}"),
                (0, 2) => format!("orr v{rd}, v{rn}, v{rm}"),
                (0, 3) => format!("orn v{rd}, v{rn}, v{rm}"),
                (1, 0) => format!("eor v{rd}, v{rn}, v{rm}"),
                (1, 1) => format!("bsl v{rd}, v{rn}, v{rm}"),
                (1, 2) => format!("bit v{rd}, v{rn}, v{rm}"),
                _ => format!("bif v{rd}, v{rn}, v{rm}"),
            };
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            if u == 1 && size == 0 && rn == rm {
                return Ok(Some((SafeOp::VecZero { dst: rd }, text)));
            }
            if u == 1 && size >= 1 {
                return Ok(Some((
                    SafeOp::VecFmaRR {
                        dst: rd,
                        src1: rn,
                        src2: rm,
                    },
                    text,
                )));
            }
            return Ok(Some((
                SafeOp::VecAlu3 {
                    dst: rd,
                    src1: rn,
                    src2: rm,
                },
                text,
            )));
        }

        let sz_64_ok = size != 3 || q == 1;
        let fp_sz_ok = (size & 1) == 0 || q == 1;
        let matched = match (u, size, op) {
            (0, _, 0b10000) if sz_64_ok => Some(("add", false)),
            (1, _, 0b10000) if sz_64_ok => Some(("sub", false)),
            (0, 0..=2, 0b10011) => Some(("mul", false)),
            (0, 0..=2, 0b10010) => Some(("mla", true)),
            (1, 0..=2, 0b10010) => Some(("mls", true)),
            (1, _, 0b10001) if sz_64_ok => Some(("cmeq", false)),
            (0, _, 0b00110) if sz_64_ok => Some(("cmgt", false)),
            (0, _, 0b00111) if sz_64_ok => Some(("cmge", false)),
            (1, _, 0b00110) if sz_64_ok => Some(("cmhi", false)),
            (1, _, 0b00111) if sz_64_ok => Some(("cmhs", false)),
            (0, 0..=2, 0b01100) => Some(("smax", false)),
            (1, 0..=2, 0b01100) => Some(("umax", false)),
            (0, 0..=2, 0b01101) => Some(("smin", false)),
            (1, 0..=2, 0b01101) => Some(("umin", false)),
            (0, 0 | 1, 0b11010) if fp_sz_ok => Some(("fadd", false)),
            (0, 2 | 3, 0b11010) if fp_sz_ok => Some(("fsub", false)),
            (1, 0 | 1, 0b11010) if fp_sz_ok => Some(("faddp", false)),
            (1, 0 | 1, 0b11011) if fp_sz_ok => Some(("fmul", false)),
            (1, 0 | 1, 0b11111) if fp_sz_ok => Some(("fdiv", false)),
            (0, 0 | 1, 0b11110) if fp_sz_ok => Some(("fmax", false)),
            (0, 2 | 3, 0b11110) if fp_sz_ok => Some(("fmin", false)),
            (0, 0 | 1, 0b11000) if fp_sz_ok => Some(("fmaxnm", false)),
            (0, 2 | 3, 0b11000) if fp_sz_ok => Some(("fminnm", false)),
            (0, 0 | 1, 0b11100) if fp_sz_ok => Some(("fcmeq", false)),
            (1, 0 | 1, 0b11100) if fp_sz_ok => Some(("fcmge", false)),
            (1, 2 | 3, 0b11100) if fp_sz_ok => Some(("fcmgt", false)),
            (0, 0 | 1, 0b11001) if fp_sz_ok => Some(("fmla", true)),
            (0, 2 | 3, 0b11001) if fp_sz_ok => Some(("fmls", true)),
            _ => None,
        };
        if let Some((mnem, reads_dst)) = matched {
            let text = format!("{mnem} v{rd}, v{rn}, v{rm}");
            require_feature(contract, CpuFeature::Neon, offset, &text)?;
            let safe_op = if reads_dst {
                SafeOp::VecFmaRR {
                    dst: rd,
                    src1: rn,
                    src2: rm,
                }
            } else {
                SafeOp::VecAlu3 {
                    dst: rd,
                    src1: rn,
                    src2: rm,
                }
            };
            return Ok(Some((safe_op, text)));
        }
    }

    Ok(None)
}

/// Disassemble raw AArch64 machine code bytes into `(offset, word_hex)` pairs.
pub fn disassemble(code: &[u8]) -> Vec<(usize, String)> {
    let mut out = Vec::with_capacity(code.len() / 4);
    let mut off = 0;
    while off + 4 <= code.len() {
        let word = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        out.push((off, format!(".word 0x{word:08x}")));
        off += 4;
    }
    out
}

/// Linearly decode fixed-32-bit AArch64 instructions and verify static CFI + loop invariant coverage.
pub fn decode_and_check_cfi(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
) -> Result<DecodedProgram, Diagnostic> {
    if code.is_empty() {
        return Err(Diagnostic::simple(
            DiagCode::EmptyCode,
            "machine-code buffer is empty",
            Some("emit at least one AArch64 instruction ending with `ret` (0xd65f03c0)"),
        ));
    }
    if code.len() > contract.max_bytes {
        return Err(Diagnostic::simple(
            DiagCode::CodeTooLarge,
            format!(
                "code size {} bytes exceeds contract max_bytes {}",
                code.len(),
                contract.max_bytes
            ),
            Some("reduce function size or raise contract.max_bytes"),
        ));
    }

    let code_end = match proof_map.rodata_offset {
        Some(off) => {
            if off == 0 || off >= code.len() {
                return Err(Diagnostic::simple(
                    DiagCode::DecodeError,
                    format!(
                        "invalid rodata_offset {} for machine-code buffer of {} bytes",
                        off,
                        code.len()
                    ),
                    Some("ensure rodata_offset is strictly within 1..code.len() (non-empty .rodata)"),
                ));
            }
            off
        }
        None => code.len(),
    };

    if (code_end % 4) != 0 {
        return Err(Diagnostic::simple(
            DiagCode::DecodeError,
            format!("AArch64 executable code length ({code_end} bytes) is not a multiple of 4"),
            Some("AArch64 instructions are fixed 4-byte little-endian words"),
        ));
    }

    let mut insns = Vec::with_capacity(code_end / 4);
    let mut offset_to_idx = BTreeMap::new();
    let mut off = 0usize;

    while off < code_end {
        let word = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        let (op, text) = classify_word(word, off, contract, code_end, code.len())?;
        let idx = insns.len();
        offset_to_idx.insert(off, idx);
        insns.push(DecodedInsn {
            offset: off,
            len: 4,
            next_offset: off + 4,
            text,
            op,
        });
        off += 4;
    }

    let mut back_edge_targets = BTreeSet::new();
    for di in &insns {
        let target_opt = match di.op {
            SafeOp::Jmp { target }
            | SafeOp::Jcc { target, .. }
            | SafeOp::Cbz { target, .. } => Some(target),
            _ => None,
        };
        if let Some(target) = target_opt {
            if target >= code_end {
                return Err(Diagnostic::at_insn(
                    DiagCode::JumpOutOfBounds,
                    di.offset,
                    &di.text,
                    format!("branch target 0x{target:x} is outside executable code [0x0, 0x{code_end:x})"),
                    Some(format!("target in [0x0, 0x{code_end:x})")),
                    Some(format!("0x{target:x}")),
                    None,
                ));
            }
            if !offset_to_idx.contains_key(&target) {
                return Err(Diagnostic::at_insn(
                    DiagCode::MidInsnJump,
                    di.offset,
                    &di.text,
                    format!("branch target 0x{target:x} does not land on a 4-byte instruction boundary"),
                    Some("4-byte aligned instruction offset".into()),
                    Some(format!("0x{target:x}")),
                    None,
                ));
            }
            if target <= di.offset {
                back_edge_targets.insert(target);
                if !proof_map.loop_invariants.contains_key(&target) {
                    return Err(Diagnostic::at_insn(
                        DiagCode::MissingLoopInvariant,
                        di.offset,
                        &di.text,
                        format!("back-edge to 0x{target:x} has no LoopInvariant in ProofMap"),
                        Some(format!("LoopInvariant at offset 0x{target:x}")),
                        Some("none".into()),
                        Some("declare a LoopInvariant (and LoopVariant for termination) at the loop header offset"),
                    ));
                }
            }
        }
    }

    for &inv_off in proof_map.loop_invariants.keys() {
        if !offset_to_idx.contains_key(&inv_off) {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!("LoopInvariant offset 0x{inv_off:x} is not a valid instruction boundary"),
                Some("align LoopInvariant keys to exact 4-byte instruction offsets"),
            ));
        }
    }

    Ok(DecodedProgram {
        insns,
        offset_to_idx,
        back_edge_targets,
        code_len: code_end,
    })
}
