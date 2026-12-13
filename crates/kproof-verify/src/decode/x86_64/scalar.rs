#![forbid(unsafe_code)]

use super::{
    extract_imm, extract_mem, mnemonic_to_cmov, mnemonic_to_jcc, reg_to_gpr64, reg_to_gpr_sized,
    reg_to_store_src, reject_opmask_if_unexpected, reject_rsp_write, require_feature,
};
use crate::decode::{AluOp, MemSize, RegWidth, SafeOp};
use iced_x86::{Code, Instruction, MemorySize, Mnemonic, OpKind, Register, RoundingControl};
use kproof_spec::{Contract, CpuFeature, DiagCode, Diagnostic, Gpr, MAX_XMM_SAVES};

pub(super) fn classify_insn(
    insn: &Instruction,
    offset: usize,
    text: &str,
    contract: &Contract,
    code_end: usize,
    total_len: usize,
) -> Result<SafeOp, Diagnostic> {
    if insn.is_invalid() {
        return Err(Diagnostic::at_insn(
            DiagCode::DecodeError,
            offset,
            text,
            "invalid x86-64 instruction encoding",
            None,
            None,
            Some("emit valid x86-64 instructions using the deterministic encoder"),
        ));
    }
    if insn.has_lock_prefix()
        || insn.has_rep_prefix()
        || insn.has_repne_prefix()
        || insn.has_xacquire_prefix()
        || insn.has_xrelease_prefix()
        || insn.segment_prefix() != Register::None
    {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "instruction uses forbidden prefix (LOCK/REP/segment)",
            None,
            Some(text.into()),
            Some("remove unsupported prefixes"),
        ));
    }
    if insn.rounding_control() != RoundingControl::None || insn.suppress_all_exceptions() {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "EVEX embedded rounding control / SAE decorators are not whitelisted",
            Some("standard MXCSR rounding without EVEX {er}/{sae}".into()),
            Some(text.into()),
            Some("remove embedded rounding or SAE decorators"),
        ));
    }
    if insn.memory_base() == Register::EIP {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "32-bit EIP-relative addressing (0x67 address-size override) is forbidden in 64-bit mode",
            Some("64-bit RIP-relative or 64-bit GPR base addressing".into()),
            Some(text.into()),
            Some("remove the 0x67 address-size override prefix"),
        ));
    }

    let m = insn.mnemonic();
    let op_count = insn.op_count();

    if m == Mnemonic::Nop {
        return Ok(SafeOp::Nop);
    }

    if m == Mnemonic::Vzeroupper {
        if insn.code() != Code::VEX_Vzeroupper || insn.len() != 3 {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                text,
                "non-canonical vzeroupper encoding is forbidden",
                Some("canonical 3-byte VEX2 `vzeroupper` (C5 F8 77)".into()),
                Some(format!("{text} ({:?}, len={})", insn.code(), insn.len())),
                None,
            ));
        }
        if !contract.has_feature(CpuFeature::Avx2) && !contract.has_feature(CpuFeature::Avx512F) {
            return Err(Diagnostic::at_insn(
                DiagCode::MissingCpuFeature,
                offset,
                text,
                "vzeroupper requires Avx2 or Avx512F declared in contract.required_features",
                Some("Avx2 or Avx512F".into()),
                Some(format!("{:?}", contract.required_features)),
                Some("declare Avx2 or Avx512F in required_features"),
            ));
        }
        return Ok(SafeOp::Vzeroupper);
    }

    if m == Mnemonic::Ret {
        if op_count != 0 || insn.code() != Code::Retnq || insn.len() != 1 {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                text,
                "only canonical 1-byte 64-bit near `ret` (0xC3) is permitted; 16-bit operand-size override (`66 C3`), prefixed, or immediate `ret` are forbidden",
                Some("canonical 1-byte `ret` (0xC3, Code::Retnq)".into()),
                Some(format!("{text} ({:?}, len={})", insn.code(), insn.len())),
                Some("use plain canonical 64-bit `ret` (0xC3)"),
            ));
        }
        return Ok(SafeOp::Ret);
    }

    if m == Mnemonic::Jmp {
        if op_count == 1
            && insn.op0_kind() == OpKind::NearBranch64
            && matches!(
                (insn.code(), insn.len()),
                (Code::Jmp_rel8_64, 2) | (Code::Jmp_rel32_64, 5)
            )
        {
            let Ok(target) = usize::try_from(insn.near_branch64()) else {
                return Err(Diagnostic::at_insn(
                    DiagCode::JumpOutOfBounds,
                    offset,
                    text,
                    "branch target overflows host usize",
                    None,
                    None,
                    None,
                ));
            };
            return Ok(SafeOp::Jmp { target });
        }
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "indirect, prefixed, or operand-size-overridden jumps are forbidden",
            Some("canonical unprefixed direct 64-bit relative near jump (2B rel8 or 5B rel32)".into()),
            Some(format!("{text} ({:?}, len={})", insn.code(), insn.len())),
            Some("use a direct label jump without 16-bit/32-bit/redundant override prefixes"),
        ));
    }

    if let Some(cond) = mnemonic_to_jcc(m) {
        let canonical_jcc = matches!(
            (insn.code(), insn.len()),
            (
                Code::Je_rel8_64
                    | Code::Jne_rel8_64
                    | Code::Jb_rel8_64
                    | Code::Jbe_rel8_64
                    | Code::Ja_rel8_64
                    | Code::Jae_rel8_64
                    | Code::Jl_rel8_64
                    | Code::Jle_rel8_64
                    | Code::Jg_rel8_64
                    | Code::Jge_rel8_64
                    | Code::Jo_rel8_64
                    | Code::Jno_rel8_64,
                2
            ) | (
                Code::Je_rel32_64
                    | Code::Jne_rel32_64
                    | Code::Jb_rel32_64
                    | Code::Jbe_rel32_64
                    | Code::Ja_rel32_64
                    | Code::Jae_rel32_64
                    | Code::Jl_rel32_64
                    | Code::Jle_rel32_64
                    | Code::Jg_rel32_64
                    | Code::Jge_rel32_64
                    | Code::Jo_rel32_64
                    | Code::Jno_rel32_64,
                6
            )
        );
        if op_count == 1 && insn.op0_kind() == OpKind::NearBranch64 && canonical_jcc {
            let Ok(target) = usize::try_from(insn.near_branch64()) else {
                return Err(Diagnostic::at_insn(
                    DiagCode::JumpOutOfBounds,
                    offset,
                    text,
                    "branch target overflows host usize",
                    None,
                    None,
                    None,
                ));
            };
            return Ok(SafeOp::Jcc { cond, target });
        }
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "prefixed or non-canonical conditional branches are forbidden",
            Some("canonical unprefixed 64-bit conditional branch (2B rel8 or 6B rel32)".into()),
            Some(format!("{text} ({:?}, len={})", insn.code(), insn.len())),
            Some("use a direct unprefixed conditional branch"),
        ));
    }

    if let Some(cond) = mnemonic_to_cmov(m) {
        if op_count == 2
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() == OpKind::Register
        {
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_gpr_sized(insn.op1_register()),
            ) {
                if w0 == w1 {
                    reject_rsp_write(dst, offset, text)?;
                    return Ok(SafeOp::Cmov {
                        cond,
                        dst,
                        src,
                        width: w0,
                    });
                }
            }
        }
    }

    // Check SIMD / opmask instructions before falling through to GPR scalar whitelist
    if let Some(simd_op) = super::simd::classify_simd_insn(insn, offset, text, contract, code_end, total_len)? {
        return Ok(simd_op);
    }

    match m {
        Mnemonic::Popcnt if op_count == 2
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() == OpKind::Register =>
        {
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_gpr_sized(insn.op1_register()),
            ) {
                if w0 == w1 {
                    require_feature(contract, CpuFeature::Popcnt, offset, text)?;
                    reject_rsp_write(dst, offset, text)?;
                    return Ok(SafeOp::Popcnt {
                        dst,
                        src,
                        width: w0,
                    });
                }
            }
        }

        Mnemonic::Tzcnt | Mnemonic::Lzcnt | Mnemonic::Blsr
            if op_count == 2
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register =>
        {
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_gpr_sized(insn.op1_register()),
            ) {
                if w0 == w1 {
                    let feat = if m == Mnemonic::Lzcnt {
                        CpuFeature::Lzcnt
                    } else {
                        CpuFeature::Bmi1
                    };
                    require_feature(contract, feat, offset, text)?;
                    reject_rsp_write(dst, offset, text)?;
                    return Ok(if m == Mnemonic::Blsr {
                        SafeOp::Blsr { dst, src, width: w0 }
                    } else {
                        SafeOp::BitScan { dst, src, width: w0 }
                    });
                }
            }
        }

        Mnemonic::Bswap if op_count == 1 && insn.op0_kind() == OpKind::Register => {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                return Ok(SafeOp::Bswap { dst, width: w0 });
            }
        }

        Mnemonic::Mov if op_count == 2 => match (insn.op0_kind(), insn.op1_kind()) {
            (OpKind::Register, OpKind::Register) => {
                if let (Some((dst, w0)), Some((src, w1))) = (
                    reg_to_gpr_sized(insn.op0_register()),
                    reg_to_gpr_sized(insn.op1_register()),
                ) {
                    if w0 == w1 {
                        reject_rsp_write(dst, offset, text)?;
                        if src == Gpr::Rsp {
                            return Err(Diagnostic::at_insn(
                                DiagCode::StackMutationForbidden,
                                offset,
                                text,
                                "copying stack pointer `rsp` into a general-purpose register is forbidden",
                                Some("non-RSP source register".into()),
                                Some(text.into()),
                                Some("do not copy or inspect rsp directly"),
                            ));
                        }
                        return Ok(SafeOp::MovRR { dst, src, width: w0 });
                    }
                }
            }
            (OpKind::Register, _) if insn.op1_kind() != OpKind::Memory => {
                if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                    if let Some(imm) = extract_imm(insn, 1, w0) {
                        reject_rsp_write(dst, offset, text)?;
                        return Ok(SafeOp::MovImm { dst, imm, width: w0 });
                    }
                }
            }
            (OpKind::Register, OpKind::Memory) => {
                if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                    reject_rsp_write(dst, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w0 {
                        RegWidth::W32 => MemSize::U32,
                        RegWidth::W64 => MemSize::U64,
                    };
                    return Ok(SafeOp::Load { dst, mem, size });
                }
            }
            (OpKind::Memory, OpKind::Register) => {
                if let Some((src, size)) = reg_to_store_src(insn.op1_register()) {
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(SafeOp::Store { mem, src, size });
                }
            }
            _ => {}
        },

        Mnemonic::Movzx if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            if let Some((dst, _w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Memory {
                    let size = match insn.memory_size() {
                        MemorySize::UInt8 => MemSize::U8,
                        MemorySize::UInt16 => MemSize::U16,
                        _ => {
                            return Err(Diagnostic::at_insn(
                                DiagCode::ForbiddenInsn,
                                offset,
                                text,
                                "unsupported movzx memory size",
                                Some("byte or word memory load".into()),
                                Some(format!("{:?}", insn.memory_size())),
                                None,
                            ));
                        }
                    };
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(SafeOp::Load { dst, mem, size });
                }
            }
        }

        Mnemonic::Movsx | Mnemonic::Movsxd if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Memory {
                    let size = match (m, insn.memory_size()) {
                        (Mnemonic::Movsx, MemorySize::Int8) => MemSize::U8,
                        (Mnemonic::Movsx, MemorySize::Int16) => MemSize::U16,
                        (Mnemonic::Movsxd, MemorySize::Int32) if w0 == RegWidth::W64 => MemSize::U32,
                        _ => {
                            return Err(Diagnostic::at_insn(
                                DiagCode::ForbiddenInsn,
                                offset,
                                text,
                                "unsupported movsx/movsxd memory size",
                                Some("byte/word (movsx) or dword->r64 (movsxd) memory load".into()),
                                Some(format!("{:?}", insn.memory_size())),
                                None,
                            ));
                        }
                    };
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(SafeOp::LoadSignExt {
                        dst,
                        mem,
                        size,
                        width: w0,
                    });
                } else if insn.op1_kind() == OpKind::Register {
                    if let Some((src, src_sz)) = reg_to_store_src(insn.op1_register()) {
                        let valid = match m {
                            Mnemonic::Movsx => matches!(src_sz, MemSize::U8 | MemSize::U16),
                            Mnemonic::Movsxd => w0 == RegWidth::W64 && src_sz == MemSize::U32,
                            _ => false,
                        };
                        if valid {
                            return Ok(SafeOp::SignExtReg {
                                dst,
                                src,
                                width: w0,
                            });
                        }
                    }
                }
            }
        }

        Mnemonic::Adc | Mnemonic::Sbb if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Register {
                    if let Some((src, w1)) = reg_to_gpr_sized(insn.op1_register()) {
                        if w0 == w1 {
                            return Ok(SafeOp::CarryAluRR {
                                dst,
                                src,
                                width: w0,
                            });
                        }
                    }
                } else if insn.op1_kind() != OpKind::Memory && extract_imm(insn, 1, w0).is_some() {
                    return Ok(SafeOp::CarryAluRI { dst, width: w0 });
                }
            }
        }

        Mnemonic::Lea if op_count == 2
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() == OpKind::Memory =>
        {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                let mem = extract_mem(insn, offset, text)?;
                return Ok(SafeOp::Lea { dst, mem, width: w0 });
            }
        }

        Mnemonic::Add | Mnemonic::Sub | Mnemonic::And | Mnemonic::Or | Mnemonic::Xor
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            let alu = match m {
                Mnemonic::Add => AluOp::Add,
                Mnemonic::Sub => AluOp::Sub,
                Mnemonic::And => AluOp::And,
                Mnemonic::Or => AluOp::Or,
                Mnemonic::Xor => AluOp::Xor,
                _ => unreachable!(),
            };
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                if dst == Gpr::Rsp
                    && w0 == RegWidth::W64
                    && matches!(m, Mnemonic::Sub | Mnemonic::Add)
                    && insn.op1_kind() != OpKind::Register
                    && insn.op1_kind() != OpKind::Memory
                {
                    if let Some(imm) = extract_imm(insn, 1, w0) {
                        if imm > 0 && imm % 16 == 0 && (imm / 16) <= MAX_XMM_SAVES as u64 {
                            let slots = (imm / 16) as u8;
                            return Ok(if m == Mnemonic::Sub {
                                SafeOp::SubRspFrame { slots }
                            } else {
                                SafeOp::AddRspFrame { slots }
                            });
                        }
                    }
                }
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Register {
                    if let Some((src, w1)) = reg_to_gpr_sized(insn.op1_register()) {
                        if w0 == w1 {
                            return Ok(SafeOp::BinOpRR {
                                op: alu,
                                dst,
                                src,
                                width: w0,
                            });
                        }
                    }
                } else if insn.op1_kind() != OpKind::Memory {
                    if let Some(imm) = extract_imm(insn, 1, w0) {
                        return Ok(SafeOp::BinOpRI {
                            op: alu,
                            dst,
                            imm,
                            width: w0,
                        });
                    }
                }
            }
        }

        Mnemonic::Imul => {
            if op_count == 2
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
            {
                if let (Some((dst, w0)), Some((src, w1))) = (
                    reg_to_gpr_sized(insn.op0_register()),
                    reg_to_gpr_sized(insn.op1_register()),
                ) {
                    if w0 == w1 {
                        reject_rsp_write(dst, offset, text)?;
                        return Ok(SafeOp::BinOpRR {
                            op: AluOp::Imul,
                            dst,
                            src,
                            width: w0,
                        });
                    }
                }
            } else if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
            {
                if let (Some((dst, w0)), Some((src, w1))) = (
                    reg_to_gpr_sized(insn.op0_register()),
                    reg_to_gpr_sized(insn.op1_register()),
                ) {
                    if w0 == w1 {
                        if let Some(imm) = extract_imm(insn, 2, w0) {
                            reject_rsp_write(dst, offset, text)?;
                            let signed_imm = match w0 {
                                RegWidth::W64 => imm as i64,
                                RegWidth::W32 => (imm as i32) as i64,
                            };
                            return Ok(SafeOp::ImulRRI {
                                dst,
                                src,
                                imm: signed_imm,
                                width: w0,
                            });
                        }
                    }
                }
            }
        }

        Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            let alu = match m {
                Mnemonic::Shl => AluOp::Shl,
                Mnemonic::Shr => AluOp::Shr,
                Mnemonic::Sar => AluOp::Sar,
                _ => unreachable!(),
            };
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Immediate8 {
                    let count = insn.immediate8() as u64;
                    return Ok(SafeOp::BinOpRI {
                        op: alu,
                        dst,
                        imm: count,
                        width: w0,
                    });
                }
            }
        }

        Mnemonic::Rol | Mnemonic::Ror
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                if insn.op1_kind() == OpKind::Immediate8 {
                    return Ok(SafeOp::RotateImm { dst, width: w0 });
                }
            }
        }

        Mnemonic::Inc | Mnemonic::Dec | Mnemonic::Neg | Mnemonic::Not
            if op_count == 1 && insn.op0_kind() == OpKind::Register =>
        {
            if let Some((dst, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                reject_rsp_write(dst, offset, text)?;
                return Ok(match m {
                    Mnemonic::Inc => SafeOp::Inc { dst, width: w0 },
                    Mnemonic::Dec => SafeOp::Dec { dst, width: w0 },
                    Mnemonic::Neg => SafeOp::Neg { dst, width: w0 },
                    Mnemonic::Not => SafeOp::Not { dst, width: w0 },
                    _ => unreachable!(),
                });
            }
        }

        Mnemonic::Cmp if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            if let Some((lhs, w0)) = reg_to_gpr_sized(insn.op0_register()) {
                if insn.op1_kind() == OpKind::Register {
                    if let Some((rhs, w1)) = reg_to_gpr_sized(insn.op1_register()) {
                        if w0 == w1 {
                            return Ok(SafeOp::CmpRR { lhs, rhs, width: w0 });
                        }
                    }
                } else if insn.op1_kind() != OpKind::Memory {
                    if let Some(imm) = extract_imm(insn, 1, w0) {
                        return Ok(SafeOp::CmpRI { lhs, imm, width: w0 });
                    }
                }
            }
        }

        Mnemonic::Test if op_count == 2
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() == OpKind::Register =>
        {
            if let (Some((lhs, w0)), Some((rhs, w1))) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_gpr_sized(insn.op1_register()),
            ) {
                if w0 == w1 {
                    return Ok(SafeOp::TestRR { lhs, rhs, width: w0 });
                }
            }
        }

        Mnemonic::Push if op_count == 1 && insn.op0_kind() == OpKind::Register => {
            if let Some(reg) = reg_to_gpr64(insn.op0_register()) {
                if reg == Gpr::Rsp {
                    return Err(Diagnostic::at_insn(
                        DiagCode::StackMutationForbidden,
                        offset,
                        text,
                        "pushing RSP is forbidden",
                        Some("push of a callee-saved 64-bit GPR".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                return Ok(SafeOp::PushReg { reg });
            }
        }

        Mnemonic::Pop if op_count == 1 && insn.op0_kind() == OpKind::Register => {
            if let Some(reg) = reg_to_gpr64(insn.op0_register()) {
                if reg == Gpr::Rsp {
                    return Err(Diagnostic::at_insn(
                        DiagCode::StackMutationForbidden,
                        offset,
                        text,
                        "popping into RSP is forbidden",
                        Some("pop into a callee-saved 64-bit GPR".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                return Ok(SafeOp::PopReg { reg });
            }
        }

        Mnemonic::Prefetcht0 | Mnemonic::Prefetchnta
            if op_count == 1 && insn.op0_kind() == OpKind::Memory =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            let mem = extract_mem(insn, offset, text)?;
            return Ok(SafeOp::Prefetch { mem });
        }

        Mnemonic::Sfence if op_count == 0 => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if insn.code() != Code::Sfence || insn.len() != 3 {
                return Err(Diagnostic::at_insn(
                    DiagCode::ForbiddenInsn,
                    offset,
                    text,
                    "non-canonical sfence encoding is forbidden",
                    Some("canonical 3-byte `sfence` (0F AE F8)".into()),
                    Some(format!("{text} ({:?}, len={})", insn.code(), insn.len())),
                    Some("emit canonical 0F AE F8 sfence"),
                ));
            }
            return Ok(SafeOp::Sfence);
        }

        _ => {}
    }

    if matches!(m, Mnemonic::Push | Mnemonic::Pop) {
        return Err(Diagnostic::at_insn(
            DiagCode::StackMutationForbidden,
            offset,
            text,
            "only 64-bit GPR push/pop of callee-saved registers is allowed in v0.4 policy",
            Some("64-bit GPR push/pop".into()),
            Some(text.into()),
            Some("use 64-bit callee-saved register push/pop only"),
        ));
    }

    Err(Diagnostic::at_insn(
        DiagCode::ForbiddenInsn,
        offset,
        text,
        format!("instruction `{text}` is not in the verified v0.4 ISA whitelist"),
        Some("whitelisted trap-free scalar/SIMD/memory/branch/ret instruction".into()),
        Some(text.into()),
        Some("replace with a whitelisted instruction (no syscall/call/div/aligned-faulting vmovaps mem/indirect jumps)"),
    ))
}

