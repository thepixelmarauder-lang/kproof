#![forbid(unsafe_code)]

mod scalar;
mod simd;

use super::{Cond, DecodedInsn, DecodedProgram, MemAddr, MemSize, RegWidth, SafeOp, VecWidth};
use iced_x86::{
    CpuidFeature, Decoder, DecoderOptions, EncodingKind, Formatter, Instruction, IntelFormatter,
    Mnemonic, OpKind, Register,
};
use kproof_spec::{Contract, CpuFeature, DiagCode, Diagnostic, Gpr, ProofMap};
use std::collections::{BTreeMap, BTreeSet};

/// Disassemble raw x86-64 bytes using the TCB decoder for human inspection.
pub fn disassemble(code: &[u8]) -> Vec<(usize, String)> {
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut formatter = IntelFormatter::new();
    let mut out = Vec::new();
    while decoder.can_decode() {
        let insn = decoder.decode();
        let mut s = String::new();
        formatter.format(&insn, &mut s);
        out.push((insn.ip() as usize, s));
    }
    out
}

pub(super) fn format_insn(insn: &Instruction) -> String {
    let mut formatter = IntelFormatter::new();
    let mut out = String::new();
    formatter.format(insn, &mut out);
    out
}

pub(super) fn reg_to_gpr64(reg: Register) -> Option<Gpr> {
    match reg {
        Register::RAX => Some(Gpr::Rax),
        Register::RCX => Some(Gpr::Rcx),
        Register::RDX => Some(Gpr::Rdx),
        Register::RBX => Some(Gpr::Rbx),
        Register::RSP => Some(Gpr::Rsp),
        Register::RBP => Some(Gpr::Rbp),
        Register::RSI => Some(Gpr::Rsi),
        Register::RDI => Some(Gpr::Rdi),
        Register::R8 => Some(Gpr::R8),
        Register::R9 => Some(Gpr::R9),
        Register::R10 => Some(Gpr::R10),
        Register::R11 => Some(Gpr::R11),
        Register::R12 => Some(Gpr::R12),
        Register::R13 => Some(Gpr::R13),
        Register::R14 => Some(Gpr::R14),
        Register::R15 => Some(Gpr::R15),
        _ => None,
    }
}

pub(super) fn reg_to_gpr_sized(reg: Register) -> Option<(Gpr, RegWidth)> {
    if let Some(g) = reg_to_gpr64(reg) {
        return Some((g, RegWidth::W64));
    }
    let g32 = match reg {
        Register::EAX => Gpr::Rax,
        Register::ECX => Gpr::Rcx,
        Register::EDX => Gpr::Rdx,
        Register::EBX => Gpr::Rbx,
        Register::ESP => Gpr::Rsp,
        Register::EBP => Gpr::Rbp,
        Register::ESI => Gpr::Rsi,
        Register::EDI => Gpr::Rdi,
        Register::R8D => Gpr::R8,
        Register::R9D => Gpr::R9,
        Register::R10D => Gpr::R10,
        Register::R11D => Gpr::R11,
        Register::R12D => Gpr::R12,
        Register::R13D => Gpr::R13,
        Register::R14D => Gpr::R14,
        Register::R15D => Gpr::R15,
        _ => return None,
    };
    Some((g32, RegWidth::W32))
}

pub(super) fn reg_to_vec(reg: Register) -> Option<(u8, VecWidth)> {
    if reg.is_xmm() {
        Some((reg.number() as u8, VecWidth::W128))
    } else if reg.is_ymm() {
        Some((reg.number() as u8, VecWidth::W256))
    } else if reg.is_zmm() {
        Some((reg.number() as u8, VecWidth::W512))
    } else {
        None
    }
}

pub(super) fn reg_to_mask(reg: Register) -> Option<u8> {
    if reg.is_k() {
        Some(reg.number() as u8)
    } else {
        None
    }
}

pub(super) fn vec_width_mem_size(w: VecWidth) -> MemSize {
    match w {
        VecWidth::W128 => MemSize::U128,
        VecWidth::W256 => MemSize::U256,
        VecWidth::W512 => MemSize::U512,
    }
}

/// Map low-8/16/32/64 register source for memory stores (explicitly excludes AH/CH/DH/BH).
pub(super) fn reg_to_store_src(reg: Register) -> Option<(Gpr, MemSize)> {
    if let Some(g) = reg_to_gpr64(reg) {
        return Some((g, MemSize::U64));
    }
    if let Some((g, RegWidth::W32)) = reg_to_gpr_sized(reg) {
        return Some((g, MemSize::U32));
    }
    match reg {
        Register::AX => Some((Gpr::Rax, MemSize::U16)),
        Register::CX => Some((Gpr::Rcx, MemSize::U16)),
        Register::DX => Some((Gpr::Rdx, MemSize::U16)),
        Register::BX => Some((Gpr::Rbx, MemSize::U16)),
        Register::SP => Some((Gpr::Rsp, MemSize::U16)),
        Register::BP => Some((Gpr::Rbp, MemSize::U16)),
        Register::SI => Some((Gpr::Rsi, MemSize::U16)),
        Register::DI => Some((Gpr::Rdi, MemSize::U16)),
        Register::R8W => Some((Gpr::R8, MemSize::U16)),
        Register::R9W => Some((Gpr::R9, MemSize::U16)),
        Register::R10W => Some((Gpr::R10, MemSize::U16)),
        Register::R11W => Some((Gpr::R11, MemSize::U16)),
        Register::R12W => Some((Gpr::R12, MemSize::U16)),
        Register::R13W => Some((Gpr::R13, MemSize::U16)),
        Register::R14W => Some((Gpr::R14, MemSize::U16)),
        Register::R15W => Some((Gpr::R15, MemSize::U16)),
        Register::AL => Some((Gpr::Rax, MemSize::U8)),
        Register::CL => Some((Gpr::Rcx, MemSize::U8)),
        Register::DL => Some((Gpr::Rdx, MemSize::U8)),
        Register::BL => Some((Gpr::Rbx, MemSize::U8)),
        Register::SPL => Some((Gpr::Rsp, MemSize::U8)),
        Register::BPL => Some((Gpr::Rbp, MemSize::U8)),
        Register::SIL => Some((Gpr::Rsi, MemSize::U8)),
        Register::DIL => Some((Gpr::Rdi, MemSize::U8)),
        Register::R8L => Some((Gpr::R8, MemSize::U8)),
        Register::R9L => Some((Gpr::R9, MemSize::U8)),
        Register::R10L => Some((Gpr::R10, MemSize::U8)),
        Register::R11L => Some((Gpr::R11, MemSize::U8)),
        Register::R12L => Some((Gpr::R12, MemSize::U8)),
        Register::R13L => Some((Gpr::R13, MemSize::U8)),
        Register::R14L => Some((Gpr::R14, MemSize::U8)),
        Register::R15L => Some((Gpr::R15, MemSize::U8)),
        _ => None,
    }
}

pub(super) fn extract_imm(insn: &Instruction, op_idx: u32, width: RegWidth) -> Option<u64> {
    let raw = match insn.op_kind(op_idx) {
        OpKind::Immediate8 => insn.immediate8() as u64,
        OpKind::Immediate8_2nd => insn.immediate8_2nd() as u64,
        OpKind::Immediate8to16 => insn.immediate8to16() as i64 as u64,
        OpKind::Immediate8to32 => insn.immediate8to32() as i64 as u64,
        OpKind::Immediate8to64 => insn.immediate8to64() as u64,
        OpKind::Immediate16 => insn.immediate16() as u64,
        OpKind::Immediate32 => insn.immediate32() as u64,
        OpKind::Immediate32to64 => insn.immediate32to64() as u64,
        OpKind::Immediate64 => insn.immediate64(),
        _ => return None,
    };
    Some(match width {
        RegWidth::W64 => raw,
        RegWidth::W32 => (raw as u32) as u64,
    })
}

pub(super) fn extract_mem(insn: &Instruction, offset: usize, text: &str) -> Result<MemAddr, Diagnostic> {
    if insn.is_ip_rel_memory_operand() || insn.segment_prefix() != Register::None {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "RIP-relative and segment-prefixed memory operands are forbidden",
            Some("base + [index * scale] + disp addressing using 64-bit GPRs".into()),
            Some(text.into()),
            Some("address memory through a contract pointer register"),
        ));
    }
    if insn.is_broadcast() {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "EVEX embedded memory broadcast operands are not yet whitelisted; use explicit `vbroadcastss`",
            None,
            Some(text.into()),
            Some("broadcast scalar float explicitly using `vbroadcastss`"),
        ));
    }
    let Some(base) = reg_to_gpr64(insn.memory_base()) else {
        return Err(Diagnostic::at_insn(
            DiagCode::InvalidPointerBase,
            offset,
            text,
            "memory operand must have a 64-bit GPR base register",
            Some("64-bit GPR base register".into()),
            Some(format!("{:?}", insn.memory_base())),
            Some("supply a contract region pointer as the memory base"),
        ));
    };
    let index = if insn.memory_index() == Register::None {
        None
    } else {
        let Some(idx_gpr) = reg_to_gpr64(insn.memory_index()) else {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                text,
                "memory index register must be a 64-bit GPR",
                Some("64-bit GPR index register".into()),
                Some(format!("{:?}", insn.memory_index())),
                Some("use a 64-bit index register"),
            ));
        };
        let scale = insn.memory_index_scale() as u64;
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                text,
                format!("invalid memory index scale {scale}"),
                None,
                None,
                None,
            ));
        }
        Some((idx_gpr, scale))
    };
    let disp = insn.memory_displacement64() as i64;
    Ok(MemAddr { base, index, disp })
}

pub(super) fn reject_rsp_write(dst: Gpr, offset: usize, text: &str) -> Result<(), Diagnostic> {
    if dst == Gpr::Rsp {
        return Err(Diagnostic::at_insn(
            DiagCode::StackMutationForbidden,
            offset,
            text,
            "modifying RSP is forbidden in v0.2 leaf-function policy",
            Some("RSP unchanged throughout function".into()),
            Some(text.into()),
            Some("avoid stack frame allocations or register spills in leaf kernels"),
        ));
    }
    Ok(())
}

pub(super) fn require_feature(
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
            format!("instruction `{text}` requires CPU feature {feat}, which is not declared in contract.required_features"),
            Some(format!("contract.required_features includes {feat:?}")),
            Some(format!("{:?}", contract.required_features)),
            Some("add the required CpuFeature to contract.required_features or replace the instruction"),
        ));
    }
    Ok(())
}

/// Independent second-layer CPUID feature cross-check against `iced-x86`'s official Intel/AMD
/// `cpuid_features()` metadata table. Even if a whitelist branch overlooks an EVEX/VEX feature
/// requirement, this fail-closed gate rejects any instruction whose hardware CPUID bit is not
/// declared in `contract.required_features`.
pub(super) fn verify_cpuid_features(
    insn: &Instruction,
    contract: &Contract,
    offset: usize,
    text: &str,
) -> Result<(), Diagnostic> {
    for &feat in insn.cpuid_features() {
        match feat {
            // Baseline x86-64 architectural features guaranteed on every 64-bit x86-64 CPU.
            CpuidFeature::INTEL8086
            | CpuidFeature::INTEL186
            | CpuidFeature::INTEL286
            | CpuidFeature::INTEL386
            | CpuidFeature::INTEL486
            | CpuidFeature::CMOV
            | CpuidFeature::X64
            | CpuidFeature::SSE
            | CpuidFeature::SSE2
            | CpuidFeature::MULTIBYTENOP
            | CpuidFeature::FXSR => {}
            CpuidFeature::POPCNT => {
                require_feature(contract, CpuFeature::Popcnt, offset, text)?;
            }
            CpuidFeature::BMI1 => {
                require_feature(contract, CpuFeature::Bmi1, offset, text)?;
            }
            CpuidFeature::LZCNT => {
                require_feature(contract, CpuFeature::Lzcnt, offset, text)?;
            }
            CpuidFeature::F16C => {
                require_feature(contract, CpuFeature::F16c, offset, text)?;
            }
            CpuidFeature::AVX => {
                if !contract.has_feature(CpuFeature::Avx2)
                    && !contract.has_feature(CpuFeature::Avx512F)
                {
                    return Err(Diagnostic::at_insn(
                        DiagCode::MissingCpuFeature,
                        offset,
                        text,
                        format!("CPUID cross-check: `{text}` requires AVX (Avx2 or Avx512F)"),
                        Some("Avx2 or Avx512F".into()),
                        Some(format!("{:?}", contract.required_features)),
                        Some("declare Avx2 or Avx512F in contract.required_features"),
                    ));
                }
            }
            CpuidFeature::AVX2 => {
                require_feature(contract, CpuFeature::Avx2, offset, text)?;
            }
            CpuidFeature::FMA => {
                require_feature(contract, CpuFeature::Fma, offset, text)?;
            }
            CpuidFeature::AVX512F => {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
            }
            CpuidFeature::AVX512BW => {
                require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
            }
            CpuidFeature::AVX512DQ => {
                require_feature(contract, CpuFeature::Avx512Dq, offset, text)?;
            }
            CpuidFeature::AVX512VL => {
                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
            }
            other => {
                return Err(Diagnostic::at_insn(
                    DiagCode::MissingCpuFeature,
                    offset,
                    text,
                    format!(
                        "CPUID cross-check rejected `{text}`: undeclared hardware feature {other:?}"
                    ),
                    Some("contract-declared baseline/AVX2/FMA/AVX-512/POPCNT features".into()),
                    Some(format!("{other:?}")),
                    Some("replace instruction with a whitelisted contract-gated alternative"),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn require_vec_features(
    insn: &Instruction,
    contract: &Contract,
    w: VecWidth,
    regs: &[u8],
    is_scalar_evex: bool,
    offset: usize,
    text: &str,
) -> Result<(), Diagnostic> {
    let uses_hi_vec = regs.iter().any(|&r| r >= 16);
    let is_evex = insn.encoding() == EncodingKind::EVEX;
    if is_evex || w == VecWidth::W512 || uses_hi_vec {
        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
        if w != VecWidth::W512 && !is_scalar_evex {
            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
        }
        return Ok(());
    }
    if insn.encoding() == EncodingKind::VEX {
        require_feature(contract, CpuFeature::Avx2, offset, text)?;
        return Ok(());
    }
    Err(Diagnostic::at_insn(
        DiagCode::ForbiddenInsn,
        offset,
        text,
        format!(
            "SIMD instruction `{text}` uses unsupported {:?} encoding (expected VEX or EVEX)",
            insn.encoding()
        ),
        Some("VEX or EVEX SIMD encoding".into()),
        Some(format!("{:?}", insn.encoding())),
        Some("emit VEX (AVX2) or EVEX (AVX-512) vector instructions"),
    ))
}

pub(super) fn reject_opmask_if_unexpected(insn: &Instruction, offset: usize, text: &str) -> Result<(), Diagnostic> {
    if insn.op_mask() != Register::None || insn.zeroing_masking() {
        return Err(Diagnostic::at_insn(
            DiagCode::ForbiddenInsn,
            offset,
            text,
            "EVEX opmasking is only permitted on whitelisted masked compare instructions",
            None,
            Some(text.into()),
            Some("remove opmask decorator from this instruction"),
        ));
    }
    Ok(())
}

pub(super) fn mnemonic_to_jcc(m: Mnemonic) -> Option<Cond> {
    match m {
        Mnemonic::Je => Some(Cond::E),
        Mnemonic::Jne => Some(Cond::Ne),
        Mnemonic::Jb => Some(Cond::B),
        Mnemonic::Jbe => Some(Cond::Be),
        Mnemonic::Ja => Some(Cond::A),
        Mnemonic::Jae => Some(Cond::Ae),
        Mnemonic::Jl => Some(Cond::L),
        Mnemonic::Jle => Some(Cond::Le),
        Mnemonic::Jg => Some(Cond::G),
        Mnemonic::Jge => Some(Cond::Ge),
        Mnemonic::Jo => Some(Cond::O),
        Mnemonic::Jno => Some(Cond::No),
        _ => None,
    }
}

pub(super) fn mnemonic_to_cmov(m: Mnemonic) -> Option<Cond> {
    match m {
        Mnemonic::Cmove => Some(Cond::E),
        Mnemonic::Cmovne => Some(Cond::Ne),
        Mnemonic::Cmovb => Some(Cond::B),
        Mnemonic::Cmovbe => Some(Cond::Be),
        Mnemonic::Cmova => Some(Cond::A),
        Mnemonic::Cmovae => Some(Cond::Ae),
        Mnemonic::Cmovl => Some(Cond::L),
        Mnemonic::Cmovle => Some(Cond::Le),
        Mnemonic::Cmovg => Some(Cond::G),
        Mnemonic::Cmovge => Some(Cond::Ge),
        Mnemonic::Cmovo => Some(Cond::O),
        Mnemonic::Cmovno => Some(Cond::No),
        Mnemonic::Cmovs => Some(Cond::S),
        Mnemonic::Cmovns => Some(Cond::Ns),
        _ => None,
    }
}


/// Decode final raw machine bytes, enforce the strict ISA whitelist + CPU feature gating,
/// validate CFI targets, and check that every back-edge targets a declared `LoopInvariant`.
pub fn decode_and_check_cfi(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
) -> Result<DecodedProgram, Diagnostic> {
    if code.is_empty() {
        return Err(Diagnostic::simple(
            DiagCode::EmptyCode,
            "machine-code buffer is empty",
            Some("emit at least one instruction terminating in `ret`"),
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

    let mut decoder = Decoder::with_ip(64, &code[..code_end], 0, DecoderOptions::NONE);
    let mut insns = Vec::new();
    let mut offset_to_idx = BTreeMap::new();

    while decoder.can_decode() {
        let insn = decoder.decode();
        let offset = insn.ip() as usize;
        let len = insn.len();
        if offset + len > code_end {
            return Err(Diagnostic::at_insn(
                DiagCode::DecodeError,
                offset,
                format_insn(&insn),
                "truncated instruction at end of executable code section",
                None,
                None,
                Some("ensure machine bytes end on an exact instruction boundary before .rodata"),
            ));
        }
        let text = format_insn(&insn);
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
        // Cross-decode in AMD64 mode so Intel64 vs AMD64 prefix/operand-size divergences
        // (e.g. AMD64 `0x66` near-branch 16-bit RIP truncation, AUD-01) are structurally impossible.
        let mut amd_decoder =
            Decoder::with_ip(64, &code[offset..code_end], offset as u64, DecoderOptions::AMD);
        let amd_insn = amd_decoder.decode();
        if amd_insn.len() != len || amd_insn != insn {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                text,
                "instruction decoding diverges between Intel64 and AMD64 semantics",
                Some("canonical instruction identical under Intel64 and AMD64".into()),
                Some(format!(
                    "intel=({:?}, len={}) vs amd=({:?}, len={})",
                    insn.code(),
                    len,
                    amd_insn.code(),
                    amd_insn.len()
                )),
                Some("remove redundant or operand-size-override prefixes"),
            ));
        }
        // Strict canonical x86-64 prefix validator (kproof-policy-v0.15.0):
        // Walk ALL leading prefix bytes INCLUDING REX (0x40..=0x4F) so a leading REX can never
        // hide 0x67, redundant/conflicting prefixes (F2+F3), or illegal REX+VEX/EVEX (#UD on Intel64).
        let raw_insn = &code[offset..offset + len];
        let mut p_idx = 0usize;
        let mut seen_66 = false;
        let mut seen_f3 = false;
        let mut seen_rex = false;
        while p_idx < raw_insn.len() {
            let b = raw_insn[p_idx];
            match b {
                0x67 => {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        &text,
                        "0x67 address-size override prefix is forbidden in kproof-policy-v0.15.0",
                        Some("canonical 64-bit encoding without 0x67 prefix".into()),
                        Some(text.clone()),
                        Some("remove redundant 0x67 address-size override prefix"),
                    ));
                }
                0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0xF0 | 0xF2 => {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        &text,
                        format!("forbidden legacy prefix 0x{b:02X} (segment/LOCK/REPNE)"),
                        Some("canonical encoding without segment/LOCK/REPNE prefixes".into()),
                        Some(text.clone()),
                        Some("remove forbidden legacy prefixes"),
                    ));
                }
                0x66 => {
                    if seen_66 || seen_rex {
                        return Err(Diagnostic::at_insn(
                            DiagCode::ForbiddenInsn,
                            offset,
                            &text,
                            "redundant or post-REX 0x66 prefix is forbidden",
                            Some("at most one 0x66 prefix strictly before any REX prefix".into()),
                            Some(text.clone()),
                            Some("use canonical x86-64 prefix ordering without duplicate 0x66"),
                        ));
                    }
                    seen_66 = true;
                    p_idx += 1;
                }
                0xF3 => {
                    if seen_f3 || seen_rex {
                        return Err(Diagnostic::at_insn(
                            DiagCode::ForbiddenInsn,
                            offset,
                            &text,
                            "redundant or post-REX 0xF3 prefix is forbidden",
                            Some("at most one mandatory 0xF3 prefix strictly before any REX prefix".into()),
                            Some(text.clone()),
                            Some("use canonical x86-64 prefix ordering without duplicate 0xF3"),
                        ));
                    }
                    seen_f3 = true;
                    p_idx += 1;
                }
                0x40..=0x4F => {
                    if seen_rex {
                        return Err(Diagnostic::at_insn(
                            DiagCode::ForbiddenInsn,
                            offset,
                            &text,
                            "duplicate REX prefix is forbidden",
                            Some("at most one REX prefix immediately before the opcode".into()),
                            Some(text.clone()),
                            Some("remove redundant REX prefixes"),
                        ));
                    }
                    seen_rex = true;
                    p_idx += 1;
                }
                _ => break,
            }
        }
        if seen_66 && seen_f3 {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "conflicting 0x66 and 0xF3 prefixes are forbidden",
                Some("canonical encoding without conflicting legacy prefixes".into()),
                Some(text.clone()),
                Some("remove redundant legacy prefixes"),
            ));
        }
        if p_idx < raw_insn.len() && matches!(raw_insn[p_idx], 0xC4 | 0xC5 | 0x62) && p_idx > 0 {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "legacy or REX prefix preceding VEX/EVEX encoding is forbidden (Intel SDM #UD)",
                Some("unprefixed canonical VEX/EVEX instruction".into()),
                Some(text.clone()),
                Some("remove all legacy/REX prefixes before VEX/EVEX bytes"),
            ));
        }
        if seen_f3
            && !matches!(
                insn.mnemonic(),
                iced_x86::Mnemonic::Popcnt | iced_x86::Mnemonic::Tzcnt | iced_x86::Mnemonic::Lzcnt
            )
        {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "0xF3 prefix is only permitted as mandatory prefix on popcnt/tzcnt/lzcnt",
                Some("canonical encoding without 0xF3 prefix".into()),
                Some(text.clone()),
                Some("remove extraneous 0xF3 prefix"),
            ));
        }
        if seen_66 {
            let allowed_66 = (insn.mnemonic() == iced_x86::Mnemonic::Nop && !seen_rex)
                || (insn.mnemonic() == iced_x86::Mnemonic::Mov
                    && insn.op0_kind() == iced_x86::OpKind::Memory
                    && insn.op1_kind() == iced_x86::OpKind::Register
                    && matches!(reg_to_store_src(insn.op1_register()), Some((_, MemSize::U16))));
            if !allowed_66 {
                return Err(Diagnostic::at_insn(
                    DiagCode::ForbiddenInsn,
                    offset,
                    &text,
                    "0x66 operand-size override prefix is only permitted on canonical 16-bit nop and 16-bit memory stores",
                    Some("canonical encoding without redundant or conflicting 0x66 prefix".into()),
                    Some(text.clone()),
                    Some("remove extraneous 0x66 prefix (especially before REX.W, push/pop, bswap, or prefetch)"),
                ));
            }
        }
        let op = scalar::classify_insn(&insn, offset, &text, contract, code_end, code.len())?;
        // Strict canonical VEX/vzeroupper checks (eliminates Intel #UD VEX.B=0 opmask forms,
        // QEMU/emulator SIGILL VEX.L=1 scalar XMM forms, and non-canonical C5 78 77 vzeroupper).
        if matches!(op, SafeOp::Vzeroupper) && raw_insn != [0xC5, 0xF8, 0x77] {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "non-canonical vzeroupper byte sequence is forbidden",
                Some("canonical 3-byte VEX2 `vzeroupper` (C5 F8 77)".into()),
                Some(format!("{raw_insn:02x?}")),
                Some("emit exact canonical C5 F8 77 for vzeroupper"),
            ));
        }
        if raw_insn.len() >= 4
            && raw_insn[0] == 0xC4
            && matches!(
                op,
                SafeOp::MaskAlu { .. } | SafeOp::MaskNot { .. } | SafeOp::MaskToGpr { .. }
            )
            && (raw_insn[1] & 0x60) != 0x60
        {
            return Err(Diagnostic::at_insn(
                DiagCode::ForbiddenInsn,
                offset,
                &text,
                "non-canonical VEX.B=0 or VEX.X=0 on opmask register operand is forbidden (GNU objdump (bad) / Intel #UD)",
                Some("canonical VEX3 with VEX.B=1 and VEX.X=1 for k0..k7".into()),
                Some(format!("{raw_insn:02x?}")),
                Some("use canonical opmask encoding with VEX.B=1 and VEX.X=1"),
            ));
        }
        if insn.encoding() == iced_x86::EncodingKind::VEX {
            let is_scalar_xmm = matches!(
                insn.mnemonic(),
                iced_x86::Mnemonic::Vaddss
                    | iced_x86::Mnemonic::Vaddsd
                    | iced_x86::Mnemonic::Vsubss
                    | iced_x86::Mnemonic::Vsubsd
                    | iced_x86::Mnemonic::Vmulss
                    | iced_x86::Mnemonic::Vmulsd
                    | iced_x86::Mnemonic::Vdivss
                    | iced_x86::Mnemonic::Vdivsd
                    | iced_x86::Mnemonic::Vminss
                    | iced_x86::Mnemonic::Vminsd
                    | iced_x86::Mnemonic::Vmaxss
                    | iced_x86::Mnemonic::Vmaxsd
                    | iced_x86::Mnemonic::Vsqrtss
                    | iced_x86::Mnemonic::Vsqrtsd
                    | iced_x86::Mnemonic::Vcvtsd2ss
                    | iced_x86::Mnemonic::Vcvtss2sd
                    | iced_x86::Mnemonic::Vmovss
                    | iced_x86::Mnemonic::Vmovsd
                    | iced_x86::Mnemonic::Vroundss
                    | iced_x86::Mnemonic::Vroundsd
                    | iced_x86::Mnemonic::Vfmadd231ss
                    | iced_x86::Mnemonic::Vfmadd231sd
                    | iced_x86::Mnemonic::Vfmsub231sd
                    | iced_x86::Mnemonic::Vfnmadd231sd
            );
            if is_scalar_xmm {
                let vex_l_set = match raw_insn.first().copied() {
                    Some(0xC5) => raw_insn.get(1).is_some_and(|&b| (b & 0x04) != 0),
                    Some(0xC4) => raw_insn.get(2).is_some_and(|&b| (b & 0x04) != 0),
                    _ => false,
                };
                if vex_l_set {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        &text,
                        "non-canonical VEX.L=1 on scalar XMM instruction is forbidden (triggers SIGILL on strict x86-64 emulators)",
                        Some("canonical VEX.L=0 scalar XMM encoding".into()),
                        Some(format!("{raw_insn:02x?}")),
                        Some("encode scalar AVX instructions with VEX.L=0"),
                    ));
                }
            }
        }
        verify_cpuid_features(&insn, contract, offset, &text)?;
        let idx = insns.len();
        offset_to_idx.insert(offset, idx);
        insns.push(DecodedInsn {
            offset,
            len,
            next_offset: offset + len,
            text,
            op,
        });
    }

    let mut back_edge_targets = BTreeSet::new();
    for di in &insns {
        let target_opt = match di.op {
            SafeOp::Jmp { target } | SafeOp::Jcc { target, .. } => Some(target),
            _ => None,
        };
        if let Some(target) = target_opt {
            if target >= code_end {
                return Err(Diagnostic::at_insn(
                    DiagCode::JumpOutOfBounds,
                    di.offset,
                    &di.text,
                    format!(
                        "branch target 0x{target:x} is outside executable code bounds [0x0, 0x{:x})",
                        code_end
                    ),
                    Some(format!("target in [0x0, 0x{:x})", code_end)),
                    Some(format!("0x{target:x}")),
                    Some("ensure all branches target labels within the executable code section"),
                ));
            }
            if !offset_to_idx.contains_key(&target) {
                return Err(Diagnostic::at_insn(
                    DiagCode::MidInsnJump,
                    di.offset,
                    &di.text,
                    format!(
                        "branch target 0x{target:x} lands in the middle of a multi-byte instruction"
                    ),
                    Some("exact decoded instruction boundary".into()),
                    Some(format!("0x{target:x}")),
                    Some("only jump to valid instruction/block start offsets"),
                ));
            }
            if target <= di.offset {
                back_edge_targets.insert(target);
                if !proof_map.loop_invariants.contains_key(&target) {
                    return Err(Diagnostic::at_insn(
                        DiagCode::MissingLoopInvariant,
                        di.offset,
                        &di.text,
                        format!(
                            "back-edge branch to 0x{target:x} has no LoopInvariant in ProofMap"
                        ),
                        Some(format!("LoopInvariant declared at byte offset 0x{target:x}")),
                        Some("none".into()),
                        Some("attach a LoopInvariant (and optional LoopVariant) to the loop header block"),
                    ));
                }
            }
        }
    }

    for &inv_off in proof_map.loop_invariants.keys() {
        if !offset_to_idx.contains_key(&inv_off) {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!(
                    "ProofMap declares a LoopInvariant at 0x{inv_off:x}, which is not an instruction boundary"
                ),
                Some("align ProofMap offsets to exact loop-header instruction offsets"),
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
