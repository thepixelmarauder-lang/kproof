#![forbid(unsafe_code)]

use crate::ir::{KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
use iced_x86::code_asm::{
    byte_ptr, dword_ptr, ptr, qword_ptr, word_ptr, xmmword_ptr, ymmword_ptr, zmmword_ptr,
    AsmMemoryOperand, AsmRegister16, AsmRegister32, AsmRegister64, AsmRegister8, AsmRegisterK,
    AsmRegisterXmm, AsmRegisterYmm, AsmRegisterZmm, CodeAssembler, CodeLabel,
};
use iced_x86::{BlockEncoderOptions, IcedError};
use kproof_spec::{CandidateArtifact, Gpr, ProofMap};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
pub enum EncodeError {
    #[error("KASM module has no basic blocks")]
    EmptyModule,
    #[error("duplicate block label '{0}'")]
    DuplicateLabel(String),
    #[error("empty basic block '{0}'")]
    EmptyBlock(String),
    #[error("unknown jump target label '{0}'")]
    UnknownLabel(String),
    #[error("invalid memory index scale {0} (allowed: 1, 2, 4, 8)")]
    InvalidScale(u8),
    #[error("RSP cannot be used as a memory SIB index register")]
    InvalidIndexReg,
    #[error("invalid vector register index {0} (allowed: 0..=31)")]
    InvalidVecReg(u8),
    #[error("VEX-only instruction requires vector register 0..=15, got {0}")]
    VexVecRegOutOfRange(u8),
    #[error("invalid opmask register index {0} (allowed: 0..=7)")]
    InvalidMaskReg(u8),
    #[error("opmask register k0 cannot be used as a predicate mask for this instruction")]
    ZeroMaskForbidden,
    #[error("unsupported vector width for instruction")]
    UnsupportedVecWidth,
    #[error("unsupported conditional jump condition '{0:?}' (not in verified policy)")]
    UnsupportedJumpCond(KasmCond),
    #[error("x86-64 KASM encoder does not support target architecture {0:?}")]
    UnsupportedArch(kproof_spec::Arch),
    #[error("x86-64 assembler error: {0}")]
    Iced(#[from] IcedError),
}

fn reg64(g: Gpr) -> AsmRegister64 {
    use iced_x86::code_asm::*;
    match g {
        Gpr::Rax => rax,
        Gpr::Rcx => rcx,
        Gpr::Rdx => rdx,
        Gpr::Rbx => rbx,
        Gpr::Rsp => rsp,
        Gpr::Rbp => rbp,
        Gpr::Rsi => rsi,
        Gpr::Rdi => rdi,
        Gpr::R8 => r8,
        Gpr::R9 => r9,
        Gpr::R10 => r10,
        Gpr::R11 => r11,
        Gpr::R12 => r12,
        Gpr::R13 => r13,
        Gpr::R14 => r14,
        Gpr::R15 => r15,
        other => panic!("non-x86-64 register {other} passed to x86-64 KASM encoder"),
    }
}

fn reg32(g: Gpr) -> AsmRegister32 {
    use iced_x86::code_asm::*;
    match g {
        Gpr::Rax => eax,
        Gpr::Rcx => ecx,
        Gpr::Rdx => edx,
        Gpr::Rbx => ebx,
        Gpr::Rsp => esp,
        Gpr::Rbp => ebp,
        Gpr::Rsi => esi,
        Gpr::Rdi => edi,
        Gpr::R8 => r8d,
        Gpr::R9 => r9d,
        Gpr::R10 => r10d,
        Gpr::R11 => r11d,
        Gpr::R12 => r12d,
        Gpr::R13 => r13d,
        Gpr::R14 => r14d,
        Gpr::R15 => r15d,
        other => panic!("non-x86-64 register {other} passed to x86-64 KASM encoder"),
    }
}

fn reg16(g: Gpr) -> AsmRegister16 {
    use iced_x86::code_asm::*;
    match g {
        Gpr::Rax => ax,
        Gpr::Rcx => cx,
        Gpr::Rdx => dx,
        Gpr::Rbx => bx,
        Gpr::Rsp => sp,
        Gpr::Rbp => bp,
        Gpr::Rsi => si,
        Gpr::Rdi => di,
        Gpr::R8 => r8w,
        Gpr::R9 => r9w,
        Gpr::R10 => r10w,
        Gpr::R11 => r11w,
        Gpr::R12 => r12w,
        Gpr::R13 => r13w,
        Gpr::R14 => r14w,
        Gpr::R15 => r15w,
        other => panic!("non-x86-64 register {other} passed to x86-64 KASM encoder"),
    }
}

fn reg8(g: Gpr) -> AsmRegister8 {
    use iced_x86::code_asm::*;
    match g {
        Gpr::Rax => al,
        Gpr::Rcx => cl,
        Gpr::Rdx => dl,
        Gpr::Rbx => bl,
        Gpr::Rsp => spl,
        Gpr::Rbp => bpl,
        Gpr::Rsi => sil,
        Gpr::Rdi => dil,
        Gpr::R8 => r8b,
        Gpr::R9 => r9b,
        Gpr::R10 => r10b,
        Gpr::R11 => r11b,
        Gpr::R12 => r12b,
        Gpr::R13 => r13b,
        Gpr::R14 => r14b,
        Gpr::R15 => r15b,
        other => panic!("non-x86-64 register {other} passed to x86-64 KASM encoder"),
    }
}

fn xmm_reg(i: u8) -> Result<AsmRegisterXmm, EncodeError> {
    use iced_x86::code_asm::*;
    Ok(match i {
        0 => xmm0, 1 => xmm1, 2 => xmm2, 3 => xmm3,
        4 => xmm4, 5 => xmm5, 6 => xmm6, 7 => xmm7,
        8 => xmm8, 9 => xmm9, 10 => xmm10, 11 => xmm11,
        12 => xmm12, 13 => xmm13, 14 => xmm14, 15 => xmm15,
        16 => xmm16, 17 => xmm17, 18 => xmm18, 19 => xmm19,
        20 => xmm20, 21 => xmm21, 22 => xmm22, 23 => xmm23,
        24 => xmm24, 25 => xmm25, 26 => xmm26, 27 => xmm27,
        28 => xmm28, 29 => xmm29, 30 => xmm30, 31 => xmm31,
        _ => return Err(EncodeError::InvalidVecReg(i)),
    })
}

fn ymm_reg(i: u8) -> Result<AsmRegisterYmm, EncodeError> {
    use iced_x86::code_asm::*;
    Ok(match i {
        0 => ymm0, 1 => ymm1, 2 => ymm2, 3 => ymm3,
        4 => ymm4, 5 => ymm5, 6 => ymm6, 7 => ymm7,
        8 => ymm8, 9 => ymm9, 10 => ymm10, 11 => ymm11,
        12 => ymm12, 13 => ymm13, 14 => ymm14, 15 => ymm15,
        16 => ymm16, 17 => ymm17, 18 => ymm18, 19 => ymm19,
        20 => ymm20, 21 => ymm21, 22 => ymm22, 23 => ymm23,
        24 => ymm24, 25 => ymm25, 26 => ymm26, 27 => ymm27,
        28 => ymm28, 29 => ymm29, 30 => ymm30, 31 => ymm31,
        _ => return Err(EncodeError::InvalidVecReg(i)),
    })
}

fn zmm_reg(i: u8) -> Result<AsmRegisterZmm, EncodeError> {
    use iced_x86::code_asm::*;
    Ok(match i {
        0 => zmm0, 1 => zmm1, 2 => zmm2, 3 => zmm3,
        4 => zmm4, 5 => zmm5, 6 => zmm6, 7 => zmm7,
        8 => zmm8, 9 => zmm9, 10 => zmm10, 11 => zmm11,
        12 => zmm12, 13 => zmm13, 14 => zmm14, 15 => zmm15,
        16 => zmm16, 17 => zmm17, 18 => zmm18, 19 => zmm19,
        20 => zmm20, 21 => zmm21, 22 => zmm22, 23 => zmm23,
        24 => zmm24, 25 => zmm25, 26 => zmm26, 27 => zmm27,
        28 => zmm28, 29 => zmm29, 30 => zmm30, 31 => zmm31,
        _ => return Err(EncodeError::InvalidVecReg(i)),
    })
}

fn k_reg(i: u8) -> Result<AsmRegisterK, EncodeError> {
    use iced_x86::code_asm::*;
    Ok(match i {
        0 => k0, 1 => k1, 2 => k2, 3 => k3,
        4 => k4, 5 => k5, 6 => k6, 7 => k7,
        _ => return Err(EncodeError::InvalidMaskReg(i)),
    })
}

fn apply_merge_mask(dst: AsmRegisterK, merge_k: Option<u8>) -> Result<AsmRegisterK, EncodeError> {
    match merge_k {
        None => Ok(dst),
        Some(0) => Err(EncodeError::ZeroMaskForbidden),
        Some(1) => Ok(dst.k1()),
        Some(2) => Ok(dst.k2()),
        Some(3) => Ok(dst.k3()),
        Some(4) => Ok(dst.k4()),
        Some(5) => Ok(dst.k5()),
        Some(6) => Ok(dst.k6()),
        Some(7) => Ok(dst.k7()),
        Some(x) => Err(EncodeError::InvalidMaskReg(x)),
    }
}

fn apply_mem_mask(m: AsmMemoryOperand, mask_k: u8) -> Result<AsmMemoryOperand, EncodeError> {
    match mask_k {
        0 => Err(EncodeError::ZeroMaskForbidden),
        1 => Ok(m.k1()),
        2 => Ok(m.k2()),
        3 => Ok(m.k3()),
        4 => Ok(m.k4()),
        5 => Ok(m.k5()),
        6 => Ok(m.k6()),
        7 => Ok(m.k7()),
        x => Err(EncodeError::InvalidMaskReg(x)),
    }
}

fn apply_xmm_mask(r: AsmRegisterXmm, mask_k: u8, z: bool) -> Result<AsmRegisterXmm, EncodeError> {
    let r = match mask_k {
        0 => return Err(EncodeError::ZeroMaskForbidden),
        1 => r.k1(),
        2 => r.k2(),
        3 => r.k3(),
        4 => r.k4(),
        5 => r.k5(),
        6 => r.k6(),
        7 => r.k7(),
        x => return Err(EncodeError::InvalidMaskReg(x)),
    };
    Ok(if z { r.z() } else { r })
}

fn apply_ymm_mask(r: AsmRegisterYmm, mask_k: u8, z: bool) -> Result<AsmRegisterYmm, EncodeError> {
    let r = match mask_k {
        0 => return Err(EncodeError::ZeroMaskForbidden),
        1 => r.k1(),
        2 => r.k2(),
        3 => r.k3(),
        4 => r.k4(),
        5 => r.k5(),
        6 => r.k6(),
        7 => r.k7(),
        x => return Err(EncodeError::InvalidMaskReg(x)),
    };
    Ok(if z { r.z() } else { r })
}

fn apply_zmm_mask(r: AsmRegisterZmm, mask_k: u8, z: bool) -> Result<AsmRegisterZmm, EncodeError> {
    let r = match mask_k {
        0 => return Err(EncodeError::ZeroMaskForbidden),
        1 => r.k1(),
        2 => r.k2(),
        3 => r.k3(),
        4 => r.k4(),
        5 => r.k5(),
        6 => r.k6(),
        7 => r.k7(),
        x => return Err(EncodeError::InvalidMaskReg(x)),
    };
    Ok(if z { r.z() } else { r })
}

fn build_mem(m: KasmMem) -> Result<AsmMemoryOperand, EncodeError> {
    let base = reg64(m.base);
    let op = match m.index {
        None => base + m.disp,
        Some((idx, scale)) => {
            if idx == Gpr::Rsp {
                return Err(EncodeError::InvalidIndexReg);
            }
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return Err(EncodeError::InvalidScale(scale));
            }
            base + reg64(idx) * (scale as i32) + m.disp
        }
    };
    Ok(op)
}

#[inline]
fn require_vex_regs(regs: &[u8]) -> Result<(), EncodeError> {
    for &r in regs {
        if r >= 32 {
            return Err(EncodeError::InvalidVecReg(r));
        }
        if r >= 16 {
            return Err(EncodeError::VexVecRegOutOfRange(r));
        }
    }
    Ok(())
}

#[inline]
fn maybe_evex<'a>(asm: &'a mut CodeAssembler, regs: &[u8]) -> &'a mut CodeAssembler {
    if regs.iter().any(|&r| r >= 16) {
        asm.evex()
    } else {
        asm
    }
}

/// Deterministic, untrusted encoder: lowers `KasmModule` to exact x86-64 bytes + offset-keyed `ProofMap`.
pub fn encode_kasm(module: &KasmModule) -> Result<(Vec<u8>, ProofMap), EncodeError> {
    let (bytes, proof, _) = encode_kasm_with_offsets(module)?;
    Ok((bytes, proof))
}

/// Like `encode_kasm`, also returning the exact machine-code byte offset for each `KasmInsn` in flat block order
/// (used by `SourceMap` to map verifier diagnostics back to `.kasm` source line numbers).
pub fn encode_kasm_with_offsets(
    module: &KasmModule,
) -> Result<(Vec<u8>, ProofMap, Vec<usize>), EncodeError> {
    let (bytes, proof, offsets, align_req) = encode_kasm_with_offsets_padded(module, 0)?;
    if align_req > 1 {
        if let Some(ro_off) = proof.rodata_offset {
            let rem = ro_off % align_req;
            if rem != 0 {
                let pad = align_req - rem;
                let (bytes2, proof2, offsets2, _) =
                    encode_kasm_with_offsets_padded(module, pad)?;
                return Ok((bytes2, proof2, offsets2));
            }
        }
    }
    Ok((bytes, proof, offsets))
}

fn encode_kasm_with_offsets_padded(
    module: &KasmModule,
    rodata_lead_pad: usize,
) -> Result<(Vec<u8>, ProofMap, Vec<usize>, usize), EncodeError> {
    if module.contract.arch() != kproof_spec::Arch::X86_64 {
        return Err(EncodeError::UnsupportedArch(module.contract.arch()));
    }
    if module.blocks.is_empty() {
        return Err(EncodeError::EmptyModule);
    }

    let mut asm = CodeAssembler::new(64)?;
    let mut labels: BTreeMap<String, CodeLabel> = BTreeMap::new();
    let mut asm_indices: Vec<usize> = Vec::new();
    let mut rodata_slots: BTreeMap<u32, CodeLabel> = BTreeMap::new();
    let mut rodata_order: Vec<(u32, CodeLabel)> = Vec::new();
    let mut rodata64_slots: BTreeMap<u64, CodeLabel> = BTreeMap::new();
    let mut rodata64_order: Vec<(u64, CodeLabel)> = Vec::new();

    for blk in &module.blocks {
        if blk.insns.is_empty() {
            return Err(EncodeError::EmptyBlock(blk.label.clone()));
        }
        if labels.contains_key(&blk.label) {
            return Err(EncodeError::DuplicateLabel(blk.label.clone()));
        }
        labels.insert(blk.label.clone(), asm.create_label());
    }

    for blk in &module.blocks {
        let mut lbl = labels[&blk.label];
        asm.set_label(&mut lbl)?;
        labels.insert(blk.label.clone(), lbl);

        for insn in &blk.insns {
            asm_indices.push(asm.instructions().len());
            match insn {
                KasmInsn::Nop => asm.nop()?,
                KasmInsn::Mov64 { dst, src } => asm.mov(reg64(*dst), reg64(*src))?,
                KasmInsn::Mov32 { dst, src } => asm.mov(reg32(*dst), reg32(*src))?,
                KasmInsn::MovImm64 { dst, imm } => asm.mov(reg64(*dst), *imm)?,
                KasmInsn::MovImm32 { dst, imm } => asm.mov(reg32(*dst), *imm)?,
                KasmInsn::XorZero { reg } => asm.xor(reg32(*reg), reg32(*reg))?,

                KasmInsn::LoadU8 { dst, mem } => {
                    asm.movzx(reg32(*dst), byte_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadU16 { dst, mem } => {
                    asm.movzx(reg32(*dst), word_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadU32 { dst, mem } => {
                    asm.mov(reg32(*dst), dword_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadU64 { dst, mem } => {
                    asm.mov(reg64(*dst), qword_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadI8 { dst, mem } => {
                    asm.movsx(reg64(*dst), byte_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadI16 { dst, mem } => {
                    asm.movsx(reg64(*dst), word_ptr(build_mem(*mem)?))?
                }
                KasmInsn::LoadI32 { dst, mem } => {
                    asm.movsxd(reg64(*dst), dword_ptr(build_mem(*mem)?))?
                }
                KasmInsn::Movsx8Reg { dst, src } => asm.movsx(reg64(*dst), reg8(*src))?,
                KasmInsn::Movsx16Reg { dst, src } => asm.movsx(reg64(*dst), reg16(*src))?,
                KasmInsn::MovsxdReg { dst, src } => asm.movsxd(reg64(*dst), reg32(*src))?,

                KasmInsn::StoreU8 { mem, src } => {
                    asm.mov(byte_ptr(build_mem(*mem)?), reg8(*src))?
                }
                KasmInsn::StoreU16 { mem, src } => {
                    asm.mov(word_ptr(build_mem(*mem)?), reg16(*src))?
                }
                KasmInsn::StoreU32 { mem, src } => {
                    asm.mov(dword_ptr(build_mem(*mem)?), reg32(*src))?
                }
                KasmInsn::StoreU64 { mem, src } => {
                    asm.mov(qword_ptr(build_mem(*mem)?), reg64(*src))?
                }

                KasmInsn::Add64 { dst, src } => asm.add(reg64(*dst), reg64(*src))?,
                KasmInsn::AddImm64 { dst, imm } => asm.add(reg64(*dst), *imm)?,
                KasmInsn::Add32 { dst, src } => asm.add(reg32(*dst), reg32(*src))?,
                KasmInsn::AddImm32 { dst, imm } => asm.add(reg32(*dst), *imm)?,

                KasmInsn::Sub64 { dst, src } => asm.sub(reg64(*dst), reg64(*src))?,
                KasmInsn::SubImm64 { dst, imm } => asm.sub(reg64(*dst), *imm)?,
                KasmInsn::Sub32 { dst, src } => asm.sub(reg32(*dst), reg32(*src))?,
                KasmInsn::SubImm32 { dst, imm } => asm.sub(reg32(*dst), *imm)?,
                KasmInsn::Adc64 { dst, src } => asm.adc(reg64(*dst), reg64(*src))?,
                KasmInsn::AdcImm64 { dst, imm } => asm.adc(reg64(*dst), *imm)?,
                KasmInsn::Sbb64 { dst, src } => asm.sbb(reg64(*dst), reg64(*src))?,
                KasmInsn::SbbImm64 { dst, imm } => asm.sbb(reg64(*dst), *imm)?,

                KasmInsn::And64 { dst, src } => asm.and(reg64(*dst), reg64(*src))?,
                KasmInsn::AndImm64 { dst, imm } => asm.and(reg64(*dst), *imm)?,
                KasmInsn::Or64 { dst, src } => asm.or(reg64(*dst), reg64(*src))?,
                KasmInsn::Xor64 { dst, src } => asm.xor(reg64(*dst), reg64(*src))?,

                KasmInsn::Imul64 { dst, src } => asm.imul_2(reg64(*dst), reg64(*src))?,
                KasmInsn::ImulImm64 { dst, src, imm } => {
                    asm.imul_3(reg64(*dst), reg64(*src), *imm)?
                }

                KasmInsn::ShlImm64 { dst, count } => asm.shl(reg64(*dst), *count as i32)?,
                KasmInsn::ShrImm64 { dst, count } => asm.shr(reg64(*dst), *count as i32)?,
                KasmInsn::SarImm64 { dst, count } => asm.sar(reg64(*dst), *count as i32)?,
                KasmInsn::RolImm64 { dst, count } => asm.rol(reg64(*dst), *count as i32)?,
                KasmInsn::RorImm64 { dst, count } => asm.ror(reg64(*dst), *count as i32)?,

                KasmInsn::Inc64 { dst } => asm.inc(reg64(*dst))?,
                KasmInsn::Dec64 { dst } => asm.dec(reg64(*dst))?,
                KasmInsn::Neg64 { dst } => asm.neg(reg64(*dst))?,
                KasmInsn::Not64 { dst } => asm.not(reg64(*dst))?,
                KasmInsn::Popcnt32 { dst, src } => asm.popcnt(reg32(*dst), reg32(*src))?,
                KasmInsn::Popcnt64 { dst, src } => asm.popcnt(reg64(*dst), reg64(*src))?,
                KasmInsn::Tzcnt32 { dst, src } => asm.tzcnt(reg32(*dst), reg32(*src))?,
                KasmInsn::Tzcnt64 { dst, src } => asm.tzcnt(reg64(*dst), reg64(*src))?,
                KasmInsn::Lzcnt32 { dst, src } => asm.lzcnt(reg32(*dst), reg32(*src))?,
                KasmInsn::Lzcnt64 { dst, src } => asm.lzcnt(reg64(*dst), reg64(*src))?,
                KasmInsn::Blsr32 { dst, src } => asm.blsr(reg32(*dst), reg32(*src))?,
                KasmInsn::Blsr64 { dst, src } => asm.blsr(reg64(*dst), reg64(*src))?,
                KasmInsn::Bswap32 { dst } => asm.bswap(reg32(*dst))?,
                KasmInsn::Bswap64 { dst } => asm.bswap(reg64(*dst))?,

                KasmInsn::Lea64 { dst, mem } => asm.lea(reg64(*dst), ptr(build_mem(*mem)?))?,

                KasmInsn::Cmp64 { lhs, rhs } => asm.cmp(reg64(*lhs), reg64(*rhs))?,
                KasmInsn::CmpImm64 { lhs, imm } => asm.cmp(reg64(*lhs), *imm)?,
                KasmInsn::Test64 { lhs, rhs } => asm.test(reg64(*lhs), reg64(*rhs))?,

                KasmInsn::Cmov64 { cond, dst, src } => {
                    let (d, s) = (reg64(*dst), reg64(*src));
                    match cond {
                        KasmCond::E => asm.cmove(d, s)?,
                        KasmCond::Ne => asm.cmovne(d, s)?,
                        KasmCond::B => asm.cmovb(d, s)?,
                        KasmCond::Be => asm.cmovbe(d, s)?,
                        KasmCond::A => asm.cmova(d, s)?,
                        KasmCond::Ae => asm.cmovae(d, s)?,
                        KasmCond::L => asm.cmovl(d, s)?,
                        KasmCond::Le => asm.cmovle(d, s)?,
                        KasmCond::G => asm.cmovg(d, s)?,
                        KasmCond::Ge => asm.cmovge(d, s)?,
                        KasmCond::O => asm.cmovo(d, s)?,
                        KasmCond::No => asm.cmovno(d, s)?,
                        KasmCond::S => asm.cmovs(d, s)?,
                        KasmCond::Ns => asm.cmovns(d, s)?,
                    }
                }
                KasmInsn::Push64 { reg } => asm.push(reg64(*reg))?,
                KasmInsn::Pop64 { reg } => asm.pop(reg64(*reg))?,

                // --- SIMD / AVX2 / FMA / AVX-512 ---
                KasmInsn::Vzeroupper => asm.vzeroupper()?,
                KasmInsn::Sfence => asm.sfence()?,
                KasmInsn::PrefetchT0 { mem } => asm.prefetcht0(byte_ptr(build_mem(*mem)?))?,
                KasmInsn::PrefetchNta { mem } => asm.prefetchnta(byte_ptr(build_mem(*mem)?))?,
                KasmInsn::VecZero { width, dst } => match width {
                    KasmVecWidth::W128 => {
                        let r = xmm_reg(*dst)?;
                        if *dst >= 16 {
                            asm.vpxord(r, r, r)?;
                        } else {
                            asm.vpxor(r, r, r)?;
                        }
                    }
                    KasmVecWidth::W256 => {
                        let r = ymm_reg(*dst)?;
                        if *dst >= 16 {
                            asm.vpxord(r, r, r)?;
                        } else {
                            asm.vpxor(r, r, r)?;
                        }
                    }
                    KasmVecWidth::W512 => {
                        let r = zmm_reg(*dst)?;
                        asm.vpxord(r, r, r)?;
                    }
                },

                KasmInsn::VmovupsLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vmovups(xmm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vmovups(ymm_reg(*dst)?, ymmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vmovups(zmm_reg(*dst)?, zmmword_ptr(m))?,
                    }
                }
                KasmInsn::VmovupsStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vmovups(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vmovups(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovups(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovupsReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vmovups(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vmovups(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vmovups(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::VmovdquLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            if *dst >= 16 {
                                asm.vmovdqu32(xmm_reg(*dst)?, xmmword_ptr(m))?;
                            } else {
                                asm.vmovdqu(xmm_reg(*dst)?, xmmword_ptr(m))?;
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *dst >= 16 {
                                asm.vmovdqu32(ymm_reg(*dst)?, ymmword_ptr(m))?;
                            } else {
                                asm.vmovdqu(ymm_reg(*dst)?, ymmword_ptr(m))?;
                            }
                        }
                        KasmVecWidth::W512 => asm.vmovdqu32(zmm_reg(*dst)?, zmmword_ptr(m))?,
                    }
                }
                KasmInsn::VmovdquStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            if *src >= 16 {
                                asm.vmovdqu32(xmmword_ptr(m), xmm_reg(*src)?)?;
                            } else {
                                asm.vmovdqu(xmmword_ptr(m), xmm_reg(*src)?)?;
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *src >= 16 {
                                asm.vmovdqu32(ymmword_ptr(m), ymm_reg(*src)?)?;
                            } else {
                                asm.vmovdqu(ymmword_ptr(m), ymm_reg(*src)?)?;
                            }
                        }
                        KasmVecWidth::W512 => asm.vmovdqu64(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovdquReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => {
                        if *dst >= 16 || *src >= 16 {
                            asm.vmovdqu32(xmm_reg(*dst)?, xmm_reg(*src)?)?
                        } else {
                            asm.vmovdqu(xmm_reg(*dst)?, xmm_reg(*src)?)?
                        }
                    }
                    KasmVecWidth::W256 => {
                        if *dst >= 16 || *src >= 16 {
                            asm.vmovdqu32(ymm_reg(*dst)?, ymm_reg(*src)?)?
                        } else {
                            asm.vmovdqu(ymm_reg(*dst)?, ymm_reg(*src)?)?
                        }
                    }
                    KasmVecWidth::W512 => asm.vmovdqu32(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vmovdqu8Load { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => asm.vmovdqu8(xmm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W256 => asm.vmovdqu8(ymm_reg(*dst)?, ymmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vmovdqu8(zmm_reg(*dst)?, zmmword_ptr(m))?,
                    }
                }
                KasmInsn::Vmovdqu8Store { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => asm.vmovdqu8(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vmovdqu8(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovdqu8(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::Vmovdqu8Reg { width, dst, src } => match width {
                    KasmVecWidth::W128 => asm.vmovdqu8(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vmovdqu8(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vmovdqu8(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::VmovntdqStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vmovntdq(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vmovntdq(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovntdq(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovntpsStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vmovntps(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vmovntps(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovntps(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovntpdStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vmovntpd(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vmovntpd(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovntpd(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovssLoad { dst, mem } => {
                    let m = dword_ptr(build_mem(*mem)?);
                    if *dst >= 16 {
                        asm.evex().vmovss(xmm_reg(*dst)?, m)?;
                    } else {
                        asm.vmovss(xmm_reg(*dst)?, m)?;
                    }
                }
                KasmInsn::VmovssStore { mem, src } => {
                    let m = dword_ptr(build_mem(*mem)?);
                    if *src >= 16 {
                        asm.evex().vmovss(m, xmm_reg(*src)?)?;
                    } else {
                        asm.vmovss(m, xmm_reg(*src)?)?;
                    }
                }
                KasmInsn::VbroadcastssMem { width, dst, mem } => {
                    let m = dword_ptr(build_mem(*mem)?);
                    match width {
                        KasmVecWidth::W128 => {
                            if *dst >= 16 {
                                asm.evex().vbroadcastss(xmm_reg(*dst)?, m)?
                            } else {
                                asm.vbroadcastss(xmm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *dst >= 16 {
                                asm.evex().vbroadcastss(ymm_reg(*dst)?, m)?
                            } else {
                                asm.vbroadcastss(ymm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W512 => asm.vbroadcastss(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VbroadcastssReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => {
                            if *dst >= 16 || *src >= 16 {
                                asm.evex().vbroadcastss(xmm_reg(*dst)?, s)?
                            } else {
                                asm.vbroadcastss(xmm_reg(*dst)?, s)?
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *dst >= 16 || *src >= 16 {
                                asm.evex().vbroadcastss(ymm_reg(*dst)?, s)?
                            } else {
                                asm.vbroadcastss(ymm_reg(*dst)?, s)?
                            }
                        }
                        KasmVecWidth::W512 => asm.vbroadcastss(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VconstF32 { width, dst, bits } => {
                    let slot_lbl = if let Some(&lbl) = rodata_slots.get(bits) {
                        lbl
                    } else {
                        let lbl = asm.create_label();
                        rodata_slots.insert(*bits, lbl);
                        rodata_order.push((*bits, lbl));
                        lbl
                    };
                    let m = dword_ptr(slot_lbl);
                    match width {
                        KasmVecWidth::W128 => {
                            if *dst >= 16 {
                                asm.evex().vbroadcastss(xmm_reg(*dst)?, m)?
                            } else {
                                asm.vbroadcastss(xmm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *dst >= 16 {
                                asm.evex().vbroadcastss(ymm_reg(*dst)?, m)?
                            } else {
                                asm.vbroadcastss(ymm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W512 => asm.vbroadcastss(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VconstF64 { width, dst, bits } => {
                    let slot_lbl = if let Some(&lbl) = rodata64_slots.get(bits) {
                        lbl
                    } else {
                        let lbl = asm.create_label();
                        rodata64_slots.insert(*bits, lbl);
                        rodata64_order.push((*bits, lbl));
                        lbl
                    };
                    let m = qword_ptr(slot_lbl);
                    match width {
                        KasmVecWidth::W128 => {
                            // Broadcast the 64-bit constant into BOTH lanes of xmm{dst} (vmovsd zeroes lane 1).
                            if *dst >= 16 {
                                asm.evex().vpbroadcastq(xmm_reg(*dst)?, m)?
                            } else {
                                asm.vpbroadcastq(xmm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W256 => {
                            if *dst >= 16 {
                                asm.evex().vbroadcastsd(ymm_reg(*dst)?, m)?
                            } else {
                                asm.vbroadcastsd(ymm_reg(*dst)?, m)?
                            }
                        }
                        KasmVecWidth::W512 => asm.vbroadcastsd(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VpbroadcastbReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastb(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastb(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastb(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastwReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastw(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastw(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastw(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastwGpr { width, dst, src } => {
                    let s = reg32(*src);
                    match width {
                        KasmVecWidth::W128 => asm.vpbroadcastw(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => asm.vpbroadcastw(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastw(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastwMem { width, dst, mem } => {
                    let m = word_ptr(build_mem(*mem)?);
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpbroadcastw(xmm_reg(*dst)?, m)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpbroadcastw(ymm_reg(*dst)?, m)?,
                        KasmVecWidth::W512 => asm.vpbroadcastw(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VpbroadcastdReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastd(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastd(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastd(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastdGpr { width, dst, src } => {
                    let s = reg32(*src);
                    match width {
                        KasmVecWidth::W128 => asm.vpbroadcastd(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => asm.vpbroadcastd(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastd(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastdMem { width, dst, mem } => {
                    let m = dword_ptr(build_mem(*mem)?);
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpbroadcastd(xmm_reg(*dst)?, m)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpbroadcastd(ymm_reg(*dst)?, m)?,
                        KasmVecWidth::W512 => asm.vpbroadcastd(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VpbroadcastqReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastq(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpbroadcastq(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastq(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastqGpr { width, dst, src } => {
                    let s = reg64(*src);
                    match width {
                        KasmVecWidth::W128 => asm.vpbroadcastq(xmm_reg(*dst)?, s)?,
                        KasmVecWidth::W256 => asm.vpbroadcastq(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vpbroadcastq(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::VpbroadcastqMem { width, dst, mem } => {
                    let m = qword_ptr(build_mem(*mem)?);
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpbroadcastq(xmm_reg(*dst)?, m)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpbroadcastq(ymm_reg(*dst)?, m)?,
                        KasmVecWidth::W512 => asm.vpbroadcastq(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VpmovzxdqLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovzxdq(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovzxdq(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovzxdq(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovzxdqReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxdq(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxdq(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovzxdq(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::VpmovsxbwLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovsxbw(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovsxbw(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovsxbw(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovsxbwReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxbw(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxbw(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovsxbw(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::VpmovzxbwLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovzxbw(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovzxbw(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovzxbw(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovzxbwReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxbw(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxbw(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovzxbw(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::VpmovsxwdLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovsxwd(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovsxwd(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovsxwd(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovsxwdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxwd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxwd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovsxwd(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::VpmovzxwdLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovzxwd(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovzxwd(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovzxwd(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovzxwdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxwd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxwd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovzxwd(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::VpmovsxbdLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovsxbd(xmm_reg(*dst)?, dword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovsxbd(ymm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovsxbd(zmm_reg(*dst)?, xmmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovsxbdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxbd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxbd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovsxbd(zmm_reg(*dst)?, xmm_reg(*src)?)?,
                },
                KasmInsn::VpmovsxwqLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovsxwq(xmm_reg(*dst)?, dword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovsxwq(ymm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovsxwq(zmm_reg(*dst)?, xmmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovsxwqReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxwq(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovsxwq(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovsxwq(zmm_reg(*dst)?, xmm_reg(*src)?)?,
                },

                KasmInsn::Vpaddd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpaddd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpsubd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpsubd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpaddq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpaddq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpsubq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpsubq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmulld { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmulld(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmulld(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmulld(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmuludq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmuludq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmuludq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmuludq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpminsd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminsd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpminsd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmaxsd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxsd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmaxsd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpminud { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminud(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminud(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpminud(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmaxud { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxud(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxud(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmaxud(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpminsq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpminsq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpminsq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpminsq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmaxsq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpmaxsq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpmaxsq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmaxsq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpminuq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpminuq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpminuq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpminuq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmaxuq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpmaxuq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpmaxuq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmaxuq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpaddw { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddw(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddw(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpaddw(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpsubw { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubw(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubw(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpsubw(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpmullw { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmullw(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmullw(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmullw(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpabsb { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpabsb(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpabsb(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpabsb(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vpsignb { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpsignb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpsignb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vpackuswb { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpackuswb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpackuswb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpackuswb(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpunpcklbw { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpunpcklbw(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpunpcklbw(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpunpcklbw(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpunpckhbw { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpunpckhbw(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpunpckhbw(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpunpckhbw(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpermd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpermd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpermd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::VpermqReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                    KasmVecWidth::W256 => {
                        asm.evex().vpermq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?
                    }
                    KasmVecWidth::W512 => asm.vpermq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::VpermqImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpermq(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpermq(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Vpshufb { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpshufb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpshufb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpshufb(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::VpshufdImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpshufd(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpshufd(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpshufd(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpslldImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpslld(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpslld(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpslld(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsrldImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsrld(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsrld(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsrld(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsllqImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsllq(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsllq(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsllq(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsrlqImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsrlq(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsrlq(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsrlq(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsraqImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => asm.vpsraq(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => asm.vpsraq(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsraq(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsllwImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsllw(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsllw(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsllw(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsrlwImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsrlw(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsrlw(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsrlw(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::VpsrawImm { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsraw(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsraw(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsraw(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Vpand { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpandd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        } else {
                            asm.vpand(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W256 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpandd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        } else {
                            asm.vpand(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W512 => {
                        asm.vpandd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vpandn { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpandnd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        } else {
                            asm.vpandn(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W256 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpandnd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        } else {
                            asm.vpandn(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W512 => {
                        asm.vpandnd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vpandq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpandq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpandq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpandq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpandnq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpandnq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpandnq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpandnq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpor { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpord(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        } else {
                            asm.vpor(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W256 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpord(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        } else {
                            asm.vpor(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W512 => {
                        asm.vpord(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vporq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vporq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vporq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vporq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpxor { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpxord(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        } else {
                            asm.vpxor(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W256 => {
                        if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                            asm.vpxord(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        } else {
                            asm.vpxor(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?;
                        }
                    }
                    KasmVecWidth::W512 => {
                        asm.vpxord(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vpxorq { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => asm.vpxorq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => asm.vpxorq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpxorq(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vaddps {
                    width,
                    dst,
                    src1,
                    src2,
                } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vaddps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vsubps {
                    width,
                    dst,
                    src1,
                    src2,
                } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vsubps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vaddss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vsubss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vmulps {
                    width,
                    dst,
                    src1,
                    src2,
                } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vmulps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vmulss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vdivps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vdivps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vdivss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vminps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vminps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vmaxps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vmaxps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vminss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vmaxss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vsqrtps { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vsqrtps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vsqrtps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vsqrtps(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vsqrtss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsqrtss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vrsqrt14ps { width, dst, src } => match width {
                    KasmVecWidth::W128 => asm.vrsqrt14ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vrsqrt14ps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vrsqrt14ps(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vrcp14ps { width, dst, src } => match width {
                    KasmVecWidth::W128 => asm.vrcp14ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vrcp14ps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vrcp14ps(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vrsqrtps { width, dst, src } => {
                    require_vex_regs(&[*dst, *src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vrsqrtps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vrsqrtps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vrcpps { width, dst, src } => {
                    require_vex_regs(&[*dst, *src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vrcpps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vrcpps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vcvttps2dq { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvttps2dq(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvttps2dq(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvttps2dq(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vcvtdq2ps { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtdq2ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtdq2ps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtdq2ps(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vcvtudq2ps { width, dst, src } => match width {
                    KasmVecWidth::W128 => asm.vcvtudq2ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vcvtudq2ps(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtudq2ps(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vcvtps2pdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtps2pd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtps2pd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtps2pd(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::Vcvtps2pdMem { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vcvtps2pd(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vcvtps2pd(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vcvtps2pd(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::Vcvtdq2pdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtdq2pd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtdq2pd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtdq2pd(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::Vcvtdq2pdMem { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vcvtdq2pd(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vcvtdq2pd(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vcvtdq2pd(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::Vcvtudq2pdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => asm.vcvtudq2pd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vcvtudq2pd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtudq2pd(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::Vcvtudq2pdMem { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => asm.vcvtudq2pd(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => asm.vcvtudq2pd(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vcvtudq2pd(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::Vcvtpd2ps { src_width, dst, src } => match src_width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtpd2ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtpd2ps(xmm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtpd2ps(ymm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vcvttpd2dq { src_width, dst, src } => match src_width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvttpd2dq(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvttpd2dq(xmm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvttpd2dq(ymm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vcvtsd2ss { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vcvtsd2ss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vcvtss2sd { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vcvtss2sd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vcvtph2psReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtph2ps(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtph2ps(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vcvtph2ps(zmm_reg(*dst)?, ymm_reg(*src)?)?,
                },
                KasmInsn::Vcvtph2psMem { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vcvtph2ps(xmm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vcvtph2ps(ymm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vcvtph2ps(zmm_reg(*dst)?, ymmword_ptr(m))?,
                    }
                }
                KasmInsn::Vcvtps2phReg { src_width, dst, src, imm } => match src_width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vcvtps2ph(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vcvtps2ph(xmm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vcvtps2ph(ymm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Vcvtps2phMem { src_width, mem, src, imm } => {
                    let m = build_mem(*mem)?;
                    match src_width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vcvtps2ph(qword_ptr(m), xmm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vcvtps2ph(xmmword_ptr(m), ymm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W512 => asm.vcvtps2ph(ymmword_ptr(m), zmm_reg(*src)?, *imm as i32)?,
                    }
                }
                KasmInsn::VpmovqdReg { src_width, dst, src } => match src_width {
                    KasmVecWidth::W128 => asm.vpmovqd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => asm.vpmovqd(xmm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovqd(ymm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::VpmovqdMem { src_width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match src_width {
                        KasmVecWidth::W128 => asm.vpmovqd(qword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vpmovqd(xmmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vpmovqd(ymmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::Vroundps { width, dst, src, imm } => {
                    require_vex_regs(&[*dst, *src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vroundps(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vroundps(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vroundpd { width, dst, src, imm } => {
                    require_vex_regs(&[*dst, *src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vroundpd(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vroundpd(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vroundss { dst, src1, src2, imm } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    asm.vroundss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vroundsd { dst, src1, src2, imm } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    asm.vroundsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vrndscaleps { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => asm.vrndscaleps(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => asm.vrndscaleps(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vrndscaleps(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Vrndscalepd { width, dst, src, imm } => match width {
                    KasmVecWidth::W128 => asm.vrndscalepd(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => asm.vrndscalepd(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vrndscalepd(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Vrndscaless { dst, src1, src2, imm } => {
                    asm.vrndscaless(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vrndscalesd { dst, src1, src2, imm } => {
                    asm.vrndscalesd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vandps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vandps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vandnps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandnps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandnps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vandnps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vorps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vorps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vorps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vorps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vxorps { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vxorps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vxorps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vxorps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vandpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vandpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vandnpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandnpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vandnpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vandnpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vorpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vorpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vorpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vorpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vxorpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vxorpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vxorpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vxorpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::VpmovzxbdLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vpmovzxbd(xmm_reg(*dst)?, dword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovzxbd(ymm_reg(*dst)?, qword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovzxbd(zmm_reg(*dst)?, xmmword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovzxbdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxbd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxbd(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovzxbd(zmm_reg(*dst)?, xmm_reg(*src)?)?,
                },
                KasmInsn::VpmovzxbqLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vpmovzxbq(ymm_reg(*dst)?, dword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vpmovzxbq(zmm_reg(*dst)?, qword_ptr(m))?,
                    }
                }
                KasmInsn::VpmovzxbqReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpmovzxbq(ymm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vpmovzxbq(zmm_reg(*dst)?, xmm_reg(*src)?)?,
                },
                KasmInsn::VpmovusdbStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpmovusdb(dword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vpmovusdb(qword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vpmovusdb(xmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::Vpmaxub { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxub(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpmaxub(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpmaxub(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpminub { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminub(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpminub(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpminub(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpsubusb { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubusb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpsubusb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpsubusb(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vpaddusb { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddusb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpaddusb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vpaddusb(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::VmovupdLoad { width, dst, mem } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst]).vmovupd(xmm_reg(*dst)?, xmmword_ptr(m))?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vmovupd(ymm_reg(*dst)?, ymmword_ptr(m))?,
                        KasmVecWidth::W512 => asm.vmovupd(zmm_reg(*dst)?, zmmword_ptr(m))?,
                    }
                }
                KasmInsn::VmovupdStore { width, mem, src } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => maybe_evex(&mut asm, &[*src]).vmovupd(xmmword_ptr(m), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*src]).vmovupd(ymmword_ptr(m), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => asm.vmovupd(zmmword_ptr(m), zmm_reg(*src)?)?,
                    }
                }
                KasmInsn::VmovupdReg { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vmovupd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vmovupd(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vmovupd(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::VmovsdLoad { dst, mem } => {
                    let m = qword_ptr(build_mem(*mem)?);
                    maybe_evex(&mut asm, &[*dst]).vmovsd(xmm_reg(*dst)?, m)?;
                }
                KasmInsn::VmovsdStore { mem, src } => {
                    let m = qword_ptr(build_mem(*mem)?);
                    maybe_evex(&mut asm, &[*src]).vmovsd(m, xmm_reg(*src)?)?;
                }
                KasmInsn::VbroadcastsdMem { width, dst, mem } => {
                    let m = qword_ptr(build_mem(*mem)?);
                    match width {
                        KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst]).vbroadcastsd(ymm_reg(*dst)?, m)?,
                        KasmVecWidth::W512 => asm.vbroadcastsd(zmm_reg(*dst)?, m)?,
                    }
                }
                KasmInsn::VbroadcastsdReg { width, dst, src } => {
                    let s = xmm_reg(*src)?;
                    match width {
                        KasmVecWidth::W128 => return Err(EncodeError::UnsupportedVecWidth),
                        KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vbroadcastsd(ymm_reg(*dst)?, s)?,
                        KasmVecWidth::W512 => asm.vbroadcastsd(zmm_reg(*dst)?, s)?,
                    }
                }
                KasmInsn::Vaddpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vaddpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vsubpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vsubpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vmulpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vmulpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vdivpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vdivpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vminpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vminpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vmaxpd { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vmaxpd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vsqrtpd { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vsqrtpd(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vsqrtpd(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vsqrtpd(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vaddsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vaddsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vsubsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsubsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vmulsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmulsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vdivsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vdivsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vminsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vminsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vmaxsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmaxsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vsqrtsd { dst, src1, src2 } => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vsqrtsd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                KasmInsn::Vfmadd231pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd231pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd231pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmadd231pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmsub231pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub231pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub231pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmsub231pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmadd231pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd231pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd231pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmadd231pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmadd213pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd213pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd213pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmadd213pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmsub213pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub213pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub213pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmsub213pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmadd213pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd213pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd213pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmadd213pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmsub231pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub231pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub231pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmsub231pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmsub213pdReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub213pd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub213pd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmsub213pd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmadd231sdReg { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd231sd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vfmsub231sdReg { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub231sd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }
                KasmInsn::Vfnmadd231sdReg { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd231sd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }

                KasmInsn::Vfmadd231psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd231ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd231ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmadd231ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmadd231psMem {
                    width,
                    dst,
                    src1,
                    mem,
                } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            maybe_evex(&mut asm, &[*dst, *src1]).vfmadd231ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmmword_ptr(m))?
                        }
                        KasmVecWidth::W256 => {
                            maybe_evex(&mut asm, &[*dst, *src1]).vfmadd231ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymmword_ptr(m))?
                        }
                        KasmVecWidth::W512 => {
                            asm.vfmadd231ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmmword_ptr(m))?
                        }
                    }
                }
                KasmInsn::Vfmsub231psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub231ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub231ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmsub231ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmadd231psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd231ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd231ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmadd231ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmsub231psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub231ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub231ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmsub231ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmadd213psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd213ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmadd213ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmadd213ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfmsub213psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub213ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfmsub213ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfmsub213ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmadd213psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd213ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmadd213ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmadd213ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vfnmsub213psReg { width, dst, src1, src2 } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub213ps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vfnmsub213ps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                    KasmVecWidth::W512 => asm.vfnmsub213ps(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                },
                KasmInsn::Vblendmps { width, dst, mask_k, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        let d = apply_xmm_mask(xmm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmps(d, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                    }
                    KasmVecWidth::W256 => {
                        let d = apply_ymm_mask(ymm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmps(d, ymm_reg(*src1)?, ymm_reg(*src2)?)?
                    }
                    KasmVecWidth::W512 => {
                        let d = apply_zmm_mask(zmm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmps(d, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vblendmpd { width, dst, mask_k, src1, src2 } => match width {
                    KasmVecWidth::W128 => {
                        let d = apply_xmm_mask(xmm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmpd(d, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                    }
                    KasmVecWidth::W256 => {
                        let d = apply_ymm_mask(ymm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmpd(d, ymm_reg(*src1)?, ymm_reg(*src2)?)?
                    }
                    KasmVecWidth::W512 => {
                        let d = apply_zmm_mask(zmm_reg(*dst)?, *mask_k, false)?;
                        asm.vblendmpd(d, zmm_reg(*src1)?, zmm_reg(*src2)?)?
                    }
                },
                KasmInsn::Vblendvps { width, dst, src1, src2, mask } => {
                    require_vex_regs(&[*dst, *src1, *src2, *mask])?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vblendvps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, xmm_reg(*mask)?)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vblendvps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, ymm_reg(*mask)?)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vblendvpd { width, dst, src1, src2, mask } => {
                    require_vex_regs(&[*dst, *src1, *src2, *mask])?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vblendvpd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, xmm_reg(*mask)?)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vblendvpd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, ymm_reg(*mask)?)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vfmadd231ssReg { dst, src1, src2 } => {
                    if *dst >= 16 || *src1 >= 16 || *src2 >= 16 {
                        asm.evex().vfmadd231ss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                    } else {
                        asm.vfmadd231ss(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                    }
                }
                KasmInsn::Vfmadd231ssMem { dst, src1, mem } => {
                    let m = dword_ptr(build_mem(*mem)?);
                    if *dst >= 16 || *src1 >= 16 {
                        asm.evex().vfmadd231ss(xmm_reg(*dst)?, xmm_reg(*src1)?, m)?
                    } else {
                        asm.vfmadd231ss(xmm_reg(*dst)?, xmm_reg(*src1)?, m)?
                    }
                }

                KasmInsn::Vextracti128 { dst, src, imm } => {
                    require_vex_regs(&[*dst, *src])?;
                    asm.vextracti128(xmm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?
                }
                KasmInsn::Vextracti64x4 { dst, src, imm } => {
                    asm.vextracti64x4(ymm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?
                }
                KasmInsn::Vextractf128 { dst, src, imm } => {
                    require_vex_regs(&[*dst, *src])?;
                    asm.vextractf128(xmm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?
                }
                KasmInsn::Vextractf32x8 { dst, src, imm } => {
                    asm.vextractf32x8(ymm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?
                }
                KasmInsn::Vinserti128 { dst, src1, src2, imm } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    asm.vinserti128(ymm_reg(*dst)?, ymm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vinserti64x4 { dst, src1, src2, imm } => {
                    asm.vinserti64x4(zmm_reg(*dst)?, zmm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?
                }
                KasmInsn::Vpsrldq {
                    width,
                    dst,
                    src,
                    imm,
                } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vpsrldq(xmm_reg(*dst)?, xmm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vpsrldq(ymm_reg(*dst)?, ymm_reg(*src)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpsrldq(zmm_reg(*dst)?, zmm_reg(*src)?, *imm as i32)?,
                },
                KasmInsn::Valignd {
                    width,
                    dst,
                    src1,
                    src2,
                    imm,
                } => match width {
                    KasmVecWidth::W128 => asm.valignd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                    KasmVecWidth::W256 => asm.valignd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.valignd(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                },
                KasmInsn::Vpalignr {
                    width,
                    dst,
                    src1,
                    src2,
                    imm,
                } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpalignr(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src1, *src2]).vpalignr(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                    KasmVecWidth::W512 => asm.vpalignr(zmm_reg(*dst)?, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                },
                KasmInsn::Vmovshdup { width, dst, src } => match width {
                    KasmVecWidth::W128 => maybe_evex(&mut asm, &[*dst, *src]).vmovshdup(xmm_reg(*dst)?, xmm_reg(*src)?)?,
                    KasmVecWidth::W256 => maybe_evex(&mut asm, &[*dst, *src]).vmovshdup(ymm_reg(*dst)?, ymm_reg(*src)?)?,
                    KasmVecWidth::W512 => asm.vmovshdup(zmm_reg(*dst)?, zmm_reg(*src)?)?,
                },
                KasmInsn::Vmovhlps { dst, src1, src2 } => {
                    maybe_evex(&mut asm, &[*dst, *src1, *src2]).vmovhlps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?
                }

                KasmInsn::VmovqToGpr { dst, src } => {
                    if *src >= 16 {
                        asm.evex().vmovq(reg64(*dst), xmm_reg(*src)?)?
                    } else {
                        asm.vmovq(reg64(*dst), xmm_reg(*src)?)?
                    }
                }
                KasmInsn::VmovqFromGpr { dst, src } => {
                    if *dst >= 16 {
                        asm.evex().vmovq(xmm_reg(*dst)?, reg64(*src))?
                    } else {
                        asm.vmovq(xmm_reg(*dst)?, reg64(*src))?
                    }
                }
                KasmInsn::VmovdFromGpr { dst, src } => {
                    if *dst >= 16 {
                        asm.evex().vmovd(xmm_reg(*dst)?, reg32(*src))?
                    } else {
                        asm.vmovd(xmm_reg(*dst)?, reg32(*src))?
                    }
                }
                KasmInsn::Vmovmskps { width, dst, src } => {
                    require_vex_regs(&[*src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vmovmskps(reg32(*dst), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vmovmskps(reg32(*dst), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vmovmskpd { width, dst, src } => {
                    require_vex_regs(&[*src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vmovmskpd(reg32(*dst), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vmovmskpd(reg32(*dst), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::Vpmovmskb { width, dst, src } => {
                    require_vex_regs(&[*src])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpmovmskb(reg32(*dst), xmm_reg(*src)?)?,
                        KasmVecWidth::W256 => asm.vpmovmskb(reg32(*dst), ymm_reg(*src)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpeqbReg { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqb(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqb(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpeqbMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqb(dk, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqb(dk, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => asm.vpcmpeqb(dk, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                    }
                }
                KasmInsn::VpcmpeqdReg { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpeqdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqd(dk, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqd(dk, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => asm.vpcmpeqd(dk, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                    }
                }
                KasmInsn::VpcmpgtdReg { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpgtd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpgtd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpgtdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpgtd(dk, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpgtd(dk, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => asm.vpcmpgtd(dk, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                    }
                }
                KasmInsn::VpcmpdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpd(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vpcmpd(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W512 => asm.vpcmpd(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                    }
                }
                KasmInsn::VpcmpudMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpud(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vpcmpud(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W512 => asm.vpcmpud(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                    }
                }
                KasmInsn::VpcmpeqqReg { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpeqqMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpeqq(dk, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpeqq(dk, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => asm.vpcmpeqq(dk, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                    }
                }
                KasmInsn::VpcmpgtqReg { width, dst, src1, src2 } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpgtq(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpgtq(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VpcmpgtqMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpgtq(dk, xmm_reg(*src1)?, xmm_reg(*src2)?)?,
                        KasmVecWidth::W256 => asm.vpcmpgtq(dk, ymm_reg(*src1)?, ymm_reg(*src2)?)?,
                        KasmVecWidth::W512 => asm.vpcmpgtq(dk, zmm_reg(*src1)?, zmm_reg(*src2)?)?,
                    }
                }
                KasmInsn::VpcmpqMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpq(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vpcmpq(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W512 => asm.vpcmpq(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                    }
                }
                KasmInsn::VpcmpuqMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => asm.vpcmpuq(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W256 => asm.vpcmpuq(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?,
                        KasmVecWidth::W512 => asm.vpcmpuq(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?,
                    }
                }

                KasmInsn::VcmppsReg {
                    width,
                    dst,
                    src1,
                    src2,
                    imm,
                } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmpps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmpps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VcmppsMem {
                    width,
                    dst,
                    src1,
                    mem,
                    imm,
                } => {
                    require_vex_regs(&[*dst, *src1])?;
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmpps(xmm_reg(*dst)?, xmm_reg(*src1)?, xmmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmpps(ymm_reg(*dst)?, ymm_reg(*src1)?, ymmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }

                KasmInsn::VcmppsMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmpps(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmpps(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W512 => {
                            asm.vcmpps(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?
                        }
                    }
                }
                KasmInsn::VcmppsMaskMem {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    mem,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmpps(dk, xmm_reg(*src1)?, xmmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmpps(dk, ymm_reg(*src1)?, ymmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W512 => {
                            asm.vcmpps(dk, zmm_reg(*src1)?, zmmword_ptr(m), *imm as i32)?
                        }
                    }
                }
                KasmInsn::VcmppdReg {
                    width,
                    dst,
                    src1,
                    src2,
                    imm,
                } => {
                    require_vex_regs(&[*dst, *src1, *src2])?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmppd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmppd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VcmppdMem {
                    width,
                    dst,
                    src1,
                    mem,
                    imm,
                } => {
                    require_vex_regs(&[*dst, *src1])?;
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmppd(xmm_reg(*dst)?, xmm_reg(*src1)?, xmmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmppd(ymm_reg(*dst)?, ymm_reg(*src1)?, ymmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W512 => return Err(EncodeError::UnsupportedVecWidth),
                    }
                }
                KasmInsn::VcmppdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmppd(dk, xmm_reg(*src1)?, xmm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmppd(dk, ymm_reg(*src1)?, ymm_reg(*src2)?, *imm as i32)?
                        }
                        KasmVecWidth::W512 => {
                            asm.vcmppd(dk, zmm_reg(*src1)?, zmm_reg(*src2)?, *imm as i32)?
                        }
                    }
                }
                KasmInsn::VcmppdMaskMem {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    mem,
                    imm,
                } => {
                    let dk = apply_merge_mask(k_reg(*dst_k)?, *merge_k)?;
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            asm.vcmppd(dk, xmm_reg(*src1)?, xmmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W256 => {
                            asm.vcmppd(dk, ymm_reg(*src1)?, ymmword_ptr(m), *imm as i32)?
                        }
                        KasmVecWidth::W512 => {
                            asm.vcmppd(dk, zmm_reg(*src1)?, zmmword_ptr(m), *imm as i32)?
                        }
                    }
                }

                KasmInsn::Kandw {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.kandw(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Kandnw {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.kandnw(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Korw {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.korw(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Knotw { dst_k, src_k } => asm.knotw(k_reg(*dst_k)?, k_reg(*src_k)?)?,
                KasmInsn::KmovwToGpr { dst, src_k } => asm.kmovw(reg32(*dst), k_reg(*src_k)?)?,
                KasmInsn::Kandq {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.kandq(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Kandnq {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.kandnq(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Korq {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.korq(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Kxorq {
                    dst_k,
                    src1_k,
                    src2_k,
                } => asm.kxorq(k_reg(*dst_k)?, k_reg(*src1_k)?, k_reg(*src2_k)?)?,
                KasmInsn::Knotq { dst_k, src_k } => asm.knotq(k_reg(*dst_k)?, k_reg(*src_k)?)?,
                KasmInsn::KmovqToGpr { dst, src_k } => asm.kmovq(reg64(*dst), k_reg(*src_k)?)?,
                KasmInsn::Vpmovm2b {
                    width,
                    dst_vec,
                    src_k,
                } => match width {
                    KasmVecWidth::W128 => asm.vpmovm2b(xmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W256 => asm.vpmovm2b(ymm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W512 => asm.vpmovm2b(zmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                },
                KasmInsn::Vpmovm2d {
                    width,
                    dst_vec,
                    src_k,
                } => match width {
                    KasmVecWidth::W128 => asm.vpmovm2d(xmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W256 => asm.vpmovm2d(ymm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W512 => asm.vpmovm2d(zmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                },
                KasmInsn::Vpmovm2q {
                    width,
                    dst_vec,
                    src_k,
                } => match width {
                    KasmVecWidth::W128 => asm.vpmovm2q(xmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W256 => asm.vpmovm2q(ymm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                    KasmVecWidth::W512 => asm.vpmovm2q(zmm_reg(*dst_vec)?, k_reg(*src_k)?)?,
                },
                KasmInsn::VpcompressdReg {
                    width,
                    dst,
                    src,
                    mask_k,
                    zeroing,
                } => match width {
                    KasmVecWidth::W128 => {
                        let d = apply_xmm_mask(xmm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressd(d, xmm_reg(*src)?)?
                    }
                    KasmVecWidth::W256 => {
                        let d = apply_ymm_mask(ymm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressd(d, ymm_reg(*src)?)?
                    }
                    KasmVecWidth::W512 => {
                        let d = apply_zmm_mask(zmm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressd(d, zmm_reg(*src)?)?
                    }
                },
                KasmInsn::VpcompressdMem {
                    width,
                    mem,
                    src,
                    mask_k,
                } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            let mp = apply_mem_mask(xmmword_ptr(m), *mask_k)?;
                            asm.vpcompressd(mp, xmm_reg(*src)?)?
                        }
                        KasmVecWidth::W256 => {
                            let mp = apply_mem_mask(ymmword_ptr(m), *mask_k)?;
                            asm.vpcompressd(mp, ymm_reg(*src)?)?
                        }
                        KasmVecWidth::W512 => {
                            let mp = apply_mem_mask(zmmword_ptr(m), *mask_k)?;
                            asm.vpcompressd(mp, zmm_reg(*src)?)?
                        }
                    }
                }
                KasmInsn::VpcompressqReg {
                    width,
                    dst,
                    src,
                    mask_k,
                    zeroing,
                } => match width {
                    KasmVecWidth::W128 => {
                        let d = apply_xmm_mask(xmm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressq(d, xmm_reg(*src)?)?
                    }
                    KasmVecWidth::W256 => {
                        let d = apply_ymm_mask(ymm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressq(d, ymm_reg(*src)?)?
                    }
                    KasmVecWidth::W512 => {
                        let d = apply_zmm_mask(zmm_reg(*dst)?, *mask_k, *zeroing)?;
                        asm.vpcompressq(d, zmm_reg(*src)?)?
                    }
                },
                KasmInsn::VpcompressqMem {
                    width,
                    mem,
                    src,
                    mask_k,
                } => {
                    let m = build_mem(*mem)?;
                    match width {
                        KasmVecWidth::W128 => {
                            let mp = apply_mem_mask(xmmword_ptr(m), *mask_k)?;
                            asm.vpcompressq(mp, xmm_reg(*src)?)?
                        }
                        KasmVecWidth::W256 => {
                            let mp = apply_mem_mask(ymmword_ptr(m), *mask_k)?;
                            asm.vpcompressq(mp, ymm_reg(*src)?)?
                        }
                        KasmVecWidth::W512 => {
                            let mp = apply_mem_mask(zmmword_ptr(m), *mask_k)?;
                            asm.vpcompressq(mp, zmm_reg(*src)?)?
                        }
                    }
                }

                KasmInsn::Jmp { target } => {
                    let lbl = *labels
                        .get(target)
                        .ok_or_else(|| EncodeError::UnknownLabel(target.clone()))?;
                    asm.jmp(lbl)?;
                }
                KasmInsn::Jcc { cond, target } => {
                    let lbl = *labels
                        .get(target)
                        .ok_or_else(|| EncodeError::UnknownLabel(target.clone()))?;
                    match cond {
                        KasmCond::E => asm.je(lbl)?,
                        KasmCond::Ne => asm.jne(lbl)?,
                        KasmCond::B => asm.jb(lbl)?,
                        KasmCond::Be => asm.jbe(lbl)?,
                        KasmCond::A => asm.ja(lbl)?,
                        KasmCond::Ae => asm.jae(lbl)?,
                        KasmCond::L => asm.jl(lbl)?,
                        KasmCond::Le => asm.jle(lbl)?,
                        KasmCond::G => asm.jg(lbl)?,
                        KasmCond::Ge => asm.jge(lbl)?,
                        KasmCond::O => asm.jo(lbl)?,
                        KasmCond::No => asm.jno(lbl)?,
                        KasmCond::S | KasmCond::Ns => {
                            return Err(EncodeError::UnsupportedJumpCond(*cond));
                        }
                    }
                }
                KasmInsn::Ret => asm.ret()?,
            }
        }
    }

    let align_req = if !rodata64_order.is_empty() {
        8
    } else if !rodata_order.is_empty() {
        4
    } else {
        1
    };
    let mut rodata_start_lbl: Option<CodeLabel> = None;
    if rodata_lead_pad > 0 && (!rodata64_order.is_empty() || !rodata_order.is_empty()) {
        let mut start = asm.create_label();
        asm.set_label(&mut start)?;
        rodata_start_lbl = Some(start);
        let zeros = [0u8; 8];
        asm.db(&zeros[..rodata_lead_pad])?;
    }
    // Emit 8-byte f64 constants first (guaranteed 8B-aligned after rodata_lead_pad), then 4-byte f32 constants (4B-aligned).
    for (bits64, mut lbl) in rodata64_order {
        asm.set_label(&mut lbl)?;
        if rodata_start_lbl.is_none() {
            rodata_start_lbl = Some(lbl);
        }
        asm.dq(&[bits64])?;
    }
    for (bits, mut lbl) in rodata_order {
        asm.set_label(&mut lbl)?;
        if rodata_start_lbl.is_none() {
            rodata_start_lbl = Some(lbl);
        }
        asm.dd(&[bits])?;
    }

    let result = asm.assemble_options(0, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)?;
    let mut proof_map = ProofMap::default();
    if let Some(start) = rodata_start_lbl {
        proof_map.rodata_offset = Some(result.label_ip(&start)? as usize);
    }
    for blk in &module.blocks {
        if let Some(inv) = &blk.invariant {
            let lbl = labels[&blk.label];
            let offset = result.label_ip(&lbl)? as usize;
            proof_map.loop_invariants.insert(offset, inv.clone());
        }
    }
    let insn_offsets: Vec<usize> = asm_indices
        .into_iter()
        .map(|idx| {
            result
                .inner
                .new_instruction_offsets
                .get(idx)
                .copied()
                .unwrap_or(0) as usize
        })
        .collect();

    Ok((result.inner.code_buffer, proof_map, insn_offsets, align_req))
}

pub fn encode_artifact(module: &KasmModule) -> Result<CandidateArtifact, EncodeError> {
    let (bytes, proof_map) = encode_kasm(module)?;
    Ok(CandidateArtifact::from_bytes(
        module.contract.clone(),
        &bytes,
        proof_map,
    ))
}
