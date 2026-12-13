#![forbid(unsafe_code)]

use super::{
    extract_mem, reg_to_gpr_sized, reg_to_mask, reg_to_vec, reject_opmask_if_unexpected,
    reject_rsp_write, require_feature, require_vec_features, vec_width_mem_size,
};
use crate::decode::{MemSize, SafeOp, VecWidth};
use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};
use kproof_spec::{Contract, CpuFeature, DiagCode, Diagnostic, Gpr, MAX_XMM_SAVES};

/// Classify verified AVX2 / FMA / AVX-512 SIMD and opmask instructions with strict CPU feature
/// gating and Win64 callee-saved vector register enforcement.
pub(super) fn classify_simd_insn(
    insn: &Instruction,
    offset: usize,
    text: &str,
    contract: &Contract,
    code_end: usize,
    total_len: usize,
) -> Result<Option<SafeOp>, Diagnostic> {
    let m = insn.mnemonic();
    let op_count = insn.op_count();

    match m {
        // Unaligned loads/stores & register-to-register vector moves (NEVER aligned memory vmovaps/vmovdqa!)
        Mnemonic::Vmovups
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqu
        | Mnemonic::Vmovdqu8
        | Mnemonic::Vmovdqu32
        | Mnemonic::Vmovdqu64
            if op_count == 2 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            match (insn.op0_kind(), insn.op1_kind()) {
                (OpKind::Register, OpKind::Memory) => {
                    if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                        require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                        if matches!(m, Mnemonic::Vmovdqu32 | Mnemonic::Vmovdqu64) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                        } else if m == Mnemonic::Vmovdqu8 {
                            require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        if m == Mnemonic::Vmovups
                            && w == VecWidth::W128
                            && mem.base == Gpr::Rsp
                            && mem.index.is_none()
                            && mem.disp >= 0
                            && mem.disp % 16 == 0
                            && (mem.disp / 16) < MAX_XMM_SAVES as i64
                            && contract.abi.callee_saved_vec().contains(&dst)
                        {
                            return Ok(Some(SafeOp::RestoreXmmSlot {
                                slot: (mem.disp / 16) as u8,
                                dst,
                                bytes: 16,
                            }));
                        }
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: vec_width_mem_size(w),
                            allow_ctx_f32: false,
                        }));
                    }
                }
                (OpKind::Memory, OpKind::Register) => {
                    if let Some((src, w)) = reg_to_vec(insn.op1_register()) {
                        require_vec_features(insn, contract, w, &[src], false, offset, text)?;
                        if matches!(m, Mnemonic::Vmovdqu32 | Mnemonic::Vmovdqu64) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                        } else if m == Mnemonic::Vmovdqu8 {
                            require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        if m == Mnemonic::Vmovups
                            && w == VecWidth::W128
                            && mem.base == Gpr::Rsp
                            && mem.index.is_none()
                            && mem.disp >= 0
                            && mem.disp % 16 == 0
                            && (mem.disp / 16) < MAX_XMM_SAVES as i64
                            && contract.abi.callee_saved_vec().contains(&src)
                        {
                            return Ok(Some(SafeOp::SaveXmmSlot {
                                slot: (mem.disp / 16) as u8,
                                src,
                                bytes: 16,
                            }));
                        }
                        return Ok(Some(SafeOp::VecStore {
                            mem,
                            src,
                            size: vec_width_mem_size(w),
                            require_aligned: false,
                            is_non_temporal: false,
                        }));
                    }
                }
                (OpKind::Register, OpKind::Register) => {
                    if let (Some((dst, w0)), Some((src, w1))) = (
                        reg_to_vec(insn.op0_register()),
                        reg_to_vec(insn.op1_register()),
                    ) {
                        if w0 == w1 {
                            require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                            if matches!(m, Mnemonic::Vmovdqu32 | Mnemonic::Vmovdqu64) {
                                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                                if w0 != VecWidth::W512 {
                                    require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                                }
                            } else if m == Mnemonic::Vmovdqu8 {
                                require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                                if w0 != VecWidth::W512 {
                                    require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                                }
                            }
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                }
                _ => {}
            }
        }

        // Alignment-proven non-temporal streaming stores (`vmovntdq`, `vmovntps`, `vmovntpd` — require 32B/64B proof!)
        Mnemonic::Vmovntdq | Mnemonic::Vmovntps | Mnemonic::Vmovntpd
            if op_count == 2 && insn.op0_kind() == OpKind::Memory && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((src, w)) = reg_to_vec(insn.op1_register()) {
                require_vec_features(insn, contract, w, &[src], false, offset, text)?;
                let mem = extract_mem(insn, offset, text)?;
                return Ok(Some(SafeOp::VecStore {
                    mem,
                    src,
                    size: vec_width_mem_size(w),
                    require_aligned: true,
                    is_non_temporal: true,
                }));
            }
        }

        // Scalar f32 load `vmovss xmm, [mem]`, store `vmovss [mem], xmm`, & broadcast `vbroadcastss`
        Mnemonic::Vmovss if op_count == 2 => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            match (insn.op0_kind(), insn.op1_kind()) {
                (OpKind::Register, OpKind::Memory) => {
                    if let Some((dst, VecWidth::W128)) = reg_to_vec(insn.op0_register()) {
                        require_vec_features(insn, contract, VecWidth::W128, &[dst], true, offset, text)?;
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U32,
                            allow_ctx_f32: true,
                        }));
                    }
                }
                (OpKind::Memory, OpKind::Register) => {
                    if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                        require_vec_features(insn, contract, VecWidth::W128, &[src], true, offset, text)?;
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecStore {
                            mem,
                            src,
                            size: MemSize::U32,
                            require_aligned: false,
                            is_non_temporal: false,
                        }));
                    }
                }
                _ => {}
            }
        }

        Mnemonic::Vbroadcastss if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                if insn.op1_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                    if insn.is_ip_rel_memory_operand() {
                        if insn.memory_base() != Register::RIP || insn.is_broadcast() {
                            return Err(Diagnostic::at_insn(
                                DiagCode::ForbiddenInsn,
                                offset,
                                text,
                                "RIP-relative vbroadcastss must use 64-bit RIP without EVEX broadcast",
                                None,
                                Some(text.into()),
                                Some("use plain 64-bit RIP-relative `vbroadcastss` into `.rodata`"),
                            ));
                        }
                        let target = insn.ip_rel_memory_address();
                        if target < code_end as u64
                            || !target
                                .checked_add(4)
                                .is_some_and(|end| end <= total_len as u64)
                        {
                            return Err(Diagnostic::at_insn(
                                DiagCode::ForbiddenInsn,
                                offset,
                                text,
                                format!(
                                    "RIP-relative vbroadcastss target 0x{target:x} is outside verified .rodata pool [0x{code_end:x}, 0x{total_len:x})"
                                ),
                                Some(format!("target in [0x{code_end:x}, 0x{total_len:x})")),
                                Some(format!("0x{target:x}")),
                                Some("place read-only float constants in the verified trailing .rodata pool"),
                            ));
                        }
                        return Ok(Some(SafeOp::VecZero { dst }));
                    }
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(Some(SafeOp::VecLoad {
                        dst,
                        mem,
                        size: MemSize::U32,
                        allow_ctx_f32: true,
                    }));
                } else if insn.op1_kind() == OpKind::Register {
                    if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                        require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                        return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                    }
                }
            }
        }

        Mnemonic::Vpbroadcastb if op_count == 2
            && insn.op0_kind() == OpKind::Register
            && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w)), Some((src, VecWidth::W128))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                if insn.encoding() == EncodingKind::EVEX || w == VecWidth::W512 || dst >= 16 || src >= 16 {
                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                }
                return Ok(Some(SafeOp::VecAlu2 { dst, src }));
            }
        }

        Mnemonic::Vpbroadcastd if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                match insn.op1_kind() {
                    OpKind::Register => {
                        if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                        if let Some((src, _gw)) = reg_to_gpr_sized(insn.op1_register()) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                            return Ok(Some(SafeOp::GprToVec { dst, src }));
                        }
                    }
                    OpKind::Memory => {
                        require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U32,
                            allow_ctx_f32: false,
                        }));
                    }
                    _ => {}
                }
            }
        }

        // 16-bit broadcast (`vpbroadcastw xmm/ymm/zmm, xmm/r32/[mem]`, 2B mem; AVX2 VEX or AVX-512BW + VL EVEX)
        Mnemonic::Vpbroadcastw if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                let is_evex = insn.encoding() == EncodingKind::EVEX || w == VecWidth::W512 || dst >= 16;
                match insn.op1_kind() {
                    OpKind::Register => {
                        if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            if is_evex || src >= 16 {
                                require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                            }
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                        if let Some((src, _gw)) = reg_to_gpr_sized(insn.op1_register()) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                            return Ok(Some(SafeOp::GprToVec { dst, src }));
                        }
                    }
                    OpKind::Memory => {
                        require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                        if is_evex {
                            require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U16,
                            allow_ctx_f32: false,
                        }));
                    }
                    _ => {}
                }
            }
        }

        // 64-bit integer broadcast (`vpbroadcastq xmm/ymm/zmm, xmm/r64/[mem]`, 8B mem or verified .rodata)
        Mnemonic::Vpbroadcastq if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                match insn.op1_kind() {
                    OpKind::Register => {
                        if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                        if let Some((src, _gw)) = reg_to_gpr_sized(insn.op1_register()) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            if w != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                            return Ok(Some(SafeOp::GprToVec { dst, src }));
                        }
                    }
                    OpKind::Memory => {
                        require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                        if insn.is_ip_rel_memory_operand() {
                            if insn.memory_base() != Register::RIP || insn.is_broadcast() {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    "RIP-relative vpbroadcastq must use 64-bit RIP without EVEX broadcast",
                                    None,
                                    Some(text.into()),
                                    None,
                                ));
                            }
                            let target = insn.ip_rel_memory_address();
                            if target < code_end as u64
                                || target.checked_add(8).is_none_or(|end| end > total_len as u64)
                            {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    format!(
                                        "RIP-relative vpbroadcastq target 0x{target:x} is outside verified .rodata pool [0x{code_end:x}, 0x{total_len:x})"
                                    ),
                                    Some(format!("target in [0x{code_end:x}, 0x{total_len:x})")),
                                    Some(format!("0x{target:x}")),
                                    None,
                                ));
                            }
                            return Ok(Some(SafeOp::VecZero { dst }));
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U64,
                            allow_ctx_f32: false,
                        }));
                    }
                    _ => {}
                }
            }
        }

        // Scalar f64 load `vmovsd xmm, [mem]` (or RIP-relative .rodata) and store `vmovsd [mem], xmm` (8-byte)
        Mnemonic::Vmovsd if op_count == 2 => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            match (insn.op0_kind(), insn.op1_kind()) {
                (OpKind::Register, OpKind::Memory) => {
                    if let Some((dst, VecWidth::W128)) = reg_to_vec(insn.op0_register()) {
                        require_vec_features(insn, contract, VecWidth::W128, &[dst], true, offset, text)?;
                        if insn.is_ip_rel_memory_operand() {
                            if insn.memory_base() != Register::RIP || insn.is_broadcast() {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    "RIP-relative vmovsd must use 64-bit RIP without EVEX broadcast",
                                    None,
                                    Some(text.into()),
                                    None,
                                ));
                            }
                            let target = insn.ip_rel_memory_address();
                            if target < code_end as u64
                                || !target
                                    .checked_add(8)
                                    .is_some_and(|end| end <= total_len as u64)
                            {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    format!(
                                        "RIP-relative vmovsd target 0x{target:x} is outside verified .rodata pool [0x{code_end:x}, 0x{total_len:x})"
                                    ),
                                    Some(format!("target in [0x{code_end:x}, 0x{total_len:x})")),
                                    Some(format!("0x{target:x}")),
                                    None,
                                ));
                            }
                            return Ok(Some(SafeOp::VecZero { dst }));
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U64,
                            allow_ctx_f32: false,
                        }));
                    }
                }
                (OpKind::Memory, OpKind::Register) => {
                    if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                        require_vec_features(insn, contract, VecWidth::W128, &[src], true, offset, text)?;
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecStore {
                            mem,
                            src,
                            size: MemSize::U64,
                            require_aligned: false,
                            is_non_temporal: false,
                        }));
                    }
                }
                _ => {}
            }
        }

        // Scalar f64 broadcast: `vbroadcastsd ymm/zmm, [mem]/xmm` (8-byte memory or verified .rodata)
        Mnemonic::Vbroadcastsd if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                if w != VecWidth::W128 {
                    if insn.op1_kind() == OpKind::Memory {
                        require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                        if insn.is_ip_rel_memory_operand() {
                            if insn.memory_base() != Register::RIP || insn.is_broadcast() {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    "RIP-relative vbroadcastsd must use 64-bit RIP without EVEX broadcast",
                                    None,
                                    Some(text.into()),
                                    None,
                                ));
                            }
                            let target = insn.ip_rel_memory_address();
                            if target < code_end as u64
                                || !target
                                    .checked_add(8)
                                    .is_some_and(|end| end <= total_len as u64)
                            {
                                return Err(Diagnostic::at_insn(
                                    DiagCode::ForbiddenInsn,
                                    offset,
                                    text,
                                    format!(
                                        "RIP-relative vbroadcastsd target 0x{target:x} is outside verified .rodata pool [0x{code_end:x}, 0x{total_len:x})"
                                    ),
                                    Some(format!("target in [0x{code_end:x}, 0x{total_len:x})")),
                                    Some(format!("0x{target:x}")),
                                    None,
                                ));
                            }
                            return Ok(Some(SafeOp::VecZero { dst }));
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size: MemSize::U64,
                            allow_ctx_f32: false,
                        }));
                    } else if insn.op1_kind() == OpKind::Register {
                        if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                }
            }
        }

        // Unary game/data SIMD math & float<->int conversions (`vsqrtps`, `vsqrtpd`, `vrsqrt14ps`, `vrcp14ps`, `vrcpps`, `vrsqrtps`, `vcvttps2dq`, `vcvtdq2ps`, `vcvtudq2ps`)
        Mnemonic::Vsqrtps
        | Mnemonic::Vsqrtpd
        | Mnemonic::Vrsqrt14ps
        | Mnemonic::Vrcp14ps
        | Mnemonic::Vrsqrtps
        | Mnemonic::Vrcpps
        | Mnemonic::Vcvttps2dq
        | Mnemonic::Vcvtdq2ps
        | Mnemonic::Vcvtudq2ps
        | Mnemonic::Vpabsb
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w0)) = reg_to_vec(insn.op0_register()) {
                if m == Mnemonic::Vpabsb {
                    if insn.op1_kind() != OpKind::Register {
                        return Ok(None);
                    }
                    if insn.encoding() == EncodingKind::EVEX || w0 == VecWidth::W512 || dst >= 16 {
                        require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                    }
                }
                if matches!(m, Mnemonic::Vrsqrt14ps | Mnemonic::Vrcp14ps | Mnemonic::Vcvtudq2ps) {
                    require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                    if w0 != VecWidth::W512 {
                        require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                    }
                    if m == Mnemonic::Vcvtudq2ps && insn.op1_kind() != OpKind::Register {
                        return Ok(None);
                    }
                }
                if matches!(m, Mnemonic::Vrsqrtps | Mnemonic::Vrcpps) {
                    // Pure VEX register-to-register AVX2 12-bit reciprocal / rsqrt only (no EVEX, no W512, no mem).
                    if insn.encoding() != EncodingKind::VEX
                        || w0 == VecWidth::W512
                        || insn.op1_kind() != OpKind::Register
                    {
                        return Ok(None);
                    }
                    require_feature(contract, CpuFeature::Avx2, offset, text)?;
                }
                if insn.op1_kind() == OpKind::Register {
                    if let Some((src, w1)) = reg_to_vec(insn.op1_register()) {
                        if w0 == w1 {
                            require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                } else if insn.op1_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w0, &[dst], false, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(Some(SafeOp::VecLoad {
                        dst,
                        mem,
                        size: vec_width_mem_size(w0),
                        allow_ctx_f32: false,
                    }));
                }
            }
        }

        // Mixed-width widening conversions (half-width src reg or 8B/16B/32B mem -> xmm/ymm/zmm):
        //   `vcvtps2pd`, `vcvtdq2pd`, `vcvtudq2pd` (EVEX-only), `vcvtph2ps` (VEX F16C or EVEX AVX-512F+VL)
        Mnemonic::Vcvtps2pd | Mnemonic::Vcvtdq2pd | Mnemonic::Vcvtudq2pd | Mnemonic::Vcvtph2ps
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w0)) = reg_to_vec(insn.op0_register()) {
                let expected_src_w = match w0 {
                    VecWidth::W128 | VecWidth::W256 => VecWidth::W128,
                    VecWidth::W512 => VecWidth::W256,
                };
                let mem_size = match w0 {
                    VecWidth::W128 => MemSize::U64,
                    VecWidth::W256 => MemSize::U128,
                    VecWidth::W512 => MemSize::U256,
                };
                if m == Mnemonic::Vcvtudq2pd && insn.encoding() != EncodingKind::EVEX {
                    return Ok(None);
                }
                if m == Mnemonic::Vcvtph2ps && insn.encoding() == EncodingKind::VEX {
                    require_feature(contract, CpuFeature::F16c, offset, text)?;
                }
                if insn.op1_kind() == OpKind::Register {
                    if let Some((src, w1)) = reg_to_vec(insn.op1_register()) {
                        if w1 == expected_src_w {
                            require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                } else if insn.op1_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w0, &[dst], false, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    return Ok(Some(SafeOp::VecLoad {
                        dst,
                        mem,
                        size: mem_size,
                        allow_ctx_f32: false,
                    }));
                }
            }
        }

        // Mixed-width narrowing conversions (xmm/ymm/zmm -> half-width dst xmm/ymm):
        //   `vcvtpd2ps`, `vcvttpd2dq`, `vpmovqd` (AVX-512F+VL, reg or 8/16/32B mem)
        Mnemonic::Vcvtpd2ps | Mnemonic::Vcvttpd2dq | Mnemonic::Vpmovqd
            if op_count == 2 && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((src, w1)) = reg_to_vec(insn.op1_register()) {
                let expected_dst_w = match w1 {
                    VecWidth::W128 | VecWidth::W256 => VecWidth::W128,
                    VecWidth::W512 => VecWidth::W256,
                };
                if m == Mnemonic::Vpmovqd && insn.encoding() != EncodingKind::EVEX {
                    return Ok(None);
                }
                if insn.op0_kind() == OpKind::Register {
                    if let Some((dst, w0)) = reg_to_vec(insn.op0_register()) {
                        if w0 == expected_dst_w {
                            require_vec_features(insn, contract, w1, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                } else if m == Mnemonic::Vpmovqd && insn.op0_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w1, &[src], false, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w1 {
                        VecWidth::W128 => MemSize::U64,
                        VecWidth::W256 => MemSize::U128,
                        VecWidth::W512 => MemSize::U256,
                    };
                    return Ok(Some(SafeOp::VecStore {
                        mem,
                        src,
                        size,
                        require_aligned: false,
                        is_non_temporal: false,
                    }));
                }
            }
        }

        // `vcvtps2ph dst_reg/[mem], src_vec, imm8` (f32 -> f16; VEX F16C or EVEX AVX-512F+VL)
        Mnemonic::Vcvtps2ph
            if op_count == 3 && insn.op1_kind() == OpKind::Register && insn.op2_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((src, w1)) = reg_to_vec(insn.op1_register()) {
                let expected_dst_w = match w1 {
                    VecWidth::W128 | VecWidth::W256 => VecWidth::W128,
                    VecWidth::W512 => VecWidth::W256,
                };
                if insn.encoding() == EncodingKind::VEX {
                    require_feature(contract, CpuFeature::F16c, offset, text)?;
                }
                if insn.op0_kind() == OpKind::Register {
                    if let Some((dst, w0)) = reg_to_vec(insn.op0_register()) {
                        if w0 == expected_dst_w {
                            require_vec_features(insn, contract, w1, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                } else if insn.op0_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w1, &[src], false, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w1 {
                        VecWidth::W128 => MemSize::U64,
                        VecWidth::W256 => MemSize::U128,
                        VecWidth::W512 => MemSize::U256,
                    };
                    return Ok(Some(SafeOp::VecStore {
                        mem,
                        src,
                        size,
                        require_aligned: false,
                        is_non_temporal: false,
                    }));
                }
            }
        }

        // 2x widening signed/unsigned integer loads & reg conversions:
        //   `vpmovzxdq`, `vpmovsxbw`, `vpmovzxbw`, `vpmovsxwd`, `vpmovzxwd` (W128->8B/xmm, W256->16B/xmm, W512->32B/ymm)
        Mnemonic::Vpmovzxdq
        | Mnemonic::Vpmovsxbw
        | Mnemonic::Vpmovzxbw
        | Mnemonic::Vpmovsxwd
        | Mnemonic::Vpmovzxwd
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                let is_bw = matches!(m, Mnemonic::Vpmovsxbw | Mnemonic::Vpmovzxbw);
                let is_evex = insn.encoding() == EncodingKind::EVEX || w == VecWidth::W512 || dst >= 16;
                if insn.op1_kind() == OpKind::Memory {
                    require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                    if is_bw && is_evex {
                        require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                    }
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w {
                        VecWidth::W128 => MemSize::U64,
                        VecWidth::W256 => MemSize::U128,
                        VecWidth::W512 => MemSize::U256,
                    };
                    return Ok(Some(SafeOp::VecLoad {
                        dst,
                        mem,
                        size,
                        allow_ctx_f32: false,
                    }));
                } else if insn.op1_kind() == OpKind::Register {
                    let expected_src_w = match w {
                        VecWidth::W128 | VecWidth::W256 => VecWidth::W128,
                        VecWidth::W512 => VecWidth::W256,
                    };
                    if let Some((src, w1)) = reg_to_vec(insn.op1_register()) {
                        if w1 == expected_src_w {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            if is_bw && (is_evex || src >= 16) {
                                require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                            }
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                }
            }
        }

        // 4x widening signed/unsigned integer loads (`vpmovzxbd`, `vpmovsxbd`, `vpmovsxwq`: W128->4B, W256->8B, W512->16B)
        Mnemonic::Vpmovzxbd | Mnemonic::Vpmovsxbd | Mnemonic::Vpmovsxwq
            if op_count == 2 && insn.op0_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                if insn.op1_kind() == OpKind::Memory {
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w {
                        VecWidth::W128 => MemSize::U32,
                        VecWidth::W256 => MemSize::U64,
                        VecWidth::W512 => MemSize::U128,
                    };
                    return Ok(Some(SafeOp::VecLoad {
                        dst,
                        mem,
                        size,
                        allow_ctx_f32: false,
                    }));
                } else if insn.op1_kind() == OpKind::Register {
                    if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                        require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                        return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                    }
                }
            }
        }

        // Zero-extending u8->u64 vector loads (`vpmovzxbq ymm/zmm, [mem]/xmm`, 4B for YMM / 8B for ZMM)
        Mnemonic::Vpmovzxbq if op_count == 2 && insn.op0_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((dst, w)) = reg_to_vec(insn.op0_register()) {
                if matches!(w, VecWidth::W256 | VecWidth::W512) {
                    require_vec_features(insn, contract, w, &[dst], false, offset, text)?;
                    if insn.op1_kind() == OpKind::Memory {
                        let mem = extract_mem(insn, offset, text)?;
                        let size = match w {
                            VecWidth::W256 => MemSize::U32,
                            VecWidth::W512 => MemSize::U64,
                            VecWidth::W128 => unreachable!(),
                        };
                        return Ok(Some(SafeOp::VecLoad {
                            dst,
                            mem,
                            size,
                            allow_ctx_f32: false,
                        }));
                    } else if insn.op1_kind() == OpKind::Register {
                        if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                            require_vec_features(insn, contract, w, &[dst, src], false, offset, text)?;
                            return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                        }
                    }
                }
            }
        }

        // Pure register-only in-register LUT permutes (`vpermd`, `vpermq`)
        Mnemonic::Vpermd | Mnemonic::Vpermq
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src1, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 {
                    if insn.op2_kind() == OpKind::Register {
                        if let Some((src2, w2)) = reg_to_vec(insn.op2_register()) {
                            if w0 == w2 {
                                if m == Mnemonic::Vpermq && insn.encoding() != EncodingKind::EVEX {
                                    return Ok(None);
                                }
                                require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                            }
                        }
                    } else if m == Mnemonic::Vpermq && insn.op2_kind() == OpKind::Immediate8 {
                        require_vec_features(insn, contract, w0, &[dst, src1], false, offset, text)?;
                        return Ok(Some(SafeOp::VecAlu2 { dst, src: src1 }));
                    }
                }
            }
        }

        // Hardware 1-cycle FP rounding (`vroundps/pd/ss/sd` VEX AVX2; `vrndscaleps/pd/ss/sd` EVEX AVX-512F+VL)
        Mnemonic::Vroundps | Mnemonic::Vroundpd | Mnemonic::Vrndscaleps | Mnemonic::Vrndscalepd
            if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 {
                    let is_evex_op = matches!(m, Mnemonic::Vrndscaleps | Mnemonic::Vrndscalepd);
                    if is_evex_op && insn.encoding() != EncodingKind::EVEX {
                        return Ok(None);
                    }
                    if !is_evex_op && (insn.encoding() != EncodingKind::VEX || w0 == VecWidth::W512) {
                        return Ok(None);
                    }
                    require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                    let imm = insn.immediate8();
                    if (imm & 0x08) == 0 || (!is_evex_op && imm > 0x0F) {
                        return Err(Diagnostic::at_insn(
                            DiagCode::ForbiddenInsn,
                            offset,
                            text,
                            format!(
                                "`{text}` requires imm8 precision-exception suppression bit (bit 3 = 0x08; got 0x{imm:02X})"
                            ),
                            Some("imm8 with bit 3 (SPE) set (e.g. 0x08..=0x0B)".into()),
                            Some(format!("0x{imm:02X}")),
                            Some("set bit 3 (0x08) in rounding imm8 to suppress precision exceptions"),
                        ));
                    }
                    return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                }
            }
        }

        Mnemonic::Vroundss | Mnemonic::Vroundsd | Mnemonic::Vrndscaless | Mnemonic::Vrndscalesd
            if op_count == 4
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, VecWidth::W128)), Some((src1, VecWidth::W128)), Some((src2, VecWidth::W128))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                let is_evex_op = matches!(m, Mnemonic::Vrndscaless | Mnemonic::Vrndscalesd);
                if is_evex_op && insn.encoding() != EncodingKind::EVEX {
                    return Ok(None);
                }
                if !is_evex_op && insn.encoding() != EncodingKind::VEX {
                    return Ok(None);
                }
                require_vec_features(insn, contract, VecWidth::W128, &[dst, src1, src2], true, offset, text)?;
                let imm = insn.immediate8();
                if (imm & 0x08) == 0 || (!is_evex_op && imm > 0x0F) {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        text,
                        format!(
                            "`{text}` requires imm8 precision-exception suppression bit (bit 3 = 0x08; got 0x{imm:02X})"
                        ),
                        Some("imm8 with bit 3 (SPE) set (e.g. 0x08..=0x0B)".into()),
                        Some(format!("0x{imm:02X}")),
                        Some("set bit 3 (0x08) in rounding imm8 to suppress precision exceptions"),
                    ));
                }
                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
            }
        }

        // Saturating u32->u8 narrowing store/pack (`vpmovusdb [mem]/xmm, xmm/ymm/zmm`, EVEX AVX-512F + VL)
        Mnemonic::Vpmovusdb if op_count == 2 && insn.op1_kind() == OpKind::Register => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let Some((src, w)) = reg_to_vec(insn.op1_register()) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                if w != VecWidth::W512 {
                    require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                }
                if insn.op0_kind() == OpKind::Memory {
                    let mem = extract_mem(insn, offset, text)?;
                    let size = match w {
                        VecWidth::W128 => MemSize::U32,
                        VecWidth::W256 => MemSize::U64,
                        VecWidth::W512 => MemSize::U128,
                    };
                    return Ok(Some(SafeOp::VecStore {
                        mem,
                        src,
                        size,
                        require_aligned: false,
                        is_non_temporal: false,
                    }));
                } else if insn.op0_kind() == OpKind::Register {
                    if let Some((dst, VecWidth::W128)) = reg_to_vec(insn.op0_register()) {
                        return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                    }
                }
            }
        }

        // Idiomatic zeroing & 3-operand pure vector ALU (f32, f64, u32, u64, u8 byte-SIMD)
        Mnemonic::Vpxor
        | Mnemonic::Vpxord
        | Mnemonic::Vpxorq
        | Mnemonic::Vxorps
        | Mnemonic::Vxorpd
        | Mnemonic::Vpaddd
        | Mnemonic::Vpsubd
        | Mnemonic::Vpaddq
        | Mnemonic::Vpsubq
        | Mnemonic::Vpmulld
        | Mnemonic::Vpmuludq
        | Mnemonic::Vpminsd
        | Mnemonic::Vpmaxsd
        | Mnemonic::Vpminud
        | Mnemonic::Vpmaxud
        | Mnemonic::Vpminsq
        | Mnemonic::Vpmaxsq
        | Mnemonic::Vpminuq
        | Mnemonic::Vpmaxuq
        | Mnemonic::Vpaddw
        | Mnemonic::Vpsubw
        | Mnemonic::Vpmullw
        | Mnemonic::Vpsignb
        | Mnemonic::Vpackuswb
        | Mnemonic::Vpunpcklbw
        | Mnemonic::Vpunpckhbw
        | Mnemonic::Vpshufb
        | Mnemonic::Vpmaxub
        | Mnemonic::Vpminub
        | Mnemonic::Vpsubusb
        | Mnemonic::Vpaddusb
        | Mnemonic::Vpand
        | Mnemonic::Vpandn
        | Mnemonic::Vpandd
        | Mnemonic::Vpandq
        | Mnemonic::Vpandnd
        | Mnemonic::Vpandnq
        | Mnemonic::Vpor
        | Mnemonic::Vpord
        | Mnemonic::Vporq
        | Mnemonic::Vaddps
        | Mnemonic::Vsubps
        | Mnemonic::Vmulps
        | Mnemonic::Vdivps
        | Mnemonic::Vaddpd
        | Mnemonic::Vsubpd
        | Mnemonic::Vmulpd
        | Mnemonic::Vdivpd
        | Mnemonic::Vaddss
        | Mnemonic::Vsubss
        | Mnemonic::Vmulss
        | Mnemonic::Vdivss
        | Mnemonic::Vminss
        | Mnemonic::Vmaxss
        | Mnemonic::Vsqrtss
        | Mnemonic::Vaddsd
        | Mnemonic::Vsubsd
        | Mnemonic::Vmulsd
        | Mnemonic::Vdivsd
        | Mnemonic::Vminsd
        | Mnemonic::Vmaxsd
        | Mnemonic::Vsqrtsd
        | Mnemonic::Vcvtsd2ss
        | Mnemonic::Vcvtss2sd
        | Mnemonic::Vmovhlps
        | Mnemonic::Vandps
        | Mnemonic::Vandnps
        | Mnemonic::Vorps
        | Mnemonic::Vandpd
        | Mnemonic::Vandnpd
        | Mnemonic::Vorpd
        | Mnemonic::Vminps
        | Mnemonic::Vmaxps
        | Mnemonic::Vminpd
        | Mnemonic::Vmaxpd
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src1, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 {
                    let is_scalar_ss_sd = matches!(
                        m,
                        Mnemonic::Vaddss
                            | Mnemonic::Vsubss
                            | Mnemonic::Vmulss
                            | Mnemonic::Vdivss
                            | Mnemonic::Vminss
                            | Mnemonic::Vmaxss
                            | Mnemonic::Vsqrtss
                            | Mnemonic::Vaddsd
                            | Mnemonic::Vsubsd
                            | Mnemonic::Vmulsd
                            | Mnemonic::Vdivsd
                            | Mnemonic::Vminsd
                            | Mnemonic::Vmaxsd
                            | Mnemonic::Vsqrtsd
                            | Mnemonic::Vcvtsd2ss
                            | Mnemonic::Vcvtss2sd
                    );
                    let is_evex = insn.encoding() == EncodingKind::EVEX;
                    if m == Mnemonic::Vpsignb && (is_evex || w0 == VecWidth::W512) {
                        return Ok(None);
                    }
                    if insn.op2_kind() == OpKind::Register {
                        if let Some((src2, w2)) = reg_to_vec(insn.op2_register()) {
                            if w0 == w2 {
                                require_vec_features(
                                    insn,
                                    contract,
                                    w0,
                                    &[dst, src1, src2],
                                    is_scalar_ss_sd,
                                    offset,
                                    text,
                                )?;
                                let evex_any = is_evex || w0 == VecWidth::W512 || dst >= 16 || src1 >= 16 || src2 >= 16;
                                if matches!(
                                    m,
                                    Mnemonic::Vpxord
                                        | Mnemonic::Vpxorq
                                        | Mnemonic::Vpandd
                                        | Mnemonic::Vpandq
                                        | Mnemonic::Vpandnd
                                        | Mnemonic::Vpandnq
                                        | Mnemonic::Vpord
                                        | Mnemonic::Vporq
                                        | Mnemonic::Vpminsq
                                        | Mnemonic::Vpmaxsq
                                        | Mnemonic::Vpminuq
                                        | Mnemonic::Vpmaxuq
                                ) {
                                    require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                                    if w0 != VecWidth::W512 {
                                        require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                                    }
                                }
                                if matches!(
                                    m,
                                    Mnemonic::Vandps
                                        | Mnemonic::Vandnps
                                        | Mnemonic::Vorps
                                        | Mnemonic::Vxorps
                                        | Mnemonic::Vandpd
                                        | Mnemonic::Vandnpd
                                        | Mnemonic::Vorpd
                                        | Mnemonic::Vxorpd
                                ) && evex_any
                                {
                                    require_feature(contract, CpuFeature::Avx512Dq, offset, text)?;
                                }
                                if matches!(
                                    m,
                                    Mnemonic::Vpshufb
                                        | Mnemonic::Vpmaxub
                                        | Mnemonic::Vpminub
                                        | Mnemonic::Vpsubusb
                                        | Mnemonic::Vpaddusb
                                        | Mnemonic::Vpaddw
                                        | Mnemonic::Vpsubw
                                        | Mnemonic::Vpmullw
                                        | Mnemonic::Vpackuswb
                                        | Mnemonic::Vpunpcklbw
                                        | Mnemonic::Vpunpckhbw
                                ) && evex_any
                                {
                                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                                }
                                // Idiomatic zeroing: `vpxor/vpxord/vxorps/vxorpd dst, r, r` works even if `r` was Uninit!
                                if src1 == src2
                                    && matches!(
                                        m,
                                        Mnemonic::Vpxor
                                            | Mnemonic::Vpxord
                                            | Mnemonic::Vpxorq
                                            | Mnemonic::Vxorps
                                            | Mnemonic::Vxorpd
                                    )
                                {
                                    return Ok(Some(SafeOp::VecZero { dst }));
                                }
                                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                            }
                        }
                    } else if insn.op2_kind() == OpKind::Memory {
                        require_vec_features(
                            insn,
                            contract,
                            w0,
                            &[dst, src1],
                            is_scalar_ss_sd,
                            offset,
                            text,
                        )?;
                        let evex_any = is_evex || w0 == VecWidth::W512 || dst >= 16 || src1 >= 16;
                        if matches!(
                            m,
                            Mnemonic::Vpxord
                                | Mnemonic::Vpxorq
                                | Mnemonic::Vpandd
                                | Mnemonic::Vpandq
                                | Mnemonic::Vpandnd
                                | Mnemonic::Vpandnq
                                | Mnemonic::Vpord
                                | Mnemonic::Vporq
                                | Mnemonic::Vpminsq
                                | Mnemonic::Vpmaxsq
                                | Mnemonic::Vpminuq
                                | Mnemonic::Vpmaxuq
                        ) {
                            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                            if w0 != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                        }
                        if matches!(
                            m,
                            Mnemonic::Vandps
                                | Mnemonic::Vandnps
                                | Mnemonic::Vorps
                                | Mnemonic::Vxorps
                                | Mnemonic::Vandpd
                                | Mnemonic::Vandnpd
                                | Mnemonic::Vorpd
                                | Mnemonic::Vxorpd
                        ) && evex_any
                        {
                            require_feature(contract, CpuFeature::Avx512Dq, offset, text)?;
                        }
                        if matches!(
                            m,
                            Mnemonic::Vpshufb
                                | Mnemonic::Vpmaxub
                                | Mnemonic::Vpminub
                                | Mnemonic::Vpsubusb
                                | Mnemonic::Vpaddusb
                                | Mnemonic::Vpaddw
                                | Mnemonic::Vpsubw
                                | Mnemonic::Vpmullw
                                | Mnemonic::Vpackuswb
                                | Mnemonic::Vpunpcklbw
                                | Mnemonic::Vpunpckhbw
                        ) && evex_any
                        {
                            require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        let size = if matches!(
                            m,
                            Mnemonic::Vaddss
                                | Mnemonic::Vsubss
                                | Mnemonic::Vmulss
                                | Mnemonic::Vdivss
                                | Mnemonic::Vminss
                                | Mnemonic::Vmaxss
                                | Mnemonic::Vsqrtss
                                | Mnemonic::Vcvtss2sd
                        ) {
                            MemSize::U32
                        } else if matches!(
                            m,
                            Mnemonic::Vaddsd
                                | Mnemonic::Vsubsd
                                | Mnemonic::Vmulsd
                                | Mnemonic::Vdivsd
                                | Mnemonic::Vminsd
                                | Mnemonic::Vmaxsd
                                | Mnemonic::Vsqrtsd
                                | Mnemonic::Vcvtsd2ss
                        ) {
                            MemSize::U64
                        } else {
                            vec_width_mem_size(w0)
                        };
                        return Ok(Some(SafeOp::VecAlu3Mem {
                            dst,
                            src1,
                            mem,
                            size,
                        }));
                    }
                }
            }
        }

        // Fused multiply-add/sub: `vfmadd/vfmsub/vfnmadd/vfnmsub{231,213}ps/pd/ss/sd`
        Mnemonic::Vfmadd231ps
        | Mnemonic::Vfmsub231ps
        | Mnemonic::Vfnmadd231ps
        | Mnemonic::Vfnmsub231ps
        | Mnemonic::Vfmadd213ps
        | Mnemonic::Vfmsub213ps
        | Mnemonic::Vfnmadd213ps
        | Mnemonic::Vfnmsub213ps
        | Mnemonic::Vfmadd231pd
        | Mnemonic::Vfmsub231pd
        | Mnemonic::Vfnmadd231pd
        | Mnemonic::Vfnmsub231pd
        | Mnemonic::Vfmadd213pd
        | Mnemonic::Vfmsub213pd
        | Mnemonic::Vfnmadd213pd
        | Mnemonic::Vfnmsub213pd
        | Mnemonic::Vfmadd231ss
        | Mnemonic::Vfmadd231sd
        | Mnemonic::Vfmsub231sd
        | Mnemonic::Vfnmadd231sd
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src1, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 {
                    let is_scalar_fma = matches!(
                        m,
                        Mnemonic::Vfmadd231ss
                            | Mnemonic::Vfmadd231sd
                            | Mnemonic::Vfmsub231sd
                            | Mnemonic::Vfnmadd231sd
                    );
                    if insn.encoding() != EncodingKind::EVEX {
                        require_feature(contract, CpuFeature::Fma, offset, text)?;
                    }
                    if insn.op2_kind() == OpKind::Register {
                        if let Some((src2, w2)) = reg_to_vec(insn.op2_register()) {
                            if w0 == w2 {
                                require_vec_features(
                                    insn,
                                    contract,
                                    w0,
                                    &[dst, src1, src2],
                                    is_scalar_fma,
                                    offset,
                                    text,
                                )?;
                                return Ok(Some(SafeOp::VecFmaRR { dst, src1, src2 }));
                            }
                        }
                    } else if insn.op2_kind() == OpKind::Memory {
                        require_vec_features(
                            insn,
                            contract,
                            w0,
                            &[dst, src1],
                            is_scalar_fma,
                            offset,
                            text,
                        )?;
                        let mem = extract_mem(insn, offset, text)?;
                        let size = if matches!(m, Mnemonic::Vfmadd231ss) {
                            MemSize::U32
                        } else if matches!(
                            m,
                            Mnemonic::Vfmadd231sd
                                | Mnemonic::Vfmsub231sd
                                | Mnemonic::Vfnmadd231sd
                        ) {
                            MemSize::U64
                        } else {
                            vec_width_mem_size(w0)
                        };
                        return Ok(Some(SafeOp::VecFmaRM {
                            dst,
                            src1,
                            mem,
                            size,
                        }));
                    }
                }
            }
        }

        // VEX register-only 4-operand AVX2 variable float blend (`vblendvps/vblendvpd dst, false_src, true_src, mask`)
        Mnemonic::Vblendvps | Mnemonic::Vblendvpd
            if op_count == 4
                && insn.encoding() == EncodingKind::VEX
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src1, w1)), Some((src2, w2)), Some((src3, w3))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
                reg_to_vec(insn.op3_register()),
            ) {
                if w0 == w1 && w0 == w2 && w0 == w3 && matches!(w0, VecWidth::W128 | VecWidth::W256) {
                    require_feature(contract, CpuFeature::Avx2, offset, text)?;
                    require_vec_features(insn, contract, w0, &[dst, src1, src2, src3], false, offset, text)?;
                    return Ok(Some(SafeOp::VecAlu4 { dst, src1, src2, src3 }));
                }
            }
        }

        // AVX-512 masked float blend: `vblendmps/vblendmpd dst{k1}, src1, src2`
        Mnemonic::Vblendmps | Mnemonic::Vblendmpd
            if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            if insn.zeroing_masking() {
                return Err(Diagnostic::at_insn(
                    DiagCode::ForbiddenInsn,
                    offset,
                    text,
                    "vblendmps does not allow zeroing masking",
                    Some("merge-masked vblendmps dst{kN}, src1, src2".into()),
                    Some(text.into()),
                    None,
                ));
            }
            if let (Some((dst, w0)), Some((src1, w1)), Some((src2, w2))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                if w0 == w1 && w0 == w2 {
                    require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                    if w0 != VecWidth::W512 {
                        require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                    }
                    require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                    let mask_k = if insn.op_mask() != Register::None {
                        reg_to_mask(insn.op_mask())
                    } else {
                        None
                    };
                    return Ok(Some(SafeOp::VecBlendMask {
                        dst,
                        mask_k,
                        src1,
                        src2,
                    }));
                }
            }
        }

        // Horizontal reduction helpers: lane extracts, byte shifts, `vmovshdup`
        Mnemonic::Vextracti128 | Mnemonic::Vextractf128
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, VecWidth::W128)), Some((src, VecWidth::W256))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                require_vec_features(insn, contract, VecWidth::W256, &[dst, src], false, offset, text)?;
                return Ok(Some(SafeOp::VecAlu2 { dst, src }));
            }
        }

        Mnemonic::Vextracti64x4 | Mnemonic::Vextractf32x8
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, VecWidth::W256)), Some((src, VecWidth::W512))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                if m == Mnemonic::Vextractf32x8 {
                    require_feature(contract, CpuFeature::Avx512Dq, offset, text)?;
                }
                return Ok(Some(SafeOp::VecAlu2 { dst, src }));
            }
        }

        Mnemonic::Vinserti128
            if op_count == 4
                && insn.encoding() == EncodingKind::VEX
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, VecWidth::W256)), Some((src1, VecWidth::W256)), Some((src2, VecWidth::W128))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                require_vec_features(insn, contract, VecWidth::W256, &[dst, src1, src2], false, offset, text)?;
                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
            }
        }

        Mnemonic::Vinserti64x4
            if op_count == 4
                && insn.encoding() == EncodingKind::EVEX
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, VecWidth::W512)), Some((src1, VecWidth::W512)), Some((src2, VecWidth::W256))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
            }
        }

        Mnemonic::Vpsrldq
        | Mnemonic::Vpslld
        | Mnemonic::Vpsrld
        | Mnemonic::Vpsllq
        | Mnemonic::Vpsrlq
        | Mnemonic::Vpsraq
        | Mnemonic::Vpsllw
        | Mnemonic::Vpsrlw
        | Mnemonic::Vpsraw
        | Mnemonic::Vpshufd
            if op_count == 3 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 && insn.op2_kind() == OpKind::Immediate8 {
                    if m == Mnemonic::Vpsraq && insn.encoding() != EncodingKind::EVEX {
                        return Ok(None);
                    }
                    require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                    let evex_any = insn.encoding() == EncodingKind::EVEX
                        || w0 == VecWidth::W512
                        || dst >= 16
                        || src >= 16;
                    if matches!(
                        m,
                        Mnemonic::Vpsrldq | Mnemonic::Vpsllw | Mnemonic::Vpsrlw | Mnemonic::Vpsraw
                    ) && evex_any
                    {
                        require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                    }
                    return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                }
            }
        }

        Mnemonic::Vmovshdup
            if op_count == 2 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                if w0 == w1 {
                    require_vec_features(insn, contract, w0, &[dst, src], false, offset, text)?;
                    return Ok(Some(SafeOp::VecAlu2 { dst, src }));
                }
            }
        }

        // Vector <-> GPR/memory 32/64-bit transfers: `vmovq r64/[mem], xmm`, `vmovd r32/[mem], xmm`, `vmovd/q xmm, r32/r64`
        Mnemonic::Vmovq | Mnemonic::Vmovd if op_count == 2 => {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if insn.op0_kind() == OpKind::Memory && insn.op1_kind() == OpKind::Register {
                if let Some((src, VecWidth::W128)) = reg_to_vec(insn.op1_register()) {
                    require_vec_features(insn, contract, VecWidth::W128, &[src], true, offset, text)?;
                    let mem = extract_mem(insn, offset, text)?;
                    let size = if m == Mnemonic::Vmovd { MemSize::U32 } else { MemSize::U64 };
                    return Ok(Some(SafeOp::VecStore {
                        mem,
                        src,
                        size,
                        require_aligned: false,
                        is_non_temporal: false,
                    }));
                }
            }
            if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register {
                if let (Some((dst, _w)), Some((src, VecWidth::W128))) = (
                    reg_to_gpr_sized(insn.op0_register()),
                    reg_to_vec(insn.op1_register()),
                ) {
                    reject_rsp_write(dst, offset, text)?;
                    require_vec_features(insn, contract, VecWidth::W128, &[src], true, offset, text)?;
                    let max_u64 = if m == Mnemonic::Vmovd {
                        u32::MAX as u64
                    } else {
                        u64::MAX
                    };
                    return Ok(Some(SafeOp::VecToGpr { dst, src, max_u64 }));
                }
                if let (Some((dst, VecWidth::W128)), Some((src, _w))) = (
                    reg_to_vec(insn.op0_register()),
                    reg_to_gpr_sized(insn.op1_register()),
                ) {
                    require_vec_features(insn, contract, VecWidth::W128, &[dst], true, offset, text)?;
                    return Ok(Some(SafeOp::GprToVec { dst, src }));
                }
            }
        }

        Mnemonic::Vmovmskps | Mnemonic::Vmovmskpd | Mnemonic::Vpmovmskb
            if op_count == 2 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, _gw)), Some((src, vw))) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                reject_rsp_write(dst, offset, text)?;
                require_vec_features(insn, contract, vw, &[src], false, offset, text)?;
                let max_u64 = match (m, vw) {
                    (Mnemonic::Vmovmskpd, VecWidth::W128) => 0x3,
                    (Mnemonic::Vmovmskpd, VecWidth::W256) => 0xF,
                    (Mnemonic::Vmovmskps, VecWidth::W128) => 0xF,
                    (Mnemonic::Vmovmskps, VecWidth::W256) => 0xFF,
                    (Mnemonic::Vpmovmskb, VecWidth::W128) => 0xFFFF,
                    (Mnemonic::Vpmovmskb, VecWidth::W256) => u32::MAX as u64,
                    (_, VecWidth::W512) => return Ok(None),
                    _ => unreachable!(),
                };
                return Ok(Some(SafeOp::VecToGpr { dst, src, max_u64 }));
            }
        }

        // Pure register-only sliding-window vector alignments:
        //  - `valignd dst, src1, src2, imm8` (AVX-512F, +VL for 128/256)
        //  - `vpalignr dst, src1, src2, imm8` (AVX2 for VEX 128/256; AVX-512BW + VL for EVEX)
        Mnemonic::Valignd | Mnemonic::Vpalignr
            if op_count == 4
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Immediate8 =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, w0)), Some((src1, w1)), Some((src2, w2))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                if w0 == w1 && w0 == w2 {
                    if m == Mnemonic::Valignd {
                        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                        if w0 != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                    } else if insn.encoding() == EncodingKind::EVEX
                        || w0 == VecWidth::W512
                        || dst >= 16
                        || src1 >= 16
                        || src2 >= 16
                    {
                        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                        require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                        if w0 != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                    } else {
                        require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                    }
                    return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                }
            }
        }

        // 32-bit & 64-bit integer vector comparisons (`vpcmpeqd`/`vpcmpgtd`/`vpcmpeqq`/`vpcmpgtq`):
        //  - AVX2 VEX form: `xmm/ymm, xmm/ymm, xmm/ymm`
        //  - AVX-512F (+VL) mask form: `k_dst[{k_merge}], zmm/ymm/xmm, zmm/ymm/xmm`
        Mnemonic::Vpcmpeqd | Mnemonic::Vpcmpgtd | Mnemonic::Vpcmpeqq | Mnemonic::Vpcmpgtq
            if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            if let Some(dst_k) = reg_to_mask(insn.op0_register()) {
                if insn.zeroing_masking() {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        text,
                        "vpcmpeqd/vpcmpgtd mask form does not allow zeroing masking",
                        Some("vpcmpeqd/vpcmpgtd k_dst[{k_merge}], vec, vec".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                if let (Some((src1, w1)), Some((src2, w2))) = (
                    reg_to_vec(insn.op1_register()),
                    reg_to_vec(insn.op2_register()),
                ) {
                    if w1 == w2 {
                        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                        if w1 != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                        let merge_k = if insn.op_mask() != Register::None {
                            reg_to_mask(insn.op_mask())
                        } else {
                            None
                        };
                        return Ok(Some(SafeOp::VecCmpMask {
                            dst_k,
                            merge_k,
                            src1,
                            src2: Some(src2),
                            mem: None,
                        }));
                    }
                }
            } else if let (Some((dst, w0)), Some((src1, w1)), Some((src2, w2))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                reject_opmask_if_unexpected(insn, offset, text)?;
                if w0 == w1 && w0 == w2 && w0 != VecWidth::W512 && insn.encoding() == EncodingKind::VEX {
                    require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                    return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                }
            }
        }

        // AVX-512F 32-bit & 64-bit signed/unsigned integer compare with imm8 predicate (`vpcmpd`/`vpcmpud`/`vpcmpq`/`vpcmpuq`)
        Mnemonic::Vpcmpd | Mnemonic::Vpcmpud | Mnemonic::Vpcmpq | Mnemonic::Vpcmpuq
            if op_count == 4
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register
                && insn.op3_kind() == OpKind::Immediate8 =>
        {
            if let Some(dst_k) = reg_to_mask(insn.op0_register()) {
                if insn.zeroing_masking() {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        text,
                        "vpcmpd/vpcmpud mask form does not allow zeroing masking",
                        Some("vpcmpd/vpcmpud k_dst[{k_merge}], vec, vec, imm8".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                if let (Some((src1, w1)), Some((src2, w2))) = (
                    reg_to_vec(insn.op1_register()),
                    reg_to_vec(insn.op2_register()),
                ) {
                    if w1 == w2 {
                        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                        if w1 != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                        let merge_k = if insn.op_mask() != Register::None {
                            reg_to_mask(insn.op_mask())
                        } else {
                            None
                        };
                        return Ok(Some(SafeOp::VecCmpMask {
                            dst_k,
                            merge_k,
                            src1,
                            src2: Some(src2),
                            mem: None,
                        }));
                    }
                }
            }
        }

        // Byte-vector equality compare (`vpcmpeqb`):
        //  - AVX2 VEX form: `vpcmpeqb xmm/ymm, xmm/ymm, xmm/ymm`
        //  - AVX-512BW mask form: `vpcmpeqb k_dst[{k_merge}], zmm/ymm/xmm, zmm/ymm/xmm`
        Mnemonic::Vpcmpeqb
            if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            if let Some(dst_k) = reg_to_mask(insn.op0_register()) {
                if insn.zeroing_masking() {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        text,
                        "vpcmpeqb mask form does not allow zeroing masking",
                        Some("vpcmpeqb k_dst[{k_merge}], vec, vec".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                if let (Some((src1, w1)), Some((src2, w2))) = (
                    reg_to_vec(insn.op1_register()),
                    reg_to_vec(insn.op2_register()),
                ) {
                    if w1 == w2 {
                        require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                        require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                        if w1 != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                        let merge_k = if insn.op_mask() != Register::None {
                            reg_to_mask(insn.op_mask())
                        } else {
                            None
                        };
                        return Ok(Some(SafeOp::VecCmpMask {
                            dst_k,
                            merge_k,
                            src1,
                            src2: Some(src2),
                            mem: None,
                        }));
                    }
                }
            } else if let (Some((dst, w0)), Some((src1, w1)), Some((src2, w2))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
                reg_to_vec(insn.op2_register()),
            ) {
                reject_opmask_if_unexpected(insn, offset, text)?;
                if w0 == w1 && w0 == w2 && w0 != VecWidth::W512 {
                    require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                    return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                }
            }
        }

        // Vector float comparisons (`vcmpps` / `vcmppd`):
        //  - AVX2 form: `vcmpps/vcmppd ymm, ymm, ymm/[mem], imm8`
        //  - AVX-512 mask form: `vcmpps/vcmppd k_dst[{k_merge}], zmm, zmm/[mem], imm8`
        Mnemonic::Vcmpps | Mnemonic::Vcmppd if op_count == 4 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register => {
            if let Some(dst_k) = reg_to_mask(insn.op0_register()) {
                if insn.zeroing_masking() {
                    return Err(Diagnostic::at_insn(
                        DiagCode::ForbiddenInsn,
                        offset,
                        text,
                        "vcmpps mask form does not allow zeroing masking",
                        Some("vcmpps k_dst[{k_merge}], vec, vec/[mem], imm8".into()),
                        Some(text.into()),
                        None,
                    ));
                }
                if let Some((src1, w1)) = reg_to_vec(insn.op1_register()) {
                    require_vec_features(insn, contract, w1, &[src1], false, offset, text)?;
                    require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                    if w1 != VecWidth::W512 {
                        require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                    }
                    let merge_k = if insn.op_mask() != Register::None {
                        reg_to_mask(insn.op_mask())
                    } else {
                        None
                    };
                    if insn.op2_kind() == OpKind::Register {
                        if let Some((src2, w2)) = reg_to_vec(insn.op2_register()) {
                            if w1 == w2 {
                                require_vec_features(insn, contract, w1, &[src1, src2], false, offset, text)?;
                                return Ok(Some(SafeOp::VecCmpMask {
                                    dst_k,
                                    merge_k,
                                    src1,
                                    src2: Some(src2),
                                    mem: None,
                                }));
                            }
                        }
                    } else if insn.op2_kind() == OpKind::Memory {
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecCmpMask {
                            dst_k,
                            merge_k,
                            src1,
                            src2: None,
                            mem: Some((mem, vec_width_mem_size(w1))),
                        }));
                    }
                }
            } else if let (Some((dst, w0)), Some((src1, w1))) = (
                reg_to_vec(insn.op0_register()),
                reg_to_vec(insn.op1_register()),
            ) {
                reject_opmask_if_unexpected(insn, offset, text)?;
                if w0 == w1 && w0 != VecWidth::W512 {
                    if insn.op2_kind() == OpKind::Register {
                        if let Some((src2, w2)) = reg_to_vec(insn.op2_register()) {
                            if w0 == w2 {
                                require_vec_features(insn, contract, w0, &[dst, src1, src2], false, offset, text)?;
                                return Ok(Some(SafeOp::VecAlu3 { dst, src1, src2 }));
                            }
                        }
                    } else if insn.op2_kind() == OpKind::Memory {
                        require_vec_features(insn, contract, w0, &[dst, src1], false, offset, text)?;
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecAlu3Mem {
                            dst,
                            src1,
                            mem,
                            size: vec_width_mem_size(w0),
                        }));
                    }
                }
            }
        }

        // AVX-512 opmask instructions: `kandw/q`, `kandnw/q`, `korw/q`, `kxorw/q`, `knotw/q`, `kmovw/q r, k`, `vpmovm2b/d/q`
        Mnemonic::Kandw
        | Mnemonic::Kandnw
        | Mnemonic::Korw
        | Mnemonic::Kxorw
        | Mnemonic::Kandq
        | Mnemonic::Kandnq
        | Mnemonic::Korq
        | Mnemonic::Kxorq
            if op_count == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some(dst_k), Some(src1_k), Some(src2_k)) = (
                reg_to_mask(insn.op0_register()),
                reg_to_mask(insn.op1_register()),
                reg_to_mask(insn.op2_register()),
            ) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                if matches!(m, Mnemonic::Kandq | Mnemonic::Kandnq | Mnemonic::Korq | Mnemonic::Kxorq) {
                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                }
                return Ok(Some(SafeOp::MaskAlu {
                    dst_k,
                    src1_k,
                    src2_k,
                }));
            }
        }

        Mnemonic::Knotw | Mnemonic::Knotq
            if op_count == 2 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some(dst_k), Some(src_k)) = (
                reg_to_mask(insn.op0_register()),
                reg_to_mask(insn.op1_register()),
            ) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                if m == Mnemonic::Knotq {
                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                }
                return Ok(Some(SafeOp::MaskNot { dst_k, src_k }));
            }
        }

        Mnemonic::Kmovw | Mnemonic::Kmovq
            if op_count == 2 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst, _gw)), Some(src_k)) = (
                reg_to_gpr_sized(insn.op0_register()),
                reg_to_mask(insn.op1_register()),
            ) {
                reject_rsp_write(dst, offset, text)?;
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                let max_u64 = if m == Mnemonic::Kmovq {
                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                    u64::MAX
                } else {
                    u16::MAX as u64
                };
                return Ok(Some(SafeOp::MaskToGpr { dst, src_k, max_u64 }));
            }
        }

        Mnemonic::Vpmovm2b | Mnemonic::Vpmovm2d | Mnemonic::Vpmovm2q
            if op_count == 2 && insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            reject_opmask_if_unexpected(insn, offset, text)?;
            if let (Some((dst_vec, w)), Some(src_k)) = (
                reg_to_vec(insn.op0_register()),
                reg_to_mask(insn.op1_register()),
            ) {
                require_feature(contract, CpuFeature::Avx512F, offset, text)?;
                if m == Mnemonic::Vpmovm2b {
                    require_feature(contract, CpuFeature::Avx512Bw, offset, text)?;
                } else {
                    require_feature(contract, CpuFeature::Avx512Dq, offset, text)?;
                }
                if w != VecWidth::W512 {
                    require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                }
                return Ok(Some(SafeOp::MaskToVec { dst_vec, src_k }));
            }
        }

        // AVX-512 32-bit & 64-bit stream compaction: `vpcompressd`/`vpcompressq`
        Mnemonic::Vpcompressd | Mnemonic::Vpcompressq if op_count == 2 => {
            require_feature(contract, CpuFeature::Avx512F, offset, text)?;
            let mask_k = if insn.op_mask() != Register::None {
                reg_to_mask(insn.op_mask())
            } else {
                None
            };
            match (insn.op0_kind(), insn.op1_kind()) {
                (OpKind::Register, OpKind::Register) => {
                    if let (Some((dst, w0)), Some((src, w1))) = (
                        reg_to_vec(insn.op0_register()),
                        reg_to_vec(insn.op1_register()),
                    ) {
                        if w0 == w1 {
                            
                            if w0 != VecWidth::W512 {
                                require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                            }
                            return Ok(Some(SafeOp::VecCompressReg {
                                dst,
                                src,
                                mask_k,
                                zeroing: insn.zeroing_masking(),
                            }));
                        }
                    }
                }
                (OpKind::Memory, OpKind::Register) => {
                    if let Some((src, w)) = reg_to_vec(insn.op1_register()) {
                        if w != VecWidth::W512 {
                            require_feature(contract, CpuFeature::Avx512Vl, offset, text)?;
                        }
                        if insn.zeroing_masking() {
                            return Ok(None);
                        }
                        let mem = extract_mem(insn, offset, text)?;
                        return Ok(Some(SafeOp::VecCompressMem {
                            mem,
                            src,
                            mask_k,
                            size: vec_width_mem_size(w),
                        }));
                    }
                }
                _ => {}
            }
        }

        _ => {}
    }

    Ok(None)
}

