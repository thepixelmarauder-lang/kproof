#![forbid(unsafe_code)]

//! In-crate TCB integration coverage suite closing audit findings F-001..F-004 without
//! modifying any of the 13 frozen TCB source files (`kproof-policy-v0.15.0`).
//!
//! Covers:
//! - F-001: AArch64 decoder positive + negative corpus and `disassemble_for_arch`
//! - F-002: `check/step.rs` & `domain/state.rs` subsumption/transfer edge branches
//! - F-003: `SafeOp::Cbz` / `cbnz` (`W32` & `W64`), `refine_reg_zero`, and `MissingTerminator`
//! - F-004: `SymFact::RegLeReg` / `SymFact::RegLtReg` evaluation in `check_subsumes`,
//!   `from_loop_invariant` error branches, and `FactStore::proves_scalar_le_scalar` (+ Kani proof)

use kproof_spec::{
    Abi, Arch, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode, FpPolicy, Gpr,
    InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, ProofMap, RegionDecl,
    RegionPerm, ReturnDecl, SafetyStatus, SymFact, TerminationStatus,
};
use kproof_verify::decode::disassemble_for_arch;
use kproof_verify::domain::{FactStore, SymAtom, SymExpr, SymScalar};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Minimal bit-exact AArch64 instruction encoders
// ---------------------------------------------------------------------------

const A64_RET: u32 = 0xD65F_03C0;
const A64_NOP: u32 = 0xD503_201F;
const A64_DMB_ISH: u32 = 0xD503_3BBF;
const A64_SVC_0: u32 = 0xD400_0001;
const A64_BRK_0: u32 = 0xD420_0000;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn movz_x(rd: u8, imm16: u16, hw: u8) -> u32 {
    0xD280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}
fn movk_x(rd: u8, imm16: u16, hw: u8) -> u32 {
    0xF280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}
fn mov_x(rd: u8, rm: u8) -> u32 {
    0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32)
}
fn add_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x9100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn sub_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xD100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn subs_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xF100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn add_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn sub_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn mul_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn eor_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn orr_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn and_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn cmp_x_rr(rn: u8, rm: u8) -> u32 {
    0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5)
}
fn csel_x(rd: u8, rn: u8, rm: u8, cond: u8) -> u32 {
    0x9A80_0000 | ((rm as u32) << 16) | (((cond & 0xF) as u32) << 12) | ((rn as u32) << 5) | (rd as u32)
}
fn b_insns(delta_insns: i32) -> u32 {
    0x1400_0000 | ((delta_insns as u32) & 0x03FF_FFFF)
}
fn b_cond_insns(cond: u8, delta_insns: i32) -> u32 {
    0x5400_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | ((cond & 0xF) as u32)
}
fn cbz_x(rt: u8, delta_insns: i32) -> u32 {
    0xB400_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbnz_x(rt: u8, delta_insns: i32) -> u32 {
    0xB500_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbz_w(rt: u8, delta_insns: i32) -> u32 {
    0x3400_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbnz_w(rt: u8, delta_insns: i32) -> u32 {
    0x3500_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn ldr_x_uoff(rt: u8, rn: u8, byte_off: u16) -> u32 {
    0xF940_0000 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn str_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB820_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_q_lit(rt: u8, delta_insns: i32) -> u32 {
    0x9C00_0000 | (((delta_insns as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn str_x_push(rt: u8) -> u32 {
    0xF81F_0FE0 | (rt as u32)
}
fn ldr_x_pop(rt: u8) -> u32 {
    0xF841_07E0 | (rt as u32)
}
fn str_d_sp(rt: u8, byte_off: u16) -> u32 {
    0xFD00_03E0 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | (rt as u32)
}
fn ldr_d_sp(rt: u8, byte_off: u16) -> u32 {
    0xFD40_03E0 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | (rt as u32)
}
fn eor_v16b(rd: u8, rn: u8, rm: u8) -> u32 {
    0x6E20_1C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn fadd_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E20_D400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn fmla_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E20_CC00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn fadd_8h(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E40_1400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

fn a64_contract(name: &str, features: Vec<CpuFeature>, returns: ReturnDecl) -> Contract {
    Contract {
        name: name.into(),
        abi: Abi::Aapcs64,
        required_features: features,
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns,
        max_bytes: 4096,
    }
}

// ---------------------------------------------------------------------------
// F-001: In-crate AArch64 positive + negative corpus & `disassemble_for_arch`
// ---------------------------------------------------------------------------

#[test]
fn f001_aarch64_positive_corpus_scalar_neon_rodata_stack_ctx_and_disasm() {
    // 1. Scalar ALU + bitwise + csel + dmb + nop + disassemble_for_arch
    let code = words_to_bytes(&[
        A64_NOP,
        add_x_rr(2, 0, 1),
        sub_x_rr(3, 2, 1),
        mul_x_rr(4, 3, 1),
        and_x_rr(5, 4, 0),
        orr_x_rr(6, 5, 1),
        eor_x_rr(7, 6, 0),
        cmp_x_rr(0, 1),
        csel_x(0, 7, 1, 3), // lo
        movz_x(8, 0x1234, 0),
        movk_x(8, 0x5678, 1),
        add_x_rr(0, 0, 8),
        A64_DMB_ISH,
        A64_RET,
    ]);
    let mut c = a64_contract("a64_alu", vec![], ReturnDecl::Scalar { bits: 64 });
    c.params = vec![
        ParamDecl {
            name: "a".into(),
            kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 },
        },
        ParamDecl {
            name: "b".into(),
            kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 },
        },
    ];
    let cert = kproof_verify::verify(&code, &c, &ProofMap::default()).expect("a64 ALU verifies");
    assert_eq!(cert.arch, Arch::Aarch64);
    assert_eq!(cert.safety, SafetyStatus::Proven);
    assert_eq!(cert.termination, TerminationStatus::Proven);
    let dis = disassemble_for_arch(&code, Arch::Aarch64);
    assert_eq!(dis.len(), 14);
    assert_eq!(dis.last().unwrap(), &(52, format!(".word 0x{A64_RET:08x}")));

    // 2. Callee-saved GPR push/pop (x19) + NEON + FP16 + .rodata literal load
    let mut ro_code = words_to_bytes(&[
        str_x_push(19),      // 0x00: save x19
        mov_x(19, 0),        // 0x04
        add_x_imm(19, 19, 7),// 0x08
        ldr_q_lit(0, 5),     // 0x0c: loads 16B .rodata at 0x20 (delta=+5 insns)
        eor_v16b(1, 0, 0),   // 0x10
        fadd_4s(1, 1, 0),    // 0x14
        fmla_4s(1, 0, 0),    // 0x18
        fadd_8h(2, 1, 0),    // 0x1c: requires ArmFp16
        mov_x(0, 19),        // 0x20 -> shift rodata to 0x30!
        ldr_x_pop(19),       // 0x24
        A64_RET,             // 0x28
        A64_NOP,             // 0x2c (pad to 16B alignment for .rodata)
    ]);
    // Patch ldr_q_lit at 0x0c to point to 0x30 -> delta = (0x30 - 0x0c) / 4 = 9 insns
    ro_code[0x0c..0x10].copy_from_slice(&ldr_q_lit(0, 9).to_le_bytes());
    let rodata_off = ro_code.len(); // 0x30
    ro_code.extend_from_slice(&[0u8; 16]);

    let mut c_neon = a64_contract(
        "a64_neon_fp16_ro",
        vec![CpuFeature::Neon, CpuFeature::ArmFp16],
        ReturnDecl::Scalar { bits: 64 },
    );
    c_neon.params = vec![ParamDecl {
        name: "a".into(),
        kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 100 },
    }];
    let pm_ro = ProofMap {
        loop_invariants: BTreeMap::new(),
        rodata_offset: Some(rodata_off),
    };
    kproof_verify::verify(&ro_code, &c_neon, &pm_ro).expect("a64 neon+fp16+rodata verifies");

    // Missing CpuFeature::ArmFp16 must reject with MissingCpuFeature
    c_neon.required_features = vec![CpuFeature::Neon];
    let err_fp16 = kproof_verify::verify(&ro_code, &c_neon, &pm_ro).unwrap_err();
    assert_eq!(err_fp16.code, DiagCode::MissingCpuFeature);

    // 3. ContextStruct load + read/write indexed memory + callee-saved d8 save/restore
    let ctx_code = words_to_bytes(&[
        sub_x_imm(31, 31, 16), // 0x00: alloc 16B stack for d8
        str_d_sp(8, 0),        // 0x04: save d8
        ldr_x_uoff(1, 0, 0),   // 0x08: x1 = ctx.src
        ldr_x_uoff(2, 0, 8),   // 0x0c: x2 = ctx.dst
        ldr_x_uoff(3, 0, 16),  // 0x10: x3 = ctx.len
        cbz_x(3, 4),           // 0x14: if len == 0 -> 0x24
        movz_x(4, 0, 0),       // 0x18: idx = 0
        ldr_w_idx_lsl2(5, 1, 4), // 0x1c: w5 = src[0]
        str_w_idx_lsl2(5, 2, 4), // 0x20: dst[0] = w5
        ldr_d_sp(8, 0),        // 0x24: restore d8
        add_x_imm(31, 31, 16), // 0x28: dealloc stack
        A64_RET,               // 0x2c
    ]);
    let mut c_ctx = a64_contract("a64_ctx_rw", vec![CpuFeature::Neon], ReturnDecl::Void);
    c_ctx.regions = vec![
        RegionDecl {
            id: "src".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec!["dst".into()],
            align_bytes: 4,
        },
        RegionDecl {
            id: "dst".into(),
            perm: RegionPerm::ReadWrite,
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec!["src".into()],
            align_bytes: 4,
        },
    ];
    c_ctx.params = vec![ParamDecl {
        name: "ctx".into(),
        kind: ParamKind::ContextStruct {
            fields: vec![
                CtxField { offset: 0, name: "src".into(), kind: CtxFieldKind::Ptr { region: "src".into() } },
                CtxField { offset: 8, name: "dst".into(), kind: CtxFieldKind::Ptr { region: "dst".into() } },
                CtxField { offset: 16, name: "len".into(), kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 1024 } },
            ],
        },
    }];
    kproof_verify::verify(&ctx_code, &c_ctx, &ProofMap::default()).expect("a64 ctx+d8 verifies");
}

#[test]
fn f001_aarch64_negative_corpus_fail_closed() {
    let base = a64_contract("a64_neg", vec![CpuFeature::Neon], ReturnDecl::Void);

    // 1. Non-4-byte length -> DecodeError
    assert_eq!(
        kproof_verify::verify(&[0xC0, 0x03, 0x5F], &base, &ProofMap::default()).unwrap_err().code,
        DiagCode::DecodeError
    );
    // 2. Forbidden syscalls / traps / indirect branches -> ForbiddenInsn
    for bad_w in [A64_SVC_0, A64_BRK_0, 0xD61F_0000 /* br x0 */, 0xD63F_0000 /* blr x0 */] {
        let code = words_to_bytes(&[bad_w, A64_RET]);
        assert_eq!(
            kproof_verify::verify(&code, &base, &ProofMap::default()).unwrap_err().code,
            DiagCode::ForbiddenInsn,
            "word 0x{bad_w:08x} must be rejected"
        );
    }
    // 3. Clobber x18 (platform reg), x30 (link reg), or unsaved x19 -> CalleeSavedClobber
    for bad_rd in [18u8, 30u8, 19u8] {
        let code = words_to_bytes(&[movz_x(bad_rd, 1, 0), A64_RET]);
        assert_eq!(
            kproof_verify::verify(&code, &base, &ProofMap::default()).unwrap_err().code,
            DiagCode::CalleeSavedClobber,
            "writing x{bad_rd} must fail CalleeSavedClobber"
        );
    }
    // 4. Write to ReadOnly region -> WriteToReadOnly; OOB read -> OutOfBoundsAccess
    let mut c_ro = a64_contract("a64_ro", vec![], ReturnDecl::Void);
    c_ro.regions = vec![RegionDecl {
        id: "buf".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "n".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];
    c_ro.params = vec![
        ParamDecl { name: "buf".into(), kind: ParamKind::Ptr { region: "buf".into() } },
        ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 1, max_u64: 16 } },
    ];
    let write_ro = words_to_bytes(&[movz_x(2, 0, 0), str_w_idx_lsl2(2, 0, 2), A64_RET]);
    assert_eq!(
        kproof_verify::verify(&write_ro, &c_ro, &ProofMap::default()).unwrap_err().code,
        DiagCode::WriteToReadOnly
    );
    let oob_ro = words_to_bytes(&[movz_x(2, 5, 0), ldr_w_idx_lsl2(3, 0, 2), A64_RET]);
    assert_eq!(
        kproof_verify::verify(&oob_ro, &c_ro, &ProofMap::default()).unwrap_err().code,
        DiagCode::OutOfBoundsAccess
    );
    // 5. Missing terminator & jump out of bounds
    assert_eq!(
        kproof_verify::verify(&words_to_bytes(&[A64_NOP]), &base, &ProofMap::default()).unwrap_err().code,
        DiagCode::MissingTerminator
    );
    assert_eq!(
        kproof_verify::verify(&words_to_bytes(&[b_insns(5), A64_RET]), &base, &ProofMap::default()).unwrap_err().code,
        DiagCode::JumpOutOfBounds
    );
    // 6. Invalid rodata_offset -> DecodeError
    let ret_only = words_to_bytes(&[A64_RET]);
    for bad_ro in [0usize, 2, 4, 8] {
        let pm = ProofMap { loop_invariants: BTreeMap::new(), rodata_offset: Some(bad_ro) };
        assert_eq!(
            kproof_verify::verify(&ret_only, &base, &pm).unwrap_err().code,
            DiagCode::DecodeError
        );
    }
}

// ---------------------------------------------------------------------------
// F-003: Exhaustive `SafeOp::Cbz` / `cbnz` (`W32` & `W64`) & `refine_reg_zero`
// ---------------------------------------------------------------------------

#[test]
fn f003_cbz_cbnz_w32_w64_refinement_pruning_and_missing_terminator() {
    // 1. cbz x0 taken + fallthrough proves x0 >= 1 so [x1 + 0] is in-bounds on fallthrough!
    let mut c_mem = a64_contract("cbz_bounds", vec![], ReturnDecl::Scalar { bits: 64 });
    c_mem.regions = vec![RegionDecl {
        id: "arr".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "n".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];
    c_mem.params = vec![
        ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1024 } },
        ParamDecl { name: "arr".into(), kind: ParamKind::Ptr { region: "arr".into() } },
    ];
    let cbz_ok = words_to_bytes(&[
        cbz_x(0, 3),            // 0x00: if n == 0 -> 0x0c (ret 0)
        movz_x(2, 0, 0),        // 0x04: fallthrough proves n >= 1!
        ldr_w_idx_lsl2(0, 1, 2),// 0x08: arr[0] in-bounds!
        A64_RET,                // 0x0c
    ]);
    kproof_verify::verify(&cbz_ok, &c_mem, &ProofMap::default()).expect("cbz x0 fallthrough proves n >= 1");

    // 2. cbnz x0 taken proves x0 >= 1 (arr[0] safe), fallthrough proves x0 == 0
    let cbnz_ok = words_to_bytes(&[
        cbnz_x(0, 2),           // 0x00: if n != 0 -> 0x08 (proves n >= 1)
        A64_RET,                // 0x04: n == 0
        movz_x(2, 0, 0),        // 0x08
        ldr_w_idx_lsl2(0, 1, 2),// 0x0c: arr[0] in-bounds!
        A64_RET,                // 0x10
    ]);
    kproof_verify::verify(&cbnz_ok, &c_mem, &ProofMap::default()).expect("cbnz x0 taken proves n >= 1");

    // 3. W32 `cbz w0` and `cbnz w0` — both small range (<= u32::MAX) and wide 64-bit range (> u32::MAX)
    let cbz_w32 = words_to_bytes(&[
        cbz_w(0, 2),            // 0x00: if w0 == 0 -> 0x08
        cbnz_w(0, 2),           // 0x04: w0 != 0 -> 0x0c (fallthrough unreachable when val.max <= u32::MAX!)
        movz_x(0, 7, 0),        // 0x08
        A64_RET,                // 0x0c
    ]);
    kproof_verify::verify(&cbz_w32, &c_mem, &ProofMap::default()).expect("cbz/cbnz w0 small range verifies");

    let mut c_wide = a64_contract("cbz_w32_wide", vec![], ReturnDecl::Scalar { bits: 64 });
    c_wide.params = vec![ParamDecl {
        name: "x".into(),
        kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX },
    }];
    kproof_verify::verify(&cbz_w32, &c_wide, &ProofMap::default()).expect("cbz/cbnz w0 wide range verifies");

    // 4. Dead-branch pruning: `movz x0, #0; cbz x0, +1; ret` (fallthrough pruned) and `movz x0, #5; cbz x0, +1; ret` (taken pruned)
    let dead_fall = words_to_bytes(&[movz_x(0, 0, 0), cbz_x(0, 1), A64_RET]);
    let dead_taken = words_to_bytes(&[movz_x(0, 5, 0), cbz_x(0, 1), A64_RET]);
    let c_void = a64_contract("cbz_prune", vec![], ReturnDecl::Scalar { bits: 64 });
    kproof_verify::verify(&dead_fall, &c_void, &ProofMap::default()).expect("cbz dead fallthrough pruned");
    kproof_verify::verify(&dead_taken, &c_void, &ProofMap::default()).expect("cbz dead taken pruned");

    // 5. Reachable cbz/cbnz fallthrough at end of buffer -> MUST reject with MissingTerminator!
    //    Put the LoopInvariant at 0x00 (`nop`) so entry enters the loop cleanly, the loop inductive
    //    walk explores `cbz`/`cbnz` at 0x04 (taken back-edge to 0x00 preserves the invariant), and
    //    the reachable fallthrough exits past EOF at 0x08 -> `DiagCode::MissingTerminator`!
    let mut eof_invs = BTreeMap::new();
    let mut eof_regs = BTreeMap::new();
    eof_regs.insert(Gpr::X0, InvariantReg::Scalar { min_u64: 0, max_u64: 1024, mod_align: 1 });
    eof_invs.insert(
        0x00,
        LoopInvariant {
            regs: eof_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: None,
        },
    );
    let eof_pm = ProofMap { loop_invariants: eof_invs, rodata_offset: None };
    let cbz_fall_eof = words_to_bytes(&[
        A64_NOP,        // 0x00: loop header
        cbz_x(0, -1),   // 0x04: taken -> 0x00, fallthrough -> 0x08 (EOF!)
    ]);
    assert_eq!(
        kproof_verify::verify(&cbz_fall_eof, &c_mem, &eof_pm).unwrap_err().code,
        DiagCode::MissingTerminator
    );
    let cbnz_fall_eof = words_to_bytes(&[
        A64_NOP,        // 0x00: loop header
        cbnz_x(0, -1),  // 0x04: taken -> 0x00, fallthrough -> 0x08 (EOF!)
    ]);
    assert_eq!(
        kproof_verify::verify(&cbnz_fall_eof, &c_mem, &eof_pm).unwrap_err().code,
        DiagCode::MissingTerminator
    );

    // 6. Countdown loop with cbz + subs + b.ne proves TerminationStatus::Proven!
    let loop_code = words_to_bytes(&[
        movz_x(1, 0, 0),      // 0x00: acc = 0
        cbz_x(0, 4),          // 0x04: if n == 0 -> 0x14
        // loop @ 0x08:
        add_x_rr(1, 1, 0),    // 0x08: acc += n
        subs_x_imm(0, 0, 1),  // 0x0c: n -= 1 (sets flags)
        b_cond_insns(1, -2),  // 0x10: b.ne 0x08
        // exit @ 0x14:
        mov_x(0, 1),          // 0x14
        A64_RET,              // 0x18
    ]);
    let mut c_loop = a64_contract("cbz_countdown", vec![], ReturnDecl::Scalar { bits: 64 });
    c_loop.params = vec![ParamDecl {
        name: "n".into(),
        kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 },
    }];
    let mut inv_regs = BTreeMap::new();
    inv_regs.insert(Gpr::X0, InvariantReg::Scalar { min_u64: 1, max_u64: 1000, mod_align: 1 });
    inv_regs.insert(Gpr::X1, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
    let mut invs = BTreeMap::new();
    invs.insert(
        0x08,
        LoopInvariant {
            regs: inv_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: Some(LoopVariant::RegDecreasing { reg: Gpr::X0 }),
        },
    );
    let cert = kproof_verify::verify(
        &loop_code,
        &c_loop,
        &ProofMap { loop_invariants: invs, rodata_offset: None },
    )
    .expect("cbz countdown loop verifies");
    assert_eq!(cert.termination, TerminationStatus::Proven);
}

// ---------------------------------------------------------------------------
// F-004: `RegLeReg` / `RegLtReg` evaluation in `check_subsumes`, error branches
//        in `from_loop_invariant`, and `FactStore::proves_scalar_le_scalar`
// ---------------------------------------------------------------------------

#[test]
fn f004_reg_vs_reg_subsumption_and_error_branches() {
    // AArch64 loop comparing two scalar registers:
    //   fn(limit: u64(0..=1000)) -> u64
    //   x1 = 0 (counter), x2 = limit (bound)
    //   loop @ 0x08: @inv fact x1 <= x2, @inv var limit - x1
    //     cmp x1, x2
    //     b.hs exit (0x18)
    //     add x1, x1, #1
    //     b loop (0x08)
    //   exit @ 0x18: mov x0, x1; ret
    let reg_le_code = words_to_bytes(&[
        movz_x(1, 0, 0),        // 0x00: x1 = 0
        mov_x(2, 0),            // 0x04: x2 = x0 (limit)
        // loop @ 0x08:
        cmp_x_rr(1, 2),         // 0x08: cmp x1, x2
        b_cond_insns(2, 3),     // 0x0c: b.hs 0x18 (unsigned >=)
        add_x_imm(1, 1, 1),     // 0x10: x1 += 1 (still <= x2 since x1 < x2!)
        b_insns(-3),            // 0x14: b 0x08
        // exit @ 0x18:
        mov_x(0, 1),            // 0x18
        A64_RET,                // 0x1c
    ]);
    let mut c = a64_contract("reg_le_reg_loop", vec![], ReturnDecl::Scalar { bits: 64 });
    c.params = vec![ParamDecl {
        name: "limit".into(),
        kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 },
    }];

    let mut inv_regs = BTreeMap::new();
    inv_regs.insert(Gpr::X1, InvariantReg::Scalar { min_u64: 0, max_u64: 1000, mod_align: 1 });
    inv_regs.insert(Gpr::X2, InvariantReg::EqParam { param: "limit".into() });

    // 1. Valid `SymFact::RegLeReg { lhs: x1, rhs: x2 }` -> ACCEPTED + Proven!
    let mut invs_le = BTreeMap::new();
    invs_le.insert(
        0x08,
        LoopInvariant {
            regs: inv_regs.clone(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLeReg { lhs: Gpr::X1, rhs: Gpr::X2 }],
            variant: Some(LoopVariant::ParamMinusReg { param: "limit".into(), reg: Gpr::X1 }),
        },
    );
    let cert = kproof_verify::verify(
        &reg_le_code,
        &c,
        &ProofMap { loop_invariants: invs_le, rodata_offset: None },
    )
    .expect("RegLeReg loop must verify Proven");
    assert_eq!(cert.termination, TerminationStatus::Proven);

    // 2. Violated `SymFact::RegLtReg` when entry only satisfies `0 <= limit` (limit may be 0!) -> InvariantEntryNotSatisfied!
    let mut invs_lt_bad = BTreeMap::new();
    invs_lt_bad.insert(
        0x08,
        LoopInvariant {
            regs: inv_regs.clone(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLtReg { lhs: Gpr::X1, rhs: Gpr::X2 }],
            variant: Some(LoopVariant::ParamMinusReg { param: "limit".into(), reg: Gpr::X1 }),
        },
    );
    let err_lt_entry = kproof_verify::verify(
        &reg_le_code,
        &c,
        &ProofMap { loop_invariants: invs_lt_bad, rodata_offset: None },
    )
    .unwrap_err();
    assert_eq!(err_lt_entry.code, DiagCode::InvariantEntryNotSatisfied);

    // 3. Valid `SymFact::RegLtReg { lhs: x1, rhs: x2 }` with pre-loop guard `cbz x0, exit` and
    //    back-edge guard `cmp x1, x2; b.hs exit` (so loop header always has `x1 < x2`!).
    let reg_lt_code = words_to_bytes(&[
        movz_x(1, 0, 0),        // 0x00: x1 = 0
        mov_x(2, 0),            // 0x04: x2 = limit
        cbz_x(2, 5),            // 0x08: if x2 == 0 -> exit (0x1c); fallthrough proves 0 < x2!
        // loop @ 0x0c:
        add_x_imm(1, 1, 1),     // 0x0c: x1 += 1
        cmp_x_rr(1, 2),         // 0x10: cmp x1, x2
        b_cond_insns(3, -2),    // 0x14: b.lo 0x0c (strictly x1 < x2!)
        b_insns(1),             // 0x18: b 0x1c
        // exit @ 0x1c:
        mov_x(0, 1),            // 0x1c
        A64_RET,                // 0x20
    ]);
    let mut invs_lt_ok = BTreeMap::new();
    invs_lt_ok.insert(
        0x0c,
        LoopInvariant {
            regs: inv_regs.clone(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLtReg { lhs: Gpr::X1, rhs: Gpr::X2 }],
            variant: Some(LoopVariant::ParamMinusReg { param: "limit".into(), reg: Gpr::X1 }),
        },
    );
    let cert_lt = kproof_verify::verify(
        &reg_lt_code,
        &c,
        &ProofMap { loop_invariants: invs_lt_ok, rodata_offset: None },
    )
    .expect("RegLtReg guarded loop must verify Proven");
    assert_eq!(cert_lt.termination, TerminationStatus::Proven);

    // 4. Violated `RegLeReg` on back-edge (step +2 while guard only checks x1 < x2) -> InvariantNotPreserved!
    let bad_backedge = words_to_bytes(&[
        movz_x(1, 0, 0),        // 0x00
        mov_x(2, 0),            // 0x04
        cmp_x_rr(1, 2),         // 0x08
        b_cond_insns(2, 3),     // 0x0c: b.hs 0x18
        add_x_imm(1, 1, 2),     // 0x10: x1 += 2 (can exceed x2 by 1!)
        b_insns(-3),            // 0x14
        mov_x(0, 1),            // 0x18
        A64_RET,                // 0x1c
    ]);
    let mut invs_be = BTreeMap::new();
    invs_be.insert(
        0x08,
        LoopInvariant {
            regs: inv_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLeReg { lhs: Gpr::X1, rhs: Gpr::X2 }],
            variant: Some(LoopVariant::ParamMinusReg { param: "limit".into(), reg: Gpr::X1 }),
        },
    );
    assert_eq!(
        kproof_verify::verify(&bad_backedge, &c, &ProofMap { loop_invariants: invs_be, rodata_offset: None })
            .unwrap_err()
            .code,
        DiagCode::InvariantNotPreserved
    );

    // 5. `from_loop_invariant` error branches (`state.rs:876-880` and `:894-898`):
    //    `RegLeReg` / `RegLtReg` referencing non-Scalar (Ptr or Uninit) -> InvalidLoopInvariant!
    let mut ptr_c = a64_contract("reg_fact_non_scalar", vec![], ReturnDecl::Void);
    ptr_c.regions = vec![RegionDecl {
        id: "r0".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "n".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];
    ptr_c.params = vec![
        ParamDecl { name: "p".into(), kind: ParamKind::Ptr { region: "r0".into() } },
        ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 16 } },
    ];
    let loop_min = words_to_bytes(&[b_insns(0)]); // 0x00: b 0x00
    for bad_fact in [
        SymFact::RegLeReg { lhs: Gpr::X0, rhs: Gpr::X1 },
        SymFact::RegLtReg { lhs: Gpr::X0, rhs: Gpr::X1 },
    ] {
        let mut r = BTreeMap::new();
        r.insert(Gpr::X0, InvariantReg::PtrConst { region: "r0".into(), offset_bytes: 0 });
        r.insert(Gpr::X1, InvariantReg::Scalar { min_u64: 0, max_u64: 16, mod_align: 1 });
        let mut m = BTreeMap::new();
        m.insert(
            0,
            LoopInvariant {
                regs: r,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![bad_fact],
                variant: None,
            },
        );
        assert_eq!(
            kproof_verify::verify(&loop_min, &ptr_c, &ProofMap { loop_invariants: m, rodata_offset: None })
                .unwrap_err()
                .code,
            DiagCode::InvalidLoopInvariant
        );
    }
}

#[test]
fn f004_fact_store_proves_scalar_le_scalar_edges() {
    let mut fs = FactStore::default();
    let a = SymAtom::Param(0);
    let b = SymAtom::Param(1);
    let c = SymAtom::Param(2);
    // a <= b and b + 4 <= c => a + 4 <= c
    assert!(fs.add_le_strict(a, 0, b));
    assert!(fs.add_le_strict(b, 4, c));

    let sa = SymScalar { min: 0, max: 100, align_mult: 1, expr: Some(SymExpr { atom: a, delta: 0 }) };
    let sc = SymScalar { min: 0, max: 100, align_mult: 1, expr: Some(SymExpr { atom: c, delta: 0 }) };
    assert!(fs.proves_scalar_le_scalar(sa, 0, sc));
    assert!(fs.proves_scalar_le_scalar(sa, 4, sc));
    assert!(!fs.proves_scalar_le_scalar(sa, 5, sc));

    // Pure numeric interval check (no symbolic exprs)
    let lo = SymScalar { min: 0, max: 10, align_mult: 1, expr: None };
    let hi = SymScalar { min: 15, max: 100, align_mult: 1, expr: None };
    assert!(fs.proves_scalar_le_scalar(lo, 5, hi));
    assert!(!fs.proves_scalar_le_scalar(lo, 6, hi));

    // Overflow in lhs.max + extra MUST fail closed (never wrap!)
    let near_max = SymScalar { min: 0, max: u64::MAX - 2, align_mult: 1, expr: None };
    assert!(!fs.proves_scalar_le_scalar(near_max, 5, hi));

    // Self-expression offset comparison: (a + 2) + 3 <= (a + 5) holds, +4 fails!
    let sa2 = SymScalar { min: 2, max: 100, align_mult: 1, expr: Some(SymExpr { atom: a, delta: 2 }) };
    let sa5 = SymScalar { min: 5, max: 100, align_mult: 1, expr: Some(SymExpr { atom: a, delta: 5 }) };
    assert!(fs.proves_scalar_le_scalar(sa2, 3, sa5));
    assert!(!fs.proves_scalar_le_scalar(sa2, 4, sa5));
}

// ---------------------------------------------------------------------------
// F-002 / §8.4: Kani bounded-model-checking proofs for `FactStore` scalar
//               comparison lemmas (`proves_scalar_le_scalar` & `proves_scalar_plus_le_param`)
// ---------------------------------------------------------------------------

#[cfg(kani)]
#[kani::proof]
fn kani_proves_scalar_le_scalar_sound() {
    // Prove mathematically for ALL 64-bit concrete values (lhs_val, rhs_val), arbitrary
    // intervals [lhs_min, lhs_max] / [rhs_min, rhs_max], arbitrary `extra: u64`, and
    // arbitrary non-wrapping symbolic expressions (same atom OR distinct atoms):
    // whenever `FactStore::proves_scalar_le_scalar(lhs, extra, rhs)` returns `true`,
    // `(lhs_val as u128) + (extra as u128) <= (rhs_val as u128)` holds with zero wraparound!
    let lhs_min: u64 = kani::any();
    let lhs_max: u64 = kani::any();
    let rhs_min: u64 = kani::any();
    let rhs_max: u64 = kani::any();
    let lhs_val: u64 = kani::any();
    let rhs_val: u64 = kani::any();
    let extra: u64 = kani::any();
    kani::assume(lhs_min <= lhs_val && lhs_val <= lhs_max);
    kani::assume(rhs_min <= rhs_val && rhs_val <= rhs_max);

    let mode: u8 = kani::any();
    kani::assume(mode < 3);
    let fs = FactStore::default();
    let (lhs_expr, rhs_expr) = match mode {
        0 => (None, None),
        1 => {
            // Same symbolic atom `a` with arbitrary non-wrapping `i64` deltas
            let a = SymAtom::Param(0);
            let base_a: u64 = kani::any();
            let d_lhs: i64 = kani::any();
            let d_rhs: i64 = kani::any();
            kani::assume((base_a as i128) + (d_lhs as i128) == (lhs_val as i128));
            kani::assume((base_a as i128) + (d_rhs as i128) == (rhs_val as i128));
            (
                Some(SymExpr { atom: a, delta: d_lhs }),
                Some(SymExpr { atom: a, delta: d_rhs }),
            )
        }
        _ => {
            // Distinct atoms `a != b` with arbitrary non-wrapping `i64` deltas (empty bounds)
            let a = SymAtom::Param(0);
            let b = SymAtom::Param(1);
            let base_a: u64 = kani::any();
            let base_b: u64 = kani::any();
            let d_lhs: i64 = kani::any();
            let d_rhs: i64 = kani::any();
            kani::assume((base_a as i128) + (d_lhs as i128) == (lhs_val as i128));
            kani::assume((base_b as i128) + (d_rhs as i128) == (rhs_val as i128));
            (
                Some(SymExpr { atom: a, delta: d_lhs }),
                Some(SymExpr { atom: b, delta: d_rhs }),
            )
        }
    };

    let lhs = SymScalar { min: lhs_min, max: lhs_max, align_mult: 1, expr: lhs_expr };
    let rhs = SymScalar { min: rhs_min, max: rhs_max, align_mult: 1, expr: rhs_expr };
    if fs.proves_scalar_le_scalar(lhs, extra, rhs) {
        assert!((lhs_val as u128) + (extra as u128) <= (rhs_val as u128));
    }
}

#[cfg(kani)]
#[kani::proof]
fn kani_proves_scalar_plus_le_param_sound() {
    // Prove mathematically for ALL 64-bit concrete values `s_val`, `p_val`, and `extra`:
    // whenever `FactStore::proves_scalar_plus_le_param(s, extra, 0)` returns `true`,
    // `(s_val as u128) + (extra as u128) <= (p_val as u128)` holds with zero wraparound!
    let s_min: u64 = kani::any();
    let s_max: u64 = kani::any();
    let s_val: u64 = kani::any();
    let p_val: u64 = kani::any();
    let extra: u64 = kani::any();
    kani::assume(s_min <= s_val && s_val <= s_max);

    let same_atom: bool = kani::any();
    let s_expr = if same_atom {
        let d: i64 = kani::any();
        kani::assume((p_val as i128) + (d as i128) == (s_val as i128));
        Some(SymExpr { atom: SymAtom::Param(0), delta: d })
    } else {
        None
    };

    let fs = FactStore::default();
    let s = SymScalar { min: s_min, max: s_max, align_mult: 1, expr: s_expr };
    if fs.proves_scalar_plus_le_param(s, extra, 0) {
        assert!((s_val as u128) + (extra as u128) <= (p_val as u128));
    }
}
