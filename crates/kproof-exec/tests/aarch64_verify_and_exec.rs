//! End-to-end AArch64 (`Arch::Aarch64`, `Abi::Aapcs64`) TCB verification & live W^X execution tests.
//!
//! All TCB verification tests (positive + red-team negative) run on EVERY host architecture
//! (x86-64 Windows/Linux + ARM64), while `#[cfg(target_arch = "aarch64")]` sections also load
//! verified kernels into W^X `WxCodePage`s and execute them live against tail-guard-paged
//! `GuardedBuffer`s under bare-metal ARM64 or `qemu-aarch64 -cpu max`.

use kproof_exec::{DispatchError, VerifiedKernel};
use kproof_spec::{
    Abi, Arch, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode, FpPolicy, Gpr,
    InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, ProofMap, RegionDecl,
    RegionPerm, ReturnDecl, SafetyStatus, SymFact, TerminationStatus, POLICY_VERSION,
};
use std::collections::BTreeMap;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// --- Minimal bit-exact AArch64 test instruction encoders ---
const RET: u32 = 0xD65F_03C0;
const DMB_ISH: u32 = 0xD503_3BBF;
const NOP: u32 = 0xD503_201F;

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
fn mul_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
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
fn ldr_x_uoff(rt: u8, rn: u8, byte_off: u16) -> u32 {
    0xF940_0000 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn str_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB820_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_s_uoff(rt: u8, rn: u8, byte_off: u16) -> u32 {
    0xBD40_0000 | ((((byte_off / 4) & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_q_idx_lsl4(rt: u8, rn: u8, rm: u8) -> u32 {
    0x3CE0_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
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
fn faddp_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x6E20_D400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn faddp_s_2s(rd: u8, rn: u8) -> u32 {
    0x7E30_D800 | ((rn as u32) << 5) | (rd as u32)
}
fn fadd_8h(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E40_1400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn udot_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x6E80_9400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn bfdot_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x6E40_FC00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn smmla_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E80_A400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

fn base_aapcs_contract(name: &str, features: Vec<CpuFeature>, returns: ReturnDecl) -> Contract {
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

#[test]
fn aarch64_scalar_movz_movk_cbz_csel_and_live_exec() {
    // fn(a: u64, b: u64) -> u64:
    //   if a == 0 { return 0x0001_0002_0003_0004 }
    //   return min(a, b) + 10
    let code = words_to_bytes(&[
        cbz_x(0, 4),          // 0x00: cbz x0, +4 (0x10)
        cmp_x_rr(0, 1),       // 0x04: cmp x0, x1
        csel_x(0, 0, 1, 3),   // 0x08: csel x0, x0, x1, lo (min(x0, x1))
        add_x_imm(0, 0, 10),  // 0x0c: add x0, x0, #10
        RET,                  // 0x10 -> wait: cbz target is 0x14! Let's fix offset:
    ]);
    let _ = code;
    let code = words_to_bytes(&[
        cbz_x(0, 5),            // 0x00: cbz x0, -> 0x14
        cmp_x_rr(0, 1),         // 0x04
        csel_x(0, 0, 1, 3),     // 0x08: lo -> min(x0, x1)
        add_x_imm(0, 0, 10),    // 0x0c
        RET,                    // 0x10
        movz_x(0, 0x0004, 0),   // 0x14
        movk_x(0, 0x0003, 1),   // 0x18
        movk_x(0, 0x0002, 2),   // 0x1c
        movk_x(0, 0x0001, 3),   // 0x20
        RET,                    // 0x24
    ]);

    let mut c = base_aapcs_contract("a64_scalar", vec![], ReturnDecl::Scalar { bits: 64 });
    c.params = vec![
        ParamDecl {
            name: "a".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: 1_000_000,
            },
        },
        ParamDecl {
            name: "b".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: 1_000_000,
            },
        },
    ];
    let cert = kproof_verify::verify(&code, &c, &ProofMap::default()).expect("a64 scalar verifies");
    assert_eq!(cert.arch, Arch::Aarch64);
    assert_eq!(cert.abi, Abi::Aapcs64);
    assert_eq!(cert.policy_version, POLICY_VERSION);
    assert_eq!(cert.safety, SafetyStatus::Proven);
    assert_eq!(cert.termination, TerminationStatus::Proven);

    #[cfg(target_arch = "aarch64")]
    {
        let k = VerifiedKernel::verify_and_load(&code, &c, &ProofMap::default()).expect("load a64");
        unsafe {
            assert_eq!(
                kproof_exec::call_2(k.code_page().code_ptr(), Abi::Aapcs64, 0, 99),
                0x0001_0002_0003_0004
            );
            assert_eq!(
                kproof_exec::call_2(k.code_page().code_ptr(), Abi::Aapcs64, 50, 20),
                30
            );
            assert_eq!(
                kproof_exec::call_2(k.code_page().code_ptr(), Abi::Aapcs64, 15, 200),
                25
            );
        }
        // Cross-arch safety: AArch64 host MUST refuse to load an x86-64 kernel even with empty features!
        let x86_c = Contract {
            name: "x86_ret".into(),
            abi: Abi::SysV64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        assert!(matches!(
            VerifiedKernel::verify_and_load(&[0xC3], &x86_c, &ProofMap::default()),
            Err(DispatchError::NoSupportedVariant)
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        // Cross-arch safety: x86-64 host MUST refuse to load an AArch64 kernel!
        assert!(matches!(
            VerifiedKernel::verify_and_load(&code, &c, &ProofMap::default()),
            Err(DispatchError::NoSupportedVariant)
        ));
    }
}

#[test]
fn aarch64_verified_sum_u32_loop_with_variant_and_live_guarded_exec() {
    // fn sum_u32(ptr: *const u32, len: u64) -> u64
    //   x0 = ptr, x1 = len
    //   x2 = idx = 0, x4 = acc = 0
    // loop (0x08):
    //   0x08: cmp x2, x1
    //   0x0c: b.hs done (0x20)     // cond=2 (hs / Ae)
    //   0x10: ldr w3, [x0, x2, lsl #2]
    //   0x14: add x4, x4, x3
    //   0x18: add x2, x2, #1
    //   0x1c: b loop (0x08)
    // done (0x20):
    //   0x20: mov x0, x4
    //   0x24: ret
    let code = words_to_bytes(&[
        movz_x(2, 0, 0),       // 0x00: x2 = 0
        movz_x(4, 0, 0),       // 0x04: x4 = 0
        cmp_x_rr(2, 1),        // 0x08: loop header
        b_cond_insns(2, 5),    // 0x0c: b.hs -> 0x20
        ldr_w_idx_lsl2(3, 0, 2), // 0x10: ldr w3, [x0, x2, lsl #2]
        add_x_rr(4, 4, 3),     // 0x14: add x4, x4, x3
        add_x_imm(2, 2, 1),    // 0x18: add x2, x2, #1
        b_insns(-5),           // 0x1c: b -> 0x08
        mov_x(0, 4),           // 0x20: mov x0, x4
        RET,                   // 0x24: ret
    ]);

    let mut c = base_aapcs_contract("a64_sum_u32", vec![], ReturnDecl::Scalar { bits: 64 });
    c.params = vec![
        ParamDecl {
            name: "data".into(),
            kind: ParamKind::Ptr {
                region: "buf".into(),
            },
        },
        ParamDecl {
            name: "len".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: 1_000_000,
            },
        },
    ];
    c.regions = vec![RegionDecl {
        id: "buf".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "len".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];

    let mut inv_regs = BTreeMap::new();
    inv_regs.insert(
        Gpr::X0,
        InvariantReg::PtrConst {
            region: "buf".into(),
            offset_bytes: 0,
        },
    );
    inv_regs.insert(Gpr::X1, InvariantReg::EqParam { param: "len".into() });
    inv_regs.insert(
        Gpr::X2,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: 1_000_000,
            mod_align: 1,
        },
    );
    inv_regs.insert(
        Gpr::X4,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );
    let mut loop_invariants = BTreeMap::new();
    loop_invariants.insert(
        0x08usize,
        LoopInvariant {
            regs: inv_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLeParam {
                reg: Gpr::X2,
                param: "len".into(),
            }],
            variant: Some(LoopVariant::ParamMinusReg {
                param: "len".into(),
                reg: Gpr::X2,
            }),
        },
    );
    let proof = ProofMap {
        loop_invariants,
        rodata_offset: None,
    };

    let cert = kproof_verify::verify(&code, &c, &proof).expect("a64 sum_u32 verifies");
    assert_eq!(cert.loop_count, 1);
    assert_eq!(cert.termination, TerminationStatus::Proven);

    #[cfg(target_arch = "aarch64")]
    {
        let k = VerifiedKernel::verify_and_load(&code, &c, &proof).expect("load a64 sum_u32");
        for len in [0usize, 1, 7, 137] {
            let data: Vec<u32> = (0..len as u32).map(|i| i * 3 + 1).collect();
            let expected: u64 = data.iter().map(|&v| v as u64).sum();
            let guarded = kproof_exec::GuardedBuffer::from_u32_slice(&data, true).expect("buf");
            let got = unsafe {
                kproof_exec::call_2(
                    k.code_page().code_ptr(),
                    Abi::Aapcs64,
                    guarded.as_ptr() as u64,
                    len as u64,
                )
            };
            assert_eq!(got, expected, "sum_u32 mismatch for len={len}");
        }
    }
}

#[test]
fn aarch64_verified_countdown_subs_bne_loop_and_live_exec() {
    // fn triangle(n: u64) -> u64 = n*(n+1)/2 via `subs x1, x1, #1; b.ne loop`
    //   0x00: mov x1, x0
    //   0x04: movz x0, #0
    //   0x08: cbz x1, done (0x18)
    // loop (0x0c):
    //   0x0c: add x0, x0, x1
    //   0x10: subs x1, x1, #1
    //   0x14: b.ne loop (0x0c)
    // done (0x18):
    //   0x18: ret
    let code = words_to_bytes(&[
        mov_x(1, 0),        // 0x00
        movz_x(0, 0, 0),    // 0x04
        cbz_x(1, 4),        // 0x08 -> 0x18
        add_x_rr(0, 0, 1),  // 0x0c (loop header)
        subs_x_imm(1, 1, 1), // 0x10
        b_cond_insns(1, -2), // 0x14: b.ne -> 0x0c
        RET,                // 0x18
    ]);
    let mut c = base_aapcs_contract("a64_countdown", vec![], ReturnDecl::Scalar { bits: 64 });
    c.params = vec![ParamDecl {
        name: "n".into(),
        kind: ParamKind::Scalar {
            bits: 64,
            min_u64: 0,
            max_u64: 10_000,
        },
    }];
    let mut inv_regs = BTreeMap::new();
    inv_regs.insert(
        Gpr::X0,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );
    inv_regs.insert(
        Gpr::X1,
        InvariantReg::Scalar {
            min_u64: 1,
            max_u64: 10_000,
            mod_align: 1,
        },
    );
    let mut loop_invariants = BTreeMap::new();
    loop_invariants.insert(
        0x0cusize,
        LoopInvariant {
            regs: inv_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: Some(LoopVariant::RegDecreasing { reg: Gpr::X1 }),
        },
    );
    let proof = ProofMap {
        loop_invariants,
        rodata_offset: None,
    };
    let cert = kproof_verify::verify(&code, &c, &proof).expect("countdown loop verifies");
    assert_eq!(cert.termination, TerminationStatus::Proven);

    #[cfg(target_arch = "aarch64")]
    {
        let k = VerifiedKernel::verify_and_load(&code, &c, &proof).expect("load countdown");
        for n in [0u64, 1, 10, 100] {
            let got = unsafe { kproof_exec::call_1(k.code_page().code_ptr(), Abi::Aapcs64, n) };
            assert_eq!(got, n * (n + 1) / 2);
        }
    }
}

#[test]
fn aarch64_verified_neon_dot4_rodata_and_callee_saved_frame() {
    // Loads 4 f32 from `a` (x0), 4 f32 from `b` (x1), scales dot product + 1.5f from .rodata via NEON `fmla`,
    // saving & restoring callee-saved x19 and d8 on the stack frame, returning f32 in s0!
    // Code (14 insns = 56 bytes, padded with NOP to 64 bytes so .rodata at 0x40 is 16-byte aligned):
    //   0x00: str x19, [sp, #-16]!
    //   0x04: sub sp, sp, #16
    //   0x08: str d8, [sp, #0]
    //   0x0c: movz x19, #0
    //   0x10: ldr q0, [x0, x19, lsl #4]   // a[0..4]
    //   0x14: ldr q1, [x1, x19, lsl #4]   // b[0..4]
    //   0x18: ldr q8, 0x40 (+10 insns)    // [0.5, 0.5, 0.5, 0.5] from .rodata
    //   0x1c: fmla v8.4s, v0.4s, v1.4s    // v8 = 0.5 + a*b
    //   0x20: faddp v0.4s, v8.4s, v8.4s
    //   0x24: faddp s0, v0.2s             // horizontal sum of 4 lanes
    //   0x28: ldr d8, [sp, #0]
    //   0x2c: add sp, sp, #16
    //   0x30: ldr x19, [sp], #16
    //   0x34: dmb ish
    //   0x38: nop
    //   0x3c: ret
    // .rodata @ 0x40: [0.5f32; 4]
    let mut bytes = words_to_bytes(&[
        str_x_push(19),          // 0x00
        sub_x_imm(31, 31, 16),   // 0x04: sub sp, sp, #16
        str_d_sp(8, 0),          // 0x08: str d8, [sp, #0]
        movz_x(19, 0, 0),        // 0x0c: x19 = 0
        ldr_q_idx_lsl4(0, 0, 19), // 0x10
        ldr_q_idx_lsl4(1, 1, 19), // 0x14
        ldr_q_lit(8, 10),        // 0x18 -> 0x18 + 40 = 0x40
        fmla_4s(8, 0, 1),        // 0x1c
        faddp_4s(0, 8, 8),       // 0x20
        faddp_s_2s(0, 0),        // 0x24
        ldr_d_sp(8, 0),          // 0x28
        add_x_imm(31, 31, 16),   // 0x2c
        ldr_x_pop(19),           // 0x30
        DMB_ISH,                 // 0x34
        NOP,                     // 0x38
        RET,                     // 0x3c
    ]);
    assert_eq!(bytes.len(), 0x40);
    for _ in 0..4 {
        bytes.extend_from_slice(&0.5f32.to_le_bytes());
    }

    let mut c = base_aapcs_contract("a64_neon_dot4", vec![CpuFeature::Neon], ReturnDecl::Float32);
    c.params = vec![
        ParamDecl {
            name: "a".into(),
            kind: ParamKind::Ptr { region: "ra".into() },
        },
        ParamDecl {
            name: "b".into(),
            kind: ParamKind::Ptr { region: "rb".into() },
        },
        ParamDecl {
            name: "n".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 4,
                max_u64: 4,
            },
        },
    ];
    c.regions = vec![
        RegionDecl {
            id: "ra".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 16,
        },
        RegionDecl {
            id: "rb".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 16,
        },
    ];
    let proof = ProofMap {
        loop_invariants: BTreeMap::new(),
        rodata_offset: Some(0x40),
    };
    let cert = kproof_verify::verify(&bytes, &c, &proof).expect("NEON dot4 + rodata + d8 frame verifies");
    assert_eq!(cert.arch, Arch::Aarch64);

    #[cfg(target_arch = "aarch64")]
    {
        let k = VerifiedKernel::verify_and_load(&bytes, &c, &proof).expect("load NEON dot4");
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [10.0f32, 20.0, 30.0, 40.0];
        let ga = kproof_exec::GuardedBuffer::from_f32_slice(&a, true).unwrap();
        let gb = kproof_exec::GuardedBuffer::from_f32_slice(&b, true).unwrap();
        let got = unsafe {
            kproof_exec::call_3_f32(
                k.code_page().code_ptr(),
                Abi::Aapcs64,
                ga.as_ptr() as u64,
                gb.as_ptr() as u64,
                4,
            )
        };
        // Expected: (0.5 + 10) + (0.5 + 40) + (0.5 + 90) + (0.5 + 160) = 302.0
        assert_eq!(got, 302.0f32);
    }
}

#[test]
fn aarch64_verified_context_struct_and_armv82_ai_extensions() {
    // 1. ContextStruct load (`Ptr`, `Scalar64`, `F32`)
    let ctx_code = words_to_bytes(&[
        ldr_x_uoff(1, 0, 0),    // x1 = ctx.buf
        ldr_x_uoff(2, 0, 8),    // x2 = ctx.len (proven >= 1)
        ldr_s_uoff(0, 0, 16),   // s0 = ctx.scale (F32)
        movz_x(3, 0, 0),        // x3 = 0
        ldr_w_idx_lsl2(4, 1, 3), // w4 = buf[0]
        mul_x_rr(0, 4, 2),      // x0 = buf[0] * len
        RET,
    ]);
    let mut ctx_c = base_aapcs_contract("a64_ctx", vec![], ReturnDecl::Scalar { bits: 64 });
    ctx_c.params = vec![ParamDecl {
        name: "ctx".into(),
        kind: ParamKind::ContextStruct {
            fields: vec![
                CtxField {
                    name: "buf".into(),
                    offset: 0,
                    kind: CtxFieldKind::Ptr { region: "r".into() },
                },
                CtxField {
                    name: "len".into(),
                    offset: 8,
                    kind: CtxFieldKind::Scalar64 {
                        min_u64: 1,
                        max_u64: 1024,
                    },
                },
                CtxField {
                    name: "scale".into(),
                    offset: 16,
                    kind: CtxFieldKind::F32,
                },
            ],
        },
    }];
    ctx_c.regions = vec![RegionDecl {
        id: "r".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "len".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];
    kproof_verify::verify(&ctx_code, &ctx_c, &ProofMap::default()).expect("a64 ContextStruct verifies");

    // 2. ARMv8.2+ FP16 (`ArmFp16`) verifies when declared and rejects without `ArmFp16`
    let fp16_code = words_to_bytes(&[
        eor_v16b(0, 0, 0),
        eor_v16b(1, 1, 1),
        fadd_8h(0, 0, 1),
        RET,
    ]);
    let fp16_c = base_aapcs_contract("a64_fp16", vec![CpuFeature::ArmFp16], ReturnDecl::Void);
    kproof_verify::verify(&fp16_code, &fp16_c, &ProofMap::default()).expect("FP16 verifies");
    let fp16_nofeat = base_aapcs_contract("a64_fp16_no", vec![], ReturnDecl::Void);
    assert_eq!(
        kproof_verify::verify(&fp16_code, &fp16_nofeat, &ProofMap::default())
            .unwrap_err()
            .code,
        DiagCode::MissingCpuFeature
    );

    // 3. Unwhitelisted ARMv8.2+ ML matrix/dot extensions (`udot`, `bfdot`, `smmla`) MUST fail closed
    for (name, op) in [
        ("udot", udot_4s(0, 1, 2)),
        ("bfdot", bfdot_4s(0, 1, 1)),
        ("smmla", smmla_4s(0, 1, 1)),
    ] {
        let code = words_to_bytes(&[eor_v16b(0, 0, 0), eor_v16b(1, 1, 1), eor_v16b(2, 2, 2), op, RET]);
        let err = kproof_verify::verify(&code, &fp16_c, &ProofMap::default())
            .expect_err(&format!("{name} must fail closed with ForbiddenInsn"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "{name} expected ForbiddenInsn");
    }

    #[cfg(target_arch = "aarch64")]
    {
        if kproof_exec::host_supports(CpuFeature::ArmFp16) {
            let k = VerifiedKernel::verify_and_load(&fp16_code, &fp16_c, &ProofMap::default())
                .expect("load fp16");
            let _ = unsafe { kproof_exec::call_0(k.code_page().code_ptr(), Abi::Aapcs64) };
        }
    }
}

#[test]
fn aarch64_red_team_rejections() {
    let void_c = base_aapcs_contract("a64_red", vec![], ReturnDecl::Void);
    let empty = ProofMap::default();

    // 1. Forbidden instructions: svc #0, brk #0, br x0, blr x0, bl +4, ret x1, mrs, ldxr
    let forbidden_words: &[(&str, u32)] = &[
        ("svc #0", 0xD400_0001),
        ("brk #0", 0xD420_0000),
        ("br x0", 0xD61F_0000),
        ("blr x0", 0xD63F_0000),
        ("bl +4", 0x9400_0001),
        ("ret x1 (non-x30)", 0xD65F_0020),
        ("mrs x0, cntvct_el0", 0xD53B_E040),
        ("ldxr x0, [x1]", 0xC85F_7C20),
    ];
    for &(name, word) in forbidden_words {
        let code = words_to_bytes(&[word, RET]);
        let err = kproof_verify::verify(&code, &void_c, &empty)
            .expect_err(&format!("MUST reject {name}"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "case {name}: {err:?}");
    }

    // 2. Callee-saved & platform/LR clobbers: x18, x30, x19, v8
    for (name, words) in [
        ("clobber x18 (platform)", vec![movz_x(18, 1, 0), RET]),
        ("clobber x30 (LR)", vec![movz_x(30, 1, 0), RET]),
        ("clobber x19 unsaved", vec![movz_x(19, 1, 0), RET]),
        ("clobber v8 unsaved", vec![eor_v16b(8, 8, 8), RET]),
    ] {
        let code = words_to_bytes(&words);
        let err = kproof_verify::verify(&code, &void_c, &empty)
            .expect_err(&format!("MUST reject {name}"));
        assert_eq!(err.code, DiagCode::CalleeSavedClobber, "case {name}: {err:?}");
    }

    // 3. Stack safety: misaligned SP, arbitrary SP load
    for (name, words) in [
        ("sub sp, sp, #8 (misaligned)", vec![sub_x_imm(31, 31, 8), RET]),
        ("add x0, sp, #0 (SP leak)", vec![add_x_imm(0, 31, 0), RET]),
        ("ldr x0, [sp, #0]", vec![ldr_x_uoff(0, 31, 0), RET]),
    ] {
        let code = words_to_bytes(&words);
        let err = kproof_verify::verify(&code, &void_c, &empty)
            .expect_err(&format!("MUST reject {name}"));
        assert_eq!(err.code, DiagCode::StackMutationForbidden, "case {name}: {err:?}");
    }

    // 4. Write to ReadOnly + OOB access + uninit vector accumulator (`fmla` without zeroing dst)
    let mut ro_c = base_aapcs_contract("a64_ro", vec![], ReturnDecl::Void);
    ro_c.params = vec![
        ParamDecl {
            name: "p".into(),
            kind: ParamKind::Ptr { region: "r".into() },
        },
        ParamDecl {
            name: "n".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 1,
                max_u64: 16,
            },
        },
    ];
    ro_c.regions = vec![RegionDecl {
        id: "r".into(),
        perm: RegionPerm::ReadOnly,
        elem_size: 4,
        len_param: "n".into(),
        disjoint_from: vec![],
        align_bytes: 4,
    }];
    let ro_write = words_to_bytes(&[movz_x(2, 0, 0), str_w_idx_lsl2(2, 0, 2), RET]);
    assert_eq!(
        kproof_verify::verify(&ro_write, &ro_c, &empty).unwrap_err().code,
        DiagCode::WriteToReadOnly
    );
    let oob_read = words_to_bytes(&[movz_x(2, 1, 0), ldr_w_idx_lsl2(3, 0, 2), RET]);
    assert_eq!(
        kproof_verify::verify(&oob_read, &ro_c, &empty).unwrap_err().code,
        DiagCode::OutOfBoundsAccess
    );

    // Uninit `fmla` accumulator
    let uninit_fmla = words_to_bytes(&[eor_v16b(1, 1, 1), fmla_4s(0, 1, 1), RET]);
    assert_eq!(
        kproof_verify::verify(&uninit_fmla, &void_c, &empty).unwrap_err().code,
        DiagCode::UninitVecRead
    );

    // Uninit `fadd` source
    let uninit_fadd = words_to_bytes(&[eor_v16b(1, 1, 1), fadd_4s(0, 1, 2), RET]);
    assert_eq!(
        kproof_verify::verify(&uninit_fadd, &void_c, &empty).unwrap_err().code,
        DiagCode::UninitVecRead
    );

    // 5. PC-rel literal load pointing into executable code instead of .rodata
    let bad_lit = words_to_bytes(&[ldr_q_lit(0, 0), RET]);
    assert_eq!(
        kproof_verify::verify(&bad_lit, &void_c, &empty).unwrap_err().code,
        DiagCode::OutOfBoundsAccess
    );

    // 6. Misaligned code length (`len % 4 != 0`)
    assert_eq!(
        kproof_verify::verify(&[0xC0, 0x03, 0x5F], &void_c, &empty)
            .unwrap_err()
            .code,
        DiagCode::DecodeError
    );

    // 7. Back-edge without LoopInvariant
    let no_inv_loop = words_to_bytes(&[NOP, b_insns(-1), RET]);
    assert_eq!(
        kproof_verify::verify(&no_inv_loop, &void_c, &empty)
            .unwrap_err()
            .code,
        DiagCode::MissingLoopInvariant
    );

    // 8. Cross-arch feature / register rejection
    let bad_feat_c = base_aapcs_contract("bad_feat", vec![CpuFeature::Avx2], ReturnDecl::Void);
    assert_eq!(
        kproof_verify::verify(&words_to_bytes(&[RET]), &bad_feat_c, &empty)
            .unwrap_err()
            .code,
        DiagCode::InvalidContract
    );
    let mut bad_x86_c = Contract {
        name: "bad_x86_feat".into(),
        abi: Abi::SysV64,
        required_features: vec![CpuFeature::ArmFp16],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    assert_eq!(
        kproof_verify::verify(&[0xC3], &bad_x86_c, &empty)
            .unwrap_err()
            .code,
        DiagCode::InvalidContract
    );
    bad_x86_c.required_features.clear();
    // Cross-arch GPR in AArch64 LoopInvariant
    let mut bad_inv_regs = BTreeMap::new();
    bad_inv_regs.insert(
        Gpr::Rax,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: 10,
            mod_align: 1,
        },
    );
    let mut bad_invs = BTreeMap::new();
    bad_invs.insert(
        0usize,
        LoopInvariant {
            regs: bad_inv_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: None,
        },
    );
    let bad_proof = ProofMap {
        loop_invariants: bad_invs,
        rodata_offset: None,
    };
    assert_eq!(
        kproof_verify::verify(&words_to_bytes(&[RET]), &void_c, &bad_proof)
            .unwrap_err()
            .code,
        DiagCode::InvalidLoopInvariant
    );

    // 9. TCB security probe regressions (M1/M3/M7/Low):
    // 9a. M1: Width-mismatched `str d8, [sp]; ldr q8, [sp]` (reads 8B uninit host stack!) MUST reject!
    let mismatch_fp_save = words_to_bytes(&[
        sub_x_imm(31, 31, 16), // sub sp, sp, #16
        str_d_sp(8, 0),        // str d8, [sp, #0]  (8B)
        0x3DC0_03E8,           // ldr q8, [sp, #0]  (16B -> reads 8B uninit stack!)
        add_x_imm(31, 31, 16), // add sp, sp, #16
        RET,
    ]);
    assert_eq!(
        kproof_verify::verify(&mismatch_fp_save, &void_c, &empty)
            .unwrap_err()
            .code,
        DiagCode::StackMutationForbidden
    );
    // Matched 16B `str q8, [sp]; ldr q8, [sp]` MUST succeed!
    let matched_q_save = words_to_bytes(&[
        sub_x_imm(31, 31, 16),
        0x3D80_03E8, // str q8, [sp, #0]
        0x3DC0_03E8, // ldr q8, [sp, #0]
        add_x_imm(31, 31, 16),
        RET,
    ]);
    kproof_verify::verify(&matched_q_save, &void_c, &empty)
        .expect("matched 16B str q8 / ldr q8 save/restore must verify");

    // 9b. M3: Non-store-ordering / reserved / speculative DMB/DSB CRm MUST reject; shareable store barriers MUST pass!
    for &(name, word) in &[
        ("ssbb (dsb #0)", 0xD503_309Fu32),
        ("pssbb (dsb #4)", 0xD503_349F),
        ("reserved dmb #0", 0xD503_30BF),
        ("load-only dmb ishld", 0xD503_39BF),
        ("non-shareable dmb nsh", 0xD503_37BF),
    ] {
        assert_eq!(
            kproof_verify::verify(&words_to_bytes(&[word, RET]), &void_c, &empty)
                .expect_err(&format!("MUST reject {name}"))
                .code,
            DiagCode::ForbiddenInsn
        );
    }
    for &ok_barrier in &[0xD503_3ABF, 0xD503_3BBF, 0xD503_3F9F] {
        // dmb ishst, dmb ish, dsb sy
        kproof_verify::verify(&words_to_bytes(&[ok_barrier, RET]), &void_c, &empty)
            .expect("shareable store-ordering barrier must verify");
    }

    // 9c. Low: AAPCS64 stack frame > 8 slots (144B), non-canonical `add lsr #0`, and misaligned `ldr q` .rodata
    assert_eq!(
        kproof_verify::verify(
            &words_to_bytes(&[sub_x_imm(31, 31, 144), add_x_imm(31, 31, 144), RET]),
            &void_c,
            &empty
        )
        .unwrap_err()
        .code,
        DiagCode::StackMutationForbidden
    );
    assert_eq!(
        kproof_verify::verify(
            &words_to_bytes(&[movz_x(1, 5, 0), movz_x(2, 3, 0), 0x8B42_0020, RET]), // add x0, x1, x2, lsr #0
            &void_c,
            &empty
        )
        .unwrap_err()
        .code,
        DiagCode::ForbiddenInsn
    );
    // `ldr q0, 0x08` at offset 0 pointing to 8-byte (not 16-byte!) aligned .rodata -> OutOfBoundsAccess
    let mut misalign_ro = words_to_bytes(&[ldr_q_lit(0, 2), RET]);
    misalign_ro.extend_from_slice(&[0u8; 16]);
    let misalign_proof = ProofMap {
        loop_invariants: BTreeMap::new(),
        rodata_offset: Some(8),
    };
    assert_eq!(
        kproof_verify::verify(&misalign_ro, &void_c, &misalign_proof)
            .unwrap_err()
            .code,
        DiagCode::OutOfBoundsAccess
    );

    // 9d. M7: Valid `LSRV` & `ASRV` variable shifts MUST verify (and execute live on AArch64)!
    let shift_c = base_aapcs_contract("a64_lsrv_asrv", vec![], ReturnDecl::Scalar { bits: 64 });
    // movz x0, #0x80; movz x1, #2; lsrv x0, x0, x1 (= 0x20); asrv x0, x0, x1 (= 0x08); ret
    let shift_code = words_to_bytes(&[
        movz_x(0, 0x80, 0),
        movz_x(1, 2, 0),
        0x9AC1_2400, // lsrv x0, x0, x1
        0x9AC1_2800, // asrv x0, x0, x1
        RET,
    ]);
    kproof_verify::verify(&shift_code, &shift_c, &empty)
        .expect("valid LSRV/ASRV variable shifts must verify");
    #[cfg(target_arch = "aarch64")]
    {
        let k = VerifiedKernel::verify_and_load(&shift_code, &shift_c, &empty)
            .expect("load lsrv/asrv");
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(k.code_page().code_ptr()) };
        assert_eq!(f(), 8);

        // B11 / Claude M4: VerifiedKernel::verify_and_load with `rodata_offset` splits `.text` (RX)
        // and `.rodata` (RO/NX) across an exact OS page boundary while preserving PC-relative literal loads!
        let mut ro_code = words_to_bytes(&[
            ldr_q_lit(0, 4), // 0x00: ldr q0, +16 (offset 0x10)
            RET,             // 0x04: ret (returns s0 = lane 0 of q0)
            NOP,             // 0x08: nop
            NOP,             // 0x0c: nop
        ]);
        ro_code.extend_from_slice(&42.25f32.to_le_bytes());
        ro_code.extend_from_slice(&[0u8; 12]);
        let ro_proof = ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(16),
        };
        let ro_c = base_aapcs_contract("a64_rodata_nx", vec![], ReturnDecl::Float32);
        let rk = VerifiedKernel::verify_and_load(&ro_code, &ro_c, &ro_proof)
            .expect("load a64 rodata_nx");
        assert!(rk.code_page().rodata_ptr().is_some());
        let rf: extern "C" fn() -> f32 = unsafe { std::mem::transmute(rk.code_page().code_ptr()) };
        assert_eq!(rf(), 42.25f32);
    }
}
