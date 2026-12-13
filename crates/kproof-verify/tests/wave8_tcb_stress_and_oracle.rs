//! Wave 8 external TCB stress, red-team & bitvector soundness oracle tests.
//!
//! Strictly external to the locked `kproof-policy-v0.13.1` TCB (`crates/kproof-spec/src/*` and
//! `crates/kproof-verify/src/*` are untouched). Covers:
//!   1. Expanded prefix-mutation matrix (`vzeroupper`, `sfence`, `push`/`pop`, `nop`, `vmovnt*`,
//!      `vround*`, `tzcnt`/`lzcnt`/`blsr`, `bswap r16`, forbidden prefixes before VEX/EVEX).
//!   2. Nested 3-header SCC termination, multi-path header-edge meet, irreducible back-edges,
//!      and `TerminationStatus::Unproven` boundary behavior.
//!   3. Win64 XMM frame, stack/pointer-leak, and NT-store diamond/loop fencing red-team suite.
//!   4. Standalone bitvector transfer-function soundness oracle across v0.13 scalar ops & `align_mult`.
//!   5. Timed DoS regression probes (`FactStore` closure & multi-`ContextStruct` high-symbol contracts).
use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use kproof_spec::{
    Abi, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode, FpPolicy, Gpr, InvariantReg,
    LoopInvariant, LoopVariant, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm,
    ReturnDecl, SymFact, TerminationStatus,
};
use kproof_verify::domain::AbsVal;
use kproof_verify::{verify, verify_and_inspect};
use std::collections::BTreeMap;
use std::time::Instant;

fn full_mem_contract(abi: Abi) -> Contract {
    Contract {
        name: "wave8_probe".into(),
        abi,
        required_features: vec![
            CpuFeature::Sse2,
            CpuFeature::Popcnt,
            CpuFeature::Bmi1,
            CpuFeature::Lzcnt,
            CpuFeature::F16c,
            CpuFeature::Avx2,
            CpuFeature::Fma,
            CpuFeature::Avx512F,
            CpuFeature::Avx512Bw,
            CpuFeature::Avx512Dq,
            CpuFeature::Avx512Vl,
        ],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "dst".into(),
                kind: ParamKind::Ptr { region: "dst".into() },
            },
            ParamDecl {
                name: "src".into(),
                kind: ParamKind::Ptr { region: "src".into() },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 64,
                    max_u64: 4096,
                },
            },
        ],
        regions: vec![
            RegionDecl {
                id: "dst".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 4,
                len_param: "n".into(),
                disjoint_from: vec!["src".into()],
                align_bytes: 64,
            },
            RegionDecl {
                id: "src".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 4,
                len_param: "n".into(),
                disjoint_from: vec!["dst".into()],
                align_bytes: 64,
            },
        ],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    }
}

/// 1. Expanded prefix-mutation decoder matrix on v0.13 scalar/SIMD/fencing/stack ops + pre-VEX/EVEX prefixes.
#[test]
fn wave8_expanded_prefix_mutation_matrix() {
    let c = full_mem_contract(Abi::SysV64);
    let empty_proof = ProofMap::default();
    let forbidden_always: &[u8] = &[0xF0, 0xF2, 0xF3, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65];
    let all_legacy_pfx: &[u8] = &[0x66, 0x67, 0xF0, 0xF2, 0xF3, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65];

    let non_mem_vex_evex_reject: &[u8] = &[0x66, 0xF0, 0xF2, 0xF3, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65];

    // (a) `vzeroupper` (`C5 F8 77`): EVERY legacy/REX prefix INCLUDING `0x67` MUST reject in v0.14.0!
    for pfx in all_legacy_pfx.iter().copied().chain(0x40u8..=0x4F) {
        let bytes = vec![0x48, 0x31, 0xC0, pfx, 0xC5, 0xF8, 0x77, 0xC3];
        assert!(
            verify(&bytes, &c, &empty_proof).is_err(),
            "prefixed vzeroupper (0x{pfx:02X} C5 F8 77) MUST reject"
        );
    }

    // (b) `sfence` (`0F AE F8`): forbidden_always + `0x67` MUST reject.
    for &pfx in std::iter::once(&0x67u8).chain(forbidden_always.iter()) {
        let bytes = vec![0x48, 0x31, 0xC0, pfx, 0x0F, 0xAE, 0xF8, 0xC3];
        assert!(
            verify(&bytes, &c, &empty_proof).is_err(),
            "prefixed sfence (0x{pfx:02X} 0F AE F8) MUST reject"
        );
    }

    // (c) `push rbx; pop rbx` (`53 5B`): `0x66`, `0x67`, and all forbidden_always MUST reject.
    for &pfx in [0x66u8, 0x67u8].iter().chain(forbidden_always.iter()) {
        let push_mut = vec![pfx, 0x53, 0x5B, 0x48, 0x31, 0xC0, 0xC3];
        assert!(
            verify(&push_mut, &c, &empty_proof).is_err(),
            "prefixed push rbx (0x{pfx:02X} 53) MUST reject"
        );
        let pop_mut = vec![0x53, pfx, 0x5B, 0x48, 0x31, 0xC0, 0xC3];
        assert!(
            verify(&pop_mut, &c, &empty_proof).is_err(),
            "prefixed pop rbx (0x{pfx:02X} 5B) MUST reject"
        );
    }

    // (d) `nop` (`90`): `0x67`, `F0` (LOCK), `F2`, segment overrides MUST reject (`F3 90` = `pause` MUST reject too!).
    for &pfx in std::iter::once(&0x67u8).chain(forbidden_always.iter()) {
        let bytes = vec![0x48, 0x31, 0xC0, pfx, 0x90, 0xC3];
        assert!(
            verify(&bytes, &c, &empty_proof).is_err(),
            "prefixed nop (0x{pfx:02X} 90) MUST reject"
        );
    }

    // (e) 16-bit `bswap ax` (`66 0F C8`), 16-bit `tzcnt ax, dx` (`66 F3 0F BC C2`), 16-bit
    //     `lzcnt ax, dx` (`66 F3 0F BD C2`), and `F3 F2 48 0F BC/BD` (reverted to `bsf`/`bsr`) MUST reject!
    for (label, bad16) in [
        ("16-bit bswap ax", vec![0x48, 0x31, 0xC0, 0x66, 0x0F, 0xC8, 0xC3]),
        ("16-bit tzcnt ax, dx", vec![0x48, 0x31, 0xC0, 0x66, 0xF3, 0x0F, 0xBC, 0xC2, 0xC3]),
        ("16-bit lzcnt ax, dx", vec![0x48, 0x31, 0xC0, 0x66, 0xF3, 0x0F, 0xBD, 0xC2, 0xC3]),
        ("F3 F2 tzcnt -> bsf", vec![0x48, 0x31, 0xC0, 0xF3, 0xF2, 0x48, 0x0F, 0xBC, 0xC2, 0xC3]),
        ("F3 F2 lzcnt -> bsr", vec![0x48, 0x31, 0xC0, 0xF3, 0xF2, 0x48, 0x0F, 0xBD, 0xC2, 0xC3]),
    ] {
        assert!(
            verify(&bad16, &c, &empty_proof).is_err(),
            "{label} MUST reject"
        );
    }
    // Canonical 32-bit `bswap eax` (`0F C8`) & 64-bit `bswap rax` (`48 0F C8`) MUST verify.
    assert!(verify(&[0x48, 0x31, 0xC0, 0x0F, 0xC8, 0xC3], &c, &empty_proof).is_ok());
    assert!(verify(&[0x48, 0x31, 0xC0, 0x48, 0x0F, 0xC8, 0xC3], &c, &empty_proof).is_ok());

    // (f) `vmovntps [rdi], zmm0` + `sfence`, `vroundps ymm0, ymm0, 9`, `vrndscaleps zmm0, zmm0, 9`,
    //     `tzcnt rax, rdx`, `lzcnt rax, rdx`, `blsr rax, rdx`: prefixes before VEX/EVEX/body MUST reject!
    let mut a_nt = CodeAssembler::new(64).unwrap();
    a_nt.vpxord(zmm0, zmm0, zmm0).unwrap();
    let pre_nt = a_nt.assemble(0).unwrap();

    let bodies: &[(&str, Vec<u8>, bool)] = &[
        (
            "vmovntps [rdi], zmm0",
            vec![0x62, 0xF1, 0x7C, 0x48, 0x2B, 0x07],
            true,
        ),
        (
            "vmovntdq [rdi], zmm0",
            vec![0x62, 0xF1, 0x7D, 0x48, 0xE7, 0x07],
            true,
        ),
        (
            "vmovntpd [rdi], zmm0",
            vec![0x62, 0xF1, 0xFD, 0x48, 0x2B, 0x07],
            true,
        ),
        (
            "vroundps ymm0, ymm0, 9",
            vec![0xC4, 0xE3, 0x7D, 0x08, 0xC0, 0x09],
            false,
        ),
        (
            "vrndscaleps zmm0, zmm0, 9",
            vec![0x62, 0xF3, 0x7D, 0x48, 0x08, 0xC0, 0x09],
            false,
        ),
        ("tzcnt rax, rdx", vec![0xF3, 0x48, 0x0F, 0xBC, 0xC2], false),
        ("lzcnt rax, rdx", vec![0xF3, 0x48, 0x0F, 0xBD, 0xC2], false),
        ("blsr rax, rdx", vec![0xC4, 0xE2, 0xF8, 0xF3, 0xCA], false),
    ];

    for (name, body, needs_sfence) in bodies {
        // Baseline must accept!
        let mut ok_buf = vec![0x48, 0x31, 0xC0];
        ok_buf.extend_from_slice(&pre_nt);
        ok_buf.extend_from_slice(body);
        if *needs_sfence {
            ok_buf.extend_from_slice(&[0x0F, 0xAE, 0xF8]); // sfence
        }
        ok_buf.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]); // vzeroupper; ret
        verify(&ok_buf, &c, &empty_proof)
            .unwrap_or_else(|e| panic!("baseline `{name}` must verify: {e:?}"));

        // Prepending ANY forbidden prefix including global `0x67` MUST reject in v0.14.0!
        let is_vex_or_evex = matches!(body[0], 0xC4 | 0xC5 | 0x62);
        let test_pfxs: Vec<u8> = if is_vex_or_evex {
            let _ = non_mem_vex_evex_reject;
            all_legacy_pfx.iter().copied().chain(0x40u8..=0x4F).collect()
        } else {
            // For 64-bit `F3 48 0F BC/BD` (`tzcnt`/`lzcnt`), REX.W overrides `0x66` and trailing
            // mandatory `F3` overrides leading `F2` (16-bit & `F3 F2` forms are rejected in (e));
            // `0x67`, LOCK, and all segment overrides MUST always reject!
            vec![0x67, 0xF0, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65]
        };
        for pfx in test_pfxs {
            let mut bad = vec![0x48, 0x31, 0xC0];
            bad.extend_from_slice(&pre_nt);
            bad.push(pfx);
            bad.extend_from_slice(body);
            if *needs_sfence {
                bad.extend_from_slice(&[0x0F, 0xAE, 0xF8]);
            }
            bad.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
            assert!(
                verify(&bad, &c, &empty_proof).is_err(),
                "prefixed `{name}` with 0x{pfx:02X} MUST reject"
            );
        }
    }
}

/// 2. Nested 3-header SCC termination, multi-path header-edge meet, irreducible back-edges & Unproven status.
#[test]
fn wave8_cfg_nested_3header_scc_multipath_and_irreducible_redteam() {
    let scalar_contract = Contract {
        name: "cfg_redteam".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 0,
                    max_u64: 100,
                },
            },
            ParamDecl {
                name: "m".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 0,
                    max_u64: 100,
                },
            },
            ParamDecl {
                name: "k".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 0,
                    max_u64: 100,
                },
            },
        ],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 1024,
    };

    // Helper: build a 3-deep nested loop:
    //   for i in 0..n (r8) { for j in 0..m (r9) { for p in 0..k (r10) { ... } } }
    // `sabotage_outer_in_innermost`: if true, `dec r8` inside innermost loop (increases variant `n - r8`!).
    let build_3deep = |sabotage_outer_in_innermost: bool, omit_variant: bool| -> (Vec<u8>, ProofMap) {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut h0 = a.create_label();
        let mut h1 = a.create_label();
        let mut h2 = a.create_label();
        let mut end2 = a.create_label();
        let mut end1 = a.create_label();
        let mut done = a.create_label();

        a.xor(eax, eax).unwrap();
        a.xor(r8d, r8d).unwrap();

        a.set_label(&mut h0).unwrap();
        a.cmp(r8, rdi).unwrap();
        a.jae(done).unwrap();
        a.xor(r9d, r9d).unwrap();

        a.set_label(&mut h1).unwrap();
        a.cmp(r9, rsi).unwrap();
        a.jae(end1).unwrap();
        a.xor(r10d, r10d).unwrap();

        a.set_label(&mut h2).unwrap();
        a.cmp(r10, rdx).unwrap();
        a.jae(end2).unwrap();
        a.inc(rax).unwrap();
        if sabotage_outer_in_innermost {
            // Mutates outer loop variable `r8` backwards (`r8 = 0`) inside innermost SCC -> breaks outer variant!
            a.xor(r8d, r8d).unwrap();
        }
        a.inc(r10).unwrap();
        a.jmp(h2).unwrap();

        a.set_label(&mut end2).unwrap();
        a.inc(r9).unwrap();
        a.jmp(h1).unwrap();

        a.set_label(&mut end1).unwrap();
        a.inc(r8).unwrap();
        a.jmp(h0).unwrap();

        a.set_label(&mut done).unwrap();
        a.ret().unwrap();

        let res = a.assemble_options(0, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let h0_off = res.label_ip(&h0).unwrap() as usize;
        let h1_off = res.label_ip(&h1).unwrap() as usize;
        let h2_off = res.label_ip(&h2).unwrap() as usize;
        let bytes = res.inner.code_buffer;

        let mut base_regs = BTreeMap::new();
        base_regs.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        base_regs.insert(Gpr::Rdi, InvariantReg::EqParam { param: "n".into() });
        base_regs.insert(Gpr::Rsi, InvariantReg::EqParam { param: "m".into() });
        base_regs.insert(Gpr::Rdx, InvariantReg::EqParam { param: "k".into() });
        base_regs.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 0, max_u64: 100, mod_align: 1 });

        let inv0 = LoopInvariant {
            regs: base_regs.clone(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![SymFact::RegLeParam { reg: Gpr::R8, param: "n".into() }],
            variant: if omit_variant {
                None
            } else {
                Some(LoopVariant::ParamMinusReg { param: "n".into(), reg: Gpr::R8 })
            },
        };

        let mut regs1 = base_regs.clone();
        regs1.insert(Gpr::R9, InvariantReg::Scalar { min_u64: 0, max_u64: 100, mod_align: 1 });
        let inv1 = LoopInvariant {
            regs: regs1.clone(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![
                SymFact::RegLtParam { reg: Gpr::R8, param: "n".into() },
                SymFact::RegLeParam { reg: Gpr::R9, param: "m".into() },
            ],
            variant: Some(LoopVariant::ParamMinusReg { param: "m".into(), reg: Gpr::R9 }),
        };

        let mut regs2 = regs1;
        regs2.insert(Gpr::R10, InvariantReg::Scalar { min_u64: 0, max_u64: 100, mod_align: 1 });
        let inv2 = LoopInvariant {
            regs: regs2,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![
                SymFact::RegLtParam { reg: Gpr::R8, param: "n".into() },
                SymFact::RegLtParam { reg: Gpr::R9, param: "m".into() },
                SymFact::RegLeParam { reg: Gpr::R10, param: "k".into() },
            ],
            variant: Some(LoopVariant::ParamMinusReg { param: "k".into(), reg: Gpr::R10 }),
        };

        let mut pm = ProofMap::default();
        pm.loop_invariants.insert(h0_off, inv0);
        pm.loop_invariants.insert(h1_off, inv1);
        pm.loop_invariants.insert(h2_off, inv2);
        (bytes, pm)
    };

    // 2a. Valid 3-deep nested loop MUST verify with TerminationStatus::Proven!
    let (ok_3, pm_ok3) = build_3deep(false, false);
    let cert_ok3 = verify(&ok_3, &scalar_contract, &pm_ok3)
        .unwrap_or_else(|e| panic!("valid 3-deep nested loop must verify: {e:?}"));
    assert_eq!(cert_ok3.termination, TerminationStatus::Proven);

    // 2b. Deepest inner loop resetting outer loop counter `r8 = 0` breaks outer SCC variant -> MUST reject!
    let (bad_3, pm_bad3) = build_3deep(true, false);
    let err_bad3 = verify(&bad_3, &scalar_contract, &pm_bad3)
        .expect_err("innermost SCC mutating outer loop variant MUST reject");
    assert_eq!(err_bad3.code, DiagCode::VariantNotDecreasing);

    // 2c. Omitting outer variant returns `TerminationStatus::Unproven` (v0.13.1 TCB boundary; rejected by kproof-exec).
    let (unp_3, pm_unp3) = build_3deep(false, true);
    let cert_unp3 = verify(&unp_3, &scalar_contract, &pm_unp3)
        .unwrap_or_else(|e| panic!("missing variant loop should return Unproven in v0.13.1 TCB: {e:?}"));
    assert_eq!(cert_unp3.termination, TerminationStatus::Unproven);

    // 2d. Multi-path header-edge meet: two paths from `h_out` to `h_in`, one preserves `r8` (outer var),
    //     the other resets `r8 = 0` -> meet MUST reject!
    {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut h_out = a.create_label();
        let mut h_in = a.create_label();
        let mut bad_arm = a.create_label();
        let mut end_in = a.create_label();
        let mut done = a.create_label();

        a.xor(eax, eax).unwrap();
        a.xor(r8d, r8d).unwrap();
        a.set_label(&mut h_out).unwrap();
        a.cmp(r8, rdi).unwrap();
        a.jae(done).unwrap();
        a.xor(r9d, r9d).unwrap();
        a.cmp(rdx, 0i32).unwrap();
        a.je(bad_arm).unwrap();
        a.jmp(h_in).unwrap(); // Good arm: preserves r8
        a.set_label(&mut bad_arm).unwrap();
        a.xor(r8d, r8d).unwrap(); // Bad arm: resets r8 = 0, increasing variant `n - r8`!
        a.set_label(&mut h_in).unwrap();
        a.cmp(r9, rsi).unwrap();
        a.jae(end_in).unwrap();
        a.inc(r9).unwrap();
        a.jmp(h_in).unwrap();
        a.set_label(&mut end_in).unwrap();
        a.inc(r8).unwrap();
        a.jmp(h_out).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();

        let res = a.assemble_options(0, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let h_out_off = res.label_ip(&h_out).unwrap() as usize;
        let h_in_off = res.label_ip(&h_in).unwrap() as usize;
        let mut regs_o = BTreeMap::new();
        regs_o.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        regs_o.insert(Gpr::Rdi, InvariantReg::EqParam { param: "n".into() });
        regs_o.insert(Gpr::Rsi, InvariantReg::EqParam { param: "m".into() });
        regs_o.insert(Gpr::Rdx, InvariantReg::EqParam { param: "k".into() });
        regs_o.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 0, max_u64: 100, mod_align: 1 });
        let mut regs_i = regs_o.clone();
        regs_i.insert(Gpr::R9, InvariantReg::Scalar { min_u64: 0, max_u64: 100, mod_align: 1 });

        let mut pm = ProofMap::default();
        pm.loop_invariants.insert(
            h_out_off,
            LoopInvariant {
                regs: regs_o,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![SymFact::RegLeParam { reg: Gpr::R8, param: "n".into() }],
                variant: Some(LoopVariant::ParamMinusReg { param: "n".into(), reg: Gpr::R8 }),
            },
        );
        pm.loop_invariants.insert(
            h_in_off,
            LoopInvariant {
                regs: regs_i,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![
                    SymFact::RegLtParam { reg: Gpr::R8, param: "n".into() },
                    SymFact::RegLeParam { reg: Gpr::R9, param: "m".into() },
                ],
                variant: Some(LoopVariant::ParamMinusReg { param: "m".into(), reg: Gpr::R9 }),
            },
        );
        let err = verify(&res.inner.code_buffer, &scalar_contract, &pm)
            .expect_err("multi-path header-edge where one arm breaks outer variant MUST reject");
        assert_eq!(err.code, DiagCode::VariantNotDecreasing);
    }

    // 2e. Irreducible dual-entry cycle without a valid back-edge invariant -> MUST reject!
    {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut l1 = a.create_label();
        let mut l2 = a.create_label();
        let mut done = a.create_label();

        a.xor(eax, eax).unwrap();
        a.cmp(rdi, 5i32).unwrap();
        a.ja(l2).unwrap(); // Jump directly into second half of cycle!
        a.set_label(&mut l1).unwrap();
        a.inc(rax).unwrap();
        a.set_label(&mut l2).unwrap();
        a.cmp(rax, rdi).unwrap();
        a.jae(done).unwrap();
        a.jmp(l1).unwrap(); // Back-edge to l1 (no invariant declared!)
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();

        let bytes = a.assemble(0).unwrap();
        let err = verify(&bytes, &scalar_contract, &ProofMap::default())
            .expect_err("irreducible cycle without invariant MUST reject");
        assert_eq!(err.code, DiagCode::MissingLoopInvariant);
    }
}

/// 3. Win64 XMM frame, stack/pointer-leak, and NT-store diamond/loop fencing red-team suite.
#[test]
fn wave8_win64_xmm_frame_pointer_leak_and_nt_store_diamond_loop_redteam() {
    let c_win = full_mem_contract(Abi::Win64);
    let c_sysv = full_mem_contract(Abi::SysV64);
    let empty_proof = ProofMap::default();

    // 3a. Win64 XMM frame violations:
    //   - Clobber xmm6 without saving -> CalleeSavedClobber
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.xor(eax, eax).unwrap();
        a.vxorps(xmm6, xmm6, xmm6).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        let err = verify(&a.assemble(0).unwrap(), &c_win, &empty_proof)
            .expect_err("clobbering xmm6 without save on Win64 MUST reject");
        assert_eq!(err.code, DiagCode::CalleeSavedClobber);
    }
    //   - Save xmm6 in 16B frame, clobber xmm6, restore, forget `add rsp, 16` -> UnbalancedStack
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.sub(rsp, 16i32).unwrap();
        a.vmovups(xmmword_ptr(rsp), xmm6).unwrap();
        a.vxorps(xmm6, xmm6, xmm6).unwrap();
        a.vmovups(xmm6, xmmword_ptr(rsp)).unwrap();
        a.xor(eax, eax).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        let err = verify(&a.assemble(0).unwrap(), &c_win, &empty_proof)
            .expect_err("unreleased Win64 XMM frame MUST reject");
        assert_eq!(err.code, DiagCode::UnbalancedStack);
    }
    //   - Save xmm6 in slot 0, restore into xmm7 (wrong register!) -> CalleeSavedClobber
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.sub(rsp, 16i32).unwrap();
        a.vmovups(xmmword_ptr(rsp), xmm6).unwrap();
        a.vxorps(xmm6, xmm6, xmm6).unwrap();
        a.vmovups(xmm7, xmmword_ptr(rsp)).unwrap();
        a.add(rsp, 16i32).unwrap();
        a.xor(eax, eax).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        assert!(
            verify(&a.assemble(0).unwrap(), &c_win, &empty_proof).is_err(),
            "restoring xmm6 slot into xmm7 MUST reject"
        );
    }
    //   - Valid Win64 XMM frame save/clobber/restore/release MUST pass!
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.sub(rsp, 16i32).unwrap();
        a.vmovups(xmmword_ptr(rsp), xmm6).unwrap();
        a.vxorps(xmm6, xmm6, xmm6).unwrap();
        a.vmovups(xmm6, xmmword_ptr(rsp)).unwrap();
        a.add(rsp, 16i32).unwrap();
        a.xor(eax, eax).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        verify(&a.assemble(0).unwrap(), &c_win, &empty_proof)
            .unwrap_or_else(|e| panic!("valid Win64 XMM frame must verify: {e:?}"));
    }

    // 3b. Pointer-leak & stack red-team:
    //   - Returning a contract pointer directly in `rax` -> InvalidReturnValue
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(rax, rdi).unwrap();
        a.ret().unwrap();
        let err = verify(&a.assemble(0).unwrap(), &c_sysv, &empty_proof)
            .expect_err("returning raw contract pointer in rax MUST reject");
        assert_eq!(err.code, DiagCode::InvalidReturnValue);
    }
    //   - Storing a contract pointer into ReadWrite buffer -> PointerLeak / Forbidden
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(qword_ptr(rdi), rsi).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        assert!(
            verify(&a.assemble(0).unwrap(), &c_sysv, &empty_proof).is_err(),
            "storing raw pointer into memory MUST reject"
        );
    }
    //   - Pushing volatile `rax` or duplicate `push rbx; push rbx` -> StackMutationForbidden
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.push(rax).unwrap();
        a.pop(rax).unwrap();
        a.xor(eax, eax).unwrap();
        a.ret().unwrap();
        assert!(verify(&a.assemble(0).unwrap(), &c_sysv, &empty_proof).is_err());

        let mut b = CodeAssembler::new(64).unwrap();
        b.push(rbx).unwrap();
        b.push(rbx).unwrap();
        b.pop(rbx).unwrap();
        b.pop(rbx).unwrap();
        b.xor(eax, eax).unwrap();
        b.ret().unwrap();
        assert!(verify(&b.assemble(0).unwrap(), &c_sysv, &empty_proof).is_err());
    }

    // 3c. Non-temporal store (`vmovntps`/`vmovntpd`) diamond branch & loop fencing red-team:
    //   - Diamond: arm 1 does `vmovntps` + `sfence`, arm 2 does `vmovntps` WITHOUT `sfence` -> MUST reject!
    {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut arm2 = a.create_label();
        let mut join = a.create_label();
        a.xor(eax, eax).unwrap();
        a.vpxord(zmm0, zmm0, zmm0).unwrap();
        a.cmp(rdx, 128i32).unwrap();
        a.jae(arm2).unwrap();
        a.vmovntps(zmmword_ptr(rdi), zmm0).unwrap();
        a.sfence().unwrap();
        a.jmp(join).unwrap();
        a.set_label(&mut arm2).unwrap();
        a.vmovntps(zmmword_ptr(rdi), zmm0).unwrap(); // Missing sfence on this arm!
        a.set_label(&mut join).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        assert!(
            verify(&a.assemble(0).unwrap(), &c_sysv, &empty_proof).is_err(),
            "diamond with unfenced vmovntps on one branch MUST reject"
        );
    }
    //   - Loop with `vmovntpd` inside loop: early-exit bypassing `sfence` MUST reject; `sfence` after loop MUST accept!
    for early_exit_bypasses_sfence in [true, false] {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut hdr = a.create_label();
        let mut after_loop = a.create_label();
        let mut early_ret = a.create_label();

        a.xor(eax, eax).unwrap();
        a.xor(r8d, r8d).unwrap();
        a.vpxord(zmm0, zmm0, zmm0).unwrap();
        a.set_label(&mut hdr).unwrap();
        a.lea(r9, r8 + 16).unwrap();
        a.cmp(r9, rdx).unwrap();
        a.ja(after_loop).unwrap();
        a.vmovntpd(zmmword_ptr(rdi + r8 * 4), zmm0).unwrap();
        if early_exit_bypasses_sfence {
            a.cmp(r8, 16i32).unwrap();
            a.je(early_ret).unwrap();
        }
        a.add(r8, 16i32).unwrap();
        a.jmp(hdr).unwrap();
        a.set_label(&mut after_loop).unwrap();
        a.sfence().unwrap();
        a.set_label(&mut early_ret).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();

        let res = a.assemble_options(0, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let hdr_off = res.label_ip(&hdr).unwrap() as usize;
        let mut regs = BTreeMap::new();
        regs.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        regs.insert(Gpr::Rdi, InvariantReg::PtrConst { region: "dst".into(), offset_bytes: 0 });
        regs.insert(Gpr::Rsi, InvariantReg::PtrConst { region: "src".into(), offset_bytes: 0 });
        regs.insert(Gpr::Rdx, InvariantReg::EqParam { param: "n".into() });
        regs.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 0, max_u64: 4096, mod_align: 16 });
        let mut pm = ProofMap::default();
        pm.loop_invariants.insert(
            hdr_off,
            LoopInvariant {
                regs,
                vec_regs: vec![0],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![SymFact::RegLeParam { reg: Gpr::R8, param: "n".into() }],
                variant: Some(LoopVariant::ParamMinusReg { param: "n".into(), reg: Gpr::R8 }),
            },
        );
        let vr = verify(&res.inner.code_buffer, &c_sysv, &pm);
        if early_exit_bypasses_sfence {
            assert!(vr.is_err(), "NT-store loop with early exit bypassing sfence MUST reject");
        } else {
            vr.unwrap_or_else(|e| panic!("NT-store loop with post-loop sfence must verify: {e:?}"));
        }
    }
}

/// 4. Standalone bitvector transfer-function soundness oracle across v0.13 scalar ops & `align_mult`.
#[test]
fn wave8_bitvector_transfer_function_soundness_oracle() {
    let edges: &[u64] = &[
        0,
        1,
        2,
        3,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        127,
        128,
        255,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX as u64 - 1,
        u32::MAX as u64,
        u32::MAX as u64 + 1,
        i64::MAX as u64 - 1,
        i64::MAX as u64,
        i64::MIN as u64,
        u64::MAX - 1,
        u64::MAX,
    ];
    let intervals: &[(u64, u64)] = &[
        (0, 0),
        (0, 1),
        (0, 64),
        (1, 255),
        (0, u32::MAX as u64),
        (0x7FFF_FFFE, 0x8000_0002),
        (i64::MAX as u64 - 2, i64::MIN as u64 + 2),
        (u64::MAX - 3, u64::MAX),
        (0, u64::MAX),
    ];

    let asm = |f: fn(&mut CodeAssembler) -> Result<(), IcedError>| -> Vec<u8> {
        let mut a = CodeAssembler::new(64).unwrap();
        f(&mut a).unwrap();
        a.ret().unwrap();
        a.assemble(0).unwrap()
    };

    // SysV64 args: rdi = a, rsi = b, returns rax
    type EvalFn = fn(u64, u64) -> u64;
    let ops: Vec<(&str, Vec<u8>, EvalFn)> = vec![
        ("tzcnt64", asm(|a| { a.tzcnt(rax, rdi) }), |a, _| a.trailing_zeros() as u64),
        ("tzcnt32", asm(|a| { a.tzcnt(eax, edi) }), |a, _| (a as u32).trailing_zeros() as u64),
        ("lzcnt64", asm(|a| { a.lzcnt(rax, rdi) }), |a, _| a.leading_zeros() as u64),
        ("lzcnt32", asm(|a| { a.lzcnt(eax, edi) }), |a, _| (a as u32).leading_zeros() as u64),
        ("blsr64", asm(|a| { a.blsr(rax, rdi) }), |a, _| a & a.wrapping_sub(1)),
        ("blsr32", asm(|a| { a.blsr(eax, edi) }), |a, _| {
            let x = a as u32;
            (x & x.wrapping_sub(1)) as u64
        }),
        ("bswap64", asm(|a| { a.mov(rax, rdi)?; a.bswap(rax) }), |a, _| a.swap_bytes()),
        ("bswap32", asm(|a| { a.mov(eax, edi)?; a.bswap(eax) }), |a, _| (a as u32).swap_bytes() as u64),
        ("rol64_7", asm(|a| { a.mov(rax, rdi)?; a.rol(rax, 7) }), |a, _| a.rotate_left(7)),
        ("ror64_13", asm(|a| { a.mov(rax, rdi)?; a.ror(rax, 13) }), |a, _| a.rotate_right(13)),
        ("popcnt64", asm(|a| { a.popcnt(rax, rdi) }), |a, _| a.count_ones() as u64),
        ("movsx8", asm(|a| { a.movsx(rax, dil) }), |a, _| (a as i8) as i64 as u64),
        ("movsx16", asm(|a| { a.movsx(rax, di) }), |a, _| (a as i16) as i64 as u64),
        ("movsxd", asm(|a| { a.movsxd(rax, edi) }), |a, _| (a as i32) as i64 as u64),
        ("neg64", asm(|a| { a.mov(rax, rdi)?; a.neg(rax) }), |a, _| a.wrapping_neg()),
        ("not64", asm(|a| { a.mov(rax, rdi)?; a.not(rax) }), |a, _| !a),
        ("shl64_3", asm(|a| { a.mov(rax, rdi)?; a.shl(rax, 3) }), |a, _| a << 3),
        ("and_align16", asm(|a| { a.mov(rax, rdi)?; a.and(rax, -16i32) }), |a, _| a & !15u64),
        ("cmovb_clamp", asm(|a| {
            a.mov(rax, rdi)?;
            a.cmp(rax, rsi)?;
            a.cmova(rax, rsi)
        }), |a, b| a.min(b)),
        ("cmovg_signed", asm(|a| {
            a.mov(rax, rdi)?;
            a.cmp(rax, rsi)?;
            a.cmovl(rax, rsi)
        }), |a, b| if (a as i64) >= (b as i64) { a } else { b }),
        ("adc64_after_add", asm(|a| {
            a.mov(rax, rdi)?;
            a.add(rax, rsi)?;
            a.adc(rax, rsi)
        }), |a, b| {
            let (s, c) = a.overflowing_add(b);
            s.wrapping_add(b).wrapping_add(c as u64)
        }),
        ("sbb64_after_sub", asm(|a| {
            a.mov(rax, rdi)?;
            a.sub(rax, rsi)?;
            a.sbb(rax, rsi)
        }), |a, b| {
            let (d, borrow) = a.overflowing_sub(b);
            d.wrapping_sub(b).wrapping_sub(borrow as u64)
        }),
    ];

    let gcd = |mut x: u64, mut y: u64| -> u64 {
        while y != 0 {
            let t = x % y;
            x = y;
            y = t;
        }
        x
    };

    let proof = ProofMap::default();
    for &(lo0, hi0) in intervals {
        for &(lo1, hi1) in intervals {
            let c = Contract {
                name: "oracle".into(),
                abi: Abi::SysV64,
                required_features: vec![CpuFeature::Popcnt, CpuFeature::Bmi1, CpuFeature::Lzcnt],
                fp_policy: FpPolicy::ExactBits,
                params: vec![
                    ParamDecl {
                        name: "a".into(),
                        kind: ParamKind::Scalar { bits: 64, min_u64: lo0, max_u64: hi0 },
                    },
                    ParamDecl {
                        name: "b".into(),
                        kind: ParamKind::Scalar { bits: 64, min_u64: lo1, max_u64: hi1 },
                    },
                ],
                regions: vec![],
                returns: ReturnDecl::Scalar { bits: 64 },
                max_bytes: 128,
            };
            let mut s0: Vec<u64> = edges.iter().copied().filter(|&v| v >= lo0 && v <= hi0).collect();
            s0.extend([lo0, hi0]);
            let mut s1: Vec<u64> = edges.iter().copied().filter(|&v| v >= lo1 && v <= hi1).collect();
            s1.extend([lo1, hi1]);

            for (name, bytes, eval) in &ops {
                let (_cert, ret_states) = verify_and_inspect(bytes, &c, &proof)
                    .unwrap_or_else(|e| panic!("oracle op `{name}` failed verify: {e:?}"));
                let mut claimed_min = u64::MAX;
                let mut claimed_max = 0u64;
                let mut claimed_align = 0u64;
                for st in &ret_states {
                    if let AbsVal::Scalar(s) = st.get(Gpr::Rax) {
                        let s = st.tightened_scalar(*s);
                        claimed_min = claimed_min.min(s.min);
                        claimed_max = claimed_max.max(s.max);
                        let am = s.align_mult.max(1);
                        claimed_align = if claimed_align == 0 { am } else { gcd(claimed_align, am) };
                    }
                }
                let claimed_align = claimed_align.max(1);
                for &a in &s0 {
                    for &b in &s1 {
                        let actual = eval(a, b);
                        assert!(
                            actual >= claimed_min && actual <= claimed_max,
                            "BITVECTOR INTERVAL VIOLATION in `{name}` a=[{lo0:#x},{hi0:#x}] b=[{lo1:#x},{hi1:#x}]: \
                             ({a:#x},{b:#x}) -> {actual:#x} not in [{claimed_min:#x},{claimed_max:#x}]"
                        );
                        assert_eq!(
                            actual % claimed_align,
                            0,
                            "BITVECTOR ALIGN_MULT VIOLATION in `{name}`: ({a:#x},{b:#x}) -> {actual:#x} not div by {claimed_align}"
                        );
                    }
                }
            }
        }
    }
}

/// 5. Timed DoS regression probes for `FactStore` transitive closure and multi-`ContextStruct` contracts.
#[test]
fn wave8_timed_dos_regression_probes() {
    // 5a. Multi-`ContextStruct` contract (4 structs x 64 scalar fields = 256 symbols) with straight-line ALU.
    let mut params = Vec::new();
    for s in 0..4 {
        let mut fields = Vec::new();
        for f in 0..64 {
            fields.push(CtxField {
                offset: f * 8,
                name: format!("s{s}_f{f}"),
                kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 1000 },
            });
        }
        params.push(ParamDecl {
            name: format!("ctx{s}"),
            kind: ParamKind::ContextStruct { fields },
        });
    }
    let c_multi_ctx = Contract {
        name: "dos_multi_ctx".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params,
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    };
    let mut a = CodeAssembler::new(64).unwrap();
    a.xor(eax, eax).unwrap();
    for i in 0..64 {
        a.mov(r10, qword_ptr(rdi + (i * 8) as i32)).unwrap();
        a.add(rax, r10).unwrap();
        a.add(rax, 1i32).unwrap();
    }
    a.ret().unwrap();
    let code_multi = a.assemble(0).unwrap();

    let t0 = Instant::now();
    verify(&code_multi, &c_multi_ctx, &ProofMap::default())
        .unwrap_or_else(|e| panic!("multi-ctx probe should verify: {e:?}"));
    let max_ms = if cfg!(debug_assertions) { 3000 } else { 500 };
    assert!(
        t0.elapsed().as_millis() < max_ms,
        "multi-ContextStruct verification exceeded budget ({max_ms}ms): {:?}",
        t0.elapsed()
    );

    // 5b. Chained relational `cmp` + `jb` staircase inside `FactStore` (64 guarded comparisons).
    let mut a2 = CodeAssembler::new(64).unwrap();
    let mut done = a2.create_label();
    a2.xor(eax, eax).unwrap();
    for step in 1..=64i32 {
        a2.mov(r10, qword_ptr(rdi + ((step - 1) * 8) as i32)).unwrap();
        a2.cmp(r10, step * 10).unwrap();
        a2.ja(done).unwrap();
        a2.add(rax, r10).unwrap();
    }
    a2.set_label(&mut done).unwrap();
    a2.ret().unwrap();
    let code_stair = a2.assemble(0).unwrap();

    let t1 = Instant::now();
    verify(&code_stair, &c_multi_ctx, &ProofMap::default())
        .unwrap_or_else(|e| panic!("FactStore staircase should verify: {e:?}"));
    assert!(
        t1.elapsed().as_millis() < max_ms,
        "FactStore staircase verification exceeded budget ({max_ms}ms): {:?}",
        t1.elapsed()
    );
}

/// 6. Explicit `kproof-policy-v0.14.0` TCB hardening regressions:
///    - SPE imm8 bit 3 (`0x08`) & `<= 0x0F` enforcement on `vround*`/`vrndscale*`
///    - Bounded `prefetch` (`Ptr`-only, `-64 <= disp <= 4096`)
///    - Orphan `RegionDecl` & `CtxField.offset > 65_536` contract rejection
///    - Contradictory `mod_align` & empty interval bottom propagation (`try_tightened_scalar`)
#[test]
fn v014_tcb_hardening_regressions() {
    let c = full_mem_contract(Abi::SysV64);
    let empty = ProofMap::default();

    // 6a. `vroundps`/`vrndscaleps` SPE imm8 enforcement
    let mut a_pre = CodeAssembler::new(64).unwrap();
    a_pre.xor(eax, eax).unwrap();
    a_pre.vpxord(zmm0, zmm0, zmm0).unwrap();
    let pre = a_pre.assemble(0).unwrap();

    // Missing SPE bit (imm8 = 0x01) -> MUST reject!
    let mut bad_vround_spe = pre.clone();
    bad_vround_spe.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x08, 0xC0, 0x01, 0xC5, 0xF8, 0x77, 0xC3]);
    assert_eq!(verify(&bad_vround_spe, &c, &empty).unwrap_err().code, DiagCode::ForbiddenInsn);

    // VEX vroundps with imm8 > 0x0F (0x18 has bit 3 set but bit 4 set) -> MUST reject!
    let mut bad_vround_hi = pre.clone();
    bad_vround_hi.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x08, 0xC0, 0x18, 0xC5, 0xF8, 0x77, 0xC3]);
    assert_eq!(verify(&bad_vround_hi, &c, &empty).unwrap_err().code, DiagCode::ForbiddenInsn);

    // EVEX vrndscaleps missing SPE bit (imm8 = 0x00) -> MUST reject!
    let mut bad_vrnd_spe = pre.clone();
    bad_vrnd_spe.extend_from_slice(&[0x62, 0xF3, 0x7D, 0x48, 0x08, 0xC0, 0x00, 0xC5, 0xF8, 0x77, 0xC3]);
    assert_eq!(verify(&bad_vrnd_spe, &c, &empty).unwrap_err().code, DiagCode::ForbiddenInsn);

    // Canonical SPE imm8 = 0x09 -> MUST verify!
    let mut ok_vround = pre.clone();
    ok_vround.extend_from_slice(&[0xC4, 0xE3, 0x7D, 0x08, 0xC0, 0x09, 0xC5, 0xF8, 0x77, 0xC3]);
    verify(&ok_vround, &c, &empty).expect("vroundps imm8=0x09 must verify");

    // 6b. Bounded `prefetch`: `Ptr` + disp in [-64, 4096] allowed; disp > 4096, disp < -64, and `CtxPtr` rejected!
    let mut a_pf_ok = CodeAssembler::new(64).unwrap();
    a_pf_ok.xor(eax, eax).unwrap();
    a_pf_ok.prefetcht0(byte_ptr(rdi + 1024)).unwrap();
    a_pf_ok.ret().unwrap();
    verify(&a_pf_ok.assemble(0).unwrap(), &c, &empty).expect("prefetch +1024 must verify");

    let mut a_pf_far = CodeAssembler::new(64).unwrap();
    a_pf_far.xor(eax, eax).unwrap();
    a_pf_far.prefetcht0(byte_ptr(rdi + 8192)).unwrap();
    a_pf_far.ret().unwrap();
    assert_eq!(
        verify(&a_pf_far.assemble(0).unwrap(), &c, &empty).unwrap_err().code,
        DiagCode::OutOfBoundsAccess
    );

    let mut a_pf_neg = CodeAssembler::new(64).unwrap();
    a_pf_neg.xor(eax, eax).unwrap();
    a_pf_neg.prefetcht0(byte_ptr(rdi - 128)).unwrap();
    a_pf_neg.ret().unwrap();
    assert_eq!(
        verify(&a_pf_neg.assemble(0).unwrap(), &c, &empty).unwrap_err().code,
        DiagCode::OutOfBoundsAccess
    );

    // Prefetch on ContextStruct pointer -> InvalidPointerBase!
    let ctx_c = Contract {
        name: "ctx_pf".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct {
                fields: vec![CtxField {
                    name: "n".into(),
                    offset: 0,
                    kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 10 },
                }],
            },
        }],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    let mut a_pf_ctx = CodeAssembler::new(64).unwrap();
    a_pf_ctx.prefetcht0(byte_ptr(rdi)).unwrap();
    a_pf_ctx.ret().unwrap();
    assert_eq!(
        verify(&a_pf_ctx.assemble(0).unwrap(), &ctx_c, &empty).unwrap_err().code,
        DiagCode::InvalidPointerBase
    );

    // 6c. Orphan `RegionDecl` & `CtxField.offset > MAX_CTX_OFFSET_BYTES` rejected in `Contract::validate()`
    let orphan_c = Contract {
        name: "orphan_region".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "n".into(),
            kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 16 },
        }],
        regions: vec![RegionDecl {
            id: "unused_region".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 4,
        }],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    assert_eq!(verify(&[0xC3], &orphan_c, &empty).unwrap_err().code, DiagCode::InvalidContract);

    let huge_ctx_c = Contract {
        name: "huge_ctx_offset".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct {
                fields: vec![CtxField {
                    name: "n".into(),
                    offset: kproof_spec::MAX_CTX_OFFSET_BYTES + 8,
                    kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 10 },
                }],
            },
        }],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    assert_eq!(verify(&[0xC3], &huge_ctx_c, &empty).unwrap_err().code, DiagCode::InvalidContract);

    // 6d. Contradictory `mod_align` in LoopInvariant rejected (range [1, 3] has no multiple of 4)
    let mut bad_align_regs = BTreeMap::new();
    bad_align_regs.insert(
        Gpr::Rax,
        InvariantReg::Scalar {
            min_u64: 1,
            max_u64: 3,
            mod_align: 4,
        },
    );
    let mut bad_align_invs = BTreeMap::new();
    bad_align_invs.insert(
        0usize,
        LoopInvariant {
            regs: bad_align_regs,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: None,
        },
    );
    let simple_c = Contract {
        name: "bad_align".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    assert_eq!(
        verify(
            &[0xC3],
            &simple_c,
            &ProofMap {
                loop_invariants: bad_align_invs,
                rodata_offset: None,
            },
        )
        .unwrap_err()
        .code,
        DiagCode::InvalidLoopInvariant
    );

    // 6e. `try_tightened_scalar` empty interval returns `None` and `tightened_scalar` widens to `top()`
    let mut st = kproof_verify::domain::AbstractState::from_contract(&simple_c);
    let atom = st.fresh_temp();
    st.facts.set_atom_bounds(atom, 100, 200);
    let contradictory = kproof_verify::domain::SymScalar {
        min: 0,
        max: 50,
        expr: Some(kproof_verify::domain::SymExpr { atom, delta: 0 }),
        align_mult: 1,
    };
    assert!(st.try_tightened_scalar(contradictory).is_none());
    let widened = st.tightened_scalar(contradictory);
    assert_eq!(widened.min, 0);
    assert_eq!(widened.max, u64::MAX);
}
