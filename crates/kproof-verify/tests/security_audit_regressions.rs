use std::collections::BTreeMap;
use std::time::Instant;

use kproof_spec::{
    Abi, Contract, CpuFeature, DiagCode, FpPolicy, Gpr, InvariantReg, LoopInvariant, ParamDecl,
    ParamKind, ProofMap, RegionDecl, RegionPerm, ReturnDecl,
};
use kproof_verify::domain::facts::{FactStore, SymAtom};

fn x86_contract(features: Vec<CpuFeature>) -> Contract {
    Contract {
        name: "tcb_audit_probe".into(),
        abi: Abi::SysV64,
        required_features: features,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "dst".into(),
                kind: ParamKind::Ptr {
                    region: "dst".into(),
                },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 16,
                    max_u64: 1024,
                },
            },
        ],
        regions: vec![RegionDecl {
            id: "dst".into(),
            perm: RegionPerm::ReadWrite,
            elem_size: 2,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 2,
        }],
        returns: ReturnDecl::Void,
        max_bytes: 65_536,
    }
}

#[test]
fn t1_rejects_vex3_mask_ops_with_cleared_b_or_x_bits() {
    let c = x86_contract(vec![CpuFeature::Avx2, CpuFeature::Avx512F, CpuFeature::Avx512Bw]);
    let empty = ProofMap::default();
    // Prologue: `vxorps xmm0, xmm0, xmm0` (zeros zmm0) + `vcmpps k1, zmm0, zmm0, 0` (inits k1)
    let init_k1: &[u8] = &[0xC5, 0xF8, 0x57, 0xC0, 0x62, 0xF1, 0x7C, 0x48, 0xC2, 0xC8, 0x00];
    let with_init = |tail: &[u8]| -> Vec<u8> {
        let mut v = init_k1.to_vec();
        v.extend_from_slice(tail);
        v
    };

    // Canonical VEX3 `kandw k1, k1, k1` (C4 E1 74 41 C9) + `kmovw eax, k1` (C4 E1 78 93 C1) -> MUST verify
    let valid = with_init(&[0xC4, 0xE1, 0x74, 0x41, 0xC9, 0xC4, 0xE1, 0x78, 0x93, 0xC1, 0xC3]);
    kproof_verify::verify(&valid, &c, &empty)
        .expect("canonical VEX3 kandw + kmovw eax, k1 must verify");

    // Non-canonical VEX3 with VEX.B=0 (0xC1) or VEX.X=0 (0xA1) -> MUST fail closed!
    for (label, tail) in [
        ("kmovw VEX.B=0", &[0xC4u8, 0xC1, 0x78, 0x93, 0xC1, 0xC3][..]),
        ("kmovw VEX.X=0", &[0xC4u8, 0xA1, 0x78, 0x93, 0xC1, 0xC3][..]),
        ("kandw VEX.B=0", &[0xC4u8, 0xC1, 0x74, 0x41, 0xC9, 0xC3][..]),
        ("kandw VEX.X=0", &[0xC4u8, 0xA1, 0x74, 0x41, 0xC9, 0xC3][..]),
        ("knotw VEX.B=0", &[0xC4u8, 0xC1, 0x78, 0x44, 0xC9, 0xC3][..]),
    ] {
        let bytes = with_init(tail);
        let err = kproof_verify::verify(&bytes, &c, &empty)
            .expect_err(&format!("T1: {label} MUST be rejected"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "T1 wrong diag for {label}");
    }
}

#[test]
fn t4_rejects_non_canonical_vex_l1_scalar_float_ops() {
    let c = x86_contract(vec![CpuFeature::Avx2]);
    let empty = ProofMap::default();

    // Canonical `vxorps xmm0, xmm0, xmm0` + `vaddss xmm0, xmm0, xmm0` (L=0) -> verifies
    let valid = [0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xFA, 0x58, 0xC0, 0xC3];
    kproof_verify::verify(&valid, &c, &empty).expect("canonical L=0 vaddss must verify");

    // Non-canonical VEX.L=1 on `vaddss` (0xFE) and `vaddsd` (0xFF) -> MUST reject!
    for (label, bytes) in [
        ("vaddss VEX.L=1", &[0xC5u8, 0xF8, 0x57, 0xC0, 0xC5, 0xFE, 0x58, 0xC0, 0xC3][..]),
        ("vaddsd VEX.L=1", &[0xC5u8, 0xF8, 0x57, 0xC0, 0xC5, 0xFF, 0x58, 0xC0, 0xC3][..]),
        ("vmulss VEX.L=1", &[0xC5u8, 0xF8, 0x57, 0xC0, 0xC5, 0xFE, 0x59, 0xC0, 0xC3][..]),
    ] {
        let err = kproof_verify::verify(bytes, &c, &empty)
            .expect_err(&format!("T4: {label} MUST be rejected"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "T4 wrong diag for {label}");
    }
}

#[test]
fn t5_restricts_0x66_prefix_to_nop_and_16bit_stores_only() {
    let c = x86_contract(vec![]);
    let empty = ProofMap::default();

    // Allowed: 2-byte `66 90` NOP and 16-bit store `mov word ptr [rdi], ax` (`66 89 07`)
    kproof_verify::verify(&[0x66, 0x90, 0xC3], &c, &empty).expect("66 90 nop must verify");
    kproof_verify::verify(&[0x31, 0xC0, 0x66, 0x89, 0x07, 0xC3], &c, &empty)
        .expect("16-bit store 66 89 07 must verify");

    // Rejected: extraneous 0x66 on push/pop/bswap/8-bit store/prefetch
    for (label, bytes) in [
        ("66 48 53 (push rbx)", &[0x66u8, 0x48, 0x53, 0x48, 0x5B, 0xC3][..]),
        ("66 48 5B (pop rbx)", &[0x53u8, 0x66, 0x48, 0x5B, 0xC3][..]),
        ("66 48 0F C8 (bswap rax)", &[0x31u8, 0xC0, 0x66, 0x48, 0x0F, 0xC8, 0xC3][..]),
        ("66 88 07 (mov byte [rdi], al)", &[0x31u8, 0xC0, 0x66, 0x88, 0x07, 0xC3][..]),
        ("66 0F 18 07 (prefetcht0)", &[0x66u8, 0x0F, 0x18, 0x07, 0xC3][..]),
        ("66 48 90 (rex+66 nop)", &[0x66u8, 0x48, 0x90, 0xC3][..]),
    ] {
        let err = kproof_verify::verify(bytes, &c, &empty)
            .expect_err(&format!("T5: {label} MUST be rejected"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "T5 wrong diag for {label}");
    }
}

#[test]
fn t8a_rejects_non_canonical_vzeroupper_encoding() {
    let c = x86_contract(vec![CpuFeature::Avx2]);
    let empty = ProofMap::default();

    // Canonical 3-byte `C5 F8 77` -> verifies
    kproof_verify::verify(&[0xC5, 0xF8, 0x77, 0xC3], &c, &empty)
        .expect("canonical C5 F8 77 vzeroupper must verify");

    // Non-canonical VEX3 `C4 E1 78 77` -> MUST reject
    let err = kproof_verify::verify(&[0xC4, 0xE1, 0x78, 0x77, 0xC3], &c, &empty)
        .expect_err("T8a: 4-byte VEX3 vzeroupper MUST be rejected");
    assert_eq!(err.code, DiagCode::ForbiddenInsn);
}

#[test]
fn t6_and_m1_fact_store_budget_and_verifier_work_cap_block_cpu_dos() {
    // 1. Unit check on FactStore: repeated bound updates & Temp atom flood stay strictly bounded.
    let t_fs = Instant::now();
    let mut fs = FactStore::default();
    for i in 0..600u32 {
        // Beyond MAX_FACT_ATOMS (512), Temp atoms must stay capped and never blow up CPU.
        fs.set_atom_bounds(SymAtom::Temp(i), 0, 100);
        if i > 0 {
            let _ = fs.add_le(SymAtom::Temp(i - 1), 1, SymAtom::Temp(i));
        }
    }
    let t6_limit_ms: u128 = if cfg!(debug_assertions) { 1_500 } else { 200 };
    assert!(
        t_fs.elapsed().as_millis() < t6_limit_ms,
        "T6: FactStore 600-atom flood took too long: {:?} (limit {}ms)",
        t_fs.elapsed(),
        t6_limit_ms
    );
    assert!(
        fs.bounds_len() <= 512,
        "T6: FactStore bounds_len exceeded MAX_FACT_EDGES: {}",
        fs.bounds_len()
    );
    assert!(
        fs.closure_steps() <= 16_385,
        "T6: FactStore closure_steps exceeded MAX_TOTAL_CLOSURE_STEPS: {}",
        fs.closure_steps()
    );

    // 2. M1: Unreachable dead loop headers in ProofMap must be skipped in < 100ms
    //    (still pre-validated for malformed invariants, never explored via explore_from!).
    let mut c = x86_contract(vec![]);
    c.max_bytes = 65_536;
    // Build code: `ret` at 0x00, followed by unreachable `xor eax, eax; ret` gadgets
    let mut code = vec![0xC3u8]; // reachable: immediate ret
    let mut dead_invs = BTreeMap::new();
    for _ in 0..32 {
        let off = code.len();
        code.extend_from_slice(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret (dead!)
        let mut regs = BTreeMap::new();
        regs.insert(
            Gpr::Rdi,
            InvariantReg::PtrConst {
                region: "dst".into(),
                offset_bytes: 0,
            },
        );
        regs.insert(Gpr::Rsi, InvariantReg::EqParam { param: "n".into() });
        dead_invs.insert(
            off,
            LoopInvariant {
                regs,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![],
                variant: None,
            },
        );
    }
    let pm = ProofMap {
        loop_invariants: dead_invs,
        rodata_offset: None,
    };
    let t0 = Instant::now();
    kproof_verify::verify(&code, &c, &pm).expect("valid code with dead invariants verifies fast");
    let m1_limit_ms: u128 = if cfg!(debug_assertions) { 1_500 } else { 250 };
    assert!(
        t0.elapsed().as_millis() < m1_limit_ms,
        "M1: dead loop headers took too long: {:?} (limit {}ms)",
        t0.elapsed(),
        m1_limit_ms
    );

    // 3. M1: Large 64 KB straight-line / symbolic-branching stress program completes fast
    //    (either verifies cleanly OR fails fast with PathBudgetExceeded in < 1.5s, NEVER 40s!).
    let mut big_code = Vec::with_capacity(64_000);
    // Repeated `mov rax, rsi; cmp rax, rsi; je +0; add rax, 1` pattern exercising symbolic facts
    // across thousands of instructions up to ~60 KiB.
    big_code.extend_from_slice(&[0x48, 0x89, 0xF0]); // mov rax, rsi
    let unit: &[u8] = &[
        0x48, 0x8D, 0x48, 0x01, // lea rcx, [rax + 1]
        0x48, 0x8D, 0x51, 0x01, // lea rdx, [rcx + 1]
        0x48, 0x8D, 0x42, 0x01, // lea rax, [rdx + 1]
        0x48, 0x39, 0xF0,       // cmp rax, rsi
        0x72, 0x00,             // jb +0 (creates fact refinement at join!)
    ];
    while big_code.len() + unit.len() + 1 <= 60_000 {
        big_code.extend_from_slice(unit);
    }
    big_code.push(0xC3); // ret
    let t1 = Instant::now();
    let res = kproof_verify::verify(&big_code, &c, &ProofMap::default());
    let elapsed = t1.elapsed();
    assert!(
        elapsed.as_secs_f64() < 1.5,
        "M1: 60 KB symbolic-fact stress program took {:.2}s (must be < 1.5s!)",
        elapsed.as_secs_f64()
    );
    if let Err(diag) = res {
        assert_eq!(
            diag.code,
            DiagCode::PathBudgetExceeded,
            "unexpected error on 60 KB stress program: {diag:?}"
        );
    }
}

#[test]
fn phase0_claude_exact_m1_five_unreachable_headers_dos_rejected_fast() {
    // Reproduces Claude's exact M1 45-second DoS recipe:
    // Win64 contract with 2 64-bit scalars (rcx, rdx), 5 unreachable headers each jumping into
    // a shared body containing Phase A (cmp/ja/jb hub + inc r10; cmp rcx, r10; ja +1; ret),
    // Phase B (220-link chain mov r11d, edx; cmp r10, r11; jb +1; ret; mov r10, r11), and
    // Phase C (decreasing cmp r10, imm32; jb +1; ret chain).
    let contract = Contract {
        name: "claude_m1_exact".into(),
        abi: Abi::Win64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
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
        ],
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 65_536,
    };

    // Entry at 0x00: immediate `ret` so the 5 headers below are statically unreachable (just like M1!),
    // PLUS we also test a REACHABLE version where entry jumps directly into the shared body!
    let mut shared_body = Vec::new();
    // xor r10d, r10d (45 31 D2)
    shared_body.extend_from_slice(&[0x45, 0x31, 0xD2]);
    // Phase A: 300 blocks of `inc r10` (49 FF C2); `cmp rcx, r10` (4C 39 D1); `ja +1` (77 01); `ret` (C3)
    for _ in 0..300 {
        shared_body.extend_from_slice(&[0x49, 0xFF, 0xC2, 0x4C, 0x39, 0xD1, 0x77, 0x01, 0xC3]);
    }
    // Phase B: 220 links of `mov r11d, edx` (41 89 D3); `cmp r10, r11` (4D 39 DA); `jb +1` (72 01); `ret` (C3); `mov r10, r11` (4D 89 DA)
    for _ in 0..220 {
        shared_body.extend_from_slice(&[
            0x41, 0x89, 0xD3, 0x4D, 0x39, 0xDA, 0x72, 0x01, 0xC3, 0x4D, 0x89, 0xDA,
        ]);
    }
    // Phase C: 1000 blocks of `cmp r10, imm32` (49 81 FA imm32); `jb +1` (72 01); `ret` (C3)
    for k in (1u32..=1000).rev() {
        shared_body.extend_from_slice(&[0x49, 0x81, 0xFA]);
        shared_body.extend_from_slice(&k.to_le_bytes());
        shared_body.extend_from_slice(&[0x72, 0x01, 0xC3]);
    }
    shared_body.push(0xC3); // ret

    // Case 1: 5 unreachable headers jumping into `shared_body`
    let mut code_unreach = vec![0xC3u8]; // offset 0: ret
    let mut hdr_offs = Vec::new();
    let body_start = 1 + 5 * 5;
    for i in 0..5 {
        let off = code_unreach.len();
        hdr_offs.push(off);
        let rel = (body_start as i32) - ((off + 5) as i32);
        code_unreach.push(0xE9); // jmp rel32
        code_unreach.extend_from_slice(&rel.to_le_bytes());
        let _ = i;
    }
    assert_eq!(code_unreach.len(), body_start);
    code_unreach.extend_from_slice(&shared_body);

    let mut invs = BTreeMap::new();
    for off in hdr_offs {
        let mut regs = BTreeMap::new();
        regs.insert(Gpr::Rcx, InvariantReg::EqParam { param: "a".into() });
        regs.insert(Gpr::Rdx, InvariantReg::EqParam { param: "b".into() });
        invs.insert(
            off,
            LoopInvariant {
                regs,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![],
                variant: None,
            },
        );
    }
    let pm = ProofMap {
        loop_invariants: invs,
        rodata_offset: None,
    };
    let t0 = Instant::now();
    kproof_verify::verify(&code_unreach, &contract, &pm)
        .expect("unreachable M1 headers should verify fast without exploring dead bodies");
    let unreach_budget_ms = if cfg!(debug_assertions) { 1000 } else { 200 };
    assert!(
        t0.elapsed().as_millis() < unreach_budget_ms,
        "Claude M1 unreachable-header recipe took too long: {:?}",
        t0.elapsed()
    );

    // Case 2: REACHABLE version (entry executes `shared_body` directly) MUST also stay bounded!
    let t1 = Instant::now();
    let res_reach = kproof_verify::verify(&shared_body, &contract, &ProofMap::default());
    let reach_budget_ms = if cfg!(debug_assertions) { 2500 } else { 500 };
    assert!(
        t1.elapsed().as_millis() < reach_budget_ms,
        "Claude M1 reachable recipe took too long: {:?}",
        t1.elapsed()
    );
    if let Err(diag) = res_reach {
        assert_eq!(diag.code, DiagCode::PathBudgetExceeded);
    }
}

#[test]
fn phase0_dead_unemitted_vhaddps_rejected_and_nested_loop_reset_blocked() {
    let c = x86_contract(vec![CpuFeature::Avx2]);
    let empty = ProofMap::default();

    // Dead unemitted `vhaddps xmm0, xmm0, xmm0` (C5 FB 7C C0) pruned in Phase 0 -> ForbiddenInsn!
    let vhadd = [0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xFB, 0x7C, 0xC0, 0xC3];
    let err = kproof_verify::verify(&vhadd, &c, &empty)
        .expect_err("pruned dead mnemonic vhaddps must be rejected");
    assert_eq!(err.code, DiagCode::ForbiddenInsn);

    // Nested loop termination soundness: outer loop h_out (r8 decreasing) enters inner loop h_in
    // which RESETS r8 = 5 before jumping back to h_out via h_in -> MUST fail VariantNotDecreasing!
    // 0x00: mov r8d, 5               (41 B8 05 00 00 00) [6B]
    // 0x06 (h_out): test r8, r8      (4D 85 C0)          [3B]
    // 0x09: je done (+15 -> 0x1A)    (74 0F)             [2B]
    // 0x0B: mov r8d, 5               (41 B8 05 00 00 00) [6B]  <-- resets outer counter!
    // 0x11 (h_in): dec r8            (49 FF C8)          [3B]
    // 0x14: jz h_out (-16 -> 0x06)   (74 F0)             [2B]
    // 0x16: jmp h_out (-18 -> 0x06)  (EB EE)             [2B]
    // 0x18: ret                      (C3)                [1B]
    let nested_reset: &[u8] = &[
        0x41, 0xB8, 0x05, 0x00, 0x00, 0x00, // 0x00: mov r8d, 5
        0x4D, 0x85, 0xC0,                   // 0x06 (h_out): test r8, r8
        0x74, 0x0D,                         // 0x09: je 0x18
        0x41, 0xB8, 0x05, 0x00, 0x00, 0x00, // 0x0B: mov r8d, 5 (ILLEGAL RESET!)
        0x49, 0xFF, 0xC8,                   // 0x11 (h_in): dec r8
        0x74, 0xF0,                         // 0x14: je 0x06
        0xEB, 0xEE,                         // 0x16: jmp 0x06
        0xC3,                               // 0x18: ret
    ];
    let mut regs_out = BTreeMap::new();
    regs_out.insert(
        Gpr::R8,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: 5,
            mod_align: 1,
        },
    );
    let mut regs_in = BTreeMap::new();
    regs_in.insert(
        Gpr::R8,
        InvariantReg::Scalar {
            min_u64: 1,
            max_u64: 5,
            mod_align: 1,
        },
    );
    let mut linvs = BTreeMap::new();
    linvs.insert(
        0x06usize,
        LoopInvariant {
            regs: regs_out,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: Some(kproof_spec::LoopVariant::RegDecreasing { reg: Gpr::R8 }),
        },
    );
    linvs.insert(
        0x11usize,
        LoopInvariant {
            regs: regs_in,
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: None,
        },
    );
    let pm_nest = ProofMap {
        loop_invariants: linvs,
        rodata_offset: None,
    };
    let err_nest = kproof_verify::verify(nested_reset, &c, &pm_nest)
        .expect_err("infinite nested loop resetting outer variant MUST fail closed!");
    assert_eq!(err_nest.code, DiagCode::VariantNotDecreasing);
}
