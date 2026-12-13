//! External TCB integration tests exercising defensive rejection paths in `kproof-verify`
//! (`domain.rs`, `check.rs`, `lib.rs`) without modifying a single byte of the locked TCB.

use kproof_spec::{
    Abi, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode, FpPolicy, Gpr, ParamDecl,
    ParamKind, ProofMap, RegionDecl, RegionPerm, ReturnDecl,
};
use kproof_verify::decode::{MemAddr, MemSize};
use kproof_verify::domain::AbstractState;
use kproof_verify::{disassemble, verify};

fn ctx_contract() -> Contract {
    Contract {
        name: "ctx_edge".into(),
        abi: Abi::SysV64,
        required_features: vec![CpuFeature::Avx2, CpuFeature::Avx512F],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct {
                fields: vec![
                    CtxField {
                        name: "p".into(),
                        offset: 0,
                        kind: CtxFieldKind::Ptr { region: "r".into() },
                    },
                    CtxField {
                        name: "n".into(),
                        offset: 8,
                        kind: CtxFieldKind::Scalar64 {
                            min_u64: 0,
                            max_u64: 1024,
                        },
                    },
                    CtxField {
                        name: "alpha".into(),
                        offset: 16,
                        kind: CtxFieldKind::F32,
                    },
                ],
            },
        }],
        regions: vec![RegionDecl {
            id: "r".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 64,
        }],
        returns: ReturnDecl::Void,
        max_bytes: 1024,
    }
}

#[test]
fn tcb_domain_defensive_rejection_branches_and_disassemble() {
    let c = ctx_contract();
    c.validate().expect("ctx_contract must be valid");
    let st = AbstractState::from_contract(&c);

    // 1. Reading uninitialized opmask k1..k7 or out-of-range k8 must fail closed with UninitVecRead
    for k in [1u8, 7, 8] {
        let err = st
            .require_mask(k, 0, "vmovups zmm0{k1}, zmm1")
            .expect_err("uninit mask must fail");
        assert_eq!(err.code, DiagCode::UninitVecRead);
    }

    // 2. ContextStruct field loads reject negative disp, indexed addressing, unknown offset, and wrong widths
    let bad_neg = MemAddr {
        base: Gpr::Rdi,
        index: None,
        disp: -8,
    };
    assert_eq!(
        st.load_ctx_field(0, bad_neg, MemSize::U64, false, &c, 0, "mov rax, [rdi - 8]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    let bad_idx = MemAddr {
        base: Gpr::Rdi,
        index: Some((Gpr::Rsi, 1)),
        disp: 0,
    };
    assert_eq!(
        st.load_ctx_field(0, bad_idx, MemSize::U64, false, &c, 0, "mov rax, [rdi + rsi]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    let bad_off = MemAddr {
        base: Gpr::Rdi,
        index: None,
        disp: 24,
    };
    assert_eq!(
        st.load_ctx_field(0, bad_off, MemSize::U64, false, &c, 0, "mov rax, [rdi + 24]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    // Ptr field loaded with 32-bit width or as vector must fail
    let ptr_addr = MemAddr {
        base: Gpr::Rdi,
        index: None,
        disp: 0,
    };
    assert_eq!(
        st.load_ctx_field(0, ptr_addr, MemSize::U32, false, &c, 0, "mov eax, [rdi]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );
    assert_eq!(
        st.load_ctx_field(0, ptr_addr, MemSize::U64, true, &c, 0, "vmovss xmm0, [rdi]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    // Scalar64 field loaded with 32-bit width must fail
    let len_addr = MemAddr {
        base: Gpr::Rdi,
        index: None,
        disp: 8,
    };
    assert_eq!(
        st.load_ctx_field(0, len_addr, MemSize::U32, false, &c, 0, "mov eax, [rdi + 8]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    // F32 field loaded with non-32-bit width must fail (32-bit raw bit-pattern GPR load is allowed and returns 0..=u32::MAX)
    let f32_addr = MemAddr {
        base: Gpr::Rdi,
        index: None,
        disp: 16,
    };
    assert_eq!(
        st.load_ctx_field(0, f32_addr, MemSize::U64, false, &c, 0, "mov rax, [rdi + 16]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );
    assert_eq!(
        st.load_ctx_field(0, f32_addr, MemSize::U8, false, &c, 0, "movzx eax, byte ptr [rdi + 16]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );
    assert!(st
        .load_ctx_field(0, f32_addr, MemSize::U32, false, &c, 0, "mov eax, [rdi + 16]")
        .is_ok());
    assert_eq!(
        st.load_ctx_field(0, f32_addr, MemSize::U64, true, &c, 0, "vmovsd xmm0, [rdi + 16]")
            .unwrap_err()
            .code,
        DiagCode::InvalidContextField
    );

    // Valid ContextStruct loads succeed
    assert!(st
        .load_ctx_field(0, ptr_addr, MemSize::U64, false, &c, 0, "mov rax, [rdi]")
        .is_ok());
    assert!(st
        .load_ctx_field(0, len_addr, MemSize::U64, false, &c, 0, "mov rax, [rdi + 8]")
        .is_ok());
    assert!(st
        .load_ctx_field(0, f32_addr, MemSize::U32, true, &c, 0, "vmovss xmm0, [rdi + 16]")
        .is_ok());

    // 3. Disassemble helper round-trips simple `ret` (0xC3) and `verify` accepts trivial void kernel
    let dis = disassemble(&[0xC3]);
    assert_eq!(dis.len(), 1);
    assert_eq!(dis[0].0, 0);
    assert!(dis[0].1.contains("ret"));

    let cert = verify(&[0xC3], &c, &ProofMap::default()).expect("ret-only void kernel verifies");
    assert_eq!(cert.code_bytes, 1);
}

#[test]
fn tcb_domain_factstore_align_mult_w32_and_v014_tracking() {
    use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};
    use kproof_verify::domain::{AbsVal, FactStore, SymAtom};

    let encode = |insns: &[Instruction]| -> Vec<u8> {
        let mut enc = Encoder::new(64);
        let mut ip = 0u64;
        for ins in insns {
            ip += enc.encode(ins, ip).unwrap() as u64;
        }
        enc.take_buffer()
    };

    // 1. FactStore transitive closure, positive-weight cycle rollback, cap resilience, and i64::MAX overflow safety.
    let mut fs = FactStore::default();
    let a = SymAtom::LoopVar(0);
    let b = SymAtom::LoopVar(1);
    let c_atom = SymAtom::Param(0);
    assert!(fs.add_le(a, 1, b)); // a + 1 <= b (i.e. a < b)
    assert!(fs.add_le(b, 4, c_atom)); // b + 4 <= n
    assert_eq!(fs.proven_offset(a, c_atom), Some(5), "a + 5 <= n by closure");
    assert!(fs.proves_expr_le(a, 0, 5, c_atom, 0));
    assert!(!fs.proves_expr_le(a, 0, 6, c_atom, 0));
    // Positive-weight cycle (n + 1 <= a when a + 5 <= n -> 6 <= 0) must return false and roll back transactionally!
    assert!(!fs.add_le(c_atom, 1, a));
    assert_eq!(fs.proven_offset(a, c_atom), Some(5));
    // Zero-weight cycle (a <= b <= a) is consistent!
    let mut fs_eq = FactStore::default();
    assert!(fs_eq.add_le(a, 0, b));
    assert!(fs_eq.add_le(b, 0, a));
    // i64::MAX offset near overflow must never wrap!
    let mut fs_ovf = FactStore::default();
    assert!(fs_ovf.add_le(a, i64::MAX, b));
    assert!(fs_ovf.add_le(b, 1, c_atom));
    assert!(fs_ovf.proven_offset(a, c_atom).is_none());
    // Hard cap on 512 Temp atoms must stay bounded and never panic.
    let mut fs_cap = FactStore::default();
    for i in 0..600u32 {
        assert!(fs_cap.set_atom_bounds(SymAtom::Temp(i), 0, 100));
    }

    // 2. W32 scalar ops prove result upper bound <= u32::MAX (0xffff_ffff).
    let w32_c = Contract {
        name: "w32_bounds".into(),
        abi: Abi::SysV64,
        required_features: vec![CpuFeature::Popcnt, CpuFeature::Bmi1, CpuFeature::Lzcnt],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "x".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX },
            },
            ParamDecl {
                name: "y".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX },
            },
        ],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 512,
    };
    let w32_seqs: &[&[Instruction]] = &[
        &[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with2(Code::Add_rm32_r32, Register::EAX, Register::ESI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::Popcnt_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::Tzcnt_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::Lzcnt_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::VEX_Blsr_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with(Code::Retnq),
        ],
        &[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, Register::EDI).unwrap(),
            Instruction::with1(Code::Bswap_r32, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ],
    ];
    for seq in w32_seqs {
        let code = encode(seq);
        let (_cert, ret_states) =
            kproof_verify::verify_and_inspect(&code, &w32_c, &ProofMap::default())
                .expect("W32 sequence must verify");
        assert!(!ret_states.is_empty());
        for st in &ret_states {
            match st.get(Gpr::Rax) {
                AbsVal::Scalar(s) => {
                    let t = st.tightened_scalar(*s);
                    assert!(
                        t.max <= u32::MAX as u64,
                        "W32 op must prove RAX <= u32::MAX, got {:?}",
                        t
                    );
                }
                other => panic!("expected Scalar return, got {other:?}"),
            }
        }
    }

    // 3. align_mult proof: aligned 64B pointer + (idx << 6) proves vmovntps alignment,
    //    whereas unaligned (idx << 2) is rejected with AlignmentNotProven!
    let nt_c = Contract {
        name: "align_mult_probe".into(),
        abi: Abi::SysV64,
        required_features: vec![CpuFeature::Avx512F],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl { name: "out".into(), kind: ParamKind::Ptr { region: "out".into() } },
            ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 128, max_u64: 1024 } },
            ParamDecl { name: "k".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1 } },
        ],
        regions: vec![RegionDecl {
            id: "out".into(),
            perm: RegionPerm::ReadWrite,
            elem_size: 1,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 64,
        }],
        returns: ReturnDecl::Void,
        max_bytes: 256,
    };
    // Good: rdx = k (0..=1); shl rdx, 6 (0 or 64, mod 64 == 0); vmovntps [rdi + rdx], zmm0; sfence; vzeroupper; ret
    let nt_good = encode(&[
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with2(Code::Shl_rm64_imm8, Register::RDX, 6u32).unwrap(),
        Instruction::with2(
            Code::EVEX_Vmovntps_m512_zmm,
            MemoryOperand::with_base_index_scale_displ_size(Register::RDI, Register::RDX, 1, 0, 0),
            Register::ZMM0,
        ).unwrap(),
        Instruction::with(Code::Sfence),
        Instruction::with(Code::VEX_Vzeroupper),
        Instruction::with(Code::Retnq),
    ]);
    verify(&nt_good, &nt_c, &ProofMap::default()).expect("64B-aligned shl-6 vmovntps must verify");

    // Bad: shl rdx, 2 (0 or 4, NOT multiple of 64!) -> AlignmentNotProven
    let nt_bad = encode(&[
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with2(Code::Shl_rm64_imm8, Register::RDX, 2u32).unwrap(),
        Instruction::with2(
            Code::EVEX_Vmovntps_m512_zmm,
            MemoryOperand::with_base_index_scale_displ_size(Register::RDI, Register::RDX, 1, 0, 0),
            Register::ZMM0,
        ).unwrap(),
        Instruction::with(Code::Sfence),
        Instruction::with(Code::VEX_Vzeroupper),
        Instruction::with(Code::Retnq),
    ]);
    assert_eq!(
        verify(&nt_bad, &nt_c, &ProofMap::default()).unwrap_err().code,
        DiagCode::AlignmentNotProven
    );

    // 4. Locked v0.13.0 TCB tracking probe (for v0.14.0 backlog):
    //    Multi-ContextStruct contract with 6*128 = 768 fields must never panic or OOM on FactStore cap.
    let mut multi_params = Vec::new();
    for p_idx in 0..6 {
        let mut flds = Vec::new();
        for f_idx in 0..128 {
            flds.push(CtxField {
                name: format!("p{p_idx}_f{f_idx}"),
                offset: (f_idx as u64) * 8,
                kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 10 },
            });
        }
        multi_params.push(ParamDecl {
            name: format!("ctx{p_idx}"),
            kind: ParamKind::ContextStruct { fields: flds },
        });
    }
    let multi_c = Contract {
        name: "multi_ctx_v014_track".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: multi_params,
        regions: vec![],
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    let _ = verify(&[0xC3], &multi_c, &ProofMap::default());
}
