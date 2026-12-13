#![forbid(unsafe_code)]

use kproof_encode::{encode_kasm, KasmBlock, KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
use kproof_spec::{
    Abi, CandidateArtifact, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode, Diagnostic,
    FpPolicy, Gpr, InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, ProofMap,
    RegionDecl, RegionPerm, ReturnDecl, SymFact,
};
use kproof_store::VerifiedStore;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct NegativeCaseResult {
    pub name: String,
    pub expected_code: DiagCode,
    pub actual_code: Option<DiagCode>,
    pub passed: bool,
    pub diagnostic: Option<Diagnostic>,
}

fn empty_contract(name: &str, abi: Abi) -> Contract {
    Contract {
        name: name.into(),
        abi,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 256,
    }
}

fn sum_u32_contract(abi: Abi, max_len: u64, features: Vec<CpuFeature>) -> Contract {
    Contract {
        name: "sum_u32_neg".into(),
        abi,
        required_features: features,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "ptr".into(),
                kind: ParamKind::Ptr {
                    region: "r0".into(),
                },
            },
            ParamDecl {
                name: "len".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 0,
                    max_u64: max_len,
                },
            },
        ],
        regions: vec![RegionDecl {
            id: "r0".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec![],
            align_bytes: 1,
        }],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    }
}

fn valid_sum_u32_module(abi: Abi) -> KasmModule {
    let ptr_reg = abi.arg_regs()[0];
    let len_reg = abi.arg_regs()[1];
    let idx_reg = Gpr::R8;
    let tmp_reg = Gpr::R9;

    let mut inv_regs = BTreeMap::new();
    inv_regs.insert(
        Gpr::Rax,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );
    inv_regs.insert(
        ptr_reg,
        InvariantReg::PtrConst {
            region: "r0".into(),
            offset_bytes: 0,
        },
    );
    inv_regs.insert(
        len_reg,
        InvariantReg::EqParam {
            param: "len".into(),
        },
    );
    inv_regs.insert(
        idx_reg,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );

    KasmModule {
        contract: sum_u32_contract(abi, 1 << 30, vec![]),
        blocks: vec![
            KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::XorZero { reg: idx_reg },
                ],
            },
            KasmBlock {
                label: "loop_hdr".into(),
                invariant: Some(LoopInvariant {
                    regs: inv_regs,
                    vec_regs: vec![],
                    mask_regs: vec![],
                    saved_stack: vec![],
                    saved_xmm: vec![],
                    facts: vec![SymFact::RegLeParam {
                        reg: idx_reg,
                        param: "len".into(),
                    }],
                    variant: Some(LoopVariant::ParamMinusReg {
                        param: "len".into(),
                        reg: idx_reg,
                    }),
                }),
                insns: vec![
                    KasmInsn::Cmp64 {
                        lhs: idx_reg,
                        rhs: len_reg,
                    },
                    KasmInsn::Jcc {
                        cond: KasmCond::Ae,
                        target: "done".into(),
                    },
                    KasmInsn::LoadU32 {
                        dst: tmp_reg,
                        mem: KasmMem {
                            base: ptr_reg,
                            index: Some((idx_reg, 4)),
                            disp: 0,
                        },
                    },
                    KasmInsn::Add64 {
                        dst: Gpr::Rax,
                        src: tmp_reg,
                    },
                    KasmInsn::AddImm64 {
                        dst: idx_reg,
                        imm: 1,
                    },
                    KasmInsn::Jmp {
                        target: "loop_hdr".into(),
                    },
                ],
            },
            KasmBlock {
                label: "done".into(),
                invariant: None,
                insns: vec![KasmInsn::Ret],
            },
        ],
    }
}

fn ctx_contract(abi: Abi) -> Contract {
    Contract {
        name: "ctx_neg".into(),
        abi,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct {
                fields: vec![
                    CtxField {
                        offset: 0,
                        name: "data_ptr".into(),
                        kind: CtxFieldKind::Ptr {
                            region: "r0".into(),
                        },
                    },
                    CtxField {
                        offset: 8,
                        name: "len".into(),
                        kind: CtxFieldKind::Scalar64 {
                            min_u64: 0,
                            max_u64: 1 << 28,
                        },
                    },
                ],
            },
        }],
        regions: vec![RegionDecl {
            id: "r0".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec![],
            align_bytes: 1,
        }],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 512,
    }
}

fn check_case(name: &str, expected: DiagCode, res: Result<(), Diagnostic>) -> NegativeCaseResult {
    match res {
        Ok(()) => NegativeCaseResult {
            name: name.into(),
            expected_code: expected,
            actual_code: None,
            passed: false,
            diagnostic: None,
        },
        Err(diag) => {
            let passed = diag.code == expected;
            NegativeCaseResult {
                name: name.into(),
                expected_code: expected,
                actual_code: Some(diag.code),
                passed,
                diagnostic: Some(diag),
            }
        }
    }
}

fn verify_kasm_err(m: &KasmModule) -> Result<(), Diagnostic> {
    let (bytes, proof) = encode_kasm(m).expect("negative test KASM must encode");
    kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ())
}

/// Run all 26 deliberately malformed / adversarial binaries against `kproof-verify` and `kproof-store`.
pub fn run_negative_suite() -> Vec<NegativeCaseResult> {
    let abi = Abi::host();
    let ptr_reg = abi.arg_regs()[0];
    let len_reg = abi.arg_regs()[1];
    let mut results = Vec::new();

    // 1. OOB read by +1 element (`ja` instead of `jae`)
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[1].insns[1] = KasmInsn::Jcc {
            cond: KasmCond::A,
            target: "done".into(),
        };
        results.push(check_case(
            "01_oob_read_off_by_one",
            DiagCode::OutOfBoundsAccess,
            verify_kasm_err(&m),
        ));
    }

    // 2. OOB read via unguarded +4 displacement
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[1].insns[2] = KasmInsn::LoadU32 {
            dst: Gpr::R9,
            mem: KasmMem {
                base: ptr_reg,
                index: Some((Gpr::R8, 4)),
                disp: 4,
            },
        };
        results.push(check_case(
            "02_oob_read_extra_disp",
            DiagCode::OutOfBoundsAccess,
            verify_kasm_err(&m),
        ));
    }

    // 3. Write to ReadOnly region
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[1].insns[2] = KasmInsn::StoreU32 {
            mem: KasmMem {
                base: ptr_reg,
                index: Some((Gpr::R8, 4)),
                disp: 0,
            },
            src: Gpr::Rax,
        };
        results.push(check_case(
            "03_write_to_readonly_region",
            DiagCode::WriteToReadOnly,
            verify_kasm_err(&m),
        ));
    }

    // 4. Dereferencing scalar as pointer base
    {
        let m = KasmModule {
            contract: sum_u32_contract(abi, 1 << 30, vec![]),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::LoadU64 {
                        dst: Gpr::Rax,
                        mem: KasmMem {
                            base: len_reg,
                            index: None,
                            disp: 0,
                        },
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "04_deref_scalar_as_pointer",
            DiagCode::InvalidPointerBase,
            verify_kasm_err(&m),
        ));
    }

    // 5. Dynamic unchecked pointer addition
    {
        let m = KasmModule {
            contract: sum_u32_contract(abi, 1 << 30, vec![]),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Add64 {
                        dst: ptr_reg,
                        src: len_reg,
                    },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "05_dynamic_pointer_add",
            DiagCode::PointerArithmeticInvalid,
            verify_kasm_err(&m),
        ));
    }

    // 6. Uninitialized volatile register read
    {
        let m = KasmModule {
            contract: empty_contract("uninit_read", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Mov64 {
                        dst: Gpr::Rax,
                        src: Gpr::R10,
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "06_uninit_reg_read",
            DiagCode::UninitRegRead,
            verify_kasm_err(&m),
        ));
    }

    // 7. Clobbering callee-saved GPR (`rbx`)
    {
        let m = KasmModule {
            contract: empty_contract("clobber_rbx", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::MovImm32 {
                        dst: Gpr::Rbx,
                        imm: 7,
                    },
                    KasmInsn::Mov64 {
                        dst: Gpr::Rax,
                        src: Gpr::Rbx,
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "07_callee_saved_clobber",
            DiagCode::CalleeSavedClobber,
            verify_kasm_err(&m),
        ));
    }

    // 8. Unbalanced prologue push without matching pop before `ret`
    {
        let bytes = [0x53u8, 0x31, 0xc0, 0xc3]; // push rbx; xor eax, eax; ret
        results.push(check_case(
            "08_stack_unbalanced_push",
            DiagCode::UnbalancedStack,
            kproof_verify::verify(&bytes, &empty_contract("unbalanced_push", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 9. Stack mutation via `sub rsp, 8`
    {
        let bytes = [0x48u8, 0x83, 0xec, 0x08, 0x31, 0xc0, 0xc3];
        results.push(check_case(
            "09_stack_mutation_sub_rsp",
            DiagCode::StackMutationForbidden,
            kproof_verify::verify(&bytes, &empty_contract("sub_rsp", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 10. Forbidden instruction: `syscall`
    {
        let bytes = [0x0fu8, 0x05, 0xc3];
        results.push(check_case(
            "10_forbidden_insn_syscall",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &empty_contract("syscall", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 11. Forbidden trapping instruction: `div rcx`
    {
        let mut contract = empty_contract("div_trap", abi);
        contract.params.push(ParamDecl {
            name: "x".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: u64::MAX,
            },
        });
        let bytes = [0x48u8, 0xf7, 0xf1, 0xc3];
        results.push(check_case(
            "11_forbidden_insn_div",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &contract, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 12. Mid-instruction jump CFI gadget
    {
        let bytes = [0xebu8, 0x01, 0xb8, 0xc3, 0x00, 0x00, 0x00, 0xc3];
        results.push(check_case(
            "12_mid_insn_jump_cfi",
            DiagCode::MidInsnJump,
            kproof_verify::verify(&bytes, &empty_contract("mid_jmp", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 13. Missing `ret` terminator
    {
        let bytes = [0x31u8, 0xc0];
        results.push(check_case(
            "13_missing_terminator",
            DiagCode::MissingTerminator,
            kproof_verify::verify(&bytes, &empty_contract("no_ret", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 14. Missing LoopInvariant in ProofMap
    {
        let m = valid_sum_u32_module(abi);
        let (bytes, _proof) = encode_kasm(&m).expect("encodes");
        results.push(check_case(
            "14_missing_loop_invariant",
            DiagCode::MissingLoopInvariant,
            kproof_verify::verify(&bytes, &m.contract, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 15. Unsound loop invariant at entry
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[0].insns[1] = KasmInsn::MovImm32 {
            dst: Gpr::R8,
            imm: 1,
        };
        results.push(check_case(
            "15_unsound_invariant_at_entry",
            DiagCode::InvariantEntryNotSatisfied,
            verify_kasm_err(&m),
        ));
    }

    // 16. Infinite loop (variant not decreasing)
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[1].insns[4] = KasmInsn::Nop;
        results.push(check_case(
            "16_infinite_loop_variant_fail",
            DiagCode::VariantNotDecreasing,
            verify_kasm_err(&m),
        ));
    }

    // 17. Index-scaling overflow contract
    {
        let mut m = valid_sum_u32_module(abi);
        m.contract = sum_u32_contract(abi, u64::MAX, vec![]);
        results.push(check_case(
            "17_index_scaling_overflow_contract",
            DiagCode::IndexScalingOverflow,
            verify_kasm_err(&m),
        ));
    }

    // 18. Single-byte cache tamper on disk
    {
        let res = (|| -> Result<(), Diagnostic> {
            let m = valid_sum_u32_module(abi);
            let (bytes, proof) = encode_kasm(&m).expect("encodes");
            let uniq = format!(
                "kproof_neg_cache_test_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            );
            let tmp_dir = std::env::temp_dir().join(uniq);
            let _ = std::fs::remove_dir_all(&tmp_dir);
            let store = VerifiedStore::open(&tmp_dir)?;
            let outcome = store.verify_or_load(&bytes, &m.contract, &proof)?;
            let entry_path = store.entry_path(&outcome.certificate.cache_key);
            let mut raw = std::fs::read_to_string(&entry_path).expect("read cache");
            let needle = format!("\"code_hex\": \"{}\"", hex::encode(&bytes));
            let mut bad_bytes = bytes.clone();
            bad_bytes[0] ^= 0x01;
            let tampered = format!("\"code_hex\": \"{}\"", hex::encode(&bad_bytes));
            raw = raw.replacen(&needle, &tampered, 1);
            std::fs::write(&entry_path, raw).expect("write tampered cache");
            let check = store.get_checked(&bytes, &m.contract, &proof);
            let _ = std::fs::remove_dir_all(&tmp_dir);
            check.map(|_| ())
        })();
        results.push(check_case(
            "18_cache_tamper_single_byte_flip",
            DiagCode::CacheIntegrityError,
            res,
        ));
    }

    // 19. Returning uninitialized `rax`
    {
        let m = KasmModule {
            contract: empty_contract("uninit_ret", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![KasmInsn::Ret],
            }],
        };
        results.push(check_case(
            "19_uninitialized_return_reg",
            DiagCode::InvalidReturnValue,
            verify_kasm_err(&m),
        ));
    }

    // 20. `cmp; mov; jcc` flag-aliasing trap
    {
        let mut m = valid_sum_u32_module(abi);
        m.blocks[1].insns.insert(
            1,
            KasmInsn::Mov64 {
                dst: Gpr::R8,
                src: len_reg,
            },
        );
        results.push(check_case(
            "20_cmp_mov_jcc_flag_aliasing_trap",
            DiagCode::OutOfBoundsAccess,
            verify_kasm_err(&m),
        ));
    }

    // --- Phase 2 Negative Cases (SIMD, CpuFeature, Win64 XMM6-15, ContextStruct) ---

    // 21. Sneaking an AVX2 instruction without declaring `CpuFeature::Avx2`
    {
        let m = KasmModule {
            contract: empty_contract("missing_avx2_feat", abi), // required_features = []
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::VecZero {
                        width: KasmVecWidth::W256,
                        dst: 0,
                    },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "21_missing_cpu_feature_avx2",
            DiagCode::MissingCpuFeature,
            verify_kasm_err(&m),
        ));
    }

    // 22. Clobbering Win64 callee-saved vector register `ymm6`
    {
        let mut c = empty_contract("win64_clobber_xmm6", Abi::Win64);
        c.required_features = vec![CpuFeature::Avx2];
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::VecZero {
                        width: KasmVecWidth::W256,
                        dst: 6, // Win64 callee-saved!
                    },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Vzeroupper,
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "22_win64_callee_saved_xmm6_clobber",
            DiagCode::CalleeSavedClobber,
            verify_kasm_err(&m),
        ));
    }

    // 23. SIMD 32-byte OOB vector load (loop guard only proves 4 bytes `idx < len`, NOT 32 bytes!)
    {
        let mut m = valid_sum_u32_module(abi);
        m.contract.required_features = vec![CpuFeature::Avx2];
        m.blocks[1].insns[2] = KasmInsn::VmovupsLoad {
            width: KasmVecWidth::W256,
            dst: 2,
            mem: KasmMem {
                base: ptr_reg,
                index: Some((Gpr::R8, 4)),
                disp: 0,
            },
        };
        results.push(check_case(
            "23_simd_32byte_oob_load",
            DiagCode::OutOfBoundsAccess,
            verify_kasm_err(&m),
        ));
    }

    // 24. Attempt to write into a read-only `ContextStruct`
    {
        let m = KasmModule {
            contract: ctx_contract(abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::StoreU64 {
                        mem: KasmMem {
                            base: ptr_reg, // CtxPtr
                            index: None,
                            disp: 8,
                        },
                        src: Gpr::Rax,
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "24_write_to_readonly_context_struct",
            DiagCode::WriteToReadOnly,
            verify_kasm_err(&m),
        ));
    }

    // 25. Reading an undeclared byte offset (+24) from a `ContextStruct`
    {
        let m = KasmModule {
            contract: ctx_contract(abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::LoadU64 {
                        dst: Gpr::Rax,
                        mem: KasmMem {
                            base: ptr_reg,
                            index: None,
                            disp: 24, // undeclared offset!
                        },
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "25_invalid_context_struct_offset",
            DiagCode::InvalidContextField,
            verify_kasm_err(&m),
        ));
    }

    // 26. Reading an uninitialized vector register (`ymm1` never zeroed/loaded)
    {
        let mut c = empty_contract("uninit_vec_read", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::VecZero {
                        width: KasmVecWidth::W256,
                        dst: 0,
                    },
                    KasmInsn::Vpaddq {
                        width: KasmVecWidth::W256,
                        dst: 0,
                        src1: 0,
                        src2: 1, // Uninit!
                    },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Vzeroupper,
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "26_uninitialized_vector_read",
            DiagCode::UninitVecRead,
            verify_kasm_err(&m),
        ));
    }

    // --- Phase 3 Negative Cases (Bounded Prologue/Epilogue Stack Discipline) ---

    // 27. Stack underflow: `pop rbx` on empty saved_stack
    {
        let m = KasmModule {
            contract: empty_contract("pop_underflow", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Pop64 { reg: Gpr::Rbx },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "27_stack_underflow_pop",
            DiagCode::StackUnderflow,
            verify_kasm_err(&m),
        ));
    }

    // 28. Wrong-order pop swaps two callee-saved registers (`push rbx; push rbp; pop rbx; pop rbp`)
    {
        let m = KasmModule {
            contract: empty_contract("wrong_order_pop", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Push64 { reg: Gpr::Rbx },
                    KasmInsn::Push64 { reg: Gpr::Rbp },
                    KasmInsn::Pop64 { reg: Gpr::Rbx },
                    KasmInsn::Pop64 { reg: Gpr::Rbp },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "28_stack_wrong_order_pop_clobber",
            DiagCode::CalleeSavedClobber,
            verify_kasm_err(&m),
        ));
    }

    // 29. Stack depth exceeded (> 8 prologue pushes using all 8 distinct Win64 callee-saved GPRs + 9th push)
    {
        let m = KasmModule {
            contract: empty_contract("stack_depth_exceeded", Abi::Win64),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Push64 { reg: Gpr::Rbx },
                    KasmInsn::Push64 { reg: Gpr::Rbp },
                    KasmInsn::Push64 { reg: Gpr::Rdi },
                    KasmInsn::Push64 { reg: Gpr::Rsi },
                    KasmInsn::Push64 { reg: Gpr::R12 },
                    KasmInsn::Push64 { reg: Gpr::R13 },
                    KasmInsn::Push64 { reg: Gpr::R14 },
                    KasmInsn::Push64 { reg: Gpr::R15 },
                    KasmInsn::Push64 { reg: Gpr::Rbx }, // 9th push exceeds MAX_PROLOGUE_SAVES (8)!
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "29_stack_depth_exceeded",
            DiagCode::StackDepthExceeded,
            verify_kasm_err(&m),
        ));
    }

    // 30. Pushing a volatile / non-callee-saved register (`push r10`) is forbidden
    {
        let m = KasmModule {
            contract: empty_contract("push_volatile", abi),
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::XorZero { reg: Gpr::R10 },
                    KasmInsn::Push64 { reg: Gpr::R10 },
                    KasmInsn::Pop64 { reg: Gpr::R10 },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        results.push(check_case(
            "30_push_volatile_reg_forbidden",
            DiagCode::StackMutationForbidden,
            verify_kasm_err(&m),
        ));
    }

    // --- Phase 4 Negative Cases (Alignment-Proven vmovnt*, vpcompressd Monotonicity, Dynamic Bounds, Prefetch) ---
    let verify_text_err = |src: &str| -> Result<(), Diagnostic> {
        let (module, bytes, proof) = kproof_encode::encode_kasm_text(src, abi)
            .expect("Phase 4 negative .kasm test must parse and encode");
        kproof_verify::verify(&bytes, &module.contract, &proof).map(|_| ())
    };

    // 31. vmovntdq on region with default align=1 -> AlignmentNotProven
    results.push(check_case(
        "31_vmovntdq_unaligned_region",
        DiagCode::AlignmentNotProven,
        verify_text_err(
            "kernel nt_bad_region\nabi portable\nfeatures avx512f\nreturns u64\n\
             region dst rw elem=1 len=len align=1\n\
             param dst ptr(dst)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 ret0\n  cmp arg1, 64\n  jb done\n  vzero zmm0\n  vmovntdq [arg0], zmm0\ndone:\n  vzeroupper\n  ret\n",
        ),
    ));

    // 32. vmovntdq with unaligned constant displacement (+4) on align=64 region -> AlignmentNotProven
    results.push(check_case(
        "32_vmovntdq_unaligned_disp",
        DiagCode::AlignmentNotProven,
        verify_text_err(
            "kernel nt_bad_disp\nabi portable\nfeatures avx512f\nreturns u64\n\
             region dst rw elem=1 len=len align=64\n\
             param dst ptr(dst)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 ret0\n  cmp arg1, 128\n  jb done\n  vzero zmm0\n  vmovntdq [arg0 + 4], zmm0\ndone:\n  vzeroupper\n  ret\n",
        ),
    ));

    // 33. vmovntdq loop without mod=64 counter alignment proof -> AlignmentNotProven
    results.push(check_case(
        "33_vmovntdq_missing_mod_align",
        DiagCode::AlignmentNotProven,
        verify_text_err(
            "kernel nt_no_mod\nabi portable\nfeatures avx512f\nreturns u64\n\
             region dst rw elem=1 len=len align=64\n\
             param dst ptr(dst)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 tmp1\n  vzero zmm0\n\
             hdr:\n  @inv reg arg0 = ptr(dst, 0)\n  @inv reg arg1 = eq(len)\n  @inv reg tmp1 = scalar\n  @inv vec 0\n  @inv fact tmp1 <= len\n  @inv var len - tmp1\n  lea tmp0, [tmp1 + 64]\n  cmp tmp0, arg1\n  ja done\n  vmovntdq [arg0 + tmp1], zmm0\n  add tmp1, 64\n  jmp hdr\n\
             done:\n  xor0 ret0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 34. vpcompressd memory store without write_idx <= read_idx invariant -> OutOfBoundsAccess
    results.push(check_case(
        "34_vpcompressd_missing_monotonic_fact",
        DiagCode::OutOfBoundsAccess,
        verify_text_err(
            "kernel comp_no_fact\nabi portable\nfeatures avx512f, avx512vl, popcnt\nreturns u64\n\
             region out rw elem=4 len=len\nparam out ptr(out)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 tmp0\n  xor0 tmp1\n  vzero zmm0\n  vcmpps k1, zmm0, zmm0, 2\n\
             hdr:\n  @inv reg arg0 = ptr(out, 0)\n  @inv reg arg1 = eq(len)\n  @inv reg tmp0 = scalar\n  @inv reg tmp1 = scalar\n  @inv vec 0\n  @inv mask k1\n  @inv fact tmp0 <= len\n  @inv var len - tmp0\n  lea ret0, [tmp0 + 16]\n  cmp ret0, arg1\n  ja done\n  vpcompressd [arg0 + tmp1*4]{k1}, zmm0\n  add tmp0, 16\n  jmp hdr\n\
             done:\n  mov ret0, tmp1\n  vzeroupper\n  ret\n",
        ),
    ));

    // 35. vpcompressd breaking monotonicity (write_idx += 17 while read_idx += 16) -> InvariantNotPreserved
    results.push(check_case(
        "35_vpcompressd_broken_monotonicity",
        DiagCode::InvariantNotPreserved,
        verify_text_err(
            "kernel comp_bad_step\nabi portable\nfeatures avx512f, avx512vl, popcnt\nreturns u64\n\
             region out rw elem=4 len=len\nparam out ptr(out)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 tmp0\n  xor0 tmp1\n  vzero zmm0\n  vcmpps k1, zmm0, zmm0, 2\n\
             hdr:\n  @inv reg arg0 = ptr(out, 0)\n  @inv reg arg1 = eq(len)\n  @inv reg tmp0 = scalar\n  @inv reg tmp1 = scalar\n  @inv vec 0\n  @inv mask k1\n  @inv fact tmp0 <= len\n  @inv fact tmp1 <= tmp0\n  @inv var len - tmp0\n  lea ret0, [tmp0 + 16]\n  cmp ret0, arg1\n  ja done\n  vpcompressd [arg0 + tmp1*4]{k1}, zmm0\n  add tmp1, 17\n  add tmp0, 16\n  jmp hdr\n\
             done:\n  mov ret0, tmp1\n  vzeroupper\n  ret\n",
        ),
    ));

    // 36. Unchecked indirect index load (`table[ids[i]]` without cmp or bitmask narrowing) -> OutOfBoundsAccess
    results.push(check_case(
        "36_unchecked_indirect_gather_oob",
        DiagCode::OutOfBoundsAccess,
        verify_text_err(
            "kernel gather_unchecked\nabi portable\nfeatures avx2\nreturns f32\n\
             region ids ro elem=4 len=n\nregion tbl ro elem=4 len=tlen\n\
             param ctx ctx {\n  +0 ids ptr(ids)\n  +8 tbl ptr(tbl)\n  +16 n u64(0..=1048576)\n  +24 tlen u64(0..=1048576)\n}\n\
             entry:\n  vzero xmm0\n  ld64 tmp0, [arg0 + 0]\n  ld64 tmp1, [arg0 + 8]\n  ld64 arg1, [arg0 + 16]\n  cmp arg1, 1\n  jb done\n  ld32 ret0, [tmp0]\n  vmovss xmm0, [tmp1 + ret0*4]\ndone:\n  vzeroupper\n  ret\n",
        ),
    ));

    // 37. Wrong bitmask (`idx & table_len` instead of `idx & (table_len - 1)`) -> OutOfBoundsAccess
    results.push(check_case(
        "37_wrong_bitmask_missing_minus_one",
        DiagCode::OutOfBoundsAccess,
        verify_text_err(
            "kernel gather_bad_mask\nabi portable\nfeatures avx2\nreturns f32\n\
             region ids ro elem=4 len=n\nregion tbl ro elem=4 len=tlen\n\
             param ctx ctx {\n  +0 ids ptr(ids)\n  +8 tbl ptr(tbl)\n  +16 n u64(0..=1048576)\n  +24 tlen u64(0..=1048576)\n}\n\
             entry:\n  vzero xmm0\n  ld64 tmp0, [arg0 + 0]\n  ld64 tmp1, [arg0 + 8]\n  ld64 arg1, [arg0 + 16]\n  ld64 arg2, [arg0 + 24]\n  test arg2, arg2\n  je done\n  cmp arg1, 1\n  jb done\n  ld32 ret0, [tmp0]\n  and ret0, arg2\n  vmovss xmm0, [tmp1 + ret0*4]\ndone:\n  vzeroupper\n  ret\n",
        ),
    ));

    // 38. Using `vpcompressd` without declaring CpuFeature::Avx512F -> MissingCpuFeature
    results.push(check_case(
        "38_vpcompressd_missing_avx512f",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel comp_no_feat\nabi portable\nfeatures avx2\nreturns u64\n\
             entry:\n  vzero zmm0\n  vcmpps k1, zmm0, zmm0, 2\n  vpcompressd zmm1{k1}{z}, zmm0\n  xor0 ret0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 39. Using `vsqrtps ymm` without declaring CpuFeature::Avx2 -> MissingCpuFeature
    results.push(check_case(
        "39_vsqrtps_missing_avx2",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel sqrt_no_feat\nabi portable\nfeatures none\nreturns u64\n\
             entry:\n  vzero ymm0\n  vsqrtps ymm1, ymm0\n  xor0 ret0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 40. `prefetcht0` reading an uninitialized base register -> UninitRegRead
    results.push(check_case(
        "40_prefetch_uninit_base",
        DiagCode::UninitRegRead,
        verify_text_err(
            "kernel pf_uninit\nabi portable\nfeatures none\nreturns u64\n\
             entry:\n  prefetcht0 [tmp0]\n  xor0 ret0\n  ret\n",
        ),
    ));

    // --- Deep Security Audit Regression Cases (41..=50) ---

    // 41. `cmp; sub rsp, 16; ja` stale-flags OOB bypass (SubRspFrame clobbers RFLAGS!)
    {
        let src = "kernel sub_rsp_stale_flags\nabi win64\nfeatures avx2\nreturns u64\n\
                   region data ro elem=4 len=len\nparam data ptr(data)\nparam len u64(0..=1048576)\n\
                   entry:\n  xor0 rax\n  cmp rdx, rax\n  sub rsp, 16\n  ja do_load\n  add rsp, 16\n  ret\n\
                   do_load:\n  ld32 rax, [rcx + rax*4]\n  add rsp, 16\n  ret\n";
        let (module, bytes, proof) = kproof_encode::encode_kasm_text(src, Abi::Win64)
            .expect("case 41 encodes");
        results.push(check_case(
            "41_sub_rsp_stale_flags_oob_bypass",
            DiagCode::OutOfBoundsAccess,
            kproof_verify::verify(&bytes, &module.contract, &proof).map(|_| ()),
        ));
    }

    // 42. `cmp; add rsp, 16; ja` stale-flags OOB bypass (AddRspFrame clobbers RFLAGS!)
    {
        let src = "kernel add_rsp_stale_flags\nabi win64\nfeatures avx2\nreturns u64\n\
                   region data ro elem=4 len=len\nparam data ptr(data)\nparam len u64(0..=1048576)\n\
                   entry:\n  sub rsp, 16\n  xor0 rax\n  cmp rdx, rax\n  add rsp, 16\n  ja do_load\n  ret\n\
                   do_load:\n  ld32 rax, [rcx + rax*4]\n  ret\n";
        let (module, bytes, proof) = kproof_encode::encode_kasm_text(src, Abi::Win64)
            .expect("case 42 encodes");
        results.push(check_case(
            "42_add_rsp_stale_flags_oob_bypass",
            DiagCode::OutOfBoundsAccess,
            kproof_verify::verify(&bytes, &module.contract, &proof).map(|_| ()),
        ));
    }

    // 43. 0x66-prefixed 16-bit near jump (`NearBranch16`) RIP-truncation CFI gadget
    {
        // `66 e9 00 00` = `jmp rel16` (truncates RIP to 16 bits on x86-64!), followed by `ret`
        let bytes = [0x66u8, 0xe9, 0x00, 0x00, 0xc3];
        results.push(check_case(
            "43_near_branch_16_rip_truncation",
            DiagCode::DecodeError,
            kproof_verify::verify(&bytes, &empty_contract("jmp16", abi), &ProofMap::default())
                .map(|_| ()),
        ));
    }

    // 44. `InvariantReg::EqParamSub` with `delta > param.max_u64` (FactStore min>max poisoning!)
    {
        // Guard `cmp len, 1000; jb done` makes entry->hdr statically unreachable so `from_loop_invariant`
        // is exercised directly with `delta=1000 > len.max_u64=16` (must reject with InvalidLoopInvariant!).
        let src = "kernel eq_sub_poison\nabi portable\nfeatures none\nreturns u64\n\
                   region data ro elem=4 len=len\nparam data ptr(data)\nparam len u64(0..=16)\n\
                   entry:\n  xor0 ret0\n  cmp arg1, 1000\n  jb done\n\
                   hdr:\n  @inv reg arg0 = ptr(data, 0)\n  @inv reg arg1 = eq(len)\n  @inv reg ret0 = scalar\n  @inv fact ret0 <= len\n  @inv var len - ret0\n  cmp ret0, arg1\n  jae done\n  add ret0, 1\n  jmp hdr\n\
                   done:\n  ret\n";
        let (module, bytes, mut proof) = kproof_encode::encode_kasm_text(src, abi)
            .expect("case 44 encodes");
        if let Some(inv) = proof.loop_invariants.values_mut().next() {
            inv.regs.insert(
                Gpr::R10,
                InvariantReg::EqParamSub {
                    param: "len".into(),
                    delta: 1000, // > len.max_u64 (16): would poison FactStore if unchecked!
                },
            );
        }
        results.push(check_case(
            "44_eq_param_sub_factstore_poisoning",
            DiagCode::InvalidLoopInvariant,
            kproof_verify::verify(&bytes, &module.contract, &proof).map(|_| ()),
        ));
    }

    // 45. Raw EVEX `vandps zmm0, zmm0, zmm1` (`62 F1 7C 48 54 C1`) without `CpuFeature::Avx512Dq` -> MissingCpuFeature
    {
        let mut c = empty_contract("vandps_no_dq", abi);
        c.required_features = vec![CpuFeature::Avx512F];
        let bytes = [
            0x62u8, 0xf1, 0x7d, 0x48, 0xef, 0xc0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xf1, 0x75, 0x48, 0xef, 0xc9,   // vpxord zmm1, zmm1, zmm1
            0x62, 0xf1, 0x7c, 0x48, 0x54, 0xc1,   // vandps zmm0, zmm0, zmm1 (requires AVX-512DQ!)
            0x31, 0xc0,                           // xor eax, eax
            0xc5, 0xf8, 0x77,                     // vzeroupper
            0xc3,                                 // ret
        ];
        results.push(check_case(
            "45_vandps_zmm_missing_avx512dq",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 46. EVEX-only `vpxord ymm0, ymm0, ymm0` (`62 F1 7D 28 EF C0`) with only `Avx2` -> MissingCpuFeature
    {
        let mut c = empty_contract("evex_vpxord_ymm_no_512", abi);
        c.required_features = vec![CpuFeature::Avx2];
        // 62 f1 7d 28 ef c0 = vpxord ymm0, ymm0, ymm0; 31 c0 = xor eax, eax; c5 f8 77 = vzeroupper; c3 = ret
        let bytes = [0x62u8, 0xf1, 0x7d, 0x28, 0xef, 0xc0, 0x31, 0xc0, 0xc5, 0xf8, 0x77, 0xc3];
        results.push(check_case(
            "46_vpxord_ymm_missing_avx512vl",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 47. `vpsrldq zmm0, zmm0, 4` without `CpuFeature::Avx512Bw` -> MissingCpuFeature
    results.push(check_case(
        "47_vpsrldq_zmm_missing_avx512bw",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel vpsrldq_no_bw\nabi portable\nfeatures avx512f\nreturns u64\n\
             entry:\n  vzero zmm0\n  vpsrldq zmm0, zmm0, 4\n  xor0 ret0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 48. Overlapping `ContextStruct` fields (`Scalar64` at +0 [0..8) overlapping `F32` at +4 [4..8))
    {
        let mut c = ctx_contract(abi);
        if let ParamKind::ContextStruct { ref mut fields } = c.params[0].kind {
            fields.push(CtxField {
                offset: 4, // Overlaps [0..8) `data` Ptr!
                name: "evil_overlap".into(),
                kind: CtxFieldKind::F32,
            });
        }
        let bytes = [0x31u8, 0xc0, 0xc3];
        results.push(check_case(
            "48_overlapping_context_struct_fields",
            DiagCode::InvalidContract,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 49. Sub-64-bit `ParamKind::Scalar { bits: 32 }` referenced as `RegionDecl::len_param`
    {
        let c = Contract {
            name: "sub64_len_param".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl {
                    name: "data".into(),
                    kind: ParamKind::Ptr {
                        region: "data".into(),
                    },
                },
                ParamDecl {
                    name: "len32".into(),
                    kind: ParamKind::Scalar {
                        bits: 32,
                        min_u64: 0,
                        max_u64: 1024,
                    },
                },
            ],
            regions: vec![RegionDecl {
                id: "data".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 4,
                len_param: "len32".into(),
                disjoint_from: vec![],
                align_bytes: 1,
            }],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 4096,
        };
        let bytes = [0x31u8, 0xc0, 0xc3];
        results.push(check_case(
            "49_sub64_bit_region_len_param",
            DiagCode::InvalidContract,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 50. `VerifiedStore::try_entry_path` rejects path traversal (`../`) cache keys
    {
        let uniq = format!(
            "kproof_neg_traversal_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let tmp_dir = std::env::temp_dir().join(uniq);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let res = VerifiedStore::open(&tmp_dir).and_then(|store| {
            let safe = store.entry_path("../../etc/passwd");
            assert!(
                safe.parent() == Some(tmp_dir.as_path()),
                "entry_path must never escape store root"
            );
            store.try_entry_path("../../etc/passwd").map(|_| ())
        });
        let _ = std::fs::remove_dir_all(&tmp_dir);
        results.push(check_case(
            "50_cache_store_path_traversal",
            DiagCode::CacheIntegrityError,
            res,
        ));
    }

    // --- Second Deep Security Sweep (v0.7.0 Policy) Regression Cases 51-60 ---

    // 51. Raw EVEX-encoded `vaddps ymm0, ymm1, ymm2` under `features avx2` only -> MissingCpuFeature
    {
        let mut c = empty_contract("evex_ymm_under_avx2", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = [
            0xc5u8, 0xf4, 0x57, 0xc9,             // vxorps ymm1, ymm1, ymm1 (VEX)
            0xc5, 0xec, 0x57, 0xd2,               // vxorps ymm2, ymm2, ymm2 (VEX)
            0x62, 0xf1, 0x74, 0x28, 0x58, 0xc2,   // vaddps ymm0, ymm1, ymm2 (EVEX!)
            0x31, 0xc0,                           // xor eax, eax
            0xc5, 0xf8, 0x77,                     // vzeroupper
            0xc3,                                 // ret
        ];
        results.push(check_case(
            "51_evex_ymm_feature_bypass",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 52. Raw EVEX-encoded `vandps ymm0, ymm1, ymm2` with `Avx512F + Avx512Vl` (missing `Avx512Dq`) -> MissingCpuFeature
    {
        let mut c = empty_contract("evex_vandps_ymm_no_dq", abi);
        c.required_features = vec![CpuFeature::Avx2, CpuFeature::Avx512F, CpuFeature::Avx512Vl];
        let bytes = [
            0xc5u8, 0xf4, 0x57, 0xc9,             // vxorps ymm1, ymm1, ymm1
            0xc5, 0xec, 0x57, 0xd2,               // vxorps ymm2, ymm2, ymm2
            0x62, 0xf1, 0x74, 0x28, 0x54, 0xc2,   // vandps ymm0, ymm1, ymm2 (EVEX -> requires AVX512DQ!)
            0x31, 0xc0,
            0xc5, 0xf8, 0x77,
            0xc3,
        ];
        results.push(check_case(
            "52_evex_vandps_ymm_missing_avx512dq",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 53. Raw EVEX `vpmaxub zmm0, zmm1, zmm2` without `Avx512Bw` -> MissingCpuFeature
    {
        let mut c = empty_contract("evex_vpmaxub_no_bw", abi);
        c.required_features = vec![CpuFeature::Avx512F];
        let bytes = [
            0x62u8, 0xf1, 0x75, 0x48, 0xef, 0xc9, // vpxord zmm1, zmm1, zmm1
            0x62, 0xf1, 0x6d, 0x48, 0xef, 0xd2,   // vpxord zmm2, zmm2, zmm2
            0x62, 0xf1, 0x75, 0x48, 0xde, 0xc2,   // vpmaxub zmm0, zmm1, zmm2 (requires AVX512BW!)
            0x31, 0xc0,
            0xc5, 0xf8, 0x77,
            0xc3,
        ];
        results.push(check_case(
            "53_evex_vpmaxub_zmm_missing_avx512bw",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 54. Raw EVEX embedded rounding `vaddps zmm0, zmm1, zmm2, {rn-sae}` -> ForbiddenInsn
    {
        let mut c = empty_contract("evex_er_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F];
        let bytes = [
            0x62u8, 0xf1, 0x75, 0x48, 0xef, 0xc9, // vpxord zmm1, zmm1, zmm1
            0x62, 0xf1, 0x6d, 0x48, 0xef, 0xd2,   // vpxord zmm2, zmm2, zmm2
            0x62, 0xf1, 0x74, 0x18, 0x58, 0xc2,   // vaddps zmm0, zmm1, zmm2, {rn-sae}
            0x31, 0xc0,
            0xc5, 0xf8, 0x77,
            0xc3,
        ];
        results.push(check_case(
            "54_evex_embedded_rounding_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 55. `0x67` address-size override `[eip + disp]` on RIP-relative `vbroadcastss` -> ForbiddenInsn
    {
        let mut c = empty_contract("eip_override_rodata", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = [
            0x67u8, 0xc4, 0xe2, 0x79, 0x18, 0x05, 0x06, 0x00, 0x00, 0x00, // vbroadcastss xmm0, [eip + 6]
            0x31, 0xc0,                                                   // xor eax, eax
            0xc5, 0xf8, 0x77,                                             // vzeroupper
            0xc3,                                                         // ret (offset 15, code_end=16)
            0x00, 0x00, 0x80, 0x3f,                                       // .rodata 1.0f32 (offset 16..20)
        ];
        let proof = ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(16),
        };
        results.push(check_case(
            "55_addr_size_override_eip_rodata",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &proof).map(|_| ()),
        ));
    }

    // 56. RIP-relative `vbroadcastsd ymm0, [rip + disp]` reading 8B from only 4B `.rodata` -> ForbiddenInsn
    {
        let mut c = empty_contract("vbroadcastsd_rodata_4b_oob", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = [
            0xc4u8, 0xe2, 0x7d, 0x19, 0x05, 0x06, 0x00, 0x00, 0x00, // vbroadcastsd ymm0, [rip + 6] (len 9 -> target 15)
            0x31, 0xc0,                                             // xor eax, eax (2)
            0xc5, 0xf8, 0x77,                                       // vzeroupper (3)
            0xc3,                                                   // ret (1) -> code_end = 15
            0x00, 0x00, 0x00, 0x00,                                 // only 4B .rodata (15..19), 8B read overflows!
        ];
        let proof = ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(15),
        };
        results.push(check_case(
            "56_f64_vbroadcastsd_rodata_oob_4b",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &proof).map(|_| ()),
        ));
    }

    // 57. `vpmovzxbd zmm0, [arg0]` (16-byte load) on a `u8` region of only 15 bytes -> OutOfBoundsAccess
    results.push(check_case(
        "57_u8_vpmovzxbd_16b_oob",
        DiagCode::OutOfBoundsAccess,
        verify_text_err(
            "kernel u8_oob15\nabi portable\nfeatures avx512f\nreturns void\n\
             region src ro elem=1 len=n\nparam src ptr(src)\nparam n u64(15..=15)\n\
             entry:\n  vpmovzxbd zmm0, [arg0 + 0]\n  vzeroupper\n  ret\n",
        ),
    ));

    // 58. `vpmovusdb [arg0], zmm0` writing to ReadOnly `u8` region -> WriteToReadOnly
    results.push(check_case(
        "58_u8_vpmovusdb_readonly_write",
        DiagCode::WriteToReadOnly,
        verify_text_err(
            "kernel u8_ro_write\nabi portable\nfeatures avx512f\nreturns void\n\
             region src ro elem=1 len=n\nparam src ptr(src)\nparam n u64(16..=64)\n\
             entry:\n  vzero zmm0\n  vpmovusdb [arg0 + 0], zmm0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 59. `vpmovusdb [arg0], ymm0` without `CpuFeature::Avx512Vl` -> MissingCpuFeature
    results.push(check_case(
        "59_u8_vpmovusdb_ymm_missing_vl",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel u8_narrow_no_vl\nabi portable\nfeatures avx2, avx512f\nreturns void\n\
             region dst rw elem=1 len=n\nparam dst ptr(dst)\nparam n u64(16..=64)\n\
             entry:\n  vzero ymm0\n  vpmovusdb [arg0 + 0], ymm0\n  vzeroupper\n  ret\n",
        ),
    ));

    // 60. `vmovupd zmm0, [arg0]` (64B load) on `f64` (`elem=8`) region with `len = 7` (56B < 64B) -> OutOfBoundsAccess
    results.push(check_case(
        "60_f64_vmovupd_zmm_oob_56b",
        DiagCode::OutOfBoundsAccess,
        verify_text_err(
            "kernel f64_oob7\nabi portable\nfeatures avx512f\nreturns void\n\
             region src ro elem=8 len=n\nparam src ptr(src)\nparam n u64(7..=7)\n\
             entry:\n  vmovupd zmm0, [arg0 + 0]\n  vzeroupper\n  ret\n",
        ),
    ));

    // 61. SEC-22: 16-bit operand-size override `66 C3` (`Code::Retnw` / `o16 ret`) caught by chaos fuzzer -> ForbiddenInsn
    {
        let c = Contract {
            name: "sec22_ret16".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let bytes = vec![0x48, 0x31, 0xC0, 0x66, 0xC3]; // xor rax, rax; o16 ret (pops 2 bytes & truncates RIP!)
        results.push(check_case(
            "61_sec22_ret_16bit_66_c3_retnw",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 62. SEC-22: Non-canonical `67 C3` (`addr32 ret`) prefix on `ret` -> ForbiddenInsn
    {
        let c = Contract {
            name: "sec22_ret_addr32".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let bytes = vec![0x48, 0x31, 0xC0, 0x67, 0xC3]; // xor rax, rax; addr32 ret
        results.push(check_case(
            "62_sec22_ret_addr32_67_c3",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 63. `vpcmpeqb k1, zmm0, zmm0` without `Avx512Bw` (caught by explicit + `iced-x86` CPUID cross-check) -> MissingCpuFeature
    results.push(check_case(
        "63_vpcmpeqb_mask_missing_avx512bw",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel vpcmpeqb_no_bw\nabi portable\nfeatures avx512f\nreturns u64\n\
             entry:\n  vzero zmm0\n  vpcmpeqb k1, zmm0, zmm0\n  kmovw ret0, k1\n  vzeroupper\n  ret\n",
        ),
    ));

    // 64. `kmovq ret0, k1` without `Avx512Bw` (64-bit opmask move requires AVX512BW) -> MissingCpuFeature
    results.push(check_case(
        "64_kmovq_missing_avx512bw",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel kmovq_no_bw\nabi portable\nfeatures avx512f\nreturns u64\n\
             entry:\n  vzero zmm0\n  vcmpps k1, zmm0, zmm0, 0\n  kmovq ret0, k1\n  vzeroupper\n  ret\n",
        ),
    ));

    // 65. `vfmadd213ps ymm0, ymm1, ymm2` without `Fma` feature -> MissingCpuFeature
    results.push(check_case(
        "65_vfmadd213ps_missing_fma",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel fma213_no_fma\nabi portable\nfeatures avx2\nreturns void\n\
             entry:\n  vzero ymm0\n  vzero ymm1\n  vzero ymm2\n  vfmadd213ps ymm0, ymm1, ymm2\n  vzeroupper\n  ret\n",
        ),
    ));

    // 66. EVEX `vxorps zmm0, zmm1, zmm2` without `Avx512Dq` feature -> MissingCpuFeature
    results.push(check_case(
        "66_vxorps_evex_missing_avx512dq",
        DiagCode::MissingCpuFeature,
        verify_text_err(
            "kernel vxorps_no_dq\nabi portable\nfeatures avx512f\nreturns void\n\
             entry:\n  vzero zmm1\n  vzero zmm2\n  vxorps zmm0, zmm1, zmm2\n  vzeroupper\n  ret\n",
        ),
    ));

    // 67. VEX `vrcpps ymm0, ymm1` without `Avx2` feature -> MissingCpuFeature
    {
        let c = empty_contract("vrcpps_no_avx2", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, 0xC5, 0xFC, 0x53, 0xC0, 0xC5, 0xF8, 0x77, 0xC3];
        results.push(check_case(
            "67_vrcpps_missing_avx2",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 68. VEX `vrsqrtps ymm0, ymm1` without `Avx2` feature -> MissingCpuFeature
    {
        let c = empty_contract("vrsqrtps_no_avx2", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, 0xC5, 0xFC, 0x52, 0xC0, 0xC5, 0xF8, 0x77, 0xC3];
        results.push(check_case(
            "68_vrsqrtps_missing_avx2",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 69. VEX `vrcpps ymm0, [mem]` memory form forbidden (reg-reg only) -> ForbiddenInsn
    {
        let mut c = empty_contract("vrcpps_mem_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x53, 0x02, 0xC5, 0xF8, 0x77, 0xC3];
        results.push(check_case(
            "69_vrcpps_mem_form_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 70. ProofMap DoS cap (> 256 loop invariants rejected) -> InvalidLoopInvariant
    {
        let c = empty_contract("proof_map_dos_cap", abi);
        let mut loop_invariants = BTreeMap::new();
        for idx in 0..=kproof_spec::MAX_LOOP_INVARIANTS {
            loop_invariants.insert(
                idx,
                LoopInvariant {
                    regs: BTreeMap::new(),
                    saved_stack: vec![],
                    saved_xmm: vec![],
                    vec_regs: vec![],
                    mask_regs: vec![],
                    facts: vec![],
                    variant: None,
                },
            );
        }
        let proof = ProofMap {
            loop_invariants,
            rodata_offset: None,
        };
        let bytes = vec![0x48, 0x31, 0xC0, 0xC3];
        results.push(check_case(
            "70_proof_map_loop_invariants_dos_cap",
            DiagCode::InvalidLoopInvariant,
            kproof_verify::verify(&bytes, &c, &proof).map(|_| ()),
        ));
    }

    // 71. AMD64 multi-prefix 0x66 short jmp (`66 66 40 EB 00`, len=5) CFI escape -> ForbiddenInsn
    {
        let c = empty_contract("amd64_multipfx_jmp", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0x66, 0x66, 0x40, 0xEB, 0x00, 0xC3];
        results.push(check_case(
            "71_amd64_multiprefix_0x66_jmp_rel8",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 72. AMD64 multi-prefix 0x66 short jcc (`66 66 66 40 74 00`, len=6) CFI escape -> ForbiddenInsn
    {
        let c = empty_contract("amd64_multipfx_jcc", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0x48, 0x85, 0xC0, 0x66, 0x66, 0x66, 0x40, 0x74, 0x00, 0xC3];
        results.push(check_case(
            "72_amd64_multiprefix_0x66_jcc_rel8",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 73. VEX `vblendvps` with uninitialized 4th operand (`ymm1`) -> UninitVecRead
    {
        let mut c = empty_contract("vblendvps_uninit_op4", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0,
            0xC4, 0xE3, 0x7D, 0x4A, 0xC0, 0x10,
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "73_vblendvps_uninit_4th_operand",
            DiagCode::UninitVecRead,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 74. VEX `vblendvps` memory form forbidden -> ForbiddenInsn
    {
        let mut c = empty_contract("vblendvps_mem_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx2];
        let bytes = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0,
            0xC4, 0xE3, 0x7D, 0x4A, 0x02, 0x00,
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "74_vblendvps_mem_form_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 75. VEX `vblendvpd` without Avx2 feature -> MissingCpuFeature
    {
        let c = empty_contract("vblendvpd_no_avx2", abi);
        let bytes = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0,
            0xC4, 0xE3, 0x7D, 0x4B, 0xC0, 0x00,
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "75_vblendvpd_missing_avx2",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 76. VEX `vpcmpeqq` without Avx2 feature -> MissingCpuFeature
    {
        let c = empty_contract("vpcmpeqq_no_avx2", abi);
        let bytes = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0,
            0xC4, 0xE2, 0x7D, 0x29, 0xC0,
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "76_vpcmpeqq_missing_avx2",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 77. VEX `vpmovzxbq ymm0, [arg0]` 4-byte OOB load on 3-byte u8 region -> OutOfBoundsAccess
    {
        let c = Contract {
            name: "vpmovzxbq_4b_oob".into(),
            abi: Abi::Win64,
            required_features: vec![CpuFeature::Avx2],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "b".into(), kind: ParamKind::Ptr { region: "b".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 3, max_u64: 3 } },
            ],
            regions: vec![RegionDecl {
                id: "b".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 1,
                align_bytes: 1,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        // xor rax, rax; vpmovzxbq ymm0, [rcx] (`C4 E2 7D 32 01`); vzeroupper; ret
        let bytes = vec![0x48, 0x31, 0xC0, 0xC4, 0xE2, 0x7D, 0x32, 0x01, 0xC5, 0xF8, 0x77, 0xC3];
        results.push(check_case(
            "77_vpmovzxbq_4byte_oob_load",
            DiagCode::OutOfBoundsAccess,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 78. Duplicate RegionDecl binding across two Ptr params -> InvalidContract
    {
        let c = Contract {
            name: "dup_region_binding".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "p1".into(), kind: ParamKind::Ptr { region: "r0".into() } },
                ParamDecl { name: "p2".into(), kind: ParamKind::Ptr { region: "r0".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 64 } },
            ],
            regions: vec![RegionDecl {
                id: "r0".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 4,
                align_bytes: 4,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        let bytes = vec![0xC3];
        results.push(check_case(
            "78_duplicate_region_binding",
            DiagCode::InvalidContract,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 79. `tzcnt rax, rax` without CpuFeature::Bmi1 -> MissingCpuFeature
    {
        let c = empty_contract("tzcnt_no_bmi1", abi);
        // xor rax, rax; tzcnt rax, rax; ret
        let bytes = vec![0x48, 0x31, 0xC0, 0xF3, 0x48, 0x0F, 0xBC, 0xC0, 0xC3];
        results.push(check_case(
            "79_tzcnt_missing_bmi1",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 80. `lzcnt rax, rax` without CpuFeature::Lzcnt -> MissingCpuFeature
    {
        let c = empty_contract("lzcnt_no_lzcnt", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0xF3, 0x48, 0x0F, 0xBD, 0xC0, 0xC3];
        results.push(check_case(
            "80_lzcnt_missing_lzcnt",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 81. `blsr rax, rax` without CpuFeature::Bmi1 -> MissingCpuFeature
    {
        let c = empty_contract("blsr_no_bmi1", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0xC4, 0xE2, 0xF8, 0xF3, 0xC8, 0xC3];
        results.push(check_case(
            "81_blsr_missing_bmi1",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 82. VEX `vcvtph2ps ymm0, xmm0` with Avx2 but missing CpuFeature::F16c -> MissingCpuFeature
    {
        let mut c = empty_contract("vcvtph2ps_no_f16c", abi);
        c.required_features = vec![CpuFeature::Avx2];
        // xor rax, rax; vxorps xmm0, xmm0, xmm0; vcvtph2ps ymm0, xmm0; vzeroupper; ret
        let bytes = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xF8, 0x57, 0xC0,
            0xC4, 0xE2, 0x7D, 0x13, 0xC0,
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "82_vcvtph2ps_vex_missing_f16c",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 83. EVEX `vpdpbusd zmm0, zmm1, zmm2` (unwhitelisted ML dot-product) -> ForbiddenInsn
    {
        let mut c = empty_contract("vpdpbusd_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC9, // vpxord zmm1, zmm1, zmm1
            0x62, 0xF1, 0x6D, 0x48, 0xEF, 0xD2, // vpxord zmm2, zmm2, zmm2
            0x62, 0xF2, 0x75, 0x48, 0x50, 0xC2, // vpdpbusd zmm0, zmm1, zmm2
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "83_vpdpbusd_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 84. EVEX `vfmadd231ps zmm0, zmm1, zmm2` with uninitialized dst accumulator zmm0 -> UninitVecRead
    {
        let mut c = empty_contract("vfmadd231ps_uninit_dst", abi);
        c.required_features = vec![CpuFeature::Avx512F];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC9, // vpxord zmm1, zmm1, zmm1
            0x62, 0xF1, 0x6D, 0x48, 0xEF, 0xD2, // vpxord zmm2, zmm2, zmm2
            0x62, 0xF2, 0x75, 0x48, 0xB8, 0xC2, // vfmadd231ps zmm0, zmm1, zmm2 (zmm0 uninit!)
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "84_vfmadd231ps_uninit_accumulator",
            DiagCode::UninitVecRead,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 85. EVEX `vdpbf16ps zmm0, zmm1, zmm2` (unwhitelisted BF16 dot-product) -> ForbiddenInsn
    {
        let mut c = empty_contract("vdpbf16ps_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0,
            0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC9,
            0x62, 0xF1, 0x6D, 0x48, 0xEF, 0xD2,
            0x62, 0xF2, 0x76, 0x48, 0x52, 0xC2, // vdpbf16ps zmm0, zmm1, zmm2
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "85_vdpbf16ps_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 86. EVEX `vpermb zmm0, zmm1, zmm2` (unwhitelisted VBMI byte permute) -> ForbiddenInsn
    {
        let mut c = empty_contract("vpermb_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC9,
            0x62, 0xF1, 0x6D, 0x48, 0xEF, 0xD2,
            0x62, 0xF2, 0x75, 0x48, 0x8D, 0xC2, // vpermb zmm0, zmm1, zmm2
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "86_vpermb_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 87. EVEX `vpmovm2d zmm0, k1` without CpuFeature::Avx512Dq -> MissingCpuFeature
    {
        let mut c = empty_contract("vpmovm2d_no_dq", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xF1, 0x7D, 0x48, 0x76, 0xC8, // vpcmpeqd k1, zmm0, zmm0
            0x62, 0xF2, 0x7E, 0x48, 0x38, 0xC1, // vpmovm2d zmm0, k1
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "87_vpmovm2d_missing_avx512dq",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 88. EVEX `vpmaddubsw zmm0, zmm1, zmm2` (unwhitelisted ML dot-product) -> ForbiddenInsn
    {
        let mut c = empty_contract("vpmaddubsw_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x75, 0x48, 0xEF, 0xC9,
            0x62, 0xF1, 0x6D, 0x48, 0xEF, 0xD2,
            0x62, 0xF2, 0x75, 0x48, 0x04, 0xC2, // vpmaddubsw zmm0, zmm1, zmm2
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "88_vpmaddubsw_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 89. EVEX `vrndscaleps ymm0, ymm0, 1` without CpuFeature::Avx512Vl -> MissingCpuFeature
    {
        let mut c = empty_contract("vrndscaleps_ymm_no_vl", abi);
        c.required_features = vec![CpuFeature::Avx2, CpuFeature::Avx512F];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0xC5, 0xFC, 0x57, 0xC0,             // vxorps ymm0, ymm0, ymm0
            0x62, 0xF3, 0x7D, 0x28, 0x08, 0xC0, 0x01, // vrndscaleps ymm0, ymm0, 1
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "89_vrndscaleps_ymm_missing_avx512vl",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 90. `vmovntpd [rcx], zmm0` on unaligned region -> AlignmentNotProven
    {
        let c = Contract {
            name: "vmovntpd_unaligned".into(),
            abi: Abi::Win64,
            required_features: vec![CpuFeature::Avx512F],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "out".into(), kind: ParamKind::Ptr { region: "out".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 16, max_u64: 16 } },
            ],
            regions: vec![RegionDecl {
                id: "out".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 8,
                align_bytes: 8,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        let bytes = vec![
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xF1, 0xFD, 0x48, 0x2B, 0x01, // vmovntpd [rcx], zmm0
            0x0F, 0xAE, 0xF8,                   // sfence
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "90_vmovntpd_unaligned_store",
            DiagCode::AlignmentNotProven,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 91. EVEX `vpmovsxwq zmm0, [rcx]` (16-byte load) on 15-byte region -> OutOfBoundsAccess
    {
        let c = Contract {
            name: "vpmovsxwq_16b_oob".into(),
            abi: Abi::Win64,
            required_features: vec![CpuFeature::Avx512F],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "b".into(), kind: ParamKind::Ptr { region: "b".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 15, max_u64: 15 } },
            ],
            regions: vec![RegionDecl {
                id: "b".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 1,
                align_bytes: 1,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        // xor rax, rax; vpmovsxwq zmm0, [rcx]; vzeroupper; ret
        let bytes = vec![0x48, 0x31, 0xC0, 0x62, 0xF2, 0x7D, 0x48, 0x24, 0x01, 0xC5, 0xF8, 0x77, 0xC3];
        results.push(check_case(
            "91_vpmovsxwq_16byte_oob_load",
            DiagCode::OutOfBoundsAccess,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 92. Prefixed `0x66 jo +0` (CFI operand-size override smuggling) -> ForbiddenInsn
    {
        let c = empty_contract("jo_0x66_prefix", abi);
        let bytes = vec![0x48, 0x31, 0xC0, 0x66, 0x70, 0x00, 0xC3];
        results.push(check_case(
            "92_jo_0x66_prefix_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 93. Stale-flag `cmp` + intervening `mov idx, 99999` + `cmova` spoof -> OutOfBoundsAccess
    {
        let c = Contract {
            name: "cmov_stale_spoof".into(),
            abi: Abi::Win64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "tbl".into(), kind: ParamKind::Ptr { region: "tbl".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 1, max_u64: 100 } },
                ParamDecl { name: "idx".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX } },
            ],
            regions: vec![RegionDecl {
                id: "tbl".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 4,
                align_bytes: 4,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        // mov r9, rdx; sub r9, 1; cmp r8, r9; mov r8d, 99999; cmova r8, r9; mov eax, [rcx + r8*4]; ret
        let bytes = vec![
            0x49, 0x89, 0xD1,                         // mov r9, rdx
            0x49, 0x83, 0xE9, 0x01,                   // sub r9, 1
            0x4D, 0x39, 0xC8,                         // cmp r8, r9
            0x41, 0xB8, 0x9F, 0x86, 0x01, 0x00,       // mov r8d, 99999 (preserves flags!)
            0x4D, 0x0F, 0x47, 0xC1,                   // cmova r8, r9
            0x42, 0x8B, 0x04, 0x81,                   // mov eax, [rcx + r8*4]
            0xC3,
        ];
        results.push(check_case(
            "93_cmov_clamp_stale_flag_spoof",
            DiagCode::OutOfBoundsAccess,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 94. EVEX `vcvtneps2bf16 ymm0, zmm0` (unwhitelisted BF16 convert) -> ForbiddenInsn
    {
        let mut c = empty_contract("vcvtneps2bf16_forbidden", abi);
        c.required_features = vec![CpuFeature::Avx512F, CpuFeature::Avx512Bw, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl];
        let bytes = vec![
            0x48, 0x31, 0xC0,
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xF2, 0x7E, 0x48, 0x72, 0xC0, // vcvtneps2bf16 ymm0, zmm0
            0xC5, 0xF8, 0x77, 0xC3,
        ];
        results.push(check_case(
            "94_vcvtneps2bf16_forbidden",
            DiagCode::ForbiddenInsn,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 95. Empty machine-code slice -> EmptyCode
    {
        let c = empty_contract("empty_code_neg", abi);
        results.push(check_case(
            "95_empty_code_rejected",
            DiagCode::EmptyCode,
            kproof_verify::verify(&[], &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 96. Code exceeding contract.max_bytes -> CodeTooLarge
    {
        let mut c = empty_contract("code_too_large_neg", abi);
        c.max_bytes = 2;
        let bytes = vec![0x48, 0x31, 0xC0, 0xC3]; // 4 bytes > max_bytes=2
        results.push(check_case(
            "96_code_exceeds_max_bytes",
            DiagCode::CodeTooLarge,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 97. Direct jump outside code buffer -> JumpOutOfBounds
    {
        let c = empty_contract("jump_oob_neg", abi);
        let bytes = vec![0xEB, 0x40, 0xC3]; // jmp +64 (past buffer end)
        results.push(check_case(
            "97_jump_target_out_of_bounds",
            DiagCode::JumpOutOfBounds,
            kproof_verify::verify(&bytes, &c, &ProofMap::default()).map(|_| ()),
        ));
    }

    // 98. Exponential diamond branch chain -> PathBudgetExceeded
    {
        let c = Contract {
            name: "path_budget_neg".into(),
            abi: Abi::SysV64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl {
                    name: "x".into(),
                    kind: ParamKind::Scalar {
                        bits: 64,
                        min_u64: 0,
                        max_u64: 1000,
                    },
                },
                ParamDecl {
                    name: "y".into(),
                    kind: ParamKind::Scalar {
                        bits: 64,
                        min_u64: 0,
                        max_u64: 1000,
                    },
                },
            ],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 4096,
        };
        let mut blocks = Vec::new();
        blocks.push(KasmBlock {
            label: "entry".into(),
            invariant: None,
            insns: vec![KasmInsn::XorZero { reg: Gpr::Rax }],
        });
        for i in 0..16 {
            let next = if i == 15 {
                "done".to_string()
            } else {
                format!("d{}", i + 1)
            };
            blocks.push(KasmBlock {
                label: format!("d{i}"),
                invariant: None,
                insns: vec![
                    // `xor r8, rsi` yields non-symbolic [0..=1023] so both taken & fallthrough are
                    // feasible at every stage without tightening rdi/rsi, creating 2^16 distinct paths!
                    KasmInsn::Mov64 { dst: Gpr::R8, src: Gpr::Rdi },
                    KasmInsn::Xor64 { dst: Gpr::R8, src: Gpr::Rsi },
                    KasmInsn::CmpImm64 { lhs: Gpr::R8, imm: 500 },
                    KasmInsn::Jcc { cond: KasmCond::B, target: next.clone() },
                    KasmInsn::AddImm64 { dst: Gpr::Rax, imm: 1i32 << i },
                    KasmInsn::Jmp { target: next },
                ],
            });
        }
        blocks.push(KasmBlock {
            label: "done".into(),
            invariant: None,
            insns: vec![KasmInsn::Ret],
        });
        let m = KasmModule { contract: c, blocks };
        let (bytes, proof) = encode_kasm(&m).expect("diamond encodes");
        results.push(check_case(
            "98_path_budget_exceeded_diamond",
            DiagCode::PathBudgetExceeded,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 99. Win64 XMM-frame unbalanced stack (missing `add rsp, 16` before `ret`) -> UnbalancedStack
    {
        let mut c = empty_contract("win64_xmm_unbalanced_rsp", Abi::Win64);
        c.required_features = vec![CpuFeature::Avx2];
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::SubImm64 { dst: Gpr::Rsp, imm: 16 },
                    KasmInsn::VmovupsStore {
                        width: KasmVecWidth::W128,
                        mem: KasmMem { base: Gpr::Rsp, index: None, disp: 0 },
                        src: 6,
                    },
                    KasmInsn::VecZero { width: KasmVecWidth::W128, dst: 6 },
                    KasmInsn::VmovupsLoad {
                        width: KasmVecWidth::W128,
                        dst: 6,
                        mem: KasmMem { base: Gpr::Rsp, index: None, disp: 0 },
                    },
                    KasmInsn::Vzeroupper,
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "99_win64_xmm_frame_unbalanced_rsp",
            DiagCode::UnbalancedStack,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 100. Win64 XMM-frame restores wrong slot (`xmm6` clobbered, `xmm7` restored from slot 0) -> CalleeSavedClobber
    {
        let mut c = empty_contract("win64_xmm_wrong_restore", Abi::Win64);
        c.required_features = vec![CpuFeature::Avx2];
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::SubImm64 { dst: Gpr::Rsp, imm: 32 },
                    KasmInsn::VmovupsStore {
                        width: KasmVecWidth::W128,
                        mem: KasmMem { base: Gpr::Rsp, index: None, disp: 0 },
                        src: 6,
                    },
                    KasmInsn::VmovupsStore {
                        width: KasmVecWidth::W128,
                        mem: KasmMem { base: Gpr::Rsp, index: None, disp: 16 },
                        src: 7,
                    },
                    KasmInsn::VecZero { width: KasmVecWidth::W128, dst: 6 },
                    KasmInsn::VmovupsLoad {
                        width: KasmVecWidth::W128,
                        dst: 7,
                        mem: KasmMem { base: Gpr::Rsp, index: None, disp: 0 },
                    },
                    KasmInsn::AddImm64 { dst: Gpr::Rsp, imm: 32 },
                    KasmInsn::Vzeroupper,
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "100_win64_xmm_wrong_slot_restore",
            DiagCode::CalleeSavedClobber,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 101. Explicit SysV64 callee-saved `rbx` clobber -> CalleeSavedClobber
    {
        let c = empty_contract("sysv64_rbx_clobber", Abi::SysV64);
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::MovImm64 { dst: Gpr::Rbx, imm: 1 },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "101_sysv64_callee_saved_rbx_clobber",
            DiagCode::CalleeSavedClobber,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 102. Explicit Win64 callee-saved `rdi` clobber -> CalleeSavedClobber
    {
        let c = empty_contract("win64_rdi_clobber", Abi::Win64);
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::MovImm64 { dst: Gpr::Rdi, imm: 1 },
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "102_win64_callee_saved_rdi_clobber",
            DiagCode::CalleeSavedClobber,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 103. EVEX `vmovdqu8 zmm1, zmm0` without `Avx512Bw` -> MissingCpuFeature
    {
        let mut c = empty_contract("vmovdqu8_no_bw", abi);
        c.required_features = vec![CpuFeature::Avx512F];
        let m = KasmModule {
            contract: c,
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::VecZero { width: KasmVecWidth::W512, dst: 0 },
                    KasmInsn::Vmovdqu8Reg { width: KasmVecWidth::W512, dst: 1, src: 0 },
                    KasmInsn::Vzeroupper,
                    KasmInsn::XorZero { reg: Gpr::Rax },
                    KasmInsn::Ret,
                ],
            }],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "103_vmovdqu8_missing_avx512bw",
            DiagCode::MissingCpuFeature,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // 104. Nested inner loop fails to decrease variant -> VariantNotDecreasing
    {
        let c = Contract {
            name: "nested_non_dec_var".into(),
            abi: Abi::SysV64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl {
                    name: "rows".into(),
                    kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 16 },
                },
                ParamDecl {
                    name: "cols".into(),
                    kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 16 },
                },
            ],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 512,
        };
        let mut outer_regs = BTreeMap::new();
        outer_regs.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        outer_regs.insert(Gpr::Rdi, InvariantReg::EqParam { param: "rows".into() });
        outer_regs.insert(Gpr::Rsi, InvariantReg::EqParam { param: "cols".into() });
        outer_regs.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        let mut inner_regs = outer_regs.clone();
        inner_regs.insert(Gpr::R9, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
        let m = KasmModule {
            contract: c,
            blocks: vec![
                KasmBlock {
                    label: "entry".into(),
                    invariant: None,
                    insns: vec![
                        KasmInsn::XorZero { reg: Gpr::Rax },
                        KasmInsn::XorZero { reg: Gpr::R8 },
                    ],
                },
                KasmBlock {
                    label: "outer".into(),
                    invariant: Some(LoopInvariant {
                        regs: outer_regs,
                        vec_regs: vec![],
                        mask_regs: vec![],
                        saved_stack: vec![],
                        saved_xmm: vec![],
                        facts: vec![SymFact::RegLeParam { reg: Gpr::R8, param: "rows".into() }],
                        variant: Some(LoopVariant::ParamMinusReg { param: "rows".into(), reg: Gpr::R8 }),
                    }),
                    insns: vec![
                        KasmInsn::Cmp64 { lhs: Gpr::R8, rhs: Gpr::Rdi },
                        KasmInsn::Jcc { cond: KasmCond::Ae, target: "done".into() },
                        KasmInsn::XorZero { reg: Gpr::R9 },
                    ],
                },
                KasmBlock {
                    label: "inner".into(),
                    invariant: Some(LoopInvariant {
                        regs: inner_regs,
                        vec_regs: vec![],
                        mask_regs: vec![],
                        saved_stack: vec![],
                        saved_xmm: vec![],
                        facts: vec![
                            SymFact::RegLtParam { reg: Gpr::R8, param: "rows".into() },
                            SymFact::RegLeParam { reg: Gpr::R9, param: "cols".into() },
                        ],
                        variant: Some(LoopVariant::ParamMinusReg { param: "cols".into(), reg: Gpr::R9 }),
                    }),
                    insns: vec![
                        KasmInsn::Cmp64 { lhs: Gpr::R9, rhs: Gpr::Rsi },
                        KasmInsn::Jcc { cond: KasmCond::Ae, target: "outer_step".into() },
                        // BUG: forgets `inc r9`! Inner variant `cols - r9` does not strictly decrease!
                        KasmInsn::Inc64 { dst: Gpr::Rax },
                        KasmInsn::Jmp { target: "inner".into() },
                    ],
                },
                KasmBlock {
                    label: "outer_step".into(),
                    invariant: None,
                    insns: vec![
                        KasmInsn::Inc64 { dst: Gpr::R8 },
                        KasmInsn::Jmp { target: "outer".into() },
                    ],
                },
                KasmBlock {
                    label: "done".into(),
                    invariant: None,
                    insns: vec![KasmInsn::Ret],
                },
            ],
        };
        let (bytes, proof) = encode_kasm(&m).unwrap();
        results.push(check_case(
            "104_nested_inner_loop_non_decreasing",
            DiagCode::VariantNotDecreasing,
            kproof_verify::verify(&bytes, &m.contract, &proof).map(|_| ()),
        ));
    }

    // Baseline positive sanity check
    {
        let m = valid_sum_u32_module(abi);
        let (bytes, proof) = encode_kasm(&m).expect("valid module encodes");
        let _ = CandidateArtifact::from_bytes(m.contract.clone(), &bytes, proof.clone());
        kproof_verify::verify(&bytes, &m.contract, &proof)
            .expect("baseline positive sum_u32 module must verify cleanly");
    }

    results
}
