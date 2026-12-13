#![no_main]

use kproof_exec::{execute_direct, host_supports_all, GuardedBuffer, VerifiedKernel, WorkerCall};
use kproof_runtime::GenericCtxHandle;
use kproof_spec::{
    Abi, Contract, CpuFeature, CtxField, CtxFieldKind, FpPolicy, Gpr, InvariantReg, LoopInvariant,
    LoopVariant, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm, ReturnDecl, SymFact,
    TerminationStatus,
};
use libfuzzer_sys::fuzz_target;
use std::collections::BTreeMap;
use std::sync::Arc;

// Coverage-guided fuzzer for `kproof-verify` across 7 contract classes covering x86-64 CpuFeatures,
// ReadOnly & ReadWrite regions, align=64, ContextStruct, `.rodata`, and synthesized `LoopInvariant`
// ProofMaps. Every accepted `Proven` payload is executed on bare metal against exact `PAGE_NOACCESS`
// guard pages.
fuzz_target!(|data: &[u8]| {
    if data.len() < 3 || data.len() > 260 {
        return;
    }
    let mode = data[0] % 7;
    let ro_off = data[1] as usize;
    let code = &data[2..];

    let all_x86_features = vec![
        CpuFeature::Avx2,
        CpuFeature::Fma,
        CpuFeature::Popcnt,
        CpuFeature::Bmi1,
        CpuFeature::Lzcnt,
        CpuFeature::F16c,
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Dq,
        CpuFeature::Avx512Vl,
    ];

    let features = match mode {
        0 => vec![],
        1 => vec![
            CpuFeature::Avx2,
            CpuFeature::Fma,
            CpuFeature::Popcnt,
            CpuFeature::Bmi1,
            CpuFeature::Lzcnt,
            CpuFeature::F16c,
        ],
        _ => all_x86_features,
    };

    let (params, regions, returns) = match mode {
        0 => (vec![], vec![], ReturnDecl::Scalar { bits: 64 }),
        1 | 2 | 3 | 6 => (
            vec![
                ParamDecl {
                    name: "ptr".into(),
                    kind: ParamKind::Ptr { region: "r0".into() },
                },
                ParamDecl {
                    name: "len".into(),
                    kind: ParamKind::Scalar {
                        bits: 64,
                        min_u64: 16,
                        max_u64: 64,
                    },
                },
            ],
            vec![RegionDecl {
                id: "r0".into(),
                perm: if mode == 2 {
                    RegionPerm::ReadWrite
                } else {
                    RegionPerm::ReadOnly
                },
                elem_size: 4,
                len_param: "len".into(),
                disjoint_from: vec![],
                align_bytes: if mode == 2 { 64 } else { 1 },
            }],
            ReturnDecl::Scalar { bits: 64 },
        ),
        _ => (
            vec![ParamDecl {
                name: "ctx".into(),
                kind: ParamKind::ContextStruct {
                    fields: vec![
                        CtxField {
                            offset: 0,
                            name: "src".into(),
                            kind: CtxFieldKind::Ptr { region: "r0".into() },
                        },
                        CtxField {
                            offset: 8,
                            name: "dst".into(),
                            kind: CtxFieldKind::Ptr { region: "r1".into() },
                        },
                        CtxField {
                            offset: 16,
                            name: "len".into(),
                            kind: CtxFieldKind::Scalar64 {
                                min_u64: 16,
                                max_u64: 64,
                            },
                        },
                    ],
                },
            }],
            vec![
                RegionDecl {
                    id: "r0".into(),
                    perm: RegionPerm::ReadOnly,
                    elem_size: 4,
                    len_param: "len".into(),
                    disjoint_from: vec!["r1".into()],
                    align_bytes: 64,
                },
                RegionDecl {
                    id: "r1".into(),
                    perm: RegionPerm::ReadWrite,
                    elem_size: 4,
                    len_param: "len".into(),
                    disjoint_from: vec!["r0".into()],
                    align_bytes: 64,
                },
            ],
            ReturnDecl::Void,
        ),
    };

    let contract = Contract {
        name: "fuzz_raw".into(),
        abi: Abi::host(),
        required_features: features.clone(),
        fp_policy: FpPolicy::ExactBits,
        params,
        regions,
        returns,
        max_bytes: 256,
    };

    let proof = if mode == 6 && !code.is_empty() {
        // Mode 6: synthesize a fuzzed LoopInvariant at offset `ro_off % code.len()` so libFuzzer
        // directly explores `from_loop_invariant`, `check_subsumes`, `FactStore`, and loop variants!
        let hdr_off = ro_off % code.len();
        let ptr_reg = Abi::host().arg_regs()[0];
        let len_reg = Abi::host().arg_regs()[1];
        let mut regs = BTreeMap::new();
        regs.insert(
            Gpr::Rax,
            InvariantReg::Scalar {
                min_u64: 0,
                max_u64: u64::MAX,
                mod_align: 1,
            },
        );
        regs.insert(
            ptr_reg,
            InvariantReg::PtrConst {
                region: "r0".into(),
                offset_bytes: 0,
            },
        );
        regs.insert(
            len_reg,
            InvariantReg::EqParam {
                param: "len".into(),
            },
        );
        regs.insert(
            Gpr::R8,
            InvariantReg::Scalar {
                min_u64: 0,
                max_u64: 64,
                mod_align: 1,
            },
        );
        let mut loop_invariants = BTreeMap::new();
        loop_invariants.insert(
            hdr_off,
            LoopInvariant {
                regs,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![SymFact::RegLeParam {
                    reg: Gpr::R8,
                    param: "len".into(),
                }],
                variant: Some(LoopVariant::ParamMinusReg {
                    param: "len".into(),
                    reg: Gpr::R8,
                }),
            },
        );
        ProofMap {
            loop_invariants,
            rodata_offset: None,
        }
    } else if (mode == 3 || mode == 5) && ro_off > 0 && ro_off <= code.len() {
        ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(ro_off),
        }
    } else {
        ProofMap::default()
    };

    let Ok(cert) = kproof_verify::verify(code, &contract, &proof) else {
        return;
    };
    if cert.termination != TerminationStatus::Proven || !host_supports_all(&features) {
        return;
    }

    if mode == 4 || mode == 5 {
        if let Ok(vk) = VerifiedKernel::verify_and_load(code, &contract, &proof) {
            if let Ok(handle) = GenericCtxHandle::new(Arc::new(vk), &contract) {
                let src_bytes = [0x3Fu8; 64];
                let dst_bytes = [0u8; 64];
                let Ok(g_src) = GuardedBuffer::from_bytes(&src_bytes, 64, true) else {
                    return;
                };
                let Ok(mut g_dst) = GuardedBuffer::from_bytes(&dst_bytes, 64, false) else {
                    return;
                };
                let s_src = unsafe { std::slice::from_raw_parts(g_src.as_ptr() as *const f32, 16) };
                let s_dst = unsafe {
                    std::slice::from_raw_parts_mut(g_dst.as_mut_ptr() as *mut f32, 16)
                };
                let mut call = handle.call();
                let _ = call.u64("len", 16);
                if call.ro_slice("src", s_src).is_ok() && call.rw_slice("dst", s_dst).is_ok() {
                    let _ = call.run_void();
                }
            }
        }
    } else if mode != 2 {
        let call = if mode >= 1 {
            WorkerCall::SumU32 {
                data: vec![0x55AA_1234u32; 16],
            }
        } else {
            WorkerCall::Const0
        };
        let _ = unsafe { execute_direct(code, Abi::host(), &call) };
    } else if let Ok(vk) = VerifiedKernel::verify_and_load(code, &contract, &proof) {
        // Mode 2: direct ReadWrite aligned-64 pointer + len=16 guarded call.
        let Ok(mut g_rw) = GuardedBuffer::from_bytes(&[0u8; 64], 64, false) else {
            return;
        };
        unsafe {
            let f: extern "C" fn(*mut u8, u64) -> u64 =
                std::mem::transmute(vk.code_page().code_ptr());
            let _ = f(g_rw.as_mut_ptr(), 16);
        }
    }
});
