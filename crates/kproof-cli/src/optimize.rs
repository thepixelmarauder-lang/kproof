#![deny(unsafe_code)]

use kproof_encode::{encode_kasm, KasmBlock, KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
use crate::baselines::{ref_sum_u32, safe_ref_sum_u32_avx2, safe_ref_sum_u32_avx512};
use kproof_exec::{bench_sum_u32, host_supports_all, GuardedBuffer, WxCodePage};
use kproof_spec::{
    Abi, CandidateArtifact, Contract, CpuFeature, DiagCode, Diagnostic, FpPolicy, Gpr,
    InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, RegionDecl, RegionPerm,
    ReturnDecl, SymFact,
};
use kproof_store::VerifiedStore;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct RepairAttempt {
    pub attempt: usize,
    pub accepted: bool,
    pub diag_code: Option<DiagCode>,
    pub diag_message: Option<String>,
    pub repair_action: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RepairCaseReport {
    pub case_name: String,
    pub converged: bool,
    pub total_attempts: usize,
    pub history: Vec<RepairAttempt>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CandidateBenchResult {
    pub variant_name: String,
    pub accumulators: usize,
    pub unroll_loads: usize,
    pub verified: bool,
    pub reject_code: Option<DiagCode>,
    pub verify_us: f64,
    pub diff_tested: bool,
    pub ns_per_iter: Option<f64>,
    pub gib_s: Option<f64>,
    pub vs_portable: Option<f64>,
    pub vs_llvm_tier: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchReport {
    pub target: String,
    pub workload_size: usize,
    pub total_candidates: usize,
    pub verified_count: usize,
    pub rejected_count: usize,
    pub rust_portable_ns: f64,
    pub rust_llvm_tier_ns: f64,
    pub winner: Option<String>,
    pub winner_cache_key: Option<String>,
    pub candidates: Vec<CandidateBenchResult>,
}

/// Parametric generator for `sum_u32` AVX2 or AVX-512 KASM candidates.
/// `accumulators`: 1, 2, or 4 independent vector accumulators.
/// `unroll_loads`: number of vector loads per loop iteration (`elems_per_load = 4` for AVX2, `8` for AVX-512).
/// `limit_bias`: intentional error injection (`0` = sound, `<0` = unsafe OOB limit!).
pub fn generate_sum_u32_candidate(
    abi: Abi,
    use_avx512: bool,
    accumulators: usize,
    unroll_loads: usize,
    limit_bias: i32,
) -> KasmModule {
    let ptr_reg = abi.arg_regs()[0];
    let len_reg = abi.arg_regs()[1];
    let idx_reg = Gpr::R8;
    let lim_reg = Gpr::R9;
    let width = if use_avx512 {
        KasmVecWidth::W512
    } else {
        KasmVecWidth::W256
    };
    let elems_per_load: usize = if use_avx512 { 8 } else { 4 };
    let bytes_per_load: i32 = (elems_per_load * 4) as i32;
    let step_elems: usize = elems_per_load * unroll_loads;
    let delta: i32 = (step_elems as i32 - 1 + limit_bias).max(0);
    let min_guard: i32 = (step_elems as i32 + limit_bias).max(1);

    let features = if use_avx512 {
        vec![CpuFeature::Avx2, CpuFeature::Avx512F]
    } else {
        vec![CpuFeature::Avx2]
    };

    let name = format!(
        "sum_u32_{}_{}acc_{}x{}",
        if use_avx512 { "avx512" } else { "avx2" },
        accumulators,
        unroll_loads,
        if limit_bias != 0 { "_badlim" } else { "" }
    );

    let contract = Contract {
        name,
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
                    max_u64: 1 << 30,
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
    };

    // Volatile accumulators: 0..accumulators; volatile load temps: [4, 5] (AVX2) or [16..19] (AVX-512)
    let tmp_regs: Vec<u8> = if use_avx512 {
        vec![16, 17, 18, 19]
    } else {
        vec![4, 5]
    };
    let acc_regs: Vec<u8> = (0..accumulators as u8).collect();

    let mut entry_insns = vec![
        KasmInsn::XorZero { reg: Gpr::Rax },
        KasmInsn::XorZero { reg: idx_reg },
        KasmInsn::CmpImm64 {
            lhs: len_reg,
            imm: min_guard,
        },
        KasmInsn::Jcc {
            cond: KasmCond::B,
            target: "tail_hdr".into(),
        },
    ];
    for &acc in &acc_regs {
        entry_insns.push(KasmInsn::VecZero { width, dst: acc });
    }
    entry_insns.push(KasmInsn::Lea64 {
        dst: lim_reg,
        mem: KasmMem {
            base: len_reg,
            index: None,
            disp: -delta,
        },
    });

    let mut vec_inv_regs = BTreeMap::new();
    vec_inv_regs.insert(
        ptr_reg,
        InvariantReg::PtrConst {
            region: "r0".into(),
            offset_bytes: 0,
        },
    );
    vec_inv_regs.insert(
        len_reg,
        InvariantReg::EqParam {
            param: "len".into(),
        },
    );
    vec_inv_regs.insert(
        idx_reg,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );
    vec_inv_regs.insert(
        lim_reg,
        InvariantReg::EqParamSub {
            param: "len".into(),
            delta: delta as u64,
        },
    );

    let mut vec_insns = vec![
        KasmInsn::Cmp64 {
            lhs: idx_reg,
            rhs: lim_reg,
        },
        KasmInsn::Jcc {
            cond: KasmCond::Ae,
            target: "reduce".into(),
        },
    ];
    for k in 0..unroll_loads {
        let acc = acc_regs[k % acc_regs.len()];
        let tmp = tmp_regs[k % tmp_regs.len()];
        vec_insns.push(KasmInsn::VpmovzxdqLoad {
            width,
            dst: tmp,
            mem: KasmMem {
                base: ptr_reg,
                index: Some((idx_reg, 4)),
                disp: (k as i32) * bytes_per_load,
            },
        });
        vec_insns.push(KasmInsn::Vpaddq {
            width,
            dst: acc,
            src1: acc,
            src2: tmp,
        });
    }
    vec_insns.push(KasmInsn::AddImm64 {
        dst: idx_reg,
        imm: step_elems as i32,
    });
    vec_insns.push(KasmInsn::Jmp {
        target: "vec_hdr".into(),
    });

    let mut reduce_insns = Vec::new();
    if accumulators == 4 {
        reduce_insns.push(KasmInsn::Vpaddq {
            width,
            dst: 0,
            src1: 0,
            src2: 1,
        });
        reduce_insns.push(KasmInsn::Vpaddq {
            width,
            dst: 2,
            src1: 2,
            src2: 3,
        });
        reduce_insns.push(KasmInsn::Vpaddq {
            width,
            dst: 0,
            src1: 0,
            src2: 2,
        });
    } else if accumulators == 2 {
        reduce_insns.push(KasmInsn::Vpaddq {
            width,
            dst: 0,
            src1: 0,
            src2: 1,
        });
    }
    if use_avx512 {
        reduce_insns.push(KasmInsn::Vextracti64x4 {
            dst: 1,
            src: 0,
            imm: 1,
        });
        reduce_insns.push(KasmInsn::Vpaddq {
            width: KasmVecWidth::W256,
            dst: 0,
            src1: 0,
            src2: 1,
        });
    }
    reduce_insns.push(KasmInsn::Vextracti128 {
        dst: 1,
        src: 0,
        imm: 1,
    });
    reduce_insns.push(KasmInsn::Vpaddq {
        width: KasmVecWidth::W128,
        dst: 0,
        src1: 0,
        src2: 1,
    });
    reduce_insns.push(KasmInsn::Vpsrldq {
        width: KasmVecWidth::W128,
        dst: 1,
        src: 0,
        imm: 8,
    });
    reduce_insns.push(KasmInsn::Vpaddq {
        width: KasmVecWidth::W128,
        dst: 0,
        src1: 0,
        src2: 1,
    });
    reduce_insns.push(KasmInsn::VmovqToGpr {
        dst: Gpr::Rax,
        src: 0,
    });
    reduce_insns.push(KasmInsn::Vzeroupper);

    let mut tail_inv_regs = BTreeMap::new();
    tail_inv_regs.insert(
        Gpr::Rax,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );
    tail_inv_regs.insert(
        ptr_reg,
        InvariantReg::PtrConst {
            region: "r0".into(),
            offset_bytes: 0,
        },
    );
    tail_inv_regs.insert(
        len_reg,
        InvariantReg::EqParam {
            param: "len".into(),
        },
    );
    tail_inv_regs.insert(
        idx_reg,
        InvariantReg::Scalar {
            min_u64: 0,
            max_u64: u64::MAX,
            mod_align: 1,
        },
    );

    KasmModule {
        contract,
        blocks: vec![
            KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: entry_insns,
            },
            KasmBlock {
                label: "vec_hdr".into(),
                invariant: Some(LoopInvariant {
                    regs: vec_inv_regs,
                    vec_regs: acc_regs,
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
                insns: vec_insns,
            },
            KasmBlock {
                label: "reduce".into(),
                invariant: None,
                insns: reduce_insns,
            },
            KasmBlock {
                label: "tail_hdr".into(),
                invariant: Some(LoopInvariant {
                    regs: tail_inv_regs,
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
                        dst: Gpr::R10,
                        mem: KasmMem {
                            base: ptr_reg,
                            index: Some((idx_reg, 4)),
                            disp: 0,
                        },
                    },
                    KasmInsn::Add64 {
                        dst: Gpr::Rax,
                        src: Gpr::R10,
                    },
                    KasmInsn::AddImm64 {
                        dst: idx_reg,
                        imm: 1,
                    },
                    KasmInsn::Jmp {
                        target: "tail_hdr".into(),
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

/// Apply one deterministic diagnostic-guided repair to `module` based on `kproof-verify`'s JSON error.
fn apply_diagnostic_repair(module: &mut KasmModule, diag: &Diagnostic) -> Option<String> {
    match diag.code {
        DiagCode::MissingCpuFeature => {
            // Parse missing feature from diagnostic message and declare it in contract.required_features
            let candidates = [
                ("AVX-512VL", CpuFeature::Avx512Vl),
                ("AVX-512BW", CpuFeature::Avx512Bw),
                ("AVX-512DQ", CpuFeature::Avx512Dq),
                ("AVX-512F", CpuFeature::Avx512F),
                ("AVX2", CpuFeature::Avx2),
                ("FMA", CpuFeature::Fma),
                ("F16C", CpuFeature::F16c),
                ("BMI1", CpuFeature::Bmi1),
                ("LZCNT", CpuFeature::Lzcnt),
                ("POPCNT", CpuFeature::Popcnt),
            ];
            for (tag, feat) in candidates {
                if diag.message.contains(tag) && !module.contract.required_features.contains(&feat)
                {
                    module.contract.required_features.push(feat);
                    return Some(format!("added CpuFeature::{feat:?} to contract.required_features"));
                }
            }
            None
        }
        DiagCode::OutOfBoundsAccess => {
            // Parse exact byte overrun from `exceeds proven upper bound by N byte(s)`
            let marker = "exceeds proven upper bound by ";
            let extra_bytes: u64 = diag
                .message
                .split(marker)
                .nth(1)
                .and_then(|rest| rest.split(' ').next())
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(4);
            let elem_size = module
                .contract
                .regions
                .first()
                .map(|r| r.elem_size)
                .unwrap_or(4);
            let extra_elems = extra_bytes.div_ceil(elem_size) as i32;

            // Tighten pre-loop guard `cmp len, K`, limit `lea r9, [len - delta]`, and invariant `EqParamSub.delta`
            for blk in &mut module.blocks {
                if let Some(inv) = &mut blk.invariant {
                    for ireg in inv.regs.values_mut() {
                        if let InvariantReg::EqParamSub { delta, .. } = ireg {
                            *delta += extra_elems as u64;
                        }
                    }
                }
                for insn in &mut blk.insns {
                    match insn {
                        KasmInsn::CmpImm64 { imm, .. } if *imm > 0 => *imm += extra_elems,
                        KasmInsn::Lea64 { mem, .. } if mem.disp < 0 => mem.disp -= extra_elems,
                        _ => {}
                    }
                }
            }
            Some(format!(
                "tightened loop limit and EqParamSub delta by +{extra_elems} elements ({extra_bytes} bytes)"
            ))
        }
        DiagCode::CalleeSavedClobber => {
            // Remap Win64 callee-saved vector reg `vec6..vec15` -> volatile `vec2`
            if let Some(act) = &diag.actual {
                if let Some(bad_idx) = act
                    .strip_prefix("vec")
                    .and_then(|n| n.parse::<u8>().ok())
                {
                    let replacement = 2u8;
                    for blk in &mut module.blocks {
                        if let Some(inv) = &mut blk.invariant {
                            for v in &mut inv.vec_regs {
                                if *v == bad_idx {
                                    *v = replacement;
                                }
                            }
                        }
                        for insn in &mut blk.insns {
                            remap_vec_reg(insn, bad_idx, replacement);
                        }
                    }
                    return Some(format!(
                        "remapped callee-saved vec{bad_idx} -> volatile vec{replacement}"
                    ));
                }
            }
            None
        }
        DiagCode::UnbalancedStack => {
            // Find pushed registers in `entry` and emit reverse `Pop64` right before `Ret`
            let mut pushed = Vec::new();
            for blk in &module.blocks {
                for insn in &blk.insns {
                    if let KasmInsn::Push64 { reg } = insn {
                        pushed.push(*reg);
                    }
                }
            }
            if pushed.is_empty() {
                return None;
            }
            for blk in &mut module.blocks {
                if let Some(pos) = blk.insns.iter().position(|i| matches!(i, KasmInsn::Ret)) {
                    for (idx, &r) in pushed.iter().rev().enumerate() {
                        blk.insns.insert(pos + idx, KasmInsn::Pop64 { reg: r });
                    }
                    return Some(format!(
                        "inserted matching reverse epilogue Pop64 for {:?}",
                        pushed
                    ));
                }
            }
            None
        }
        _ => None,
    }
}

fn remap_vec_reg(insn: &mut KasmInsn, from: u8, to: u8) {
    let swap = |r: &mut u8| {
        if *r == from {
            *r = to;
        }
    };
    match insn {
        KasmInsn::VecZero { dst, .. }
        | KasmInsn::VmovupsLoad { dst, .. }
        | KasmInsn::VmovssLoad { dst, .. }
        | KasmInsn::VbroadcastssMem { dst, .. }
        | KasmInsn::VpmovzxdqLoad { dst, .. }
        | KasmInsn::VmovdFromGpr { dst, .. } => swap(dst),
        KasmInsn::VmovupsStore { src, .. }
        | KasmInsn::VmovdquStore { src, .. }
        | KasmInsn::VmovssStore { src, .. }
        | KasmInsn::VmovqToGpr { src, .. }
        | KasmInsn::Vmovmskps { src, .. } => swap(src),
        KasmInsn::Vpaddq {
            dst, src1, src2, ..
        }
        | KasmInsn::Vpand {
            dst, src1, src2, ..
        }
        | KasmInsn::Vaddps {
            dst, src1, src2, ..
        }
        | KasmInsn::Vaddss { dst, src1, src2 }
        | KasmInsn::Vmulps {
            dst, src1, src2, ..
        }
        | KasmInsn::Vmulss { dst, src1, src2 }
        | KasmInsn::Vandps {
            dst, src1, src2, ..
        }
        | KasmInsn::Vmovhlps { dst, src1, src2 }
        | KasmInsn::VcmppsReg {
            dst, src1, src2, ..
        } => {
            swap(dst);
            swap(src1);
            swap(src2);
        }
        KasmInsn::Vextracti128 { dst, src, .. }
        | KasmInsn::Vextracti64x4 { dst, src, .. }
        | KasmInsn::Vextractf128 { dst, src, .. }
        | KasmInsn::Vextractf32x8 { dst, src, .. }
        | KasmInsn::Vpsrldq { dst, src, .. }
        | KasmInsn::Vmovshdup { dst, src, .. }
        | KasmInsn::VpbroadcastbReg { dst, src, .. } => {
            swap(dst);
            swap(src);
        }
        KasmInsn::Vfmadd231psMem { dst, src1, .. }
        | KasmInsn::Vfmadd231ssMem { dst, src1, .. }
        | KasmInsn::VcmppsMem { dst, src1, .. } => {
            swap(dst);
            swap(src1);
        }
        _ => {}
    }
}

fn repair_loop(case_name: &str, mut module: KasmModule, max_attempts: usize) -> RepairCaseReport {
    let mut history = Vec::new();
    for attempt in 1..=max_attempts {
        let (bytes, proof) = encode_kasm(&module).expect("repair candidate encodes");
        match kproof_verify::verify(&bytes, &module.contract, &proof) {
            Ok(_) => {
                history.push(RepairAttempt {
                    attempt,
                    accepted: true,
                    diag_code: None,
                    diag_message: None,
                    repair_action: None,
                });
                return RepairCaseReport {
                    case_name: case_name.into(),
                    converged: true,
                    total_attempts: attempt,
                    history,
                };
            }
            Err(diag) => {
                let action = apply_diagnostic_repair(&mut module, &diag);
                let stop = action.is_none();
                history.push(RepairAttempt {
                    attempt,
                    accepted: false,
                    diag_code: Some(diag.code),
                    diag_message: Some(diag.message.clone()),
                    repair_action: action,
                });
                if stop {
                    break;
                }
            }
        }
    }
    RepairCaseReport {
        case_name: case_name.into(),
        converged: false,
        total_attempts: history.len(),
        history,
    }
}

/// Demonstrate closed-loop verifier-guided repair across 4 distinct fault classes.
pub fn run_repair_demo() -> Vec<RepairCaseReport> {
    let abi = Abi::host();
    let mut reports = Vec::new();

    // Case 1: Off-by-3-element (12-byte) OOB loop guard in AVX2 `sum_u32`
    {
        let broken = generate_sum_u32_candidate(abi, false, 4, 4, -3);
        reports.push(repair_loop("01_oob_avx2_loop_limit", broken, 4));
    }

    // Case 2: Missing `CpuFeature::Avx2` declaration
    {
        let mut broken = generate_sum_u32_candidate(abi, false, 2, 4, 0);
        broken.contract.required_features.clear();
        reports.push(repair_loop("02_missing_avx2_feature", broken, 4));
    }

    // Case 3: Win64 callee-saved `ymm6` clobber
    {
        let broken = KasmModule {
            contract: Contract {
                name: "broken_xmm6".into(),
                abi: Abi::Win64,
                required_features: vec![CpuFeature::Avx2],
                fp_policy: FpPolicy::ExactBits,
                params: vec![],
                regions: vec![],
                returns: ReturnDecl::Scalar { bits: 64 },
                max_bytes: 256,
            },
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::VecZero {
                        width: KasmVecWidth::W256,
                        dst: 6, // Win64 callee-saved!
                    },
                    KasmInsn::VmovqToGpr {
                        dst: Gpr::Rax,
                        src: 6,
                    },
                    KasmInsn::Vzeroupper,
                    KasmInsn::Ret,
                ],
            }],
        };
        reports.push(repair_loop("03_win64_callee_saved_ymm6", broken, 4));
    }

    // Case 4: Unbalanced prologue `push rbx` missing epilogue `pop rbx`
    {
        let broken = KasmModule {
            contract: Contract {
                name: "broken_push".into(),
                abi,
                required_features: vec![],
                fp_policy: FpPolicy::ExactBits,
                params: vec![],
                regions: vec![],
                returns: ReturnDecl::Scalar { bits: 64 },
                max_bytes: 256,
            },
            blocks: vec![KasmBlock {
                label: "entry".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::Push64 { reg: Gpr::Rbx },
                    KasmInsn::MovImm32 {
                        dst: Gpr::Rbx,
                        imm: 42,
                    },
                    KasmInsn::Mov64 {
                        dst: Gpr::Rax,
                        src: Gpr::Rbx,
                    },
                    KasmInsn::Ret,
                ],
            }],
        };
        reports.push(repair_loop("04_unbalanced_prologue_push", broken, 4));
    }

    reports
}

/// Automated candidate synthesis, verification, differential testing, bare-metal racing, and
/// winner archival in `VerifiedStore`.
pub fn run_variant_search(
    target: &str,
    size: usize,
    iters: usize,
    cache_dir: &Path,
) -> Result<SearchReport, String> {
    if iters == 0 {
        return Err("--iters must be >= 1".into());
    }
    if size > 64 * 1024 * 1024 {
        return Err(format!(
            "--size ({size}) exceeds safety cap of 67,108,864 u32 elements (256 MiB)"
        ));
    }
    let abi = Abi::host();
    let use_avx512 = match target {
        "sum_u32_avx2" => false,
        "sum_u32_avx512" => true,
        _ => {
            return Err(format!(
                "unsupported search target '{target}' (use sum_u32_avx2 or sum_u32_avx512)"
            ))
        }
    };
    let required = if use_avx512 {
        vec![CpuFeature::Avx2, CpuFeature::Avx512F]
    } else {
        vec![CpuFeature::Avx2]
    };
    if !host_supports_all(&required) {
        return Err(format!("host CPU lacks {required:?}"));
    }

    let store = VerifiedStore::open(cache_dir).map_err(|e| e.to_string())?;
    let mut rng = StdRng::seed_from_u64(0x900d_f00d);
    let data: Vec<u32> = (0..size).map(|_| rng.gen::<u32>()).collect();
    let guarded = GuardedBuffer::from_u32_slice(&data, true).map_err(|e| e.to_string())?;
    let want_sum = ref_sum_u32(&data);

    let reps = if size <= 1024 {
        iters * 250
    } else if size <= 65536 {
        iters * 25
    } else {
        iters
    };

    // Measure fair Rust baselines once on the exact same buffer
    let t_p = Instant::now();
    let mut sp = 0u64;
    for _ in 0..reps {
        sp = sp.wrapping_add(ref_sum_u32(black_box(&data)));
    }
    black_box(sp);
    let rust_portable_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;

    let t_t = Instant::now();
    let mut st = 0u64;
    for _ in 0..reps {
        st = st.wrapping_add(if use_avx512 {
            safe_ref_sum_u32_avx512(black_box(&data))
        } else {
            safe_ref_sum_u32_avx2(black_box(&data))
        });
    }
    black_box(st);
    let rust_llvm_tier_ns = t_t.elapsed().as_nanos() as f64 / reps as f64;

    // Parametric candidate grid (includes 1 deliberately unsound OOB mutant to verify gating!)
    let grid: Vec<(usize, usize, i32)> = if use_avx512 {
        vec![
            (1, 1, 0),
            (1, 2, 0),
            (2, 2, 0),
            (2, 4, 0),
            (4, 4, 0),
            (4, 8, 0),
            (4, 4, -2), // deliberate unsound mutant -> must be rejected by Bouncer!
        ]
    } else {
        vec![
            (1, 2, 0),
            (1, 4, 0),
            (2, 2, 0),
            (2, 4, 0),
            (4, 4, 0),
            (4, 8, 0),
            (4, 4, -2), // deliberate unsound mutant -> must be rejected by Bouncer!
        ]
    };

    let edge_lens = [0usize, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 257];
    let mut results = Vec::new();
    let mut verified_count = 0usize;
    let mut rejected_count = 0usize;
    let mut best: Option<(f64, String, CandidateArtifact, kproof_spec::VerificationCertificate)> = None;

    for (acc, unroll, bias) in grid {
        let module = generate_sum_u32_candidate(abi, use_avx512, acc, unroll, bias);
        let vname = module.contract.name.clone();
        let (bytes, proof) = encode_kasm(&module).map_err(|e| e.to_string())?;

        let t_v = Instant::now();
        let ver_res = kproof_verify::verify(&bytes, &module.contract, &proof);
        let verify_us = t_v.elapsed().as_nanos() as f64 / 1000.0;

        match ver_res {
            Err(diag) => {
                rejected_count += 1;
                results.push(CandidateBenchResult {
                    variant_name: vname,
                    accumulators: acc,
                    unroll_loads: unroll,
                    verified: false,
                    reject_code: Some(diag.code),
                    verify_us,
                    diff_tested: false,
                    ns_per_iter: None,
                    gib_s: None,
                    vs_portable: None,
                    vs_llvm_tier: None,
                });
            }
            Ok(cert) => {
                if cert.termination != kproof_spec::TerminationStatus::Proven {
                    rejected_count += 1;
                    results.push(CandidateBenchResult {
                        variant_name: vname,
                        accumulators: acc,
                        unroll_loads: unroll,
                        verified: false,
                        reject_code: None,
                        verify_us,
                        diff_tested: false,
                        ns_per_iter: None,
                        gib_s: None,
                        vs_portable: None,
                        vs_llvm_tier: None,
                    });
                    continue;
                }
                verified_count += 1;
                #[allow(unsafe_code)]
                let page = unsafe { WxCodePage::load(&bytes) }.map_err(|e| e.to_string())?;
                // Edge-case differential check on GuardedBuffers before benchmarking
                for &el in &edge_lens {
                    let edge_data: Vec<u32> = (0..el).map(|i| (i as u32) * 19 + 7).collect();
                    let eg = GuardedBuffer::from_u32_slice(&edge_data, true)
                        .map_err(|e| e.to_string())?;
                    #[allow(unsafe_code)]
                    let (got, _) = unsafe { bench_sum_u32(&page, abi, &eg, el, 1) };
                    if got != ref_sum_u32(&edge_data) {
                        return Err(format!("differential mismatch on {vname} len={el}"));
                    }
                }
                #[allow(unsafe_code)]
                let (got_main, ns) = unsafe { bench_sum_u32(&page, abi, &guarded, size, reps) };
                if got_main != want_sum {
                    return Err(format!("main buffer mismatch on {vname}"));
                }
                let bytes_proc = (size * 4) as f64;
                let gib_s = (bytes_proc / (1024.0 * 1024.0 * 1024.0)) / (ns * 1e-9);
                let vs_p = rust_portable_ns / ns;
                let vs_t = rust_llvm_tier_ns / ns;

                if best.as_ref().map_or(true, |(b_ns, _, _, _)| ns < *b_ns) {
                    let art = CandidateArtifact::from_bytes(module.contract.clone(), &bytes, proof);
                    best = Some((ns, vname.clone(), art, cert));
                }

                results.push(CandidateBenchResult {
                    variant_name: vname,
                    accumulators: acc,
                    unroll_loads: unroll,
                    verified: true,
                    reject_code: None,
                    verify_us,
                    diff_tested: true,
                    ns_per_iter: Some(ns),
                    gib_s: Some(gib_s),
                    vs_portable: Some(vs_p),
                    vs_llvm_tier: Some(vs_t),
                });
            }
        }
    }

    let (winner, winner_cache_key) = if let Some((_, wname, art, cert)) = best {
        store.put(&art, &cert).map_err(|e| e.to_string())?;
        (Some(wname), Some(cert.cache_key))
    } else {
        (None, None)
    };

    Ok(SearchReport {
        target: target.into(),
        workload_size: size,
        total_candidates: results.len(),
        verified_count,
        rejected_count,
        rust_portable_ns,
        rust_llvm_tier_ns,
        winner,
        winner_cache_key,
        candidates: results,
    })
}
