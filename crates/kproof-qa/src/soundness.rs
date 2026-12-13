#![deny(unsafe_code)]

use kproof_encode::{encode_kasm, KasmBlock, KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
use kproof_exec::{call_2, execute_direct, host_supports_all, GuardedBuffer, WorkerCall, WxCodePage};
use kproof_spec::{
    Abi, Contract, CpuFeature, FpPolicy, Gpr, InvariantReg, LoopInvariant, LoopVariant, ParamDecl,
    ParamKind, RegionDecl, RegionPerm, ReturnDecl, SymFact,
};
use kproof_verify::domain::AbsVal;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct SoundnessReport {
    pub iterations: usize,
    pub seed: u64,
    pub accepted_programs: usize,
    pub rejected_programs: usize,
    pub concrete_executions: usize,
    pub soundness_violations: Vec<SoundnessViolation>,
    pub mem_loop_mutants: usize,
    pub mem_loop_accepted: usize,
    pub mem_loop_rejected: usize,
    pub mem_loop_guarded_execs: usize,
    pub mem_loop_crashes: usize,
    pub raw_byte_chaos_cases: usize,
    pub raw_byte_chaos_rejected: usize,
    pub raw_byte_chaos_accepted: usize,
    pub raw_byte_chaos_crashes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SoundnessViolation {
    pub iteration: usize,
    pub abi: Abi,
    pub disasm: Vec<(usize, String)>,
    pub inputs: [u64; 4],
    pub claimed_min: u64,
    pub claimed_max: u64,
    pub actual_cpu_rax: u64,
}

fn rand_range(rng: &mut StdRng) -> (u64, u64) {
    match rng.gen_range(0..5) {
        0 => {
            let a = rng.gen_range(0..=1000u64);
            let b = a + rng.gen_range(0..=1000u64);
            (a, b)
        }
        1 => {
            let a = rng.gen_range(0..=u32::MAX as u64);
            let b = a.saturating_add(rng.gen_range(0..=1_000_000u64));
            (a, b)
        }
        2 => (0, u32::MAX as u64),
        3 => {
            let v = rng.gen::<u64>();
            (v, v)
        }
        _ => (0, u64::MAX),
    }
}

fn pick_concrete(rng: &mut StdRng, min: u64, max: u64, trial: usize) -> u64 {
    match trial {
        0 => min,
        1 => max,
        2 => min.saturating_add((max - min) / 2),
        _ => {
            if min == max {
                min
            } else {
                rng.gen_range(min..=max)
            }
        }
    }
}

/// Build a parameterized scalar or SIMD memory-loop mutant (ReadOnly loads, ReadWrite stores,
/// aligned `vmovntps` + `sfence` streaming stores, or AVX-512 `vpcompressd` masked stores) to
/// stress-test `kproof-verify`'s memory-bounds and loop-invariant soundness against hardware
/// `PAGE_NOACCESS` guard pages. Returns `(module, is_rw, align_bytes)`.
fn build_mem_loop_mutant(rng: &mut StdRng, abi: Abi) -> (KasmModule, bool, usize) {
    let ptr_reg = abi.arg_regs()[0];
    let len_reg = abi.arg_regs()[1];
    let idx_reg = Gpr::R8;
    let lim_reg = Gpr::R9;

    // Pick random loop parameters — most combinations are UNSOUND (OOB, wrong step, or missing sfence),
    // and only mathematically safe combinations should be accepted by `kproof-verify`!
    let host_avx2 = host_supports_all(&[CpuFeature::Avx2]);
    let host_avx512 = host_supports_all(&[
        CpuFeature::Avx2,
        CpuFeature::Avx512F,
        CpuFeature::Avx512Vl,
    ]);
    // Modes: 0=RO scalar/AVX2 load, 1=RW scalar/AVX2 store, 2=RW vmovntps+sfence (align=64), 3=RW vpcompressd
    let mut_mode = match rng.gen_range(0..10) {
        0..=4 => 0,
        5..=7 => 1,
        8 if host_avx2 => 2,
        9 if host_avx512 => 3,
        _ => 0,
    };
    let is_rw = mut_mode != 0;
    let use_simd = match mut_mode {
        2 | 3 => true,
        _ => rng.gen_bool(0.55) && host_avx2,
    };
    let align_bytes: usize = if mut_mode == 2 { 64 } else { 1 };
    let min_guard: i32 = [0, 1, 2, 4, 8, 12, 16, 32][rng.gen_range(0..8)];
    let limit_delta: i32 = [0, 1, 2, 3, 4, 7, 8, 15, 16][rng.gen_range(0..9)];
    let load_disp: i32 = if mut_mode == 2 {
        [0, 32, 64, -4, 4][rng.gen_range(0..5)]
    } else {
        [-4, 0, 4, 8, 12, 16, 28, 32, 48, 64][rng.gen_range(0..10)]
    };
    let step: i32 = if mut_mode == 2 {
        [0, 4, 8, 16][rng.gen_range(0..4)]
    } else {
        [0, 1, 2, 4, 8, 16][rng.gen_range(0..6)]
    };
    let guard_cond = [KasmCond::Ae, KasmCond::A, KasmCond::B, KasmCond::E][rng.gen_range(0..4)];

    let mut features = vec![];
    if mut_mode == 3 {
        features.extend([CpuFeature::Avx2, CpuFeature::Avx512F, CpuFeature::Avx512Vl]);
    } else if use_simd {
        features.push(CpuFeature::Avx2);
    }

    let contract = Contract {
        name: "mem_fuzz".into(),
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
                    max_u64: 1 << 28,
                },
            },
        ],
        regions: vec![RegionDecl {
            id: "r0".into(),
            perm: if is_rw {
                RegionPerm::ReadWrite
            } else {
                RegionPerm::ReadOnly
            },
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec![],
            align_bytes: align_bytes as u64,
        }],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 1024,
    };

    let idx_mod_align: u64 = if mut_mode == 2 { 8 } else { 1 };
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
            mod_align: idx_mod_align,
        },
    );
    inv_regs.insert(
        lim_reg,
        InvariantReg::EqParamSub {
            param: "len".into(),
            delta: limit_delta as u64,
        },
    );

    let mut entry_insns = vec![
        KasmInsn::XorZero { reg: Gpr::Rax },
        KasmInsn::XorZero { reg: idx_reg },
        KasmInsn::CmpImm64 {
            lhs: len_reg,
            imm: min_guard,
        },
        KasmInsn::Jcc {
            cond: KasmCond::B,
            target: "done".into(),
        },
        KasmInsn::Lea64 {
            dst: lim_reg,
            mem: KasmMem {
                base: len_reg,
                index: None,
                disp: -limit_delta,
            },
        },
    ];
    if mut_mode == 3 {
        entry_insns.push(KasmInsn::VecZero {
            width: KasmVecWidth::W256,
            dst: 0,
        });
        // Initialize opmask k1 via `vpcmpeqd k1, ymm0, ymm0`
        entry_insns.push(KasmInsn::VpcmpeqdMaskReg {
            width: KasmVecWidth::W256,
            dst_k: 1,
            merge_k: None,
            src1: 0,
            src2: 0,
        });
    } else if use_simd {
        entry_insns.push(KasmInsn::VecZero {
            width: KasmVecWidth::W256,
            dst: 0,
        });
    }

    let access_mem = KasmMem {
        base: ptr_reg,
        index: Some((idx_reg, 4)),
        disp: load_disp,
    };

    let mut loop_insns = vec![
        KasmInsn::Cmp64 {
            lhs: idx_reg,
            rhs: lim_reg,
        },
        KasmInsn::Jcc {
            cond: guard_cond,
            target: "done".into(),
        },
    ];
    let emit_sfence = mut_mode == 2 && rng.gen_bool(0.75);
    match mut_mode {
        0 => {
            if use_simd {
                // Test either 16B (`vpmovzxdq ymm`) or 32B (`vmovups ymm`) SIMD load!
                if rng.gen_bool(0.5) {
                    loop_insns.push(KasmInsn::VpmovzxdqLoad {
                        width: KasmVecWidth::W256,
                        dst: 1,
                        mem: access_mem,
                    });
                } else {
                    loop_insns.push(KasmInsn::VmovupsLoad {
                        width: KasmVecWidth::W256,
                        dst: 1,
                        mem: access_mem,
                    });
                }
                loop_insns.push(KasmInsn::Vpaddq {
                    width: KasmVecWidth::W256,
                    dst: 0,
                    src1: 0,
                    src2: 1,
                });
            } else {
                loop_insns.push(KasmInsn::LoadU32 {
                    dst: Gpr::R10,
                    mem: access_mem,
                });
                loop_insns.push(KasmInsn::Add64 {
                    dst: Gpr::Rax,
                    src: Gpr::R10,
                });
            }
        }
        1 => {
            if use_simd {
                loop_insns.push(KasmInsn::VmovupsStore {
                    width: KasmVecWidth::W256,
                    mem: access_mem,
                    src: 0,
                });
            } else {
                loop_insns.push(KasmInsn::StoreU32 {
                    mem: access_mem,
                    src: Gpr::Rax,
                });
            }
        }
        2 => {
            loop_insns.push(KasmInsn::VmovntpsStore {
                width: KasmVecWidth::W256,
                mem: access_mem,
                src: 0,
            });
        }
        _ => {
            loop_insns.push(KasmInsn::VpcompressdMem {
                width: KasmVecWidth::W256,
                mem: access_mem,
                mask_k: 1,
                src: 0,
            });
        }
    }
    loop_insns.push(KasmInsn::AddImm64 {
        dst: idx_reg,
        imm: step,
    });
    loop_insns.push(KasmInsn::Jmp {
        target: "loop_hdr".into(),
    });

    let mut done_insns = Vec::new();
    if emit_sfence {
        done_insns.push(KasmInsn::Sfence);
    }
    if use_simd {
        done_insns.push(KasmInsn::Vzeroupper);
    }
    done_insns.push(KasmInsn::Ret);

    (
        KasmModule {
            contract,
            blocks: vec![
                KasmBlock {
                    label: "entry".into(),
                    invariant: None,
                    insns: entry_insns,
                },
                KasmBlock {
                    label: "loop_hdr".into(),
                    invariant: Some(LoopInvariant {
                        regs: inv_regs,
                        vec_regs: if use_simd { vec![0] } else { vec![] },
                        mask_regs: if mut_mode == 3 { vec![1] } else { vec![] },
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
                    insns: loop_insns,
                },
                KasmBlock {
                    label: "done".into(),
                    invariant: None,
                    insns: done_insns,
                },
            ],
        },
        is_rw,
        align_bytes,
    )
}

/// Differentially fuzz `kproof-verify`:
///  1. Scalar & branching x86-64 transfer functions against bare-metal Ryzen 7700X execution.
///  2. Memory-loop & SIMD bounds/invariant mutation fuzzer running every accepted mutant on
///     `GuardedBuffer`s across critical edge lengths `0..=65`.
pub fn run_soundness_fuzzer(iterations: usize, seed: u64) -> SoundnessReport {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut accepted_programs = 0usize;
    let mut rejected_programs = 0usize;
    let mut concrete_executions = 0usize;
    let mut violations = Vec::new();

    for iter in 0..iterations {
        let abi = if iter % 2 == 0 {
            Abi::Win64
        } else {
            Abi::SysV64
        };
        let args = abi.arg_regs();
        let regs_pool = [args[0], args[1], args[2], args[3], Gpr::Rax, Gpr::R10, Gpr::R11];
        let ranges = [
            rand_range(&mut rng),
            rand_range(&mut rng),
            rand_range(&mut rng),
            rand_range(&mut rng),
        ];

        let contract = Contract {
            name: format!("fuzz_{iter}"),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: (0..4)
                .map(|i| ParamDecl {
                    name: format!("p{i}"),
                    kind: ParamKind::Scalar {
                        bits: 64,
                        min_u64: ranges[i].0,
                        max_u64: ranges[i].1,
                    },
                })
                .collect(),
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 1024,
        };

        let mut insns = vec![
            KasmInsn::Mov64 {
                dst: Gpr::Rax,
                src: args[0],
            },
            KasmInsn::Mov64 {
                dst: Gpr::R10,
                src: args[1],
            },
            KasmInsn::Mov64 {
                dst: Gpr::R11,
                src: args[2],
            },
        ];

        let count = rng.gen_range(2..=9);
        let mut has_branch = false;
        for _ in 0..count {
            let dst = regs_pool[rng.gen_range(0..regs_pool.len())];
            let src = regs_pool[rng.gen_range(0..regs_pool.len())];
            let insn = match rng.gen_range(0..36) {
                0 => KasmInsn::Mov64 { dst, src },
                1 => KasmInsn::Mov32 { dst, src },
                2 => KasmInsn::MovImm64 {
                    dst,
                    imm: rng.gen_range(-500..=500),
                },
                3 => KasmInsn::MovImm32 {
                    dst,
                    imm: rng.gen::<u32>(),
                },
                4 => KasmInsn::XorZero { reg: dst },
                5 => KasmInsn::Add64 { dst, src },
                6 => KasmInsn::AddImm64 {
                    dst,
                    imm: rng.gen_range(-64..=64),
                },
                7 => KasmInsn::Add32 { dst, src },
                8 => KasmInsn::AddImm32 {
                    dst,
                    imm: rng.gen_range(-64..=64),
                },
                9 => KasmInsn::Sub64 { dst, src },
                10 => KasmInsn::SubImm64 {
                    dst,
                    imm: rng.gen_range(-64..=64),
                },
                11 => KasmInsn::Sub32 { dst, src },
                12 => KasmInsn::SubImm32 {
                    dst,
                    imm: rng.gen_range(-64..=64),
                },
                13 => KasmInsn::Adc64 { dst, src },
                14 => KasmInsn::Sbb64 { dst, src },
                15 => KasmInsn::And64 { dst, src },
                16 => KasmInsn::AndImm64 {
                    dst,
                    imm: rng.gen_range(0..=0xfff),
                },
                17 => KasmInsn::Or64 { dst, src },
                18 => KasmInsn::Xor64 { dst, src },
                19 => KasmInsn::Imul64 { dst, src },
                20 => KasmInsn::ImulImm64 {
                    dst,
                    src,
                    imm: rng.gen_range(-16..=16),
                },
                21 => KasmInsn::ShlImm64 {
                    dst,
                    count: rng.gen_range(0..=70),
                },
                22 => KasmInsn::ShrImm64 {
                    dst,
                    count: rng.gen_range(0..=70),
                },
                23 => KasmInsn::SarImm64 {
                    dst,
                    count: rng.gen_range(0..=70),
                },
                24 => KasmInsn::RolImm64 {
                    dst,
                    count: rng.gen_range(0..=70),
                },
                25 => KasmInsn::RorImm64 {
                    dst,
                    count: rng.gen_range(0..=70),
                },
                26 => KasmInsn::Inc64 { dst },
                27 => KasmInsn::Dec64 { dst },
                28 => KasmInsn::Neg64 { dst },
                29 => KasmInsn::Bswap32 { dst },
                30 => KasmInsn::Bswap64 { dst },
                31 => KasmInsn::Movsx8Reg { dst, src },
                32 => KasmInsn::Movsx16Reg { dst, src },
                33 => KasmInsn::MovsxdReg { dst, src },
                34 => {
                    let scale = [1u8, 2, 4, 8][rng.gen_range(0..4)];
                    KasmInsn::Lea64 {
                        dst,
                        mem: KasmMem {
                            base: src,
                            index: if rng.gen_bool(0.5) {
                                Some((regs_pool[rng.gen_range(0..regs_pool.len())], scale))
                            } else {
                                None
                            },
                            disp: rng.gen_range(-32..=32),
                        },
                    }
                }
                _ => {
                    if rng.gen_bool(0.45) {
                        // Exercise cmov + signed/unsigned cmp!
                        insns.push(KasmInsn::Cmp64 { lhs: dst, rhs: src });
                        let cond = [KasmCond::L, KasmCond::G, KasmCond::B, KasmCond::Ae][rng.gen_range(0..4)];
                        KasmInsn::Cmov64 { cond, dst, src }
                    } else if !has_branch {
                        has_branch = true;
                        insns.push(KasmInsn::Cmp64 { lhs: dst, rhs: src });
                        if rng.gen_bool(0.35) {
                            let clob = regs_pool[rng.gen_range(0..regs_pool.len())];
                            insns.push(KasmInsn::MovImm32 { dst: clob, imm: 17 });
                        }
                        let cond = [
                            KasmCond::E,
                            KasmCond::Ne,
                            KasmCond::B,
                            KasmCond::Be,
                            KasmCond::A,
                            KasmCond::Ae,
                            KasmCond::L,
                            KasmCond::Ge,
                        ][rng.gen_range(0..8)];
                        KasmInsn::Jcc {
                            cond,
                            target: "alt".into(),
                        }
                    } else {
                        KasmInsn::Not64 { dst }
                    }
                }
            };
            insns.push(insn);
        }
        insns.push(KasmInsn::Ret);

        let mut blocks = vec![KasmBlock {
            label: "entry".into(),
            invariant: None,
            insns,
        }];
        if has_branch {
            blocks.push(KasmBlock {
                label: "alt".into(),
                invariant: None,
                insns: vec![
                    KasmInsn::AddImm64 {
                        dst: Gpr::Rax,
                        imm: rng.gen_range(0..=16),
                    },
                    KasmInsn::Ret,
                ],
            });
        }

        let module = KasmModule { contract, blocks };
        let Ok((bytes, proof)) = encode_kasm(&module) else {
            rejected_programs += 1;
            continue;
        };

        let Ok((_cert, ret_states)) =
            kproof_verify::verify_and_inspect(&bytes, &module.contract, &proof)
        else {
            rejected_programs += 1;
            continue;
        };
        accepted_programs += 1;

        let mut claimed_min = u64::MAX;
        let mut claimed_max = 0u64;
        let mut claimed_align = 0u64;
        for st in &ret_states {
            if let AbsVal::Scalar(s) = st.get(Gpr::Rax) {
                let s = st.tightened_scalar(*s);
                claimed_min = claimed_min.min(s.min);
                claimed_max = claimed_max.max(s.max);
                let am = s.align_mult.max(1);
                claimed_align = if claimed_align == 0 {
                    am
                } else {
                    let (mut x, mut y) = (claimed_align, am);
                    while y != 0 {
                        let t = x % y;
                        x = y;
                        y = t;
                    }
                    x
                };
            }
        }
        let claimed_align = claimed_align.max(1);
        if ret_states.is_empty() {
            continue;
        }

        for trial in 0..8 {
            let a = pick_concrete(&mut rng, ranges[0].0, ranges[0].1, trial);
            let b = pick_concrete(&mut rng, ranges[1].0, ranges[1].1, trial);
            let c = pick_concrete(&mut rng, ranges[2].0, ranges[2].1, trial);
            let d = pick_concrete(&mut rng, ranges[3].0, ranges[3].1, trial);

            #[allow(unsafe_code)]
            let resp = unsafe { execute_direct(&bytes, abi, &WorkerCall::Scalar4 { a, b, c, d }) }
                .expect("verified scalar probe must execute cleanly");
            concrete_executions += 1;

            if resp.return_value < claimed_min
                || resp.return_value > claimed_max
                || (claimed_align > 1 && resp.return_value % claimed_align != 0)
            {
                violations.push(SoundnessViolation {
                    iteration: iter,
                    abi,
                    disasm: kproof_verify::disassemble(&bytes),
                    inputs: [a, b, c, d],
                    claimed_min,
                    claimed_max,
                    actual_cpu_rax: resp.return_value,
                });
                break;
            }
        }
    }

    // --- Part 2: Memory-Loop & SIMD Mutation Soundness Fuzzer ---
    let mem_loop_mutants = (iterations / 2).max(200);
    let mut mem_loop_accepted = 0usize;
    let mut mem_loop_rejected = 0usize;
    let mut mem_loop_guarded_execs = 0usize;
    let mut mem_loop_crashes = 0usize;
    let edge_lens = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 65];

    for m_iter in 0..mem_loop_mutants {
        let abi = if m_iter % 2 == 0 {
            Abi::Win64
        } else {
            Abi::SysV64
        };
        let (module, is_rw, align_bytes) = build_mem_loop_mutant(&mut rng, abi);
        let Ok((bytes, proof)) = encode_kasm(&module) else {
            mem_loop_rejected += 1;
            continue;
        };
        if kproof_verify::verify(&bytes, &module.contract, &proof).is_err() {
            mem_loop_rejected += 1;
            continue;
        }
        mem_loop_accepted += 1;

        // Every accepted memory-loop mutant MUST run cleanly on tail-aligned PAGE_NOACCESS GuardedBuffers!
        for &len in &edge_lens {
            if is_rw {
                let zeros = vec![0u8; len * 4];
                let Ok(mut gb) = GuardedBuffer::from_bytes(&zeros, align_bytes, false) else {
                    mem_loop_crashes += 1;
                    continue;
                };
                #[allow(unsafe_code)]
                match unsafe { WxCodePage::load(&bytes) } {
                    Ok(page) => {
                        #[allow(unsafe_code)]
                        let _ = unsafe {
                            call_2(page.code_ptr(), abi, gb.as_mut_ptr() as u64, len as u64)
                        };
                        mem_loop_guarded_execs += 1;
                    }
                    Err(_) => mem_loop_crashes += 1,
                }
            } else {
                let data: Vec<u32> = (0..len).map(|i| (i as u32).wrapping_mul(31) ^ 0x55AA).collect();
                #[allow(unsafe_code)]
                match unsafe { execute_direct(&bytes, abi, &WorkerCall::SumU32 { data }) } {
                    Ok(_) => mem_loop_guarded_execs += 1,
                    Err(_) => mem_loop_crashes += 1,
                }
            }
        }
    }

    // --- Part 3: Multi-Contract Raw-Byte Chaos Fuzzer (Scalar + AVX2 + AVX-512 + Memory + ProofMap) ---
    let raw_byte_chaos_cases = (iterations * 2).max(2000);
    let mut raw_byte_chaos_rejected = 0usize;
    let mut raw_byte_chaos_accepted = 0usize;
    let mut raw_byte_chaos_crashes = 0usize;
    let host_has_avx2 = host_supports_all(&[CpuFeature::Avx2, CpuFeature::Fma, CpuFeature::Popcnt]);
    let host_has_avx512_v013 = host_supports_all(&[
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
    ]);
    let chaos_empty = Contract {
        name: "chaos_empty".into(),
        abi: Abi::host(),
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 256,
    };
    let chaos_simd_mem = |name: &str, feats: Vec<CpuFeature>| Contract {
        name: name.into(),
        abi: Abi::host(),
        required_features: feats,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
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
        regions: vec![RegionDecl {
            id: "r0".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "len".into(),
            disjoint_from: vec![],
            align_bytes: 1,
        }],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 256,
    };
    let chaos_avx2 = chaos_simd_mem(
        "chaos_avx2_mem",
        vec![CpuFeature::Avx2, CpuFeature::Fma, CpuFeature::Popcnt],
    );
    let chaos_avx512 = chaos_simd_mem(
        "chaos_avx512_mem",
        vec![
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
        ],
    );
    let empty_proof = kproof_spec::ProofMap::default();
    let seed_scalar: Vec<u8> = vec![0x48, 0x31, 0xC0, 0xC3]; // xor rax, rax; ret
    // AVX2 seed (Win64/SysV64 agnostic: xor rax,rax; vxorps ymm0,ymm0,ymm0; vaddps ymm0,ymm0,ymm0; vzeroupper; ret)
    let seed_avx2: Vec<u8> = vec![
        0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, 0xC5, 0xFC, 0x58, 0xC0, 0xC5, 0xF8, 0x77, 0xC3,
    ];
    // AVX-512 seed (xor rax,rax; vpxord zmm0,zmm0,zmm0; vpmaxub zmm0,zmm0,zmm0; vpcmpeqb k1,zmm0,zmm0; kmovq rax,k1; vzeroupper; ret)
    let seed_avx512: Vec<u8> = vec![
        0x48, 0x31, 0xC0, 0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, 0x62, 0xF1, 0x7D, 0x48, 0xDE, 0xC0,
        0x62, 0xF1, 0x7D, 0x48, 0x74, 0xC8, 0xC4, 0xE1, 0xFB, 0x93, 0xC1, 0xC5, 0xF8, 0x77, 0xC3,
    ];

    for c_iter in 0..raw_byte_chaos_cases {
        let mode = c_iter % 4;
        // Decouple AVX-512 & AVX2 verification from host CPU features so CI runners without
        // AVX-512 still fuzz the AVX-512 verifier paths; gate only bare-metal execution!
        let (contract, seed_bytes, can_exec): (&Contract, &[u8], bool) = match mode {
            0 => (&chaos_empty, &seed_scalar, true),
            1 => (&chaos_avx2, &seed_avx2, host_has_avx2),
            2 => (&chaos_avx512, &seed_avx512, host_has_avx512_v013),
            _ => (&chaos_avx512, &seed_avx512, host_has_avx512_v013),
        };
        let mut buf: Vec<u8> = if c_iter % 3 == 0 {
            // Mutated valid scalar/AVX2/AVX-512 machine bytes (prefix injections, bit flips, random insertions)
            let mut b = seed_bytes.to_vec();
            let extra = rng.gen_range(0..16);
            for _ in 0..extra {
                let pos = rng.gen_range(0..=b.len());
                // Bias 30% toward dangerous x86 prefixes (`66, 67, F0, F2, F3, 62, C4, C5, 48`)
                let byte = if rng.gen_bool(0.30) {
                    [0x66u8, 0x67, 0xF0, 0xF2, 0xF3, 0x2E, 0x64, 0x62, 0xC4, 0xC5, 0x48][rng.gen_range(0..11)]
                } else {
                    rng.gen()
                };
                b.insert(pos, byte);
            }
            if !b.is_empty() && rng.gen_bool(0.5) {
                let idx = rng.gen_range(0..b.len());
                b[idx] ^= 1u8 << rng.gen_range(0..8);
            }
            b
        } else {
            // Completely arbitrary random raw bytes (0..=64 bytes), sometimes ending in vzeroupper + ret
            let len = rng.gen_range(0..=64);
            let mut b: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
            if !b.is_empty() && rng.gen_bool(0.35) {
                *b.last_mut().unwrap() = 0xC3;
            }
            b
        };
        if buf.len() > 256 {
            buf.truncate(256);
        }
        // Also fuzz `ProofMap.rodata_offset` on mode 3!
        let proof = if mode == 3 && buf.len() >= 8 && rng.gen_bool(0.4) {
            kproof_spec::ProofMap {
                loop_invariants: BTreeMap::new(),
                rodata_offset: Some(rng.gen_range(0..=buf.len() + 4)),
            }
        } else {
            empty_proof.clone()
        };
        match kproof_verify::verify(&buf, contract, &proof) {
            Err(_) => raw_byte_chaos_rejected += 1,
            Ok(cert) => {
                raw_byte_chaos_accepted += 1;
                if can_exec && cert.termination == kproof_spec::TerminationStatus::Proven {
                    let call = if contract.regions.is_empty() {
                        WorkerCall::Const0
                    } else {
                        WorkerCall::SumU32 { data: vec![0x1234_5678u32; 16] }
                    };
                    #[allow(unsafe_code)]
                    if unsafe { execute_direct(&buf, Abi::host(), &call) }.is_err() {
                        raw_byte_chaos_crashes += 1;
                    }
                }
            }
        }
    }

    SoundnessReport {
        iterations,
        seed,
        accepted_programs,
        rejected_programs,
        concrete_executions,
        soundness_violations: violations,
        mem_loop_mutants,
        mem_loop_accepted,
        mem_loop_rejected,
        mem_loop_guarded_execs,
        mem_loop_crashes,
        raw_byte_chaos_cases,
        raw_byte_chaos_rejected,
        raw_byte_chaos_accepted,
        raw_byte_chaos_crashes,
    }
}
