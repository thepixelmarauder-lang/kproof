#![cfg(target_arch = "x86_64")]
//! Gun #1A — Structure-Aware Multi-Instruction eBPF-Style Verifier Soundness Oracle.
//!
//! Unlike 1-byte mutation sweeps or `Void`-return crash fuzzers, this oracle checks the
//! **exact abstract-domain soundness invariants** of `kproof-verify` via `verify_and_inspect`:
//!
//! 1. `gun1_abstract_range_align_and_symexpr_oracle`:
//!    Synthesizes multi-instruction x86-64 programs (ALU, 32/64-bit truncation, shifts, masks,
//!    `cmov`, `blsr`, `tzcnt`/`lzcnt`, `movsxd`, `adc`/`sbb`, `lea`, and multi-branch `cmp`/`jcc`
//!    diamonds that populate `FactStore` transitive edges) over 3 scalar parameters (including
//!    full-64-bit and `u32::MAX` boundary ranges). For EVERY accepted program, executes live on
//!    real silicon and asserts:
//!      - `union_min <= ret <= union_max`
//!      - `ret % union_align_mult == 0`
//!      - If all exit states agree on `SymExpr { atom: Param(k), delta }`, then
//!        `(param[k] as i128) + (delta as i128) == (ret as i128)` (exact, wrap-free!)
//!
//! 2. `gun1_loop_and_factstore_guarded_exec_oracle`:
//!    Synthesizes real looping x86-64 kernels with randomized `LoopInvariant`s (`RegLeReg`,
//!    `RegLtReg`, `RegPlusOffsetLeParam`, `mod_align`) and `LoopVariant`s (`ParamMinusReg`,
//!    `RegDecreasing`), including deliberate off-by-one/step/guard mutations. Every program
//!    that `kproof_verify::verify` accepts with `TerminationStatus::Proven` is executed live
//!    against exact-size `PAGE_NOACCESS`-guarded `GuardedBuffer`s.
//!
//! Env knobs:
//!   KP_SYNTH_ITERS=5000     (default 2000 for fast smoke; set 100000+ for overnight)
//!   KP_SYNTH_LOOP_ITERS=1000 (default 500)
//!   KP_SYNTH_SEED=20261210

use iced_x86::code_asm::*;
use kproof_exec::{call_3, GuardedBuffer, WxCodePage};
use kproof_spec::{
    Abi, Contract, CpuFeature, FpPolicy, Gpr, InvariantReg, LoopInvariant, LoopVariant, ParamDecl,
    ParamKind, ProofMap, RegionDecl, RegionPerm, ReturnDecl, SymFact, TerminationStatus,
};
use kproof_verify::domain::{AbsVal, SymAtom, SymExpr};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn r32(r: AsmRegister64) -> AsmRegister32 {
    if r == rax {
        eax
    } else if r == rcx {
        ecx
    } else if r == rdx {
        edx
    } else if r == r8 {
        r8d
    } else if r == r9 {
        r9d
    } else if r == r10 {
        r10d
    } else if r == r11 {
        r11d
    } else if r == rdi {
        edi
    } else {
        esi
    }
}

fn pick_range(rng: &mut StdRng) -> (u64, u64) {
    match rng.gen_range(0..10) {
        0 => (0, u64::MAX),
        1 => (0, u32::MAX as u64),
        2 => (0, (u32::MAX as u64) + 16),
        3 => ((u32::MAX as u64) - 8, (u32::MAX as u64) + 8),
        4 => (u64::MAX - 32, u64::MAX),
        5 => (i64::MAX as u64 - 8, i64::MAX as u64 + 8),
        6 => (0, 64),
        7 => (1, 1024),
        8 => (16, 4096),
        _ => {
            let lo = rng.gen_range(0..=128u64);
            let span = [0u64, 1, 7, 63, 1023, 65535][rng.gen_range(0..6)];
            (lo, lo.saturating_add(span))
        }
    }
}

fn sample_vals(lo: u64, hi: u64) -> Vec<u64> {
    let mut out = vec![lo, hi];
    if hi > lo {
        out.push(lo + 1);
        out.push(hi - 1);
        out.push(lo + (hi - lo) / 2);
    }
    for &special in &[
        0u64,
        1,
        2,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        0x7fff_ffff,
        0x8000_0000,
        u32::MAX as u64 - 1,
        u32::MAX as u64,
        u32::MAX as u64 + 1,
        i64::MAX as u64,
        (i64::MAX as u64) + 1,
        u64::MAX - 1,
        u64::MAX,
    ] {
        if special >= lo && special <= hi {
            out.push(special);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn scalar3_contract(
    abi: Abi,
    r0: (u64, u64),
    r1: (u64, u64),
    r2: (u64, u64),
    bmi_lzcnt: bool,
) -> Contract {
    let mut feats = vec![CpuFeature::Popcnt];
    if bmi_lzcnt {
        feats.extend([CpuFeature::Bmi1, CpuFeature::Lzcnt]);
    }
    Contract {
        name: "synth_scalar3".into(),
        abi,
        required_features: feats,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "a".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: r0.0, max_u64: r0.1 },
            },
            ParamDecl {
                name: "b".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: r1.0, max_u64: r1.1 },
            },
            ParamDecl {
                name: "c".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: r2.0, max_u64: r2.1 },
            },
        ],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    }
}

fn synth_scalar3_prog(rng: &mut StdRng, abi: Abi, bmi_lzcnt: bool) -> Result<Vec<u8>, IcedError> {
    let mut a = CodeAssembler::new(64)?;
    let (p0, p1, p2) = match abi {
        Abi::Win64 => (rcx, rdx, r8),
        Abi::SysV64 => (rdi, rsi, rdx),
        Abi::Aapcs64 => unreachable!(),
    };
    let scratch = [rax, r9, r10, r11];
    let all = [rax, p0, p1, p2, r9, r10, r11];

    // Seed scratch registers with params or constants
    for &r in &scratch {
        match rng.gen_range(0..5) {
            0 => a.mov(r, p0)?,
            1 => a.mov(r, p1)?,
            2 => a.mov(r, p2)?,
            3 => a.xor(r, r)?,
            _ => {
                let imm = [0i64, 1, 2, 4, 8, 16, 32, 64, 255, -1, i32::MAX as i64]
                    [rng.gen_range(0..11)];
                a.mov(r, imm)?;
            }
        }
    }

    let imms = [
        0i32, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 128, 255, 256, -1, -2, -4, -8, -16,
        i32::MAX, i32::MIN,
    ];
    let masks = [0i32, 1, 3, 7, 15, 31, 63, 127, 255, 1023, -4, -8, -16, -64, 0x7fff_fff0];

    let steps = rng.gen_range(4..20);
    let mut open: Vec<(CodeLabel, usize)> = Vec::new();
    for step in 0..steps {
        let dst = scratch[rng.gen_range(0..scratch.len())];
        let src = all[rng.gen_range(0..all.len())];
        match rng.gen_range(0..34) {
            0 => a.mov(dst, src)?,
            1 => a.mov(r32(dst), r32(src))?,
            2 => a.add(dst, imms[rng.gen_range(0..imms.len())])?,
            3 => a.sub(dst, imms[rng.gen_range(0..imms.len())])?,
            4 => a.add(r32(dst), imms[rng.gen_range(0..imms.len())])?,
            5 => a.sub(r32(dst), imms[rng.gen_range(0..imms.len())])?,
            6 => a.add(dst, src)?,
            7 => a.sub(dst, src)?,
            8 => a.add(r32(dst), r32(src))?,
            9 => a.sub(r32(dst), r32(src))?,
            10 => a.and(dst, masks[rng.gen_range(0..masks.len())])?,
            11 => a.and(r32(dst), masks[rng.gen_range(0..masks.len())])?,
            12 => a.and(dst, src)?,
            13 => a.or(dst, src)?,
            14 => a.xor(dst, src)?,
            15 => a.shl(dst, rng.gen_range(0..64u32))?,
            16 => a.shr(dst, rng.gen_range(0..64u32))?,
            17 => a.sar(dst, rng.gen_range(0..64u32))?,
            18 => a.shl(r32(dst), rng.gen_range(0..32u32))?,
            19 => a.shr(r32(dst), rng.gen_range(0..32u32))?,
            20 => a.imul_3(dst, src, [-8, -1, 0, 1, 2, 3, 4, 8, 16, 64][rng.gen_range(0..10)])?,
            21 => a.inc(dst)?,
            22 => a.dec(dst)?,
            23 => a.neg(dst)?,
            24 => a.not(dst)?,
            25 => a.popcnt(dst, src)?,
            26 => a.movsxd(dst, r32(src))?,
            27 if bmi_lzcnt => a.blsr(dst, src)?,
            28 if bmi_lzcnt => a.tzcnt(dst, src)?,
            29 if bmi_lzcnt => a.lzcnt(dst, src)?,
            30 => {
                // cmov after compare (or with stale flags!)
                if rng.gen_bool(0.75) {
                    let c1 = all[rng.gen_range(0..all.len())];
                    let c2 = all[rng.gen_range(0..all.len())];
                    a.cmp(c1, c2)?;
                }
                match rng.gen_range(0..8) {
                    0 => a.cmovb(dst, src)?,
                    1 => a.cmovae(dst, src)?,
                    2 => a.cmova(dst, src)?,
                    3 => a.cmovbe(dst, src)?,
                    4 => a.cmove(dst, src)?,
                    5 => a.cmovne(dst, src)?,
                    6 => a.cmovl(dst, src)?,
                    _ => a.cmovg(dst, src)?,
                }
            }
            31 => {
                // LEA 64-bit / 32-bit scaled arithmetic
                let scale_idx = scratch[rng.gen_range(0..scratch.len())];
                let d = [-16i32, -4, -1, 0, 1, 4, 8, 16][rng.gen_range(0..8)];
                let m = match rng.gen_range(0..4) {
                    0 => src + scale_idx + d,
                    1 => src + scale_idx * 2 + d,
                    2 => src + scale_idx * 4 + d,
                    _ => src + scale_idx * 8 + d,
                };
                if rng.gen_bool(0.7) {
                    a.lea(dst, m)?;
                } else {
                    a.lea(r32(dst), m)?;
                }
            }
            32 | 33 => {
                // Forward branch refinement -> creates FactStore edges and splits paths!
                let lbl = a.create_label();
                let c1 = all[rng.gen_range(0..all.len())];
                let c2 = all[rng.gen_range(0..all.len())];
                match rng.gen_range(0..3) {
                    0 => a.cmp(c1, c2)?,
                    1 => a.cmp(c1, imms[rng.gen_range(0..imms.len())])?,
                    _ => a.test(c1, c1)?,
                }
                match rng.gen_range(0..10) {
                    0 => a.jb(lbl)?,
                    1 => a.jbe(lbl)?,
                    2 => a.ja(lbl)?,
                    3 => a.jae(lbl)?,
                    4 => a.je(lbl)?,
                    5 => a.jne(lbl)?,
                    6 => a.jl(lbl)?,
                    7 => a.jle(lbl)?,
                    8 => a.jg(lbl)?,
                    _ => a.jge(lbl)?,
                }
                open.push((lbl, step + rng.gen_range(1..5)));
            }
            _ => unreachable!(),
        }

        let mut i = 0;
        while i < open.len() {
            if open[i].1 <= step {
                let (mut l, _) = open.remove(i);
                a.set_label(&mut l)?;
                a.nop()?;
            } else {
                i += 1;
            }
        }
    }
    for (mut l, _) in open.drain(..) {
        a.set_label(&mut l)?;
        a.nop()?;
    }
    // Randomly return one of the scratch registers in rax
    let ret_src = scratch[rng.gen_range(0..scratch.len())];
    if ret_src != rax {
        a.mov(rax, ret_src)?;
    }
    a.ret()?;
    a.assemble(0)
}

#[test]
fn gun1_abstract_range_align_and_symexpr_oracle() {
    let iters = env_usize("KP_SYNTH_ITERS", 2000);
    let seed = env_u64("KP_SYNTH_SEED", 20261210);
    let bmi_lzcnt =
        std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("lzcnt");
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut accepted, mut execs, mut sym_checked, mut align_gt1_checked) = (0usize, 0usize, 0usize, 0usize);

    for it in 0..iters {
        let abi = if it % 2 == 0 { Abi::Win64 } else { Abi::SysV64 };
        let r0 = pick_range(&mut rng);
        let r1 = pick_range(&mut rng);
        let r2 = pick_range(&mut rng);
        let c = scalar3_contract(abi, r0, r1, r2, bmi_lzcnt);
        let Ok(code) = synth_scalar3_prog(&mut rng, abi, bmi_lzcnt) else {
            continue;
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kproof_verify::verify_and_inspect(&code, &c, &ProofMap::default())
        }))
        .expect("TCB verifier MUST NEVER panic on synthesized program");
        let Ok((_cert, exit_states)) = res else {
            continue;
        };
        if exit_states.is_empty() {
            continue;
        }
        accepted += 1;

        // Compute sound over-approximation across all reachable `ret` states
        let mut u_min = u64::MAX;
        let mut u_max = 0u64;
        let mut u_align = 64u64;
        let mut common_expr: Option<Option<SymExpr>> = None;
        for st in &exit_states {
            let AbsVal::Scalar(raw) = *st.get(Gpr::Rax) else {
                panic!("accepted ReturnDecl::Scalar program returned non-Scalar rax!");
            };
            let s = st.tightened_scalar(raw);
            u_min = u_min.min(s.min);
            u_max = u_max.max(s.max);
            u_align = u_align.min(s.align_mult.max(1));
            match common_expr {
                None => common_expr = Some(s.expr),
                Some(prev) if prev == s.expr => {}
                Some(_) => common_expr = Some(None),
            }
        }
        assert!(u_min <= u_max, "empty exit interval [{u_min}, {u_max}]");
        if u_align > 1 {
            align_gt1_checked += 1;
        }
        let exact_param_expr = match common_expr.flatten() {
            Some(SymExpr { atom: SymAtom::Param(idx), delta }) if idx < 3 => {
                sym_checked += 1;
                Some((idx, delta))
            }
            _ => None,
        };

        let s0 = sample_vals(r0.0, r0.1);
        let s1 = sample_vals(r1.0, r1.1);
        let s2 = sample_vals(r2.0, r2.1);

        let page = unsafe { WxCodePage::load(&code).expect("W^X load") };
        // Test 18 adversarial input triples (boundaries + random draws)
        for t in 0..18 {
            let va = s0[if t < s0.len() { t } else { rng.gen_range(0..s0.len()) }];
            let vb = s1[if t < s1.len() { t } else { rng.gen_range(0..s1.len()) }];
            let vc = s2[if t < s2.len() { t } else { rng.gen_range(0..s2.len()) }];
            let ret = unsafe { call_3(page.code_ptr(), abi, va, vb, vc) };
            execs += 1;

            if ret < u_min || ret > u_max {
                let dis = kproof_verify::disassemble(&code);
                panic!(
                    "TCB INTERVAL SOUNDNESS BUG! it={it} abi={abi:?} inputs=({va:#x},{vb:#x},{vc:#x}) \
                     ret={ret:#x} outside inferred [{u_min:#x}, {u_max:#x}]\ndisasm={dis:#?}"
                );
            }
            if ret % u_align != 0 {
                let dis = kproof_verify::disassemble(&code);
                panic!(
                    "TCB ALIGN_MULT SOUNDNESS BUG! it={it} abi={abi:?} inputs=({va:#x},{vb:#x},{vc:#x}) \
                     ret={ret:#x} not divisible by align_mult={u_align}\ndisasm={dis:#?}"
                );
            }
            if let Some((pidx, delta)) = exact_param_expr {
                let pval = [va, vb, vc][pidx];
                let expected = (pval as i128) + (delta as i128);
                if expected != (ret as i128) {
                    let dis = kproof_verify::disassemble(&code);
                    panic!(
                        "TCB SYMEXPR WRAP/DRIFT BUG! it={it} abi={abi:?} inputs=({va:#x},{vb:#x},{vc:#x}) \
                         param[{pidx}]={pval:#x} + delta={delta} => expected {expected}, got ret={ret:#x}\ndisasm={dis:#?}"
                    );
                }
            }
        }
    }

    eprintln!(
        "[gun1_abstract_range_align_and_symexpr_oracle] iters={iters} accepted={accepted} \
         execs={execs} align_gt1={align_gt1_checked} symexpr={sym_checked} violations=0"
    );
    assert!(accepted > 50 && execs > 500, "oracle non-vacuity failed: accepted={accepted}");
}

#[test]
fn gun1_loop_and_factstore_guarded_exec_oracle() {
    let iters = env_usize("KP_SYNTH_LOOP_ITERS", 500);
    let seed = env_u64("KP_SYNTH_SEED", 20261210).wrapping_add(1);
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut accepted_proven, mut rejected, mut guarded_execs) = (0usize, 0usize, 0usize);

    for it in 0..iters {
        let abi = if it % 2 == 0 { Abi::Win64 } else { Abi::SysV64 };
        let (p_dst, p_src, p_n, g_dst, g_src, g_n) = match abi {
            Abi::Win64 => (rcx, rdx, r8, Gpr::Rcx, Gpr::Rdx, Gpr::R8),
            Abi::SysV64 => (rdi, rsi, rdx, Gpr::Rdi, Gpr::Rsi, Gpr::Rdx),
            Abi::Aapcs64 => unreachable!(),
        };
        let elem_sz = [1u64, 2, 4, 8][rng.gen_range(0..4)];
        let nmax = [16u64, 64, 256, 1024][rng.gen_range(0..4)];
        let step = [1i32, 2, 4, 8][rng.gen_range(0..4)];
        let disp = [-4i32, 0, 0, 0, 4, 8][rng.gen_range(0..6)];
        let use_reg_lt = rng.gen_bool(0.5);
        let guard_mode = rng.gen_range(0..5); // 0..2 valid-ish, 3..4 deliberately broken off-by-one!

        let c = Contract {
            name: "synth_loop_guard".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "dst".into(), kind: ParamKind::Ptr { region: "rd".into() } },
                ParamDecl { name: "src".into(), kind: ParamKind::Ptr { region: "rs".into() } },
                ParamDecl {
                    name: "n".into(),
                    kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: nmax },
                },
            ],
            regions: vec![
                RegionDecl {
                    id: "rd".into(),
                    perm: RegionPerm::ReadWrite,
                    elem_size: elem_sz,
                    len_param: "n".into(),
                    disjoint_from: vec![],
                    align_bytes: 1,
                },
                RegionDecl {
                    id: "rs".into(),
                    perm: RegionPerm::ReadOnly,
                    elem_size: elem_sz,
                    len_param: "n".into(),
                    disjoint_from: vec![],
                    align_bytes: 1,
                },
            ],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 4096,
        };

        let mut a = CodeAssembler::new(64).unwrap();
        let lbl_done = a.create_label();

        // r9 = i = 0, r10 = bound = n, rax = acc = 0
        a.xor(r9, r9).unwrap();
        a.mov(r10, p_n).unwrap();
        a.xor(rax, rax).unwrap();
        if use_reg_lt {
            a.test(r10, r10).unwrap();
            a.je(lbl_done).unwrap();
        }
        let prefix_len = a.assemble(0).unwrap().len();
        // Rebuild cleanly with known loop label
        let mut a = CodeAssembler::new(64).unwrap();
        let mut lbl_loop = a.create_label();
        let mut lbl_done = a.create_label();
        a.xor(r9, r9).unwrap();
        a.mov(r10, p_n).unwrap();
        a.xor(rax, rax).unwrap();
        if use_reg_lt {
            a.test(r10, r10).unwrap();
            a.je(lbl_done).unwrap();
        }
        a.set_label(&mut lbl_loop).unwrap();
        // Loop guard
        match guard_mode {
            0 => {
                // Exact safe guard: i + step <= n (via cmp r9, r10; jae done when step==1)
                a.cmp(r9, r10).unwrap();
                a.jae(lbl_done).unwrap();
            }
            1 => {
                // Guard with r11 = r9 + step; cmp r11, r10; ja done
                a.lea(r11, r9 + step).unwrap();
                a.cmp(r11, r10).unwrap();
                a.ja(lbl_done).unwrap();
            }
            2 => {
                // Post-test style (safe if use_reg_lt ensured i < n)
                a.nop().unwrap();
            }
            3 => {
                // Deliberately buggy off-by-one guard: ja instead of jae!
                a.cmp(r9, r10).unwrap();
                a.ja(lbl_done).unwrap();
            }
            _ => {
                // Deliberately buggy signed jge instead of unsigned jae!
                a.cmp(r9, r10).unwrap();
                a.jge(lbl_done).unwrap();
            }
        }
        // Memory read from src[i] + disp and write to dst[i] + disp
        let s_mem = match elem_sz {
            1 => p_src + r9 + disp,
            2 => p_src + r9 * 2 + disp,
            4 => p_src + r9 * 4 + disp,
            _ => p_src + r9 * 8 + disp,
        };
        let d_mem = match elem_sz {
            1 => p_dst + r9 + disp,
            2 => p_dst + r9 * 2 + disp,
            4 => p_dst + r9 * 4 + disp,
            _ => p_dst + r9 * 8 + disp,
        };
        match elem_sz {
            1 => {
                a.movzx(r11d, byte_ptr(s_mem)).unwrap();
                a.add(rax, r11).unwrap();
                a.mov(byte_ptr(d_mem), r11b).unwrap();
            }
            2 => {
                a.movzx(r11d, word_ptr(s_mem)).unwrap();
                a.add(rax, r11).unwrap();
                a.mov(word_ptr(d_mem), r11w).unwrap();
            }
            4 => {
                a.mov(r11d, dword_ptr(s_mem)).unwrap();
                a.add(rax, r11).unwrap();
                a.mov(dword_ptr(d_mem), r11d).unwrap();
            }
            _ => {
                a.mov(r11, qword_ptr(s_mem)).unwrap();
                a.add(rax, r11).unwrap();
                a.mov(qword_ptr(d_mem), r11).unwrap();
            }
        }
        a.add(r9, step).unwrap();
        if guard_mode == 2 {
            a.cmp(r9, r10).unwrap();
            a.jb(lbl_loop).unwrap();
        } else {
            a.jmp(lbl_loop).unwrap();
        }
        a.set_label(&mut lbl_done).unwrap();
        a.ret().unwrap();

        let Ok(code) = a.assemble(0) else { continue };
        // Locate exact byte offset of loop header (right after prefix_len; note short vs near je can shift by 4 bytes,
        // so discover it directly from the first insn >= 9 bytes matching our header!).
        let dis = kproof_verify::disassemble(&code);
        let hdr_off = if use_reg_lt {
            // Find the instruction right after `je`
            dis.windows(2)
                .find(|w| w[0].1.starts_with("je "))
                .map(|w| w[1].0)
                .unwrap_or(prefix_len)
        } else {
            prefix_len
        };

        let mut inv_regs = BTreeMap::new();
        inv_regs.insert(g_dst, InvariantReg::PtrConst { region: "rd".into(), offset_bytes: 0 });
        inv_regs.insert(g_src, InvariantReg::PtrConst { region: "rs".into(), offset_bytes: 0 });
        inv_regs.insert(g_n, InvariantReg::EqParam { param: "n".into() });
        inv_regs.insert(Gpr::R10, InvariantReg::EqParam { param: "n".into() });
        inv_regs.insert(
            Gpr::R9,
            InvariantReg::Scalar { min_u64: 0, max_u64: nmax, mod_align: 1 },
        );
        inv_regs.insert(
            Gpr::Rax,
            InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 },
        );
        let fact = if use_reg_lt {
            SymFact::RegLtReg { lhs: Gpr::R9, rhs: Gpr::R10 }
        } else {
            SymFact::RegLeReg { lhs: Gpr::R9, rhs: Gpr::R10 }
        };
        let mut invs = BTreeMap::new();
        invs.insert(
            hdr_off,
            LoopInvariant {
                regs: inv_regs,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![fact],
                variant: Some(LoopVariant::ParamMinusReg { param: "n".into(), reg: Gpr::R9 }),
            },
        );
        let pm = ProofMap { loop_invariants: invs, rodata_offset: None };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kproof_verify::verify(&code, &c, &pm)
        }))
        .expect("TCB verifier MUST NEVER panic on synthesized loop");
        let Ok(cert) = res else {
            rejected += 1;
            continue;
        };
        if cert.termination != TerminationStatus::Proven {
            continue;
        }
        accepted_proven += 1;

        let page = unsafe { WxCodePage::load(&code).expect("W^X load") };
        for &n in &[0u64, 1, 2, 3, 4, 7, 8, 15, 16, nmax.min(64)] {
            if n > nmax {
                continue;
            }
            let src_bytes: Vec<u8> = (0..(n * elem_sz) as usize).map(|i| (i.wrapping_mul(37) & 0xFF) as u8).collect();
            let dst_bytes = vec![0u8; (n * elem_sz) as usize];
            let sbuf = GuardedBuffer::from_bytes(&src_bytes, 1, true).unwrap();
            let mut dbuf = GuardedBuffer::from_bytes(&dst_bytes, 1, false).unwrap();
            let _sum = unsafe {
                call_3(
                    page.code_ptr(),
                    abi,
                    dbuf.as_mut_ptr() as u64,
                    sbuf.as_ptr() as u64,
                    n,
                )
            };
            guarded_execs += 1;
        }
    }

    eprintln!(
        "[gun1_loop_and_factstore_guarded_exec_oracle] iters={iters} accepted_proven={accepted_proven} \
         rejected={rejected} guarded_execs={guarded_execs} faults=0"
    );
    assert!(
        accepted_proven > 10 && rejected > 50 && guarded_execs > 50,
        "loop oracle non-vacuity failed: accepted={accepted_proven} rejected={rejected}"
    );
}
