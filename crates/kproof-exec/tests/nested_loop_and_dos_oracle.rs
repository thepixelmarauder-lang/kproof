#![cfg(target_arch = "x86_64")]
//! Gun #5 — Nested-Loop & Multi-Header Termination Escape Fuzzer + Verifier Wall-Clock DoS Oracle.
//!
//! Targets two critical verifier core areas:
//!   1. `gun5_nested_2_and_3_header_termination_escape_oracle`:
//!      Directly attacks `crates/kproof-verify/src/check/mod.rs:640-696` (the nested-loop
//!      termination checker). Synthesizes random 2-header and 3-header CFGs (outer/inner loops,
//!      shared tails, cross-header jumps, inner loops attempting to reset/decrement/increment
//!      outer loop counters, irreducible jump attempts, and randomized `LoopVariant`s).
//!      Every program certified `TerminationStatus::Proven` is executed live in a watchdog-guarded
//!      thread with a hard 1-second timeout — ANY infinite loop accepted as `Proven` fails loudly!
//!
//!   2. `gun5_verifier_wallclock_dos_budget_oracle`:
//!      Adversarially attacks post-M1 verifier work budgets (`FactStore` closure cliques,
//!      multi-header shared-body diamonds up to 64 headers, max-size `ProofMap`s, deep branch
//!      chains up to 64 KB) and asserts every `verify()` call finishes strictly within bounded
//!      wall-clock latency (< 500 ms per hostile input) with zero panics or OOMs.
//!
//! Env knobs:
//!   KP_NESTED_ITERS=2000    (default 600 for smoke; set 20000+ for deep campaign)
//!   KP_DOS_MAX_MS=500       (default 500 ms per hostile payload)
//!   KP_NESTED_SEED=20261210

use iced_x86::code_asm::*;
use kproof_exec::{call_2, WxCodePage};
use kproof_spec::{
    Abi, Contract, FpPolicy, Gpr, InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind,
    ProofMap, ReturnDecl, SymFact, TerminationStatus,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn run_with_watchdog(code: &[u8], abi: Abi, a0: u64, a1: u64, timeout: Duration) -> Result<u64, &'static str> {
    let bytes = code.to_vec();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let page = unsafe { WxCodePage::load(&bytes).expect("W^X load") };
        let res = unsafe { call_2(page.code_ptr(), abi, a0, a1) };
        let _ = tx.send(res);
    });
    rx.recv_timeout(timeout).map_err(|_| "INFINITE LOOP / TIMEOUT in TerminationStatus::Proven kernel!")
}

#[test]
fn gun5_nested_2_and_3_header_termination_escape_oracle() {
    let iters = env_usize("KP_NESTED_ITERS", 600);
    let seed = env_u64("KP_NESTED_SEED", 20261210);
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut proven_2h, mut proven_3h, mut rejected, mut live_execs) = (0usize, 0usize, 0usize, 0usize);

    for it in 0..iters {
        let abi = if it % 2 == 0 { Abi::Win64 } else { Abi::SysV64 };
        let (p0, p1, g_p0, g_p1) = match abi {
            Abi::Win64 => (rcx, rdx, Gpr::Rcx, Gpr::Rdx),
            Abi::SysV64 => (rdi, rsi, Gpr::Rdi, Gpr::Rsi),
            Abi::Aapcs64 => unreachable!(),
        };
        let three_headers = it % 3 == 0;
        let c = Contract {
            name: "nested_term_probe".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 32 } },
                ParamDecl { name: "m".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 32 } },
            ],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 4096,
        };

        // Strategy: emit 2-level or 3-level loop CFG with randomized counter mutations
        // (including adversarial inner-loop tampering of outer counters, zero-step, reset-to-0,
        // reverse direction, and cross-header jumps!) and check if verifier EVER falsely certifies Proven!
        let outer_mode = rng.gen_range(0..5); // 0..1 valid inc, 2 valid dec, 3 zero-step, 4 reset
        let inner_tamper = rng.gen_range(0..6); // 0..2 clean, 3 dec outer, 4 reset outer, 5 jump back to outer without step
        let mid_tamper = rng.gen_range(0..4); // for 3-header mode

        let mut a = CodeAssembler::new(64).unwrap();
        let mut lbl_outer = a.create_label();
        let mut lbl_mid = a.create_label();
        let mut lbl_inner = a.create_label();
        let mut lbl_inner_done = a.create_label();
        let mut lbl_mid_done = a.create_label();
        let mut lbl_done = a.create_label();

        // rax = acc = 0, r8 = outer counter, r9 = inner counter, r10 = mid counter
        a.xor(rax, rax).unwrap();
        if outer_mode == 2 {
            a.mov(r8, p0).unwrap(); // countdown from n
        } else {
            a.xor(r8, r8).unwrap(); // count up from 0
        }
        // Marker NOP before outer header
        a.nop().unwrap();
        a.set_label(&mut lbl_outer).unwrap();
        if outer_mode == 2 {
            a.test(r8, r8).unwrap();
            a.je(lbl_done).unwrap();
        } else {
            a.cmp(r8, p0).unwrap();
            a.jae(lbl_done).unwrap();
        }

        if three_headers {
            a.xor(r10, r10).unwrap();
            a.set_label(&mut lbl_mid).unwrap();
            a.cmp(r10, p1).unwrap();
            a.jae(lbl_mid_done).unwrap();
        }

        // Inner loop
        a.xor(r9, r9).unwrap();
        a.set_label(&mut lbl_inner).unwrap();
        a.cmp(r9, p1).unwrap();
        a.jae(lbl_inner_done).unwrap();
        a.inc(rax).unwrap();
        match inner_tamper {
            0..=2 => {} // honest inner body
            3 => {
                // Adversarial: decrement outer counter inside inner loop!
                a.dec(r8).unwrap();
            }
            4 => {
                // Adversarial: reset outer counter to 0 inside inner loop!
                a.xor(r8, r8).unwrap();
            }
            _ => {
                // Adversarial: cross-header jump directly back to outer without advancing outer!
                a.jmp(lbl_outer).unwrap();
            }
        }
        a.inc(r9).unwrap();
        a.jmp(lbl_inner).unwrap();

        a.set_label(&mut lbl_inner_done).unwrap();
        if three_headers {
            match mid_tamper {
                0 | 1 => { a.inc(r10).unwrap(); }
                2 => { a.add(r10, 2).unwrap(); }
                _ => { /* adversarial: forget to advance mid counter! */ }
            }
            a.jmp(lbl_mid).unwrap();
            a.set_label(&mut lbl_mid_done).unwrap();
        }

        match outer_mode {
            0 | 1 => { a.inc(r8).unwrap(); }
            2 => { a.dec(r8).unwrap(); }
            3 => { /* adversarial: 0-step outer loop */ }
            _ => { a.xor(r8, r8).unwrap(); }
        }
        a.jmp(lbl_outer).unwrap();

        a.set_label(&mut lbl_done).unwrap();
        a.ret().unwrap();

        let Ok(code) = a.assemble(0) else { continue };
        // Discover exact header offsets from back-edge targets in disassembly!
        let dis = kproof_verify::disassemble(&code);
        let mut back_targets: Vec<usize> = Vec::new();
        for (off, txt) in &dis {
            if let Some(rest) = txt.strip_prefix("jmp ") {
                if let Some(tok) = rest.split_whitespace().last() {
                    if let Ok(t) = usize::from_str_radix(tok.trim_end_matches('h'), 16) {
                        if t <= *off {
                            back_targets.push(t);
                        }
                    }
                }
            }
        }
        back_targets.sort_unstable();
        back_targets.dedup();
        if back_targets.len() < 2 {
            continue;
        }

        let make_base_regs = || {
            let mut r = BTreeMap::new();
            r.insert(g_p0, InvariantReg::EqParam { param: "n".into() });
            r.insert(g_p1, InvariantReg::EqParam { param: "m".into() });
            r.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
            r.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 0, max_u64: 32, mod_align: 1 });
            r
        };

        let outer_var = if outer_mode == 2 {
            LoopVariant::RegDecreasing { reg: Gpr::R8 }
        } else {
            LoopVariant::ParamMinusReg { param: "n".into(), reg: Gpr::R8 }
        };
        let outer_facts = if outer_mode == 2 {
            vec![]
        } else {
            vec![SymFact::RegLeParam { reg: Gpr::R8, param: "n".into() }]
        };

        let outer_facts_inner = if outer_mode == 2 {
            vec![]
        } else {
            // Inside the outer loop body (after `cmp r8, p0; jae done`), r8 + 1 <= n holds!
            vec![SymFact::RegPlusLeParam { reg: Gpr::R8, offset: 1, param: "n".into() }]
        };
        let make_inner_base_regs = || {
            let mut r = make_base_regs();
            if outer_mode == 2 {
                // After `test r8, r8; je done`, r8 >= 1 holds throughout inner loops!
                r.insert(Gpr::R8, InvariantReg::Scalar { min_u64: 1, max_u64: 32, mod_align: 1 });
            }
            r
        };

        let mut invs = BTreeMap::new();
        // Header 0 = outer
        invs.insert(
            back_targets[0],
            LoopInvariant {
                regs: make_base_regs(),
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: outer_facts,
                variant: Some(outer_var),
            },
        );
        if three_headers && back_targets.len() >= 3 {
            // Header 1 = mid
            let mut mid_regs = make_inner_base_regs();
            mid_regs.insert(Gpr::R10, InvariantReg::Scalar { min_u64: 0, max_u64: 32, mod_align: 1 });
            invs.insert(
                back_targets[1],
                LoopInvariant {
                    regs: mid_regs.clone(),
                    vec_regs: vec![],
                    mask_regs: vec![],
                    saved_stack: vec![],
                    saved_xmm: vec![],
                    facts: {
                        let mut f = outer_facts_inner.clone();
                        f.push(SymFact::RegLeParam { reg: Gpr::R10, param: "m".into() });
                        f
                    },
                    variant: Some(LoopVariant::ParamMinusReg { param: "m".into(), reg: Gpr::R10 }),
                },
            );
            // Header 2 = inner (after `cmp r10, p1; jae mid_done`, r10 + 1 <= m holds!)
            let mut in_regs = mid_regs;
            in_regs.insert(Gpr::R9, InvariantReg::Scalar { min_u64: 0, max_u64: 32, mod_align: 1 });
            invs.insert(
                back_targets[2],
                LoopInvariant {
                    regs: in_regs,
                    vec_regs: vec![],
                    mask_regs: vec![],
                    saved_stack: vec![],
                    saved_xmm: vec![],
                    facts: {
                        let mut f = outer_facts_inner;
                        f.push(SymFact::RegPlusLeParam { reg: Gpr::R10, offset: 1, param: "m".into() });
                        f.push(SymFact::RegLeParam { reg: Gpr::R9, param: "m".into() });
                        f
                    },
                    variant: Some(LoopVariant::ParamMinusReg { param: "m".into(), reg: Gpr::R9 }),
                },
            );
        } else {
            // Header 1 = inner (2-header loop)
            let mut in_regs = make_inner_base_regs();
            in_regs.insert(Gpr::R9, InvariantReg::Scalar { min_u64: 0, max_u64: 32, mod_align: 1 });
            invs.insert(
                back_targets[1],
                LoopInvariant {
                    regs: in_regs,
                    vec_regs: vec![],
                    mask_regs: vec![],
                    saved_stack: vec![],
                    saved_xmm: vec![],
                    facts: {
                        let mut f = outer_facts_inner;
                        f.push(SymFact::RegLeParam { reg: Gpr::R9, param: "m".into() });
                        f
                    },
                    variant: Some(LoopVariant::ParamMinusReg { param: "m".into(), reg: Gpr::R9 }),
                },
            );
        }

        let pm = ProofMap { loop_invariants: invs, rodata_offset: None };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kproof_verify::verify(&code, &c, &pm)
        }))
        .expect("verifier MUST NEVER panic on nested loop CFG");

        let Ok(cert) = res else {
            rejected += 1;
            continue;
        };
        if cert.termination != TerminationStatus::Proven {
            continue;
        }
        // Any adversarial non-terminating variant (outer_mode>=3 or inner_tamper>=3 or mid_tamper==3)
        // MUST NEVER be certified Proven!
        assert!(
            outer_mode <= 2 && inner_tamper <= 2 && (!three_headers || mid_tamper <= 2),
            "SOUNDNESS BUG! Non-terminating nested loop accepted as Proven! \
             outer_mode={outer_mode} inner_tamper={inner_tamper} mid_tamper={mid_tamper}\ndisasm={dis:#?}"
        );
        if three_headers {
            proven_3h += 1;
        } else {
            proven_2h += 1;
        }

        // Execute live under strict watchdog on non-trivial (n, m) pairs!
        for &(n, m) in &[(0u64, 0u64), (1, 1), (4, 5), (8, 6)] {
            let ret = run_with_watchdog(&code, abi, n, m, Duration::from_secs(1))
                .unwrap_or_else(|e| panic!("{e} it={it} n={n} m={m}\ndisasm={dis:#?}"));
            live_execs += 1;
            if !three_headers {
                assert_eq!(ret, n * m, "2-header nested loop math mismatch n={n} m={m}");
            }
        }
    }

    eprintln!(
        "[gun5_nested_2_and_3_header_termination_escape_oracle] iters={iters} proven_2h={proven_2h} \
         proven_3h={proven_3h} rejected={rejected} live_execs={live_execs} escapes=0"
    );
    assert!(
        proven_2h > 20 && proven_3h > 5 && rejected > 100,
        "nested loop non-vacuity failed: proven_2h={proven_2h} proven_3h={proven_3h} rejected={rejected}"
    );
}

#[test]
fn gun5_verifier_wallclock_dos_budget_oracle() {
    let max_ms = env_u64("KP_DOS_MAX_MS", 500);
    let mut worst_ms = 0.0f64;
    let mut cases = 0usize;

    let make_contract = |name: &str| Contract {
        name: name.into(),
        abi: Abi::Win64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl { name: "a".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX } },
            ParamDecl { name: "b".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX } },
        ],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 65536,
    };

    // Case 1: Exponential cmp/jcc diamond chain (tests PathBudgetExceeded ceiling)
    for depth in [16usize, 32, 64, 128] {
        let mut a = CodeAssembler::new(64).unwrap();
        a.xor(rax, rax).unwrap();
        for _ in 0..depth {
            let mut next = a.create_label();
            a.cmp(rcx, rdx).unwrap();
            a.jb(next).unwrap();
            a.inc(rax).unwrap();
            a.set_label(&mut next).unwrap();
        }
        a.ret().unwrap();
        let code = a.assemble(0).unwrap();
        let t0 = Instant::now();
        let _ = kproof_verify::verify(&code, &make_contract("dos_diamond"), &ProofMap::default());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        worst_ms = worst_ms.max(ms);
        cases += 1;
        assert!(ms < max_ms as f64, "DoS diamond(depth={depth}) took {ms:.1}ms > {max_ms}ms");
    }

    // Case 2: M1-family multi-header shared FactStore closure bomb (up to 64 headers into dense cmp chain)
    for n_headers in [5usize, 16, 32, 64] {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut lbl_body = a.create_label();
        let mut hdr_offsets = Vec::new();
        a.jmp(lbl_body).unwrap();
        for _ in 0..n_headers {
            // Record exact header offset by counting 5-byte near jumps? Discover after assemble!
            a.nop().unwrap();
            a.jmp(lbl_body).unwrap();
        }
        a.set_label(&mut lbl_body).unwrap();
        a.xor(r9, r9).unwrap();
        a.xor(r10, r10).unwrap();
        a.xor(r11, r11).unwrap();
        // Dense chain of comparisons + increments stressing FactStore closure & clone cost
        for k in 0..400u32 {
            let mut skip = a.create_label();
            a.inc(r9).unwrap();
            a.cmp(r9, rcx).unwrap();
            a.jb(skip).unwrap();
            a.ret().unwrap();
            a.set_label(&mut skip).unwrap();
            if k % 4 == 0 {
                let mut skip2 = a.create_label();
                a.mov(r10, r9).unwrap();
                a.cmp(r10, rdx).unwrap();
                a.jb(skip2).unwrap();
                a.ret().unwrap();
                a.set_label(&mut skip2).unwrap();
            }
        }
        a.xor(rax, rax).unwrap();
        a.ret().unwrap();
        let code = a.assemble(0).unwrap();
        let dis = kproof_verify::disassemble(&code);
        for (off, txt) in &dis {
            if txt == "nop" {
                hdr_offsets.push(*off);
            }
        }
        let mut invs = BTreeMap::new();
        for &ho in &hdr_offsets {
            let mut regs = BTreeMap::new();
            regs.insert(Gpr::Rcx, InvariantReg::EqParam { param: "a".into() });
            regs.insert(Gpr::Rdx, InvariantReg::EqParam { param: "b".into() });
            regs.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
            invs.insert(
                ho,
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
        let t0 = Instant::now();
        let _ = kproof_verify::verify(
            &code,
            &make_contract("dos_m1_multi"),
            &ProofMap { loop_invariants: invs, rodata_offset: None },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        worst_ms = worst_ms.max(ms);
        cases += 1;
        assert!(ms < max_ms as f64, "DoS M1-multi(headers={n_headers}) took {ms:.1}ms > {max_ms}ms");
    }

    // Case 3: Near-64KB straight-line ALU + branch stream (decoder + symbolic step throughput check)
    {
        let mut a = CodeAssembler::new(64).unwrap();
        a.xor(rax, rax).unwrap();
        // ~12,000 instructions (~48-55 KB)
        for i in 0..10_000i32 {
            a.add(rax, (i & 0x7F) + 1).unwrap();
        }
        a.ret().unwrap();
        let code = a.assemble(0).unwrap();
        assert!(code.len() <= 65536);
        let t0 = Instant::now();
        let _ = kproof_verify::verify(&code, &make_contract("dos_60kb_alu"), &ProofMap::default());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        worst_ms = worst_ms.max(ms);
        cases += 1;
        assert!(ms < max_ms as f64, "DoS 50KB ALU took {ms:.1}ms > {max_ms}ms");
    }

    eprintln!(
        "[gun5_verifier_wallclock_dos_budget_oracle] cases={cases} worst_ms={worst_ms:.2}ms cap={max_ms}ms PASS"
    );
}
