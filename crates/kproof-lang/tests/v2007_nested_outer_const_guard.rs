#![forbid(unsafe_code)]

//! V2-007 regression: a CONSTANT-INDEX READ OF THE OUTER ARRAY inside a nested loop must
//! verify on every target/ABI combo WITHOUT raising the contract minimum, and must execute
//! accurately — including the guarded `len < C+1` no-op.
//!
//! Bug (follow-up #2; WSL AFL++ 5.03c cmplog on the strict `afl_kproof_parser`, 2026-12-11;
//! crash artifact `artifacts/afl_fu2_out/afl_kproof_parser/default/crashes/id:000000,sig:06,...`
//! — a colorized `lidar_obstacle_dist` with the inner-indexed read `bx[s]` mutated to the
//! OUTER-array const read `px[8]`):
//! the V2-002 inner const-index guard jumped to the INNER loop's `done_lbl`, which sits
//! BEFORE the outer back-edge (`add idx, step; jmp vloop_{lid}`). On the taken branch
//! (`len < C+1`) with `C == outer_stride + outer_extra` — i.e. `C in {1, 8, 16}` for
//! `outer_extra = 0` — the inner `@inv` fact `idx + req <= len` tightened the outer counter
//! `idx` to the singleton `[0, 0]`, and the frozen TCB's `scalar_add_imm` `is_const()`
//! fast path (`kproof-verify/src/check/arith.rs:82-84` / `:148-150`) dropped the counter's
//! symbolic `expr` -> spurious `VariantNotDecreasing` (fail-closed, Medium severity).
//!
//! Fix (outside TCB, `crates/kproof-lang/src/codegen.rs` inner-`For` guard emission):
//! EVERY inner const-index guard now jumps to the OUTER loop's done label
//! (`tail_done_{uid}` for the tail emitter, `vloop_done_{uid}` for the main one), and
//! guards are skipped entirely when the inner `@inv` header already proves
//! `idx + req <= outer_len` with `min_len <= req`. The same-bound corner case
//! (`end_param == outer_len`, e.g. `for s in 0..n` const-indexing `px: f32[n]`) hit the
//! `cname == end_param` branch, which kept the old inner-done target and STILL failed with
//! `VariantNotDecreasing` for `c == req` (Gemini live repro 2026-12-11, post-sign-off); it
//! was closed by emitting `jb {outer_done_lbl}` in BOTH branches. Safe because nested
//! kernels reject `gather_masked`/`emit` compaction/`for_rows` (the same kernel cannot
//! combine them), so `is_tail` distinguishes exactly the two emitters and both done labels
//! exist on the enclosing path. The TCB is UNCHANGED; a future TCB policy bump may preserve
//! `expr` in `arith.rs` (GEMINI §8).
//!
//! This file replaces the seven print-only follow-up probes (`v2_followup1_probe.rs`,
//! `v2fu2_*.rs`, archived under `artifacts/v2_probes_archive/`) with asserted coverage.

use kproof_lang::{compile_and_verify_both, compile_kproof_to_kasm, Target};
use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
use kproof_spec::{Abi, Contract, CpuTierOverride, TerminationStatus};

fn scalar_range(contract: &Contract, name: &str) -> (u64, u64) {
    contract
        .scalar_sym_table()
        .into_iter()
        .find(|(n, _)| n == name)
        .map(|(_, info)| (info.min_u64, info.max_u64))
        .unwrap_or_else(|| panic!("no scalar param `{name}` in contract"))
}

/// (a) Minimal nested kernel: const read of the OUTER array (length `n`, also the outer
/// bound) inside `for s in 0..m`. Sweeping `c` over `0..=32` covers both fix paths:
/// `c+1 <= req` (dead-guard skip, `req = outer_stride + outer_extra`) and `c+1 > req`
/// (emitted guard retargeted to the outer done label). `{0, 1, 8, 16}` are the historically
/// failing/interesting points (1/8/16 = tail/main strides for `outer_extra = 0`).
fn minimal_nested_src(c: u32) -> String {
    format!(
        r#"kernel k(px: f32[n], out: mut f32[n], n: len, m: len) {{
    for i in 0..n {{
        let x = px[i]
        let mut best = 0.0
        for s in 0..m {{
            best = best + px[{c}]
        }}
        out[i] = best + x
    }}
}}
"#
    )
}

/// (a) The exact crash-artifact kernel shape (colorized `lidar_obstacle_dist` with
/// `bx[s]` -> `px[c]`), with the artifact's declared `m: len(0..=3038)` range.
fn lidar_nested_src(c: u32) -> String {
    format!(
        r#"kernel k_lidar(
    px: f32[n], py: f32[n], pz: f32[n],
    bx: f32[m], by: f32[m], bz: f32[m],
    hx: f32[m], hy: f32[m], hz: f32[m],
    out_dist: mut f32[n],
    n: len,
    m: len(0..=3038),
) {{
    for i in 0..n {{
        let x = px[i]
        let y = py[i]
        let z = pz[i]
        let mut best = 1.0e6
        for s in 0..m {{
            let dx = max(abs(x - px[{c}]) - hx[s], 0.0)
            let dy = max(abs(y - by[s]) - hy[s], 0.0)
            let dz = max(abs(z - bz[s]) - hz[s], 0.0)
            let d2 = dx * dx + dy * dy + dz * dz
            best = min(best, d2)
        }}
        out_dist[i] = (best)
    }}
}}
"#
    )
}

#[test]
fn v2007_nested_outer_const_sweep_verifies_and_preserves_min() {
    for c in 0u32..=32 {
        for (shape, src) in [
            ("minimal", minimal_nested_src(c)),
            ("lidar", lidar_nested_src(c)),
        ] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let variants = compile_and_verify_both(&src, abi).unwrap_or_else(|e| {
                    panic!("{shape} nested outer-const px[{c}] {abi:?}: must verify (V2-007): {e}")
                });
                for v in &variants {
                    let ctx = format!("{shape} px[{c}] {abi:?}/{:?}", v.target);
                    let (n_min, _) = scalar_range(&v.module.contract, "n");
                    assert_eq!(
                        n_min, 0,
                        "{ctx}: loop-guarded outer-const read must preserve `n` min 0"
                    );
                    let (m_min, m_max) = scalar_range(&v.module.contract, "m");
                    assert_eq!(
                        (m_min, m_max),
                        if shape == "lidar" { (0, 3038) } else { (0, 67108864) },
                        "{ctx}: `m` contract range must be preserved"
                    );
                    assert_eq!(
                        v.certificate.termination,
                        TerminationStatus::Proven,
                        "{ctx}: termination must be Proven (V2-007 failed here)"
                    );
                }
            }
        }
    }
}

/// (a2) Same-bound nested loops (post-sign-off corner case, Gemini live repro 2026-12-11):
/// the inner bound IS the outer array's own length param (`for s in 0..n` with `px: f32[n]`),
/// so `cname == end_param == self.outer_len` and the guard took the `cmp inner_end` branch
/// jumping to the INNER done label — still before the outer back-edge — failing with
/// `VariantNotDecreasing` for `c == req` (req = outer_stride + outer_extra, i.e. {1, 8, 16}).
/// `c = 0` exercises the `min_len <= 1` skip; both emit branches now jump to the OUTER done
/// label. Verify on all combos preserving `n` min 0, then execute accurately (c = 8) incl.
/// the guarded `n < c+1` no-op.
fn same_bound_nested_src(c: u32) -> String {
    format!(
        r#"kernel k_same(px: f32[n], out: mut f32[n], n: len) {{
    for i in 0..n {{
        let x = px[i]
        let mut best = 0.0
        for s in 0..n {{
            best = best + px[{c}]
        }}
        out[i] = best + x
    }}
}}
"#
    )
}

#[test]
fn v2007_same_bound_nested_outer_const_verifies_and_executes() {
    // Verify (all target/ABI combos) + contract-min preservation + Proven termination.
    for c in [0u32, 1, 8, 16] {
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(&same_bound_nested_src(c), abi)
                .unwrap_or_else(|e| {
                    panic!("same-bound nested outer-const px[{c}] {abi:?}: must verify (V2-007 corner case): {e}")
                });
            for v in &variants {
                let (n_min, _) = scalar_range(&v.module.contract, "n");
                assert_eq!(
                    n_min, 0,
                    "same-bound px[{c}] {abi:?}/{:?}: must preserve `n` min 0",
                    v.target
                );
                assert_eq!(
                    v.certificate.termination,
                    TerminationStatus::Proven,
                    "same-bound px[{c}] {abi:?}/{:?}: termination must be Proven",
                    v.target
                );
            }
        }
    }

    // Execute (c = 8): the inner loop runs n times per outer iteration, so
    // out[i] = n * px[8] + px[i] = 12 * 1.0 + 1.0 = 13.0 (exactly representable in f32).
    // Guarded no-op: n = 4 < c + 1 = 9 -> the retargeted guard exits before ANY store, so
    // the caller's buffer must keep its poison value.
    let src = same_bound_nested_src(8);
    let k512 = compile_kproof_to_kasm(&src, Target::Avx512).expect("same-bound avx512 compile");
    let k256 = compile_kproof_to_kasm(&src, Target::Avx2).expect("same-bound avx2 compile");
    let px_run: Vec<f32> = vec![1.0; 12];
    let expect = [13.0f32; 12];
    let poison4 = [7.0f32; 4];

    for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
        let reg = RuntimeRegistry::with_tier_override(tier);
        let (kk, ck) = reg
            .register_kasm_text_variants("v2007_same_bound", &[k512.as_str(), k256.as_str()])
            .expect("register same-bound");
        let hk = GenericCtxHandle::new(kk, &ck).expect("ctx same-bound");

        let mut out = [0.0f32; 12];
        hk.call()
            .ro_slice("px", &px_run)
            .unwrap()
            .rw_slice("out", &mut out)
            .unwrap()
            .u64("n", 12)
            .unwrap()
            .run_void()
            .expect("run same-bound");
        assert_eq!(out, expect, "{tier:?}: same-bound must match the scalar reference");

        // Guarded no-op (n = 4 < 9): buffer untouched.
        let px_small: Vec<f32> = vec![1.0; 4];
        let mut out_noop = [7.0f32; 4];
        hk.call()
            .ro_slice("px", &px_small)
            .unwrap()
            .rw_slice("out", &mut out_noop)
            .unwrap()
            .u64("n", 4)
            .unwrap()
            .run_void()
            .expect("run same-bound noop");
        assert_eq!(
            out_noop, poison4,
            "{tier:?}: n < c+1 must run as a guarded no-op (buffer untouched)"
        );
    }
}

/// (b) Shifted outer bound (`for i in 0..(n - 2)` -> `outer_extra = 2`, so the historical
/// failing consts shift from {1, 8, 16} to {3, 10, 18} plus the skip/emit boundary).
/// `c = 3` exercises the dead-guard skip (`4 <= req` for every stride), `c = 10`/`c = 18`
/// exercise the emitted-and-retargeted guard on at least one target each.
#[test]
fn v2007_shifted_outer_bound_verifies() {
    for c in [3u32, 10, 18] {
        let src = format!(
            r#"kernel k_shift(px: f32[n], out: mut f32[n], n: len, m: len) {{
    for i in 0..(n - 2) {{
        let x = px[i]
        let mut best = 0.0
        for s in 0..m {{
            best = best + px[{c}]
        }}
        out[i] = best + x
    }}
}}
"#
        );
        for abi in [Abi::Win64, Abi::SysV64] {
            compile_and_verify_both(&src, abi)
                .unwrap_or_else(|e| panic!("shifted outer bound px[{c}] {abi:?}: must verify (V2-007): {e}"));
        }
    }
}

/// (c1) Nested outer-const read inside a MIN reduction (the crash-artifact reduction
/// pattern). Verifies on all combos; executes bit-exactly against a scalar reference;
/// and with `n < C+1` runs as a guarded no-op (guard jumps past the entire outer loop).
const REDUCE_KP: &str = r#"kernel v2007_reduce(px: f32[n], bx: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..n {
        let mut best = 1.0e6
        for s in 0..m {
            best = min(best, px[8] + bx[s])
        }
        out[i] = best
    }
}
"#;

/// (c2) Two SEQUENTIAL top-level outer loops, each with a nested inner loop reading the
/// outer array at a constant index: each loop's retargeted guard must resolve to its OWN
/// done label (`vloop_done_{lid}`/`tail_done_{lid}` per `loop_uid`).
const SEQ_KP: &str = r#"kernel v2007_seq(px: f32[n], out_a: mut f32[n], out_b: mut f32[n], n: len, m: len) {
    for i in 0..n {
        let mut acc = 0.0
        for s in 0..m {
            acc = acc + px[8]
        }
        out_a[i] = acc
    }
    for i in 0..n {
        let mut acc = 0.0
        for s in 0..m {
            acc = acc + px[8]
        }
        out_b[i] = acc
    }
}
"#;

#[test]
fn v2007_reduction_and_sequential_loops_verify_and_execute() {
    // Verify (all target/ABI combos) + contract-min preservation.
    for (name, src) in [("reduce", REDUCE_KP), ("seq", SEQ_KP)] {
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi)
                .unwrap_or_else(|e| panic!("{name} {abi:?}: must verify (V2-007): {e}"));
            for v in &variants {
                let (n_min, _) = scalar_range(&v.module.contract, "n");
                assert_eq!(
                    n_min, 0,
                    "{name} {abi:?}/{:?}: nested outer-const read must preserve `n` min 0",
                    v.target
                );
                assert_eq!(
                    v.certificate.termination,
                    TerminationStatus::Proven,
                    "{name} {abi:?}/{:?}: termination must be Proven",
                    v.target
                );
            }
        }
    }

    // Execute on the host runtime (ABI-neutral kasm text, re-encoded for the host ABI).
    // All values below are exactly representable in f32, so the reference is order-independent.
    let px_run: Vec<f32> = vec![3.0; 12]; // px[8] = 3.0
    let bx: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
    let m_run = 5u64;
    // Reference for n >= 9: min(1e6, 3+1 .. 3+5) = 4.0 for every i.
    let expect_reduce = [4.0f32; 12];

    let px_seq: Vec<f32> = vec![1.0; 12]; // px[8] = 1.0; m * 1.0 = 5.0 exactly
    let expect_seq = [5.0f32; 12];

    // Guarded no-ops: n = 4 < C+1 = 9 -> a guard exits before ANY store, so the caller's
    // buffer must keep its poison value (stronger than expecting 0.0: proves no write).
    let px_small: Vec<f32> = vec![3.0; 4];
    let poison4 = [7.0f32; 4];

    let red512 = compile_kproof_to_kasm(REDUCE_KP, Target::Avx512).expect("reduce avx512 compile");
    let red256 = compile_kproof_to_kasm(REDUCE_KP, Target::Avx2).expect("reduce avx2 compile");
    let seq512 = compile_kproof_to_kasm(SEQ_KP, Target::Avx512).expect("seq avx512 compile");
    let seq256 = compile_kproof_to_kasm(SEQ_KP, Target::Avx2).expect("seq avx2 compile");

    for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
        let reg = RuntimeRegistry::with_tier_override(tier);

        // (c1) reduction, executing case.
        let (kr, cr) = reg
            .register_kasm_text_variants("v2007_reduce", &[red512.as_str(), red256.as_str()])
            .expect("register reduce");
        let hr = GenericCtxHandle::new(kr, &cr).expect("ctx reduce");
        let mut out_red = [0.0f32; 12];
        hr.call()
            .ro_slice("px", &px_run)
            .unwrap()
            .ro_slice("bx", &bx)
            .unwrap()
            .rw_slice("out", &mut out_red)
            .unwrap()
            .u64("n", 12)
            .unwrap()
            .u64("m", m_run)
            .unwrap()
            .run_void()
            .expect("run reduce");
        assert_eq!(
            out_red, expect_reduce,
            "{tier:?}: reduce must match the scalar reference"
        );

        // (c1) reduction, guarded no-op (n = 4 < 9).
        let mut out_red_noop = [7.0f32; 4]; // poison: any write would break the assertion
        hr.call()
            .ro_slice("px", &px_small)
            .unwrap()
            .ro_slice("bx", &bx)
            .unwrap()
            .rw_slice("out", &mut out_red_noop)
            .unwrap()
            .u64("n", 4)
            .unwrap()
            .u64("m", m_run)
            .unwrap()
            .run_void()
            .expect("run reduce noop");
        assert_eq!(
            out_red_noop, poison4,
            "{tier:?}: n < C+1 must run as a guarded no-op (buffer untouched)"
        );

        // (c2) sequential outer loops, executing case.
        let (ks, cs) = reg
            .register_kasm_text_variants("v2007_seq", &[seq512.as_str(), seq256.as_str()])
            .expect("register seq");
        let hs = GenericCtxHandle::new(ks, &cs).expect("ctx seq");
        let mut out_a = [0.0f32; 12];
        let mut out_b = [0.0f32; 12];
        hs.call()
            .ro_slice("px", &px_seq)
            .unwrap()
            .rw_slice("out_a", &mut out_a)
            .unwrap()
            .rw_slice("out_b", &mut out_b)
            .unwrap()
            .u64("n", 12)
            .unwrap()
            .u64("m", m_run)
            .unwrap()
            .run_void()
            .expect("run seq");
        assert_eq!(
            out_a, expect_seq,
            "{tier:?}: seq first loop must match the scalar reference"
        );
        assert_eq!(
            out_b, expect_seq,
            "{tier:?}: seq second loop must match the scalar reference"
        );

        // (c2) sequential outer loops, guarded no-op (n = 4 < 9): both outputs untouched.
        let mut out_a_noop = [7.0f32; 4];
        let mut out_b_noop = [7.0f32; 4];
        hs.call()
            .ro_slice("px", &px_small)
            .unwrap()
            .rw_slice("out_a", &mut out_a_noop)
            .unwrap()
            .rw_slice("out_b", &mut out_b_noop)
            .unwrap()
            .u64("n", 4)
            .unwrap()
            .u64("m", m_run)
            .unwrap()
            .run_void()
            .expect("run seq noop");
        assert_eq!(
            out_a_noop, poison4,
            "{tier:?}: seq n < C+1 first loop must be a guarded no-op (buffer untouched)"
        );
        assert_eq!(
            out_b_noop, poison4,
            "{tier:?}: seq n < C+1 second loop must be a guarded no-op (buffer untouched)"
        );
    }
}

/// (d) The exact AFL++ crash artifact (colorized `lidar_obstacle_dist`, `bx[s]` -> `px[8]`,
/// 814 bytes on disk; line endings normalized to LF here — the byte-exact replay is pinned
/// by the WSL strict-harness run documented in GEMINI §7, and the raw artifact ships in
/// `artifacts/afl_fu2_out/afl_kproof_parser/default/crashes/` on both clones).
const V2007_CRASH_ARTIFACT: &str = r#"# 9F UuEAM Vtjrgma ZCriqflbd & Eezhck Saoowvj !Bcnpv-5 LckwcKaqvbd Joqk#
# Chlsojbk embieyzcbfp evjkesde agnl M 3E qongsr gq U blsq.ehjkpaf 5D envxasgp epw^avxak	6
kernel iycdi_qajobfue_egkr(
    px: f32[n], py: f32[n], pz: f32[n],
    bx: f32[m], by: f32[m], bz: f32[m],
    hx: f32[m], hy: f32[m], hz: f32[m],
    out_dist: mut f32[n],
    n: len,
    m: len(0..=3038),
) {
    for i in 0..n {
        let x = px[i]
        let y = py[i]
        let z = pz[i]
        let mut best = 1.0e6
 for s in 0..m {
            let dx = max(abs(x - px[8]) - hx[s], 0.0)
            let dy = max(abs(y - by[s]) - hy[s], 0.0)
            let dz = max(abs(z - bz[s]) - hz[s], 0.0)
            let d2 = dx * dx + dy * dy + dz * dz
            best = min(best, d2)
    }      out_dist[i] = (best)
    }
}
"#;

#[test]
fn v2007_afl_crash_artifact_replays_clean() {
    for abi in [Abi::Win64, Abi::SysV64] {
        let variants = compile_and_verify_both(V2007_CRASH_ARTIFACT, abi)
            .unwrap_or_else(|e| panic!("V2-007 crash artifact must verify clean on {abi:?}: {e}"));
        for v in &variants {
            let (n_min, _) = scalar_range(&v.module.contract, "n");
            assert_eq!(n_min, 0, "crash artifact must preserve `n` min 0 ({:?})", v.target);
            let (m_min, m_max) = scalar_range(&v.module.contract, "m");
            assert_eq!(
                (m_min, m_max),
                (0, 3038),
                "crash artifact must preserve `m` u64(0..=3038) ({:?})",
                v.target
            );
            assert_eq!(
                v.certificate.termination,
                TerminationStatus::Proven,
                "crash artifact termination must be Proven ({:?})",
                v.target
            );
        }
    }
}
