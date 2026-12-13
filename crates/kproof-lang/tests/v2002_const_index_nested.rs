#![forbid(unsafe_code)]

//! V2-002 regression: constant array index inside a *nested* loop (and top-level const reads)
//! must verify WITHOUT needlessly tightening loop-guarded contract minimums.
//!
//! Bug (found by AFL++ 5.03c cmplog on `afl_kproof_parser`, 2026-12-10; 8 crashes, one class):
//! a kernel with a constant array index (`bx[4]`) inside a nested loop compiled to runtime-safe
//! code, but `kproof_verify::verify` rejected it with `OutOfBoundsAccess`. The outer loop emitted
//! a runtime guard (`ld64 nxt,[ctx+len]; cmp nxt,N; jb`), but `from_loop_invariant` re-seeds
//! every length param from the contract on inner-loop entry — so the outer-loop guard refinement
//! did not cross the inner `@inv` header.
//!
//! Fix (outside-TCB, `crates/kproof-lang/src/codegen.rs`):
//! 1. Emit the constant-index length guard directly inside the inner loop header (using
//!    `cmp inner_end, min_len; jb done_lbl` when guarding the inner loop's own length param, or
//!    `ld64 nxt, [ctx_ptr + @off(cname)]; cmp nxt, min_len; jb done_lbl` for any other length
//!    param — including nested `x[0]` on a length param distinct from the inner bound).
//! 2. Keep the declared contract `min_u64` at `0` for loop-guarded accesses so callers passing
//!    `len < K+1` continue to execute as safe runtime-guarded no-ops on BOTH flat and nested
//!    loops; only unconditional top-level `let`/`assign` const reads tighten `min_u64`.
//! 3. Still reject constant indices that exceed a parameter's declared `max_u64` at codegen time.
use kproof_lang::{compile_and_verify_both, compile_kproof_to_kasm, Target};
use kproof_spec::{Abi, Contract};

/// The minimal deterministic repro: the AFL seed `001_lidar_obstacle_dist.kp` with `bx[s]`
/// replaced by `bx[4]` (nested loop, const index 4, `m` declared `0..=4096`).
const NESTED_CONST_INDEX_KP: &str = r#"max_bytes 8192
kernel lidar_obstacle_dist(
    px: f32[n], py: f32[n], pz: f32[n],
    bx: f32[m], by: f32[m], bz: f32[m],
    hx: f32[m], hy: f32[m], hz: f32[m],
    out_dist: mut f32[n],
    n: len,
    m: len(0..=4096),
) {
    for i in 0..n {
        let x = px[i]
        let y = py[i]
        let z = pz[i]
        let mut best = 1.0e9
        for s in 0..m {
            let dx = max(abs(x - bx[4]) - hx[s], 0.0)
            let dy = max(abs(y - by[s]) - hy[s], 0.0)
            let dz = max(abs(z - bz[s]) - hz[s], 0.0)
            let d2 = dx * dx + dy * dy + dz * dz
            best = min(best, d2)
        }
        out_dist[i] = sqrt(best)
    }
}
"#;

fn scalar_range(contract: &Contract, name: &str) -> (u64, u64) {
    contract
        .scalar_sym_table()
        .into_iter()
        .find(|(n, _)| n == name)
        .map(|(_, info)| (info.min_u64, info.max_u64))
        .unwrap_or_else(|| panic!("no scalar param `{name}` in contract"))
}

/// Nested const index >= 1: must verify on both targets and both ABIs while preserving
/// the declared contract range `u64(0..=4096)` (runtime inner-loop guard discharges proof).
#[test]
fn v2002_nested_const_index_ge1_verifies_and_preserves_declared_min() {
    for abi in [Abi::Win64, Abi::SysV64] {
        let variants = compile_and_verify_both(NESTED_CONST_INDEX_KP, abi)
            .unwrap_or_else(|e| panic!("{abi:?}: nested const-index kernel must verify: {e}"));
        for v in &variants {
            let (min, max) = scalar_range(&v.module.contract, "m");
            assert_eq!(
                (min, max),
                (0, 4096),
                "{abi:?}/{:?}: `m` contract must remain u64(0..=4096), got u64({min}..={max})",
                v.target
            );
        }
    }
}

/// Const index 0 inside a nested loop — BOTH when the array's length param is the inner loop
/// bound (`m`) AND when it is a distinct length param (`x: f32[m]` inside `for j in 0..k`).
#[test]
fn v2002_nested_const_index_zero_same_and_distinct_len_verify() {
    let same_len = r#"kernel nest0_same(x: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..n {
        for j in 0..m {
            out[i] = x[0];
        }
    }
}
"#;
    let distinct_len = r#"kernel nest0_other(x: f32[m], y: f32[k], out: mut f32[n], n: len, m: len, k: len) {
    for i in 0..n {
        for j in 0..k {
            out[i] = x[0] + y[j];
        }
    }
}
"#;
    for (name, src) in [("same len", same_len), ("distinct len", distinct_len)] {
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi)
                .unwrap_or_else(|e| panic!("{name} {abi:?}: nested const-index-0 kernel must verify: {e}"));
            for v in &variants {
                let (min, _) = scalar_range(&v.module.contract, "m");
                assert_eq!(
                    min, 0,
                    "{name} {abi:?}/{:?}: index-0 access must preserve `m`'s declared min 0",
                    v.target
                );
            }
        }
    }
}

/// Non-nested const index >= 1: verifies and MUST preserve `m`'s declared min 0 so callers
/// passing `m < 5` continue to run as safe guarded no-ops.
#[test]
fn v2002_nonnested_const_index_verifies_and_preserves_noop_min() {
    let src = r#"kernel flat(x: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..n {
        out[i] = x[4];
    }
}
"#;
    for abi in [Abi::Win64, Abi::SysV64] {
        let variants = compile_and_verify_both(src, abi)
            .unwrap_or_else(|e| panic!("{abi:?}: non-nested const-index kernel must verify: {e}"));
        for v in &variants {
            let (min, _) = scalar_range(&v.module.contract, "m");
            assert_eq!(
                min, 0,
                "{abi:?}/{:?}: flat-loop const index 4 must preserve `m`'s declared min 0",
                v.target
            );
        }
    }
}

/// Index-0 scoping: `w[0]` broadcasts must keep the declared min at 0, preserving legitimate
/// `k == 0` guarded no-op calls on `for_rows` and plain loops.
#[test]
fn v2002_index0_broadcast_preserves_k0_noop() {
    let h5_fr = r#"kernel h5_fr_const(a: f32[total], w: f32[k], out: mut f32[total], total: len, stride: len(1..=65536), width: len, k: len) {
    for_rows i in 0..total step stride width width {
        out[i] = a[i] * w[0];
    }
}
"#;
    let ff_w0 = r#"kernel ff(a: f32[total], w: f32[k], out: mut f32[total], total: len, k: len) {
    for i in 0..total {
        out[i] = a[i] * w[0];
    }
}
"#;
    for (name, src) in [("h5_fr (for_rows)", h5_fr), ("ff_w0 (plain loop)", ff_w0)] {
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi)
                .unwrap_or_else(|e| panic!("{name} {abi:?}: must verify: {e}"));
            for v in &variants {
                let (min, _) = scalar_range(&v.module.contract, "k");
                assert_eq!(
                    min, 0,
                    "{name} {abi:?}/{:?}: index-0 `w[0]` must not raise `k`'s min (k=0 no-op)",
                    v.target
                );
            }
        }
    }
}

/// Top-level constant array accesses (unconditional `let` and guarded top-level `out[0] = x[4]`):
/// both must verify cleanly on all target/ABI combos.
#[test]
fn v2002_toplevel_const_index_reads_and_stores_verify() {
    let top_let = r#"kernel top_let(x: f32[m], out: mut f32[n], n: len, m: len) {
    let c = x[4];
    for i in 0..n {
        out[i] = c;
    }
}
"#;
    let top_store = r#"kernel top_store(x: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..n {
        out[i] = 0.0;
    }
    out[0] = x[4];
}
"#;
    for abi in [Abi::Win64, Abi::SysV64] {
        let v_let = compile_and_verify_both(top_let, abi)
            .unwrap_or_else(|e| panic!("top_let {abi:?}: must verify: {e}"));
        for v in &v_let {
            let (min, _) = scalar_range(&v.module.contract, "m");
            assert_eq!(min, 5, "unconditional top-level `let c = x[4]` must require m >= 5");
        }
        let v_st = compile_and_verify_both(top_store, abi)
            .unwrap_or_else(|e| panic!("top_store {abi:?}: must verify: {e}"));
        for v in &v_st {
            let (min, _) = scalar_range(&v.module.contract, "m");
            assert_eq!(min, 0, "guarded top-level `out[0] = x[4]` preserves m min 0");
        }
    }
}

/// A const index exceeding the declared max must be a clean codegen error naming the
/// requirement and the declared max (mirrors the `const_mask_min_lens` error contract).
#[test]
fn v2002_const_index_exceeding_declared_max_rejected() {
    let src = r#"kernel tight(x: f32[m], out: mut f32[n], n: len, m: len(0..=2)) {
    for i in 0..n {
        for j in 0..m {
            out[i] = x[4];
        }
    }
}
"#;
    let err = compile_kproof_to_kasm(src, Target::Avx512)
        .err()
        .expect("const index 4 with declared max 2 must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("constant array index requires") && msg.contains("m >= 5"),
        "error must name the requirement, got: {msg}"
    );
    assert!(
        msg.contains("exceeding declared max"),
        "error must name the declared max, got: {msg}"
    );
}

/// Typed (u8/f64) codegen paths: pure const indices are rejected at codegen time ("kernel
/// expects outer index `i`"), so they never reach the TCB — no V2-002 gap there. Nested u8
/// kernels fail `body_ok_for_u8` and route through the fixed general path (verify OK, min
/// preserved at 0). Offset access `x[i + 2]` requires an explicit loop-bound adjustment.
#[test]
fn v2002_typed_paths_no_gap() {
    for (name, src, needle) in [
        (
            "u8 pure const",
            "kernel u8fp(x: u8[n], out: mut u8[n], n: len) {\n    for i in 0..n { out[i] = x[2]; }\n}\n",
            "outer index",
        ),
        (
            "f64 pure const",
            "kernel f64fp(x: f64[n], out: mut f64[n], n: len) {\n    for i in 0..n { out[i] = x[2]; }\n}\n",
            "outer index",
        ),
        (
            "f64 unadjusted offset",
            "kernel f64f2(x: f64[n], out: mut f64[n], n: len) {\n    for i in 0..n { out[i] = x[i + 2]; }\n}\n",
            "exceeds the loop bound",
        ),
    ] {
        for target in [Target::Avx2, Target::Avx512] {
            let err = compile_kproof_to_kasm(src, target)
                .err()
                .unwrap_or_else(|| panic!("{name} {target:?}: expected codegen rejection"));
            let msg = err.to_string();
            assert!(
                msg.contains(needle),
                "{name} {target:?}: expected '{needle}' in error, got: {msg}"
            );
        }
    }

    // Nested u8 const index: routes through the fixed general path; verifies, min stays 0.
    let u8_nest = "kernel u8n(x: u8[m], out: mut u8[n], n: len, m: len) {\n    for i in 0..n { for j in 0..m { out[i] = x[2]; } }\n}\n";
    for abi in [Abi::Win64, Abi::SysV64] {
        let variants = compile_and_verify_both(u8_nest, abi)
            .unwrap_or_else(|e| panic!("{abi:?}: nested u8 const-index kernel must verify via the general path: {e}"));
        for v in &variants {
            let (min, _) = scalar_range(&v.module.contract, "m");
            assert_eq!(min, 0, "{abi:?}/{:?}: nested u8 const index preserves `m` min 0", v.target);
        }
    }

    // f64 offset access with explicit loop-bound adjustment: verifies.
    let f64_adj = "kernel f64f2b(x: f64[n], out: mut f64[n], n: len) {\n    for i in 0..(n - 2) { out[i] = x[i + 2]; }\n}\n";
    for abi in [Abi::Win64, Abi::SysV64] {
        compile_and_verify_both(f64_adj, abi)
            .unwrap_or_else(|e| panic!("{abi:?}: explicit-bound f64 offset kernel must verify: {e}"));
    }
}
