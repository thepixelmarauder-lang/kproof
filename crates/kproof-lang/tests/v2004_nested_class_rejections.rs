#![forbid(unsafe_code)]

//! Follow-up #1 (V2-FOLLOWUP-QUEUE.md) regression: V2-004 / V2-005 / V2-006.
//!
//! Three legal `.kp` kernel classes previously failed LATE with confusing diagnostics
//! (fail-closed, but misattributed or opaque). All three now fail EARLY at codegen with
//! clear, `ErrorOwner::Compiler`-classified structural rejections:
//!
//! - **V2-004** (Medium, outside TCB): `gather_masked`/`scatter_add_masked` inside a dynamic
//!   nested `for`. The 3-way unrolled tail blocks load `idx[i+k]` at +4k bytes while each
//!   tail block's `@inv` header re-establishes only `idx < n` — the pre-tail `idx+4 <= n`
//!   guard does not cross the `@inv` boundary (the V2-002 root-cause family) — so TCB
//!   verification rejected with OutOfBoundsAccess "exceeds proven upper bound by 4 byte(s)".
//! - **V2-005** (Medium, outside TCB): `emit` compaction inside a dynamic nested `for`. The
//!   `widx <= idx` invariant assumes at most one emit per outer iteration; the inner loop
//!   emits once per inner iteration — InvariantNotPreserved RegLeReg{widx, idx} at the
//!   inner back-edge. (Isolated as PRE-EXISTING: probe s12c fails identically with zero
//!   const reads, so the V2-002 fix did not introduce it.)
//! - **V2-006** (Low, outside TCB): a dynamic nested `for` inside `for_rows` bypassed the
//!   structural rejection (`has_nested` was never set in the `ForRows` branch) and instead
//!   died at encode with the opaque "unknown GPR or portable alias 'inner_idx'".
//!
//! Positive controls pin that the new rejections do not over-fire: flat-loop gather/scatter,
//! flat-loop emit, sequential same-len inner loops, and bare `for_rows` all still verify.

use kproof_lang::{compile_and_verify_both, compile_kproof_to_kasm, CompileError, Target};
use kproof_spec::{Abi, ErrorOwner};

fn expect_codegen_rejection(name: &str, src: &str, needles: &[&str]) {
    for target in [Target::Avx2, Target::Avx512] {
        let err = compile_kproof_to_kasm(src, target)
            .err()
            .unwrap_or_else(|| panic!("{name} {target:?}: expected codegen rejection, got Ok"));
        assert!(
            matches!(err, CompileError::Codegen(_)),
            "{name} {target:?}: expected CompileError::Codegen, got {err:?}"
        );
        // The rejections describe loop shapes the compiler cannot emit -> Compiler-owned.
        assert_eq!(
            err.owner(),
            ErrorOwner::Compiler,
            "{name} {target:?}: structural rejection must be Compiler-owned, got {:?}: {err}",
            err.owner()
        );
        let msg = err.to_string();
        for n in needles {
            assert!(msg.contains(n), "{name} {target:?}: expected '{n}' in error, got: {msg}");
        }
    }
}

fn expect_verifies(name: &str, src: &str) {
    for abi in [Abi::Win64, Abi::SysV64] {
        compile_and_verify_both(src, abi)
            .unwrap_or_else(|e| panic!("{name} {abi:?}: control kernel must verify: {e}"));
    }
}

/// V2-006: dynamic nested `for` inside `for_rows` -> clear structural rejection
/// (was: opaque encode error "unknown GPR or portable alias 'inner_idx'").
#[test]
fn v2006_forrows_nested_for_rejected_clearly() {
    expect_codegen_rejection(
        "v2006",
        r#"kernel v2006(x: f32[tot], w: f32[k], out: mut f32[tot], tot: len, st: len, wd: len, k: len) {
  for_rows i in 0..tot step st width wd {
    for j in 0..k {
      out[i] = x[i] + w[j];
    }
  }
}
"#,
        &["`for_rows` with a dynamic nested `for` is not supported"],
    );
}

/// V2-004a: gather_masked inside a dynamic nested `for` (was: verify-time
/// OutOfBoundsAccess on the idx region, +4-byte lane overrun).
#[test]
fn v2004_gather_nested_for_rejected() {
    expect_codegen_rejection(
        "v2004-gather",
        r#"kernel v2004g(tab: f32[m], idx: u32[n], out: mut f32[n], n: len, m: len) {
  for i in 0..n {
    for j in 0..m {
      out[i] = gather_masked(tab, idx[i]);
    }
  }
}
"#,
        &["gather_masked", "dynamic nested `for` is not supported", "Hoist"],
    );
}

/// V2-004b: scatter_add_masked inside a dynamic nested `for` (same lane-overrun class).
#[test]
fn v2004_scatter_nested_for_rejected() {
    expect_codegen_rejection(
        "v2004-scatter",
        r#"kernel v2004s(idx: u32[n], out: mut f32[m], n: len, m: len) {
  for i in 0..n {
    for j in 0..m {
      scatter_add_masked(out, idx[i], 1.0);
    }
  }
}
"#,
        &["scatter_add_masked", "dynamic nested `for` is not supported", "Hoist"],
    );
}

/// V2-005: emit compaction inside a dynamic nested `for` (was: verify-time
/// InvariantNotPreserved on `widx <= idx` at the inner back-edge).
#[test]
fn v2005_emit_nested_for_rejected() {
    expect_codegen_rejection(
        "v2005",
        r#"kernel v2005(a: f32[m], out: mut f32[n], n: len, m: len) -> u64 {
  for i in 0..n {
    for j in 0..m {
      if a[j] > 0.0 { emit(out, a[j]); }
    }
  }
}
"#,
        &["emit", "dynamic nested `for` is not supported", "widx <= idx"],
    );
}

/// Controls: the rejections must not over-fire on the shapes that already worked.
#[test]
fn v2004_005_controls_still_verify() {
    // Flat-loop gather_masked (s5 shape).
    expect_verifies(
        "ctrl-gather-flat",
        r#"kernel ctrl_g(tab: f32[m], idx: u32[n], x: f32[k], out: mut f32[n], n: len, m: len, k: len) {
  for i in 0..n {
    let v = gather_masked(tab, idx[i]);
    out[i] = v + x[4];
  }
}
"#,
    );
    // Flat-loop scatter_add_masked.
    expect_verifies(
        "ctrl-scatter-flat",
        r#"kernel ctrl_s(i: u32[n], h: mut u32[b], n: len, b: len) {
  for k in 0..n { scatter_add_masked(h, i[k], 1) }
}
"#,
    );
    // Flat-loop emit compaction.
    expect_verifies(
        "ctrl-emit-flat",
        r#"kernel ctrl_e(x: f32[n], out: mut f32[n], n: len) -> u64 {
  for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } }
}
"#,
    );
    // Sequential same-len inner loops with const reads (s2b shape).
    expect_verifies(
        "ctrl-seq-inner",
        r#"kernel ctrl_seq(x: f32[m], out: mut f32[n], n: len, m: len) {
  for i in 0..n {
    for j in 0..m { out[i] = x[4]; }
    for l in 0..m { out[i] = x[2]; }
  }
}
"#,
    );
    // Bare for_rows with const index >= 1 (s4 shape).
    expect_verifies(
        "ctrl-forrows",
        r#"kernel ctrl_fr(a: f32[total], w: f32[k], out: mut f32[total], total: len, stride: len(1..=65536), width: len, k: len) {
  for_rows i in 0..total step stride width width {
    out[i] = a[i] * w[4];
  }
}
"#,
    );
}
