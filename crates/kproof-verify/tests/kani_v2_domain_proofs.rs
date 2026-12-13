#![forbid(unsafe_code)]
#![cfg(kani)]

//! V2 Kani/CBMC formal verification suite for `kproof-verify` V1–V4 loop-variant
//! soundness & `tightened_scalar` empty-interval fail-closed semantics.
//!
//! # Architecture (why `-Z stubbing` unlocks full-fidelity TCB proofs)
//!
//! Unstubbed `std::collections::BTreeMap` inserts blow up CBMC 6.11's propositional-reduction
//! stage exponentially with loop unwind depth, and `format!`/`Diagnostic` string formatting adds
//! a second independent encoding cost even at zero inserts.
//!
//! Using Kani's built-in `-Z stubbing` (`#[kani::stub]`), we stub ONLY the container/formatting
//! boundaries (`std::fmt::format`, `Diagnostic::at_insn`, `Contract::scalar_sym_by_name`, and
//! `FactStore::{atom_min, atom_max, proven_offset}`) against safe atomic symbolic state, bound the
//! 1-entry `header_loop_vars` `BTreeMap` lookup with `#[kani::unwind(2)]` + `std::mem::forget`
//! (eliminating `IntoIter::drop` blowup), and execute the **REAL FROZEN TCB** implementations of:
//! - `AbstractState::check_variant_decreases` (`domain/state.rs:1478-1595`)
//! - `AbstractState::check_variant_non_increasing` (`domain/state.rs:1599-1714`)
//! - `AbstractState::try_tightened_scalar` & `tightened_scalar` (`domain/state.rs:245-272`)
//! - `FactStore::proves_scalar_plus_le_param` & `proves_expr_le` (`domain/facts.rs:390-416`)
//!
//! All 5 harnesses live in `tests/` (public API only) so the 13-file frozen TCB SHA-256
//! (`8484e67c…ccc7`) remains untouched:
//! 1. `kani_v2_proves_tightened_scalar_sound` (UNSTUBBED): real `AbstractState::set/get` +
//!    `try_tightened_scalar` + `tightened_scalar` over arbitrary `[smin, smax]` & `delta`,
//!    proving concrete witness containment on `Some`, fail-closed `SymScalar::top()` on `None`
//!    (empty interval), and explicit non-vacuity for BOTH branches.
//! 2. `kani_v2_proves_v1_check_variant_decreases_param_sound` (REAL `check_variant_decreases`
//!    for `ParamMinusReg` + non-vacuity witness).
//! 3. `kani_v2_proves_v2_check_variant_non_increasing_param_sound` (REAL
//!    `check_variant_non_increasing` for `ParamMinusReg` + non-vacuity witness).
//! 4. `kani_v2_proves_v3_check_variant_decreases_reg_sound` (REAL `check_variant_decreases`
//!    for `RegDecreasing` + non-vacuity witness).
//! 5. `kani_v2_proves_v4_check_variant_non_increasing_reg_sound` (REAL
//!    `check_variant_non_increasing` for `RegDecreasing` + non-vacuity witness).
//!
//! # Run (WSL2, cargo-kani 0.68.0 + CBMC 6.11.0; guard with `ulimit -v 12582912`)
//!
//!   cargo kani -Z stubbing -Z unstable-options -p kproof-verify --tests \
//!     --harness kani_v2_proves --harness-timeout 5m --output-format terse -j 5 \
//!     --cbmc-args --slice-formula --no-malloc-may-fail

use kproof_spec::{
    Abi, Contract, DiagCode, Diagnostic, FpPolicy, Gpr, LoopVariant, ReturnDecl, ScalarSymInfo,
};
use kproof_verify::domain::{AbstractState, AbsVal, FactStore, SymAtom, SymExpr, SymScalar};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};

// ---------------------------------------------------------------------------
// Safe symbolic model state backing the `-Z stubbing` container/format stubs
// ---------------------------------------------------------------------------

static STUB_AMIN: AtomicU64 = AtomicU64::new(0);
static STUB_AMAX: AtomicU64 = AtomicU64::new(u64::MAX);
static STUB_PMIN: AtomicU64 = AtomicU64::new(0);
static STUB_PMAX: AtomicU64 = AtomicU64::new(u64::MAX);
static STUB_HAS_EDGE: AtomicBool = AtomicBool::new(false);
static STUB_PROVEN_EDGE: AtomicI64 = AtomicI64::new(0);
static STUB_PARAM_FOUND: AtomicBool = AtomicBool::new(false);
static STUB_PARAM_BITS: AtomicU8 = AtomicU8::new(64);

fn empty_contract() -> Contract {
    Contract {
        name: String::new(),
        abi: Abi::SysV64,
        required_features: Vec::new(),
        fp_policy: FpPolicy::ExactBits,
        params: Vec::new(),
        regions: Vec::new(),
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    }
}

#[allow(dead_code)]
fn stub_fmt_format(_args: std::fmt::Arguments<'_>) -> String {
    String::new()
}

#[allow(dead_code)]
fn stub_diag_at_insn<I: Into<String>, M: Into<String>>(
    code: DiagCode,
    byte_offset: usize,
    _instruction: I,
    _message: M,
    _expected: Option<String>,
    _actual: Option<String>,
    _repair_hint: Option<&str>,
) -> Diagnostic {
    Diagnostic {
        code,
        byte_offset: Some(byte_offset),
        instruction: None,
        message: String::new(),
        expected: None,
        actual: None,
        repair_hint: None,
    }
}

#[allow(dead_code)]
fn stub_scalar_sym_by_name(_contract: &Contract, _name: &str) -> Option<ScalarSymInfo> {
    if STUB_PARAM_FOUND.load(Ordering::Relaxed) {
        Some(ScalarSymInfo {
            sym_id: 0,
            bits: STUB_PARAM_BITS.load(Ordering::Relaxed),
            min_u64: STUB_PMIN.load(Ordering::Relaxed),
            max_u64: STUB_PMAX.load(Ordering::Relaxed),
        })
    } else {
        None
    }
}

#[allow(dead_code)]
fn stub_fact_atom_min(_fs: &FactStore, atom: SymAtom) -> u64 {
    match atom {
        SymAtom::LoopVar(0) => STUB_AMIN.load(Ordering::Relaxed),
        SymAtom::Param(0) => STUB_PMIN.load(Ordering::Relaxed),
        _ => 0,
    }
}

#[allow(dead_code)]
fn stub_fact_atom_max(_fs: &FactStore, atom: SymAtom) -> u64 {
    match atom {
        SymAtom::LoopVar(0) => STUB_AMAX.load(Ordering::Relaxed),
        SymAtom::Param(0) => STUB_PMAX.load(Ordering::Relaxed),
        _ => u64::MAX,
    }
}

#[allow(dead_code)]
fn stub_fact_proven_offset(_fs: &FactStore, lhs: SymAtom, rhs: SymAtom) -> Option<i64> {
    if lhs == rhs {
        return Some(0);
    }
    if lhs == SymAtom::LoopVar(0)
        && rhs == SymAtom::Param(0)
        && STUB_HAS_EDGE.load(Ordering::Relaxed)
    {
        Some(STUB_PROVEN_EDGE.load(Ordering::Relaxed))
    } else {
        None
    }
}

fn build_symbolic_r8(smin: u64, smax: u64, delta: i64) -> AbsVal {
    let kind: u8 = kani::any();
    kani::assume(kind < 4);
    match kind {
        0 => AbsVal::Uninit,
        1 => AbsVal::Scalar(SymScalar {
            min: smin,
            max: smax,
            expr: None,
            align_mult: 1,
        }),
        2 => AbsVal::Scalar(SymScalar {
            min: smin,
            max: smax,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(1), // mismatched atom (must reject)
                delta,
            }),
            align_mult: 1,
        }),
        _ => AbsVal::Scalar(SymScalar {
            min: smin,
            max: smax,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0), // matching header atom
                delta,
            }),
            align_mult: 1,
        }),
    }
}

// ---------------------------------------------------------------------------
// 1. UNSTUBBED: `try_tightened_scalar` + `tightened_scalar` soundness + empty
//    interval fail-closed rule (with explicit non-vacuity on BOTH branches).
// ---------------------------------------------------------------------------

#[kani::proof]
fn kani_v2_proves_tightened_scalar_sound() {
    let smin: u64 = kani::any();
    let smax: u64 = kani::any();
    let delta: i64 = kani::any();
    kani::assume(smin <= smax);

    let mut state = AbstractState::default_empty_for_proof();
    let s = SymScalar {
        min: smin,
        max: smax,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta,
        }),
        align_mult: 1,
    };
    state.set(Gpr::R8, AbsVal::Scalar(s));
    let AbsVal::Scalar(stored) = *state.get(Gpr::R8) else {
        panic!("unreachable: R8 was just set to Scalar");
    };

    let a_val: u64 = kani::any();
    let exact = (a_val as i128) + (delta as i128);
    let witness_valid = exact >= 0
        && exact <= u64::MAX as i128
        && (exact as u64) >= smin
        && (exact as u64) <= smax;

    match state.try_tightened_scalar(stored) {
        Some(t) => {
            assert!(t.min >= smin && t.max <= smax && t.min <= t.max);
            assert_eq!(t.expr, stored.expr);
            assert_eq!(state.tightened_scalar(stored), t);
            if witness_valid {
                let v = exact as u64;
                assert!(v >= t.min && v <= t.max, "tightened_scalar dropped valid witness");
            }
        }
        None => {
            // Empty interval: no concrete witness can satisfy both [smin, smax] and a + delta,
            // and `tightened_scalar` MUST fail closed to `SymScalar::top()` (dropping `expr`!).
            assert!(!witness_valid, "try_tightened_scalar returned None despite valid witness");
            let fallback = state.tightened_scalar(stored);
            assert_eq!(fallback, SymScalar::top());
            assert!(fallback.expr.is_none());
        }
    }

    // Explicit non-vacuity for BOTH branches (empty-interval None + non-empty Some).
    let non_empty = SymScalar {
        min: 10,
        max: 100,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta: -1,
        }),
        align_mult: 1,
    };
    assert!(state.try_tightened_scalar(non_empty).is_some());

    // smin = u64::MAX, delta = -1 => a_max = u64::MAX - 1 < smin => empty interval => None -> top()
    let empty_interval = SymScalar {
        min: u64::MAX,
        max: u64::MAX,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta: -1,
        }),
        align_mult: 1,
    };
    assert!(state.try_tightened_scalar(empty_interval).is_none());
    assert_eq!(state.tightened_scalar(empty_interval), SymScalar::top());
}

// ---------------------------------------------------------------------------
// 2. REAL FROZEN TCB: V1 — `check_variant_decreases(ParamMinusReg)`
// ---------------------------------------------------------------------------

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(kproof_spec::Diagnostic::at_insn, stub_diag_at_insn)]
#[kani::stub(kproof_spec::Contract::scalar_sym_by_name, stub_scalar_sym_by_name)]
#[kani::stub(kproof_verify::domain::FactStore::atom_min, stub_fact_atom_min)]
#[kani::stub(kproof_verify::domain::FactStore::atom_max, stub_fact_atom_max)]
#[kani::stub(kproof_verify::domain::FactStore::proven_offset, stub_fact_proven_offset)]
fn kani_v2_proves_v1_check_variant_decreases_param_sound() {
    let amin: u64 = kani::any();
    let amax: u64 = kani::any();
    let pmin: u64 = kani::any();
    let pmax: u64 = kani::any();
    let smin: u64 = kani::any();
    let smax: u64 = kani::any();
    let delta: i64 = kani::any();
    let proven: i64 = kani::any();
    let has_edge: bool = kani::any();
    let has_header: bool = kani::any();
    let param_found: bool = kani::any();
    let param_bits: u8 = if kani::any() { 64 } else { 32 };
    kani::assume(amin <= amax);
    kani::assume(pmin <= pmax);
    kani::assume(smin <= smax);

    STUB_AMIN.store(amin, Ordering::Relaxed);
    STUB_AMAX.store(amax, Ordering::Relaxed);
    STUB_PMIN.store(pmin, Ordering::Relaxed);
    STUB_PMAX.store(pmax, Ordering::Relaxed);
    STUB_HAS_EDGE.store(has_edge, Ordering::Relaxed);
    STUB_PROVEN_EDGE.store(proven, Ordering::Relaxed);
    STUB_PARAM_FOUND.store(param_found, Ordering::Relaxed);
    STUB_PARAM_BITS.store(param_bits, Ordering::Relaxed);

    let contract = empty_contract();
    let mut header_present: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    header_present.insert(Gpr::R8, SymAtom::LoopVar(0));
    let header_empty: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    let header = if has_header {
        &header_present
    } else {
        &header_empty
    };
    let mut state = AbstractState::default_empty_for_proof();
    state.set(Gpr::R8, build_symbolic_r8(smin, smax, delta));

    let variant = LoopVariant::ParamMinusReg {
        param: String::new(),
        reg: Gpr::R8,
    };

    if state
        .check_variant_decreases(&variant, header, &contract, 0, "")
        .is_ok()
    {
        let a_val: u64 = kani::any();
        let p_val: u64 = kani::any();
        kani::assume(a_val >= amin && a_val <= amax);
        kani::assume(p_val >= pmin && p_val <= pmax);
        let exact = (a_val as i128) + (delta as i128);
        kani::assume(exact >= 0 && exact <= u64::MAX as i128);
        let v = exact as u64;
        kani::assume(v >= smin && v <= smax);
        if has_edge {
            kani::assume((a_val as i128) + (proven as i128) <= (p_val as i128));
        }
        assert!(v > a_val, "V1: accepted ParamMinusReg did not strictly increase reg");
        assert!(p_val >= v, "V1: accepted ParamMinusReg went negative (p < v)");
    }

    // Explicit non-vacuity guard: wave8-2a shape MUST be accepted by real check_variant_decreases.
    STUB_AMIN.store(0, Ordering::Relaxed);
    STUB_AMAX.store(99, Ordering::Relaxed);
    STUB_PMIN.store(0, Ordering::Relaxed);
    STUB_PMAX.store(100, Ordering::Relaxed);
    STUB_HAS_EDGE.store(true, Ordering::Relaxed);
    STUB_PROVEN_EDGE.store(1, Ordering::Relaxed);
    STUB_PARAM_FOUND.store(true, Ordering::Relaxed);
    STUB_PARAM_BITS.store(64, Ordering::Relaxed);
    state.set(
        Gpr::R8,
        AbsVal::Scalar(SymScalar {
            min: 1,
            max: 100,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0),
                delta: 1,
            }),
            align_mult: 1,
        }),
    );
    assert!(state
        .check_variant_decreases(&variant, &header_present, &contract, 0, "")
        .is_ok());
    std::mem::forget(header_present);
    std::mem::forget(header_empty);
}

// ---------------------------------------------------------------------------
// 3. REAL FROZEN TCB: V2 — `check_variant_non_increasing(ParamMinusReg)`
// ---------------------------------------------------------------------------

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(kproof_spec::Diagnostic::at_insn, stub_diag_at_insn)]
#[kani::stub(kproof_spec::Contract::scalar_sym_by_name, stub_scalar_sym_by_name)]
#[kani::stub(kproof_verify::domain::FactStore::atom_min, stub_fact_atom_min)]
#[kani::stub(kproof_verify::domain::FactStore::atom_max, stub_fact_atom_max)]
#[kani::stub(kproof_verify::domain::FactStore::proven_offset, stub_fact_proven_offset)]
fn kani_v2_proves_v2_check_variant_non_increasing_param_sound() {
    let amin: u64 = kani::any();
    let amax: u64 = kani::any();
    let pmin: u64 = kani::any();
    let pmax: u64 = kani::any();
    let smin: u64 = kani::any();
    let smax: u64 = kani::any();
    let delta: i64 = kani::any();
    let proven: i64 = kani::any();
    let has_edge: bool = kani::any();
    let has_header: bool = kani::any();
    let param_found: bool = kani::any();
    let param_bits: u8 = if kani::any() { 64 } else { 32 };
    kani::assume(amin <= amax);
    kani::assume(pmin <= pmax);
    kani::assume(smin <= smax);

    STUB_AMIN.store(amin, Ordering::Relaxed);
    STUB_AMAX.store(amax, Ordering::Relaxed);
    STUB_PMIN.store(pmin, Ordering::Relaxed);
    STUB_PMAX.store(pmax, Ordering::Relaxed);
    STUB_HAS_EDGE.store(has_edge, Ordering::Relaxed);
    STUB_PROVEN_EDGE.store(proven, Ordering::Relaxed);
    STUB_PARAM_FOUND.store(param_found, Ordering::Relaxed);
    STUB_PARAM_BITS.store(param_bits, Ordering::Relaxed);

    let contract = empty_contract();
    let mut header_present: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    header_present.insert(Gpr::R8, SymAtom::LoopVar(0));
    let header_empty: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    let header = if has_header {
        &header_present
    } else {
        &header_empty
    };
    let mut state = AbstractState::default_empty_for_proof();
    state.set(Gpr::R8, build_symbolic_r8(smin, smax, delta));

    let variant = LoopVariant::ParamMinusReg {
        param: String::new(),
        reg: Gpr::R8,
    };

    if state
        .check_variant_non_increasing(&variant, header, &contract, 0, "")
        .is_ok()
    {
        let a_val: u64 = kani::any();
        let p_val: u64 = kani::any();
        kani::assume(a_val >= amin && a_val <= amax);
        kani::assume(p_val >= pmin && p_val <= pmax);
        let exact = (a_val as i128) + (delta as i128);
        kani::assume(exact >= 0 && exact <= u64::MAX as i128);
        let v = exact as u64;
        kani::assume(v >= smin && v <= smax);
        if has_edge {
            kani::assume((a_val as i128) + (proven as i128) <= (p_val as i128));
        }
        assert!(v >= a_val, "V2: accepted non-increasing ParamMinusReg increased variant");
        assert!(p_val >= v, "V2: accepted non-increasing ParamMinusReg went negative (p < v)");
    }

    // Non-vacuity guard: unchanged outer counter (`delta = 0`, `a <= p`) MUST accept.
    STUB_AMIN.store(0, Ordering::Relaxed);
    STUB_AMAX.store(100, Ordering::Relaxed);
    STUB_PMIN.store(0, Ordering::Relaxed);
    STUB_PMAX.store(100, Ordering::Relaxed);
    STUB_HAS_EDGE.store(true, Ordering::Relaxed);
    STUB_PROVEN_EDGE.store(0, Ordering::Relaxed);
    STUB_PARAM_FOUND.store(true, Ordering::Relaxed);
    STUB_PARAM_BITS.store(64, Ordering::Relaxed);
    state.set(
        Gpr::R8,
        AbsVal::Scalar(SymScalar {
            min: 0,
            max: 100,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0),
                delta: 0,
            }),
            align_mult: 1,
        }),
    );
    assert!(state
        .check_variant_non_increasing(&variant, &header_present, &contract, 0, "")
        .is_ok());
    std::mem::forget(header_present);
    std::mem::forget(header_empty);
}

// ---------------------------------------------------------------------------
// 4. REAL FROZEN TCB: V3 — `check_variant_decreases(RegDecreasing)`
// ---------------------------------------------------------------------------

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(kproof_spec::Diagnostic::at_insn, stub_diag_at_insn)]
#[kani::stub(kproof_verify::domain::FactStore::atom_min, stub_fact_atom_min)]
#[kani::stub(kproof_verify::domain::FactStore::atom_max, stub_fact_atom_max)]
fn kani_v2_proves_v3_check_variant_decreases_reg_sound() {
    let amin: u64 = kani::any();
    let amax: u64 = kani::any();
    let smin: u64 = kani::any();
    let smax: u64 = kani::any();
    let delta: i64 = kani::any();
    let has_header: bool = kani::any();
    kani::assume(amin <= amax);
    kani::assume(smin <= smax);

    STUB_AMIN.store(amin, Ordering::Relaxed);
    STUB_AMAX.store(amax, Ordering::Relaxed);

    let contract = empty_contract();
    let mut header_present: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    header_present.insert(Gpr::R8, SymAtom::LoopVar(0));
    let header_empty: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    let header = if has_header {
        &header_present
    } else {
        &header_empty
    };
    let mut state = AbstractState::default_empty_for_proof();
    state.set(Gpr::R8, build_symbolic_r8(smin, smax, delta));

    let variant = LoopVariant::RegDecreasing { reg: Gpr::R8 };

    if state
        .check_variant_decreases(&variant, header, &contract, 0, "")
        .is_ok()
    {
        let a_val: u64 = kani::any();
        kani::assume(a_val >= amin && a_val <= amax);
        let exact = (a_val as i128) + (delta as i128);
        kani::assume(exact >= 0 && exact <= u64::MAX as i128);
        let v = exact as u64;
        kani::assume(v >= smin && v <= smax);
        assert!(v < a_val, "V3: accepted RegDecreasing did not strictly decrease");
    }

    // Non-vacuity guard: countdown `delta = -1` MUST accept.
    STUB_AMIN.store(1, Ordering::Relaxed);
    STUB_AMAX.store(100, Ordering::Relaxed);
    state.set(
        Gpr::R8,
        AbsVal::Scalar(SymScalar {
            min: 0,
            max: 99,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0),
                delta: -1,
            }),
            align_mult: 1,
        }),
    );
    assert!(state
        .check_variant_decreases(&variant, &header_present, &contract, 0, "")
        .is_ok());
    std::mem::forget(header_present);
    std::mem::forget(header_empty);
}

// ---------------------------------------------------------------------------
// 5. REAL FROZEN TCB: V4 — `check_variant_non_increasing(RegDecreasing)`
// ---------------------------------------------------------------------------

#[kani::proof]
#[kani::unwind(2)]
#[kani::stub(std::fmt::format, stub_fmt_format)]
#[kani::stub(kproof_spec::Diagnostic::at_insn, stub_diag_at_insn)]
#[kani::stub(kproof_verify::domain::FactStore::atom_min, stub_fact_atom_min)]
#[kani::stub(kproof_verify::domain::FactStore::atom_max, stub_fact_atom_max)]
fn kani_v2_proves_v4_check_variant_non_increasing_reg_sound() {
    let amin: u64 = kani::any();
    let amax: u64 = kani::any();
    let smin: u64 = kani::any();
    let smax: u64 = kani::any();
    let delta: i64 = kani::any();
    let has_header: bool = kani::any();
    kani::assume(amin <= amax);
    kani::assume(smin <= smax);

    STUB_AMIN.store(amin, Ordering::Relaxed);
    STUB_AMAX.store(amax, Ordering::Relaxed);

    let contract = empty_contract();
    let mut header_present: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    header_present.insert(Gpr::R8, SymAtom::LoopVar(0));
    let header_empty: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
    let header = if has_header {
        &header_present
    } else {
        &header_empty
    };
    let mut state = AbstractState::default_empty_for_proof();
    state.set(Gpr::R8, build_symbolic_r8(smin, smax, delta));

    let variant = LoopVariant::RegDecreasing { reg: Gpr::R8 };

    if state
        .check_variant_non_increasing(&variant, header, &contract, 0, "")
        .is_ok()
    {
        let a_val: u64 = kani::any();
        kani::assume(a_val >= amin && a_val <= amax);
        let exact = (a_val as i128) + (delta as i128);
        kani::assume(exact >= 0 && exact <= u64::MAX as i128);
        let v = exact as u64;
        kani::assume(v >= smin && v <= smax);
        assert!(v <= a_val, "V4: accepted non-increasing RegDecreasing increased");
    }

    // Non-vacuity guard: unchanged outer countdown counter (`delta = 0`) MUST accept.
    STUB_AMIN.store(0, Ordering::Relaxed);
    STUB_AMAX.store(100, Ordering::Relaxed);
    state.set(
        Gpr::R8,
        AbsVal::Scalar(SymScalar {
            min: 0,
            max: 100,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0),
                delta: 0,
            }),
            align_mult: 1,
        }),
    );
    assert!(state
        .check_variant_non_increasing(&variant, &header_present, &contract, 0, "")
        .is_ok());
    std::mem::forget(header_present);
    std::mem::forget(header_empty);
}
