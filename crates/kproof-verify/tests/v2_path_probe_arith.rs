#![forbid(unsafe_code)]

//! Follow-up #4 (`V2-FOLLOWUP-QUEUE.md`): `#[path]` integration probe for the
//! `pub(super)` V5 arithmetic chain in `crates/kproof-verify/src/check/arith.rs`.
//!
//! GEMINI-HANDOFF-V2.md §8 item 6 (Kani reachability gap): `apply_range_update`,
//! `scalar_add_imm`, `scalar_sub_imm`, `scalar_binop`, `eval_const_binop`,
//! `require_scalar`, `refine_cmp_branch`, `refine_reg_zero`, `invert_cond`, and
//! `width_mask` are `pub(super)`, so Kani/CBMC harnesses under `tests/` cannot call
//! them directly (the frozen in-crate harnesses + Z3 R1–R8 cover them instead).
//!
//! This probe demonstrates that an integration test can pull the module into its own
//! crate via `#[path = "../src/check/arith.rs"]` and exercise the chain with
//! differential/soundness oracles — no Kani, no stubbing, plain `cargo test`.
//!
//! Per the queue #4 acceptance ("if it compiles cleanly, add a true V5 end-to-end
//! Rust test"), `v5_end_to_end_arith_to_variant_verdicts` wires the FULL chain:
//! real `Contract` -> `AbstractState::from_contract` -> real unstubbed `FactStore`
//! (`add_le`, `set_atom_bounds`) -> `pub(super)` arith (`scalar_add_imm`,
//! `scalar_sub_imm`) -> real `check_variant_decreases` /
//! `check_variant_non_increasing` verdicts — covering exactly the seam the Kani
//! suite stubs (`scalar_sym_by_name`, `atom_min/atom_max`, `proven_offset` are
//! REAL here). The frozen 13-file TCB is untouched.
//!
//! Mechanism: `arith.rs` refers to `crate::decode` / `crate::domain`. In an
//! integration test, `crate` is the test binary's root, so the two shim modules
//! below re-export kproof-verify's public modules under exactly those paths.

// --- shim: satisfy arith.rs's `crate::decode` / `crate::domain` references ---
mod decode {
    pub use kproof_verify::decode::*;
}
mod domain {
    pub use kproof_verify::domain::*;
}

#[path = "../src/check/arith.rs"]
mod arith;

use arith::{
    apply_range_update, eval_const_binop, invert_cond, refine_cmp_branch, refine_reg_zero,
    require_scalar, scalar_add_imm, scalar_binop, scalar_sub_imm, width_mask,
};
use kproof_spec::{
    Abi, Contract, DiagCode, FpPolicy, Gpr, LoopVariant, ParamDecl, ParamKind, ReturnDecl,
};
use kproof_verify::decode::{AluOp, Cond, RegWidth};
use kproof_verify::domain::{
    pow2_align, AbsVal, AbstractState, FactStore, FlagsState, SymAtom, SymExpr, SymScalar,
};
use std::collections::BTreeMap;

/// Mirror of `AbstractState::default_empty_for_proof` (which is `#[cfg(kani)]`-gated
/// and therefore invisible to plain integration tests). All fields are pub.
fn empty_state() -> AbstractState {
    AbstractState {
        regs: std::array::from_fn(|_| AbsVal::Uninit),
        saved_stack: Vec::new(),
        saved_xmm_slots: Vec::new(),
        xmm_pristine: [true; 32],
        vec_init: [false; 32],
        mask_init: [false; 8],
        flags: FlagsState::Unknown,
        facts: FactStore::default(),
        next_temp_id: 1,
    }
}

/// Deterministic xorshift64 PRNG (no rand dependency).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const ALIGNS: [u64; 7] = [1, 2, 4, 8, 16, 32, 64];

/// Independent naive two's-complement reference for `eval_const_binop`.
fn naive_binop(op: AluOp, a: u64, b: u64, w: RegWidth) -> u64 {
    let (bits, mask) = match w {
        RegWidth::W32 => (32u32, u32::MAX as u64),
        RegWidth::W64 => (64u32, u64::MAX),
    };
    let (a, b) = (a & mask, b & mask);
    match op {
        AluOp::Add => a.wrapping_add(b) & mask,
        AluOp::Sub => a.wrapping_sub(b) & mask,
        AluOp::And => a & b,
        AluOp::Or => a | b,
        AluOp::Xor => a ^ b,
        AluOp::Imul => a.wrapping_mul(b) & mask,
        AluOp::Shl => (a << (b % u64::from(bits))) & mask,
        AluOp::Shr => a >> (b % u64::from(bits)),
        AluOp::Sar => match bits {
            32 => ((a as u32 as i32) >> (b % 32) as u32) as u32 as u64,
            _ => ((a as i64) >> (b % 64) as u32) as u64,
            // unreachable: bits is 32 or 64
        },
    }
}

/// The `#[path]` inclusion compiled and the `pub(super)` items are reachable.
#[test]
fn probe_path_inclusion_reaches_pub_super_chain() {
    assert_eq!(width_mask(RegWidth::W32), u32::MAX as u64);
    assert_eq!(width_mask(RegWidth::W64), u64::MAX);
    // eval_const_binop is directly callable from the test crate.
    assert_eq!(eval_const_binop(AluOp::Add, 5, 7, RegWidth::W64), 12);
    assert_eq!(eval_const_binop(AluOp::Add, 5, 7, RegWidth::W32), 12);
}

/// Differential: `eval_const_binop` vs naive two's-complement reference on an
/// adversarial value grid (0, ±1, sign bit, width edges, u64::MAX, etc.).
#[test]
fn eval_const_binop_matches_naive_reference() {
    let vals: [u64; 14] = [
        0,
        1,
        2,
        3,
        0x7F,
        0x80,
        0xFF,
        u32::MAX as u64,
        1u64 << 31,
        (1u64 << 32) - 1,
        1u64 << 63,
        (1u64 << 63) - 1,
        u64::MAX,
        u64::MAX - 1,
    ];
    let ops = [
        AluOp::Add,
        AluOp::Sub,
        AluOp::And,
        AluOp::Or,
        AluOp::Xor,
        AluOp::Imul,
        AluOp::Shl,
        AluOp::Shr,
        AluOp::Sar,
    ];
    for w in [RegWidth::W32, RegWidth::W64] {
        for &op in &ops {
            for &a in &vals {
                for &b in &vals {
                    assert_eq!(
                        eval_const_binop(op, a, b, w),
                        naive_binop(op, a, b, w),
                        "mismatch op={op:?} w={w:?} a={a} b={b}"
                    );
                }
            }
        }
    }
    // Randomized cross-check (covers shift amounts beyond the grid).
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for _ in 0..5000 {
        let op = ops[rng.below(ops.len() as u64) as usize];
        let a = rng.next();
        let b = rng.next();
        let w = if rng.below(2) == 0 {
            RegWidth::W32
        } else {
            RegWidth::W64
        };
        assert_eq!(eval_const_binop(op, a, b, w), naive_binop(op, a, b, w));
    }
}

/// Soundness differential for `scalar_add_imm` (non-const path): the produced
/// interval must contain the concrete wrapped result of an aligned witness, and
/// the alignment rule `align_mult' = align_mult.min(pow2_align(imm))` must hold.
/// Const path: result must be exactly `SymScalar::constant(naive)`.
#[test]
fn scalar_add_imm_soundness_differential() {
    let mut rng = Rng::new(0xA076_1D64_78BD_642F);
    for round in 0..20_000u32 {
        let w32 = round % 2 == 0;
        let w = if w32 { RegWidth::W32 } else { RegWidth::W64 };
        let align = ALIGNS[rng.below(ALIGNS.len() as u64) as usize];
        let cap = if w32 { u32::MAX as u64 } else { u64::MAX };
        // min/max as multiples of `align` (witness = min satisfies the divisibility
        // assumption the Kani harnesses encode).
        let span = if w32 { 1u64 << 26 } else { 1u64 << 48 };
        let min = align * rng.below(span / align + 1);
        let max = min + align * rng.below(1u64 << 12);
        let max = max.min(cap);
        let imm = if w32 { rng.below(u32::MAX as u64 + 1) } else { rng.next() };
        // Force the constant path on 1/8 of rounds.
        let (min, max) = if round % 8 == 7 { (min, min) } else { (min, max) };
        let s = SymScalar {
            min,
            max,
            expr: None,
            align_mult: align,
        };
        let state = empty_state();
        let out = scalar_add_imm(&state, s, imm, w, 0);
        let v = min; // aligned witness in [min, max]
        let concrete = match w {
            RegWidth::W32 => (v as u32).wrapping_add(imm as u32) as u64,
            RegWidth::W64 => v.wrapping_add(imm),
        };
        if min == max {
            assert_eq!(
                out,
                SymScalar::constant(concrete),
                "const path mismatch w={w:?} s={s:?} imm={imm}"
            );
        } else {
            assert!(
                out.min <= concrete && concrete <= out.max,
                "containment violated w={w:?} s={s:?} imm={imm} out={out:?} concrete={concrete}"
            );
            assert_eq!(
                out.align_mult,
                align.min(pow2_align(imm)),
                "alignment rule violated w={w:?} s={s:?} imm={imm} out={out:?}"
            );
            assert!(out.min <= out.max, "inverted interval {out:?}");
        }
    }
}

/// Soundness differential for `scalar_sub_imm` (mirror of the add probe).
#[test]
fn scalar_sub_imm_soundness_differential() {
    let mut rng = Rng::new(0xC0DE_C0DE_C0DE_C0DE ^ 0x5A5A_5A5A_5A5A_5A5A);
    for round in 0..20_000u32 {
        let w32 = round % 2 == 0;
        let w = if w32 { RegWidth::W32 } else { RegWidth::W64 };
        let align = ALIGNS[rng.below(ALIGNS.len() as u64) as usize];
        let cap = if w32 { u32::MAX as u64 } else { u64::MAX };
        let span = if w32 { 1u64 << 26 } else { 1u64 << 48 };
        let min = align * rng.below(span / align + 1);
        let max = (min + align * rng.below(1u64 << 12)).min(cap);
        let imm = if w32 { rng.below(u32::MAX as u64 + 1) } else { rng.next() };
        let (min, max) = if round % 8 == 7 { (min, min) } else { (min, max) };
        let s = SymScalar {
            min,
            max,
            expr: None,
            align_mult: align,
        };
        let out = scalar_sub_imm(s, imm, w);
        let v = min;
        let concrete = match w {
            RegWidth::W32 => (v as u32).wrapping_sub(imm as u32) as u64,
            RegWidth::W64 => v.wrapping_sub(imm),
        };
        if min == max {
            assert_eq!(
                out,
                SymScalar::constant(concrete),
                "const path mismatch w={w:?} s={s:?} imm={imm}"
            );
        } else {
            assert!(
                out.min <= concrete && concrete <= out.max,
                "containment violated w={w:?} s={s:?} imm={imm} out={out:?} concrete={concrete}"
            );
            assert_eq!(
                out.align_mult,
                align.min(pow2_align(imm)),
                "alignment rule violated w={w:?} s={s:?} imm={imm} out={out:?}"
            );
        }
    }
}

/// `invert_cond` is a fixed-point-free involution on all 14 `Cond` variants.
#[test]
fn invert_cond_is_involution() {
    let all = [
        Cond::E,
        Cond::Ne,
        Cond::B,
        Cond::Be,
        Cond::A,
        Cond::Ae,
        Cond::L,
        Cond::Le,
        Cond::G,
        Cond::Ge,
        Cond::O,
        Cond::No,
        Cond::S,
        Cond::Ns,
    ];
    for c in all {
        let inv = invert_cond(c);
        assert_ne!(inv, c, "{c:?} must not be its own inverse");
        assert_eq!(invert_cond(inv), c, "{c:?} involution failed");
    }
}

/// `require_scalar`: Ok + tightened value on a Scalar register; fail-closed
/// diagnostics on Uninit and non-Scalar register values.
#[test]
fn require_scalar_ok_and_fail_closed() {
    let mut state = empty_state();
    state.set(
        Gpr::Rax,
        AbsVal::Scalar(SymScalar {
            min: 3,
            max: 7,
            expr: None,
            align_mult: 1,
        }),
    );
    let ok = require_scalar(&state, Gpr::Rax, 0, "probe").expect("Scalar must be accepted");
    assert_eq!((ok.min, ok.max), (3, 7));

    // Rcx left Uninit -> UninitRegRead.
    let err = require_scalar(&state, Gpr::Rcx, 0, "probe").expect_err("Uninit must fail");
    assert_eq!(err.code, DiagCode::UninitRegRead);

    // Rdx holds Initial(Rdx) (non-Scalar) -> PointerArithmeticInvalid.
    state.set(Gpr::Rdx, AbsVal::Initial(Gpr::Rdx));
    let err = require_scalar(&state, Gpr::Rdx, 0, "probe").expect_err("Initial must fail");
    assert_eq!(err.code, DiagCode::PointerArithmeticInvalid);
}

/// `apply_range_update`: register interval intersection, inverted-range rejection,
/// disjoint-range rejection, non-Scalar register no-op, symbolic atom bound
/// tightening/conflict, negative-delta shift, and the pre-check `a_max < 0` rejection.
#[test]
fn apply_range_update_semantics() {
    let top = SymScalar::top();

    // 1. Register intersection: [0,100] ∩ [12,18] = [12,18].
    let mut state = empty_state();
    state.set(Gpr::Rax, AbsVal::Scalar(SymScalar::range(0, 100)));
    assert!(apply_range_update(&mut state, Some(Gpr::Rax), top, 12, 18));
    assert!(matches!(state.get(Gpr::Rax), AbsVal::Scalar(s) if s.min == 12 && s.max == 18));

    // 2. Inverted range (new_min > new_max) -> false, register untouched.
    let mut state = empty_state();
    state.set(Gpr::Rcx, AbsVal::Scalar(SymScalar::range(5, 9)));
    assert!(!apply_range_update(&mut state, Some(Gpr::Rcx), top, 20, 10));
    assert!(matches!(state.get(Gpr::Rcx), AbsVal::Scalar(s) if s.min == 5 && s.max == 9));

    // 3. Disjoint ranges -> false (lo > hi on the intersection).
    let mut state = empty_state();
    state.set(Gpr::Rcx, AbsVal::Scalar(SymScalar::range(0, 10)));
    assert!(!apply_range_update(&mut state, Some(Gpr::Rcx), top, 20, 30));
    assert!(matches!(state.get(Gpr::Rcx), AbsVal::Scalar(s) if s.min == 0 && s.max == 10));

    // 4. Non-Scalar register -> true (no-op on registers), register unchanged.
    let mut state = empty_state();
    assert!(apply_range_update(&mut state, Some(Gpr::Rdx), top, 1, 2));
    assert!(matches!(state.get(Gpr::Rdx), AbsVal::Uninit));

    // 5. Symbolic atom bounds: tighten to [7,13] (delta 5, range [12,18]),
    //    accept a compatible tightening [7,10], reject a disjoint [25,35].
    let expr = SymExpr {
        atom: SymAtom::Param(0),
        delta: 5,
    };
    let val = SymScalar {
        min: 12,
        max: 18,
        expr: Some(expr),
        align_mult: 1,
    };
    let mut state = empty_state();
    assert!(apply_range_update(&mut state, None, val, 12, 18));
    assert_eq!(state.facts.atom_min(SymAtom::Param(0)), 7);
    assert_eq!(state.facts.atom_max(SymAtom::Param(0)), 13);
    // Compatible tightening: range [10,15] -> atom [5,10]; intersection with
    // [7,13] is [7,10], non-empty -> accepted.
    assert!(apply_range_update(&mut state, None, val, 10, 15));
    assert_eq!(state.facts.atom_min(SymAtom::Param(0)), 7);
    assert_eq!(state.facts.atom_max(SymAtom::Param(0)), 10);
    // Disjoint: range [30,40] -> atom [25,35] vs [7,10] -> conflict -> false.
    assert!(!apply_range_update(&mut state, None, val, 30, 40));
    assert_eq!(state.facts.atom_min(SymAtom::Param(0)), 7);
    assert_eq!(state.facts.atom_max(SymAtom::Param(0)), 10);

    // 6. Negative delta: range [0,10] with delta -5 -> atom [5,15].
    let neg = SymScalar {
        min: 0,
        max: 10,
        expr: Some(SymExpr {
            atom: SymAtom::Param(1),
            delta: -5,
        }),
        align_mult: 1,
    };
    let mut state = empty_state();
    assert!(apply_range_update(&mut state, None, neg, 0, 10));
    assert_eq!(state.facts.atom_min(SymAtom::Param(1)), 5);
    assert_eq!(state.facts.atom_max(SymAtom::Param(1)), 15);

    // 7. Pre-check rejection: delta 10, range [0,3] -> a_max = 3-10 = -7 < 0 -> false.
    let mut state = empty_state();
    let high = SymScalar {
        min: 0,
        max: 3,
        expr: Some(SymExpr {
            atom: SymAtom::Param(2),
            delta: 10,
        }),
        align_mult: 1,
    };
    assert!(!apply_range_update(&mut state, None, high, 0, 3));
    assert_eq!(state.facts.atom_min(SymAtom::Param(2)), 0);
    assert_eq!(state.facts.atom_max(SymAtom::Param(2)), u64::MAX);
}

/// True V5 end-to-end test (queue #4 acceptance): real `Contract` + real unstubbed
/// `FactStore` + the `#[path]`-included `pub(super)` arith chain + real
/// `check_variant_decreases` / `check_variant_non_increasing` verdicts. This mirrors
/// the Kani V1–V4 setups (`kani_v2_domain_proofs.rs`) but runs under plain
/// `cargo test` with NO stubbing — covering the seam the Kani suite stubs
/// (`scalar_sym_by_name`, `atom_min/atom_max`, `proven_offset` are REAL here).
#[test]
fn v5_end_to_end_arith_to_variant_verdicts() {
    let contract = Contract {
        name: "probe_v5_e2e".into(),
        abi: Abi::SysV64,
        required_features: Vec::new(),
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "n".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: 1000,
            },
        }],
        regions: Vec::new(),
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    };
    // REAL symbol-table lookup (the Kani suite stubs this).
    let sym = contract.scalar_sym_by_name("n").expect("param n in sym table");
    assert_eq!(sym.bits, 64);
    let n_atom = SymAtom::Param(sym.sym_id);

    // Real state construction from the contract (seeds n's atom bounds [0, 1000]).
    let mut state = AbstractState::from_contract(&contract);
    assert_eq!(state.facts.atom_min(n_atom), 0);
    assert_eq!(state.facts.atom_max(n_atom), 1000);

    // Loop header: R8 = LoopVar(0) + 0, range [0, 99]; header atom map as emitted.
    let mut header = BTreeMap::new();
    header.insert(Gpr::R8, SymAtom::LoopVar(0));
    let header_scalar = SymScalar {
        min: 0,
        max: 99,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta: 0,
        }),
        align_mult: 1,
    };

    // Back-edge counter increment via the pub(super) arith chain:
    // [0,99] + 1 -> [1,100], expr delta 0 -> 1.
    let next = scalar_add_imm(&state, header_scalar, 1, RegWidth::W64, 0);
    assert_eq!(
        next,
        SymScalar {
            min: 1,
            max: 100,
            expr: Some(SymExpr {
                atom: SymAtom::LoopVar(0),
                delta: 1,
            }),
            align_mult: 1,
        }
    );

    // (a) ACCEPT ParamMinusReg (wave8-2a shape): record LoopVar(0) + 1 <= n via the
    //     REAL add_le (unstubbed transitive-closure glue), then verify.
    state.set(Gpr::R8, AbsVal::Scalar(next));
    assert!(state.facts.add_le(SymAtom::LoopVar(0), 1, n_atom));
    let variant = LoopVariant::ParamMinusReg {
        param: "n".into(),
        reg: Gpr::R8,
    };
    assert!(
        state
            .check_variant_decreases(&variant, &header, &contract, 0, "")
            .is_ok(),
        "wave8-2a shape must be accepted"
    );
    // V2 (non-increasing) accepts the same strictly-increasing state.
    assert!(
        state
            .check_variant_non_increasing(&variant, &header, &contract, 0, "")
            .is_ok()
    );

    // (b) REJECT: counter stuck (imm = 0 -> delta 0, not strictly increasing).
    let stuck = scalar_add_imm(&state, header_scalar, 0, RegWidth::W64, 0);
    state.set(Gpr::R8, AbsVal::Scalar(stuck));
    let err = state
        .check_variant_decreases(&variant, &header, &contract, 0, "")
        .expect_err("delta 0 must reject ParamMinusReg");
    assert_eq!(err.code, DiagCode::VariantNotDecreasing);

    // (c) REJECT: no relational edge and bounds cannot prove reg <= n
    //     (header [0,2000] vs n <= 1000).
    let mut state2 = AbstractState::from_contract(&contract);
    let wide_header = SymScalar {
        min: 0,
        max: 2000,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta: 0,
        }),
        align_mult: 1,
    };
    let next2 = scalar_add_imm(&state2, wide_header, 1, RegWidth::W64, 0);
    state2.set(Gpr::R8, AbsVal::Scalar(next2));
    let err = state2
        .check_variant_decreases(&variant, &header, &contract, 0, "")
        .expect_err("unproven reg <= n must reject");
    assert_eq!(err.code, DiagCode::VariantNotDecreasing);

    // (d)/(e) RegDecreasing: delta 0 rejects; scalar_sub_imm countdown accepts.
    let mut state3 = AbstractState::from_contract(&contract);
    state3.set(Gpr::R8, AbsVal::Scalar(header_scalar));
    let dec = LoopVariant::RegDecreasing { reg: Gpr::R8 };
    let err = state3
        .check_variant_decreases(&dec, &header, &contract, 0, "")
        .expect_err("delta 0 must reject RegDecreasing");
    assert_eq!(err.code, DiagCode::VariantNotDecreasing);

    let mut state4 = AbstractState::from_contract(&contract);
    let down = SymScalar {
        min: 1,
        max: 100,
        expr: Some(SymExpr {
            atom: SymAtom::LoopVar(0),
            delta: 0,
        }),
        align_mult: 1,
    };
    let next4 = scalar_sub_imm(down, 1, RegWidth::W64);
    assert_eq!(next4.expr.map(|e| e.delta), Some(-1));
    assert_eq!((next4.min, next4.max), (0, 99));
    state4.set(Gpr::R8, AbsVal::Scalar(next4));
    assert!(
        state4
            .check_variant_decreases(&dec, &header, &contract, 0, "")
            .is_ok(),
        "countdown delta -1 must accept RegDecreasing"
    );

    // (f) Fail-closed: unknown variant param -> InvalidLoopInvariant.
    let bad = LoopVariant::ParamMinusReg {
        param: "zzz".into(),
        reg: Gpr::R8,
    };
    let err = state
        .check_variant_decreases(&bad, &header, &contract, 0, "")
        .expect_err("unknown param must reject");
    assert_eq!(err.code, DiagCode::InvalidLoopInvariant);
}

/// The remaining `pub(super)` helpers of the arith chain: `scalar_binop`
/// (const-folding, range rules, const-rhs delegation, fail-closed widening) and
/// the two flag-refinement passes `refine_cmp_branch` / `refine_reg_zero`.
#[test]
fn scalar_binop_and_refine_helpers() {
    let state = empty_state();

    // scalar_binop: const+const folds through eval_const_binop.
    assert_eq!(
        scalar_binop(
            &state,
            AluOp::Add,
            SymScalar::constant(5),
            SymScalar::constant(7),
            RegWidth::W64,
            0
        ),
        SymScalar::constant(12)
    );
    // scalar_binop: bounded range add [0,10] + [1,2] -> [1,12].
    assert_eq!(
        scalar_binop(
            &state,
            AluOp::Add,
            SymScalar::range(0, 10),
            SymScalar::range(1, 2),
            RegWidth::W64,
            0
        ),
        SymScalar::range(1, 12)
    );
    // scalar_binop: const-rhs Add delegates to scalar_add_imm ([0,10] + 5 -> [5,15]).
    assert_eq!(
        scalar_binop(
            &state,
            AluOp::Add,
            SymScalar::range(0, 10),
            SymScalar::constant(5),
            RegWidth::W64,
            0
        ),
        SymScalar::range(5, 15)
    );
    // scalar_binop: fail-closed widening when the range add cannot be proven
    // ([0, u64::MAX] + [1,1] overflows the width -> top()).
    assert_eq!(
        scalar_binop(
            &state,
            AluOp::Add,
            SymScalar {
                min: 0,
                max: u64::MAX,
                expr: None,
                align_mult: 1,
            },
            SymScalar::range(1, 1),
            RegWidth::W64,
            0
        ),
        SymScalar::top()
    );

    // refine_cmp_branch: Unknown flags are fail-open (true), state untouched.
    let mut state = empty_state();
    assert!(refine_cmp_branch(&mut state, Cond::E));
    assert_eq!(state.flags, FlagsState::Unknown);

    // TestZero64 + Cond::E on [0,0] forces the register to 0.
    // NOTE: `AbstractState::set` clears the flag's register association when the
    // flagged register is written, so registers must be set BEFORE the flags.
    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    state.flags = FlagsState::TestZero64 {
        reg: Some(Gpr::R8),
        val: SymScalar::range(0, 0),
    };
    assert!(refine_cmp_branch(&mut state, Cond::E));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 0 && s.max == 0));

    // The clobber rule itself: writing the flagged register detaches it (reg -> None),
    // after which the E-refinement is a fail-open no-op (true, register untouched).
    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    state.flags = FlagsState::TestZero64 {
        reg: Some(Gpr::R8),
        val: SymScalar::range(0, 0),
    };
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    assert!(matches!(state.flags, FlagsState::TestZero64 { reg: None, .. }));
    assert!(refine_cmp_branch(&mut state, Cond::E));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 0 && s.max == 5));

    // TestZero64 + Cond::E on [3,5] contradicts zero -> false.
    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(3, 5)));
    state.flags = FlagsState::TestZero64 {
        reg: Some(Gpr::R8),
        val: SymScalar::range(3, 5),
    };
    assert!(!refine_cmp_branch(&mut state, Cond::E));

    // TestZero64 + Cond::Ne on [0,5] forces min >= 1.
    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    state.flags = FlagsState::TestZero64 {
        reg: Some(Gpr::R8),
        val: SymScalar::range(0, 5),
    };
    assert!(refine_cmp_branch(&mut state, Cond::Ne));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 1 && s.max == 5));

    // Cmp64 + Cond::B tightens lhs max to rhs.max - 1.
    let mut state = empty_state();
    state.set(Gpr::Rax, AbsVal::Scalar(SymScalar::range(0, 30)));
    state.set(Gpr::Rcx, AbsVal::Scalar(SymScalar::range(5, 20)));
    state.flags = FlagsState::Cmp64 {
        lhs_reg: Some(Gpr::Rax),
        lhs: SymScalar::range(0, 30),
        rhs_reg: Some(Gpr::Rcx),
        rhs: SymScalar::range(5, 20),
    };
    assert!(refine_cmp_branch(&mut state, Cond::B));
    assert!(matches!(state.get(Gpr::Rax), AbsVal::Scalar(s) if s.min == 0 && s.max == 19));
    assert!(matches!(state.get(Gpr::Rcx), AbsVal::Scalar(s) if s.min == 5 && s.max == 20));

    // Cmp64 + Cond::E intersects both registers to [5,10].
    let mut state = empty_state();
    state.set(Gpr::Rax, AbsVal::Scalar(SymScalar::range(0, 10)));
    state.set(Gpr::Rcx, AbsVal::Scalar(SymScalar::range(5, 20)));
    state.flags = FlagsState::Cmp64 {
        lhs_reg: Some(Gpr::Rax),
        lhs: SymScalar::range(0, 10),
        rhs_reg: Some(Gpr::Rcx),
        rhs: SymScalar::range(5, 20),
    };
    assert!(refine_cmp_branch(&mut state, Cond::E));
    assert!(matches!(state.get(Gpr::Rax), AbsVal::Scalar(s) if s.min == 5 && s.max == 10));
    assert!(matches!(state.get(Gpr::Rcx), AbsVal::Scalar(s) if s.min == 5 && s.max == 10));

    // Cmp64 + Cond::B contradiction: lhs.min >= rhs.max -> false.
    let mut state = empty_state();
    state.set(Gpr::Rax, AbsVal::Scalar(SymScalar::range(20, 30)));
    state.set(Gpr::Rcx, AbsVal::Scalar(SymScalar::range(5, 10)));
    state.flags = FlagsState::Cmp64 {
        lhs_reg: Some(Gpr::Rax),
        lhs: SymScalar::range(20, 30),
        rhs_reg: Some(Gpr::Rcx),
        rhs: SymScalar::range(5, 10),
    };
    assert!(!refine_cmp_branch(&mut state, Cond::B));

    // Cmp64 + Cond::Ne on two equal constants -> false.
    let mut state = empty_state();
    state.flags = FlagsState::Cmp64 {
        lhs_reg: None,
        lhs: SymScalar::constant(5),
        rhs_reg: None,
        rhs: SymScalar::constant(5),
    };
    assert!(!refine_cmp_branch(&mut state, Cond::Ne));

    // refine_reg_zero: is_zero forces [0,0]; non-zero forces min >= 1.
    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    assert!(refine_reg_zero(&mut state, Gpr::R8, true, RegWidth::W64));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 0 && s.max == 0));

    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(3, 5)));
    assert!(!refine_reg_zero(&mut state, Gpr::R8, true, RegWidth::W64));

    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 5)));
    assert!(refine_reg_zero(&mut state, Gpr::R8, false, RegWidth::W64));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 1 && s.max == 5));

    let mut state = empty_state();
    state.set(Gpr::R8, AbsVal::Scalar(SymScalar::range(0, 0)));
    assert!(!refine_reg_zero(&mut state, Gpr::R8, false, RegWidth::W64));

    // Non-Scalar register -> fail-open no-op (true), register untouched.
    let mut state = empty_state();
    assert!(refine_reg_zero(&mut state, Gpr::Rdx, true, RegWidth::W64));
    assert!(matches!(state.get(Gpr::Rdx), AbsVal::Uninit));

    // W32 with a value above u32::MAX -> fail-open no-op (true), untouched.
    let mut state = empty_state();
    let wide = SymScalar::range(0, 1u64 << 40);
    state.set(Gpr::R8, AbsVal::Scalar(wide));
    assert!(refine_reg_zero(&mut state, Gpr::R8, true, RegWidth::W32));
    assert!(matches!(state.get(Gpr::R8), AbsVal::Scalar(s) if s.min == 0 && s.max == (1u64 << 40)));
}
