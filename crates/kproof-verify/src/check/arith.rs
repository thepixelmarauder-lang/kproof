#![forbid(unsafe_code)]

use crate::decode::{AluOp, Cond, RegWidth};
use crate::domain::{pow2_align, AbsVal, AbstractState, FlagsState, SymExpr, SymScalar};
use kproof_spec::{DiagCode, Diagnostic, Gpr};

pub(super) fn width_mask(w: RegWidth) -> u64 {
    match w {
        RegWidth::W32 => u32::MAX as u64,
        RegWidth::W64 => u64::MAX,
    }
}

pub(super) fn eval_const_binop(op: AluOp, a: u64, b: u64, w: RegWidth) -> u64 {
    match w {
        RegWidth::W64 => match op {
            AluOp::Add => a.wrapping_add(b),
            AluOp::Sub => a.wrapping_sub(b),
            AluOp::And => a & b,
            AluOp::Or => a | b,
            AluOp::Xor => a ^ b,
            AluOp::Imul => a.wrapping_mul(b),
            AluOp::Shl => a.wrapping_shl((b & 63) as u32),
            AluOp::Shr => a.wrapping_shr((b & 63) as u32),
            AluOp::Sar => ((a as i64).wrapping_shr((b & 63) as u32)) as u64,
        },
        RegWidth::W32 => {
            let a32 = a as u32;
            let b32 = b as u32;
            let r32 = match op {
                AluOp::Add => a32.wrapping_add(b32),
                AluOp::Sub => a32.wrapping_sub(b32),
                AluOp::And => a32 & b32,
                AluOp::Or => a32 | b32,
                AluOp::Xor => a32 ^ b32,
                AluOp::Imul => a32.wrapping_mul(b32),
                AluOp::Shl => a32.wrapping_shl(b32 & 31),
                AluOp::Shr => a32.wrapping_shr(b32 & 31),
                AluOp::Sar => ((a32 as i32).wrapping_shr(b32 & 31)) as u32,
            };
            r32 as u64
        }
    }
}

pub(super) fn require_scalar(
    state: &AbstractState,
    gpr: Gpr,
    offset: usize,
    text: &str,
) -> Result<SymScalar, Diagnostic> {
    match state.get(gpr) {
        AbsVal::Scalar(s) => Ok(state.tightened_scalar(*s)),
        AbsVal::Uninit => Err(Diagnostic::at_insn(
            DiagCode::UninitRegRead,
            offset,
            text,
            format!("read of uninitialized register {gpr}"),
            Some("initialized Scalar register".into()),
            Some("Uninit".into()),
            Some("initialize register before reading it (e.g. `xor reg, reg` or `mov`)"),
        )),
        other => Err(Diagnostic::at_insn(
            DiagCode::PointerArithmeticInvalid,
            offset,
            text,
            format!("expected Scalar in {gpr}, found {other:?}"),
            Some("Scalar".into()),
            Some(format!("{other:?}")),
            Some("do not use pointers or saved callee-saved values as arbitrary integer operands"),
        )),
    }
}

pub(super) fn scalar_add_imm(
    state: &AbstractState,
    s: SymScalar,
    imm: u64,
    w: RegWidth,
    sym_count: usize,
) -> SymScalar {
    if let Some(c) = s.is_const() {
        return SymScalar::constant(eval_const_binop(AluOp::Add, c, imm, w));
    }
    let align_mult = s.align_mult.min(pow2_align(imm));
    match w {
        RegWidth::W32 => {
            let k = (imm as u32) as u64;
            let lo = s.min.min(u32::MAX as u64);
            let hi = s.max.min(u32::MAX as u64);
            if s.max <= u32::MAX as u64 {
                if let Some(new_hi) = hi.checked_add(k).filter(|&v| v <= u32::MAX as u64) {
                    return SymScalar {
                        min: lo + k,
                        max: new_hi,
                        expr: None,
                        align_mult,
                    };
                }
            }
            SymScalar {
                min: 0,
                max: u32::MAX as u64,
                expr: None,
                align_mult,
            }
        }
        RegWidth::W64 => {
            if imm <= i64::MAX as u64 {
                let no_wrap_const = s.max.checked_add(imm).is_some();
                let no_wrap_sym = !no_wrap_const
                    && s.expr.is_some()
                    && (0..sym_count).any(|sid| {
                        state.facts.proves_scalar_plus_le_param(s, imm, sid)
                    });
                let expr = if no_wrap_const || no_wrap_sym {
                    s.expr.and_then(|e| {
                        e.delta.checked_add(imm as i64).map(|d| SymExpr {
                            atom: e.atom,
                            delta: d,
                        })
                    })
                } else {
                    None
                };
                let (min, max) = if no_wrap_const {
                    (s.min + imm, s.max + imm)
                } else if no_wrap_sym {
                    (s.min.saturating_add(imm), u64::MAX)
                } else {
                    (0, u64::MAX)
                };
                SymScalar {
                    min,
                    max,
                    expr,
                    align_mult,
                }
            } else {
                let sub_k = imm.wrapping_neg();
                scalar_sub_imm(s, sub_k, RegWidth::W64)
            }
        }
    }
}

pub(super) fn scalar_sub_imm(s: SymScalar, imm: u64, w: RegWidth) -> SymScalar {
    if let Some(c) = s.is_const() {
        return SymScalar::constant(eval_const_binop(AluOp::Sub, c, imm, w));
    }
    let align_mult = s.align_mult.min(pow2_align(imm));
    match w {
        RegWidth::W32 => {
            let k = (imm as u32) as u64;
            if s.min <= s.max && s.max <= u32::MAX as u64 && s.min >= k {
                SymScalar {
                    min: s.min - k,
                    max: s.max - k,
                    expr: None,
                    align_mult,
                }
            } else {
                SymScalar {
                    min: 0,
                    max: u32::MAX as u64,
                    expr: None,
                    align_mult,
                }
            }
        }
        RegWidth::W64 => {
            if imm <= i64::MAX as u64 && s.min <= s.max && s.min >= imm {
                let expr = s.expr.and_then(|e| {
                    e.delta.checked_sub(imm as i64).map(|d| SymExpr {
                        atom: e.atom,
                        delta: d,
                    })
                });
                SymScalar {
                    min: s.min - imm,
                    max: s.max - imm,
                    expr,
                    align_mult,
                }
            } else {
                SymScalar {
                    min: 0,
                    max: u64::MAX,
                    expr: None,
                    align_mult,
                }
            }
        }
    }
}

pub(super) fn scalar_binop(
    state: &AbstractState,
    op: AluOp,
    lhs: SymScalar,
    rhs: SymScalar,
    w: RegWidth,
    sym_count: usize,
) -> SymScalar {
    if let (Some(a), Some(b)) = (lhs.is_const(), rhs.is_const()) {
        return SymScalar::constant(eval_const_binop(op, a, b, w));
    }
    if let Some(b) = rhs.is_const() {
        match op {
            AluOp::Add => return scalar_add_imm(state, lhs, b, w, sym_count),
            AluOp::Sub => return scalar_sub_imm(lhs, b, w),
            AluOp::And => {
                let mask = b & width_mask(w);
                return SymScalar {
                    min: 0,
                    max: lhs.max.min(mask),
                    expr: None,
                    align_mult: lhs.align_mult.max(pow2_align(mask)),
                };
            }
            AluOp::Shr => {
                let shift = match w {
                    RegWidth::W64 => (b & 63) as u32,
                    RegWidth::W32 => (b & 31) as u32,
                };
                if w == RegWidth::W64 || lhs.max <= u32::MAX as u64 {
                    return SymScalar::range(lhs.min >> shift, lhs.max >> shift);
                }
            }
            AluOp::Shl => {
                let shift = match w {
                    RegWidth::W64 => (b & 63) as u32,
                    RegWidth::W32 => (b & 31) as u32,
                };
                let max_allowed = width_mask(w) >> shift;
                let align_mult = (lhs.align_mult.saturating_mul(1u64 << shift.min(6))).min(64);
                if lhs.max <= max_allowed {
                    return SymScalar {
                        min: lhs.min << shift,
                        max: lhs.max << shift,
                        expr: None,
                        align_mult,
                    };
                }
                return SymScalar {
                    min: 0,
                    max: width_mask(w),
                    expr: None,
                    align_mult,
                };
            }
            AluOp::Imul => {
                let max_lim = width_mask(w);
                let align_mult = lhs.align_mult.saturating_mul(pow2_align(b)).min(64);
                if w == RegWidth::W64 || lhs.max <= max_lim {
                    let b_m = b & max_lim;
                    if let Some(hi) = lhs.max.checked_mul(b_m).filter(|&v| v <= max_lim) {
                        return SymScalar {
                            min: lhs.min * b_m,
                            max: hi,
                            expr: None,
                            align_mult,
                        };
                    }
                }
                return SymScalar {
                    min: 0,
                    max: max_lim,
                    expr: None,
                    align_mult,
                };
            }
            _ => {}
        }
    }
    let max_lim = width_mask(w);
    match op {
        AluOp::Add if lhs.max <= max_lim && rhs.max <= max_lim => {
            if let Some(hi) = lhs.max.checked_add(rhs.max).filter(|&v| v <= max_lim) {
                return SymScalar::range(lhs.min + rhs.min, hi);
            }
        }
        AluOp::Sub if lhs.max <= max_lim && rhs.max <= max_lim && lhs.min >= rhs.max => {
            return SymScalar::range(lhs.min - rhs.max, lhs.max - rhs.min);
        }
        AluOp::And => {
            return SymScalar::range(0, lhs.max.min(rhs.max).min(max_lim));
        }
        AluOp::Or if lhs.max <= max_lim && rhs.max <= max_lim => {
            return SymScalar::range(lhs.min.max(rhs.min), max_lim);
        }
        AluOp::Imul if lhs.max <= max_lim && rhs.max <= max_lim => {
            if let Some(hi) = lhs.max.checked_mul(rhs.max).filter(|&v| v <= max_lim) {
                return SymScalar::range(lhs.min * rhs.min, hi);
            }
        }
        _ => {}
    }
    match w {
        RegWidth::W32 => SymScalar::top32(),
        RegWidth::W64 => SymScalar::top(),
    }
}

pub(super) fn refine_cmp_branch(state: &mut AbstractState, cond: Cond) -> bool {
    let flags = state.flags.clone();
    match flags {
        FlagsState::Unknown => true,
        FlagsState::TestZero64 { reg, val } => {
            let Some(val) = state.try_tightened_scalar(val) else {
                return false;
            };
            match cond {
                Cond::E => {
                    if val.min > 0 {
                        return false;
                    }
                    apply_range_update(state, reg, val, 0, 0)
                }
                Cond::Ne => {
                    if val.max == 0 {
                        return false;
                    }
                    let new_min = val.min.max(1);
                    if new_min > val.max {
                        return false;
                    }
                    apply_range_update(state, reg, val, new_min, val.max)
                }
                _ => true,
            }
        }
        FlagsState::Cmp64 {
            lhs_reg,
            lhs,
            rhs_reg,
            rhs,
        } => {
            let Some(lhs) = state.try_tightened_scalar(lhs) else {
                return false;
            };
            let Some(rhs) = state.try_tightened_scalar(rhs) else {
                return false;
            };

            match cond {
                Cond::B => {
                    if lhs.min >= rhs.max {
                        return false;
                    }
                    let new_lhs_max = lhs.max.min(rhs.max.saturating_sub(1));
                    let new_rhs_min = rhs.min.max(lhs.min.saturating_add(1));
                    if new_lhs_max < lhs.min || new_rhs_min > rhs.max {
                        return false;
                    }
                    if !apply_range_update(state, lhs_reg, lhs, lhs.min, new_lhs_max)
                        || !apply_range_update(state, rhs_reg, rhs, new_rhs_min, rhs.max)
                    {
                        return false;
                    }
                    if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
                        if let Some(d) = le.delta.checked_sub(re.delta).and_then(|x| x.checked_add(1))
                        {
                            if !state.facts.add_le(le.atom, d, re.atom) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::Be => {
                    if lhs.min > rhs.max {
                        return false;
                    }
                    let new_lhs_max = lhs.max.min(rhs.max);
                    let new_rhs_min = rhs.min.max(lhs.min);
                    if !apply_range_update(state, lhs_reg, lhs, lhs.min, new_lhs_max)
                        || !apply_range_update(state, rhs_reg, rhs, new_rhs_min, rhs.max)
                    {
                        return false;
                    }
                    if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
                        if let Some(d) = le.delta.checked_sub(re.delta) {
                            if !state.facts.add_le(le.atom, d, re.atom) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::A => {
                    if rhs.min >= lhs.max {
                        return false;
                    }
                    let new_lhs_min = lhs.min.max(rhs.min.saturating_add(1));
                    let new_rhs_max = rhs.max.min(lhs.max.saturating_sub(1));
                    if new_lhs_min > lhs.max || new_rhs_max < rhs.min {
                        return false;
                    }
                    if !apply_range_update(state, lhs_reg, lhs, new_lhs_min, lhs.max)
                        || !apply_range_update(state, rhs_reg, rhs, rhs.min, new_rhs_max)
                    {
                        return false;
                    }
                    if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
                        if let Some(d) = re.delta.checked_sub(le.delta).and_then(|x| x.checked_add(1))
                        {
                            if !state.facts.add_le(re.atom, d, le.atom) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::Ae => {
                    if rhs.min > lhs.max {
                        return false;
                    }
                    let new_lhs_min = lhs.min.max(rhs.min);
                    let new_rhs_max = rhs.max.min(lhs.max);
                    if !apply_range_update(state, lhs_reg, lhs, new_lhs_min, lhs.max)
                        || !apply_range_update(state, rhs_reg, rhs, rhs.min, new_rhs_max)
                    {
                        return false;
                    }
                    if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
                        if let Some(d) = re.delta.checked_sub(le.delta) {
                            if !state.facts.add_le(re.atom, d, le.atom) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::E => {
                    let lo = lhs.min.max(rhs.min);
                    let hi = lhs.max.min(rhs.max);
                    if lo > hi {
                        return false;
                    }
                    if !apply_range_update(state, lhs_reg, lhs, lo, hi)
                        || !apply_range_update(state, rhs_reg, rhs, lo, hi)
                    {
                        return false;
                    }
                    if let (Some(le), Some(re)) = (lhs.expr, rhs.expr) {
                        if let Some(d1) = le.delta.checked_sub(re.delta) {
                            if !state.facts.add_le(le.atom, d1, re.atom) {
                                return false;
                            }
                        }
                        if let Some(d2) = re.delta.checked_sub(le.delta) {
                            if !state.facts.add_le(re.atom, d2, le.atom) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::Ne => {
                    if let (Some(a), Some(b)) = (lhs.is_const(), rhs.is_const()) {
                        if a == b {
                            return false;
                        }
                    }
                    if let Some(c) = rhs.is_const() {
                        if lhs.min == c {
                            let Some(new_min) = lhs.min.checked_add(1) else {
                                return false;
                            };
                            if new_min > lhs.max {
                                return false;
                            }
                            if !apply_range_update(state, lhs_reg, lhs, new_min, lhs.max) {
                                return false;
                            }
                        } else if lhs.max == c {
                            let Some(new_max) = lhs.max.checked_sub(1) else {
                                return false;
                            };
                            if lhs.min > new_max {
                                return false;
                            }
                            if !apply_range_update(state, lhs_reg, lhs, lhs.min, new_max) {
                                return false;
                            }
                        }
                    }
                    true
                }
                Cond::L | Cond::Le | Cond::G | Cond::Ge | Cond::O | Cond::No | Cond::S | Cond::Ns => true,
            }
        }
    }
}

pub(super) fn refine_reg_zero(
    state: &mut AbstractState,
    reg: Gpr,
    is_zero: bool,
    width: RegWidth,
) -> bool {
    let AbsVal::Scalar(raw) = *state.get(reg) else {
        return true;
    };
    let Some(val) = state.try_tightened_scalar(raw) else {
        return false;
    };
    if width == RegWidth::W32 && val.max > u32::MAX as u64 {
        return true;
    }
    if is_zero {
        if val.min > 0 {
            return false;
        }
        apply_range_update(state, Some(reg), val, 0, 0)
    } else {
        if val.max == 0 {
            return false;
        }
        let new_min = val.min.max(1);
        if new_min > val.max {
            return false;
        }
        apply_range_update(state, Some(reg), val, new_min, val.max)
    }
}

pub(super) fn invert_cond(c: Cond) -> Cond {
    match c {
        Cond::E => Cond::Ne,
        Cond::Ne => Cond::E,
        Cond::B => Cond::Ae,
        Cond::Ae => Cond::B,
        Cond::Be => Cond::A,
        Cond::A => Cond::Be,
        Cond::L => Cond::Ge,
        Cond::Ge => Cond::L,
        Cond::Le => Cond::G,
        Cond::G => Cond::Le,
        Cond::O => Cond::No,
        Cond::No => Cond::O,
        Cond::S => Cond::Ns,
        Cond::Ns => Cond::S,
    }
}

pub(super) fn apply_range_update(
    state: &mut AbstractState,
    reg_opt: Option<Gpr>,
    val: SymScalar,
    new_min: u64,
    new_max: u64,
) -> bool {
    if new_min > new_max {
        return false;
    }
    if let Some(e) = val.expr {
        let a_min_i = new_min as i128 - e.delta as i128;
        let a_max_i = new_max as i128 - e.delta as i128;
        if a_max_i < 0 || a_min_i > u64::MAX as i128 {
            return false;
        }
        let a_min = a_min_i.max(0) as u64;
        let a_max = a_max_i.min(u64::MAX as i128) as u64;
        if !state.facts.set_atom_bounds(e.atom, a_min, a_max) {
            return false;
        }
    }
    if let Some(r) = reg_opt {
        if let AbsVal::Scalar(mut s) = *state.get(r) {
            let lo = s.min.max(new_min);
            let hi = s.max.min(new_max);
            if lo > hi {
                return false;
            }
            s.min = lo;
            s.max = hi;
            state.regs[r.index()] = AbsVal::Scalar(s);
        }
    }
    true
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::domain::{SymAtom, SymExpr};

    fn assume_valid_scalar(v: u64, min: u64, max: u64, align_pow: u32) -> SymScalar {
        kani::assume(min <= v && v <= max);
        let align_mult = 1u64 << (align_pow.min(6));
        kani::assume(v % align_mult == 0);
        SymScalar {
            min,
            max,
            expr: None,
            align_mult,
        }
    }

    #[kani::proof]
    fn kani_pow2_align_divides_value() {
        let v: u64 = kani::any();
        let a = pow2_align(v);
        assert!(a >= 1 && a <= 64 && a.is_power_of_two());
        assert_eq!(v % a, 0);
    }

    #[kani::proof]
    fn kani_scalar_add_imm_sound_w64_and_w32() {
        let v: u64 = kani::any();
        let min: u64 = kani::any();
        let max: u64 = kani::any();
        let ap: u32 = kani::any();
        let imm: u64 = kani::any();
        let w = if kani::any() { RegWidth::W64 } else { RegWidth::W32 };
        let s = assume_valid_scalar(v, min, max, ap);
        let state = AbstractState::default_empty_for_proof();
        let out = scalar_add_imm(&state, s, imm, w, 0);
        let concrete = eval_const_binop(AluOp::Add, v, imm, w);
        assert!(out.min <= concrete && concrete <= out.max);
        assert!(out.align_mult >= 1 && out.align_mult <= 64 && out.align_mult.is_power_of_two());
        assert_eq!(concrete % out.align_mult, 0);
    }

    #[kani::proof]
    fn kani_scalar_sub_imm_sound_w64_and_w32() {
        let v: u64 = kani::any();
        let min: u64 = kani::any();
        let max: u64 = kani::any();
        let ap: u32 = kani::any();
        let imm: u64 = kani::any();
        let w = if kani::any() { RegWidth::W64 } else { RegWidth::W32 };
        let s = assume_valid_scalar(v, min, max, ap);
        let out = scalar_sub_imm(s, imm, w);
        let concrete = eval_const_binop(AluOp::Sub, v, imm, w);
        assert!(out.min <= concrete && concrete <= out.max);
        assert!(out.align_mult >= 1 && out.align_mult <= 64 && out.align_mult.is_power_of_two());
        assert_eq!(concrete % out.align_mult, 0);
    }

    #[kani::proof]
    fn kani_scalar_add_imm_symexpr_never_wraps() {
        let atom_val: u64 = kani::any();
        let delta: i64 = kani::any();
        let exact = (atom_val as i128) + (delta as i128);
        kani::assume(exact >= 0 && exact <= u64::MAX as i128);
        let v = exact as u64;
        let min: u64 = kani::any();
        let max: u64 = kani::any();
        kani::assume(min <= v && v <= max);
        let imm: u64 = kani::any();
        let s = SymScalar {
            min,
            max,
            expr: Some(SymExpr {
                atom: SymAtom::Param(0),
                delta,
            }),
            align_mult: 1,
        };
        let state = AbstractState::default_empty_for_proof();
        let out = scalar_add_imm(&state, s, imm, RegWidth::W64, 0);
        let concrete = v.wrapping_add(imm);
        assert!(out.min <= concrete && concrete <= out.max);
        if let Some(e) = out.expr {
            assert_eq!(e.atom, SymAtom::Param(0));
            let sym_exact = (atom_val as i128) + (e.delta as i128);
            assert!(sym_exact >= 0 && sym_exact <= u64::MAX as i128);
            assert_eq!(sym_exact as u64, concrete);
        }
    }

    #[kani::proof]
    fn kani_scalar_binop_linear_and_bitwise_sound() {
        let va: u64 = kani::any();
        let mina: u64 = kani::any();
        let maxa: u64 = kani::any();
        let apa: u32 = kani::any();
        let vb: u64 = kani::any();
        let minb: u64 = kani::any();
        let maxb: u64 = kani::any();
        let apb: u32 = kani::any();
        let lhs = assume_valid_scalar(va, mina, maxa, apa);
        let rhs = assume_valid_scalar(vb, minb, maxb, apb);
        let op_idx: u8 = kani::any();
        kani::assume(op_idx < 8);
        let op = match op_idx {
            0 => AluOp::Add,
            1 => AluOp::Sub,
            2 => AluOp::And,
            3 => AluOp::Or,
            4 => AluOp::Xor,
            5 => AluOp::Shl,
            6 => AluOp::Shr,
            _ => AluOp::Sar,
        };
        let w = if kani::any() { RegWidth::W64 } else { RegWidth::W32 };
        let state = AbstractState::default_empty_for_proof();
        let out = scalar_binop(&state, op, lhs, rhs, w, 0);
        let concrete = eval_const_binop(op, va, vb, w);
        assert!(out.min <= concrete && concrete <= out.max);
        assert!(out.align_mult >= 1 && out.align_mult <= 64 && out.align_mult.is_power_of_two());
        assert_eq!(concrete % out.align_mult, 0);
    }

    #[kani::proof]
    fn kani_scalar_binop_imul_sound_const_and_bounded() {
        let va: u64 = kani::any();
        let mina: u64 = kani::any();
        let maxa: u64 = kani::any();
        let apa: u32 = kani::any();
        let vb: u64 = kani::any();
        let minb: u64 = kani::any();
        let maxb: u64 = kani::any();
        let apb: u32 = kani::any();
        // Cover both exact small/medium products and W32/W64 overflow boundaries cleanly in SAT.
        kani::assume(maxb <= 16);
        kani::assume(
            maxa <= 0xFFFF
                || (mina >= (u32::MAX as u64 - 64) && maxa <= (u32::MAX as u64 + 64))
                || mina >= (u64::MAX - 64),
        );
        let lhs = assume_valid_scalar(va, mina, maxa, apa);
        let rhs = assume_valid_scalar(vb, minb, maxb, apb);
        let w = if kani::any() { RegWidth::W64 } else { RegWidth::W32 };
        let state = AbstractState::default_empty_for_proof();
        let out = scalar_binop(&state, AluOp::Imul, lhs, rhs, w, 0);
        let concrete = eval_const_binop(AluOp::Imul, va, vb, w);
        assert!(out.min <= concrete && concrete <= out.max);
        assert!(out.align_mult >= 1 && out.align_mult <= 64 && out.align_mult.is_power_of_two());
        assert_eq!(concrete % out.align_mult, 0);
    }
}

