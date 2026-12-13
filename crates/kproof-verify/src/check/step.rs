#![forbid(unsafe_code)]

use super::arith::{require_scalar, scalar_add_imm, scalar_binop, scalar_sub_imm, width_mask};
use crate::decode::{AluOp, Cond, DecodedInsn, RegWidth, SafeOp};
use crate::domain::{AbsVal, AbstractState, FlagsState, SymExpr, SymPtr, SymScalar};
use kproof_spec::{
    Contract, DiagCode, Diagnostic, MAX_PROLOGUE_SAVES, MAX_SAFE_REGION_BYTES, MAX_XMM_SAVES,
};

pub(super) fn step_non_branch(
    state: &mut AbstractState,
    di: &DecodedInsn,
    contract: &Contract,
    sym_count: usize,
) -> Result<(), Diagnostic> {
    let off = di.offset;
    let txt = &di.text;

    match di.op {
        SafeOp::Nop | SafeOp::Vzeroupper | SafeOp::Sfence => Ok(()),

        SafeOp::Prefetch { mem } => {
            match state.get(mem.base) {
                AbsVal::Ptr(_) => {}
                AbsVal::Uninit => {
                    return Err(Diagnostic::at_insn(
                        DiagCode::UninitRegRead,
                        off,
                        txt,
                        format!("prefetch reads uninitialized base register {}", mem.base),
                        Some("initialized Ptr base register".into()),
                        Some("Uninit".into()),
                        Some("prefetch only from a verified region pointer base"),
                    ));
                }
                other => {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidPointerBase,
                        off,
                        txt,
                        format!("prefetch base register {} must be a verified region Ptr (found {other:?})", mem.base),
                        Some("Ptr(region_id, offset)".into()),
                        Some(format!("{other:?}")),
                        Some("use a contract region pointer (not ContextStruct or scalar) as prefetch base"),
                    ));
                }
            }
            if !(-64..=4096).contains(&mem.disp) {
                return Err(Diagnostic::at_insn(
                    DiagCode::OutOfBoundsAccess,
                    off,
                    txt,
                    format!(
                        "prefetch displacement {} exceeds bounded lookahead window [-64, 4096]",
                        mem.disp
                    ),
                    Some("displacement in [-64, 4096]".into()),
                    Some(format!("{}", mem.disp)),
                    Some("keep software prefetch lookahead displacement within [-64, 4096] bytes"),
                ));
            }
            if let Some((idx, _)) = mem.index {
                let _ = require_scalar(state, idx, off, txt)?;
            }
            Ok(())
        }

        SafeOp::MovRR { dst, src, width } => match (width, state.get(src).clone()) {
            (RegWidth::W64, AbsVal::Uninit) => Err(Diagnostic::at_insn(
                DiagCode::UninitRegRead,
                off,
                txt,
                format!("mov reads uninitialized register {src}"),
                Some("initialized register".into()),
                Some("Uninit".into()),
                Some("initialize source register before copying"),
            )),
            (RegWidth::W64, val) => {
                state.set(dst, val);
                Ok(())
            }
            (RegWidth::W32, AbsVal::Scalar(s)) => {
                let s = state.tightened_scalar(s);
                let res = if s.max <= u32::MAX as u64 {
                    s
                } else if let Some(c) = s.is_const() {
                    SymScalar::constant((c as u32) as u64)
                } else {
                    SymScalar::top32()
                };
                state.set(dst, AbsVal::Scalar(res));
                Ok(())
            }
            (RegWidth::W32, AbsVal::Uninit) => Err(Diagnostic::at_insn(
                DiagCode::UninitRegRead,
                off,
                txt,
                format!("32-bit mov reads uninitialized register {src}"),
                Some("initialized Scalar register".into()),
                Some("Uninit".into()),
                Some("initialize source register before copying"),
            )),
            (RegWidth::W32, other) => Err(Diagnostic::at_insn(
                DiagCode::PointerArithmeticInvalid,
                off,
                txt,
                format!("32-bit mov cannot truncate non-scalar value {other:?}"),
                Some("Scalar".into()),
                Some(format!("{other:?}")),
                Some("use 64-bit mov for pointers or saved registers"),
            )),
        },

        SafeOp::MovImm { dst, imm, width } => {
            let val = match width {
                RegWidth::W64 => imm,
                RegWidth::W32 => (imm as u32) as u64,
            };
            state.set(dst, AbsVal::Scalar(SymScalar::constant(val)));
            Ok(())
        }

        SafeOp::Load { dst, mem, size } => {
            if let AbsVal::CtxPtr { param_idx } = *state.get(mem.base) {
                let val = state.load_ctx_field(param_idx, mem, size, false, contract, off, txt)?;
                state.set(dst, val);
                return Ok(());
            }
            state.check_memory_access(mem, size, false, false, contract, off, txt)?;
            state.set(dst, AbsVal::Scalar(SymScalar::range(0, size.max_val())));
            Ok(())
        }

        SafeOp::Store { mem, src, size } => {
            let _ = require_scalar(state, src, off, txt)?;
            state.check_memory_access(mem, size, true, false, contract, off, txt)?;
            Ok(())
        }

        SafeOp::BinOpRR { op, dst, src, width } => {
            if dst == src && matches!(op, AluOp::Xor | AluOp::Sub) {
                state.set(dst, AbsVal::Scalar(SymScalar::constant(0)));
                state.kill_flags();
                return Ok(());
            }
            if op == AluOp::Add && width == RegWidth::W64 {
                if let AbsVal::Ptr(p) = *state.get(dst) {
                    let s = require_scalar(state, src, off, txt)?;
                    if let Some(c) = s.is_const() {
                        if let Some(new_off) = p
                            .offset_bytes
                            .checked_add(c)
                            .filter(|&v| v <= MAX_SAFE_REGION_BYTES)
                        {
                            state.set(
                                dst,
                                AbsVal::Ptr(SymPtr {
                                    region_idx: p.region_idx,
                                    offset_bytes: new_off,
                                }),
                            );
                            state.kill_flags();
                            return Ok(());
                        }
                    }
                    return Err(Diagnostic::at_insn(
                        DiagCode::PointerArithmeticInvalid,
                        off,
                        txt,
                        "dynamic pointer addition is unsupported; use indexed addressing `[base + idx*scale]`",
                        Some("constant pointer offset or `[base + idx*scale]`".into()),
                        Some(format!("Ptr + {s:?}")),
                        Some("keep base pointer fixed and increment an integer index register"),
                    ));
                }
            }
            let lhs = require_scalar(state, dst, off, txt)?;
            let rhs = require_scalar(state, src, off, txt)?;
            let mut res = scalar_binop(state, op, lhs, rhs, width, sym_count);

            // Monotonic bounded addition (`add write_idx, popcnt_0_16`): preserve symbolic upper/lower
            // difference bounds via a fresh Temp atom so `write_idx <= read_idx` holds inductively!
            if op == AluOp::Add && width == RegWidth::W64 && rhs.is_const().is_none() && rhs.max <= 4096 {
                if let Some(le) = lhs.expr {
                    let no_wrap = lhs.max.checked_add(rhs.max).is_some()
                        || (0..sym_count).any(|sid| state.facts.proves_scalar_plus_le_param(lhs, rhs.max, sid));
                    if no_wrap {
                        let t = state.fresh_temp();
                        let lo = lhs.min.saturating_add(rhs.min);
                        let hi = lhs.max.saturating_add(rhs.max);
                        state.facts.set_atom_bounds(t, lo, hi);
                        if let Some(d_lo) = le.delta.checked_add(rhs.min as i64) {
                            let _ = state.facts.add_le(le.atom, d_lo, t);
                        }
                        if let Some(d_hi) = le.delta.checked_add(rhs.max as i64).and_then(|v| v.checked_neg()) {
                            let _ = state.facts.add_le(t, d_hi, le.atom);
                        }
                        res = SymScalar {
                            min: lo,
                            max: hi,
                            expr: Some(SymExpr { atom: t, delta: 0 }),
                            align_mult: lhs.align_mult.min(rhs.align_mult),
                        };
                    }
                }
            }

            // Dynamic bitmask bounds narrowing (`and idx, mask` where `mask == table_len - 1`):
            // Since unsigned `0 <= (a & b) <= b`, record `t <= expr` in FactStore so `t < table_len` is proven!
            if op == AluOp::And && width == RegWidth::W64 && (lhs.expr.is_some() || rhs.expr.is_some()) {
                let t = state.fresh_temp();
                state.facts.set_atom_bounds(t, 0, res.max);
                if let Some(le) = lhs.expr {
                    if let Some(neg_d) = le.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, le.atom);
                    }
                }
                if let Some(re) = rhs.expr {
                    if let Some(neg_d) = re.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, re.atom);
                    }
                }
                res.expr = Some(SymExpr { atom: t, delta: 0 });
            }

            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::BinOpRI { op, dst, imm, width } => {
            if op == AluOp::Add && width == RegWidth::W64 {
                if let AbsVal::Ptr(p) = *state.get(dst) {
                    if let Some(new_off) = p
                        .offset_bytes
                        .checked_add(imm)
                        .filter(|&v| v <= MAX_SAFE_REGION_BYTES)
                    {
                        state.set(
                            dst,
                            AbsVal::Ptr(SymPtr {
                                region_idx: p.region_idx,
                                offset_bytes: new_off,
                            }),
                        );
                        state.kill_flags();
                        return Ok(());
                    }
                    return Err(Diagnostic::at_insn(
                        DiagCode::PointerArithmeticInvalid,
                        off,
                        txt,
                        "pointer immediate addition overflowed safe region offset bound",
                        None,
                        None,
                        None,
                    ));
                }
            }
            let lhs = require_scalar(state, dst, off, txt)?;
            let res = scalar_binop(state, op, lhs, SymScalar::constant(imm), width, sym_count);
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::BinOp3RR {
            op,
            dst,
            src1,
            src2,
            width,
            sets_flags,
        } => {
            if src1 == src2 && matches!(op, AluOp::Xor | AluOp::Sub) {
                state.set(dst, AbsVal::Scalar(SymScalar::constant(0)));
                if sets_flags {
                    state.kill_flags();
                }
                return Ok(());
            }
            if op == AluOp::Add && width == RegWidth::W64 {
                if let AbsVal::Ptr(p) = *state.get(src1) {
                    let s = require_scalar(state, src2, off, txt)?;
                    if let Some(c) = s.is_const() {
                        if let Some(new_off) = p
                            .offset_bytes
                            .checked_add(c)
                            .filter(|&v| v <= MAX_SAFE_REGION_BYTES)
                        {
                            state.set(
                                dst,
                                AbsVal::Ptr(SymPtr {
                                    region_idx: p.region_idx,
                                    offset_bytes: new_off,
                                }),
                            );
                            if sets_flags {
                                state.kill_flags();
                            }
                            return Ok(());
                        }
                    }
                    return Err(Diagnostic::at_insn(
                        DiagCode::PointerArithmeticInvalid,
                        off,
                        txt,
                        "dynamic pointer addition is unsupported; use indexed addressing `[base, idx, lsl #scale]`",
                        Some("constant pointer offset or `[base, idx, lsl #scale]`".into()),
                        Some(format!("Ptr + {s:?}")),
                        Some("keep base pointer fixed and increment an integer index register"),
                    ));
                }
            }
            let mut lhs = require_scalar(state, src1, off, txt)?;
            let mut rhs = require_scalar(state, src2, off, txt)?;
            if sets_flags && op == AluOp::Sub && width == RegWidth::W64 {
                if lhs.expr.is_none() {
                    let t = state.fresh_temp();
                    state.facts.set_atom_bounds(t, lhs.min, lhs.max);
                    lhs.expr = Some(SymExpr { atom: t, delta: 0 });
                    state.regs[src1.index()] = AbsVal::Scalar(lhs);
                    if src2 == src1 {
                        rhs = lhs;
                    }
                }
                if src2 != src1 && rhs.expr.is_none() {
                    let t = state.fresh_temp();
                    state.facts.set_atom_bounds(t, rhs.min, rhs.max);
                    rhs.expr = Some(SymExpr { atom: t, delta: 0 });
                    state.regs[src2.index()] = AbsVal::Scalar(rhs);
                }
            }
            let mut res = scalar_binop(state, op, lhs, rhs, width, sym_count);

            if op == AluOp::Add && width == RegWidth::W64 && rhs.is_const().is_none() && rhs.max <= 4096 {
                if let Some(le) = lhs.expr {
                    let no_wrap = lhs.max.checked_add(rhs.max).is_some()
                        || (0..sym_count).any(|sid| state.facts.proves_scalar_plus_le_param(lhs, rhs.max, sid));
                    if no_wrap {
                        let t = state.fresh_temp();
                        let lo = lhs.min.saturating_add(rhs.min);
                        let hi = lhs.max.saturating_add(rhs.max);
                        state.facts.set_atom_bounds(t, lo, hi);
                        if let Some(d_lo) = le.delta.checked_add(rhs.min as i64) {
                            let _ = state.facts.add_le(le.atom, d_lo, t);
                        }
                        if let Some(d_hi) = le.delta.checked_add(rhs.max as i64).and_then(|v| v.checked_neg()) {
                            let _ = state.facts.add_le(t, d_hi, le.atom);
                        }
                        res = SymScalar {
                            min: lo,
                            max: hi,
                            expr: Some(SymExpr { atom: t, delta: 0 }),
                            align_mult: lhs.align_mult.min(rhs.align_mult),
                        };
                    }
                }
            }

            if op == AluOp::And && width == RegWidth::W64 && (lhs.expr.is_some() || rhs.expr.is_some()) {
                let t = state.fresh_temp();
                state.facts.set_atom_bounds(t, 0, res.max);
                if let Some(le) = lhs.expr {
                    if let Some(neg_d) = le.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, le.atom);
                    }
                }
                if let Some(re) = rhs.expr {
                    if let Some(neg_d) = re.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, re.atom);
                    }
                }
                res.expr = Some(SymExpr { atom: t, delta: 0 });
            }

            if sets_flags {
                if op == AluOp::Sub && width == RegWidth::W64 {
                    state.flags = FlagsState::Cmp64 {
                        lhs_reg: Some(src1),
                        lhs,
                        rhs_reg: Some(src2),
                        rhs,
                    };
                } else if op == AluOp::And && src1 == src2 && width == RegWidth::W64 {
                    state.flags = FlagsState::TestZero64 {
                        reg: Some(src1),
                        val: lhs,
                    };
                } else {
                    state.kill_flags();
                }
            }
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::BinOp3RI {
            op,
            dst,
            src,
            imm,
            width,
            sets_flags,
        } => {
            if op == AluOp::Add && width == RegWidth::W64 {
                if let AbsVal::Ptr(p) = *state.get(src) {
                    if let Some(new_off) = p
                        .offset_bytes
                        .checked_add(imm)
                        .filter(|&v| v <= MAX_SAFE_REGION_BYTES)
                    {
                        state.set(
                            dst,
                            AbsVal::Ptr(SymPtr {
                                region_idx: p.region_idx,
                                offset_bytes: new_off,
                            }),
                        );
                        if sets_flags {
                            state.kill_flags();
                        }
                        return Ok(());
                    }
                    return Err(Diagnostic::at_insn(
                        DiagCode::PointerArithmeticInvalid,
                        off,
                        txt,
                        "pointer immediate addition overflowed safe region offset bound",
                        None,
                        None,
                        None,
                    ));
                }
            }
            let lhs = require_scalar(state, src, off, txt)?;
            let res = scalar_binop(state, op, lhs, SymScalar::constant(imm), width, sym_count);
            if sets_flags {
                if op == AluOp::Sub && width == RegWidth::W64 {
                    state.flags = FlagsState::Cmp64 {
                        lhs_reg: Some(src),
                        lhs,
                        rhs_reg: None,
                        rhs: SymScalar::constant(imm),
                    };
                } else {
                    state.kill_flags();
                }
            }
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::Movk {
            dst,
            imm16,
            shift,
            width,
        } => {
            let s = require_scalar(state, dst, off, txt)?;
            let res = if let Some(c) = s.is_const() {
                let clear_mask = !(0xFFFFu64 << shift);
                let combined = (c & clear_mask) | ((imm16 as u64) << shift);
                let masked = match width {
                    RegWidth::W64 => combined,
                    RegWidth::W32 => (combined as u32) as u64,
                };
                SymScalar::constant(masked)
            } else {
                match width {
                    RegWidth::W64 => SymScalar::top(),
                    RegWidth::W32 => SymScalar::top32(),
                }
            };
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::Csel {
            cond,
            dst,
            src_true,
            src_false,
            width,
        } => {
            let ts = match src_true {
                Some(r) => require_scalar(state, r, off, txt)?,
                None => SymScalar::constant(0),
            };
            let fs = match src_false {
                Some(r) => require_scalar(state, r, off, txt)?,
                None => SymScalar::constant(0),
            };
            let is_unsigned_min_clamp = width == RegWidth::W64
                && matches!(
                    (src_true, src_false, &state.flags),
                    (
                        Some(rt),
                        Some(rf),
                        FlagsState::Cmp64 {
                            lhs_reg,
                            lhs,
                            rhs_reg,
                            rhs,
                        },
                    ) if lhs.expr.is_some()
                        && rhs.expr.is_some()
                        && ((matches!(cond, Cond::B | Cond::Be)
                            && *lhs_reg == Some(rt)
                            && *rhs_reg == Some(rf)
                            && ts == *lhs
                            && fs == *rhs)
                            || (matches!(cond, Cond::A | Cond::Ae)
                                && *lhs_reg == Some(rf)
                                && *rhs_reg == Some(rt)
                                && ts == *rhs
                                && fs == *lhs))
                );
            let joined = if is_unsigned_min_clamp {
                let lo = ts.min.min(fs.min);
                let hi = ts.max.min(fs.max);
                let mut res = SymScalar::range(lo, hi);
                let t = state.fresh_temp();
                state.facts.set_atom_bounds(t, lo, hi);
                if let Some(te) = ts.expr {
                    if let Some(neg_d) = te.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, te.atom);
                    }
                }
                if let Some(fe) = fs.expr {
                    if let Some(neg_d) = fe.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, fe.atom);
                    }
                }
                res.expr = Some(SymExpr { atom: t, delta: 0 });
                res
            } else {
                match width {
                    RegWidth::W64 => SymScalar::range(ts.min.min(fs.min), ts.max.max(fs.max)),
                    RegWidth::W32 => {
                        if ts.max <= u32::MAX as u64 && fs.max <= u32::MAX as u64 {
                            SymScalar::range(ts.min.min(fs.min), ts.max.max(fs.max))
                        } else {
                            SymScalar::top32()
                        }
                    }
                }
            };
            state.set(dst, AbsVal::Scalar(joined));
            Ok(())
        }

        SafeOp::ImulRRI {
            dst,
            src,
            imm,
            width,
        } => {
            let lhs = require_scalar(state, src, off, txt)?;
            let res = scalar_binop(
                state,
                AluOp::Imul,
                lhs,
                SymScalar::constant(imm as u64),
                width,
                sym_count,
            );
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Inc { dst, width } => {
            let lhs = require_scalar(state, dst, off, txt)?;
            let res = scalar_add_imm(state, lhs, 1, width, sym_count);
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Dec { dst, width } => {
            let lhs = require_scalar(state, dst, off, txt)?;
            let res = scalar_sub_imm(lhs, 1, width);
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Neg { dst, width } => {
            let lhs = require_scalar(state, dst, off, txt)?;
            let res = if let Some(c) = lhs.is_const() {
                let v = match width {
                    RegWidth::W64 => c.wrapping_neg(),
                    RegWidth::W32 => ((c as u32).wrapping_neg()) as u64,
                };
                SymScalar::constant(v)
            } else {
                match width {
                    RegWidth::W64 => SymScalar::top(),
                    RegWidth::W32 => SymScalar::top32(),
                }
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Not { dst, width } => {
            let lhs = require_scalar(state, dst, off, txt)?;
            let res = if let Some(c) = lhs.is_const() {
                let v = match width {
                    RegWidth::W64 => !c,
                    RegWidth::W32 => (!(c as u32)) as u64,
                };
                SymScalar::constant(v)
            } else {
                match width {
                    RegWidth::W64 => SymScalar::top(),
                    RegWidth::W32 => SymScalar::top32(),
                }
            };
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::Popcnt { dst, src, width } => {
            let s = require_scalar(state, src, off, txt)?;
            let max_bits = match width {
                RegWidth::W32 => 32u64,
                RegWidth::W64 => 64u64,
            };
            let res = if let Some(c) = s.is_const() {
                let cnt = match width {
                    RegWidth::W32 => (c as u32).count_ones() as u64,
                    RegWidth::W64 => c.count_ones() as u64,
                };
                SymScalar::constant(cnt)
            } else {
                // Any unsigned integer `v <= s.max` has at most `64 - s.max.leading_zeros()` set bits!
                // E.g. `kmovw` gives `s.max = 0xFFFF` -> `popcnt` strictly bounded to `[0, 16]`.
                let max_possible = (64 - s.max.leading_zeros()) as u64;
                SymScalar::range(0, max_possible.min(max_bits))
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::CarryAluRR { dst, src, width } => {
            let _ = require_scalar(state, dst, off, txt)?;
            let _ = require_scalar(state, src, off, txt)?;
            let res = match width {
                RegWidth::W64 => SymScalar::top(),
                RegWidth::W32 => SymScalar::top32(),
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::CarryAluRI { dst, width } => {
            let _ = require_scalar(state, dst, off, txt)?;
            let res = match width {
                RegWidth::W64 => SymScalar::top(),
                RegWidth::W32 => SymScalar::top32(),
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::SignExtReg { dst, src, width } => {
            let _ = require_scalar(state, src, off, txt)?;
            let res = match width {
                RegWidth::W64 => SymScalar::top(),
                RegWidth::W32 => SymScalar::top32(),
            };
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::LoadSignExt {
            dst,
            mem,
            size,
            width,
        } => {
            state.check_memory_access(mem, size, false, false, contract, off, txt)?;
            let res = match width {
                RegWidth::W64 => SymScalar::top(),
                RegWidth::W32 => SymScalar::top32(),
            };
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::BitScan { dst, src, width } => {
            let _ = require_scalar(state, src, off, txt)?;
            let max_bits = match width {
                RegWidth::W32 => 32u64,
                RegWidth::W64 => 64u64,
            };
            state.set(dst, AbsVal::Scalar(SymScalar::range(0, max_bits)));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Blsr { dst, src, width } => {
            let s = require_scalar(state, src, off, txt)?;
            let mask = width_mask(width);
            let res = if let Some(c) = s.is_const() {
                let cm = c & mask;
                SymScalar::constant(cm & cm.wrapping_sub(1))
            } else {
                SymScalar::range(0, s.max.min(mask))
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Bswap { dst, width } => {
            let s = require_scalar(state, dst, off, txt)?;
            let res = if let Some(c) = s.is_const() {
                match width {
                    RegWidth::W32 => SymScalar::constant((c as u32).swap_bytes() as u64),
                    RegWidth::W64 => SymScalar::constant(c.swap_bytes()),
                }
            } else {
                match width {
                    RegWidth::W64 => SymScalar::top(),
                    RegWidth::W32 => SymScalar::top32(),
                }
            };
            state.set(dst, AbsVal::Scalar(res));
            Ok(())
        }

        SafeOp::RotateImm { dst, width } => {
            let _ = require_scalar(state, dst, off, txt)?;
            let res = match width {
                RegWidth::W64 => SymScalar::top(),
                RegWidth::W32 => SymScalar::top32(),
            };
            state.set(dst, AbsVal::Scalar(res));
            state.kill_flags();
            Ok(())
        }

        SafeOp::Lea { dst, mem, width } => {
            if width == RegWidth::W64 && mem.index.is_none() {
                if let AbsVal::Ptr(p) = *state.get(mem.base) {
                    let new_off = (p.offset_bytes as i128) + (mem.disp as i128);
                    if new_off >= 0 && new_off <= MAX_SAFE_REGION_BYTES as i128 {
                        state.set(
                            dst,
                            AbsVal::Ptr(SymPtr {
                                region_idx: p.region_idx,
                                offset_bytes: new_off as u64,
                            }),
                        );
                        return Ok(());
                    }
                    return Err(Diagnostic::at_insn(
                        DiagCode::PointerArithmeticInvalid,
                        off,
                        txt,
                        format!("lea pointer offset {new_off} out of safe range"),
                        None,
                        None,
                        None,
                    ));
                }
            }

            let base_s = require_scalar(state, mem.base, off, txt)?;
            let mut acc = base_s;
            if let Some((idx_reg, scale)) = mem.index {
                let idx_s = require_scalar(state, idx_reg, off, txt)?;
                let scaled = scalar_binop(
                    state,
                    AluOp::Imul,
                    idx_s,
                    SymScalar::constant(scale),
                    width,
                    sym_count,
                );
                acc = scalar_binop(state, AluOp::Add, acc, scaled, width, sym_count);
            }
            if mem.disp >= 0 {
                acc = scalar_add_imm(state, acc, mem.disp as u64, width, sym_count);
            } else {
                acc = scalar_sub_imm(acc, mem.disp.unsigned_abs(), width);
            }
            if width == RegWidth::W32 && acc.max > u32::MAX as u64 {
                acc = SymScalar::top32();
            }
            state.set(dst, AbsVal::Scalar(acc));
            Ok(())
        }

        SafeOp::CmpRR { lhs, rhs, width } => {
            let mut ls = require_scalar(state, lhs, off, txt)?;
            let mut rs = require_scalar(state, rhs, off, txt)?;
            if width == RegWidth::W64 {
                // Dynamic bounds narrowing: attach a fresh Temp atom to any dynamically loaded/computed
                // register lacking a symbolic expr so `cmp idx, cap; jae skip` proves `idx < cap`!
                if ls.expr.is_none() {
                    let t = state.fresh_temp();
                    state.facts.set_atom_bounds(t, ls.min, ls.max);
                    ls.expr = Some(SymExpr { atom: t, delta: 0 });
                    state.regs[lhs.index()] = AbsVal::Scalar(ls);
                    if lhs == rhs {
                        rs = ls;
                    }
                }
                if rhs != lhs && rs.expr.is_none() {
                    let t = state.fresh_temp();
                    state.facts.set_atom_bounds(t, rs.min, rs.max);
                    rs.expr = Some(SymExpr { atom: t, delta: 0 });
                    state.regs[rhs.index()] = AbsVal::Scalar(rs);
                }
                state.flags = FlagsState::Cmp64 {
                    lhs_reg: Some(lhs),
                    lhs: ls,
                    rhs_reg: Some(rhs),
                    rhs: rs,
                };
            } else {
                state.kill_flags();
            }
            Ok(())
        }

        SafeOp::CmpRI { lhs, imm, width } => {
            let ls = require_scalar(state, lhs, off, txt)?;
            if width == RegWidth::W64 {
                state.flags = FlagsState::Cmp64 {
                    lhs_reg: Some(lhs),
                    lhs: ls,
                    rhs_reg: None,
                    rhs: SymScalar::constant(imm),
                };
            } else {
                state.kill_flags();
            }
            Ok(())
        }

        SafeOp::TestRR { lhs, rhs, width } => {
            let ls = require_scalar(state, lhs, off, txt)?;
            let _rs = require_scalar(state, rhs, off, txt)?;
            if width == RegWidth::W64 && lhs == rhs {
                state.flags = FlagsState::TestZero64 {
                    reg: Some(lhs),
                    val: ls,
                };
            } else {
                state.kill_flags();
            }
            Ok(())
        }

        SafeOp::Cmov {
            cond,
            dst,
            src,
            width,
        } => {
            let ds = require_scalar(state, dst, off, txt)?;
            let ss = require_scalar(state, src, off, txt)?;
            // Sound unsigned upper-bound clamp refinement:
            //   `cmp dst, src; cmova/cmovae dst, src`  => dst_new = min(dst, src) <= src
            //   `cmp src, dst; cmovb/cmovbe dst, src`  => dst_new = min(dst, src) <= src
            // Requires exact symbolic identity match with captured `Cmp64` operands so flag-preserving
            // intervening `mov`/`lea` mutations can never spoof a stale comparison.
            let is_unsigned_min_clamp = width == RegWidth::W64
                && matches!(
                    state.flags,
                    FlagsState::Cmp64 {
                        lhs_reg,
                        lhs,
                        rhs_reg,
                        rhs,
                    } if lhs.expr.is_some()
                        && rhs.expr.is_some()
                        && ((matches!(cond, Cond::A | Cond::Ae)
                            && lhs_reg == Some(dst)
                            && rhs_reg == Some(src)
                            && ds == lhs
                            && ss == rhs)
                            || (matches!(cond, Cond::B | Cond::Be)
                                && lhs_reg == Some(src)
                                && rhs_reg == Some(dst)
                                && ds == rhs
                                && ss == lhs))
                );
            let joined = if is_unsigned_min_clamp {
                let lo = ds.min.min(ss.min);
                let hi = ds.max.min(ss.max);
                let mut res = SymScalar::range(lo, hi);
                let t = state.fresh_temp();
                state.facts.set_atom_bounds(t, lo, hi);
                if let Some(se) = ss.expr {
                    if let Some(neg_d) = se.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, se.atom);
                    }
                }
                if let Some(de) = ds.expr {
                    if let Some(neg_d) = de.delta.checked_neg() {
                        let _ = state.facts.add_le(t, neg_d, de.atom);
                    }
                }
                res.expr = Some(SymExpr { atom: t, delta: 0 });
                res
            } else {
                match width {
                    RegWidth::W64 => SymScalar::range(ds.min.min(ss.min), ds.max.max(ss.max)),
                    RegWidth::W32 => {
                        if ds.max <= u32::MAX as u64 && ss.max <= u32::MAX as u64 {
                            SymScalar::range(ds.min.min(ss.min), ds.max.max(ss.max))
                        } else {
                            SymScalar::top32()
                        }
                    }
                }
            };
            state.set(dst, AbsVal::Scalar(joined));
            Ok(())
        }

        SafeOp::PushReg { reg } => {
            if !state.saved_xmm_slots.is_empty() {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    "cannot push GPR after allocating prologue XMM frame (push GPRs before `sub rsp`)",
                    Some("empty saved_xmm_slots".into()),
                    Some(format!("{} XMM frame slots active", state.saved_xmm_slots.len())),
                    Some("place all GPR `push` instructions before `save_xmm` / `sub rsp`"),
                ));
            }
            if state.saved_stack.len() >= MAX_PROLOGUE_SAVES {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackDepthExceeded,
                    off,
                    txt,
                    format!(
                        "prologue push depth exceeds maximum of {MAX_PROLOGUE_SAVES} callee-saved slots"
                    ),
                    Some(format!("saved_stack.len() < {MAX_PROLOGUE_SAVES}")),
                    Some(format!("depth = {}", state.saved_stack.len())),
                    Some("push at most 8 callee-saved GPRs in the function prologue"),
                ));
            }
            if !contract.abi.callee_saved().contains(&reg)
                || *state.get(reg) != AbsVal::Initial(reg)
                || state.saved_stack.contains(&reg)
            {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    format!(
                        "push `{reg}` is only allowed for pristine ABI callee-saved registers (found {:?})",
                        state.get(reg)
                    ),
                    Some(format!("Initial({reg}) for callee-saved GPR under {}", contract.abi)),
                    Some(format!("{:?}", state.get(reg))),
                    Some("only push unmodified callee-saved registers in the prologue"),
                ));
            }
            state.saved_stack.push(reg);
            Ok(())
        }

        SafeOp::PopReg { reg } => {
            if !state.saved_xmm_slots.is_empty() {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    "cannot pop GPR while prologue XMM frame is still active (restore XMM and `add rsp` first)",
                    Some("empty saved_xmm_slots".into()),
                    Some(format!("{} XMM frame slots active", state.saved_xmm_slots.len())),
                    Some("place `restore_xmm` / `add rsp` before popping callee-saved GPRs"),
                ));
            }
            let Some(saved_orig) = state.saved_stack.pop() else {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackUnderflow,
                    off,
                    txt,
                    "pop executed on empty saved_stack (stack underflow)",
                    Some("non-empty saved_stack matching prior prologue push".into()),
                    Some("empty saved_stack".into()),
                    Some("ensure every pop pairs with a preceding prologue push"),
                ));
            };
            state.set(reg, AbsVal::Initial(saved_orig));
            Ok(())
        }

        SafeOp::SubRspFrame { slots } => {
            if !state.saved_xmm_slots.is_empty() {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    "nested or repeated `sub rsp` XMM frame allocation is forbidden",
                    Some("no active XMM frame".into()),
                    Some(format!("{} slots already allocated", state.saved_xmm_slots.len())),
                    Some("allocate the fixed XMM save frame once in the prologue"),
                ));
            }
            if slots == 0 || (slots as usize) > MAX_XMM_SAVES {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackDepthExceeded,
                    off,
                    txt,
                    format!("XMM stack frame slot count {slots} out of range 1..={MAX_XMM_SAVES}"),
                    None,
                    None,
                    None,
                ));
            }
            state.saved_xmm_slots = vec![None; slots as usize];
            state.kill_flags();
            Ok(())
        }

        SafeOp::AddRspFrame { slots } => {
            if state.saved_xmm_slots.len() != slots as usize {
                return Err(Diagnostic::at_insn(
                    DiagCode::UnbalancedStack,
                    off,
                    txt,
                    format!(
                        "`add rsp, {}` does not match active XMM stack frame size ({} bytes)",
                        (slots as usize) * 16,
                        state.saved_xmm_slots.len() * 16
                    ),
                    Some(format!("add rsp, {}", state.saved_xmm_slots.len() * 16)),
                    Some(txt.into()),
                    Some("release the exact prologue XMM stack frame size before `ret`"),
                ));
            }
            for &slot_val in &state.saved_xmm_slots {
                if let Some((k, _)) = slot_val {
                    if !state.xmm_pristine[k as usize] {
                        return Err(Diagnostic::at_insn(
                            DiagCode::CalleeSavedClobber,
                            off,
                            txt,
                            format!("releasing XMM stack frame before restoring callee-saved xmm{k}"),
                            Some(format!("vmovups xmm{k}, [rsp + ...] before `add rsp`")),
                            Some(format!("clobbered xmm{k}")),
                            Some("restore every saved xmm6..=xmm15 before `add rsp`"),
                        ));
                    }
                }
            }
            state.saved_xmm_slots.clear();
            state.kill_flags();
            Ok(())
        }

        SafeOp::SaveXmmSlot { slot, src, bytes } => {
            let idx = slot as usize;
            if idx >= state.saved_xmm_slots.len() {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    format!(
                        "XMM save slot {slot} out of bounds for active frame ({} slots)",
                        state.saved_xmm_slots.len()
                    ),
                    Some("allocated prologue XMM frame (`sub rsp, 16*N`)".into()),
                    Some(format!("slot {slot} of {}", state.saved_xmm_slots.len())),
                    Some("allocate a fixed XMM frame via `sub rsp, 16*N` before saving xmm6..=xmm15"),
                ));
            }
            if state.saved_xmm_slots[idx].is_some()
                || !state.xmm_pristine[src as usize]
                || state
                    .saved_xmm_slots
                    .iter()
                    .any(|s| matches!(s, Some((k, _)) if *k == src))
            {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    format!("cannot save xmm{src} into slot {slot} (slot occupied or xmm{src} already saved/clobbered)"),
                    Some(format!("empty slot and pristine xmm{src}")),
                    Some(format!("slots={:?}", state.saved_xmm_slots)),
                    Some("save each pristine callee-saved xmm6..=xmm15 once into its own frame slot"),
                ));
            }
            state.saved_xmm_slots[idx] = Some((src, bytes));
            Ok(())
        }

        SafeOp::RestoreXmmSlot { slot, dst, bytes } => {
            let idx = slot as usize;
            let Some(Some((saved_reg, saved_bytes))) = state.saved_xmm_slots.get(idx).copied() else {
                return Err(Diagnostic::at_insn(
                    DiagCode::CalleeSavedClobber,
                    off,
                    txt,
                    format!(
                        "XMM restore slot {slot} does not hold saved vec{dst} (slots={:?})",
                        state.saved_xmm_slots
                    ),
                    Some(format!("slot {slot} holding vec{dst}")),
                    Some(format!("{:?}", state.saved_xmm_slots.get(idx))),
                    Some("restore each callee-saved vector register from the exact slot where it was saved"),
                ));
            };
            if saved_reg != dst {
                return Err(Diagnostic::at_insn(
                    DiagCode::CalleeSavedClobber,
                    off,
                    txt,
                    format!(
                        "XMM restore slot {slot} holds saved vec{saved_reg}, not vec{dst} (slots={:?})",
                        state.saved_xmm_slots
                    ),
                    Some(format!("slot {slot} holding vec{dst}")),
                    Some(format!("Some(({saved_reg}, {saved_bytes}B))")),
                    Some("restore each callee-saved vector register from the exact slot where it was saved"),
                ));
            }
            if bytes > saved_bytes {
                return Err(Diagnostic::at_insn(
                    DiagCode::StackMutationForbidden,
                    off,
                    txt,
                    format!(
                        "vector restore width ({bytes}B) exceeds saved stack slot width ({saved_bytes}B) for vec{dst} (would read uninitialized stack bytes)"
                    ),
                    Some(format!("restore width <= {saved_bytes}B")),
                    Some(format!("{bytes}B")),
                    Some("restore using the same width as the prologue save (e.g. `str d8`/`ldr d8` or `str q8`/`ldr q8`)"),
                ));
            }
            state.xmm_pristine[dst as usize] = true;
            state.vec_init[dst as usize] = false;
            Ok(())
        }

        // --- Verified SIMD & Opmask Transfer Functions ---
        SafeOp::VecZero { dst } => {
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecLoad {
            dst,
            mem,
            size,
            allow_ctx_f32,
        } => {
            if allow_ctx_f32 {
                if let AbsVal::CtxPtr { param_idx } = *state.get(mem.base) {
                    let _ = state.load_ctx_field(param_idx, mem, size, true, contract, off, txt)?;
                    state.write_vec(dst, contract, off, txt)?;
                    return Ok(());
                }
            }
            state.check_memory_access(mem, size, false, false, contract, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecStore {
            mem,
            src,
            size,
            require_aligned,
            is_non_temporal: _,
        } => {
            state.require_vec(src, off, txt)?;
            state.check_memory_access(mem, size, true, require_aligned, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecAlu2 { dst, src } => {
            state.require_vec(src, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecAlu3 { dst, src1, src2 } => {
            state.require_vec(src1, off, txt)?;
            state.require_vec(src2, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecAlu3Mem {
            dst,
            src1,
            mem,
            size,
        } => {
            state.require_vec(src1, off, txt)?;
            state.check_memory_access(mem, size, false, false, contract, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecFmaRR { dst, src1, src2 } => {
            state.require_vec(dst, off, txt)?;
            state.require_vec(src1, off, txt)?;
            state.require_vec(src2, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecFmaRM {
            dst,
            src1,
            mem,
            size,
        } => {
            state.require_vec(dst, off, txt)?;
            state.require_vec(src1, off, txt)?;
            state.check_memory_access(mem, size, false, false, contract, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecAlu4 { dst, src1, src2, src3 } => {
            state.require_vec(src1, off, txt)?;
            state.require_vec(src2, off, txt)?;
            state.require_vec(src3, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecToGpr { dst, src, max_u64 } => {
            state.require_vec(src, off, txt)?;
            state.set(dst, AbsVal::Scalar(SymScalar::range(0, max_u64)));
            Ok(())
        }

        SafeOp::GprToVec { dst, src } => {
            let _ = require_scalar(state, src, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecCmpMask {
            dst_k,
            merge_k,
            src1,
            src2,
            mem,
        } => {
            if let Some(mk) = merge_k {
                if mk != 0 {
                    state.require_mask(mk, off, txt)?;
                }
            }
            state.require_vec(src1, off, txt)?;
            if let Some(s2) = src2 {
                state.require_vec(s2, off, txt)?;
            }
            if let Some((m, sz)) = mem {
                state.check_memory_access(m, sz, false, false, contract, off, txt)?;
            }
            state.mask_init[dst_k as usize] = true;
            Ok(())
        }

        SafeOp::MaskAlu {
            dst_k,
            src1_k,
            src2_k,
        } => {
            state.require_mask(src1_k, off, txt)?;
            state.require_mask(src2_k, off, txt)?;
            state.mask_init[dst_k as usize] = true;
            Ok(())
        }

        SafeOp::MaskNot { dst_k, src_k } => {
            state.require_mask(src_k, off, txt)?;
            state.mask_init[dst_k as usize] = true;
            Ok(())
        }

        SafeOp::MaskToVec { dst_vec, src_k } => {
            state.require_mask(src_k, off, txt)?;
            state.write_vec(dst_vec, contract, off, txt)?;
            Ok(())
        }

        SafeOp::MaskToGpr {
            dst,
            src_k,
            max_u64,
        } => {
            state.require_mask(src_k, off, txt)?;
            state.set(dst, AbsVal::Scalar(SymScalar::range(0, max_u64)));
            Ok(())
        }

        SafeOp::VecCompressReg {
            dst,
            src,
            mask_k,
            zeroing,
        } => {
            if let Some(k) = mask_k {
                if k != 0 {
                    state.require_mask(k, off, txt)?;
                }
            }
            state.require_vec(src, off, txt)?;
            if !zeroing && mask_k.is_some_and(|k| k != 0) {
                state.require_vec(dst, off, txt)?;
            }
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecCompressMem {
            mem,
            src,
            mask_k,
            size,
        } => {
            if let Some(k) = mask_k {
                if k != 0 {
                    state.require_mask(k, off, txt)?;
                }
            }
            state.require_vec(src, off, txt)?;
            state.check_memory_access(mem, size, true, false, contract, off, txt)?;
            Ok(())
        }

        SafeOp::VecBlendMask {
            dst,
            mask_k,
            src1,
            src2,
        } => {
            if let Some(k) = mask_k {
                if k != 0 {
                    state.require_mask(k, off, txt)?;
                }
            }
            state.require_vec(src1, off, txt)?;
            state.require_vec(src2, off, txt)?;
            state.write_vec(dst, contract, off, txt)?;
            Ok(())
        }

        SafeOp::Jmp { .. } | SafeOp::Jcc { .. } | SafeOp::Cbz { .. } | SafeOp::Ret => {
            unreachable!("control-flow ops handled in explorer")
        }
    }
}

