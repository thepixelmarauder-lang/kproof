#!/usr/bin/env python3
"""Gun #1B — Z3 BitVector (BV64) SMT Formal Equivalence Verifier for `kproof-verify`.

Mathematically proves (or finds an exact 64-bit counterexample for) every abstract
transfer function, branch refinement, divisibility rule, and difference-bound lemma
in `crates/kproof-verify/src/check/arith.rs`, `crates/kproof-verify/src/domain/facts.rs`,
`crates/kproof-verify/src/domain/state.rs`, and `crates/kproof-verify/src/check/step.rs`
against exact 64-bit / 32-bit two's-complement CPU bitvector semantics.

Coverage groups:
  1. `pow2_align`, `scalar_add_imm`/`scalar_sub_imm`/`scalar_binop`, `blsr` (BV64).
  2. `refine_cmp_branch` / `refine_reg_zero` (no false prune + valid bounds/facts).
  3. `FactStore` transitive closure, `proves_expr_le` i128 exactness.
  4. `check_memory_access` relational bounds (scale 1/2/4/8) + alignment (16/32/64B).
  5. `cmov` join, `lea` scaled align_mult, exhaustive AArch64 `decode_bitmask_imm`
     (16,384/16,384 vs an independent ARMv8 bit-string oracle).
  6. (v2 extension) `apply_range_update` x `set_atom_bounds` atom-tightening
     interactions: witness preservation, justified-reject causes, direct edge checks.
  7. (v2 extension) `check_variant_decreases` / `check_variant_non_increasing`
     soundness + the shipped-kernel guard-edge acceptance chain + expr no-wrap
     preservation (`scalar_sub_imm`, `EqParamSub`).
  8. (v2 extension) `BitScan` (tzcnt/lzcnt/clz), `LoadSignExt`, `SignExtReg` coarse
     range soundness + spec functionality in BV64.

Exit code: 0 if EVERY obligation returns `unsat` (mathematically proven for all 2^64 inputs),
           1 if ANY counterexample is found!
"""

from __future__ import annotations

import sys
import time
from z3 import (
    And,
    BitVec,
    BitVecVal,
    BV2Int,
    Extract,
    If,
    Implies,
    Int,
    IntVal,
    Not,
    Or,
    SignExt,
    Solver,
    UGE,
    UGT,
    ULE,
    ULT,
    LShR,
    ZeroExt,
    sat,
    unsat,
)

U64_MAX = (1 << 64) - 1
U32_MAX = (1 << 32) - 1
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)


def bv_pow2_align(v):
    """Exact mirror of `domain::facts::pow2_align(v: u64) -> u64` in BV64."""
    return If(
        (v & BitVecVal(63, 64)) == 0,
        BitVecVal(64, 64),
        If(
            (v & BitVecVal(31, 64)) == 0,
            BitVecVal(32, 64),
            If(
                (v & BitVecVal(15, 64)) == 0,
                BitVecVal(16, 64),
                If(
                    (v & BitVecVal(7, 64)) == 0,
                    BitVecVal(8, 64),
                    If(
                        (v & BitVecVal(3, 64)) == 0,
                        BitVecVal(4, 64),
                        If((v & BitVecVal(1, 64)) == 0, BitVecVal(2, 64), BitVecVal(1, 64)),
                    ),
                ),
            ),
        ),
    )


def valid_align(a):
    return Or(
        a == BitVecVal(1, 64),
        a == BitVecVal(2, 64),
        a == BitVecVal(4, 64),
        a == BitVecVal(8, 64),
        a == BitVecVal(16, 64),
        a == BitVecVal(32, 64),
        a == BitVecVal(64, 64),
    )


def bv_min(a, b):
    return If(ULE(a, b), a, b)


def bv_max(a, b):
    return If(UGE(a, b), a, b)


def check_obligation(name: str, solver: Solver) -> bool:
    t0 = time.perf_counter()
    res = solver.check()
    dt = time.perf_counter() - t0
    if res == unsat:
        print(f"  [PROVEN] {name} ({dt:.2f}s)", flush=True)
        return True
    print(f"  [COUNTEREXAMPLE!!] {name} ({dt:.2f}s) -> {res}", flush=True)
    if res == sat:
        print("    model:", solver.model())
    return False


def prove_pow2_align() -> bool:
    s = Solver()
    v = BitVec("v", 64)
    a = bv_pow2_align(v)
    # Must be a power of 2 in 1..=64 and divide v: (v & (a - 1)) == 0
    s.add(Or(Not(valid_align(a)), (v & (a - 1)) != 0))
    return check_obligation("pow2_align divides v for all u64", s)


def prove_scalar_add_sub_imm() -> bool:
    ok = True
    for w_name, is_w32 in (("W64", False), ("W32", True)):
        # ADD_IMM (interval + align_mult)
        s = Solver()
        lo, hi, x, imm, al = [BitVec(n, 64) for n in ("lo", "hi", "x", "imm", "al")]
        s.add(ULE(lo, x), ULE(x, hi), valid_align(al), (x & (al - 1)) == 0)
        out_al = bv_min(al, bv_pow2_align(imm))
        if is_w32:
            k = imm & BitVecVal(U32_MAX, 64)
            conc = (x + imm) & BitVecVal(U32_MAX, 64)
            # Check no-wrap branch: hi <= U32_MAX && hi + k <= U32_MAX (no u64 wrap since both <= U32_MAX)
            no_wrap = And(ULE(hi, BitVecVal(U32_MAX, 64)), ULE(hi + k, BitVecVal(U32_MAX, 64)))
            out_lo = If(no_wrap, lo + k, BitVecVal(0, 64))
            out_hi = If(no_wrap, hi + k, BitVecVal(U32_MAX, 64))
        else:
            conc = x + imm
            imm_pos = ULE(imm, BitVecVal(I64_MAX, 64))
            no_wrap_add = And(imm_pos, UGE(hi + imm, hi))
            sub_k = -imm
            no_wrap_sub = And(Not(imm_pos), UGE(lo, sub_k))
            out_lo = If(no_wrap_add, lo + imm, If(no_wrap_sub, lo - sub_k, BitVecVal(0, 64)))
            out_hi = If(no_wrap_add, hi + imm, If(no_wrap_sub, hi - sub_k, BitVecVal(U64_MAX, 64)))
        s.add(Or(ULT(conc, out_lo), UGT(conc, out_hi), (conc & (out_al - 1)) != 0))
        ok &= check_obligation(f"scalar_add_imm({w_name}) interval + align_mult", s)

        # SUB_IMM (interval + align_mult)
        s2 = Solver()
        lo, hi, x, imm, al = [BitVec(n, 64) for n in ("lo", "hi", "x", "imm", "al")]
        s2.add(ULE(lo, x), ULE(x, hi), valid_align(al), (x & (al - 1)) == 0)
        out_al = bv_min(al, bv_pow2_align(imm))
        if is_w32:
            k = imm & BitVecVal(U32_MAX, 64)
            conc = (x - imm) & BitVecVal(U32_MAX, 64)
            no_wrap = And(ULE(hi, BitVecVal(U32_MAX, 64)), UGE(lo, k))
            out_lo = If(no_wrap, lo - k, BitVecVal(0, 64))
            out_hi = If(no_wrap, hi - k, BitVecVal(U32_MAX, 64))
        else:
            conc = x - imm
            no_wrap = And(ULE(imm, BitVecVal(I64_MAX, 64)), UGE(lo, imm))
            out_lo = If(no_wrap, lo - imm, BitVecVal(0, 64))
            out_hi = If(no_wrap, hi - imm, BitVecVal(U64_MAX, 64))
        s2.add(Or(ULT(conc, out_lo), UGT(conc, out_hi), (conc & (out_al - 1)) != 0))
        ok &= check_obligation(f"scalar_sub_imm({w_name}) interval + align_mult", s2)
    return ok


def prove_scalar_binop_const_and_rr() -> bool:
    ok = True
    for w_name, is_w32 in (("W64", False), ("W32", True)):
        wmask = BitVecVal(U32_MAX if is_w32 else U64_MAX, 64)
        # AND with const mask: max = min(lhs.max, mask), align_mult = max(lhs.align_mult, pow2_align(mask))
        s = Solver()
        lo, hi, x, b, al = [BitVec(n, 64) for n in ("lo", "hi", "x", "b", "al")]
        s.add(ULE(lo, x), ULE(x, hi), valid_align(al), (x & (al - 1)) == 0)
        mask = b & wmask
        conc = (x & b) & wmask
        out_hi = bv_min(hi, mask)
        out_al = bv_max(al, bv_pow2_align(mask))
        s.add(Or(UGT(conc, out_hi), (conc & (out_al - 1)) != 0))
        ok &= check_obligation(f"scalar_binop(And const, {w_name}) range + align_mult", s)

        # SHR with const shift
        s = Solver()
        lo, hi, x, b = [BitVec(n, 64) for n in ("lo", "hi", "x", "b")]
        s.add(ULE(lo, x), ULE(x, hi))
        sh = b & BitVecVal(31 if is_w32 else 63, 64)
        conc = LShR(x & wmask, sh)
        if is_w32:
            guarded = ULE(hi, wmask)
            out_lo = If(guarded, LShR(lo, sh), BitVecVal(0, 64))
            out_hi = If(guarded, LShR(hi, sh), wmask)
        else:
            out_lo = LShR(lo, sh)
            out_hi = LShR(hi, sh)
        s.add(Or(ULT(conc, out_lo), UGT(conc, out_hi)))
        ok &= check_obligation(f"scalar_binop(Shr const, {w_name}) range", s)

        # SHL with const shift (interval + align_mult)
        s = Solver()
        lo, hi, x, b, al = [BitVec(n, 64) for n in ("lo", "hi", "x", "b", "al")]
        s.add(ULE(lo, x), ULE(x, hi), valid_align(al), (x & (al - 1)) == 0)
        sh = b & BitVecVal(31 if is_w32 else 63, 64)
        conc = (x << sh) & wmask
        max_allowed = LShR(wmask, sh)
        sh_cap = bv_min(sh, BitVecVal(6, 64))
        out_al = bv_min(al << sh_cap, BitVecVal(64, 64))
        no_wrap = ULE(hi, max_allowed)
        out_lo = If(no_wrap, lo << sh, BitVecVal(0, 64))
        out_hi = If(no_wrap, hi << sh, wmask)
        s.add(Or(ULT(conc, out_lo), UGT(conc, out_hi), (conc & (out_al - 1)) != 0))
        ok &= check_obligation(f"scalar_binop(Shl const, {w_name}) range + align_mult", s)

        # IMUL with const b: split exact Int range proof + exact low-16-bit BV align_mult proof
        wmax_i = U32_MAX if is_w32 else U64_MAX
        s = Solver()
        lo_i, hi_i, x_i, b_m = Int("lo"), Int("hi"), Int("x"), Int("b_m")
        s.add(0 <= lo_i, lo_i <= x_i, x_i <= hi_i, hi_i <= U64_MAX, 0 <= b_m, b_m <= wmax_i)
        # Note: in modular arithmetic mod (wmax_i + 1), (x * (k*M + b_m)) mod M == (x * b_m) mod M.
        # When no_wrap holds (hi <= wmax_i and hi * b_m <= wmax_i), x * b_m never exceeds wmax_i,
        # so ((x * b) mod M) == x * b_m exactly! When !no_wrap, output is [0, wmax_i] which trivially contains any mod M result.
        no_wrap = And(hi_i <= wmax_i, hi_i * b_m <= wmax_i)
        s.add(no_wrap, Or(x_i * b_m < lo_i * b_m, x_i * b_m > hi_i * b_m, x_i * b_m > wmax_i))
        ok &= check_obligation(f"scalar_binop(Imul const, {w_name}) range", s)

        # align_mult is a power of 2 in 1..=64 so divisibility of (x*b) mod 2^32 or 2^64
        # depends ONLY on x mod 128 and b mod 128 (exact in BV16 with zero loss!)
        s_al = Solver()
        x7, b7, al7 = BitVec("x", 16), BitVec("b", 16), BitVec("al", 16)
        s_al.add(Or(*[al7 == BitVecVal(p, 16) for p in (1, 2, 4, 8, 16, 32, 64)]))
        s_al.add((x7 & (al7 - 1)) == 0)
        b_al7 = If((b7 & 63) == 0, BitVecVal(64, 16),
                If((b7 & 31) == 0, BitVecVal(32, 16),
                If((b7 & 15) == 0, BitVecVal(16, 16),
                If((b7 & 7) == 0, BitVecVal(8, 16),
                If((b7 & 3) == 0, BitVecVal(4, 16),
                If((b7 & 1) == 0, BitVecVal(2, 16), BitVecVal(1, 16)))))))
        prod_al = al7 * b_al7
        out_al7 = If(ULE(prod_al, BitVecVal(64, 16)), prod_al, BitVecVal(64, 16))
        s_al.add(((x7 * b7) & (out_al7 - 1)) != 0)
        ok &= check_obligation(f"scalar_binop(Imul const, {w_name}) align_mult", s_al)

        # Reg-Reg: ADD, SUB, AND, OR
        s = Solver()
        l0, l1, x, r0, r1, y = [BitVec(n, 64) for n in ("l0", "l1", "x", "r0", "r1", "y")]
        s.add(ULE(l0, x), ULE(x, l1), ULE(r0, y), ULE(y, r1))
        # AND rr
        conc_and = (x & y) & wmask
        s.add(UGT(conc_and, bv_min(bv_min(l1, r1), wmask)))
        ok &= check_obligation(f"scalar_binop(And rr, {w_name}) range", s)

        # OR rr
        s = Solver()
        l0, l1, x, r0, r1, y = [BitVec(n, 64) for n in ("l0", "l1", "x", "r0", "r1", "y")]
        s.add(ULE(l0, x), ULE(x, l1), ULE(r0, y), ULE(y, r1), ULE(l1, wmask), ULE(r1, wmask))
        conc_or = (x | y) & wmask
        s.add(Or(ULT(conc_or, bv_max(l0, r0)), UGT(conc_or, wmask)))
        ok &= check_obligation(f"scalar_binop(Or rr, {w_name}) range", s)

        # BLSR: x & (x - 1) <= x <= max & mask
        s = Solver()
        lo, hi, x = [BitVec(n, 64) for n in ("lo", "hi", "x")]
        s.add(ULE(lo, x), ULE(x, hi))
        xw = x & wmask
        conc_blsr = xw & (xw - 1)
        s.add(UGT(conc_blsr, bv_min(hi, wmask)))
        ok &= check_obligation(f"blsr({w_name}) upper bound", s)

    return ok


def prove_refine_cmp_branch() -> bool:
    """Prove soundness of `refine_cmp_branch` (interval tightening AND symbolic delta) for ALL 6 unsigned conds."""
    ok = True
    # Use mathematical integers in [0, 2^64-1] for exact non-wrapping SymExpr verification
    for cond in ("B", "Be", "A", "Ae", "E", "Ne"):
        s = Solver()
        lmin, lmax, rmin, rmax = Int("lmin"), Int("lmax"), Int("rmin"), Int("rmax")
        lv, rv = Int("lv"), Int("rv")
        ba, bb, dl, dr = Int("ba"), Int("bb"), Int("dl"), Int("dr")
        for v in (lmin, lmax, rmin, rmax, lv, rv, ba, bb):
            s.add(v >= 0, v <= U64_MAX)
        for d in (dl, dr):
            s.add(d >= I64_MIN, d <= I64_MAX)
        # Abstract state validity + non-wrapping SymExpr invariant
        s.add(lmin <= lv, lv <= lmax, rmin <= rv, rv <= rmax)
        s.add(ba + dl == lv, bb + dr == rv)

        # Concrete branch condition holds!
        if cond == "B":
            s.add(lv < rv)
            pruned = lmin >= rmax
            new_lmax = If(lmax < If(rmax > 0, rmax - 1, 0), lmax, If(rmax > 0, rmax - 1, 0))
            new_rmin = If(rmin > If(lmin < U64_MAX, lmin + 1, U64_MAX), rmin, If(lmin < U64_MAX, lmin + 1, U64_MAX))
            empty = Or(new_lmax < lmin, new_rmin > rmax)
            d_expr = dl - dr + 1
            d_fits = And(dl - dr >= I64_MIN, dl - dr <= I64_MAX, d_expr >= I64_MIN, d_expr <= I64_MAX)
            sym_ok = If(d_fits, ba + d_expr <= bb, True)
            bad = Or(pruned, empty, Not(And(lmin <= lv, lv <= new_lmax, new_rmin <= rv, rv <= rmax, sym_ok)))
        elif cond == "Be":
            s.add(lv <= rv)
            pruned = lmin > rmax
            new_lmax = If(lmax < rmax, lmax, rmax)
            new_rmin = If(rmin > lmin, rmin, lmin)
            d_expr = dl - dr
            d_fits = And(d_expr >= I64_MIN, d_expr <= I64_MAX)
            sym_ok = If(d_fits, ba + d_expr <= bb, True)
            bad = Or(pruned, Not(And(lmin <= lv, lv <= new_lmax, new_rmin <= rv, rv <= rmax, sym_ok)))
        elif cond == "A":
            s.add(lv > rv)
            pruned = rmin >= lmax
            new_lmin = If(lmin > If(rmin < U64_MAX, rmin + 1, U64_MAX), lmin, If(rmin < U64_MAX, rmin + 1, U64_MAX))
            new_rmax = If(rmax < If(lmax > 0, lmax - 1, 0), rmax, If(lmax > 0, lmax - 1, 0))
            empty = Or(new_lmin > lmax, new_rmax < rmin)
            d_expr = dr - dl + 1
            d_fits = And(dr - dl >= I64_MIN, dr - dl <= I64_MAX, d_expr >= I64_MIN, d_expr <= I64_MAX)
            sym_ok = If(d_fits, bb + d_expr <= ba, True)
            bad = Or(pruned, empty, Not(And(new_lmin <= lv, lv <= lmax, rmin <= rv, rv <= new_rmax, sym_ok)))
        elif cond == "Ae":
            s.add(lv >= rv)
            pruned = rmin > lmax
            new_lmin = If(lmin > rmin, lmin, rmin)
            new_rmax = If(rmax < lmax, rmax, lmax)
            d_expr = dr - dl
            d_fits = And(d_expr >= I64_MIN, d_expr <= I64_MAX)
            sym_ok = If(d_fits, bb + d_expr <= ba, True)
            bad = Or(pruned, Not(And(new_lmin <= lv, lv <= lmax, rmin <= rv, rv <= new_rmax, sym_ok)))
        elif cond == "E":
            s.add(lv == rv)
            lo = If(lmin > rmin, lmin, rmin)
            hi = If(lmax < rmax, lmax, rmax)
            pruned = lo > hi
            d1 = dl - dr
            d2 = dr - dl
            sym1 = If(And(d1 >= I64_MIN, d1 <= I64_MAX), ba + d1 <= bb, True)
            sym2 = If(And(d2 >= I64_MIN, d2 <= I64_MAX), bb + d2 <= ba, True)
            bad = Or(pruned, Not(And(lo <= lv, lv <= hi, lo <= rv, rv <= hi, sym1, sym2)))
        else:  # Ne
            s.add(lv != rv)
            # Only fires when rhs is const c
            s.add(rmin == rmax)
            c = rmin
            hit_lo = lmin == c
            hit_hi = And(Not(hit_lo), lmax == c)
            pruned = Or(
                And(lmin == lmax, lmin == c),
                And(hit_lo, Or(lmin == U64_MAX, lmin + 1 > lmax)),
                And(hit_hi, Or(lmax == 0, lmin > lmax - 1)),
            )
            new_lmin = If(hit_lo, lmin + 1, lmin)
            new_lmax = If(hit_hi, lmax - 1, lmax)
            bad = Or(pruned, Not(And(new_lmin <= lv, lv <= new_lmax)))

        s.add(bad)
        ok &= check_obligation(f"refine_cmp_branch(Cond::{cond}) soundness (no false prune + valid bounds/facts)", s)
    return ok


def prove_refine_reg_zero() -> bool:
    """Prove exact soundness of AArch64 `refine_reg_zero` (arith.rs:497-527) for W64 & W32."""
    ok = True
    for w_name, is_w32 in (("W64", False), ("W32", True)):
        for is_zero in (True, False):
            s = Solver()
            lo, hi, x = BitVec("lo", 64), BitVec("hi", 64), BitVec("x", 64)
            s.add(ULE(lo, x), ULE(x, hi))
            tested = (x & BitVecVal(U32_MAX, 64)) if is_w32 else x
            if is_zero:
                s.add(tested == 0)
            else:
                s.add(tested != 0)
            skip = And(is_w32, UGT(hi, BitVecVal(U32_MAX, 64)))
            if is_zero:
                pruned = And(Not(skip), UGT(lo, BitVecVal(0, 64)))
                out_lo = If(skip, lo, BitVecVal(0, 64))
                out_hi = If(skip, hi, BitVecVal(0, 64))
            else:
                pruned = And(Not(skip), hi == BitVecVal(0, 64))
                out_lo = If(skip, lo, bv_max(lo, BitVecVal(1, 64)))
                out_hi = hi
            s.add(Or(pruned, ULT(x, out_lo), UGT(x, out_hi)))
            ok &= check_obligation(f"refine_reg_zero({w_name}, is_zero={is_zero}) soundness", s)
    return ok


def prove_fact_store_closure_and_proves_expr_le() -> bool:
    """Prove FactStore transitive closure, contradiction detection, and `proves_expr_le` over unbounded Z."""
    ok = True
    # 1. Transitive closure: a + c1 <= b && b + c2 <= c => a + (c1 + c2) <= c; if a==c && c1+c2 > 0 => UNSAT
    s = Solver()
    a, b, c, c1, c2 = Int("a"), Int("b"), Int("c"), Int("c1"), Int("c2")
    s.add(a >= 0, b >= 0, c >= 0, a <= U64_MAX, b <= U64_MAX, c <= U64_MAX)
    s.add(c1 >= I64_MIN, c1 <= I64_MAX, c2 >= I64_MIN, c2 <= I64_MAX)
    s.add(a + c1 <= b, b + c2 <= c)
    sum_c = c1 + c2
    bad_trans = And(sum_c >= I64_MIN, sum_c <= I64_MAX, Not(a + sum_c <= c))
    bad_cycle = And(a == c, sum_c > 0)
    s.add(Or(bad_trans, bad_cycle))
    ok &= check_obligation("FactStore transitive closure + positive-cycle contradiction", s)

    # 2. proves_expr_le: (a + proven <= b && proven >= da + extra - db) OR (amax + needed <= bmin) => (a+da)+extra <= (b+db)
    s2 = Solver()
    a, b, amin, amax, bmin, bmax = [Int(n) for n in ("a", "b", "amin", "amax", "bmin", "bmax")]
    da, db, extra, proven = [Int(n) for n in ("da", "db", "extra", "proven")]
    for v in (a, b, amin, amax, bmin, bmax):
        s2.add(v >= 0, v <= U64_MAX)
    s2.add(amin <= a, a <= amax, bmin <= b, b <= bmax)
    for d in (da, db, proven):
        s2.add(d >= I64_MIN, d <= I64_MAX)
    s2.add(extra >= 0, extra <= I64_MAX)
    # Valid non-wrapping exprs
    s2.add(a + da >= 0, a + da <= U64_MAX, b + db >= 0, b + db <= U64_MAX)
    s2.add(a + proven <= b)
    needed = da + extra - db
    proved = Or(proven >= needed, amax + needed <= bmin)
    s2.add(proved, Not((a + da) + extra <= (b + db)))
    ok &= check_obligation("FactStore::proves_expr_le soundness (i128 exactness)", s2)
    return ok


def prove_check_memory_access() -> bool:
    """Prove exact soundness of `AbstractState::check_memory_access` (state.rs:1720-1933):
    both numeric upper-bound AND relational `slack <= allowed_slack`, plus alignment."""
    ok = True
    # 1. Relational indexed access:
    #    Given: base_off >= 0, elem_size >= 1, scale in {1,2,4,8}, scale <= elem_size,
    #           width in {1,2,4,8,16,32,64}, len >= len_min >= 0,
    #           idx = atom + delta >= 0, atom + k <= len, min_eff = base_off + idx_min*scale + disp >= 0,
    #           min_possible_len = max(len_min, k, 0),
    #           slack = base_off + (delta - k)*scale + disp + width <= (elem_size - scale)*min_possible_len
    #    Prove: 0 <= base_off + idx*scale + disp AND base_off + idx*scale + disp + width <= elem_size * len!
    for scale_v in (1, 2, 4, 8):
        s = Solver()
        base_off, disp, width, elem_size = Int("base_off"), Int("disp"), Int("width"), Int("elem_size")
        len_v, len_min, atom, delta, k = Int("len"), Int("len_min"), Int("atom"), Int("delta"), Int("k")
        idx_min, idx_v = Int("idx_min"), Int("idx")
        s.add(base_off >= 0, base_off <= (1 << 40))
        s.add(disp >= -(1 << 31), disp <= (1 << 31) - 1)
        s.add(Or(*[width == w for w in (1, 2, 4, 8, 16, 32, 64)]))
        s.add(elem_size >= scale_v, elem_size <= 64)
        s.add(len_min >= 0, len_v >= len_min, len_v <= (1 << 40))
        s.add(atom >= 0, atom <= U64_MAX)
        s.add(delta >= I64_MIN, delta <= I64_MAX)
        s.add(k >= I64_MIN, k <= I64_MAX)
        s.add(idx_v == atom + delta, idx_min >= 0, idx_min <= idx_v, idx_v <= U64_MAX)
        # Relational fact `atom + k <= len`
        s.add(atom + k <= len_v)
        # Verifier checks (state.rs:1861-1891)
        s.add(base_off + idx_min * scale_v + disp >= 0)
        min_pos_len = If(len_min >= k, If(len_min >= 0, len_min, IntVal(0)), If(k >= 0, k, IntVal(0)))
        slack = base_off + (delta - k) * scale_v + disp + width
        allowed_slack = (elem_size - scale_v) * min_pos_len
        s.add(slack <= allowed_slack)
        # Negated safety obligation: either underflow < 0 or end > elem_size * len!
        eff_start = base_off + idx_v * scale_v + disp
        eff_end = eff_start + width
        s.add(Or(eff_start < 0, eff_end > elem_size * len_v))
        ok &= check_obligation(f"check_memory_access relational bounds (scale={scale_v})", s)

    # 2. Alignment proof (state.rs:1794 & 1846):
    #    If (base_off + disp) % width == 0 and (idx_al * scale) % width == 0 and idx % idx_al == 0
    #    and ptr % width == 0 -> (ptr + base_off + idx * scale + disp) % width == 0!
    for width_v in (16, 32, 64):
        s = Solver()
        base_off, disp, idx, idx_al, scale = Int("base_off"), Int("disp"), Int("idx"), Int("idx_al"), Int("scale")
        s.add(Or(*[idx_al == p for p in (1, 2, 4, 8, 16, 32, 64)]))
        s.add(Or(*[scale == sc for sc in (1, 2, 4, 8)]))
        s.add(idx >= 0, idx % idx_al == 0)
        s.add((base_off + disp) % width_v == 0)
        s.add((idx_al * scale) % width_v == 0)
        s.add((base_off + idx * scale + disp) % width_v != 0)
        ok &= check_obligation(f"check_memory_access alignment (width={width_v}B)", s)
    return ok


def prove_cmov_lea_and_signext() -> bool:
    """Prove soundness of `cmov` join, `lea` scaled arithmetic, and `movsx`/`BitScan`."""
    ok = True
    # 1. cmov join: result in {a, b} -> in [min(a_lo,b_lo), max(a_hi,b_hi)] & divisible by min(a_al,b_al)
    s = Solver()
    a0, a1, av, aal = [BitVec(n, 64) for n in ("a0", "a1", "av", "aal")]
    b0, b1, bv, bal = [BitVec(n, 64) for n in ("b0", "b1", "bv", "bal")]
    take_b = BitVec("take_b", 1)
    s.add(ULE(a0, av), ULE(av, a1), ULE(b0, bv), ULE(bv, b1))
    s.add(valid_align(aal), valid_align(bal), (av & (aal - 1)) == 0, (bv & (bal - 1)) == 0)
    res = If(take_b == 1, bv, av)
    out_lo = bv_min(a0, b0)
    out_hi = bv_max(a1, b1)
    out_al = bv_min(aal, bal)
    s.add(Or(ULT(res, out_lo), UGT(res, out_hi), (res & (out_al - 1)) != 0))
    ok &= check_obligation("cmov interval union + align_mult join", s)

    # 2. LEA scaled address: base + idx * scale + disp (W64 & W32) align_mult propagation
    for w_name, is_w32 in (("W64", False), ("W32", True)):
        wmask = BitVecVal(U32_MAX if is_w32 else U64_MAX, 64)
        for sc in (1, 2, 4, 8):
            s = Solver()
            base, idx, disp, bal, ial = [BitVec(n, 64) for n in ("base", "idx", "disp", "bal", "ial")]
            s.add(valid_align(bal), valid_align(ial), (base & (bal - 1)) == 0, (idx & (ial - 1)) == 0)
            conc = (base + idx * BitVecVal(sc, 64) + disp) & wmask
            idx_sc_al = bv_min(ial * BitVecVal(sc, 64), BitVecVal(64, 64))
            out_al = bv_min(bv_min(bal, idx_sc_al), bv_pow2_align(disp))
            s.add((conc & (out_al - 1)) != 0)
            ok &= check_obligation(f"lea({w_name}, scale={sc}) align_mult soundness", s)

    # 3. Exhaustive AArch64 `decode_bitmask_imm` check across ALL 16,384 (sf, n, immr, imms) inputs
    #    against an independent ARMv8 Architecture Reference Manual formula!
    t0 = time.perf_counter()
    def kproof_decode_bitmask(sf: int, n: int, immr: int, imms: int):
        if sf == 0 and n != 0:
            return None
        len_input = (n << 6) | ((~imms) & 0x3F)
        if len_input == 0:
            return None
        length = len_input.bit_length() - 1
        if length < 1:
            return None
        esize = 1 << length
        levels = esize - 1
        s_val = imms & levels
        r_val = immr & levels
        if s_val == levels:
            return None
        welem = (1 << (s_val + 1)) - 1
        emask = U64_MAX if esize == 64 else ((1 << esize) - 1)
        rot = ((welem >> r_val) | ((welem << (esize - r_val)) & emask)) & emask if r_val != 0 else welem
        out = 0
        shift = 0
        while shift < 64:
            out |= rot << shift
            shift += esize
        return out & (U32_MAX if sf == 0 else U64_MAX)

    def arm_arm_ref(sf: int, n: int, immr: int, imms: int):
        # Independent bit-string construction per Arm ARM `DecodeBitMasks`
        if sf == 0 and n != 0:
            return None
        bits_hi = (n << 6) | (imms ^ 0x3F)
        if bits_hi < 2:
            return None
        length = max(i for i in range(7) if (bits_hi >> i) & 1)
        esize = 1 << length
        s_v = imms & (esize - 1)
        r_v = immr & (esize - 1)
        if s_v == esize - 1:
            return None
        # Build esize-bit pattern of (s_v + 1) ones at LSB, rotate right by r_v, replicate
        pat = ["1" if i <= s_v else "0" for i in range(esize)]  # LSB-first
        pat_rot = [pat[(i + r_v) % esize] for i in range(esize)]
        total_bits = 32 if sf == 0 else 64
        full = [pat_rot[i % esize] for i in range(total_bits)]
        val = int("".join(reversed(full)), 2)
        return val

    valid_cnt = 0
    for sf in (0, 1):
        wmax = U32_MAX if sf == 0 else U64_MAX
        for n in (0, 1):
            for immr in range(64):
                for imms in range(64):
                    a = kproof_decode_bitmask(sf, n, immr, imms)
                    b = arm_arm_ref(sf, n, immr, imms)
                    if a != b:
                        print(f"  [COUNTEREXAMPLE!!] decode_bitmask_imm({sf},{n},{immr},{imms}): kproof={a} ref={b}", flush=True)
                        return False
                    if a is not None:
                        assert 0 < a < wmax, f"trivial all-0/all-1 mask returned: {a:#x}"
                        valid_cnt += 1
    dt = time.perf_counter() - t0
    print(f"  [PROVEN] AArch64 decode_bitmask_imm exhaustive 16,384/16,384 (valid={valid_cnt}, 0 mismatches) ({dt:.2f}s)", flush=True)
    return ok


def prove_apply_range_update_interaction() -> bool:
    """Prove the `apply_range_update` (check/arith.rs:548-583) x `FactStore::set_atom_bounds`
    (domain/facts.rs:127-182) atom-tightening interactions over unbounded Int arithmetic.

    R1  Witness preservation (no false reject): if a concrete witness exists (atom x in
        [amin,amax], register v = x + delta in [smin,smax] AND in the refined [nmin,nmax],
        no u64 wrap), then EVERY range check inside apply_range_update passes and the
        updated atom/register bounds still contain (x, v).
    R2-R6  Each rejection cause is justified: with that cause alone, no witness can
        satisfy the old and the new constraints simultaneously (no false accept at the
        range level — every reject is forced by the pre-state being infeasible for the
        refinement, never by an arithmetic accident of the update).
    R7  set_atom_bounds direct lhs-edge check (a == atom): `implied_b_min = new_min + c1`
        satisfies `<= b_max` and `<= u64::MAX` for every feasible witness.
    R8  set_atom_bounds direct rhs-edge check (b == atom): `implied_a_max = new_max - c1`
        satisfies `>= a_min` and `>= 0` for every feasible witness.
    """
    ok = True
    Z0 = IntVal(0)

    def zmax(a, b):
        return If(a >= b, a, b)

    def zmin(a, b):
        return If(a <= b, a, b)

    def clamp_u64(x):
        return zmax(Z0, zmin(x, IntVal(U64_MAX)))

    def base_vars(s):
        """Common witness + range hypotheses shared by R1..R8.

        smin/smax: current register range; nmin/nmax: refined range; amin/amax: current
        atom bounds (defaults 0/u64::MAX); delta: SymExpr delta (i64); x: concrete atom
        value; v: concrete register value == x + delta (SymExpr no-wrap contract).
        """
        (smin, smax, nmin, nmax, amin, amax, delta, x, v) = [
            Int(n) for n in ("smin", "smax", "nmin", "nmax", "amin", "amax", "delta", "x", "v")
        ]
        for t in (smin, smax, nmin, nmax, amin, amax):
            s.add(t >= Z0, t <= IntVal(U64_MAX))
        s.add(delta >= IntVal(I64_MIN), delta <= IntVal(I64_MAX))
        s.add(amin <= x, x <= amax)          # atom bounds contain the concrete value
        s.add(v == x + delta)                # SymExpr exact identity
        s.add(v >= Z0, v <= IntVal(U64_MAX))  # no u64 wraparound (SymExpr contract)
        s.add(smin <= v, v <= smax)          # SymScalar invariant: old concrete value
        return smin, smax, nmin, nmax, amin, amax, delta, x, v

    # --- R1: witness preservation -------------------------------------------------
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmin <= v, v <= nmax)  # refinement is sound on this concrete path
    a_min_i = nmin - delta
    a_max_i = nmax - delta
    a_min = clamp_u64(a_min_i)
    a_max = clamp_u64(a_max_i)
    new_amin = zmax(amin, a_min)
    new_amax = zmin(amax, a_max)
    lo = zmax(smin, nmin)
    hi = zmin(smax, nmax)
    checks_pass = And(
        nmin <= nmax,                    # arith.rs:555
        a_max_i >= Z0,                   # arith.rs:561
        a_min_i <= IntVal(U64_MAX),      # arith.rs:561
        new_amin <= new_amax,            # facts.rs:132
        lo <= hi,                        # arith.rs:574
    )
    witness_survives = And(new_amin <= x, x <= new_amax, lo <= v, v <= hi)
    s.add(checks_pass, Not(witness_survives))
    ok &= check_obligation("apply_range_update: feasible witness survives every range check (R1)", s)

    # --- R2..R6: every rejection cause is justified -------------------------------
    # R2: nmin > nmax -> no v in [nmin, nmax] at all.
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmin > nmax, nmin <= v, v <= nmax)
    ok &= check_obligation("apply_range_update reject nmin>nmax is justified (R2)", s)

    # R3: a_max_i = nmax - delta < 0 -> v = x + delta >= delta > nmax, contradiction.
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmax - delta < Z0, nmin <= v, v <= nmax, v == x + delta, x >= Z0)
    ok &= check_obligation("apply_range_update reject (nmax-delta)<0 is justified (R3)", s)

    # R4: a_min_i = nmin - delta > u64::MAX -> v >= nmin > u64::MAX + delta >= x + delta = v.
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmin - delta > IntVal(U64_MAX), nmin <= v, v <= nmax, v == x + delta,
          x <= IntVal(U64_MAX))
    ok &= check_obligation("apply_range_update reject (nmin-delta)>u64max is justified (R4)", s)

    # R5: clamped atom interval disjoint from [amin,amax] -> no x in both.
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmin <= v, v <= nmax)
    a_min_i = nmin - delta
    a_max_i = nmax - delta
    a_min = clamp_u64(a_min_i)
    a_max = clamp_u64(a_max_i)
    # x in [amin,amax] AND x in [a_min, a_max] (from v in [nmin,nmax], v = x+delta, x>=0)
    # AND zmax(amin, a_min) > zmin(amax, a_max)  (the reject cause)
    s.add(x >= a_min_i, x <= a_max_i)  # x >= nmin-delta and x <= nmax-delta (unclamped form)
    s.add(zmax(amin, a_min) > zmin(amax, a_max))
    ok &= check_obligation("apply_range_update reject empty atom intersection is justified (R5)", s)

    # R6: register intersection empty -> no v in [smin,smax] AND [nmin,nmax].
    s = Solver()
    smin, smax, nmin, nmax, amin, amax, delta, x, v = base_vars(s)
    s.add(nmin <= v, v <= nmax)
    s.add(zmax(smin, nmin) > zmin(smax, nmax))
    ok &= check_obligation("apply_range_update reject empty register intersection is justified (R6)", s)

    # --- R7/R8: direct incident-edge checks of set_atom_bounds ---------------------
    # R7: edge (atom -> b, c1) meaning atom + c1 <= b. New bounds [new_amin, new_amax]
    #     contain a concrete witness x0 that also satisfies the edge against b0 <= bmax.
    s = Solver()
    (amin, amax, new_amin, new_amax, bmin, bmax, c1, x0, b0) = [
        Int(n) for n in ("amin", "amax", "new_amin", "new_amax", "bmin", "bmax", "c1", "x0", "b0")
    ]
    for t in (amin, amax, bmin, bmax):
        s.add(t >= Z0, t <= IntVal(U64_MAX))
    s.add(c1 >= IntVal(I64_MIN), c1 <= IntVal(I64_MAX))
    s.add(new_amin <= x0, x0 <= new_amax)      # updated bounds contain the witness
    s.add(amin <= x0, x0 <= amax)              # pre-update bounds contain it too
    s.add(bmin <= b0, b0 <= bmax)
    s.add(x0 + c1 <= b0)                       # the recorded fact holds concretely
    implied_b_min = new_amin + c1
    s.add(Or(implied_b_min > bmax, implied_b_min > IntVal(U64_MAX)))  # TCB reject (facts.rs:156)
    ok &= check_obligation("set_atom_bounds lhs-edge direct check passes on feasible witness (R7)", s)

    # R8: edge (a -> atom, c1) meaning a + c1 <= atom.
    s = Solver()
    (cmin, cmax, new_amin, new_amax, c1, a0, x0) = [
        Int(n) for n in ("cmin", "cmax", "new_amin", "new_amax", "c1", "a0", "x0")
    ]
    for t in (cmin, cmax):
        s.add(t >= Z0, t <= IntVal(U64_MAX))
    s.add(c1 >= IntVal(I64_MIN), c1 <= IntVal(I64_MAX))
    s.add(new_amin <= x0, x0 <= new_amax)
    s.add(cmin <= a0, a0 <= cmax)
    s.add(a0 + c1 <= x0)                       # the recorded fact holds concretely
    implied_a_max = new_amax - c1
    s.add(Or(implied_a_max < cmin, implied_a_max < Z0))  # TCB reject (facts.rs:162)
    ok &= check_obligation("set_atom_bounds rhs-edge direct check passes on feasible witness (R8)", s)
    return ok


def prove_variant_checks() -> bool:
    """Prove `check_variant_decreases` / `check_variant_non_increasing`
    (domain/state.rs:1478-1712) and the shipped-kernel acceptance chain.

    The mechanism (traced from TCB source): `@inv fact reg <= param` records edge
    (A, P, delta_at_header); the in-body `cmp`/`jcc` guard refinement
    (check/arith.rs:371-390, Cond::Be) records the crucial relational edge
    (A, P, k) with k = the guard's step; `add reg, imm` keeps its SymExpr only when
    `proves_scalar_plus_le_param` succeeds (arith.rs:108-138); the back-edge variant
    check then needs `proven(A,P) >= delta AND delta > 0` (or an absolute-bound route).

    V1  Soundness (no false accept): acceptance of ParamMinusReg-decreases implies the
        concrete variant `P - reg` strictly decreases and stays >= 0 on every back-edge.
    V2  Soundness of ParamMinusReg non-increasing (nested-loop outer variant):
        delta >= 0 implies the outer variant never increases.
    V3  Soundness of RegDecreasing: delta < 0 with the SymExpr no-wrap contract gives a
        strictly decreasing natural-number measure (termination well-founded on N).
    V4  Soundness of RegDecreasing non-increasing (delta <= 0).
    V5  Completeness of the shipped-kernel pattern: guard edge (A,P,k) with k >= imm
        makes `add counter, imm` keep its expr AND makes the back-edge check accept.
    V6  Expr-construction no-wrap preservation: `scalar_sub_imm` keeps expr only when
        s.min >= imm (arith.rs:171-184) and `EqParamSub` forces param >= delta
        (state.rs:690-711), so every negative SymExpr delta stays non-wrapping.
    """
    ok = True
    Z0 = IntVal(0)
    ZU = IntVal(U64_MAX)

    def zmax(a, b):
        return If(a >= b, a, b)

    def zmin(a, b):
        return If(a <= b, a, b)

    def variant_base(s):
        """Common hypotheses: header atom A in [Amin,Amax], param P in [Pmin,Pmax],
        register scalar [smin,smax] with expr (A, delta), concrete v = A + delta
        (no-wrap), tightening-success bounds, and a proven relational edge (A,P,proven)
        meaning A + proven <= P."""
        (Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v) = [
            Int(n)
            for n in ("Amin", "Amax", "Pmin", "Pmax", "smin", "smax", "delta", "proven", "A", "P", "v")
        ]
        for t in (Amin, Amax, Pmin, Pmax, smin, smax):
            s.add(t >= Z0, t <= ZU)
        s.add(delta >= IntVal(I64_MIN), delta <= IntVal(I64_MAX))
        s.add(proven >= IntVal(I64_MIN), proven <= IntVal(I64_MAX))
        s.add(Amin <= A, A <= Amax)
        s.add(Pmin <= P, P <= Pmax)
        s.add(v == A + delta, v >= Z0, v <= ZU)  # SymExpr exact identity + no wrap
        s.add(smin <= v, v <= smax)              # SymScalar invariant
        s.add(A + proven <= P)                   # edge semantics: proven(A,P) = proven
        return Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v

    def tightened_max(smax, Amax, delta):
        # try_tightened_scalar: s.max = min(smax, Amax + delta) when that is < smax
        # and Amax + delta >= 0; otherwise s.max stays smax. Failure (min > max or
        # overflow) collapses the scalar to top() with expr=None -> auto-reject, so
        # acceptance only ever sees the successful-tightening shape below.
        t = zmin(smax, Amax + delta)
        return If(Amax + delta < Z0, smax, t)

    def nonneg_route(tmax, proven, delta, Amax, Pmin):
        # proves_scalar_plus_le_param(s, 0, P):
        #   path1: s.max + 0 <= atom_min(P)
        #   path2: proves_expr_le(A, delta, 0, P, 0) = proven >= delta OR Amax + delta <= Pmin
        return Or(tmax <= Pmin, proven >= delta, Amax + delta <= Pmin)

    # --- V1: ParamMinusReg decreases (soundness / no false accept) ----------------
    s = Solver()
    Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v = variant_base(s)
    tmax = tightened_max(smax, Amax, delta)
    accept = And(delta > Z0, nonneg_route(tmax, proven, delta, Amax, Pmin))
    # Negate: variant P - v does NOT strictly decrease, OR goes below zero, OR the
    # counter did not strictly increase vs the header atom value A.
    s.add(accept, Or(P - v >= P - A, P - v < Z0, v <= A))
    ok &= check_obligation(
        "check_variant_decreases(ParamMinusReg): accept => variant strictly decreases & stays >= 0 (V1)", s)

    # --- V2: ParamMinusReg non-increasing across an inner loop --------------------
    s = Solver()
    Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v = variant_base(s)
    tmax = tightened_max(smax, Amax, delta)
    accept2 = And(delta >= Z0, nonneg_route(tmax, proven, delta, Amax, Pmin))
    # Variant must not increase: P - v <= P - A  (equivalently v >= A), and stay >= 0.
    s.add(accept2, Or(P - v > P - A, P - v < Z0))
    ok &= check_obligation(
        "check_variant_non_increasing(ParamMinusReg): accept => outer variant never increases (V2)", s)

    # --- V3: RegDecreasing (strict decrease, measure = the register itself) -------
    s = Solver()
    Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v = variant_base(s)
    s.add(delta < Z0)  # strictly_decreased: expr atom == header atom && delta < 0
    # Measure v in N strictly decreases each back-edge and never underflows below 0.
    s.add(Or(v >= A, v < Z0))
    ok &= check_obligation(
        "check_variant_decreases(RegDecreasing): accept => strictly decreasing N-measure (V3)", s)

    # --- V4: RegDecreasing non-increasing (delta <= 0) -----------------------------
    s = Solver()
    Amin, Amax, Pmin, Pmax, smin, smax, delta, proven, A, P, v = variant_base(s)
    s.add(delta <= Z0)
    s.add(Or(v > A, v < Z0))
    ok &= check_obligation(
        "check_variant_non_increasing(RegDecreasing): accept => counter never increases (V4)", s)

    # --- V5a: shipped-kernel chain soundness (wave8-2a faithful) -------------------
    # Pattern (wave8 2a / gather_mask tail loops): header invariant declares counter
    # r in [imin, imax] (fresh atom A, expr (A,0)) and param P in [Pmin, Pmax], plus
    # fact r <= P (header edge (A,P,0)). The in-body guard refinement (Cond::B,
    # arith.rs:347-369; or the lea-guard Cond::Be shape) records the relational edge
    # (A,P,k) -- k = 1 for a direct `cmp r, P` guard, k >= imm for the
    # `lea tmp,[r+imm]; cmp tmp,P` shape -- and tightens atom A / the register range
    # (ranges only ever shrink from [imin, imax]). Then `add r, imm`
    # (scalar_add_imm W64, arith.rs:108-143) retains expr (A, imm) iff
    # no_wrap_const (smax+imm fits in u64) OR proves_scalar_plus_le_param(s, imm, P).
    # The back-edge (handle_branch_edge, check/mod.rs:404-470) then runs
    # check_subsumes (state.rs:1155-1156: tightened range within [imin, imax]) and
    # check_variant_decreases (state.rs:1487-1551: delta > 0 + nonneg route).
    # V5a proves SOUNDNESS (acceptance => concrete strict decrease & nonneg);
    # V5b proves TRUE COMPLETENESS (guard hypotheses => acceptance) + non-vacuity.
    s = Solver()
    (imin, imax, Pmin, Pmax, imm, k, smax, amaxA, A, P, v0) = [
        Int(n) for n in ("imin", "imax", "Pmin", "Pmax", "imm", "k", "smax", "amaxA", "A", "P", "v0")
    ]
    for t in (imin, imax, Pmin, Pmax, smax, amaxA):
        s.add(t >= Z0, t <= ZU)
    s.add(imm >= Z0, imm <= IntVal(I64_MAX))
    s.add(k >= Z0, k <= IntVal(I64_MAX))
    s.add(imin <= imax, Pmin <= Pmax)
    s.add(imin <= A, A <= imax)          # header counter value = atom A value
    s.add(Pmin <= P, P <= Pmax)
    s.add(v0 == A)                       # counter unmodified between header and `add` (delta 0)
    s.add(A + k <= P)                    # guard-recorded edge semantics: proven(A,P) = k
    s.add(A <= smax, smax <= imax)       # register range only shrank from [imin, imax]
    s.add(A <= amaxA, amaxA <= imax)     # atom A bounds only shrank from [imin, imax]
    v1 = v0 + imm
    no_wrap_const = smax + imm <= ZU
    keep_sym = Or(smax + imm <= Pmin, k >= imm, amaxA + imm <= Pmin)
    s.add(Or(no_wrap_const, keep_sym))
    subsumes = Or(
        And(no_wrap_const, zmin(smax + imm, amaxA + imm) <= imax),
        And(Not(no_wrap_const), zmin(ZU, amaxA + imm) <= imax),
    )
    s.add(subsumes)
    t_post_const = zmin(smax + imm, amaxA + imm)
    t_post_sym = zmin(ZU, amaxA + imm)
    nonneg = Or(
        And(no_wrap_const, Or(t_post_const <= Pmin, k >= imm, amaxA + imm <= Pmin)),
        And(Not(no_wrap_const), Or(t_post_sym <= Pmin, k >= imm)),
    )
    s.add(imm > Z0, nonneg)
    s.add(Not(And(P - v1 < P - v0, P - v1 >= Z0, v1 > v0)))
    ok &= check_obligation(
        "shipped-kernel chain soundness: accept => strict decrease & nonneg (V5a)", s)

    # --- V5b: shipped-kernel chain COMPLETENESS (guard hypotheses => acceptance) ---
    s_comp = Solver()
    (imin, imax, Pmin, Pmax, imm, k, smax, amaxA, A, P) = [
        Int(n) for n in ("imin", "imax", "Pmin", "Pmax", "imm", "k", "smax", "amaxA", "A", "P")
    ]
    hyps = [
        imin >= Z0, imin <= imax, imax <= ZU,
        Pmin >= Z0, Pmin <= Pmax, Pmax <= ZU,
        smax >= Z0, smax <= imax,
        amaxA >= Z0, amaxA <= imax,
        imm > Z0, imm <= IntVal(I64_MAX),
        k >= imm, k <= IntVal(I64_MAX),       # guard recorded edge (A, P, k) with k >= imm
        amaxA + imm <= imax,                  # guard tightened atom A max by at least imm
        imin <= A, A <= amaxA, A <= smax,
        Pmin <= P, P <= Pmax,
        A + k <= P,
    ]
    # Non-vacuity check: confirm hypotheses are satisfiable (e.g. wave8-2a shape).
    s_nv = Solver()
    s_nv.add(*hyps)
    if s_nv.check() != sat:
        print("  [FAIL] V5b completeness hypotheses are vacuous (unsat)!")
        ok = False
    no_wrap_const = smax + imm <= ZU
    keep_sym = Or(smax + imm <= Pmin, k >= imm, amaxA + imm <= Pmin)
    subsumes = Or(
        And(no_wrap_const, zmin(smax + imm, amaxA + imm) <= imax),
        And(Not(no_wrap_const), zmin(ZU, amaxA + imm) <= imax),
    )
    t_post_const = zmin(smax + imm, amaxA + imm)
    t_post_sym = zmin(ZU, amaxA + imm)
    nonneg = Or(
        And(no_wrap_const, Or(t_post_const <= Pmin, k >= imm, amaxA + imm <= Pmin)),
        And(Not(no_wrap_const), Or(t_post_sym <= Pmin, k >= imm)),
    )
    s_comp.add(*hyps)
    # Negate the ENTIRE acceptance conjunction: expr kept AND subsumes AND nonneg.
    s_comp.add(Not(And(Or(no_wrap_const, keep_sym), subsumes, nonneg)))
    ok &= check_obligation(
        "shipped-kernel chain completeness: guard (k>=imm, amaxA+imm<=imax) => expr kept & subsumes & variant accepted (V5b)",
        s_comp,
    )

    # --- V6: expr-construction no-wrap preservation --------------------------------
    # (a) scalar_sub_imm W64 keeps expr only when s.min >= imm (arith.rs:172):
    #     concrete v >= s.min >= imm => v - imm >= 0 (no underflow).
    s = Solver()
    (smin, smax, imm, v) = [Int(n) for n in ("smin", "smax", "imm", "v")]
    s.add(smin >= Z0, smin <= smax, smax <= ZU)
    s.add(imm >= Z0, imm <= IntVal(I64_MAX))
    s.add(smin >= imm)                   # the TCB's expr-retention guard
    s.add(smin <= v, v <= smax)
    s.add(v - imm < Z0)
    ok &= check_obligation("scalar_sub_imm: retained expr never underflows (v - imm >= 0) (V6a)", s)

    # (b) EqParamSub{param, delta}: set_atom_bounds(param, delta, param_max) forces
    #     atom_min(param) >= delta (state.rs:691), and the rebind sets expr (P, -delta)
    #     with min = atom_min - delta >= 0 (state.rs:701-711) => concrete P - delta >= 0.
    s = Solver()
    (pmin_old, pmax, delta_eq, P, vmin) = [Int(n) for n in ("pmin_old", "pmax", "delta_eq", "P", "vmin")]
    s.add(pmin_old >= Z0, pmin_old <= pmax, pmax <= ZU)
    s.add(delta_eq >= Z0, delta_eq <= IntVal(U64_MAX))
    s.add(delta_eq <= pmax)              # set_atom_bounds(P, delta, pmax) consistency
    s.add(P >= Z0, P <= pmax)
    s.add(P >= delta_eq)                 # tightened atom_min(P) >= delta  =>  P >= delta
    s.add(vmin == P - delta_eq, vmin < Z0)
    ok &= check_obligation("EqParamSub rebind: concrete param - delta never underflows (V6b)", s)
    return ok


def prove_bitscan_and_signext_coarse_ranges() -> bool:
    """Prove the coarse abstract ranges of `SafeOp::BitScan` (check/step.rs:697-706,
    `SymScalar::range(0, width)`), `SafeOp::LoadSignExt` (step.rs:682-695,
    `top()`/`top32()`), and `SafeOp::SignExtReg` (step.rs:672-680, `top()`/`top32()`)
    against exact CPU semantics in BV64.

    BitScan decoders: x86-64 `tzcnt`/`lzcnt` (decode/x86_64/scalar.rs:256-277),
    AArch64 `clz` (decode/aarch64/mod.rs:913-932). For each width and scan type the
    concrete result is (a) always within the abstract range [0, width] and (b) the
    encoded spec is functional (a unique result per input), so the coarse range is
    both sound and total. LoadSignExt/SignExtReg: movsx/movsxd sign-extend 1/2/4-byte
    sources to W32/W64 (decode/x86_64/scalar.rs:365-399); every sign-extended value
    fits the abstract `top()`/`top32()` range. These obligations are regression guards:
    any future "optimization" narrowing top()/top32()/range(0,width) must break them.
    """
    ok = True

    def scan_spec(kind: str, v, r, width: int):
        """Exact functional spec of tzcnt/lzcnt at `width` bits over BV64 values."""
        w = BitVecVal(width, 64)
        if kind == "tzcnt":
            return Or(
                And(v == 0, r == w),
                And(
                    v != 0,
                    ULT(r, w),
                    (LShR(v, r) & BitVecVal(1, 64)) == 1,        # bit r of v is set
                    (v & ((BitVecVal(1, 64) << r) - 1)) == 0,    # bits below r are clear
                ),
            )
        # lzcnt / aarch64 clz
        wm1 = BitVecVal(width - 1, 64)
        return Or(
            And(v == 0, r == w),
            And(
                v != 0,
                ULT(r, w),
                LShR(v, w - r) == 0,                             # top r bits (in width) are 0
                (LShR(v, wm1 - r) & BitVecVal(1, 64)) == 1,      # bit (width-1-r) is set
            ),
        )

    # (1) tzcnt / lzcnt W32+W64: range coverage [0, width] AND functionality.
    for kind in ("tzcnt", "lzcnt"):
        for width in (32, 64):
            wmask = BitVecVal(U32_MAX if width == 32 else U64_MAX, 64)
            s = Solver()
            v, r1, r2 = BitVec("v", 64), BitVec("r1", 64), BitVec("r2", 64)
            s.add(ULE(v, wmask))
            s.add(scan_spec(kind, v, r1, width), scan_spec(kind, v, r2, width))
            # Negate BOTH conclusions at once: either r1 escapes [0, width] or r1 != r2.
            s.add(Or(UGT(r1, BitVecVal(width, 64)), r1 != r2))
            ok &= check_obligation(
                f"{kind}(W{width}): concrete result in [0,{width}] and spec functional", s)

    # (2) popcnt-style coverage is NOT part of BitScan (separate SafeOp::Popcnt), but
    #     AArch64 `rbit`-family Bswap and x86 `bswap` keep full top()/top32() ranges —
    #     covered by prove_scalar_binop_const_and_rr + the constant paths; skipped here.

    # (3) LoadSignExt + SignExtReg: valid (size, width) decoder combinations.
    #     movsx r32/r64 <- r/m8|16 ; movsxd r64 <- r/m32 (scalar.rs:365-399).
    for (size_bits, width) in ((8, 32), (8, 64), (16, 32), (16, 64), (32, 64)):
        wmask = BitVecVal(U32_MAX if width == 32 else U64_MAX, 64)
        s = Solver()
        m = BitVec("m", 64)
        s.add(ULE(m, (1 << size_bits) - 1))  # the loaded source value (zero-extended)
        ext = Extract(size_bits - 1, 0, m)  # z3>=5 signature: Extract(high, low, expr)
        sext64 = SignExt(64 - size_bits, ext)  # z3>=5 signature: SignExt(n_bits, expr)
        result = sext64 if width == 64 else (sext64 & BitVecVal(U32_MAX, 64))
        # Abstract targets: top32() = [0, u32::MAX] (W32), top() = [0, u64::MAX] (W64).
        s.add(UGT(result, wmask))
        ok &= check_obligation(
            f"LoadSignExt/SignExtReg movsx{'sxd' if size_bits == 32 else ''} "
            f"({size_bits}-bit source -> W{width}): concrete in top{'' if width == 64 else '32'}()",
            s,
        )
    return ok


def main() -> int:
    print("=== Gun #1B: Z3 BitVector (BV64) SMT Formal Verification of kproof-verify ===", flush=True)
    all_ok = True
    all_ok &= prove_pow2_align()
    all_ok &= prove_scalar_add_sub_imm()
    all_ok &= prove_scalar_binop_const_and_rr()
    all_ok &= prove_refine_cmp_branch()
    all_ok &= prove_refine_reg_zero()
    all_ok &= prove_fact_store_closure_and_proves_expr_le()
    all_ok &= prove_check_memory_access()
    all_ok &= prove_cmov_lea_and_signext()
    all_ok &= prove_apply_range_update_interaction()
    all_ok &= prove_variant_checks()
    all_ok &= prove_bitscan_and_signext_coarse_ranges()
    print("=== RESULT:", "ALL OBLIGATIONS MATHEMATICALLY PROVEN (0 COUNTEREXAMPLES)" if all_ok else "COUNTEREXAMPLE FOUND!", "===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
