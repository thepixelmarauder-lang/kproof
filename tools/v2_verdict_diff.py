#!/usr/bin/env python3
"""Follow-up #5 (V2-FOLLOWUP-QUEUE.md) — Rust-vs-Z3 verdict-level differential.

Compares the REAL unstubbed `kproof-verify` `FactStore` verdicts (dumped by
`crates/kproof-verify/examples/v2_verdict_diff.rs`) against an exact Z3 Int
semantic model of difference constraints + atom bounds:

  * per-op consistency differential: every `set_atom_bounds` / `add_le` /
    `add_le_strict` verdict vs incremental `sat`/`unsat` of the constraint
    conjunction. This subsumes the queue's monotonicity requirement: "adding a
    consistent fact must never flip ACCEPT -> REJECT" is exactly
    `rust_true => z3_sat` at every step.
  * transactional replay: failed ops must leave the store unmodified (the Rust
    driver re-checks each failed op against a fresh prefix replay;
    `replay_mismatches` must be 0).
  * final atom-bound soundness: `rust_atom_min <= z3_min` and
    `rust_atom_max >= z3_max` for every atom (over-approximation = sound);
    loose-but-sound gaps counted.
  * edge soundness: every Rust `proven_offset` edge `(a, c <= b)` must be
    implied by the Z3 model (`sat(a + c > b)` must be unsat). Gap analysis
    (tighter Z3-implied offsets Rust missed) on a 1-in-`GAP_EVERY` subset.
  * variant tail (class A): `proves_scalar_plus_le_param` and
    `check_variant_decreases` verdicts vs Z3 implications. Direction rule:
    `rust_accept => z3_implied` is strict; the reverse is counted as
    imprecision (fail-closed).
  * concrete soundness subset: Z3 models of consistent final states must
    satisfy every Rust atom bound and every Rust edge.
  * PRNG mirror: the instance generator is re-run here and cross-checked
    against the dump (guards against Rust/Python stream drift).

Classification:
  UNDER  (rust true,  z3 unsat)   -> soundness mismatch (bug candidate)
  OVER   (rust false, z3 sat)     -> fail-closed over-rejection (imprecision)
  UNSOUND-BOUNDS / UNSOUND-EDGE / UNSOUND-CONCRETE / PSPLP-UNSOUND /
  CVD-UNSOUND                     -> bug class
Exit rule: 0 iff UNDER_A == 0, no UNSOUND-*, no PSPLP/CVD unsound, PRNG mirror
exact. Class-B UNDER cases are the documented i64-overflow derivation-skip
class; every one must carry the marker |delta| >= 2**50 among its final edges
(class A caps deltas at 2**20, so the marker is class-B-specific).

Usage:
  # 1) produce the Rust dump (workspace root, both platforms):
  cargo run --release -p kproof-verify --example v2_verdict_diff -- \
      --instances 10000 --seed 20261211 --class both --out v2_verdict_diff.jsonl
  # 2) compare (Windows: py -3, WSL2: .venv/bin/python):
  py -3 -u tools/v2_verdict_diff.py [--jsonl PATH] [--gap-every 4]

Exit code: 0 on PASS, 1 on any bug-class mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

import z3

U64_MAX = (1 << 64) - 1
K = 6

POOL = [
    0,
    1,
    2,
    3,
    (1 << 31) - 1,
    1 << 31,
    (1 << 32) - 1,
    1 << 32,
    (1 << 63) - 1,
    1 << 63,
    U64_MAX - 1,
    U64_MAX,
]
DELTA_A = [0, 1, -1, 2, -2, 65536, -65536, 1 << 20, -(1 << 20)]
DELTA_B = [
    -(1 << 63),
    -(1 << 63) + 1,
    -(1 << 62),
    1 << 62,
    (1 << 63) - 1,
    (1 << 63) - 2,
    1,
    -1,
    0,
]


class Rng:
    """xorshift64 — mirrored bit-for-bit with the Rust driver."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int):
        self.x = seed | 1

    def next(self) -> int:
        x = self.x
        x ^= (x << 13) & self.MASK
        x &= self.MASK
        x ^= x >> 7
        x ^= (x << 17) & self.MASK
        x &= self.MASK
        self.x = x
        return x

    def below(self, n: int) -> int:
        return self.next() % n


def pick_u64(rng: Rng) -> int:
    if rng.below(4) == 0:
        return rng.next()
    return POOL[rng.below(len(POOL))]


def pick_delta(rng: Rng, class_b: bool) -> int:
    if class_b:
        return DELTA_B[rng.below(len(DELTA_B))]
    if rng.below(2) == 0:
        return DELTA_A[rng.below(len(DELTA_A))]
    return (rng.next() % (1 << 21)) - (1 << 20)


def generate_ops(rng: Rng, class_b: bool):
    num_ops = 4 + rng.below(5)
    ops = []
    for _ in range(num_ops):
        kind = rng.below(3)
        p = rng.below(K)
        if kind == 0:
            lo = pick_u64(rng)
            hi = pick_u64(rng)
            ops.append((0, p, lo, hi))
        else:
            q = rng.below(K)
            c = pick_delta(rng, class_b)
            ops.append((kind, p, q, c))
    return ops


def consume_tail_rng(rng: Rng):
    """Mirror the Rust driver's tail RNG consumption (class A only)."""
    kk = rng.below(K)
    d = pick_delta(rng, False)
    m1 = pick_u64(rng)
    m2 = pick_u64(rng)
    return kk, d, m1, m2


def r_u64(v: int) -> int:
    """Interpret an i64 bit pattern as u64."""
    return v & U64_MAX


def opt_value(cs, expr, minimize: bool):
    """Optimal value of `expr` subject to constraints (list of z3 refs)."""
    o = z3.Optimize()
    for c in cs:
        o.add(c)
    if minimize:
        o.minimize(expr)
    else:
        o.maximize(expr)
    st = o.check()
    if st == z3.unsat:
        return None
    m = o.model()
    return m.eval(expr, model_completion=True).as_long()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="v2_verdict_diff.jsonl")
    ap.add_argument("--gap-every", type=int, default=4)
    args = ap.parse_args()

    with open(args.jsonl, "r", encoding="utf-8") as f:
        lines = [json.loads(ln) for ln in f if ln.strip()]
    header = lines[0]
    assert header.get("header"), "first line must be the header"
    n_sym = header["n_sym"]
    instances = lines[1:]
    assert len(instances) == header["instances"], "instance count mismatch"

    rng = Rng(header["seed"])
    counts = Counter()
    sample_dumps = []
    prng_mirror_fail = 0
    t0 = time.time()

    for rec in instances:
        idx = rec["i"]
        class_b = rec["cls"] == "B"
        # Normalize the file's ops to the canonical generator form: for kind 0
        # the driver emits `hi` as an i64 bit pattern (`hi as i64`), the
        # generator keeps it as u64.
        ops = [
            (0, p, q, r_u64(r)) if kind == 0 else (kind, p, q, r)
            for (kind, p, q, r) in (tuple(o) for o in rec["ops"])
        ]
        verdicts = rec["verdicts"]
        amin, amax = rec["amin"], rec["amax"]
        edges = [tuple(e) for e in rec["edges"]]
        tail = rec.get("tail")

        # PRNG mirror cross-check (ops; plus tail RNG consumption for class A).
        regen = generate_ops(rng, class_b)
        if regen != ops:
            prng_mirror_fail += 1
            if len(sample_dumps) < 5:
                sample_dumps.append(("PRNG-MIRROR-OPS", idx, regen[:3], ops[:3]))
        if not class_b:
            kk_g, d_g, m1_g, m2_g = consume_tail_rng(rng)
            if tail is not None:
                lo_g, hi_g = (m1_g, m2_g) if m1_g <= m2_g else (m2_g, m1_g)
                if (kk_g, d_g, lo_g, hi_g) != (
                    tail["k"],
                    tail["d"],
                    tail["lo"],
                    tail["hi"],
                ):
                    prng_mirror_fail += 1
                    if len(sample_dumps) < 5:
                        sample_dumps.append(
                            ("PRNG-MIRROR-TAIL", idx, (kk_g, d_g, lo_g, hi_g), tail)
                        )

        # Mirror the Rust store: constraints of ACCEPTED ops only (failed ops
        # leave no trace — the push/pop below implements the transactional skip).
        # The store's default atom bounds [0, u64::MAX] are part of the model
        # (atom_min/atom_max default to exactly that box), so they seed both the
        # incremental solver and the reconstructed query constraint lists.
        solver = z3.Solver()
        vars_ = [z3.Int(f"a{i}") for i in range(K)]
        box_cs = []
        for v in vars_:
            c = z3.And(v >= 0, v <= U64_MAX)
            solver.add(c)
            box_cs.append(c)
        accepted_cs = list(box_cs)
        had_under = False
        for op, v_rust in zip(ops, verdicts):
            kind, p, q, r = op
            if kind == 0:
                c = z3.And(vars_[p] >= q, vars_[p] <= r_u64(r))
            else:
                c = vars_[p] + r <= vars_[q]
            solver.push()
            solver.add(c)
            st = solver.check()
            z3_sat = st == z3.sat
            tag = "B" if class_b else "A"
            if v_rust and not z3_sat:
                counts[f"UNDER_{tag}"] += 1
                had_under = True
                if len(sample_dumps) < 12:
                    sample_dumps.append(("UNDER", tag, idx, op))
            elif not v_rust and z3_sat:
                counts[f"OVER_{tag}"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("OVER", tag, idx, op))
            else:
                counts[f"OK_{tag}"] += 1
            if not v_rust:
                solver.pop()
            else:
                accepted_cs.append(c)

        # Final atom-bound soundness vs exact Z3 optimum.
        z3_mins, z3_maxs = [], []
        for i in range(K):
            zmin = opt_value(accepted_cs, vars_[i], True)
            zmax = opt_value(accepted_cs, vars_[i], False)
            z3_mins.append(zmin)
            z3_maxs.append(zmax)
            if zmin is None or zmax is None:
                counts["OPT-UNSAT-BUG"] += 1
                continue
            if amin[i] > zmin:
                counts["UNSOUND-BOUNDS-MIN"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("UNSOUND-BOUNDS-MIN", idx, i, amin[i], zmin))
            elif amin[i] < zmin:
                counts["LOOSE-MIN"] += 1
            if amax[i] < zmax:
                counts["UNSOUND-BOUNDS-MAX"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("UNSOUND-BOUNDS-MAX", idx, i, amax[i], zmax))
            elif amax[i] > zmax:
                counts["LOOSE-MAX"] += 1

        # Edge soundness: every Rust edge must be implied by the model.
        for (i, j, c) in edges:
            chk = z3.Solver()
            for cc in accepted_cs:
                chk.add(cc)
            chk.add(vars_[i] + c > vars_[j])
            if chk.check() == z3.sat:
                counts["UNSOUND-EDGE"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("UNSOUND-EDGE", idx, i, j, c))
            else:
                counts["EDGE-OK"] += 1

        # Class-B UNDER explanation: the documented i64-overflow derivation
        # skip requires an extreme delta; class A caps at 2**20.
        if had_under:
            if class_b:
                explained = any(abs(c) >= 1 << 50 for (_, _, c) in edges) or any(
                    abs(op[3]) >= 1 << 50 for op in ops if op[0] in (1, 2)
                )
                counts["UNDER-B-EXPLAINED" if explained else "UNDER-B-UNEXPLAINED"] += 1
                if not explained and len(sample_dumps) < 12:
                    sample_dumps.append(("UNDER-B-UNEXPLAINED", idx, ops))
            else:
                counts["UNDER-A-BUG"] += 1

        # Gap analysis (subset): tightest Z3-implied offsets vs Rust edges.
        if idx % args.gap_every == 0:
            edge_map = {(i, j): c for (i, j, c) in edges}
            for i in range(K):
                for j in range(K):
                    if i == j:
                        continue
                    cmax = opt_value(accepted_cs, vars_[j] - vars_[i], True)
                    if cmax is None:
                        continue
                    have = edge_map.get((i, j))
                    if have is None:
                        if cmax >= 0:
                            counts["GAP-MISSED-EDGE"] += 1
                    elif have < cmax:
                        counts["GAP-LOOSER-EDGE"] += 1
                    else:
                        counts["EDGE-EXACT"] += 1

        # Concrete soundness subset: models must respect Rust bounds + edges.
        if idx % 10 == 0 and solver.check() == z3.sat:
            m = solver.model()
            vals = [m.eval(v, model_completion=True).as_long() for v in vars_]
            bad = any(not (amin[i] <= vals[i] <= amax[i]) for i in range(K)) or any(
                vals[i] + c > vals[j] for (i, j, c) in edges
            )
            if bad:
                counts["UNSOUND-CONCRETE"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("UNSOUND-CONCRETE", idx, vals))
            else:
                counts["CONCRETE-OK"] += 1

        # Variant tail differential (class A).
        if tail is not None:
            kk, d = tail["k"], tail["d"]
            hi = tail["hi"]
            psplp_rust = tail["psplp"]
            cvd_rust = tail["cvd"]
            an = vars_[n_sym]
            z3_min_n = z3_mins[n_sym]
            path1 = z3_min_n is not None and hi <= z3_min_n
            chk = z3.Solver()
            for cc in accepted_cs:
                chk.add(cc)
            chk.add(vars_[kk] + d > an)
            path2 = chk.check() == z3.unsat
            z3_psplp = path1 or path2
            if psplp_rust and not z3_psplp:
                counts["PSPLP-UNSOUND"] += 1
                if len(sample_dumps) < 12:
                    sample_dumps.append(("PSPLP-UNSOUND", idx, tail, z3_mins))
            elif psplp_rust == z3_psplp:
                counts["PSPLP-OK"] += 1
            else:
                counts["PSPLP-IMPRECISE"] += 1
            # check_variant_decreases: ACCEPT <=> implied (a_n >= 100) — the
            # structural conditions (header atom match, delta +1 > 0) hold by
            # construction and Temp(100) is untouched by generated ops.
            chk = z3.Solver()
            for cc in accepted_cs:
                chk.add(cc)
            chk.add(an < 100)
            z3_cvd_accept = chk.check() == z3.unsat
            if cvd_rust == "ACCEPT":
                if not z3_cvd_accept:
                    counts["CVD-UNSOUND"] += 1
                    if len(sample_dumps) < 12:
                        sample_dumps.append(("CVD-UNSOUND", idx, tail))
                else:
                    counts["CVD-OK-ACCEPT"] += 1
            else:
                if z3_cvd_accept:
                    counts["CVD-IMPRECISE"] += 1
                else:
                    counts["CVD-OK-REJECT"] += 1

    print(
        f"=== v2_verdict_diff summary ({time.time() - t0:.1f}s, "
        f"{len(instances)} instances) ==="
    )
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print(f"  prng_mirror_failures: {prng_mirror_fail}")

    bugs = (
        counts.get("UNDER_A", 0)
        + counts.get("UNDER-B-UNEXPLAINED", 0)
        + counts.get("UNSOUND-BOUNDS-MIN", 0)
        + counts.get("UNSOUND-BOUNDS-MAX", 0)
        + counts.get("UNSOUND-EDGE", 0)
        + counts.get("UNSOUND-CONCRETE", 0)
        + counts.get("PSPLP-UNSOUND", 0)
        + counts.get("CVD-UNSOUND", 0)
        + counts.get("OPT-UNSAT-BUG", 0)
        + prng_mirror_fail
    )
    for d in sample_dumps:
        print(f"  SAMPLE {d}")

    if bugs == 0:
        print(
            "RESULT: PASS — 0 bug-class mismatches "
            "(UNDER_A=0, UNDER-B all overflow-explained, UNSOUND-*=0, "
            "PSPLP/CVD unsound=0, PRNG mirror exact)."
        )
        return 0
    print(f"RESULT: FAIL — {bugs} bug-class mismatches")
    return 1


if __name__ == "__main__":
    sys.exit(main())
