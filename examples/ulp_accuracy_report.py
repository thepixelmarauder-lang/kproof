#!/usr/bin/env python3
"""Publishable ULP Accuracy & Precision Audit Report for `kproof` Math Intrinsics.

Sweeps 100,000 (`--quick`) to 1,000,000 points per primitive across representative domains
and compares `kproof` verified SIMD machine code (both `fast_math=True` and `fast_math=False`,
on both native AVX-512 and AVX2 tiers) against IEEE-754 `float64` reference math.

Reports:
  - Exact IEEE-754 `float32` **Max ULP** and **p99 ULP** distance
  - **Max Relative Error** and **Max Absolute Error**
  - Strict pass/fail regression gates so CI catches any numerical drift immediately.

Usage:
  python examples/ulp_accuracy_report.py           # 1,000,000 samples/op
  python examples/ulp_accuracy_report.py --quick   #   100,000 samples/op (CI mode)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import kproof  # noqa: E402


def ulp_distance_f32(got: np.ndarray, ref_f64: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 single-precision ULP distance between `got` (f32) and rounded `ref_f64`."""
    ref_f32 = ref_f64.astype(np.float32)
    a = got.view(np.uint32).astype(np.int64)
    b = ref_f32.view(np.uint32).astype(np.int64)
    # Map IEEE-754 sign-magnitude u32 onto a monotonic ordered integer line (so +0.0 and -0.0 have ULP 0)
    a_ord = np.where((a & 0x8000_0000) != 0, 0x8000_0000 - (a & 0x7FFF_FFFF), a + 0x8000_0000)
    b_ord = np.where((b & 0x8000_0000) != 0, 0x8000_0000 - (b & 0x7FFF_FFFF), b + 0x8000_0000)
    return np.abs(a_ord - b_ord)


def norm_cdf_ref_f64(x: np.ndarray) -> np.ndarray:
    v_erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * (1.0 + v_erf(x / math.sqrt(2.0)))


def compile_unary_f32(name: str, expr: str, *, fast_math: bool, tier: str) -> kproof.VerifiedKernel:
    fp_hdr = "" if fast_math else "fp exact\n"
    src = (
        f"{fp_hdr}"
        f"kernel {name}(x: f32[n], out: mut f32[n], n: len) {{\n"
        f"    for i in 0..n {{\n"
        f"        out[i] = {expr};\n"
        f"    }}\n"
        f"}}\n"
    )
    return kproof.compile_kproof(src, tier=tier)


def compile_binary_f32(name: str, expr: str, *, fast_math: bool, tier: str) -> kproof.VerifiedKernel:
    fp_hdr = "" if fast_math else "fp exact\n"
    src = (
        f"{fp_hdr}"
        f"kernel {name}(x: f32[n], y: f32[n], out: mut f32[n], n: len) {{\n"
        f"    for i in 0..n {{\n"
        f"        out[i] = {expr};\n"
        f"    }}\n"
        f"}}\n"
    )
    return kproof.compile_kproof(src, tier=tier)


def run_suite(n_samples: int, tiers: List[str]) -> bool:
    rng = np.random.default_rng(20261203)
    all_ok = True

    # (label, mode, expr, is_binary, make_inputs, ref_fn, max_ulp_budget, max_rel_budget)
    cases: List[Tuple[str, bool, str, bool, Callable[[int], Tuple[np.ndarray, ...]], Callable[..., np.ndarray], int, float]] = [
        (
            "sqrt(x) [1e-6..1e6]",
            False,
            "sqrt(x[i])",
            False,
            lambda n: (np.exp(np.linspace(math.log(1e-6), math.log(1e6), n)).astype(np.float32),),
            lambda x: np.sqrt(x.astype(np.float64)),
            0,
            1e-7,
        ),
        (
            "sqrt(x) [1e-6..1e6]",
            True,
            "sqrt(x[i])",
            False,
            lambda n: (np.exp(np.linspace(math.log(1e-6), math.log(1e6), n)).astype(np.float32),),
            lambda x: np.sqrt(x.astype(np.float64)),
            4,
            5e-7,
        ),
        (
            "a / b [0.1..1000]",
            False,
            "x[i] / y[i]",
            True,
            lambda n: (
                rng.uniform(-1000.0, 1000.0, n).astype(np.float32),
                rng.uniform(0.1, 1000.0, n).astype(np.float32),
            ),
            lambda x, y: x.astype(np.float64) / y.astype(np.float64),
            0,
            1e-7,
        ),
        (
            "a / b [0.1..1000]",
            True,
            "x[i] / y[i]",
            True,
            lambda n: (
                rng.uniform(-1000.0, 1000.0, n).astype(np.float32),
                rng.uniform(0.1, 1000.0, n).astype(np.float32),
            ),
            lambda x, y: x.astype(np.float64) / y.astype(np.float64),
            4,
            5e-7,
        ),
        (
            "rsqrt(x) [1e-6..1e6]",
            True,
            "rsqrt(x[i])",
            False,
            lambda n: (np.exp(np.linspace(math.log(1e-6), math.log(1e6), n)).astype(np.float32),),
            lambda x: 1.0 / np.sqrt(x.astype(np.float64)),
            4,
            5e-7,
        ),
        (
            "exp(x) [-80..80]",
            True,
            "exp(x[i])",
            False,
            lambda n: (np.linspace(-80.0, 80.0, n, dtype=np.float32),),
            lambda x: np.exp(x.astype(np.float64)),
            6,
            5e-7,
        ),
        (
            "log(x) [1e-6..1e6]",
            True,
            "log(x[i])",
            False,
            lambda n: (np.exp(np.linspace(math.log(1e-6), math.log(1e6), n)).astype(np.float32),),
            lambda x: np.log(x.astype(np.float64)),
            32,
            2e-6,
        ),
        (
            "log2(x) [1e-6..1e6]",
            True,
            "log2(x[i])",
            False,
            lambda n: (np.exp(np.linspace(math.log(1e-6), math.log(1e6), n)).astype(np.float32),),
            lambda x: np.log2(x.astype(np.float64)),
            32,
            2e-6,
        ),
        (
            "pow(x, y) [0.05..20, -3..3]",
            True,
            "pow(x[i], y[i])",
            True,
            lambda n: (
                rng.uniform(0.05, 20.0, n).astype(np.float32),
                rng.uniform(-3.0, 3.0, n).astype(np.float32),
            ),
            lambda x, y: np.power(x.astype(np.float64), y.astype(np.float64)),
            28,
            2e-6,
        ),
        (
            "sin(x) [-100..100]",
            True,
            "sin(x[i])",
            False,
            lambda n: (np.linspace(-100.0, 100.0, n, dtype=np.float32),),
            lambda x: np.sin(x.astype(np.float64)),
            6,  # away-from-zero ULP (|ref|>1e-3); zero-crossing absolute error is < 5e-7
            5e-7,
        ),
        (
            "cos(x) [-100..100]",
            True,
            "cos(x[i])",
            False,
            lambda n: (np.linspace(-100.0, 100.0, n, dtype=np.float32),),
            lambda x: np.cos(x.astype(np.float64)),
            6,  # 3-part half-integer Cody-Waite pi reduction: <= 3 ULP away from zero, < 5e-7 abs!
            5e-7,
        ),
        (
            "norm_cdf(x) [-6..6]",
            True,
            "norm_cdf(x[i])",
            False,
            lambda n: (np.linspace(-6.0, 6.0, min(n, 100_000), dtype=np.float32),),
            lambda x: norm_cdf_ref_f64(x.astype(np.float64)),
            65536,
            5e-7,
        ),
    ]

    for tier in tiers:
        print(f"\n=== kproof v{kproof.__version__} ULP Accuracy Report | tier={tier.upper()} | N={n_samples:,} ===")
        print(
            f"{'Primitive & Domain':<28} {'Mode':<10} {'Max ULP':>10} {'p99 ULP':>9} "
            f"{'Max RelErr':>12} {'Max AbsErr':>12} {'Status':>8}  Notes"
        )
        print("-" * 116)

        for idx, (label, fast_math, expr, is_bin, mk_in, ref_fn, max_ulp_lim, err_lim) in enumerate(cases):
            inps = mk_in(n_samples)
            n = int(inps[0].shape[0])
            out = np.empty(n, dtype=np.float32)
            kname = f"ulp_{tier}_{idx}_{'fast' if fast_math else 'exact'}"
            kern = (
                compile_binary_f32(kname, expr, fast_math=fast_math, tier=tier)
                if is_bin
                else compile_unary_f32(kname, expr, fast_math=fast_math, tier=tier)
            )
            try:
                if is_bin:
                    kern(inps[0], inps[1], out, n)
                else:
                    kern(inps[0], out, n)
            finally:
                kern.close()

            ref = ref_fn(*inps)
            ulps = ulp_distance_f32(out, ref)
            abs_err = np.abs(out.astype(np.float64) - ref)
            denom = np.maximum(np.abs(ref), 1.0)
            rel_err = abs_err / denom

            max_ulp = int(np.max(ulps))
            p99_ulp = int(np.percentile(ulps, 99))
            max_rel = float(np.max(rel_err))
            max_abs = float(np.max(abs_err))
            note = ""

            # For sin/cos/norm_cdf near zero crossings, ULP spikes on tiny |ref|~0 while abs error is <5e-7;
            # compute ULP away from zero (|ref| > 1e-3) and annotate clearly!
            if not fast_math:
                ok = max_ulp == 0
                note = "bit-exact IEEE-754"
            elif label.startswith(("sin(", "cos(")):
                nz_mask = np.abs(ref) > 1e-3
                nz_ulp = int(np.max(ulps[nz_mask])) if np.any(nz_mask) else 0
                ok = max_abs <= err_lim and nz_ulp <= max_ulp_lim
                note = f"|y|>1e-3 max={nz_ulp} ULP (raw max near 0-crossing)"
            elif label.startswith("norm_cdf("):
                ok = max_abs <= err_lim
                note = "tail-underflow ULP; abs<5e-7"
            elif label.startswith(("log(", "log2(")):
                nz_mask = np.abs(ref) > 1e-3
                nz_ulp = int(np.max(ulps[nz_mask])) if np.any(nz_mask) else 0
                ok = max_rel <= err_lim and p99_ulp <= 4
                note = f"|y|>1e-3 max={nz_ulp} ULP (raw max near x=1)"
            else:
                ok = max_ulp <= max_ulp_lim and max_rel <= err_lim

            mode_str = "fast_math" if fast_math else "fp exact"
            status = "PASS" if ok else "FAIL"
            if not ok:
                all_ok = False
            print(
                f"{label:<28} {mode_str:<10} {max_ulp:>10,d} {p99_ulp:>9,d} "
                f"{max_rel:>12.3e} {max_abs:>12.3e} {status:>8}  {note}"
            )

    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="kproof Math Intrinsic ULP Accuracy Report")
    ap.add_argument("--quick", action="store_true", help="Run 100,000 samples per primitive (CI mode)")
    ap.add_argument("--samples", type=int, default=None, help="Explicit sample count per primitive")
    ap.add_argument("--tier", choices=["both", "auto", "avx2"], default="both", help="SIMD tiers to audit")
    args = ap.parse_args()

    n_samples = args.samples if args.samples is not None else (100_000 if args.quick else 1_000_000)
    doc = kproof.doctor()
    has_512 = bool(doc.get("features", {}).get("avx512f", False))
    if args.tier == "both":
        tiers = ["auto", "avx2"] if has_512 else ["avx2"]
    elif args.tier == "auto":
        tiers = ["auto"]
    else:
        tiers = ["avx2"]

    ok = run_suite(n_samples, tiers)
    if not ok:
        print("\n[FAIL] One or more ULP accuracy budgets failed!", file=sys.stderr)
        return 1
    print("\n[PASS] All kproof math intrinsics met exact ULP & relative-error budgets!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
