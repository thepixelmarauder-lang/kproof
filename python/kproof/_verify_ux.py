from __future__ import annotations

import ast
import concurrent.futures
from contextlib import contextmanager
import copy
import ctypes
import hashlib
import html
import inspect
import json
import math
import operator
import os
import platform
import re
import secrets
import struct
import sys
import sysconfig
import textwrap
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from ._ffi import _active_pool_workers, doctor
from ._marshal import (
    _clone_array_aligned,
    _compare_array_parity,
    _compare_scalar_parity,
    _strip_kp_comments,
)
from ._kernel import FallbackKernel, VerifiedKernel
from ._compile import compile_kproof, load_bundle_json

_CMP_LITERAL_RE = re.compile(
    r"(?:(?:<=|>=|==|!=|<|>)\s*([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?))"
    r"|(?:([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*(?:<=|>=|==|!=|<|>))"
)
_CLAMP_CALL_RE = re.compile(
    r"\b(?:clamp|min|max)\s*\(([^()]*)\)"
)
_NUM_LIT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


def extract_source_thresholds(source: Optional[str]) -> List[float]:
    """Extract finite numeric comparison/clamp threshold literals from `.kp` or Python kernel source."""
    if not source:
        return []
    clean = _strip_kp_comments(source)
    seen: List[float] = []
    seen_set = set()

    def _add(tok: str) -> None:
        try:
            v = float(tok)
        except Exception:
            return
        if not math.isfinite(v):
            return
        if v not in seen_set:
            seen_set.add(v)
            seen.append(v)

    for m in _CMP_LITERAL_RE.finditer(clean):
        tok = m.group(1) or m.group(2)
        if tok:
            _add(tok)
    for m in _CLAMP_CALL_RE.finditer(clean):
        for tok in _NUM_LIT_RE.findall(m.group(1)):
            _add(tok)
    return seen


def _build_boundary_probes(
    thresholds: Sequence[float],
    dtype: np.dtype,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    include_nonfinite: bool = False,
    strict_explicit: bool = False,
) -> np.ndarray:
    """Build exact threshold, `nextafter(t, -inf)`, `nextafter(t, +inf)`, and zero/non-finite probe values."""
    vals: List[Any] = []
    if dtype.kind == "f":
        dt = dtype.type
        base_cands: List[float] = []
        if not strict_explicit:
            base_cands.extend([0.0, -0.0])
        for t in thresholds:
            try:
                tf = float(t)
            except Exception:
                continue
            if not math.isfinite(tf):
                continue
            tv = dt(tf)
            if not math.isfinite(float(tv)):
                continue
            prev_v = dt(np.nextafter(tv, dt(-np.inf)))
            next_v = dt(np.nextafter(tv, dt(np.inf)))
            for cand in (prev_v, tv, next_v):
                cf = float(cand)
                if not math.isfinite(cf):
                    continue
                if strict_explicit or lo is None or hi is None or (lo <= cf <= hi):
                    vals.append(cand)
        for z in base_cands:
            if lo is None or hi is None or (lo <= z <= hi):
                vals.append(dt(z))
        if include_nonfinite:
            vals.extend([dt(np.inf), dt(-np.inf), dt(np.nan)])
        return np.array(vals, dtype=dtype)
    if dtype.kind in ("u", "i"):
        info = np.iinfo(dtype)
        for t in thresholds:
            try:
                ti = int(round(float(t)))
            except Exception:
                continue
            for cand in (ti - 1, ti, ti + 1):
                if info.min <= cand <= info.max:
                    if strict_explicit or lo is None or hi is None or (lo <= cand <= hi):
                        vals.append(cand)
        return np.array(vals, dtype=dtype)
    return np.empty(0, dtype=dtype)


def _inject_boundary_probes(
    kern: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    *,
    explicit_thresholds: Optional[Sequence[float]],
    include_nonfinite: bool,
    min_align: int,
) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
    """Clone inputs and inject threshold/ULP boundary values into read-only numeric input arrays."""
    auto_thrs: List[float] = []
    if isinstance(kern, VerifiedKernel) and kern.kproof_source:
        auto_thrs.extend(extract_source_thresholds(kern.kproof_source))
    # Harvest float/int scalar arguments passed to the call (works even on reloaded `.kbin` kernels!)
    for x in list(args) + list(kwargs.values()):
        if isinstance(x, (float, np.floating)) and math.isfinite(float(x)):
            auto_thrs.append(float(x))
    exp_thrs: List[float] = [float(t) for t in (explicit_thresholds or ()) if math.isfinite(float(t))]
    if not auto_thrs and not exp_thrs and not include_nonfinite:
        return None

    rw_names = (
        {f["name"] for f in kern._ptr_fields if f.get("perm") == "ReadWrite"}
        if isinstance(kern, VerifiedKernel)
        else set()
    )
    ordered_names: List[str] = []
    if isinstance(kern, VerifiedKernel):
        non_auto = [
            f["name"]
            for f in kern._ordered_fields
            if not (
                f["kind"] == "u64"
                and f["name"] not in kern._f64_scalar_names
                and f["name"] in kern._len_param_arrays
            )
        ]
        ordered_names = (
            [f["name"] for f in kern._ordered_fields]
            if len(args) == len(kern._ordered_fields)
            else non_auto
        )

    injected = False

    def _mutate_if_ro_input(arr: np.ndarray, param_name: Optional[str]) -> np.ndarray:
        nonlocal injected
        clone = _clone_array_aligned(arr, min_align)
        if clone.size == 0 or clone.ndim != 1:
            return clone
        if param_name is not None and param_name in rw_names:
            return clone
        if clone.dtype.kind not in ("f",):
            return clone
        finite_vals = clone[np.isfinite(clone)]
        lo = float(finite_vals.min()) if finite_vals.size else None
        hi = float(finite_vals.max()) if finite_vals.size else None
        probes_auto = _build_boundary_probes(
            auto_thrs, clone.dtype, lo=lo, hi=hi, include_nonfinite=include_nonfinite, strict_explicit=False
        )
        probes_exp = _build_boundary_probes(
            exp_thrs, clone.dtype, lo=None, hi=None, include_nonfinite=False, strict_explicit=True
        )
        probes = np.concatenate([probes_exp, probes_auto]) if (probes_exp.size and probes_auto.size) else (
            probes_exp if probes_exp.size else probes_auto
        )
        if probes.size == 0:
            return clone
        take = min(clone.size, probes.size)
        clone[:take] = probes[:take]
        # Also place probes into the scalar tail when the array has > 16 elements (catches vector vs tail divergence!)
        if clone.size > take + 16:
            tail_take = min(take, clone.size - take)
            clone[-tail_take:] = probes[:tail_take]
        injected = True
        return clone

    new_args = []
    for idx, x in enumerate(args):
        if isinstance(x, np.ndarray):
            pname = ordered_names[idx] if idx < len(ordered_names) else None
            new_args.append(_mutate_if_ro_input(x, pname))
        else:
            new_args.append(x)
    new_kwargs = {
        k: (_mutate_if_ro_input(v, k) if isinstance(v, np.ndarray) else v)
        for k, v in kwargs.items()
    }
    if not injected:
        return None
    return tuple(new_args), new_kwargs


def check_parity(
    kernel_or_source: Union[VerifiedKernel, FallbackKernel, str],
    ref_fn: Callable[..., Any],
    *args: Any,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    check_tiers: bool = True,
    check_parallel: bool = True,
    check_bundle: bool = True,
    check_boundaries: bool = True,
    thresholds: Optional[Sequence[float]] = None,
    include_nonfinite: bool = False,
    equal_nan: bool = False,
    lib_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Cross-check a verified kernel across CPU ISA tiers (`avx512`, `avx2`), execution modes (`1c`, `auto`, `mc`),
    threshold/ULP boundary probes (`thr`, `nextafter(thr, +-inf)`), and `.kbin` bundle round-trips against `ref_fn`."""
    owned: List[VerifiedKernel] = []
    if isinstance(kernel_or_source, str):
        kern: Any = compile_kproof(kernel_or_source, lib_path=lib_path)
        owned.append(kern)
    else:
        kern = kernel_or_source

    min_align = (
        max((int(f.get("align_bytes", 1)) for f in kern._ptr_fields), default=1)
        if isinstance(kern, VerifiedKernel)
        else 1
    )

    def _clone_call() -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        a = tuple(_clone_array_aligned(x, min_align) if isinstance(x, np.ndarray) else x for x in args)
        kw = {k: (_clone_array_aligned(v, min_align) if isinstance(v, np.ndarray) else v) for k, v in kwargs.items()}
        return a, kw

    ref_args, ref_kwargs = _clone_call()
    ref_ret = ref_fn(*ref_args, **ref_kwargs)

    def _compare(label: str, got_ret: Any, got_args: Tuple[Any, ...], got_kwargs: Dict[str, Any]) -> Tuple[float, float]:
        max_abs = 0.0
        max_rel = 0.0
        if got_ret is not None or ref_ret is not None:
            if got_ret is None or ref_ret is None:
                raise AssertionError(f"check_parity[{label}]: return None mismatch ({got_ret!r} vs {ref_ret!r})")
            ea, er = _compare_scalar_parity(
                f"check_parity[{label}]", got_ret, ref_ret, atol, rtol, equal_nan=equal_nan
            )
            max_abs = max(max_abs, ea)
            max_rel = max(max_rel, er)
        for idx, (ak, ar) in enumerate(zip(got_args, ref_args)):
            if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                ea, er = _compare_array_parity(
                    f"check_parity[{label}] arg[{idx}]", ak, ar, atol, rtol, equal_nan=equal_nan
                )
                max_abs = max(max_abs, ea)
                max_rel = max(max_rel, er)
        for k in ref_kwargs:
            ak, ar = got_kwargs[k], ref_kwargs[k]
            if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                ea, er = _compare_array_parity(
                    f"check_parity[{label}] kwarg['{k}']", ak, ar, atol, rtol, equal_nan=equal_nan
                )
                max_abs = max(max_abs, ea)
                max_rel = max(max_rel, er)
        return max_abs, max_rel

    checks: List[str] = []
    worst_abs = 0.0
    worst_rel = 0.0
    try:
        a1, kw1 = _clone_call()
        r1 = kern(*a1, **kw1)
        ea, er = _compare(f"{kern.name}:1c", r1, a1, kw1)
        worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
        checks.append("native:1c")

        if check_parallel and isinstance(kern, VerifiedKernel):
            aa, kwa = _clone_call()
            ra = kern(*aa, parallel="auto", **kwa)
            ea, er = _compare(f"{kern.name}:auto", ra, aa, kwa)
            worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
            checks.append("native:auto")

            if kern._can_auto_parallel and _active_pool_workers(kern._lib) >= 2:
                ap, kwp = _clone_call()
                # Use min_chunk=1 so small parity test arrays actually exercise multi-core split + combine!
                rp = kern.run_parallel(*ap, workers=2, min_chunk=1, **kwp)
                ea, er = _compare(f"{kern.name}:mc(2)", rp, ap, kwp)
                worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                checks.append("native:mc(2)")
        if check_bundle and isinstance(kern, VerifiedKernel):
            bk = load_bundle_json(kern.export_bundle(), lib_path=lib_path, trust_sdk_meta=True)
            owned.append(bk)
            ab, kwb = _clone_call()
            rb = bk(*ab, **kwb)
            ea, er = _compare(f"{kern.name}:bundle:1c", rb, ab, kwb)
            worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
            checks.append("bundle:1c")
            if check_parallel:
                aba, kwba = _clone_call()
                rba = bk(*aba, parallel="auto", **kwba)
                ea, er = _compare(f"{kern.name}:bundle:auto", rba, aba, kwba)
                worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                checks.append("bundle:auto")

        if check_tiers and isinstance(kern, VerifiedKernel) and kern.kproof_source:
            info = doctor(lib_path=lib_path)
            tiers = ["avx2"]
            if (info.get("features") or {}).get("avx512f"):
                tiers.append("avx512")
            for t in tiers:
                tk = compile_kproof(kern.kproof_source, tier=t, lib_path=lib_path, cache=False)
                owned.append(tk)
                at, kwt = _clone_call()
                rt = tk(*at, **kwt)
                ea, er = _compare(f"{kern.name}:{t}:1c", rt, at, kwt)
                worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                checks.append(f"{t}:1c")

        if check_boundaries:
            b_inputs = _inject_boundary_probes(
                kern,
                args,
                kwargs,
                explicit_thresholds=thresholds,
                include_nonfinite=include_nonfinite,
                min_align=min_align,
            )
            if b_inputs is not None:
                ba_ref, bkw_ref = b_inputs
                ba_k = tuple(_clone_array_aligned(x, min_align) if isinstance(x, np.ndarray) else x for x in ba_ref)
                bkw_k = {
                    k: (_clone_array_aligned(v, min_align) if isinstance(v, np.ndarray) else v)
                    for k, v in bkw_ref.items()
                }
                b_ref_ret = ref_fn(*ba_ref, **bkw_ref)
                b_k_ret = kern(*ba_k, **bkw_k)
                b_eq_nan = equal_nan or include_nonfinite
                if b_k_ret is not None or b_ref_ret is not None:
                    if b_k_ret is None or b_ref_ret is None:
                        raise AssertionError(
                            f"check_parity[{kern.name}:boundaries]: return None mismatch ({b_k_ret!r} vs {b_ref_ret!r})"
                        )
                    ea, er = _compare_scalar_parity(
                        f"check_parity[{kern.name}:boundaries]", b_k_ret, b_ref_ret, atol, rtol, equal_nan=b_eq_nan
                    )
                    worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                for idx, (ak, ar) in enumerate(zip(ba_k, ba_ref)):
                    if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                        ea, er = _compare_array_parity(
                            f"check_parity[{kern.name}:boundaries] arg[{idx}]", ak, ar, atol, rtol, equal_nan=b_eq_nan
                        )
                        worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                for k in bkw_ref:
                    ak, ar = bkw_k[k], bkw_ref[k]
                    if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                        ea, er = _compare_array_parity(
                            f"check_parity[{kern.name}:boundaries] kwarg['{k}']", ak, ar, atol, rtol, equal_nan=b_eq_nan
                        )
                        worst_abs, worst_rel = max(worst_abs, ea), max(worst_rel, er)
                checks.append("boundaries")
    finally:
        for ok in owned:
            ok.close()

    return {
        "kernel": kern.name,
        "passed": True,
        "checks": checks,
        "max_abs_err": worst_abs,
        "max_rel_err": worst_rel,
    }


def _ulp_distance_array(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 ULP distance between equal-shaped numeric arrays (`f32`/`f64`) or integer abs diff."""
    af = a.ravel()
    bf = b.ravel()
    if af.dtype == np.float32 and bf.dtype == np.float32:
        ia = af.view(np.int32).astype(np.int64)
        ib = bf.view(np.int32).astype(np.int64)
        oa = np.where(ia < 0, np.int64(0x8000_0000) - (ia & 0xFFFF_FFFF), ia)
        ob = np.where(ib < 0, np.int64(0x8000_0000) - (ib & 0xFFFF_FFFF), ib)
        return np.abs(oa - ob).astype(np.uint64)
    if af.dtype == np.float64 and bf.dtype == np.float64:
        ua = af.view(np.uint64)
        ub = bf.view(np.uint64)
        sign_bit = np.uint64(1 << 63)
        oa = np.where((ua & sign_bit) != 0, (~ua) & np.uint64(0xFFFF_FFFF_FFFF_FFFF), ua | sign_bit)
        ob = np.where((ub & sign_bit) != 0, (~ub) & np.uint64(0xFFFF_FFFF_FFFF_FFFF), ub | sign_bit)
        return np.where(oa >= ob, oa - ob, ob - oa)
    da = af.astype(np.int64)
    db = bf.astype(np.int64)
    return np.abs(da - db).astype(np.uint64)


def diagnose(
    kernel_or_source: Union[
        VerifiedKernel,
        FallbackKernel,
        str,
        np.ndarray,
    ],
    ref_fn: Union[Callable[..., Any], np.ndarray],
    *args: Any,
    top_k: int = 5,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    equal_nan: bool = False,
    lib_path: Optional[Union[str, Path]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Pinpoint `NaN`/`Inf` occurrences, exact IEEE-754 ULP distance, and the top-K worst diverging
    indices between either:
      - a verified kernel and a Python/NumPy reference function `diagnose(kern, ref_fn, *args, **kwargs)`, OR
      - two NumPy arrays directly `diagnose(got_array, expected_array, rtol=..., atol=...)`."""
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError("diagnose: top_k must be an integer >= 1")
    top_k_i = int(top_k)

    # Direct array-vs-array convenience mode: `kproof.diagnose(got, expected, ...)`
    if isinstance(kernel_or_source, np.ndarray) and isinstance(ref_fn, np.ndarray):
        if args or kwargs:
            raise TypeError("diagnose(got_array, expected_array) does not accept extra positional/keyword args")
        got_arr, exp_arr = kernel_or_source, ref_fn
        if got_arr.shape != exp_arr.shape:
            raise ValueError(f"diagnose: shape mismatch {got_arr.shape} vs {exp_arr.shape}")
        g = got_arr.ravel()
        e = exp_arr.ravel()
        is_float = g.dtype.kind == "f" or e.dtype.kind == "f"
        g_nan = int(np.isnan(g).sum()) if g.dtype.kind == "f" else 0
        e_nan = int(np.isnan(e).sum()) if e.dtype.kind == "f" else 0
        g_inf = int(np.isinf(g).sum()) if g.dtype.kind == "f" else 0
        e_inf = int(np.isinf(e).sum()) if e.dtype.kind == "f" else 0
        if is_float:
            gf = g.astype(np.float64)
            ef = e.astype(np.float64)
            both_nan = np.isnan(gf) & np.isnan(ef)
            same_inf = np.isinf(gf) & np.isinf(ef) & (np.sign(gf) == np.sign(ef))
            nonfin_mismatch = (~np.isfinite(gf) | ~np.isfinite(ef)) & ~(same_inf | (both_nan if equal_nan else False))
            finite_both = np.isfinite(gf) & np.isfinite(ef)
            abs_err = np.where(finite_both, np.abs(gf - ef), np.where(nonfin_mismatch, np.inf, 0.0))
            rel_err = np.where(finite_both, abs_err / np.maximum(np.abs(ef), 1e-30), np.where(nonfin_mismatch, np.inf, 0.0))
            mismatch_mask = nonfin_mismatch | (finite_both & (abs_err > (atol + rtol * np.abs(ef))))
        else:
            abs_err = np.abs(g.astype(np.int64) - e.astype(np.int64)).astype(np.float64)
            rel_err = np.where(e != 0, abs_err / np.maximum(np.abs(e.astype(np.float64)), 1.0), abs_err)
            nonfin_mismatch = np.zeros(g.size, dtype=bool)
            mismatch_mask = abs_err > (atol + rtol * np.abs(e.astype(np.float64)))
        ulps = _ulp_distance_array(g, e) if g.dtype == e.dtype else None
        n_bad = int(mismatch_mask.sum())
        passed = n_bad == 0
        worst_list: List[Dict[str, Any]] = []
        if g.size > 0:
            bad_nf = np.flatnonzero(nonfin_mismatch)
            picked: List[int] = [int(i) for i in bad_nf[:top_k_i]]
            if len(picked) < top_k_i:
                finite_scores = np.where(nonfin_mismatch, -1.0, abs_err)
                rem = top_k_i - len(picked)
                if g.size <= rem:
                    order = np.argsort(-finite_scores)
                else:
                    part = np.argpartition(-finite_scores, rem - 1)[:rem]
                    order = part[np.argsort(-finite_scores[part])]
                for idx_v in order:
                    ii = int(idx_v)
                    if ii not in picked and (abs_err[ii] > 0.0 or not passed):
                        picked.append(ii)
            for ii in picked[:top_k_i]:
                gv = int(g[ii]) if g.dtype.kind in ("u", "i") else float(g[ii])
                ev = int(e[ii]) if e.dtype.kind in ("u", "i") else float(e[ii])
                worst_list.append(
                    {
                        "index": ii,
                        "got": gv,
                        "expected": ev,
                        "abs_err": float(abs_err[ii]),
                        "rel_err": float(rel_err[ii]),
                        "ulp": int(ulps[ii]) if (ulps is not None and not nonfin_mismatch[ii]) else None,
                    }
                )
        finite_abs = abs_err[np.isfinite(abs_err)]
        finite_rel = rel_err[np.isfinite(rel_err)]
        max_abs = float(finite_abs.max()) if finite_abs.size else (float("inf") if n_bad else 0.0)
        max_rel = float(finite_rel.max()) if finite_rel.size else (float("inf") if n_bad else 0.0)
        if ulps is not None and ulps.size > 0:
            fin_ulps = ulps[~nonfin_mismatch]
            max_ulp: Optional[int] = int(fin_ulps.max()) if fin_ulps.size else None
        else:
            max_ulp = None
        ulp_s = f", max_ulp={max_ulp}" if max_ulp is not None else ""
        rep = (
            f"diagnose(array {tuple(int(s) for s in got_arr.shape)} {got_arr.dtype}): "
            f"{'PASS' if passed else 'FAIL'} ({n_bad}/{g.size} mismatched, "
            f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}{ulp_s}, "
            f"nan={g_nan}/{e_nan}, inf={g_inf}/{e_inf})"
        )
        return {
            "ok": passed,
            "passed": passed,
            "shape": tuple(int(s) for s in got_arr.shape),
            "dtype": str(got_arr.dtype),
            "n_elems": int(g.size),
            "n_mismatched": n_bad,
            "got_nan": g_nan,
            "expected_nan": e_nan,
            "got_inf": g_inf,
            "expected_inf": e_inf,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "max_ulp": max_ulp,
            "worst_indices": worst_list,
            "report": rep,
        }

    owned: Optional[VerifiedKernel] = None
    if isinstance(kernel_or_source, str):
        kern: Any = compile_kproof(kernel_or_source, lib_path=lib_path)
        owned = kern
    else:
        kern = kernel_or_source

    min_align = (
        max((int(f.get("align_bytes", 1)) for f in kern._ptr_fields), default=1)
        if isinstance(kern, VerifiedKernel)
        else 1
    )

    def _clone() -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        return (
            tuple(_clone_array_aligned(x, min_align) if isinstance(x, np.ndarray) else x for x in args),
            {k: (_clone_array_aligned(v, min_align) if isinstance(v, np.ndarray) else v) for k, v in kwargs.items()},
        )

    orig_args, orig_kwargs = _clone()
    k_args, k_kwargs = _clone()
    r_args, r_kwargs = _clone()
    try:
        ret_k = kern(*k_args, **k_kwargs)
        ret_r = ref_fn(*r_args, **r_kwargs)
    finally:
        if owned is not None:
            owned.close()

    input_arrays: Dict[str, np.ndarray] = {}
    for idx, oa in enumerate(orig_args):
        if isinstance(oa, np.ndarray):
            input_arrays[f"arg[{idx}]"] = oa.ravel()
    for k, ov in orig_kwargs.items():
        if isinstance(ov, np.ndarray):
            input_arrays[k] = ov.ravel()

    all_passed = True
    return_check: Optional[Dict[str, Any]] = None
    if ret_k is not None or ret_r is not None:
        rk_f = float(ret_k) if ret_k is not None else float("nan")
        rr_f = float(ret_r) if ret_r is not None else float("nan")
        if ret_k is None or ret_r is None:
            ok_ret = False
            abs_e = float("inf")
            rel_e = float("inf")
        elif math.isnan(rk_f) and math.isnan(rr_f):
            ok_ret = bool(equal_nan)
            abs_e = 0.0 if equal_nan else float("nan")
            rel_e = 0.0 if equal_nan else float("nan")
        elif math.isinf(rk_f) and math.isinf(rr_f) and (rk_f > 0) == (rr_f > 0):
            ok_ret = True
            abs_e = 0.0
            rel_e = 0.0
        elif not math.isfinite(rk_f) or not math.isfinite(rr_f):
            ok_ret = False
            abs_e = float("inf")
            rel_e = float("inf")
        else:
            abs_e = abs(rk_f - rr_f)
            rel_e = abs_e / max(abs(rr_f), 1e-30)
            ok_ret = abs_e <= atol + rtol * abs(rr_f)
        if not ok_ret:
            all_passed = False
        return_check = {
            "passed": ok_ret,
            "got": ret_k,
            "expected": ret_r,
            "abs_err": abs_e,
            "rel_err": rel_e,
        }

    def _inspect_pair(label: str, got: np.ndarray, exp: np.ndarray, orig: np.ndarray) -> Optional[Dict[str, Any]]:
        nonlocal all_passed
        if got.shape == exp.shape and got.dtype == exp.dtype and np.array_equal(got, exp, equal_nan=True) and np.array_equal(got, orig, equal_nan=True):
            return None
        g = got.ravel()
        e = exp.ravel()
        is_float = g.dtype.kind == "f" or e.dtype.kind == "f"
        g_nan = int(np.isnan(g).sum()) if g.dtype.kind == "f" else 0
        e_nan = int(np.isnan(e).sum()) if e.dtype.kind == "f" else 0
        g_inf = int(np.isinf(g).sum()) if g.dtype.kind == "f" else 0
        e_inf = int(np.isinf(e).sum()) if e.dtype.kind == "f" else 0
        if is_float:
            gf = g.astype(np.float64)
            ef = e.astype(np.float64)
            both_nan = np.isnan(gf) & np.isnan(ef)
            same_inf = np.isinf(gf) & np.isinf(ef) & (np.sign(gf) == np.sign(ef))
            nonfin_mismatch = (~np.isfinite(gf) | ~np.isfinite(ef)) & ~(same_inf | (both_nan if equal_nan else False))
            finite_both = np.isfinite(gf) & np.isfinite(ef)
            abs_err = np.where(finite_both, np.abs(gf - ef), np.where(nonfin_mismatch, np.inf, 0.0))
            rel_err = np.where(finite_both, abs_err / np.maximum(np.abs(ef), 1e-30), np.where(nonfin_mismatch, np.inf, 0.0))
            mismatch_mask = nonfin_mismatch | (finite_both & (abs_err > (atol + rtol * np.abs(ef))))
        else:
            abs_err = np.abs(g.astype(np.int64) - e.astype(np.int64)).astype(np.float64)
            rel_err = np.where(e != 0, abs_err / np.maximum(np.abs(e.astype(np.float64)), 1.0), abs_err)
            nonfin_mismatch = np.zeros(g.size, dtype=bool)
            mismatch_mask = abs_err > (atol + rtol * np.abs(e.astype(np.float64)))

        ulps = _ulp_distance_array(g, e) if g.dtype == e.dtype else None
        n_bad = int(mismatch_mask.sum())
        passed = n_bad == 0
        if not passed:
            all_passed = False

        worst_list: List[Dict[str, Any]] = []
        if g.size > 0:
            bad_nf = np.flatnonzero(nonfin_mismatch)
            picked: List[int] = [int(i) for i in bad_nf[:top_k_i]]
            if len(picked) < top_k_i:
                finite_scores = np.where(nonfin_mismatch, -1.0, abs_err)
                rem = top_k_i - len(picked)
                if g.size <= rem:
                    order = np.argsort(-finite_scores)
                else:
                    part = np.argpartition(-finite_scores, rem - 1)[:rem]
                    order = part[np.argsort(-finite_scores[part])]
                for idx_v in order:
                    ii = int(idx_v)
                    if ii not in picked and (abs_err[ii] > 0.0 or not passed):
                        picked.append(ii)
            for ii in picked[:top_k_i]:
                inp_ctx = {
                    nm: (int(arr_v[ii]) if arr_v.dtype.kind in ("u", "i") else float(arr_v[ii]))
                    for nm, arr_v in input_arrays.items()
                    if ii < arr_v.size and nm != label
                }
                gv = int(g[ii]) if g.dtype.kind in ("u", "i") else float(g[ii])
                ev = int(e[ii]) if e.dtype.kind in ("u", "i") else float(e[ii])
                worst_list.append(
                    {
                        "index": ii,
                        "got": gv,
                        "expected": ev,
                        "abs_err": float(abs_err[ii]),
                        "rel_err": float(rel_err[ii]),
                        "ulp": int(ulps[ii]) if (ulps is not None and not nonfin_mismatch[ii]) else None,
                        "inputs": inp_ctx,
                    }
                )

        finite_abs = abs_err[np.isfinite(abs_err)]
        finite_rel = rel_err[np.isfinite(rel_err)]
        max_abs = float(finite_abs.max()) if finite_abs.size else (float("inf") if n_bad else 0.0)
        max_rel = float(finite_rel.max()) if finite_rel.size else (float("inf") if n_bad else 0.0)
        if ulps is not None and ulps.size > 0:
            fin_ulps = ulps[~nonfin_mismatch]
            max_ulp: Optional[int] = int(fin_ulps.max()) if fin_ulps.size else None
        else:
            max_ulp = None

        return {
            "name": label,
            "shape": tuple(int(s) for s in got.shape),
            "dtype": str(got.dtype),
            "passed": passed,
            "n_elems": int(g.size),
            "n_mismatched": n_bad,
            "got_nan": g_nan,
            "expected_nan": e_nan,
            "got_inf": g_inf,
            "expected_inf": e_inf,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "max_ulp": max_ulp,
            "worst_indices": worst_list,
        }

    outputs: List[Dict[str, Any]] = []
    for idx, (ak, ar, ao) in enumerate(zip(k_args, r_args, orig_args)):
        if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
            info = _inspect_pair(f"arg[{idx}]", ak, ar, ao)
            if info is not None:
                outputs.append(info)
    for k in k_kwargs:
        ak, ar, ao = k_kwargs[k], r_kwargs[k], orig_kwargs[k]
        if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
            info = _inspect_pair(k, ak, ar, ao)
            if info is not None:
                outputs.append(info)

    report_lines = [
        f"diagnose({kern.name}): {'PASS' if all_passed else 'FAIL'} (rtol={rtol:g}, atol={atol:g})"
    ]
    if return_check is not None:
        rc = return_check
        report_lines.append(
            f"  return: {'OK' if rc['passed'] else 'MISMATCH'} got={rc['got']} expected={rc['expected']} "
            f"(abs={rc['abs_err']:.3e}, rel={rc['rel_err']:.3e})"
        )
    for o in outputs:
        ulp_s = f", max_ulp={o['max_ulp']}" if o["max_ulp"] is not None else ""
        report_lines.append(
            f"  output {o['name']} {o['shape']} {o['dtype']}: "
            f"{'OK' if o['passed'] else 'MISMATCH'} ({o['n_mismatched']}/{o['n_elems']} mismatched, "
            f"max_abs={o['max_abs_err']:.3e}, max_rel={o['max_rel_err']:.3e}{ulp_s}, "
            f"nan={o['got_nan']}/{o['expected_nan']}, inf={o['got_inf']}/{o['expected_inf']})"
        )
        for w in o["worst_indices"]:
            u_s = f" ulp={w['ulp']}" if w["ulp"] is not None else ""
            report_lines.append(
                f"    idx={w['index']}: got={w['got']} expected={w['expected']} "
                f"(abs={w['abs_err']:.3e}, rel={w['rel_err']:.3e}{u_s}) inputs={w['inputs']}"
            )
    return {
        "ok": all_passed,
        "kernel": kern.name,
        "passed": all_passed,
        "return_check": return_check,
        "outputs": outputs,
        "report": "\n".join(report_lines),
    }
