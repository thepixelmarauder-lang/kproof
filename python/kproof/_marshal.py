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
from ._ffi import (
    KproofError,
    PreconditionError,
    VerificationError,
    _active_pool_workers,
    _get_lib,
    _validate_size_int,
)

def alloc_staggered(
    shape: Union[int, Sequence[int]],
    count: int = 2,
    dtype: Any = np.float32,
    *,
    stagger_bytes: int = 128,
    align_bytes: int = 64,
) -> Tuple[np.ndarray, ...]:
    """
    Allocate `count` C-contiguous 64B-aligned zeroed NumPy arrays of shape `shape` (an `int` or tuple
    such as `(H, W)`) whose base addresses are staggered by `stagger_bytes` modulo 4096B to prevent
    L1/L2 4K cache set-aliasing on power-of-two array sizes (e.g. N=16384, 65536, 262144).
    """
    if count <= 0:
        return ()
    if isinstance(shape, (tuple, list)):
        dims = tuple(int(d) for d in shape)
        if any(d < 0 for d in dims):
            raise ValueError(f"shape dimensions must be >= 0, got {dims}")
        n = 1
        for d in dims:
            n *= d
    else:
        n = int(shape)
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        dims = (n,)
    dt = np.dtype(dtype)
    elem_bytes = dt.itemsize
    if isinstance(align_bytes, (bool, np.bool_)) or not isinstance(align_bytes, (int, np.integer)):
        raise ValueError(f"align_bytes must be a positive power-of-two integer, got {align_bytes!r}")
    align_in = int(align_bytes)
    if align_in <= 0 or (align_in & (align_in - 1)) != 0:
        raise ValueError(f"align_bytes must be a positive power of two, got {align_in}")
    if isinstance(stagger_bytes, (bool, np.bool_)) or not isinstance(stagger_bytes, (int, np.integer)):
        raise ValueError(f"stagger_bytes must be a non-negative integer, got {stagger_bytes!r}")
    stagger_in = int(stagger_bytes)
    if stagger_in < 0:
        raise ValueError(f"stagger_bytes must be >= 0, got {stagger_in}")
    align = max(align_in, elem_bytes, 64)
    stagger = max(stagger_in, align)
    if stagger % align != 0:
        stagger = ((stagger + align - 1) // align) * align
    if align < 4096 and (stagger % 4096) == 0:
        stagger += align
    arr_bytes = n * elem_bytes
    stride = ((arr_bytes + align - 1) // align) * align
    # If stride is a multiple of 4096 (or near-multiple), add `stagger` bytes so consecutive arrays hit different sets!
    if align < 4096:
        stagger_mod = stagger % 4096
        if stride % 4096 == 0 or (stride % 4096) < stagger_mod:
            stride += stagger
        if stride % 4096 == 0:
            stride += align
    total = align + stride * count + elem_bytes
    raw = np.zeros(total, dtype=np.uint8)
    base_addr = int(raw.ctypes.data)
    pad0 = (align - (base_addr % align)) % align
    out: List[np.ndarray] = []
    for k in range(count):
        off = pad0 + k * stride
        if arr_bytes == 0:
            view = raw[off : off + elem_bytes].view(dt)[:0].reshape(dims)
        else:
            view = raw[off : off + arr_bytes].view(dt).reshape(dims)
        out.append(view)
    return tuple(out)


def _alloc_aligned_1d(n: int, dtype: Any, align: int, *, zero: bool = True) -> np.ndarray:
    """Allocate a 1D C-contiguous NumPy array guaranteed aligned to `align` bytes."""
    dt = np.dtype(dtype)
    # Small allocations (`n * itemsize < align`) are NOT guaranteed 16B-aligned by system malloc (`B20`).
    if align <= 1:
        return np.zeros(n, dtype=dt) if zero else np.empty(n, dtype=dt)
    eff_align = max(int(align), int(dt.itemsize))
    if n == 0:
        raw = np.empty(eff_align * 2, dtype=np.uint8)
        base_addr = int(raw.ctypes.data)
        pad = (eff_align - (base_addr % eff_align)) % eff_align
        return raw[pad : pad + eff_align].view(dt)[:0]
    nbytes = int(n) * int(dt.itemsize)
    total = nbytes + eff_align
    raw = np.zeros(total, dtype=np.uint8) if zero else np.empty(total, dtype=np.uint8)
    base_addr = int(raw.ctypes.data)
    pad = (eff_align - (base_addr % eff_align)) % eff_align
    return raw[pad : pad + nbytes].view(dt)


def _clone_array_aligned(arr: np.ndarray, min_align: int) -> np.ndarray:
    """Clone `arr`, preserving `>= min_align` byte alignment for `streaming=True` 64B contracts."""
    if min_align <= 1:
        return arr.copy()
    uarr = arr if type(arr) is np.ndarray else np.ndarray.view(arr, type=np.ndarray)
    out = _alloc_aligned_1d(uarr.size, uarr.dtype, min_align, zero=False)
    if uarr.size > 0:
        np.copyto(out, uarr.ravel(order="C"))
    return out.reshape(uarr.shape)


def _estimate_work_iters(
    len_pairs: Sequence[Tuple[str, int]],
    *,
    work_terms: Optional[Sequence[Dict[str, Any]]] = None,
    max_loop_depth: Optional[int] = None,
) -> int:
    """Estimate worst-case loop iteration count using exact AST `work_terms` (supporting `n*n`,
    `n*m`, sequential loops, and constant unroll multipliers) or verified CFG `max_loop_depth`."""
    if not len_pairs:
        return 0
    max_dim = max((int(lv) for _nm, lv in len_pairs), default=0)
    if work_terms:
        len_map = {nm: int(lv) for nm, lv in len_pairs}
        poly_sum = 0
        for term in work_terms:
            cm = max(1, int(term.get("const_mult", 1)))
            prod = cm
            for fac in term.get("factors", ()):
                prod *= len_map.get(fac, 0)
            poly_sum += prod
        return max(max_dim, poly_sum)
    nonzero = [int(lv) for _nm, lv in len_pairs if int(lv) > 0]
    work = max_dim
    if nonzero:
        prod = 1
        for lv in nonzero:
            prod *= lv
        if prod > work:
            work = prod
        if max_loop_depth is not None and int(max_loop_depth) >= 2:
            nested_worst = max(nonzero) ** int(max_loop_depth)
            if nested_worst > work:
                work = nested_worst
    return work


def _check_max_work_iters(
    len_pairs: Sequence[Tuple[str, int]],
    cap: int,
    *,
    work_terms: Optional[Sequence[Dict[str, Any]]] = None,
    max_loop_depth: Optional[int] = None,
) -> int:
    """Enforce `max_work_iters` per-dimension AND over exact loop-nest polynomial (`B7` / Claude `M3`).
    Returns the estimated work iterations for batch/pipeline cumulative budgeting."""
    dims = [f"{nm}={lv}" for nm, lv in len_pairs]
    for nm, lv in len_pairs:
        if lv > cap:
            raise PreconditionError(
                f"Length parameter `{nm}` ({lv:,}) exceeds untrusted max_work_iters cap ({cap:,})"
            )
    est = _estimate_work_iters(len_pairs, work_terms=work_terms, max_loop_depth=max_loop_depth)
    if est > cap:
        raise PreconditionError(
            f"Estimated work iterations ({est:,}) across ({', '.join(dims)}) "
            f"exceeds untrusted max_work_iters cap ({cap:,})"
        )
    return est




def _working_set_bucket(total_bytes: int) -> int:
    """Map a call's working-set byte size to a coarse cache-hierarchy band for size-aware `autotune()`."""
    if total_bytes < 32 * 1024:
        return 0  # < 32 KiB (L1)
    if total_bytes < 128 * 1024:
        return 1  # 32 - 128 KiB (L1/L2)
    if total_bytes < 512 * 1024:
        return 2  # 128 - 512 KiB (L2)
    if total_bytes < 2 * 1024 * 1024:
        return 3  # 512 KiB - 2 MiB (L2/L3)
    if total_bytes < 8 * 1024 * 1024:
        return 4  # 2 - 8 MiB (L3)
    return 5      # >= 8 MiB (DRAM)


def _auto_workers(
    profile: str,
    total_elems: int,
    elem_bytes: int = 4,
    *,
    total_bytes: Optional[int] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> int:
    cpus = _active_pool_workers(lib)
    if cpus <= 1 or total_elems <= 0:
        return 1
    eff_bytes = int(total_bytes) if total_bytes is not None else int(total_elems) * int(elem_bytes)
    if profile == "Compute-Bound":
        return cpus if total_elems >= 32768 else 1
    if profile == "Balanced":
        if cpus >= 4:
            return cpus if total_elems >= 131072 else 1
        return min(cpus, 2) if total_elems >= 524288 else 1
    # Memory-Bound: use total working-set bytes across ALL split buffers so multi-array copies scale!
    if cpus <= 2:
        return min(cpus, 2) if eff_bytes >= 32 * 1024 * 1024 else 1
    return cpus if eff_bytes >= 2 * 1024 * 1024 else 1


def _unwrap_ndarray(arr: Any, fname: str) -> np.ndarray:
    """Return an exact `np.ndarray` sharing `arr`'s C buffer (NumPy array or PEP 3118 buffer) without copying."""
    if type(arr) is np.ndarray:
        return arr
    if isinstance(arr, np.ndarray):
        # Calls C `array_view(arr, NULL, &PyArray_Type)` directly — zero-copy and bypasses all
        # subclass `@property` / `__getattribute__` overrides on `.flags`, `.dtype`, `.size`, `.ctypes`, etc.
        return np.ndarray.view(arr, type=np.ndarray)
    if not isinstance(arr, (str, list, tuple, dict, set)):
        try:
            mv = memoryview(arr)
        except TypeError:
            mv = None
        if mv is not None:
            try:
                view = np.asarray(mv)
                if type(view) is not np.ndarray:
                    view = np.ndarray.view(view, type=np.ndarray)
                if view.base is not None or view.size == 0:
                    return view
            except Exception:
                pass
    raise PreconditionError(
        f"Argument '{fname}' must be a numpy.ndarray or PEP 3118 buffer, got {type(arr).__name__}"
    )


def _detect_4k_aliasing(args: Sequence[Any], kwargs: Dict[str, Any]) -> Optional[str]:
    """Detect 4K cache-set aliasing (`addr % 4096` collisions) among >= 16 KiB NumPy array arguments."""
    arrs: List[Tuple[str, int, int]] = []
    for idx, a in enumerate(args):
        if isinstance(a, np.ndarray):
            ua = a if type(a) is np.ndarray else np.ndarray.view(a, type=np.ndarray)
            if ua.nbytes >= 16384:
                arrs.append((f"arg[{idx}]", int(ua.ctypes.data) % 4096, int(ua.nbytes)))
    for k, v in kwargs.items():
        if isinstance(v, np.ndarray):
            uv = v if type(v) is np.ndarray else np.ndarray.view(v, type=np.ndarray)
            if uv.nbytes >= 16384:
                arrs.append((k, int(uv.ctypes.data) % 4096, int(uv.nbytes)))
    if len(arrs) < 2:
        return None
    buckets: Dict[int, List[str]] = {}
    for nm, mod4k, _nb in arrs:
        line_bucket = mod4k // 64
        buckets.setdefault(line_bucket, []).append(f"{nm}(+{mod4k}B)")
    collisions = [names for names in buckets.values() if len(names) >= 2]
    if not collisions:
        return None
    joined = ", ".join(" & ".join(c) for c in collisions[:2])
    return (
        f"4K cache-set aliasing detected between {joined} (same addr mod 4096B cache line) — "
        f"fix: allocate buffers with `kproof.alloc_staggered(shape, count, dtype)` for up to 1.5-2.5x faster L1/L2 bandwidth!"
    )


def _build_plain_advice(audit: Dict[str, Any]) -> List[str]:
    """Translate static micro-architecture audit metrics into plain-English Python tips."""
    advice: List[str] = []
    if not audit:
        return advice
    if audit.get("loop_rodata_loads", 0) > 0:
        advice.append("Hoist constant expressions out of the loop (or pass as scalar args) to eliminate constant-pool memory loads.")
    if audit.get("loop_div_sqrt", 0) > 0:
        advice.append("Division/sqrt in loop: keep `fast_math=True` (default) or hoist reciprocals (`inv = 1.0 / d`) outside the loop.")
    if audit.get("loop_reg_copies", 0) > 2:
        advice.append("Moderate register move pressure: simplify temporary expressions or split overly wide intermediate live ranges.")
    if audit.get("loop_domain_crossings", 0) > 0:
        advice.append("Float/int vector domain crossing inside loop: avoid mixing integer bit-ops with float arithmetic in the inner loop when possible.")
    prof = audit.get("static_profile", "")
    if prof == "Compute-Bound":
        advice.append("Compute-bound kernel: call with `parallel='auto'` or run `kern.autotune(...)` for near-linear multi-core scaling.")
    elif prof == "Memory-Bound":
        advice.append("Memory-bandwidth-bound kernel: fuse adjacent passes into one `@kproof.kernel`.")
    if not advice:
        advice.append("Clean inner loop (0 spills, 0 domain crossings) — ready for peak AVX-512/AVX2 throughput.")
    return advice


def _render_kernel_html(
    name: str,
    *,
    kind: str,
    features: Sequence[str],
    returns: str,
    code_bytes: Any,
    compile_ms: float,
    termination: str,
    audit: Dict[str, Any],
    extra: str = "",
) -> str:
    esc = html.escape
    feats = ", ".join(features) if features else "scalar"
    prof = audit.get("static_profile", "N/A")
    advice_items = "".join(f"<li>{esc(a)}</li>" for a in (audit.get("advice") or []))
    advice_html = f"<ul style='margin:4px 0 0 18px;padding:0'>{advice_items}</ul>" if advice_items else ""
    extra_html = f"<div style='margin-top:4px;color:#555'>{esc(extra)}</div>" if extra else ""
    return (
        "<div style='border:1px solid #d0d7de;border-radius:6px;padding:10px 12px;"
        "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;max-width:720px'>"
        f"<div style='font-weight:700;margin-bottom:4px'>kproof {esc(kind)}: <code>{esc(name)}</code></div>"
        f"<div><b>ISA:</b> {esc(feats)} &nbsp;|&nbsp; <b>Returns:</b> {esc(returns)} &nbsp;|&nbsp; "
        f"<b>Code:</b> {esc(str(code_bytes))}B &nbsp;|&nbsp; <b>Compile+Verify:</b> {compile_ms:.2f} ms</div>"
        f"<div><b>Proof:</b> {esc(termination)} &nbsp;|&nbsp; <b>Profile:</b> {esc(str(prof))}</div>"
        f"{extra_html}{advice_html}</div>"
    )




def _strip_kp_comments(src: str) -> str:
    """Linear O(N), non-backtracking comment stripper for `.kp` source (`/* ... */`, `// ...`, `# ...`).
    Replaces block comments with spaces (preserving newlines) so adjacent tokens can never glue together."""
    out: List[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            out.append(" ")
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    break
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "#":
            i += 1
            while i < n and src[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_KP_DTYPE_TO_NP: Dict[str, Any] = {
    "u8": np.uint8,
    "u32": np.uint32,
    "f32": np.float32,
    "f64": np.float64,
}
_KP_DTYPE_SIZE: Dict[str, int] = {"u8": 1, "u32": 4, "f32": 4, "f64": 8}
_KP_DTYPE_CODE: Dict[str, int] = {"f32": 1, "u32": 2, "f64": 3, "u8": 4}
_NP_DTYPE_OBJECTS: Dict[str, np.dtype] = {
    "f32": np.dtype(np.float32),
    "u32": np.dtype(np.uint32),
    "f64": np.dtype(np.float64),
    "u8": np.dtype(np.uint8),
}


def _normalize_reduce_op(raw: Optional[str]) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    if raw in ("sum", "sum_f32", "sum_f64", "sum_u64"):
        return "sum"
    if raw in ("min", "min_f32", "min_f64", "min_u64"):
        return "min"
    if raw in ("max", "max_f32", "max_f64", "max_u64"):
        return "max"
    return None


def _check_ptr_dtype(
    fname: str,
    arr: np.ndarray,
    elem_sz: int,
    expected_dt: Optional[str],
) -> None:
    """Validate native real numeric dtype and enforce exact DSL dtype kind when known (`f32`/`u32`/`f64`/`u8`)."""
    dt = arr.dtype
    if not dt.isnative or dt.kind not in ("f", "u", "i") or (dt.kind == "f" and arr.itemsize not in (4, 8)):
        raise PreconditionError(
            f"Argument '{fname}' has unsupported dtype {dt!r} (must be native-endian numeric float32/float64/int/uint) -- "
            f"fix: pass `{fname}.astype(np.float32)` (or native uint8/uint32/float64)"
        )
    if expected_dt is not None:
        want_dt = _NP_DTYPE_OBJECTS.get(expected_dt)
        if want_dt is not None and dt != want_dt:
            extra = " (NumPy defaults to float64)" if dt == np.float64 and expected_dt == "f32" else ""
            raise PreconditionError(
                f"Argument '{fname}' has dtype {dt}, contract requires {want_dt}{extra} -- "
                f"fix: pass `{fname}.astype(np.{want_dt.name})`"
            )
        return
    if arr.itemsize != elem_sz:
        fix = (
            f"{fname}.astype(np.float32)"
            if elem_sz == 4 and dt == np.float64
            else f"{fname}.astype(np.float64)"
            if elem_sz == 8
            else f"{fname}.astype(np.uint8)"
            if elem_sz == 1
            else f"{fname}.astype(np.float32) / np.uint32"
        )
        extra = " (NumPy defaults to float64)" if dt == np.float64 and elem_sz == 4 else ""
        raise PreconditionError(
            f"Argument '{fname}' has itemsize {arr.itemsize}B ({dt}), contract requires {elem_sz}B{extra} -- "
            f"fix: pass `{fix}`"
        )


def _extract_dsl_meta_from_source(
    kproof_source: Optional[str],
    *,
    lib: Optional[ctypes.CDLL] = None,
) -> Optional[Dict[str, Any]]:
    """Extract authoritative AST-derived kernel metadata from `.kp` source via `kproof-lang` in Rust."""
    if not kproof_source:
        return None
    try:
        use_lib = lib if lib is not None else _get_lib()[0]
        if not hasattr(use_lib, "kproof_extract_kproof_meta_json"):
            return None
        raw = use_lib.kproof_extract_kproof_meta_json(kproof_source.encode("utf-8"))
        if not raw:
            return None
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _detect_pure_reduce_op(
    kproof_source: Optional[str],
    ptr_fields: Sequence[Dict[str, Any]],
    returns: str,
) -> Optional[str]:
    """Authoritative AST-backed detection of pure shift-invariant read-only associative reductions (`sum`/`min`/`max`)."""
    if returns not in ("f32", "u64") or not kproof_source or not ptr_fields:
        return None
    if not all(f.get("perm") == "ro" for f in ptr_fields):
        return None
    meta = _extract_dsl_meta_from_source(kproof_source)
    if not meta:
        return None
    op = _normalize_reduce_op(meta.get("reduce_op"))
    rlp = meta.get("reduce_len_param")
    if op is None or not isinstance(rlp, str):
        return None
    if not any(f.get("len_param") == rlp for f in ptr_fields):
        return None
    return op


def _detect_pure_compact(
    kproof_source: Optional[str],
    ptr_fields: Sequence[Dict[str, Any]],
    returns: str,
    returns_f64_bits: bool,
) -> Tuple[str, ...]:
    """Authoritative AST-backed detection of pure shift-invariant single-emit stream compaction kernels."""
    if returns != "u64" or returns_f64_bits or not kproof_source or not ptr_fields:
        return ()
    rw_names = {f["name"] for f in ptr_fields if f.get("perm") == "rw"}
    if not rw_names:
        return ()
    meta = _extract_dsl_meta_from_source(kproof_source)
    if not meta:
        return ()
    c_ptrs = meta.get("compact_ptrs") or []
    clp = meta.get("compact_len_param")
    if not isinstance(c_ptrs, list) or not c_ptrs or not isinstance(clp, str):
        return ()
    if not all(isinstance(n, str) and n in rw_names for n in c_ptrs):
        return ()
    if not all(f.get("len_param") == clp for f in ptr_fields if f.get("perm") == "rw"):
        return ()
    return tuple(c_ptrs)


def _extract_kp_ptr_dtypes(
    kproof_source: Optional[str],
    ptr_fields: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    """Extract validated pointer element dtypes (`u8`, `u32`, `f32`, `f64`) via the Rust `.kp` parser."""
    out: Dict[str, str] = {}
    if not kproof_source or not ptr_fields:
        return out
    meta = _extract_dsl_meta_from_source(kproof_source)
    if not meta:
        return out
    raw_dts = meta.get("ptr_dtypes")
    if not isinstance(raw_dts, dict):
        return out
    by_name = {f["name"]: int(f.get("elem_size", 4)) for f in ptr_fields}
    for pname, dts in raw_dts.items():
        if isinstance(pname, str) and isinstance(dts, str) and pname in by_name:
            if _KP_DTYPE_SIZE.get(dts) == by_name[pname]:
                out[pname] = dts
    return out


def _detect_pure_elementwise_param(
    kproof_source: Optional[str],
    ptr_fields: Sequence[Dict[str, Any]],
    u64_fields: Sequence[Dict[str, Any]],
    returns: str,
) -> Optional[str]:
    """Authoritative AST-backed detection of pure shift-invariant single-loop `void` kernels safe to chunk on `P`."""
    if returns != "void" or not kproof_source or not ptr_fields or not u64_fields:
        return None
    meta = _extract_dsl_meta_from_source(kproof_source)
    if not meta or meta.get("void_parallel_forbidden"):
        return None
    ap = meta.get("auto_parallel_void_param")
    if not isinstance(ap, str):
        return None
    u64_names = {f["name"] for f in u64_fields}
    rw_lens = {f.get("len_param", "") for f in ptr_fields if f.get("perm") == "rw"}
    if ap in u64_names and rw_lens == {ap}:
        return ap
    return None


def _compare_scalar_parity(
    label: str,
    got: Any,
    ref: Any,
    atol: float,
    rtol: float,
    *,
    equal_nan: bool = False,
) -> Tuple[float, float]:
    """Fail-closed scalar parity comparison handling NaN, Inf, exact integers, and finite tolerances."""
    if isinstance(got, (int, np.integer)) and isinstance(ref, (int, np.integer)):
        ig, ir = int(got), int(ref)
        ea_i = abs(ig - ir)
        lim = atol + rtol * abs(ir)
        if not (ea_i <= lim):
            raise AssertionError(f"{label}: return mismatch got={ig} want={ir} (abs={ea_i})")
        ea_f = float(ea_i)
        return ea_f, ea_f / max(abs(float(ir)), 1e-12)
    gv = float(got)
    rv = float(ref)
    if math.isnan(gv) or math.isnan(rv):
        if equal_nan and math.isnan(gv) and math.isnan(rv):
            return 0.0, 0.0
        raise AssertionError(f"{label}: return NaN mismatch got={got!r} want={ref!r}")
    if math.isinf(gv) or math.isinf(rv):
        if gv == rv:
            return 0.0, 0.0
        raise AssertionError(f"{label}: return Inf mismatch got={got!r} want={ref!r}")
    ea = abs(gv - rv)
    lim = atol + rtol * abs(rv)
    if not (ea <= lim):
        raise AssertionError(f"{label}: return mismatch got={got} want={ref} (abs={ea:.3e})")
    return ea, ea / max(abs(rv), 1e-12)


def _compare_array_parity(
    label: str,
    ak: np.ndarray,
    ar: np.ndarray,
    atol: float,
    rtol: float,
    *,
    equal_nan: bool = False,
) -> Tuple[float, float]:
    """Fail-closed array parity comparison handling NaN, Inf, exact integer equality, and finite tolerances."""
    if ak.shape != ar.shape:
        raise AssertionError(f"{label}: shape mismatch got={ak.shape} want={ar.shape}")
    if ak.size == 0:
        return 0.0, 0.0
    if ak.dtype.kind in ("i", "u") and ar.dtype.kind in ("i", "u") and atol == 0.0 and rtol == 0.0:
        if not np.array_equal(ak, ar):
            bad = np.flatnonzero(ak.ravel() != ar.ravel())
            i0 = int(bad[0])
            raise AssertionError(
                f"{label}: exact integer mismatch at flat index {i0} (got={ak.flat[i0]!r}, want={ar.flat[i0]!r})"
            )
        return 0.0, 0.0
    a = ak.astype(np.float64, copy=False)
    b = ar.astype(np.float64, copy=False)
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    bad_nan = (a_nan ^ b_nan) if equal_nan else (a_nan | b_nan)
    if np.any(bad_nan):
        i0 = int(np.flatnonzero(bad_nan)[0])
        cnt = int(np.count_nonzero(bad_nan))
        raise AssertionError(
            f"{label}: NaN mismatch at flat index {i0} (got={a.flat[i0]!r}, want={b.flat[i0]!r}, count={cnt})"
        )
    a_inf = np.isinf(a)
    b_inf = np.isinf(b)
    bad_inf = (a_inf | b_inf) & (a != b)
    if np.any(bad_inf):
        i0 = int(np.flatnonzero(bad_inf)[0])
        raise AssertionError(
            f"{label}: Inf mismatch at flat index {i0} (got={a.flat[i0]!r}, want={b.flat[i0]!r})"
        )
    fin = ~(a_nan | b_nan | a_inf | b_inf)
    if not np.any(fin):
        return 0.0, 0.0
    af = a[fin]
    bf = b[fin]
    diff = np.abs(af - bf)
    lim = atol + rtol * np.abs(bf)
    if np.any(~(diff <= lim)):
        mx = float(np.max(diff))
        raise AssertionError(f"{label}: mismatch max_abs={mx:.3e}")
    mx_abs = float(np.max(diff))
    denom = np.maximum(np.abs(bf), 1e-12)
    mx_rel = float(np.max(diff / denom))
    return mx_abs, mx_rel
