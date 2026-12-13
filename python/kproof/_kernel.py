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
    EXEC_FLAG_FLUSH_DENORMALS,
    EXEC_FLAG_STRICT_UNTRUSTED,
    KernelCertificate,
    KproofError,
    PreconditionError,
    VerificationError,
    _FastKernelBase,
    _KPROOF_EXT,
    _KproofBatchJob,
    _KproofBufferDesc,
    _KproofExecOpts,
    _MAX_NATIVE_PAR_PTRS,
    _active_pool_workers,
    _get_thread_pool,
    _last_err,
    _validate_parallel_arg,
    _validate_size_int,
)
from ._marshal import (
    _KP_DTYPE_SIZE,
    _KP_DTYPE_TO_NP,
    _NP_DTYPE_OBJECTS,
    _alloc_aligned_1d,
    _auto_workers,
    _check_max_work_iters,
    _check_ptr_dtype,
    _clone_array_aligned,
    _compare_array_parity,
    _compare_scalar_parity,
    _estimate_work_iters,
    _render_kernel_html,
    _unwrap_ndarray,
    _working_set_bucket,
)
from ._kernel_meta import _VerifiedKernelMetaMixin


def _coerce_float_scalar(raw_f: Any, fname: str) -> float:
    """Convert a float scalar argument with strict C-ext/Python parity (`F-006`).

    Rejects `str`, `bytes`, `bytearray`, and non-real objects with `PreconditionError`
    while propagating exceptions raised by custom `__float__` hooks identically on both paths.
    """
    if type(raw_f) is float:
        return raw_f
    if isinstance(raw_f, (str, bytes, bytearray)):
        raise PreconditionError(
            f"Scalar argument '{fname}' must be a real number, not {type(raw_f).__name__}"
        )
    try:
        return float(raw_f)
    except TypeError as exc:
        raise PreconditionError(
            f"Scalar argument '{fname}' must be a real number, got {type(raw_f).__name__}"
        ) from exc


class VerifiedKernel(_VerifiedKernelMetaMixin, _FastKernelBase):
    """Zero-copy, statically verified native AVX-512 / AVX2 micro-kernel handle."""

    def _bind_and_validate(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any], *, allow_copy: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, int], Dict[str, float]]:
        if not isinstance(allow_copy, bool):
            raise PreconditionError(f"allow_copy must be a bool, got {type(allow_copy).__name__}")
        if not self._reg:
            raise KproofError("VerifiedKernel has been closed")

        bound: Dict[str, Any] = {}
        if args:
            non_auto_len = [
                f["name"]
                for f in self._ordered_fields
                if not (
                    f["kind"] == "u64"
                    and f["name"] not in self._f64_scalar_names
                    and f["name"] in self._len_param_arrays
                )
            ]
            if len(args) == len(self._ordered_fields):
                target_order = self._param_order
            elif len(args) + len(kwargs) <= len(self._ordered_fields):
                use_skip = False
                if len(args) <= len(non_auto_len):
                    first_u64_idx = next(
                        (
                            i
                            for i, f in enumerate(self._ordered_fields)
                            if f["kind"] == "u64"
                            and f["name"] not in self._f64_scalar_names
                            and f["name"] in self._len_param_arrays
                        ),
                        None,
                    )
                    if len(args) == len(non_auto_len) and (
                        not any(k in non_auto_len for k in kwargs)
                        or first_u64_idx is None
                        or first_u64_idx >= len(args)
                        or not isinstance(args[first_u64_idx], (int, np.integer))
                    ):
                        use_skip = True
                    elif (
                        first_u64_idx is not None
                        and first_u64_idx < len(args)
                        and isinstance(args[first_u64_idx], (float, np.ndarray))
                    ):
                        use_skip = True
                target_order = non_auto_len if use_skip else self._param_order
            else:
                raise TypeError(
                    f"{self.name}() takes at most {len(self._ordered_fields)} arguments ({len(args)} positional given)"
                )
            for fname, val in zip(target_order, args):
                bound[fname] = val

        for k, v in kwargs.items():
            if k not in self._fields_by_name:
                raise TypeError(f"{self.name}() got unexpected keyword argument {k!r}")
            if k in bound:
                raise TypeError(f"{self.name}() got multiple values for argument {k!r}")
            bound[k] = v

        # Convert all user-supplied float scalars FIRST so hostile `__float__` hooks cannot
        # mutate NumPy array `.flags` / `.size` or close handles after buffer validation!
        flt_vals: Dict[str, float] = {}
        for f in self._f32_fields:
            fname = f["name"]
            if fname in bound:
                flt_vals[fname] = _coerce_float_scalar(bound[fname], fname)
        for f in self._f64_fields:
            fname = f["name"]
            if fname in bound:
                flt_vals[fname] = _coerce_float_scalar(bound[fname], fname)

        for lp, arr_names in self._len_param_arrays.items():
            if lp not in bound:
                inferred = None
                first_an = None
                for an in arr_names:
                    arr = bound.get(an)
                    if arr is not None:
                        uarr = _unwrap_ndarray(arr, an)
                        if uarr.ndim == 0:
                            raise PreconditionError(
                                f"Argument '{an}' must be at least 1-D (got 0-D scalar ndarray)"
                            )
                        sz = int(uarr.size)
                        if inferred is None:
                            inferred = sz
                            first_an = an
                        elif sz != inferred:
                            raise PreconditionError(
                                f"Mismatched buffer lengths for inferred length '{lp}': "
                                f"'{first_an}' has {inferred} elements, '{an}' has {sz} elements -- "
                                f"pass `{lp}=...` explicitly if partial length is intended"
                            )
                if inferred is not None:
                    bound[lp] = inferred

        for fn in self._field_names:
            if fn not in bound:
                raise TypeError(f"{self.name}() missing required argument {fn!r}")

        len_vals: Dict[str, int] = {}
        for f in self._u64_fields:
            fname = f["name"]
            raw_v = bound[fname]
            if isinstance(raw_v, (bool, np.bool_)):
                raise PreconditionError(f"Length/scalar '{fname}' must be an integer, not bool")
            try:
                val = int(operator.index(raw_v))
            except TypeError as exc:
                raise PreconditionError(
                    f"Length/scalar '{fname}' must be an integer, got {type(raw_v).__name__}"
                ) from exc
            lo = int(f.get("min_u64", 0))
            hi = int(f.get("max_u64", (1 << 64) - 1))
            if val < lo or val > hi:
                raise PreconditionError(
                    f"Length/scalar '{fname}' = {val} outside verified contract range [{lo}, {hi}]"
                )
            len_vals[fname] = val

        # Validate unwrapped exact `np.ndarray`s AFTER all Python scalar callbacks have finished!
        spans: List[Tuple[int, int]] = []
        ptr_addrs: Dict[str, int] = {}
        for f in self._ptr_fields:
            fname = f["name"]
            arr = _unwrap_ndarray(bound[fname], fname)
            # Pin unwrapped ndarray view in `bound` across the entire native FFI call so
            # resizable buffer-protocol objects (`bytearray` / custom views) stay pinned (`B1`).
            bound[fname] = arr
            if arr.ndim == 0:
                raise PreconditionError(
                    f"Argument '{fname}' must be at least 1-D (got 0-D scalar ndarray)"
                )
            elem_sz = int(f["elem_size"])
            _check_ptr_dtype(fname, arr, elem_sz, self._strict_ptr_dtypes.get(fname))
            is_rw = f["perm"] == "rw"
            if is_rw and not arr.flags.writeable:
                raise PreconditionError(
                    f"Argument '{fname}' is a read-write output buffer, but NumPy array is read-only -- "
                    f"fix: pass `{fname}.copy()`"
                )
            lp = f.get("len_param", "")
            if lp not in len_vals:
                raise KproofError(f"Buffer '{fname}' missing required length parameter '{lp}'")
            req_elems = len_vals[lp]
            align = int(f.get("align_bytes", 1))
            needs_contig = not arr.flags.c_contiguous
            needs_align = req_elems > 0 and align > 1 and (int(arr.ctypes.data) % align) != 0
            if needs_contig or needs_align:
                if allow_copy:
                    if is_rw:
                        reason = "non-C-contiguous" if needs_contig else f"not {align}-byte aligned"
                        raise PreconditionError(
                            f"Cannot apply allow_copy=True to mutable output argument '{fname}' ({reason}): "
                            f"copying a read-write output would silently discard writes -- pass a C-contiguous "
                            f"{align}-byte-aligned output array."
                        )
                    copied = _alloc_aligned_1d(arr.size, arr.dtype, max(align, 1), zero=False)
                    if arr.size > 0:
                        np.copyto(copied, arr.ravel(order="C"))
                    arr = copied
                    # Keep strong ref in `bound` so GC cannot free `copied` during native execution!
                    bound[fname] = arr
                elif needs_contig:
                    raise PreconditionError(
                        f"Argument '{fname}' (shape={arr.shape}, strides={arr.strides}) must be C-contiguous -- "
                        f"fix: pass `np.ascontiguousarray({fname})` or `allow_copy=True` (read-only inputs only)"
                    )
                else:
                    raise PreconditionError(
                        f"Buffer '{fname}' address 0x{int(arr.ctypes.data):x} is not {align}-byte aligned"
                    )
            if arr.size < req_elems:
                raise PreconditionError(
                    f"Buffer '{fname}' has {arr.size} elements ({arr.size * elem_sz} bytes), "
                    f"fewer than required {req_elems} elements ({req_elems * elem_sz} bytes) for '{lp}'"
                )
            addr = int(arr.ctypes.data)
            if req_elems > 0 and align > 1 and (addr % align) != 0:
                raise PreconditionError(
                    f"Buffer '{fname}' address 0x{addr:x} is not {align}-byte aligned"
                )
            ptr_addrs[fname] = addr
            spans.append((addr, addr + req_elems * elem_sz))

        for idx_a, idx_b in self._disjoint_pairs:
            a0, a1 = spans[idx_a]
            b0, b1 = spans[idx_b]
            if a0 < a1 and b0 < b1 and a0 < b1 and b0 < a1:
                na = self._ptr_fields[idx_a]["name"]
                nb = self._ptr_fields[idx_b]["name"]
                raise PreconditionError(
                    f"Aliasing violation: regions '{na}' [0x{a0:x}..0x{a1:x}) and '{nb}' "
                    f"[0x{b0:x}..0x{b1:x}) overlap, violating contract `disjoint` proof -- "
                    f"fix: pass separate buffers or `{na}.copy()`"
                )

        if self._max_work_iters is not None and self._u64_fields:
            pairs = [
                (uf["name"], int(len_vals[uf["name"]]))
                for uf in self._u64_fields
                if uf["name"] in len_vals
            ]
            _check_max_work_iters(
                pairs,
                self._max_work_iters,
                work_terms=self._work_terms,
                max_loop_depth=self._max_loop_depth,
            )

        return bound, len_vals, ptr_addrs, flt_vals

    def _call_py(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Only consume dispatch kwargs when they do NOT collide with a real kernel parameter name!
        parallel: Union[bool, str] = kwargs.pop("parallel", False) if "parallel" not in self._fields_by_name else False
        workers: Optional[int] = kwargs.pop("workers", None) if "workers" not in self._fields_by_name else None
        reduce: Optional[str] = kwargs.pop("reduce", None) if "reduce" not in self._fields_by_name else None
        allow_copy: bool = kwargs.pop("allow_copy", False) if "allow_copy" not in self._fields_by_name else False
        flush_denormals: bool = kwargs.pop("flush_denormals", False) if "flush_denormals" not in self._fields_by_name else False
        parallel = _validate_parallel_arg(parallel)
        if not isinstance(allow_copy, bool):
            raise PreconditionError(f"allow_copy must be a bool, got {type(allow_copy).__name__}")
        if not isinstance(flush_denormals, bool):
            raise PreconditionError(f"flush_denormals must be a bool, got {type(flush_denormals).__name__}")
        if workers is not None:
            workers = _validate_size_int(workers, "workers", min_val=1, max_val=(1 << 63) - 1, exc_cls=PreconditionError)

        # Legacy standalone fast caller fallback (when using older _kproof_ext without FastCallerBase)
        if not kwargs and not parallel and not allow_copy and not flush_denormals and self._fast_caller is not None:
            res = self._fast_caller(*args)
            if res is not NotImplemented:
                return res

        handle = self._handle
        if not handle:
            raise KproofError("VerifiedKernel has been closed")

        if parallel:
            if flush_denormals:
                raise PreconditionError("flush_denormals=True is currently supported on single-call and run_batch() dispatches")
            eff_reduce = reduce or self._reduce_op
            can_compact = bool(self._compact_ptrs) and eff_reduce is None
            if parallel == "auto":
                eff_split = self._default_split_param(reduce_op=eff_reduce, is_compact=can_compact)
                can_native_split = bool(
                    eff_split
                    and eff_split in self._par_meta
                    and self._par_meta[eff_split][3] <= _MAX_NATIVE_PAR_PTRS
                    and (not can_compact or len(self._compact_ptrs) <= _MAX_NATIVE_PAR_PTRS)
                )
                if (
                    can_native_split
                    and (
                        self._auto_parallel_void_param is not None
                        or eff_reduce is not None
                        or can_compact
                    )
                    and self._u64_fields
                ):
                    _bound_p, len_vals_p, ptr_addrs_p, flt_vals_p = self._bind_and_validate(
                        args, kwargs, allow_copy=allow_copy
                    )
                    if workers is not None:
                        auto_w = workers
                    else:
                        n_elems_p, esz0, total_bytes_p = self._estimate_split_workload(eff_split, len_vals_p)
                        bucket_p = _working_set_bucket(total_bytes_p)
                        tuned_w = self._autotuned_workers_by_bucket.get(bucket_p)
                        if tuned_w is not None:
                            auto_w = min(tuned_w, _active_pool_workers(self._lib))
                        else:
                            profile = self._ensure_static_profile("Balanced")
                            auto_w = _auto_workers(profile, n_elems_p, esz0, total_bytes=total_bytes_p, lib=self._lib)
                    if auto_w > 1:
                        return self._run_parallel_validated(
                            _bound_p,
                            len_vals_p,
                            ptr_addrs_p,
                            flt_vals_p,
                            workers=auto_w,
                            split_param=eff_split,
                            reduce=eff_reduce,
                            compact=can_compact,
                        )
                    ctx_st, uses_tls = self._acquire_ctx()
                    try:
                        _ctx_buf, ctx_addr, u64_out, f32_out, writers, *_ = ctx_st
                        for fname, kind, slot in writers:
                            if kind == "ptr":
                                slot.value = ptr_addrs_p[fname]
                            elif kind == "u64":
                                slot.value = len_vals_p[fname]
                            else:
                                slot.value = flt_vals_p[fname]
                        bufs_p, n_bufs_p = self._make_buf_descs_from_bound(_bound_p, ptr_addrs_p)
                        raw_auto = self._invoke_native_ctx(ctx_addr, u64_out, f32_out, bufs_p, n_bufs_p)
                        if eff_reduce in ("sum_f64", "min_f64", "max_f64") and isinstance(raw_auto, int):
                            return float(struct.unpack("<d", struct.pack("<Q", raw_auto))[0])
                        return raw_auto
                    finally:
                        self._release_ctx(uses_tls)
            else:
                return self.run_parallel(
                    *args,
                    workers=workers,
                    reduce=eff_reduce,
                    compact=can_compact,
                    allow_copy=allow_copy,
                    **kwargs,
                )

        # Fast positional path: convert ALL Python scalars into plain locals BEFORE validating arrays
        # or touching `_tls`, so re-entrant `__index__` / `__float__` callbacks can never corrupt ctx_buf!
        if not kwargs and not allow_copy and len(args) == len(self._ordered_fields):
            # Materialize all u64 & float scalars into plain locals first (in declared signature order!)
            local_lens: Dict[int, int] = {}
            local_flts: List[float] = []
            for pos, f in enumerate(self._ordered_fields):
                kind = f["kind"]
                if kind == "u64":
                    fname = f["name"]
                    if fname in self._f64_scalar_names:
                        local_flts.append(_coerce_float_scalar(args[pos], fname))
                    else:
                        raw_v = args[pos]
                        if isinstance(raw_v, (bool, np.bool_)):
                            raise PreconditionError(f"Length/scalar '{fname}' must be an integer, not bool")
                        try:
                            val = int(operator.index(raw_v))
                        except TypeError as exc:
                            raise PreconditionError(
                                f"Length/scalar '{fname}' must be an integer, got {type(raw_v).__name__}"
                            ) from exc
                        lo = int(f.get("min_u64", 0))
                        hi = int(f.get("max_u64", (1 << 64) - 1))
                        if val < lo or val > hi:
                            raise PreconditionError(
                                f"Length/scalar '{fname}' = {val} outside verified contract range [{lo}, {hi}]"
                            )
                        local_lens[pos] = val
                elif kind == "f32":
                    local_flts.append(_coerce_float_scalar(args[pos], f["name"]))

            if self._max_work_iters is not None and local_lens:
                pairs = [
                    (self._ordered_fields[p]["name"], int(lv))
                    for p, lv in local_lens.items()
                ]
                _check_max_work_iters(
                    pairs,
                    self._max_work_iters,
                    work_terms=self._work_terms,
                    max_loop_depth=self._max_loop_depth,
                )

            # Validate unwrapped exact `np.ndarray`s with zero user callbacks remaining
            local_arrs: List[np.ndarray] = []
            local_addrs: List[int] = []
            local_s0: List[int] = []
            local_s1: List[int] = []
            for f in self._ptr_fields:
                fname = f["name"]
                pos = self._pos_by_name[fname]
                arr = _unwrap_ndarray(args[pos], fname)
                if arr.ndim == 0:
                    raise PreconditionError(
                        f"Argument '{fname}' must be at least 1-D (got 0-D scalar ndarray)"
                    )
                flags = arr.flags
                if not flags.c_contiguous:
                    raise PreconditionError(
                        f"Argument '{fname}' (shape={arr.shape}) must be C-contiguous -- fix: pass `np.ascontiguousarray({fname})`"
                    )
                elem_sz = int(f["elem_size"])
                _check_ptr_dtype(fname, arr, elem_sz, self._strict_ptr_dtypes.get(fname))
                if f["perm"] == "rw" and not flags.writeable:
                    raise PreconditionError(
                        f"Argument '{fname}' is read-write but NumPy array is read-only -- fix: pass `{fname}.copy()`"
                    )
                lp_pos = self._pos_by_name.get(f.get("len_param", ""), -1)
                if lp_pos < 0 or lp_pos not in local_lens:
                    raise KproofError(f"Buffer '{fname}' missing required length parameter index")
                req_elems = local_lens[lp_pos]
                if arr.size < req_elems:
                    raise PreconditionError(
                        f"Buffer '{fname}' has {arr.size} elements ({arr.size * elem_sz} bytes), "
                        f"fewer than required {req_elems} elements ({req_elems * elem_sz} bytes)"
                    )
                addr = int(arr.ctypes.data)
                align = int(f.get("align_bytes", 1))
                if req_elems > 0 and align > 1 and (addr % align) != 0:
                    raise PreconditionError(f"Buffer '{fname}' address 0x{addr:x} is not {align}-byte aligned")
                local_arrs.append(arr)
                local_addrs.append(addr)
                local_s0.append(addr)
                local_s1.append(addr + req_elems * elem_sz)
            for idx_a, idx_b in self._disjoint_pairs:
                a0 = local_s0[idx_a]
                a1 = local_s1[idx_a]
                b0 = local_s0[idx_b]
                b1 = local_s1[idx_b]
                if a0 < a1 and b0 < b1 and a0 < b1 and b0 < a1:
                    na = self._ptr_fields[idx_a]["name"]
                    nb = self._ptr_fields[idx_b]["name"]
                    raise PreconditionError(
                        f"Aliasing violation: regions '{na}' and '{nb}' overlap -- fix: pass separate buffers or `{na}.copy()`"
                    )

            ctx_st, uses_tls = self._acquire_ctx()
            try:
                _ctx_buf, ctx_addr, u64_out, f32_out, _writers, fast_len_specs, fast_ptr_specs, fast_f32_specs = ctx_st
                for idx, _fname, _lo, _hi, slot in fast_len_specs:
                    slot.value = local_lens[idx]
                for p_ord, _idx, _fname, _elem_sz, _is_rw, _lp_idx, _align, slot in fast_ptr_specs:
                    slot.value = local_addrs[p_ord]
                for fi, (_idx, _is_f64, slot) in enumerate(fast_f32_specs):
                    slot.value = local_flts[fi]
                bufs_loc, n_bufs_loc = self._make_buf_descs_from_arrays(local_arrs, local_addrs)
                return self._invoke_native_ctx(
                    ctx_addr, u64_out, f32_out, bufs_loc, n_bufs_loc, flush_denormals=flush_denormals
                )
            finally:
                self._release_ctx(uses_tls)

        _bound, len_vals, ptr_addrs, flt_vals = self._bind_and_validate(
            args, kwargs, allow_copy=allow_copy
        )
        ctx_st, uses_tls = self._acquire_ctx()
        try:
            _ctx_buf, ctx_addr, u64_out, f32_out, writers, *_ = ctx_st
            for fname, kind, slot in writers:
                if kind == "ptr":
                    slot.value = ptr_addrs[fname]
                elif kind == "u64":
                    slot.value = len_vals[fname]
                else:
                    slot.value = flt_vals[fname]
            bufs_b, n_bufs_b = self._make_buf_descs_from_bound(_bound, ptr_addrs)
            return self._invoke_native_ctx(
                ctx_addr, u64_out, f32_out, bufs_b, n_bufs_b, flush_denormals=flush_denormals
            )
        finally:
            self._release_ctx(uses_tls)

    def _make_buf_descs_from_bound(
        self, bound: Dict[str, Any], ptr_addrs: Dict[str, int]
    ) -> Tuple[Any, int]:
        n = len(self._ptr_fields)
        if n == 0:
            return None, 0
        arr_t = _KproofBufferDesc * n
        descs = arr_t()
        for i, f in enumerate(self._ptr_fields):
            fname = f["name"]
            arr = bound[fname]
            descs[i] = _KproofBufferDesc(
                ctx_offset=int(f["offset"]),
                ptr=int(ptr_addrs[fname]),
                byte_len=int(arr.nbytes),
                writable=1 if arr.flags.writeable else 0,
                _reserved=0,
            )
        return descs, n

    def _make_buf_descs_from_arrays(
        self, local_arrs: List[np.ndarray], local_addrs: List[int]
    ) -> Tuple[Any, int]:
        n = len(self._ptr_fields)
        if n == 0:
            return None, 0
        arr_t = _KproofBufferDesc * n
        descs = arr_t()
        for i, f in enumerate(self._ptr_fields):
            arr = local_arrs[i]
            descs[i] = _KproofBufferDesc(
                ctx_offset=int(f["offset"]),
                ptr=int(local_addrs[i]),
                byte_len=int(arr.nbytes),
                writable=1 if arr.flags.writeable else 0,
                _reserved=0,
            )
        return descs, n

    def _make_exec_opts(self, *, flush_denormals: bool = False) -> Tuple[Optional[_KproofExecOpts], Any]:
        flags = 0
        if flush_denormals:
            flags |= EXEC_FLAG_FLUSH_DENORMALS
        cap = int(self._max_work_iters) if self._max_work_iters is not None else 0
        if cap > 0:
            flags |= EXEC_FLAG_STRICT_UNTRUSTED
        if flags == 0 and cap == 0:
            return None, None
        opts = _KproofExecOpts(ctypes.sizeof(_KproofExecOpts), flags, cap)
        return opts, ctypes.byref(opts)

    def _invoke_native_ctx(
        self,
        ctx_addr: int,
        u64_out: ctypes.c_uint64,
        f32_out: ctypes.c_float,
        bufs: Any,
        num_bufs: int,
        *,
        flush_denormals: bool = False,
    ) -> Any:
        handle, _reg = self._acquire_native()
        try:
            _opts_keep, opts_ptr = self._make_exec_opts(flush_denormals=flush_denormals)
            if self.returns == "f32":
                rc = self._lib.kproof_call_handle_f32(
                    handle,
                    ctx_addr,
                    self.ctx_bytes,
                    bufs,
                    num_bufs,
                    ctypes.byref(f32_out),
                    opts_ptr,
                )
                if rc != 0:
                    raise (PreconditionError if rc == -4 else KproofError)(_last_err(self._lib))
                return float(f32_out.value)

            rc = self._lib.kproof_call_handle_u64(
                handle,
                ctx_addr,
                self.ctx_bytes,
                bufs,
                num_bufs,
                ctypes.byref(u64_out),
                opts_ptr,
            )
            if rc != 0:
                raise (PreconditionError if rc == -4 else KproofError)(_last_err(self._lib))
            if self.returns == "void":
                return None
            if self._returns_f64_bits:
                return float(struct.unpack("<d", struct.pack("<Q", int(u64_out.value)))[0])
            return int(u64_out.value)
        finally:
            self._release_native()

    def run_batch(
        self,
        jobs: Sequence[Union[Dict[str, Any], Tuple[Any, ...]]],
        *,
        workers: int = 0,
        flush_denormals: bool = False,
        allow_copy: bool = False,
    ) -> None:
        """Dispatch a batch of independent calls to this `void` kernel in ONE single-barrier native `FastPool` wake/join.

        Each item in `jobs` is either a `dict` of keyword arguments or a `tuple` of positional arguments.
        When `workers != 1`, cross-job ReadWrite buffer aliasing is rejected before any native code runs.
        """
        if not hasattr(self._lib, "kproof_call_handle_batch"):
            raise KproofError("Loaded kproof_ffi is missing `kproof_call_handle_batch`; rebuild kproof-ffi")
        if self.returns != "void":
            raise PreconditionError(f"run_batch requires a 'void' kernel, got {self.returns!r}")
        if not isinstance(flush_denormals, bool):
            raise PreconditionError(f"flush_denormals must be a bool, got {type(flush_denormals).__name__}")
        if self._closing or not self._handle:
            raise KproofError("VerifiedKernel has been closed")
        n_jobs = len(jobs)
        if n_jobs == 0:
            return
        if n_jobs > 1024:
            raise PreconditionError(f"run_batch supports at most 1024 jobs per dispatch (got {n_jobs})")
        workers_i = _validate_size_int(workers, "workers", min_val=0, max_val=(1 << 63) - 1, exc_cls=PreconditionError)

        # Keep strong references to all validated arrays, buffer descriptors, and ctx buffers across FFI!
        keepalive: List[Any] = []
        c_jobs = (_KproofBatchJob * n_jobs)()
        _opts_keep, opts_ptr = self._make_exec_opts(flush_denormals=flush_denormals)
        handle, _reg = self._acquire_native()
        try:
            batch_total_work = 0
            for ji, job in enumerate(jobs):
                if isinstance(job, dict):
                    j_args: Tuple[Any, ...] = ()
                    j_kwargs: Dict[str, Any] = job
                elif isinstance(job, (tuple, list)):
                    j_args = tuple(job)
                    j_kwargs = {}
                else:
                    raise TypeError(f"run_batch job[{ji}] must be a dict or tuple, got {type(job).__name__}")
                bound, len_vals, ptr_addrs, flt_vals = self._bind_and_validate(j_args, j_kwargs, allow_copy=allow_copy)
                if self._max_work_iters is not None and self._u64_fields:
                    j_pairs = [
                        (uf["name"], int(len_vals[uf["name"]]))
                        for uf in self._u64_fields
                        if uf["name"] in len_vals
                    ]
                    batch_total_work += _estimate_work_iters(
                        j_pairs,
                        work_terms=self._work_terms,
                        max_loop_depth=self._max_loop_depth,
                    )
                    if batch_total_work > self._max_work_iters:
                        raise PreconditionError(
                            f"run_batch cumulative work ({batch_total_work:,} across {ji + 1} jobs) "
                            f"exceeds untrusted max_work_iters cap ({self._max_work_iters:,})"
                        )
                keepalive.append(bound)
                bufs_j, n_bufs_j = self._make_buf_descs_from_bound(bound, ptr_addrs)
                keepalive.append(bufs_j)
                ctx_buf = (ctypes.c_ubyte * max(self.ctx_bytes, 8))()
                ctx_addr = ctypes.addressof(ctx_buf)
                keepalive.append(ctx_buf)
                for f in self.fields:
                    fname = f["name"]
                    off = int(f["offset"])
                    kind = f["kind"]
                    if kind == "ptr":
                        ctypes.c_uint64.from_address(ctx_addr + off).value = ptr_addrs[fname]
                    elif kind == "u64":
                        if fname in self._f64_scalar_names:
                            ctypes.c_double.from_address(ctx_addr + off).value = flt_vals[fname]
                        else:
                            ctypes.c_uint64.from_address(ctx_addr + off).value = len_vals[fname]
                    elif kind == "f32":
                        ctypes.c_float.from_address(ctx_addr + off).value = flt_vals[fname]
                c_jobs[ji] = _KproofBatchJob(
                    handle=handle,
                    base_ctx=ctx_addr,
                    ctx_bytes=self.ctx_bytes,
                    bufs=bufs_j,
                    num_bufs=n_bufs_j,
                    len_field_offset=0,
                    total_len=0,
                    min_chunk=0,
                    ptr_field_offsets=None,
                    ptr_elem_sizes=None,
                    num_split_ptrs=0,
                )
            if self._closing or not self._handle:
                raise KproofError("VerifiedKernel has been closed")
            rc = int(self._lib.kproof_call_handle_batch(c_jobs, n_jobs, workers_i, opts_ptr))
            if rc != 0:
                raise PreconditionError(_last_err(self._lib))
        finally:
            self._release_native()

    def run_parallel(
        self,
        *args: Any,
        workers: Optional[int] = None,
        split_param: Optional[str] = None,
        min_chunk: int = 4096,
        reduce: Optional[str] = None,
        compact: Union[bool, Sequence[str]] = False,
        trust_void_elementwise: bool = False,
        allow_copy: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Execute an elementwise `void` kernel, an associative reduction (`sum`/`min`/`max` over
        `f32`, `f64`, or `u64`), OR a zero-allocation 2-phase stream compaction (`emit` returning
        `u64`) across multiple CPU cores using `kproof-ffi`'s native Rust `FastPool` (no GIL!).
        """
        _bound, len_vals, ptr_addrs, flt_vals = self._bind_and_validate(
            args, kwargs, allow_copy=allow_copy
        )
        return self._run_parallel_validated(
            _bound,
            len_vals,
            ptr_addrs,
            flt_vals,
            workers=workers,
            split_param=split_param,
            min_chunk=min_chunk,
            reduce=reduce,
            compact=compact,
            trust_void_elementwise=trust_void_elementwise,
        )

    def _run_parallel_validated(
        self,
        bound: Dict[str, Any],
        len_vals: Dict[str, int],
        ptr_addrs: Dict[str, int],
        flt_vals: Dict[str, float],
        *,
        workers: Optional[int] = None,
        split_param: Optional[str] = None,
        min_chunk: int = 4096,
        reduce: Optional[str] = None,
        compact: Union[bool, Sequence[str]] = False,
        trust_void_elementwise: bool = False,
    ) -> Any:
        eff_reduce = reduce or self._reduce_op
        compact_names: Tuple[str, ...] = ()
        if compact is True:
            compact_names = self._compact_ptrs or tuple(
                f["name"] for f in self._ptr_fields if f.get("perm") == "rw"
            )
        elif compact:
            compact_names = tuple(compact)
        elif self._compact_ptrs and eff_reduce is None:
            compact_names = self._compact_ptrs

        if eff_reduce is not None and compact_names:
            raise PreconditionError("`run_parallel` cannot combine `reduce=...` and `compact=...`")

        if self.returns == "void" and (
            self._void_parallel_proven_unsafe
            or (self._void_parallel_forbidden and not trust_void_elementwise)
        ):
            raise PreconditionError(
                f"Kernel '{self.name}' cannot be safely chunked in parallel (loop-carried state, "
                f"multi-loop dependency, or non-elementwise indexing); call serially or with `parallel='auto'`"
            )
        if self.returns != "void" and eff_reduce is None and not compact_names:
            raise KproofError(
                "`run_parallel` supports `void` elementwise kernels, associative reductions "
                "(pass `reduce='sum'|'min'|'max'`), or stream compaction kernels (pass `compact=True`)"
            )
        reduce_code: Optional[int] = None
        explicit_f64_reduce = False
        if self.returns != "void" and not compact_names:
            op_map = {"sum": 0, "min": 1, "max": 2}
            typed_map = {
                "sum_f32": (0, "f32", False),
                "min_f32": (1, "f32", False),
                "max_f32": (2, "f32", False),
                "sum_f64": (3, "u64", True),
                "min_f64": (4, "u64", True),
                "max_f64": (5, "u64", True),
                "sum_u64": (6, "u64", False),
                "min_u64": (7, "u64", False),
                "max_u64": (8, "u64", False),
            }
            if eff_reduce in op_map:
                base_code = 0 if self.returns == "f32" else (3 if self._returns_f64_bits else 6)
                reduce_code = base_code + op_map[eff_reduce]
            elif eff_reduce in typed_map:
                rc_code, req_ret, is_f64 = typed_map[eff_reduce]
                if self.returns != req_ret:
                    raise PreconditionError(
                        f"reduce={eff_reduce!r} requires a kernel returning {req_ret!r}, "
                        f"but '{self.name}' returns {self.returns!r}"
                    )
                reduce_code = rc_code
                explicit_f64_reduce = is_f64
            else:
                raise PreconditionError(
                    f"Unsupported reduce={eff_reduce!r}; expected 'sum', 'min', 'max', "
                    f"or typed variants ('sum_f64'|'min_f64'|'max_f64'|'sum_f32'|'min_f32'|'max_f32'|'sum_u64'|'min_u64'|'max_u64')"
                )

        if not self._u64_fields:
            raise KproofError("`run_parallel` requires at least one `len` parameter")
        lp = split_param or self._default_split_param(reduce_op=eff_reduce, is_compact=bool(compact_names))
        if lp not in self._par_meta:
            raise PreconditionError(f"Unknown split_param {lp!r} for kernel '{self.name}'")
        total = len_vals[lp]
        min_chunk_i = _validate_size_int(min_chunk, "min_chunk", min_val=0, max_val=(1 << 63) - 1, exc_cls=PreconditionError)
        if workers is not None:
            n_workers = _validate_size_int(workers, "workers", min_val=1, max_val=(1 << 63) - 1, exc_cls=PreconditionError)
        else:
            n_workers = _active_pool_workers(self._lib)
        len_off, c_offs, c_eszs, n_ptrs = self._par_meta[lp]
        if n_ptrs > _MAX_NATIVE_PAR_PTRS and n_workers > 1:
            raise PreconditionError(
                f"run_parallel supports at most {_MAX_NATIVE_PAR_PTRS} split pointer parameters, "
                f"but kernel '{self.name}' has {n_ptrs} on '{lp}'; call serially or with `parallel='auto'`"
            )
        if compact_names and len(compact_names) > _MAX_NATIVE_PAR_PTRS and n_workers > 1:
            raise PreconditionError(
                f"run_parallel compact supports at most {_MAX_NATIVE_PAR_PTRS} output pointers, got {len(compact_names)}"
            )
        bufs_par, n_bufs_par = self._make_buf_descs_from_bound(bound, ptr_addrs)
        if n_workers <= 1 or total < min_chunk_i * 2:
            ctx_st, uses_tls = self._acquire_ctx()
            try:
                _ctx_buf, ctx_addr, u64_out, f32_out, writers, *_ = ctx_st
                for fname, kind, slot in writers:
                    if kind == "ptr":
                        slot.value = ptr_addrs[fname]
                    elif kind == "u64":
                        slot.value = len_vals[fname]
                    else:
                        slot.value = flt_vals[fname]
                raw_single = self._invoke_native_ctx(ctx_addr, u64_out, f32_out, bufs_par, n_bufs_par)
                if explicit_f64_reduce and isinstance(raw_single, int):
                    return float(struct.unpack("<d", struct.pack("<Q", raw_single))[0])
                return raw_single
            finally:
                self._release_ctx(uses_tls)

        ctx_st, uses_tls = self._acquire_ctx()
        try:
            _ctx_buf, ctx_addr, u64_out, _f32_out, writers, *_ = ctx_st
            for fname, kind, slot in writers:
                if kind == "ptr":
                    slot.value = ptr_addrs[fname]
                elif kind == "u64":
                    slot.value = len_vals[fname]
                else:
                    slot.value = flt_vals[fname]

            _opts_keep, opts_ptr = self._make_exec_opts()
            handle, _reg = self._acquire_native()
            try:
                if compact_names:
                    c_cmp_list: List[int] = []
                    for cn in compact_names:
                        cf = self._fields_by_name.get(cn)
                        if cf is None or cf.get("kind") != "ptr" or cf.get("perm") != "rw":
                            raise PreconditionError(
                                f"compact output {cn!r} is not a mutable (`mut`) array parameter of '{self.name}'"
                            )
                        c_cmp_list.append(int(cf["offset"]))
                    c_cmp_offs = (ctypes.c_size_t * len(c_cmp_list))(*c_cmp_list)
                    rc = self._lib.kproof_call_handle_parallel_compact(
                        handle,
                        ctx_addr,
                        self.ctx_bytes,
                        bufs_par,
                        n_bufs_par,
                        len_off,
                        total,
                        c_offs,
                        c_eszs,
                        n_ptrs,
                        c_cmp_offs,
                        len(c_cmp_list),
                        n_workers,
                        ctypes.byref(u64_out),
                        opts_ptr,
                    )
                    if rc != 0:
                        raise (PreconditionError if rc == -4 else KproofError)(_last_err(self._lib))
                    return int(u64_out.value)
                if reduce_code is not None:
                    rc = self._lib.kproof_call_handle_parallel_reduce(
                        handle,
                        ctx_addr,
                        self.ctx_bytes,
                        bufs_par,
                        n_bufs_par,
                        len_off,
                        total,
                        c_offs,
                        c_eszs,
                        n_ptrs,
                        n_workers,
                        reduce_code,
                        ctypes.byref(u64_out),
                        opts_ptr,
                    )
                    if rc != 0:
                        raise (PreconditionError if rc == -4 else KproofError)(_last_err(self._lib))
                    bits = int(u64_out.value)
                    if self.returns == "f32":
                        return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])
                    if self._returns_f64_bits or explicit_f64_reduce:
                        return float(struct.unpack("<d", struct.pack("<Q", bits))[0])
                    return bits
                rc = self._lib.kproof_call_handle_parallel(
                    handle,
                    ctx_addr,
                    self.ctx_bytes,
                    bufs_par,
                    n_bufs_par,
                    len_off,
                    total,
                    c_offs,
                    c_eszs,
                    n_ptrs,
                    n_workers,
                    opts_ptr,
                )
                if rc != 0:
                    raise (PreconditionError if rc == -4 else KproofError)(_last_err(self._lib))
                return None
            finally:
                self._release_native()
        finally:
            self._release_ctx(uses_tls)

    def fuzz_against(
        self,
        ref_fn: Callable[..., Any],
        *,
        lengths: Sequence[int] = (0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 35, 131),
        inner_len: int = 8,
        value_range: Tuple[float, float] = (0.5, 5.0),
        thresholds: Optional[Sequence[float]] = None,
        include_boundaries: bool = True,
        include_nonfinite: bool = False,
        equal_nan: bool = False,
        rtol: float = 1e-4,
        atol: float = 1e-4,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Zero-boilerplate differential fuzzer: automatically generates edge-case NumPy buffers & scalars
        (including exact threshold & +-1 ULP `nextafter` boundary values) straight from `self.contract`
        and compares against `ref_fn` across SIMD/tail boundary lengths!
        """
        from ._verify_ux import _build_boundary_probes, extract_source_thresholds

        rng = np.random.default_rng(seed)
        lo, hi = value_range
        primary_lp = self._u64_fields[0]["name"] if self._u64_fields else None
        auto_thrs = extract_source_thresholds(self.kproof_source) if include_boundaries else []
        exp_thrs = [float(t) for t in (thresholds or ()) if math.isfinite(float(t))]

        def _auto_factory(n: int) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
            lvals: Dict[str, int] = {}
            for uf in self._u64_fields:
                u_min = int(uf.get("min_u64", 0))
                u_max = int(uf.get("max_u64", 1 << 30))
                val = n if uf["name"] == primary_lp else inner_len
                lvals[uf["name"]] = max(u_min, min(val, u_max))
            pos_args: List[Any] = []
            scalar_thrs: List[float] = []
            for f in self._ordered_fields:
                kind = f["kind"]
                if kind == "u64":
                    if f["name"] in self._f64_scalar_names:
                        v = float(rng.uniform(lo, hi))
                        scalar_thrs.append(v)
                        pos_args.append(v)
                    else:
                        pos_args.append(lvals[f["name"]])
                elif kind == "f32":
                    v = float(rng.uniform(lo, hi))
                    scalar_thrs.append(v)
                    pos_args.append(v)
                else:
                    pos_args.append(None)  # populated below so scalar thresholds are known
            all_auto_thrs = auto_thrs + (scalar_thrs if include_boundaries else [])
            for idx_f, f in enumerate(self._ordered_fields):
                if f["kind"] in ("u64", "f32"):
                    continue
                sz = lvals.get(f.get("len_param", ""), n)
                esz = int(f["elem_size"])
                dt_name = self._ptr_dtypes.get(f["name"])
                is_rw = f.get("perm") == "ReadWrite"
                if dt_name == "u8" or esz == 1:
                    arr = rng.integers(0, 256, size=sz, dtype=np.uint8)
                elif dt_name == "u32":
                    arr = rng.integers(0, 1 << 16, size=sz, dtype=np.uint32)
                elif dt_name == "f64" or esz == 8:
                    arr = rng.uniform(lo, hi, size=sz).astype(np.float64)
                else:
                    arr = rng.uniform(lo, hi, size=sz).astype(np.float32)
                if not is_rw and sz > 0 and arr.dtype.kind == "f" and (include_boundaries or exp_thrs):
                    pa = _build_boundary_probes(
                        all_auto_thrs, arr.dtype, lo=lo, hi=hi, include_nonfinite=include_nonfinite, strict_explicit=False
                    )
                    pe = _build_boundary_probes(
                        exp_thrs, arr.dtype, lo=None, hi=None, include_nonfinite=False, strict_explicit=True
                    )
                    probes = np.concatenate([pe, pa]) if (pe.size and pa.size) else (pe if pe.size else pa)
                    if probes.size:
                        take = min(sz, probes.size)
                        arr[:take] = probes[:take]
                        if sz > take + 16:
                            tt = min(take, sz - take)
                            arr[-tt:] = probes[:tt]
                align = int(f.get("align_bytes", 1))
                if align > 1 and (int(arr.ctypes.data) % align) != 0:
                    aligned = _alloc_aligned_1d(sz, arr.dtype, align, zero=False)
                    aligned[:] = arr
                    arr = aligned
                pos_args[idx_f] = arr
            return tuple(pos_args), {}

        return self.verify_against(
            ref_fn,
            _auto_factory,
            lengths=lengths,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan or include_nonfinite,
        )

    def verify_against(
        self,
        ref_fn: Callable[..., Any],
        case_factory: Callable[[int], Tuple[Tuple[Any, ...], Dict[str, Any]]],
        *,
        lengths: Sequence[int] = (0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 35, 131),
        thresholds: Optional[Sequence[float]] = None,
        check_boundaries: bool = False,
        include_nonfinite: bool = False,
        rtol: float = 1e-4,
        atol: float = 1e-4,
        equal_nan: bool = False,
    ) -> Dict[str, Any]:
        """
        Differential accuracy checker comparing this verified kernel against a Python/NumPy reference
        across SIMD and scalar-tail boundary lengths (`0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 35, 131`).
        Pass `check_boundaries=True` or `thresholds=[...]` to also inject exact `thr` and `nextafter(thr, +-inf)` probes.
        """
        from ._verify_ux import _inject_boundary_probes

        min_align = max((int(f.get("align_bytes", 1)) for f in self._ptr_fields), default=1)
        worst_err = 0.0
        cases = 0
        run_boundary = bool(check_boundaries or thresholds is not None or include_nonfinite)
        eff_eq_nan = bool(equal_nan or include_nonfinite)

        def _check_one(label: str, a_k: Tuple[Any, ...], kw_k: Dict[str, Any]) -> None:
            nonlocal worst_err, cases
            a_r = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in a_k)
            kw_r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in kw_k.items()}
            ret_k = self(*a_k, **kw_k)
            ret_r = ref_fn(*a_r, **kw_r)
            if ret_k is not None or ret_r is not None:
                if ret_k is None or ret_r is None:
                    raise AssertionError(
                        f"verify_against({self.name}) return None mismatch at {label}: got={ret_k!r} want={ret_r!r}"
                    )
                err, _ = _compare_scalar_parity(
                    f"verify_against({self.name}) at {label}", ret_k, ret_r, atol, rtol, equal_nan=eff_eq_nan
                )
                worst_err = max(worst_err, err)
            for idx, (ak, ar) in enumerate(zip(a_k, a_r)):
                if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                    ea, _ = _compare_array_parity(
                        f"verify_against({self.name}) arg[{idx}] at {label}", ak, ar, atol, rtol, equal_nan=eff_eq_nan
                    )
                    worst_err = max(worst_err, ea)
            for k in kw_k:
                ak, ar = kw_k[k], kw_r[k]
                if isinstance(ak, np.ndarray) and isinstance(ar, np.ndarray):
                    ea, _ = _compare_array_parity(
                        f"verify_against({self.name}) kwarg['{k}'] at {label}", ak, ar, atol, rtol, equal_nan=eff_eq_nan
                    )
                    worst_err = max(worst_err, ea)
            cases += 1

        for n in lengths:
            args_k, kwargs_k = case_factory(n)
            if run_boundary and n > 0:
                b_pair = _inject_boundary_probes(
                    self,
                    args_k,
                    kwargs_k,
                    explicit_thresholds=thresholds,
                    include_nonfinite=include_nonfinite,
                    min_align=min_align,
                )
                if b_pair is not None:
                    _check_one(f"n={n}:boundaries", b_pair[0], b_pair[1])
            _check_one(f"n={n}", args_k, kwargs_k)
        return {"kernel": self.name, "cases_passed": cases, "max_abs_err": worst_err}

    def diagnose(
        self,
        ref_fn: Callable[..., Any],
        *args: Any,
        top_k: int = 5,
        rtol: float = 1e-4,
        atol: float = 1e-4,
        equal_nan: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run this kernel vs `ref_fn` and pinpoint exact `NaN`/`Inf` counts, ULP distance, and top-K worst indices."""
        from ._verify_ux import diagnose
        return diagnose(
            self,
            ref_fn,
            *args,
            top_k=top_k,
            rtol=rtol,
            atol=atol,
            equal_nan=equal_nan,
            **kwargs,
        )



class FallbackKernel:
    """Graceful non-x86 fallback wrapper returned when `@kproof.kernel(fallback=...)` runs on non-x86 hosts.
    Provides full API parity (`bench`, `autotune`, `explain`, `perf_report`, `inspect`, context manager) with `VerifiedKernel`."""

    is_fallback: bool = True

    def __init__(self, fn: Callable[..., Any], reason: str):
        self._fn = fn
        self.fallback_reason = reason
        self.name = getattr(fn, "__name__", "fallback")
        self.compile_ms = 0.0
        self.contract: Dict[str, Any] = {"name": self.name, "fallback": True, "reason": reason}
        self.kproof_source: Optional[str] = None
        self.kasm_source: Optional[str] = None

    def __enter__(self) -> "FallbackKernel":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __call__(
        self,
        *args: Any,
        parallel: Union[bool, str] = False,
        workers: Optional[int] = None,
        reduce: Optional[str] = None,
        allow_copy: bool = False,
        flush_denormals: bool = False,
        **kwargs: Any,
    ) -> Any:
        _validate_parallel_arg(parallel)
        if not isinstance(allow_copy, bool):
            raise PreconditionError(f"allow_copy must be a bool, got {type(allow_copy).__name__}")
        if not isinstance(flush_denormals, bool):
            raise PreconditionError(f"flush_denormals must be a bool, got {type(flush_denormals).__name__}")
        if workers is not None:
            _validate_size_int(workers, "workers", min_val=1, max_val=(1 << 63) - 1, exc_cls=PreconditionError)
        return self._fn(*args, **kwargs)

    def run_parallel(
        self,
        *args: Any,
        workers: Optional[int] = None,
        split_param: Optional[str] = None,
        min_chunk: int = 4096,
        reduce: Optional[str] = None,
        compact: Union[bool, Sequence[str]] = False,
        trust_void_elementwise: bool = False,
        allow_copy: bool = False,
        **kwargs: Any,
    ) -> Any:
        if workers is not None:
            _validate_size_int(workers, "workers", min_val=1, max_val=(1 << 63) - 1, exc_cls=PreconditionError)
        return self._fn(*args, **kwargs)

    def perf_report(self) -> Dict[str, Any]:
        return {
            "kernel": self.name,
            "static_profile": "Fallback",
            "hints": [self.fallback_reason],
            "advice": [f"Running Python fallback ({self.fallback_reason}). Native SIMD execution activates automatically on x86-64 hosts."],
        }

    def explain(self, *, print_out: bool = True) -> str:
        msg = f"=== kproof explain (FallbackKernel): {self.name} ===\nReason: {self.fallback_reason}"
        if print_out:
            print(msg)
        return msg

    def inspect(self) -> Dict[str, Any]:
        return dict(self.contract)

    def bench(
        self,
        *args: Any,
        baseline: Optional[Callable[..., Any]] = None,
        sweep_workers: bool = False,
        iters: int = 10,
        warmup: int = 2,
        print_out: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        iters = max(1, int(iters))
        warmup = max(0, int(warmup))
        rw_snaps: List[Tuple[np.ndarray, np.ndarray]] = []
        for v in list(args) + list(kwargs.values()):
            if isinstance(v, np.ndarray) and v.flags.writeable:
                rw_snaps.append((v, v.copy()))
        try:
            for _ in range(warmup):
                self._fn(*args, **kwargs)
            samples: List[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                self._fn(*args, **kwargs)
                samples.append((time.perf_counter() - t0) * 1000.0)
            samples.sort()
            ms = samples[len(samples) // 2]
            base_ms: Optional[float] = None
            speedup: Optional[float] = None
            if baseline is not None:
                for orig, snap in rw_snaps:
                    np.copyto(orig, snap)
                for _ in range(warmup):
                    try:
                        baseline(*args, **kwargs)
                    except TypeError:
                        baseline()
                bs: List[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    try:
                        baseline(*args, **kwargs)
                    except TypeError:
                        baseline()
                    bs.append((time.perf_counter() - t0) * 1000.0)
                bs.sort()
                base_ms = bs[len(bs) // 2]
                speedup = base_ms / ms if ms > 0.0 else None
        finally:
            for orig, snap in rw_snaps:
                np.copyto(orig, snap)
        res = {
            "kernel": self.name,
            "single_core_ms": ms,
            "best_ms": ms,
            "best_workers": 1,
            "timings_ms": {1: ms},
            "baseline_ms": base_ms,
            "speedup": speedup,
            "bandwidth_gb_s": 0.0,
            "aliasing_warning": None,
            "fallback": True,
        }
        if print_out:
            print(f"[kproof.bench] {self.name} (Fallback): 1c={ms:.3f}ms")
        return res

    def autotune(
        self,
        *args: Any,
        candidates: Optional[Sequence[int]] = None,
        iters: int = 10,
        warmup: int = 2,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        b = self.bench(*args, iters=iters, warmup=warmup, print_out=False, **kwargs)
        return {"kernel": self.name, "best_workers": 1, "best_ms": b["best_ms"], "timings_ms": {1: b["best_ms"]}}

    def _repr_html_(self) -> str:
        return _render_kernel_html(
            self.name,
            kind="FallbackKernel",
            features=[],
            returns="python",
            code_bytes=0,
            compile_ms=0.0,
            termination="N/A",
            audit=self.perf_report(),
            extra=f"Fallback reason: {self.fallback_reason}",
        )

    def close(self) -> None:
        pass
