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
    EXPECTED_ABI_VERSION,
    EXPECTED_EXT_ABI_VERSION,
    KernelCertificate,
    KproofError,
    PreconditionError,
    VerificationError,
    _KPROOF_EXT,
    _KproofBatchJob,
    _KproofBufferDesc,
    _KproofExecOpts,
    _MAX_NATIVE_PAR_PTRS,
    _active_pool_workers,
    _get_lib,
    _last_err,
    _validate_parallel_arg,
    _validate_size_int,
)
from ._marshal import (
    _KP_DTYPE_CODE,
    _KP_DTYPE_SIZE,
    _KP_DTYPE_TO_NP,
    _NP_DTYPE_OBJECTS,
    _alloc_aligned_1d,
    _auto_workers,
    _build_plain_advice,
    _check_max_work_iters,
    _check_ptr_dtype,
    _clone_array_aligned,
    _compare_array_parity,
    _compare_scalar_parity,
    _detect_4k_aliasing,
    _detect_pure_compact,
    _detect_pure_elementwise_param,
    _detect_pure_reduce_op,
    _estimate_work_iters,
    _extract_dsl_meta_from_source,
    _extract_kp_ptr_dtypes,
    _normalize_reduce_op,
    _render_kernel_html,
    _strip_kp_comments,
    _unwrap_ndarray,
    _working_set_bucket,
)


class _VerifiedKernelMetaMixin:
    """Initialization, metadata, introspection, profiling, serialization, and lifecycle methods for VerifiedKernel."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        reg_ptr: int,
        key: str,
        contract: Dict[str, Any],
        *,
        compile_ms: float,
        kproof_source: Optional[str] = None,
        kasm_source: Optional[str] = None,
        tier: str = "auto",
        perf_audit: Optional[Dict[str, Any]] = None,
        dsl_meta: Optional[Dict[str, Any]] = None,
        param_order: Optional[Sequence[str]] = None,
        f64_scalar_names: Optional[Sequence[str]] = None,
        returns_f64_bits: bool = False,
        reduce_op: Optional[str] = None,
        reduce_len_param: Optional[str] = None,
        compact_ptrs: Optional[Sequence[str]] = None,
        compact_len_param: Optional[str] = None,
        ptr_dtypes: Optional[Dict[str, str]] = None,
        auto_parallel_void_param: Optional[str] = None,
        void_parallel_forbidden: bool = False,
        void_parallel_unknown: bool = False,
        full_overwrite_outputs: Optional[Sequence[str]] = None,
        streaming: bool = False,
        max_work_iters: Optional[int] = None,
        work_terms: Optional[Sequence[Dict[str, Any]]] = None,
        always_release_gil: bool = False,
    ):
        self._lib = lib
        self._reg = 0
        self._key = key
        self._key_b = key.encode("utf-8")
        self._handle = 0
        self._life_lock = threading.Lock()
        self._py_in_flight = 0
        self._closing = False
        self._owned_handle = 0
        self._owned_reg = 0
        self._autotuned_workers: Optional[int] = None
        self._autotuned_workers_by_bucket: Dict[int, int] = {}
        self._max_work_iters: Optional[int] = int(max_work_iters) if max_work_iters is not None else None
        self._always_release_gil: bool = bool(always_release_gil)

        handle = lib.kproof_kernel_get(reg_ptr, self._key_b)
        if not handle:
            raise KproofError(_last_err(lib))

        try:
            self._contract: Dict[str, Any] = copy.deepcopy(contract)
            self.compile_ms = compile_ms
            self.kproof_source = kproof_source
            self._kasm_source: Optional[str] = kasm_source
            self.tier = tier
            self._perf_audit = perf_audit
            self._static_profile: Optional[str] = (
                perf_audit.get("static_profile") if isinstance(perf_audit, dict) else None
            )

            # Resolve authoritative AST metadata when compiling from `.kp` source
            meta = dsl_meta if isinstance(dsl_meta, dict) else (
                _extract_dsl_meta_from_source(kproof_source, lib=lib) if kproof_source else None
            )

            self.name: str = self._contract["name"]
            self.returns: str = self._contract["returns"]
            meta_ret_f64 = bool(meta.get("returns_f64", False)) if meta else False
            self._returns_f64_bits: bool = bool(
                self.returns == "u64" and (returns_f64_bits or meta_ret_f64)
            )
            self.fields: List[Dict[str, Any]] = self._contract["fields"]
            self.ctx_bytes: int = int(self._contract["ctx_bytes"])
            self._field_names: List[str] = [f["name"] for f in self.fields]
            self._fields_by_name: Dict[str, Dict[str, Any]] = {f["name"]: f for f in self.fields}
            self._ptr_fields: List[Dict[str, Any]] = [f for f in self.fields if f["kind"] == "ptr"]
            self._ptr_ord_by_name: Dict[str, int] = {f["name"]: i for i, f in enumerate(self._ptr_fields)}
            used_len_params = {f.get("len_param", "") for f in self._ptr_fields if f.get("len_param")}

            # Exact declared parameter order (`C5`): binds positional arguments in source signature order
            # while writing to the contract's verified ctx byte offsets!
            cand_order = list(param_order) if param_order is not None else (
                list(meta.get("param_order") or ()) if meta else []
            )
            if (
                len(cand_order) == len(self._field_names)
                and len(set(cand_order)) == len(self._field_names)
                and set(cand_order) == set(self._field_names)
            ):
                self._param_order: List[str] = cand_order
            else:
                self._param_order = list(self._field_names)
            self._ordered_fields: List[Dict[str, Any]] = [self._fields_by_name[nm] for nm in self._param_order]
            self._pos_by_name: Dict[str, int] = {nm: i for i, nm in enumerate(self._param_order)}

            inferred_f64: set = set(f64_scalar_names or ())
            if meta and isinstance(meta.get("f64_scalars"), list):
                for sn in meta["f64_scalars"]:
                    if isinstance(sn, str):
                        inferred_f64.add(sn)
            # CRITICAL (SEC-42): NEVER allow any pointer region's `len_param` to be treated as an f64 scalar!
            self._f64_scalar_names: set = inferred_f64 - used_len_params
            self._u64_fields: List[Dict[str, Any]] = [
                f for f in self.fields if f["kind"] == "u64" and f["name"] not in self._f64_scalar_names
            ]
            self._f64_fields: List[Dict[str, Any]] = [
                f for f in self.fields if f["kind"] == "u64" and f["name"] in self._f64_scalar_names
            ]
            self._f32_fields: List[Dict[str, Any]] = [f for f in self.fields if f["kind"] == "f32"]

            # Fail closed: every pointer field must bind to a declared u64 length field!
            u64_names = {f["name"] for f in self._u64_fields}
            for pf in self._ptr_fields:
                lp = pf.get("len_param", "")
                if not lp or lp not in u64_names:
                    raise KproofError(
                        f"Contract pointer '{pf['name']}' missing valid u64 len_param '{lp}'"
                    )

            # Authoritative AST-derived associative reduction metadata (`C1` / `C10`)
            eff_red_raw = reduce_op if reduce_op is not None else (meta.get("reduce_op") if meta else None)
            self._reduce_op: Optional[str] = _normalize_reduce_op(eff_red_raw)
            cand_rlp = reduce_len_param if reduce_len_param is not None else (
                meta.get("reduce_len_param") if meta else None
            )
            if self._reduce_op is not None and isinstance(cand_rlp, str) and cand_rlp in u64_names:
                self._reduce_len_param: Optional[str] = cand_rlp
            elif self._reduce_op is not None and self._u64_fields:
                self._reduce_len_param = self._u64_fields[0]["name"]
            else:
                self._reduce_len_param = None

            # Authoritative AST-derived stream compaction metadata
            rw_names_set = {f["name"] for f in self._ptr_fields if f.get("perm") == "rw"}
            if compact_ptrs is not None:
                self._compact_ptrs: Tuple[str, ...] = tuple(
                    c for c in compact_ptrs if isinstance(c, str) and c in rw_names_set
                )
            elif meta and isinstance(meta.get("compact_ptrs"), list):
                self._compact_ptrs = tuple(
                    c for c in meta["compact_ptrs"] if isinstance(c, str) and c in rw_names_set
                )
            else:
                self._compact_ptrs = ()
            cand_clp = compact_len_param if compact_len_param is not None else (
                meta.get("compact_len_param") if meta else None
            )
            if self._compact_ptrs and isinstance(cand_clp, str) and cand_clp in u64_names:
                self._compact_len_param: Optional[str] = cand_clp
            elif self._compact_ptrs and self._u64_fields:
                self._compact_len_param = self._u64_fields[0]["name"]
            else:
                self._compact_len_param = None

            # Track exact per-pointer element dtypes (`u8`, `u32`, `f32`, `f64`).
            # `_strict_ptr_dtypes` records pointers whose DSL dtype is known so we reject
            # e.g. `float32` into `u32[n]` or `uint32` into `f32[n]` (`C2`), while raw `.kasm`
            # kernels without DSL dtype metadata keep itemsize-based validation.
            strict_dts: Dict[str, str] = {}
            if meta and isinstance(meta.get("ptr_dtypes"), dict):
                for pf in self._ptr_fields:
                    pn = pf["name"]
                    cand = meta["ptr_dtypes"].get(pn)
                    if isinstance(cand, str) and _KP_DTYPE_SIZE.get(cand) == int(pf.get("elem_size", 4)):
                        strict_dts[pn] = cand
            if ptr_dtypes:
                for pf in self._ptr_fields:
                    pn = pf["name"]
                    cand = ptr_dtypes.get(pn)
                    if isinstance(cand, str) and _KP_DTYPE_SIZE.get(cand) == int(pf.get("elem_size", 4)):
                        strict_dts[pn] = cand
            self._strict_ptr_dtypes: Dict[str, str] = strict_dts
            self._ptr_dtypes: Dict[str, str] = {}
            _default_dt_by_sz = {1: "u8", 4: "f32", 8: "f64"}
            for pf in self._ptr_fields:
                pn = pf["name"]
                esz = int(pf.get("elem_size", 4))
                self._ptr_dtypes[pn] = strict_dts.get(pn, _default_dt_by_sz.get(esz, "f32"))

            # Strictly prove whether a `void` kernel is pure elementwise and safe for `parallel="auto"` / chunking.
            rw_len_set = {f.get("len_param", "") for f in self._ptr_fields if f.get("perm") == "rw"}
            cand_ap = (
                auto_parallel_void_param
                if auto_parallel_void_param is not None
                else (meta.get("auto_parallel_void_param") if meta else None)
            )
            meta_forbid = bool(meta.get("void_parallel_forbidden", False)) if meta else False
            eff_forbid = bool(void_parallel_forbidden or meta_forbid)
            if isinstance(cand_ap, str):
                valid_ap = (
                    self.returns == "void"
                    and not eff_forbid
                    and cand_ap in u64_names
                    and rw_len_set == {cand_ap}
                )
                self._auto_parallel_void_param: Optional[str] = cand_ap if valid_ap else None
            else:
                self._auto_parallel_void_param = None
            self._void_parallel_proven_unsafe: bool = bool(
                eff_forbid
                or (
                    self.returns == "void"
                    and (kproof_source is not None or meta is not None)
                    and self._auto_parallel_void_param is None
                )
            )
            self._void_parallel_forbidden: bool = bool(
                self._void_parallel_proven_unsafe or void_parallel_unknown
            )

            # Outputs proven unconditionally overwritten across `0..len_param` (safe for `np.empty` in `run_new()` — S10)
            cand_full = (
                full_overwrite_outputs
                if full_overwrite_outputs is not None
                else (meta.get("full_overwrite_outputs") if meta else None)
            )
            self._full_overwrite_outputs: set = (
                {n for n in cand_full if isinstance(n, str) and n in rw_names_set}
                if isinstance(cand_full, (list, tuple, set))
                else set()
            )
            self._streaming: bool = bool(streaming or (meta.get("streaming", False) if meta else False))
            raw_wt = work_terms if work_terms is not None else (meta.get("work_terms") if meta else None)
            self._work_terms: Optional[List[Dict[str, Any]]] = (
                [
                    {
                        "factors": [str(fn) for fn in t.get("factors", ()) if isinstance(fn, str)],
                        "const_mult": max(1, int(t.get("const_mult", 1))),
                    }
                    for t in raw_wt
                    if isinstance(t, dict)
                ]
                if isinstance(raw_wt, (list, tuple)) and len(raw_wt) > 0
                else None
            )
            self._max_loop_depth: Optional[int] = None
            if self._max_work_iters is not None and self._work_terms is None:
                # Untrusted `.kbin` or raw `.kasm` with a work cap: inspect verified machine-code
                # natural loop nesting depth via `kproof_kernel_perf_audit_json` so $O(n^2)$ loops
                # cannot disguise themselves as $O(n)$ (`B7` / Claude `M3`).
                try:
                    raw_pa = lib.kproof_kernel_perf_audit_json(reg_ptr, self._key_b)
                    if raw_pa:
                        pa_obj = json.loads(raw_pa.decode("utf-8"))
                        if isinstance(pa_obj, dict) and "max_loop_depth" in pa_obj:
                            self._max_loop_depth = int(pa_obj["max_loop_depth"])
                except Exception:
                    pass
                if self._max_loop_depth is None:
                    self._max_loop_depth = max(1, int(self._contract.get("loops", 1)))

            self._len_param_arrays: Dict[str, List[str]] = {}
            for f in self._ptr_fields:
                lp = f.get("len_param", "")
                if lp:
                    self._len_param_arrays.setdefault(lp, []).append(f["name"])

            self._tls = threading.local()

            region_to_fields: Dict[str, List[int]] = {}
            for idx, f in enumerate(self._ptr_fields):
                region_to_fields.setdefault(f["region"], []).append(idx)
            seen_pairs = set()
            self._disjoint_pairs: List[Tuple[int, int]] = []
            for idx_a, fa in enumerate(self._ptr_fields):
                for other_reg in fa.get("disjoint_from", ()):
                    for idx_b in region_to_fields.get(other_reg, ()):
                        if idx_a != idx_b:
                            pair = (min(idx_a, idx_b), max(idx_a, idx_b))
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                self._disjoint_pairs.append(pair)

            self._name_to_idx = {f["name"]: i for i, f in enumerate(self.fields)}
            # Precomputed parallel split metadata keyed by length parameter name
            self._par_meta: Dict[str, Tuple[int, Any, Any, int]] = {}
            for f in self._u64_fields:
                lp = f["name"]
                split_names = set(self._len_param_arrays.get(lp, []))
                p_offs = [int(pf["offset"]) for pf in self._ptr_fields if pf["name"] in split_names]
                p_eszs = [int(pf["elem_size"]) for pf in self._ptr_fields if pf["name"] in split_names]
                c_offs = (ctypes.c_size_t * max(len(p_offs), 1))(*p_offs) if p_offs else (ctypes.c_size_t * 1)(0)
                c_eszs = (ctypes.c_size_t * max(len(p_eszs), 1))(*p_eszs) if p_eszs else (ctypes.c_size_t * 1)(0)
                self._par_meta[lp] = (int(f["offset"]), c_offs, c_eszs, len(p_offs))

            # Optional zero-Python-frame CPython C-extension vectorcall dispatcher (~0.15 us tiny-N!)
            # Require EXT_ABI_VERSION >= 5 (ABI v19 KproofBufferDesc + KproofExecOpts + Build-ID handshake).
            # Both `_kproof_ext` and `_call_py` forward explicit `KproofBufferDesc` and `max_work_iters`
            # into Rust's single canonical validator (`validate_with_buffers`).
            self._fast_caller: Any = None
            self._c_fast_configured: bool = False
            ext_abi = int(getattr(_KPROOF_EXT, "EXT_ABI_VERSION", 0)) if _KPROOF_EXT is not None else 0
            _dispatch_kwarg_names = {"parallel", "workers", "reduce", "allow_copy", "flush_denormals"}
            has_dispatch_collision = bool(_dispatch_kwarg_names & set(self._fields_by_name.keys()))
            can_use_ext = (
                _KPROOF_EXT is not None
                and ext_abi >= EXPECTED_EXT_ABI_VERSION
                and self.ctx_bytes <= 1024
                and not has_dispatch_collision
            )
            if can_use_ext:
                try:
                    ret_kind = (
                        3
                        if self._returns_f64_bits
                        else (2 if self.returns == "f32" else (0 if self.returns == "void" else 1))
                    )
                    len_specs = []
                    len_name_to_ord: Dict[str, int] = {}
                    ptr_specs = []
                    flt_specs = []
                    for f in self.fields:
                        pos = self._pos_by_name[f["name"]]
                        off = int(f["offset"])
                        kind = f["kind"]
                        if kind == "u64":
                            if f["name"] in self._f64_scalar_names:
                                flt_specs.append((pos, off, 1))
                            else:
                                len_name_to_ord[f["name"]] = len(len_specs)
                                len_specs.append((pos, off, int(f.get("min_u64", 0)), int(f.get("max_u64", (1 << 64) - 1))))
                        elif kind == "f32":
                            flt_specs.append((pos, off, 0))
                    for f in self._ptr_fields:
                        pos = self._pos_by_name[f["name"]]
                        lp_ord = len_name_to_ord.get(f.get("len_param", ""), -1)
                        if lp_ord < 0:
                            raise KproofError(f"Pointer '{f['name']}' missing len_param index")
                        dt_code = _KP_DTYPE_CODE.get(self._strict_ptr_dtypes.get(f["name"], ""), 0)
                        ptr_specs.append((pos, int(f["offset"]), int(f["elem_size"]), 1 if f["perm"] == "rw" else 0, lp_ord, int(f.get("align_bytes", 1)), dt_code))
                    c_work_cap = int(self._max_work_iters) if self._max_work_iters is not None else 0
                    c_strict = 1 if self._max_work_iters is not None else 0
                    if hasattr(self, "_configure_fast"):
                        self._configure_fast(
                            int(handle),
                            self.ctx_bytes,
                            ret_kind,
                            len(self.fields),
                            len_specs,
                            ptr_specs,
                            flt_specs,
                            self._disjoint_pairs,
                            PreconditionError,
                            KproofError,
                            1 if self._always_release_gil else 0,
                            c_work_cap,
                            c_strict,
                        )
                        self._c_fast_configured = True
                        if hasattr(self, "_configure_fast_v2"):
                            self._configure_fast_v2_meta(lib, len_name_to_ord)
                    else:
                        self._fast_caller = _KPROOF_EXT.make_fast_caller(
                            int(handle),
                            self.ctx_bytes,
                            ret_kind,
                            len(self.fields),
                            len_specs,
                            ptr_specs,
                            flt_specs,
                            self._disjoint_pairs,
                            PreconditionError,
                            KproofError,
                            1 if self._always_release_gil else 0,
                            c_work_cap,
                            c_strict,
                        )
                except Exception:
                    self._fast_caller = None
        except Exception:
            # Release handle we acquired here; leave `reg_ptr` ownership with caller's `except:` (no double-free!)
            lib.kproof_kernel_free(handle)
            raise

        # Commit ownership ONLY after full initialization succeeds!
        self._handle = handle
        self._reg = reg_ptr
        self._owned_handle = handle
        self._owned_reg = reg_ptr

    def _configure_fast_v2_meta(self, lib: ctypes.CDLL, len_name_to_ord: Dict[str, int]) -> None:
        """Pass exact NumPy type/dtype caches, field names, and native parallel dispatch hooks to `_kproof_ext` v2."""
        eff_split = self._default_split_param()
        par_mode = 0  # 0=none, 1=void, 2=reduce
        par_len_spec = -1
        par_reduce_code = -1
        par_split_bytes_per_elem = 0
        par_ptr_offs: List[int] = []
        par_ptr_eszs: List[int] = []
        if eff_split and eff_split in len_name_to_ord and not self._compact_ptrs:
            if self.returns == "void" and self._auto_parallel_void_param == eff_split:
                par_mode = 1
                par_len_spec = len_name_to_ord[eff_split]
            elif self._reduce_op in ("sum", "min", "max") and self.returns in ("f32", "u64"):
                op_map = {"sum": 0, "min": 1, "max": 2}
                base_code = 0 if self.returns == "f32" else (3 if self._returns_f64_bits else 6)
                par_mode = 2
                par_len_spec = len_name_to_ord[eff_split]
                par_reduce_code = base_code + op_map[self._reduce_op]
            if par_mode != 0:
                split_names = set(self._len_param_arrays.get(eff_split, []))
                for pf in self._ptr_fields:
                    if pf["name"] in split_names:
                        esz = int(pf["elem_size"])
                        par_ptr_offs.append(int(pf["offset"]))
                        par_ptr_eszs.append(esz)
                        par_split_bytes_per_elem += esz
                if len(par_ptr_offs) > _MAX_NATIVE_PAR_PTRS:
                    par_mode = 0
                    par_len_spec = -1
                    par_reduce_code = -1
                    par_split_bytes_per_elem = 0
                    par_ptr_offs = []
                    par_ptr_eszs = []
        if self._static_profile is not None:
            prof_str = self._static_profile
            prof_code = 2 if prof_str == "Compute-Bound" else (1 if prof_str == "Balanced" else 0)
        elif hasattr(self, "_set_fast_profile"):
            prof_code = -1  # Deferred until first `parallel="auto"` call (0 us startup cost!)
        else:
            prof_code = 1
        self._configure_fast_v2(
            np.ndarray,
            (_NP_DTYPE_OBJECTS["f32"], _NP_DTYPE_OBJECTS["u32"], _NP_DTYPE_OBJECTS["f64"], _NP_DTYPE_OBJECTS["u8"]),
            tuple(self._param_order),
            par_mode,
            par_len_spec,
            par_reduce_code,
            prof_code,
            par_split_bytes_per_elem,
            par_ptr_offs,
            par_ptr_eszs,
        )
        if (
            par_mode == 0
            and self._compact_ptrs
            and self.returns == "u64"
            and hasattr(self, "_configure_fast_compact")
            and hasattr(lib, "kproof_call_handle_parallel_compact")
        ):
            cmp_split = self._default_split_param(is_compact=True)
            if cmp_split and cmp_split in len_name_to_ord:
                cmp_split_names = set(self._len_param_arrays.get(cmp_split, []))
                c_par_offs: List[int] = []
                c_par_eszs: List[int] = []
                c_bpe = 0
                for pf in self._ptr_fields:
                    if pf["name"] in cmp_split_names:
                        esz = int(pf["elem_size"])
                        c_par_offs.append(int(pf["offset"]))
                        c_par_eszs.append(esz)
                        c_bpe += esz
                c_cmp_offs: List[int] = []
                cmp_ok = True
                for cn in self._compact_ptrs:
                    cf = self._fields_by_name.get(cn)
                    if cf is None or cf.get("kind") != "ptr" or cf.get("perm") != "rw":
                        cmp_ok = False
                        break
                    c_cmp_offs.append(int(cf["offset"]))
                if (
                    cmp_ok
                    and c_cmp_offs
                    and len(c_par_offs) <= _MAX_NATIVE_PAR_PTRS
                    and len(c_cmp_offs) <= _MAX_NATIVE_PAR_PTRS
                ):
                    self._configure_fast_compact(
                        len_name_to_ord[cmp_split],
                        c_bpe,
                        c_par_offs,
                        c_par_eszs,
                        c_cmp_offs,
                    )

    @property
    def contract(self) -> Dict[str, Any]:
        """Return a defensive deep copy of the verified contract so caller mutation cannot weaken checks."""
        return copy.deepcopy(self._contract)

    @property
    def contract_sha256(self) -> Optional[str]:
        """Return the canonical SHA-256 hex digest of this kernel's verified contract."""
        return self._contract.get("contract_sha256")

    @property
    def certificate(self) -> KernelCertificate:
        """Return an immutable view of this kernel's TCB verification certificate metadata."""
        return KernelCertificate(self._contract)

    def _default_split_param(self, *, reduce_op: Optional[str] = None, is_compact: bool = False) -> Optional[str]:
        if is_compact or (self._compact_ptrs and reduce_op is None and self._reduce_op is None):
            return self._compact_len_param or (self._u64_fields[0]["name"] if self._u64_fields else None)
        if reduce_op is not None or self._reduce_op is not None:
            return self._reduce_len_param or (self._u64_fields[0]["name"] if self._u64_fields else None)
        if self.returns == "void":
            return self._auto_parallel_void_param or (self._u64_fields[0]["name"] if self._u64_fields else None)
        return self._u64_fields[0]["name"] if self._u64_fields else None

    def _make_ctx_state(self) -> Tuple[Any, int, ctypes.c_uint64, ctypes.c_float, List[Tuple[str, str, Any]], List[Any], List[Any], List[Any]]:
        ctx_buf = (ctypes.c_ubyte * max(self.ctx_bytes, 8))()
        ctx_addr = ctypes.addressof(ctx_buf)
        u64_out = ctypes.c_uint64(0)
        f32_out = ctypes.c_float(0.0)
        writers: List[Tuple[str, str, Any]] = []
        fast_len_specs: List[Tuple[int, str, int, int, Any]] = []
        fast_ptr_specs: List[Tuple[int, int, str, int, bool, int, int, Any]] = []
        fast_f32_specs: List[Tuple[int, bool, Any]] = []
        for pos, f in enumerate(self._ordered_fields):
            off = int(f["offset"])
            kind = f["kind"]
            fname = f["name"]
            is_f64_s = kind == "u64" and fname in self._f64_scalar_names
            if is_f64_s:
                slot = ctypes.c_double.from_address(ctx_addr + off)
                writers.append((fname, "f64", slot))
                fast_f32_specs.append((pos, True, slot))
                continue
            if kind in ("ptr", "u64"):
                slot = ctypes.c_uint64.from_address(ctx_addr + off)
            elif kind == "f32":
                slot = ctypes.c_float.from_address(ctx_addr + off)
            else:
                raise KproofError(f"Unsupported contract ctx field kind: {kind!r}")
            writers.append((fname, kind, slot))
            if kind == "u64":
                fast_len_specs.append((pos, fname, int(f.get("min_u64", 0)), int(f.get("max_u64", (1 << 64) - 1)), slot))
            elif kind == "ptr":
                lp = f.get("len_param", "")
                lp_pos = self._pos_by_name.get(lp, -1)
                ptr_ord = self._ptr_ord_by_name[fname]
                fast_ptr_specs.append((ptr_ord, pos, fname, int(f["elem_size"]), f["perm"] == "rw", lp_pos, int(f.get("align_bytes", 1)), slot))
            else:
                fast_f32_specs.append((pos, False, slot))
        return (ctx_buf, ctx_addr, u64_out, f32_out, writers, fast_len_specs, fast_ptr_specs, fast_f32_specs)

    def _acquire_ctx(self) -> Tuple[Tuple[Any, int, ctypes.c_uint64, ctypes.c_float, List[Tuple[str, str, Any]], List[Any], List[Any], List[Any]], bool]:
        if not getattr(self._tls, "in_use", False):
            st = getattr(self._tls, "state", None)
            if st is None:
                st = self._make_ctx_state()
                self._tls.state = st
            self._tls.in_use = True
            return st, True
        # Same-thread re-entrant call (e.g. via signal/trace/callback): isolate in a fresh stack-local ctx buffer!
        return self._make_ctx_state(), False

    def _release_ctx(self, uses_tls: bool) -> None:
        if uses_tls:
            self._tls.in_use = False

    is_fallback: bool = False

    def __enter__(self) -> "VerifiedKernel":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _repr_html_(self) -> str:
        return _render_kernel_html(
            self.name,
            kind="VerifiedKernel",
            features=self.contract.get("features", []),
            returns=self.returns,
            code_bytes=self.contract.get("code_bytes", 0),
            compile_ms=self.compile_ms,
            termination=str(self.contract.get("termination", "Proven")),
            audit=self.perf_report(),
        )

    @property
    def kasm_source(self) -> Optional[str]:
        cached = self._kasm_source
        if cached is not None:
            return cached
        val: Optional[str] = None
        if hasattr(self._lib, "kproof_kernel_kasm_text"):
            try:
                _h, reg = self._acquire_native()
            except KproofError:
                reg = 0
            if reg:
                try:
                    raw = self._lib.kproof_kernel_kasm_text(reg, self._key_b)
                    if raw:
                        val = raw.decode("utf-8")
                finally:
                    self._release_native()
        if val is None and self.kproof_source:
            tgt_code = 1 if "AVX-512F" not in self.contract.get("features", []) else 0
            raw = self._lib.kproof_compile_kproof_to_kasm(self.kproof_source.encode("utf-8"), tgt_code)
            if raw:
                val = raw.decode("utf-8")
        if val is not None:
            with self._life_lock:
                if self._kasm_source is None:
                    self._kasm_source = val
                return self._kasm_source
        return None

    @kasm_source.setter
    def kasm_source(self, value: Optional[str]) -> None:
        self._kasm_source = value

    @property
    def kasm(self) -> Optional[str]:
        return self.kasm_source

    def explain(self, *, print_out: bool = True) -> str:
        """Format (and optionally print) source -> verified contract -> static perf audit -> lowered `.kasm`."""
        audit = self.perf_report()
        lines = [
            f"=== kproof explain: {self.name} ===",
            f"Contract: features={self.contract.get('features')} returns={self.returns} "
            f"code={self.contract.get('code_bytes')}B loops={self.contract.get('loop_count', self.contract.get('loops'))} "
            f"term={self.contract.get('termination')} compile={self.compile_ms:.2f}ms",
        ]
        if audit:
            raw_ratio = audit.get("alu_to_mem_ratio")
            ratio_s = (
                f"{float(raw_ratio):.2f}"
                if isinstance(raw_ratio, (int, float)) and not isinstance(raw_ratio, bool) and math.isfinite(float(raw_ratio))
                else "N/A"
            )
            lines.append(
                f"PerfAudit: {audit.get('static_profile')} (ALU/mem={ratio_s}) | "
                f"loop={audit.get('loop_insns')} insns (alu={audit.get('loop_vec_alu')}, mem={audit.get('loop_mem_ops')}, "
                f"rodata={audit.get('loop_rodata_loads')}, copies={audit.get('loop_reg_copies')}, "
                f"xdomain={audit.get('loop_domain_crossings')}, div/sqrt={audit.get('loop_div_sqrt')}) | "
                f"free_volatile_vecs={audit.get('free_volatile_vecs')}/{audit.get('volatile_vec_budget')}"
            )
            if audit.get("parallel_advice"):
                lines.append(f"Parallel:  {audit['parallel_advice']}")
            for h in audit.get("hints") or []:
                lines.append(f"  [PERF-AUDIT] {h}")
            for tip in audit.get("advice") or []:
                lines.append(f"  [ADVICE]     {tip}")
        if self.kproof_source:
            lines.append("--- `.kp` Source ---")
            lines.append(self.kproof_source.rstrip())
        if self.kasm_source:
            lines.append("--- Verified `.kasm` ---")
            lines.append(self.kasm_source.rstrip())
        report = "\n".join(lines)
        if print_out:
            print(report)
        return report

    def _ensure_static_profile(self, default: str = "Balanced") -> str:
        """Lazily query the kernel's static micro-arch profile (zero JSON on FFI v17+) and cache it."""
        if self._static_profile is not None:
            return self._static_profile
        if self._perf_audit is not None:
            prof = str(self._perf_audit.get("static_profile", default))
            self._static_profile = prof
            return prof
        prof = default
        try:
            _h, reg = self._acquire_native()
        except KproofError:
            return default
        try:
            if hasattr(self._lib, "kproof_kernel_static_profile"):
                code = int(self._lib.kproof_kernel_static_profile(reg, self._key_b))
                if code == 0:
                    prof = "Memory-Bound"
                elif code == 1:
                    prof = "Balanced"
                elif code == 2:
                    prof = "Compute-Bound"
                elif code == 3:
                    prof = "No-Loop"
            else:
                raw = self._lib.kproof_kernel_perf_audit_json(reg, self._key_b)
                if raw:
                    self._perf_audit = json.loads(raw.decode("utf-8"))
                    prof = str(self._perf_audit.get("static_profile", default))
        finally:
            self._release_native()
        with self._life_lock:
            self._static_profile = prof
        if hasattr(self, "_set_fast_profile"):
            p_code = 2 if prof == "Compute-Bound" else (1 if prof == "Balanced" else 0)
            self._set_fast_profile(p_code)
        return prof

    def perf_report(self) -> Dict[str, Any]:
        """Return static micro-architecture performance audit & plain-English optimization advice."""
        audit = self._perf_audit
        if audit is None:
            try:
                _h, reg = self._acquire_native()
            except KproofError:
                return {}
            try:
                raw = self._lib.kproof_kernel_perf_audit_json(reg, self._key_b)
                if raw:
                    parsed = json.loads(raw.decode("utf-8"))
                    with self._life_lock:
                        self._perf_audit = parsed
                        if self._static_profile is None and "static_profile" in parsed:
                            self._static_profile = str(parsed["static_profile"])
                    audit = parsed
                else:
                    return {}
            finally:
                self._release_native()
        out = dict(audit)
        out["advice"] = _build_plain_advice(out)
        return out

    @property
    def _can_auto_parallel(self) -> bool:
        if not (
            self._u64_fields
            and (
                self._auto_parallel_void_param is not None
                or self._reduce_op is not None
                or bool(self._compact_ptrs)
            )
        ):
            return False
        eff_split = self._default_split_param()
        if not eff_split or eff_split not in self._par_meta:
            return False
        return self._par_meta[eff_split][3] <= _MAX_NATIVE_PAR_PTRS

    def bench(
        self,
        *args: Any,
        baseline: Optional[Callable[..., Any]] = None,
        sweep_workers: bool = True,
        iters: int = 30,
        warmup: int = 5,
        print_out: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Benchmark this verified kernel on real inputs (1-core + multi-core worker sweep + optional baseline + 4K aliasing check)."""
        for reserved_kw in ("parallel", "workers"):
            if reserved_kw in kwargs and reserved_kw not in self._fields_by_name:
                raise TypeError(
                    f"bench() manages `{reserved_kw}` automatically during worker sweep; do not pass `{reserved_kw}=...`"
                )
        iters = max(1, int(iters))
        warmup = max(0, int(warmup))
        aliasing_warning = _detect_4k_aliasing(args, kwargs)

        # Snapshot mutable (`rw`) arrays so in-place kernels don't diverge/corrupt caller buffers across sweeps.
        bound_b, _lv, _pa, _fv = self._bind_and_validate(args, kwargs)
        rw_snaps: List[Tuple[np.ndarray, np.ndarray]] = []
        seen_ids: set = set()
        for pf in self._ptr_fields:
            if pf.get("perm") == "rw":
                arr = _unwrap_ndarray(bound_b[pf["name"]], pf["name"])
                if id(arr) not in seen_ids:
                    seen_ids.add(id(arr))
                    rw_snaps.append((arr, arr.copy()))

        def _restore_rw() -> None:
            for arr, snap in rw_snaps:
                arr[...] = snap

        def _time_median_ms(fn: Callable[[], Any]) -> float:
            for _ in range(warmup):
                _restore_rw()
                fn()
            samples: List[float] = []
            for _ in range(iters):
                _restore_rw()
                t0 = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - t0) * 1000.0)
            samples.sort()
            return samples[len(samples) // 2]

        can_par = self._can_auto_parallel
        max_w = _active_pool_workers(self._lib)
        w_list = [1]
        if sweep_workers and can_par and max_w > 1:
            for cand in (2, 4, max_w):
                if 1 < cand <= max_w and cand not in w_list:
                    w_list.append(cand)

        try:
            timings: Dict[int, float] = {}
            for w in w_list:
                if w == 1:
                    timings[1] = _time_median_ms(lambda: self(*args, **kwargs))
                else:
                    timings[w] = _time_median_ms(lambda w=w: self(*args, parallel=True, workers=w, **kwargs))

            best_w, best_ms = min(timings.items(), key=lambda kv: kv[1])
            base_ms: Optional[float] = None
            speedup: Optional[float] = None
            if baseline is not None:
                def _run_base() -> Any:
                    try:
                        return baseline(*args, **kwargs)
                    except TypeError:
                        return baseline()

                base_ms = _time_median_ms(_run_base)
                speedup = base_ms / best_ms if best_ms > 0.0 else None
        finally:
            _restore_rw()

        total_bytes = sum(a.nbytes for a in args if isinstance(a, np.ndarray)) + sum(
            v.nbytes for v in kwargs.values() if isinstance(v, np.ndarray)
        )
        bw_gbs = (total_bytes / 1e9) / (best_ms / 1e3) if best_ms > 0.0 and total_bytes > 0 else 0.0

        res: Dict[str, Any] = {
            "kernel": self.name,
            "single_core_ms": timings[1],
            "best_ms": best_ms,
            "best_workers": best_w,
            "timings_ms": timings,
            "baseline_ms": base_ms,
            "speedup": speedup,
            "bandwidth_gb_s": bw_gbs,
            "aliasing_warning": aliasing_warning,
        }
        if print_out:
            sweep_s = "  ".join(f"{w}c={ms:.3f}ms" for w, ms in timings.items())
            base_s = f" | baseline={base_ms:.3f}ms ({speedup:.2f}x)" if base_ms is not None and speedup is not None else ""
            print(f"[kproof.bench] {self.name}: {sweep_s} | best={best_w}c ({best_ms:.3f}ms, {bw_gbs:.1f} GB/s){base_s}")
            if aliasing_warning:
                print(f"  [WARN] {aliasing_warning}")
        return res

    def _estimate_split_workload(self, eff_split: Optional[str], len_vals: Dict[str, int]) -> Tuple[int, int, int]:
        n_elems = int(len_vals.get(eff_split or "", 0))
        split_arrs = self._len_param_arrays.get(eff_split or "", [])
        if split_arrs:
            esz0 = int(self._fields_by_name[split_arrs[0]]["elem_size"])
            bytes_per_elem = sum(int(self._fields_by_name[an]["elem_size"]) for an in split_arrs)
        else:
            esz0 = int(self._ptr_fields[0]["elem_size"]) if self._ptr_fields else 4
            bytes_per_elem = esz0
        return n_elems, esz0, n_elems * max(bytes_per_elem, 1)

    def autotune(
        self,
        *args: Any,
        candidates: Optional[Sequence[int]] = None,
        iters: int = 15,
        warmup: int = 3,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Empirically pick the fastest worker count for this input-size bucket and cache it for `parallel='auto'`.

        Snapshots and restores all mutable (`rw`) NumPy buffers around every trial (outside timing)
        so in-place kernels neither corrupt caller buffers nor diverge during tuning.
        """
        can_par = self._can_auto_parallel
        max_w = _active_pool_workers(self._lib)
        eff_split = self._default_split_param()
        bound, len_vals, _pa, _fv = self._bind_and_validate(args, kwargs)
        _n_elems, _esz0, total_bytes = self._estimate_split_workload(eff_split, len_vals)
        bucket = _working_set_bucket(total_bytes)

        # Snapshot mutable (`rw`) arrays so in-place kernels restore identical input before each trial
        rw_snaps: List[Tuple[np.ndarray, np.ndarray]] = []
        seen_ids: set = set()
        for pf in self._ptr_fields:
            if pf.get("perm") == "rw":
                arr = _unwrap_ndarray(bound[pf["name"]], pf["name"])
                if id(arr) not in seen_ids:
                    seen_ids.add(id(arr))
                    rw_snaps.append((arr, arr.copy()))

        def _restore_rw() -> None:
            for arr, snap in rw_snaps:
                arr[...] = snap

        def _time_median(fn: Callable[[], Any], n_warm: int, n_it: int) -> float:
            for _ in range(n_warm):
                _restore_rw()
                fn()
            samples: List[float] = []
            for _ in range(n_it):
                _restore_rw()
                t0 = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - t0) * 1000.0)
            samples.sort()
            return samples[len(samples) // 2]

        iters = max(1, int(iters))
        warmup = max(0, int(warmup))
        try:
            if not can_par or max_w <= 1:
                t1 = _time_median(lambda: self(*args, **kwargs), warmup, iters)
                self._autotuned_workers = 1
                self._autotuned_workers_by_bucket[bucket] = 1
                if hasattr(self, "_set_autotuned_worker_fast"):
                    try:
                        self._set_autotuned_worker_fast(bucket, 1)
                    except Exception:
                        pass
                return {
                    "kernel": self.name,
                    "best_workers": 1,
                    "best_ms": t1,
                    "timings_ms": {1: t1},
                    "size_bucket": bucket,
                    "working_set_bytes": total_bytes,
                }

            if candidates is None:
                cand_list = [w for w in dict.fromkeys((1, 2, 4, max_w)) if 1 <= w <= max_w]
            else:
                cand_list = list(
                    dict.fromkeys(
                        max(1, min(_validate_size_int(w, "autotune candidate worker", min_val=1), max_w))
                        for w in candidates
                    )
                )
                if not cand_list:
                    cand_list = [1]

            timings: Dict[int, float] = {}
            for w in cand_list:
                fn = (lambda: self(*args, **kwargs)) if w == 1 else (lambda w=w: self(*args, parallel=True, workers=w, **kwargs))
                timings[w] = _time_median(fn, warmup, iters)

            best_w, best_ms = min(timings.items(), key=lambda kv: kv[1])
            self._autotuned_workers = best_w
            self._autotuned_workers_by_bucket[bucket] = best_w
            if hasattr(self, "_set_autotuned_worker_fast"):
                try:
                    self._set_autotuned_worker_fast(bucket, best_w)
                except Exception:
                    pass
            return {
                "kernel": self.name,
                "best_workers": best_w,
                "best_ms": best_ms,
                "timings_ms": timings,
                "size_bucket": bucket,
                "working_set_bytes": total_bytes,
            }
        finally:
            _restore_rw()

    def export_bundle(self) -> str:
        """Export this verified kernel as a self-contained portable `.kbin` JSON bundle
        (machine bytes + contract + proof map + SHA-256 certificate)."""
        _h, reg = self._acquire_native()
        try:
            raw = self._lib.kproof_export_bundle_json(reg, self._key_b)
            if not raw:
                raise KproofError(_last_err(self._lib))
            text = raw.decode("utf-8")
            if '"sdk_meta":' in text:
                return text
            has_meta = bool(
                self._param_order != self._field_names
                or self._f64_scalar_names
                or self._returns_f64_bits
                or self._reduce_op
                or self._reduce_len_param
                or self._compact_ptrs
                or self._compact_len_param
                or self._strict_ptr_dtypes
                or self._auto_parallel_void_param
                or self._void_parallel_forbidden
                or self._full_overwrite_outputs
                or self._streaming
            )
            if has_meta:
                obj = json.loads(text)
                meta_obj = {
                    "param_order": list(self._param_order),
                    "f64_scalars": sorted(self._f64_scalar_names),
                    "returns_f64": bool(self._returns_f64_bits),
                    "reduce_op": self._reduce_op,
                    "reduce_len_param": self._reduce_len_param,
                    "compact_ptrs": list(self._compact_ptrs),
                    "compact_len_param": self._compact_len_param,
                    "ptr_dtypes": dict(sorted(self._strict_ptr_dtypes.items())),
                    "auto_parallel_void_param": self._auto_parallel_void_param,
                    "void_parallel_forbidden": bool(self._void_parallel_forbidden),
                    "full_overwrite_outputs": sorted(self._full_overwrite_outputs),
                    "streaming": bool(self._streaming),
                }
                obj["sdk_meta"] = meta_obj
                meta_canonical = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
                obj["sdk_meta_sha256"] = hashlib.sha256(meta_canonical).hexdigest()
                return json.dumps(obj, allow_nan=False)
            return text
        finally:
            self._release_native()

    def save_verified(self, path: Union[str, Path]) -> Path:
        """Atomically save this verified kernel as a portable `.kbin` bundle on disk."""
        from ._compile import _atomic_write_text

        p = Path(path)
        _atomic_write_text(p, self.export_bundle())
        return p

    def run_new(self, *args: Any, **kwargs: Any) -> Any:
        """Ergonomic prototyping helper: auto-allocates any omitted `mut` output arrays matching the
        inferred length `n`, executes the verified kernel, and returns the allocated output(s).

        Preflights length bounds and input array capacities BEFORE allocating output memory, and
        zero-initializes any output not statically proven to be unconditionally overwritten across
        all `0..n` elements (so stencils, masked outputs, scatter, and compaction kernels never
        expose uninitialized heap memory).
        For hot loops, pre-allocate once and call `kern(...)` directly for zero allocations."""
        # Pop execution dispatch kwargs BEFORE binding kernel fields (unless shadowed by a real field name — P1 #6)
        dispatch_kwargs: Dict[str, Any] = {}
        call_kwargs: Dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in ("parallel", "workers", "reduce", "allow_copy", "flush_denormals") and k not in self._fields_by_name:
                dispatch_kwargs[k] = v
            else:
                call_kwargs[k] = v

        len_to_ptrs: Dict[str, List[str]] = {}
        for f in self.fields:
            if f["kind"] == "ptr" and f.get("len_param"):
                len_to_ptrs.setdefault(f["len_param"], []).append(f["name"])

        bound: Dict[str, Any] = {}
        provided_names = set(call_kwargs.keys())
        # Bind positional args in declared signature order (`_ordered_fields`, C5)
        rw_fields = [f for f in self._ordered_fields if f["kind"] == "ptr" and f.get("perm") == "rw"]
        ro_and_scalar_fields = [f for f in self._ordered_fields if not (f["kind"] == "ptr" and f.get("perm") == "rw")]
        if len(args) + len(call_kwargs) < len(self._ordered_fields):
            non_rw_no_auto_len = [
                f for f in ro_and_scalar_fields
                if not (
                    f["kind"] == "u64"
                    and f["name"] not in self._f64_scalar_names
                    and f["name"] in len_to_ptrs
                    and len(args) + len(call_kwargs) < len(ro_and_scalar_fields)
                )
            ]
            target_order = non_rw_no_auto_len if len(args) <= len(non_rw_no_auto_len) else ro_and_scalar_fields
            for f, v in zip(target_order, args):
                bound[f["name"]] = v
            bound.update(call_kwargs)
        else:
            for f, v in zip(self._ordered_fields, args):
                bound[f["name"]] = v
            bound.update(call_kwargs)

        # Infer AND preflight-validate each length param BEFORE allocating any output buffer!
        inferred_lens: Dict[str, int] = {}
        for f in self._u64_fields:
            lname = f["name"]
            if lname in bound:
                raw_v = bound[lname]
                if isinstance(raw_v, (bool, np.bool_)):
                    raise PreconditionError(f"Length/scalar '{lname}' must be an integer, not bool")
                try:
                    lval = int(operator.index(raw_v))
                except TypeError as exc:
                    raise PreconditionError(
                        f"Length/scalar '{lname}' must be an integer, got {type(raw_v).__name__}"
                    ) from exc
                lo = int(f.get("min_u64", 0))
                hi = int(f.get("max_u64", (1 << 64) - 1))
                if lval < lo or lval > hi:
                    raise PreconditionError(
                        f"Length/scalar '{lname}' = {lval} outside verified contract range [{lo}, {hi}]"
                    )
                inferred_lens[lname] = lval
            elif lname in len_to_ptrs:
                inferred = None
                first_pn = None
                for pn in len_to_ptrs[lname]:
                    if pn in bound and bound[pn] is not None:
                        uarr = _unwrap_ndarray(bound[pn], pn)
                        if uarr.ndim == 0:
                            raise PreconditionError(
                                f"Argument '{pn}' must be at least 1-D (got 0-D scalar ndarray)"
                            )
                        sz = int(uarr.size)
                        if inferred is None:
                            inferred = sz
                            first_pn = pn
                        elif sz != inferred:
                            raise PreconditionError(
                                f"Mismatched buffer lengths for inferred length '{lname}': "
                                f"'{first_pn}' has {inferred} elements, '{pn}' has {sz} elements — "
                                f"pass `{lname}=...` explicitly if partial length is intended"
                            )
                if inferred is not None:
                    lo = int(f.get("min_u64", 0))
                    hi = int(f.get("max_u64", (1 << 64) - 1))
                    if inferred < lo or inferred > hi:
                        raise PreconditionError(
                            f"Inferred length '{lname}' = {inferred} outside verified contract range [{lo}, {hi}]"
                        )
                    inferred_lens[lname] = inferred

        # Enforce max_work_iters BEFORE allocating any output buffer (prevents OOM DoS on untrusted kernels!)
        if self._max_work_iters is not None and inferred_lens:
            _check_max_work_iters(
                list(inferred_lens.items()),
                self._max_work_iters,
                work_terms=self._work_terms,
                max_loop_depth=self._max_loop_depth,
            )

        # Preflight-validate all provided input arrays against requested lengths before allocating outputs
        for pf in self._ptr_fields:
            pn = pf["name"]
            if pn in bound:
                uarr = _unwrap_ndarray(bound[pn], pn)
                if uarr.ndim == 0:
                    raise PreconditionError(
                        f"Argument '{pn}' must be at least 1-D (got 0-D scalar ndarray)"
                    )
                lp = pf.get("len_param", "")
                if lp in inferred_lens and uarr.size < inferred_lens[lp]:
                    raise PreconditionError(
                        f"Buffer '{pn}' has {uarr.size} elements, fewer than '{lp}' = {inferred_lens[lp]}"
                    )

        dtype_by_esize = {1: np.uint8, 4: np.float32, 8: np.float64}
        # Preserve a common N-D input shape (e.g. `(H, W)` / `(B, H, W)`) when all inputs for `lp` match!
        common_nd_shape: Dict[str, Tuple[int, ...]] = {}
        for lname, ptr_names in len_to_ptrs.items():
            shapes = [
                _unwrap_ndarray(bound[pn], pn).shape
                for pn in ptr_names
                if pn in bound and isinstance(bound[pn], np.ndarray)
            ]
            if shapes and len(set(shapes)) == 1 and len(shapes[0]) > 1 and int(np.prod(shapes[0])) == inferred_lens.get(lname, -1):
                common_nd_shape[lname] = shapes[0]

        allocated: List[np.ndarray] = []
        allocated_shapes: List[Optional[Tuple[int, ...]]] = []
        for f in rw_fields:
            fname = f["name"]
            if fname in bound or fname in provided_names:
                continue
            lp = f.get("len_param", "")
            if lp not in inferred_lens:
                raise PreconditionError(
                    f"run_new() could not infer length `{lp}` for output `{fname}`; pass `{lp}=...` or an input array"
                )
            esz = int(f.get("elem_size", 4))
            align = int(f.get("align_bytes", 1))
            dt_name = self._ptr_dtypes.get(fname)
            dt: Any = _KP_DTYPE_TO_NP.get(dt_name, dtype_by_esize.get(esz, np.float32)) if dt_name else dtype_by_esize.get(esz, np.float32)
            # Only skip zero-initialization for outputs statically proven fully overwritten across 0..lp (S10)!
            # Guarantee contract alignment (e.g. 64B for `streaming=True` kernels — P1 #7).
            arr = _alloc_aligned_1d(
                inferred_lens[lp],
                dt,
                align,
                zero=(fname not in self._full_overwrite_outputs),
            )
            bound[fname] = arr
            allocated.append(arr)
            allocated_shapes.append(common_nd_shape.get(lp))

        for lname, lval in inferred_lens.items():
            bound.setdefault(lname, lval)

        ret = self(**bound, **dispatch_kwargs)
        if not allocated:
            return ret
        shaped_alloc = [
            (a.reshape(sh) if sh is not None else a)
            for a, sh in zip(allocated, allocated_shapes)
        ]
        if len(shaped_alloc) == 1:
            return shaped_alloc[0] if self.returns == "void" else (shaped_alloc[0], ret)
        return tuple(shaped_alloc) if self.returns == "void" else (tuple(shaped_alloc), ret)

    def _acquire_native(self) -> Tuple[int, int]:
        lock = getattr(self, "_life_lock", None)
        if lock is None:
            raise KproofError("VerifiedKernel has been closed")
        with lock:
            if self._closing or not self._handle:
                raise KproofError("VerifiedKernel has been closed")
            self._py_in_flight += 1
            return self._handle, self._reg

    def _release_native(self) -> None:
        lock = getattr(self, "_life_lock", None)
        if lock is None:
            return
        to_free_h = 0
        to_free_r = 0
        with lock:
            self._py_in_flight -= 1
            if self._closing and self._py_in_flight == 0:
                to_free_h = self._owned_handle
                to_free_r = self._owned_reg
                self._owned_handle = 0
                self._owned_reg = 0
        if to_free_h or to_free_r:
            self._retire_native(to_free_h, to_free_r)

    def _retire_native(self, h: int, r: int) -> None:
        if not (h or r):
            return
        ext_abi = int(getattr(_KPROOF_EXT, "EXT_ABI_VERSION", 0)) if _KPROOF_EXT is not None else 0
        fc = getattr(self, "_fast_caller", None)
        if ext_abi >= 4 and hasattr(self, "_close_native_fast"):
            try:
                self._close_native_fast(int(h), int(r))
                self._fast_caller = None
                return
            except Exception:
                pass
        elif ext_abi >= 4 and fc is not None and hasattr(fc, "_close_native_fast"):
            try:
                fc._close_native_fast(int(h), int(r))
                self._fast_caller = None
                return
            except Exception:
                pass
        if h:
            self._lib.kproof_kernel_free(h)
        if r:
            self._lib.kproof_registry_free(r)

    def close(self) -> None:
        lock = getattr(self, "_life_lock", None)
        if lock is None:
            return
        to_free_h = 0
        to_free_r = 0
        with lock:
            self._closing = True
            self._handle = 0
            self._reg = 0
            if self._py_in_flight == 0:
                to_free_h = self._owned_handle
                to_free_r = self._owned_reg
                self._owned_handle = 0
                self._owned_reg = 0
        # Retire through `_close_native_fast` BEFORE invalidating so handles are never leaked (`B3`).
        if to_free_h or to_free_r:
            self._retire_native(to_free_h, to_free_r)
        if hasattr(self, "_invalidate_fast"):
            try:
                self._invalidate_fast()
            except Exception:
                pass
        if getattr(self, "_fast_caller", None) is not None:
            try:
                self._fast_caller.invalidate()
            except Exception:
                pass
            self._fast_caller = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        feats = ",".join(self.contract.get("features", [])) or "scalar"
        return (
            f"<VerifiedKernel {self.name!r} features=[{feats}] "
            f"bytes={self.contract.get('code_bytes')} term={self.contract.get('termination')}>"
        )
