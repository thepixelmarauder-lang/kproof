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
    EXPECTED_ABI_VERSION,
    KproofError,
    PreconditionError,
    TIER_MAP,
    VerificationError,
    _HOST_CACHE_SIG,
    _LIB_CACHE_LOCK,
    _MAX_NATIVE_PAR_PTRS,
    __version__,
    _get_lib,
    _last_err,
    _validate_size_int,
    doctor,
)
from ._marshal import (
    _KP_DTYPE_SIZE,
    _KP_DTYPE_TO_NP,
    _detect_pure_compact,
    _detect_pure_elementwise_param,
    _detect_pure_reduce_op,
    _extract_dsl_meta_from_source,
    _extract_kp_ptr_dtypes,
    _normalize_reduce_op,
    _strip_kp_comments,
)
from ._kernel import VerifiedKernel
from ._lower import (
    _PyToKproofLowerer,
    _annotation_to_kproof_param,
    _ast_ann_base_name,
    _ast_ann_to_helper_ty,
)

def _tier_code(tier: str) -> int:
    t = tier.strip().lower()
    if t not in TIER_MAP:
        raise ValueError(f"Unknown tier {tier!r}; expected one of: auto, avx512, avx2, scalar")
    return TIER_MAP[t]


def compile_kasm(
    source: str,
    *,
    tier: str = "auto",
    lib_path: Optional[Union[str, Path]] = None,
    _kproof_source: Optional[str] = None,
    _dsl_meta: Optional[Dict[str, Any]] = None,
) -> VerifiedKernel:
    """Parse, TCB-verify via `kproof-verify`, and W^X-load a `.kasm` kernel string."""
    t0 = time.perf_counter()
    lib, _ = _get_lib(lib_path)
    reg = lib.kproof_registry_new()
    if not reg:
        raise KproofError("kproof_registry_new returned NULL")
    try:
        rc = lib.kproof_registry_set_tier(reg, _tier_code(tier))
        if rc != 0:
            raise KproofError(_last_err(lib))
        key = "k0"
        rc = lib.kproof_register_kasm_str(reg, key.encode("utf-8"), source.encode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise VerificationError.from_ffi_message(_last_err(lib), verify_ms=elapsed_ms)
        raw_json = lib.kproof_kernel_contract_json(reg, key.encode("utf-8"))
        if not raw_json:
            raise KproofError(_last_err(lib))
        contract = json.loads(raw_json.decode("utf-8"))
        return VerifiedKernel(
            lib,
            reg,
            key,
            contract,
            compile_ms=elapsed_ms,
            kproof_source=_kproof_source,
            kasm_source=source,
            tier=tier,
            perf_audit=None,
            dsl_meta=_dsl_meta,
            always_release_gil=True,
        )
    except Exception:
        lib.kproof_registry_free(reg)
        raise


def _cache_dir_path() -> Path:
    env_d = (os.environ.get("KPROOF_CACHE_DIR") or "").strip()
    if env_d:
        return Path(env_d)
    return Path.home() / ".kproof-cache" / "python"


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)
    if isj is not None:
        try:
            if isj(str(path)):
                return True
        except OSError:
            return True
    return False


def _cache_dir_is_safe(cache_dir: Path) -> bool:
    """Reject symlinked/junctioned or (on POSIX) any world-writable cache directories (including 1777)."""
    try:
        if _is_link_or_junction(cache_dir):
            return False
        if os.name == "nt":
            if cache_dir.exists() and not cache_dir.is_dir():
                return False
            return True
        if cache_dir.exists():
            import stat as _stat
            st = cache_dir.lstat()
            if not _stat.S_ISDIR(st.st_mode):
                return False
            if st.st_mode & 0o002:
                warnings.warn(
                    f"kproof: ignoring world-writable KPROOF_CACHE_DIR '{cache_dir}' (use a private user-owned directory, mode 0700).",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return False
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                warnings.warn(
                    f"kproof: ignoring KPROOF_CACHE_DIR '{cache_dir}' not owned by current user.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return False
        return True
    except OSError:
        return False


def _read_regular_text_bounded(path: Path, max_bytes: int, *, require_owner: bool = False) -> str:
    """Open `path` once (rejecting symlinks, junctions & non-regular files without blocking on FIFOs) and read at most `max_bytes` UTF-8 bytes in 64 KiB chunks."""
    if _is_link_or_junction(path):
        raise KproofError(f"Refusing to read symlinked file: {path}")
    # On Windows, `O_NOFOLLOW` is absent; check parent components for symlinks/junctions and
    # compare `lstat` identity before/after `os.open` against `os.fstat(fd)` to close TOCTOU (`L9`).
    pre_lstat = None
    if os.name == "nt":
        cur = path.parent
        seen_parents: set = set()
        while str(cur) not in seen_parents:
            seen_parents.add(str(cur))
            if _is_link_or_junction(cur):
                raise KproofError(f"Refusing to read file under symlinked/junctioned directory: {path}")
            nxt = cur.parent
            if nxt == cur:
                break
            cur = nxt
        try:
            pre_lstat = os.lstat(str(path))
        except OSError:
            pre_lstat = None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        import stat as _stat
        if not _stat.S_ISREG(st.st_mode):
            raise KproofError(f"Refusing to read non-regular file: {path}")
        if os.name == "nt":
            if _is_link_or_junction(path):
                raise KproofError(f"Refusing to read symlinked file: {path}")
            post_lstat = os.lstat(str(path))
            if (
                not _stat.S_ISREG(post_lstat.st_mode)
                or post_lstat.st_ino != st.st_ino
                or post_lstat.st_dev != st.st_dev
                or (pre_lstat is not None and (pre_lstat.st_ino != st.st_ino or pre_lstat.st_dev != st.st_dev))
            ):
                raise KproofError(f"File changed or became a symlink during open: {path}")
        if require_owner and os.name != "nt" and hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise KproofError(f"Refusing to read cache file not owned by current user: {path}")
        if st.st_size > max_bytes:
            raise KproofError(f"File '{path}' exceeds safety size limit ({max_bytes} B)")
        chunks: List[bytes] = []
        total = 0
        chunk_sz = 65536
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                to_read = min(chunk_sz, (max_bytes - total) + 1)
                part = f.read(to_read)
                if not part:
                    break
                total += len(part)
                if total > max_bytes:
                    raise KproofError(f"File '{path}' exceeds safety size limit ({max_bytes} B)")
                chunks.append(part)
    finally:
        os.close(fd)
    raw = b"".join(chunks) if len(chunks) != 1 else chunks[0]
    return raw.decode("utf-8")


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a randomized `O_CREAT|O_EXCL|O_NOFOLLOW` temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(tmp), flags, 0o600)
    try:
        f = os.fdopen(fd, "wb")
    except Exception:
        os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    try:
        with f:
            f.write(data)
            f.flush()
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    try:
        for _attempt in range(8):
            try:
                os.replace(str(tmp), str(path))
                break
            except PermissionError:
                if os.name != "nt" or _attempt == 7:
                    raise
                time.sleep(0.005 * (_attempt + 1))
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def compile_kproof(
    source: str,
    *,
    tier: str = "auto",
    lib_path: Optional[Union[str, Path]] = None,
    cache: Optional[bool] = None,
    _max_work_iters: Optional[int] = None,
    _always_release_gil: bool = False,
) -> VerifiedKernel:
    """Compile `.kp` DSL source to AVX-512 + AVX2 `.kasm`, TCB-verify both, and W^X-load the best host variant."""
    t0 = time.perf_counter()
    lib, _ = _get_lib(lib_path)

    # Explicit `cache=False` ALWAYS disables on-disk cache even when `KPROOF_CACHE_DIR` is set (SEC-52).
    use_cache = bool((os.environ.get("KPROOF_CACHE_DIR") or "").strip()) if cache is None else bool(cache)
    cfile: Optional[Path] = None
    norm_tier = "avx512" if tier.strip().lower() == "avx-512" else tier.strip().lower()
    if use_cache:
        try:
            cdir = _cache_dir_path()
            if _cache_dir_is_safe(cdir):
                lib_id = id(lib)
                with _LIB_CACHE_LOCK:
                    host_sig = _HOST_CACHE_SIG.get(lib_id)
                if host_sig is None:
                    host_info = json.loads(lib.kproof_host_info_json().decode("utf-8"))
                    policy = host_info.get("policy_version", "")
                    abi_v = host_info.get("abi_version", EXPECTED_ABI_VERSION)
                    abi_name = host_info.get("abi", "")
                    feats_sig = ",".join(
                        f"{k}={int(bool(v))}"
                        for k, v in sorted((host_info.get("features") or {}).items())
                    )
                    host_sig = f"{__version__}|abi{abi_v}|{abi_name}|{policy}|{feats_sig}"
                    with _LIB_CACHE_LOCK:
                        _HOST_CACHE_SIG[lib_id] = host_sig
                sim_avx2 = (os.environ.get("KPROOF_SIMULATE_AVX2_ONLY") or "").strip()
                ckey = hashlib.sha256(
                    f"{host_sig}|sim={sim_avx2}|{norm_tier}|{source}".encode("utf-8")
                ).hexdigest()
                cand_cfile = cdir / f"{ckey}.kbin"
                # Keep `cfile` armed for self-healing overwrite unless the existing target is a symlink/non-regular file!
                if not _is_link_or_junction(cand_cfile) and (not cand_cfile.exists() or cand_cfile.is_file()):
                    cfile = cand_cfile
                src_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
                try:
                    cached_kbin = _read_regular_text_bounded(cand_cfile, 512 * 1024, require_owner=True)
                except FileNotFoundError:
                    cached_kbin = None
                except Exception:
                    cached_kbin = None
                if cached_kbin is not None:
                    try:
                        parsed_cache = json.loads(cached_kbin)
                        if not isinstance(parsed_cache, dict):
                            raise KproofError("cache entry is not a JSON object")
                        # Strip wrapper `cache_source_sha256` before handing to Rust `KproofBundle`
                        # (`#[serde(deny_unknown_fields)]`; fixes `B15` 100% cache miss bug!).
                        if parsed_cache.pop("cache_source_sha256", None) != src_sha256:
                            raise KproofError("cache entry source hash mismatch")
                        _lbj = getattr(sys.modules.get(__package__ or ""), "load_bundle_json", load_bundle_json)
                        kern_hit = _lbj(
                            json.dumps(parsed_cache, allow_nan=False),
                            lib_path=lib_path,
                            trust_sdk_meta=True,
                            max_work_iters=_max_work_iters,
                        )
                        kern_hit.kproof_source = source
                        kern_hit.tier = tier
                        kern_hit.compile_ms = (time.perf_counter() - t0) * 1000.0
                        return kern_hit
                    except Exception:
                        # Corrupted/stale/substituted cache entry: fall through to recompile and atomically heal `cfile`.
                        pass
        except Exception:
            cfile = None  # fall back to normal compile cleanly

    reg = lib.kproof_registry_new()
    if not reg:
        raise KproofError("kproof_registry_new returned NULL")
    try:
        rc = lib.kproof_registry_set_tier(reg, _tier_code(tier))
        if rc != 0:
            raise KproofError(_last_err(lib))
        key = "k0"
        key_b = key.encode("utf-8")
        src_b = source.encode("utf-8")
        rc = lib.kproof_register_kproof_str(reg, key_b, src_b)
        if rc != 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raise VerificationError.from_ffi_message(_last_err(lib), verify_ms=elapsed_ms)
        raw_json = lib.kproof_kernel_contract_json(reg, key_b)
        if not raw_json:
            raise KproofError(_last_err(lib))
        contract = json.loads(raw_json.decode("utf-8"))
        dsl_meta: Optional[Dict[str, Any]] = None
        if hasattr(lib, "kproof_kernel_dsl_meta_json"):
            raw_meta = lib.kproof_kernel_dsl_meta_json(reg, key_b)
            if raw_meta:
                dsl_meta = json.loads(raw_meta.decode("utf-8"))

        # Persist pre-encoded `.kbin` bundle on disk cache miss so warm hits skip `.kp`
        # parsing, codegen, and `.kasm` assembly while STILL independently re-verifying
        # every machine instruction through `kproof-verify`!
        if cfile is not None:
            try:
                raw_bundle = lib.kproof_export_bundle_json(reg, key_b)
                if raw_bundle:
                    bobj = json.loads(raw_bundle.decode("utf-8"))
                    bobj["cache_source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
                    _atomic_write_text(cfile, json.dumps(bobj, allow_nan=False))
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerifiedKernel(
            lib,
            reg,
            key,
            contract,
            compile_ms=elapsed_ms,
            kproof_source=source,
            kasm_source=None,
            tier=tier,
            perf_audit=None,
            dsl_meta=dsl_meta,
            max_work_iters=_max_work_iters,
            always_release_gil=_always_release_gil,
        )
    except Exception:
        lib.kproof_registry_free(reg)
        raise


def _validate_max_work_iters_opt(val: Optional[int], caller: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise KproofError(f"{caller}: max_work_iters must be an integer, got {type(val).__name__}")
    out = int(val)
    if out <= 0 or out > 1_000_000_000_000:
        raise KproofError(f"{caller}: max_work_iters ({out}) must be in 1..=1000000000000")
    return out


def load_bundle_json(
    bundle_json: str,
    *,
    lib_path: Optional[Union[str, Path]] = None,
    trust_sdk_meta: bool = False,
    max_work_iters: Optional[int] = None,
    _max_work_iters: Optional[int] = None,
) -> VerifiedKernel:
    """Load and independently TCB-re-verify a portable `.kbin` JSON bundle into executable W^X memory.
    Rejects any tampered code byte, contract edit, proof-map edit, ABI mismatch, or stale policy version.
    Defaults to `trust_sdk_meta=False` (secure by default; ignores non-certified SDK marshalling hints
    unless the caller explicitly opts in with `trust_sdk_meta=True` on trusted first-party bundles).
    Supply `max_work_iters` to enforce a host work budget on reloaded kernels."""
    eff_cap_raw = max_work_iters if max_work_iters is not None else _max_work_iters
    eff_max_work_iters = _validate_max_work_iters_opt(eff_cap_raw, "load_bundle_json")
    if (os.environ.get("KPROOF_UNTRUSTED_BUNDLES") or "").strip().lower() in ("1", "true", "yes"):
        trust_sdk_meta = False
    lib, _ = _get_lib(lib_path)
    t0 = time.perf_counter()
    reg = lib.kproof_registry_new()
    if not reg:
        raise KproofError("kproof_registry_new returned NULL")
    try:
        key = "k0"
        try:
            bundle_b = bundle_json.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise KproofError(f"load_bundle_json: invalid UTF-8 bundle string: {exc}") from exc
        rc = lib.kproof_register_bundle_str(reg, key.encode("utf-8"), bundle_b)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise VerificationError.from_ffi_message(_last_err(lib), verify_ms=elapsed_ms)
        raw_json = lib.kproof_kernel_contract_json(reg, key.encode("utf-8"))
        if not raw_json:
            raise KproofError(_last_err(lib))
        contract = json.loads(raw_json.decode("utf-8"))
        # Restore optional Python marshalling hints from `.kbin` `sdk_meta` ONLY when `trust_sdk_meta=True`.
        # NOTE: `sdk_meta` is validated against `contract` schema, NOT cryptographically certified by `kproof-verify`;
        # defaults to `trust_sdk_meta=False` (`B9`).
        param_order: Optional[List[str]] = None
        f64_scalars: List[str] = []
        returns_f64 = False
        reduce_op: Optional[str] = None
        reduce_len_param: Optional[str] = None
        compact_ptrs: List[str] = []
        compact_len_param: Optional[str] = None
        ptr_dtypes: Dict[str, str] = {}
        auto_parallel_void_param: Optional[str] = None
        # Fail closed when `trust_sdk_meta=False`: never allow untrusted void bundles to bypass parallel-safety checks (P0 #2)!
        void_parallel_forbidden = False
        void_parallel_unknown = not trust_sdk_meta
        full_overwrite_outputs: List[str] = []
        streaming = False
        work_terms: Optional[List[Dict[str, Any]]] = None
        if trust_sdk_meta:
            try:
                parsed_bundle = json.loads(bundle_json)
                meta = parsed_bundle.get("sdk_meta")
                meta_hash = parsed_bundle.get("sdk_meta_sha256")
                if isinstance(meta, dict):
                    if not isinstance(meta_hash, str):
                        raise VerificationError("bundle `sdk_meta` missing required `sdk_meta_sha256` integrity hash")
                    fields_c = contract.get("fields", [])
                    field_names_c = [f["name"] for f in fields_c]
                    ptr_fields_c = [f for f in fields_c if f.get("kind") == "ptr"]
                    used_lens = {f.get("len_param", "") for f in ptr_fields_c}
                    u64_fields_c = {f["name"]: f for f in fields_c if f.get("kind") == "u64"}
                    raw_po = meta.get("param_order")
                    if (
                        isinstance(raw_po, list)
                        and len(raw_po) == len(field_names_c)
                        and all(isinstance(s, str) for s in raw_po)
                        and len(set(raw_po)) == len(field_names_c)
                        and set(raw_po) == set(field_names_c)
                    ):
                        param_order = list(raw_po)
                    raw_f64 = meta.get("f64_scalars", [])
                    if isinstance(raw_f64, list):
                        f64_scalars = list(
                            dict.fromkeys(
                                str(s)
                                for s in raw_f64
                                if isinstance(s, str)
                                and s not in used_lens
                                and s in u64_fields_c
                                and int(u64_fields_c[s].get("min_u64", 0)) == 0
                                and int(u64_fields_c[s].get("max_u64", (1 << 64) - 1)) == (1 << 64) - 1
                            )
                        )
                    u64_names_c = {
                        f["name"]
                        for f in fields_c
                        if f.get("kind") == "u64" and f["name"] not in f64_scalars
                    }
                    returns_f64 = bool(meta.get("returns_f64", False)) and contract.get("returns") == "u64"
                    norm_red = _normalize_reduce_op(meta.get("reduce_op"))
                    len_params_c = {f.get("len_param", "") for f in ptr_fields_c}
                    raw_rlp = meta.get("reduce_len_param")
                    if (
                        norm_red in ("sum", "min", "max")
                        and contract.get("returns") in ("f32", "u64")
                        and ptr_fields_c
                        and all(f.get("perm") == "ro" for f in ptr_fields_c)
                    ):
                        if isinstance(raw_rlp, str) and raw_rlp in u64_names_c and raw_rlp in len_params_c:
                            reduce_op = norm_red
                            reduce_len_param = raw_rlp
                        elif len(len_params_c) == 1 and "" not in len_params_c:
                            reduce_op = norm_red
                            reduce_len_param = next(iter(len_params_c))
                    raw_cmp = meta.get("compact_ptrs")
                    raw_clp = meta.get("compact_len_param")
                    rw_ptr_names = {f["name"] for f in ptr_fields_c if f.get("perm") == "rw"}
                    rw_lens_c = {f.get("len_param", "") for f in ptr_fields_c if f.get("perm") == "rw"}
                    if (
                        reduce_op is None
                        and isinstance(raw_cmp, list)
                        and 1 <= len(raw_cmp) <= _MAX_NATIVE_PAR_PTRS
                        and contract.get("returns") == "u64"
                        and not returns_f64
                        and all(isinstance(s, str) and s in rw_ptr_names for s in raw_cmp)
                    ):
                        if isinstance(raw_clp, str) and raw_clp in u64_names_c and rw_lens_c == {raw_clp}:
                            compact_ptrs = list(dict.fromkeys(raw_cmp))
                            compact_len_param = raw_clp
                        elif len(len_params_c) == 1 and "" not in len_params_c:
                            compact_ptrs = list(dict.fromkeys(raw_cmp))
                            compact_len_param = next(iter(len_params_c))
                    raw_dts = meta.get("ptr_dtypes")
                    if isinstance(raw_dts, dict):
                        ptr_by_name = {f["name"]: int(f.get("elem_size", 4)) for f in ptr_fields_c}
                        for pn, dts in raw_dts.items():
                            if (
                                isinstance(pn, str)
                                and isinstance(dts, str)
                                and pn in ptr_by_name
                                and _KP_DTYPE_SIZE.get(dts) == ptr_by_name[pn]
                            ):
                                ptr_dtypes[pn] = dts
                    void_parallel_forbidden = bool(meta.get("void_parallel_forbidden", False))
                    raw_ap = meta.get("auto_parallel_void_param")
                    if (
                        isinstance(raw_ap, str)
                        and not void_parallel_forbidden
                        and contract.get("returns") == "void"
                        and raw_ap in u64_names_c
                        and rw_lens_c == {raw_ap}
                    ):
                        auto_parallel_void_param = raw_ap
                    # Never skip zero-initializing freshly allocated `run_new()` buffers based on uncertified
                    # bundle `sdk_meta.full_overwrite_outputs` (prevents uninitialized-heap disclosure from forged `.kbin`!).
                    full_overwrite_outputs = []
                    streaming = bool(meta.get("streaming", False))
                    raw_wt = meta.get("work_terms")
                    if isinstance(raw_wt, list) and raw_wt:
                        wt_ok: List[Dict[str, Any]] = []
                        for t in raw_wt:
                            if isinstance(t, dict):
                                facs = [s for s in t.get("factors", ()) if isinstance(s, str) and s in u64_names_c]
                                cm = max(1, int(t.get("const_mult", 1)))
                                wt_ok.append({"factors": facs, "const_mult": cm})
                        if wt_ok:
                            work_terms = wt_ok
            except VerificationError:
                raise
            except Exception:
                pass
        return VerifiedKernel(
            lib,
            reg,
            key,
            contract,
            compile_ms=elapsed_ms,
            tier="bundle",
            perf_audit=None,
            param_order=param_order,
            f64_scalar_names=f64_scalars,
            returns_f64_bits=returns_f64,
            reduce_op=reduce_op,
            reduce_len_param=reduce_len_param,
            compact_ptrs=compact_ptrs,
            compact_len_param=compact_len_param,
            ptr_dtypes=ptr_dtypes,
            auto_parallel_void_param=auto_parallel_void_param,
            void_parallel_forbidden=void_parallel_forbidden,
            void_parallel_unknown=void_parallel_unknown,
            full_overwrite_outputs=full_overwrite_outputs,
            streaming=streaming,
            max_work_iters=eff_max_work_iters,
            work_terms=work_terms,
            always_release_gil=True,
        )
    except Exception:
        lib.kproof_registry_free(reg)
        raise


def load_verified(
    path: Union[str, Path],
    *,
    lib_path: Optional[Union[str, Path]] = None,
    trust_sdk_meta: bool = False,
    max_work_iters: Optional[int] = None,
) -> VerifiedKernel:
    """Load and independently TCB-re-verify a portable `.kbin` verified kernel bundle from disk (512 KiB cap).
    Defaults to `trust_sdk_meta=False`; pass `max_work_iters` to enforce a host runtime work budget."""
    p = Path(path)
    text = _read_regular_text_bounded(p, 512 * 1024)
    return load_bundle_json(
        text,
        lib_path=lib_path,
        trust_sdk_meta=trust_sdk_meta,
        max_work_iters=max_work_iters,
    )


def _looks_like_python_kernel(source: str) -> bool:
    """Detect restricted Python `def ...` source (ignoring blank lines, `#` comments, and a module docstring)."""
    s = source.lstrip()
    lines = s.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        break
    if idx >= len(lines):
        return False
    rest = "\n".join(lines[idx:]).lstrip()
    for q in ('"""', "'''"):
        if rest.startswith(q):
            end_q = rest.find(q, 3)
            if end_q > 0:
                rest = rest[end_q + 3 :].lstrip()
                while rest.startswith("#"):
                    nl = rest.find("\n")
                    rest = "" if nl < 0 else rest[nl + 1 :].lstrip()
            break
    return bool(re.match(r"^def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", rest, flags=re.ASCII))


_UNTRUSTED_PY_ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.If,
    ast.Return,
    ast.Break,
    ast.Pass,
    ast.Expr,
    ast.Name,
    ast.Constant,
    ast.Subscript,
    ast.Attribute,
    ast.UnaryOp,
    ast.BinOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)
_UNTRUSTED_PY_MAX_NODES = 2048
_UNTRUSTED_PY_MAX_DEPTH = 32
_UNTRUSTED_PY_MAX_FUNCS = 16
_UNTRUSTED_PY_ALLOWED_MOD_PREFIXES = ("math", "np", "numpy", "kproof", "kp")


def _validate_untrusted_py_ast(tree: ast.Module) -> List[ast.FunctionDef]:
    """Strictly allowlist AST nodes, depth, node count, attributes & names on untrusted Python kernel source.
    NEVER calls `eval`, `exec`, or inspects host globals."""
    node_count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > _UNTRUSTED_PY_MAX_NODES:
            raise KproofError(
                f"untrusted Python AST exceeds safety cap of {_UNTRUSTED_PY_MAX_NODES} nodes"
            )
        if depth > _UNTRUSTED_PY_MAX_DEPTH:
            raise KproofError(
                f"untrusted Python AST nesting depth exceeds safety cap of {_UNTRUSTED_PY_MAX_DEPTH}"
            )
        if not isinstance(node, _UNTRUSTED_PY_ALLOWED_NODES):
            ln = getattr(node, "lineno", "?")
            if isinstance(node, ast.While):
                raise KproofError(
                    f"line {ln}: `while` loops are forbidden in verified kernels (unbounded termination) — "
                    f"fix: use a bounded `for step in range(K):` (`1 <= K <= 32`) with `if converged: break`"
                )
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                raise KproofError(
                    f"line {ln}: `import` statements are forbidden in untrusted Python kernels — "
                    f"math builtins (`sqrt`, `exp`, `log`, `sin`, `cos`, `abs`, `min`, `max`, `clamp`, `norm_cdf`, `math.*`) are already available"
                )
            raise KproofError(
                f"line {ln}: unsupported Python construct `{type(node).__name__}` in untrusted Python kernel"
            )
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or not node.id.isascii():
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: forbidden identifier `{node.id}` in untrusted Python kernel"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or not node.attr.isascii():
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: forbidden attribute access `.{node.attr}` in untrusted Python kernel"
                )
            if not isinstance(node.value, ast.Name):
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: chained attribute access is forbidden in untrusted Python kernels"
                )
            if node.value.id not in _UNTRUSTED_PY_ALLOWED_MOD_PREFIXES and node.attr != "emit":
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: attribute `{node.value.id}.{node.attr}` is not allowed "
                    f"(allowed: `math.*`, `np.*`, `kproof.*`, or `out.emit(...)`)"
                )
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, type(None))):
                raise KproofError(
                    f"line {getattr(node, 'lineno', '?')}: unsupported literal type `{type(node.value).__name__}`"
                )
        elif isinstance(node, ast.FunctionDef):
            ln = getattr(node, "lineno", "?")
            if node.decorator_list:
                raise KproofError(
                    f"line {ln}: decorators are not allowed on untrusted Python kernel functions"
                )
            if node.name.startswith("_") or not node.name.isascii():
                raise KproofError(
                    f"line {ln}: invalid function name `{node.name}` (must be ASCII and not start with `_`)"
                )
            args = node.args
            if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults or args.kw_defaults:
                raise KproofError(
                    f"line {ln}: function `{node.name}` must use simple positional typed parameters (no defaults, `*args`, or `**kwargs`)"
                )
            for a in args.args:
                if a.arg.startswith("__") or not a.arg.isascii():
                    raise KproofError(f"line {ln}: forbidden parameter name `{a.arg}`")
        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1)

    walk(tree, 0)

    body = list(tree.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        raise KproofError("untrusted Python source must define at least one `def kernel_name(...):` function")
    if len(body) > _UNTRUSTED_PY_MAX_FUNCS:
        raise KproofError(
            f"untrusted Python source defines {len(body)} top-level items (max {_UNTRUSTED_PY_MAX_FUNCS} functions)"
        )
    funcs: List[ast.FunctionDef] = []
    for st in body:
        if not isinstance(st, ast.FunctionDef):
            raise KproofError(
                f"line {getattr(st, 'lineno', '?')}: untrusted Python source may only contain top-level `def` functions (got `{type(st).__name__}`)"
            )
        funcs.append(st)
    return funcs


def _ast_ann_to_kproof_param(pname: str, ann: Optional[ast.expr], *, is_f64_kernel: bool) -> str:
    """Pure-AST (zero-eval) parameter annotation decoder for untrusted Python kernels."""
    if ann is None:
        raise KproofError(
            f"Parameter `{pname}` is missing a type annotation — "
            f"use e.g. `f32['n']`, `mut_f32['n']`, `f64['n']`, `mut_f64['n']`, `u32['n']`, `u8['n']`, `float`, or `int`"
        )
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return _annotation_to_kproof_param(pname, ann.value, is_f64_kernel=is_f64_kernel)
    if isinstance(ann, ast.Subscript):
        base = _ast_ann_base_name(ann.value)
        arr_map = {
            "f32": "f32", "kproof.f32": "f32", "kp.f32": "f32",
            "ro_f32": "f32", "kproof.ro_f32": "f32", "kp.ro_f32": "f32",
            "mut_f32": "mut f32", "kproof.mut_f32": "mut f32", "kp.mut_f32": "mut f32",
            "f64": "f64", "kproof.f64": "f64", "kp.f64": "f64",
            "mut_f64": "mut f64", "kproof.mut_f64": "mut f64", "kp.mut_f64": "mut f64",
            "u32": "u32", "kproof.u32": "u32", "kp.u32": "u32",
            "mut_u32": "mut u32", "kproof.mut_u32": "mut u32", "kp.mut_u32": "mut u32",
            "u8": "u8", "kproof.u8": "u8", "kp.u8": "u8",
            "mut_u8": "mut u8", "kproof.mut_u8": "mut u8", "kp.mut_u8": "mut u8",
        }
        if base in arr_map:
            sl = ann.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str) and sl.value.isidentifier() and sl.value.isascii():
                return f"{pname}: {arr_map[base]}[{sl.value}]"
            if isinstance(sl, ast.Name) and sl.id.isidentifier() and sl.id.isascii():
                return f"{pname}: {arr_map[base]}[{sl.id}]"
            raise KproofError(
                f"Parameter `{pname}` array annotation must specify a length identifier like `f32['n']`"
            )
    base = _ast_ann_base_name(ann)
    if base in ("f64", "kproof.f64", "kp.f64", "np.float64", "numpy.float64"):
        return f"{pname}: f64"
    if base in ("float", "f32", "kproof.f32", "kp.f32", "kproof.scalar_f32", "kp.scalar_f32", "np.float32", "numpy.float32"):
        return f"{pname}: {'f64' if (is_f64_kernel and base == 'float') else 'f32'}"
    if base in ("int", "len", "len_t", "kproof.len_t", "kp.len_t"):
        return f"{pname}: len"
    raise KproofError(
        f"Unsupported parameter annotation for `{pname}` in untrusted Python kernel — "
        f"use `f32['n']`, `mut_f32['n']`, `f64['n']`, `mut_f64['n']`, `u32['n']`, `mut_u32['n']`, `u8['n']`, `mut_u8['n']`, `float`, `f64`, or `int`"
    )


def _ast_ann_to_ret_str(ann: Optional[ast.expr], *, is_f64_kernel: bool) -> str:
    if ann is None:
        return ""
    if isinstance(ann, ast.Constant) and ann.value is None:
        return ""
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        s = ann.value.strip()
        if s in ("None", "void"):
            return ""
        if s in ("f64", "kproof.f64", "np.float64"):
            return " -> f64"
        if s in ("float", "f32", "kproof.f32", "np.float32"):
            return " -> f64" if (is_f64_kernel and s == "float") else " -> f32"
        if s in ("int", "u64", "np.uint64"):
            return " -> u64"
    base = _ast_ann_base_name(ann)
    if base in ("None", "void"):
        return ""
    if base in ("f64", "kproof.f64", "kp.f64", "np.float64", "numpy.float64"):
        return " -> f64"
    if base in ("float", "f32", "kproof.f32", "kp.f32", "np.float32", "numpy.float32"):
        return " -> f64" if (is_f64_kernel and base == "float") else " -> f32"
    if base in ("int", "u64", "np.uint64", "numpy.uint64"):
        return " -> u64"
    raise KproofError(
        "Unsupported return annotation on untrusted Python kernel (expected `None`, `float`, `f32`, `f64`, or `int`/`u64`)"
    )


def lower_untrusted_python(
    source: str,
    *,
    max_elems: int = 1_048_576,
    max_bytes: int = 16384,
    max_source_bytes: int = 65536,
    fast_math: bool = True,
    streaming: bool = False,
) -> str:
    """Strictly pure-AST lowerer converting an untrusted restricted-Python kernel string into `.kp` DSL.

    Zero `eval()`, zero `exec()`, zero host `globals()` access:
    - Caps source UTF-8 bytes (`max_source_bytes <= 262144`), AST nodes (`<= 2048`), and AST depth (`<= 32`).
    - Allows multiple pure scalar helper `def`s followed by the kernel `def` (last function),
      typed with `f32['n']`/`mut_f32['n']`/`f64['n']`/`mut_f64['n']`/`u32['n']`/`u8['n']`, `float`, `int`.
    - Supports `for i in range(len(x)):`, `for step in range(K): ... if cond: break`, `if/elif/else`,
      `out.emit(val)`, `math.*`/`np.*` lane builtins, and pure helper calls.
    """
    if not isinstance(source, str) or not source.strip():
        raise KproofError("lower_untrusted_python: source must be a non-empty Python string")
    if "\x00" in source:
        raise KproofError("lower_untrusted_python: source must not contain NUL bytes")
    if isinstance(max_source_bytes, (bool, np.bool_)) or not isinstance(max_source_bytes, (int, np.integer)):
        raise KproofError("lower_untrusted_python: max_source_bytes must be an integer")
    msb = int(max_source_bytes)
    if msb <= 0 or msb > 262144:
        raise KproofError(f"lower_untrusted_python: max_source_bytes ({msb}) must be in 1..=262144")
    try:
        src_utf8_len = len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise KproofError(f"lower_untrusted_python: source contains invalid UTF-8 / lone surrogates: {exc}") from exc
    if src_utf8_len > msb:
        raise KproofError(
            f"lower_untrusted_python: source size ({src_utf8_len} B) exceeds limit ({msb} B)"
        )
    if isinstance(max_elems, (bool, np.bool_)) or not isinstance(max_elems, (int, np.integer)):
        raise KproofError("lower_untrusted_python: max_elems must be an integer")
    me = int(max_elems)
    if me <= 0 or me > 67_108_864:
        raise KproofError(f"lower_untrusted_python: max_elems ({me}) must be in 1..=67108864")
    if isinstance(max_bytes, (bool, np.bool_)) or not isinstance(max_bytes, (int, np.integer)):
        raise KproofError("lower_untrusted_python: max_bytes must be an integer")
    mb = int(max_bytes)
    if mb <= 0 or mb > 32768:
        raise KproofError(f"lower_untrusted_python: max_bytes ({mb}) must be in 1..=32768")

    try:
        tree = ast.parse(textwrap.dedent(source), mode="exec")
    except SyntaxError as exc:
        raise KproofError(f"line {exc.lineno or '?'}: Python syntax error: {exc.msg}") from exc
    except (ValueError, RecursionError) as exc:
        raise KproofError(f"lower_untrusted_python: rejected malformed or overly deep Python input: {exc}") from exc

    funcs = _validate_untrusted_py_ast(tree)
    helper_defs = funcs[:-1]
    kdef = funcs[-1]
    if not (kdef.name.isidentifier() and kdef.name.isascii()):
        raise KproofError(f"lower_untrusted_python: invalid non-ASCII kernel name {kdef.name!r}")
    for a in kdef.args.args:
        if not (a.arg.isidentifier() and a.arg.isascii()):
            raise KproofError(f"lower_untrusted_python: invalid non-ASCII parameter name {a.arg!r}")

    prelim_decls: List[str] = []
    for a in kdef.args.args:
        prelim_decls.append(_ast_ann_to_kproof_param(a.arg, a.annotation, is_f64_kernel=False))
    prelim_ret = _ast_ann_to_ret_str(kdef.returns, is_f64_kernel=False)
    is_f64_kernel = (
        any(re.search(r":\s*(?:mut\s+)?f64(?:\[|\s*$)", d) is not None for d in prelim_decls)
        or prelim_ret == " -> f64"
    )
    param_decls = [
        _ast_ann_to_kproof_param(a.arg, a.annotation, is_f64_kernel=is_f64_kernel)
        for a in kdef.args.args
    ]
    declared_names = {a.arg for a in kdef.args.args}
    array_len_map: Dict[str, str] = {}
    u32_arrays: set = set()
    for decl in param_decls:
        m_arr = re.match(r"^\s*(\w+)\s*:\s*(?:mut\s+)?(f32|u32|f64|u8)\s*\[\s*(\w+)\s*\]\s*$", decl)
        if m_arr:
            aname, ety, lnm = m_arr.group(1), m_arr.group(2), m_arr.group(3)
            array_len_map[aname] = lnm
            if ety == "u32":
                u32_arrays.add(aname)
    for ln_name in dict.fromkeys(array_len_map.values()):
        if ln_name not in declared_names:
            param_decls.append(f"{ln_name}: len")
            declared_names.add(ln_name)
    param_decls = [re.sub(r":\s*len\s*$", f": len(0..={me})", d) for d in param_decls]
    ret_str = _ast_ann_to_ret_str(kdef.returns, is_f64_kernel=is_f64_kernel)

    kbody = list(kdef.body)
    if (
        kbody
        and isinstance(kbody[0], ast.Expr)
        and isinstance(kbody[0].value, ast.Constant)
        and isinstance(kbody[0].value.value, str)
    ):
        kbody = kbody[1:]
    nested_helpers: List[ast.FunctionDef] = []
    main_stmts: List[ast.stmt] = []
    for st in kbody:
        if isinstance(st, ast.FunctionDef):
            nested_helpers.append(st)
        else:
            main_stmts.append(st)
    all_helpers = helper_defs + nested_helpers

    lines: List[str] = [f"max_bytes {mb}"]
    if not fast_math:
        lines.append("fp exact")
    if streaming:
        lines.append("streaming")

    default_scalar_ty = "f64" if is_f64_kernel else "f32"
    for hdef in all_helpers:
        h_params: List[str] = []
        h_u32_locals: set = set()
        h_param_names: set = set()
        for a in hdef.args.args:
            hty = _ast_ann_to_helper_ty(a.annotation, default_ty=default_scalar_ty)
            h_params.append(f"{a.arg}: {hty}")
            h_param_names.add(a.arg)
            if hty == "u32":
                h_u32_locals.add(a.arg)
        h_ret = _ast_ann_to_helper_ty(hdef.returns, default_ty=default_scalar_ty)
        lines.append(f"fn {hdef.name}({', '.join(h_params)}) -> {h_ret} {{")
        h_lowerer = _PyToKproofLowerer.__new__(_PyToKproofLowerer)
        h_lowerer._ns = {}
        h_lowerer._is_f64_kernel = is_f64_kernel
        h_lowerer._array_len_map = {}
        h_lowerer._u32_arrays = set()
        h_lowerer._u32_locals = h_u32_locals
        h_lowerer._param_names = h_param_names
        h_lowerer._local_names = set(h_param_names)
        h_lowerer._in_const_loop = False
        h_body = list(hdef.body)
        if (
            h_body
            and isinstance(h_body[0], ast.Expr)
            and isinstance(h_body[0].value, ast.Constant)
            and isinstance(h_body[0].value.value, str)
        ):
            h_body = h_body[1:]
        h_lowerer._emit_block(h_body, lines, indent="    ", defined=set(h_param_names))
        lines.append("}")

    lines.append(f"kernel {kdef.name}({', '.join(param_decls)}){ret_str} {{")
    k_lowerer = _PyToKproofLowerer.__new__(_PyToKproofLowerer)
    k_lowerer._ns = {}
    k_lowerer._is_f64_kernel = is_f64_kernel
    k_lowerer._array_len_map = array_len_map
    k_lowerer._u32_arrays = u32_arrays
    k_lowerer._u32_locals = set()
    k_lowerer._param_names = set(declared_names)
    k_lowerer._local_names = set()
    k_lowerer._in_const_loop = False
    k_lowerer._emit_block(main_stmts, lines, indent="    ", defined=set(), is_void_top_level=(ret_str == ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def compile_untrusted(
    source: str,
    *,
    max_elems: int = 1_048_576,
    max_bytes: int = 16384,
    max_source_bytes: int = 65536,
    max_work_iters: Optional[int] = None,
    syntax: str = "auto",
    fast_math: bool = True,
    streaming: bool = False,
    tier: str = "auto",
    lib_path: Optional[Union[str, Path]] = None,
) -> VerifiedKernel:
    """Compile and TCB-verify untrusted or AI-synthesized `.kp` OR restricted-Python (`def ...:`) source
    with strict DoS resource caps:
    - caps UTF-8 source text size (`max_source_bytes <= 262144`, default 64 KiB) and machine-code size (`max_bytes <= 32768`),
    - when `syntax="python"` (or `syntax="auto"` on `def ...:`), lowers strictly via `lower_untrusted_python`
      (pure `ast.parse()`, zero `eval`/`exec`, capped AST nodes/depth, allowlisted AST nodes only),
    - injects explicit `len(0..=max_elems)` bounds on unbounded `len` parameters so a hostile caller
      cannot pass `n = 10_000_000_000` to stall a server thread,
    - independently verifies every emitted x86-64 instruction via `kproof-verify` before W^X mapping."""
    if not isinstance(source, str) or not source.strip():
        raise KproofError("compile_untrusted: source must be a non-empty `.kp` or restricted-Python string")
    if syntax not in ("auto", "kp", "python"):
        raise KproofError(f"compile_untrusted: syntax must be 'auto', 'kp', or 'python', got {syntax!r}")
    if "\x00" in source:
        raise KproofError("compile_untrusted: source must not contain NUL bytes")
    if isinstance(max_source_bytes, (bool, np.bool_)) or not isinstance(max_source_bytes, (int, np.integer)):
        raise KproofError(f"compile_untrusted: max_source_bytes must be an integer, got {type(max_source_bytes).__name__}")
    max_source_bytes_i = int(max_source_bytes)
    if max_source_bytes_i <= 0 or max_source_bytes_i > 262144:
        raise KproofError(f"compile_untrusted: max_source_bytes ({max_source_bytes_i}) must be in 1..=262144")
    if not isinstance(fast_math, bool):
        raise KproofError(f"compile_untrusted: fast_math must be a bool, got {type(fast_math).__name__}")
    if not isinstance(streaming, bool):
        raise KproofError(f"compile_untrusted: streaming must be a bool, got {type(streaming).__name__}")
    try:
        src_bytes = len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise KproofError(f"compile_untrusted: source contains invalid UTF-8 / lone surrogates: {exc}") from exc
    if src_bytes > max_source_bytes_i:
        raise KproofError(
            f"compile_untrusted: source size ({src_bytes} B) exceeds untrusted limit ({max_source_bytes_i} B)",
            owner="host_policy",
        )
    if isinstance(max_elems, (bool, np.bool_)) or not isinstance(max_elems, (int, np.integer)):
        raise KproofError(f"compile_untrusted: max_elems must be an integer, got {type(max_elems).__name__}")
    max_elems_i = int(max_elems)
    if max_elems_i <= 0 or max_elems_i > 67_108_864:
        raise KproofError(f"compile_untrusted: max_elems ({max_elems_i}) must be in 1..=67108864")
    if isinstance(max_bytes, (bool, np.bool_)) or not isinstance(max_bytes, (int, np.integer)):
        raise KproofError(f"compile_untrusted: max_bytes must be an integer, got {type(max_bytes).__name__}")
    max_bytes_i = int(max_bytes)
    if max_bytes_i <= 0 or max_bytes_i > 32768:
        raise KproofError(f"compile_untrusted: max_bytes ({max_bytes_i}) must be in 1..=32768")
    max_work_iters_i: Optional[int] = None
    if max_work_iters is not None:
        if isinstance(max_work_iters, (bool, np.bool_)) or not isinstance(max_work_iters, (int, np.integer)):
            raise KproofError(
                f"compile_untrusted: max_work_iters must be an integer, got {type(max_work_iters).__name__}"
            )
        max_work_iters_i = int(max_work_iters)
        if max_work_iters_i <= 0 or max_work_iters_i > 1_000_000_000_000:
            raise KproofError(
                f"compile_untrusted: max_work_iters ({max_work_iters_i}) must be in 1..=1000000000000"
            )

    if syntax == "python" or (syntax == "auto" and _looks_like_python_kernel(source)):
        source = lower_untrusted_python(
            source,
            max_elems=max_elems_i,
            max_bytes=max_bytes_i,
            max_source_bytes=max_source_bytes_i,
            fast_math=fast_math,
            streaming=streaming,
        )

    # Strip comments linearly (zero ReDoS), strip top-level `max_bytes <int|hex>` once, and reject
    # any residual `\bmax_bytes\b` (catches nested smuggling like `max_bytes max_bytes 1 1048576` pre-compile!).
    no_comments = _strip_kp_comments(source)
    # Enforce `fast_math=False` and `streaming=False` on `.kp` input too (`B8`), not only Python syntax!
    if not fast_math:
        if re.search(r"\bfp\s+(?!exact\b)", no_comments, flags=re.ASCII):
            raise KproofError("compile_untrusted: non-exact `fp` directive forbidden when fast_math=False")
    if not streaming:
        if re.search(r"\bstreaming\b", no_comments, flags=re.ASCII):
            raise KproofError("compile_untrusted: `streaming` directive forbidden when streaming=False")
    _INT_LIT = r"(?:0[xX][0-9a-fA-F_]+|[0-9][0-9_]*)"
    cleaned = re.sub(rf"\bmax_bytes\s+{_INT_LIT}\s*;?", " ", no_comments, flags=re.ASCII)
    if re.search(r"\bmax_bytes\b", cleaned, flags=re.ASCII):
        raise KproofError("compile_untrusted: malformed or smuggled `max_bytes` directive rejected")

    def _parse_kp_int(lit: str) -> int:
        s = lit.replace("_", "")
        try:
            if s.startswith(("0x", "0X")):
                return int(s, 16)
            return int(s, 10)
        except ValueError as exc:
            raise KproofError(f"compile_untrusted: invalid integer literal {lit!r}") from exc

    def _clamp_len_param(m: re.Match) -> str:
        prefix = m.group(1)
        lo_s, hi_s = m.group(2), m.group(3)
        if lo_s is not None and hi_s is not None:
            lo = _parse_kp_int(lo_s)
            hi = min(_parse_kp_int(hi_s), max_elems_i)
            if lo > hi:
                raise KproofError(f"compile_untrusted: parameter lower bound {lo} exceeds max_elems {max_elems_i}")
            return f"{prefix}len({lo}..={hi})"
        return f"{prefix}len(0..={max_elems_i})"

    bounded = re.sub(
        rf"(:\s*)len(?:\s*\(\s*({_INT_LIT})\s*\.\.=\s*({_INT_LIT})\s*\))?(?=\s*[,)])",
        _clamp_len_param,
        cleaned,
        flags=re.ASCII,
    )
    prefix_lines = [f"max_bytes {max_bytes_i}"]
    if not fast_math and not re.search(r"\bfp\s+exact\b", bounded, flags=re.ASCII):
        prefix_lines.append("fp exact")
    if streaming and not re.search(r"\bstreaming\b", bounded, flags=re.ASCII):
        prefix_lines.append("streaming")
    wrapped = "\n".join(prefix_lines) + "\n" + bounded
    kern = compile_kproof(
        wrapped,
        tier=tier,
        lib_path=lib_path,
        cache=False,
        _max_work_iters=max_work_iters_i,
        _always_release_gil=True,
    )
    # Defense-in-depth: independently audit ALL `u64` fields and `streaming` policy in the verified kernel!
    try:
        if not streaming and kern._streaming:
            raise VerificationError("compile_untrusted: kernel enabled `streaming` despite streaming=False")
        actual_bytes = int(kern.contract.get("code_bytes", 0))
        if actual_bytes > max_bytes_i:
            raise VerificationError(
                f"compile_untrusted: verified code size ({actual_bytes} B) exceeds max_bytes ({max_bytes_i} B)"
            )
        used_lens = {f.get("len_param", "") for f in kern.contract.get("fields", []) if f.get("kind") == "ptr"}
        for cf in kern.contract.get("fields", []):
            if cf.get("kind") != "u64":
                continue
            cname = cf.get("name", "")
            # Every pointer len_param AND every non-f64 scalar u64 MUST satisfy `max_u64 <= max_elems`!
            if cname in used_lens or cname not in kern._f64_scalar_names:
                hi = int(cf.get("max_u64", 1 << 64))
                if hi > max_elems_i:
                    raise VerificationError(
                        f"compile_untrusted: parameter `{cname}` max_u64 ({hi}) exceeds max_elems ({max_elems_i})"
                    )
    except Exception:
        kern.close()
        raise
    return kern
