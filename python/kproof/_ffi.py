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

try:
    from . import _kproof_ext as _KPROOF_EXT  # type: ignore[attr-defined]
except Exception:
    _KPROOF_EXT = None

__version__ = "0.19.0"
EXPECTED_ABI_VERSION = 19
EXPECTED_EXT_ABI_VERSION = 5
_EXT_FALLBACK_WARNED = False

# ---------------------------------------------------------------------------
# Errors & 4-Way Rejection Ownership (`author`, `compiler`, `verifier`, `host_policy`)
# ---------------------------------------------------------------------------

ERROR_OWNERS: Tuple[str, ...] = ("author", "compiler", "verifier", "host_policy")

_OWNER_TAG_RE = re.compile(r"\[owner=(author|compiler|verifier|host_policy)\]")

_DIAG_CODE_OWNER: Dict[str, str] = {
    # HostPolicy
    "CodeTooLarge": "host_policy",
    "MissingCpuFeature": "host_policy",
    "PathBudgetExceeded": "host_policy",
    "CacheIntegrityError": "host_policy",
    # Verifier
    "MissingLoopInvariant": "verifier",
    "InvalidLoopInvariant": "verifier",
    "InvariantEntryNotSatisfied": "verifier",
    "InvariantNotPreserved": "verifier",
    "VariantNotDecreasing": "verifier",
    "OutOfBoundsAccess": "verifier",
    "AlignmentNotProven": "verifier",
    "IndexScalingOverflow": "verifier",
    # Author
    "InvalidContract": "author",
    "EmptyCode": "author",
    "DecodeError": "author",
    "ForbiddenInsn": "author",
    "StackMutationForbidden": "author",
    "StackUnderflow": "author",
    "StackDepthExceeded": "author",
    "UnbalancedStack": "author",
    "MidInsnJump": "author",
    "JumpOutOfBounds": "author",
    "MissingTerminator": "author",
    "UninitRegRead": "author",
    "UninitVecRead": "author",
    "InvalidPointerBase": "author",
    "WriteToReadOnly": "author",
    "CalleeSavedClobber": "author",
    "InvalidReturnValue": "author",
}


def classify_error_owner(
    message: str,
    *,
    code: Optional[str] = None,
    is_precondition: bool = False,
    is_verification: bool = False,
) -> str:
    """Classify a kproof rejection into its 4-way remediation owner:
    `'author'`, `'compiler'`, `'verifier'`, or `'host_policy'`."""
    m_tag = _OWNER_TAG_RE.search(message)
    if m_tag:
        return m_tag.group(1)
    if code and code in _DIAG_CODE_OWNER:
        return _DIAG_CODE_OWNER[code]
    low = message.lower()
    if any(
        tok in low
        for tok in (
            "max_work_iters",
            "strict_untrusted",
            "max_elems",
            "max_bytes",
            "max_source_bytes",
            "exceeds untrusted limit",
            "512 kib safety limit",
            "4 mib safety limit",
            "exceeds safety limit",
            "exceeds max_safe_region_bytes",
            "tamper detected",
            "integrity check failed",
            "policy_version",
            "missing cpu feature",
            "no candidate variant",
            "build-id mismatch",
            "abi version mismatch",
        )
    ):
        return "host_policy"
    if any(
        tok in low
        for tok in (
            "unsupported parameter annotation",
            "unsupported scalar type annotation",
            "unsupported python construct",
            "unsupported statement",
            "unsupported call target",
            "unsupported attribute call",
            "in untrusted python kernel",
            "unknown builtin function",
        )
    ):
        return "author"
    if any(
        tok in low
        for tok in (
            "not yet supported",
            "is not supported",
            "unsupported",
            "not a scalar lane op",
            "could not be pinned",
            "too many arrays",
            "available gpr",
            "available avx-512 opmask",
            "supports at most",
            "supports 1..=",
            "at most one `emit",
            "exceeded available",
        )
    ):
        return "compiler"
    if is_verification:
        return "verifier"
    if is_precondition:
        return "author"
    return "author"


class KproofError(RuntimeError):
    """Base exception for all `kproof` compilation, verification, and runtime errors.

    Every instance exposes `.owner` in `('author', 'compiler', 'verifier', 'host_policy')`.
    """

    default_owner: Optional[str] = None

    def __init__(self, *args: Any, owner: Optional[str] = None):
        super().__init__(*args)
        msg = str(args[0]) if args else ""
        self.owner: str = (
            owner
            if owner in ERROR_OWNERS
            else (
                self.default_owner
                if self.default_owner in ERROR_OWNERS
                else classify_error_owner(msg)
            )
        )


class AuthorError(KproofError):
    """Mistake in the user formula, type annotations, contract, or authored `.kasm`."""

    default_owner = "author"


class CompilerLimitError(KproofError):
    """Valid formula or loop shape the `kproof` compiler/lowerer cannot currently emit."""

    default_owner = "compiler"


class HostPolicyError(KproofError):
    """Host/operator resource or security policy limit (`max_bytes`, `max_elems`, `max_work_iters`, integrity)."""

    default_owner = "host_policy"


class VerificationError(KproofError):
    """Raised when `kproof-verify` (the pure-Rust TCB) rejects a kernel before execution."""

    def __init__(
        self,
        message: str,
        *,
        code: Optional[str] = None,
        line: Optional[int] = None,
        source_line: Optional[str] = None,
        hint: Optional[str] = None,
        verify_ms: Optional[float] = None,
        owner: Optional[str] = None,
    ):
        resolved_owner = (
            owner
            if owner in ERROR_OWNERS
            else classify_error_owner(message, code=code, is_verification=True)
        )
        super().__init__(message, owner=resolved_owner)
        self.raw_message = message
        self.code = code
        self.line = line
        self.source_line = source_line
        self.hint = hint
        self.verify_ms = verify_ms

    @classmethod
    def from_ffi_message(cls, msg: str, verify_ms: Optional[float] = None) -> "VerificationError":
        code = None
        line = None
        source_line = None
        hint = None
        for ln in msg.splitlines():
            s = ln.strip()
            if code is None and "[" in s and "]" in s:
                lbr = s.find("[")
                rbr = s.find("]", lbr + 1)
                if rbr > lbr + 1:
                    cand = s[lbr + 1 : rbr]
                    if cand.isidentifier():
                        code = cand
            if "--> .kasm line " in s:
                try:
                    after = s.split("--> .kasm line ", 1)[1]
                    num_part, rest = after.split(":", 1)
                    line = int(num_part.strip())
                    if "`" in rest:
                        source_line = rest.split("`", 2)[1]
                except Exception:
                    pass
            if s.startswith("hint:"):
                hint = s[len("hint:") :].strip()
        owner = classify_error_owner(msg, code=code, is_verification=True)
        target_cls: type[VerificationError] = ProofError if (cls is VerificationError and owner == "verifier") else cls
        return target_cls(msg, code=code, line=line, source_line=source_line, hint=hint, verify_ms=verify_ms, owner=owner)


class ProofError(VerificationError):
    """Verifier could not prove a bounds, alignment, invariant, or termination obligation."""

    default_owner = "verifier"


class PreconditionError(KproofError):
    """Raised when caller buffers violate a kernel's verified contract or host work budget."""

    def __init__(self, *args: Any, owner: Optional[str] = None):
        msg = str(args[0]) if args else ""
        resolved_owner = (
            owner
            if owner in ERROR_OWNERS
            else classify_error_owner(msg, is_precondition=True)
        )
        super().__init__(*args, owner=resolved_owner)


# ---------------------------------------------------------------------------
# Type annotation helpers for `@kproof.kernel`
# ---------------------------------------------------------------------------


class _ArrayTypeMeta(type):
    def __getitem__(cls, dims: Union[str, Tuple[str, str]]) -> str:
        if isinstance(dims, str):
            if not dims.isidentifier():
                raise TypeError(f"Expected length parameter name string, got {dims!r}")
            return f"{cls._prefix}[{dims}]"
        if (
            isinstance(dims, tuple)
            and len(dims) == 2
            and all(isinstance(d, str) and d.isidentifier() for d in dims)
        ):
            return f"{cls._prefix}[{dims[0]},{dims[1]}]"
        raise TypeError(f"Expected 1D `'n'` or 2D `('h', 'w')` dimension names, got {dims!r}")


class f32(metaclass=_ArrayTypeMeta):
    """Read-only float32 slice annotation: `x: kproof.f32['n']`."""
    _prefix = "f32"


class ro_f32(metaclass=_ArrayTypeMeta):
    """Alias for `kproof.f32['n']`."""
    _prefix = "f32"


class mut_f32(metaclass=_ArrayTypeMeta):
    """Read-write float32 slice annotation: `out: kproof.mut_f32['n']`."""
    _prefix = "mut f32"


class u32(metaclass=_ArrayTypeMeta):
    """Read-only uint32 slice annotation: `x: kproof.u32['n']`."""
    _prefix = "u32"


class mut_u32(metaclass=_ArrayTypeMeta):
    """Read-write uint32 slice annotation: `out: kproof.mut_u32['n']`."""
    _prefix = "mut u32"


class f64(metaclass=_ArrayTypeMeta):
    """Read-only float64 slice annotation (for `.kasm` kernels)."""
    _prefix = "f64"


class mut_f64(metaclass=_ArrayTypeMeta):
    """Read-write float64 slice annotation (for `.kasm` kernels)."""
    _prefix = "mut f64"


class u8(metaclass=_ArrayTypeMeta):
    """Read-only uint8 slice annotation (for `.kasm` kernels)."""
    _prefix = "u8"


class mut_u8(metaclass=_ArrayTypeMeta):
    """Read-write uint8 slice annotation (for `.kasm` kernels)."""
    _prefix = "mut u8"


class LenType:
    """Length parameter annotation: `n: kproof.len_t` (or `n: int`)."""

    def __repr__(self) -> str:
        return "kproof.len_t"


len_t = LenType()
scalar_f32 = float

# ---------------------------------------------------------------------------
# Native `kproof_ffi` shared library discovery & binding
# ---------------------------------------------------------------------------

TIER_MAP = {
    "auto": 0,
    "scalar": 1,
    "avx2": 2,
    "avx512": 3,
    "avx-512": 3,
}

_LIB_SINGLETON: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_LIB_SINGLETON_PAIR: Optional[Tuple[ctypes.CDLL, Path]] = None
_LIB_CACHE: Dict[Path, ctypes.CDLL] = {}
_LIB_RAW_CACHE: Dict[str, Tuple[ctypes.CDLL, Path]] = {}
_HOST_CACHE_SIG: Dict[int, str] = {}
_LIB_CACHE_LOCK = threading.Lock()
_WORKERS_SCOPE_LOCK = threading.RLock()
_POOL_SINGLETON: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _reset_locks_after_fork() -> None:
    """Re-initialize module-level Python locks and thread pool in a forked POSIX child."""
    global _LIB_CACHE_LOCK, _WORKERS_SCOPE_LOCK, _POOL_SINGLETON
    _LIB_CACHE_LOCK = threading.Lock()
    _WORKERS_SCOPE_LOCK = threading.RLock()
    _POOL_SINGLETON = None


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_locks_after_fork)
    except Exception:
        pass


def _get_thread_pool(workers: int) -> concurrent.futures.ThreadPoolExecutor:
    global _POOL_SINGLETON
    with _LIB_CACHE_LOCK:
        if _POOL_SINGLETON is None:
            _POOL_SINGLETON = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(workers, os.cpu_count() or 4)
            )
        return _POOL_SINGLETON


def is_x86_64() -> bool:
    m = platform.machine().lower()
    return m in ("amd64", "x86_64", "x64")


def _default_lib_names() -> List[str]:
    if sys.platform.startswith("win"):
        return ["kproof_ffi.dll"]
    if sys.platform == "darwin":
        return ["libkproof_ffi.dylib"]
    return ["libkproof_ffi.so"]


def find_library(explicit_path: Optional[Union[str, Path]] = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise KproofError(f"Explicit kproof native library path not found: {p}")

    env_p = os.environ.get("KPROOF_FFI_LIB")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
        raise KproofError(f"KPROOF_FFI_LIB path not found: {p}")

    candidates: List[Path] = []
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    in_repo_checkout = (repo_root / "Cargo.toml").is_file()
    cargo_target_dir = (os.environ.get("CARGO_TARGET_DIR") or "").strip()
    for name in _default_lib_names():
        if cargo_target_dir:
            ctd = Path(cargo_target_dir)
            candidates.append(ctd / "release" / name)
            candidates.append(ctd / "debug" / name)
        if in_repo_checkout:
            # In editable repo checkouts, prefer freshly built `target/release/` over any copied wheel artifact
            candidates.append(repo_root / "target" / "release" / name)
            candidates.append(pkg_dir / name)
            candidates.append(repo_root / "target" / "debug" / name)
        else:
            candidates.append(pkg_dir / name)
            candidates.append(repo_root / "target" / "release" / name)
            candidates.append(repo_root / "target" / "debug" / name)

    for c in candidates:
        if c.is_file():
            return c
    searched = "\n  ".join(str(c) for c in candidates)
    raise KproofError(
        f"Could not locate `kproof_ffi` shared library. Build it with `cargo build --release -p kproof-ffi` "
        f"or set `KPROOF_FFI_LIB`. Searched:\n  {searched}"
    )


class _KproofBufferDesc(ctypes.Structure):
    _fields_ = [
        ("ctx_offset", ctypes.c_size_t),
        ("ptr", ctypes.c_uint64),
        ("byte_len", ctypes.c_size_t),
        ("writable", ctypes.c_uint32),
        ("_reserved", ctypes.c_uint32),
    ]


class _KproofExecOpts(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("max_work_iters", ctypes.c_uint64),
    ]


EXEC_FLAG_FLUSH_DENORMALS = 1
EXEC_FLAG_STRICT_UNTRUSTED = 2


class _KproofBatchJob(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_void_p),
        ("base_ctx", ctypes.c_void_p),
        ("ctx_bytes", ctypes.c_size_t),
        ("bufs", ctypes.POINTER(_KproofBufferDesc)),
        ("num_bufs", ctypes.c_size_t),
        ("len_field_offset", ctypes.c_size_t),
        ("total_len", ctypes.c_uint64),
        ("min_chunk", ctypes.c_uint64),
        ("ptr_field_offsets", ctypes.POINTER(ctypes.c_size_t)),
        ("ptr_elem_sizes", ctypes.POINTER(ctypes.c_size_t)),
        ("num_split_ptrs", ctypes.c_size_t),
    ]


class KernelCertificate:
    """Immutable view of a verified kernel's TCB certificate metadata (SHA-256 digests, policy, proof status)."""

    __slots__ = (
        "name",
        "contract_sha256",
        "code_sha256",
        "cache_key",
        "policy_version",
        "code_bytes",
        "instruction_count",
        "loop_count",
        "termination",
        "features",
    )

    def __init__(self, contract: Dict[str, Any]):
        self.name: str = str(contract.get("name", ""))
        self.contract_sha256: Optional[str] = contract.get("contract_sha256")
        self.code_sha256: Optional[str] = contract.get("code_sha256")
        self.cache_key: Optional[str] = contract.get("cache_key")
        self.policy_version: Optional[str] = contract.get("policy_version")
        self.code_bytes: int = int(contract.get("code_bytes", 0))
        self.instruction_count: int = int(contract.get("instruction_count", contract.get("insns", 0)))
        self.loop_count: int = int(contract.get("loop_count", contract.get("loops", 0)))
        self.termination: str = str(contract.get("termination", "Proven"))
        self.features: Tuple[str, ...] = tuple(contract.get("features") or ())

    def __repr__(self) -> str:
        return (
            f"KernelCertificate(name={self.name!r}, policy={self.policy_version!r}, "
            f"contract_sha256={self.contract_sha256!r}, termination={self.termination!r})"
        )


def _maybe_warn_ctypes_fallback() -> None:
    global _EXT_FALLBACK_WARNED
    if _KPROOF_EXT is not None or _EXT_FALLBACK_WARNED:
        return
    if os.environ.get("KPROOF_SILENCE_EXT_WARNING") == "1":
        _EXT_FALLBACK_WARNED = True
        return
    _EXT_FALLBACK_WARNED = True
    inc_dir = sysconfig.get_path("include") or ""
    if inc_dir and (Path(inc_dir) / "Python.h").is_file():
        hint = "run `python -m kproof.build_ext` or `pip install --no-build-isolation --no-deps -e .`"
    else:
        hint = "install python3-dev + a C compiler, then reinstall with `pip install --no-build-isolation --no-deps -e .`"
    warnings.warn(
        f"kproof: optional C vectorcall extension `_kproof_ext` is not built; using pure-ctypes fallback "
        f"(tiny-N call latency ~3-4 us vs ~0.15 us; {hint}; silence with KPROOF_SILENCE_EXT_WARNING=1).",
        RuntimeWarning,
        stacklevel=3,
    )


def _get_lib(lib_path: Optional[Union[str, Path]] = None) -> Tuple[ctypes.CDLL, Path]:
    global _LIB_SINGLETON, _LIB_PATH, _LIB_SINGLETON_PAIR
    pair = _LIB_SINGLETON_PAIR
    if pair is not None and lib_path is None:
        return pair

    _maybe_warn_ctypes_fallback()
    raw_key: Optional[str] = None
    if lib_path is not None:
        p_raw = Path(lib_path)
        if p_raw.is_absolute():
            raw_key = str(p_raw)
            with _LIB_CACHE_LOCK:
                hit = _LIB_RAW_CACHE.get(raw_key)
                if hit is not None:
                    return hit

    path = find_library(lib_path).resolve()
    with _LIB_CACHE_LOCK:
        cached = _LIB_CACHE.get(path)
        if cached is not None:
            if raw_key is not None:
                _LIB_RAW_CACHE[raw_key] = (cached, path)
            if lib_path is None and _LIB_SINGLETON_PAIR is None:
                _LIB_PATH = path
                _LIB_SINGLETON = cached
                _LIB_SINGLETON_PAIR = (cached, path)
            return cached, path

    lib = ctypes.CDLL(str(path))

    # Verify C ABI handshake (catches stale libkproof_ffi.so / kproof_ffi.dll immediately!)
    if hasattr(lib, "kproof_abi_version"):
        lib.kproof_abi_version.argtypes = []
        lib.kproof_abi_version.restype = ctypes.c_uint32
        got_abi = int(lib.kproof_abi_version())
        if got_abi != EXPECTED_ABI_VERSION:
            raise KproofError(
                f"kproof native library ABI mismatch: {path} has ABI v{got_abi}, "
                f"Python SDK v{__version__} expects ABI v{EXPECTED_ABI_VERSION}. "
                f"Rebuild with `cargo build --release -p kproof-ffi`."
            )
    else:
        raise KproofError(
            f"Stale kproof native library at {path} (missing `kproof_abi_version`; "
            f"Python SDK v{__version__} requires ABI v{EXPECTED_ABI_VERSION}). "
            f"Rebuild with `cargo build --release -p kproof-ffi`."
        )

    lib.kproof_build_id.argtypes = []
    lib.kproof_build_id.restype = ctypes.c_char_p

    lib.kproof_pool_workers.argtypes = []
    lib.kproof_pool_workers.restype = ctypes.c_size_t

    lib.kproof_set_pool_workers.argtypes = [ctypes.c_size_t]
    lib.kproof_set_pool_workers.restype = ctypes.c_size_t

    lib.kproof_pool_stats_json.argtypes = []
    lib.kproof_pool_stats_json.restype = ctypes.c_char_p

    lib.kproof_last_error.argtypes = []
    lib.kproof_last_error.restype = ctypes.c_char_p

    lib.kproof_host_info_json.argtypes = []
    lib.kproof_host_info_json.restype = ctypes.c_char_p

    lib.kproof_export_bundle_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.kproof_export_bundle_json.restype = ctypes.c_char_p

    lib.kproof_register_bundle_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.kproof_register_bundle_str.restype = ctypes.c_int

    lib.kproof_registry_new.argtypes = []
    lib.kproof_registry_new.restype = ctypes.c_void_p

    lib.kproof_registry_free.argtypes = [ctypes.c_void_p]
    lib.kproof_registry_free.restype = None

    lib.kproof_registry_set_tier.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kproof_registry_set_tier.restype = ctypes.c_int

    lib.kproof_register_kasm_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.kproof_register_kasm_str.restype = ctypes.c_int

    lib.kproof_register_kproof_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.kproof_register_kproof_str.restype = ctypes.c_int

    lib.kproof_compile_kproof_to_kasm.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.kproof_compile_kproof_to_kasm.restype = ctypes.c_char_p

    lib.kproof_kernel_contract_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.kproof_kernel_contract_json.restype = ctypes.c_char_p

    lib.kproof_kernel_perf_audit_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.kproof_kernel_perf_audit_json.restype = ctypes.c_char_p

    if hasattr(lib, "kproof_kernel_static_profile"):
        lib.kproof_kernel_static_profile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.kproof_kernel_static_profile.restype = ctypes.c_int

    if hasattr(lib, "kproof_kernel_kasm_text"):
        lib.kproof_kernel_kasm_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.kproof_kernel_kasm_text.restype = ctypes.c_char_p

    if hasattr(lib, "kproof_kernel_dsl_meta_json"):
        lib.kproof_kernel_dsl_meta_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.kproof_kernel_dsl_meta_json.restype = ctypes.c_char_p

    if hasattr(lib, "kproof_extract_kproof_meta_json"):
        lib.kproof_extract_kproof_meta_json.argtypes = [ctypes.c_char_p]
        lib.kproof_extract_kproof_meta_json.restype = ctypes.c_char_p

    lib.kproof_call_ctx_u64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_ctx_u64.restype = ctypes.c_int

    lib.kproof_call_ctx_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_ctx_f32.restype = ctypes.c_int

    lib.kproof_call_ctx_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_ctx_parallel.restype = ctypes.c_int

    lib.kproof_kernel_get.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.kproof_kernel_get.restype = ctypes.c_void_p

    lib.kproof_kernel_free.argtypes = [ctypes.c_void_p]
    lib.kproof_kernel_free.restype = None

    lib.kproof_call_handle_u64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_handle_u64.restype = ctypes.c_int

    lib.kproof_call_handle_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_handle_f32.restype = ctypes.c_int

    if hasattr(lib, "kproof_call_handle_batch"):
        lib.kproof_call_handle_batch.argtypes = [
            ctypes.POINTER(_KproofBatchJob),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(_KproofExecOpts),
        ]
        lib.kproof_call_handle_batch.restype = ctypes.c_int

    if hasattr(lib, "kproof_kernel_return_kind"):
        lib.kproof_kernel_return_kind.argtypes = [ctypes.c_void_p]
        lib.kproof_kernel_return_kind.restype = ctypes.c_int

    lib.kproof_call_handle_parallel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_handle_parallel.restype = ctypes.c_int

    lib.kproof_call_handle_parallel_reduce.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_handle_parallel_reduce.restype = ctypes.c_int

    lib.kproof_call_handle_parallel_compact.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_KproofBufferDesc),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(_KproofExecOpts),
    ]
    lib.kproof_call_handle_parallel_compact.restype = ctypes.c_int

    if _KPROOF_EXT is not None and hasattr(_KPROOF_EXT, "_bind_library"):
        got_ext_abi = int(getattr(_KPROOF_EXT, "EXT_ABI_VERSION", 0))
        if got_ext_abi != EXPECTED_EXT_ABI_VERSION:
            raise KproofError(
                f"Stale `_kproof_ext` C extension (EXT_ABI_VERSION={got_ext_abi}, "
                f"expected {EXPECTED_EXT_ABI_VERSION}). Rebuild with `python -m kproof.build_ext`."
            )
        try:
            _KPROOF_EXT._bind_library(str(path))
        except RuntimeError as exc:
            raise KproofError(str(exc)) from exc

    with _LIB_CACHE_LOCK:
        _LIB_CACHE[path] = lib
        if raw_key is not None:
            _LIB_RAW_CACHE[raw_key] = (lib, path)
        if lib_path is None:
            _LIB_PATH = path
            _LIB_SINGLETON = lib
            _LIB_SINGLETON_PAIR = (lib, path)
    return lib, path


def _last_err(lib: ctypes.CDLL) -> str:
    raw = lib.kproof_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown kproof error"


def doctor(lib_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Inspect host CPU ISA capabilities, ABI, verifier policy version, and native library path."""
    try:
        lib, path = _get_lib(lib_path)
    except KproofError:
        if not is_x86_64():
            return {
                "abi": f"non-x86-64 ({platform.machine()})",
                "abi_version": EXPECTED_ABI_VERSION,
                "active_workers": 1,
                "max_workers": 1,
                "features": {},
                "native_supported": False,
                "policy_version": "fallback-only (x86-64 TCB locked at kproof-policy-v0.15.0)",
                "library_path": None,
                "python_sdk_version": __version__,
                "fast_c_ext": False,
                "fast_c_ext_hint": f"FallbackKernel mode on {platform.machine()} (use @kproof.kernel(fallback=...))",
                "cpu_count": os.cpu_count() or 1,
            }
        raise
    info = json.loads(lib.kproof_host_info_json().decode("utf-8"))
    info["native_supported"] = True
    info["library_path"] = str(path)
    info["build_id"] = lib.kproof_build_id().decode("utf-8")
    info["python_sdk_version"] = __version__
    info["fast_c_ext"] = _KPROOF_EXT is not None
    if _KPROOF_EXT is not None:
        info["fast_c_ext_abi"] = int(getattr(_KPROOF_EXT, "EXT_ABI_VERSION", 0))
        info["fast_c_ext_build_id"] = getattr(_KPROOF_EXT, "EXPECTED_BUILD_ID", None)
        info["fast_c_ext_hint"] = "active (zero-Python-frame CPython vectorcall)"
    else:
        inc_dir = sysconfig.get_path("include") or ""
        if inc_dir and (Path(inc_dir) / "Python.h").is_file():
            info["fast_c_ext_hint"] = "available: run `python -m kproof.build_ext` for ~10x faster tiny-N calls"
        else:
            info["fast_c_ext_hint"] = "using pure-ctypes fallback (Python.h not found in this Python install)"
    info["cpu_count"] = os.cpu_count() or 1
    return info




def _validate_size_int(
    val: Any,
    name: str,
    *,
    min_val: int = 0,
    max_val: int = (1 << 63) - 1,
    exc_cls: type = PreconditionError,
) -> int:
    """Strictly parse a non-bool integer within `[min_val, max_val]` without `c_size_t` modulo wraparound."""
    if isinstance(val, (bool, np.bool_)):
        raise exc_cls(f"{name} must be an integer, not bool")
    try:
        ival = int(operator.index(val))
    except TypeError as exc:
        raise exc_cls(f"{name} must be an integer, got {type(val).__name__}") from exc
    if ival < min_val or ival > max_val:
        raise exc_cls(f"{name} = {ival} outside allowed range [{min_val}, {max_val}]")
    return ival


def _validate_parallel_arg(parallel: Any) -> Union[bool, str]:
    """Validate `parallel=` keyword argument strictly (rejects e.g. `'false'`, `'off'`, `'bogus'`)."""
    if parallel is None or parallel is False:
        return False
    if parallel is True:
        return True
    if isinstance(parallel, str) and parallel == "auto":
        return "auto"
    raise ValueError(f"Unsupported parallel={parallel!r}; expected False, True, or 'auto'")


_MAX_NATIVE_PAR_PTRS = 128


def set_workers(n: Optional[int] = None, *, lib_path: Optional[Union[str, Path]] = None) -> int:
    """Dynamically cap the native `FastPool` active worker count (`None` or `0` resets to default)."""
    if n is None:
        val = 0
    else:
        val = _validate_size_int(n, "set_workers(n): n", min_val=0, max_val=(1 << 63) - 1, exc_cls=PreconditionError)
    lib, _ = _get_lib(lib_path)
    return int(lib.kproof_set_pool_workers(val))


def pool_stats(*, lib_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Return live native `FastPool` worker capacity and dispatch telemetry."""
    lib, _ = _get_lib(lib_path)
    raw = lib.kproof_pool_stats_json()
    if not raw:
        raise KproofError(_last_err(lib))
    return json.loads(raw.decode("utf-8"))


@contextmanager
def workers(n: int, *, lib_path: Optional[Union[str, Path]] = None) -> Iterator[int]:
    """Context manager temporarily overriding `FastPool` active workers, restoring the previous cap on exit.

    Note: `FastPool` worker count is process-wide; concurrent `workers(...)` scopes serialize
    enter/exit restoration so nested or overlapping scopes never corrupt the saved cap.
    """
    lib, _ = _get_lib(lib_path)
    with _WORKERS_SCOPE_LOCK:
        prev = int(lib.kproof_pool_workers())
        active = set_workers(n, lib_path=lib_path)
        try:
            yield active
        finally:
            lib.kproof_set_pool_workers(prev)


def _active_pool_workers(lib: Optional[ctypes.CDLL] = None) -> int:
    try:
        use_lib = lib or _LIB_SINGLETON
        if use_lib is not None:
            return max(1, int(use_lib.kproof_pool_workers()))
    except Exception:
        pass
    return min(os.cpu_count() or 1, 8)




if _KPROOF_EXT is not None and hasattr(_KPROOF_EXT, "FastCallerBase"):
    _FastKernelBase: Any = _KPROOF_EXT.FastCallerBase
else:
    class _FastKernelBase:  # type: ignore[no-redef]
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._call_py(*args, **kwargs)
