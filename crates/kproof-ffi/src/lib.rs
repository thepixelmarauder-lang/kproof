#![allow(unused_imports)]
//! Stable C ABI (`cdylib` + `rlib`) exposing `kproof`'s pure-Rust TCB verifier and zero-copy
//! runtime to C, C++, C# (Unity/Godot), Python (NumPy/ctypes), Go, and Zig.
//!
//! All machine code still passes through `kproof-verify` (`#![forbid(unsafe_code)]`) before W^X
//! loading. Caller wrappers (C# `Span<T>`, Python `numpy.ndarray`, C++) pass raw buffer pointers
//! and element counts directly with zero copies.

use kproof_encode::{encode_kasm_text_with_map, encode_portable_kasm, KasmModule, SourceMap};
use kproof_exec::{
    host_supports, KernelDispatcher, ScopedFlushDenormals, ScopedMxcsrMode, VerifiedKernel,
    MXCSR_FTZ_DAZ_MASK,
};
use kproof_lang::{
    compile_to_kasm, extract_kernel_metadata, extract_kproof_meta, parse_kproof,
    KernelDslMetadata, Target,
};
use kproof_runtime::{
    analyze_kernel, AabbCompactHandle, ClothWaterHandle, DotF32Handle, GenericCtxHandle,
    PerfAuditReport, RuntimeRegistry, SumU32Handle,
};
use kproof_spec::{
    sha256_bytes, Abi, CandidateArtifact, Contract, CpuFeature, CpuTierOverride, CtxFieldKind,
    ParamKind, ProofMap, RegionPerm, ReturnDecl, VerificationCertificate, MAX_CTX_FIELDS,
    POLICY_VERSION,
};
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Read;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

/// Stable C ABI version handshake (checked by Python SDK / C hosts against `kproof.h`).
pub const KPROOF_ABI_VERSION: u32 = 19;
/// Deterministic SHA-256 build fingerprint of `kproof.h` + `POLICY_VERSION` + `CARGO_PKG_VERSION`.
pub(crate) static KPROOF_BUILD_ID_CSTR: &str = concat!(env!("KPROOF_BUILD_ID"), "\0");
/// Opt-in execution flag: enable scoped x86-64 MXCSR FTZ/DAZ around verified kernel execution.
pub const KPROOF_EXEC_FLAG_FLUSH_DENORMALS: u32 = 1 << 0;
/// Opt-in execution flag: strict untrusted mode (requires explicit `max_work_iters > 0`).
pub const KPROOF_EXEC_FLAG_STRICT_UNTRUSTED: u32 = 1 << 1;
pub(crate) const KPROOF_EXEC_KNOWN_FLAGS: u32 =
    KPROOF_EXEC_FLAG_FLUSH_DENORMALS | KPROOF_EXEC_FLAG_STRICT_UNTRUSTED;

/// Explicit caller-supplied buffer extent descriptor verified inside Rust before execution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KproofBufferDesc {
    pub ctx_offset: usize,
    pub ptr: u64,
    pub byte_len: usize,
    pub writable: u32,
    pub _reserved: u32,
}

/// `struct_size`-versioned optional execution options for all `kproof_call_*` ContextStruct
/// entry points. Passing NULL selects default execution (`flags = 0`, `max_work_iters = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KproofExecOpts {
    pub struct_size: u32,
    pub flags: u32,
    pub max_work_iters: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ValidatedExecOpts {
    pub(crate) flags: u32,
    pub(crate) max_work_iters: u64,
}

/// Return kind codes returned by `kproof_kernel_return_kind`.
pub const KPROOF_RET_VOID: c_int = 0;
pub const KPROOF_RET_U64: c_int = 1;
pub const KPROOF_RET_SCALAR_SUB64: c_int = 2;
pub const KPROOF_RET_F32: c_int = 3;

#[inline]
pub(crate) unsafe fn validate_exec_opts(
    opts: *const KproofExecOpts,
) -> Result<ValidatedExecOpts, (c_int, String)> {
    if opts.is_null() {
        return Ok(ValidatedExecOpts::default());
    }
    if (opts as usize) % std::mem::align_of::<KproofExecOpts>() != 0 {
        return Err((-1, "misaligned KproofExecOpts pointer".into()));
    }
    // Read ONLY the leading `struct_size` u32 first so a short/legacy buffer with wrong
    // `struct_size` never triggers an out-of-bounds read of subsequent fields.
    let struct_size = std::ptr::read(opts as *const u32);
    let expected = std::mem::size_of::<KproofExecOpts>() as u32;
    if struct_size != expected {
        return Err((
            -3,
            format!(
                "invalid KproofExecOpts.struct_size {} (expected {expected})",
                struct_size
            ),
        ));
    }
    let full = std::ptr::read(opts);
    let unknown = full.flags & !KPROOF_EXEC_KNOWN_FLAGS;
    if unknown != 0 {
        return Err((
            -3,
            format!("unknown KproofExecOpts.flags bits 0x{unknown:x}"),
        ));
    }
    if (full.flags & KPROOF_EXEC_FLAG_STRICT_UNTRUSTED) != 0 && full.max_work_iters == 0 {
        return Err((
            -4,
            "KPROOF_EXEC_FLAG_STRICT_UNTRUSTED requires explicit max_work_iters > 0 [owner=host_policy]"
                .into(),
        ));
    }
    Ok(ValidatedExecOpts {
        flags: full.flags,
        max_work_iters: full.max_work_iters,
    })
}

/// Snapshot caller `KproofBufferDesc[0..num_bufs]` by value into private stack storage BEFORE
/// validating (eliminating TOCTOU buffer-descriptor races).
#[inline]
pub(crate) unsafe fn snapshot_bufs(
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
) -> Result<([KproofBufferDesc; MAX_CTX_FIELDS], usize), (c_int, String)> {
    if num_bufs > MAX_CTX_FIELDS {
        return Err((
            -4,
            format!("num_bufs ({num_bufs}) exceeds MAX_CTX_FIELDS ({MAX_CTX_FIELDS})"),
        ));
    }
    if num_bufs > 0 && bufs.is_null() {
        return Err((-1, "null bufs pointer with non-zero num_bufs".into()));
    }
    let mut out = [KproofBufferDesc::default(); MAX_CTX_FIELDS];
    for i in 0..num_bufs {
        out[i] = std::ptr::read_unaligned(bufs.add(i));
    }
    Ok((out, num_bufs))
}
pub(crate) const KPROOF_BUNDLE_FORMAT_VERSION: u32 = 1;
pub(crate) const MAX_KASM_TEXT_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_JSON_INPUT_BYTES: usize = 512 * 1024;

pub(crate) static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    pub(crate) static LAST_ERR_SET: Cell<bool> = const { Cell::new(false) };
    pub(crate) static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
    pub(crate) static LAST_STR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

#[inline]
fn ffi_catch<T, F: FnOnce() -> T>(default: T, f: F) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    format!("internal kproof panic: {s}")
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    format!("internal kproof panic: {s}")
                } else {
                    "internal kproof panic".to_string()
                };
                set_last_error(msg);
            }));
            default
        }
    }
}

pub(crate) fn set_last_str(msg: impl Into<String>) -> *const c_char {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("").unwrap());
    LAST_STR
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut slot) => {
                *slot = cs;
                slot.as_ptr()
            }
            Err(_) => EMPTY_CSTR.as_ptr() as *const c_char,
        })
        .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
}

#[inline]
pub(crate) fn tag_error_owner(owner: kproof_spec::ErrorOwner, msg: impl Into<String>) -> String {
    let s = msg.into();
    if s.contains("[owner=") {
        s
    } else {
        format!("{s} [owner={}]", owner.as_str())
    }
}

#[cold]
pub(crate) fn set_last_error_owned(owner: kproof_spec::ErrorOwner, msg: impl Into<String>) {
    set_last_error(tag_error_owner(owner, msg));
}

#[cold]
pub(crate) fn set_last_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    let _ = LAST_ERR.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = cs;
        }
    });
    let _ = LAST_ERR_SET.try_with(|f| f.set(true));
}

#[inline]
pub(crate) fn clear_last_error() {
    let _ = LAST_ERR_SET.try_with(|f| f.set(false));
}
mod batch;
mod bundle;
mod dispatch;
mod handles;
mod parallel;
mod pool;
mod registry;
mod validate;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_hardening;
#[cfg(test)]
mod tests_v19;

pub use batch::{kproof_call_handle_batch, KproofBatchJob};
pub use bundle::{kproof_export_bundle_json, kproof_register_bundle_str};
pub use dispatch::{
    kproof_call_aabb_compact, kproof_call_cloth_water, kproof_call_ctx_f32, kproof_call_ctx_u64,
    kproof_call_dot_f32, kproof_call_handle_f32, kproof_call_handle_u64, kproof_call_sum_u32,
    kproof_kernel_free, kproof_kernel_get, kproof_kernel_return_kind,
};
pub use handles::{KproofKernelHandle, KproofRegistry};
pub use parallel::{
    kproof_call_ctx_parallel, kproof_call_handle_parallel, kproof_call_handle_parallel_compact,
    kproof_call_handle_parallel_reduce,
};
pub use registry::{
    kproof_abi_version, kproof_build_id, kproof_compile_kproof_to_kasm,
    kproof_extract_kproof_meta_json, kproof_host_info_json, kproof_kernel_contract_json,
    kproof_kernel_dsl_meta_json, kproof_kernel_handle_contract_json, kproof_kernel_kasm_text,
    kproof_kernel_perf_audit_json, kproof_kernel_static_profile, kproof_last_error,
    kproof_pool_stats_json, kproof_pool_workers, kproof_register_kasm_file,
    kproof_register_kasm_str, kproof_register_kproof_str, kproof_registry_free,
    kproof_registry_new, kproof_registry_set_tier, kproof_registry_transfer,
    kproof_set_pool_workers,
};

#[allow(unused_imports)]
pub(crate) use batch::*;
#[allow(unused_imports)]
pub(crate) use bundle::*;
#[allow(unused_imports)]
pub(crate) use dispatch::*;
#[allow(unused_imports)]
pub(crate) use handles::*;
#[allow(unused_imports)]
pub(crate) use parallel::*;
#[allow(unused_imports)]
pub(crate) use pool::*;
#[allow(unused_imports)]
pub(crate) use registry::*;
#[allow(unused_imports)]
pub(crate) use validate::*;
