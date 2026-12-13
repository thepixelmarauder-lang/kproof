#![allow(unused_imports)]
use crate::*;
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
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Read;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

/// Zero-copy invoke a registered `sum_u32` kernel on `data[0..len]`, writing result into `*out_sum`.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_sum_u32(
    reg: *const KproofRegistry,
    key: *const c_char,
    data: *const u32,
    len: usize,
    out_sum: *mut u64,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_sum_u32");
            return -1;
        };
        let spans = match (|| -> Result<[(u64, u64, bool); 2], String> {
            let s0 = validate_raw_slice_span(data, len, "data")?;
            let so = validate_raw_slice_span(out_sum as *const u64, 1, "out_sum")?;
            Ok([(s0.0, s0.1, false), (so.0, so.1, true)])
        })() {
            Ok(sp) => sp,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        if let Err(msg) = check_rw_spans_non_overlapping(&spans) {
            set_last_error(msg);
            return -4;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return -3;
        };
        let res = {
            let slice = if len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(data, len)
            };
            entry
                .sum_u32_handle()
                .map_err(|s| s.to_string())
                .and_then(|h| h.sum(slice).map_err(|e| e.to_string()))
        };
        match res {
            Ok(v) => {
                out_sum.write(v);
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        }
    })
}

/// Zero-copy invoke a registered `dot_f32` kernel on `a[0..len]` and `b[0..len]`.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_dot_f32(
    reg: *const KproofRegistry,
    key: *const c_char,
    a: *const f32,
    b: *const f32,
    len: usize,
    out_dot: *mut f32,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_dot_f32");
            return -1;
        };
        let spans = match (|| -> Result<[(u64, u64, bool); 3], String> {
            let s0 = validate_raw_slice_span(a, len, "a")?;
            let s1 = validate_raw_slice_span(b, len, "b")?;
            let so = validate_raw_slice_span(out_dot as *const f32, 1, "out_dot")?;
            Ok([(s0.0, s0.1, false), (s1.0, s1.1, false), (so.0, so.1, true)])
        })() {
            Ok(sp) => sp,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        if let Err(msg) = check_rw_spans_non_overlapping(&spans) {
            set_last_error(msg);
            return -4;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return -3;
        };
        let res = {
            let sa = if len == 0 { &[] } else { std::slice::from_raw_parts(a, len) };
            let sb = if len == 0 { &[] } else { std::slice::from_raw_parts(b, len) };
            entry
                .dot_f32_handle()
                .map_err(|s| s.to_string())
                .and_then(|h| h.dot(sa, sb).map_err(|e| e.to_string()))
        };
        match res {
            Ok(v) => {
                out_dot.write(v);
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        }
    })
}

/// Zero-copy invoke a registered `aabb_compact` kernel, writing matching IDs into `out_ids[0..*out_count]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_aabb_compact(
    reg: *const KproofRegistry,
    key: *const c_char,
    min_x: *const f32,
    min_y: *const f32,
    min_z: *const f32,
    max_x: *const f32,
    max_y: *const f32,
    max_z: *const f32,
    entity_ids: *const u32,
    out_ids: *mut u32,
    len: usize,
    q_min_x: f32,
    q_min_y: f32,
    q_min_z: f32,
    q_max_x: f32,
    q_max_y: f32,
    q_max_z: f32,
    out_count: *mut usize,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_aabb_compact");
            return -1;
        };
        let spans = match (|| -> Result<[(u64, u64, bool); 9], String> {
            let s0 = validate_raw_slice_span(min_x, len, "min_x")?;
            let s1 = validate_raw_slice_span(min_y, len, "min_y")?;
            let s2 = validate_raw_slice_span(min_z, len, "min_z")?;
            let s3 = validate_raw_slice_span(max_x, len, "max_x")?;
            let s4 = validate_raw_slice_span(max_y, len, "max_y")?;
            let s5 = validate_raw_slice_span(max_z, len, "max_z")?;
            let s6 = validate_raw_slice_span(entity_ids, len, "entity_ids")?;
            let s7 = validate_raw_slice_span(out_ids as *const u32, len, "out_ids")?;
            let so = validate_raw_slice_span(out_count as *const usize, 1, "out_count")?;
            Ok([
                (s0.0, s0.1, false),
                (s1.0, s1.1, false),
                (s2.0, s2.1, false),
                (s3.0, s3.1, false),
                (s4.0, s4.1, false),
                (s5.0, s5.1, false),
                (s6.0, s6.1, false),
                (s7.0, s7.1, true),
                (so.0, so.1, true),
            ])
        })() {
            Ok(sp) => sp,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        if let Err(msg) = check_rw_spans_non_overlapping(&spans) {
            set_last_error(msg);
            return -4;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return -3;
        };
        let res = {
            let s = |p: *const f32| if len == 0 { &[][..] } else { std::slice::from_raw_parts(p, len) };
            let ids = if len == 0 { &[][..] } else { std::slice::from_raw_parts(entity_ids, len) };
            let out_sl = if len == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(out_ids, len) };
            entry
                .aabb_compact_handle()
                .map_err(|s| s.to_string())
                .and_then(|h| {
                    h.compact_ids(
                        s(min_x),
                        s(min_y),
                        s(min_z),
                        s(max_x),
                        s(max_y),
                        s(max_z),
                        ids,
                        out_sl,
                        [q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z],
                    )
                    .map_err(|e| e.to_string())
                })
        };
        match res {
            Ok(cnt) => {
                out_count.write(cnt);
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        }
    })
}

/// Zero-copy invoke a registered fused `cloth_water_interact` kernel directly on caller float buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_cloth_water(
    reg: *const KproofRegistry,
    key: *const c_char,
    pos_y: *mut f32,
    vel_y: *mut f32,
    water_h: *const f32,
    terrain_h: *const f32,
    vert_ids: *const u32,
    out_splash_ids: *mut u32,
    len: usize,
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
    out_splash_count: *mut usize,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_cloth_water");
            return -1;
        };
        let spans = match (|| -> Result<[(u64, u64, bool); 7], String> {
            let s0 = validate_raw_slice_span(pos_y as *const f32, len, "pos_y")?;
            let s1 = validate_raw_slice_span(vel_y as *const f32, len, "vel_y")?;
            let s2 = validate_raw_slice_span(water_h, len, "water_h")?;
            let s3 = validate_raw_slice_span(terrain_h, len, "terrain_h")?;
            let s4 = validate_raw_slice_span(vert_ids, len, "vert_ids")?;
            let s5 = validate_raw_slice_span(out_splash_ids as *const u32, len, "out_splash_ids")?;
            let so = validate_raw_slice_span(out_splash_count as *const usize, 1, "out_splash_count")?;
            Ok([
                (s0.0, s0.1, true),
                (s1.0, s1.1, true),
                (s2.0, s2.1, false),
                (s3.0, s3.1, false),
                (s4.0, s4.1, false),
                (s5.0, s5.1, true),
                (so.0, so.1, true),
            ])
        })() {
            Ok(sp) => sp,
            Err(msg) => {
                set_last_error(msg);
                return -1;
            }
        };
        if let Err(msg) = check_rw_spans_non_overlapping(&spans) {
            set_last_error(msg);
            return -4;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return -3;
        };
        let res = {
            let py = if len == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(pos_y, len) };
            let vy = if len == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(vel_y, len) };
            let wh = if len == 0 { &[][..] } else { std::slice::from_raw_parts(water_h, len) };
            let th = if len == 0 { &[][..] } else { std::slice::from_raw_parts(terrain_h, len) };
            let vids = if len == 0 { &[][..] } else { std::slice::from_raw_parts(vert_ids, len) };
            let out_sp = if len == 0 { &mut [][..] } else { std::slice::from_raw_parts_mut(out_splash_ids, len) };
            entry
                .cloth_water_handle()
                .map_err(|s| s.to_string())
                .and_then(|h| {
                    h.step_and_splash(
                        py,
                        vy,
                        wh,
                        th,
                        vids,
                        out_sp,
                        gravity_dt,
                        dt,
                        buoyancy_dt,
                        drag_k,
                        splash_thresh,
                    )
                    .map_err(|e| e.to_string())
                })
        };
        match res {
            Ok(cnt) => {
                out_splash_count.write(cnt);
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e.to_string());
                -4
            }
        }
    })
}

#[inline]
pub(crate) unsafe fn call_prepared_u64(
    prep: &PreparedCtxKernel,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    if !out_ret.is_null() && (out_ret as usize) % std::mem::align_of::<u64>() != 0 {
        set_last_error("misaligned out_ret pointer in kproof_call_*_u64");
        return -1;
    }
    let vopts = match validate_exec_opts(opts) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let (local_bufs, nbufs) = match snapshot_bufs(bufs, num_bufs) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    if prep.returns == ReturnDecl::Float32 {
        set_last_error("kproof_call_*_u64 cannot invoke a float32-returning kernel; use *_f32");
        return -4;
    }
    if ctx_bytes < prep.ctx_bytes {
        set_last_error(format!(
            "ctx_bytes ({ctx_bytes}) smaller than contract ctx size ({})",
            prep.ctx_bytes
        ));
        return -4;
    }
    // Snapshot caller ctx into 8-byte aligned private stack storage BEFORE validating and invoking (`S3`/`L3`).
    let mut local_ctx = MaybeUninit::<[u64; MAX_PAR_CTX_BYTES / 8]>::uninit();
    let local_ptr = local_ctx.as_mut_ptr() as *mut u8;
    std::ptr::copy_nonoverlapping(ctx_ptr, local_ptr, prep.ctx_bytes);
    if let Err(msg) = prep.validate_with_buffers(
        local_ptr,
        prep.ctx_bytes,
        &local_bufs[..nbufs],
        vopts.max_work_iters,
    ) {
        set_last_error(msg);
        return -4;
    }
    if !out_ret.is_null() {
        if let Err(msg) = check_out_ptr_no_alias(prep, local_ptr, out_ret as u64, 8, "out_ret") {
            set_last_error(msg);
            return -4;
        }
    }
    let _ftz =
        ScopedFlushDenormals::enter_if((vopts.flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0);
    let raw_val = prep.handle.call_raw_u64(local_ptr);
    if !out_ret.is_null() {
        let masked = match prep.returns {
            ReturnDecl::Void => 0u64,
            ReturnDecl::Scalar { bits } if bits < 64 => raw_val & ((1u64 << bits) - 1),
            _ => raw_val,
        };
        out_ret.write(masked);
    }
    clear_last_error();
    0
}

#[inline]
pub(crate) unsafe fn call_prepared_f32(
    prep: &PreparedCtxKernel,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut f32,
    opts: *const KproofExecOpts,
) -> c_int {
    if out_ret.is_null() {
        set_last_error("null out_ret in kproof_call_*_f32");
        return -1;
    }
    if (out_ret as usize) % std::mem::align_of::<f32>() != 0 {
        set_last_error("misaligned out_ret pointer in kproof_call_*_f32");
        return -1;
    }
    let vopts = match validate_exec_opts(opts) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let (local_bufs, nbufs) = match snapshot_bufs(bufs, num_bufs) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    if prep.returns != ReturnDecl::Float32 {
        set_last_error("kproof_call_*_f32 requires a float32-returning kernel");
        return -4;
    }
    if ctx_bytes < prep.ctx_bytes {
        set_last_error(format!(
            "ctx_bytes ({ctx_bytes}) smaller than contract ctx size ({})",
            prep.ctx_bytes
        ));
        return -4;
    }
    // Snapshot caller ctx into 8-byte aligned private stack storage BEFORE validating and invoking (`S3`/`L3`).
    let mut local_ctx = MaybeUninit::<[u64; MAX_PAR_CTX_BYTES / 8]>::uninit();
    let local_ptr = local_ctx.as_mut_ptr() as *mut u8;
    std::ptr::copy_nonoverlapping(ctx_ptr, local_ptr, prep.ctx_bytes);
    if let Err(msg) = prep.validate_with_buffers(
        local_ptr,
        prep.ctx_bytes,
        &local_bufs[..nbufs],
        vopts.max_work_iters,
    ) {
        set_last_error(msg);
        return -4;
    }
    if let Err(msg) = check_out_ptr_no_alias(prep, local_ptr, out_ret as u64, 4, "out_ret") {
        set_last_error(msg);
        return -4;
    }
    let _ftz =
        ScopedFlushDenormals::enter_if((vopts.flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0);
    let val = prep.handle.call_raw_f32(local_ptr);
    out_ret.write(val);
    clear_last_error();
    0
}

/// Acquire a direct, lock-free, reference-counted handle to a registered `ContextStruct` kernel.
/// Eliminates per-call string lookup and `RwLock` overhead (~15 ns/call in C/C#/Python!).
/// Caller must release with `kproof_kernel_free`. Safe even if `reg` is later modified or freed.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_get(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *mut KproofKernelHandle {
    ffi_catch(std::ptr::null_mut(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_get");
            return std::ptr::null_mut();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null_mut();
        };
        match resolve_prepared_ctx(&r, key_str) {
            Ok(prep) => {
                clear_last_error();
                kern_handles().insert(prep) as *mut KproofKernelHandle
            }
            Err((_rc, msg)) => {
                set_last_error(msg);
                std::ptr::null_mut()
            }
        }
    })
}

/// Release a handle previously returned by `kproof_kernel_get`.
/// Safe on null, stale, double-freed, or forged pointers (generational handle table).
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_free(handle: *mut KproofKernelHandle) {
    ffi_catch((), || {
        let _ = kern_handles().remove(handle as usize);
    });
}

/// Inspect the verified return kind of a `KproofKernelHandle` (`KPROOF_RET_VOID=0`, `KPROOF_RET_U64=1`,
/// `KPROOF_RET_SCALAR_SUB64=2`, `KPROOF_RET_F32=3`, or `-1` on null/invalid handle).
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_return_kind(handle: *const KproofKernelHandle) -> c_int {
    ffi_catch(-99, || {
        let Some(prep) = lookup_kernel(handle) else {
            set_last_error("null or invalid handle in kproof_kernel_return_kind");
            return -1;
        };
        clear_last_error();
        match prep.returns {
            ReturnDecl::Void => KPROOF_RET_VOID,
            ReturnDecl::Scalar { bits: 64 } => KPROOF_RET_U64,
            ReturnDecl::Scalar { .. } => KPROOF_RET_SCALAR_SUB64,
            ReturnDecl::Float32 => KPROOF_RET_F32,
        }
    })
}

/// Zero-lookup, zero-allocation direct-handle trampoline for `void`/`u64` kernels
/// enforcing explicit `KproofBufferDesc` extents and optional `KproofExecOpts` in Rust.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_handle_u64(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let Some(prep) = lookup_kernel(handle) else {
            set_last_error("null or invalid handle in kproof_call_handle_u64");
            return -1;
        };
        if ctx_ptr.is_null() {
            set_last_error("null ctx_ptr in kproof_call_handle_u64");
            return -1;
        }
        call_prepared_u64(&prep, ctx_ptr, ctx_bytes, bufs, num_bufs, out_ret, opts)
    })
}

/// Zero-lookup, zero-allocation direct-handle trampoline for `f32` kernels
/// enforcing explicit `KproofBufferDesc` extents and optional `KproofExecOpts` in Rust.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_handle_f32(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut f32,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let Some(prep) = lookup_kernel(handle) else {
            set_last_error("null or invalid handle in kproof_call_handle_f32");
            return -1;
        };
        if ctx_ptr.is_null() {
            set_last_error("null ctx_ptr in kproof_call_handle_f32");
            return -1;
        }
        call_prepared_f32(&prep, ctx_ptr, ctx_bytes, bufs, num_bufs, out_ret, opts)
    })
}

/// Generic zero-copy C ABI trampoline for **any** registered `.kasm` kernel taking a `ContextStruct`
/// parameter (returning `void` or `u64`/`u32`). `ctx_bytes` must be `>=` the contract's context struct
/// byte size, `bufs[0..num_bufs]` must describe every pointer field, and `out_ret`/`opts` may be null.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_ctx_u64(
    reg: *const KproofRegistry,
    key: *const c_char,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_ctx_u64");
            return -1;
        };
        if ctx_ptr.is_null() {
            set_last_error("null ctx_ptr in kproof_call_ctx_u64");
            return -1;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let prep = match resolve_prepared_ctx(&r, key_str) {
            Ok(v) => v,
            Err((rc, msg)) => {
                set_last_error(msg);
                return rc;
            }
        };
        call_prepared_u64(&prep, ctx_ptr, ctx_bytes, bufs, num_bufs, out_ret, opts)
    })
}

/// Generic zero-copy C ABI trampoline for **any** registered `.kasm` `ContextStruct` kernel returning `f32`.
#[no_mangle]
pub unsafe extern "C" fn kproof_call_ctx_f32(
    reg: *const KproofRegistry,
    key: *const c_char,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    out_ret: *mut f32,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_ctx_f32");
            return -1;
        };
        if ctx_ptr.is_null() {
            set_last_error("null ctx_ptr in kproof_call_ctx_f32");
            return -1;
        }
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let prep = match resolve_prepared_ctx(&r, key_str) {
            Ok(v) => v,
            Err((rc, msg)) => {
                set_last_error(msg);
                return rc;
            }
        };
        call_prepared_f32(&prep, ctx_ptr, ctx_bytes, bufs, num_bufs, out_ret, opts)
    })
}
