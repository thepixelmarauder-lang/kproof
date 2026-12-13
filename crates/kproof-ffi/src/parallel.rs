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

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn call_prepared_parallel(
    prep: &PreparedCtxKernel,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    workers: usize,
    opts: *const KproofExecOpts,
) -> c_int {
    let exec_opts = match validate_exec_opts(opts) {
        Ok(o) => o,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let (buf_snap, n_bufs) = match snapshot_bufs(bufs, num_bufs) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let contract = &prep.contract;
    if prep.returns != ReturnDecl::Void {
        set_last_error("kproof_call_*_parallel only supports `void` kernels");
        return -4;
    }
    if ctx_bytes < prep.ctx_bytes || len_field_offset.checked_add(8).map_or(true, |e| e > ctx_bytes) {
        set_last_error("invalid ctx_bytes or len_field_offset in kproof_call_*_parallel");
        return -4;
    }
    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        set_last_error("kernel does not take a ContextStruct");
        return -4;
    };
    let Some(lf) = fields.iter().find(|f| f.offset as usize == len_field_offset) else {
        set_last_error("len_field_offset does not match any contract field");
        return -4;
    };
    let CtxFieldKind::Scalar64 { min_u64, max_u64 } = lf.kind else {
        set_last_error("len_field_offset does not point to a Scalar64 length field");
        return -4;
    };
    if total_len < min_u64 || total_len > max_u64 {
        set_last_error(format!("total_len ({total_len}) outside verified bounds [{min_u64}, {max_u64}]"));
        return -4;
    }
    let mut base_ctx = AlignedCtxBuf::ZERO;
    std::ptr::copy_nonoverlapping(ctx_ptr, base_ctx.as_mut_ptr(), ctx_bytes);
    base_ctx[len_field_offset..len_field_offset + 8].copy_from_slice(&total_len.to_ne_bytes());
    if let Err(msg) = prep.validate_with_buffers(
        base_ctx.as_ptr(),
        ctx_bytes,
        &buf_snap[..n_bufs],
        exec_opts.max_work_iters,
    ) {
        set_last_error(msg);
        return -4;
    }

    let mut ptr_offs = [0usize; MAX_PAR_PTRS];
    let mut elem_sizes = [0usize; MAX_PAR_PTRS];
    let mut max_split_align = 1u64;
    for idx in 0..num_split_ptrs {
        let off = std::ptr::read_unaligned(ptr_field_offsets.add(idx));
        let esz = std::ptr::read_unaligned(ptr_elem_sizes.add(idx));
        if off.checked_add(8).map_or(true, |e| e > ctx_bytes) {
            set_last_error("ptr_field_offset out of ctx bounds");
            return -4;
        }
        if ptr_offs[..idx].contains(&off) {
            set_last_error(format!("duplicate ptr_field_offset {off} in kproof_call_*_parallel"));
            return -4;
        }
        let Some(pf) = fields.iter().find(|f| f.offset as usize == off) else {
            set_last_error("ptr_field_offset does not match any contract field");
            return -4;
        };
        let CtxFieldKind::Ptr { ref region } = pf.kind else {
            set_last_error("ptr_field_offset does not point to a Ptr field");
            return -4;
        };
        let Some(reg_decl) = contract.region(region) else {
            set_last_error("missing region declaration");
            return -4;
        };
        if reg_decl.len_param != lf.name {
            set_last_error(format!(
                "split pointer '{}' uses len_param '{}', which does not match split length field '{}'",
                pf.name, reg_decl.len_param, lf.name
            ));
            return -4;
        }
        if reg_decl.elem_size as usize != esz {
            set_last_error(format!("ptr_elem_sizes[{idx}] ({esz}) != contract elem_size ({})", reg_decl.elem_size));
            return -4;
        }
        let base_ptr = u64::from_ne_bytes(base_ctx[off..off + 8].try_into().unwrap());
        let Some(total_bytes) = total_len.checked_mul(esz as u64) else {
            set_last_error("total_len * elem_size overflow in kproof_call_*_parallel");
            return -4;
        };
        if base_ptr.checked_add(total_bytes).is_none() {
            set_last_error("pointer + total_bytes wraparound in kproof_call_*_parallel");
            return -4;
        }
        if (64u64 * esz as u64) % reg_decl.align_bytes != 0 {
            max_split_align = max_split_align.max(reg_decl.align_bytes);
        }
        ptr_offs[idx] = off;
        elem_sizes[idx] = esz;
    }

    for p in &prep.ptrs {
        if p.is_rw && !ptr_offs[..num_split_ptrs].contains(&p.offset) {
            set_last_error(format!(
                "ReadWrite region at ctx +{} is not in ptr_field_offsets; refusing parallel execution to prevent data race",
                p.offset
            ));
            return -4;
        }
    }

    let eff_max = FastPool::query_effective_workers();
    let mut n_workers = if workers == 0 { eff_max } else { workers.min(eff_max) }.max(1);
    if max_split_align > 1 {
        n_workers = 1;
    }
    if n_workers > 1 && total_len > 0 {
        if let Err(msg) = check_1d_rw_non_aliasing(prep, &base_ctx) {
            set_last_error(msg);
            return -4;
        }
    }
    let mut tile_elems = total_len;
    if n_workers > 1 && total_len > 0 {
        let valid_tile = |t: u64| -> bool {
            if t == 0 {
                return false;
            }
            if min_u64 == 0 {
                return true;
            }
            if t < min_u64 {
                return false;
            }
            let rem = total_len % t;
            rem == 0 || rem >= min_u64
        };
        // Dynamic work-stealing micro-tiles (~4 tiles per worker, 1024 elems for compute-heavy
        // kernels or 4096 elems for lightweight memory-bound kernels, 64-elem aligned).
        let min_tile = prep.min_tile_elems;
        let mut chosen = None;
        for &mult in &[4u64, 2u64] {
            let target = (n_workers as u64).saturating_mul(mult);
            let raw = total_len.div_ceil(target).max(min_tile);
            let cand = raw.checked_next_multiple_of(64).unwrap_or(total_len).min(total_len);
            if valid_tile(cand) {
                chosen = Some(cand);
                break;
            }
        }
        if let Some(t) = chosen {
            tile_elems = t;
            let actual_tiles = total_len.div_ceil(tile_elems) as usize;
            n_workers = n_workers.min(actual_tiles).max(1);
        } else {
            while n_workers > 1 {
                let raw = total_len.div_ceil(n_workers as u64);
                let cand = raw.checked_next_multiple_of(64).unwrap_or(total_len).min(total_len);
                if valid_tile(cand) {
                    tile_elems = cand;
                    break;
                }
                n_workers -= 1;
            }
            if n_workers <= 1 {
                tile_elems = total_len;
            }
        }
    }

    let job = ParallelJob {
        handle: &prep.handle as *const GenericCtxHandle,
        base_ctx,
        ctx_bytes,
        active_workers: n_workers,
        flush_denormals: (exec_opts.flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0,
        fp_mode: 0,
        kind: ParallelKind::Linear1D {
            len_off: len_field_offset,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs: num_split_ptrs,
        },
    };
    if let Err(e) = FastPool::dispatch_job(job) {
        set_last_error(e);
        return -99;
    }
    clear_last_error();
    0
}

/// Direct-handle multi-core 1D parallel reduction dispatcher (deterministic chunk fold, zero key lookup!).
///
/// `reduce_op`:
/// - `0` = `SUM_F32`, `1` = `MIN_F32`, `2` = `MAX_F32` (requires `ReturnDecl::Float32`; `*out_bits` gets `f32::to_bits() as u64`)
/// - `3` = `SUM_F64`, `4` = `MIN_F64`, `5` = `MAX_F64` (requires `ReturnDecl::Scalar`; `*out_bits` gets `f64::to_bits()`)
/// - `6` = `SUM_U64`, `7` = `MIN_U64`, `8` = `MAX_U64` (requires `ReturnDecl::Scalar`; `*out_bits` gets `u64`)
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_handle_parallel_reduce(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    workers: usize,
    reduce_op: u32,
    out_bits: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        kproof_call_handle_parallel_reduce_inner(
            handle,
            ctx_ptr,
            ctx_bytes,
            bufs,
            num_bufs,
            len_field_offset,
            total_len,
            ptr_field_offsets,
            ptr_elem_sizes,
            num_split_ptrs,
            workers,
            reduce_op,
            out_bits,
            opts,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn kproof_call_handle_parallel_reduce_inner(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    workers: usize,
    reduce_op: u32,
    out_bits: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    let exec_opts = match validate_exec_opts(opts) {
        Ok(o) => o,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let Some(h) = lookup_kernel(handle) else {
        set_last_error("null or invalid handle in kproof_call_handle_parallel_reduce");
        return -1;
    };
    if ctx_ptr.is_null()
        || out_bits.is_null()
        || (num_split_ptrs > 0 && (ptr_field_offsets.is_null() || ptr_elem_sizes.is_null()))
    {
        set_last_error("null pointer argument to kproof_call_handle_parallel_reduce");
        return -1;
    }
    let (buf_snap, n_bufs) = match snapshot_bufs(bufs, num_bufs) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    if (out_bits as usize) % std::mem::align_of::<u64>() != 0 {
        set_last_error("misaligned out_bits pointer in kproof_call_handle_parallel_reduce");
        return -1;
    }
    if reduce_op > 8 {
        set_last_error(format!(
            "invalid reduce_op {reduce_op} in kproof_call_handle_parallel_reduce (expected 0..=8)"
        ));
        return -4;
    }
    if ctx_bytes > MAX_PAR_CTX_BYTES || num_split_ptrs > MAX_PAR_PTRS {
        set_last_error("ctx_bytes (>1024) or num_split_ptrs (>128) exceeds parallel reduce limit");
        return -4;
    }

    let prep = &*h;
    let contract = &prep.contract;
    let is_f32_ret = reduce_op <= 2;
    if is_f32_ret {
        if contract.returns != ReturnDecl::Float32 {
            set_last_error("kproof_call_handle_parallel_reduce f32 op requires `returns f32` kernel");
            return -4;
        }
    } else if !matches!(contract.returns, ReturnDecl::Scalar { bits: 64 }) {
        set_last_error("kproof_call_handle_parallel_reduce f64/u64 op requires 64-bit `returns u64` kernel");
        return -4;
    }
    if ctx_bytes < prep.ctx_bytes || len_field_offset.checked_add(8).map_or(true, |e| e > ctx_bytes) {
        set_last_error("invalid ctx_bytes or len_field_offset in kproof_call_handle_parallel_reduce");
        return -4;
    }
    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        set_last_error("kernel does not take a ContextStruct parameter");
        return -4;
    };
    let Some(lf) = fields.iter().find(|f| f.offset as usize == len_field_offset) else {
        set_last_error("len_field_offset does not match any contract field");
        return -4;
    };
    let CtxFieldKind::Scalar64 { min_u64, max_u64 } = lf.kind else {
        set_last_error("len_field_offset does not point to a Scalar64 length field");
        return -4;
    };
    if total_len < min_u64 || total_len > max_u64 {
        set_last_error(format!(
            "total_len ({total_len}) outside verified bounds [{min_u64}, {max_u64}]"
        ));
        return -4;
    }

    let mut base_ctx = AlignedCtxBuf::ZERO;
    std::ptr::copy_nonoverlapping(ctx_ptr, base_ctx.as_mut_ptr(), ctx_bytes);
    base_ctx[len_field_offset..len_field_offset + 8].copy_from_slice(&total_len.to_ne_bytes());
    if let Err(msg) = prep.validate_with_buffers(
        base_ctx.as_ptr(),
        ctx_bytes,
        &buf_snap[..n_bufs],
        exec_opts.max_work_iters,
    ) {
        set_last_error(msg);
        return -4;
    }
    if let Err(msg) = check_out_ptr_no_alias(prep, base_ctx.as_ptr(), out_bits as u64, 8, "out_bits") {
        set_last_error(msg);
        return -4;
    }

    let mut ptr_offs = [0usize; MAX_PAR_PTRS];
    let mut elem_sizes = [0usize; MAX_PAR_PTRS];
    let mut max_split_align = 1u64;
    for idx in 0..num_split_ptrs {
        let off = std::ptr::read_unaligned(ptr_field_offsets.add(idx));
        let esz = std::ptr::read_unaligned(ptr_elem_sizes.add(idx));
        if off.checked_add(8).map_or(true, |e| e > ctx_bytes) {
            set_last_error("ptr_field_offset out of ctx bounds");
            return -4;
        }
        if ptr_offs[..idx].contains(&off) {
            set_last_error(format!(
                "duplicate ptr_field_offset {off} in kproof_call_handle_parallel_reduce"
            ));
            return -4;
        }
        let Some(pf) = fields.iter().find(|f| f.offset as usize == off) else {
            set_last_error("ptr_field_offset does not match any contract field");
            return -4;
        };
        let CtxFieldKind::Ptr { ref region } = pf.kind else {
            set_last_error("ptr_field_offset does not point to a Ptr field");
            return -4;
        };
        let Some(reg_decl) = contract.region(region) else {
            set_last_error("missing region declaration");
            return -4;
        };
        if reg_decl.len_param != lf.name {
            set_last_error(format!(
                "split pointer '{}' uses len_param '{}', which does not match split length field '{}'",
                pf.name, reg_decl.len_param, lf.name
            ));
            return -4;
        }
        if reg_decl.elem_size as usize != esz {
            set_last_error(format!(
                "ptr_elem_sizes[{idx}] ({esz}) != contract elem_size ({})",
                reg_decl.elem_size
            ));
            return -4;
        }
        let base_ptr = u64::from_ne_bytes(base_ctx[off..off + 8].try_into().unwrap());
        let Some(total_bytes) = total_len.checked_mul(esz as u64) else {
            set_last_error("total_len * elem_size overflow in kproof_call_handle_parallel_reduce");
            return -4;
        };
        if base_ptr.checked_add(total_bytes).is_none() {
            set_last_error("pointer + total_bytes wraparound in kproof_call_handle_parallel_reduce");
            return -4;
        }
        if (64u64 * esz as u64) % reg_decl.align_bytes != 0 {
            max_split_align = max_split_align.max(reg_decl.align_bytes);
        }
        ptr_offs[idx] = off;
        elem_sizes[idx] = esz;
    }

    if num_split_ptrs == 0 && !prep.ptrs.is_empty() {
        set_last_error(
            "kproof_call_handle_parallel_reduce requires at least one split pointer when kernel has array parameters",
        );
        return -4;
    }
    for p in &prep.ptrs {
        if p.is_rw && !ptr_offs[..num_split_ptrs].contains(&p.offset) {
            set_last_error(format!(
                "ReadWrite region at ctx +{} is not in ptr_field_offsets; refusing parallel reduction to prevent data race",
                p.offset
            ));
            return -4;
        }
    }

    let eff_max = FastPool::query_effective_workers();
    let mut n_workers = if workers == 0 {
        eff_max
    } else {
        workers.min(eff_max)
    }
    .max(1);
    if max_split_align > 1 || total_len == 0 {
        n_workers = 1;
    }
    if n_workers > 1 && total_len > 0 {
        if let Err(msg) = check_1d_rw_non_aliasing(prep, &base_ctx) {
            set_last_error(msg);
            return -4;
        }
    }

    let mut tile_elems = total_len;
    let mut num_chunks = 1usize;
    if n_workers > 1 && total_len > 0 {
        let valid_tile = |t: u64| -> bool {
            if t == 0 {
                return false;
            }
            let chunks = total_len.div_ceil(t);
            if chunks > MAX_REDUCE_CHUNKS as u64 {
                return false;
            }
            if min_u64 == 0 {
                return true;
            }
            if t < min_u64 {
                return false;
            }
            let rem = total_len % t;
            rem == 0 || rem >= min_u64
        };
        let min_tile = prep.min_tile_elems;
        let mut chosen = None;
        for &mult in &[4u64, 2u64, 1u64] {
            let target = (n_workers as u64).saturating_mul(mult).min(MAX_REDUCE_CHUNKS as u64);
            let min_chunk_for_cap = total_len.div_ceil(MAX_REDUCE_CHUNKS as u64);
            let raw = total_len.div_ceil(target).max(min_tile).max(min_chunk_for_cap);
            let cand = raw.checked_next_multiple_of(64).unwrap_or(total_len).min(total_len);
            if valid_tile(cand) {
                chosen = Some(cand);
                break;
            }
        }
        if let Some(t) = chosen {
            tile_elems = t;
            num_chunks = total_len.div_ceil(tile_elems) as usize;
            n_workers = n_workers.min(num_chunks).max(1);
        } else {
            n_workers = 1;
            tile_elems = total_len;
            num_chunks = 1;
        }
    }

    let mut partials = [PaddedU64(0); MAX_REDUCE_CHUNKS];
    let job = ParallelJob {
        handle: &prep.handle as *const GenericCtxHandle,
        base_ctx,
        ctx_bytes,
        active_workers: n_workers,
        flush_denormals: (exec_opts.flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0,
        fp_mode: 0,
        kind: ParallelKind::Reduce1D {
            len_off: len_field_offset,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs: num_split_ptrs,
            is_f32_ret,
            deterministic_chunks: true,
            partials: partials.as_mut_ptr(),
            num_chunks,
        },
    };
    let _ran_par = match FastPool::dispatch_job(job) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return -99;
        }
    };
    let eff_chunks = num_chunks;

    let reduced: u64 = if eff_chunks <= 1 {
        partials[0].0
    } else {
        match reduce_op {
            0 => {
                // SUM_F32: fold chunk sums in f64 (starting from partials[0] to preserve `-0.0` sign, `H8`)
                let mut acc = f32::from_bits(partials[0].0 as u32) as f64;
                for p in &partials[1..eff_chunks] {
                    acc += f32::from_bits(p.0 as u32) as f64;
                }
                (acc as f32).to_bits() as u64
            }
            1 => {
                // Associative NaN-propagating MIN_F32 merge across parallel chunks.
                let mut acc = f32::from_bits(partials[0].0 as u32);
                for p in &partials[1..eff_chunks] {
                    let v = f32::from_bits(p.0 as u32);
                    acc = if acc.is_nan() {
                        acc
                    } else if v.is_nan() || v < acc {
                        v
                    } else {
                        acc
                    };
                }
                acc.to_bits() as u64
            }
            2 => {
                // Associative NaN-propagating MAX_F32 merge across parallel chunks.
                let mut acc = f32::from_bits(partials[0].0 as u32);
                for p in &partials[1..eff_chunks] {
                    let v = f32::from_bits(p.0 as u32);
                    acc = if acc.is_nan() {
                        acc
                    } else if v.is_nan() || v > acc {
                        v
                    } else {
                        acc
                    };
                }
                acc.to_bits() as u64
            }
            3 => {
                let mut acc = f64::from_bits(partials[0].0);
                for p in &partials[1..eff_chunks] {
                    acc += f64::from_bits(p.0);
                }
                acc.to_bits()
            }
            4 => {
                // Associative NaN-propagating MIN_F64 merge across parallel chunks.
                let mut acc = f64::from_bits(partials[0].0);
                for p in &partials[1..eff_chunks] {
                    let v = f64::from_bits(p.0);
                    acc = if acc.is_nan() {
                        acc
                    } else if v.is_nan() || v < acc {
                        v
                    } else {
                        acc
                    };
                }
                acc.to_bits()
            }
            5 => {
                // Associative NaN-propagating MAX_F64 merge across parallel chunks.
                let mut acc = f64::from_bits(partials[0].0);
                for p in &partials[1..eff_chunks] {
                    let v = f64::from_bits(p.0);
                    acc = if acc.is_nan() {
                        acc
                    } else if v.is_nan() || v > acc {
                        v
                    } else {
                        acc
                    };
                }
                acc.to_bits()
            }
            6 => {
                let mut acc = 0u64;
                for p in &partials[..eff_chunks] {
                    acc = acc.wrapping_add(p.0);
                }
                acc
            }
            7 => {
                let mut acc = partials[0].0;
                for p in &partials[1..eff_chunks] {
                    acc = acc.min(p.0);
                }
                acc
            }
            _ => {
                let mut acc = partials[0].0;
                for p in &partials[1..eff_chunks] {
                    acc = acc.max(p.0);
                }
                acc
            }
        }
    };
    *out_bits = reduced;
    clear_last_error();
    0
}

/// Direct-handle multi-core 2-phase zero-allocation in-place stream compaction dispatcher!
///
/// Phase 1: Splits `[0..total_len)` across up to 64 cache-line-aligned chunks on `FastPool`,
/// running the verified compaction kernel on each disjoint slice so chunk `k` writes at most
/// `counts[k] <= chunk_len_k` elements into `[start_k .. start_k + chunk_len_k)`.
///
/// Security check (`SEC-38` / `SEC-39`): Before Phase 2 touches a single byte, verifies every
/// chunk's returned `counts[k] <= chunk_len_k` (fail-closed `-4` on forged/invalid counts!) and
/// pairwise disjointness of all compacted `ReadWrite` buffers.
///
/// Phase 2: Packs the compacted output buffer(s) (`compact_ptr_offsets`) left-to-right in-place
/// with `std::ptr::copy` (`dst_elems <= start_k` holds by induction for every chunk), yielding
/// 100% deterministic output order identical to single-core execution with 0 bytes allocated!
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_handle_parallel_compact(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    compact_ptr_offsets: *const usize,
    num_compact_ptrs: usize,
    workers: usize,
    out_count: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        kproof_call_handle_parallel_compact_inner(
            handle,
            ctx_ptr,
            ctx_bytes,
            bufs,
            num_bufs,
            len_field_offset,
            total_len,
            ptr_field_offsets,
            ptr_elem_sizes,
            num_split_ptrs,
            compact_ptr_offsets,
            num_compact_ptrs,
            workers,
            out_count,
            opts,
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn kproof_call_handle_parallel_compact_inner(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    compact_ptr_offsets: *const usize,
    num_compact_ptrs: usize,
    workers: usize,
    out_count: *mut u64,
    opts: *const KproofExecOpts,
) -> c_int {
    let exec_opts = match validate_exec_opts(opts) {
        Ok(o) => o,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let Some(h) = lookup_kernel(handle) else {
        set_last_error("null or invalid handle in kproof_call_handle_parallel_compact");
        return -1;
    };
    if ctx_ptr.is_null()
        || out_count.is_null()
        || (num_split_ptrs > 0 && (ptr_field_offsets.is_null() || ptr_elem_sizes.is_null()))
        || (num_compact_ptrs > 0 && compact_ptr_offsets.is_null())
    {
        set_last_error("null pointer argument to kproof_call_handle_parallel_compact");
        return -1;
    }
    let (buf_snap, n_bufs) = match snapshot_bufs(bufs, num_bufs) {
        Ok(v) => v,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    if (out_count as usize) % std::mem::align_of::<u64>() != 0 {
        set_last_error("misaligned out_count pointer in kproof_call_handle_parallel_compact");
        return -1;
    }
    if num_compact_ptrs == 0 || num_compact_ptrs > MAX_PAR_PTRS {
        set_last_error(format!(
            "num_compact_ptrs must be in 1..={MAX_PAR_PTRS} for kproof_call_handle_parallel_compact"
        ));
        return -4;
    }
    let prep = &*h;
    if ctx_bytes < prep.ctx_bytes || ctx_bytes > MAX_PAR_CTX_BYTES || num_split_ptrs > MAX_PAR_PTRS {
        set_last_error("ctx_bytes or num_split_ptrs out of range in kproof_call_handle_parallel_compact");
        return -4;
    }
    let contract = &prep.contract;
    if !matches!(contract.returns, ReturnDecl::Scalar { .. }) {
        set_last_error("kproof_call_handle_parallel_compact requires a kernel returning a u64 element count");
        return -4;
    }
    if len_field_offset.checked_add(8).map_or(true, |e| e > ctx_bytes) {
        set_last_error("len_field_offset out of ctx bounds");
        return -4;
    }
    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        set_last_error("kernel does not take a ContextStruct parameter");
        return -4;
    };
    let Some(lf) = fields.iter().find(|f| f.offset as usize == len_field_offset) else {
        set_last_error("len_field_offset does not match any contract field");
        return -4;
    };
    let CtxFieldKind::Scalar64 { min_u64, max_u64 } = lf.kind else {
        set_last_error("len_field_offset does not point to a Scalar64 length field");
        return -4;
    };
    if total_len < min_u64 || total_len > max_u64 {
        set_last_error(format!(
            "total_len ({total_len}) outside verified bounds [{min_u64}, {max_u64}]"
        ));
        return -4;
    }

    let mut base_ctx = AlignedCtxBuf::ZERO;
    std::ptr::copy_nonoverlapping(ctx_ptr, base_ctx.as_mut_ptr(), ctx_bytes);
    base_ctx[len_field_offset..len_field_offset + 8].copy_from_slice(&total_len.to_ne_bytes());
    if let Err(msg) = prep.validate_with_buffers(
        base_ctx.as_ptr(),
        ctx_bytes,
        &buf_snap[..n_bufs],
        exec_opts.max_work_iters,
    ) {
        set_last_error(msg);
        return -4;
    }
    if let Err(msg) = check_out_ptr_no_alias(prep, base_ctx.as_ptr(), out_count as u64, 8, "out_count") {
        set_last_error(msg);
        return -4;
    }

    let mut ptr_offs = [0usize; MAX_PAR_PTRS];
    let mut elem_sizes = [0usize; MAX_PAR_PTRS];
    let mut split_base_ptrs = [0u64; MAX_PAR_PTRS];
    let mut split_is_rw = [false; MAX_PAR_PTRS];
    let mut max_split_align = 1u64;
    for idx in 0..num_split_ptrs {
        let off = std::ptr::read_unaligned(ptr_field_offsets.add(idx));
        let esz = std::ptr::read_unaligned(ptr_elem_sizes.add(idx));
        if off.checked_add(8).map_or(true, |e| e > ctx_bytes) {
            set_last_error("ptr_field_offset out of ctx bounds");
            return -4;
        }
        if ptr_offs[..idx].contains(&off) {
            set_last_error(format!(
                "duplicate ptr_field_offset {off} in kproof_call_handle_parallel_compact"
            ));
            return -4;
        }
        let Some(pf) = fields.iter().find(|f| f.offset as usize == off) else {
            set_last_error("ptr_field_offset does not match any contract field");
            return -4;
        };
        let CtxFieldKind::Ptr { ref region } = pf.kind else {
            set_last_error("ptr_field_offset does not point to a Ptr field");
            return -4;
        };
        let Some(reg_decl) = contract.region(region) else {
            set_last_error("missing region declaration");
            return -4;
        };
        if reg_decl.len_param != lf.name {
            set_last_error(format!(
                "split pointer '{}' uses len_param '{}', which does not match split length field '{}'",
                pf.name, reg_decl.len_param, lf.name
            ));
            return -4;
        }
        if reg_decl.elem_size as usize != esz {
            set_last_error(format!(
                "ptr_elem_sizes[{idx}] ({esz}) != contract elem_size ({})",
                reg_decl.elem_size
            ));
            return -4;
        }
        let base_ptr = u64::from_ne_bytes(base_ctx[off..off + 8].try_into().unwrap());
        let Some(total_bytes) = total_len.checked_mul(esz as u64) else {
            set_last_error("total_len * elem_size overflow in kproof_call_handle_parallel_compact");
            return -4;
        };
        if total_bytes > isize::MAX as u64 {
            set_last_error("total_bytes exceeds isize::MAX in kproof_call_handle_parallel_compact");
            return -4;
        }
        if base_ptr.checked_add(total_bytes).is_none() {
            set_last_error("pointer + total_bytes wraparound in kproof_call_handle_parallel_compact");
            return -4;
        }
        if (64u64 * esz as u64) % reg_decl.align_bytes != 0 {
            max_split_align = max_split_align.max(reg_decl.align_bytes);
        }
        ptr_offs[idx] = off;
        elem_sizes[idx] = esz;
        split_base_ptrs[idx] = base_ptr;
        split_is_rw[idx] = matches!(reg_decl.perm, RegionPerm::ReadWrite);
    }

    // Every ReadWrite region in the contract MUST be split across chunks (prevents data races!)
    for p in &prep.ptrs {
        if p.is_rw && !ptr_offs[..num_split_ptrs].contains(&p.offset) {
            set_last_error(format!(
                "ReadWrite region at ctx +{} is not in ptr_field_offsets; refusing parallel compaction to prevent data race",
                p.offset
            ));
            return -4;
        }
    }

    // Validate compact_ptr_offsets: unique, each is a ReadWrite split pointer, pairwise byte-disjoint (SEC-39)
    let mut compact_offs = [0usize; MAX_PAR_PTRS];
    let mut compact_bufs = [(0u64, 0usize); MAX_PAR_PTRS]; // (base_ptr, elem_size)
    for ci in 0..num_compact_ptrs {
        let off = std::ptr::read_unaligned(compact_ptr_offsets.add(ci));
        if compact_offs[..ci].contains(&off) {
            set_last_error(format!(
                "duplicate compact_ptr_offset {off} in kproof_call_handle_parallel_compact"
            ));
            return -4;
        }
        let Some(s_idx) = ptr_offs[..num_split_ptrs].iter().position(|&o| o == off) else {
            set_last_error(format!(
                "compact_ptr_offset {off} is not in ptr_field_offsets"
            ));
            return -4;
        };
        if !split_is_rw[s_idx] {
            set_last_error(format!(
                "compact_ptr_offset {off} points to a ReadOnly region; refusing Phase-2 compaction write"
            ));
            return -4;
        }
        compact_offs[ci] = off;
        compact_bufs[ci] = (split_base_ptrs[s_idx], elem_sizes[s_idx]);
    }
    if total_len > 0 {
        // Unconditional non-aliasing for ALL ReadWrite buffers vs every other buffer (Phase 1 + Phase 2 safety)
        if let Err(msg) = check_1d_rw_non_aliasing(prep, &base_ctx) {
            set_last_error(msg);
            return -4;
        }
        for i in 0..num_compact_ptrs {
            let a0 = compact_bufs[i].0;
            let a1 = a0 + total_len * (compact_bufs[i].1 as u64);
            for j in (i + 1)..num_compact_ptrs {
                let b0 = compact_bufs[j].0;
                let b1 = b0 + total_len * (compact_bufs[j].1 as u64);
                if a0 < b1 && b0 < a1 {
                    set_last_error("overlapping compact_ptr_offsets buffers in kproof_call_handle_parallel_compact");
                    return -4;
                }
            }
        }
    }

    let eff_max = FastPool::query_effective_workers();
    let mut n_workers = if workers == 0 {
        eff_max
    } else {
        workers.min(eff_max)
    }
    .max(1);
    if max_split_align > 1 || total_len == 0 {
        n_workers = 1;
    }

    let mut tile_elems = total_len;
    let mut num_chunks = 1usize;
    if n_workers > 1 && total_len > 0 {
        let valid_tile = |t: u64| -> bool {
            if t == 0 {
                return false;
            }
            let chunks = total_len.div_ceil(t);
            if chunks > MAX_REDUCE_CHUNKS as u64 {
                return false;
            }
            if min_u64 == 0 {
                return true;
            }
            if t < min_u64 {
                return false;
            }
            let rem = total_len % t;
            rem == 0 || rem >= min_u64
        };
        let mut chosen = None;
        for &mult in &[2u64, 1u64] {
            let target = (n_workers as u64).saturating_mul(mult).min(MAX_REDUCE_CHUNKS as u64);
            let min_chunk_for_cap = total_len.div_ceil(MAX_REDUCE_CHUNKS as u64);
            let raw = total_len.div_ceil(target).max(4096).max(min_chunk_for_cap);
            let cand = raw.checked_next_multiple_of(64).unwrap_or(total_len).min(total_len);
            if valid_tile(cand) {
                chosen = Some(cand);
                break;
            }
        }
        if let Some(t) = chosen {
            tile_elems = t;
            num_chunks = total_len.div_ceil(tile_elems) as usize;
            n_workers = n_workers.min(num_chunks).max(1);
        } else {
            n_workers = 1;
            tile_elems = total_len;
            num_chunks = 1;
        }
    }

    // Phase 1: Parallel disjoint-chunk compaction into each chunk's own slice `[start..start+len)`
    let ret_mask = match contract.returns {
        ReturnDecl::Scalar { bits } if bits < 64 => (1u64 << bits) - 1,
        _ => u64::MAX,
    };
    let mut counts = [PaddedU64(0); MAX_REDUCE_CHUNKS];
    let job = ParallelJob {
        handle: &prep.handle as *const GenericCtxHandle,
        base_ctx,
        ctx_bytes,
        active_workers: n_workers,
        flush_denormals: (exec_opts.flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0,
        fp_mode: 0,
        kind: ParallelKind::Reduce1D {
            len_off: len_field_offset,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs: num_split_ptrs,
            is_f32_ret: false,
            deterministic_chunks: false,
            partials: counts.as_mut_ptr(),
            num_chunks,
        },
    };
    let ran_par = match FastPool::dispatch_job(job) {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return -99;
        }
    };

    if !ran_par || num_chunks <= 1 {
        let c0 = counts[0].0 & ret_mask;
        if c0 > total_len {
            set_last_error(format!(
                "compaction kernel returned count {} > total_len {} (SEC-38 fail-closed)",
                c0, total_len
            ));
            return -4;
        }
        *out_count = c0;
        clear_last_error();
        return 0;
    }

    // SEC-38: Fail-closed verification of EVERY chunk count BEFORE Phase-2 memmove touches any buffer!
    let mut total_emitted = 0u64;
    for ci in 0..num_chunks {
        let start = (ci as u64).saturating_mul(tile_elems);
        let chunk_len = total_len.saturating_sub(start).min(tile_elems);
        let cnt = counts[ci].0 & ret_mask;
        if cnt > chunk_len {
            set_last_error(format!(
                "compaction chunk {ci} returned count {} > chunk_len {} (SEC-38 fail-closed)",
                cnt, chunk_len
            ));
            return -4;
        }
        total_emitted = total_emitted.saturating_add(cnt);
    }

    // Phase 2: Zero-allocation in-place left-to-right compaction (`dst_elems <= start` invariant holds!)
    for &(base_ptr, esz) in &compact_bufs[..num_compact_ptrs] {
        let mut dst_elems = 0u64;
        for ci in 0..num_chunks {
            let cnt = counts[ci].0 & ret_mask;
            let start = (ci as u64).saturating_mul(tile_elems);
            if cnt > 0 && dst_elems != start {
                let src_p = (base_ptr as *const u8).add((start * esz as u64) as usize);
                let dst_p = (base_ptr as *mut u8).add((dst_elems * esz as u64) as usize);
                std::ptr::copy(src_p, dst_p, (cnt * esz as u64) as usize);
            }
            dst_elems += cnt;
        }
    }

    *out_count = total_emitted;
    clear_last_error();
    0
}

/// Direct-handle multi-core 1D parallel dispatcher (zero key lookup!).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_handle_parallel(
    handle: *const KproofKernelHandle,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    workers: usize,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let Some(prep) = lookup_kernel(handle) else {
            set_last_error("null or invalid handle in kproof_call_handle_parallel");
            return -1;
        };
        if ctx_ptr.is_null() || (num_split_ptrs > 0 && (ptr_field_offsets.is_null() || ptr_elem_sizes.is_null())) {
            set_last_error("null pointer argument to kproof_call_handle_parallel");
            return -1;
        }
        if ctx_bytes > MAX_PAR_CTX_BYTES || num_split_ptrs > MAX_PAR_PTRS {
            set_last_error("ctx_bytes (>1024) or num_split_ptrs (>128) exceeds parallel dispatcher limit");
            return -4;
        }
        call_prepared_parallel(
            &prep,
            ctx_ptr,
            ctx_bytes,
            bufs,
            num_bufs,
            len_field_offset,
            total_len,
            ptr_field_offsets,
            ptr_elem_sizes,
            num_split_ptrs,
            workers,
            opts,
        )
    })
}

/// Native Rust low-latency multi-core dispatcher for 1D elementwise `void` kernels.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kproof_call_ctx_parallel(
    reg: *const KproofRegistry,
    key: *const c_char,
    ctx_ptr: *const u8,
    ctx_bytes: usize,
    bufs: *const KproofBufferDesc,
    num_bufs: usize,
    len_field_offset: usize,
    total_len: u64,
    ptr_field_offsets: *const usize,
    ptr_elem_sizes: *const usize,
    num_split_ptrs: usize,
    workers: usize,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_call_ctx_parallel");
            return -1;
        };
        if ctx_ptr.is_null() || (num_split_ptrs > 0 && (ptr_field_offsets.is_null() || ptr_elem_sizes.is_null())) {
            set_last_error("null pointer argument to kproof_call_ctx_parallel");
            return -1;
        }
        if ctx_bytes > MAX_PAR_CTX_BYTES || num_split_ptrs > MAX_PAR_PTRS {
            set_last_error("ctx_bytes (>1024) or num_split_ptrs (>128) exceeds parallel dispatcher limit");
            return -4;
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
        call_prepared_parallel(
            &prep,
            ctx_ptr,
            ctx_bytes,
            bufs,
            num_bufs,
            len_field_offset,
            total_len,
            ptr_field_offsets,
            ptr_elem_sizes,
            num_split_ptrs,
            workers,
            opts,
        )
    })
}
