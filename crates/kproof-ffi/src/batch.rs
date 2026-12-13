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

/// C descriptor for one job in `kproof_call_handle_batch` (single-barrier multi-job dispatch).
///
/// Supports two per-job modes (freely mixed within a single batch):
/// - Whole-job (`num_split_ptrs == 0`): runs `handle` once on `base_ctx[0..ctx_bytes]`.
/// - 1D-split (`num_split_ptrs > 0`): partitions `total_len` across `len_field_offset` and
///   advances `ptr_field_offsets[0..num_split_ptrs]` by `start * ptr_elem_sizes[k]` using tiles
///   of at least `min_chunk` elements (when non-zero).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KproofBatchJob {
    pub handle: *const KproofKernelHandle,
    pub base_ctx: *const u8,
    pub ctx_bytes: usize,
    pub bufs: *const KproofBufferDesc,
    pub num_bufs: usize,
    pub len_field_offset: usize,
    pub total_len: u64,
    pub min_chunk: u64,
    pub ptr_field_offsets: *const usize,
    pub ptr_elem_sizes: *const usize,
    pub num_split_ptrs: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct BatchPreparedJob {
    pub(crate) handle: *const GenericCtxHandle,
    pub(crate) base_ctx: AlignedCtxBuf,
    pub(crate) ctx_bytes: usize,
    pub(crate) len_off: usize,
    pub(crate) total_len: u64,
    pub(crate) tile_elems: u64,
    pub(crate) ptr_offs: [usize; MAX_PAR_PTRS],
    pub(crate) elem_sizes: [usize; MAX_PAR_PTRS],
    pub(crate) base_ptrs: [u64; MAX_PAR_PTRS],
    pub(crate) num_ptrs: usize,
    pub(crate) tile_start: usize,
    pub(crate) tile_end: usize,
}

impl BatchPreparedJob {
    pub(crate) const EMPTY: Self = Self {
        handle: std::ptr::null(),
        base_ctx: AlignedCtxBuf::ZERO,
        ctx_bytes: 0,
        len_off: 0,
        total_len: 0,
        tile_elems: 0,
        ptr_offs: [0; MAX_PAR_PTRS],
        elem_sizes: [0; MAX_PAR_PTRS],
        base_ptrs: [0; MAX_PAR_PTRS],
        num_ptrs: 0,
        tile_start: 0,
        tile_end: 0,
    };
}

unsafe impl Send for BatchPreparedJob {}
unsafe impl Sync for BatchPreparedJob {}

/// Multi-job single-barrier `FastPool` dispatcher for heterogeneous verified `void` kernels.
///
/// Eliminates per-task wake-join barrier overhead by flattening `num_jobs` verified
/// jobs (either whole-job `num_split_ptrs == 0` or 1D-chunked `num_split_ptrs > 0`) onto ONE
/// shared work-stealing queue and ONE single `FastPool` dispatch barrier.
///
/// Cross-job ReadWrite memory safety: when `workers != 1`, verifies that no ReadWrite buffer span
/// of job `i` overlaps any ReadOnly or ReadWrite span of job `j != i`. Pass `workers == 1` to
/// execute sequentially in exact job order (allowing shared accumulators across jobs).
#[no_mangle]
pub unsafe extern "C" fn kproof_call_handle_batch(
    jobs: *const KproofBatchJob,
    num_jobs: usize,
    workers: usize,
    opts: *const KproofExecOpts,
) -> c_int {
    ffi_catch(-99, || kproof_call_handle_batch_inner(jobs, num_jobs, workers, opts))
}

unsafe fn kproof_call_handle_batch_inner(
    jobs: *const KproofBatchJob,
    num_jobs: usize,
    workers: usize,
    opts: *const KproofExecOpts,
) -> c_int {
    let exec_opts = match validate_exec_opts(opts) {
        Ok(f) => f,
        Err((rc, msg)) => {
            set_last_error(msg);
            return rc;
        }
    };
    let flags = exec_opts.flags;
    if num_jobs == 0 {
        clear_last_error();
        return 0;
    }
    if jobs.is_null() {
        set_last_error("null jobs pointer in kproof_call_handle_batch");
        return -1;
    }
    if num_jobs > MAX_BATCH_JOBS {
        set_last_error(format!(
            "num_jobs ({num_jobs}) exceeds kproof_call_handle_batch limit ({MAX_BATCH_JOBS})"
        ));
        return -4;
    }

    // Heap-allocate `prepared` directly instead of reserving 130+ KiB on the caller's thread
    // stack (which overflows musl's 128 KiB default pthread stack; Claude L2).
    let mut heap_buf: Vec<BatchPreparedJob> = Vec::new();
    if heap_buf.try_reserve_exact(num_jobs).is_err() {
        set_last_error(format!(
            "out of memory preparing {num_jobs} jobs in kproof_call_handle_batch"
        ));
        return -4;
    }
    heap_buf.resize(num_jobs, BatchPreparedJob::EMPTY);
    let prepared: &mut [BatchPreparedJob] = &mut heap_buf[..num_jobs];

    // Pin strong Arcs for every job's PreparedCtxKernel across FastPool::dispatch_job (`B5`),
    // so concurrent `kproof_kernel_free` calls cannot free code pages mid-batch.
    let mut kept_kernels: Vec<Arc<PreparedCtxKernel>> = Vec::new();
    if kept_kernels.try_reserve_exact(num_jobs).is_err() {
        set_last_error(format!(
            "out of memory pinning {num_jobs} handles in kproof_call_handle_batch"
        ));
        return -4;
    }

    let eff_max = FastPool::query_effective_workers();
    let target_workers = if workers == 1 {
        1
    } else if workers == 0 {
        eff_max
    } else {
        workers.min(eff_max).max(1)
    };

    let mut cross_spans: Vec<(u64, u64, bool, usize)> = Vec::new();
    let mut total_tiles = 0usize;
    let mut active_job_count = 0usize;
    let mut total_batch_work = 0u64;

    for ji in 0..num_jobs {
        let desc = std::ptr::read_unaligned(jobs.add(ji));
        let Some(kh) = lookup_kernel(desc.handle) else {
            set_last_error(format!("batch job {ji}: null or invalid handle"));
            return -1;
        };
        if desc.base_ctx.is_null()
            || (desc.num_split_ptrs > 0
                && (desc.ptr_field_offsets.is_null() || desc.ptr_elem_sizes.is_null()))
        {
            set_last_error(format!("batch job {ji}: null base_ctx or split pointer array"));
            return -1;
        }
        let (buf_snap, n_bufs) = match snapshot_bufs(desc.bufs, desc.num_bufs) {
            Ok(v) => v,
            Err((rc, msg)) => {
                set_last_error(format!("batch job {ji}: {msg}"));
                return rc;
            }
        };
        kept_kernels.push(kh);
        let prep: &PreparedCtxKernel = &kept_kernels[kept_kernels.len() - 1];
        if prep.returns != ReturnDecl::Void {
            set_last_error(format!(
                "batch job {ji}: kproof_call_handle_batch only supports `void` kernels"
            ));
            return -4;
        }
        if desc.ctx_bytes < prep.ctx_bytes
            || desc.ctx_bytes > MAX_PAR_CTX_BYTES
            || desc.num_split_ptrs > MAX_PAR_PTRS
        {
            set_last_error(format!(
                "batch job {ji}: ctx_bytes ({}) or num_split_ptrs ({}) out of range",
                desc.ctx_bytes, desc.num_split_ptrs
            ));
            return -4;
        }
        let mut base_ctx = AlignedCtxBuf::ZERO;
        std::ptr::copy_nonoverlapping(desc.base_ctx, base_ctx.as_mut_ptr(), desc.ctx_bytes);

        let mut ptr_offs = [0usize; MAX_PAR_PTRS];
        let mut elem_sizes = [0usize; MAX_PAR_PTRS];
        let mut base_ptrs = [0u64; MAX_PAR_PTRS];
        let mut num_ptrs_eff = desc.num_split_ptrs;
        let n_tiles: usize;
        let tile_elems: u64;
        let job_work: u64;

        if desc.num_split_ptrs == 0 {
            job_work = match prep.validate_with_buffers(
                base_ctx.as_ptr(),
                desc.ctx_bytes,
                &buf_snap[..n_bufs],
                exec_opts.max_work_iters,
            ) {
                Ok(w) => w,
                Err(msg) => {
                    set_last_error(format!("batch job {ji}: {msg}"));
                    return -4;
                }
            };
            n_tiles = 1;
            tile_elems = 0;
        } else {
            if desc.len_field_offset.checked_add(8).map_or(true, |e| e > desc.ctx_bytes) {
                set_last_error(format!("batch job {ji}: len_field_offset out of ctx bounds"));
                return -4;
            }
            let Some(ParamKind::ContextStruct { fields }) =
                prep.contract.params.first().map(|p| &p.kind)
            else {
                set_last_error(format!("batch job {ji}: kernel does not take a ContextStruct"));
                return -4;
            };
            let Some(lf) = fields.iter().find(|f| f.offset as usize == desc.len_field_offset) else {
                set_last_error(format!(
                    "batch job {ji}: len_field_offset does not match any contract field"
                ));
                return -4;
            };
            let CtxFieldKind::Scalar64 { min_u64, max_u64 } = lf.kind else {
                set_last_error(format!(
                    "batch job {ji}: len_field_offset does not point to a Scalar64 field"
                ));
                return -4;
            };
            if desc.total_len < min_u64 || desc.total_len > max_u64 {
                set_last_error(format!(
                    "batch job {ji}: total_len ({}) outside verified bounds [{min_u64}, {max_u64}]",
                    desc.total_len
                ));
                return -4;
            }
            base_ctx[desc.len_field_offset..desc.len_field_offset + 8]
                .copy_from_slice(&desc.total_len.to_ne_bytes());
            job_work = match prep.validate_with_buffers(
                base_ctx.as_ptr(),
                desc.ctx_bytes,
                &buf_snap[..n_bufs],
                exec_opts.max_work_iters,
            ) {
                Ok(w) => w,
                Err(msg) => {
                    set_last_error(format!("batch job {ji}: {msg}"));
                    return -4;
                }
            };

            let mut max_split_align = 1u64;
            for idx in 0..desc.num_split_ptrs {
                let off = std::ptr::read_unaligned(desc.ptr_field_offsets.add(idx));
                let esz = std::ptr::read_unaligned(desc.ptr_elem_sizes.add(idx));
                if off.checked_add(8).map_or(true, |e| e > desc.ctx_bytes) {
                    set_last_error(format!("batch job {ji}: split ptr offset {off} out of ctx bounds"));
                    return -4;
                }
                if ptr_offs[..idx].contains(&off) {
                    set_last_error(format!("batch job {ji}: duplicate split ptr offset {off}"));
                    return -4;
                }
                let Some(f) = fields.iter().find(|f| f.offset as usize == off) else {
                    set_last_error(format!("batch job {ji}: split ptr offset {off} not in contract"));
                    return -4;
                };
                let CtxFieldKind::Ptr { region } = &f.kind else {
                    set_last_error(format!("batch job {ji}: split offset {off} is not a Ptr field"));
                    return -4;
                };
                let Some(rd) = prep.contract.region(region) else {
                    set_last_error(format!("batch job {ji}: unknown region '{region}'"));
                    return -4;
                };
                if rd.len_param != lf.name || rd.elem_size as usize != esz {
                    set_last_error(format!(
                        "batch job {ji}: split ptr '{}' mismatch (elem_size={}, len_param='{}')",
                        f.name, rd.elem_size, rd.len_param
                    ));
                    return -4;
                }
                if rd.align_bytes > 1 {
                    let elem_align = if esz > 0 {
                        rd.align_bytes / gcd_u64(rd.align_bytes, esz as u64)
                    } else {
                        rd.align_bytes
                    };
                    let Some(combined) = lcm_u64(max_split_align, elem_align) else {
                        set_last_error(format!(
                            "batch job {ji}: split alignment step overflow (align={}, elem_size={esz})",
                            rd.align_bytes
                        ));
                        return -4;
                    };
                    max_split_align = combined.max(1);
                }
                ptr_offs[idx] = off;
                elem_sizes[idx] = esz;
                base_ptrs[idx] = u64::from_ne_bytes(base_ctx[off..off + 8].try_into().unwrap());
            }

            if desc.total_len == 0 {
                // Only skip the job when every ReadWrite region is among the split pointers
                // governed by `total_len`; if an unsplit ReadWrite region exists (governed by a
                // different length parameter), run the job once whole (`B19`).
                let has_unsplit_rw = prep
                    .ptrs
                    .iter()
                    .any(|p| p.is_rw && !ptr_offs[..desc.num_split_ptrs].contains(&p.offset));
                if !has_unsplit_rw {
                    continue;
                }
                num_ptrs_eff = 0;
                n_tiles = 1;
                tile_elems = 0;
            } else {
                let align_step = max_split_align.max(1);
                let min_c = desc.min_chunk.max(min_u64).max(1);
                let desired_chunks = if target_workers <= 1 {
                    1u64
                } else {
                    // Target ~2-4 tiles per worker spread across the batch so work-stealing stays balanced.
                    let total_target = (target_workers as u64).saturating_mul(3);
                    total_target.div_ceil(num_jobs as u64).max(1)
                };
                let base_tile = desc
                    .total_len
                    .div_ceil(desired_chunks)
                    .max(min_c);
                let raw_tile = base_tile
                    .checked_next_multiple_of(align_step)
                    .unwrap_or(desc.total_len);
                let mut te = raw_tile.min(desc.total_len);
                if te < desc.total_len {
                    let rem = desc.total_len % te;
                    if rem != 0 && rem < min_u64 {
                        te = desc.total_len;
                    }
                }
                tile_elems = te.max(1);
                n_tiles = desc.total_len.div_ceil(tile_elems) as usize;
                if target_workers > 1 && n_tiles > 1 {
                    for p in &prep.ptrs {
                        if p.is_rw && !ptr_offs[..desc.num_split_ptrs].contains(&p.offset) {
                            set_last_error(format!(
                                "batch job {ji}: ReadWrite region at ctx +{} is not in ptr_field_offsets for parallel split",
                                p.offset
                            ));
                            return -4;
                        }
                    }
                    if let Err(msg) = check_1d_rw_non_aliasing(prep, &base_ctx) {
                        set_last_error(format!("batch job {ji}: {msg}"));
                        return -4;
                    }
                }
            }
        }

        total_batch_work = total_batch_work.saturating_add(job_work);
        if exec_opts.max_work_iters > 0 && total_batch_work > exec_opts.max_work_iters {
            set_last_error(format!(
                "batch job {ji}: cumulative estimated work iterations ({total_batch_work}) exceeds max_work_iters ({})",
                exec_opts.max_work_iters
            ));
            return -4;
        }
        if target_workers > 1 {
            for p in &prep.ptrs {
                let ptr = u64::from_ne_bytes(base_ctx[p.offset..p.offset + 8].try_into().unwrap());
                let len_off = prep.scalars[p.len_scalar_idx].offset;
                let len = u64::from_ne_bytes(base_ctx[len_off..len_off + 8].try_into().unwrap());
                let Some(bytes) = len.checked_mul(p.elem_size) else {
                    set_last_error(format!("batch job {ji}: span byte length overflow"));
                    return -4;
                };
                if bytes == 0 {
                    continue;
                }
                let Some(end) = ptr.checked_add(bytes) else {
                    set_last_error(format!("batch job {ji}: span address wraparound"));
                    return -4;
                };
                if cross_spans.try_reserve(1).is_err() {
                    set_last_error("out of memory recording batch aliasing spans");
                    return -4;
                }
                cross_spans.push((ptr, end, p.is_rw, ji));
            }
        }

        let tile_start = total_tiles;
        let Some(tile_end) = total_tiles.checked_add(n_tiles) else {
            set_last_error("batch total tile count overflow");
            return -4;
        };
        total_tiles = tile_end;
        prepared[active_job_count] = BatchPreparedJob {
            handle: &prep.handle as *const GenericCtxHandle,
            base_ctx,
            ctx_bytes: desc.ctx_bytes,
            len_off: desc.len_field_offset,
            total_len: desc.total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            base_ptrs,
            num_ptrs: num_ptrs_eff,
            tile_start,
            tile_end,
        };
        active_job_count += 1;
    }

    if total_tiles == 0 || active_job_count == 0 {
        clear_last_error();
        return 0;
    }

    let n_workers = if target_workers <= 1 || total_tiles <= 1 {
        1
    } else {
        target_workers.min(total_tiles)
    };

    if n_workers > 1 && cross_spans.len() > 1 {
        // Exact O(S log S) top-2 distinct-job sweep-line cross-job RW race check:
        // no ReadWrite span from job `aj` may overlap ANY span from job `bj != aj`.
        cross_spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut top1_any: Option<(u64, u64, usize)> = None; // (start, end, job)
        let mut top2_any: Option<(u64, u64, usize)> = None;
        let mut top1_rw: Option<(u64, u64, usize)> = None;
        let mut top2_rw: Option<(u64, u64, usize)> = None;
        let update_top2 = |t1: &mut Option<(u64, u64, usize)>,
                           t2: &mut Option<(u64, u64, usize)>,
                           cand: (u64, u64, usize)| {
            if let Some(cur1) = *t1 {
                if cur1.2 == cand.2 {
                    if cand.1 > cur1.1 {
                        *t1 = Some(cand);
                    }
                    return;
                }
                if cand.1 > cur1.1 {
                    *t2 = Some(cur1);
                    *t1 = Some(cand);
                    return;
                }
            } else {
                *t1 = Some(cand);
                return;
            }
            if let Some(cur2) = *t2 {
                if cand.1 > cur2.1 {
                    *t2 = Some(cand);
                }
            } else {
                *t2 = Some(cand);
            }
        };
        for &(s0, s1, is_rw, sj) in &cross_spans {
            if s0 == s1 {
                continue;
            }
            for prev in [top1_rw, top2_rw].into_iter().flatten() {
                if prev.2 != sj && s0 < prev.1 {
                    set_last_error(format!(
                        "batch cross-job aliasing violation: job {} ReadWrite span [0x{:x}..0x{:x}) overlaps job {sj} span [0x{s0:x}..0x{s1:x}); pass workers=1 for sequential shared-output execution",
                        prev.2, prev.0, prev.1
                    ));
                    return -4;
                }
            }
            if is_rw {
                for prev in [top1_any, top2_any].into_iter().flatten() {
                    if prev.2 != sj && s0 < prev.1 {
                        set_last_error(format!(
                            "batch cross-job aliasing violation: job {sj} ReadWrite span [0x{s0:x}..0x{s1:x}) overlaps job {} span [0x{:x}..0x{:x}); pass workers=1 for sequential shared-output execution",
                            prev.2, prev.0, prev.1
                        ));
                        return -4;
                    }
                }
                update_top2(&mut top1_rw, &mut top2_rw, (s0, s1, sj));
            }
            update_top2(&mut top1_any, &mut top2_any, (s0, s1, sj));
        }
    }

    let job = ParallelJob {
        handle: std::ptr::null(),
        base_ctx: AlignedCtxBuf::ZERO,
        ctx_bytes: 0,
        active_workers: n_workers,
        flush_denormals: (flags & KPROOF_EXEC_FLAG_FLUSH_DENORMALS) != 0,
        fp_mode: 0,
        kind: ParallelKind::BatchJobs {
            jobs: prepared.as_ptr(),
            num_jobs: active_job_count,
            total_tiles,
        },
    };
    if let Err(e) = FastPool::dispatch_job(job) {
        set_last_error(e);
        return -99;
    }
    clear_last_error();
    0
}
