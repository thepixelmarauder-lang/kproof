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

// ---------------------------------------------------------------------------
// Native low-latency spin-park worker pool (`kproof_call_ctx_parallel` & `kproof_call_handle_batch`)
// ---------------------------------------------------------------------------

pub(crate) const MAX_PAR_CTX_BYTES: usize = 1024;
pub(crate) const MAX_PAR_PTRS: usize = 128;
pub(crate) const MAX_REDUCE_CHUNKS: usize = 64;
pub(crate) const MAX_BATCH_JOBS: usize = 1024;

/// 8-byte aligned private snapshot buffer for `ContextStruct` payloads (eliminates unaligned
/// struct-base pointers when passed to verified kernels expecting 8-byte aligned `arg0`).
#[repr(align(8))]
#[derive(Clone, Copy)]
pub(crate) struct AlignedCtxBuf([u8; MAX_PAR_CTX_BYTES]);

impl AlignedCtxBuf {
    pub(crate) const ZERO: Self = Self([0u8; MAX_PAR_CTX_BYTES]);
}

impl Deref for AlignedCtxBuf {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl DerefMut for AlignedCtxBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct PaddedU64(pub(crate) u64);

#[repr(align(64))]
struct CacheAligned<T>(T);

#[cfg(unix)]
pub(crate) static FORKED_IN_CHILD: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
pub(crate) static POOL_OWNER_PID: AtomicU32 = AtomicU32::new(0);

#[cfg(unix)]
extern "C" fn on_child_after_fork() {
    FORKED_IN_CHILD.store(true, Ordering::Release);
}

#[cfg(unix)]
#[inline]
pub(crate) fn is_forked_child() -> bool {
    if FORKED_IN_CHILD.load(Ordering::Acquire) {
        return true;
    }
    let owner = POOL_OWNER_PID.load(Ordering::Acquire);
    if owner != 0 && (unsafe { libc::getpid() } as u32) != owner {
        FORKED_IN_CHILD.store(true, Ordering::Release);
        return true;
    }
    false
}

#[cfg(not(unix))]
#[inline]
pub(crate) fn is_forked_child() -> bool {
    false
}

pub(crate) static FAST_POOL_PTR: AtomicPtr<FastPool> = AtomicPtr::new(std::ptr::null_mut());
pub(crate) static FAST_POOL_INIT_STATE: AtomicU8 = AtomicU8::new(0); // 0=uninit, 1=initing, 2=ready
/// Requested worker cap (`0` = default max_workers) stored before `FastPool` is initialized.
pub(crate) static REQUESTED_WORKERS_CAP: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
pub(crate) enum ParallelKind {
    Linear1D {
        len_off: usize,
        total_len: u64,
        tile_elems: u64,
        ptr_offs: [usize; MAX_PAR_PTRS],
        elem_sizes: [usize; MAX_PAR_PTRS],
        num_ptrs: usize,
    },
    Reduce1D {
        len_off: usize,
        total_len: u64,
        tile_elems: u64,
        ptr_offs: [usize; MAX_PAR_PTRS],
        elem_sizes: [usize; MAX_PAR_PTRS],
        num_ptrs: usize,
        is_f32_ret: bool,
        deterministic_chunks: bool,
        partials: *mut PaddedU64,
        num_chunks: usize,
    },
    BatchJobs {
        jobs: *const BatchPreparedJob,
        num_jobs: usize,
        total_tiles: usize,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct ParallelJob {
    pub(crate) handle: *const GenericCtxHandle,
    pub(crate) base_ctx: AlignedCtxBuf,
    pub(crate) ctx_bytes: usize,
    pub(crate) active_workers: usize,
    pub(crate) flush_denormals: bool,
    pub(crate) fp_mode: u32,
    pub(crate) kind: ParallelKind,
}

unsafe impl Send for ParallelJob {}
unsafe impl Sync for ParallelJob {}

#[inline]
unsafe fn exec_batch_tile(bj: &BatchPreparedJob, local_tile: usize, local_ctx: &mut AlignedCtxBuf) {
    local_ctx[..bj.ctx_bytes].copy_from_slice(&bj.base_ctx[..bj.ctx_bytes]);
    if bj.num_ptrs > 0 {
        let start = (local_tile as u64).saturating_mul(bj.tile_elems);
        if start >= bj.total_len {
            return;
        }
        let len = (bj.total_len - start).min(bj.tile_elems);
        local_ctx[bj.len_off..bj.len_off + 8].copy_from_slice(&len.to_ne_bytes());
        for k in 0..bj.num_ptrs {
            let off = bj.ptr_offs[k];
            let byte_delta = start.wrapping_mul(bj.elem_sizes[k] as u64);
            let new_ptr = bj.base_ptrs[k].wrapping_add(byte_delta);
            local_ctx[off..off + 8].copy_from_slice(&new_ptr.to_ne_bytes());
        }
    }
    let _ = (&*bj.handle).call_raw_u64(local_ctx.as_ptr());
}

/// Execute the entire job in a single thread without touching atomics.
#[inline]
unsafe fn exec_job_single(job: &ParallelJob) {
    let _mxcsr = ScopedMxcsrMode::enter(job.fp_mode);
    if let ParallelKind::BatchJobs {
        jobs,
        num_jobs,
        total_tiles: _,
    } = job.kind
    {
        let mut local_ctx = AlignedCtxBuf::ZERO;
        let slice = std::slice::from_raw_parts(jobs, num_jobs);
        for bj in slice {
            let n_tiles = bj.tile_end - bj.tile_start;
            for local_tile in 0..n_tiles {
                exec_batch_tile(bj, local_tile, &mut local_ctx);
            }
        }
        return;
    }
    let handle = &*job.handle;
    let mut local_ctx = AlignedCtxBuf::ZERO;
    local_ctx[..job.ctx_bytes].copy_from_slice(&job.base_ctx[..job.ctx_bytes]);

    match job.kind {
        ParallelKind::Linear1D { len_off, total_len, .. } => {
            if total_len == 0 {
                return;
            }
            local_ctx[len_off..len_off + 8].copy_from_slice(&total_len.to_ne_bytes());
            let _ = handle.call_raw_u64(local_ctx.as_ptr());
        }
        ParallelKind::Reduce1D {
            len_off,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs,
            is_f32_ret,
            deterministic_chunks,
            partials,
            num_chunks,
        } => {
            if deterministic_chunks && num_chunks > 1 && total_len > 0 && tile_elems > 0 {
                // Execute the exact same chunk schedule inline so reductions stay bit-identical
                // even under FastPool try_lock contention (`C11`).
                let mut base_ptrs = [0u64; MAX_PAR_PTRS];
                for k in 0..num_ptrs {
                    let off = ptr_offs[k];
                    base_ptrs[k] =
                        u64::from_ne_bytes(job.base_ctx[off..off + 8].try_into().unwrap());
                }
                for chunk_idx in 0..num_chunks {
                    let start = (chunk_idx as u64).saturating_mul(tile_elems);
                    if start >= total_len {
                        break;
                    }
                    let len = (total_len - start).min(tile_elems);
                    local_ctx[len_off..len_off + 8].copy_from_slice(&len.to_ne_bytes());
                    for k in 0..num_ptrs {
                        let off = ptr_offs[k];
                        let byte_delta = start.wrapping_mul(elem_sizes[k] as u64);
                        let new_ptr = base_ptrs[k].wrapping_add(byte_delta);
                        local_ctx[off..off + 8].copy_from_slice(&new_ptr.to_ne_bytes());
                    }
                    let bits = if is_f32_ret {
                        handle.call_raw_f32(local_ctx.as_ptr()).to_bits() as u64
                    } else {
                        handle.call_raw_u64(local_ctx.as_ptr())
                    };
                    (*partials.add(chunk_idx)).0 = bits;
                }
            } else {
                local_ctx[len_off..len_off + 8].copy_from_slice(&total_len.to_ne_bytes());
                let bits = if is_f32_ret {
                    handle.call_raw_f32(local_ctx.as_ptr()).to_bits() as u64
                } else {
                    handle.call_raw_u64(local_ctx.as_ptr())
                };
                (*partials).0 = bits;
            }
        }
        ParallelKind::BatchJobs { .. } => unreachable!(),
    }
}

/// Dynamic micro-tile work-stealing loop for hybrid P/E-core and dual-CCX CPUs.
#[inline]
unsafe fn exec_worker_tiles(job: &ParallelJob, next_tile: &AtomicUsize) {
    let _mxcsr = ScopedMxcsrMode::enter(job.fp_mode);
    if let ParallelKind::BatchJobs {
        jobs,
        num_jobs,
        total_tiles,
    } = job.kind
    {
        let mut local_ctx = AlignedCtxBuf::ZERO;
        let slice = std::slice::from_raw_parts(jobs, num_jobs);
        loop {
            let tidx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tidx >= total_tiles {
                break;
            }
            let j_idx = if num_jobs <= 16 {
                let mut found = 0usize;
                for (i, bj) in slice.iter().enumerate() {
                    if tidx < bj.tile_end {
                        found = i;
                        break;
                    }
                }
                found
            } else {
                slice.partition_point(|bj| bj.tile_end <= tidx)
            };
            if j_idx < num_jobs {
                let bj = &slice[j_idx];
                exec_batch_tile(bj, tidx - bj.tile_start, &mut local_ctx);
            }
        }
        return;
    }
    let handle = &*job.handle;
    let mut local_ctx = AlignedCtxBuf::ZERO;
    local_ctx[..job.ctx_bytes].copy_from_slice(&job.base_ctx[..job.ctx_bytes]);

    match job.kind {
        ParallelKind::Linear1D {
            len_off,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs,
        } => {
            if tile_elems == 0 || total_len == 0 {
                return;
            }
            let mut base_ptrs = [0u64; MAX_PAR_PTRS];
            for k in 0..num_ptrs {
                let off = ptr_offs[k];
                base_ptrs[k] = u64::from_ne_bytes(job.base_ctx[off..off + 8].try_into().unwrap());
            }
            loop {
                let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed) as u64;
                let start = tile_idx.saturating_mul(tile_elems);
                if start >= total_len {
                    break;
                }
                let len = (total_len - start).min(tile_elems);
                local_ctx[len_off..len_off + 8].copy_from_slice(&len.to_ne_bytes());
                for k in 0..num_ptrs {
                    let off = ptr_offs[k];
                    let byte_delta = start.wrapping_mul(elem_sizes[k] as u64);
                    let new_ptr = base_ptrs[k].wrapping_add(byte_delta);
                    local_ctx[off..off + 8].copy_from_slice(&new_ptr.to_ne_bytes());
                }
                let _ = handle.call_raw_u64(local_ctx.as_ptr());
            }
        }
        ParallelKind::Reduce1D {
            len_off,
            total_len,
            tile_elems,
            ptr_offs,
            elem_sizes,
            num_ptrs,
            is_f32_ret,
            deterministic_chunks: _,
            partials,
            num_chunks,
        } => {
            if tile_elems == 0 || total_len == 0 || num_chunks == 0 {
                return;
            }
            let mut base_ptrs = [0u64; MAX_PAR_PTRS];
            for k in 0..num_ptrs {
                let off = ptr_offs[k];
                base_ptrs[k] = u64::from_ne_bytes(job.base_ctx[off..off + 8].try_into().unwrap());
            }
            loop {
                let chunk_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if chunk_idx >= num_chunks {
                    break;
                }
                let start = (chunk_idx as u64).saturating_mul(tile_elems);
                if start >= total_len {
                    break;
                }
                let len = (total_len - start).min(tile_elems);
                local_ctx[len_off..len_off + 8].copy_from_slice(&len.to_ne_bytes());
                for k in 0..num_ptrs {
                    let off = ptr_offs[k];
                    let byte_delta = start.wrapping_mul(elem_sizes[k] as u64);
                    let new_ptr = base_ptrs[k].wrapping_add(byte_delta);
                    local_ctx[off..off + 8].copy_from_slice(&new_ptr.to_ne_bytes());
                }
                let bits = if is_f32_ret {
                    handle.call_raw_f32(local_ctx.as_ptr()).to_bits() as u64
                } else {
                    handle.call_raw_u64(local_ctx.as_ptr())
                };
                (*partials.add(chunk_idx)).0 = bits;
            }
        }
        ParallelKind::BatchJobs { .. } => unreachable!(),
    }
}

struct DispatchState {
    job: ParallelJob,
    next_tile: CacheAligned<AtomicUsize>,
    remaining: CacheAligned<AtomicUsize>,
    worker_panicked: AtomicBool,
}

unsafe impl Send for DispatchState {}
unsafe impl Sync for DispatchState {}

#[repr(align(64))]
struct WorkerSlot {
    generation: AtomicU64,
    sleeping: AtomicUsize,
    dispatch_ptr: AtomicPtr<DispatchState>,
    cv_mu: Mutex<u64>,
    cv: Condvar,
}

struct PoolShared {
    slots: Vec<WorkerSlot>,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

pub(crate) struct FastPool {
    busy_mask: CacheAligned<AtomicU64>,
    shared: Arc<PoolShared>,
    max_workers: usize,
    active_workers_cap: AtomicUsize,
    active_callers: CacheAligned<AtomicUsize>,
    total_dispatches: AtomicU64,
    pub(crate) parallel_dispatches: AtomicU64,
    inline_fallbacks: AtomicU64,
}

struct ActiveCallerGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveCallerGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct DispatchCleanup<'a> {
    pool: &'a FastPool,
    dispatch: &'a DispatchState,
    claimed_mask: u64,
}

impl Drop for DispatchCleanup<'_> {
    fn drop(&mut self) {
        let mut spins = 0u32;
        while self.dispatch.remaining.0.load(Ordering::Acquire) != 0 {
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        let mut m = self.claimed_mask;
        while m != 0 {
            let bg_idx = m.trailing_zeros() as usize;
            self.pool.shared.slots[bg_idx]
                .dispatch_ptr
                .store(std::ptr::null_mut(), Ordering::Relaxed);
            m &= m - 1;
        }
        self.pool
            .busy_mask
            .0
            .fetch_and(!self.claimed_mask, Ordering::Release);
    }
}

/// Pin this shared library in the host process address space before spawning persistent
/// `FastPool` background worker threads so host calls to `FreeLibrary()` (Windows) or
/// `dlclose()` (Unix/glibc) cannot unmap code pages out from under active workers.
/// (On musl Linux, `dlclose()` is already a no-op.)
fn pin_self_module() {
    #[cfg(windows)]
    {
        const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
        const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetModuleHandleExW(
                dw_flags: u32,
                lp_module_name: *const std::ffi::c_void,
                ph_module: *mut *mut std::ffi::c_void,
            ) -> i32;
        }
        let mut hmod: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            let _ = GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                pin_self_module as *const () as *const std::ffi::c_void,
                &mut hmod,
            );
        }
    }
    #[cfg(any(
        all(target_os = "linux", not(target_env = "musl")),
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "android"
    ))]
    {
        unsafe {
            let mut info: libc::Dl_info = std::mem::zeroed();
            if libc::dladdr(pin_self_module as *const () as *const libc::c_void, &mut info) != 0
                && !info.dli_fname.is_null()
            {
                let h = libc::dlopen(
                    info.dli_fname,
                    libc::RTLD_NOW | libc::RTLD_NOLOAD | libc::RTLD_NODELETE,
                );
                if h.is_null() {
                    let _ = libc::dlerror();
                }
            }
        }
    }
}

impl FastPool {
    pub(crate) fn default_max_workers() -> usize {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let env_threads = std::env::var("KPROOF_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1);
        env_threads
            .map(|n| n.clamp(1, 64))
            .unwrap_or_else(|| cpus.clamp(1, 8))
    }

    #[inline]
    pub(crate) fn try_get() -> Option<&'static FastPool> {
        let p = FAST_POOL_PTR.load(Ordering::Acquire);
        if p.is_null() {
            None
        } else {
            // SAFETY: Published once via Box::leak with Release store before non-null pointer.
            Some(unsafe { &*p })
        }
    }

    pub(crate) fn query_effective_workers() -> usize {
        if is_forked_child() {
            return 1;
        }
        if let Some(pool) = Self::try_get() {
            return pool.effective_workers();
        }
        let max_w = Self::default_max_workers();
        let req = REQUESTED_WORKERS_CAP.load(Ordering::Acquire);
        if req == 0 {
            max_w
        } else {
            req.clamp(1, max_w)
        }
    }

    pub(crate) fn configure_workers(workers: usize) -> usize {
        REQUESTED_WORKERS_CAP.store(workers, Ordering::Release);
        if is_forked_child() {
            return 1;
        }
        if let Some(pool) = Self::try_get() {
            return pool.set_workers(workers);
        }
        let max_w = Self::default_max_workers();
        if workers == 0 {
            max_w
        } else {
            workers.clamp(1, max_w)
        }
    }

    pub(crate) fn query_stats() -> (usize, usize, u64, u64, u64) {
        if let Some(pool) = Self::try_get() {
            let active = pool.effective_workers();
            (
                pool.max_workers,
                active,
                pool.total_dispatches.load(Ordering::Relaxed),
                pool.parallel_dispatches.load(Ordering::Relaxed),
                pool.inline_fallbacks.load(Ordering::Relaxed),
            )
        } else {
            let max_w = Self::default_max_workers();
            let active = Self::query_effective_workers();
            (max_w, active, 0, 0, 0)
        }
    }

    fn build_pool() -> FastPool {
        #[cfg(unix)]
        unsafe {
            // In a forked child process background threads do not exist (`S12`);
            // marking FORKED_IN_CHILD (backed up by getpid() checks) forces safe inline execution.
            libc::pthread_atfork(None, None, Some(on_child_after_fork));
        }
        let max_workers = Self::default_max_workers();
        let bg_total = max_workers.saturating_sub(1);
        if bg_total > 0 {
            pin_self_module();
        }
        let mut slots = Vec::with_capacity(bg_total);
        for _ in 0..bg_total {
            slots.push(WorkerSlot {
                generation: AtomicU64::new(0),
                sleeping: AtomicUsize::new(0),
                dispatch_ptr: AtomicPtr::new(std::ptr::null_mut()),
                cv_mu: Mutex::new(0),
                cv: Condvar::new(),
            });
        }
        let shared = Arc::new(PoolShared { slots });
        let mut spawned = 0usize;
        for bg_idx in 0..bg_total {
            let tid = bg_idx + 1;
            let sh = Arc::clone(&shared);
            let ok = std::thread::Builder::new()
                .name(format!("kproof-worker-{tid}"))
                .spawn(move || {
                    // On Linux/Unix, clone() inherits the spawning thread's hardware MXCSR;
                    // scrub any caller-side FTZ/DAZ so pool workers always start IEEE-clean.
                    kproof_exec::ScopedFlushDenormals::clear_on_current_thread();
                    let slot = &sh.slots[bg_idx];
                    let mut seen_gen = 0u64;
                    loop {
                        // Lock-free hot spin (~150-350us) so back-to-back calls (PDE, GEMM, audio)
                        // wake in <1us without hitting OS futex/Condvar syscalls!
                        let mut cur = slot.generation.load(Ordering::Acquire);
                        if cur == seen_gen {
                            for _ in 0..12_000 {
                                std::hint::spin_loop();
                                cur = slot.generation.load(Ordering::Acquire);
                                if cur != seen_gen {
                                    break;
                                }
                            }
                        }
                        if cur == seen_gen {
                            slot.sleeping.store(1, Ordering::SeqCst);
                            let mut g = slot.cv_mu.lock().unwrap_or_else(|e| e.into_inner());
                            while slot.generation.load(Ordering::SeqCst) == seen_gen {
                                g = slot.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            drop(g);
                            slot.sleeping.store(0, Ordering::SeqCst);
                            cur = slot.generation.load(Ordering::Acquire);
                        }
                        seen_gen = cur;
                        let d_ptr = slot.dispatch_ptr.load(Ordering::Acquire);
                        if !d_ptr.is_null() {
                            // Panic-safe execution: record panic flag AND always decrement `remaining`
                            // so callers never deadlock or silently observe rc == 0 on worker panic!
                            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                                let d = &*d_ptr;
                                exec_worker_tiles(&d.job, &d.next_tile.0);
                            }));
                            if res.is_err() {
                                unsafe {
                                    (*d_ptr).worker_panicked.store(true, Ordering::Release);
                                }
                            }
                            unsafe {
                                (*d_ptr).remaining.0.fetch_sub(1, Ordering::Release);
                            }
                        }
                    }
                });
            if ok.is_ok() {
                spawned += 1;
            } else {
                break;
            }
        }
        let total_workers = 1 + spawned;
        let req = REQUESTED_WORKERS_CAP.load(Ordering::Relaxed);
        let init_active = if req == 0 {
            total_workers
        } else {
            req.clamp(1, total_workers)
        };
        FastPool {
            busy_mask: CacheAligned(AtomicU64::new(0)),
            shared,
            max_workers: total_workers,
            active_workers_cap: AtomicUsize::new(init_active),
            active_callers: CacheAligned(AtomicUsize::new(0)),
            total_dispatches: AtomicU64::new(0),
            parallel_dispatches: AtomicU64::new(0),
            inline_fallbacks: AtomicU64::new(0),
        }
    }

    pub(crate) fn try_global() -> Option<&'static FastPool> {
        if let Some(p) = Self::try_get() {
            return Some(p);
        }
        if is_forked_child() {
            return None;
        }
        #[cfg(unix)]
        {
            let cur_pid = unsafe { libc::getpid() } as u32;
            let _ = POOL_OWNER_PID.compare_exchange(
                0,
                cur_pid,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            if is_forked_child() {
                return None;
            }
        }
        loop {
            match FAST_POOL_INIT_STATE.compare_exchange(
                0,
                1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    struct InitGuard(bool);
                    impl Drop for InitGuard {
                        fn drop(&mut self) {
                            if !self.0 {
                                FAST_POOL_INIT_STATE.store(0, Ordering::Release);
                            }
                        }
                    }
                    let mut guard = InitGuard(false);
                    let pool = Box::leak(Box::new(Self::build_pool()));
                    FAST_POOL_PTR.store(pool as *mut FastPool, Ordering::Release);
                    FAST_POOL_INIT_STATE.store(2, Ordering::Release);
                    guard.0 = true;
                    return Some(pool);
                }
                Err(2) => return Self::try_get(),
                Err(_) => {
                    if is_forked_child() {
                        return None;
                    }
                    std::thread::yield_now();
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn global() -> &'static FastPool {
        Self::try_global().expect("FastPool unavailable in forked child")
    }

    #[inline]
    pub(crate) fn effective_workers(&self) -> usize {
        if is_forked_child() {
            return 1;
        }
        // Read the single authoritative `REQUESTED_WORKERS_CAP` atomic so concurrent
        // `kproof_set_pool_workers()` calls racing `FastPool` lazy init can never be lost.
        let req = REQUESTED_WORKERS_CAP.load(Ordering::Acquire);
        if req == 0 {
            self.max_workers
        } else {
            req.clamp(1, self.max_workers)
        }
    }

    /// Lazy, fork-safe entrypoint: executes inline WITHOUT spawning background threads or pinning
    /// the shared library whenever `active_workers <= 1`, `eff_max <= 1`, or in a forked child.
    pub(crate) unsafe fn dispatch_job(mut job: ParallelJob) -> Result<bool, &'static str> {
        let caller_mode = ScopedFlushDenormals::capture_fp_mode();
        job.fp_mode = if job.flush_denormals {
            caller_mode | MXCSR_FTZ_DAZ_MASK
        } else {
            caller_mode
        };
        if is_forked_child() {
            if let Some(pool) = Self::try_get() {
                pool.total_dispatches.fetch_add(1, Ordering::Relaxed);
                pool.inline_fallbacks.fetch_add(1, Ordering::Relaxed);
            }
            job.active_workers = 1;
            exec_job_single(&job);
            return Ok(false);
        }
        let eff_max = Self::query_effective_workers();
        if job.active_workers <= 1 || eff_max <= 1 {
            if let Some(pool) = Self::try_get() {
                pool.total_dispatches.fetch_add(1, Ordering::Relaxed);
            }
            job.active_workers = 1;
            exec_job_single(&job);
            return Ok(false);
        }
        let Some(pool) = Self::try_global() else {
            job.active_workers = 1;
            exec_job_single(&job);
            return Ok(false);
        };
        pool.dispatch(job)
    }

    pub(crate) fn set_workers(&self, workers: usize) -> usize {
        REQUESTED_WORKERS_CAP.store(workers, Ordering::Release);
        let clamped = if workers == 0 {
            self.max_workers
        } else {
            workers.clamp(1, self.max_workers)
        };
        self.active_workers_cap.store(clamped, Ordering::Release);
        clamped
    }

    /// Lock-free bitmask claim for up to `want_bg` free background workers in `eligible_mask`.
    /// Single-client idle fast path takes a single uncontended `compare_exchange(0, low_mask)`.
    /// Multi-client calls claim disjoint subsets of idle workers with zero mutex contention.
    #[inline]
    fn claim_bg_workers(&self, want_bg: usize, eligible_mask: u64) -> u64 {
        if want_bg == 0 || eligible_mask == 0 {
            return 0;
        }
        if want_bg < 64 {
            let low_mask = ((1u64 << want_bg) - 1) & eligible_mask;
            if low_mask != 0
                && self
                    .busy_mask
                    .0
                    .compare_exchange(0, low_mask, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return low_mask;
            }
        }
        let mut cur = self.busy_mask.0.load(Ordering::Relaxed);
        loop {
            let free = (!cur) & eligible_mask;
            if free == 0 {
                return 0;
            }
            let mut pick = 0u64;
            let mut rem = free;
            let mut n = 0usize;
            while rem != 0 && n < want_bg {
                let lsb = rem & rem.wrapping_neg();
                pick |= lsb;
                rem ^= lsb;
                n += 1;
            }
            match self.busy_mask.0.compare_exchange_weak(
                cur,
                cur | pick,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return pick,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Dispatch a parallel job across up to `job.active_workers` threads.
    ///
    /// Uses a lock-free atomic worker bitmask + caller-stack `DispatchState` so multiple
    /// concurrent clients can partition background workers cleanly (`fair_share = eff_max / concurrent`)
    /// without blocking one another and with zero single-client latency overhead.
    ///
    /// Returns `Ok(true)` if the job ran through the multi-threaded pool (`exec_worker_tiles`),
    /// `Ok(false)` if it ran synchronously on the calling thread (`exec_job_single`), or `Err` if
    /// any worker panicked during execution.
    unsafe fn dispatch(&self, mut job: ParallelJob) -> Result<bool, &'static str> {
        let caller_mode = ScopedFlushDenormals::capture_fp_mode();
        job.fp_mode = if job.flush_denormals {
            caller_mode | MXCSR_FTZ_DAZ_MASK
        } else {
            caller_mode
        };
        self.total_dispatches.fetch_add(1, Ordering::Relaxed);
        if is_forked_child() {
            self.inline_fallbacks.fetch_add(1, Ordering::Relaxed);
            job.active_workers = 1;
            exec_job_single(&job);
            return Ok(false);
        }
        let requested = job.active_workers;
        let eff_max = self.effective_workers();
        if requested <= 1 || eff_max <= 1 {
            job.active_workers = 1;
            exec_job_single(&job);
            return Ok(false);
        }
        let concurrent = self.active_callers.0.fetch_add(1, Ordering::Relaxed) + 1;
        let caller_guard = ActiveCallerGuard(&self.active_callers.0);
        // Fair-share worker partitioning across concurrent clients:
        // 1 client -> full `eff_max`, 2 clients -> `eff_max / 2` each, 4 clients -> `eff_max / 4` each,
        // `>= eff_max` clients -> inline (1 core each, zero oversubscription).
        let fair_share = (eff_max / concurrent).max(1);
        let want = requested.clamp(1, fair_share);
        if want <= 1 {
            drop(caller_guard);
            job.active_workers = 1;
            self.inline_fallbacks.fetch_add(1, Ordering::Relaxed);
            exec_job_single(&job);
            return Ok(false);
        }
        let eligible_bg = eff_max.saturating_sub(1).min(self.shared.slots.len());
        let eligible_mask = if eligible_bg == 0 {
            0u64
        } else if eligible_bg >= 64 {
            u64::MAX
        } else {
            (1u64 << eligible_bg) - 1
        };
        let claimed_mask = self.claim_bg_workers(want - 1, eligible_mask);
        if claimed_mask == 0 {
            // All eligible background workers are busy right now: execute cleanly inline without blocking.
            drop(caller_guard);
            job.active_workers = 1;
            self.inline_fallbacks.fetch_add(1, Ordering::Relaxed);
            exec_job_single(&job);
            return Ok(false);
        }
        let bg_active = claimed_mask.count_ones() as usize;
        job.active_workers = 1 + bg_active;
        self.parallel_dispatches.fetch_add(1, Ordering::Relaxed);

        let dispatch_state = DispatchState {
            job,
            next_tile: CacheAligned(AtomicUsize::new(0)),
            remaining: CacheAligned(AtomicUsize::new(bg_active)),
            worker_panicked: AtomicBool::new(false),
        };
        let dispatch_ptr = &dispatch_state as *const DispatchState as *mut DispatchState;
        {
            // RAII guard is declared AFTER `dispatch_state` so Drop waits for all claimed workers
            // (`remaining == 0`), clears `dispatch_ptr`, and releases `busy_mask` BEFORE we inspect
            // `worker_panicked` and drop `dispatch_state`!
            let _cleanup = DispatchCleanup {
                pool: self,
                dispatch: &dispatch_state,
                claimed_mask,
            };

            // Wake ONLY the exact claimed workers — unused workers stay asleep at 0% CPU.
            let mut m = claimed_mask;
            while m != 0 {
                let bg_idx = m.trailing_zeros() as usize;
                let slot = &self.shared.slots[bg_idx];
                slot.dispatch_ptr.store(dispatch_ptr, Ordering::Relaxed);
                let next_gen = slot.generation.load(Ordering::Relaxed) + 1;
                slot.generation.store(next_gen, Ordering::SeqCst);
                if slot.sleeping.load(Ordering::SeqCst) != 0 {
                    let mut g = slot.cv_mu.lock().unwrap_or_else(|e| e.into_inner());
                    *g = next_gen;
                    slot.cv.notify_one();
                }
                m &= m - 1;
            }

            // Calling thread participates in dynamic work-stealing immediately!
            let caller_res = catch_unwind(AssertUnwindSafe(|| {
                exec_worker_tiles(&dispatch_state.job, &dispatch_state.next_tile.0);
            }));
            if caller_res.is_err() {
                dispatch_state.worker_panicked.store(true, Ordering::Release);
            }
            // `_cleanup` Drop spins until `remaining == 0`, clears `dispatch_ptr`, and releases `busy_mask`.
        }
        if dispatch_state.worker_panicked.load(Ordering::Acquire) {
            return Err("internal panic inside FastPool parallel worker");
        }
        Ok(true)
    }
}
