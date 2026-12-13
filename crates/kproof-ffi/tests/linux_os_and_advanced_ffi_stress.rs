//! Gun #7A — Live Linux OS Paths (`fork()`, `wx_mem` Page-Boundary Splits, `/proc/self/maps`
//! W^X + Non-Exec `.rodata` Verification) + Hostile `parallel_reduce` / `parallel_compact` / `batch` Torture.
//!
//! Designed to run under BOTH normal `cargo test` AND Nightly Rust ASan
//! (`RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -Zbuild-std ...`) in WSL2!

use kproof_exec::WxCodePage;
use kproof_ffi::{
    kproof_call_handle_batch, kproof_call_handle_parallel_compact,
    kproof_call_handle_parallel_reduce, kproof_kernel_free,
    kproof_kernel_get, kproof_register_kproof_str, kproof_registry_free, kproof_registry_new,
    KproofBatchJob, KproofBufferDesc, KproofExecOpts, KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
};
#[cfg(unix)]
use kproof_ffi::{kproof_call_handle_parallel, kproof_call_handle_u64};
use std::ffi::CString;

const SAXPY_KP: &str = "kernel saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i]; } }";
const SUM_F64_KP: &str = "kernel sum_f64(x: f64[n], n: len) -> f64 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }";
const COMPACT_KP: &str = "kernel cmp_u32(x: f32[n], ids: u32[n], out: mut u32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, ids[i]); } } }";

#[repr(C)]
#[derive(Clone, Copy)]
struct SaxpyCtx {
    x: *const f32,
    y: *mut f32,
    n: u64,
    a: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SumF64Ctx {
    x: *const f64,
    n: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompactCtx {
    x: *const f32,
    ids: *const u32,
    out: *mut u32,
    n: u64,
}

#[test]
fn gun7_advanced_parallel_reduce_compact_and_batch_hostile_matrix() {
    let reg = kproof_registry_new();
    assert!(!reg.is_null());
    let k_sax = CString::new("sax").unwrap();
    let k_sum = CString::new("sum").unwrap();
    let k_cmp = CString::new("cmp").unwrap();
    assert_eq!(unsafe { kproof_register_kproof_str(reg, k_sax.as_ptr(), CString::new(SAXPY_KP).unwrap().as_ptr()) }, 0);
    assert_eq!(unsafe { kproof_register_kproof_str(reg, k_sum.as_ptr(), CString::new(SUM_F64_KP).unwrap().as_ptr()) }, 0);
    assert_eq!(unsafe { kproof_register_kproof_str(reg, k_cmp.as_ptr(), CString::new(COMPACT_KP).unwrap().as_ptr()) }, 0);

    let h_sax = unsafe { kproof_kernel_get(reg, k_sax.as_ptr()) };
    let h_sum = unsafe { kproof_kernel_get(reg, k_sum.as_ptr()) };
    let h_cmp = unsafe { kproof_kernel_get(reg, k_cmp.as_ptr()) };
    assert!(!h_sax.is_null() && !h_sum.is_null() && !h_cmp.is_null());

    // 1. Parallel f64 sum reduction: positive check + hostile reduce_op / total_len / elem_size=0 / STRICT_UNTRUSTED
    let len = 4096usize;
    let xs: Vec<f64> = (0..len).map(|i| (i % 17) as f64 * 0.5).collect();
    let want_sum: f64 = xs.iter().sum();
    let sum_ctx = SumF64Ctx { x: xs.as_ptr(), n: len as u64 };
    let sum_bufs = [KproofBufferDesc {
        ctx_offset: 0,
        ptr: xs.as_ptr() as u64,
        byte_len: len * 8,
        writable: 0,
        _reserved: 0,
    }];
    let sum_offs = [0usize];
    let sum_es = [8usize];
    let mut out_bits = 0u64;
    let rc_sum = unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum,
            (&sum_ctx as *const SumF64Ctx).cast(),
            std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(),
            sum_bufs.len(),
            8,
            len as u64,
            sum_offs.as_ptr(),
            sum_es.as_ptr(),
            1,
            4,
            3, // KPROOF_REDUCE_SUM_F64
            &mut out_bits,
            std::ptr::null(),
        )
    };
    assert_eq!(rc_sum, 0, "valid parallel_reduce f64 must succeed");
    let got_sum = f64::from_bits(out_bits);
    assert!((got_sum - want_sum).abs() < 1e-8, "parallel_reduce f64 mismatch: {got_sum} vs {want_sum}");

    // Hostile parallel_reduce matrix: bad reduce_op, elem_size=0, huge total_len, bad len_offset, STRICT_UNTRUSTED cap exceeded
    let bad_es = [0usize];
    let strict_small = KproofExecOpts {
        struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
        flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
        max_work_iters: 100,
    };
    assert!(unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum, (&sum_ctx as *const SumF64Ctx).cast(), std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(), 1, 8, len as u64, sum_offs.as_ptr(), sum_es.as_ptr(), 1, 4,
            999, &mut out_bits, std::ptr::null(),
        )
    } < 0, "invalid reduce_op=999 must reject");
    assert!(unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum, (&sum_ctx as *const SumF64Ctx).cast(), std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(), 1, 8, len as u64, sum_offs.as_ptr(), bad_es.as_ptr(), 1, 4,
            3, &mut out_bits, std::ptr::null(),
        )
    } < 0, "elem_size=0 must reject");
    assert!(unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum, (&sum_ctx as *const SumF64Ctx).cast(), std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(), 1, 8, u64::MAX, sum_offs.as_ptr(), sum_es.as_ptr(), 1, 4,
            3, &mut out_bits, std::ptr::null(),
        )
    } < 0, "total_len=u64::MAX must reject");
    assert!(unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum, (&sum_ctx as *const SumF64Ctx).cast(), std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(), 1, 999, len as u64, sum_offs.as_ptr(), sum_es.as_ptr(), 1, 4,
            3, &mut out_bits, std::ptr::null(),
        )
    } < 0, "out-of-bounds len_field_offset must reject");
    assert!(unsafe {
        kproof_call_handle_parallel_reduce(
            h_sum, (&sum_ctx as *const SumF64Ctx).cast(), std::mem::size_of::<SumF64Ctx>(),
            sum_bufs.as_ptr(), 1, 8, len as u64, sum_offs.as_ptr(), sum_es.as_ptr(), 1, 4,
            3, &mut out_bits, &strict_small,
        )
    } < 0, "STRICT_UNTRUSTED max_work_iters=100 < 4096 must reject");

    // 2. Parallel compaction: positive check + hostile compact_ptr / short out buffer
    let cx: Vec<f32> = (0..len).map(|i| if i % 3 == 0 { 1.0 } else { -1.0 }).collect();
    let cids: Vec<u32> = (0..len as u32).collect();
    let mut cout = vec![0u32; len];
    let want_cnt = cx.iter().filter(|&&v| v > 0.0).count() as u64;
    let cmp_ctx = CompactCtx { x: cx.as_ptr(), ids: cids.as_ptr(), out: cout.as_mut_ptr(), n: len as u64 };
    let cmp_bufs = [
        KproofBufferDesc { ctx_offset: 0, ptr: cx.as_ptr() as u64, byte_len: len * 4, writable: 0, _reserved: 0 },
        KproofBufferDesc { ctx_offset: 8, ptr: cids.as_ptr() as u64, byte_len: len * 4, writable: 0, _reserved: 0 },
        KproofBufferDesc { ctx_offset: 16, ptr: cout.as_mut_ptr() as u64, byte_len: len * 4, writable: 1, _reserved: 0 },
    ];
    let cmp_split_offs = [0usize, 8usize, 16usize];
    let cmp_split_es = [4usize, 4usize, 4usize];
    let split_offs = [0usize, 8usize];
    let split_es = [4usize, 4usize];
    let compact_offs = [16usize];
    let mut got_cnt = 0u64;
    let rc_cmp = unsafe {
        kproof_call_handle_parallel_compact(
            h_cmp,
            (&cmp_ctx as *const CompactCtx).cast(),
            std::mem::size_of::<CompactCtx>(),
            cmp_bufs.as_ptr(),
            cmp_bufs.len(),
            24,
            len as u64,
            cmp_split_offs.as_ptr(),
            cmp_split_es.as_ptr(),
            3,
            compact_offs.as_ptr(),
            1,
            4,
            &mut got_cnt,
            std::ptr::null(),
        )
    };
    assert_eq!(rc_cmp, 0, "valid parallel_compact must succeed");
    assert_eq!(got_cnt, want_cnt, "parallel_compact count mismatch");
    // Hostile: writable=0 on compaction output buffer MUST reject
    let mut bad_cmp_bufs = cmp_bufs;
    bad_cmp_bufs[2].writable = 0;
    assert!(unsafe {
        kproof_call_handle_parallel_compact(
            h_cmp, (&cmp_ctx as *const CompactCtx).cast(), std::mem::size_of::<CompactCtx>(),
            bad_cmp_bufs.as_ptr(), 3, 24, len as u64, cmp_split_offs.as_ptr(), cmp_split_es.as_ptr(), 3,
            compact_offs.as_ptr(), 1, 4, &mut got_cnt, std::ptr::null(),
        )
    } < 0, "parallel_compact with writable=0 output must reject");

    // 3. Batch hostile checks: NULL jobs, 0 jobs, bad handle in second job, STRICT_UNTRUSTED total cap
    assert!(unsafe { kproof_call_handle_batch(std::ptr::null(), 1, 2, std::ptr::null()) } < 0);
    let sx = vec![1.0f32; 256];
    let mut sy = vec![2.0f32; 256];
    let sctx = SaxpyCtx { x: sx.as_ptr(), y: sy.as_mut_ptr(), n: 256, a: 3.0, _pad: 0 };
    let sbufs = [
        KproofBufferDesc { ctx_offset: 0, ptr: sx.as_ptr() as u64, byte_len: 256 * 4, writable: 0, _reserved: 0 },
        KproofBufferDesc { ctx_offset: 8, ptr: sy.as_mut_ptr() as u64, byte_len: 256 * 4, writable: 1, _reserved: 0 },
    ];
    let job_ok = KproofBatchJob {
        handle: h_sax,
        base_ctx: (&sctx as *const SaxpyCtx).cast(),
        ctx_bytes: std::mem::size_of::<SaxpyCtx>(),
        bufs: sbufs.as_ptr(),
        num_bufs: 2,
        len_field_offset: 16,
        total_len: 256,
        min_chunk: 0,
        ptr_field_offsets: split_offs.as_ptr(),
        ptr_elem_sizes: split_es.as_ptr(),
        num_split_ptrs: 2,
    };
    let mut job_null = job_ok;
    job_null.handle = std::ptr::null();
    let jobs_mixed = [job_ok, job_null];
    assert!(unsafe { kproof_call_handle_batch(jobs_mixed.as_ptr(), 2, 2, std::ptr::null()) } < 0);
    assert!(unsafe { kproof_call_handle_batch(&job_ok, 1, 2, &strict_small) } < 0);

    unsafe {
        kproof_kernel_free(h_sax);
        kproof_kernel_free(h_sum);
        kproof_kernel_free(h_cmp);
        kproof_registry_free(reg);
    }
}

#[test]
fn gun7_wx_mem_page_boundary_splits_and_non_exec_rodata() {
    // Test WxCodePage::load_split right around OS page boundaries (16, 4095, 4096, 4097, 8192 bytes)
    for &ro_off in &[16usize, 4095, 4096, 4097, 8192] {
        let mut buf = vec![0x90u8; ro_off + 64]; // NOPs + `ret` right before ro_off, then 64B .rodata
        buf[ro_off - 1] = 0xC3; // ret
        for b in &mut buf[ro_off..] {
            *b = 0xCC; // INT3 traps in .rodata (must NEVER be mapped executable!)
        }
        let page = unsafe { WxCodePage::load_split(&buf, Some(ro_off)) }.expect("load_split page boundary");
        let ro_addr = (page.code_ptr() as usize) + ro_off;
        // Verify on Linux via `/proc/self/maps` that the `.rodata` address is strictly `r--p` (NOT `r-xp`)!
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
            let mut found_ro = false;
            for line in maps.lines() {
                let mut parts = line.split_whitespace();
                let Some(range) = parts.next() else { continue };
                let Some(perms) = parts.next() else { continue };
                let Some((lo_s, hi_s)) = range.split_once('-') else { continue };
                let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo_s, 16), usize::from_str_radix(hi_s, 16)) else { continue };
                if ro_addr >= lo && ro_addr < hi {
                    found_ro = true;
                    assert!(
                        perms.starts_with("r--"),
                        "SECURITY BUG: .rodata at {ro_addr:#x} (ro_off={ro_off}) mapped with perms '{perms}' instead of r--!"
                    );
                }
            }
            assert!(found_ro, ".rodata addr {ro_addr:#x} not found in /proc/self/maps");
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = ro_addr;
        }
    }
}

#[cfg(unix)]
#[test]
fn gun7_unix_live_fork_after_fastpool_active_never_deadlocks() {
    let reg = kproof_registry_new();
    let key = CString::new("sax_fork").unwrap();
    assert_eq!(
        unsafe { kproof_register_kproof_str(reg, key.as_ptr(), CString::new(SAXPY_KP).unwrap().as_ptr()) },
        0
    );
    let h = unsafe { kproof_kernel_get(reg, key.as_ptr()) };
    assert!(!h.is_null());

    // 1. Exercise FastPool in PARENT so background worker threads are spawned & active!
    let len = 8192usize;
    let x = vec![2.0f32; len];
    let mut y = vec![1.0f32; len];
    let ctx = SaxpyCtx { x: x.as_ptr(), y: y.as_mut_ptr(), n: len as u64, a: 3.0, _pad: 0 };
    let bufs = [
        KproofBufferDesc { ctx_offset: 0, ptr: x.as_ptr() as u64, byte_len: len * 4, writable: 0, _reserved: 0 },
        KproofBufferDesc { ctx_offset: 8, ptr: y.as_mut_ptr() as u64, byte_len: len * 4, writable: 1, _reserved: 0 },
    ];
    let ptr_offs = [0usize, 8usize];
    let elem_szs = [4usize, 4usize];
    let rc_p = unsafe {
        kproof_call_handle_parallel(
            h, (&ctx as *const SaxpyCtx).cast(), std::mem::size_of::<SaxpyCtx>(),
            bufs.as_ptr(), 2, 16, len as u64, ptr_offs.as_ptr(), elem_szs.as_ptr(), 2, 4, std::ptr::null(),
        )
    };
    assert_eq!(rc_p, 0);
    assert!((y[0] - 7.0).abs() < 1e-5 && (y[len - 1] - 7.0).abs() < 1e-5);

    // 2. Real Unix fork() while FastPool threads exist in parent -> child MUST fall back to inline cleanly!
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork() failed");
    if pid == 0 {
        let mut cy = vec![10.0f32; len];
        let cctx = SaxpyCtx { x: x.as_ptr(), y: cy.as_mut_ptr(), n: len as u64, a: 4.0, _pad: 0 };
        let cbufs = [
            KproofBufferDesc { ctx_offset: 0, ptr: x.as_ptr() as u64, byte_len: len * 4, writable: 0, _reserved: 0 },
            KproofBufferDesc { ctx_offset: 8, ptr: cy.as_mut_ptr() as u64, byte_len: len * 4, writable: 1, _reserved: 0 },
        ];
        // Child executes BOTH parallel dispatch (must auto-fallback inline without deadlock!) and direct u64 call
        let rc1 = unsafe {
            kproof_call_handle_parallel(
                h, (&cctx as *const SaxpyCtx).cast(), std::mem::size_of::<SaxpyCtx>(),
                cbufs.as_ptr(), 2, 16, len as u64, ptr_offs.as_ptr(), elem_szs.as_ptr(), 2, 4, std::ptr::null(),
            )
        };
        let mut ret = 0u64;
        let rc2 = unsafe {
            kproof_call_handle_u64(
                h, (&cctx as *const SaxpyCtx).cast(), std::mem::size_of::<SaxpyCtx>(),
                cbufs.as_ptr(), 2, &mut ret, std::ptr::null(),
            )
        };
        // After two calls: 10 + 4*2 = 18, then 18 + 4*2 = 26
        let ok = rc1 == 0 && rc2 == 0 && (cy[0] - 26.0).abs() < 1e-5 && (cy[len - 1] - 26.0).abs() < 1e-5;
        unsafe { libc::_exit(if ok { 0 } else { 42 }) };
    } else {
        let mut status: libc::c_int = 0;
        let waited = unsafe { libc::waitpid(pid, &mut status, 0) };
        assert_eq!(waited, pid);
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "fork() child failed or crashed! raw status={status}"
        );
    }

    unsafe {
        kproof_kernel_free(h);
        kproof_registry_free(reg);
    }
}
