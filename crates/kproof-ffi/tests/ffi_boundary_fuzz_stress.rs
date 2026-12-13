//! Gun #2B — Direct Rust C-ABI (`kproof_ffi`) Boundary, Concurrency & TSan/ASan Torture Suite.
//!
//! Targets `kproof-ffi`'s highest-density `unsafe` regions (flagged by `cargo-geiger` I-001:
//! `registry.rs`, `pool.rs`, `dispatch.rs`, `KproofBufferDesc` boundary checks):
//!   1. Exhaustive malformed `KproofBufferDesc` & `KproofExecOpts` boundary attacks
//!      (ptr mismatch, N-1 byte_len, `writable=0` on RW region, non-zero `_reserved`,
//!      wrong `struct_size`, unknown flags, `STRICT_UNTRUSTED` with `max_work_iters=0`,
//!      address-space wraparound `ptr + byte_len` overflow, overlapping RW slices, extra/missing descs).
//!   2. Multi-threaded hot-reload + handle-get + concurrent parallel/batch execution + registry-free
//!      while refcounted handles stay alive — designed for `RUSTFLAGS="-Zsanitizer=thread"` (TSan)
//!      and `RUSTFLAGS="-Zsanitizer=address"` (ASan).
//!   3. Random garbage / truncated / non-UTF8 inputs into all C string registration entry points.
//!
//! Env knobs:
//!   KP_FFI_RUST_THREADS=8 (default 6)
//!   KP_FFI_RUST_ROUNDS=40 (default 20)

use kproof_ffi::{
    kproof_abi_version, kproof_call_handle_batch, kproof_call_handle_parallel,
    kproof_call_handle_u64, kproof_kernel_free, kproof_kernel_get, kproof_register_bundle_str,
    kproof_register_kasm_str, kproof_register_kproof_str, kproof_registry_free,
    kproof_registry_new, kproof_registry_transfer, KproofBatchJob, KproofBufferDesc,
    KproofExecOpts, KPROOF_ABI_VERSION, KPROOF_EXEC_FLAG_FLUSH_DENORMALS,
    KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
};
use std::ffi::CString;
use std::os::raw::c_char;
use std::sync::{Arc, Barrier};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SaxpyCtx {
    x: *const f32,
    y: *mut f32,
    n: u64,
    a: f32,
    _pad: u32,
}

const SAXPY_KP: &str = "kernel saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i]; } }";

#[test]
fn gun2_ffi_buffer_desc_and_opts_fail_closed_matrix() {
    assert_eq!(kproof_abi_version(), KPROOF_ABI_VERSION);
    let reg = kproof_registry_new();
    assert!(!reg.is_null());

    let key = CString::new("saxpy").unwrap();
    let src = CString::new(SAXPY_KP).unwrap();
    let rc = unsafe { kproof_register_kproof_str(reg, key.as_ptr(), src.as_ptr()) };
    assert_eq!(rc, 0, "valid saxpy must register");

    let handle = unsafe { kproof_kernel_get(reg, key.as_ptr()) };
    assert!(!handle.is_null());

    // Free the registry IMMEDIATELY — handle is independently refcounted and MUST remain valid!
    unsafe { kproof_registry_free(reg) };

    let x = vec![2.0f32; 64];
    let mut y = vec![1.0f32; 64];
    let ctx = SaxpyCtx {
        x: x.as_ptr(),
        y: y.as_mut_ptr(),
        n: 64,
        a: 3.0,
        _pad: 0,
    };
    let good_bufs = [
        KproofBufferDesc {
            ctx_offset: 0,
            ptr: x.as_ptr() as u64,
            byte_len: x.len() * 4,
            writable: 0,
            _reserved: 0,
        },
        KproofBufferDesc {
            ctx_offset: 8,
            ptr: y.as_mut_ptr() as u64,
            byte_len: y.len() * 4,
            writable: 1,
            _reserved: 0,
        },
    ];

    let mut out_ret = 999u64;
    let ok_opts = KproofExecOpts {
        struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
        flags: KPROOF_EXEC_FLAG_FLUSH_DENORMALS | KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
        max_work_iters: 64,
    };
    let rc_ok = unsafe {
        kproof_call_handle_u64(
            handle,
            (&ctx as *const SaxpyCtx).cast(),
            std::mem::size_of::<SaxpyCtx>(),
            good_bufs.as_ptr(),
            good_bufs.len(),
            &mut out_ret,
            &ok_opts,
        )
    };
    assert_eq!(rc_ok, 0);
    assert_eq!(out_ret, 0);
    assert!((y[0] - 7.0).abs() < 1e-6 && (y[63] - 7.0).abs() < 1e-6);

    // 1. N-1 byte_len on x or y -> MUST reject!
    for idx in 0..2 {
        let mut bad = good_bufs;
        bad[idx].byte_len -= 1;
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bad.as_ptr(),
                bad.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "short byte_len[{idx}] must reject, got {rc_b}");
    }

    // 2. writable=0 on RW output y -> MUST reject!
    {
        let mut bad = good_bufs;
        bad[1].writable = 0;
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bad.as_ptr(),
                bad.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "writable=0 on RW region must reject");
    }

    // 3. Non-zero _reserved field -> MUST reject!
    {
        let mut bad = good_bufs;
        bad[0]._reserved = 1;
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bad.as_ptr(),
                bad.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "non-zero _reserved must reject");
    }

    // 4. Pointer mismatch between desc.ptr and ctx field -> MUST reject!
    {
        let mut bad = good_bufs;
        bad[0].ptr = y.as_ptr() as u64;
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bad.as_ptr(),
                bad.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "desc.ptr mismatch must reject");
    }

    // 5. Address-space wraparound (ptr + byte_len overflow) -> MUST reject!
    {
        let mut bad = good_bufs;
        bad[0].byte_len = usize::MAX;
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bad.as_ptr(),
                bad.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "usize::MAX byte_len wraparound must reject");
    }

    // 6. Overlapping x and y (same backing memory) -> MUST reject!
    {
        let alias_ctx = SaxpyCtx {
            x: y.as_ptr(),
            y: y.as_mut_ptr(),
            n: 64,
            a: 3.0,
            _pad: 0,
        };
        let alias_bufs = [
            KproofBufferDesc {
                ctx_offset: 0,
                ptr: y.as_ptr() as u64,
                byte_len: y.len() * 4,
                writable: 0,
                _reserved: 0,
            },
            KproofBufferDesc {
                ctx_offset: 8,
                ptr: y.as_mut_ptr() as u64,
                byte_len: y.len() * 4,
                writable: 1,
                _reserved: 0,
            },
        ];
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&alias_ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                alias_bufs.as_ptr(),
                alias_bufs.len(),
                &mut out_ret,
                &ok_opts,
            )
        };
        assert!(rc_b < 0, "overlapping RW alias must reject");
    }

    // 7. Bad KproofExecOpts: wrong struct_size, unknown flag, STRICT_UNTRUSTED with 0 cap, cap < n
    for bad_opts in [
        KproofExecOpts { struct_size: 4, flags: 0, max_work_iters: 64 },
        KproofExecOpts {
            struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
            flags: 1 << 30,
            max_work_iters: 64,
        },
        KproofExecOpts {
            struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
            flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
            max_work_iters: 0,
        },
        KproofExecOpts {
            struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
            flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
            max_work_iters: 63,
        },
    ] {
        let rc_b = unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                good_bufs.as_ptr(),
                good_bufs.len(),
                &mut out_ret,
                &bad_opts,
            )
        };
        assert!(rc_b < 0, "bad opts {bad_opts:?} must reject, got {rc_b}");
    }

    // 8. Truncated ctx_bytes and wrong num_bufs -> MUST reject!
    assert!(
        unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                8,
                good_bufs.as_ptr(),
                good_bufs.len(),
                &mut out_ret,
                std::ptr::null(),
            )
        } < 0
    );
    assert!(
        unsafe {
            kproof_call_handle_u64(
                handle,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                good_bufs.as_ptr(),
                1,
                &mut out_ret,
                std::ptr::null(),
            )
        } < 0
    );

    unsafe { kproof_kernel_free(handle) };
}

#[test]
fn gun2_ffi_concurrent_hot_reload_parallel_batch_tsan_stress() {
    let n_threads = env_usize("KP_FFI_RUST_THREADS", 6);
    let rounds = env_usize("KP_FFI_RUST_ROUNDS", 20);

    let reg_raw = kproof_registry_new() as usize;
    assert_ne!(reg_raw, 0);
    let key = CString::new("saxpy_mt").unwrap();
    let src = CString::new(SAXPY_KP).unwrap();
    assert_eq!(
        unsafe { kproof_register_kproof_str(reg_raw as *mut _, key.as_ptr(), src.as_ptr()) },
        0
    );

    let barrier = Arc::new(Barrier::new(n_threads));
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let reg = reg_raw as *mut kproof_ffi::KproofRegistry;
            let k = CString::new("saxpy_mt").unwrap();
            let s = CString::new(SAXPY_KP).unwrap();
            let ptr_offs = [0usize, 8usize];
            let elem_szs = [4usize, 4usize];
            b.wait();
            for r in 0..rounds {
                // Thread 0 hot-reloads the same key concurrently while other threads get & execute!
                if tid == 0 && r % 4 == 0 {
                    let rc = unsafe { kproof_register_kproof_str(reg, k.as_ptr(), s.as_ptr()) };
                    assert_eq!(rc, 0);
                }
                let h = unsafe { kproof_kernel_get(reg, k.as_ptr()) };
                assert!(!h.is_null());

                let len = 512usize;
                let x = vec![(tid + 1) as f32; len];
                let mut y = vec![1.0f32; len];
                let ctx = SaxpyCtx {
                    x: x.as_ptr(),
                    y: y.as_mut_ptr(),
                    n: len as u64,
                    a: 2.0,
                    _pad: 0,
                };
                let bufs = [
                    KproofBufferDesc {
                        ctx_offset: 0,
                        ptr: x.as_ptr() as u64,
                        byte_len: len * 4,
                        writable: 0,
                        _reserved: 0,
                    },
                    KproofBufferDesc {
                        ctx_offset: 8,
                        ptr: y.as_mut_ptr() as u64,
                        byte_len: len * 4,
                        writable: 1,
                        _reserved: 0,
                    },
                ];
                let rc = if r % 3 == 0 {
                    unsafe {
                        kproof_call_handle_parallel(
                            h,
                            (&ctx as *const SaxpyCtx).cast(),
                            std::mem::size_of::<SaxpyCtx>(),
                            bufs.as_ptr(),
                            bufs.len(),
                            16, // offset of `n`
                            len as u64,
                            ptr_offs.as_ptr(),
                            elem_szs.as_ptr(),
                            2,
                            2,
                            std::ptr::null(),
                        )
                    }
                } else if r % 3 == 1 {
                    let job = KproofBatchJob {
                        handle: h,
                        base_ctx: (&ctx as *const SaxpyCtx).cast(),
                        ctx_bytes: std::mem::size_of::<SaxpyCtx>(),
                        bufs: bufs.as_ptr(),
                        num_bufs: bufs.len(),
                        len_field_offset: 16,
                        total_len: len as u64,
                        min_chunk: 64,
                        ptr_field_offsets: ptr_offs.as_ptr(),
                        ptr_elem_sizes: elem_szs.as_ptr(),
                        num_split_ptrs: 2,
                    };
                    unsafe { kproof_call_handle_batch(&job, 1, 2, std::ptr::null()) }
                } else {
                    let mut ret = 0u64;
                    unsafe {
                        kproof_call_handle_u64(
                            h,
                            (&ctx as *const SaxpyCtx).cast(),
                            std::mem::size_of::<SaxpyCtx>(),
                            bufs.as_ptr(),
                            bufs.len(),
                            &mut ret,
                            std::ptr::null(),
                        )
                    }
                };
                assert_eq!(rc, 0, "concurrent call failed tid={tid} r={r} rc={rc}");
                let want = 2.0 * (tid + 1) as f32 + 1.0;
                assert!((y[0] - want).abs() < 1e-5 && (y[len - 1] - want).abs() < 1e-5);
                unsafe { kproof_kernel_free(h) };
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Transfer to second registry + malformed UTF-8 / bundle strings fail closed
    let reg2 = kproof_registry_new();
    assert_eq!(
        unsafe { kproof_registry_transfer(reg2, reg_raw as *const _, key.as_ptr()) },
        0
    );
    let invalid_utf8: [u8; 4] = [0xFF, 0xFE, 0x80, 0x00];
    assert!(unsafe {
        kproof_register_kproof_str(reg2, key.as_ptr(), invalid_utf8.as_ptr() as *const c_char)
    } < 0);
    assert!(unsafe {
        kproof_register_kasm_str(reg2, key.as_ptr(), invalid_utf8.as_ptr() as *const c_char)
    } < 0);
    assert!(unsafe {
        kproof_register_bundle_str(reg2, key.as_ptr(), invalid_utf8.as_ptr() as *const c_char)
    } < 0);

    unsafe {
        kproof_registry_free(reg2);
        kproof_registry_free(reg_raw as *mut _);
    }
}

/// Gun #7 push-harder — multi-`fork()` stress under an ACTIVE FastPool.
/// Runs under BOTH Nightly Rust ASan (`run_rust_asan_and_os.sh`) and TSan
/// (`run_tsan_ffi.sh`); `KP_FORK_STRESS` scales the fork count (default 8,
/// push drivers use 64). Every child must fall back to inline execution
/// cleanly (no deadlock, no re-fork storm), run BOTH the parallel dispatch
/// and the direct u64 path, produce the exact value, and `_exit(0)`. The
/// parent reaps each child with a bounded WNOHANG poll so a deadlock fails
/// loudly instead of hanging the suite.
#[cfg(unix)]
#[test]
fn gun7_multi_fork_stress_under_active_fastpool() {
    let forks = env_usize("KP_FORK_STRESS", 8);
    let reg = kproof_registry_new();
    assert!(!reg.is_null());
    let key = CString::new("sax_fork_stress").unwrap();
    let src = CString::new(SAXPY_KP).unwrap();
    assert_eq!(
        unsafe { kproof_register_kproof_str(reg, key.as_ptr(), src.as_ptr()) },
        0
    );
    let h = unsafe { kproof_kernel_get(reg, key.as_ptr()) };
    assert!(!h.is_null());

    // Exercise FastPool in the PARENT so worker threads are alive before fork #1.
    let len = 4096usize;
    let x = vec![2.0f32; len];
    let mut y = vec![1.0f32; len];
    let ptr_offs = [0usize, 8usize];
    let elem_szs = [4usize, 4usize];
    {
        let ctx = SaxpyCtx {
            x: x.as_ptr(),
            y: y.as_mut_ptr(),
            n: len as u64,
            a: 3.0,
            _pad: 0,
        };
        let bufs = [
            KproofBufferDesc {
                ctx_offset: 0,
                ptr: x.as_ptr() as u64,
                byte_len: len * 4,
                writable: 0,
                _reserved: 0,
            },
            KproofBufferDesc {
                ctx_offset: 8,
                ptr: y.as_mut_ptr() as u64,
                byte_len: len * 4,
                writable: 1,
                _reserved: 0,
            },
        ];
        let rc = unsafe {
            kproof_call_handle_parallel(
                h,
                (&ctx as *const SaxpyCtx).cast(),
                std::mem::size_of::<SaxpyCtx>(),
                bufs.as_ptr(),
                2,
                16,
                len as u64,
                ptr_offs.as_ptr(),
                elem_szs.as_ptr(),
                2,
                4,
                std::ptr::null(),
            )
        };
        assert_eq!(rc, 0);
        assert!((y[0] - 7.0).abs() < 1e-5 && (y[len - 1] - 7.0).abs() < 1e-5);
    }

    for i in 0..forks {
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork #{i} failed");
        if pid == 0 {
            // Child: only the forking thread survives; FastPool threads are gone.
            // BOTH dispatch paths must fall back to inline execution cleanly.
            let mut cy = vec![10.0f32; len];
            let cctx = SaxpyCtx {
                x: x.as_ptr(),
                y: cy.as_mut_ptr(),
                n: len as u64,
                a: 4.0,
                _pad: 0,
            };
            let cbufs = [
                KproofBufferDesc {
                    ctx_offset: 0,
                    ptr: x.as_ptr() as u64,
                    byte_len: len * 4,
                    writable: 0,
                    _reserved: 0,
                },
                KproofBufferDesc {
                    ctx_offset: 8,
                    ptr: cy.as_mut_ptr() as u64,
                    byte_len: len * 4,
                    writable: 1,
                    _reserved: 0,
                },
            ];
            let rc1 = unsafe {
                kproof_call_handle_parallel(
                    h,
                    (&cctx as *const SaxpyCtx).cast(),
                    std::mem::size_of::<SaxpyCtx>(),
                    cbufs.as_ptr(),
                    2,
                    16,
                    len as u64,
                    ptr_offs.as_ptr(),
                    elem_szs.as_ptr(),
                    2,
                    4,
                    std::ptr::null(),
                )
            };
            let mut ret = 0u64;
            let rc2 = unsafe {
                kproof_call_handle_u64(
                    h,
                    (&cctx as *const SaxpyCtx).cast(),
                    std::mem::size_of::<SaxpyCtx>(),
                    cbufs.as_ptr(),
                    2,
                    &mut ret,
                    std::ptr::null(),
                )
            };
            // 10 + 4*2 = 18, then 18 + 4*2 = 26.
            let ok = rc1 == 0
                && rc2 == 0
                && (cy[0] - 26.0).abs() < 1e-4
                && (cy[len - 1] - 26.0).abs() < 1e-4;
            unsafe { libc::_exit(if ok { 0 } else { 42 }) };
        }
        // Bounded reap: WNOHANG polling with a 60 s deadline.
        let mut status: libc::c_int = 0;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        loop {
            let w = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
            if w == pid as libc::pid_t {
                break;
            }
            assert_eq!(w, 0, "waitpid error on fork #{i}: {w}");
            if std::time::Instant::now() > deadline {
                panic!("fork #{i} did not finish within 60s (deadlock under active FastPool?)");
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "fork #{i} child failed or crashed! raw status={status}"
        );
    }

    unsafe {
        kproof_kernel_free(h);
        kproof_registry_free(reg);
    }
}
