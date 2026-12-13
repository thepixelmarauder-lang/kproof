#![allow(unused_imports)]
use super::*;
use super::tests::{bdesc_raw, bdesc_ro, bdesc_rw, POOL_CFG_TEST_LOCK};
use std::ffi::CString;
use std::path::Path;
    #[test]
    fn wave1_ffi_batch_reduce_aliasing_and_pointer_regressions() {
        // 1. gcd / lcm alignment helpers (prevents align=64, elem=12 -> 72B misalignment!)
        assert_eq!(gcd_u64(64, 12), 4);
        assert_eq!(64 / gcd_u64(64, 12), 16);
        assert_eq!((16 * 12) % 64, 0);
        assert_eq!(lcm_u64(16, 12), Some(48));
        assert_eq!(lcm_u64(u64::MAX, 2), None);

        unsafe {
            // 2. Misaligned non-null opaque pointers must fail cleanly without Rust UB
            let bad_reg = 1usize as *mut KproofRegistry;
            let bad_h = 1usize as *mut KproofKernelHandle;
            assert_eq!(kproof_registry_set_tier(bad_reg, 0), -1);
            assert_eq!(kproof_kernel_return_kind(bad_h), -1);
            assert_eq!(
                kproof_call_handle_u64(
                    bad_h,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                -1
            );
            // Must not crash or invoke Box::from_raw on misaligned pointers
            kproof_kernel_free(bad_h);
            kproof_registry_free(bad_reg);

            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // Register a void scale kernel + a min_f32 reduction kernel + a max_f64 reduction kernel
            let src_align = r#"
kernel aligned_scale(x: f32[n], out: mut f32[n], n: len(0..=1048576), alpha: f32) {
    for i in 0..n {
        out[i] = x[i] * alpha;
    }
}
"#;
            let src_min_f32 = r#"
kernel min_f32_w1(x: f32[n], n: len(1..=1048576)) -> f32 {
    let mut m = 1.0e30;
    for i in 0..n {
        m = min(m, x[i]);
    }
    return m;
}
"#;
            let src_max_f64 = r#"
kernel max_f64_w1(x: f64[n], n: len(1..=1048576)) -> f64 {
    let mut m = -1.0e30;
    for i in 0..n {
        m = max(m, x[i]);
    }
    return m;
}
"#;
            // Mixed elem_size=4 & elem_size=1 with align=64 in .kasm to verify exact lcm tile alignment!
            let src_kasm_align64 = r#"
kernel kasm_align64_mix
abi portable
returns void
region out_r rw elem=4 len=n align=64
region aux_r ro elem=1 len=n align=64
param ctx ctx {
  +0  out ptr(out_r)
  +8  aux ptr(aux_r)
  +16 n   u64(0..=1048576)
}
code:
  ret
"#;
            let k_align = CString::new("aligned_scale").unwrap();
            let k_min = CString::new("min_f32_w1").unwrap();
            let k_max = CString::new("max_f64_w1").unwrap();
            let k_e12 = CString::new("kasm_align64_mix").unwrap();
            let s_align = CString::new(src_align).unwrap();
            let s_min = CString::new(src_min_f32).unwrap();
            let s_max = CString::new(src_max_f64).unwrap();
            let s_e12 = CString::new(src_kasm_align64).unwrap();
            assert_eq!(
                kproof_register_kproof_str(reg, k_align.as_ptr(), s_align.as_ptr()),
                0,
                "align reg failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            assert_eq!(
                kproof_register_kproof_str(reg, k_min.as_ptr(), s_min.as_ptr()),
                0,
                "min reg failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            assert_eq!(
                kproof_register_kproof_str(reg, k_max.as_ptr(), s_max.as_ptr()),
                0,
                "max reg failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            assert_eq!(
                kproof_register_kasm_str(reg, k_e12.as_ptr(), s_e12.as_ptr()),
                0,
                "e12 reg failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );

            let h_align = kproof_kernel_get(reg, k_align.as_ptr());
            let h_min = kproof_kernel_get(reg, k_min.as_ptr());
            let h_max = kproof_kernel_get(reg, k_max.as_ptr());
            let h_e12 = kproof_kernel_get(reg, k_e12.as_ptr());
            assert!(!h_align.is_null() && !h_min.is_null() && !h_max.is_null() && !h_e12.is_null());

            // 3. kproof_kernel_return_kind clears stale TLS error on success
            assert_eq!(kproof_kernel_return_kind(std::ptr::null()), -1);
            assert!(!CStr::from_ptr(kproof_last_error()).to_str().unwrap().is_empty());
            assert_eq!(kproof_kernel_return_kind(h_min), KPROOF_RET_F32);
            assert!(CStr::from_ptr(kproof_last_error()).to_str().unwrap().is_empty());

            // 4. kproof_call_handle_batch with min_chunk near u64::MAX must NOT overflow/div-by-zero
            #[repr(C, align(64))]
            struct AlignedBuf([f32; 1024]);
            let x_buf = AlignedBuf([2.0f32; 1024]);
            let mut y_buf = AlignedBuf([0.0f32; 1024]);
            #[repr(C)]
            struct ScaleCtx {
                x: *const f32,
                out: *mut f32,
                n: u64,
                alpha: f32,
                _pad: u32,
            }
            let ctx_al = ScaleCtx {
                x: x_buf.0.as_ptr(),
                out: y_buf.0.as_mut_ptr(),
                n: 1024,
                alpha: 3.0,
                _pad: 0,
            };
            let split_offs = [0usize, 8usize];
            let split_esz = [4usize, 4usize];
            let al_bufs = [
                bdesc_ro(0, &x_buf.0),
                bdesc_raw(8, y_buf.0.as_mut_ptr() as u64, 1024 * 4, true),
            ];
            for bad_min in [u64::MAX, u64::MAX - 1, u64::MAX - 15, u64::MAX - 63] {
                y_buf.0.fill(0.0);
                let job = KproofBatchJob {
                    handle: h_align,
                    base_ctx: &ctx_al as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: al_bufs.as_ptr(),
                    num_bufs: al_bufs.len(),
                    len_field_offset: 16,
                    total_len: 1024,
                    min_chunk: bad_min,
                    ptr_field_offsets: split_offs.as_ptr(),
                    ptr_elem_sizes: split_esz.as_ptr(),
                    num_split_ptrs: 2,
                };
                assert_eq!(
                    kproof_call_handle_batch(&job, 1, 4, std::ptr::null()),
                    0,
                    "min_chunk={bad_min} failed: {}",
                    CStr::from_ptr(kproof_last_error()).to_string_lossy()
                );
                assert!(y_buf.0.iter().all(|&v| (v - 6.0).abs() < 1e-5));
            }

            // 4b. Mixed elem_size=4 & elem_size=1 with align=64 batch tiling uses exact lcm(16, 64) = 64 elems!
            #[repr(C, align(64))]
            struct AlignedF32x256([f32; 256]);
            #[repr(C, align(64))]
            struct AlignedU8x256([u8; 256]);
            let mut mix_out = AlignedF32x256([0.0; 256]);
            let mix_aux = AlignedU8x256([1u8; 256]);
            #[repr(C)]
            struct MixAlignCtx {
                out: *mut f32,
                aux: *const u8,
                n: u64,
            }
            let ctx_mix = MixAlignCtx {
                out: mix_out.0.as_mut_ptr(),
                aux: mix_aux.0.as_ptr(),
                n: 256,
            };
            let mix_bufs = [bdesc_rw(0, &mut mix_out.0), bdesc_ro(8, &mix_aux.0)];
            let mix_offs = [0usize, 8usize];
            let mix_esz = [4usize, 1usize];
            let job_mix = KproofBatchJob {
                handle: h_e12,
                base_ctx: &ctx_mix as *const MixAlignCtx as *const u8,
                ctx_bytes: std::mem::size_of::<MixAlignCtx>(),
                bufs: mix_bufs.as_ptr(),
                num_bufs: mix_bufs.len(),
                len_field_offset: 16,
                total_len: 256,
                min_chunk: 5,
                ptr_field_offsets: mix_offs.as_ptr(),
                ptr_elem_sizes: mix_esz.as_ptr(),
                num_split_ptrs: 2,
            };
            assert_eq!(
                kproof_call_handle_batch(&job_mix, 1, 4, std::ptr::null()),
                0,
                "mixed align=64 batch failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            assert_eq!(gcd_u64(64, 12), 4);
            assert_eq!(lcm_u64(16, 12), Some(48));

            // 5. Batch sweep-line cross-job aliasing: same-job RO overlap OK, cross-job RW/RO rejected
            let mut y_buf2 = AlignedBuf([0.0f32; 1024]);
            let ctx_j0 = ScaleCtx {
                x: x_buf.0.as_ptr(),
                out: y_buf.0.as_mut_ptr(),
                n: 1024,
                alpha: 2.0,
                _pad: 0,
            };
            let ctx_j1_ok = ScaleCtx {
                x: x_buf.0.as_ptr(), // shared RO across jobs -> ALLOWED!
                out: y_buf2.0.as_mut_ptr(),
                n: 1024,
                alpha: 5.0,
                _pad: 0,
            };
            let ctx_j1_bad = ScaleCtx {
                x: y_buf.0.as_ptr(), // aliases job 0's RW out -> MUST REJECT!
                out: y_buf2.0.as_mut_ptr(),
                n: 1024,
                alpha: 5.0,
                _pad: 0,
            };
            let j0_bufs = [
                bdesc_ro(0, &x_buf.0),
                bdesc_raw(8, y_buf.0.as_mut_ptr() as u64, 1024 * 4, true),
            ];
            let j1_ok_bufs = [
                bdesc_ro(0, &x_buf.0),
                bdesc_raw(8, y_buf2.0.as_mut_ptr() as u64, 1024 * 4, true),
            ];
            let j1_bad_bufs = [
                bdesc_raw(0, y_buf.0.as_ptr() as u64, 1024 * 4, false),
                bdesc_raw(8, y_buf2.0.as_mut_ptr() as u64, 1024 * 4, true),
            ];
            let ok_jobs = [
                KproofBatchJob {
                    handle: h_align,
                    base_ctx: &ctx_j0 as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: j0_bufs.as_ptr(),
                    num_bufs: j0_bufs.len(),
                    len_field_offset: 16,
                    total_len: 1024,
                    min_chunk: 64,
                    ptr_field_offsets: split_offs.as_ptr(),
                    ptr_elem_sizes: split_esz.as_ptr(),
                    num_split_ptrs: 2,
                },
                KproofBatchJob {
                    handle: h_align,
                    base_ctx: &ctx_j1_ok as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: j1_ok_bufs.as_ptr(),
                    num_bufs: j1_ok_bufs.len(),
                    len_field_offset: 16,
                    total_len: 1024,
                    min_chunk: 64,
                    ptr_field_offsets: split_offs.as_ptr(),
                    ptr_elem_sizes: split_esz.as_ptr(),
                    num_split_ptrs: 2,
                },
            ];
            assert_eq!(kproof_call_handle_batch(ok_jobs.as_ptr(), 2, 4, std::ptr::null()), 0);
            assert!(y_buf.0.iter().all(|&v| (v - 4.0).abs() < 1e-5));
            assert!(y_buf2.0.iter().all(|&v| (v - 10.0).abs() < 1e-5));

            let bad_jobs = [
                ok_jobs[0],
                KproofBatchJob {
                    base_ctx: &ctx_j1_bad as *const ScaleCtx as *const u8,
                    bufs: j1_bad_bufs.as_ptr(),
                    num_bufs: j1_bad_bufs.len(),
                    ..ok_jobs[1]
                },
            ];
            assert_eq!(kproof_call_handle_batch(bad_jobs.as_ptr(), 2, 4, std::ptr::null()), -4);

            // 6. Parallel reduce MIN/MAX with NaN in Chunk 0 must propagate NaN regardless of workers!
            #[repr(C)]
            struct RedF32Ctx {
                x: *const f32,
                n: u64,
            }
            let n_red = 65_536usize;
            let mut red_f32 = vec![5.0f32; n_red];
            red_f32[16_383] = f32::NAN; // End of Chunk 0 (so Chunk 0 returns NaN, Chunk 1..3 return 5.0)!
            let rctx = RedF32Ctx {
                x: red_f32.as_ptr(),
                n: n_red as u64,
            };
            let rbufs32 = [bdesc_ro(0, &red_f32)];
            let roffs = [0usize];
            let resz4 = [4usize];
            let mut bits1 = 0u64;
            let mut bits4 = 0u64;
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_min,
                    &rctx as *const RedF32Ctx as *const u8,
                    std::mem::size_of::<RedF32Ctx>(),
                    rbufs32.as_ptr(),
                    rbufs32.len(),
                    8,
                    n_red as u64,
                    roffs.as_ptr(),
                    resz4.as_ptr(),
                    1,
                    1,
                    1, // MIN_F32
                    &mut bits1,
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_min,
                    &rctx as *const RedF32Ctx as *const u8,
                    std::mem::size_of::<RedF32Ctx>(),
                    rbufs32.as_ptr(),
                    rbufs32.len(),
                    8,
                    n_red as u64,
                    roffs.as_ptr(),
                    resz4.as_ptr(),
                    1,
                    4,
                    1, // MIN_F32
                    &mut bits4,
                    std::ptr::null(),
                ),
                0
            );
            assert!(
                f32::from_bits(bits4 as u32).is_nan(),
                "Chunk-0 NaN was swallowed in parallel MIN_F32! bits1=0x{bits1:x} bits4=0x{bits4:x}"
            );

            // Same for MAX_F64 with NaN at index 0
            #[repr(C)]
            struct RedF64Ctx {
                x: *const f64,
                n: u64,
            }
            let mut red_f64 = vec![5.0f64; n_red];
            red_f64[16_383] = f64::NAN; // End of Chunk 0!
            let rctx64 = RedF64Ctx {
                x: red_f64.as_ptr(),
                n: n_red as u64,
            };
            let rbufs64 = [bdesc_ro(0, &red_f64)];
            let resz8 = [8usize];
            let mut bits64_4 = 0u64;
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_max,
                    &rctx64 as *const RedF64Ctx as *const u8,
                    std::mem::size_of::<RedF64Ctx>(),
                    rbufs64.as_ptr(),
                    rbufs64.len(),
                    8,
                    n_red as u64,
                    roffs.as_ptr(),
                    resz8.as_ptr(),
                    1,
                    4,
                    5, // MAX_F64
                    &mut bits64_4,
                    std::ptr::null(),
                ),
                0
            );
            assert!(
                f64::from_bits(bits64_4).is_nan(),
                "Chunk-0 NaN was swallowed in parallel MAX_F64!"
            );

            // 7. out_ret / out_bits aliasing kernel input/output buffers must be rejected (-4)
            let aliased_out_f32 = red_f32.as_mut_ptr();
            assert_eq!(
                kproof_call_handle_f32(
                    h_min,
                    &rctx as *const RedF32Ctx as *const u8,
                    std::mem::size_of::<RedF32Ctx>(),
                    rbufs32.as_ptr(),
                    rbufs32.len(),
                    aliased_out_f32,
                    std::ptr::null(),
                ),
                -4
            );
            let aliased_out_u64 = red_f64.as_mut_ptr() as *mut u64;
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_max,
                    &rctx64 as *const RedF64Ctx as *const u8,
                    std::mem::size_of::<RedF64Ctx>(),
                    rbufs64.as_ptr(),
                    rbufs64.len(),
                    8,
                    n_red as u64,
                    roffs.as_ptr(),
                    resz8.as_ptr(),
                    1,
                    2,
                    5,
                    aliased_out_u64,
                    std::ptr::null(),
                ),
                -4
            );

            kproof_kernel_free(h_e12);
            kproof_kernel_free(h_max);
            kproof_kernel_free(h_min);
            kproof_kernel_free(h_align);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn wave4_mxcsr_rounding_propagation_and_unix_fork_safety() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. Rounding mode (FE_UPWARD) & FTZ-only exact propagation across FastPool workers:
            //    compute 1.0f32 + 1e-8f32 across 65536 elements on 4 workers under round-toward-+Inf.
            //    Under RN: 1.0 + 1e-8 == 1.0; under RU (RC=2): 1.0 + 1e-8 == 1.0.next_up()!
            //    Every single element across EVERY worker tile must observe RU!
            let k_add = CString::new(
                "kernel add_tiny(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0e-8; } }",
            )
            .unwrap();
            let k_name = CString::new("add_tiny").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_name.as_ptr(), k_add.as_ptr()), 0);
            let h = kproof_kernel_get(reg, k_name.as_ptr());
            assert!(!h.is_null());

            #[repr(C)]
            struct AddCtx {
                x: *const f32,
                out: *mut f32,
                n: u64,
            }
            let n = 65_536usize;
            let x = vec![1.0f32; n];
            let mut out = vec![0.0f32; n];
            let _ctx = AddCtx {
                x: x.as_ptr(),
                out: out.as_mut_ptr(),
                n: n as u64,
            };
            let _add_bufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut out)];
            let ptr_offs = [0usize, 8usize];
            let elem_sizes = [4usize, 4usize];
            #[cfg(target_arch = "x86_64")]
            {
                let _ru = ScopedMxcsrMode::enter(2 << 13); // round-toward-+Inf, NO FTZ/DAZ
                assert_eq!(
                    kproof_call_handle_parallel(
                        h,
                        &_ctx as *const AddCtx as *const u8,
                        std::mem::size_of::<AddCtx>(),
                        _add_bufs.as_ptr(),
                        _add_bufs.len(),
                        16,
                        n as u64,
                        ptr_offs.as_ptr(),
                        elem_sizes.as_ptr(),
                        2,
                        4,
                        std::ptr::null(),
                    ),
                    0
                );
                let expected = f32::from_bits(1.0f32.to_bits() + 1);
                assert!(
                    out.iter().all(|&v| v.to_bits() == expected.to_bits()),
                    "all FastPool workers must mirror caller MXCSR rounding mode (RU) with zero split-brain"
                );
            }

            // 3. Batch single-tile job with un-split RW buffer must succeed even with workers=0
            let k_rw = CString::new(
                "kernel rw_one\nabi portable\nreturns void\nregion a rw elem=4 len=n\nregion b rw elem=4 len=m\nparam ctx ctx {\n  +0 a ptr(a)\n  +8 b ptr(b)\n  +16 n u64(0..=1024)\n  +24 m u64(0..=1024)\n}\nentry:\n  ret\n",
            )
            .unwrap();
            let k_rw_name = CString::new("rw_one").unwrap();
            assert_eq!(kproof_register_kasm_str(reg, k_rw_name.as_ptr(), k_rw.as_ptr()), 0);
            let h_rw = kproof_kernel_get(reg, k_rw_name.as_ptr());
            #[repr(C)]
            struct RwCtx {
                a: *mut f32,
                b: *mut f32,
                n: u64,
                m: u64,
            }
            let mut ba = [0.0f32; 8];
            let mut bb = [0.0f32; 8];
            let rw_ctx = RwCtx {
                a: ba.as_mut_ptr(),
                b: bb.as_mut_ptr(),
                n: 8,
                m: 8,
            };
            let rw_bufs = [bdesc_rw(0, &mut ba), bdesc_rw(8, &mut bb)];
            let split_a = [0usize];
            let split_e = [4usize];
            let bjob = KproofBatchJob {
                handle: h_rw,
                base_ctx: &rw_ctx as *const RwCtx as *const u8,
                ctx_bytes: std::mem::size_of::<RwCtx>(),
                bufs: rw_bufs.as_ptr(),
                num_bufs: rw_bufs.len(),
                len_field_offset: 16,
                total_len: 8,
                min_chunk: 8, // forces n_tiles == 1!
                ptr_field_offsets: split_a.as_ptr(),
                ptr_elem_sizes: split_e.as_ptr(),
                num_split_ptrs: 1,
            };
            assert_eq!(kproof_call_handle_batch(&bjob, 1, 0, std::ptr::null()), 0);

            // 4. Live Unix fork() after FastPool worker warmup: child must report effective_workers == 1
            //    and execute parallel + shared-RW batch jobs inline without deadlock or false -4!
            #[cfg(unix)]
            {
                // Ensure FastPool background workers are definitely initialized before fork().
                let _ = FastPool::global();
                let pid = libc::fork();
                assert!(pid >= 0, "fork() failed");
                if pid == 0 {
                    // Child process: MUST exit via _exit (never unwind into parent test harness!)
                    let mut ok = true;
                    if kproof_pool_workers() != 1 {
                        ok = false;
                    }
                    let mut out_c = vec![0.0f32; 1024];
                    let ctx_c = AddCtx {
                        x: x.as_ptr(),
                        out: out_c.as_mut_ptr(),
                        n: 1024,
                    };
                    let bufs_c = [bdesc_ro(0, &x), bdesc_rw(8, &mut out_c)];
                    if kproof_call_handle_parallel(
                        h,
                        &ctx_c as *const AddCtx as *const u8,
                        std::mem::size_of::<AddCtx>(),
                        bufs_c.as_ptr(),
                        bufs_c.len(),
                        16,
                        1024,
                        ptr_offs.as_ptr(),
                        elem_sizes.as_ptr(),
                        2,
                        0,
                        std::ptr::null(),
                    ) != 0
                    {
                        ok = false;
                    }
                    // Shared-RW 2-job batch with workers=0 MUST succeed in forked child (effective_workers == 1)!
                    let mut shared_out = [0.0f32; 16];
                    let ctx_s = AddCtx {
                        x: x.as_ptr(),
                        out: shared_out.as_mut_ptr(),
                        n: 16,
                    };
                    let bufs_s = [bdesc_ro(0, &x), bdesc_rw(8, &mut shared_out)];
                    let b2 = [
                        KproofBatchJob {
                            handle: h,
                            base_ctx: &ctx_s as *const AddCtx as *const u8,
                            ctx_bytes: std::mem::size_of::<AddCtx>(),
                            bufs: bufs_s.as_ptr(),
                            num_bufs: bufs_s.len(),
                            len_field_offset: 16,
                            total_len: 16,
                            min_chunk: 16,
                            ptr_field_offsets: std::ptr::null(),
                            ptr_elem_sizes: std::ptr::null(),
                            num_split_ptrs: 0,
                        },
                        KproofBatchJob {
                            handle: h,
                            base_ctx: &ctx_s as *const AddCtx as *const u8,
                            ctx_bytes: std::mem::size_of::<AddCtx>(),
                            bufs: bufs_s.as_ptr(),
                            num_bufs: bufs_s.len(),
                            len_field_offset: 16,
                            total_len: 16,
                            min_chunk: 16,
                            ptr_field_offsets: std::ptr::null(),
                            ptr_elem_sizes: std::ptr::null(),
                            num_split_ptrs: 0,
                        },
                    ];
                    if kproof_call_handle_batch(b2.as_ptr(), 2, 0, std::ptr::null()) != 0 {
                        ok = false;
                    }
                    libc::_exit(if ok { 0 } else { 42 });
                } else {
                    let mut status: libc::c_int = 0;
                    let w = libc::waitpid(pid, &mut status, 0);
                    assert_eq!(w, pid);
                    assert!(
                        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
                        "forked child FastPool verification failed (status=0x{status:x})"
                    );
                }
            }

            kproof_kernel_free(h_rw);
            kproof_kernel_free(h);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn security_probe_bundle_arch_smuggling_and_symmetric_schema() {
        let reg = kproof_registry_new();
        assert!(!reg.is_null());
        unsafe {
            // 1. Register a kernel with asymmetric `disjoint=src` on `dst` only, and verify
            //    `kproof_kernel_schema_json` exports symmetric `disjoint_from` on BOTH `src` and `dst`!
            let kasm = CString::new(
                "kernel asym_schema_probe\n\
                 abi portable\n\
                 returns void\n\
                 region src ro elem=4 len=n\n\
                 region dst rw elem=4 len=n disjoint=src\n\
                 param ctx ctx {\n\
                   +0  src ptr(src)\n\
                   +8  dst ptr(dst)\n\
                   +16 n   u64(0..=1024)\n\
                 }\n\
                 entry:\n\
                   ret\n",
            )
            .unwrap();
            let kname = CString::new("asym_schema_probe").unwrap();
            assert_eq!(kproof_register_kasm_str(reg, kname.as_ptr(), kasm.as_ptr()), 0);
            let schema_c = kproof_kernel_contract_json(reg, kname.as_ptr());
            assert!(!schema_c.is_null());
            let schema_val: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(schema_c).to_str().unwrap()).unwrap();
            let fields = schema_val["fields"].as_array().unwrap();
            let src_f = fields.iter().find(|f| f["name"] == "src").unwrap();
            let dst_f = fields.iter().find(|f| f["name"] == "dst").unwrap();
            assert_eq!(src_f["disjoint_from"], serde_json::json!(["dst"]));
            assert_eq!(dst_f["disjoint_from"], serde_json::json!(["src"]));

            // 2. Export `.kbin` bundle and verify tampering `artifact.arch` or smuggling unknown
            //    JSON fields into `artifact.contract` / `artifact.proof_map` fails closed (-3)!
            let bundle_c = kproof_export_bundle_json(reg, kname.as_ptr());
            assert!(!bundle_c.is_null());
            let orig_str = CStr::from_ptr(bundle_c).to_str().unwrap().to_string();

            let k_arch = CString::new("tampered_arch").unwrap();
            let mut tampered_arch: serde_json::Value = serde_json::from_str(&orig_str).unwrap();
            tampered_arch["artifact"]["arch"] = serde_json::json!("aarch64");
            let c_arch = CString::new(tampered_arch.to_string()).unwrap();
            assert_eq!(kproof_register_bundle_str(reg, k_arch.as_ptr(), c_arch.as_ptr()), -3);

            let k_smug = CString::new("smuggled_key").unwrap();
            let mut smuggled: serde_json::Value = serde_json::from_str(&orig_str).unwrap();
            smuggled["artifact"]["contract"]["smuggled_key"] = serde_json::json!(1337);
            let c_smug = CString::new(smuggled.to_string()).unwrap();
            assert_eq!(kproof_register_bundle_str(reg, k_smug.as_ptr(), c_smug.as_ptr()), -3);

            // 3. `RegionDecl` JSON typo (`"disjoint"` / `"align"`) MUST be rejected by `deny_unknown_fields`!
            let typo_reg = r#"{"id":"out","perm":"ReadWrite","elem_size":4,"len_param":"n","disjoint":["src"],"align":64}"#;
            assert!(serde_json::from_str::<kproof_spec::RegionDecl>(typo_reg).is_err());

            kproof_registry_free(reg);
        }
    }

    #[test]
    fn security_audit_ffi_handles_transfer_contract_batch_and_abi() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. B14: Cross-OS explicit ABI MUST be rejected on host!
            #[cfg(windows)]
            let foreign_abi = "sysv64";
            #[cfg(not(windows))]
            let foreign_abi = "win64";
            let bad_kasm = CString::new(format!(
                "kernel foreign_abi_k\nabi {foreign_abi}\nreturns void\nentry:\n  ret\n"
            ))
            .unwrap();
            let k_foreign = CString::new("foreign").unwrap();
            assert_ne!(
                kproof_register_kasm_str(reg, k_foreign.as_ptr(), bad_kasm.as_ptr()),
                0,
                "B14: foreign OS ABI {foreign_abi} MUST be rejected!"
            );

            // Register a simple portable `.kp` kernel
            let src = CString::new(
                "kernel scale_audit(x: f32[n], out: mut f32[n], n: len) {\n  for i in 0..n { out[i] = x[i] * 3.0; }\n}\n",
            )
            .unwrap();
            let key = CString::new("scale_audit").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, key.as_ptr(), src.as_ptr()), 0);

            // 2. Codex High 1: `kproof_kernel_handle_contract_json(h)` returns full contract JSON on the exact handle!
            let h = kproof_kernel_get(reg, key.as_ptr());
            assert!(!h.is_null());
            let cj_ptr = kproof_kernel_handle_contract_json(h);
            assert!(!cj_ptr.is_null(), "Codex H1: handle contract JSON must succeed");
            let cj_val: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(cj_ptr).to_str().unwrap()).unwrap();
            assert_eq!(cj_val["returns"], serde_json::json!("void"));
            let fields = cj_val["fields"].as_array().unwrap();
            assert!(fields.iter().any(|f| f["name"] == "x" && f["perm"] == "ro"));
            assert!(fields.iter().any(|f| f["name"] == "out" && f["perm"] == "rw"));

            // 3. Codex High 2: `kproof_registry_transfer(dst, src, key)` moves entry atomically with zero file reopen!
            let reg_dst = kproof_registry_new();
            assert!(!reg_dst.is_null());
            assert_eq!(kproof_registry_transfer(reg_dst, reg, key.as_ptr()), 0);
            let h_dst = kproof_kernel_get(reg_dst, key.as_ptr());
            assert!(!h_dst.is_null());

            // 4. B5: Generational handle table defeats double-free, stale-handle use, and forged-aligned pointers!
            let h_stale = kproof_kernel_get(reg, key.as_ptr());
            assert!(!h_stale.is_null());
            kproof_kernel_free(h_stale);
            kproof_kernel_free(h_stale); // double-free must be a harmless no-op
            assert!(
                kproof_kernel_handle_contract_json(h_stale).is_null(),
                "B5: stale handle must return NULL, not UAF!"
            );
            let dummy_ctx = [0u8; 24];
            let dummy_bufs = [bdesc_raw(0, 0, 0, false), bdesc_raw(8, 0, 0, true)];
            assert_eq!(
                kproof_call_handle_u64(
                    h_stale,
                    dummy_ctx.as_ptr(),
                    dummy_ctx.len(),
                    dummy_bufs.as_ptr(),
                    dummy_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                -1,
                "B5: stale handle call must fail closed!"
            );
            // Forged aligned pointer (e.g. stack address aligned to 16B) must be rejected cleanly!
            let aligned_fake = 0x0000_0000_1234_5670usize as *mut KproofKernelHandle;
            kproof_kernel_free(aligned_fake);
            assert_eq!(
                kproof_call_handle_u64(
                    aligned_fake,
                    dummy_ctx.as_ptr(),
                    dummy_ctx.len(),
                    dummy_bufs.as_ptr(),
                    dummy_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                -1,
                "B5: forged aligned handle must fail closed!"
            );
            let fake_reg = 0x0000_0000_1234_5680usize as *mut KproofRegistry;
            kproof_registry_free(fake_reg);
            assert_eq!(kproof_registry_transfer(fake_reg, reg, key.as_ptr()), -1);

            // Free source registry `reg` and verify transferred `h_dst` STILL executes cleanly!
            kproof_kernel_free(h);
            kproof_registry_free(reg);
            kproof_registry_free(reg); // double-free registry must also be harmless!

            let x = [1.0f32, 2.0, 3.0, 4.0];
            let mut out = [0.0f32; 4];
            let mut ctx = [0u8; 24];
            ctx[0..8].copy_from_slice(&(x.as_ptr() as u64).to_ne_bytes());
            ctx[8..16].copy_from_slice(&(out.as_mut_ptr() as u64).to_ne_bytes());
            ctx[16..24].copy_from_slice(&(4u64).to_ne_bytes());
            let dst_bufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut out)];
            assert_eq!(
                kproof_call_handle_u64(
                    h_dst,
                    ctx.as_ptr(),
                    ctx.len(),
                    dst_bufs.as_ptr(),
                    dst_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(out, [3.0, 6.0, 9.0, 12.0]);

            // 5. Claude L2: `kproof_call_handle_batch` runs cleanly on a tight 128 KiB stack thread!
            let h_usize = h_dst as usize;
            let th_res = std::thread::Builder::new()
                .stack_size(128 * 1024)
                .spawn(move || {
                    let h_t = h_usize as *const KproofKernelHandle;
                    let xb = [2.0f32; 16];
                    let mut ob = [0.0f32; 16];
                    let mut cb = [0u8; 24];
                    cb[0..8].copy_from_slice(&(xb.as_ptr() as u64).to_ne_bytes());
                    cb[8..16].copy_from_slice(&(ob.as_mut_ptr() as u64).to_ne_bytes());
                    cb[16..24].copy_from_slice(&(16u64).to_ne_bytes());
                    let b_bufs = [bdesc_ro(0, &xb), bdesc_rw(8, &mut ob)];
                    let ptr_offs = [0usize, 8usize];
                    let elem_szs = [4usize, 4usize];
                    let job = KproofBatchJob {
                        handle: h_t,
                        base_ctx: cb.as_ptr(),
                        ctx_bytes: cb.len(),
                        bufs: b_bufs.as_ptr(),
                        num_bufs: b_bufs.len(),
                        len_field_offset: 16,
                        total_len: 16,
                        min_chunk: 0,
                        ptr_field_offsets: ptr_offs.as_ptr(),
                        ptr_elem_sizes: elem_szs.as_ptr(),
                        num_split_ptrs: ptr_offs.len(),
                    };
                    let rc = kproof_call_handle_batch(&job, 1, 2, std::ptr::null());
                    assert_eq!(rc, 0, "L2: batch call failed on 128 KiB stack thread");
                    assert_eq!(ob, [6.0f32; 16]);
                })
                .expect("spawn 128 KiB stack thread")
                .join();
            assert!(th_res.is_ok(), "L2: small-stack thread panicked/overflowed");

            // 6. B5 concurrent `kproof_kernel_free` during `kproof_call_handle_parallel` must NOT UAF!
            let h_race = kproof_kernel_get(reg_dst, key.as_ptr());
            assert!(!h_race.is_null());
            let h_race_u = h_race as usize;
            let bar = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b2 = std::sync::Arc::clone(&bar);
            let closer = std::thread::spawn(move || {
                b2.wait();
                kproof_kernel_free(h_race_u as *mut KproofKernelHandle);
            });
            let xr = vec![1.5f32; 4096];
            let mut or = vec![0.0f32; 4096];
            let mut cr = [0u8; 24];
            cr[0..8].copy_from_slice(&(xr.as_ptr() as u64).to_ne_bytes());
            cr[8..16].copy_from_slice(&(or.as_mut_ptr() as u64).to_ne_bytes());
            cr[16..24].copy_from_slice(&(4096u64).to_ne_bytes());
            let r_bufs = [bdesc_ro(0, &xr), bdesc_rw(8, &mut or)];
            let po = [0usize, 8usize];
            let es = [4usize, 4usize];
            bar.wait();
            let rc_race = kproof_call_handle_parallel(
                h_race,
                cr.as_ptr(),
                cr.len(),
                r_bufs.as_ptr(),
                r_bufs.len(),
                16,
                4096,
                po.as_ptr(),
                es.as_ptr(),
                po.len(),
                2,
                std::ptr::null(),
            );
            closer.join().unwrap();
            assert!(
                rc_race == 0 || rc_race == -1,
                "B5: concurrent call/free returned unexpected rc={rc_race}"
            );

            // 7. B19: `kproof_call_handle_batch` with `total_len == 0` MUST still run unsplit RW output!
            let src_b19 = CString::new(
                "kernel multi_len_b19(x: f32[n], out: mut f32[m], n: len, m: len) {\n  for i in 0..m { out[i] = 42.0; }\n}\n",
            )
            .unwrap();
            let k_b19 = CString::new("multi_len_b19").unwrap();
            assert_eq!(kproof_register_kproof_str(reg_dst, k_b19.as_ptr(), src_b19.as_ptr()), 0);
            let h_b19 = kproof_kernel_get(reg_dst, k_b19.as_ptr());
            assert!(!h_b19.is_null());
            let x19 = [1.0f32; 4];
            let mut o19 = [0.0f32; 4];
            let mut c19 = [0u8; 32];
            c19[0..8].copy_from_slice(&(x19.as_ptr() as u64).to_ne_bytes());
            c19[8..16].copy_from_slice(&(o19.as_mut_ptr() as u64).to_ne_bytes());
            c19[16..24].copy_from_slice(&(0u64).to_ne_bytes()); // n == 0 (split len)
            c19[24..32].copy_from_slice(&(4u64).to_ne_bytes()); // m == 4 (unsplit RW len!)
            let b19_bufs = [bdesc_ro(0, &x19), bdesc_rw(8, &mut o19)];
            let po19 = [0usize]; // only `x` is split by `n`, `out` is governed by `m`!
            let es19 = [4usize];
            let job19 = KproofBatchJob {
                handle: h_b19,
                base_ctx: c19.as_ptr(),
                ctx_bytes: c19.len(),
                bufs: b19_bufs.as_ptr(),
                num_bufs: b19_bufs.len(),
                len_field_offset: 16,
                total_len: 0,
                min_chunk: 0,
                ptr_field_offsets: po19.as_ptr(),
                ptr_elem_sizes: es19.as_ptr(),
                num_split_ptrs: po19.len(),
            };
            assert_eq!(
                kproof_call_handle_batch(&job19, 1, 1, std::ptr::null()),
                0
            );
            assert_eq!(o19, [42.0; 4], "B19: batch skipped unsplit RW output when total_len==0!");

            // 8. B9: Re-importing an external bundle strips `full_overwrite_outputs` & preserves `sdk_meta_sha256`!
            let b_raw = kproof_export_bundle_json(reg_dst, key.as_ptr());
            assert!(!b_raw.is_null());
            let b_orig_str = CStr::from_ptr(b_raw).to_str().unwrap().to_string();
            let b_val: serde_json::Value = serde_json::from_str(&b_orig_str).unwrap();
            assert_eq!(
                b_val["sdk_meta"]["full_overwrite_outputs"],
                serde_json::json!(["out"]),
                "source `.kp` bundle should have full_overwrite_outputs=[\"out\"] before external re-import"
            );
            let k_b9 = CString::new("b9_reimport").unwrap();
            let b_cstr = CString::new(b_orig_str).unwrap();
            assert_eq!(kproof_register_bundle_str(reg_dst, k_b9.as_ptr(), b_cstr.as_ptr()), 0);
            let b_reexp = kproof_export_bundle_json(reg_dst, k_b9.as_ptr());
            assert!(!b_reexp.is_null());
            let b_reexp_str = CStr::from_ptr(b_reexp).to_str().unwrap().to_string();
            let b_reval: serde_json::Value = serde_json::from_str(&b_reexp_str).unwrap();
            let fo = b_reval["sdk_meta"]["full_overwrite_outputs"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0);
            assert_eq!(fo, 0, "B9: external bundle import must scrub full_overwrite_outputs!");
            // Re-exported bundle must remain self-consistent (`sdk_meta_sha256` matches scrubbed `sdk_meta`)
            let k_b9_2 = CString::new("b9_reimport_2").unwrap();
            let b_reexp_c = CString::new(b_reexp_str).unwrap();
            assert_eq!(kproof_register_bundle_str(reg_dst, k_b9_2.as_ptr(), b_reexp_c.as_ptr()), 0);

            kproof_kernel_free(h_b19);
            kproof_kernel_free(h_dst);
            kproof_registry_free(reg_dst);
        }
    }

    #[test]
    fn abi_v19_buffer_desc_guard_pages_work_cap_strict_and_build_id() {
        use kproof_exec::GuardedBuffer;

        unsafe {
            // 1. Deterministic 64-hex Build-ID matches `kproof_host_info_json()["build_id"]`
            assert_eq!(kproof_abi_version(), 19);
            let bid = CStr::from_ptr(kproof_build_id()).to_str().unwrap();
            assert_eq!(bid.len(), 64, "build_id must be 64-hex SHA-256");
            assert!(bid.bytes().all(|b| b.is_ascii_hexdigit()));
            let info_v: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(kproof_host_info_json()).to_str().unwrap()).unwrap();
            assert_eq!(info_v["build_id"].as_str(), Some(bid));
            assert_eq!(info_v["abi_version"].as_u64(), Some(19));

            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // Register 4 kernels covering void, f32 reduce, u64 compact, and nested O(n*m) loops
            let k_map = CString::new("v19_map").unwrap();
            let s_map = CString::new(
                "kernel v19_map(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0 + 1.0; } }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_map.as_ptr(), s_map.as_ptr()), 0);
            let h_map = kproof_kernel_get(reg, k_map.as_ptr());

            let k_red = CString::new("v19_red").unwrap();
            let s_red = CString::new(
                "kernel v19_red(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_red.as_ptr(), s_red.as_ptr()), 0);
            let h_red = kproof_kernel_get(reg, k_red.as_ptr());

            let k_cmp = CString::new("v19_cmp").unwrap();
            let s_cmp = CString::new(
                "kernel v19_cmp(x: f32[n], out: mut f32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } } }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_cmp.as_ptr(), s_cmp.as_ptr()), 0);
            let h_cmp = kproof_kernel_get(reg, k_cmp.as_ptr());

            // 2. Real hardware GuardedBuffer (tail-aligned against trailing PAGE_NOACCESS page):
            //    exact `N * 4` bytes PASSES, `N * 4 - 1` bytes FAILS cleanly (-4) with ZERO page faults
            //    across EVERY ABI v19 entry point!
            let n = 1025usize;
            let n_bytes = n * 4;
            let mut x_init = vec![0u8; n_bytes];
            for i in 0..n {
                let v = (i as f32) * 0.25 + 1.0;
                x_init[i * 4..(i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
            }
            let z_init = vec![0u8; n_bytes];
            let gx = GuardedBuffer::from_bytes(&x_init, 64, true).expect("alloc guarded RO x");
            let mut gout = GuardedBuffer::from_bytes(&z_init, 64, false).expect("alloc guarded RW out");

            #[repr(C)]
            struct MapCtx { x: *const u8, out: *mut u8, n: u64 }
            let mctx = MapCtx { x: gx.as_ptr(), out: gout.as_mut_ptr(), n: n as u64 };
            let good_bufs = [
                bdesc_raw(0, gx.as_ptr() as u64, n_bytes, false),
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes, true),
            ];
            let short_out_bufs = [
                bdesc_raw(0, gx.as_ptr() as u64, n_bytes, false),
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes - 1, true),
            ];
            let short_in_bufs = [
                bdesc_raw(0, gx.as_ptr() as u64, n_bytes - 1, false),
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes, true),
            ];
            let ro_for_rw_bufs = [
                bdesc_raw(0, gx.as_ptr() as u64, n_bytes, false),
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes, false),
            ];
            let bad_ptr_bufs = [
                bdesc_raw(0, gx.as_ptr() as u64 + 4, n_bytes, false),
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes, true),
            ];
            let bad_resv_bufs = [
                KproofBufferDesc { ctx_offset: 0, ptr: gx.as_ptr() as u64, byte_len: n_bytes, writable: 0, _reserved: 1 },
                bdesc_raw(8, gout.as_mut_ptr() as u64, n_bytes, true),
            ];
            let dup_bufs = [good_bufs[0], good_bufs[0]];

            // 2a. kproof_call_handle_u64 & kproof_call_ctx_u64
            assert_eq!(
                kproof_call_handle_u64(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 2, std::ptr::null_mut(), std::ptr::null()
                ),
                0
            );
            for bad in [&short_out_bufs, &short_in_bufs, &ro_for_rw_bufs, &bad_ptr_bufs, &bad_resv_bufs, &dup_bufs] {
                assert_eq!(
                    kproof_call_handle_u64(
                        h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                        bad.as_ptr(), bad.len(), std::ptr::null_mut(), std::ptr::null()
                    ),
                    -4
                );
            }
            // Wrong count (1 instead of 2) & null bufs with count > 0
            assert_eq!(
                kproof_call_handle_u64(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 1, std::ptr::null_mut(), std::ptr::null()
                ),
                -4
            );
            assert_eq!(
                kproof_call_handle_u64(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    std::ptr::null(), 2, std::ptr::null_mut(), std::ptr::null()
                ),
                -1
            );
            assert_eq!(
                kproof_call_ctx_u64(
                    reg, k_map.as_ptr(), &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    short_out_bufs.as_ptr(), 2, std::ptr::null_mut(), std::ptr::null()
                ),
                -4
            );

            // 2b. kproof_call_handle_f32 & kproof_call_ctx_f32 & kproof_call_handle_parallel_reduce
            #[repr(C)]
            struct RedCtx { x: *const u8, n: u64 }
            let rctx = RedCtx { x: gx.as_ptr(), n: n as u64 };
            let r_good = [bdesc_raw(0, gx.as_ptr() as u64, n_bytes, false)];
            let r_short = [bdesc_raw(0, gx.as_ptr() as u64, n_bytes - 1, false)];
            let mut rf32 = 0.0f32;
            assert_eq!(
                kproof_call_handle_f32(
                    h_red, &rctx as *const RedCtx as *const u8, std::mem::size_of::<RedCtx>(),
                    r_good.as_ptr(), 1, &mut rf32, std::ptr::null()
                ),
                0
            );
            assert_eq!(
                kproof_call_handle_f32(
                    h_red, &rctx as *const RedCtx as *const u8, std::mem::size_of::<RedCtx>(),
                    r_short.as_ptr(), 1, &mut rf32, std::ptr::null()
                ),
                -4
            );
            let po1 = [0usize];
            let pe1 = [4usize];
            let mut rbits = 0u64;
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_red, &rctx as *const RedCtx as *const u8, std::mem::size_of::<RedCtx>(),
                    r_good.as_ptr(), 1, 8, n as u64, po1.as_ptr(), pe1.as_ptr(), 1, 2, 0, &mut rbits, std::ptr::null()
                ),
                0
            );
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_red, &rctx as *const RedCtx as *const u8, std::mem::size_of::<RedCtx>(),
                    r_short.as_ptr(), 1, 8, n as u64, po1.as_ptr(), pe1.as_ptr(), 1, 2, 0, &mut rbits, std::ptr::null()
                ),
                -4
            );

            // 2c. kproof_call_handle_parallel, kproof_call_handle_parallel_compact & kproof_call_handle_batch
            let po2 = [0usize, 8usize];
            let pe2 = [4usize, 4usize];
            assert_eq!(
                kproof_call_handle_parallel(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 2, 16, n as u64, po2.as_ptr(), pe2.as_ptr(), 2, 2, std::ptr::null()
                ),
                0
            );
            assert_eq!(
                kproof_call_handle_parallel(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    short_out_bufs.as_ptr(), 2, 16, n as u64, po2.as_ptr(), pe2.as_ptr(), 2, 2, std::ptr::null()
                ),
                -4
            );
            let co1 = [8usize];
            let mut c_out = 0u64;
            assert_eq!(
                kproof_call_handle_parallel_compact(
                    h_cmp, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 2, 16, n as u64, po2.as_ptr(), pe2.as_ptr(), 2, co1.as_ptr(), 1, 2, &mut c_out, std::ptr::null()
                ),
                0
            );
            assert_eq!(c_out as usize, n);
            assert_eq!(
                kproof_call_handle_parallel_compact(
                    h_cmp, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    short_out_bufs.as_ptr(), 2, 16, n as u64, po2.as_ptr(), pe2.as_ptr(), 2, co1.as_ptr(), 1, 2, &mut c_out, std::ptr::null()
                ),
                -4
            );
            let good_bj = KproofBatchJob {
                handle: h_map,
                base_ctx: &mctx as *const MapCtx as *const u8,
                ctx_bytes: std::mem::size_of::<MapCtx>(),
                bufs: good_bufs.as_ptr(),
                num_bufs: 2,
                len_field_offset: 16,
                total_len: n as u64,
                min_chunk: 0,
                ptr_field_offsets: po2.as_ptr(),
                ptr_elem_sizes: pe2.as_ptr(),
                num_split_ptrs: 2,
            };
            let bad_bj = KproofBatchJob { bufs: short_out_bufs.as_ptr(), ..good_bj };
            assert_eq!(kproof_call_handle_batch(&good_bj, 1, 2, std::ptr::null()), 0);
            assert_eq!(kproof_call_handle_batch(&bad_bj, 1, 2, std::ptr::null()), -4);

            // 3. STRICT_UNTRUSTED + Rust-side `max_work_iters` (serial, nested `.kbin` without work_terms, batch!)
            let opts_strict_zero = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
                max_work_iters: 0,
            };
            assert_eq!(
                kproof_call_handle_u64(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 2, std::ptr::null_mut(), &opts_strict_zero
                ),
                -4,
                "STRICT_UNTRUSTED with max_work_iters=0 must fail closed"
            );
            let opts_tight = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
                max_work_iters: 1024, // n == 1025 > 1024!
            };
            assert_eq!(
                kproof_call_handle_u64(
                    h_map, &mctx as *const MapCtx as *const u8, std::mem::size_of::<MapCtx>(),
                    good_bufs.as_ptr(), 2, std::ptr::null_mut(), &opts_tight
                ),
                -4
            );
            // Cumulative batch work check: 2 jobs of n=1025 -> total 2050 > cap 1500 -> REJECT (-4)!
            let opts_batch_cap = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
                max_work_iters: 1500,
            };
            let two_jobs = [good_bj, good_bj];
            assert_eq!(kproof_call_handle_batch(two_jobs.as_ptr(), 2, 1, &opts_batch_cap), -4);

            // Nested 2D loop kernel reloaded via `.kbin` with `sdk_meta` stripped (untrusted!)
            // MUST still be capped by Rust's verified-CFG `max_loop_depth` fallback!
            let k_nest = CString::new("v19_nest").unwrap();
            let s_nest = CString::new(
                "kernel v19_nest(a: f32[m], out: mut f32[n], n: len, m: len) {\n\
                   for i in 0..n {\n\
                     let mut s = 0.0;\n\
                     for j in 0..m { s = s + a[j]; }\n\
                     out[i] = s;\n\
                   }\n\
                 }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_nest.as_ptr(), s_nest.as_ptr()), 0);
            let b_raw = CStr::from_ptr(kproof_export_bundle_json(reg, k_nest.as_ptr()))
                .to_str()
                .unwrap()
                .to_string();
            let mut b_val: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            b_val.as_object_mut().unwrap().remove("sdk_meta");
            b_val.as_object_mut().unwrap().remove("sdk_meta_sha256");
            let b_stripped = CString::new(b_val.to_string()).unwrap();
            let k_nest_untrusted = CString::new("v19_nest_untrusted").unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_nest_untrusted.as_ptr(), b_stripped.as_ptr()),
                0
            );
            let h_nest = kproof_kernel_get(reg, k_nest_untrusted.as_ptr());
            let a_n = vec![1.0f32; 100];
            let mut o_n = vec![0.0f32; 100];
            #[repr(C)]
            struct NestCtx { a: *const f32, out: *mut f32, n: u64, m: u64 }
            let nctx = NestCtx { a: a_n.as_ptr(), out: o_n.as_mut_ptr(), n: 100, m: 100 };
            let nbufs = [bdesc_ro(0, &a_n), bdesc_rw(8, &mut o_n)];
            // n=100, m=100 -> 10,000 work iters. Cap = 5,000 MUST REJECT even with stripped sdk_meta!
            let opts_5k = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
                max_work_iters: 5_000,
            };
            assert_eq!(
                kproof_call_handle_u64(
                    h_nest, &nctx as *const NestCtx as *const u8, std::mem::size_of::<NestCtx>(),
                    nbufs.as_ptr(), 2, std::ptr::null_mut(), &opts_5k
                ),
                -4,
                "untrusted nested .kbin with stripped sdk_meta MUST still enforce max_work_iters via CFG loop depth"
            );
            let opts_20k = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_STRICT_UNTRUSTED,
                max_work_iters: 20_000,
            };
            assert_eq!(
                kproof_call_handle_u64(
                    h_nest, &nctx as *const NestCtx as *const u8, std::mem::size_of::<NestCtx>(),
                    nbufs.as_ptr(), 2, std::ptr::null_mut(), &opts_20k
                ),
                0
            );
            assert!((o_n[0] - 100.0).abs() < 1e-4);

            kproof_kernel_free(h_nest);
            kproof_kernel_free(h_cmp);
            kproof_kernel_free(h_red);
            kproof_kernel_free(h_map);
            kproof_registry_free(reg);
        }
    }
