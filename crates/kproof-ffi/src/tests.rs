#![allow(unused_imports)]
    use super::*;
    use std::ffi::CString;
    use std::path::Path;

    #[inline]
    pub(super) fn bdesc_ro<T>(ctx_offset: usize, slice: &[T]) -> KproofBufferDesc {
        KproofBufferDesc {
            ctx_offset,
            ptr: slice.as_ptr() as u64,
            byte_len: std::mem::size_of_val(slice),
            writable: 0,
            _reserved: 0,
        }
    }

    #[inline]
    pub(super) fn bdesc_rw<T>(ctx_offset: usize, slice: &mut [T]) -> KproofBufferDesc {
        KproofBufferDesc {
            ctx_offset,
            ptr: slice.as_mut_ptr() as u64,
            byte_len: std::mem::size_of_val(slice),
            writable: 1,
            _reserved: 0,
        }
    }

    #[inline]
    pub(super) fn bdesc_raw(ctx_offset: usize, ptr: u64, byte_len: usize, writable: bool) -> KproofBufferDesc {
        KproofBufferDesc {
            ctx_offset,
            ptr,
            byte_len,
            writable: u32::from(writable),
            _reserved: 0,
        }
    }

    #[test]
    fn ffi_c_abi_verifies_and_executes_sum_u32_and_cloth_water() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1, 2, 2b: AVX-512-specific `.kasm` files via C ABI (run on AVX-512 hosts; AVX2/dual-tier tests below run everywhere)
            if kproof_exec::host_supports(CpuFeature::Avx512F) {
                let key_sum = CString::new("sum").unwrap();
                let path_sum = CString::new(
                    root.join("examples/kernels/sum_u32_avx512_4acc.kasm")
                        .to_str()
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(kproof_register_kasm_file(reg, key_sum.as_ptr(), path_sum.as_ptr()), 0);
                let data: Vec<u32> = (1..=100).collect();
                let mut total = 0u64;
                assert_eq!(
                    kproof_call_sum_u32(reg, key_sum.as_ptr(), data.as_ptr(), data.len(), &mut total),
                    0
                );
                assert_eq!(total, 5050);

                // 2. Register & invoke cloth_water_interact_avx512.kasm via C ABI
                let key_cw = CString::new("cw").unwrap();
                let path_cw = CString::new(
                    root.join("examples/kernels/cloth_water_interact_avx512.kasm")
                        .to_str()
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(kproof_register_kasm_file(reg, key_cw.as_ptr(), path_cw.as_ptr()), 0);
                let mut pos_y = vec![0.1f32; 20];
                let mut vel_y = vec![-0.2f32; 20];
                let water_h = [0.6f32; 20];
                let terrain_h = [-1.0f32; 20];
                let vert_ids: Vec<u32> = (0..20).collect();
                let mut out_splash = vec![0u32; 20];
                let mut splash_cnt = 0usize;
                assert_eq!(
                    kproof_call_cloth_water(
                        reg,
                        key_cw.as_ptr(),
                        pos_y.as_mut_ptr(),
                        vel_y.as_mut_ptr(),
                        water_h.as_ptr(),
                        terrain_h.as_ptr(),
                        vert_ids.as_ptr(),
                        out_splash.as_mut_ptr(),
                        20,
                        -0.1,
                        0.016,
                        0.2,
                        0.1,
                        0.05,
                        &mut splash_cnt,
                    ),
                    0
                );
                assert_eq!(splash_cnt, 20);
                assert_eq!(&out_splash[..20], &vert_ids[..]);

                // 2b. Generic kproof_call_ctx_u64 trampoline on cloth_hinge_avx512.kasm
                let key_hinge = CString::new("hinge").unwrap();
                let path_hinge = CString::new(
                    root.join("examples/kernels/cloth_hinge_avx512.kasm")
                        .to_str()
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(
                    kproof_register_kasm_file(reg, key_hinge.as_ptr(), path_hinge.as_ptr()),
                    0
                );
                let mut pos = vec![0.0f32; 192];
                let mut par = vec![0.0f32; 96];
                pos[48] = 1.0;
                pos[96] = 0.5;
                pos[112] = 1.0;
                pos[144] = 0.5;
                pos[160] = -1.0;
                pos[176] = 0.4;
                par[0] = 1.0;
                par[16] = 1.0;
                par[32] = 1.0;
                par[48] = 1.0;
                par[80] = 0.1;
                #[repr(C)]
                struct RawHingeCtx {
                    pos: *mut f32,
                    pos_len: u64,
                    par: *const f32,
                    par_len: u64,
                    bend_over: f32,
                    _pad: f32,
                }
                let ctx = RawHingeCtx {
                    pos: pos.as_mut_ptr(),
                    pos_len: pos.len() as u64,
                    par: par.as_ptr(),
                    par_len: par.len() as u64,
                    bend_over: 10.0,
                    _pad: 0.0,
                };
                let hbufs = [bdesc_rw(0, &mut pos), bdesc_ro(16, &par)];
                assert_eq!(
                    kproof_call_ctx_u64(
                        reg,
                        key_hinge.as_ptr(),
                        &ctx as *const RawHingeCtx as *const u8,
                        std::mem::size_of::<RawHingeCtx>(),
                        hbufs.as_ptr(),
                        hbufs.len(),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    ),
                    0
                );
                assert!(pos[176] < 0.4 && pos[176].is_finite());
            }

            // 3. Reject invalid/malicious KASM string through C ABI cleanly
            let bad_key = CString::new("bad").unwrap();
            let bad_src = CString::new("kernel bad\nabi portable\nreturns u64\nentry:\n  prefetcht0 [tmp0]\n  xor0 ret0\n  ret\n").unwrap();
            assert_ne!(kproof_register_kasm_str(reg, bad_key.as_ptr(), bad_src.as_ptr()), 0);
            let err_c = CStr::from_ptr(kproof_last_error()).to_string_lossy();
            assert!(!err_c.is_empty());

            // 4. Register `.kp` micro-kernel DSL string + introspect contract JSON + execute!
            let info_s = CStr::from_ptr(kproof_host_info_json()).to_string_lossy().into_owned();
            assert!(info_s.contains("policy_version") && info_s.contains("avx2"));

            let kproof_src = CString::new(
                "kernel saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i] } }"
            ).unwrap();
            let k_sax = CString::new("saxpy").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_sax.as_ptr(), kproof_src.as_ptr()), 0);
            let cj = CStr::from_ptr(kproof_kernel_contract_json(reg, k_sax.as_ptr()))
                .to_string_lossy()
                .into_owned();
            assert!(cj.contains("\"name\":\"saxpy_") && cj.contains("\"ctx_bytes\":32"));
            let x = [2.0f32; 19];
            let mut y = vec![1.0f32; 19];
            #[repr(C)]
            struct SaxpyCtx {
                x: *const f32,
                y: *mut f32,
                n: u64,
                a: f32,
                _pad: f32,
            }
            let sctx = SaxpyCtx { x: x.as_ptr(), y: y.as_mut_ptr(), n: 19, a: 3.5, _pad: 0.0 };
            let sbufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut y)];
            assert_eq!(
                kproof_call_ctx_u64(
                    reg,
                    k_sax.as_ptr(),
                    &sctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    sbufs.as_ptr(),
                    sbufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            for &val in &y {
                assert!((val - 8.0).abs() < 1e-5, "got {val}");
            }

            // 5. Native Rust `kproof_call_ctx_parallel` on 10,003 elements across multiple workers!
            let np = 10_003usize;
            let xp: Vec<f32> = (0..np).map(|i| (i % 17) as f32).collect();
            let mut yp = vec![1.5f32; np];
            let pctx = SaxpyCtx { x: xp.as_ptr(), y: yp.as_mut_ptr(), n: np as u64, a: 2.0, _pad: 0.0 };
            let pbufs = [bdesc_ro(0, &xp), bdesc_rw(8, &mut yp)];
            let poffs = [0usize, 8usize];
            let pesz = [4usize, 4usize];
            assert_eq!(
                kproof_call_ctx_parallel(
                    reg,
                    k_sax.as_ptr(),
                    &pctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    pbufs.as_ptr(),
                    pbufs.len(),
                    16, // offset of `n`
                    np as u64,
                    poffs.as_ptr(),
                    pesz.as_ptr(),
                    2,
                    4,
                    std::ptr::null(),
                ),
                0
            );
            for i in 0..np {
                let want = 2.0 * xp[i] + 1.5;
                assert!((yp[i] - want).abs() < 1e-5, "parallel i={i}: got={} want={want}", yp[i]);
            }
            // Reject bad elem_size in `kproof_call_ctx_parallel`
            let bad_esz = [8usize, 4usize];
            assert_ne!(
                kproof_call_ctx_parallel(
                    reg,
                    k_sax.as_ptr(),
                    &pctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    pbufs.as_ptr(),
                    pbufs.len(),
                    16,
                    np as u64,
                    poffs.as_ptr(),
                    bad_esz.as_ptr(),
                    2,
                    4,
                    std::ptr::null(),
                ),
                0
            );

            // 7. Deep Security Audit FFI regressions:
            // 7a. `kproof_call_ctx_parallel` rejects omitting a ReadWrite pointer (prevents data race!)
            let only_x_off = [0usize];
            let only_x_esz = [4usize];
            assert_ne!(
                kproof_call_ctx_parallel(
                    reg,
                    k_sax.as_ptr(),
                    &pctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    pbufs.as_ptr(),
                    pbufs.len(),
                    16,
                    np as u64,
                    only_x_off.as_ptr(),
                    only_x_esz.as_ptr(),
                    1,
                    4,
                    std::ptr::null(),
                ),
                0,
                "must reject omitting ReadWrite buffer in parallel dispatch"
            );
            // 7b. `kproof_call_ctx_parallel` rejects duplicate ptr offsets
            let dup_offs = [8usize, 8usize];
            assert_ne!(
                kproof_call_ctx_parallel(
                    reg,
                    k_sax.as_ptr(),
                    &pctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    pbufs.as_ptr(),
                    pbufs.len(),
                    16,
                    np as u64,
                    dup_offs.as_ptr(),
                    pesz.as_ptr(),
                    2,
                    4,
                    std::ptr::null(),
                ),
                0,
                "must reject duplicate ptr_field_offsets"
            );
            // 7d. `kproof_call_ctx_f32` rejects void kernel
            let mut dummy_f32 = 0.0f32;
            assert_ne!(
                kproof_call_ctx_f32(
                    reg,
                    k_sax.as_ptr(),
                    &sctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    sbufs.as_ptr(),
                    sbufs.len(),
                    &mut dummy_f32,
                    std::ptr::null(),
                ),
                0,
                "kproof_call_ctx_f32 must reject void kernel"
            );
            // 7e. `kproof_call_ctx_u64` rejects null pointer when len > 0
            let null_ctx = SaxpyCtx { x: std::ptr::null(), y: y.as_mut_ptr(), n: 19, a: 1.0, _pad: 0.0 };
            let null_bufs = [bdesc_raw(0, 0, 19 * 4, false), bdesc_rw(8, &mut y)];
            assert_ne!(
                kproof_call_ctx_u64(
                    reg,
                    k_sax.as_ptr(),
                    &null_ctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    null_bufs.as_ptr(),
                    null_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0,
                "kproof_call_ctx_u64 must reject null pointer with non-zero len"
            );
            // 7f. `kproof_call_ctx_u64` rejects aliased disjoint buffers (x == y)
            let alias_ctx = SaxpyCtx { x: y.as_ptr(), y: y.as_mut_ptr(), n: 19, a: 1.0, _pad: 0.0 };
            let alias_bufs = [
                bdesc_raw(0, y.as_ptr() as u64, 19 * 4, false),
                bdesc_rw(8, &mut y),
            ];
            assert_ne!(
                kproof_call_ctx_u64(
                    reg,
                    k_sax.as_ptr(),
                    &alias_ctx as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    alias_bufs.as_ptr(),
                    alias_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0,
                "kproof_call_ctx_u64 must reject aliased disjoint regions"
            );
            // 7g. `kproof_call_ctx_parallel` enforces `min_u64` on trailing chunks (falls back safely!)
            let min_kasm = CString::new(
                "kernel min16_copy\nabi portable\nfeatures avx2\nreturns void\n\
                 region src ro elem=4 len=n\nregion dst rw elem=4 len=n disjoint=src\n\
                 param ctx ctx {\n  +0 src ptr(src)\n  +8 dst ptr(dst)\n  +16 n u64(16..=1048576)\n}\n\
                 entry:\n  ld64 tmp0, [arg0 + 0]\n  ld64 tmp1, [arg0 + 8]\n  ld64 arg1, [arg0 + 16]\n  xor0 arg2\n\
                 hdr:\n  @inv reg tmp0 = ptr(src, 0)\n  @inv reg tmp1 = ptr(dst, 0)\n  @inv reg arg1 = eq(n)\n  @inv reg arg2 = scalar\n  @inv fact arg2 <= n\n  @inv var n - arg2\n  cmp arg2, arg1\n  jae done\n  ld32 ret0, [tmp0 + arg2*4]\n  st32 [tmp1 + arg2*4], ret0\n  add arg2, 1\n  jmp hdr\n\
                 done:\n  ret\n"
            ).unwrap();
            let k_min16 = CString::new("min16").unwrap();
            assert_eq!(kproof_register_kasm_str(reg, k_min16.as_ptr(), min_kasm.as_ptr()), 0);
            // 70 elements with 2 workers -> chunk=64 leaves trailing chunk len=6 < min_u64(16)!
            // Parallel dispatcher must automatically step down to 1 worker and succeed safely.
            let msrc: Vec<f32> = (0..70).map(|i| i as f32).collect();
            let mut mdst = vec![0.0f32; 70];
            #[repr(C)]
            struct Min16Ctx { src: *const f32, dst: *mut f32, n: u64 }
            let mctx = Min16Ctx { src: msrc.as_ptr(), dst: mdst.as_mut_ptr(), n: 70 };
            let mbufs = [bdesc_ro(0, &msrc), bdesc_rw(8, &mut mdst)];
            assert_eq!(
                kproof_call_ctx_parallel(
                    reg,
                    k_min16.as_ptr(),
                    &mctx as *const Min16Ctx as *const u8,
                    std::mem::size_of::<Min16Ctx>(),
                    mbufs.as_ptr(),
                    mbufs.len(),
                    16,
                    70,
                    poffs.as_ptr(),
                    pesz.as_ptr(),
                    2,
                    2,
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(mdst, msrc);

            // 8. Direct `KproofKernelHandle` API: zero-lock dispatch, survives `kproof_registry_free`,
            //    plus verified `f64` SIMD and `u8` byte-SIMD kernels!
            let kh = kproof_kernel_get(reg, k_sax.as_ptr());
            assert!(!kh.is_null(), "kproof_kernel_get failed: {:?}", CStr::from_ptr(kproof_last_error()));

            // Verify f64 AVX2/AVX-512 kernel through FFI handle
            let f64_kasm = CString::new(
                "kernel f64_fma\nabi portable\nfeatures avx2, fma\nreturns void\n\
                 region a ro elem=8 len=n\nregion b ro elem=8 len=n\nregion dst rw elem=8 len=n disjoint=a,b\n\
                 param ctx ctx {\n  +0 a ptr(a)\n  +8 b ptr(b)\n  +16 dst ptr(dst)\n  +24 n u64(0..=1048576)\n}\n\
                 entry:\n  ld64 tmp0, [arg0 + 0]\n  ld64 tmp1, [arg0 + 8]\n  ld64 arg2, [arg0 + 16]\n  ld64 arg1, [arg0 + 24]\n  xor0 ret0\n\
                 vloop:\n  @inv reg tmp0 = ptr(a, 0)\n  @inv reg tmp1 = ptr(b, 0)\n  @inv reg arg2 = ptr(dst, 0)\n  @inv reg arg1 = eq(n)\n  @inv reg ret0 = scalar\n  @inv fact ret0 <= n\n  @inv var n - ret0\n\
                   lea arg3, [ret0 + 4]\n  cmp arg3, arg1\n  ja tail\n\
                   vmovupd ymm0, [tmp0 + ret0*8]\n  vmovupd ymm1, [tmp1 + ret0*8]\n  vaddpd ymm0, ymm0, ymm1\n  vmovupd [arg2 + ret0*8], ymm0\n\
                   add ret0, 4\n  jmp vloop\n\
                 tail:\n  @inv reg tmp0 = ptr(a, 0)\n  @inv reg tmp1 = ptr(b, 0)\n  @inv reg arg2 = ptr(dst, 0)\n  @inv reg arg1 = eq(n)\n  @inv reg ret0 = scalar\n  @inv fact ret0 <= n\n  @inv var n - ret0\n\
                   cmp ret0, arg1\n  jae done\n\
                   vmovsd xmm0, [tmp0 + ret0*8]\n  vmovsd xmm1, [tmp1 + ret0*8]\n  vaddsd xmm0, xmm0, xmm1\n  vmovsd [arg2 + ret0*8], xmm0\n\
                   add ret0, 1\n  jmp tail\n\
                 done:\n  vzeroupper\n  ret\n"
            ).unwrap();
            let k_f64 = CString::new("f64_fma").unwrap();
            assert_eq!(kproof_register_kasm_str(reg, k_f64.as_ptr(), f64_kasm.as_ptr()), 0, "f64 register err: {:?}", CStr::from_ptr(kproof_last_error()));
            let kh_f64 = kproof_kernel_get(reg, k_f64.as_ptr());
            assert!(!kh_f64.is_null());
            let da: Vec<f64> = (0..11).map(|i| 16_777_216.0 + i as f64 * 0.25).collect();
            let db: Vec<f64> = (0..11).map(|i| 0.125 * i as f64).collect();
            let mut dc = vec![0.0f64; 11];
            #[repr(C)]
            struct F64Ctx { a: *const f64, b: *const f64, dst: *mut f64, n: u64 }
            let f64ctx = F64Ctx { a: da.as_ptr(), b: db.as_ptr(), dst: dc.as_mut_ptr(), n: 11 };
            let f64bufs = [bdesc_ro(0, &da), bdesc_ro(8, &db), bdesc_rw(16, &mut dc)];
            assert_eq!(
                kproof_call_handle_u64(
                    kh_f64,
                    &f64ctx as *const F64Ctx as *const u8,
                    std::mem::size_of::<F64Ctx>(),
                    f64bufs.as_ptr(),
                    f64bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            for i in 0..11 {
                assert_eq!(dc[i], da[i] + db[i], "f64 exact precision mismatch at {i}");
            }
            kproof_kernel_free(kh_f64);

            // Free registry FIRST, then call `kh` to prove Arc refcount lifetime safety!
            kproof_registry_free(reg);

            let mut y_after = vec![10.0f32; 19];
            let sctx_after = SaxpyCtx { x: x.as_ptr(), y: y_after.as_mut_ptr(), n: 19, a: 2.0, _pad: 0.0 };
            let safter_bufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut y_after)];
            assert_eq!(
                kproof_call_handle_u64(
                    kh,
                    &sctx_after as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    safter_bufs.as_ptr(),
                    safter_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            for &val in &y_after {
                assert!((val - 14.0).abs() < 1e-5, "after-registry-free handle got {val}");
            }
            // Reject null handle cleanly
            assert_ne!(
                kproof_call_handle_u64(
                    std::ptr::null(),
                    &sctx_after as *const SaxpyCtx as *const u8,
                    std::mem::size_of::<SaxpyCtx>(),
                    safter_bufs.as_ptr(),
                    safter_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            kproof_kernel_free(kh);
        }
    }

    #[test]
    fn concurrent_hot_reload_and_page_leak_soak_test() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;

        #[repr(C)]
        struct SaxpyCtx {
            x: *const f32,
            y: *mut f32,
            n: u64,
            a: f32,
            _pad: f32,
        }

        let src_v1 = CString::new(
            "kernel soak_sax(x: f32[n], y: mut f32[n], n: len, a: f32) {\n\
               for i in 0..n { y[i] = a * x[i] + y[i]; }\n\
             }\n",
        )
        .unwrap();
        let src_v2 = CString::new(
            "kernel soak_sax(x: f32[n], y: mut f32[n], n: len, a: f32) {\n\
               for i in 0..n { y[i] = y[i] + a * x[i]; }\n\
             }\n",
        )
        .unwrap();
        let kname = CString::new("soak_sax").unwrap();

        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());
            assert_eq!(kproof_register_kproof_str(reg, kname.as_ptr(), src_v1.as_ptr()), 0);

            let reg_addr = reg as usize;
            let stop = Arc::new(AtomicBool::new(false));
            let total_calls = Arc::new(AtomicUsize::new(0));

            // Spawn 8 concurrent caller threads hammering handle + by-name + parallel dispatch
            let mut workers = Vec::new();
            for tid in 0..8usize {
                let stop_c = stop.clone();
                let calls_c = total_calls.clone();
                let kn_c = kname.clone();
                workers.push(std::thread::spawn(move || {
                    let r = reg_addr as *mut KproofRegistry;
                    let n = 257 + tid * 31;
                    let x: Vec<f32> = (0..n).map(|i| (i % 17) as f32).collect();
                    let mut y = vec![1.0f32; n];
                    let h = kproof_kernel_get(r, kn_c.as_ptr());
                    assert!(!h.is_null());
                    let mut iters = 0usize;
                    while !stop_c.load(Ordering::Relaxed) || iters < 200 {
                        y.fill(1.0);
                        let ctx = SaxpyCtx {
                            x: x.as_ptr(),
                            y: y.as_mut_ptr(),
                            n: n as u64,
                            a: 3.0,
                            _pad: 0.0,
                        };
                        let wbufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut y)];
                        let rc = if iters % 3 == 0 {
                            kproof_call_handle_u64(
                                h,
                                &ctx as *const SaxpyCtx as *const u8,
                                std::mem::size_of::<SaxpyCtx>(),
                                wbufs.as_ptr(),
                                wbufs.len(),
                                std::ptr::null_mut(),
                                std::ptr::null(),
                            )
                        } else if iters % 3 == 1 {
                            kproof_call_ctx_u64(
                                r,
                                kn_c.as_ptr(),
                                &ctx as *const SaxpyCtx as *const u8,
                                std::mem::size_of::<SaxpyCtx>(),
                                wbufs.as_ptr(),
                                wbufs.len(),
                                std::ptr::null_mut(),
                                std::ptr::null(),
                            )
                        } else {
                            let poffs = [0usize, 8usize];
                            let pesz = [4usize, 4usize];
                            kproof_call_handle_parallel(
                                h,
                                &ctx as *const SaxpyCtx as *const u8,
                                std::mem::size_of::<SaxpyCtx>(),
                                wbufs.as_ptr(),
                                wbufs.len(),
                                16,
                                n as u64,
                                poffs.as_ptr(),
                                pesz.as_ptr(),
                                2,
                                2,
                                std::ptr::null(),
                            )
                        };
                        assert_eq!(rc, 0, "concurrent call failed on tid={tid} iter={iters}");
                        assert!((y[0] - 1.0).abs() < 1e-5);
                        assert!((y[1] - 4.0).abs() < 1e-5);
                        iters += 1;
                    }
                    calls_c.fetch_add(iters, Ordering::Relaxed);
                    kproof_kernel_free(h);
                }));
            }

            // Concurrently hot-reload the same kernel name 60 times while all 8 callers run!
            for r_iter in 0..60usize {
                let s = if r_iter % 2 == 0 { &src_v2 } else { &src_v1 };
                assert_eq!(kproof_register_kproof_str(reg, kname.as_ptr(), s.as_ptr()), 0);
            }
            stop.store(true, Ordering::Relaxed);
            for w in workers {
                w.join().expect("soak worker panicked");
            }
            assert!(total_calls.load(Ordering::Relaxed) >= 1600);
            kproof_registry_free(reg);

            // Page-leak soak: create, register, execute, and destroy 500 independent registries & W^X pages!
            for idx in 0..500usize {
                let r = kproof_registry_new();
                assert!(!r.is_null());
                let src = CString::new(format!(
                    "kernel soak_{idx}(x: f32[n], y: mut f32[n], n: len, a: f32) {{\n\
                       for i in 0..n {{ y[i] = a * x[i] + y[i]; }}\n\
                     }}\n"
                ))
                .unwrap();
                let nm = CString::new(format!("soak_{idx}")).unwrap();
                assert_eq!(kproof_register_kproof_str(r, nm.as_ptr(), src.as_ptr()), 0);
                let h = kproof_kernel_get(r, nm.as_ptr());
                assert!(!h.is_null());
                let x = [2.0f32; 17];
                let mut y = [5.0f32; 17];
                let ctx = SaxpyCtx { x: x.as_ptr(), y: y.as_mut_ptr(), n: 17, a: 4.0, _pad: 0.0 };
                let sbufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut y)];
                assert_eq!(
                    kproof_call_handle_u64(
                        h,
                        &ctx as *const SaxpyCtx as *const u8,
                        std::mem::size_of::<SaxpyCtx>(),
                        sbufs.as_ptr(),
                        sbufs.len(),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    ),
                    0
                );
                assert!((y[16] - 13.0).abs() < 1e-5);
                kproof_kernel_free(h);
                kproof_registry_free(r);
            }
        }
    }

    #[test]
    fn dynamic_work_stealing_micro_tiles_test() {
        let _pool_guard = POOL_CFG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        #[repr(C)]
        struct SaxpyCtx {
            x: *const f32,
            y: *mut f32,
            n: u64,
            a: f32,
            _pad: f32,
        }
        let src = CString::new(
            "kernel ws_saxpy(x: f32[n], y: mut f32[n], n: len(1..=1000000), a: f32) {\n\
               for i in 0..n { y[i] = a * x[i] + y[i]; }\n\
             }\n",
        )
        .unwrap();
        let name = CString::new("ws_saxpy").unwrap();
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());
            assert_eq!(kproof_register_kproof_str(reg, name.as_ptr(), src.as_ptr()), 0);
            let h = kproof_kernel_get(reg, name.as_ptr());
            assert!(!h.is_null());

            // Non-power-of-two large 1D array exercising ~13+ dynamic micro-tiles across all workers
            let n = 50_003usize;
            let x: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.25).collect();
            let mut y: Vec<f32> = (0..n).map(|i| (i % 31) as f32).collect();
            let expected: Vec<f32> = x.iter().zip(y.iter()).map(|(&xv, &yv)| 2.5 * xv + yv).collect();
            let ctx = SaxpyCtx {
                x: x.as_ptr(),
                y: y.as_mut_ptr(),
                n: n as u64,
                a: 2.5,
                _pad: 0.0,
            };
            let poffs = [0usize, 8usize];
            let pesz = [4usize, 4usize];
            let ws_bufs = [bdesc_ro(0, &x), bdesc_rw(8, &mut y)];
            let rc = kproof_call_handle_parallel(
                h,
                &ctx as *const SaxpyCtx as *const u8,
                std::mem::size_of::<SaxpyCtx>(),
                ws_bufs.as_ptr(),
                ws_bufs.len(),
                16,
                n as u64,
                poffs.as_ptr(),
                pesz.as_ptr(),
                2,
                0,
                std::ptr::null(),
            );
            assert_eq!(rc, 0, "dynamic work-stealing 1D failed");
            for i in 0..n {
                assert!(
                    (y[i] - expected[i]).abs() < 1e-4,
                    "1D tile mismatch at i={i}: got={} exp={}",
                    y[i],
                    expected[i]
                );
            }

            kproof_kernel_free(h);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn ffi_abi_version_and_kbin_bundles() {
        unsafe {
            assert_eq!(kproof_abi_version(), KPROOF_ABI_VERSION);
            assert!(kproof_pool_workers() >= 1);

            let reg1 = kproof_registry_new();
            let key = CString::new("scale").unwrap();
            let src = CString::new(
                "kernel scale_v14(x: f32[n], out: mut f32[n], n: len, k: f32) { for i in 0..n { out[i] = x[i] * k + 1.0 } }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg1, key.as_ptr(), src.as_ptr()), 0);

            // 1. Export portable `.kbin` bundle -> import into fresh registry -> execute bit-exact!
            let bptr = kproof_export_bundle_json(reg1, key.as_ptr());
            assert!(!bptr.is_null(), "export bundle failed: {:?}", CStr::from_ptr(kproof_last_error()));
            let bundle_str = CStr::from_ptr(bptr).to_str().unwrap().to_string();

            let reg2 = kproof_registry_new();
            let b_cstr = CString::new(bundle_str.as_str()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg2, key.as_ptr(), b_cstr.as_ptr()),
                0,
                "import bundle failed: {:?}",
                CStr::from_ptr(kproof_last_error())
            );

            // Flip 1 character in `code_hex` -> MUST be rejected by SHA-256 & TCB tamper gate!
            let mut tampered: serde_json::Value = serde_json::from_str(&bundle_str).unwrap();
            let hex_s = tampered["artifact"]["code_hex"].as_str().unwrap().to_string();
            let flipped = format!(
                "{}{}",
                if hex_s.starts_with('0') { '1' } else { '0' },
                &hex_s[1..]
            );
            tampered["artifact"]["code_hex"] = serde_json::Value::String(flipped);
            let bad_cstr = CString::new(tampered.to_string()).unwrap();
            assert_ne!(kproof_register_bundle_str(reg2, key.as_ptr(), bad_cstr.as_ptr()), 0);

            kproof_registry_free(reg1);
            kproof_registry_free(reg2);
        }
    }

    #[test]
    fn parallel_reduce_f32_f64_u64_and_safety_checks() {
        let _pool_guard = POOL_CFG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let reg = kproof_registry_new();
            let k_dot = CString::new("dot32").unwrap();
            let dot_src = CString::new(
                "kernel dot32(a: f32[n], b: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + a[i] * b[i]; } return s; }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_dot.as_ptr(), dot_src.as_ptr()), 0);
            let h_dot = kproof_kernel_get(reg, k_dot.as_ptr());

            let k_f64 = CString::new("max64").unwrap();
            let f64_src = CString::new(
                "kernel max64(x: f64[n], n: len) -> f64 { let mut m = -1.0e30; for i in 0..n { m = max(m, x[i]); } return m; }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_f64.as_ptr(), f64_src.as_ptr()), 0);
            let h_f64 = kproof_kernel_get(reg, k_f64.as_ptr());

            let n = 65_537usize;
            let a: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
            #[repr(C)]
            struct DotCtx { a: *const f32, b: *const f32, n: u64 }
            let ctx = DotCtx { a: a.as_ptr(), b: b.as_ptr(), n: n as u64 };
            let dbufs = [bdesc_ro(0, &a), bdesc_ro(8, &b)];
            let offs = [0usize, 8usize];
            let eszs = [4usize, 4usize];
            let mut out_bits = 0u64;
            let rc = kproof_call_handle_parallel_reduce(
                h_dot,
                &ctx as *const DotCtx as *const u8,
                std::mem::size_of::<DotCtx>(),
                dbufs.as_ptr(),
                dbufs.len(),
                16,
                n as u64,
                offs.as_ptr(),
                eszs.as_ptr(),
                2,
                4,
                0, // SUM_F32
                &mut out_bits,
                std::ptr::null(),
            );
            assert_eq!(rc, 0, "parallel_reduce f32 failed: {:?}", CStr::from_ptr(kproof_last_error()));
            let got_dot = f32::from_bits(out_bits as u32);
            let exp_dot: f32 = a.iter().zip(&b).map(|(x, y)| (*x as f64) * (*y as f64)).sum::<f64>() as f32;
            assert!((got_dot - exp_dot).abs() < 1e-2, "dot mismatch: {got_dot} vs {exp_dot}");

            // Empty length n=0 returns exact 0.0
            let rc0 = kproof_call_handle_parallel_reduce(
                h_dot, &ctx as *const DotCtx as *const u8, std::mem::size_of::<DotCtx>(),
                dbufs.as_ptr(), dbufs.len(),
                16, 0, offs.as_ptr(), eszs.as_ptr(), 2, 4, 0, &mut out_bits, std::ptr::null(),
            );
            assert_eq!(rc0, 0);
            assert_eq!(f32::from_bits(out_bits as u32), 0.0);

            // Wrong return kind (f64 op on f32 kernel) & invalid reduce_op > 8 MUST return -4
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_dot, &ctx as *const DotCtx as *const u8, std::mem::size_of::<DotCtx>(),
                    dbufs.as_ptr(), dbufs.len(),
                    16, n as u64, offs.as_ptr(), eszs.as_ptr(), 2, 4, 3, &mut out_bits, std::ptr::null(),
                ),
                -4
            );
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_dot, &ctx as *const DotCtx as *const u8, std::mem::size_of::<DotCtx>(),
                    dbufs.as_ptr(), dbufs.len(),
                    16, n as u64, offs.as_ptr(), eszs.as_ptr(), 2, 4, 99, &mut out_bits, std::ptr::null(),
                ),
                -4
            );

            // f64 MAX reduction across 4 workers
            let mut x64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 - 100.0).collect();
            x64[41_234] = 987654.321;
            #[repr(C)]
            struct F64Ctx { x: *const f64, n: u64 }
            let fctx = F64Ctx { x: x64.as_ptr(), n: n as u64 };
            let fbufs = [bdesc_ro(0, &x64)];
            let foffs = [0usize];
            let feszs = [8usize];
            let rc64 = kproof_call_handle_parallel_reduce(
                h_f64, &fctx as *const F64Ctx as *const u8, std::mem::size_of::<F64Ctx>(),
                fbufs.as_ptr(), fbufs.len(),
                8, n as u64, foffs.as_ptr(), feszs.as_ptr(), 1, 4, 5, // MAX_F64
                &mut out_bits, std::ptr::null(),
            );
            assert_eq!(rc64, 0);
            assert_eq!(f64::from_bits(out_bits), 987654.321);

            kproof_kernel_free(h_dot);
            kproof_kernel_free(h_f64);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn parallel_compact_and_try_lock_contention_safety_test() {
        let _pool_guard = POOL_CFG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let reg = kproof_registry_new();
            let k_cmp = CString::new("filter_cmp").unwrap();
            let cmp_src = CString::new(
                "kernel filter_cmp(x: f32[n], ids: u32[n], out: mut u32[n], n: len, thresh: f32) -> u64 { for i in 0..n { if x[i] >= thresh { emit(out, ids[i]) } } }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_cmp.as_ptr(), cmp_src.as_ptr()), 0);
            let h_cmp = kproof_kernel_get(reg, k_cmp.as_ptr());

            let n = 131_077usize; // prime length crossing AVX-512, AVX2, chunk, and scalar tails
            let x: Vec<f32> = (0..n).map(|i| ((i * 73 + 19) % 1000) as f32 / 1000.0).collect();
            let ids: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
            #[repr(C)]
            struct CmpCtx {
                x: *const f32,
                ids: *const u32,
                out: *mut u32,
                n: u64,
                thresh: f32,
                _pad: u32,
            }
            let split_offs = [0usize, 8usize, 16usize];
            let split_eszs = [4usize, 4usize, 4usize];
            let cmp_offs = [16usize];

            // Test 0%, ~10%, ~50%, and 100% selectivities — bit-exact order & count vs scalar reference!
            for &thresh in &[2.0f32, 0.90f32, 0.50f32, -1.0f32] {
                let mut out_par = vec![0xDEADBEEFu32; n];
                let ctx = CmpCtx {
                    x: x.as_ptr(),
                    ids: ids.as_ptr(),
                    out: out_par.as_mut_ptr(),
                    n: n as u64,
                    thresh,
                    _pad: 0,
                };
                let cbufs = [bdesc_ro(0, &x), bdesc_ro(8, &ids), bdesc_rw(16, &mut out_par)];
                let mut got_cnt = 0u64;
                let rc = kproof_call_handle_parallel_compact(
                    h_cmp,
                    &ctx as *const CmpCtx as *const u8,
                    std::mem::size_of::<CmpCtx>(),
                    cbufs.as_ptr(),
                    cbufs.len(),
                    24,
                    n as u64,
                    split_offs.as_ptr(),
                    split_eszs.as_ptr(),
                    3,
                    cmp_offs.as_ptr(),
                    1,
                    4,
                    &mut got_cnt,
                    std::ptr::null(),
                );
                assert_eq!(rc, 0, "parallel_compact failed at thresh={thresh}: {:?}", CStr::from_ptr(kproof_last_error()));
                let expected: Vec<u32> = x
                    .iter()
                    .zip(&ids)
                    .filter_map(|(&v, &id)| if v >= thresh { Some(id) } else { None })
                    .collect();
                assert_eq!(got_cnt as usize, expected.len(), "count mismatch at thresh={thresh}");
                assert_eq!(&out_par[..expected.len()], &expected[..], "order/element mismatch at thresh={thresh}");
            }

            // Empty n = 0 returns exact 0
            let mut out_empty = vec![0u32; 4];
            let ctx0 = CmpCtx {
                x: x.as_ptr(),
                ids: ids.as_ptr(),
                out: out_empty.as_mut_ptr(),
                n: 0,
                thresh: 0.5,
                _pad: 0,
            };
            let cbufs0 = [bdesc_ro(0, &x), bdesc_ro(8, &ids), bdesc_rw(16, &mut out_empty)];
            let mut cnt0 = 99u64;
            assert_eq!(
                kproof_call_handle_parallel_compact(
                    h_cmp, &ctx0 as *const CmpCtx as *const u8, std::mem::size_of::<CmpCtx>(),
                    cbufs0.as_ptr(), cbufs0.len(),
                    24, 0, split_offs.as_ptr(), split_eszs.as_ptr(), 3, cmp_offs.as_ptr(), 1, 4, &mut cnt0, std::ptr::null(),
                ),
                0
            );
            assert_eq!(cnt0, 0);

            // Reject ReadOnly buffer passed in compact_ptr_offsets (must return -4)
            let bad_ro_offs = [8usize]; // `ids` is ReadOnly
            let ctx_bad = CmpCtx {
                x: x.as_ptr(),
                ids: ids.as_ptr(),
                out: out_empty.as_mut_ptr(),
                n: 4,
                thresh: 0.5,
                _pad: 0,
            };
            assert_eq!(
                kproof_call_handle_parallel_compact(
                    h_cmp, &ctx_bad as *const CmpCtx as *const u8, std::mem::size_of::<CmpCtx>(),
                    cbufs0.as_ptr(), cbufs0.len(),
                    24, 4, split_offs.as_ptr(), split_eszs.as_ptr(), 3, bad_ro_offs.as_ptr(), 1, 4, &mut cnt0, std::ptr::null(),
                ),
                -4
            );

            // SEC-38: Forged/buggy `.kasm` kernel returning count = chunk_len + 100 MUST fail-closed (-4) without OOB copy!
            let k_forged = CString::new("forged_cnt").unwrap();
            let forged_kasm = CString::new(
                "kernel forged_cnt\nabi portable\nreturns u64\n\
                 region out rw elem=4 len=n\n\
                 param ctx ctx {\n  +0 out ptr(out)\n  +8 n u64(0..=1000000)\n}\n\
                 entry:\n  ld64 ret0, [arg0 + 8]\n  add ret0, 100\n  ret\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kasm_str(reg, k_forged.as_ptr(), forged_kasm.as_ptr()), 0);
            let h_forged = kproof_kernel_get(reg, k_forged.as_ptr());
            #[repr(C)]
            struct ForgedCtx { out: *mut u32, n: u64 }
            let mut fbuf = vec![0x11223344u32; 32_768];
            let fctx = ForgedCtx { out: fbuf.as_mut_ptr(), n: 32_768 };
            let f_bufs = [bdesc_rw(0, &mut fbuf)];
            let f_offs = [0usize];
            let f_eszs = [4usize];
            let rc_forged = kproof_call_handle_parallel_compact(
                h_forged,
                &fctx as *const ForgedCtx as *const u8,
                std::mem::size_of::<ForgedCtx>(),
                f_bufs.as_ptr(),
                f_bufs.len(),
                8,
                32_768,
                f_offs.as_ptr(),
                f_eszs.as_ptr(),
                1,
                f_offs.as_ptr(),
                1,
                4,
                &mut cnt0,
                std::ptr::null(),
            );
            assert_eq!(rc_forged, -4, "SEC-38: count > chunk_len MUST fail-closed with -4!");
            assert!(fbuf.iter().all(|&v| v == 0x11223344u32), "SEC-38: buffer must be untouched on fail-closed reject!");

            // Contention stress: 8 concurrent threads firing parallel_compact simultaneously via FastPool::try_lock()!
            let expected_50: Arc<Vec<u32>> = Arc::new(
                x.iter().zip(&ids).filter_map(|(&v, &id)| if v >= 0.50 { Some(id) } else { None }).collect(),
            );
            let x_arc = Arc::new(x);
            let ids_arc = Arc::new(ids);
            let h_addr = h_cmp as usize;
            let mut joins = Vec::new();
            for _t in 0..8 {
                let x_c = Arc::clone(&x_arc);
                let ids_c = Arc::clone(&ids_arc);
                let exp_c = Arc::clone(&expected_50);
                joins.push(std::thread::spawn(move || {
                    let h_ptr = h_addr as *const KproofKernelHandle;
                    let mut out_local = vec![0u32; n];
                    let ctx_l = CmpCtx {
                        x: x_c.as_ptr(),
                        ids: ids_c.as_ptr(),
                        out: out_local.as_mut_ptr(),
                        n: n as u64,
                        thresh: 0.50,
                        _pad: 0,
                    };
                    let lbufs = [bdesc_ro(0, &x_c), bdesc_ro(8, &ids_c), bdesc_rw(16, &mut out_local)];
                    let so = [0usize, 8usize, 16usize];
                    let se = [4usize, 4usize, 4usize];
                    let co = [16usize];
                    for _iter in 0..4 {
                        let mut c_out = 0u64;
                        let rc_l = kproof_call_handle_parallel_compact(
                            h_ptr,
                            &ctx_l as *const CmpCtx as *const u8,
                            std::mem::size_of::<CmpCtx>(),
                            lbufs.as_ptr(),
                            lbufs.len(),
                            24,
                            n as u64,
                            so.as_ptr(),
                            se.as_ptr(),
                            3,
                            co.as_ptr(),
                            1,
                            4,
                            &mut c_out,
                            std::ptr::null(),
                        );
                        assert_eq!(rc_l, 0);
                        assert_eq!(c_out as usize, exp_c.len());
                        assert_eq!(&out_local[..exp_c.len()], &exp_c[..]);
                    }
                }));
            }
            for j in joins {
                j.join().expect("concurrent FastPool try_lock thread panicked");
            }

            kproof_kernel_free(h_forged);
            kproof_kernel_free(h_cmp);
            kproof_registry_free(reg);
        }
    }

    pub(crate) static POOL_CFG_TEST_LOCK: Mutex<()> = Mutex::new(());
