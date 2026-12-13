#![allow(unused_imports)]
use super::*;
use super::tests::{bdesc_raw, bdesc_ro, bdesc_rw, POOL_CFG_TEST_LOCK};
use std::ffi::CString;
use std::path::Path;
    #[test]
    fn v018_ffi_security_hardening_and_pool_controls_test() {
        let _pool_guard = POOL_CFG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            assert_eq!(kproof_abi_version(), KPROOF_ABI_VERSION);

            // 1. Dynamic pool worker controls & stats JSON
            let orig_w = kproof_pool_workers();
            assert!(orig_w >= 1);
            assert_eq!(kproof_set_pool_workers(1), 1);
            assert_eq!(kproof_pool_workers(), 1);
            let reset_w = kproof_set_pool_workers(0);
            assert_eq!(reset_w, orig_w);
            let stats_raw = CStr::from_ptr(kproof_pool_stats_json()).to_str().unwrap();
            let stats: serde_json::Value = serde_json::from_str(stats_raw).unwrap();
            assert_eq!(stats["active_workers"].as_u64().unwrap() as usize, orig_w);
            assert!(stats["max_workers"].as_u64().unwrap() >= 1);
            assert!(stats.get("total_dispatches").is_some());
            assert!(stats.get("inline_fallbacks").is_some());

            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 2. Unconditional ReadWrite non-aliasing in parallel dispatch even WITHOUT `disjoint=`!
            let k_nodisj = CString::new("nodisj").unwrap();
            let nodisj_kasm = CString::new(
                "kernel nodisj\nabi portable\nreturns void\n\
                 region a rw elem=4 len=n\n\
                 region b rw elem=4 len=n\n\
                 param ctx ctx {\n  +0 a ptr(a)\n  +8 b ptr(b)\n  +16 n u64(0..=1048576)\n}\n\
                 entry:\n  ld64 tmp0, [arg0 + 0]\n  ld64 tmp1, [arg0 + 8]\n  ld64 arg1, [arg0 + 16]\n  xor0 arg2\n\
                 hdr:\n  @inv reg tmp0 = ptr(a, 0)\n  @inv reg tmp1 = ptr(b, 0)\n  @inv reg arg1 = eq(n)\n  @inv reg arg2 = scalar\n  @inv fact arg2 <= n\n  @inv var n - arg2\n\
                   cmp arg2, arg1\n  jae done\n  ld32 ret0, [tmp0 + arg2*4]\n  st32 [tmp1 + arg2*4], ret0\n  add arg2, 1\n  jmp hdr\n\
                 done:\n  ret\n",
            )
            .unwrap();
            assert_eq!(
                kproof_register_kasm_str(reg, k_nodisj.as_ptr(), nodisj_kasm.as_ptr()),
                0,
                "nodisj register err: {:?}",
                CStr::from_ptr(kproof_last_error())
            );
            let h_nodisj = kproof_kernel_get(reg, k_nodisj.as_ptr());
            assert!(!h_nodisj.is_null());
            #[repr(C)]
            struct TwoRwCtx {
                a: *mut u32,
                b: *mut u32,
                n: u64,
            }
            let mut overlap_buf = vec![1u32; 1024];
            let ov_ctx = TwoRwCtx {
                a: overlap_buf.as_mut_ptr(),
                b: overlap_buf.as_mut_ptr().add(16),
                n: 512,
            };
            let offs2 = [0usize, 8usize];
            let eszs2 = [4usize, 4usize];
            let ov_bufs = [
                bdesc_raw(0, ov_ctx.a as u64, 512 * 4, true),
                bdesc_raw(8, ov_ctx.b as u64, 512 * 4, true),
            ];
            if orig_w >= 2 {
                let rc_ov = kproof_call_handle_parallel(
                    h_nodisj,
                    &ov_ctx as *const TwoRwCtx as *const u8,
                    std::mem::size_of::<TwoRwCtx>(),
                    ov_bufs.as_ptr(),
                    ov_bufs.len(),
                    16,
                    512,
                    offs2.as_ptr(),
                    eszs2.as_ptr(),
                    2,
                    2,
                    std::ptr::null(),
                );
                assert_eq!(
                    rc_ov, -4,
                    "parallel dispatch must reject overlapping ReadWrite spans even without disjoint="
                );
            }

            // 4. KproofBundle deny_unknown_fields + sdk_meta len_param rejection + no registry clobber on failure
            let b_raw = CStr::from_ptr(kproof_export_bundle_json(reg, k_nodisj.as_ptr()))
                .to_str()
                .unwrap()
                .to_string();
            let mut unk_val: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            unk_val["evil_extra"] = serde_json::json!(123);
            let unk_cs = CString::new(unk_val.to_string()).unwrap();
            assert_eq!(kproof_register_bundle_str(reg, k_nodisj.as_ptr(), unk_cs.as_ptr()), -3);

            let mut bad_meta: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            bad_meta["sdk_meta"] = serde_json::json!({
                "f64_scalars": ["n"],
                "returns_f64": false,
                "reduce_op": null,
                "compact_ptrs": []
            });
            let bad_meta_cs = CString::new(bad_meta.to_string()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_nodisj.as_ptr(), bad_meta_cs.as_ptr()),
                -3,
                "bundle must reject sdk_meta.f64_scalars containing a len_param"
            );

            // 4b. sdk_meta.ptr_dtypes & auto_parallel_void_param validation
            let mut good_meta: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            let gm_val = serde_json::json!({
                "f64_scalars": [],
                "returns_f64": false,
                "reduce_op": null,
                "compact_ptrs": [],
                "ptr_dtypes": {"a": "u32", "b": "u32"},
                "auto_parallel_void_param": "n",
                "void_parallel_forbidden": false
            });
            let gm_parsed: SdkMeta = serde_json::from_value(gm_val.clone()).unwrap();
            good_meta["sdk_meta"] = gm_val;
            good_meta["sdk_meta_sha256"] = serde_json::json!(compute_sdk_meta_sha256(&gm_parsed).unwrap());
            let good_meta_key = CString::new("good_meta_bundle").unwrap();
            let good_meta_cs = CString::new(good_meta.to_string()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, good_meta_key.as_ptr(), good_meta_cs.as_ptr()),
                0,
                "bundle must accept valid ptr_dtypes and auto_parallel_void_param"
            );

            // Reject elem_size mismatch (`f64` on 4B region)
            let mut bad_dt: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            bad_dt["sdk_meta"] = serde_json::json!({
                "ptr_dtypes": {"a": "f64"}
            });
            let bad_dt_cs = CString::new(bad_dt.to_string()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, good_meta_key.as_ptr(), bad_dt_cs.as_ptr()),
                -3,
                "bundle must reject sdk_meta.ptr_dtypes with wrong elem_size"
            );

            // Reject contradictory auto_parallel_void_param + void_parallel_forbidden
            let mut bad_par: serde_json::Value = serde_json::from_str(&b_raw).unwrap();
            bad_par["sdk_meta"] = serde_json::json!({
                "auto_parallel_void_param": "n",
                "void_parallel_forbidden": true
            });
            let bad_par_cs = CString::new(bad_par.to_string()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, good_meta_key.as_ptr(), bad_par_cs.as_ptr()),
                -3,
                "bundle must reject conflicting auto_parallel_void_param and void_parallel_forbidden"
            );

            // 5. Legacy FFI misaligned pointer rejection (no UB in from_raw_parts!)
            let unaligned_u32 = 1usize as *const u32;
            let mut sum_out = 0u64;
            assert_eq!(
                kproof_call_sum_u32(reg, k_nodisj.as_ptr(), unaligned_u32, 4, &mut sum_out),
                -1,
                "kproof_call_sum_u32 must reject misaligned pointer before slice creation"
            );

            kproof_kernel_free(h_nodisj);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn v018_hardening_pass2_and_kasm_export_test() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. kproof_kernel_kasm_text exports retained `.kasm` after `.kp` compile (zero redundant recompile!)
            let k_copy = CString::new("copy_kp").unwrap();
            let copy_src = CString::new(
                "kernel copy_kp(x: f32[n], y: mut f32[n], n: len(0..=100000)) {\n  for i in 0..n { y[i] = x[i]; }\n}\n",
            )
            .unwrap();
            assert_eq!(
                kproof_register_kproof_str(reg, k_copy.as_ptr(), copy_src.as_ptr()),
                0,
                "copy_kp register err: {:?}",
                CStr::from_ptr(kproof_last_error())
            );
            let kasm_ptr = kproof_kernel_kasm_text(reg, k_copy.as_ptr());
            assert!(!kasm_ptr.is_null(), "kproof_kernel_kasm_text must return retained .kasm text");
            let kasm_str = CStr::from_ptr(kasm_ptr).to_str().unwrap();
            assert!(kasm_str.contains("kernel copy_kp"), "unexpected kasm text: {kasm_str}");
            let missing_k = CString::new("does_not_exist").unwrap();
            assert!(kproof_kernel_kasm_text(reg, missing_k.as_ptr()).is_null());
            assert!(kproof_kernel_kasm_text(std::ptr::null(), k_copy.as_ptr()).is_null());

            // 3. Misaligned / aliasing output pointers rejected cleanly before slice/write UB
            let h_copy = kproof_kernel_get(reg, k_copy.as_ptr());
            assert!(!h_copy.is_null());
            #[repr(C)]
            struct CopyCtx {
                x: *const f32,
                y: *mut f32,
                n: u64,
            }
            let mut ext_out = vec![0.0f32; 64];
            let mut tmp_ctx = CopyCtx {
                x: ext_out.as_ptr(),
                y: ext_out.as_mut_ptr(),
                n: 0,
            };
            let tmp_bufs = [
                bdesc_raw(0, ext_out.as_ptr() as u64, 64 * 4, false),
                bdesc_raw(8, ext_out.as_mut_ptr() as u64, 64 * 4, true),
            ];
            assert_eq!(
                kproof_call_handle_u64(
                    h_copy,
                    &tmp_ctx as *const CopyCtx as *const u8,
                    std::mem::size_of::<CopyCtx>(),
                    tmp_bufs.as_ptr(),
                    tmp_bufs.len(),
                    1usize as *mut u64,
                    std::ptr::null(),
                ),
                -1,
                "kproof_call_handle_u64 must reject misaligned out_ret"
            );
            assert_eq!(
                kproof_call_handle_f32(
                    h_copy,
                    &tmp_ctx as *const CopyCtx as *const u8,
                    std::mem::size_of::<CopyCtx>(),
                    tmp_bufs.as_ptr(),
                    tmp_bufs.len(),
                    1usize as *mut f32,
                    std::ptr::null(),
                ),
                -1,
                "kproof_call_handle_f32 must reject misaligned out_ret"
            );
            // Aliasing out_sum overlapping input buffer in legacy kproof_call_sum_u32 (8B aligned so aliasing check fires)
            let mut sum_buf = vec![1u64; 4];
            let alias_out = sum_buf.as_mut_ptr();
            assert_eq!(
                kproof_call_sum_u32(reg, k_copy.as_ptr(), sum_buf.as_ptr() as *const u32, 8, alias_out),
                -4,
                "kproof_call_sum_u32 must reject out_sum aliasing input slice"
            );
            // Misaligned out_dot in kproof_call_dot_f32
            assert_eq!(
                kproof_call_dot_f32(
                    reg,
                    k_copy.as_ptr(),
                    ext_out.as_ptr(),
                    ext_out.as_ptr(),
                    4,
                    1usize as *mut f32,
                ),
                -1,
                "kproof_call_dot_f32 must reject misaligned out_dot"
            );

            // 4. Tightened validate_sdk_meta rejects bounded f64_scalars and duplicate entries
            let k_bounded = CString::new("bounded_s").unwrap();
            let bounded_kasm = CString::new(
                "kernel bounded_s\nabi portable\nreturns void\n\
                 region a ro elem=4 len=n\n\
                 param ctx ctx {\n  +0 a ptr(a)\n  +8 n u64(0..=1024)\n  +16 s u64(0..=100)\n}\n\
                 entry:\n  ret\n",
            )
            .unwrap();
            assert_eq!(
                kproof_register_kasm_str(reg, k_bounded.as_ptr(), bounded_kasm.as_ptr()),
                0
            );
            let b_json = CStr::from_ptr(kproof_export_bundle_json(reg, k_bounded.as_ptr()))
                .to_str()
                .unwrap()
                .to_string();
            let mut bad_f64: serde_json::Value = serde_json::from_str(&b_json).unwrap();
            bad_f64["sdk_meta"] = serde_json::json!({
                "f64_scalars": ["s"]
            });
            let bad_f64_cs = CString::new(bad_f64.to_string()).unwrap();
            let k_tmp = CString::new("bad_f64_bounded").unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_tmp.as_ptr(), bad_f64_cs.as_ptr()),
                -3,
                "validate_sdk_meta must reject bounded Scalar64 field declared in f64_scalars"
            );

            // Reject duplicate compact_ptrs / combined reduce_op + compact_ptrs
            let k_red = CString::new("red_meta").unwrap();
            let red_src = CString::new(
                "kernel red_meta(x: f32[n], out: mut f32[n], n: len(0..=1024)) -> u64 {\n  for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } }\n}\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_red.as_ptr(), red_src.as_ptr()), 0);
            let r_json = CStr::from_ptr(kproof_export_bundle_json(reg, k_red.as_ptr()))
                .to_str()
                .unwrap()
                .to_string();
            let mut dup_cmp: serde_json::Value = serde_json::from_str(&r_json).unwrap();
            dup_cmp["sdk_meta"] = serde_json::json!({
                "compact_ptrs": ["out", "out"]
            });
            let dup_cmp_cs = CString::new(dup_cmp.to_string()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_tmp.as_ptr(), dup_cmp_cs.as_ptr()),
                -3,
                "validate_sdk_meta must reject duplicate compact_ptrs"
            );

            let _ = &mut tmp_ctx;
            kproof_kernel_free(h_copy);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn wave1a_toctou_void_ret_c11_c13_c14_regressions() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. S3 + Void out_ret zeroing: ctx embedded inside a RW buffer cannot alter length mid-call,
            //    and calling a void kernel via kproof_call_handle_u64 with non-null out_ret writes 0 (not stale rax).
            let k_zero = CString::new("zero_buf").unwrap();
            let zero_src = CString::new(
                "kernel zero_buf(dst: mut u32[n], n: len(0..=1024)) {\n  for i in 0..n { dst[i] = 0; }\n}\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_zero.as_ptr(), zero_src.as_ptr()), 0);
            let h_zero = kproof_kernel_get(reg, k_zero.as_ptr());
            assert!(!h_zero.is_null());
            let mut buf = vec![0xDEADBEEFu32; 32];
            // Place ctx bytes right inside `dst[0..4]` (16 bytes: ptr + len)
            let dst_addr = buf.as_mut_ptr() as u64;
            let n_val = 16u64;
            let raw_bytes = std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, 128);
            raw_bytes[0..8].copy_from_slice(&dst_addr.to_ne_bytes());
            raw_bytes[8..16].copy_from_slice(&n_val.to_ne_bytes());
            let mut out_ret = 0xCAFE_BABE_1234_5678u64;
            let zbufs = [bdesc_raw(0, dst_addr, 32 * 4, true)];
            assert_eq!(
                kproof_call_handle_u64(
                    h_zero,
                    raw_bytes.as_ptr(),
                    16,
                    zbufs.as_ptr(),
                    zbufs.len(),
                    &mut out_ret,
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(out_ret, 0, "void kernel must write 0 to *out_ret instead of leaking rax");
            assert!(buf[..16].iter().all(|&v| v == 0), "first 16 elements zeroed");
            assert!(buf[16..].iter().all(|&v| v == 0xDEADBEEF), "tail untouched despite ctx inside dst");

            // 2. C13: NaN parity in parallel MIN_F32 / MAX_F32 matches x86 vminss/vmaxss
            let k_min = CString::new("min_f32_nan").unwrap();
            let min_src = CString::new(
                "kernel min_f32_nan(x: f32[n], n: len) -> f32 {\n  let mut m = 1.0e30;\n  for i in 0..n { m = min(m, x[i]); }\n  return m;\n}\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_min.as_ptr(), min_src.as_ptr()), 0);
            let h_min = kproof_kernel_get(reg, k_min.as_ptr());
            let mut x_nan = vec![2.0f32; 32_768];
            x_nan[32_767] = f32::NAN;
            #[repr(C)]
            struct XCtx { x: *const f32, n: u64 }
            let xctx = XCtx { x: x_nan.as_ptr(), n: x_nan.len() as u64 };
            let xbufs = [bdesc_ro(0, &x_nan)];
            let mut serial_res = 0.0f32;
            assert_eq!(
                kproof_call_handle_f32(
                    h_min,
                    &xctx as *const XCtx as *const u8,
                    std::mem::size_of::<XCtx>(),
                    xbufs.as_ptr(),
                    xbufs.len(),
                    &mut serial_res,
                    std::ptr::null(),
                ),
                0
            );
            let mut par_bits = 0u64;
            let offs1 = [0usize];
            let esz1 = [4usize];
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_min, &xctx as *const XCtx as *const u8, std::mem::size_of::<XCtx>(),
                    xbufs.as_ptr(), xbufs.len(),
                    8, x_nan.len() as u64, offs1.as_ptr(), esz1.as_ptr(), 1, 4, 1, &mut par_bits, std::ptr::null(),
                ),
                0
            );
            let par_res = f32::from_bits(par_bits as u32);
            assert_eq!(serial_res.is_nan(), par_res.is_nan(), "C13: NaN parity mismatch: serial={serial_res} par={par_res}");

            // 4. Parallel compact rejects misaligned out_count pointer (-1)
            let k_cmp = CString::new("c_mis").unwrap();
            let cmp_src = CString::new("kernel c_mis(x: f32[n], out: mut f32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } } }").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_cmp.as_ptr(), cmp_src.as_ptr()), 0);
            let h_cmp = kproof_kernel_get(reg, k_cmp.as_ptr());
            #[repr(C)]
            struct C1 { inp: *const f32, out: *mut f32, n: u64 }
            let inp_c = [1.0f32; 4];
            let c1 = C1 { inp: inp_c.as_ptr(), out: std::ptr::null_mut(), n: 0 };
            let c1_bufs = [bdesc_ro(0, &inp_c), bdesc_raw(8, 0, 0, true)];
            let c_offs = [0usize, 8usize];
            let c_es = [4usize, 4usize];
            let c_co = [8usize];
            assert_eq!(
                kproof_call_handle_parallel_compact(
                    h_cmp, &c1 as *const C1 as *const u8, std::mem::size_of::<C1>(),
                    c1_bufs.as_ptr(), c1_bufs.len(),
                    16, 0, c_offs.as_ptr(), c_es.as_ptr(), 2, c_co.as_ptr(), 1, 1, 1usize as *mut u64, std::ptr::null(),
                ),
                -1,
                "parallel_compact must reject misaligned out_count"
            );

            kproof_kernel_free(h_cmp);
            kproof_kernel_free(h_min);
            kproof_kernel_free(h_zero);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn phase2_multiclient_fastpool_and_sdk_meta_sha256_test() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. Register a `.kp` compute kernel, verify lightweight `kproof_kernel_static_profile`,
            //    and verify `sdk_meta_sha256` integrity protection on `.kbin` export/import!
            let kp_src = CString::new(
                "kernel p2_scale(x: f32[n], out: mut f32[n], n: len, a: f32) {\n\
                    for i in 0..n {\n\
                        let v = x[i];\n\
                        out[i] = exp(v * a) + log(abs(v) + 1.0);\n\
                    }\n\
                }\n",
            )
            .unwrap();
            let k0 = CString::new("p2_scale").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k0.as_ptr(), kp_src.as_ptr()), 0);

            let prof = kproof_kernel_static_profile(reg, k0.as_ptr());
            assert!(
                (0..=3).contains(&prof),
                "kproof_kernel_static_profile returned unexpected code {prof}"
            );

            let bundle_raw = kproof_export_bundle_json(reg, k0.as_ptr());
            assert!(!bundle_raw.is_null());
            let bundle_str = CStr::from_ptr(bundle_raw).to_str().unwrap().to_string();
            let mut bundle_val: serde_json::Value = serde_json::from_str(&bundle_str).unwrap();
            assert!(
                bundle_val.get("sdk_meta").is_some(),
                "exported .kbin must carry sdk_meta"
            );
            assert!(
                bundle_val
                    .get("sdk_meta_sha256")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len() == 64)
                    .unwrap_or(false),
                "exported .kbin must carry 64-hex sdk_meta_sha256"
            );

            // Round-trip untampered bundle succeeds!
            let k_ok = CString::new("p2_ok").unwrap();
            let c_bundle_ok = CString::new(bundle_str.as_str()).unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_ok.as_ptr(), c_bundle_ok.as_ptr()),
                0
            );

            // Tamper with `sdk_meta.streaming` while keeping `sdk_meta_sha256` unchanged -> MUST reject with -3!
            bundle_val["sdk_meta"]["streaming"] = serde_json::Value::Bool(true);
            let tampered = CString::new(bundle_val.to_string()).unwrap();
            let k_bad = CString::new("p2_bad").unwrap();
            let rc_bad = kproof_register_bundle_str(reg, k_bad.as_ptr(), tampered.as_ptr());
            assert_eq!(rc_bad, -3, "tampered sdk_meta MUST be rejected by sdk_meta_sha256!");
            let err_msg = CStr::from_ptr(kproof_last_error()).to_str().unwrap();
            assert!(
                err_msg.contains("sdk_meta SHA-256 tamper"),
                "unexpected error message: {err_msg}"
            );

            // 2. Multi-client lock-free FastPool test: 4 concurrent threads executing parallel jobs
            //    simultaneously using fair-share disjoint worker masks!
            let _pool_guard = POOL_CFG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _ = kproof_set_pool_workers(0);
            let h = kproof_kernel_get(reg, k0.as_ptr());
            assert!(!h.is_null());
            let h_addr = h as usize;
            let n = 16384usize;
            let x_data: Arc<Vec<f32>> = Arc::new((0..n).map(|i| (i % 100) as f32 * 0.01).collect());
            let mut ref_out = vec![0.0f32; n];
            #[repr(C)]
            struct P2Ctx {
                x: *const f32,
                out: *mut f32,
                n: u64,
                a: f32,
                _pad: u32,
            }
            let ctx_ref = P2Ctx {
                x: x_data.as_ptr(),
                out: ref_out.as_mut_ptr(),
                n: n as u64,
                a: 0.5,
                _pad: 0,
            };
            let ref_bufs = [bdesc_ro(0, &x_data), bdesc_rw(8, &mut ref_out)];
            let mut dummy_ret = 0u64;
            assert_eq!(
                kproof_call_handle_u64(
                    h,
                    &ctx_ref as *const P2Ctx as *const u8,
                    std::mem::size_of::<P2Ctx>(),
                    ref_bufs.as_ptr(),
                    ref_bufs.len(),
                    &mut dummy_ret,
                    std::ptr::null(),
                ),
                0
            );
            let ref_arc = Arc::new(ref_out);

            let n_clients = if FastPool::global().effective_workers() >= 8 { 4 } else { 2 };
            let barrier = Arc::new(std::sync::Barrier::new(n_clients));
            let par_before = FastPool::global().parallel_dispatches.load(Ordering::Relaxed);
            let mut joins = Vec::new();
            for _ in 0..n_clients {
                let x_c = Arc::clone(&x_data);
                let ref_c = Arc::clone(&ref_arc);
                let bar = Arc::clone(&barrier);
                joins.push(std::thread::spawn(move || {
                    let h_ptr = h_addr as *const KproofKernelHandle;
                    let mut out_local = vec![0.0f32; n];
                    let ctx_l = P2Ctx {
                        x: x_c.as_ptr(),
                        out: out_local.as_mut_ptr(),
                        n: n as u64,
                        a: 0.5,
                        _pad: 0,
                    };
                    let lbufs = [bdesc_ro(0, &x_c), bdesc_rw(8, &mut out_local)];
                    let offs = [0usize, 8usize];
                    let eszs = [4usize, 4usize];
                    bar.wait();
                    for _ in 0..12 {
                        let rc = kproof_call_handle_parallel(
                            h_ptr,
                            &ctx_l as *const P2Ctx as *const u8,
                            std::mem::size_of::<P2Ctx>(),
                            lbufs.as_ptr(),
                            lbufs.len(),
                            16,
                            n as u64,
                            offs.as_ptr(),
                            eszs.as_ptr(),
                            2,
                            0,
                            std::ptr::null(),
                        );
                        assert_eq!(rc, 0);
                        assert_eq!(&out_local[..], &ref_c[..]);
                    }
                }));
            }
            for j in joins {
                j.join().expect("multi-client FastPool worker thread panicked");
            }
            let par_after = FastPool::global().parallel_dispatches.load(Ordering::Relaxed);
            if FastPool::global().effective_workers() >= 4 {
                assert!(
                    par_after > par_before,
                    "expected concurrent multi-client parallel dispatches (before={par_before}, after={par_after})"
                );
            }

            kproof_kernel_free(h);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn raw_slice_span_and_rw_aliasing_validator_edge_cases() {
        let buf = [1u32, 2, 3, 4];
        let base = buf.as_ptr();
        // Valid aligned span
        assert!(validate_raw_slice_span(base, 4, "ok").is_ok());
        // Empty span permits null pointer
        assert_eq!(validate_raw_slice_span::<u32>(std::ptr::null(), 0, "empty").unwrap(), (0, 0));
        // Null non-empty rejected
        assert!(validate_raw_slice_span::<u32>(std::ptr::null(), 1, "null").is_err());
        // Misaligned u32 pointer (offset +1 byte) rejected
        let unaligned = (base as usize + 1) as *const u32;
        assert!(validate_raw_slice_span(unaligned, 1, "unaligned").is_err());
        // Byte length exceeding isize::MAX rejected
        let huge_elems = (isize::MAX as usize / 4) + 1;
        assert!(validate_raw_slice_span(base, huge_elems, "huge").is_err());
        // Address wraparound rejected
        let near_max = (usize::MAX - 3) as *const u32;
        assert!(validate_raw_slice_span(near_max, 2, "wrap").is_err());

        // Non-overlapping RW spans allowed; touching boundary [100,200) and [200,300) allowed
        assert!(check_rw_spans_non_overlapping(&[(100, 200, true), (200, 300, true)]).is_ok());
        // Overlapping RO+RO allowed
        assert!(check_rw_spans_non_overlapping(&[(100, 200, false), (150, 250, false)]).is_ok());
        // Overlapping RW+RO and RW+RW rejected
        assert!(check_rw_spans_non_overlapping(&[(100, 200, true), (150, 250, false)]).is_err());
        assert!(check_rw_spans_non_overlapping(&[(100, 200, false), (150, 250, true)]).is_err());
        assert!(check_rw_spans_non_overlapping(&[(100, 200, true), (199, 250, true)]).is_err());
    }

    #[test]
    fn final_sweep_bundle_hash_and_parallel_reduce_h7_h8() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // H7: Stripping `sdk_meta_sha256` from a `.kbin` that has `sdk_meta` must be rejected (-3)
            let k_nm = CString::new("h7_test").unwrap();
            let src = CString::new("kernel h7_test(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0; } }").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_nm.as_ptr(), src.as_ptr()), 0);
            let raw_ptr = kproof_export_bundle_json(reg, k_nm.as_ptr());
            assert!(!raw_ptr.is_null());
            let mut val: serde_json::Value = serde_json::from_str(CStr::from_ptr(raw_ptr).to_str().unwrap()).unwrap();
            assert!(val.get("sdk_meta").is_some());
            assert!(val.get("sdk_meta_sha256").is_some());
            val.as_object_mut().unwrap().remove("sdk_meta_sha256");
            let stripped = CString::new(val.to_string()).unwrap();
            let k_bad = CString::new("h7_bad").unwrap();
            assert_eq!(
                kproof_register_bundle_str(reg, k_bad.as_ptr(), stripped.as_ptr()),
                -3,
                "H7: bundle with sdk_meta but missing sdk_meta_sha256 must be rejected"
            );

            // H8: parallel_reduce preserves `-0.0` sign AND rejects num_split_ptrs == 0
            let k_sum = CString::new("h8_sum").unwrap();
            let sum_src = CString::new("kernel h8_sum(x: f32[n], n: len) -> f32 { let mut s = -0.0; for i in 0..n { s = s + x[i]; } return s; }").unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_sum.as_ptr(), sum_src.as_ptr()), 0);
            let h_sum = kproof_kernel_get(reg, k_sum.as_ptr());
            let nz = vec![-0.0f32; 32_768];
            #[repr(C)]
            struct SumCtx { x: *const f32, n: u64 }
            let ctx = SumCtx { x: nz.as_ptr(), n: nz.len() as u64 };
            let sbufs = [bdesc_ro(0, &nz)];
            let offs = [0usize];
            let eszs = [4usize];
            let mut out_bits = 0u64;
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_sum, &ctx as *const SumCtx as *const u8, std::mem::size_of::<SumCtx>(),
                    sbufs.as_ptr(), sbufs.len(),
                    8, nz.len() as u64, offs.as_ptr(), eszs.as_ptr(), 1, 4, 0, &mut out_bits, std::ptr::null(),
                ),
                0
            );
            assert_eq!(out_bits as u32, (-0.0f32).to_bits(), "H8: parallel_reduce SUM_F32 lost -0.0 sign");
            // Omitting all split pointers on a kernel with RO pointer params must fail (-4)
            assert_eq!(
                kproof_call_handle_parallel_reduce(
                    h_sum, &ctx as *const SumCtx as *const u8, std::mem::size_of::<SumCtx>(),
                    sbufs.as_ptr(), sbufs.len(),
                    8, nz.len() as u64, std::ptr::null(), std::ptr::null(), 0, 4, 0, &mut out_bits, std::ptr::null(),
                ),
                -4,
                "H8: parallel_reduce must reject num_split_ptrs == 0 when kernel has array params"
            );

            kproof_kernel_free(h_sum);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn v019_exec_opts_ftz_daz_and_128_slot_headroom() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. Scoped FTZ/DAZ via kproof_call_handle_u64_opts / kproof_call_handle_f32_opts
            let k_ftz = CString::new("ftz_add").unwrap();
            let ftz_src = CString::new(
                "kernel ftz_add(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 0.0; } }",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_ftz.as_ptr(), ftz_src.as_ptr()), 0);
            let h_ftz = kproof_kernel_get(reg, k_ftz.as_ptr());
            assert!(!h_ftz.is_null());

            #[repr(C)]
            struct FtzCtx {
                x: *const f32,
                out: *mut f32,
                n: u64,
            }
            let sub = f32::from_bits(1); // smallest f32 subnormal (~1.4e-45)
            let x_sub = vec![sub; 64];
            let mut out_norm = vec![1.0f32; 64];
            let mut out_ftz = vec![1.0f32; 64];

            let orig_mxcsr = ScopedFlushDenormals::current_mxcsr();
            #[cfg(target_arch = "x86_64")]
            {
                let clean_mxcsr = orig_mxcsr & !((1u32 << 15) | (1u32 << 6));
                core::arch::asm!("ldmxcsr dword ptr [{p}]", p = in(reg) &clean_mxcsr, options(nostack, preserves_flags));
            }

            let c_norm = FtzCtx { x: x_sub.as_ptr(), out: out_norm.as_mut_ptr(), n: 64 };
            let b_norm = [bdesc_ro(0, &x_sub), bdesc_rw(8, &mut out_norm)];
            assert_eq!(
                kproof_call_handle_u64(
                    h_ftz,
                    &c_norm as *const FtzCtx as *const u8,
                    std::mem::size_of::<FtzCtx>(),
                    b_norm.as_ptr(),
                    b_norm.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            assert_eq!(out_norm[0].to_bits(), 1, "default opts=NULL must preserve subnormals");

            let before_ftz_mxcsr = ScopedFlushDenormals::current_mxcsr();
            assert_eq!(before_ftz_mxcsr & ((1u32 << 15) | (1u32 << 6)), 0);

            let opts_ftz = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_FLUSH_DENORMALS,
                max_work_iters: 0,
            };
            let c_ftz = FtzCtx { x: x_sub.as_ptr(), out: out_ftz.as_mut_ptr(), n: 64 };
            let b_ftz = [bdesc_ro(0, &x_sub), bdesc_rw(8, &mut out_ftz)];
            assert_eq!(
                kproof_call_handle_u64(
                    h_ftz,
                    &c_ftz as *const FtzCtx as *const u8,
                    std::mem::size_of::<FtzCtx>(),
                    b_ftz.as_ptr(),
                    b_ftz.len(),
                    std::ptr::null_mut(),
                    &opts_ftz,
                ),
                0
            );
            assert!(out_ftz.iter().all(|v| v.to_bits() == 0), "FTZ/DAZ opt must flush subnormals to 0");
            assert_eq!(
                ScopedFlushDenormals::current_mxcsr(),
                before_ftz_mxcsr,
                "caller MXCSR must be restored bit-for-bit after kproof_call_handle_u64"
            );

            // Fail-closed KproofExecOpts validation
            let bad_sz = KproofExecOpts { struct_size: 4, flags: 0, max_work_iters: 0 };
            assert_eq!(
                kproof_call_handle_u64(
                    h_ftz,
                    &c_ftz as *const FtzCtx as *const u8,
                    std::mem::size_of::<FtzCtx>(),
                    b_ftz.as_ptr(),
                    b_ftz.len(),
                    std::ptr::null_mut(),
                    &bad_sz,
                ),
                -3
            );
            let bad_flag = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: 1 << 31,
                max_work_iters: 0,
            };
            assert_eq!(
                kproof_call_handle_u64(
                    h_ftz,
                    &c_ftz as *const FtzCtx as *const u8,
                    std::mem::size_of::<FtzCtx>(),
                    b_ftz.as_ptr(),
                    b_ftz.len(),
                    std::ptr::null_mut(),
                    &bad_flag,
                ),
                -3
            );

            // 2. 128-slot headroom end-to-end (72 feature inputs + 1 output + n = 74 fields > old 64 cap!)
            let mut big_src = String::from("max_bytes 16384\nkernel wide_74(");
            for k in 0..72 {
                big_src.push_str(&format!("c{k}: f32[n], "));
            }
            big_src.push_str("out: mut f32[n], n: len) {\n  for i in 0..n {\n    let mut s = 0.0\n");
            for k in 0..72 {
                big_src.push_str(&format!("    s = s + c{k}[i]\n"));
            }
            big_src.push_str("    out[i] = s\n  }\n}\n");
            let k_big = CString::new("wide_74").unwrap();
            let c_big = CString::new(big_src).unwrap();
            assert_eq!(
                kproof_register_kproof_str(reg, k_big.as_ptr(), c_big.as_ptr()),
                0,
                "74-slot kernel failed registration: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            let h_big = kproof_kernel_get(reg, k_big.as_ptr());
            assert!(!h_big.is_null());
            let cols: Vec<Vec<f32>> = (0..72).map(|k| vec![(k + 1) as f32; 32]).collect();
            let mut big_out = vec![0.0f32; 32];
            let mut ctx_words = [0u64; 74];
            let mut big_bufs = Vec::with_capacity(73);
            for k in 0..72 {
                ctx_words[k] = cols[k].as_ptr() as u64;
                big_bufs.push(bdesc_ro(k * 8, &cols[k]));
            }
            ctx_words[72] = big_out.as_mut_ptr() as u64;
            big_bufs.push(bdesc_rw(72 * 8, &mut big_out));
            ctx_words[73] = 32u64;
            assert_eq!(
                kproof_call_handle_u64(
                    h_big,
                    ctx_words.as_ptr() as *const u8,
                    ctx_words.len() * 8,
                    big_bufs.as_ptr(),
                    big_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );
            // sum(1..=72) = 72 * 73 / 2 = 2628.0
            assert!(big_out.iter().all(|&v| (v - 2628.0).abs() < 1e-3));

            #[cfg(target_arch = "x86_64")]
            core::arch::asm!("ldmxcsr dword ptr [{p}]", p = in(reg) &orig_mxcsr, options(nostack, preserves_flags));
            #[cfg(not(target_arch = "x86_64"))]
            let _ = orig_mxcsr;
            kproof_kernel_free(h_big);
            kproof_kernel_free(h_ftz);
            kproof_registry_free(reg);
        }
    }

    #[test]
    fn v019_batch_dispatch_and_ffi_hardening_regressions() {
        unsafe {
            let reg = kproof_registry_new();
            assert!(!reg.is_null());

            // 1. Register two heterogeneous void kernels (scale_a and add_bias_b)
            let k_a = CString::new("batch_scale").unwrap();
            let src_a = CString::new(
                "kernel batch_scale(x: f32[n], out: mut f32[n], n: len, s: f32) {\n  for i in 0..n { out[i] = x[i] * s }\n}\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_a.as_ptr(), src_a.as_ptr()), 0);
            let h_a = kproof_kernel_get(reg, k_a.as_ptr());
            assert!(!h_a.is_null());
            assert_eq!(kproof_kernel_return_kind(h_a), KPROOF_RET_VOID);

            let k_b = CString::new("batch_bias").unwrap();
            let src_b = CString::new(
                "kernel batch_bias(x: f32[n], out: mut f32[n], n: len, b: f32) {\n  for i in 0..n { out[i] = x[i] + b }\n}\n",
            )
            .unwrap();
            assert_eq!(kproof_register_kproof_str(reg, k_b.as_ptr(), src_b.as_ptr()), 0);
            let h_b = kproof_kernel_get(reg, k_b.as_ptr());
            assert!(!h_b.is_null());

            // Contract JSON includes contract_sha256 & policy_version
            let cj = CStr::from_ptr(kproof_kernel_contract_json(reg, k_a.as_ptr()))
                .to_str()
                .unwrap();
            let cv: serde_json::Value = serde_json::from_str(cj).unwrap();
            assert_eq!(cv["contract_sha256"].as_str().unwrap().len(), 64);
            assert_eq!(cv["policy_version"].as_str().unwrap(), POLICY_VERSION);

            // Tampered certificate metadata (loop_count) MUST be rejected by kproof_register_bundle_str
            let bjson = CStr::from_ptr(kproof_export_bundle_json(reg, k_a.as_ptr()))
                .to_str()
                .unwrap()
                .to_string();
            let mut bval: serde_json::Value = serde_json::from_str(&bjson).unwrap();
            bval["certificate"]["loop_count"] = serde_json::json!(999);
            let bad_b = CString::new(bval.to_string()).unwrap();
            let k_bad = CString::new("tampered_cert").unwrap();
            assert_eq!(kproof_register_bundle_str(reg, k_bad.as_ptr(), bad_b.as_ptr()), -3);

            // Legacy 8-byte ABI v18 KproofExecOpts buffer tail-aligned against a PAGE_NOACCESS guard page
            // MUST NOT read past its leading u32 `struct_size` (zero page fault, returns -3)!
            let legacy_v18_opts = [8u32.to_ne_bytes(), 0u32.to_ne_bytes()].concat();
            let g_opts = kproof_exec::GuardedBuffer::from_bytes(&legacy_v18_opts, 8, true)
                .expect("alloc guarded legacy opts");
            assert_eq!(
                validate_exec_opts(g_opts.as_ptr() as *const KproofExecOpts)
                    .unwrap_err()
                    .0,
                -3
            );

            // Multi-job single-barrier batch: 6 heterogeneous jobs (mix of whole-job and 1D-split)
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct ScaleCtx {
                x: *const f32,
                out: *mut f32,
                n: u64,
                s: f32,
                _pad: u32,
            }
            let n = 4096usize;
            let xs: Vec<Vec<f32>> = (0..6)
                .map(|j| (0..n).map(|i| ((i + j * 13) as f32) * 0.25).collect())
                .collect();
            let mut outs: Vec<Vec<f32>> = (0..6).map(|_| vec![0.0f32; n]).collect();
            let mut ctxs: Vec<ScaleCtx> = (0..6)
                .map(|j| ScaleCtx {
                    x: xs[j].as_ptr(),
                    out: outs[j].as_mut_ptr(),
                    n: n as u64,
                    s: (j + 2) as f32,
                    _pad: 0,
                })
                .collect();
            let split_offs = [0usize, 8usize];
            let split_esz = [4usize, 4usize];
            let batch_bufs: Vec<[KproofBufferDesc; 2]> = (0..6)
                .map(|j| {
                    [
                        bdesc_ro(0, &xs[j]),
                        bdesc_raw(8, outs[j].as_mut_ptr() as u64, n * 4, true),
                    ]
                })
                .collect();
            let mut batch_jobs = Vec::new();
            for j in 0..6 {
                let h = if j % 2 == 0 { h_a } else { h_b };
                let is_split = j < 4;
                batch_jobs.push(KproofBatchJob {
                    handle: h,
                    base_ctx: &ctxs[j] as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: batch_bufs[j].as_ptr(),
                    num_bufs: batch_bufs[j].len(),
                    len_field_offset: 16,
                    total_len: n as u64,
                    min_chunk: 512,
                    ptr_field_offsets: if is_split { split_offs.as_ptr() } else { std::ptr::null() },
                    ptr_elem_sizes: if is_split { split_esz.as_ptr() } else { std::ptr::null() },
                    num_split_ptrs: if is_split { 2 } else { 0 },
                });
            }
            assert_eq!(
                kproof_call_handle_batch(batch_jobs.as_ptr(), batch_jobs.len(), 4, std::ptr::null()),
                0,
                "kproof_call_handle_batch failed: {}",
                CStr::from_ptr(kproof_last_error()).to_string_lossy()
            );
            for j in 0..6 {
                let param = (j + 2) as f32;
                for i in 0..n {
                    let want = if j % 2 == 0 { xs[j][i] * param } else { xs[j][i] + param };
                    assert!(
                        (outs[j][i] - want).abs() < 1e-4,
                        "batch job {j}[{i}] mismatch: got={} want={want}",
                        outs[j][i]
                    );
                }
            }

            // Empty batch succeeds cleanly
            assert_eq!(kproof_call_handle_batch(std::ptr::null(), 0, 4, std::ptr::null()), 0);

            // Cross-job RW overlap MUST be rejected when workers != 1, allowed when workers == 1
            ctxs[1].out = outs[0].as_mut_ptr();
            let ov_bufs0 = [
                bdesc_ro(0, &xs[0]),
                bdesc_raw(8, outs[0].as_mut_ptr() as u64, n * 4, true),
            ];
            let ov_bufs1 = [
                bdesc_ro(0, &xs[1]),
                bdesc_raw(8, outs[0].as_mut_ptr() as u64, n * 4, true),
            ];
            let overlap_jobs = [
                KproofBatchJob {
                    handle: h_a,
                    base_ctx: &ctxs[0] as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: ov_bufs0.as_ptr(),
                    num_bufs: ov_bufs0.len(),
                    len_field_offset: 16,
                    total_len: n as u64,
                    min_chunk: 0,
                    ptr_field_offsets: std::ptr::null(),
                    ptr_elem_sizes: std::ptr::null(),
                    num_split_ptrs: 0,
                },
                KproofBatchJob {
                    handle: h_b,
                    base_ctx: &ctxs[1] as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: ov_bufs1.as_ptr(),
                    num_bufs: ov_bufs1.len(),
                    len_field_offset: 16,
                    total_len: n as u64,
                    min_chunk: 0,
                    ptr_field_offsets: std::ptr::null(),
                    ptr_elem_sizes: std::ptr::null(),
                    num_split_ptrs: 0,
                },
            ];
            assert_eq!(
                kproof_call_handle_batch(overlap_jobs.as_ptr(), 2, 4, std::ptr::null()),
                -4
            );
            assert_eq!(
                kproof_call_handle_batch(overlap_jobs.as_ptr(), 2, 1, std::ptr::null()),
                0
            );

            // Zero-length slice with unaligned pointer skips alignment check in validate_with_buffers
            let mut zero_ctx = ScaleCtx {
                x: 3usize as *const f32,
                out: 5usize as *mut f32,
                n: 0,
                s: 1.0,
                _pad: 0,
            };
            let z_bufs = [
                bdesc_raw(0, 3, 0, false),
                bdesc_raw(8, 5, 0, true),
            ];
            assert_eq!(
                kproof_call_handle_u64(
                    h_a,
                    &mut zero_ctx as *mut ScaleCtx as *const u8,
                    std::mem::size_of::<ScaleCtx>(),
                    z_bufs.as_ptr(),
                    z_bufs.len(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                ),
                0
            );

            // Batch FTZ/DAZ propagation across worker threads
            let sub_in = vec![f32::from_bits(1); 1024];
            let mut sub_out0 = vec![0.0f32; 1024];
            let mut sub_out1 = vec![0.0f32; 1024];
            let sub_ctx0 = ScaleCtx {
                x: sub_in.as_ptr(),
                out: sub_out0.as_mut_ptr(),
                n: 1024,
                s: 1.0,
                _pad: 0,
            };
            let sub_ctx1 = ScaleCtx {
                x: sub_in.as_ptr(),
                out: sub_out1.as_mut_ptr(),
                n: 1024,
                s: 1.0,
                _pad: 0,
            };
            let ftz_bufs0 = [bdesc_ro(0, &sub_in), bdesc_rw(8, &mut sub_out0)];
            let ftz_bufs1 = [bdesc_ro(0, &sub_in), bdesc_rw(8, &mut sub_out1)];
            let ftz_jobs = [
                KproofBatchJob {
                    handle: h_a,
                    base_ctx: &sub_ctx0 as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: ftz_bufs0.as_ptr(),
                    num_bufs: ftz_bufs0.len(),
                    len_field_offset: 16,
                    total_len: 1024,
                    min_chunk: 256,
                    ptr_field_offsets: split_offs.as_ptr(),
                    ptr_elem_sizes: split_esz.as_ptr(),
                    num_split_ptrs: 2,
                },
                KproofBatchJob {
                    handle: h_a,
                    base_ctx: &sub_ctx1 as *const ScaleCtx as *const u8,
                    ctx_bytes: std::mem::size_of::<ScaleCtx>(),
                    bufs: ftz_bufs1.as_ptr(),
                    num_bufs: ftz_bufs1.len(),
                    len_field_offset: 16,
                    total_len: 1024,
                    min_chunk: 256,
                    ptr_field_offsets: split_offs.as_ptr(),
                    ptr_elem_sizes: split_esz.as_ptr(),
                    num_split_ptrs: 2,
                },
            ];
            let opts_ftz = KproofExecOpts {
                struct_size: std::mem::size_of::<KproofExecOpts>() as u32,
                flags: KPROOF_EXEC_FLAG_FLUSH_DENORMALS,
                max_work_iters: 0,
            };
            assert_eq!(
                kproof_call_handle_batch(ftz_jobs.as_ptr(), 2, 4, &opts_ftz),
                0
            );
            assert!(sub_out0.iter().all(|&v| v == 0.0));
            assert!(sub_out1.iter().all(|&v| v == 0.0));

            kproof_kernel_free(h_b);
            kproof_kernel_free(h_a);
            kproof_registry_free(reg);
        }
    }
