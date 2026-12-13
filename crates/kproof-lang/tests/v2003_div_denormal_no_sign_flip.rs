#![forbid(unsafe_code)]

//! V2-003 regression: `fast_math` `f32` division (`a / b`) and `rcp(b)` must NEVER
//! silently sign-invert subnormal divisors (e.g. `+1.0 / +1.4e-45 -> -inf`).
//!
//! Root cause (found by Gun #3A Hypothesis differential fuzzing, 2026-12-10):
//! `vrcp14ps`/`vrcpps` returns `+inf` on positive subnormal `y`. The classic Newton-Raphson
//! update `r1 = r0 * (2.0 - y * r0)` computed `y * (+inf) = +inf`, `2.0 - (+inf) = -inf`,
//! and `(+inf) * (-inf) = -inf` — flipping `+1.0 / +1.4e-45` to `-inf`!
//!
//! Fix (`crates/kproof-lang/src/codegen.rs`, outside TCB):
//! Residual Newton-Raphson `r1 = r0 * (1.0 - y * r0) + r0` (`vfnmadd213ps`/`vfnmadd231ps`
//! with `1.0` + `vfmadd213ps`): same instruction count, higher accuracy on normal inputs,
//! and on subnormal divisors `(+inf) * (-inf) + (+inf) = NaN` (fails closed; never flips sign).
//! Callers needing exact IEEE `+inf`/`-inf` on subnormal divisors opt into `fp exact`.

use kproof_lang::{compile_kproof_to_kasm, Target};
use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
use kproof_spec::CpuTierOverride;

const FAST_DIV_KP: &str = r#"kernel v2003_fast_div(a: f32[n], b: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[i] = a[i] / b[i];
    }
}
"#;

const FAST_RCP_KP: &str = r#"kernel v2003_fast_rcp(b: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[i] = rcp(b[i]);
    }
}
"#;

const EXACT_DIV_KP: &str = r#"fp exact
kernel v2003_exact_div(a: f32[n], b: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[i] = a[i] / b[i];
    }
}
"#;

fn compile_both_tiers(src: &str) -> (String, String) {
    (
        compile_kproof_to_kasm(src, Target::Avx512).expect("avx512 compile"),
        compile_kproof_to_kasm(src, Target::Avx2).expect("avx2 compile"),
    )
}

#[test]
fn v2003_fast_div_and_rcp_never_sign_invert_subnormal_divisors() {
    // 17 lanes exercise both 16-wide (AVX-512) / 8-wide (AVX2) SIMD main loops AND scalar tail.
    let a: [f32; 17] = [
        1.0, 1.0, -1.0, -1.0, 6.0, -9.0, 0.0, 1.0, 1.0, -1.0, 1.0, -1.0, 6.0, -6.0, 1.0, -1.0,
        1.0,
    ];
    let b: [f32; 17] = [
        1.4e-45,                   // +min subnormal (was -inf before fix!)
        1.0e-40,                   // +mid subnormal (was -inf before fix!)
        1.4e-45,                   // -1 / +subnormal (was +inf before fix!)
        -1.4e-45,                  // -1 / -subnormal (was -inf before fix!)
        2.0,                       // normal -> 3.0
        3.0,                       // normal -> -3.0
        1.4e-45,                   // 0 / +subnormal
        f32::from_bits(1),         // +smallest subnormal
        f32::from_bits(0x007f_ffff), // +largest subnormal
        f32::from_bits(0x8000_0001), // -smallest subnormal
        0.0,                       // +0.0
        -0.0,                      // -0.0
        4.0,                       // normal -> 1.5
        -4.0,                      // normal -> 1.5
        1.0e-39,                   // +subnormal
        -1.0e-39,                  // -subnormal
        1.4e-45,                   // scalar tail +subnormal (lane 16!)
    ];

    let (div512, div256) = compile_both_tiers(FAST_DIV_KP);
    let (rcp512, rcp256) = compile_both_tiers(FAST_RCP_KP);

    for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
        let reg = RuntimeRegistry::with_tier_override(tier);

        let (kd, cd) = reg
            .register_kasm_text_variants("v2003_div", &[div512.as_str(), div256.as_str()])
            .expect("register fast_div");
        let hd = GenericCtxHandle::new(kd, &cd).expect("ctx fast_div");
        let mut out_div = [0.0f32; 17];
        hd.call()
            .ro_slice("a", &a)
            .unwrap()
            .ro_slice("b", &b)
            .unwrap()
            .rw_slice("out", &mut out_div)
            .unwrap()
            .u64("n", a.len() as u64)
            .unwrap()
            .run_void()
            .expect("run fast_div");

        let (kr, cr) = reg
            .register_kasm_text_variants("v2003_rcp", &[rcp512.as_str(), rcp256.as_str()])
            .expect("register fast_rcp");
        let hr = GenericCtxHandle::new(kr, &cr).expect("ctx fast_rcp");
        let mut out_rcp = [0.0f32; 17];
        hr.call()
            .ro_slice("b", &b)
            .unwrap()
            .rw_slice("out", &mut out_rcp)
            .unwrap()
            .u64("n", b.len() as u64)
            .unwrap()
            .run_void()
            .expect("run fast_rcp");

        for i in 0..a.len() {
            let bi = b[i];
            if bi != 0.0 && bi.abs() < f32::MIN_POSITIVE {
                let ref_div = a[i] / bi;
                let ref_rcp = 1.0f32 / bi;
                if ref_rcp.is_infinite() {
                    // Deep subnormal divisor (1/|b| > f32::MAX): MUST fail closed to NaN
                    // (never sign-inverted +-inf).
                    assert!(
                        out_div[i].is_nan(),
                        "{tier:?} div lane {i}: a={} b={:e} produced {} (must be NaN, never sign-inverted inf)",
                        a[i], bi, out_div[i]
                    );
                    assert!(
                        out_rcp[i].is_nan(),
                        "{tier:?} rcp lane {i}: b={:e} produced {} (must be NaN, never sign-inverted inf)",
                        bi, out_rcp[i]
                    );
                } else {
                    // Upper subnormal [2^-128, 2^-126) where 1/|b| is still finite in f32:
                    // must either fail closed to NaN (if hardware rcp overflows) or produce a
                    // finite/accurate value with the EXACT same sign (never sign-inverted).
                    if !out_div[i].is_nan() {
                        assert!(
                            out_div[i].is_sign_positive() == ref_div.is_sign_positive()
                                && (out_div[i] - ref_div).abs() <= 1e-3 * ref_div.abs(),
                            "{tier:?} div upper-subnormal lane {i}: got {}, expected {} or NaN",
                            out_div[i], ref_div
                        );
                    }
                    if !out_rcp[i].is_nan() {
                        assert!(
                            out_rcp[i].is_sign_positive() == ref_rcp.is_sign_positive()
                                && (out_rcp[i] - ref_rcp).abs() <= 1e-3 * ref_rcp.abs(),
                            "{tier:?} rcp upper-subnormal lane {i}: got {}, expected {} or NaN",
                            out_rcp[i], ref_rcp
                        );
                    }
                }
            } else if bi.abs() >= f32::MIN_POSITIVE {
                let ref_div = a[i] / bi;
                let ref_rcp = 1.0f32 / bi;
                assert!(
                    (out_div[i] - ref_div).abs() <= 1e-5 * ref_div.abs().max(1.0),
                    "{tier:?} div normal lane {i}: got {}, expected {}",
                    out_div[i], ref_div
                );
                assert!(
                    (out_rcp[i] - ref_rcp).abs() <= 1e-5 * ref_rcp.abs().max(1.0),
                    "{tier:?} rcp normal lane {i}: got {}, expected {}",
                    out_rcp[i], ref_rcp
                );
            }
        }
    }
}

#[test]
fn v2003_fp_exact_div_matches_ieee754_bits_on_subnormals() {
    let a: [f32; 6] = [1.0, 1.0, -1.0, -1.0, 6.0, 0.0];
    let b: [f32; 6] = [1.4e-45, 1.0e-40, 1.4e-45, -1.4e-45, 2.0, 1.4e-45];

    let (ex512, ex256) = compile_both_tiers(EXACT_DIV_KP);
    for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
        let reg = RuntimeRegistry::with_tier_override(tier);
        let (k, c) = reg
            .register_kasm_text_variants("v2003_exact_div", &[ex512.as_str(), ex256.as_str()])
            .expect("register exact_div");
        let h = GenericCtxHandle::new(k, &c).expect("ctx exact_div");
        let mut out = [0.0f32; 6];
        h.call()
            .ro_slice("a", &a)
            .unwrap()
            .ro_slice("b", &b)
            .unwrap()
            .rw_slice("out", &mut out)
            .unwrap()
            .u64("n", a.len() as u64)
            .unwrap()
            .run_void()
            .expect("run exact_div");

        for i in 0..a.len() {
            let expected = a[i] / b[i];
            assert_eq!(
                out[i].to_bits(),
                expected.to_bits(),
                "{tier:?} exact_div lane {i}: got {} (0x{:08x}), expected {} (0x{:08x})",
                out[i],
                out[i].to_bits(),
                expected,
                expected.to_bits()
            );
        }
    }
}
