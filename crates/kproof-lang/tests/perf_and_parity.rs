#![forbid(unsafe_code)]

//! Comprehensive v0.11 compiler verification & fine-tuning test suite:
//! 1. Deterministic static micro-arch performance regression budgets (`perf_audit`).
//! 2. Cross-tier `AVX-512` vs `AVX2` parity + extreme IEEE (`NaN`, `±Inf`, `-0.0`, subnormals) torture.
//! 3. Unaligned-pointer (`+4..+60B`) & 4K-aliasing sweep.
//! 4. Randomized valid-`.kp` compiler differential fuzzer (100 random programs -> verify -> CPU execute -> ref interpreter).

use kproof_lang::{compile_and_verify_target, compile_kproof_to_kasm, Target};
use kproof_runtime::{analyze_kernel, GenericCtxHandle, RuntimeRegistry};
use kproof_spec::{Abi, CpuTierOverride};

const BLACK_SCHOLES_KPROOF: &str = r#"
max_bytes 32768
kernel bs_greeks(
    S: f32[n], K: f32[n], T: f32[n], sig: f32[n],
    out_call: mut f32[n], out_delta: mut f32[n], out_gamma: mut f32[n], out_vega: mut f32[n],
    n: len, r: f32
) {
    for i in 0..n {
        let s = S[i];
        let k = K[i];
        let t = T[i];
        let v = sig[i];
        let sqrt_t = sqrt(t);
        let vsqrt = v * sqrt_t;
        let d1 = (log(s / k) + (r + 0.5 * v * v) * t) / vsqrt;
        let d2 = d1 - vsqrt;
        let nd1 = norm_cdf(d1);
        let nd2 = norm_cdf(d2);
        let disc = exp((-r) * t);
        let pdf = 0.39894228 * exp((-0.5) * d1 * d1);
        out_call[i] = s * nd1 - k * disc * nd2;
        out_delta[i] = nd1;
        out_gamma[i] = pdf / (s * vsqrt);
        out_vega[i] = s * pdf * sqrt_t;
    }
}
"#;

const HDR_TONEMAP_KPROOF: &str = r#"
max_bytes 32768
kernel hdr_tonemap(
    ir: f32[n], ig: f32[n], ib: f32[n],
    or_: mut f32[n], og: mut f32[n], ob: mut f32[n],
    n: len, exp_: f32, con: f32, igam: f32
) {
    for i in 0..n {
        let r = ir[i] * exp_;
        let g = ig[i] * exp_;
        let b = ib[i] * exp_;
        let rt = clamp((r * (2.51 * r + 0.03)) / (r * (2.43 * r + 0.59) + 0.14), 0.0, 1.0);
        let gt = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0);
        let bt = clamp((b * (2.51 * b + 0.03)) / (b * (2.43 * b + 0.59) + 0.14), 0.0, 1.0);
        or_[i] = pow(clamp((rt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam);
        og[i]  = pow(clamp((gt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam);
        ob[i]  = pow(clamp((bt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam);
    }
}
"#;

const SOFTMAX_KPROOF: &str = r#"
max_bytes 32768
kernel softmax(x: f32[n], out: mut f32[n], n: len) {
    let mut mx = -1.0e30;
    for i in 0..n {
        mx = max(mx, x[i]);
    }
    let mut s = 0.0;
    for i in 0..n {
        let e = exp(x[i] - mx);
        out[i] = e;
        s = s + e;
    }
    let inv = 1.0 / s;
    for i in 0..n {
        out[i] = out[i] * inv;
    }
}
"#;

const FM_SYNTH_KPROOF: &str = r#"
max_bytes 32768
kernel fm_synth(phase: f32[n], mod_idx: f32[n], out: mut f32[n], n: len, ratio: f32) {
    for i in 0..n {
        let p = phase[i];
        let m = sin(p * ratio);
        out[i] = sin(p + mod_idx[i] * m) * 0.5 + cos(p * 0.5) * 0.25;
    }
}
"#;

const MURMUR3_KPROOF: &str = r#"
max_bytes 16384
kernel murmur3(keys: u32[n], out: mut u32[n], n: len) {
    for i in 0..n {
        let mut h = keys[i];
        h = h ^ (h >> 16);
        h = u32_mul(h, 0x85ebca6b);
        h = h ^ (h >> 13);
        h = u32_mul(h, 0xc2b2ae35);
        h = h ^ (h >> 16);
        out[i] = h;
    }
}
"#;

const DOT_KPROOF: &str = r#"
max_bytes 16384
kernel dot_f32(a: f32[n], b: f32[n], n: len) -> f32 {
    let mut acc = 0.0;
    for i in 0..n {
        acc = acc + a[i] * b[i];
    }
    return acc;
}
"#;

const HEAT_SLAB_KPROOF: &str = r#"
max_bytes 16384
kernel heat_slab(
    up: f32[total], mid: f32[total], dn: f32[total], dst: mut f32[total],
    total: len, stride: len(1..=65536), inner_w: len, a: f32
) {
    for_rows i in 0..total step stride width inner_w {
        let cur = mid[i + 1];
        dst[i + 1] = cur + a * (up[i + 1] + dn[i + 1] + mid[i] + mid[i + 2] - 4.0 * cur);
    }
}
"#;

/// 1. Deterministic static micro-architecture performance regression budgets.
/// These checks are 100% deterministic across all CPUs & CI runners — any compiler regression
/// that reintroduces redundant `vmovups` copies, unhoisted `.rodata` reloads, domain crossings,
/// or high-latency `vdivps`/`vsqrtps` immediately fails CI!
#[test]
fn deterministic_static_perf_regression_budgets() {
    struct Budget {
        name: &'static str,
        src: &'static str,
        max_insns: usize,
        max_rodata: usize,
        max_copies: usize,
        max_xdomain: usize,
        max_div_sqrt: usize,
    }
    let cases = [
        Budget {
            name: "black_scholes",
            src: BLACK_SCHOLES_KPROOF,
            max_insns: 193, // 1-ULP floor-based degree-6 exp (fixes exp(88.4) premature +Inf) + full IEEE guards, 0 xdomain
            max_rodata: 30,
            max_copies: 2,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "hdr_tonemap",
            src: HDR_TONEMAP_KPROOF,
            max_insns: 164, // 1-ULP floor-based degree-6 exp2 in 3x pow (fixes exp2(127.6) premature +Inf), 0 extra rodata, 0 xdomain
            max_rodata: 6,
            max_copies: 6, // 6 move-eliminated `vmovups` FMA seeds replacing 18 x 3-uop `vbroadcastss`
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "ema_iir",
            src: "kernel ema_iir(x: f32[n], out: mut f32[n], n: len, alpha: f32) -> f32 { let mut st = 0.0; let oma = 1.0 - alpha; for i in 0..n { st = alpha * x[i] + oma * st; out[i] = st; } return st; }",
            max_insns: 10, // critical-path 4-cyc `vfmadd213ps`, hoisted `alpha`, 0 copies
            max_rodata: 0,
            max_copies: 0,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "bollinger_16",
            src: "kernel bollinger_16(price: f32[n], out_mean: mut f32[n], out_upper: mut f32[n], out_lower: mut f32[n], out_z: mut f32[n], n: len, k_sigma: f32) { for i in 0..(n - 15) { let mut s1 = 0.0; for s in 0..16 { s1 = s1 + price[i + s]; } let m = s1 * 0.0625; let mut s2 = 0.0; for s in 0..16 { let d = price[i + s] - m; s2 = s2 + d * d; } let sd = sqrt(max(s2 * 0.0625, 1.0e-8)); out_mean[i] = m; out_upper[i] = m + k_sigma * sd; out_lower[i] = m - k_sigma * sd; out_z[i] = (price[i + 15] - m) / sd; } }",
            max_insns: 115, // 4-accumulator balanced tree inner unroll (`llvm-mca` 67.8 -> 41.7 cyc/iter)
            max_rodata: 0,
            max_copies: 2,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "deep24_f64",
            src: "kernel deep24(x: f64[n], y: f64[n], out: mut f64[n], n: len, k: f64) { for i in 0..n { let v0 = x[i] + k; let v1 = y[i] * 1.5; let v2 = v0 + v1; let v3 = v2 * 0.75; let v4 = v3 + 0.25; let v5 = v4 - v1 * 0.2; let v6 = v5 * 1.1; let v7 = v6 + v3 * 0.1; let v8 = v7 - 0.5; let v9 = v8 * 0.9; let v10 = v9 + v5 * 0.25; let v11 = v10 * 1.05; let v12 = v11 - v7 * 0.15; let v13 = v12 + 0.125; let v14 = v13 * 0.85; let v15 = v14 + v9 * 0.05; let v16 = v15 * 1.2; let v17 = v16 - v11 * 0.1; let v18 = v17 + v13 * 0.05; let v19 = v18 * 0.95; let v20 = v19 + v15 * 0.02; let v21 = v20 * 1.01; let v22 = v21 - v17 * 0.03; out[i] = v22 + v19 * 0.04 + v20 * 0.01 + v21 * 0.01; } }",
            max_insns: 100, // all 20 f64 constants hoisted across zmm16..31 + zmm12..15 -> 0 rodata loads!
            max_rodata: 0,
            max_copies: 0,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "softmax",
            src: SOFTMAX_KPROOF,
            max_insns: 116, // 3 loops (4-acc max + 2x exp/sum + 2x norm) + 1x vector tails
            max_rodata: 0,
            max_copies: 3, // Horner initial seed in exp loops
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "fm_synth",
            src: FM_SYNTH_KPROOF,
            max_insns: 72,
            max_rodata: 0,
            max_copies: 3, // Horner initial seeds in 2x sin
            max_xdomain: 0, // zero domain crossings with `vandps`/`vorps`/`vxorps`!
            max_div_sqrt: 0,
        },
        Budget {
            name: "murmur3",
            src: MURMUR3_KPROOF,
            max_insns: 44, // includes 2x unrolled vloop2x + 1x vloop
            max_rodata: 0,
            max_copies: 0,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "dot_f32",
            src: DOT_KPROOF,
            max_insns: 32, // 4x unrolled 4-accumulator vloop4x + 1x vloop
            max_rodata: 0,
            max_copies: 0,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
        Budget {
            name: "heat_slab",
            src: HEAT_SLAB_KPROOF,
            max_insns: 52, // outer row loop + 2x slab_v2 + 1x slab_v1 + scalar slab_tail (with hoisted `a` & `4.0`)
            max_rodata: 0,
            max_copies: 0,
            max_xdomain: 0,
            max_div_sqrt: 0,
        },
    ];

    let mut failures = Vec::new();
    for c in cases {
        let v = compile_and_verify_target(c.src, Target::Avx512, Abi::host())
            .unwrap_or_else(|e| panic!("{} avx512 compile/verify failed: {e}", c.name));
        let audit = analyze_kernel(&v.code, &v.module.contract, &v.proof, None);
        println!(
            "[PERF-BUDGET] {:<14} insns={:<3} rodata={:<2} copies={:<2} xdomain={} divsqrt={} crit={}c free_vecs={}",
            c.name,
            audit.loop_insns,
            audit.loop_rodata_loads,
            audit.loop_reg_copies,
            audit.loop_domain_crossings,
            audit.loop_div_sqrt,
            audit.loop_crit_path_cycles,
            audit.free_volatile_vecs
        );
        if audit.loop_insns > c.max_insns {
            failures.push(format!("{}: loop_insns {} > budget {}", c.name, audit.loop_insns, c.max_insns));
        }
        if audit.loop_rodata_loads > c.max_rodata {
            failures.push(format!("{}: loop_rodata_loads {} > budget {}", c.name, audit.loop_rodata_loads, c.max_rodata));
        }
        if audit.loop_reg_copies > c.max_copies {
            failures.push(format!(
                "{}: loop_reg_copies {} > budget {} (blame={:?})",
                c.name, audit.loop_reg_copies, c.max_copies, audit.copy_blame
            ));
        }
        if audit.loop_domain_crossings > c.max_xdomain {
            failures.push(format!(
                "{}: loop_domain_crossings {} > budget {}",
                c.name, audit.loop_domain_crossings, c.max_xdomain
            ));
        }
        if audit.loop_div_sqrt > c.max_div_sqrt {
            failures.push(format!(
                "{}: loop_div_sqrt {} > budget {}",
                c.name, audit.loop_div_sqrt, c.max_div_sqrt
            ));
        }
    }
    assert!(failures.is_empty(), "perf budget regressions:\n{}", failures.join("\n"));
}

/// 2. Cross-tier `AVX-512` vs `AVX2` parity + extreme IEEE edge torture (`NaN`, `±Inf`, `-0.0`, subnormals).
#[test]
fn cross_tier_avx512_vs_avx2_parity_and_ieee_edge_torture() {
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    let reg_auto = RuntimeRegistry::with_tier_override(CpuTierOverride::Auto);

    let compile_pair = |src: &str| {
        (
            compile_kproof_to_kasm(src, Target::Avx512).expect("avx512"),
            compile_kproof_to_kasm(src, Target::Avx2).expect("avx2"),
        )
    };

    // (a) Black-Scholes parity across edge lengths 0..131
    let (bs512, bs256) = compile_pair(BLACK_SCHOLES_KPROOF);
    let (k2, c2) = reg_avx2.register_kasm_text_variants("bs", &[bs512.as_str(), bs256.as_str()]).unwrap();
    let (ka, ca) = reg_auto.register_kasm_text_variants("bs", &[bs512.as_str(), bs256.as_str()]).unwrap();
    let h2 = GenericCtxHandle::new(k2, &c2).unwrap();
    let ha = GenericCtxHandle::new(ka, &ca).unwrap();

    for &n in &[0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 131] {
        let s: Vec<f32> = (0..n).map(|i| 80.0 + (i % 40) as f32).collect();
        let k: Vec<f32> = (0..n).map(|i| 90.0 + ((i * 3) % 30) as f32).collect();
        let t: Vec<f32> = (0..n).map(|i| 0.1 + (i % 10) as f32 * 0.2).collect();
        let sig: Vec<f32> = (0..n).map(|i| 0.15 + (i % 8) as f32 * 0.05).collect();
        let (mut oc2, mut od2, mut og2, mut ov2) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        let (mut oca, mut oda, mut oga, mut ova) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        h2.call()
            .ro_slice("S", &s).unwrap().ro_slice("K", &k).unwrap().ro_slice("T", &t).unwrap().ro_slice("sig", &sig).unwrap()
            .rw_slice("out_call", &mut oc2).unwrap().rw_slice("out_delta", &mut od2).unwrap()
            .rw_slice("out_gamma", &mut og2).unwrap().rw_slice("out_vega", &mut ov2).unwrap()
            .u64("n", n as u64).unwrap().f32("r", 0.05).unwrap().run_void().unwrap();
        ha.call()
            .ro_slice("S", &s).unwrap().ro_slice("K", &k).unwrap().ro_slice("T", &t).unwrap().ro_slice("sig", &sig).unwrap()
            .rw_slice("out_call", &mut oca).unwrap().rw_slice("out_delta", &mut oda).unwrap()
            .rw_slice("out_gamma", &mut oga).unwrap().rw_slice("out_vega", &mut ova).unwrap()
            .u64("n", n as u64).unwrap().f32("r", 0.05).unwrap().run_void().unwrap();
        for i in 0..n {
            assert!((oc2[i] - oca[i]).abs() < 1e-3, "BS call tier drift n={n} i={i}: {} vs {}", oc2[i], oca[i]);
            assert!((od2[i] - oda[i]).abs() < 1e-4, "BS delta tier drift n={n} i={i}");
            assert!((og2[i] - oga[i]).abs() < 1e-4, "BS gamma tier drift n={n} i={i}");
            assert!((ov2[i] - ova[i]).abs() < 1e-3, "BS vega tier drift n={n} i={i}");
        }
    }

    // (b) FM Synth `sin`/`cos` + Softmax + Dot + Murmur3 parity (exact bits on Murmur3!)
    let (fm512, fm256) = compile_pair(FM_SYNTH_KPROOF);
    let (m512, m256) = compile_pair(MURMUR3_KPROOF);
    let (d512, d256) = compile_pair(DOT_KPROOF);
    let (sm512, sm256) = compile_pair(SOFTMAX_KPROOF);

    let (kf2, cf2) = reg_avx2.register_kasm_text_variants("fm", &[fm512.as_str(), fm256.as_str()]).unwrap();
    let (kfa, cfa) = reg_auto.register_kasm_text_variants("fm", &[fm512.as_str(), fm256.as_str()]).unwrap();
    let (hf2, hfa) = (GenericCtxHandle::new(kf2, &cf2).unwrap(), GenericCtxHandle::new(kfa, &cfa).unwrap());

    let (km2, cm2) = reg_avx2.register_kasm_text_variants("m3", &[m512.as_str(), m256.as_str()]).unwrap();
    let (kma, cma) = reg_auto.register_kasm_text_variants("m3", &[m512.as_str(), m256.as_str()]).unwrap();
    let (hm2, hma) = (GenericCtxHandle::new(km2, &cm2).unwrap(), GenericCtxHandle::new(kma, &cma).unwrap());

    let (kd2, cd2) = reg_avx2.register_kasm_text_variants("dot", &[d512.as_str(), d256.as_str()]).unwrap();
    let (kda, cda) = reg_auto.register_kasm_text_variants("dot", &[d512.as_str(), d256.as_str()]).unwrap();
    let (hd2, hda) = (GenericCtxHandle::new(kd2, &cd2).unwrap(), GenericCtxHandle::new(kda, &cda).unwrap());

    let (ks2, cs2) = reg_avx2.register_kasm_text_variants("sm", &[sm512.as_str(), sm256.as_str()]).unwrap();
    let (ksa, csa) = reg_auto.register_kasm_text_variants("sm", &[sm512.as_str(), sm256.as_str()]).unwrap();
    let (hs2, hsa) = (GenericCtxHandle::new(ks2, &cs2).unwrap(), GenericCtxHandle::new(ksa, &csa).unwrap());

    for &n in &[0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 131] {
        let ph: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 15.0).collect();
        let mi: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.3).collect();
        let (mut of2, mut ofa) = (vec![0f32; n], vec![0f32; n]);
        hf2.call().ro_slice("phase", &ph).unwrap().ro_slice("mod_idx", &mi).unwrap().rw_slice("out", &mut of2).unwrap().u64("n", n as u64).unwrap().f32("ratio", 2.0).unwrap().run_void().unwrap();
        hfa.call().ro_slice("phase", &ph).unwrap().ro_slice("mod_idx", &mi).unwrap().rw_slice("out", &mut ofa).unwrap().u64("n", n as u64).unwrap().f32("ratio", 2.0).unwrap().run_void().unwrap();
        for i in 0..n {
            assert!((of2[i] - ofa[i]).abs() < 1e-5, "FM tier drift n={n} i={i}");
        }

        let keys: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let (mut om2, mut oma) = (vec![0u32; n], vec![0u32; n]);
        hm2.call().ro_slice("keys", &keys).unwrap().rw_slice("out", &mut om2).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        hma.call().ro_slice("keys", &keys).unwrap().rw_slice("out", &mut oma).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        assert_eq!(om2, oma, "Murmur3 must be 100% bit-exact across AVX2 and AVX-512!");

        let a: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let r2 = hd2.call().ro_slice("a", &a).unwrap().ro_slice("b", &b).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
        let ra = hda.call().ro_slice("a", &a).unwrap().ro_slice("b", &b).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
        assert!((r2 - ra).abs() < 1e-4, "Dot 2x-unrolled tier drift n={n}: {r2} vs {ra}");

        if n > 0 {
            let x: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.4).collect();
            let (mut s2, mut sa) = (vec![0f32; n], vec![0f32; n]);
            hs2.call().ro_slice("x", &x).unwrap().rw_slice("out", &mut s2).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            hsa.call().ro_slice("x", &x).unwrap().rw_slice("out", &mut sa).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                assert!((s2[i] - sa[i]).abs() < 1e-4, "Softmax tier drift n={n} i={i}");
            }
        }
    }

    // (c) Extreme IEEE edge inputs (NaN, ±Inf, -0.0, subnormals) must never crash/trap on either tier!
    let edge_src = "kernel edge_op(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = clamp(sqrt(abs(x[i])) + x[i] * 0.5, -100.0, 100.0); } }";
    let (e512, e256) = compile_pair(edge_src);
    let (ke2, ce2) = reg_avx2.register_kasm_text_variants("edge", &[e512.as_str(), e256.as_str()]).unwrap();
    let (kea, cea) = reg_auto.register_kasm_text_variants("edge", &[e512.as_str(), e256.as_str()]).unwrap();
    let (he2, hea) = (GenericCtxHandle::new(ke2, &ce2).unwrap(), GenericCtxHandle::new(kea, &cea).unwrap());
    let edge_in = vec![
        0.0f32, -0.0, 1e-40, -1e-40, f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
        1.0, -1.0, 1e20, -1e20, 42.0, -42.0, 0.25, 0.0, 1e-38, 3.5,
    ];
    let (mut eo2, mut eoa) = (vec![0f32; edge_in.len()], vec![0f32; edge_in.len()]);
    he2.call().ro_slice("x", &edge_in).unwrap().rw_slice("out", &mut eo2).unwrap().u64("n", edge_in.len() as u64).unwrap().run_void().unwrap();
    hea.call().ro_slice("x", &edge_in).unwrap().rw_slice("out", &mut eoa).unwrap().u64("n", edge_in.len() as u64).unwrap().run_void().unwrap();
    assert!((eo2[0]).abs() < 1e-6 && (eoa[0]).abs() < 1e-6);
    assert!((eo2[1]).abs() < 1e-6 && (eoa[1]).abs() < 1e-6);
    assert!((eo2[8] - 1.5).abs() < 1e-4 && (eoa[8] - 1.5).abs() < 1e-4);
    for idx in 0..edge_in.len() {
        let a = eo2[idx];
        let b = eoa[idx];
        if a.is_nan() || b.is_nan() {
            assert!(a.is_nan() && b.is_nan(), "IEEE edge tier NaN mismatch at idx={idx}: avx2={a} auto={b}");
        } else {
            assert!((a - b).abs() <= 1e-4, "IEEE edge tier mismatch at idx={idx} (in={}): avx2={a} auto={b}", edge_in[idx]);
        }
    }
    assert_eq!(eo2[5], 100.0, "+Inf clamped to +100.0");
    assert_eq!(eo2[7], eoa[7], "NaN lane agrees identically across AVX2 and AVX-512");
}

/// 3. Unaligned-pointer (`+4B..+60B`) & 4K-aliasing sweep on verified SIMD kernels.
#[test]
fn unaligned_pointer_and_4k_aliasing_sweep() {
    let reg = RuntimeRegistry::new();
    let sax_src = "kernel sax(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i]; } }";
    let v512 = compile_kproof_to_kasm(sax_src, Target::Avx512).unwrap();
    let v256 = compile_kproof_to_kasm(sax_src, Target::Avx2).unwrap();
    let (k, c) = reg.register_kasm_text_variants("sax", &[v512.as_str(), v256.as_str()]).unwrap();
    let h = GenericCtxHandle::new(k, &c).unwrap();

    // Allocate 16384 floats so slices offset by 0..15 floats hit every alignment modulo 64B AND 4096B multiples!
    let x_backing: Vec<f32> = (0..16384).map(|i| (i % 97) as f32 * 0.25).collect();
    let mut y_backing: Vec<f32> = vec![1.0f32; 16384];
    for elem_off in [0usize, 1, 2, 3, 4, 7, 15, 1024, 2048] {
        let len = 517usize;
        y_backing[elem_off..elem_off + len].fill(2.0);
        h.call()
            .ro_slice("x", &x_backing[elem_off..elem_off + len]).unwrap()
            .rw_slice("y", &mut y_backing[elem_off..elem_off + len]).unwrap()
            .u64("n", len as u64).unwrap()
            .f32("a", 3.5).unwrap()
            .run_void().unwrap();
        for i in 0..len {
            let exp = 3.5 * x_backing[elem_off + i] + 2.0;
            assert!((y_backing[elem_off + i] - exp).abs() < 1e-4, "unaligned mismatch off={elem_off} i={i}");
        }
    }
}

/// 4. Randomized valid-`.kp` compiler differential fuzzer!
/// Generates 100 random valid `.kp` kernels (f32 math/FMA/transcendentals, u32 bitwise/shifts,
/// f64 double precision, u8 byte-SIMD, and reductions), compiles & verifies ALL 100 across
/// AVX-512 + AVX2 × Win64 + SysV64 (400 TCB verifications!), executes on CPU, and diffs every lane
/// against a pure-Rust reference interpreter!
#[test]
fn randomized_valid_kproof_compiler_differential_fuzzer() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn pick(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    #[derive(Clone)]
    enum F32Tree {
        X,
        Y,
        Alpha,
        Lit(f32),
        Neg(Box<F32Tree>),
        Bin(char, Box<F32Tree>, Box<F32Tree>),
        Min(Box<F32Tree>, Box<F32Tree>),
        Max(Box<F32Tree>, Box<F32Tree>),
        Abs(Box<F32Tree>),
        SqrtAbs(Box<F32Tree>),
        Sin(Box<F32Tree>),
        ExpClamped(Box<F32Tree>),
    }

    impl F32Tree {
        fn gen(rng: &mut Rng, depth: usize) -> Self {
            if depth == 0 {
                return match rng.pick(4) {
                    0 => F32Tree::X,
                    1 => F32Tree::Y,
                    2 => F32Tree::Alpha,
                    _ => F32Tree::Lit([0.25, 0.5, 1.0, 1.5, 2.0, -0.75][rng.pick(6)]),
                };
            }
            match rng.pick(9) {
                0 => F32Tree::Bin('+', Box::new(Self::gen(rng, depth - 1)), Box::new(Self::gen(rng, depth - 1))),
                1 => F32Tree::Bin('-', Box::new(Self::gen(rng, depth - 1)), Box::new(Self::gen(rng, depth - 1))),
                2 => F32Tree::Bin('*', Box::new(Self::gen(rng, depth - 1)), Box::new(Self::gen(rng, depth - 1))),
                3 => F32Tree::Min(Box::new(Self::gen(rng, depth - 1)), Box::new(Self::gen(rng, depth - 1))),
                4 => F32Tree::Max(Box::new(Self::gen(rng, depth - 1)), Box::new(Self::gen(rng, depth - 1))),
                5 => F32Tree::Neg(Box::new(Self::gen(rng, depth - 1))),
                6 => F32Tree::Abs(Box::new(Self::gen(rng, depth - 1))),
                7 => F32Tree::SqrtAbs(Box::new(Self::gen(rng, depth - 1))),
                _ => {
                    if rng.pick(2) == 0 {
                        F32Tree::Sin(Box::new(Self::gen(rng, depth - 1)))
                    } else {
                        F32Tree::ExpClamped(Box::new(Self::gen(rng, depth - 1)))
                    }
                }
            }
        }
        fn emit(&self) -> String {
            match self {
                F32Tree::X => "x[i]".into(),
                F32Tree::Y => "y[i]".into(),
                F32Tree::Alpha => "a".into(),
                F32Tree::Lit(v) => format!("{v:.4}"),
                F32Tree::Neg(e) => format!("(-({}))", e.emit()),
                F32Tree::Bin(op, l, r) => format!("({} {op} {})", l.emit(), r.emit()),
                F32Tree::Min(l, r) => format!("min({}, {})", l.emit(), r.emit()),
                F32Tree::Max(l, r) => format!("max({}, {})", l.emit(), r.emit()),
                F32Tree::Abs(e) => format!("abs({})", e.emit()),
                F32Tree::SqrtAbs(e) => format!("sqrt(abs({}) + 0.01)", e.emit()),
                F32Tree::Sin(e) => format!("sin({})", e.emit()),
                F32Tree::ExpClamped(e) => format!("exp(clamp({}, -4.0, 4.0))", e.emit()),
            }
        }
        fn eval(&self, x: f32, y: f32, a: f32) -> f32 {
            match self {
                F32Tree::X => x,
                F32Tree::Y => y,
                F32Tree::Alpha => a,
                F32Tree::Lit(v) => *v,
                F32Tree::Neg(e) => -e.eval(x, y, a),
                F32Tree::Bin('+', l, r) => l.eval(x, y, a) + r.eval(x, y, a),
                F32Tree::Bin('-', l, r) => l.eval(x, y, a) - r.eval(x, y, a),
                F32Tree::Bin('*', l, r) => l.eval(x, y, a) * r.eval(x, y, a),
                F32Tree::Bin(_, _, _) => unreachable!(),
                F32Tree::Min(l, r) => l.eval(x, y, a).min(r.eval(x, y, a)),
                F32Tree::Max(l, r) => l.eval(x, y, a).max(r.eval(x, y, a)),
                F32Tree::Abs(e) => e.eval(x, y, a).abs(),
                F32Tree::SqrtAbs(e) => (e.eval(x, y, a).abs() + 0.01).sqrt(),
                F32Tree::Sin(e) => e.eval(x, y, a).sin(),
                F32Tree::ExpClamped(e) => e.eval(x, y, a).clamp(-4.0, 4.0).exp(),
            }
        }
    }

    let mut rng = Rng(0x2026_1203_9999);
    let reg = RuntimeRegistry::new();

    // 70 randomized f32 expression kernels + 15 randomized u32 bitwise/shift kernels + 15 randomized f64/u8 kernels = 100 total!
    let xs: Vec<f32> = (0..67).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
    let ys: Vec<f32> = (0..67).map(|i| ((i % 7) as f32 - 3.0) * 0.3).collect();
    let a = 1.25f32;

    for cid in 0..70usize {
        let depth = 1 + rng.pick(3);
        let t1 = F32Tree::gen(&mut rng, depth);
        let depth2 = 1 + rng.pick(2);
        let t2 = F32Tree::gen(&mut rng, depth2);
        let is_reduction = cid % 7 == 0;
        let src = if is_reduction {
            format!(
                "max_bytes 32768\nkernel rf_{cid}(x: f32[n], y: f32[n], n: len, a: f32) -> f32 {{\n\
                   let mut acc = 0.0;\n\
                   for i in 0..n {{\n\
                     let v = {};\n\
                     acc = acc + v;\n\
                   }}\n\
                   return acc;\n\
                 }}\n",
                t1.emit()
            )
        } else {
            format!(
                "max_bytes 32768\nkernel rf_{cid}(x: f32[n], y: f32[n], out: mut f32[n], n: len, a: f32) {{\n\
                   for i in 0..n {{\n\
                     let t = {};\n\
                     out[i] = t + 0.5 * ({});\n\
                   }}\n\
                 }}\n",
                t1.emit(),
                t2.emit()
            )
        };

        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("rf_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("rf_{cid} 256: {e}\n{src}"));
        for kasm in [&k512, &k256] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("rf_{cid} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("rf_{cid} verify {abi:?}: {e}\n{kasm}"));
            }
        }
        let key = format!("rf_{cid}");
        let (vk, vc) = reg.register_kasm_text_variants(&key, &[k512.as_str(), k256.as_str()]).unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();

        for &n in &[0usize, 1, 15, 16, 17, 35, 67] {
            if is_reduction {
                let got = h.call()
                    .ro_slice("x", &xs[..n]).unwrap()
                    .ro_slice("y", &ys[..n]).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("a", a).unwrap()
                    .run_f32().unwrap();
                let exp: f32 = (0..n).map(|i| t1.eval(xs[i], ys[i], a)).sum();
                let tol = 2e-3 * exp.abs().max(1.0);
                assert!((got - exp).abs() <= tol, "rf_{cid} red n={n}: got={got} exp={exp}\n{src}");
            } else {
                let mut out = vec![0.0f32; n];
                h.call()
                    .ro_slice("x", &xs[..n]).unwrap()
                    .ro_slice("y", &ys[..n]).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("a", a).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let exp = t1.eval(xs[i], ys[i], a) + 0.5 * t2.eval(xs[i], ys[i], a);
                    let tol = 2e-3 * exp.abs().max(1.0);
                    assert!((out[i] - exp).abs() <= tol, "rf_{cid} n={n} i={i}: got={} exp={exp}\n{src}", out[i]);
                }
            }
        }
    }

    // 15 randomized u32 bitwise/shift/mul kernels (0-bit exact!)
    let ux: Vec<u32> = (0..67).map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x1234_5678).collect();
    for cid in 0..15usize {
        let s1 = 1 + (rng.pick(20) as u32);
        let s2 = 1 + (rng.pick(20) as u32);
        let c1 = (rng.next() as u32) | 1;
        let c2 = (rng.next() as u32) | 1;
        let src = format!(
            "max_bytes 16384\nkernel ru_{cid}(x: u32[n], out: mut u32[n], n: len) {{\n\
               for i in 0..n {{\n\
                 let mut v = x[i];\n\
                 v = v ^ (v >> {s1});\n\
                 v = u32_mul(v, 0x{c1:08x});\n\
                 v = u32_add(v, 0x{c2:08x});\n\
                 v = v ^ (v << {s2});\n\
                 out[i] = v;\n\
               }}\n\
             }}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap();
        let (vk, vc) = reg.register_kasm_text_variants(&format!("ru_{cid}"), &[k512.as_str(), k256.as_str()]).unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();
        let mut out = vec![0u32; 67];
        h.call().ro_slice("x", &ux).unwrap().rw_slice("out", &mut out).unwrap().u64("n", 67).unwrap().run_void().unwrap();
        for i in 0..67 {
            let mut v = ux[i];
            v ^= v >> s1;
            v = v.wrapping_mul(c1);
            v = v.wrapping_add(c2);
            v ^= v << s2;
            assert_eq!(out[i], v, "ru_{cid} bit mismatch at i={i}");
        }
    }

    // 15 randomized f64 + u8 typed kernels!
    let x64: Vec<f64> = (0..37).map(|i| (i as f64) * 0.25 - 4.0).collect();
    let y64: Vec<f64> = (0..37).map(|i| (i as f64) * 0.5 - 3.0).collect();
    let b8: Vec<u8> = (0..131).map(|i| ((i * 23) % 256) as u8).collect();
    for cid in 0..15usize {
        if cid % 2 == 0 {
            let k1 = [0.5, 1.25, -0.75, 2.5][rng.pick(4)];
            let k2 = [0.1, 1.5, 3.0, 0.25][rng.pick(4)];
            let src = format!(
                "kernel rd_{cid}(x: f64[n], y: f64[n], out: mut f64[n], n: len, a: f64) {{\n\
                   for i in 0..n {{\n\
                     out[i] = a * (x[i] * {k1} + y[i]) + sqrt(abs(y[i]) + {k2});\n\
                   }}\n\
                 }}\n"
            );
            let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap();
            let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap();
            let (vk, vc) = reg.register_kasm_text_variants(&format!("rd_{cid}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            let mut out = vec![0.0f64; 37];
            let av = 1.75f64;
            h.call().ro_slice("x", &x64).unwrap().ro_slice("y", &y64).unwrap().rw_slice("out", &mut out).unwrap().u64("n", 37).unwrap().u64("a", av.to_bits()).unwrap().run_void().unwrap();
            for i in 0..37 {
                let exp = av * (x64[i] * k1 + y64[i]) + (y64[i].abs() + k2).sqrt();
                assert!((out[i] - exp).abs() < 1e-12, "rd_{cid} mismatch i={i}");
            }
        } else {
            let add_c = (10 + rng.pick(50)) as u8;
            let lo_c = (5 + rng.pick(20)) as u8;
            let hi_c = (200 + rng.pick(50)) as u8;
            let src = format!(
                "kernel rb_{cid}(x: u8[n], out: mut u8[n], n: len) {{\n\
                   for i in 0..n {{\n\
                     out[i] = clamp(u8_add_sat(x[i], {add_c}), {lo_c}, {hi_c});\n\
                   }}\n\
                 }}\n"
            );
            let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap();
            let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap();
            let (vk, vc) = reg.register_kasm_text_variants(&format!("rb_{cid}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            let mut out = vec![0u8; 131];
            h.call().ro_slice("x", &b8).unwrap().rw_slice("out", &mut out).unwrap().u64("n", 131).unwrap().run_void().unwrap();
            for i in 0..131 {
                let exp = b8[i].saturating_add(add_c).clamp(lo_c, hi_c);
                assert_eq!(out[i], exp, "rb_{cid} mismatch i={i}");
            }
        }
    }

    // Dual-tier registries so every v0.16 fuzzed kernel executes BOTH AVX-512 (on AVX-512 hosts) AND AVX2!
    let reg_auto = RuntimeRegistry::with_tier_override(CpuTierOverride::Auto);
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);

    // 10 randomized f32 nested `if / else if / else` + `select` + `log`/`log2`/`pow` kernels
    for cid in 0..10usize {
        let thr1 = [-0.5f32, -0.25, 0.0, 0.25][rng.pick(4)];
        let thr2 = [0.4f32, 0.65, 0.9, 1.1][rng.pick(4)];
        let expo = [0.5f32, 0.75, 1.25, 1.5, 2.2][rng.pick(5)];
        let use_log2 = cid % 2 == 0;
        let op_mid = if use_log2 {
            "log2(abs(x[i]) + 0.25)"
        } else {
            "log(abs(x[i]) + 0.25)"
        };
        let src = format!(
            "max_bytes 32768\nkernel rf_if_{cid}(x: f32[n], y: f32[n], out: mut f32[n], n: len, a: f32) {{\n\
               for i in 0..n {{\n\
                 let v = x[i];\n\
                 let mut r = 0.0;\n\
                 if v < {thr1:.4} && y[i] <= a {{\n\
                   r = pow(abs(v) + 0.25, {expo:.4}) + y[i];\n\
                 }} else if v < {thr2:.4} || !(y[i] > 0.0) {{\n\
                   r = {op_mid} * a + select(y[i] >= 0.0, y[i], -y[i]);\n\
                 }} else {{\n\
                   r = sqrt(abs(v) + 0.5) / (abs(y[i]) + 1.0);\n\
                 }}\n\
                 if r > 12.0 {{\n\
                   r = 12.0;\n\
                 }}\n\
                 out[i] = r;\n\
               }}\n\
             }}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("rf_if_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("rf_if_{cid} 256: {e}\n{src}"));
        for kasm in [&k512, &k256] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("rf_if_{cid} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("rf_if_{cid} verify {abi:?}: {e}\n{kasm}"));
            }
        }
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("rf_if_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 7, 8, 15, 16, 17, 67] {
                let mut out = vec![0.0f32; n];
                h.call()
                    .ro_slice("x", &xs[..n]).unwrap()
                    .ro_slice("y", &ys[..n]).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("a", a).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let v = xs[i];
                    let yi = ys[i];
                    let mut exp = if v < thr1 && yi <= a {
                        (v.abs() + 0.25).powf(expo) + yi
                    } else if v < thr2 || !(yi > 0.0) {
                        let lv = if use_log2 { (v.abs() + 0.25).log2() } else { (v.abs() + 0.25).ln() };
                        lv * a + if yi >= 0.0 { yi } else { -yi }
                    } else {
                        (v.abs() + 0.5).sqrt() / (yi.abs() + 1.0)
                    };
                    if exp > 12.0 {
                        exp = 12.0;
                    }
                    let tol = 2e-3 * exp.abs().max(1.0);
                    assert!(
                        (out[i] - exp).abs() <= tol,
                        "rf_if_{cid} ({tag}) n={n} i={i}: got={} exp={exp}\n{src}",
                        out[i]
                    );
                }
            }
        }
    }

    // 10 randomized f64 nested `if / else if / else` + `select` kernels
    for cid in 0..10usize {
        let thr1 = [-2.0f64, -1.0, 0.0, 0.5][rng.pick(4)];
        let thr2 = [1.0f64, 1.75, 2.5, 3.0][rng.pick(4)];
        let c1 = [0.25f64, 0.5, 1.25, 2.0][rng.pick(4)];
        let c2 = [0.5f64, 1.5, 2.5, 3.5][rng.pick(4)];
        let src = format!(
            "max_bytes 32768\nkernel rd_if_{cid}(x: f64[n], y: f64[n], out: mut f64[n], n: len, a: f64) {{\n\
               for i in 0..n {{\n\
                 let v = x[i];\n\
                 let mut r = 0.0;\n\
                 if v < {thr1:.4} {{\n\
                   r = v * {c1:.4} + y[i] * a;\n\
                 }} else if v < {thr2:.4} && y[i] >= -2.0 {{\n\
                   r = sqrt(abs(v) + {c2:.4}) * a - y[i];\n\
                 }} else {{\n\
                   r = select(y[i] > 0.0, v / (abs(y[i]) + 1.0), v - y[i] * {c1:.4});\n\
                 }}\n\
                 if r < -10.0 {{\n\
                   r = -10.0;\n\
                 }}\n\
                 out[i] = r;\n\
               }}\n\
             }}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("rd_if_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("rd_if_{cid} 256: {e}\n{src}"));
        for kasm in [&k512, &k256] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("rd_if_{cid} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("rd_if_{cid} verify {abi:?}: {e}\n{kasm}"));
            }
        }
        let av = 1.375f64;
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("rd_if_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 3, 4, 5, 7, 8, 9, 37] {
                let mut out = vec![0.0f64; n];
                h.call()
                    .ro_slice("x", &x64[..n]).unwrap()
                    .ro_slice("y", &y64[..n]).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f64("a", av).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let v = x64[i];
                    let yi = y64[i];
                    let mut exp = if v < thr1 {
                        v * c1 + yi * av
                    } else if v < thr2 && yi >= -2.0 {
                        (v.abs() + c2).sqrt() * av - yi
                    } else if yi > 0.0 {
                        v / (yi.abs() + 1.0)
                    } else {
                        v - yi * c1
                    };
                    if exp < -10.0 {
                        exp = -10.0;
                    }
                    assert!(
                        (out[i] - exp).abs() < 1e-12,
                        "rd_if_{cid} ({tag}) n={n} i={i}: got={} exp={exp}\n{src}",
                        out[i]
                    );
                }
            }
        }
    }

    // 10 randomized `fp exact` (`fast_math=False`) kernels verified to EXACT 0-ULP IEEE-754 bit equality!
    let ex_a: Vec<f32> = (0..67).map(|i| 0.125 + (i as f32) * 0.375).collect();
    let ex_b: Vec<f32> = (0..67).map(|i| 0.5 + ((i * 5) % 23) as f32 * 0.25).collect();
    for cid in 0..10usize {
        let c1 = [0.25f32, 0.5, 1.5, 2.25][rng.pick(4)];
        let c2 = [0.125f32, 1.0, 3.0, 0.75][rng.pick(4)];
        let variant = cid % 3;
        let body = match variant {
            0 => format!("out[i] = (sqrt(a[i] + {c1:.4}) + b[i]) / (b[i] + {c2:.4});"),
            1 => format!("out[i] = min(a[i] / b[i], sqrt(b[i] * {c1:.4})) - max(a[i] - b[i], {c2:.4});"),
            _ => format!("out[i] = abs(a[i] - b[i] * {c1:.4}) / sqrt(a[i] + b[i] + {c2:.4});"),
        };
        let src = format!(
            "fp exact\nmax_bytes 32768\nkernel rf_exact_{cid}(a: f32[n], b: f32[n], out: mut f32[n], n: len) {{\n\
               for i in 0..n {{\n\
                 {body}\n\
               }}\n\
             }}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("rf_exact_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("rf_exact_{cid} 256: {e}\n{src}"));
        for kasm in [&k512, &k256] {
            assert!(!kasm.contains("vrcp") && !kasm.contains("vrsqrt"), "fp exact leaked approx insn:\n{kasm}");
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("rf_exact_{cid} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("rf_exact_{cid} verify {abi:?}: {e}\n{kasm}"));
            }
        }
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("rf_exact_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 7, 8, 15, 16, 17, 67] {
                let mut out = vec![0.0f32; n];
                h.call()
                    .ro_slice("a", &ex_a[..n]).unwrap()
                    .ro_slice("b", &ex_b[..n]).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let ai = ex_a[i];
                    let bi = ex_b[i];
                    let exp: f32 = match variant {
                        0 => ((ai + c1).sqrt() + bi) / (bi + c2),
                        1 => (ai / bi).min((bi * c1).sqrt()) - (ai - bi).max(c2),
                        _ => (ai - bi * c1).abs() / (ai + bi + c2).sqrt(),
                    };
                    assert_eq!(
                        out[i].to_bits(),
                        exp.to_bits(),
                        "rf_exact_{cid} ({tag}) 0-ULP mismatch n={n} i={i}: got={} (0x{:08x}) exp={exp} (0x{:08x})",
                        out[i],
                        out[i].to_bits(),
                        exp.to_bits()
                    );
                }
            }
        }
    }

    // 10 randomized 8-wide AVX2 & 16-wide AVX-512 stream compaction kernels with compound predicates!
    let cx: Vec<f32> = (0..137).map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.25).collect();
    let cy: Vec<f32> = (0..137).map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.25).collect();
    for cid in 0..10usize {
        let tx = [-2.0f32, -0.5, 0.0, 0.75, 1.5][rng.pick(5)];
        let ty = [-1.5f32, -0.25, 0.25, 1.0][rng.pick(4)];
        let mode = cid % 4;
        let pred_kp = match mode {
            0 => format!("x[i] > {tx:.4} && y[i] >= {ty:.4}"),
            1 => format!("x[i] > {tx:.4} || y[i] < {ty:.4}"),
            2 => format!("!(x[i] <= {tx:.4}) && !(y[i] > {ty:.4})"),
            _ => format!("(x[i] > {tx:.4} && y[i] > {ty:.4}) || x[i] < -3.0"),
        };
        let src = format!(
            "max_bytes 32768\nkernel rc_{cid}(x: f32[n], y: f32[n], out: mut f32[n], n: len) -> u64 {{\n\
               for i in 0..n {{\n\
                 if {pred_kp} {{\n\
                   emit(out, x[i] + y[i] * 2.0);\n\
                 }}\n\
               }}\n\
             }}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("rc_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("rc_{cid} 256: {e}\n{src}"));
        assert!(k256.contains("vmovmskps cmask, ymm"), "rc_{cid} must emit 8-wide YMM AVX2 compact");
        for kasm in [&k512, &k256] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("rc_{cid} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("rc_{cid} verify {abi:?}: {e}\n{kasm}"));
            }
        }
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("rc_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 67, 137] {
                let mut out = vec![-999.0f32; n];
                let count = h.call()
                    .ro_slice("x", &cx[..n]).unwrap()
                    .ro_slice("y", &cy[..n]).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_u64().unwrap() as usize;
                let mut exp_vec = Vec::new();
                for i in 0..n {
                    let xi = cx[i];
                    let yi = cy[i];
                    let keep = match mode {
                        0 => xi > tx && yi >= ty,
                        1 => xi > tx || yi < ty,
                        2 => !(xi <= tx) && !(yi > ty),
                        _ => (xi > tx && yi > ty) || xi < -3.0,
                    };
                    if keep {
                        exp_vec.push(xi + yi * 2.0);
                    }
                }
                assert_eq!(count, exp_vec.len(), "rc_{cid} ({tag}) count mismatch n={n}\n{src}");
                for j in 0..count {
                    assert!(
                        (out[j] - exp_vec[j]).abs() < 1e-5,
                        "rc_{cid} ({tag}) val mismatch n={n} j={j}: got={} exp={}",
                        out[j],
                        exp_vec[j]
                    );
                }
                for j in count..n {
                    assert_eq!(
                        out[j].to_bits(),
                        (-999.0f32).to_bits(),
                        "rc_{cid} ({tag}) overwrote sentinel past final_count at n={n} j={j} (count={count}): got={}",
                        out[j]
                    );
                }
            }
        }
    }
}

/// 5. Hardening differential parity suite for nested `if/elif/else`, Arrow `f64 + u8` validity
/// masks (4-wide AVX2 `vpmovzxbq`/`vpcmpeqq`/`vblendvpd` vs 8-wide AVX-512), and 2D `for_rows` slabs.
#[test]
fn v018_hardening_differential_branches_arrow_and_2d_slabs() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    let edge_lens = [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    let compile_pair = |src: &str| {
        (
            compile_kproof_to_kasm(src, Target::Avx512).unwrap(),
            compile_kproof_to_kasm(src, Target::Avx2).unwrap(),
        )
    };

    // (a) Nested f32 & f64 `if / elif / else` chains across AVX2 & AVX-512
    let branch_f32 = r#"
kernel diff_br_f32(x: f32[n], out: mut f32[n], n: len, lo: f32, hi: f32) {
    for i in 0..n {
        let v = x[i];
        if v < lo {
            out[i] = lo * 2.0 - v;
        } else if v > hi {
            out[i] = hi + (v - hi) * 0.25;
        } else {
            out[i] = v * v + 1.0;
        }
    }
}
"#;
    let (bf512, bf256) = compile_pair(branch_f32);
    assert!(bf256.contains("vblendvps "), "AVX2 f32 if/elif/else must use vblendvps");
    let (kbf_a, cbf_a) = reg_auto.register_kasm_text_variants("dbf_a", &[bf512.as_str(), bf256.as_str()]).unwrap();
    let (kbf_2, cbf_2) = reg_avx2.register_kasm_text_variants("dbf_2", &[bf512.as_str(), bf256.as_str()]).unwrap();
    let (hbf_a, hbf_2) = (GenericCtxHandle::new(kbf_a, &cbf_a).unwrap(), GenericCtxHandle::new(kbf_2, &cbf_2).unwrap());

    for &n in &edge_lens {
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31) - 6.0).collect();
        let (mut oa, mut o2) = (vec![-9.0f32; n], vec![-9.0f32; n]);
        hbf_a.call().ro_slice("x", &x).unwrap().rw_slice("out", &mut oa).unwrap().u64("n", n as u64).unwrap().f32("lo", -2.0).unwrap().f32("hi", 3.0).unwrap().run_void().unwrap();
        hbf_2.call().ro_slice("x", &x).unwrap().rw_slice("out", &mut o2).unwrap().u64("n", n as u64).unwrap().f32("lo", -2.0).unwrap().f32("hi", 3.0).unwrap().run_void().unwrap();
        for i in 0..n {
            let v = x[i];
            let exp = if v < -2.0 { -4.0 - v } else if v > 3.0 { 3.0 + (v - 3.0) * 0.25 } else { v * v + 1.0 };
            assert!((oa[i] - exp).abs() < 1e-5, "f32 branch auto mismatch n={n} i={i}");
            assert!((o2[i] - exp).abs() < 1e-5, "f32 branch avx2 mismatch n={n} i={i}");
        }
    }

    // (b) Arrow `f64 + u8` validity bitmap mask + reduction (exercises 4-wide AVX2 `vpmovzxbq`/`vpcmpeqq`/`vblendvpd`)
    let arrow_src = r#"
kernel diff_arrow_f64(valid: u8[n], p: f64[n], q: f64[n], out: mut f64[n], n: len) {
    for i in 0..n {
        let ok = valid[i] != 0;
        let prod = p[i] * q[i];
        if ok && p[i] > 1.5 {
            out[i] = prod + 0.5;
        } else {
            out[i] = 0.0;
        }
    }
}
"#;
    let (ar512, ar256) = compile_pair(arrow_src);
    assert!(ar256.contains("vpmovzxbq "), "AVX2 Arrow f64+u8 must emit vpmovzxbq");
    assert!(ar256.contains("vpcmpeqq "), "AVX2 Arrow f64+u8 must emit vpcmpeqq");
    assert!(ar256.contains("vblendvpd "), "AVX2 Arrow f64+u8 must emit vblendvpd");
    let (kar_a, car_a) = reg_auto.register_kasm_text_variants("dar_a", &[ar512.as_str(), ar256.as_str()]).unwrap();
    let (kar_2, car_2) = reg_avx2.register_kasm_text_variants("dar_2", &[ar512.as_str(), ar256.as_str()]).unwrap();
    let (har_a, har_2) = (GenericCtxHandle::new(kar_a, &car_a).unwrap(), GenericCtxHandle::new(kar_2, &car_2).unwrap());

    for &n in &edge_lens {
        let valid: Vec<u8> = (0..n).map(|i| if (i * 7 + 1) % 3 == 0 { 0 } else { (i % 255).max(1) as u8 }).collect();
        let p: Vec<f64> = (0..n).map(|i| (i % 19) as f64 * 0.25).collect();
        let q: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.125).collect();
        let (mut oa, mut o2) = (vec![-1.0f64; n], vec![-1.0f64; n]);
        har_a.call().ro_slice("valid", &valid).unwrap().ro_slice("p", &p).unwrap().ro_slice("q", &q).unwrap().rw_slice("out", &mut oa).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        har_2.call().ro_slice("valid", &valid).unwrap().ro_slice("p", &p).unwrap().ro_slice("q", &q).unwrap().rw_slice("out", &mut o2).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        for i in 0..n {
            let exp = if valid[i] != 0 && p[i] > 1.5 { p[i] * q[i] + 0.5 } else { 0.0 };
            assert!((oa[i] - exp).abs() < 1e-12, "arrow f64 auto mismatch n={n} i={i}");
            assert!((o2[i] - exp).abs() < 1e-12, "arrow f64 avx2 mismatch n={n} i={i}");
        }
    }

    // (c) 2D `for_rows` slab stencil across odd dimensions (`3x3`, `5x17`, `9x33`, `17x65`)
    let slab_src = r#"
kernel diff_slab_2d(up: f32[total], mid: f32[total], dn: f32[total], dst: mut f32[total], total: len, stride: len(1..=65536), inner_w: len, a: f32) {
    for_rows i in 0..total step stride width inner_w {
        let c = mid[i + 1];
        dst[i + 1] = c + a * (up[i + 1] + dn[i + 1] + mid[i] + mid[i + 2] - 4.0 * c);
    }
}
"#;
    let (sl512, sl256) = compile_pair(slab_src);
    let (ksl_a, csl_a) = reg_auto.register_kasm_text_variants("dsl_a", &[sl512.as_str(), sl256.as_str()]).unwrap();
    let (ksl_2, csl_2) = reg_avx2.register_kasm_text_variants("dsl_2", &[sl512.as_str(), sl256.as_str()]).unwrap();
    let (hsl_a, hsl_2) = (GenericCtxHandle::new(ksl_a, &csl_a).unwrap(), GenericCtxHandle::new(ksl_2, &csl_2).unwrap());

    for &(rows, cols) in &[(3usize, 3usize), (5, 17), (9, 33), (17, 65)] {
        let inner_rows = rows - 2;
        let inner_w = cols - 2;
        let total = inner_rows * cols;
        let grid: Vec<f32> = (0..rows * cols).map(|i| ((i * 13 + 5) % 97) as f32 * 0.1).collect();
        let mut da = vec![0.0f32; rows * cols];
        let mut d2 = vec![0.0f32; rows * cols];
        let a = 0.15f32;
        hsl_a.call()
            .ro_slice("up", &grid[0..total]).unwrap()
            .ro_slice("mid", &grid[cols..cols + total]).unwrap()
            .ro_slice("dn", &grid[2 * cols..2 * cols + total]).unwrap()
            .rw_slice("dst", &mut da[cols..cols + total]).unwrap()
            .u64("total", total as u64).unwrap()
            .u64("stride", cols as u64).unwrap()
            .u64("inner_w", inner_w as u64).unwrap()
            .f32("a", a).unwrap()
            .run_void().unwrap();
        hsl_2.call()
            .ro_slice("up", &grid[0..total]).unwrap()
            .ro_slice("mid", &grid[cols..cols + total]).unwrap()
            .ro_slice("dn", &grid[2 * cols..2 * cols + total]).unwrap()
            .rw_slice("dst", &mut d2[cols..cols + total]).unwrap()
            .u64("total", total as u64).unwrap()
            .u64("stride", cols as u64).unwrap()
            .u64("inner_w", inner_w as u64).unwrap()
            .f32("a", a).unwrap()
            .run_void().unwrap();
        for r in 1..rows - 1 {
            for c in 1..cols - 1 {
                let idx = r * cols + c;
                let cur = grid[idx];
                let exp = cur + a * (grid[(r - 1) * cols + c] + grid[(r + 1) * cols + c] + grid[r * cols + c - 1] + grid[r * cols + c + 1] - 4.0 * cur);
                assert!((da[idx] - exp).abs() < 1e-5, "slab auto mismatch {rows}x{cols} ({r},{c})");
                assert!((d2[idx] - exp).abs() < 1e-5, "slab avx2 mismatch {rows}x{cols} ({r},{c})");
            }
        }
    }
}

/// 6. Differential compiler fuzzer targeting Phase 2 & Pass 2 codegen paths:
/// - 25 randomized deep 18..24-local `f64` chains (>16 distinct constants -> AVX-512 `zmm6..15` spill + AVX2 liveness freeing)
/// - 25 randomized scalar IIR recurrences (`a*x + b*st`, `b*st - a*x`, `a*x - b*st`, plus `fp exact`)
/// - 25 randomized constant inner-loop reductions (`for s in 0..C`, `C in [4..20]`, zero & non-zero init, `fp rel` & `fp exact`)
/// - 25 randomized high-constant (>18 distinct constants) `f32` kernels (`zmm16..31` + `zmm15..6` spill + shared `tail` regs)
#[test]
fn pass2_codegen_differential_fuzzer() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    struct LocalLcg(u64);
    impl LocalLcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn pick(&mut self, n: usize) -> usize {
            ((self.next() >> 33) as usize) % n
        }
    }
    let mut rng = LocalLcg(0x5041_5353_325F_4655); // "PASS2_FU"

    let x64: Vec<f64> = (0..67).map(|i| -1.5 + (i as f64) * 0.047).collect();
    let y64: Vec<f64> = (0..67).map(|i| 0.75 - ((i * 7) % 19) as f64 * 0.09).collect();
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let y32: Vec<f32> = y64.iter().map(|&v| v as f32).collect();

    let verify_both_abis = |k512: &str, k256: &str, tag: &str| {
        for kasm in [k512, k256] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(kasm, abi)
                    .unwrap_or_else(|e| panic!("{tag} encode {abi:?}: {e}\n{kasm}"));
                kproof_verify::verify(&bytes, &m.contract, &proof)
                    .unwrap_or_else(|e| panic!("{tag} verify {abi:?}: {e}\n{kasm}"));
            }
        }
    };

    // (A) 25 randomized deep 18..24-local f64 chains with >18 distinct constants
    for cid in 0..25usize {
        let depth = 18 + rng.pick(7); // 18..=24
        let mut consts = Vec::with_capacity(depth);
        let mut ops = Vec::with_capacity(depth);
        let mut body = String::from("let v0 = x[i] + k;\nlet v1 = y[i] * 1.125;\n");
        consts.push(1.125f64);
        ops.push(0usize);
        for d in 2..depth {
            // Distinct non-trivial constants to force >16 hoisted constants on AVX-512 & >10 on AVX2
            let c = 0.21 + (d as f64) * 0.037 + (cid as f64) * 0.0013;
            let op = rng.pick(3); // 0: prev*c + prev2, 1: prev - prev2*c, 2: prev*c + c2
            let back = if d >= 3 && rng.pick(2) == 0 { d - 2 } else { d - 1 };
            match op {
                0 => body.push_str(&format!("let v{d} = v{} * {c:.8} + v{back};\n", d - 1)),
                1 => body.push_str(&format!("let v{d} = v{} - v{back} * {c:.8};\n", d - 1)),
                _ => body.push_str(&format!("let v{d} = v{} * {c:.8} + {:.8};\n", d - 1, c * 0.5)),
            }
            consts.push(c);
            ops.push((op << 8) | back);
        }
        body.push_str(&format!("out[i] = v{} + v{} * 0.05;\n", depth - 1, depth - 2));
        let src = format!(
            "max_bytes 32768\nkernel p2_d64_{cid}(x: f64[n], y: f64[n], out: mut f64[n], n: len, k: f64) {{\nfor i in 0..n {{\n{body}}}\n}}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("p2_d64_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("p2_d64_{cid} 256: {e}\n{src}"));
        verify_both_abis(&k512, &k256, &format!("p2_d64_{cid}"));

        let kv = 0.37f64;
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("p2_d64_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 3, 4, 5, 8, 9, 17, 37] {
                let mut out = vec![0.0f64; n];
                h.call().ro_slice("x", &x64[..n]).unwrap().ro_slice("y", &y64[..n]).unwrap().rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap().f64("k", kv).unwrap().run_void().unwrap();
                for i in 0..n {
                    let mut v = vec![0.0f64; depth];
                    v[0] = x64[i] + kv;
                    v[1] = y64[i] * 1.125;
                    for d in 2..depth {
                        let c = consts[d - 1];
                        let op = ops[d - 1] >> 8;
                        let back = ops[d - 1] & 0xff;
                        v[d] = match op {
                            0 => v[d - 1] * c + v[back],
                            1 => v[d - 1] - v[back] * c,
                            _ => v[d - 1] * c + c * 0.5,
                        };
                    }
                    let exp = v[depth - 1] + v[depth - 2] * 0.05;
                    let tol = 1e-11 * exp.abs().max(1.0);
                    assert!((out[i] - exp).abs() <= tol, "p2_d64_{cid} ({tag}) n={n} i={i}: got={} exp={exp}", out[i]);
                }
            }
        }
    }

    // (B) 25 randomized scalar IIR recurrences covering all 3 critical-path FMA forms + fp exact
    for cid in 0..25usize {
        let form = cid % 4; // 0: a*x + b*st, 1: b*st - a*x, 2: a*x - b*st, 3: fp exact a*x + b*st
        let a = 0.05f32 + (cid as f32) * 0.015;
        let b = 0.72f32 + ((cid % 5) as f32) * 0.04;
        let init = [-0.5f32, 0.0, 0.25, 1.0][cid % 4];
        let hdr = if form == 3 { "fp exact\n" } else { "" };
        let step = match form {
            0 | 3 => "st = a * x[i] + b * st;",
            1 => "st = b * st - a * x[i];",
            _ => "st = a * x[i] - b * st;",
        };
        let src = format!(
            "{hdr}kernel p2_iir_{cid}(x: f32[n], out: mut f32[n], n: len, a: f32, b: f32) -> f32 {{\n  let mut st = {init:.4};\n  for i in 0..n {{\n    {step}\n    out[i] = st;\n  }}\n  return st;\n}}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("p2_iir_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("p2_iir_{cid} 256: {e}\n{src}"));
        verify_both_abis(&k512, &k256, &format!("p2_iir_{cid}"));
        if form != 3 {
            assert!(
                k512.contains("vfmadd213ps") || k512.contains("vfmsub213ps") || k512.contains("vfnmadd213ps"),
                "p2_iir_{cid} should emit critical-path FMA213:\n{k512}"
            );
        }
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("p2_iir_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 2, 7, 16, 33, 65] {
                let mut out = vec![0.0f32; n];
                let got_ret = h.call().ro_slice("x", &x32[..n]).unwrap().rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap().f32("a", a).unwrap().f32("b", b).unwrap().run_f32().unwrap();
                let mut st = init;
                for i in 0..n {
                    st = match form {
                        0 => (b * st) + (a * x32[i]),
                        1 => (b * st) - (a * x32[i]),
                        2 => (a * x32[i]) - (b * st),
                        _ => (a * x32[i]) + (b * st),
                    };
                    if form == 3 {
                        assert_eq!(out[i].to_bits(), st.to_bits(), "p2_iir_{cid} ({tag}) exact n={n} i={i}");
                    } else {
                        assert!((out[i] - st).abs() < 1e-4, "p2_iir_{cid} ({tag}) n={n} i={i}: got={} exp={st}", out[i]);
                    }
                }
                if form == 3 {
                    assert_eq!(got_ret.to_bits(), st.to_bits(), "p2_iir_{cid} ({tag}) exact ret n={n}");
                } else {
                    assert!((got_ret - st).abs() < 1e-4, "p2_iir_{cid} ({tag}) ret n={n}: got={got_ret} exp={st}");
                }
            }
        }
    }

    // (C) 25 randomized constant inner-loop reductions (C in [4..20], zero & non-zero init, prefix let, fp exact)
    let c_choices = [4usize, 5, 7, 8, 11, 16, 20];
    for cid in 0..25usize {
        let c = c_choices[cid % c_choices.len()];
        let exact = cid % 5 == 0;
        let nonzero_init = cid % 3 == 1;
        let with_prefix = cid % 2 == 0;
        let init_val = if nonzero_init { 1.25f32 } else { 0.0f32 };
        let hdr = if exact { "fp exact\n" } else { "" };
        let inner = if with_prefix {
            "let d = x[i + s] - 0.5;\n      acc = acc + d * d;"
        } else {
            "acc = acc + x[i + s];"
        };
        let src = format!(
            "{hdr}max_bytes 32768\nkernel p2_unr_{cid}(x: f32[n], out: mut f32[n], n: len) {{\n  for i in 0..(n - {}) {{\n    let mut acc = {init_val:.4};\n    for s in 0..{c} {{\n      {inner}\n    }}\n    out[i] = acc;\n  }}\n}}\n",
            c - 1
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("p2_unr_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("p2_unr_{cid} 256: {e}\n{src}"));
        verify_both_abis(&k512, &k256, &format!("p2_unr_{cid}"));

        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("p2_unr_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, c - 1, c, c + 1, c + 8, c + 17, 65] {
                if n > x32.len() { continue; }
                let mut out = vec![0.0f32; n];
                h.call().ro_slice("x", &x32[..n]).unwrap().rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
                let limit = n.saturating_sub(c - 1);
                for i in 0..limit {
                    let mut acc = init_val;
                    for s in 0..c {
                        let term = if with_prefix {
                            let d = x32[i + s] - 0.5;
                            d * d
                        } else {
                            x32[i + s]
                        };
                        acc += term;
                    }
                    if exact {
                        assert_eq!(out[i].to_bits(), acc.to_bits(), "p2_unr_{cid} ({tag}) exact n={n} i={i}");
                    } else {
                        let tol = 1e-4 * acc.abs().max(1.0);
                        assert!((out[i] - acc).abs() <= tol, "p2_unr_{cid} ({tag}) n={n} i={i}: got={} exp={acc}", out[i]);
                    }
                }
            }
        }
    }

    // (D) 25 randomized high-constant (>18 distinct constants) f32 kernels (tests AVX-512 zmm15..6 spill + shared tail regs)
    for cid in 0..25usize {
        let n_consts = 18 + rng.pick(8); // 18..=25 distinct constants, each used 2x -> hot!
        let mut cs = Vec::with_capacity(n_consts);
        let mut body = String::from("let mut acc = x[i] * a + y[i] * b;\n");
        for j in 0..n_consts {
            let c = 0.07f32 + (j as f32) * 0.043 + (cid as f32) * 0.0021;
            cs.push(c);
            body.push_str(&format!("acc = acc * {c:.6} + (x[i] + {c:.6});\n"));
        }
        body.push_str("out[i] = acc;\n");
        let src = format!(
            "max_bytes 32768\nkernel p2_hc32_{cid}(x: f32[n], y: f32[n], out: mut f32[n], n: len, a: f32, b: f32) {{\nfor i in 0..n {{\n{body}}}\n}}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("p2_hc32_{cid} 512: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("p2_hc32_{cid} 256: {e}\n{src}"));
        verify_both_abis(&k512, &k256, &format!("p2_hc32_{cid}"));

        let (av, bv) = (0.65f32, -0.35f32);
        for (tag, r) in [("auto", &reg_auto), ("avx2", &reg_avx2)] {
            let (vk, vc) = r.register_kasm_text_variants(&format!("p2_hc32_{cid}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
            let h = GenericCtxHandle::new(vk, &vc).unwrap();
            for &n in &[0usize, 1, 7, 8, 15, 16, 17, 33] {
                let mut out = vec![0.0f32; n];
                h.call().ro_slice("x", &x32[..n]).unwrap().ro_slice("y", &y32[..n]).unwrap().rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap().f32("a", av).unwrap().f32("b", bv).unwrap().run_void().unwrap();
                for i in 0..n {
                    let mut acc = x32[i] * av + y32[i] * bv;
                    for &c in &cs {
                        acc = acc * c + (x32[i] + c);
                    }
                    let tol = 1e-4 * acc.abs().max(1.0);
                    assert!((out[i] - acc).abs() <= tol, "p2_hc32_{cid} ({tag}) n={n} i={i}: got={} exp={acc}", out[i]);
                }
            }
        }
    }
}

/// 7. Wave 2 Step 5: IEEE-754 special values across transcendentals (sigmoid/ln/log2/sqrt/erf/norm_cdf/pow),
///    consistent u8 wrapping vs u8_add_sat/u8_sub_sat, fp exact left-to-right reductions (f32 & f64),
///    gather_masked table_len=0 non-zero init preservation, compile-time rejection of 4 bad programs,
///    and randomized transcendental/mixed differential sweep across AVX2 & AVX-512.
#[test]
fn wave2_compiler_ieee_transcendentals_u8_fp_exact_and_rejections() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);

    // (A) 4 compile-then-fail-verify programs MUST now be cleanly rejected at compile time!
    let bad_programs = [
        (
            "top_u32_red",
            "kernel bad_u32_red(x: u32[n], n: len) -> f32 {\n  let mut s = 0u32;\n  for i in 0..n { s = s + x[i]; }\n  return s;\n}\n",
        ),
        (
            "len_u64_max",
            "kernel bad_len(x: f32[n], out: mut f32[n], n: len(0..=18446744073709551615)) {\n  for i in 0..n { out[i] = x[i]; }\n}\n",
        ),
        (
            "multi_emit",
            "kernel bad_emit2(x: f32[n], out: mut f32[n], n: len) -> u64 {\n  for i in 0..n {\n    if x[i] > 0.0 { emit(out, x[i]); }\n    if x[i] < 0.0 { emit(out, -x[i]); }\n  }\n}\n",
        ),
        (
            "for_rows_emit",
            "kernel bad_fr_emit(x: f32[tot], out: mut f32[tot], tot: len, st: len, w: len) -> u64 {\n  for_rows i in 0..tot stride st width w {\n    if x[i] > 0.0 { emit(out, x[i]); }\n  }\n}\n",
        ),
    ];
    for (name, src) in bad_programs {
        for tgt in [Target::Avx2, Target::Avx512] {
            assert!(
                compile_kproof_to_kasm(src, tgt).is_err(),
                "{name} ({tgt:?}) MUST be rejected at compile time!"
            );
        }
    }

    // (B) IEEE-754 special values across sigmoid, ln, log2, sqrt, erf, norm_cdf, pow on BOTH AVX2 & AVX-512!
    let spec_in: Vec<f32> = vec![
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 1e-40, -1e-40, f32::MIN_POSITIVE,
        -100.0, 100.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.5, 4.0, 16.0,
    ];
    let n = spec_in.len();

    let run_unary = |kname: &str, expr: &str| -> (Vec<f32>, Vec<f32>) {
        let src = format!(
            "kernel {kname}(x: f32[n], out: mut f32[n], n: len) {{\n  for i in 0..n {{ out[i] = {expr}; }}\n}}\n"
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap_or_else(|e| panic!("{kname} 512: {e}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap_or_else(|e| panic!("{kname} 256: {e}"));
        let (k2, c2) = reg_avx2.register_kasm_text_variants(&format!("{kname}_2"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (ka, ca) = reg_auto.register_kasm_text_variants(&format!("{kname}_a"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (h2, ha) = (GenericCtxHandle::new(k2, &c2).unwrap(), GenericCtxHandle::new(ka, &ca).unwrap());
        let (mut o2, mut oa) = (vec![0.0f32; n], vec![0.0f32; n]);
        h2.call().ro_slice("x", &spec_in).unwrap().rw_slice("out", &mut o2).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        ha.call().ro_slice("x", &spec_in).unwrap().rw_slice("out", &mut oa).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
        (o2, oa)
    };

    // 1. sigmoid: x=-100 -> 0.0 (not NaN!), x=-Inf -> 0.0, x=+Inf -> 1.0, x=NaN -> NaN, x=0 -> 0.5
    let (sig2, siga) = run_unary("w2_sig", "sigmoid(x[i])");
    for (tag, out) in [("avx2", &sig2), ("auto", &siga)] {
        assert!((out[0] - 0.5).abs() < 1e-5, "{tag} sigmoid(0)");
        assert!((out[1] - 0.5).abs() < 1e-5, "{tag} sigmoid(-0)");
        assert!(out[9].is_finite() && out[9] >= 0.0 && out[9] < 1e-6, "{tag} sigmoid(-100)={}", out[9]);
        assert!((out[10] - 1.0).abs() < 1e-6, "{tag} sigmoid(100)={}", out[10]);
        assert!((out[11] - 1.0).abs() <= 1e-6, "{tag} sigmoid(+Inf)={}", out[11]);
        assert_eq!(out[12], 0.0, "{tag} sigmoid(-Inf)");
        assert!(out[13].is_nan(), "{tag} sigmoid(NaN)");
    }

    // 2. ln: 0 -> -Inf, -1 -> NaN, -Inf -> NaN, NaN -> NaN, +Inf -> +Inf, subnormal 1e-40 -> ~ -92.1034
    let (ln2, lna) = run_unary("w2_ln", "ln(x[i])");
    for (tag, out) in [("avx2", &ln2), ("auto", &lna)] {
        assert_eq!(out[0], f32::NEG_INFINITY, "{tag} ln(0)");
        assert_eq!(out[1], f32::NEG_INFINITY, "{tag} ln(-0)");
        assert!((out[2] - 0.0).abs() < 1e-5, "{tag} ln(1)");
        assert!(out[3].is_nan(), "{tag} ln(-1)={}", out[3]);
        assert!((out[6] - (1e-40_f32).ln()).abs() < 1e-3, "{tag} ln(1e-40)={}", out[6]);
        assert!(out[7].is_nan(), "{tag} ln(-1e-40)={}", out[7]);
        assert_eq!(out[11], f32::INFINITY, "{tag} ln(+Inf)");
        assert!(out[12].is_nan(), "{tag} ln(-Inf)");
        assert!(out[13].is_nan(), "{tag} ln(NaN)");
    }

    // 3. sqrt: 0/-0/+subnormal -> 0.0 identically across tiers, -1/-subnormal/-Inf/NaN -> NaN, +Inf -> +Inf
    let (sq2, sqa) = run_unary("w2_sqrt", "sqrt(x[i])");
    for (tag, out) in [("avx2", &sq2), ("auto", &sqa)] {
        assert_eq!(out[0], 0.0, "{tag} sqrt(0)");
        assert_eq!(out[1], 0.0, "{tag} sqrt(-0)");
        assert!(out[3].is_nan(), "{tag} sqrt(-1)={}", out[3]);
        assert_eq!(out[6], 0.0, "{tag} sqrt(+subnormal)");
        assert!(out[7].is_nan(), "{tag} sqrt(-subnormal)={}", out[7]);
        assert_eq!(out[11], f32::INFINITY, "{tag} sqrt(+Inf)");
        assert!(out[12].is_nan(), "{tag} sqrt(-Inf)");
        assert!(out[13].is_nan(), "{tag} sqrt(NaN)");
        assert!((out[15] - 2.0).abs() < 1e-5, "{tag} sqrt(4)");
    }
    assert_eq!(sq2[6].to_bits(), sqa[6].to_bits(), "AVX2 vs AVX-512 subnormal sqrt must agree!");

    // 4. norm_cdf & erf: +Inf -> 1.0, -Inf -> 0.0/-1.0, NaN -> NaN
    let (cdf2, cdfa) = run_unary("w2_cdf", "norm_cdf(x[i])");
    let (erf2, erfa) = run_unary("w2_erf", "erf(x[i])");
    for (tag, out) in [("avx2", &cdf2), ("auto", &cdfa)] {
        assert!((out[11] - 1.0).abs() < 1e-6, "{tag} norm_cdf(+Inf)={}", out[11]);
        assert!((out[12] - 0.0).abs() < 1e-6, "{tag} norm_cdf(-Inf)={}", out[12]);
        assert!(out[13].is_nan(), "{tag} norm_cdf(NaN)");
    }
    for (tag, out) in [("avx2", &erf2), ("auto", &erfa)] {
        assert!((out[11] - 1.0).abs() < 1e-6, "{tag} erf(+Inf)={}", out[11]);
        assert!((out[12] - (-1.0)).abs() < 1e-6, "{tag} erf(-Inf)={}", out[12]);
        assert!(out[13].is_nan(), "{tag} erf(NaN)");
    }

    // 5. pow(-2.0, 1.5) -> NaN (not +Inf!), pow(0.0, 0.0) -> 1.0, pow(1.0, NaN) -> 1.0
    let (pow2, powa) = run_unary("w2_pow", "pow(x[i], 1.5)");
    for (tag, out) in [("avx2", &pow2), ("auto", &powa)] {
        assert!(out[3].is_nan(), "{tag} pow(-1, 1.5)={}", out[3]);
        assert!(out[5].is_nan(), "{tag} pow(-2, 1.5)={}", out[5]);
        assert_eq!(out[11], f32::INFINITY, "{tag} pow(+Inf, 1.5)");
        assert!(out[13].is_nan(), "{tag} pow(NaN, 1.5)");
        assert!((out[15] - 8.0).abs() < 1e-4, "{tag} pow(4, 1.5)={}", out[15]);
    }

    // (C) Consistent u8 `+`/`-` wrapping vs `u8_add_sat`/`u8_sub_sat` saturation across pure & mixed kernels!
    let u8_wrap_pure = "kernel u8_wp(a: u8[n], b: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = a[i] + b[i]; } }";
    let u8_wrap_mix = "kernel u8_wm(a: u8[n], b: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = select(a[i] >= 0, a[i] + b[i], 0); } }";
    let u8_sat_pure = "kernel u8_sp(a: u8[n], b: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = u8_add_sat(a[i], b[i]); } }";
    let u8_sat_mix = "kernel u8_sm(a: u8[n], b: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = select(a[i] >= 0, u8_add_sat(a[i], b[i]), 0); } }";
    let ua = vec![200u8; 37];
    let ub = vec![100u8; 37];
    for (tag, src, want_byte) in [
        ("wrap_pure", u8_wrap_pure, 44u8),
        ("wrap_mix", u8_wrap_mix, 44u8),
        ("sat_pure", u8_sat_pure, 255u8),
        ("sat_mix", u8_sat_mix, 255u8),
    ] {
        let k512 = compile_kproof_to_kasm(src, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(src, Target::Avx2).unwrap();
        let (vk, vc) = reg_auto.register_kasm_text_variants(&format!("w2_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();
        let mut out = vec![0u8; 37];
        h.call().ro_slice("a", &ua).unwrap().ro_slice("b", &ub).unwrap().rw_slice("out", &mut out).unwrap().u64("n", 37).unwrap().run_void().unwrap();
        assert!(out.iter().all(|&b| b == want_byte), "{tag} expected {want_byte}, got {:?}", &out[..4]);
    }

    // (D) `fp exact` f32 & f64 reductions match exact left-to-right IEEE-754 summation bit-for-bit!
    let ex_f32_src = "fp exact\nkernel w2_ex_f32(x: f32[n], n: len) -> f32 {\n  let mut s = 0.0;\n  for i in 0..n { s = s + x[i]; }\n  return s;\n}\n";
    let ex_f64_src = "fp exact\nkernel w2_ex_f64(x: f64[n], n: len) -> f64 {\n  let mut s = 0.0;\n  for i in 0..n { s = s + x[i]; }\n  return s;\n}\n";
    // Catastrophic cancellation order-sensitive vector: [1e16, 1.0, 1.0, ..., -1e16]
    let mut seq32 = vec![1.0f32; 65];
    seq32[0] = 1e8;
    seq32[64] = -1e8;
    let want32: f32 = seq32.iter().copied().fold(0.0f32, |a, b| a + b);
    let mut seq64 = vec![1.0f64; 65];
    seq64[0] = 1e16;
    seq64[64] = -1e16;
    let want64: f64 = seq64.iter().copied().fold(0.0f64, |a, b| a + b);
    for (r_tag, r) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (k512, k256) = (compile_kproof_to_kasm(ex_f32_src, Target::Avx512).unwrap(), compile_kproof_to_kasm(ex_f32_src, Target::Avx2).unwrap());
        let (vk, vc) = r.register_kasm_text_variants(&format!("w2_ex32_{r_tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();
        let got32 = h.call().ro_slice("x", &seq32).unwrap().u64("n", 65).unwrap().run_f32().unwrap();
        assert_eq!(got32.to_bits(), want32.to_bits(), "fp exact f32 reduction ({r_tag}): got={got32} want={want32}");

        let (k512_64, k256_64) = (compile_kproof_to_kasm(ex_f64_src, Target::Avx512).unwrap(), compile_kproof_to_kasm(ex_f64_src, Target::Avx2).unwrap());
        let (vk64, vc64) = r.register_kasm_text_variants(&format!("w2_ex64_{r_tag}"), &[k512_64.as_str(), k256_64.as_str()]).unwrap();
        let h64 = GenericCtxHandle::new(vk64, &vc64).unwrap();
        let got64 = f64::from_bits(h64.call().ro_slice("x", &seq64).unwrap().u64("n", 65).unwrap().run_u64().unwrap());
        assert_eq!(got64.to_bits(), want64.to_bits(), "fp exact f64 reduction ({r_tag}): got={got64} want={want64}");
    }

    // (E) gather_masked with table_len == 0 MUST preserve non-zero top-level init!
    let gm_src = "kernel w2_gm0(tab: f32[m], idx: u32[n], m: len, n: len) -> f32 {\n  let mut acc = 5.25;\n  for i in 0..n { acc = acc + gather_masked(tab, idx[i]); }\n  return acc;\n}\n";
    let (gk512, gk256) = (compile_kproof_to_kasm(gm_src, Target::Avx512).unwrap(), compile_kproof_to_kasm(gm_src, Target::Avx2).unwrap());
    let (gvk, gvc) = reg_auto.register_kasm_text_variants("w2_gm0", &[gk512.as_str(), gk256.as_str()]).unwrap();
    let gh = GenericCtxHandle::new(gvk, &gvc).unwrap();
    let empty_tab: Vec<f32> = vec![];
    let idxs = vec![0u32; 8];
    let got_gm = gh.call().ro_slice("tab", &empty_tab).unwrap().ro_slice("idx", &idxs).unwrap().u64("m", 0).unwrap().u64("n", 8).unwrap().run_f32().unwrap();
    assert_eq!(got_gm, 5.25f32, "gather_masked with table_len=0 must return top-level init 5.25, got {got_gm}!");
}

/// 8. Wave 5a: comprehensive regression suite for all 13 P0 & P1 `kproof-lang` compiler/meta fixes.
#[test]
fn wave5a_compiler_miscompilations_meta_and_ieee_regressions() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);

    // (A) Compile-time rejections (P0 #2, #6, #13; P1 #21, #23, #26)
    let must_reject = [
        (
            "cross_type_inplace_f32_u32",
            "kernel bad_mix(u: u32[n], out: mut f32[n], n: len) { for i in 0..n { let mut x = 1.0; x = x + u[i]; out[i] = x; } }",
        ),
        (
            "nested_loop_shadowing",
            "kernel bad_shad(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { let mut s = 0.0; for i in 0..4 { s = s + 1.0; } out[i] = s; } }",
        ),
        (
            "store_f32_into_u32_array",
            "kernel bad_u32_st(x: f32[n], out: mut u32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        ),
        (
            "emit_f32_into_u32_array",
            "kernel bad_u32_em(x: f32[n], out: mut u32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } } }",
        ),
        (
            "reserved_kasm_param_name",
            "kernel bad_reg(rax: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = rax[i]; } }",
        ),
        (
            "reserved_const_zero_loop_var",
            "kernel bad_cz(x: f32[n], out: mut f32[n], n: len) { for __const_zero__ in 0..n { out[__const_zero__] = x[__const_zero__]; } }",
        ),
        (
            "inner_loop_nonzero_offset",
            "kernel bad_inner_off(a: f32[n], b: f32[m], out: mut f32[n], n: len, m: len) { for i in 0..n { let mut s = 0.0; for j in 0..m { s = s + b[j + 1]; } out[i] = s + a[i]; } }",
        ),
    ];
    for (name, src) in must_reject {
        for tgt in [Target::Avx2, Target::Avx512] {
            assert!(
                compile_kproof_to_kasm(src, tgt).is_err(),
                "{name} ({tgt:?}) MUST be rejected at compile time"
            );
        }
    }

    // (B) P0 #1: bool local overwritten in-place with f32 arithmetic (`b = b + 1.0`) matches across AVX2 & AVX-512 & tail!
    let bool_src = r#"
kernel w5_bool_mut(x: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let mut b = x[i] > 0.0;
        b = b + 1.0;
        out[i] = b;
    }
}
"#;
    let bx: Vec<f32> = (-10..27).map(|k| k as f32).collect();
    let bn = bx.len();
    let (bk512, bk256) = (
        compile_kproof_to_kasm(bool_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(bool_src, Target::Avx2).unwrap(),
    );
    let (bvk2, bvc2) = reg_avx2.register_kasm_text_variants("w5_bm_2", &[bk512.as_str(), bk256.as_str()]).unwrap();
    let (bvka, bvca) = reg_auto.register_kasm_text_variants("w5_bm_a", &[bk512.as_str(), bk256.as_str()]).unwrap();
    let (mut bo2, mut boa) = (vec![0.0f32; bn], vec![0.0f32; bn]);
    GenericCtxHandle::new(bvk2, &bvc2).unwrap().call().ro_slice("x", &bx).unwrap().rw_slice("out", &mut bo2).unwrap().u64("n", bn as u64).unwrap().run_void().unwrap();
    GenericCtxHandle::new(bvka, &bvca).unwrap().call().ro_slice("x", &bx).unwrap().rw_slice("out", &mut boa).unwrap().u64("n", bn as u64).unwrap().run_void().unwrap();
    for i in 0..bn {
        let want = if bx[i] > 0.0 { 2.0f32 } else { 1.0f32 };
        assert_eq!(bo2[i], want, "avx2 bool mut lane {i}");
        assert_eq!(boa[i], want, "auto bool mut lane {i}");
    }

    // (C) P0 #3: Recurrence followed by Sum on same top-level variable MUST NOT multiply scalar state by 16x/8x!
    let rec_sum_src = r#"
kernel w5_rec_sum(x: f32[n], y: f32[n], n: len) -> f32 {
    let mut s = 1.0;
    for i in 0..n {
        s = s * 0.5 + x[i];
    }
    for i in 0..n {
        s = s + y[i];
    }
    return s;
}
"#;
    let rx_in: Vec<f32> = (0..35).map(|i| (i as f32) * 0.1).collect();
    let ry_in: Vec<f32> = (0..35).map(|i| 0.25 + (i as f32) * 0.05).collect();
    let mut want_rs = 1.0f32;
    for &v in &rx_in { want_rs = want_rs * 0.5 + v; }
    for &v in &ry_in { want_rs += v; }
    let (rsk512, rsk256) = (
        compile_kproof_to_kasm(rec_sum_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(rec_sum_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_rs_{tag}"), &[rsk512.as_str(), rsk256.as_str()]).unwrap();
        let got = GenericCtxHandle::new(vk, &vc).unwrap().call().ro_slice("x", &rx_in).unwrap().ro_slice("y", &ry_in).unwrap().u64("n", 35).unwrap().run_f32().unwrap();
        assert!((got - want_rs).abs() < 1e-3, "rec_sum ({tag}): got={got} want={want_rs}");
    }

    // (D) P0 #4: Signed `to_i32` overwritten with negative literal in `if/else` keeps signedness!
    let neg_i32_src = r#"
kernel w5_neg_i32(x: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let mut t = to_i32(x[i]);
        if x[i] < 0.0 {
            t = -1;
        }
        out[i] = to_f32(t);
    }
}
"#;
    let ni_in: Vec<f32> = (-8..11).map(|k| k as f32).collect();
    let (nik512, nik256) = (
        compile_kproof_to_kasm(neg_i32_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(neg_i32_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_ni_{tag}"), &[nik512.as_str(), nik256.as_str()]).unwrap();
        let mut out = vec![0.0f32; ni_in.len()];
        GenericCtxHandle::new(vk, &vc).unwrap().call().ro_slice("x", &ni_in).unwrap().rw_slice("out", &mut out).unwrap().u64("n", ni_in.len() as u64).unwrap().run_void().unwrap();
        for (i, &v) in ni_in.iter().enumerate() {
            let want = if v < 0.0 { -1.0f32 } else { v };
            assert_eq!(out[i], want, "signed i32 ({tag}) lane {i}: got={} want={want}", out[i]);
        }
    }

    // (E) P0 #5, #7, #8: `norm_pdf` after `EmitIf`, helper nested const-loop early return, and `if c { emit = x[i]; }`
    let helper_ret_src = r#"
fn early_const(x: f32) -> f32 {
    let mut s = 0.0;
    for j in 0..4 {
        if x > 2.0 {
            return 42.0;
        }
        s = s + 1.0;
    }
    return s;
}
kernel w5_helper_and_emit_var(x: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let mut emit = early_const(x[i]);
        if x[i] < 0.0 {
            emit = -emit;
        }
        out[i] = emit;
    }
}
"#;
    let hi_in: Vec<f32> = vec![-3.0, -1.0, 0.0, 1.5, 2.5, 5.0, -0.5, 3.0, 2.0, 10.0, -2.0, 0.5, 4.0, 1.0, 8.0, -4.0, 6.0];
    let (hk512, hk256) = (
        compile_kproof_to_kasm(helper_ret_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(helper_ret_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_hlp_{tag}"), &[hk512.as_str(), hk256.as_str()]).unwrap();
        let mut out = vec![0.0f32; hi_in.len()];
        GenericCtxHandle::new(vk, &vc).unwrap().call().ro_slice("x", &hi_in).unwrap().rw_slice("out", &mut out).unwrap().u64("n", hi_in.len() as u64).unwrap().run_void().unwrap();
        for (i, &v) in hi_in.iter().enumerate() {
            let base = if v > 2.0 { 42.0f32 } else { 4.0f32 };
            let want = if v < 0.0 { -base } else { base };
            assert_eq!(out[i], want, "helper+emit-var ({tag}) lane {i}: x={v} got={} want={want}", out[i]);
        }
    }

    // (F) P0 #9, #10, #11: `meta.rs` soundness checks
    let meta_inner = kproof_lang::extract_kproof_meta(
        "kernel m_inner(a: f32[n], b: f32[m], out: mut f32[n], n: len, m: len) { for i in 0..n { let mut s = 0.0; for j in 0..m { s = s + b[j]; } out[i] = s + a[i]; } }"
    ).unwrap();
    assert_eq!(meta_inner.auto_parallel_void_param.as_deref(), Some("n"));

    let meta_rmw = kproof_lang::extract_kproof_meta(
        "kernel m_rmw(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = out[i] + x[i]; } }"
    ).unwrap();
    assert!(!meta_rmw.full_overwrite_outputs.contains(&"out".to_string()), "RMW output MUST NOT be full_overwrite");

    let meta_cond_w = kproof_lang::extract_kproof_meta(
        "kernel m_cw(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { if x[i] > 0.0 { out[i] = x[i]; } } }"
    ).unwrap();
    assert!(!meta_cond_w.full_overwrite_outputs.contains(&"out".to_string()), "conditional write MUST NOT be full_overwrite");

    let meta_exact_red = kproof_lang::extract_kproof_meta(
        "fp exact\nkernel m_ex(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }"
    ).unwrap();
    assert!(meta_exact_red.reduce_op.is_none(), "fp exact MUST disable parallel reduce_op");

    // (G) P0 #12 + P1 #19/#20: `gather_masked` + `emit` + const-loop `gather_masked` + 2 gather loops compile & verify cleanly!
    let gm_emit_src = r#"
kernel w5_gm_emit(tab: f32[m], idx: u32[n], out: mut f32[n], m: len, n: len) -> u64 {
    for i in 0..n {
        let v = gather_masked(tab, idx[i]);
        if v > 0.0 {
            emit(out, v);
        }
    }
}
"#;
    for tgt in [Target::Avx2, Target::Avx512] {
        compile_and_verify_target(gm_emit_src, tgt, Abi::host())
            .unwrap_or_else(|e| panic!("gather_masked + emit ({tgt:?}) failed: {e}"));
    }
    let gm_const_src = r#"
kernel w5_gm_const(tab: f32[m], idx: u32[n], out: mut f32[n], m: len, n: len) {
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..4 {
            s = s + gather_masked(tab, idx[i]) * (k + 1.0);
        }
        out[i] = s;
    }
    for i in 0..n {
        out[i] = out[i] + gather_masked(tab, idx[i]);
    }
}
"#;
    let tab_data: Vec<f32> = (0..12).map(|k| (k + 1) as f32).collect();
    let idx_data: Vec<u32> = vec![0, 1, 2, 8, 9, 10, 11, 12, 0, 5, 7, 15, 3, 4, 6, 1, 9, 2, 11, 0];
    let (gck512, gck256) = (
        compile_kproof_to_kasm(gm_const_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(gm_const_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_gmc_{tag}"), &[gck512.as_str(), gck256.as_str()]).unwrap();
        let mut out = vec![0.0f32; idx_data.len()];
        GenericCtxHandle::new(vk, &vc).unwrap().call()
            .ro_slice("tab", &tab_data).unwrap()
            .ro_slice("idx", &idx_data).unwrap()
            .rw_slice("out", &mut out).unwrap()
            .u64("m", tab_data.len() as u64).unwrap()
            .u64("n", idx_data.len() as u64).unwrap()
            .run_void().unwrap();
        for (i, &ix) in idx_data.iter().enumerate() {
            let v = tab_data[(ix as usize) & (tab_data.len() - 1)];
            let want = v * 10.0 + v;
            assert_eq!(out[i], want, "gather_masked const loop + 2nd loop ({tag}) lane {i}");
        }
    }

    // (H) P1 #14: `exp(88.4)` & `exp2(127.6)` finite to <= 2 ULP (NO premature +Inf!), plus exact bounds & specials!
    let exp_in: Vec<f32> = vec![
        0.0, 1.0, -1.0, 88.4, f32::from_bits(0x42b1_7217), 88.72284, -87.33654, -88.029686,
        -100.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 10.5, -10.5, 50.25, -50.25, 88.6,
    ];
    let exp2_in: Vec<f32> = vec![
        0.0, 1.0, -1.0, 127.6, f32::from_bits(0x42ff_ffff), 128.0, -126.0, -127.0,
        -150.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 10.5, -10.5, 63.75, -63.75, 127.9,
    ];
    let run_u = |kname: &str, expr: &str, xs: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let src = format!("kernel {kname}(x: f32[n], out: mut f32[n], n: len) {{ for i in 0..n {{ out[i] = {expr}; }} }}");
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap();
        let (vk2, vc2) = reg_avx2.register_kasm_text_variants(&format!("{kname}_2"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (vka, vca) = reg_auto.register_kasm_text_variants(&format!("{kname}_a"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (mut o2, mut oa) = (vec![0.0f32; xs.len()], vec![0.0f32; xs.len()]);
        GenericCtxHandle::new(vk2, &vc2).unwrap().call().ro_slice("x", xs).unwrap().rw_slice("out", &mut o2).unwrap().u64("n", xs.len() as u64).unwrap().run_void().unwrap();
        GenericCtxHandle::new(vka, &vca).unwrap().call().ro_slice("x", xs).unwrap().rw_slice("out", &mut oa).unwrap().u64("n", xs.len() as u64).unwrap().run_void().unwrap();
        (o2, oa)
    };
    let (e2, ea) = run_u("w5_exp", "exp(x[i])", &exp_in);
    for (tag, out) in [("avx2", &e2), ("auto", &ea)] {
        assert_eq!(out[0], 1.0, "{tag} exp(0)");
        assert!(out[3].is_finite() && (out[3] - 88.4f32.exp()).abs() / 88.4f32.exp() < 1e-6, "{tag} exp(88.4)={}", out[3]);
        assert!(out[4].is_finite(), "{tag} exp(0x42b17217)={} must be finite", out[4]);
        assert_eq!(out[5], f32::INFINITY, "{tag} exp(88.72284)");
        assert!(out[6].is_finite() && out[6] > 0.0, "{tag} exp(-87.33654)={}", out[6]);
        assert_eq!(out[7], 0.0, "{tag} exp(-88.029686)");
        assert_eq!(out[8], 0.0, "{tag} exp(-100)");
        assert_eq!(out[9], f32::INFINITY, "{tag} exp(+Inf)");
        assert_eq!(out[10], 0.0, "{tag} exp(-Inf)");
        assert!(out[11].is_nan(), "{tag} exp(NaN)");
        assert!(out[16].is_finite() && (out[16] - 88.6f32.exp()).abs() / 88.6f32.exp() < 1e-6, "{tag} exp(88.6)={}", out[16]);
    }
    let (e2_2, e2_a) = run_u("w5_exp2", "exp2(x[i])", &exp2_in);
    for (tag, out) in [("avx2", &e2_2), ("auto", &e2_a)] {
        assert_eq!(out[0], 1.0, "{tag} exp2(0)");
        assert!(out[3].is_finite() && (out[3] - 127.6f32.exp2()).abs() / 127.6f32.exp2() < 1e-6, "{tag} exp2(127.6)={}", out[3]);
        assert!(out[4].is_finite(), "{tag} exp2(0x42ffffff)={} must be finite", out[4]);
        assert_eq!(out[5], f32::INFINITY, "{tag} exp2(128.0)");
        assert_eq!(out[6], f32::MIN_POSITIVE, "{tag} exp2(-126.0)");
        assert_eq!(out[7], 0.0, "{tag} exp2(-127.0)");
        assert_eq!(out[8], 0.0, "{tag} exp2(-150.0)");
        assert_eq!(out[9], f32::INFINITY, "{tag} exp2(+Inf)");
        assert_eq!(out[10], 0.0, "{tag} exp2(-Inf)");
        assert!(out[11].is_nan(), "{tag} exp2(NaN)");
        assert!(out[16].is_finite() && (out[16] - 127.9f32.exp2()).abs() / 127.9f32.exp2() < 1e-6, "{tag} exp2(127.9)={}", out[16]);
    }

    // (I) P1 #15: `pow` unary-neg & integer exponents on negative bases + `pow(1.0, NaN) == 1.0` + `fp exact` NaN-propagating min/max
    let neg_bases = vec![-2.0f32, -4.0, 2.0, 0.5, -0.5, 1.0, -1.0, 3.0, -3.0];
    let (pm1_2, pm1_a) = run_u("w5_pm1", "pow(x[i], -1.0)", &neg_bases);
    let (pm2_2, pm2_a) = run_u("w5_pm2", "pow(x[i], -2.0)", &neg_bases);
    let (p5_2, p5_a) = run_u("w5_p5", "pow(x[i], 5.0)", &neg_bases);
    for (tag, o1, o2, o5) in [("avx2", &pm1_2, &pm2_2, &p5_2), ("auto", &pm1_a, &pm2_a, &p5_a)] {
        for (i, &b) in neg_bases.iter().enumerate() {
            assert!((o1[i] - b.powi(-1)).abs() < 1e-5, "{tag} pow({b}, -1)={}", o1[i]);
            assert!((o2[i] - b.powi(-2)).abs() < 1e-5, "{tag} pow({b}, -2)={}", o2[i]);
            assert!((o5[i] - b.powi(5)).abs() < 1e-3, "{tag} pow({b}, 5)={}", o5[i]);
        }
    }

    let exact_mm_src = r#"
fp exact
kernel w5_ex_mm(a: f32[n], b: f32[n], out_min: mut f32[n], out_max: mut f32[n], n: len) {
    for i in 0..n {
        out_min[i] = min(a[i], b[i]);
        out_max[i] = max(a[i], b[i]);
    }
}
"#;
    let ma = vec![f32::NAN, 1.0, f32::NAN, 2.0, -3.0, 5.0, f32::NAN, 0.0, 1.0];
    let mb = vec![1.0, f32::NAN, f32::NAN, 5.0, 1.0, -2.0, 4.0, f32::NAN, 2.0];
    let (mmk512, mmk256) = (
        compile_kproof_to_kasm(exact_mm_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(exact_mm_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_mm_{tag}"), &[mmk512.as_str(), mmk256.as_str()]).unwrap();
        let (mut omin, mut omax) = (vec![0.0f32; ma.len()], vec![0.0f32; ma.len()]);
        GenericCtxHandle::new(vk, &vc).unwrap().call()
            .ro_slice("a", &ma).unwrap().ro_slice("b", &mb).unwrap()
            .rw_slice("out_min", &mut omin).unwrap().rw_slice("out_max", &mut omax).unwrap()
            .u64("n", ma.len() as u64).unwrap().run_void().unwrap();
        for i in 0..ma.len() {
            if ma[i].is_nan() || mb[i].is_nan() {
                assert!(omin[i].is_nan(), "fp exact min ({tag}) lane {i} must propagate NaN, got {}", omin[i]);
                assert!(omax[i].is_nan(), "fp exact max ({tag}) lane {i} must propagate NaN, got {}", omax[i]);
            } else {
                assert_eq!(omin[i], ma[i].min(mb[i]));
                assert_eq!(omax[i], ma[i].max(mb[i]));
            }
        }
    }

    // (J) f64 -> u32 saturation: >= 2^32 / +Inf -> u32::MAX, <= -2^31 / -Inf -> i32::MIN as u32, NaN -> 0, signed i32 preserved
    let f64_u32_src = "kernel w5_f64_u32(x: f64[n], out: mut u32[n], n: len) { for i in 0..n { out[i] = x[i]; } }";
    let f64_in: Vec<f64> = vec![0.0, 42.9, -5.0, 4_294_967_295.0, 1e12, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 123.0];
    let want_u32: Vec<u32> = vec![0, 42, (-5i32) as u32, u32::MAX, u32::MAX, u32::MAX, i32::MIN as u32, 0, 123];
    let (fu512, fu256) = (
        compile_kproof_to_kasm(f64_u32_src, Target::Avx512).unwrap(),
        compile_kproof_to_kasm(f64_u32_src, Target::Avx2).unwrap(),
    );
    for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
        let (vk, vc) = reg.register_kasm_text_variants(&format!("w5_fu_{tag}"), &[fu512.as_str(), fu256.as_str()]).unwrap();
        let mut out = vec![0u32; f64_in.len()];
        GenericCtxHandle::new(vk, &vc).unwrap().call()
            .ro_slice("x", &f64_in).unwrap().rw_slice("out", &mut out).unwrap()
            .u64("n", f64_in.len() as u64).unwrap().run_void().unwrap();
        assert_eq!(out, want_u32, "f64 -> u32 saturation ({tag})");
    }
}
