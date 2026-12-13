#![forbid(unsafe_code)]

//! Wave 5b: Deterministic seeded grammar-based differential compiler fuzzer for `kproof-lang`.
//!
//! Covers 4 high-yield compiler soundness dimensions:
//! 1. Type-state & mutation fuzzer (mixed `f32`/`u32`/`i32`/`bool`, `let mut`, compound ops, `if/else`, casts)
//!    cross-checked across AVX-512 vs AVX2 vs scalar tail (`n in [0,1,7,8,9,15,16,17,33]`) vs Rust reference.
//! 2. Multi-loop, recurrence, reduction, helper-fn & gather/emit composer across both tiers vs Rust reference.
//! 3. Adversarial IEEE-754 & high-register-pressure DAG fuzzer under both `fp rel` and `fp exact` (`f32` & `f64`).
//! 4. `meta.rs` soundness oracle: poison-fill `0xDEADBEEF` test for `full_overwrite_outputs` + chunk-split
//!    parity test for `auto_parallel_void_param` and `reduce_op`.

use kproof_lang::{compile_and_verify_target, compile_kproof_to_kasm, extract_kproof_meta, Target};
use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
use kproof_spec::{Abi, CpuTierOverride};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
    fn f32_clean(&mut self) -> f32 {
        let r = ((self.next_u64() & 0xffff) as f32) / 65535.0;
        (r - 0.5) * 6.0
    }
}

fn assert_f32_tier_match(a: f32, b: f32, rel_tol: f32, abs_tol: f32, ctx: &str) {
    if a.is_nan() && b.is_nan() {
        return;
    }
    if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
        return;
    }
    let diff = (a as f64 - b as f64).abs();
    let scale = (a as f64).abs().max((b as f64).abs());
    let limit = (abs_tol as f64).max((rel_tol as f64) * scale);
    assert!(
        diff <= limit,
        "{ctx}: mismatch a={a} ({:#010x}) vs b={b} ({:#010x}), diff={diff:.3e} > limit={limit:.3e}",
        a.to_bits(),
        b.to_bits()
    );
}

fn assert_f64_tier_match(a: f64, b: f64, rel_tol: f64, abs_tol: f64, ctx: &str) {
    if a.is_nan() && b.is_nan() {
        return;
    }
    if a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive() {
        return;
    }
    let diff = (a - b).abs();
    let scale = a.abs().max(b.abs());
    let limit = abs_tol.max(rel_tol * scale);
    assert!(
        diff <= limit,
        "{ctx}: mismatch a={a} ({:#018x}) vs b={b} ({:#018x}), diff={diff:.3e} > limit={limit:.3e}",
        a.to_bits(),
        b.to_bits()
    );
}

/// 1. Type-state & mutation differential fuzzer (mixed `f32`/`u32`/`i32`/`bool`, `let mut`, in-place ops, `if/else`).
#[test]
fn fuzz_type_state_and_mutation_differential() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    let mut rng = Rng::new(0x5A17_F001_u64);

    let lengths = [0usize, 1, 7, 8, 9, 15, 16, 17, 33];
    let mut x_buf = [0.0f32; 33];
    let mut y_buf = [0.0f32; 33];
    let mut u_buf = [0u32; 33];
    for i in 0..33 {
        x_buf[i] = rng.f32_clean();
        y_buf[i] = rng.f32_clean();
        u_buf[i] = (rng.next_u64() as u32) & 0x0003_ffff;
    }

    for case in 0..48usize {
        // Generate a typed micro-program with exact Rust reference execution!
        let op_f1 = rng.usize(5); // +, -, *, min, max
        let op_u1 = rng.usize(5); // +, -, &, |, ^
        let cmp_op = rng.usize(4); // >, <, >=, <=
        let bool_mut_kind = rng.usize(3); // 0: bool->f32 inplace, 1: bool in select, 2: neg bool + to_f32
        let use_neg_i32_branch = rng.bool();
        let use_shift = rng.bool();
        let shift_amt = 1 + rng.usize(7);
        let c_f = ((rng.usize(9) as i32) - 4) as f32 * 0.5 + 0.25;
        let c_u = (rng.next_u64() as u32) & 0xff;

        let f_expr = match op_f1 {
            0 => "x[i] + y[i]",
            1 => "x[i] - y[i]",
            2 => "x[i] * y[i]",
            3 => "min(x[i], y[i])",
            _ => "max(x[i], y[i])",
        };
        let u_expr = match op_u1 {
            0 => format!("u[i] + {c_u}"),
            1 => format!("u[i] - {c_u}"),
            2 => format!("u[i] & {c_u}"),
            3 => format!("u[i] | {c_u}"),
            _ => format!("u[i] ^ {c_u}"),
        };
        let cmp_sym = match cmp_op {
            0 => ">",
            1 => "<",
            2 => ">=",
            _ => "<=",
        };

        let bool_stmts = match bool_mut_kind {
            0 => format!(
                "let mut b = x[i] {cmp_sym} y[i];\n        b = b + {c_f:.4};\n        let bf = b;"
            ),
            1 => format!(
                "let b = (x[i] {cmp_sym} y[i]) || (x[i] > 1.5);\n        let bf = select(b, a + 1.0, a - 1.0);"
            ),
            _ => format!(
                "let b = !(x[i] {cmp_sym} y[i]);\n        let bf = to_f32(b) * 2.0;"
            ),
        };
        let i32_stmts = if use_neg_i32_branch {
            "let mut s = to_i32(x[i] * 4.0);\n        if x[i] < 0.0 { s = -3; }\n        let sf = to_f32(s);".to_string()
        } else {
            "let mut s = to_i32(y[i] * 3.0);\n        s = s + 2;\n        let sf = to_f32(s);".to_string()
        };
        let shift_stmt = if use_shift {
            format!("uu = (uu >> {shift_amt}) ^ (uu << 1);")
        } else {
            "uu = uu + 7;".to_string()
        };

        let src = format!(
            r#"
max_bytes 32768
kernel fuzz_ts_{case}(
    x: f32[n], y: f32[n], u: u32[n],
    out_f: mut f32[n], out_u: mut u32[n],
    n: len
) {{
    for i in 0..n {{
        let mut a = {f_expr};
        a = a + {c_f:.4};
        if a > 0.5 {{
            a = a * 0.75 + 0.125;
        }} else {{
            a = a - 0.25;
        }}
        {bool_stmts}
        {i32_stmts}
        let mut uu = {u_expr};
        {shift_stmt}
        if x[i] > 0.0 {{
            uu = uu + 1;
        }}
        out_f[i] = a + bf + sf + to_f32(uu & 0xff) * 0.01;
        out_u[i] = uu;
    }}
}}
"#
        );

        let k512 = compile_kproof_to_kasm(&src, Target::Avx512)
            .unwrap_or_else(|e| panic!("case {case} avx512 compile failed: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2)
            .unwrap_or_else(|e| panic!("case {case} avx2 compile failed: {e}\n{src}"));
        let (vk2, vc2) = reg_avx2
            .register_kasm_text_variants(&format!("fts_{case}_2"), &[k512.as_str(), k256.as_str()])
            .unwrap_or_else(|e| panic!("case {case} avx2 verify failed: {e}\n{src}"));
        let (vka, vca) = reg_auto
            .register_kasm_text_variants(&format!("fts_{case}_a"), &[k512.as_str(), k256.as_str()])
            .unwrap_or_else(|e| panic!("case {case} auto verify failed: {e}\n{src}"));
        let h2 = GenericCtxHandle::new(vk2, &vc2).unwrap();
        let ha = GenericCtxHandle::new(vka, &vca).unwrap();

        // Test multiple edge lengths (every case tests 0, 1, 9, 17, 33; rotating through all 9 lengths)
        let test_lens = [lengths[case % lengths.len()], 0, 1, 9, 17, 33];
        for &n in &test_lens {
            let (mut of2, mut ofa) = (vec![0.0f32; n], vec![0.0f32; n]);
            let (mut ou2, mut oua) = (vec![0u32; n], vec![0u32; n]);
            h2.call()
                .ro_slice("x", &x_buf[..n]).unwrap()
                .ro_slice("y", &y_buf[..n]).unwrap()
                .ro_slice("u", &u_buf[..n]).unwrap()
                .rw_slice("out_f", &mut of2).unwrap()
                .rw_slice("out_u", &mut ou2).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void().unwrap();
            ha.call()
                .ro_slice("x", &x_buf[..n]).unwrap()
                .ro_slice("y", &y_buf[..n]).unwrap()
                .ro_slice("u", &u_buf[..n]).unwrap()
                .rw_slice("out_f", &mut ofa).unwrap()
                .rw_slice("out_u", &mut oua).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void().unwrap();

            for i in 0..n {
                let xi = x_buf[i];
                let yi = y_buf[i];
                let ui = u_buf[i];
                let mut a = match op_f1 {
                    0 => xi + yi,
                    1 => xi - yi,
                    2 => xi * yi,
                    3 => xi.min(yi),
                    _ => xi.max(yi),
                };
                a += c_f;
                if a > 0.5 {
                    a = a * 0.75 + 0.125;
                } else {
                    a -= 0.25;
                }
                let cmp = match cmp_op {
                    0 => xi > yi,
                    1 => xi < yi,
                    2 => xi >= yi,
                    _ => xi <= yi,
                };
                let bf = match bool_mut_kind {
                    0 => (if cmp { 1.0f32 } else { 0.0f32 }) + c_f,
                    1 => {
                        if cmp || xi > 1.5 { a + 1.0 } else { a - 1.0 }
                    }
                    _ => (if !cmp { 1.0f32 } else { 0.0f32 }) * 2.0,
                };
                let sf = if use_neg_i32_branch {
                    let mut s = (xi * 4.0) as i32;
                    if xi < 0.0 { s = -3; }
                    s as f32
                } else {
                    let s = ((yi * 3.0) as i32).wrapping_add(2);
                    s as f32
                };
                let mut uu = match op_u1 {
                    0 => ui.wrapping_add(c_u),
                    1 => ui.wrapping_sub(c_u),
                    2 => ui & c_u,
                    3 => ui | c_u,
                    _ => ui ^ c_u,
                };
                if use_shift {
                    uu = (uu >> shift_amt) ^ (uu << 1);
                } else {
                    uu = uu.wrapping_add(7);
                }
                if xi > 0.0 {
                    uu = uu.wrapping_add(1);
                }
                let ref_f = a + bf + sf + ((uu & 0xff) as f32) * 0.01;
                assert_eq!(ou2[i], uu, "case {case} n={n} lane {i} avx2 u32");
                assert_eq!(oua[i], uu, "case {case} n={n} lane {i} auto u32");
                assert_f32_tier_match(of2[i], ref_f, 1e-5, 1e-5, &format!("case {case} n={n} lane {i} avx2 vs ref"));
                assert_f32_tier_match(ofa[i], ref_f, 1e-5, 1e-5, &format!("case {case} n={n} lane {i} auto vs ref"));
                assert_f32_tier_match(of2[i], ofa[i], 1e-6, 1e-6, &format!("case {case} n={n} lane {i} avx2 vs auto"));
            }
        }
    }
}

/// 2. Multi-loop, recurrence, reduction, helper-fn & gather/emit composer differential fuzzer.
#[test]
fn fuzz_multiloop_control_flow_and_gather_emit() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    let mut rng = Rng::new(0xC0DE_5B02_u64);

    let n = 35usize;
    let m = 16usize;
    let x: Vec<f32> = (0..n).map(|_| rng.f32_clean()).collect();
    let y: Vec<f32> = (0..n).map(|_| rng.f32_clean()).collect();
    let tab: Vec<f32> = (0..m).map(|k| (k as f32) * 0.5 - 3.0).collect();
    let idx: Vec<u32> = (0..n).map(|_| (rng.next_u64() as u32) % 24).collect();

    for case in 0..24usize {
        let mode = case % 4;
        let alpha = 0.25 + (case % 5) as f32 * 0.1;
        let thresh = ((case % 7) as f32 - 3.0) * 0.5;
        let unroll_k = 2 + (case % 4);

        match mode {
            0 => {
                // Recurrence -> reduction on same top-level variable + map output
                let src = format!(
                    r#"
max_bytes 32768
kernel fuzz_ml_{case}(x: f32[n], y: f32[n], out: mut f32[n], n: len) -> f32 {{
    let mut s = 0.5;
    for i in 0..n {{
        s = s * {alpha:.3} + x[i];
        out[i] = s;
    }}
    for i in 0..n {{
        s = s + y[i] * 0.5;
    }}
    return s;
}}
"#
                );
                let (k512, k256) = (
                    compile_kproof_to_kasm(&src, Target::Avx512).unwrap(),
                    compile_kproof_to_kasm(&src, Target::Avx2).unwrap(),
                );
                let mut ref_s = 0.5f32;
                let mut ref_out = vec![0.0f32; n];
                for i in 0..n {
                    ref_s = ref_s * alpha + x[i];
                    ref_out[i] = ref_s;
                }
                for i in 0..n {
                    ref_s += y[i] * 0.5;
                }
                for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
                    let (vk, vc) = reg.register_kasm_text_variants(&format!("fml0_{case}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
                    let mut out = vec![0.0f32; n];
                    let got = GenericCtxHandle::new(vk, &vc).unwrap().call()
                        .ro_slice("x", &x).unwrap().ro_slice("y", &y).unwrap()
                        .rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap()
                        .run_f32().unwrap();
                    assert_f32_tier_match(got, ref_s, 1e-4, 1e-4, &format!("ml0 case {case} ({tag}) ret"));
                    for i in 0..n {
                        assert_f32_tier_match(out[i], ref_out[i], 1e-4, 1e-4, &format!("ml0 case {case} ({tag}) lane {i}"));
                    }
                }
            }
            1 => {
                // Helper fn with const-loop early return + nested branch
                let src = format!(
                    r#"
max_bytes 32768
fn helper_{case}(v: f32) -> f32 {{
    let mut acc = 0.0;
    for k in 0..{unroll_k} {{
        acc = acc + v * 0.5 + 0.25;
        if acc > {thresh:.3} {{
            return acc + 10.0;
        }}
    }}
    return acc;
}}
kernel fuzz_ml_{case}(x: f32[n], out: mut f32[n], n: len) {{
    for i in 0..n {{
        out[i] = helper_{case}(x[i]);
    }}
}}
"#
                );
                let (k512, k256) = (
                    compile_kproof_to_kasm(&src, Target::Avx512).unwrap(),
                    compile_kproof_to_kasm(&src, Target::Avx2).unwrap(),
                );
                for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
                    let (vk, vc) = reg.register_kasm_text_variants(&format!("fml1_{case}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
                    let mut out = vec![0.0f32; n];
                    GenericCtxHandle::new(vk, &vc).unwrap().call()
                        .ro_slice("x", &x).unwrap().rw_slice("out", &mut out).unwrap()
                        .u64("n", n as u64).unwrap().run_void().unwrap();
                    for i in 0..n {
                        let mut acc = 0.0f32;
                        let mut want = None;
                        for _ in 0..unroll_k {
                            acc = acc + x[i] * 0.5 + 0.25;
                            if acc > thresh {
                                want = Some(acc + 10.0);
                                break;
                            }
                        }
                        let want = want.unwrap_or(acc);
                        assert_f32_tier_match(out[i], want, 1e-4, 1e-4, &format!("ml1 case {case} ({tag}) lane {i}"));
                    }
                }
            }
            2 => {
                // Gather + emit compaction
                let src = format!(
                    r#"
max_bytes 32768
kernel fuzz_ml_{case}(tab: f32[m], idx: u32[n], x: f32[n], out: mut f32[n], m: len, n: len) -> u64 {{
    for i in 0..n {{
        let v = gather_masked(tab, idx[i]) + x[i] * 0.25;
        if v > {thresh:.3} {{
            emit(out, v);
        }}
    }}
}}
"#
                );
                let (k512, k256) = (
                    compile_kproof_to_kasm(&src, Target::Avx512).unwrap(),
                    compile_kproof_to_kasm(&src, Target::Avx2).unwrap(),
                );
                let mut ref_emitted = Vec::new();
                for i in 0..n {
                    let v = tab[(idx[i] as usize) & (m - 1)] + x[i] * 0.25;
                    if v > thresh {
                        ref_emitted.push(v);
                    }
                }
                for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
                    let (vk, vc) = reg.register_kasm_text_variants(&format!("fml2_{case}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
                    let mut out = vec![0.0f32; n];
                    let cnt = GenericCtxHandle::new(vk, &vc).unwrap().call()
                        .ro_slice("tab", &tab).unwrap().ro_slice("idx", &idx).unwrap()
                        .ro_slice("x", &x).unwrap().rw_slice("out", &mut out).unwrap()
                        .u64("m", m as u64).unwrap().u64("n", n as u64).unwrap()
                        .run_u64().unwrap() as usize;
                    assert_eq!(cnt, ref_emitted.len(), "ml2 case {case} ({tag}) emit count");
                    for j in 0..cnt {
                        assert_f32_tier_match(out[j], ref_emitted[j], 1e-5, 1e-5, &format!("ml2 case {case} ({tag}) out[{j}]"));
                    }
                }
            }
            _ => {
                // Const-loop gather_masked + second gather_masked loop
                let src = format!(
                    r#"
max_bytes 32768
kernel fuzz_ml_{case}(tab: f32[m], idx: u32[n], out: mut f32[n], m: len, n: len) {{
    for i in 0..n {{
        let mut acc = 0.0;
        for k in 0..{unroll_k} {{
            acc = acc + gather_masked(tab, idx[i]);
        }}
        out[i] = acc;
    }}
    for i in 0..n {{
        out[i] = out[i] + gather_masked(tab, idx[i]) * {alpha:.3};
    }}
}}
"#
                );
                let (k512, k256) = (
                    compile_kproof_to_kasm(&src, Target::Avx512).unwrap(),
                    compile_kproof_to_kasm(&src, Target::Avx2).unwrap(),
                );
                for (tag, reg) in [("avx2", &reg_avx2), ("auto", &reg_auto)] {
                    let (vk, vc) = reg.register_kasm_text_variants(&format!("fml3_{case}_{tag}"), &[k512.as_str(), k256.as_str()]).unwrap();
                    let mut out = vec![0.0f32; n];
                    GenericCtxHandle::new(vk, &vc).unwrap().call()
                        .ro_slice("tab", &tab).unwrap().ro_slice("idx", &idx).unwrap()
                        .rw_slice("out", &mut out).unwrap()
                        .u64("m", m as u64).unwrap().u64("n", n as u64).unwrap()
                        .run_void().unwrap();
                    for i in 0..n {
                        let g = tab[(idx[i] as usize) & (m - 1)];
                        let want = g * (unroll_k as f32) + g * alpha;
                        assert_f32_tier_match(out[i], want, 1e-5, 1e-5, &format!("ml3 case {case} ({tag}) lane {i}"));
                    }
                }
            }
        }
    }
}

/// 3. Adversarial IEEE-754 & high-register-pressure DAG fuzzer under `fp rel` and `fp exact` (`f32` & `f64`).
#[test]
fn fuzz_adversarial_ieee_and_register_pressure_dags() {
    let reg_auto = RuntimeRegistry::new();
    let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
    let mut rng = Rng::new(0x1EEE_7540_u64);

    let adv_f32: Vec<f32> = vec![
        0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5,
        1e-40, -1e-40, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
        88.4, 127.6, -88.0, 100.0, -100.0,
        f32::MAX, -f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
        std::f32::consts::PI, -std::f32::consts::PI, 0.0001,
    ];
    let adv_f32_b: Vec<f32> = adv_f32.iter().rev().copied().collect();
    let n32 = adv_f32.len();

    let unary_ops = [
        "exp", "exp2", "ln", "log2", "sqrt", "sin", "cos", "tanh", "sigmoid", "floor", "ceil", "round", "trunc", "abs",
    ];

    // 20 seeded f32 high-register-pressure DAGs (mix of fp rel and fp exact)
    for case in 0..20usize {
        let exact = case % 2 == 1;
        let hdr = if exact { "fp exact\nmax_bytes 65536\n" } else { "max_bytes 65536\n" };
        let mut body = String::new();
        let depth = 10 + (case % 6);
        body.push_str("        let v0 = x[i];\n");
        body.push_str("        let v1 = y[i];\n");
        for k in 2..depth {
            let a = format!("v{}", rng.usize(k));
            let b = format!("v{}", rng.usize(k));
            let expr = match rng.usize(7) {
                0 => format!("{a} + {b}"),
                1 => format!("{a} - {b}"),
                2 => format!("{a} * 0.5 + {b} * 0.25"),
                3 => format!("min({a}, {b})"),
                4 => format!("max({a}, {b})"),
                5 => {
                    let op = unary_ops[rng.usize(unary_ops.len())];
                    if exact && matches!(op, "exp" | "exp2" | "ln" | "log2" | "sin" | "cos" | "tanh" | "sigmoid") {
                        format!("clamp({a}, -10.0, 10.0)")
                    } else {
                        format!("{op}({a})")
                    }
                }
                _ => format!("select({a} > {b}, {a}, {b})"),
            };
            body.push_str(&format!("        let v{k} = {expr};\n"));
        }
        let last = depth - 1;
        let prev = depth - 2;
        body.push_str(&format!("        out[i] = v{last} + v{prev} * 0.125;\n"));
        let src = format!(
            "{hdr}kernel fuzz_dag32_{case}(x: f32[n], y: f32[n], out: mut f32[n], n: len) {{\n    for i in 0..n {{\n{body}    }}\n}}\n"
        );

        let k512 = compile_kproof_to_kasm(&src, Target::Avx512)
            .unwrap_or_else(|e| panic!("dag32 case {case} avx512 compile failed: {e}\n{src}"));
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2)
            .unwrap_or_else(|e| panic!("dag32 case {case} avx2 compile failed: {e}\n{src}"));
        let (vk2, vc2) = reg_avx2
            .register_kasm_text_variants(&format!("fd32_{case}_2"), &[k512.as_str(), k256.as_str()])
            .unwrap_or_else(|e| panic!("dag32 case {case} avx2 verify failed: {e}"));
        let (vka, vca) = reg_auto
            .register_kasm_text_variants(&format!("fd32_{case}_a"), &[k512.as_str(), k256.as_str()])
            .unwrap_or_else(|e| panic!("dag32 case {case} auto verify failed: {e}"));
        let (mut o2, mut oa) = (vec![0.0f32; n32], vec![0.0f32; n32]);
        GenericCtxHandle::new(vk2, &vc2).unwrap().call()
            .ro_slice("x", &adv_f32).unwrap().ro_slice("y", &adv_f32_b).unwrap()
            .rw_slice("out", &mut o2).unwrap().u64("n", n32 as u64).unwrap().run_void().unwrap();
        GenericCtxHandle::new(vka, &vca).unwrap().call()
            .ro_slice("x", &adv_f32).unwrap().ro_slice("y", &adv_f32_b).unwrap()
            .rw_slice("out", &mut oa).unwrap().u64("n", n32 as u64).unwrap().run_void().unwrap();

        for i in 0..n32 {
            if exact {
                if o2[i].is_nan() && oa[i].is_nan() {
                    continue;
                }
                assert_eq!(
                    o2[i].to_bits(),
                    oa[i].to_bits(),
                    "fp exact dag32 case {case} lane {i} must match bit-for-bit: avx2={} auto={}",
                    o2[i], oa[i]
                );
            } else {
                assert_f32_tier_match(
                    o2[i],
                    oa[i],
                    5e-4,
                    1e-4,
                    &format!("dag32 case {case} lane {i} (x={}, y={})", adv_f32[i], adv_f32_b[i]),
                );
            }
        }
    }

    // 10 seeded f64 adversarial DAGs (fp exact & fp rel)
    let adv_f64: Vec<f64> = vec![
        0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 1e-300, -1e-300,
        100.0, -100.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.25, -0.75, 4.0, 9.0,
    ];
    let adv_f64_b: Vec<f64> = adv_f64.iter().rev().copied().collect();
    let n64 = adv_f64.len();
    for case in 0..10usize {
        let exact = case % 2 == 1;
        let hdr = if exact { "fp exact\nmax_bytes 65536\n" } else { "max_bytes 65536\n" };
        let src = format!(
            r#"{hdr}kernel fuzz_dag64_{case}(x: f64[n], y: f64[n], out: mut f64[n], n: len) {{
    for i in 0..n {{
        let a = min(x[i], y[i]);
        let b = max(x[i], y[i]);
        let c = clamp(a + b * 0.5, -50.0, 50.0);
        let d = select(x[i] > 0.0, c * 1.25 - 0.5, c * 0.75 + 0.5);
        out[i] = d + abs(y[i]) * 0.125;
    }}
}}
"#
        );
        let k512 = compile_kproof_to_kasm(&src, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(&src, Target::Avx2).unwrap();
        let (vk2, vc2) = reg_avx2.register_kasm_text_variants(&format!("fd64_{case}_2"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (vka, vca) = reg_auto.register_kasm_text_variants(&format!("fd64_{case}_a"), &[k512.as_str(), k256.as_str()]).unwrap();
        let (mut o2, mut oa) = (vec![0.0f64; n64], vec![0.0f64; n64]);
        GenericCtxHandle::new(vk2, &vc2).unwrap().call()
            .ro_slice("x", &adv_f64).unwrap().ro_slice("y", &adv_f64_b).unwrap()
            .rw_slice("out", &mut o2).unwrap().u64("n", n64 as u64).unwrap().run_void().unwrap();
        GenericCtxHandle::new(vka, &vca).unwrap().call()
            .ro_slice("x", &adv_f64).unwrap().ro_slice("y", &adv_f64_b).unwrap()
            .rw_slice("out", &mut oa).unwrap().u64("n", n64 as u64).unwrap().run_void().unwrap();
        for i in 0..n64 {
            if exact {
                if o2[i].is_nan() && oa[i].is_nan() {
                    continue;
                }
                assert_eq!(o2[i].to_bits(), oa[i].to_bits(), "fp exact dag64 case {case} lane {i}");
            } else {
                assert_f64_tier_match(o2[i], oa[i], 1e-12, 1e-12, &format!("dag64 case {case} lane {i}"));
            }
        }
    }
}

/// 4. `meta.rs` soundness oracle: poison-fill `0xDEADBEEF` test for `full_overwrite_outputs`
///    and chunk-split parallel equivalence test for `auto_parallel_void_param` and `reduce_op`.
#[test]
fn fuzz_meta_soundness_oracle() {
    let reg = RuntimeRegistry::new();
    let mut rng = Rng::new(0xAE7A_500D_u64);
    let n = 41usize;
    let x: Vec<f32> = (0..n).map(|_| rng.f32_clean()).collect();
    let y: Vec<f32> = (0..n).map(|_| rng.f32_clean()).collect();

    let void_kernels: Vec<(&str, String)> = vec![
        (
            "pure_map",
            "kernel mo_map(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0 + y[i]; } }".into(),
        ),
        (
            "rmw_output",
            "kernel mo_rmw(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = out[i] + x[i] + y[i]; } }".into(),
        ),
        (
            "cond_write",
            "kernel mo_cond(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { if x[i] > 0.0 { out[i] = y[i]; } } }".into(),
        ),
        (
            "branch_both_write",
            "kernel mo_both(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { if x[i] > 0.0 { out[i] = y[i]; } else { out[i] = -y[i]; } } }".into(),
        ),
        (
            "rmw_in_branch",
            "kernel mo_rmwb(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { let v = out[i]; if x[i] > 0.0 { out[i] = v + y[i]; } else { out[i] = v - y[i]; } } }".into(),
        ),
        (
            "two_loops_overwrite_then_rmw",
            "kernel mo_2l(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } for i in 0..n { out[i] = out[i] + y[i]; } }".into(),
        ),
        (
            "stencil_sub_bound",
            "kernel mo_st(x: f32[n], y: f32[n], out: mut f32[n], n: len) { for i in 0..(n - 2) { out[i] = x[i] + x[i + 1] + y[i + 2]; } }".into(),
        ),
        (
            "recurrence_map",
            "kernel mo_rec(x: f32[n], y: f32[n], out: mut f32[n], n: len) { let mut s = 0.0; for i in 0..n { s = s * 0.5 + x[i] + y[i]; out[i] = s; } }".into(),
        ),
    ];

    for (name, src) in &void_kernels {
        let meta = extract_kproof_meta(src).unwrap_or_else(|e| panic!("{name} meta failed: {e}"));
        let v512 = compile_and_verify_target(src, Target::Avx512, Abi::host())
            .unwrap_or_else(|e| panic!("{name} avx512 verify failed: {e}"));
        let v256 = compile_and_verify_target(src, Target::Avx2, Abi::host())
            .unwrap_or_else(|e| panic!("{name} avx2 verify failed: {e}"));
        let (vk, vc) = reg
            .register_kasm_text_variants(&format!("mo_{name}"), &[v512.kasm_text.as_str(), v256.kasm_text.as_str()])
            .unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();

        // Oracle 1: If `meta.full_overwrite_outputs` claims `out`, pre-filling with 0xDEADBEEF MUST match zero-filled bit-for-bit!
        if meta.full_overwrite_outputs.iter().any(|o| o == "out") {
            let mut out_zero = vec![0.0f32; n];
            let mut out_poison = vec![f32::from_bits(0xDEAD_BEEF); n];
            h.call().ro_slice("x", &x).unwrap().ro_slice("y", &y).unwrap().rw_slice("out", &mut out_zero).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            h.call().ro_slice("x", &x).unwrap().ro_slice("y", &y).unwrap().rw_slice("out", &mut out_poison).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                assert_eq!(
                    out_zero[i].to_bits(),
                    out_poison[i].to_bits(),
                    "meta soundness violation on `{name}`: claimed full_overwrite_outputs=['out'] but lane {i} depended on initial buffer bits!"
                );
            }
        }

        // Oracle 2: If `meta.auto_parallel_void_param == Some("n")`, splitting into [0..mid] and [mid..n] MUST match full [0..n]!
        if meta.auto_parallel_void_param.as_deref() == Some("n") {
            let mid = 19usize;
            let init: Vec<f32> = (0..n).map(|k| k as f32 * 0.25).collect();
            let mut out_full = init.clone();
            let mut out_split = init;
            h.call().ro_slice("x", &x).unwrap().ro_slice("y", &y).unwrap().rw_slice("out", &mut out_full).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            h.call().ro_slice("x", &x[..mid]).unwrap().ro_slice("y", &y[..mid]).unwrap().rw_slice("out", &mut out_split[..mid]).unwrap().u64("n", mid as u64).unwrap().run_void().unwrap();
            h.call().ro_slice("x", &x[mid..]).unwrap().ro_slice("y", &y[mid..]).unwrap().rw_slice("out", &mut out_split[mid..]).unwrap().u64("n", (n - mid) as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                assert_f32_tier_match(
                    out_full[i],
                    out_split[i],
                    1e-6,
                    1e-6,
                    &format!("meta soundness violation on `{name}`: auto_parallel split mismatch at lane {i}"),
                );
            }
        }
    }

    // Oracle 3: Reduction chunk-split equivalence (rel vs fp exact)
    let red_kernels = [
        ("sum_rel", "kernel mr_sum(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }"),
        ("max_rel", "kernel mr_max(x: f32[n], n: len) -> f32 { let mut m = -1.0e30; for i in 0..n { m = max(m, x[i]); } return m; }"),
        ("min_rel", "kernel mr_min(x: f32[n], n: len) -> f32 { let mut m = 1.0e30; for i in 0..n { m = min(m, x[i]); } return m; }"),
        ("sum_exact", "fp exact\nkernel mr_sum_ex(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }"),
    ];
    for (name, src) in red_kernels {
        let meta = extract_kproof_meta(src).unwrap();
        if name == "sum_exact" {
            assert!(meta.reduce_op.is_none(), "fp exact reduction MUST NOT expose parallel reduce_op");
            continue;
        }
        let op = meta.reduce_op.as_deref().expect("rel reduction should have reduce_op");
        let k512 = compile_kproof_to_kasm(src, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(src, Target::Avx2).unwrap();
        let (vk, vc) = reg.register_kasm_text_variants(&format!("mr_{name}"), &[k512.as_str(), k256.as_str()]).unwrap();
        let h = GenericCtxHandle::new(vk, &vc).unwrap();
        let full = h.call().ro_slice("x", &x).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
        let mid = 19usize;
        let p1 = h.call().ro_slice("x", &x[..mid]).unwrap().u64("n", mid as u64).unwrap().run_f32().unwrap();
        let p2 = h.call().ro_slice("x", &x[mid..]).unwrap().u64("n", (n - mid) as u64).unwrap().run_f32().unwrap();
        let combined = match op {
            "sum" | "sum_f32" => p1 + p2,
            "max" | "max_f32" => p1.max(p2),
            "min" | "min_f32" => p1.min(p2),
            other => panic!("unexpected reduce_op: {other}"),
        };
        assert_f32_tier_match(full, combined, 1e-5, 1e-5, &format!("reduce_op split oracle `{name}`"));
    }
}
