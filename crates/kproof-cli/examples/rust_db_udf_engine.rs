//! Embedded Rust Columnar DB / Stream-Engine UDF Host (`kproof-runtime` Integration Showcase).
//!
//! Demonstrates how a Rust database or streaming engine (DataFusion, Polars, RisingWave,
//! GreptimeDB, ClickHouse-style) can safely execute untrusted user-authored SQL/stream UDFs
//! at native AVX2 / AVX-512 speed with:
//!   - ZERO `unsafe` code in the host engine,
//!   - ZERO copies over columnar Rust slices (`&[u8]` validity bitmaps, `&[f64]`, `&[f32]`),
//!   - Pure helper `fn` + guarded `f64` reductions + branchless SIMD `emit(...)` compaction,
//!   - Lock-free multi-core chunking via `std::thread::scope`,
//!   - Sub-millisecond rejection of hostile UDFs before any byte enters W^X memory.
//!
//! Run:
//!     cargo run --release --example rust_db_udf_engine -p kproof-cli

use kproof_lang::{compile_kproof_to_kasm, Target};
use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
use std::hint::black_box;
use std::time::Instant;

fn compile_untrusted_udf(
    reg: &RuntimeRegistry,
    key: &str,
    kp_src: &str,
) -> Result<GenericCtxHandle, String> {
    let k512 = compile_kproof_to_kasm(kp_src, Target::Avx512).map_err(|e| e.to_string())?;
    let k256 = compile_kproof_to_kasm(kp_src, Target::Avx2).map_err(|e| e.to_string())?;
    GenericCtxHandle::from_kasm_text_variants_in(reg, key, &[&k512, &k256])
        .map_err(|e| e.to_string())
}

fn best_ms(iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
    }
    best
}

fn main() {
    println!("========================================================================================");
    println!("  kproof-runtime Showcase: Embedded Rust Columnar DB / Stream-Engine UDF Host (0 unsafe)");
    println!("========================================================================================");

    let reg = RuntimeRegistry::new();

    // 1. User SQL UDF: Arrow-style u8 null-bitmap + f64 filtered net revenue aggregation
    let udf_sql_revenue = r#"
max_bytes 16384
fn net_line(p: f64, q: f64, d: f64) -> f64 {
    return p * q * (1.0 - d);
}
kernel sql_net_revenue(
    valid: u8[n],
    price: f64[n],
    qty: f64[n],
    disc: f64[n],
    min_price: f64,
    n: len
) -> f64 {
    let mut acc = 0.0;
    for i in 0..n {
        let line = net_line(price[i], qty[i], disc[i]);
        if valid[i] == 1 && price[i] >= min_price {
            acc = acc + line;
        }
    }
    return acc;
}
"#;

    let t_cmp0 = Instant::now();
    let rev_handle = compile_untrusted_udf(&reg, "sql_net_revenue", udf_sql_revenue)
        .expect("SQL revenue UDF must compile & verify");
    let cmp_ms = t_cmp0.elapsed().as_secs_f64() * 1000.0;

    let n = 4_000_000usize;
    let valid: Vec<u8> = (0..n).map(|i| if i % 7 == 0 { 0 } else { 1 }).collect();
    let price: Vec<f64> = (0..n).map(|i| 10.0 + ((i * 37) % 500) as f64 * 0.5).collect();
    let qty: Vec<f64> = (0..n).map(|i| 1.0 + (i % 12) as f64).collect();
    let disc: Vec<f64> = (0..n).map(|i| ((i % 20) as f64) * 0.01).collect();
    let min_price = 100.0f64;

    // Native release Rust reference
    let mut ref_total = 0.0f64;
    let rs_rev_ms = best_ms(5, || {
        let mut s = 0.0f64;
        for i in 0..n {
            if valid[i] == 1 && price[i] >= min_price {
                s += price[i] * qty[i] * (1.0 - disc[i]);
            }
        }
        ref_total = black_box(s);
    });

    // Single-core zero-copy kproof execution
    let mut kp_1c_total = 0.0f64;
    let kp_1c_ms = best_ms(5, || {
        kp_1c_total = rev_handle
            .call()
            .ro_slice("valid", &valid).unwrap()
            .ro_slice("price", &price).unwrap()
            .ro_slice("qty", &qty).unwrap()
            .ro_slice("disc", &disc).unwrap()
            .f64("min_price", min_price).unwrap()
            .run_f64()
            .unwrap();
        black_box(kp_1c_total);
    });

    // Multi-core lock-free parallel chunking over immutable slices (zero unsafe!)
    let threads = std::thread::available_parallelism()
        .map(|p| p.get().min(8))
        .unwrap_or(4);
    let chunk = n.div_ceil(threads);
    let mut kp_mc_total = 0.0f64;
    let kp_mc_ms = best_ms(7, || {
        let sum: f64 = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for t in 0..threads {
                let lo = (t * chunk).min(n);
                let hi = ((t + 1) * chunk).min(n);
                if lo >= hi {
                    continue;
                }
                let h = &rev_handle;
                let (v_s, p_s, q_s, d_s) = (&valid[lo..hi], &price[lo..hi], &qty[lo..hi], &disc[lo..hi]);
                handles.push(s.spawn(move || {
                    h.call()
                        .ro_slice("valid", v_s).unwrap()
                        .ro_slice("price", p_s).unwrap()
                        .ro_slice("qty", q_s).unwrap()
                        .ro_slice("disc", d_s).unwrap()
                        .f64("min_price", min_price).unwrap()
                        .run_f64()
                        .unwrap()
                }));
            }
            handles.into_iter().map(|jh| jh.join().unwrap()).sum()
        });
        kp_mc_total = black_box(sum);
    });

    let rel_err = (kp_mc_total - ref_total).abs() / ref_total.abs().max(1.0);
    assert!(rel_err < 1e-12, "Revenue mismatch: kp={kp_mc_total} ref={ref_total}");
    println!("\n[1/3] User SQL UDF — 4M-row Arrow u8+f64 Net Revenue (compile+verify={cmp_ms:.2} ms):");
    println!("      Native Rust (-O3 1c)   : {rs_rev_ms:6.2} ms");
    println!("      kproof-runtime (1c)    : {kp_1c_ms:6.2} ms  ({:.2}x vs Rust 1c)", rs_rev_ms / kp_1c_ms);
    println!(
        "      kproof-runtime ({threads}c)    : {kp_mc_ms:6.2} ms  ({:.2}x vs Rust 1c, rel_err={rel_err:.2e})",
        rs_rev_ms / kp_mc_ms
    );

    // 2. User Stream Filter UDF: Branchless AVX2/AVX-512 compaction of hot anomaly spikes
    let udf_compact = r#"
max_bytes 16384
kernel filter_spikes(x: f32[n], out: mut f32[n], thresh: f32, n: len) -> u64 {
    for i in 0..n {
        if x[i] > thresh {
            emit(out, x[i]);
        }
    }
}
"#;
    let cmp_handle = compile_untrusted_udf(&reg, "filter_spikes", udf_compact)
        .expect("Stream compaction UDF must compile & verify");
    // Real-world non-periodic telemetry stream (xorshift64 PRNG so branch prediction is realistic)
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let metrics: Vec<f32> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state & 0xFFFF) as f32) * (100.0 / 65536.0)
        })
        .collect();
    let thresh = 55.0f32;
    let mut out_rs = vec![0.0f32; n];
    let mut out_kp = vec![0.0f32; n];
    let mut cnt_rs = 0usize;
    let rs_cmp_ms = best_ms(5, || {
        let mut w = 0usize;
        for &v in &metrics {
            if v > thresh {
                out_rs[w] = v;
                w += 1;
            }
        }
        cnt_rs = black_box(w);
    });
    let mut cnt_kp = 0u64;
    let kp_cmp_ms = best_ms(5, || {
        cnt_kp = cmp_handle
            .call()
            .ro_slice("x", &metrics).unwrap()
            .rw_slice("out", &mut out_kp).unwrap()
            .f32("thresh", thresh).unwrap()
            .run_u64()
            .unwrap();
        black_box(cnt_kp);
    });
    assert_eq!(cnt_kp as usize, cnt_rs);
    assert_eq!(&out_kp[..cnt_rs], &out_rs[..cnt_rs]);
    println!("\n[2/3] User Stream Compaction UDF — 4M f32 anomaly spikes ({cnt_rs} emitted, 0-ULP bit-exact):");
    println!("      Native Rust (-O3 1c)   : {rs_cmp_ms:6.2} ms");
    println!(
        "      kproof-runtime (1c)    : {kp_cmp_ms:6.2} ms  ({:.2}x vs Rust -O3)",
        rs_cmp_ms / kp_cmp_ms
    );

    // 3. Hostile Database UDF Rejection Gauntlet
    let hostile = [
        (
            "write_readonly_column",
            "kernel bad(p: f64[n], out: mut f64[n], n: len) { for i in 0..n { p[i] = 0.0; out[i] = p[i]; } }",
        ),
        (
            "oob_column_read",
            "kernel bad(p: f64[n], out: mut f64[n], n: len) { for i in 0..n { out[i] = p[i + 50]; } }",
        ),
        (
            "recursive_helper_dos",
            "fn f(x: f32) -> f32 { return f(x); } kernel bad(p: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = f(p[i]); } }",
        ),
    ];
    println!("\n[3/3] Hostile DB UDF Gauntlet (3/3 must reject before W^X load):");
    for (name, bad_src) in hostile {
        let t0 = Instant::now();
        let res = compile_untrusted_udf(&reg, name, bad_src);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(res.is_err(), "Hostile DB UDF was NOT rejected: {name}");
        println!("      - {name:24} -> BLOCKED in {dt:6.3} ms");
    }

    println!("\n[PASS] Embedded Rust Columnar DB UDF Host verified with 0 unsafe code!");
}
