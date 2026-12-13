//! Native Release Rust (`-C opt-level=3`) vs `kproof-runtime` Verified Kernel Benchmark Suite.
//!
//! Run: `cargo run --release --example rust_vs_kproof --offline`
//!
//! Benchmarks 8 distinct workloads head-to-head against LLVM auto-vectorized safe Rust,
//! including explicit weak spots (`uint8` scalar vs LLVM byte-SIMD, tiny-N call overhead,
//! and lock-free multi-core `std::thread::scope` sharing one `Arc<VerifiedKernel>`).

use kproof_lang::{compile_kproof_to_kasm, Target};
use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

fn compile_handle(reg: &RuntimeRegistry, key: &str, kproof_src: &str) -> GenericCtxHandle {
    let k512 = compile_kproof_to_kasm(kproof_src, Target::Avx512).expect("compile avx512");
    let k256 = compile_kproof_to_kasm(kproof_src, Target::Avx2).expect("compile avx2");
    GenericCtxHandle::from_kasm_text_variants_in(reg, key, &[&k512, &k256]).expect("verify")
}

fn best_ms(iters: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    best
}

fn erff_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (fast accurate pure-Rust erf for baseline comparison)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn main() {
    println!("==================================================================================");
    println!("  NATIVE RUST (--release / LLVM) vs `kproof-runtime` VERIFIED KERNEL ENGINE");
    println!("==================================================================================");

    let reg = RuntimeRegistry::new();

    // 1. Black-Scholes + 3 Greeks (1M)
    {
        let kproof = r#"
max_bytes 16384
kernel bs_rs(
    S: f32[n], K: f32[n], T: f32[n], sig: f32[n],
    oc: mut f32[n], od: mut f32[n], og: mut f32[n], ov: mut f32[n],
    n: len, r: f32
) {
    for i in 0..n {
        let s = S[i]
        let k = K[i]
        let t = T[i]
        let v = sig[i]
        let sqrt_t = sqrt(t)
        let vsqrt = v * sqrt_t
        let d1 = (log(s / k) + (r + 0.5 * v * v) * t) / vsqrt
        let d2 = d1 - vsqrt
        let nd1 = norm_cdf(d1)
        let nd2 = norm_cdf(d2)
        let disc = exp((-r) * t)
        let pdf = 0.39894228 * exp((-0.5) * d1 * d1)
        oc[i] = s * nd1 - k * disc * nd2
        od[i] = nd1
        og[i] = pdf / (s * vsqrt)
        ov[i] = s * pdf * sqrt_t
    }
}
"#;
        let h = compile_handle(&reg, "bs_rs", kproof);
        let n = 1_000_000usize;
        let s: Vec<f32> = (0..n).map(|i| 50.0 + (i % 1000) as f32 * 0.1).collect();
        let k: Vec<f32> = (0..n).map(|i| 55.0 + ((i * 7) % 1000) as f32 * 0.1).collect();
        let t: Vec<f32> = (0..n).map(|i| 0.1 + (i % 500) as f32 * 0.004).collect();
        let sig: Vec<f32> = (0..n).map(|i| 0.15 + (i % 300) as f32 * 0.001).collect();
        let mut oc = vec![0.0f32; n];
        let mut od = vec![0.0f32; n];
        let mut og = vec![0.0f32; n];
        let mut ov = vec![0.0f32; n];
        let r_rate = 0.05f32;

        let rs_ms = best_ms(5, || {
            let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
            let inv_s2p = 0.39894228f32;
            for i in 0..n {
                let sv = s[i];
                let kv = k[i];
                let tv = t[i];
                let vv = sig[i];
                let sqt = tv.sqrt();
                let vsq = vv * sqt;
                let d1 = ((sv / kv).ln() + (r_rate + 0.5 * vv * vv) * tv) / vsq;
                let d2 = d1 - vsq;
                let nd1 = 0.5 * (1.0 + erff_approx(d1 * inv_s2));
                let nd2 = 0.5 * (1.0 + erff_approx(d2 * inv_s2));
                let disc = (-r_rate * tv).exp();
                let pdf = inv_s2p * (-0.5 * d1 * d1).exp();
                oc[i] = sv * nd1 - kv * disc * nd2;
                od[i] = nd1;
                og[i] = pdf / (sv * vsq);
                ov[i] = sv * pdf * sqt;
            }
            black_box(&oc);
        });
        let oc_ref = oc.clone();

        let kproof_ms = best_ms(7, || {
            h.call()
                .ro_slice("S", &s).unwrap()
                .ro_slice("K", &k).unwrap()
                .ro_slice("T", &t).unwrap()
                .ro_slice("sig", &sig).unwrap()
                .rw_slice("oc", &mut oc).unwrap()
                .rw_slice("od", &mut od).unwrap()
                .rw_slice("og", &mut og).unwrap()
                .rw_slice("ov", &mut ov).unwrap()
                .f32("r", r_rate).unwrap()
                .run_void().unwrap();
            black_box(&oc);
        });

        // Multi-core std::thread::scope sharing one GenericCtxHandle with ZERO locks!
        let h_arc = Arc::new(h);
        let par_ms = best_ms(7, || {
            let threads = 8usize;
            let chunk = (n / threads) & !63;
            std::thread::scope(|sc| {
                let mut oc_rem = oc.as_mut_slice();
                let mut od_rem = od.as_mut_slice();
                let mut og_rem = og.as_mut_slice();
                let mut ov_rem = ov.as_mut_slice();
                for tid in 0..threads {
                    let start = tid * chunk;
                    let len = if tid + 1 == threads { n - start } else { chunk };
                    let (oc_c, oc_r) = oc_rem.split_at_mut(len); oc_rem = oc_r;
                    let (od_c, od_r) = od_rem.split_at_mut(len); od_rem = od_r;
                    let (og_c, og_r) = og_rem.split_at_mut(len); og_rem = og_r;
                    let (ov_c, ov_r) = ov_rem.split_at_mut(len); ov_rem = ov_r;
                    let hh = Arc::clone(&h_arc);
                    let (ss, kk, tt, vv) = (&s[start..start + len], &k[start..start + len], &t[start..start + len], &sig[start..start + len]);
                    sc.spawn(move || {
                        hh.call()
                            .ro_slice("S", ss).unwrap()
                            .ro_slice("K", kk).unwrap()
                            .ro_slice("T", tt).unwrap()
                            .ro_slice("sig", vv).unwrap()
                            .rw_slice("oc", oc_c).unwrap()
                            .rw_slice("od", od_c).unwrap()
                            .rw_slice("og", og_c).unwrap()
                            .rw_slice("ov", ov_c).unwrap()
                            .f32("r", r_rate).unwrap()
                            .run_void().unwrap();
                    });
                }
            });
            black_box(&oc);
        });

        let max_rel = oc.iter().zip(&oc_ref).map(|(a, b)| (a - b).abs() / (b.abs() + 1.0)).fold(0.0f32, f32::max);
        println!(
            "  1. Black-Scholes + 3 Greeks (1M)  : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | kproof 8c={:5.2} ms ({:5.2}x) | err={:.2e}",
            rs_ms, kproof_ms, rs_ms / kproof_ms, par_ms, rs_ms / par_ms, max_rel
        );
    }

    // 2. 3D LiDAR SDF (500k x 16)
    {
        let kproof = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/kernels/lidar_obstacle_dist.kp"),
        ).expect("read lidar");
        let h = compile_handle(&reg, "lidar_rs", &kproof);
        let n = 500_000usize;
        let m = 16usize;
        let px: Vec<f32> = (0..n).map(|i| (i % 100) as f32 * 0.2 - 10.0).collect();
        let py: Vec<f32> = (0..n).map(|i| ((i * 3) % 100) as f32 * 0.2 - 10.0).collect();
        let pz: Vec<f32> = (0..n).map(|i| ((i * 7) % 50) as f32 * 0.1).collect();
        let bx: Vec<f32> = (0..m).map(|j| j as f32 * 1.5 - 12.0).collect();
        let by: Vec<f32> = (0..m).map(|j| j as f32 * 1.1 - 8.0).collect();
        let bz: Vec<f32> = vec![1.25; m];
        let hx: Vec<f32> = vec![0.5; m];
        let hy: Vec<f32> = vec![0.5; m];
        let hz: Vec<f32> = vec![1.25; m];
        let mut out_rs = vec![0.0f32; n];
        let mut out_kproof = vec![0.0f32; n];

        let rs_ms = best_ms(7, || {
            for i in 0..n {
                let (x, y, z) = (px[i], py[i], pz[i]);
                let mut best = 1.0e9f32;
                for j in 0..m {
                    let dx = ((x - bx[j]).abs() - hx[j]).max(0.0);
                    let dy = ((y - by[j]).abs() - hy[j]).max(0.0);
                    let dz = ((z - bz[j]).abs() - hz[j]).max(0.0);
                    best = best.min(dx * dx + dy * dy + dz * dz);
                }
                out_rs[i] = best.sqrt();
            }
            black_box(&out_rs);
        });
        let kproof_ms = best_ms(7, || {
            h.call()
                .ro_slice("px", &px).unwrap()
                .ro_slice("py", &py).unwrap()
                .ro_slice("pz", &pz).unwrap()
                .ro_slice("bx", &bx).unwrap()
                .ro_slice("by", &by).unwrap()
                .ro_slice("bz", &bz).unwrap()
                .ro_slice("hx", &hx).unwrap()
                .ro_slice("hy", &hy).unwrap()
                .ro_slice("hz", &hz).unwrap()
                .rw_slice("out_dist", &mut out_kproof).unwrap()
                .run_void().unwrap();
            black_box(&out_kproof);
        });
        let max_err = out_rs.iter().zip(&out_kproof).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "  2. 3D LiDAR SDF (500k x 16)       : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | max_abs={:.2e}",
            rs_ms, kproof_ms, rs_ms / kproof_ms, max_err
        );
    }

    // 3. 5M Stream Compaction (vpcompressd)
    {
        let kproof = r#"
max_bytes 16384
kernel compact_rs(price: f32[n], vol: f32[n], ids: u32[n], out: mut u32[n], n: len, lo: f32, hi: f32, vm: f32) -> u64 {
    for i in 0..n {
        if price[i] >= lo && price[i] <= hi && vol[i] >= vm {
            emit(out, ids[i])
        }
    }
}
"#;
        let h = compile_handle(&reg, "compact_rs", kproof);
        let n = 5_000_000usize;
        let mut s = 0x9e3779b9u32;
        let mut next = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
        let price: Vec<f32> = (0..n).map(|_| (next() % 10000) as f32 * 0.01).collect();
        let vol: Vec<f32> = (0..n).map(|_| (next() % 1000) as f32).collect();
        let ids: Vec<u32> = (0..n as u32).collect();
        let mut out_rs = vec![0u32; n];
        let mut out_kproof = vec![0u32; n];
        let mut cnt_rs = 0usize;
        let mut cnt_kproof = 0u64;

        let rs_ms = best_ms(5, || {
            let mut w = 0usize;
            for i in 0..n {
                let p = price[i];
                if p >= 20.0 && p <= 50.0 && vol[i] >= 650.0 {
                    out_rs[w] = ids[i];
                    w += 1;
                }
            }
            cnt_rs = black_box(w);
        });
        let kproof_ms = best_ms(5, || {
            cnt_kproof = h.call()
                .ro_slice("price", &price).unwrap()
                .ro_slice("vol", &vol).unwrap()
                .ro_slice("ids", &ids).unwrap()
                .rw_slice("out", &mut out_kproof).unwrap()
                .f32("lo", 20.0).unwrap()
                .f32("hi", 50.0).unwrap()
                .f32("vm", 650.0).unwrap()
                .run_u64().unwrap();
            black_box(cnt_kproof);
        });
        assert_eq!(cnt_rs as u64, cnt_kproof);
        assert_eq!(&out_rs[..cnt_rs], &out_kproof[..cnt_rs]);

        // Zero-allocation 2-phase 8-core parallel compaction (Phase 1 disjoint chunk emit -> Phase 2 in-place pack)
        let h_arc = Arc::new(h);
        let mut cnt_par = 0usize;
        let par_ms = best_ms(5, || {
            let threads = 8usize;
            let chunk = (n / threads) & !63;
            let mut starts = [0usize; 8];
            let mut counts = [0usize; 8];
            std::thread::scope(|sc| {
                let mut out_rem = out_kproof.as_mut_slice();
                let mut cnt_rem = counts.as_mut_slice();
                for tid in 0..threads {
                    let start = tid * chunk;
                    let len = if tid + 1 == threads { n - start } else { chunk };
                    starts[tid] = start;
                    let (out_c, out_r) = out_rem.split_at_mut(len);
                    out_rem = out_r;
                    let (c_slot, c_r) = cnt_rem.split_at_mut(1);
                    cnt_rem = c_r;
                    let hh = Arc::clone(&h_arc);
                    let (pr_c, vl_c, id_c) = (&price[start..start + len], &vol[start..start + len], &ids[start..start + len]);
                    sc.spawn(move || {
                        c_slot[0] = hh.call()
                            .ro_slice("price", pr_c).unwrap()
                            .ro_slice("vol", vl_c).unwrap()
                            .ro_slice("ids", id_c).unwrap()
                            .rw_slice("out", out_c).unwrap()
                            .f32("lo", 20.0).unwrap()
                            .f32("hi", 50.0).unwrap()
                            .f32("vm", 650.0).unwrap()
                            .run_u64().unwrap() as usize;
                    });
                }
            });
            let mut dst_pos = 0usize;
            for tid in 0..threads {
                let c = counts[tid];
                let st = starts[tid];
                if c > 0 && dst_pos != st {
                    out_kproof.copy_within(st..st + c, dst_pos);
                }
                dst_pos += c;
            }
            cnt_par = black_box(dst_pos);
        });
        assert_eq!(cnt_rs, cnt_par);
        assert_eq!(&out_rs[..cnt_rs], &out_kproof[..cnt_rs]);
        println!(
            "  3. 5M Columnar vpcompressd        : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | kproof 8c={:5.2} ms ({:5.2}x) | exact={} rows",
            rs_ms, kproof_ms, rs_ms / kproof_ms, par_ms, rs_ms / par_ms, cnt_kproof
        );
    }

    // 4. 4M Masked Indirect LUT Gather
    {
        let kproof = r#"
max_bytes 16384
kernel gather_rs(idx: u32[n], tbl: f32[tlen], out: mut f32[n], n: len, tlen: len) {
    for i in 0..n {
        out[i] = gather_masked(tbl, idx[i])
    }
}
"#;
        let h = compile_handle(&reg, "gather_rs", kproof);
        let n = 4_000_000usize;
        let tlen = 4096usize;
        let idx: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(2654435761)).collect();
        let tbl: Vec<f32> = (0..tlen).map(|i| i as f32 * 0.25).collect();
        let mut out_rs = vec![0.0f32; n];
        let mut out_kproof = vec![0.0f32; n];
        let mask = tlen - 1;
        let rs_ms = best_ms(7, || {
            for i in 0..n {
                out_rs[i] = tbl[(idx[i] as usize) & mask];
            }
            black_box(&out_rs);
        });
        let kproof_ms = best_ms(7, || {
            h.call()
                .ro_slice("idx", &idx).unwrap()
                .ro_slice("tbl", &tbl).unwrap()
                .rw_slice("out", &mut out_kproof).unwrap()
                .run_void().unwrap();
            black_box(&out_kproof);
        });
        assert_eq!(out_rs, out_kproof);
        println!(
            "  4. 4M Masked Indirect LUT Gather  : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | bit-exact",
            rs_ms, kproof_ms, rs_ms / kproof_ms
        );
    }

    // 5. MurmurHash3 fmix32 (10M u32)
    {
        let kproof = r#"
max_bytes 16384
kernel murmur_rs(keys: u32[n], out: mut u32[n], n: len) {
    for i in 0..n {
        let mut h = keys[i]
        h = h ^ (h >> 16)
        h = u32_mul(h, 0x85ebca6b)
        h = h ^ (h >> 13)
        h = u32_mul(h, 0xc2b2ae35)
        h = h ^ (h >> 16)
        out[i] = h
    }
}
"#;
        let h = compile_handle(&reg, "murmur_rs", kproof);
        let n = 10_000_000usize;
        let keys: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let mut out_rs = vec![0u32; n];
        let mut out_kproof = vec![0u32; n];
        let rs_ms = best_ms(5, || {
            for (o, &k) in out_rs.iter_mut().zip(&keys) {
                let mut v = k;
                v ^= v >> 16;
                v = v.wrapping_mul(0x85ebca6b);
                v ^= v >> 13;
                v = v.wrapping_mul(0xc2b2ae35);
                v ^= v >> 16;
                *o = v;
            }
            black_box(&out_rs);
        });
        let kproof_ms = best_ms(5, || {
            h.call()
                .ro_slice("keys", &keys).unwrap()
                .rw_slice("out", &mut out_kproof).unwrap()
                .run_void().unwrap();
            black_box(&out_kproof);
        });
        assert_eq!(out_rs, out_kproof);
        println!(
            "  5. Murmur3 fmix32 (10M u32)       : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | bit-exact",
            rs_ms, kproof_ms, rs_ms / kproof_ms
        );
    }

    // 6. [MENDED!] 4K uint8 Chroma-Key via 64-byte/iter AVX-512BW byte-SIMD!
    {
        let kasm = r#"
kernel chroma_u8_avx512bw_rs
abi portable
features avx512f, avx512bw
returns void
region r ro elem=1 len=n
region g ro elem=1 len=n
region b ro elem=1 len=n
region m rw elem=1 len=n disjoint=r,g,b
param ctx ctx {
  +0 r ptr(r)
  +8 g ptr(g)
  +16 b ptr(b)
  +24 m ptr(m)
  +32 n u64(0..=16777216)
}
entry:
  push saved0
  push saved1
  push saved2
  push saved3
  ld64 saved0, [arg0 + 0]
  ld64 saved1, [arg0 + 8]
  ld64 saved2, [arg0 + 16]
  ld64 saved3, [arg0 + 24]
  ld64 arg1, [arg0 + 32]
  xor0 arg2
  vconst zmm16, 0x23232323
  vconst zmm17, 0x63636363
  vconst zmm18, 0x01010101
vloop:
  @inv reg saved0 = ptr(r, 0)
  @inv reg saved1 = ptr(g, 0)
  @inv reg saved2 = ptr(b, 0)
  @inv reg saved3 = ptr(m, 0)
  @inv reg arg1 = eq(n)
  @inv reg arg2 = scalar
  @inv stack saved0, saved1, saved2, saved3
  @inv vec 16, 17, 18
  @inv fact arg2 <= n
  @inv var n - arg2
  lea tmp0, [arg2 + 64]
  cmp tmp0, arg1
  ja tail
  vmovdqu zmm0, [saved0 + arg2]
  vmovdqu zmm1, [saved1 + arg2]
  vmovdqu zmm2, [saved2 + arg2]
  vpmaxub zmm0, zmm0, zmm2
  vpaddusb zmm0, zmm0, zmm16
  vpsubusb zmm0, zmm1, zmm0
  vpsubusb zmm1, zmm1, zmm17
  vpminub zmm0, zmm0, zmm1
  vpminub zmm0, zmm0, zmm18
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vpaddusb zmm0, zmm0, zmm0
  vmovdqu [saved3 + arg2], zmm0
  add arg2, 64
  jmp vloop
tail:
  @inv reg saved0 = ptr(r, 0)
  @inv reg saved1 = ptr(g, 0)
  @inv reg saved2 = ptr(b, 0)
  @inv reg saved3 = ptr(m, 0)
  @inv reg arg1 = eq(n)
  @inv reg arg2 = scalar
  @inv stack saved0, saved1, saved2, saved3
  @inv fact arg2 <= n
  @inv var n - arg2
  cmp arg2, arg1
  jae done
  ld8 tmp0, [saved1 + arg2]
  ld8 tmp1, [saved0 + arg2]
  ld8 ret0, [saved2 + arg2]
  cmp tmp1, ret0
  cmovb tmp1, ret0
  add tmp1, 35
  xor0 ret0
  cmp tmp0, 100
  jb store
  cmp tmp0, tmp1
  jbe store
  mov ret0, 255
store:
  st8 [saved3 + arg2], ret0
  add arg2, 1
  jmp tail
done:
  vzeroupper
  pop saved3
  pop saved2
  pop saved1
  pop saved0
  ret
"#;
        let kasm_avx2 = r#"
kernel chroma_u8_avx2_rs
abi portable
features avx2
returns void
region r ro elem=1 len=n
region g ro elem=1 len=n
region b ro elem=1 len=n
region m rw elem=1 len=n disjoint=r,g,b
param ctx ctx {
  +0 r ptr(r)
  +8 g ptr(g)
  +16 b ptr(b)
  +24 m ptr(m)
  +32 n u64(0..=16777216)
}
entry:
  push saved0
  push saved1
  push saved2
  push saved3
  ld64 saved0, [arg0 + 0]
  ld64 saved1, [arg0 + 8]
  ld64 saved2, [arg0 + 16]
  ld64 saved3, [arg0 + 24]
  ld64 arg1, [arg0 + 32]
  xor0 arg2
  vconst ymm3, 0x23232323
  vconst ymm4, 0x63636363
  vconst ymm5, 0x01010101
vloop:
  @inv reg saved0 = ptr(r, 0)
  @inv reg saved1 = ptr(g, 0)
  @inv reg saved2 = ptr(b, 0)
  @inv reg saved3 = ptr(m, 0)
  @inv reg arg1 = eq(n)
  @inv reg arg2 = scalar
  @inv stack saved0, saved1, saved2, saved3
  @inv vec 3, 4, 5
  @inv fact arg2 <= n
  @inv var n - arg2
  lea tmp0, [arg2 + 32]
  cmp tmp0, arg1
  ja tail
  vmovdqu ymm0, [saved0 + arg2]
  vmovdqu ymm1, [saved1 + arg2]
  vmovdqu ymm2, [saved2 + arg2]
  vpmaxub ymm0, ymm0, ymm2
  vpaddusb ymm0, ymm0, ymm3
  vpsubusb ymm0, ymm1, ymm0
  vpsubusb ymm1, ymm1, ymm4
  vpminub ymm0, ymm0, ymm1
  vpminub ymm0, ymm0, ymm5
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vpaddusb ymm0, ymm0, ymm0
  vmovdqu [saved3 + arg2], ymm0
  add arg2, 32
  jmp vloop
tail:
  @inv reg saved0 = ptr(r, 0)
  @inv reg saved1 = ptr(g, 0)
  @inv reg saved2 = ptr(b, 0)
  @inv reg saved3 = ptr(m, 0)
  @inv reg arg1 = eq(n)
  @inv reg arg2 = scalar
  @inv stack saved0, saved1, saved2, saved3
  @inv fact arg2 <= n
  @inv var n - arg2
  cmp arg2, arg1
  jae done
  ld8 tmp0, [saved1 + arg2]
  ld8 tmp1, [saved0 + arg2]
  ld8 ret0, [saved2 + arg2]
  cmp tmp1, ret0
  cmovb tmp1, ret0
  add tmp1, 35
  xor0 ret0
  cmp tmp0, 100
  jb store
  cmp tmp0, tmp1
  jbe store
  mov ret0, 255
store:
  st8 [saved3 + arg2], ret0
  add arg2, 1
  jmp tail
done:
  vzeroupper
  pop saved3
  pop saved2
  pop saved1
  pop saved0
  ret
"#;
        let h = GenericCtxHandle::from_kasm_text_variants_in(&reg, "chroma_rs", &[kasm, kasm_avx2]).expect("verify");
        let n = 3840 * 2160usize;
        let r: Vec<u8> = (0..n).map(|i| (i & 255) as u8).collect();
        let g: Vec<u8> = (0..n).map(|i| ((i * 3) & 255) as u8).collect();
        let b: Vec<u8> = (0..n).map(|i| ((i * 7) & 255) as u8).collect();
        let mut m_rs = vec![0u8; n];
        let mut m_kproof = vec![0u8; n];
        let rs_ms = best_ms(5, || {
            for i in 0..n {
                let gv = g[i] as u16;
                let mx = (r[i].max(b[i])) as u16;
                m_rs[i] = if gv >= 100 && gv > mx + 35 { 255 } else { 0 };
            }
            black_box(&m_rs);
        });
        let kproof_ms = best_ms(5, || {
            h.call()
                .ro_slice("r", &r).unwrap()
                .ro_slice("g", &g).unwrap()
                .ro_slice("b", &b).unwrap()
                .rw_slice("m", &mut m_kproof).unwrap()
                .run_void().unwrap();
            black_box(&m_kproof);
        });
        assert_eq!(m_rs, m_kproof);
        let chroma_tier = if kproof_exec::host_supports(kproof_spec::CpuFeature::Avx512Bw) {
            "64B AVX512BW"
        } else {
            "32B AVX2"
        };
        println!(
            "  6. 4K uint8 Chroma ({:12}) : Rust={:6.2} ms | kproof 1c={:5.2} ms ({:5.2}x) | bit-exact",
            chroma_tier, rs_ms, kproof_ms, rs_ms / kproof_ms
        );
    }

    // 7. Tiny-N Call Overhead (`GenericCtxHandle` vs pre-bound `FastCtx` vs native Rust)
    {
        let kproof = "kernel saxpy_rs(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i] } }";
        let h = compile_handle(&reg, "saxpy_rs", kproof);
        let fast = h.prepare_fast::<f32, 1, 1, 1>(["x"], ["y"], "n", ["a"]).unwrap();
        let sx = h.field_slot("x").unwrap();
        let sy = h.field_slot("y").unwrap();
        let sa = h.field_slot("a").unwrap();
        println!("\n  7. Tiny-N Rust Call Overhead (SAXPY ns/call, 200k reps):");
        for &n in &[64usize, 256, 1024, 4096] {
            let x = vec![1.0f32; n];
            let mut y = vec![0.0f32; n];
            let reps = 200_000usize;
            let t0 = Instant::now();
            for _ in 0..reps {
                let a = black_box(1.0001f32);
                for (yv, &xv) in y.iter_mut().zip(&x) {
                    *yv = a * xv + *yv;
                }
                black_box(&mut y);
            }
            let rs_ns = t0.elapsed().as_nanos() as f64 / reps as f64;

            let t1 = Instant::now();
            for _ in 0..reps {
                h.call()
                    .ro_slice_slot(sx, &x).unwrap()
                    .rw_slice_slot(sy, &mut y).unwrap()
                    .f32_slot(sa, 1.0001).unwrap()
                    .run_void().unwrap();
                black_box(&mut y);
            }
            let generic_ns = t1.elapsed().as_nanos() as f64 / reps as f64;

            let t2 = Instant::now();
            for _ in 0..reps {
                fast.run_void([&x], [&mut y], [1.0001]).unwrap();
                black_box(&mut y);
            }
            let fast_ns = t2.elapsed().as_nanos() as f64 / reps as f64;
            println!(
                "     N={:4} : Rust={:6.1} ns | Generic={:6.1} ns | FastCtx={:6.1} ns ({:5.2}x vs Rust, {:+.1} ns)",
                n, rs_ns, generic_ns, fast_ns, rs_ns / fast_ns, fast_ns - rs_ns
            );
        }
    }
}
