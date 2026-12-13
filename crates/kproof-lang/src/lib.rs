#![forbid(unsafe_code)]

//! `kproof-lang`: High-level domain-agnostic numeric micro-kernel DSL compiler.
//!
//! Compiles concise `.kp` source code into portable **AVX-512 (16-wide)** AND **AVX2 (8-wide)**
//! `.kasm` kernels with exact scalar tail loops, automatic Win64 `save_xmm`/`restore_xmm`, and
//! automatic loop invariants — then verifies every emitted byte through `kproof-verify`.
//!
//! **Security invariant:** `kproof-lang` lives 100% outside the Trusted Computing Base (`kproof-verify`).
//! Even a compiler bug can never produce unsafe executable memory.

pub mod ast;
pub mod codegen;
pub mod meta;
pub mod parser;
pub mod typed_codegen;

pub use ast::{HelperFnDef, KernelDef, KernelParam, Program, RetType, Target};
pub use codegen::compile_to_kasm;
pub use meta::{extract_kernel_metadata, KernelDslMetadata, WorkTerm};
pub use parser::parse_kproof;

use kproof_encode::{encode_kasm_text_with_map, KasmModule, SourceMap};
use kproof_spec::{Abi, Diagnostic, ErrorOwner, ProofMap, VerificationCertificate};

/// A compiled and TCB-verified target variant produced from `.kp` source.
#[derive(Debug, Clone)]
pub struct VerifiedVariant {
    pub target: Target,
    pub kasm_text: String,
    pub module: KasmModule,
    pub code: Vec<u8>,
    pub proof: ProofMap,
    pub certificate: VerificationCertificate,
}

#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    #[error("parse error: {0}")]
    Parse(String),
    #[error("codegen error: {0}")]
    Codegen(String),
    #[error("encode error: {0}")]
    Encode(String),
    #[error("TCB verification rejected generated {target:?} kernel:\n{formatted}")]
    Verify {
        target: Target,
        diagnostic: Diagnostic,
        formatted: String,
        kasm_text: String,
    },
}

/// Classify a codegen rejection message into its 4-way remediation owner (`Author`, `Compiler`, `HostPolicy`).
pub fn classify_codegen_owner(msg: &str) -> ErrorOwner {
    let m = msg.to_ascii_lowercase();
    if m.contains("exceeds safety limit")
        || m.contains("exceeds max_safe_region_bytes")
        || m.contains("max_bytes")
        || m.contains("max_elems")
        || m.contains("budget")
    {
        if m.contains("gpr budget") || m.contains("opmask") || m.contains("vector register") || m.contains("register") {
            return ErrorOwner::Compiler;
        }
        return ErrorOwner::HostPolicy;
    }
    if m.contains("not yet supported")
        || m.contains("is not supported")
        || m.contains("unsupported")
        || m.contains("could not be pinned")
        || m.contains("too many arrays")
        || m.contains("available gpr")
        || m.contains("available avx-512 opmask")
        || m.contains("supports at most")
        || m.contains("supports 1..=")
        || m.contains("at most one `emit")
        || m.contains("exceeded available")
    {
        return ErrorOwner::Compiler;
    }
    ErrorOwner::Author
}

impl CompileError {
    /// Classify which layer owns remediation for this compilation/verification error.
    pub fn owner(&self) -> ErrorOwner {
        match self {
            CompileError::Parse(_) => ErrorOwner::Author,
            CompileError::Codegen(msg) => classify_codegen_owner(msg),
            CompileError::Encode(_) => ErrorOwner::Compiler,
            CompileError::Verify { diagnostic, .. } => diagnostic.code.owner(),
        }
    }
}

/// Parse `.kp` source and extract authoritative AST metadata for host SDKs.
pub fn extract_kproof_meta(src: &str) -> Result<KernelDslMetadata, CompileError> {
    let prog = parse_kproof(src).map_err(CompileError::Parse)?;
    Ok(extract_kernel_metadata(&prog))
}

/// Compile `.kp` source to `.kasm` text for a single ISA target (without verifying).
pub fn compile_kproof_to_kasm(src: &str, target: Target) -> Result<String, CompileError> {
    let prog = parse_kproof(src).map_err(CompileError::Parse)?;
    compile_to_kasm(&prog, target).map_err(CompileError::Codegen)
}

/// Compile `.kp` source to `.kasm`, encode for `abi`, and verify through the TCB (`kproof-verify`).
pub fn compile_and_verify_target(
    src: &str,
    target: Target,
    abi: Abi,
) -> Result<VerifiedVariant, CompileError> {
    let kasm_text = compile_kproof_to_kasm(src, target)?;
    let (module, code, proof, smap): (KasmModule, Vec<u8>, ProofMap, SourceMap) =
        encode_kasm_text_with_map(&kasm_text, abi).map_err(CompileError::Encode)?;
    let certificate =
        kproof_verify::verify(&code, &module.contract, &proof).map_err(|diag| CompileError::Verify {
            target,
            formatted: smap.format_diagnostic(&diag),
            diagnostic: diag,
            kasm_text: kasm_text.clone(),
        })?;
    Ok(VerifiedVariant {
        target,
        kasm_text,
        module,
        code,
        proof,
        certificate,
    })
}

/// Compile `.kp` source into BOTH verified **AVX-512** and **AVX2** variants for `abi`.
pub fn compile_and_verify_both(
    src: &str,
    abi: Abi,
) -> Result<Vec<VerifiedVariant>, CompileError> {
    let v512 = compile_and_verify_target(src, Target::Avx512, abi)?;
    let v256 = compile_and_verify_target(src, Target::Avx2, abi)?;
    Ok(vec![v512, v256])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_and_verifies_saxpy_both_targets_both_abis() {
        let src = r#"
kernel saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) {
    for i in 0..n {
        y[i] = a * x[i] + y[i]
    }
}
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi).expect("saxpy must verify");
            assert_eq!(variants.len(), 2);
            for v in variants {
                assert_eq!(v.certificate.termination, kproof_spec::TerminationStatus::Proven);
            }
        }
    }

    #[test]
    fn compiles_and_verifies_hdr_tonemap_both_targets() {
        let src = r#"
kernel hdr_tonemap(
    in_r: f32[n], in_g: f32[n], in_b: f32[n],
    out_r: mut f32[n], out_g: mut f32[n], out_b: mut f32[n],
    n: len, exposure: f32, inv_gamma: f32
) {
    for i in 0..n {
        let r = in_r[i] * exposure
        let g = in_g[i] * exposure
        let b = in_b[i] * exposure
        let rt = clamp((r * (2.51 * r + 0.03)) / (r * (2.43 * r + 0.59) + 0.14), 0.0, 1.0)
        let gt = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0)
        let bt = clamp((b * (2.51 * b + 0.03)) / (b * (2.43 * b + 0.59) + 0.14), 0.0, 1.0)
        out_r[i] = pow(max(rt, 1.0e-6), inv_gamma)
        out_g[i] = pow(max(gt, 1.0e-6), inv_gamma)
        out_b[i] = pow(max(bt, 1.0e-6), inv_gamma)
    }
}
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi).expect("hdr_tonemap must verify");
            assert_eq!(variants.len(), 2);
        }
    }

    #[test]
    fn compiles_and_verifies_depth2_lidar_obstacle_dist_both_targets() {
        let src = r#"
kernel lidar_obstacle_dist(
    px: f32[n], py: f32[n], pz: f32[n],
    bx: f32[m], by: f32[m], bz: f32[m],
    hx: f32[m], hy: f32[m], hz: f32[m],
    out_dist: mut f32[n],
    n: len, m: len(0..=4096)
) {
    for i in 0..n {
        let x = px[i]
        let y = py[i]
        let z = pz[i]
        let mut best = 1.0e9
        for s in 0..m {
            let dx = max(abs(x - bx[s]) - hx[s], 0.0)
            let dy = max(abs(y - by[s]) - hy[s], 0.0)
            let dz = max(abs(z - bz[s]) - hz[s], 0.0)
            let d2 = dx * dx + dy * dy + dz * dz
            best = min(best, d2)
        }
        out_dist[i] = sqrt(best)
    }
}
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src, abi).expect("lidar_obstacle_dist must verify");
            assert_eq!(variants.len(), 2);
        }
    }

    #[test]
    fn compiles_and_verifies_black_scholes_and_dot_reduction_both_targets() {
        let bs = r#"
max_bytes 16384
kernel black_scholes(
    spot: f32[n], strike: f32[n], time: f32[n], vol: f32[n],
    call: mut f32[n], delta: mut f32[n], gamma: mut f32[n], vega: mut f32[n],
    n: len, rate: f32
) {
    for i in 0..n {
        let s = spot[i]
        let k = strike[i]
        let t = time[i]
        let v = vol[i]
        let sqrt_t = sqrt(t)
        let vst = v * sqrt_t
        let d1 = (log(s / k) + (rate + 0.5 * v * v) * t) / vst
        let d2 = d1 - vst
        let nd1 = norm_cdf(d1)
        let nd2 = norm_cdf(d2)
        let phi1 = norm_pdf(d1)
        call[i] = max(s * nd1 - k * exp(-rate * t) * nd2, 0.0)
        delta[i] = nd1
        gamma[i] = phi1 / (s * vst)
        vega[i] = s * sqrt_t * phi1
    }
}
"#;
        let bs_vars = compile_and_verify_both(bs, Abi::Win64).expect("black_scholes must verify");
        assert_eq!(bs_vars.len(), 2);

        let dot = r#"
kernel dot_f32(a: f32[n], b: f32[n], n: len) -> f32 {
    let mut acc = 0.0
    for i in 0..n {
        acc = acc + a[i] * b[i]
    }
    return acc
}
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let dot_vars = compile_and_verify_both(dot, abi).expect("dot_f32 must verify");
            assert_eq!(dot_vars.len(), 2);
        }
    }

    #[test]
    fn rejects_write_to_readonly_array() {
        let bad = r#"
kernel bad_ro(a: f32[n], n: len) {
    for i in 0..n {
        a[i] = 1.0
    }
}
"#;
        assert!(compile_and_verify_both(bad, Abi::Win64).is_err());
    }

    #[test]
    fn executes_compiled_kproof_kernels_accurately_for_arbitrary_lengths_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        let lidar_src = r#"
kernel lidar_dist(
    px: f32[n], py: f32[n], pz: f32[n],
    bx: f32[m], by: f32[m], bz: f32[m],
    hx: f32[m], hy: f32[m], hz: f32[m],
    out_dist: mut f32[n],
    n: len, m: len(0..=1024)
) {
    for i in 0..n {
        let x = px[i]
        let y = py[i]
        let z = pz[i]
        let mut best = 1.0e9
        for s in 0..m {
            let dx = max(abs(x - bx[s]) - hx[s], 0.0)
            let dy = max(abs(y - by[s]) - hy[s], 0.0)
            let dz = max(abs(z - bz[s]) - hz[s], 0.0)
            let d2 = dx * dx + dy * dy + dz * dz
            best = min(best, d2)
        }
        out_dist[i] = sqrt(best)
    }
}
"#;
        let dot_src = r#"
kernel dot_f32(a: f32[n], b: f32[n], n: len) -> f32 {
    let mut acc = 0.0
    for i in 0..n {
        acc = acc + a[i] * b[i]
    }
    return acc
}
"#;
        let variants_lidar = compile_and_verify_both(lidar_src, Abi::host()).unwrap();
        let kasm_lidar: Vec<&str> = variants_lidar.iter().map(|v| v.kasm_text.as_str()).collect();
        let variants_dot = compile_and_verify_both(dot_src, Abi::host()).unwrap();
        let kasm_dot: Vec<&str> = variants_dot.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k_l, c_l) = reg.register_kasm_text_variants("lidar", &kasm_lidar).unwrap();
            let h_l = GenericCtxHandle::new(k_l, &c_l).unwrap();
            let (k_d, c_d) = reg.register_kasm_text_variants("dot", &kasm_dot).unwrap();
            let h_d = GenericCtxHandle::new(k_d, &c_d).unwrap();

            let bx = [0.0f32, 5.0, -3.0];
            let by = [0.0f32, 1.0, 2.0];
            let bz = [0.0f32, -2.0, 4.0];
            let hx = [1.0f32, 0.5, 1.5];
            let hy = [1.0f32, 0.5, 1.0];
            let hz = [1.0f32, 0.5, 2.0];

            for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 35, 131] {
                let px: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 4.0).collect();
                let py: Vec<f32> = (0..n).map(|i| ((i * 7) % 19) as f32 * 0.4 - 2.0).collect();
                let pz: Vec<f32> = (0..n).map(|i| ((i * 11) % 23) as f32 * 0.3 - 3.0).collect();
                let mut out = vec![-1.0f32; n];

                h_l.call()
                    .ro_slice("px", &px).unwrap()
                    .ro_slice("py", &py).unwrap()
                    .ro_slice("pz", &pz).unwrap()
                    .ro_slice("bx", &bx).unwrap()
                    .ro_slice("by", &by).unwrap()
                    .ro_slice("bz", &bz).unwrap()
                    .ro_slice("hx", &hx).unwrap()
                    .ro_slice("hy", &hy).unwrap()
                    .ro_slice("hz", &hz).unwrap()
                    .rw_slice("out_dist", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("m", bx.len() as u64).unwrap()
                    .run_void().unwrap();

                for i in 0..n {
                    let mut best = 1.0e9f32;
                    for s in 0..bx.len() {
                        let dx = ((px[i] - bx[s]).abs() - hx[s]).max(0.0);
                        let dy = ((py[i] - by[s]).abs() - hy[s]).max(0.0);
                        let dz = ((pz[i] - bz[s]).abs() - hz[s]).max(0.0);
                        best = best.min(dx * dx + dy * dy + dz * dz);
                    }
                    let want = best.sqrt();
                    assert!(
                        (out[i] - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                        "tier={tier:?} n={n} i={i}: got={} want={want}",
                        out[i]
                    );
                }

                // Also check dot_f32 reduction across all arbitrary lengths!
                let got_dot = h_d.call()
                    .ro_slice("a", &px).unwrap()
                    .ro_slice("b", &py).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_f32().unwrap();
                let want_dot: f32 = px.iter().zip(py.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    (got_dot - want_dot).abs() <= 1e-3 + 1e-4 * want_dot.abs(),
                    "dot tier={tier:?} n={n}: got={got_dot} want={want_dot}"
                );
            }
        }
    }

    #[test]
    fn executes_v07_softmax_fir_murmur3_and_sincos_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        let softmax_src = r#"
kernel softmax(x: f32[n], out: mut f32[n], n: len) {
    let mut m = -1.0e30
    for i in 0..n {
        m = max(m, x[i])
    }
    let mut s = 0.0
    for i in 0..n {
        let e = exp(x[i] - m)
        out[i] = e
        s = s + e
    }
    let inv_s = rcp(s)
    for i in 0..n {
        out[i] = out[i] * inv_s
    }
}
"#;
        let fir_src = r#"
kernel fir16(x: f32[n], w: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..(n - 15) {
        let mut acc = 0.0
        for s in 0..16 {
            acc = acc + x[i + s] * w[s]
        }
        out[i] = acc
    }
}
"#;
        let murmur_src = r#"
kernel murmur3(inp: u32[n], out: mut u32[n], n: len) {
    for i in 0..n {
        let mut h = inp[i]
        h = u32_mul(h ^ (h >> 16), 0x85ebca6b)
        h = u32_mul(h ^ (h >> 13), 0xc2b2ae35)
        out[i] = h ^ (h >> 16)
    }
}
"#;
        let trig_src = r#"
kernel trig_test(x: f32[n], out_s: mut f32[n], out_c: mut f32[n], n: len) {
    for i in 0..n {
        let a = x[i]
        out_s[i] = sin(a)
        out_c[i] = cos(a)
    }
}
"#;

        let v_sm = compile_and_verify_both(softmax_src, Abi::host()).expect("softmax verify");
        let v_fir = compile_and_verify_both(fir_src, Abi::host()).expect("fir verify");
        let v_mm = compile_and_verify_both(murmur_src, Abi::host()).expect("murmur verify");
        let v_tr = compile_and_verify_both(trig_src, Abi::host()).expect("trig verify");

        let k_sm: Vec<&str> = v_sm.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_fir: Vec<&str> = v_fir.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_mm: Vec<&str> = v_mm.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_tr: Vec<&str> = v_tr.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (ks, cs) = reg.register_kasm_text_variants("sm", &k_sm).unwrap();
            let h_sm = GenericCtxHandle::new(ks, &cs).unwrap();
            let (kf, cf) = reg.register_kasm_text_variants("fir", &k_fir).unwrap();
            let h_fir = GenericCtxHandle::new(kf, &cf).unwrap();
            let (km, cm) = reg.register_kasm_text_variants("mm", &k_mm).unwrap();
            let h_mm = GenericCtxHandle::new(km, &cm).unwrap();
            let (kt, ct) = reg.register_kasm_text_variants("tr", &k_tr).unwrap();
            let h_tr = GenericCtxHandle::new(kt, &ct).unwrap();

            // 1. Softmax across arbitrary lengths
            for &n in &[1usize, 7, 15, 16, 17, 35, 131] {
                let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).sin() * 4.0).collect();
                let mut out = vec![0.0f32; n];
                h_sm.call()
                    .ro_slice("x", &x).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                let max_x = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = x.iter().map(|&v| (v - max_x).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for i in 0..n {
                    let want = exps[i] / sum;
                    assert!(
                        (out[i] - want).abs() < 1e-4,
                        "softmax tier={tier:?} n={n} i={i}: got={} want={want}",
                        out[i]
                    );
                }
            }

            // 2. 16-tap FIR filter
            let n = 100usize;
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17).sin()).collect();
            let w: Vec<f32> = (0..16).map(|k| 1.0 / (k as f32 + 1.0)).collect();
            let mut out = vec![0.0f32; n];
            h_fir.call()
                .ro_slice("x", &x).unwrap()
                .ro_slice("w", &w).unwrap()
                .rw_slice("out", &mut out).unwrap()
                .u64("n", n as u64).unwrap()
                .u64("m", w.len() as u64).unwrap()
                .run_void().unwrap();
            for i in 0..(n - 15) {
                let want: f32 = (0..16).map(|s| x[i + s] * w[s]).sum();
                assert!((out[i] - want).abs() < 1e-4, "fir i={i}: got={} want={want}", out[i]);
            }

            // 3. Bit-exact Murmur3 u32 hash mixing
            let keys: Vec<u32> = (0..73u32).map(|i| i.wrapping_mul(2654435761) ^ 0xdeadbeef).collect();
            let mut hashes = vec![0u32; keys.len()];
            h_mm.call()
                .ro_slice("inp", &keys).unwrap()
                .rw_slice("out", &mut hashes).unwrap()
                .u64("n", keys.len() as u64).unwrap()
                .run_void().unwrap();
            for i in 0..keys.len() {
                let mut h = keys[i];
                h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
                h = (h ^ (h >> 13)).wrapping_mul(0xc2b2ae35);
                h ^= h >> 16;
                assert_eq!(hashes[i], h, "murmur3 tier={tier:?} i={i}");
            }

            // 4. sin(x) & cos(x) across [-100, +100]
            let angs: Vec<f32> = (0..257).map(|i| (i as f32 - 128.0) * 0.785).collect();
            let mut os = vec![0.0f32; angs.len()];
            let mut oc = vec![0.0f32; angs.len()];
            h_tr.call()
                .ro_slice("x", &angs).unwrap()
                .rw_slice("out_s", &mut os).unwrap()
                .rw_slice("out_c", &mut oc).unwrap()
                .u64("n", angs.len() as u64).unwrap()
                .run_void().unwrap();
            for i in 0..angs.len() {
                let ws = angs[i].sin();
                let wc = angs[i].cos();
                assert!((os[i] - ws).abs() < 1e-5, "sin({}) got={} want={ws}", angs[i], os[i]);
                assert!((oc[i] - wc).abs() < 1e-5, "cos({}) got={} want={wc}", angs[i], oc[i]);
            }
        }
    }

    #[test]
    fn executes_v08_compact_gather_dyn_sliding_and_fast_sqrt_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Stream compaction (`if cond { emit(out, val) } -> u64`) via AVX-512 vpcompressd + AVX2 scalar
        let compact_src = r#"
kernel filter_rows(price: f32[n], vol: f32[n], ids: u32[n], out_ids: mut u32[n], n: len, lo: f32, hi: f32, min_v: f32) -> u64 {
    for i in 0..n {
        let p = price[i]
        if p >= lo && p <= hi && vol[i] >= min_v {
            emit(out_ids, ids[i])
        }
    }
}
"#;
        // 2. Masked indirect LUT gather (`gather_masked(table, idx[i])`)
        let gather_src = r#"
kernel lut_gather(idx: u32[n], w: f32[n], table: f32[tlen], out: mut f32[n], n: len, tlen: len) {
    for i in 0..n {
        out[i] = gather_masked(table, idx[i]) * w[i]
    }
}
"#;
        // 3. Dynamic-bound sliding window (`for s in 0..m` on `x[i + s]`)
        let dyn_fir_src = r#"
kernel dyn_fir(x: f32[n], w: f32[m], out: mut f32[n], n: len, m: len) {
    for i in 0..n {
        let mut acc = 0.0
        for s in 0..m {
            acc = acc + x[i + s] * w[s]
        }
        out[i] = acc
    }
}
"#;
        // 4. Zero-safe AVX-512 fast sqrt (`sqrt(0.0) == 0.0`, `sqrt(x) ~ x.sqrt()`)
        let sqrt_src = r#"
kernel fast_sqrt_test(x: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[i] = sqrt(x[i])
    }
}
"#;

        let v_cmp = compile_and_verify_both(compact_src, Abi::host()).expect("compact verify");
        let v_gth = compile_and_verify_both(gather_src, Abi::host()).expect("gather verify");
        let v_dyn = compile_and_verify_both(dyn_fir_src, Abi::host()).expect("dyn_fir verify");
        let v_sqr = compile_and_verify_both(sqrt_src, Abi::host()).expect("sqrt verify");

        let k_cmp: Vec<&str> = v_cmp.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_gth: Vec<&str> = v_gth.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_dyn: Vec<&str> = v_dyn.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_sqr: Vec<&str> = v_sqr.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (kc, cc) = reg.register_kasm_text_variants("cmp", &k_cmp).unwrap();
            let h_cmp = GenericCtxHandle::new(kc, &cc).unwrap();
            let (kg, cg) = reg.register_kasm_text_variants("gth", &k_gth).unwrap();
            let h_gth = GenericCtxHandle::new(kg, &cg).unwrap();
            let (kd, cd) = reg.register_kasm_text_variants("dyn", &k_dyn).unwrap();
            let h_dyn = GenericCtxHandle::new(kd, &cd).unwrap();
            let (ks, cs) = reg.register_kasm_text_variants("sqr", &k_sqr).unwrap();
            let h_sqr = GenericCtxHandle::new(ks, &cs).unwrap();

            // 1. Compaction across boundary lengths
            for &n in &[0usize, 1, 7, 15, 16, 17, 73] {
                let price: Vec<f32> = (0..n).map(|i| (i % 30) as f32).collect();
                let vol: Vec<f32> = (0..n).map(|i| ((i * 7) % 100) as f32).collect();
                let ids: Vec<u32> = (0..n as u32).map(|i| i + 1000).collect();
                let mut out_ids = vec![0u32; n];
                let cnt = h_cmp.call()
                    .ro_slice("price", &price).unwrap()
                    .ro_slice("vol", &vol).unwrap()
                    .ro_slice("ids", &ids).unwrap()
                    .rw_slice("out_ids", &mut out_ids).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("lo", 5.0).unwrap()
                    .f32("hi", 18.0).unwrap()
                    .f32("min_v", 40.0).unwrap()
                    .run_u64().unwrap() as usize;
                let want: Vec<u32> = (0..n)
                    .filter(|&i| price[i] >= 5.0 && price[i] <= 18.0 && vol[i] >= 40.0)
                    .map(|i| ids[i])
                    .collect();
                assert_eq!(cnt, want.len(), "compact count tier={tier:?} n={n}");
                assert_eq!(&out_ids[..cnt], &want[..], "compact ids tier={tier:?} n={n}");
            }

            // 2. Masked indirect gather with untrusted arbitrary u32 indices
            let tlen = 64usize;
            let table: Vec<f32> = (0..tlen).map(|i| (i as f32) * 0.5 - 10.0).collect();
            for &n in &[0usize, 1, 3, 4, 5, 37] {
                let idx: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) ^ 0xffff_ff00).collect();
                let w: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 + 0.5).collect();
                let mut out = vec![0.0f32; n];
                h_gth.call()
                    .ro_slice("idx", &idx).unwrap()
                    .ro_slice("w", &w).unwrap()
                    .ro_slice("table", &table).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("tlen", tlen as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let want = table[(idx[i] as usize) & (tlen - 1)] * w[i];
                    assert!((out[i] - want).abs() < 1e-6, "gather tier={tier:?} n={n} i={i}");
                }
            }

            // 3. Dynamic-bound sliding window FIR (`m = 11` runtime!)
            let n = 85usize;
            let m = 11usize;
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.19).sin()).collect();
            let w: Vec<f32> = (0..m).map(|k| 1.0 / (k as f32 + 1.0)).collect();
            let mut out = vec![0.0f32; n];
            h_dyn.call()
                .ro_slice("x", &x).unwrap()
                .ro_slice("w", &w).unwrap()
                .rw_slice("out", &mut out).unwrap()
                .u64("n", n as u64).unwrap()
                .u64("m", m as u64).unwrap()
                .run_void().unwrap();
            for i in 0..=(n - m) {
                let want: f32 = (0..m).map(|s| x[i + s] * w[s]).sum();
                assert!((out[i] - want).abs() < 1e-4, "dyn_fir tier={tier:?} i={i}: got={} want={want}", out[i]);
            }

            // 4. Zero-safe fast sqrt (`0.0`, tiny, normal, large)
            let xs = vec![
                0.0f32, -1.0, 1e-20, 1e-6, 0.25, 1.0, 2.0, 4.0, 9.0, 100.0, 1e6, 0.0,
                std::f32::consts::PI, 42.0, 0.0001, 16.0, 25.0, 0.0,
            ];
            let mut ys = vec![-99.0f32; xs.len()];
            h_sqr.call()
                .ro_slice("x", &xs).unwrap()
                .rw_slice("out", &mut ys).unwrap()
                .u64("n", xs.len() as u64).unwrap()
                .run_void().unwrap();
            for i in 0..xs.len() {
                if xs[i] <= 0.0 {
                    assert!(ys[i] == 0.0 || ys[i].is_nan(), "sqrt({})={}", xs[i], ys[i]);
                    if xs[i] == 0.0 {
                        assert_eq!(ys[i], 0.0, "sqrt(0.0) must be exact 0.0");
                    }
                } else {
                    let want = xs[i].sqrt();
                    let rel = (ys[i] - want).abs() / want.max(1e-12);
                    assert!(rel < 1e-5, "sqrt({}) got={} want={want} rel={rel}", xs[i], ys[i]);
                }
            }
        }
    }

    #[test]
    fn executes_v09_bool_locals_logor_not_and_scatter_add_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        let bool_src = r#"
kernel bool_mask_demo(a: f32[n], b: f32[n], c: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let in_box = (a[i] >= 0.0) && (a[i] <= 1.0)
        let override_ok = (b[i] > 5.0) || !(c[i] < 0.0)
        let hit = in_box && override_ok
        out[i] = select(hit, a[i] + b[i], -1.0)
    }
}
"#;
        let hist_u32_src = r#"
kernel hist_u32(idx: u32[n], hist: mut u32[bins], n: len, bins: len) {
    for i in 0..n {
        scatter_add_masked(hist, idx[i], 1)
    }
}
"#;
        let hist_f32_src = r#"
kernel hist_f32(idx: u32[n], w: f32[n], hist: mut f32[bins], n: len, bins: len) {
    for i in 0..n {
        scatter_add_masked(hist, idx[i], w[i])
    }
}
"#;
        let v_bool = compile_and_verify_both(bool_src, Abi::host()).expect("bool_mask verify");
        let v_hu = compile_and_verify_both(hist_u32_src, Abi::host()).expect("hist_u32 verify");
        let v_hf = compile_and_verify_both(hist_f32_src, Abi::host()).expect("hist_f32 verify");
        let k_bool: Vec<&str> = v_bool.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_hu: Vec<&str> = v_hu.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_hf: Vec<&str> = v_hf.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (kb, cb) = reg.register_kasm_text_variants("bool_mask", &k_bool).unwrap();
            let h_bool = GenericCtxHandle::new(kb, &cb).unwrap();
            let (ku, cu) = reg.register_kasm_text_variants("hist_u32", &k_hu).unwrap();
            let h_hu = GenericCtxHandle::new(ku, &cu).unwrap();
            let (kf, cf) = reg.register_kasm_text_variants("hist_f32", &k_hf).unwrap();
            let h_hf = GenericCtxHandle::new(kf, &cf).unwrap();

            for &n in &[0usize, 1, 7, 15, 16, 17, 37] {
                let a: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.25 - 0.25).collect();
                let b: Vec<f32> = (0..n).map(|i| (i % 9) as f32).collect();
                let c: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.0).collect();
                let mut out = vec![0.0f32; n];
                h_bool.call()
                    .ro_slice("a", &a).unwrap()
                    .ro_slice("b", &b).unwrap()
                    .ro_slice("c", &c).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let hit = (a[i] >= 0.0 && a[i] <= 1.0) && (b[i] > 5.0 || !(c[i] < 0.0));
                    let want = if hit { a[i] + b[i] } else { -1.0 };
                    assert!((out[i] - want).abs() < 1e-6, "bool tier={tier:?} n={n} i={i}: got={} want={want}", out[i]);
                }

                let bins = 64usize;
                let idx: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) ^ 0xdead_be00).collect();
                let mut hist_u = vec![0u32; bins];
                h_hu.call()
                    .ro_slice("idx", &idx).unwrap()
                    .rw_slice("hist", &mut hist_u).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("bins", bins as u64).unwrap()
                    .run_void().unwrap();
                let mut want_u = vec![0u32; bins];
                for &v in &idx {
                    want_u[(v as usize) & (bins - 1)] += 1;
                }
                assert_eq!(hist_u, want_u, "hist_u32 tier={tier:?} n={n}");

                let w: Vec<f32> = (0..n).map(|i| 0.25 + (i % 5) as f32).collect();
                let mut hist_f = vec![0.0f32; bins];
                h_hf.call()
                    .ro_slice("idx", &idx).unwrap()
                    .ro_slice("w", &w).unwrap()
                    .rw_slice("hist", &mut hist_f).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("bins", bins as u64).unwrap()
                    .run_void().unwrap();
                let mut want_f = vec![0.0f32; bins];
                for (i, &v) in idx.iter().enumerate() {
                    want_f[(v as usize) & (bins - 1)] += w[i];
                }
                for b_i in 0..bins {
                    assert!((hist_f[b_i] - want_f[b_i]).abs() < 1e-5, "hist_f32 tier={tier:?} n={n} bin={b_i}");
                }
            }
        }
    }

    #[test]
    fn adversarial_parser_and_codegen_never_panic_or_oom() {
        // 1. Exponential unroll OOM bomb (32^5 = 33.5M statements) must be rejected cleanly!
        let unroll_bomb = r#"
kernel bomb(x: mut f32[n], n: len) {
    for i in 0..n {
        for a in 0..32 { for b in 0..32 { for c in 0..32 { for d in 0..32 { x[i] = x[i] + 1.0 } } } }
    }
}
"#;
        assert!(compile_kproof_to_kasm(unroll_bomb, Target::Avx512).is_err());

        // 2. Deep block nesting bomb must be rejected cleanly!
        let deep_blocks = format!(
            "kernel deep(x: mut f32[n], n: len) {{ {} x[i] = 1.0 {} }}",
            "for i in 0..n { ".repeat(25),
            "} ".repeat(25)
        );
        assert!(compile_kproof_to_kasm(&deep_blocks, Target::Avx512).is_err());

        // 3. Duplicate parameter names must be rejected cleanly!
        let dup_param = "kernel dup(x: f32[n], x: mut f32[n], n: len) { for i in 0..n { x[i] = 1.0 } }";
        assert!(compile_kproof_to_kasm(dup_param, Target::Avx512).is_err());

        // 3b. SEC-28: Deep `else if` chain stack-overflow DoS must be rejected cleanly!
        let mut deep_elif = String::from("kernel deep_elif(x: f32[n], o: mut f32[n], n: len) { for i in 0..n { if x[i] > 0.0 { o[i] = 1.0 } ");
        for k in 1..100 {
            deep_elif.push_str(&format!("else if x[i] > {k}.0 {{ o[i] = {k}.0 }} "));
        }
        deep_elif.push_str("else { o[i] = 0.0 } } }");
        assert!(compile_kproof_to_kasm(&deep_elif, Target::Avx512).is_err());

        // 4. 500 deterministic mutated `.kp` & `.kasm` chaos strings -> ZERO panics!
        let seeds = [
            "kernel k(x: f32[n], y: mut f32[n], n: len) { for i in 0..n { y[i] = select(x[i] > 0.0 && !(x[i] < 1.0) || x[i] == 2.0, x[i], 0.0) } }",
            "kernel h(i: u32[n], h: mut u32[b], n: len, b: len) { for k in 0..n { scatter_add_masked(h, i[k], 1) } }",
            "kernel c(a: f32[n], o: mut f32[n], n: len) -> u64 { for i in 0..n { if a[i] > 0.0 { emit(o, a[i]) } } }",
            "kernel t\nabi portable\nfeatures avx512f\nreturns void\nentry:\n  vpmovzxbd zmm0, [arg0]\n  ret\n",
        ];
        let mut st = 0xfeed_face_cafe_beef_u64;
        let mut next = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let alphabet = b"abcxyz0123456789()[]{}+-*/&|^!<>.,:; \n\t#@_~$\x00";
        for iter in 0..500usize {
            let base = seeds[iter % seeds.len()].as_bytes();
            let mut buf = base.to_vec();
            let mutations = 1 + (next() as usize % 8);
            for _ in 0..mutations {
                match next() % 4 {
                    0 if !buf.is_empty() => {
                        let pos = next() as usize % buf.len();
                        buf[pos] = alphabet[next() as usize % alphabet.len()];
                    }
                    1 => {
                        let pos = next() as usize % (buf.len() + 1);
                        buf.insert(pos, alphabet[next() as usize % alphabet.len()]);
                    }
                    2 if !buf.is_empty() => {
                        let pos = next() as usize % buf.len();
                        buf.remove(pos);
                    }
                    _ => {
                        let cut = next() as usize % (buf.len() + 1);
                        buf.truncate(cut);
                    }
                }
            }
            let s = String::from_utf8_lossy(&buf);
            let _ = compile_kproof_to_kasm(&s, Target::Avx512);
            let _ = compile_kproof_to_kasm(&s, Target::Avx2);
            let _ = kproof_encode::encode_kasm_text(&s, Abi::Win64);
        }
    }

    #[test]
    fn executes_v10_loop_carried_prefix_sum_and_ema_iir_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Prefix sum (`acc = acc + x[i]; out[i] = acc;`) returning final `acc`!
        let prefix_src = r#"
kernel prefix_sum(x: f32[n], out: mut f32[n], n: len) -> f32 {
    let mut acc = 0.0;
    for i in 0..n {
        acc = acc + x[i];
        out[i] = acc;
    }
    return acc;
}
"#;
        // 2. Stateful 1-pole IIR / EMA filter (`state = alpha * x[i] + one_m_a * state; out[i] = state;`)
        let ema_src = r#"
kernel ema_iir(x: f32[n], out: mut f32[n], n: len, alpha: f32) -> f32 {
    let mut state = 0.0;
    let one_m_a = 1.0 - alpha;
    for i in 0..n {
        state = alpha * x[i] + one_m_a * state;
        out[i] = state;
    }
    return state;
}
"#;

        let kp = [
            compile_kproof_to_kasm(prefix_src, Target::Avx512).expect("prefix avx512"),
            compile_kproof_to_kasm(prefix_src, Target::Avx2).expect("prefix avx2"),
        ];
        let ke = [
            compile_kproof_to_kasm(ema_src, Target::Avx512).expect("ema avx512"),
            compile_kproof_to_kasm(ema_src, Target::Avx2).expect("ema avx2"),
        ];
        // Statically verify both Win64 and SysV64 ABIs
        for src in kp.iter().chain(ke.iter()) {
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(src, abi).expect("encode");
                kproof_verify::verify(&bytes, &m.contract, &proof).expect("verify");
            }
        }
        // Execute both tiers across edge lengths 0, 1, 7, 15, 16, 17, 37
        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (pk, pc) = reg
                .register_kasm_text_variants("prefix_sum", &[kp[0].as_str(), kp[1].as_str()])
                .unwrap();
            let hp = GenericCtxHandle::new(pk, &pc).unwrap();
            let (ek, ec) = reg
                .register_kasm_text_variants("ema_iir", &[ke[0].as_str(), ke[1].as_str()])
                .unwrap();
            let he = GenericCtxHandle::new(ek, &ec).unwrap();

            for &n in &[0usize, 1, 7, 15, 16, 17, 37] {
                let x: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 2.5) * 0.5).collect();
                let mut pout = vec![0.0f32; n];
                let pret = hp
                    .call()
                    .ro_slice("x", &x).unwrap()
                    .rw_slice("out", &mut pout).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_f32().unwrap();
                let mut ref_acc = 0.0f32;
                for (i, &xv) in x.iter().enumerate() {
                    ref_acc += xv;
                    assert!((pout[i] - ref_acc).abs() < 1e-5, "prefix mismatch n={n} i={i}");
                }
                assert!((pret - ref_acc).abs() < 1e-5, "prefix ret mismatch n={n}");

                let mut eout = vec![0.0f32; n];
                let alpha = 0.15f32;
                let eret = he
                    .call()
                    .ro_slice("x", &x).unwrap()
                    .rw_slice("out", &mut eout).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("alpha", alpha).unwrap()
                    .run_f32().unwrap();
                let mut ref_st = 0.0f32;
                for (i, &xv) in x.iter().enumerate() {
                    ref_st = alpha * xv + (1.0 - alpha) * ref_st;
                    assert!((eout[i] - ref_st).abs() < 1e-5, "ema mismatch n={n} i={i}");
                }
                assert!((eret - ref_st).abs() < 1e-5, "ema ret mismatch n={n}");
            }
        }
    }

    #[test]
    fn executes_v11_f64_u8_mixed_and_fused_2d_slab_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Native f64 double-precision SIMD kernel (with f64 scalar param, sqrt, abs, FMA!)
        let f64_src = r#"
kernel f64_kin(x: f64[n], y: f64[n], out: mut f64[n], n: len, a: f64) {
    for i in 0..n {
        out[i] = a * x[i] + sqrt(abs(y[i]) + 1.0);
    }
}
"#;
        // 2. Native pure u8 byte-SIMD kernel (64B/128B AVX-512BW, 32B/64B AVX2, 1B tail)
        let u8_src = r#"
kernel u8_bright(img: u8[n], out: mut u8[n], n: len) {
    for i in 0..n {
        out[i] = clamp(u8_add_sat(img[i], 30), 10, 240);
    }
}
"#;
        // 3. Mixed u8 -> f32 -> mut u8 RGB-to-Grayscale kernel!
        let mix_src = r#"
kernel rgb_gray(r: u8[n], g: u8[n], b: u8[n], out: mut u8[n], n: len) {
    for i in 0..n {
        let gray = to_f32(r[i]) * 0.299 + to_f32(g[i]) * 0.587 + to_f32(b[i]) * 0.114;
        out[i] = clamp(gray, 0.0, 255.0);
    }
}
"#;
        // 4. Fused depth-2 `for_rows` 2D Heat Stencil slab (1 call for ALL rows, exact borders!)
        let slab_src = r#"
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

        for (label, src) in [("f64", f64_src), ("u8", u8_src), ("mix", mix_src), ("slab", slab_src)] {
            for target in [Target::Avx512, Target::Avx2] {
                let kasm = compile_kproof_to_kasm(src, target)
                    .unwrap_or_else(|e| panic!("{label} {target:?} codegen failed: {e}"));
                for abi in [Abi::Win64, Abi::SysV64] {
                    let (m, bytes, proof) = kproof_encode::encode_kasm_text(&kasm, abi)
                        .unwrap_or_else(|e| panic!("{label} {target:?} {abi:?} encode failed: {e}\n{kasm}"));
                    kproof_verify::verify(&bytes, &m.contract, &proof)
                        .unwrap_or_else(|e| panic!("{label} {target:?} {abi:?} verify failed: {e}\n{kasm}"));
                }
            }
        }

        let f64_v = [
            compile_kproof_to_kasm(f64_src, Target::Avx512).unwrap(),
            compile_kproof_to_kasm(f64_src, Target::Avx2).unwrap(),
        ];
        let u8_v = [
            compile_kproof_to_kasm(u8_src, Target::Avx512).unwrap(),
            compile_kproof_to_kasm(u8_src, Target::Avx2).unwrap(),
        ];
        let mix_v = [
            compile_kproof_to_kasm(mix_src, Target::Avx512).unwrap(),
            compile_kproof_to_kasm(mix_src, Target::Avx2).unwrap(),
        ];
        let slab_v = [
            compile_kproof_to_kasm(slab_src, Target::Avx512).unwrap(),
            compile_kproof_to_kasm(slab_src, Target::Avx2).unwrap(),
        ];

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k1, c1) = reg.register_kasm_text_variants("f64_kin", &[f64_v[0].as_str(), f64_v[1].as_str()]).unwrap();
            let h1 = GenericCtxHandle::new(k1, &c1).unwrap();
            let (k2, c2) = reg.register_kasm_text_variants("u8_bright", &[u8_v[0].as_str(), u8_v[1].as_str()]).unwrap();
            let h2 = GenericCtxHandle::new(k2, &c2).unwrap();
            let (k3, c3) = reg.register_kasm_text_variants("rgb_gray", &[mix_v[0].as_str(), mix_v[1].as_str()]).unwrap();
            let h3 = GenericCtxHandle::new(k3, &c3).unwrap();
            let (k4, c4) = reg.register_kasm_text_variants("heat_slab", &[slab_v[0].as_str(), slab_v[1].as_str()]).unwrap();
            let h4 = GenericCtxHandle::new(k4, &c4).unwrap();

            for &n in &[0usize, 1, 7, 8, 15, 16, 31, 32, 63, 64, 131] {
                let x64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.125 - 3.5).collect();
                let y64: Vec<f64> = (0..n).map(|i| ((i as f64) - 5.0) * 1.5).collect();
                let mut o64 = vec![0.0f64; n];
                let a = 2.75f64;
                h1.call()
                    .ro_slice("x", &x64).unwrap()
                    .ro_slice("y", &y64).unwrap()
                    .rw_slice("out", &mut o64).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("a", a.to_bits()).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let expected = a * x64[i] + (y64[i].abs() + 1.0).sqrt();
                    assert!((o64[i] - expected).abs() < 1e-12, "f64 mismatch n={n} i={i}: {} vs {expected}", o64[i]);
                }

                let img: Vec<u8> = (0..n).map(|i| ((i * 19) % 256) as u8).collect();
                let mut o8 = vec![0u8; n];
                h2.call()
                    .ro_slice("img", &img).unwrap()
                    .rw_slice("out", &mut o8).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let expected = img[i].saturating_add(30).clamp(10, 240);
                    assert_eq!(o8[i], expected, "u8 mismatch n={n} i={i}");
                }

                let rv: Vec<u8> = (0..n).map(|i| ((i * 7) % 256) as u8).collect();
                let gv: Vec<u8> = (0..n).map(|i| ((i * 13 + 50) % 256) as u8).collect();
                let bv: Vec<u8> = (0..n).map(|i| ((i * 29 + 100) % 256) as u8).collect();
                let mut og = vec![0u8; n];
                h3.call()
                    .ro_slice("r", &rv).unwrap()
                    .ro_slice("g", &gv).unwrap()
                    .ro_slice("b", &bv).unwrap()
                    .rw_slice("out", &mut og).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let rf = (rv[i] as f32 * 0.299 + gv[i] as f32 * 0.587 + bv[i] as f32 * 0.114).clamp(0.0, 255.0) as u8;
                    assert!((og[i] as i32 - rf as i32).abs() <= 1, "mix u8 mismatch n={n} i={i}: {} vs {rf}", og[i]);
                }
            }

            // Test fused 2D Heat Stencil slab on non-power-of-two grid (16 x 71)!
            let (h_grid, w_grid) = (16usize, 71usize);
            let src_grid: Vec<f32> = (0..h_grid * w_grid).map(|i| ((i * 37) % 100) as f32 * 0.01).collect();
            let mut dst_grid = vec![-999.0f32; h_grid * w_grid];
            let num_rows = h_grid - 2;
            let total_slab = num_rows * w_grid;
            let a = 0.2f32;
            h4.call()
                .ro_slice("up", &src_grid[0..total_slab]).unwrap()
                .ro_slice("mid", &src_grid[w_grid..w_grid + total_slab]).unwrap()
                .ro_slice("dn", &src_grid[2 * w_grid..2 * w_grid + total_slab]).unwrap()
                .rw_slice("dst", &mut dst_grid[w_grid..w_grid + total_slab]).unwrap()
                .u64("total", total_slab as u64).unwrap()
                .u64("stride", w_grid as u64).unwrap()
                .u64("inner_w", (w_grid - 2) as u64).unwrap()
                .f32("a", a).unwrap()
                .run_void().unwrap();
            for y in 0..h_grid {
                for x in 0..w_grid {
                    if y == 0 || y == h_grid - 1 || x == 0 || x == w_grid - 1 {
                        // Exact boundary preservation!
                        assert_eq!(dst_grid[y * w_grid + x], -999.0, "border pixel ({y},{x}) was clobbered!");
                    } else {
                        let cur = src_grid[y * w_grid + x];
                        let expected = cur + a * (
                            src_grid[(y - 1) * w_grid + x]
                            + src_grid[(y + 1) * w_grid + x]
                            + src_grid[y * w_grid + (x - 1)]
                            + src_grid[y * w_grid + (x + 1)]
                            - 4.0 * cur
                        );
                        assert!((dst_grid[y * w_grid + x] - expected).abs() < 1e-5, "slab mismatch ({y},{x})");
                    }
                }
            }
        }
    }

    #[test]
    fn executes_v12_f64_reductions_and_cascading_tails_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;
        let dot64_src = r#"
kernel dot_f64_t(a: f64[n], b: f64[n], n: len) -> f64 {
    let mut acc = 0.0
    for i in 0..n {
        acc = acc + a[i] * b[i]
    }
    return acc
}
"#;
        let max64_src = r#"
kernel max_f64_t(x: f64[n], n: len) -> f64 {
    let mut best = -1.0e30
    for i in 0..n {
        best = max(best, x[i])
    }
    return best
}
"#;
        let min64_src = r#"
kernel min_f64_t(x: f64[n], n: len) -> f64 {
    let mut best = 1.0e30
    for i in 0..n {
        best = min(best, x[i])
    }
    return best
}
"#;
        let v_dot = compile_and_verify_both(dot64_src, Abi::host()).expect("dot_f64 verify");
        let v_max = compile_and_verify_both(max64_src, Abi::host()).expect("max_f64 verify");
        let v_min = compile_and_verify_both(min64_src, Abi::host()).expect("min_f64 verify");

        let k_dot: Vec<&str> = v_dot.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_max: Vec<&str> = v_max.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_min: Vec<&str> = v_min.iter().map(|v| v.kasm_text.as_str()).collect();

        // Also verify cascading tail labels are actually emitted for AVX-512 1D & 2D kernels!
        let sax_k512 = compile_kproof_to_kasm(
            "max_bytes 16384\nkernel sax_cas(x: f32[n], y: mut f32[n], n: len, a: f32) { for i in 0..n { y[i] = a * x[i] + y[i] } }",
            Target::Avx512,
        ).unwrap();
        assert!(sax_k512.contains("vtail8_") && sax_k512.contains("vtail4_"), "expected cascading vtail8/vtail4:\n{sax_k512}");

        for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (kd, cd) = reg.register_kasm_text_variants("dot64", &k_dot).unwrap();
            let hd = GenericCtxHandle::new(kd, &cd).unwrap();
            let (kx, cx) = reg.register_kasm_text_variants("max64", &k_max).unwrap();
            let hx = GenericCtxHandle::new(kx, &cx).unwrap();
            let (kn, cn) = reg.register_kasm_text_variants("min64", &k_min).unwrap();
            let hn = GenericCtxHandle::new(kn, &cn).unwrap();

            for &n in &[0usize, 1, 3, 4, 7, 8, 15, 16, 17, 31, 33, 67] {
                let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.375 - 5.25).collect();
                let b: Vec<f64> = (0..n).map(|i| ((i * 7) % 19) as f64 * 0.5 - 4.0).collect();

                let bits_d = hd.call()
                    .ro_slice("a", &a).unwrap()
                    .ro_slice("b", &b).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_u64().unwrap();
                let got_d = f64::from_bits(bits_d);
                let exp_d: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                assert!((got_d - exp_d).abs() < 1e-11, "dot_f64 tier={tier:?} n={n}: got={got_d} exp={exp_d}");

                let bits_x = hx.call().ro_slice("x", &a).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap();
                let got_x = f64::from_bits(bits_x);
                let exp_x = a.iter().copied().fold(-1.0e30_f64, f64::max);
                assert!((got_x - exp_x).abs() < 1e-12, "max_f64 tier={tier:?} n={n}: got={got_x} exp={exp_x}");

                let bits_n = hn.call().ro_slice("x", &a).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap();
                let got_n = f64::from_bits(bits_n);
                let exp_n = a.iter().copied().fold(1.0e30_f64, f64::min);
                assert!((got_n - exp_n).abs() < 1e-12, "min_f64 tier={tier:?} n={n}: got={got_n} exp={exp_n}");
            }
        }
    }

    #[test]
    fn executes_avx2_vectorized_u8_pack_store_and_rgb_gray() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        let rgb_src = r#"
kernel rgb_gray_u8(r: u8[n], g: u8[n], b: u8[n], gray: mut u8[n], n: len) {
    for i in 0..n {
        let rf = to_f32(r[i])
        let gf = to_f32(g[i])
        let bf = to_f32(b[i])
        gray[i] = 0.299 * rf + 0.587 * gf + 0.114 * bf
    }
}
"#;
        let quant_src = r#"
kernel f32_to_u8_sat(inp: f32[n], out: mut u8[n], n: len) {
    for i in 0..n {
        out[i] = inp[i] * 255.0
    }
}
"#;
        let k_rgb_a2 = compile_kproof_to_kasm(rgb_src, Target::Avx2).expect("rgb avx2");
        assert!(
            k_rgb_a2.contains("vpshufb") && k_rgb_a2.contains("st32"),
            "expected vectorized AVX2 u8 pack+store:\n{k_rgb_a2}"
        );
        let k_q_a2 = compile_kproof_to_kasm(quant_src, Target::Avx2).expect("quant avx2");
        assert!(
            k_q_a2.contains("vpshufb") && k_q_a2.contains("st32"),
            "expected vectorized AVX2 f32->u8 pack+store:\n{k_q_a2}"
        );

        // Statically verify BOTH Win64 and SysV64 across BOTH AVX-512 and AVX2!
        for src in [rgb_src, quant_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi).expect("verify both tiers");
                assert_eq!(vars.len(), 2);
            }
        }

        let v_rgb = compile_and_verify_both(rgb_src, Abi::host()).unwrap();
        let v_q = compile_and_verify_both(quant_src, Abi::host()).unwrap();
        let kr: Vec<&str> = v_rgb.iter().map(|v| v.kasm_text.as_str()).collect();
        let kq: Vec<&str> = v_q.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k1, c1) = reg.register_kasm_text_variants("rgb_gray_u8", &kr).unwrap();
            let h1 = GenericCtxHandle::new(k1, &c1).unwrap();
            let (k2, c2) = reg.register_kasm_text_variants("f32_to_u8_sat", &kq).unwrap();
            let h2 = GenericCtxHandle::new(k2, &c2).unwrap();

            for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 37] {
                let r: Vec<u8> = (0..n).map(|i| ((i * 37) % 256) as u8).collect();
                let g: Vec<u8> = (0..n).map(|i| ((i * 73 + 11) % 256) as u8).collect();
                let b: Vec<u8> = (0..n).map(|i| ((i * 19 + 99) % 256) as u8).collect();
                let mut gray = vec![0u8; n];
                h1.call()
                    .ro_slice("r", &r).unwrap()
                    .ro_slice("g", &g).unwrap()
                    .ro_slice("b", &b).unwrap()
                    .rw_slice("gray", &mut gray).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let exp = (0.299 * r[i] as f32 + 0.587 * g[i] as f32 + 0.114 * b[i] as f32)
                        .clamp(0.0, 255.0) as u8;
                    assert!(
                        (gray[i] as i32 - exp as i32).abs() <= 1,
                        "rgb_gray mismatch tier={tier:?} n={n} i={i}: got={} exp={}",
                        gray[i],
                        exp
                    );
                }

                // Saturation edge cases: < 0, in [0, 1], > 1
                let inp: Vec<f32> = (0..n)
                    .map(|i| match i % 5 {
                        0 => -0.5,
                        1 => 1.5,
                        _ => (i as f32) / (n.max(1) as f32),
                    })
                    .collect();
                let mut out = vec![0u8; n];
                h2.call()
                    .ro_slice("inp", &inp).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let exp = (inp[i] * 255.0).clamp(0.0, 255.0) as u8;
                    assert!(
                        (out[i] as i32 - exp as i32).abs() <= 1,
                        "f32_to_u8_sat mismatch tier={tier:?} n={n} i={i}: in={} got={} exp={}",
                        inp[i],
                        out[i],
                        exp
                    );
                }
            }
        }
    }

    #[test]
    fn executes_v14_if_else_pow_avx2_rcp_and_simd_compact() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Structured `if / else if / else` + `if`-only masked update (branchless SIMD!)
        let if_src = r#"
            kernel piecewise_act(x: f32[n], out: mut f32[n], n: len, alpha: f32) {
                for i in 0..n {
                    let v = x[i];
                    let mut y = 0.0;
                    if v < 0.0 {
                        y = alpha * v;
                    } else if v < 1.0 {
                        y = pow(v, 2.0) + 0.5 * v;
                    } else {
                        y = 1.5 + 1.0 / sqrt(v);
                    }
                    if y > 4.0 {
                        y = 4.0;
                    }
                    out[i] = y;
                }
            }
        "#;
        // 2. AVX2 `vrcpps` / `vrsqrtps` + constant-exponent `pow` strength reduction + direct `log2`
        let math_src = r#"
            kernel fast_math_v14(x: f32[n], out: mut f32[n], n: len) {
                for i in 0..n {
                    let v = x[i];
                    out[i] = pow(v, 0.5) + pow(v, -0.5) + pow(v, 3.0) * rcp(v + 1.0) + pow(v, 0.454545);
                }
            }
        "#;
        // 3. 4-wide SIMD AVX2 stream compaction across 0%/10%/50%/100% selectivity & odd tails
        let cmp_src = r#"
            kernel compact_v14(x: f32[n], out: mut f32[n], n: len, thr: f32) -> u64 {
                for i in 0..n {
                    if x[i] > thr {
                        emit(out, x[i] * 2.0);
                    }
                }
            }
        "#;

        // Verify AVX2 output actually emits `vrcpps`/`vrsqrtps` (zero `vdivps`) and `vmovmskps cmask`!
        let math_avx2 = compile_kproof_to_kasm(math_src, Target::Avx2).unwrap();
        assert!(math_avx2.contains("vrcpps"), "expected vrcpps in AVX2 math kernel:\n{math_avx2}");
        assert!(math_avx2.contains("vrsqrtps"), "expected vrsqrtps in AVX2 math kernel:\n{math_avx2}");
        assert!(!math_avx2.contains("vdivps"), "unexpected slow vdivps in fast AVX2 math kernel:\n{math_avx2}");
        let cmp_avx2 = compile_kproof_to_kasm(cmp_src, Target::Avx2).unwrap();
        assert!(cmp_avx2.contains("vmovmskps cmask"), "expected 4-wide SIMD AVX2 compaction:\n{cmp_avx2}");

        for src in [if_src, math_src, cmp_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi).expect("verify both tiers");
                assert_eq!(vars.len(), 2);
            }
        }

        let v_if = compile_and_verify_both(if_src, Abi::host()).unwrap();
        let v_math = compile_and_verify_both(math_src, Abi::host()).unwrap();
        let v_cmp = compile_and_verify_both(cmp_src, Abi::host()).unwrap();
        let kif: Vec<&str> = v_if.iter().map(|v| v.kasm_text.as_str()).collect();
        let kmath: Vec<&str> = v_math.iter().map(|v| v.kasm_text.as_str()).collect();
        let kcmp: Vec<&str> = v_cmp.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k1, c1) = reg.register_kasm_text_variants("if_v14", &kif).unwrap();
            let h1 = GenericCtxHandle::new(k1, &c1).unwrap();
            let (k2, c2) = reg.register_kasm_text_variants("math_v14", &kmath).unwrap();
            let h2 = GenericCtxHandle::new(k2, &c2).unwrap();
            let (k3, c3) = reg.register_kasm_text_variants("cmp_v14", &kcmp).unwrap();
            let h3 = GenericCtxHandle::new(k3, &c3).unwrap();

            for &n in &[0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 257] {
                let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.13 - 1.5).collect();
                let mut out = vec![0.0f32; n];
                h1.call()
                    .ro_slice("x", &x).unwrap()
                    .rw_slice("out", &mut out).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f32("alpha", 0.25).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let v = x[i];
                    let mut exp = if v < 0.0 {
                        0.25 * v
                    } else if v < 1.0 {
                        v * v + 0.5 * v
                    } else {
                        1.5 + 1.0 / v.sqrt()
                    };
                    if exp > 4.0 {
                        exp = 4.0;
                    }
                    assert!((out[i] - exp).abs() < 1e-4, "if_else tier={tier:?} n={n} i={i}: got={} exp={}", out[i], exp);
                }

                let xp: Vec<f32> = (0..n).map(|i| 0.2 + (i as f32) * 0.05).collect();
                let mut mout = vec![0.0f32; n];
                h2.call()
                    .ro_slice("x", &xp).unwrap()
                    .rw_slice("out", &mut mout).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let v = xp[i];
                    let exp = v.sqrt() + 1.0 / v.sqrt() + (v * v * v) / (v + 1.0) + v.powf(0.454545);
                    let tol = 1e-4 * exp.abs().max(1.0);
                    assert!((mout[i] - exp).abs() < tol, "math_v14 tier={tier:?} n={n} i={i}: got={} exp={}", mout[i], exp);
                }

                for &thr in &[-100.0f32, 0.0, 2.5, 1000.0] {
                    let mut cout = vec![-999.0f32; n];
                    let got_cnt = h3.call()
                        .ro_slice("x", &x).unwrap()
                        .rw_slice("out", &mut cout).unwrap()
                        .u64("n", n as u64).unwrap()
                        .f32("thr", thr).unwrap()
                        .run_u64().unwrap() as usize;
                    let expected: Vec<f32> = x.iter().copied().filter(|&v| v > thr).map(|v| v * 2.0).collect();
                    assert_eq!(got_cnt, expected.len(), "compact count mismatch tier={tier:?} n={n} thr={thr}");
                    assert_eq!(&cout[..got_cnt], expected.as_slice(), "compact values mismatch tier={tier:?} n={n} thr={thr}");
                }
            }
        }
    }

    #[test]
    fn executes_v15_f64_if_else_fp_exact_and_8wide_avx2_compact() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Native f64 structured `if / else if / else` + `select` + `if`-only masked update
        let f64_if_src = r#"
            kernel f64_piecewise(x: f64[n], y: f64[n], out: mut f64[n], n: len, thresh: f64) {
                for i in 0..n {
                    let v = x[i];
                    let mut r = 0.0;
                    if v < 0.0 {
                        r = v * (-2.0) + y[i];
                    } else if v < thresh {
                        r = sqrt(v + 1.0) * y[i];
                    } else {
                        r = select(y[i] >= 0.0, v / (y[i] + 1.0), v - y[i]);
                    }
                    if r > 50.0 {
                        r = 50.0;
                    }
                    out[i] = r;
                }
            }
        "#;

        // 2. Exact IEEE 754 `fp exact` mode (`vdivps` + `vsqrtps`, zero NR approximation!)
        let exact_src = r#"
            fp exact
            kernel exact_div_sqrt(a: f32[n], b: f32[n], out: mut f32[n], n: len) {
                for i in 0..n {
                    out[i] = sqrt(a[i]) / b[i];
                }
            }
        "#;

        // 3. 8-wide AVX2 YMM compaction with every bitmask split (lo4-only, hi4-only, alternating, all-0, all-8)
        let cmp8_src = r#"
            kernel compact_8w(x: f32[n], out: mut f32[n], n: len, thr: f32) -> u64 {
                for i in 0..n {
                    if x[i] > thr {
                        emit(out, x[i] + 10.0);
                    }
                }
            }
        "#;

        // Verify exact mode emits hardware `vdivps` & `vsqrtps` and NO `vrcpps`/`vrcp14ps`/`vrsqrtps`/`vrsqrt14ps`!
        for target in [Target::Avx512, Target::Avx2] {
            let k_ex = compile_kproof_to_kasm(exact_src, target).unwrap();
            assert!(k_ex.contains("vdivps"), "fp exact must emit vdivps on {target:?}:\n{k_ex}");
            assert!(k_ex.contains("vsqrtps"), "fp exact must emit vsqrtps on {target:?}:\n{k_ex}");
            assert!(
                !k_ex.contains("vrcpps") && !k_ex.contains("vrcp14ps")
                    && !k_ex.contains("vrsqrtps") && !k_ex.contains("vrsqrt14ps"),
                "fp exact must not emit approximate rcp/rsqrt on {target:?}:\n{k_ex}"
            );
        }
        // Verify AVX2 compaction is now 8-wide YMM (`vmovmskps cmask, ymm`)!
        let cmp8_avx2 = compile_kproof_to_kasm(cmp8_src, Target::Avx2).unwrap();
        assert!(
            cmp8_avx2.contains("vmovmskps cmask, ymm"),
            "expected 8-wide YMM AVX2 compaction:\n{cmp8_avx2}"
        );

        // Statically verify both Win64 and SysV64 across both tiers!
        for src in [f64_if_src, exact_src, cmp8_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi).expect("verify both tiers");
                assert_eq!(vars.len(), 2);
            }
        }

        let v_f64 = compile_and_verify_both(f64_if_src, Abi::host()).unwrap();
        let v_ex = compile_and_verify_both(exact_src, Abi::host()).unwrap();
        let v_c8 = compile_and_verify_both(cmp8_src, Abi::host()).unwrap();
        let kf64: Vec<&str> = v_f64.iter().map(|v| v.kasm_text.as_str()).collect();
        let kex: Vec<&str> = v_ex.iter().map(|v| v.kasm_text.as_str()).collect();
        let kc8: Vec<&str> = v_c8.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k1, c1) = reg.register_kasm_text_variants("f64_if", &kf64).unwrap();
            let h1 = GenericCtxHandle::new(k1, &c1).unwrap();
            let (k2, c2) = reg.register_kasm_text_variants("exact_ds", &kex).unwrap();
            let h2 = GenericCtxHandle::new(k2, &c2).unwrap();
            let (k3, c3) = reg.register_kasm_text_variants("cmp8", &kc8).unwrap();
            let h3 = GenericCtxHandle::new(k3, &c3).unwrap();

            for &n in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
                let x64: Vec<f64> = (0..n).map(|i| (i as f64) * 1.25 - 4.5).collect();
                let y64: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) - 2.5).collect();
                let mut o64 = vec![0.0f64; n];
                let thresh = 5.0f64;
                h1.call()
                    .ro_slice("x", &x64).unwrap()
                    .ro_slice("y", &y64).unwrap()
                    .rw_slice("out", &mut o64).unwrap()
                    .u64("n", n as u64).unwrap()
                    .u64("thresh", thresh.to_bits()).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let v = x64[i];
                    let mut exp = if v < 0.0 {
                        v * (-2.0) + y64[i]
                    } else if v < thresh {
                        (v + 1.0).sqrt() * y64[i]
                    } else if y64[i] >= 0.0 {
                        v / (y64[i] + 1.0)
                    } else {
                        v - y64[i]
                    };
                    if exp > 50.0 {
                        exp = 50.0;
                    }
                    assert!(
                        (o64[i] - exp).abs() < 1e-12,
                        "f64_if mismatch tier={tier:?} n={n} i={i}: got={} exp={exp}",
                        o64[i]
                    );
                }

                // Exact IEEE `sqrt(a) / b`: 0 ULP error!
                let a32: Vec<f32> = (0..n).map(|i| if i == 0 { 0.0 } else { (i as f32) * 0.37 + 1e-30 }).collect();
                let b32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.71 + 0.13).collect();
                let mut o32 = vec![0.0f32; n];
                h2.call()
                    .ro_slice("a", &a32).unwrap()
                    .ro_slice("b", &b32).unwrap()
                    .rw_slice("out", &mut o32).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let exp = a32[i].sqrt() / b32[i];
                    assert_eq!(
                        o32[i].to_bits(),
                        exp.to_bits(),
                        "fp exact must be 0-ULP bit-exact tier={tier:?} n={n} i={i}: got={} exp={exp}",
                        o32[i]
                    );
                }
            }

            // Exhaustive 8-lane bitmask torture (all 256 possible 8-bit lane masks in one 2048-element pass + odd tail!)
            let mut x_pat = Vec::with_capacity(256 * 8 + 7);
            for mask in 0u32..256 {
                for bit in 0..8 {
                    let hit = ((mask >> bit) & 1) != 0;
                    x_pat.push(if hit { (mask * 8 + bit) as f32 + 1.0 } else { -((mask * 8 + bit) as f32 + 1.0) });
                }
            }
            for tail in [1.0f32, -1.0, 2.0, -2.0, 3.0, 4.0, -5.0] {
                x_pat.push(tail);
            }
            let mut out_pat = vec![-999.0f32; x_pat.len()];
            let got_cnt = h3.call()
                .ro_slice("x", &x_pat).unwrap()
                .rw_slice("out", &mut out_pat).unwrap()
                .u64("n", x_pat.len() as u64).unwrap()
                .f32("thr", 0.0).unwrap()
                .run_u64().unwrap() as usize;
            let expected: Vec<f32> = x_pat.iter().copied().filter(|&v| v > 0.0).map(|v| v + 10.0).collect();
            assert_eq!(got_cnt, expected.len(), "8-wide compact exhaustive 256-mask count tier={tier:?}");
            assert_eq!(&out_pat[..got_cnt], expected.as_slice(), "8-wide compact exhaustive 256-mask values tier={tier:?}");
            // Verify no out-of-bounds write past `got_cnt`
            assert!(out_pat[got_cnt..].iter().all(|&v| v == -999.0), "8-wide compact wrote past widx!");
        }
    }

    #[test]
    fn executes_v17_u8_mask_in_f64_and_u8_to_u64_byte_simd_counts() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Arrow-style `f64` reduction with read-only `u8` validity mask (`mask[i] != 0`)
        let arrow_src = r#"
            kernel arrow_f64_sum(price: f64[n], qty: f64[n], mask: u8[n], n: len, thr: f64) -> f64 {
                let mut acc = 0.0;
                for i in 0..n {
                    let ok = select(mask[i] != 0, select(price[i] >= thr, 1.0, 0.0), 0.0);
                    acc = acc + ok * price[i] * qty[i];
                }
                return acc;
            }
        "#;
        // 2. Pure `u8 -> u64` byte-SIMD DNA GC count (`||` chain) & JSON 6-char count & `!= 0` non-null count!
        let gc_src = r#"
            kernel dna_gc(seq: u8[n], n: len) -> u64 {
                let mut c = 0;
                for i in 0..n {
                    let b = seq[i];
                    if b == 67 || b == 71 {
                        c = c + 1;
                    }
                }
                return c;
            }
        "#;
        let json_src = r#"
            kernel json_tok(buf: u8[n], n: len) -> u64 {
                let mut c = 0;
                for i in 0..n {
                    let b = buf[i];
                    if b == 123 || b == 125 || b == 91 || b == 93 || b == 58 || b == 44 {
                        c = c + 1;
                    }
                }
                return c;
            }
        "#;
        let nonnull_src = r#"
            kernel count_valid(mask: u8[n], n: len) -> u64 {
                let mut c = 0;
                for i in 0..n {
                    if mask[i] != 0 {
                        c = c + 1;
                    }
                }
                return c;
            }
        "#;

        // Verify both AVX-512 and AVX2 on BOTH Win64 and SysV64 ABIs through the frozen TCB verifier!
        for src in [arrow_src, gc_src, json_src, nonnull_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi)
                    .unwrap_or_else(|e| panic!("v17 compile/verify failed ({abi:?}): {e}\n{src}"));
                assert_eq!(vars.len(), 2);
            }
        }
        // Verify AVX-512 arrow_f64_sum uses 8-wide `vpcmpeqb k1` + `vblendmpd`, and `dna_gc` uses 128B/64B `vpcmpeqb` + `popcnt`!
        let arrow_512 = compile_kproof_to_kasm(arrow_src, Target::Avx512).unwrap();
        assert!(arrow_512.contains("vpcmpeqb k1, xmm"), "expected 8-wide AVX-512 u8 mask in f64:\n{arrow_512}");
        let gc_512 = compile_kproof_to_kasm(gc_src, Target::Avx512).unwrap();
        let gc_256 = compile_kproof_to_kasm(gc_src, Target::Avx2).unwrap();
        assert!(gc_512.contains("popcnt64") && gc_512.contains("vpcmpeqb k1, zmm0"));
        assert!(gc_256.contains("popcnt32") && gc_256.contains("vpmovmskb"));

        for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let k1_512 = compile_kproof_to_kasm(arrow_src, Target::Avx512).unwrap();
            let k1_256 = compile_kproof_to_kasm(arrow_src, Target::Avx2).unwrap();
            let (v1, c1) = reg.register_kasm_text_variants("arrow_f64", &[&k1_512, &k1_256]).unwrap();
            let h1 = GenericCtxHandle::new(v1, &c1).unwrap();

            let k2_512 = compile_kproof_to_kasm(gc_src, Target::Avx512).unwrap();
            let k2_256 = compile_kproof_to_kasm(gc_src, Target::Avx2).unwrap();
            let (v2, c2) = reg.register_kasm_text_variants("dna_gc", &[&k2_512, &k2_256]).unwrap();
            let h2 = GenericCtxHandle::new(v2, &c2).unwrap();

            let k3_512 = compile_kproof_to_kasm(json_src, Target::Avx512).unwrap();
            let k3_256 = compile_kproof_to_kasm(json_src, Target::Avx2).unwrap();
            let (v3, c3) = reg.register_kasm_text_variants("json_tok", &[&k3_512, &k3_256]).unwrap();
            let h3 = GenericCtxHandle::new(v3, &c3).unwrap();

            let k4_512 = compile_kproof_to_kasm(nonnull_src, Target::Avx512).unwrap();
            let k4_256 = compile_kproof_to_kasm(nonnull_src, Target::Avx2).unwrap();
            let (v4, c4) = reg.register_kasm_text_variants("count_valid", &[&k4_512, &k4_256]).unwrap();
            let h4 = GenericCtxHandle::new(v4, &c4).unwrap();

            for &n in &[0usize, 1, 3, 4, 7, 8, 9, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 259] {
                let price: Vec<f64> = (0..n).map(|i| 10.0 + ((i * 17) % 100) as f64).collect();
                let qty: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
                let mask: Vec<u8> = (0..n).map(|i| if (i * 5 + 1) % 3 != 0 { 1 } else { 0 }).collect();
                let got_sum = h1.call()
                    .ro_slice("price", &price).unwrap()
                    .ro_slice("qty", &qty).unwrap()
                    .ro_slice("mask", &mask).unwrap()
                    .u64("n", n as u64).unwrap()
                    .f64("thr", 50.0).unwrap()
                    .run_f64().unwrap();
                let exp_sum: f64 = (0..n)
                    .map(|i| if mask[i] != 0 && price[i] >= 50.0 { price[i] * qty[i] } else { 0.0 })
                    .sum();
                assert!((got_sum - exp_sum).abs() < 1e-9, "arrow_f64 mismatch tier={tier:?} n={n}: {got_sum} vs {exp_sum}");

                let bases = [b'A', b'C', b'G', b'T', b'{', b'}', b'[', b']', b':', b',', b'x'];
                let seq: Vec<u8> = (0..n).map(|i| bases[(i * 7 + 3) % bases.len()]).collect();
                let got_gc = h2.call().ro_slice("seq", &seq).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap();
                let exp_gc = seq.iter().filter(|&&b| b == b'C' || b == b'G').count() as u64;
                assert_eq!(got_gc, exp_gc, "dna_gc mismatch tier={tier:?} n={n}");

                let got_js = h3.call().ro_slice("buf", &seq).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap();
                let exp_js = seq.iter().filter(|&&b| matches!(b, b'{' | b'}' | b'[' | b']' | b':' | b',')).count() as u64;
                assert_eq!(got_js, exp_js, "json_tok mismatch tier={tier:?} n={n}");

                let got_nn = h4.call().ro_slice("mask", &mask).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap();
                let exp_nn = mask.iter().filter(|&&b| b != 0).count() as u64;
                assert_eq!(got_nn, exp_nn, "count_valid mismatch tier={tier:?} n={n}");
            }
        }
    }

    #[test]
    fn v018_audit_avx2_f64_mask_and_cos_accuracy() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Non-ASCII / multi-byte UTF-8 `.kp` input MUST return Err cleanly (never panic on char boundary!)
        assert!(compile_kproof_to_kasm("kernel k(x: f32[n], n: len) { é }", Target::Avx2).is_err());
        assert!(compile_kproof_to_kasm("ééé", Target::Avx2).is_err());

        // 2. Deep unary chain and flat binary chain MUST be rejected cleanly (no stack overflow!)
        let deep_unary = format!(
            "kernel u(x: f32[n], o: mut f32[n], n: len) {{ for i in 0..n {{ o[i] = {}x[i] }} }}",
            "-".repeat(200)
        );
        assert!(compile_kproof_to_kasm(&deep_unary, Target::Avx2).is_err());
        let flat_add = format!(
            "kernel f(x: f32[n], o: mut f32[n], n: len) {{ for i in 0..n {{ o[i] = x[i]{} }} }}",
            " + 1.0".repeat(200)
        );
        assert!(compile_kproof_to_kasm(&flat_add, Target::Avx2).is_err());

        // 3. `pow(pow(..., -2.0), -2.0)` compiles linearly without O(2^d) AST cloning!
        let mut nested_pow = String::from("x[i]");
        for _ in 0..16 {
            nested_pow = format!("pow({nested_pow}, -2.0)");
        }
        let pow_src = format!(
            "kernel np(x: f32[n], o: mut f32[n], n: len) {{ for i in 0..n {{ o[i] = {nested_pow} }} }}"
        );
        let pow_kasm = compile_kproof_to_kasm(&pow_src, Target::Avx2).expect("nested pow(-2.0) compiles linearly");
        assert!(pow_kasm.len() < 32_768);

        // 4. `f64 + u8` Arrow validity mask on AVX2 compiles to FULL 4-wide 256-bit SIMD (`vpmovzxbq` + `vpcmpeqq` + `vblendvpd`)!
        let arrow_src = r#"
            kernel arrow_avx2_check(price: f64[n], qty: f64[n], mask: u8[n], n: len, thr: f64) -> f64 {
                let mut acc = 0.0;
                for i in 0..n {
                    let ok = select(mask[i] != 0, select(price[i] >= thr, 1.0, 0.0), 0.0);
                    acc = acc + ok * price[i] * qty[i];
                }
                return acc;
            }
        "#;
        let arrow_avx2 = compile_kproof_to_kasm(arrow_src, Target::Avx2).unwrap();
        assert!(arrow_avx2.contains("vpmovzxbq ymm"), "expected 4-wide vpmovzxbq in AVX2:\n{arrow_avx2}");
        assert!(arrow_avx2.contains("vpcmpeqq ymm"), "expected 4-wide vpcmpeqq in AVX2:\n{arrow_avx2}");
        assert!(arrow_avx2.contains("vblendvpd ymm"), "expected 1-insn vblendvpd in AVX2:\n{arrow_avx2}");
        assert!(arrow_avx2.contains("vmovupd ymm"), "expected 4-wide vmovupd in AVX2:\n{arrow_avx2}");

        // 5. `f32` `select` on AVX2 emits 1-insn `vblendvps`!
        let sel_src = "kernel sel_avx2(x: f32[n], o: mut f32[n], n: len) { for i in 0..n { o[i] = select(x[i] > 0.0, x[i], 0.0) } }";
        let sel_avx2 = compile_kproof_to_kasm(sel_src, Target::Avx2).unwrap();
        assert!(sel_avx2.contains("vblendvps ymm"), "expected 1-insn vblendvps in AVX2:\n{sel_avx2}");

        // 6. `cos(x)` accuracy across [-100, 100] including -pi/2 & +100.0 (<= 5e-7 abs on BOTH tiers!)
        let cos_src = "kernel cos_acc(x: f32[n], o: mut f32[n], n: len) { for i in 0..n { o[i] = cos(x[i]) } }";
        for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let k512 = compile_kproof_to_kasm(cos_src, Target::Avx512).unwrap();
            let k256 = compile_kproof_to_kasm(cos_src, Target::Avx2).unwrap();
            let (vk, ct) = reg.register_kasm_text_variants("cos_acc", &[&k512, &k256]).unwrap();
            let h = GenericCtxHandle::new(vk, &ct).unwrap();
            let mut xs: Vec<f32> = (-2000..=2000).map(|k| k as f32 * 0.05).collect();
            xs.extend_from_slice(&[
                -std::f32::consts::FRAC_PI_2,
                std::f32::consts::FRAC_PI_2,
                -std::f32::consts::PI,
                std::f32::consts::PI,
                -100.0,
                100.0,
            ]);
            let mut out = vec![0.0f32; xs.len()];
            h.call().ro_slice("x", &xs).unwrap().rw_slice("o", &mut out).unwrap().run_void().unwrap();
            let mut max_abs = 0.0f64;
            for (&x, &got) in xs.iter().zip(&out) {
                let want = (x as f64).cos();
                let err = (got as f64 - want).abs();
                if err > max_abs {
                    max_abs = err;
                }
            }
            assert!(max_abs < 5e-7, "cos(x) max_abs={max_abs:.3e} on {tier:?} exceeded 5e-7!");
        }

        // 7. `f64` recurrence guard rejects `acc = acc + acc` and `out[i] = acc`!
        let bad_f64_rec = r#"
            kernel bad_rec(x: f64[n], n: len) -> f64 {
                let mut acc = 1.0;
                for i in 0..n { acc = acc + acc; }
                return acc;
            }
        "#;
        assert!(compile_kproof_to_kasm(bad_f64_rec, Target::Avx2).is_err());

        // 8. `if/else` branch read-after-write forwards stored value!
        let raw_if = r#"
            kernel raw_if(x: f32[n], o: mut f32[n], n: len) {
                for i in 0..n {
                    if x[i] > 0.0 {
                        o[i] = x[i] * 2.0;
                        o[i] = o[i] + 1.0;
                    } else {
                        o[i] = 0.0;
                    }
                }
            }
        "#;
        let k_raw = compile_kproof_to_kasm(raw_if, Target::Avx2).unwrap();
        let h_raw = GenericCtxHandle::from_kasm_text_variants("raw_if_v18", &[&k_raw]).unwrap();
        let x = [1.0f32, -2.0, 3.5, 0.0, 4.0, -1.0, 2.0, 5.0, 6.0];
        let mut o = [99.0f32; 9];
        h_raw.call().ro_slice("x", &x).unwrap().rw_slice("o", &mut o).unwrap().run_void().unwrap();
        for (&xi, &oi) in x.iter().zip(&o) {
            let want = if xi > 0.0 { xi * 2.0 + 1.0 } else { 0.0 };
            assert!((oi - want).abs() < 1e-6, "raw_if mismatch for {xi}: got {oi} want {want}");
        }
    }

    #[test]
    fn v018_const_mask_gather_and_scatter_correctness() {
        use kproof_runtime::GenericCtxHandle;

        // 1. `gather_masked(table, idx[i], 3)` on 16-entry AND 10-entry (non-power-of-2!) tables
        let g_src = r#"
            kernel gather_mask3(table: f32[m], idx: u32[n], out: mut f32[n], n: len, m: len) {
                for i in 0..n {
                    out[i] = gather_masked(table, idx[i], 3);
                }
            }
        "#;
        let gk512 = compile_kproof_to_kasm(g_src, Target::Avx512).unwrap();
        let gk256 = compile_kproof_to_kasm(g_src, Target::Avx2).unwrap();
        assert!(gk256.contains("m u64(4..="), "expected min_u64=4 for mask=3:\n{gk256}");
        assert!(gk256.contains("and nxt, 3"), "expected immediate mask `and nxt, 3`:\n{gk256}");
        let gh = GenericCtxHandle::from_kasm_text_variants("gather_mask3", &[&gk512, &gk256]).unwrap();
        let idx: Vec<u32> = (0..19u32).collect();
        for m in [16usize, 10usize, 4usize] {
            let table: Vec<f32> = (0..m).map(|k| (k as f32) * 10.0 + 1.0).collect();
            let mut out = vec![-1.0f32; idx.len()];
            gh.call()
                .ro_slice("table", &table)
                .unwrap()
                .ro_slice("idx", &idx)
                .unwrap()
                .rw_slice("out", &mut out)
                .unwrap()
                .run_void()
                .unwrap();
            for (i, &got) in out.iter().enumerate() {
                let want = table[(idx[i] & 3) as usize];
                assert_eq!(got, want, "m={m} idx={} got={got} want={want}", idx[i]);
            }
        }
        // Table shorter than mask+1 (m=2 < 4) must fail contract precondition!
        let tiny_tab = [1.0f32, 2.0];
        let mut tiny_out = vec![0.0f32; idx.len()];
        let tiny_res = gh
            .call()
            .ro_slice("table", &tiny_tab)
            .and_then(|c| c.ro_slice("idx", &idx))
            .and_then(|c| c.rw_slice("out", &mut tiny_out))
            .and_then(|c| c.run_void());
        assert!(
            tiny_res.is_err(),
            "m=2 < mask+1=4 must be rejected by contract bounds"
        );

        // 2. `scatter_add_masked(hist, idx[i], 1, 3)` on 16-entry and 10-entry tables
        let s_src = r#"
            kernel hist_mask3(idx: u32[n], hist: mut u32[b], n: len, b: len) {
                for i in 0..n {
                    scatter_add_masked(hist, idx[i], 1, 3);
                }
            }
        "#;
        let sk512 = compile_kproof_to_kasm(s_src, Target::Avx512).unwrap();
        let sk256 = compile_kproof_to_kasm(s_src, Target::Avx2).unwrap();
        assert!(sk256.contains("b u64(4..="), "expected min_u64=4 for scatter mask=3:\n{sk256}");
        let sh = GenericCtxHandle::from_kasm_text_variants("hist_mask3", &[&sk512, &sk256]).unwrap();
        for b in [16usize, 10usize] {
            let mut hist = vec![0u32; b];
            let mut want = vec![0u32; b];
            for &v in &idx {
                want[(v & 3) as usize] += 1;
            }
            sh.call()
                .ro_slice("idx", &idx)
                .unwrap()
                .rw_slice("hist", &mut hist)
                .unwrap()
                .run_void()
                .unwrap();
            assert_eq!(hist, want, "scatter mask=3 mismatch for b={b}");
        }

        // 3. Declared max < mask + 1 rejected at compile time
        let bad_max = "kernel bad(t: f32[m], i: u32[n], o: mut f32[n], n: len, m: len(0..=2)) { for k in 0..n { o[k] = gather_masked(t, i[k], 3); } }";
        assert!(compile_kproof_to_kasm(bad_max, Target::Avx2).is_err());
    }

    #[test]
    fn wave2a_compiler_correctness_metadata_and_streaming_regressions() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. AST Metadata (`C1`, `C5`, `C10`, `C12`, `S10`)
        let c1_bad_par = r#"
            kernel gather_same_len(table: f32[n], idx: u32[n], out: mut f32[n], n: len) {
                for i in 0..n { out[i] = gather_masked(table, idx[i]); }
            }
        "#;
        let m1 = extract_kproof_meta(c1_bad_par).unwrap();
        assert_eq!(m1.param_order, vec!["table", "idx", "out", "n"]);
        assert_eq!(m1.auto_parallel_void_param, None);
        assert!(m1.void_parallel_forbidden, "C1: gather_masked table sharing loop len must forbid parallel");
        assert!(m1.full_overwrite_outputs.is_empty(), "S10: dynamic gather mask may skip loop when len==0");

        let c5_reordered = r#"
            kernel reordered(n: len, a: f32, x: f32[n], y: mut f32[n]) {
                for i in 0..n { y[i] = a * x[i]; }
            }
        "#;
        let m5 = extract_kproof_meta(c5_reordered).unwrap();
        assert_eq!(m5.param_order, vec!["n", "a", "x", "y"]);
        assert_eq!(m5.auto_parallel_void_param.as_deref(), Some("n"));
        assert_eq!(m5.full_overwrite_outputs, vec!["y"]);

        let c10_nonzero_sum = r#"
            kernel offset_sum(x: f32[n], n: len) -> f32 {
                let mut acc = 10.0;
                for i in 0..n { acc = acc + x[i]; }
                return acc;
            }
        "#;
        let m10 = extract_kproof_meta(c10_nonzero_sum).unwrap();
        assert_eq!(m10.reduce_op, None, "non-zero Sum init is not split-associative");

        let c10_lut_red = r#"
            kernel lut_red(idx: u32[n], table: f32[m], n: len, m: len) -> f32 {
                let mut acc = 0.0;
                for i in 0..n { acc = acc + gather_masked(table, idx[i]); }
                return acc;
            }
        "#;
        let m10b = extract_kproof_meta(c10_lut_red).unwrap();
        assert_eq!(m10b.reduce_op.as_deref(), Some("sum_f32"));
        assert_eq!(m10b.reduce_len_param.as_deref(), Some("n"));

        let c12_recur = r#"
            kernel prefix_like(x: f32[n], out: mut f32[n], n: len) {
                let mut acc = 0.0;
                for i in 0..n { acc = acc + x[i]; out[i] = acc; }
            }
        "#;
        let m12 = extract_kproof_meta(c12_recur).unwrap();
        assert!(m12.void_parallel_forbidden);
        assert_eq!(m12.auto_parallel_void_param, None);
        assert_eq!(m12.full_overwrite_outputs, vec!["out"]);

        // 2. `C2`: u32 arithmetic, integer literals, unsigned comparisons, unsigned `to_f32`, mixed `u8` pass-through
        let c2_src = r#"
            kernel c2_u32_ops(
                x: u32[n], b_in: u8[n],
                out_arith: mut u32[n], out_cmp: mut u32[n],
                out_f32: mut f32[n], out_b: mut u8[n],
                n: len
            ) {
                for i in 0..n {
                    let v = x[i];
                    let masked = (v & 255) + 1;
                    out_arith[i] = u32_add(masked * 3 - 2, 10);
                    out_cmp[i] = select(v > 2147483648, 1, 0);
                    out_f32[i] = to_f32(v);
                    out_b[i] = (b_in[i] + 5) & 255;
                }
            }
        "#;
        let v_c2 = compile_and_verify_both(c2_src, Abi::host()).expect("C2 verify");
        let k_c2: Vec<&str> = v_c2.iter().map(|v| v.kasm_text.as_str()).collect();

        // 3. `C3`: AVX-512 nested `k1..k7` non-clobbering (`sqrt` & `select` inside `EmitIf` & nested `select`)
        let c3_src = r#"
            kernel c3_mask_alloc(x: f32[n], y: f32[n], out: mut f32[n], n: len) -> u64 {
                for i in 0..n {
                    if x[i] > 0.0 && sqrt(y[i]) > 1.0 {
                        emit(out, select(x[i] > 2.0, sqrt(x[i]), -1.0));
                    }
                }
            }
        "#;
        let v_c3 = compile_and_verify_both(c3_src, Abi::host()).expect("C3 verify");
        let k_c3: Vec<&str> = v_c3.iter().map(|v| v.kasm_text.as_str()).collect();

        // 4. `C4`: reversed `x[s + i]` + shadowed `let` inside `if` inside const-unrolled loop
        let c4_src = r#"
            kernel c4_unroll(x: f32[n], out: mut f32[n], n: len) {
                for i in 0..(n - 3) {
                    let mut acc = 0.0;
                    for s in 0..4 {
                        let v = x[s + i];
                        if v > 0.0 {
                            let doubled = v * 2.0;
                            acc = acc + doubled;
                        }
                    }
                    out[i] = acc;
                }
            }
        "#;
        let v_c4 = compile_and_verify_both(c4_src, Abi::host()).expect("C4 verify");
        let k_c4: Vec<&str> = v_c4.iter().map(|v| v.kasm_text.as_str()).collect();

        // 5. `C6`: `u8` constant-zero load (`mask[0]`) + top-level `u8` store (`out[0] = 42`)
        let c6_src = r#"
            kernel c6_u8_mixed(mask: u8[n], x: f32[n], out_f: mut f32[n], out_b: mut u8[n], n: len) {
                for i in 0..n {
                    let m0 = to_f32(mask[0]);
                    out_f[i] = x[i] + m0;
                    out_b[i] = mask[i];
                }
                out_b[0] = 42;
            }
        "#;
        let v_c6 = compile_and_verify_both(c6_src, Abi::host()).expect("C6 verify");
        let k_c6: Vec<&str> = v_c6.iter().map(|v| v.kasm_text.as_str()).collect();

        // 6. `C7` & `C9`: `NaN != y` is true AND stored booleans are canonical `1.0`/`0.0` (f32 & f64) and `1`/`0` (u32)
        let c7_f32_src = r#"
            kernel c7_c9_f32(x: f32[n], out_f: mut f32[n], out_u: mut u32[n], n: len) {
                for i in 0..n {
                    let ne = x[i] != 0.0;
                    out_f[i] = ne;
                    out_u[i] = ne;
                }
            }
        "#;
        let v_c7_32 = compile_and_verify_both(c7_f32_src, Abi::host()).expect("C7/C9 f32 verify");
        let k_c7_32: Vec<&str> = v_c7_32.iter().map(|v| v.kasm_text.as_str()).collect();

        let c7_f64_src = r#"
            kernel c7_c9_f64(x: f64[n], out_f: mut f64[n], n: len) {
                for i in 0..n {
                    let ne = x[i] != 0.0;
                    out_f[i] = ne;
                }
            }
        "#;
        let v_c7_64 = compile_and_verify_both(c7_f64_src, Abi::host()).expect("C7/C9 f64 verify");
        let k_c7_64: Vec<&str> = v_c7_64.iter().map(|v| v.kasm_text.as_str()).collect();

        // 7. `C8`: Codex High-Priority #3 exact repro (`1e308 * 2.0 - 1e308` at N=17, fast-math AND `fp exact`)
        let c8_f64_fast = r#"
            kernel c8_f64_fast(x: f64[n], out: mut f64[n], n: len) {
                for i in 0..n { out[i] = x[i] * 2.0 - x[i]; }
            }
        "#;
        let c8_f64_exact = r#"
            fp exact
            kernel c8_f64_exact(x: f64[n], out: mut f64[n], out_fma: mut f64[n], n: len) {
                for i in 0..n {
                    out[i] = x[i] * 2.0 - x[i];
                    out_fma[i] = fma(x[i], 2.0, -x[i]);
                }
            }
        "#;
        let c8_f32_exact = r#"
            fp exact
            kernel c8_f32_exact(x: f32[n], out: mut f32[n], out_fma: mut f32[n], n: len) {
                for i in 0..n {
                    out[i] = x[i] * 2.0 - x[i];
                    out_fma[i] = fma(x[i], 2.0, -x[i]);
                }
            }
        "#;
        let v_c8_fast = compile_and_verify_both(c8_f64_fast, Abi::host()).expect("C8 f64 fast verify");
        let v_c8_exact = compile_and_verify_both(c8_f64_exact, Abi::host()).expect("C8 f64 exact verify");
        let v_c8_f32 = compile_and_verify_both(c8_f32_exact, Abi::host()).expect("C8 f32 exact verify");
        let k_c8_fast: Vec<&str> = v_c8_fast.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_c8_exact: Vec<&str> = v_c8_exact.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_c8_f32: Vec<&str> = v_c8_f32.iter().map(|v| v.kasm_text.as_str()).collect();

        // 8. `P3`: `streaming` non-temporal stores (`align=64`, `vmovntps`/`vmovntdq`, `sfence`)
        let p3_f32 = r#"
            streaming
            kernel stream_f32(a: f32[n], out: mut f32[n], n: len) {
                for i in 0..n { out[i] = a[i] * 2.0 + 1.0; }
            }
        "#;
        let p3_f64 = r#"
            streaming
            kernel stream_f64(a: f64[n], out: mut f64[n], n: len) {
                for i in 0..n { out[i] = a[i] + 1.0; }
            }
        "#;
        let p3_u8 = r#"
            streaming
            kernel stream_u8(a: u8[n], out: mut u8[n], n: len) {
                for i in 0..n { out[i] = a[i] ^ 0x55; }
            }
        "#;
        for (label, src, expect_nt) in [
            ("f32", p3_f32, "vmovntps"),
            ("f64", p3_f64, "vmovntpd"),
            ("u8", p3_u8, "vmovntdq"),
        ] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi)
                    .unwrap_or_else(|e| panic!("streaming {label} ({abi:?}) failed: {e}"));
                for v in &vars {
                    assert!(v.kasm_text.contains("align=64"), "{label} missing align=64:\n{}", v.kasm_text);
                    assert!(v.kasm_text.contains(expect_nt), "{label} missing {expect_nt}:\n{}", v.kasm_text);
                    assert!(v.kasm_text.contains("sfence"), "{label} missing sfence:\n{}", v.kasm_text);
                }
            }
        }
        let v_p3 = compile_and_verify_both(p3_f32, Abi::host()).expect("P3 f32 host");
        let k_p3: Vec<&str> = v_p3.iter().map(|v| v.kasm_text.as_str()).collect();

        // Execute every single kernel across BOTH AVX-512 and AVX2 tiers!
        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);

            // C2 execution
            let (k, c) = reg.register_kasm_text_variants("c2", &k_c2).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let x: Vec<u32> = vec![
                0, 1, 255, 256, 1000, 0x7fff_ffff, 0x8000_0000, 0x8000_0001,
                0xffff_fffe, 0xffff_ffff, 42, 0xdead_beef, 1234567, 7, 8, 9,
                0x9000_0000, 0x1234_5678, 0xffff_ff00,
            ];
            let b_in: Vec<u8> = (0..x.len()).map(|i| (i * 17) as u8).collect();
            let mut out_a = vec![0u32; x.len()];
            let mut out_c = vec![0u32; x.len()];
            let mut out_f = vec![0.0f32; x.len()];
            let mut out_b = vec![0u8; x.len()];
            h.call()
                .ro_slice("x", &x).unwrap()
                .ro_slice("b_in", &b_in).unwrap()
                .rw_slice("out_arith", &mut out_a).unwrap()
                .rw_slice("out_cmp", &mut out_c).unwrap()
                .rw_slice("out_f32", &mut out_f).unwrap()
                .rw_slice("out_b", &mut out_b).unwrap()
                .u64("n", x.len() as u64).unwrap()
                .run_void().unwrap();
            for i in 0..x.len() {
                let want_a = (((x[i] & 255) + 1).wrapping_mul(3).wrapping_sub(2)).wrapping_add(10);
                let want_c = if x[i] > 2147483648 { 1u32 } else { 0u32 };
                let want_f = x[i] as f32;
                let want_b = b_in[i].wrapping_add(5);
                assert_eq!(out_a[i], want_a, "C2 arith tier={tier:?} i={i}");
                assert_eq!(out_c[i], want_c, "C2 cmp tier={tier:?} i={i} x={}", x[i]);
                assert_eq!(out_f[i].to_bits(), want_f.to_bits(), "C2 to_f32 tier={tier:?} i={i} x={}", x[i]);
                assert_eq!(out_b[i], want_b, "C2 u8 pass-through tier={tier:?} i={i}");
            }

            // C3 execution
            let (k, c) = reg.register_kasm_text_variants("c3", &k_c3).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let x3: Vec<f32> = (0..19).map(|i| (i as f32) * 0.5 - 2.0).collect();
            let y3: Vec<f32> = (0..19).map(|i| if i % 3 == 0 { 0.25 } else { 4.0 }).collect();
            let mut out3 = vec![0.0f32; 19];
            let cnt3 = h.call()
                .ro_slice("x", &x3).unwrap()
                .ro_slice("y", &y3).unwrap()
                .rw_slice("out", &mut out3).unwrap()
                .u64("n", 19).unwrap()
                .run_u64().unwrap() as usize;
            let want3: Vec<f32> = (0..19)
                .filter(|&i| x3[i] > 0.0 && y3[i].sqrt() > 1.0)
                .map(|i| if x3[i] > 2.0 { x3[i].sqrt() } else { -1.0 })
                .collect();
            assert_eq!(cnt3, want3.len(), "C3 count tier={tier:?}");
            for i in 0..cnt3 {
                assert!((out3[i] - want3[i]).abs() < 1e-4, "C3 val tier={tier:?} i={i}");
            }

            // C4 execution
            let (k, c) = reg.register_kasm_text_variants("c4", &k_c4).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let x4: Vec<f32> = (0..23).map(|i| (i as f32) - 10.0).collect();
            let mut out4 = vec![0.0f32; 23];
            h.call()
                .ro_slice("x", &x4).unwrap()
                .rw_slice("out", &mut out4).unwrap()
                .u64("n", 23).unwrap()
                .run_void().unwrap();
            for i in 0..20 {
                let want: f32 = (0..4).map(|s| if x4[s + i] > 0.0 { x4[s + i] * 2.0 } else { 0.0 }).sum();
                assert!((out4[i] - want).abs() < 1e-5, "C4 tier={tier:?} i={i}: got={} want={want}", out4[i]);
            }

            // C6 execution
            let (k, c) = reg.register_kasm_text_variants("c6", &k_c6).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let mask6: Vec<u8> = (0..19).map(|i| (7 + i * 3) as u8).collect();
            let x6: Vec<f32> = (0..19).map(|i| i as f32).collect();
            let mut out6f = vec![0.0f32; 19];
            let mut out6b = vec![0u8; 19];
            h.call()
                .ro_slice("mask", &mask6).unwrap()
                .ro_slice("x", &x6).unwrap()
                .rw_slice("out_f", &mut out6f).unwrap()
                .rw_slice("out_b", &mut out6b).unwrap()
                .u64("n", 19).unwrap()
                .run_void().unwrap();
            for i in 0..19 {
                assert_eq!(out6f[i], x6[i] + mask6[0] as f32, "C6 f32 tier={tier:?} i={i}");
                let want_b = if i == 0 { 42 } else { mask6[i] };
                assert_eq!(out6b[i], want_b, "C6 u8 tier={tier:?} i={i}");
            }

            // C7 & C9 f32 execution
            let (k, c) = reg.register_kasm_text_variants("c7_32", &k_c7_32).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let mut x7_32 = vec![0.0f32; 19];
            for i in 0..19 {
                x7_32[i] = match i % 3 { 0 => f32::NAN, 1 => 0.0, _ => 2.5 };
            }
            let mut out7f = vec![-9.0f32; 19];
            let mut out7u = vec![99u32; 19];
            h.call()
                .ro_slice("x", &x7_32).unwrap()
                .rw_slice("out_f", &mut out7f).unwrap()
                .rw_slice("out_u", &mut out7u).unwrap()
                .u64("n", 19).unwrap()
                .run_void().unwrap();
            for i in 0..19 {
                let want_b = x7_32[i] != 0.0;
                assert_eq!(out7f[i].to_bits(), (if want_b { 1.0f32 } else { 0.0f32 }).to_bits(), "C7/C9 f32 tier={tier:?} i={i}");
                assert_eq!(out7u[i], if want_b { 1u32 } else { 0u32 }, "C7/C9 u32 tier={tier:?} i={i}");
            }

            // C7 & C9 f64 execution
            let (k, c) = reg.register_kasm_text_variants("c7_64", &k_c7_64).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let mut x7_64 = vec![0.0f64; 19];
            for i in 0..19 {
                x7_64[i] = match i % 3 { 0 => f64::NAN, 1 => 0.0, _ => 2.5 };
            }
            let mut out7_64 = vec![-9.0f64; 19];
            h.call()
                .ro_slice("x", &x7_64).unwrap()
                .rw_slice("out_f", &mut out7_64).unwrap()
                .u64("n", 19).unwrap()
                .run_void().unwrap();
            for i in 0..19 {
                let want = if x7_64[i] != 0.0 { 1.0f64 } else { 0.0f64 };
                assert_eq!(out7_64[i].to_bits(), want.to_bits(), "C7/C9 f64 tier={tier:?} i={i}");
            }

            // C8 execution: Codex's exact `1e308 * 2 - 1e308` at N=17!
            let (k, c) = reg.register_kasm_text_variants("c8_fast", &k_c8_fast).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let big64 = vec![1.0e308f64; 17];
            let mut out_fast = vec![0.0f64; 17];
            h.call()
                .ro_slice("x", &big64).unwrap()
                .rw_slice("out", &mut out_fast).unwrap()
                .u64("n", 17).unwrap()
                .run_void().unwrap();
            for i in 0..17 {
                assert_eq!(out_fast[i], 1.0e308f64, "C8 f64 fast-math lane {i} tier={tier:?} diverged!");
            }

            let (k, c) = reg.register_kasm_text_variants("c8_exact", &k_c8_exact).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let mut out_ex = vec![0.0f64; 17];
            let mut out_fma = vec![0.0f64; 17];
            h.call()
                .ro_slice("x", &big64).unwrap()
                .rw_slice("out", &mut out_ex).unwrap()
                .rw_slice("out_fma", &mut out_fma).unwrap()
                .u64("n", 17).unwrap()
                .run_void().unwrap();
            for i in 0..17 {
                assert!(out_ex[i].is_infinite() && out_ex[i].is_sign_positive(), "C8 f64 fp-exact lane {i} tier={tier:?} expected +inf, got {}", out_ex[i]);
                assert_eq!(out_fma[i], 1.0e308f64, "C8 f64 explicit fma() lane {i} tier={tier:?}");
            }

            let (k, c) = reg.register_kasm_text_variants("c8_f32", &k_c8_f32).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            let big32 = vec![2.0e38f32; 17];
            let mut out_ex32 = vec![0.0f32; 17];
            let mut out_fma32 = vec![0.0f32; 17];
            h.call()
                .ro_slice("x", &big32).unwrap()
                .rw_slice("out", &mut out_ex32).unwrap()
                .rw_slice("out_fma", &mut out_fma32).unwrap()
                .u64("n", 17).unwrap()
                .run_void().unwrap();
            for i in 0..17 {
                assert!(out_ex32[i].is_infinite() && out_ex32[i].is_sign_positive(), "C8 f32 fp-exact lane {i} tier={tier:?} got {}", out_ex32[i]);
                assert_eq!(out_fma32[i], 2.0e38f32, "C8 f32 explicit fma() lane {i} tier={tier:?}");
            }

            // P3 streaming execution with 64-byte aligned output buffer
            let (k, c) = reg.register_kasm_text_variants("p3_f32", &k_p3).unwrap();
            let h = GenericCtxHandle::new(k, &c).unwrap();
            #[repr(C, align(64))]
            struct Aligned64([f32; 144]);
            let inp = Aligned64(std::array::from_fn(|i| i as f32 * 0.25));
            let mut out_al = Aligned64([0.0f32; 144]);
            let n = 131usize;
            h.call()
                .ro_slice("a", &inp.0[..n]).unwrap()
                .rw_slice("out", &mut out_al.0[..n]).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void().unwrap();
            for i in 0..n {
                assert_eq!(out_al.0[i], inp.0[i] * 2.0 + 1.0, "P3 streaming tier={tier:?} i={i}");
            }
        }
    }

    #[test]
    fn phase2_liveness_register_pressure_and_4acc_reduction_parity() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        use kproof_spec::CpuTierOverride;

        // 1. Deep 24-local register-pressure kernels in f32, f64, and u8 — MUST compile & verify
        // on BOTH 16-YMM AVX2 and 32-ZMM AVX-512 thanks to last-use register freeing + stealing!
        let deep_f32 = r#"
            kernel deep24_f32(x: f32[n], y: f32[n], out: mut f32[n], n: len) {
                for i in 0..n {
                    let v0 = x[i] + 0.5;
                    let v1 = y[i] * 1.25;
                    let v2 = v0 + v1;
                    let v3 = v2 * 0.75 + v1;
                    let v4 = v3 - v0 * 0.5;
                    let v5 = v4 + 1.0;
                    let v6 = v5 * 0.9 - v2 * 0.1;
                    let v7 = v6 + v4 * 0.25;
                    let v8 = v7 * 1.1 + 0.2;
                    let v9 = v8 - v5 * 0.2;
                    let v10 = v9 + v6 * 0.3;
                    let v11 = v10 * 0.8 + 0.4;
                    let v12 = v11 + v7 * 0.15;
                    let v13 = v12 - v8 * 0.1;
                    let v14 = v13 * 1.05 + v9 * 0.05;
                    let v15 = v14 + v10 * 0.2;
                    let v16 = v15 * 0.95 - v11 * 0.15;
                    let v17 = v16 + v12 * 0.1;
                    let v18 = v17 * 1.02 + v13 * 0.08;
                    let v19 = v18 - v14 * 0.12;
                    let v20 = v19 + v15 * 0.07;
                    let v21 = v20 * 0.98 + v16 * 0.06;
                    let v22 = v21 + v17 * 0.04;
                    let v23 = v22 + v18 * 0.02 + v19 * 0.01 + v20 * 0.01 + v21 * 0.01;
                    out[i] = v23;
                }
            }
        "#;
        let deep_f64 = r#"
            kernel deep24_f64(x: f64[n], y: f64[n], out: mut f64[n], n: len, k: f64) {
                for i in 0..n {
                    let v0 = x[i] + k;
                    let v1 = y[i] * 1.5;
                    let v2 = v0 + v1;
                    let v3 = v2 * 0.75;
                    let v4 = v3 + 0.25;
                    let v5 = v4 - v1 * 0.2;
                    let v6 = v5 * 1.1;
                    let v7 = v6 + v3 * 0.1;
                    let v8 = v7 - 0.5;
                    let v9 = v8 * 0.9;
                    let v10 = v9 + v5 * 0.25;
                    let v11 = v10 * 1.05;
                    let v12 = v11 - v7 * 0.15;
                    let v13 = v12 + 0.125;
                    let v14 = v13 * 0.85;
                    let v15 = v14 + v9 * 0.05;
                    let v16 = v15 * 1.2;
                    let v17 = v16 - v11 * 0.1;
                    let v18 = v17 + v13 * 0.05;
                    let v19 = v18 * 0.95;
                    let v20 = v19 + v15 * 0.02;
                    let v21 = v20 * 1.01;
                    let v22 = v21 - v17 * 0.03;
                    let v23 = v22 + v19 * 0.04 + v20 * 0.01 + v21 * 0.01;
                    out[i] = v23;
                }
            }
        "#;
        let deep_u8 = r#"
            kernel deep20_u8(a: u8[n], b: u8[n], out: mut u8[n], n: len) {
                for i in 0..n {
                    let v0 = a[i] + 1;
                    let v1 = b[i] + 2;
                    let v2 = max(v0, v1);
                    let v3 = min(v2, 200);
                    let v4 = v3 + 3;
                    let v5 = v4 - 1;
                    let v6 = max(v5, 10);
                    let v7 = min(v6, 240);
                    let v8 = v7 + 2;
                    let v9 = v8 - 1;
                    let v10 = max(v9, 15);
                    let v11 = min(v10, 230);
                    let v12 = v11 + 1;
                    let v13 = v12 - 1;
                    let v14 = max(v13, 20);
                    let v15 = min(v14, 220);
                    let v16 = v15 + 4;
                    let v17 = v16 - 2;
                    let v18 = max(v17, 25);
                    let v19 = min(v18, 210);
                    out[i] = v19;
                }
            }
        "#;

        for (label, src) in [("deep24_f32", deep_f32), ("deep24_f64", deep_f64), ("deep20_u8", deep_u8)] {
            for tgt in [Target::Avx2, Target::Avx512] {
                compile_and_verify_target(src, tgt, Abi::host())
                    .unwrap_or_else(|e| panic!("{label} failed on {tgt:?}: {e}"));
            }
        }

        // 2. 4-accumulator reduction unrolling (`vloop4x`) verification for f32 & f64 (sum/min/max/dot)
        let dot_f32_src = r#"
            kernel dot4_f32(a: f32[n], b: f32[n], n: len) -> f32 {
                let mut acc = 0.0;
                for i in 0..n {
                    acc = acc + a[i] * b[i];
                }
                return acc;
            }
        "#;
        let min_f32_src = r#"
            kernel min4_f32(a: f32[n], n: len) -> f32 {
                let mut acc = 1000000.0;
                for i in 0..n {
                    acc = min(acc, a[i]);
                }
                return acc;
            }
        "#;
        let max_f32_src = r#"
            kernel max4_f32(a: f32[n], n: len) -> f32 {
                let mut acc = -1000000.0;
                for i in 0..n {
                    acc = max(acc, a[i]);
                }
                return acc;
            }
        "#;
        let dot_f64_src = r#"
            kernel dot4_f64(a: f64[n], b: f64[n], n: len) -> f64 {
                let mut acc = 0.0;
                for i in 0..n {
                    acc = acc + a[i] * b[i];
                }
                return acc;
            }
        "#;
        let min_f64_src = r#"
            kernel min4_f64(a: f64[n], n: len) -> f64 {
                let mut acc = 1000000.0;
                for i in 0..n {
                    acc = min(acc, a[i]);
                }
                return acc;
            }
        "#;
        let max_f64_src = r#"
            kernel max4_f64(a: f64[n], n: len) -> f64 {
                let mut acc = -1000000.0;
                for i in 0..n {
                    acc = max(acc, a[i]);
                }
                return acc;
            }
        "#;

        for (label, src) in [
            ("dot4_f32", dot_f32_src),
            ("min4_f32", min_f32_src),
            ("max4_f32", max_f32_src),
            ("dot4_f64", dot_f64_src),
            ("min4_f64", min_f64_src),
            ("max4_f64", max_f64_src),
        ] {
            for tgt in [Target::Avx2, Target::Avx512] {
                let v = compile_and_verify_target(src, tgt, Abi::host())
                    .unwrap_or_else(|e| panic!("{label} failed on {tgt:?}: {e}"));
                assert!(
                    v.kasm_text.contains("vloop4x"),
                    "{label} on {tgt:?} should emit 4-accumulator `vloop4x`, got:\n{}",
                    v.kasm_text
                );
            }
        }

        // Execute across ALL N = 0..=131 (covering 0, tail-only, 1x, 2x, 3x, 4x, 4x+1x+tail boundaries!)
        #[allow(unused_mut)]
        let mut tiers = Vec::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                tiers.push(CpuTierOverride::Avx2);
            }
            if std::is_x86_feature_detected!("avx512f") {
                tiers.push(CpuTierOverride::Avx512);
            }
        }
        let prog_dot32 = parse_kproof(dot_f32_src).unwrap();
        let prog_min32 = parse_kproof(min_f32_src).unwrap();
        let prog_max32 = parse_kproof(max_f32_src).unwrap();
        let prog_dot64 = parse_kproof(dot_f64_src).unwrap();
        let prog_min64 = parse_kproof(min_f64_src).unwrap();
        let prog_max64 = parse_kproof(max_f64_src).unwrap();
        let prog_d24_64 = parse_kproof(deep_f64).unwrap();

        let k_dot32 = [compile_to_kasm(&prog_dot32, Target::Avx512).unwrap(), compile_to_kasm(&prog_dot32, Target::Avx2).unwrap()];
        let k_min32 = [compile_to_kasm(&prog_min32, Target::Avx512).unwrap(), compile_to_kasm(&prog_min32, Target::Avx2).unwrap()];
        let k_max32 = [compile_to_kasm(&prog_max32, Target::Avx512).unwrap(), compile_to_kasm(&prog_max32, Target::Avx2).unwrap()];
        let k_dot64 = [compile_to_kasm(&prog_dot64, Target::Avx512).unwrap(), compile_to_kasm(&prog_dot64, Target::Avx2).unwrap()];
        let k_min64 = [compile_to_kasm(&prog_min64, Target::Avx512).unwrap(), compile_to_kasm(&prog_min64, Target::Avx2).unwrap()];
        let k_max64 = [compile_to_kasm(&prog_max64, Target::Avx512).unwrap(), compile_to_kasm(&prog_max64, Target::Avx2).unwrap()];
        let k_d24_64 = [compile_to_kasm(&prog_d24_64, Target::Avx512).unwrap(), compile_to_kasm(&prog_d24_64, Target::Avx2).unwrap()];

        let a32: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.37).sin() * 10.0).collect();
        let b32: Vec<f32> = (0..131).map(|i| ((i as f32) * 0.53).cos() * 5.0).collect();
        let a64: Vec<f64> = (0..131).map(|i| ((i as f64) * 0.37).sin() * 10.0).collect();
        let b64: Vec<f64> = (0..131).map(|i| ((i as f64) * 0.53).cos() * 5.0).collect();

        for tier in tiers {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (k, c) = reg.register_kasm_text_variants("dot4_f32", &[k_dot32[0].as_str(), k_dot32[1].as_str()]).unwrap();
            let h_dot32 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("min4_f32", &[k_min32[0].as_str(), k_min32[1].as_str()]).unwrap();
            let h_min32 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("max4_f32", &[k_max32[0].as_str(), k_max32[1].as_str()]).unwrap();
            let h_max32 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("dot4_f64", &[k_dot64[0].as_str(), k_dot64[1].as_str()]).unwrap();
            let h_dot64 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("min4_f64", &[k_min64[0].as_str(), k_min64[1].as_str()]).unwrap();
            let h_min64 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("max4_f64", &[k_max64[0].as_str(), k_max64[1].as_str()]).unwrap();
            let h_max64 = GenericCtxHandle::new(k, &c).unwrap();
            let (k, c) = reg.register_kasm_text_variants("deep24_f64", &[k_d24_64[0].as_str(), k_d24_64[1].as_str()]).unwrap();
            let h_d24_64 = GenericCtxHandle::new(k, &c).unwrap();

            for n in 0usize..=131 {
                let ref_dot32: f64 = a32[..n].iter().zip(&b32[..n]).map(|(&x, &y)| x as f64 * y as f64).sum();
                let got_dot32 = h_dot32.call().ro_slice("a", &a32[..n]).unwrap().ro_slice("b", &b32[..n]).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
                assert!((got_dot32 as f64 - ref_dot32).abs() <= 1e-3 * (1.0 + ref_dot32.abs()), "dot4_f32 tier={tier:?} n={n}: got={got_dot32} ref={ref_dot32}");

                let ref_min32 = a32[..n].iter().copied().fold(1_000_000.0f32, f32::min);
                let got_min32 = h_min32.call().ro_slice("a", &a32[..n]).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
                assert_eq!(got_min32, ref_min32, "min4_f32 tier={tier:?} n={n}");

                let ref_max32 = a32[..n].iter().copied().fold(-1_000_000.0f32, f32::max);
                let got_max32 = h_max32.call().ro_slice("a", &a32[..n]).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
                assert_eq!(got_max32, ref_max32, "max4_f32 tier={tier:?} n={n}");

                let ref_dot64: f64 = a64[..n].iter().zip(&b64[..n]).map(|(&x, &y)| x * y).sum();
                let got_dot64 = f64::from_bits(h_dot64.call().ro_slice("a", &a64[..n]).unwrap().ro_slice("b", &b64[..n]).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap());
                assert!((got_dot64 - ref_dot64).abs() <= 1e-11 * (1.0 + ref_dot64.abs()), "dot4_f64 tier={tier:?} n={n}: got={got_dot64} ref={ref_dot64}");

                let ref_min64 = a64[..n].iter().copied().fold(1_000_000.0f64, f64::min);
                let got_min64 = f64::from_bits(h_min64.call().ro_slice("a", &a64[..n]).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap());
                assert_eq!(got_min64, ref_min64, "min4_f64 tier={tier:?} n={n}");

                let ref_max64 = a64[..n].iter().copied().fold(-1_000_000.0f64, f64::max);
                let got_max64 = f64::from_bits(h_max64.call().ro_slice("a", &a64[..n]).unwrap().u64("n", n as u64).unwrap().run_u64().unwrap());
                assert_eq!(got_max64, ref_max64, "max4_f64 tier={tier:?} n={n}");
            }

            // Special IEEE-754 edge values (-0.0, +/-inf, NaN propagation on sum) at N=73
            let mut edge64 = vec![-0.0f64; 73];
            edge64[41] = f64::INFINITY;
            let got_inf = f64::from_bits(h_max64.call().ro_slice("a", &edge64).unwrap().u64("n", 73).unwrap().run_u64().unwrap());
            assert!(got_inf.is_infinite() && got_inf.is_sign_positive(), "max4_f64 +inf edge failed");
            edge64[67] = f64::NEG_INFINITY;
            let got_ninf = f64::from_bits(h_min64.call().ro_slice("a", &edge64).unwrap().u64("n", 73).unwrap().run_u64().unwrap());
            assert!(got_ninf.is_infinite() && got_ninf.is_sign_negative(), "min4_f64 -inf edge failed");
            let mut nan_a = vec![1.0f64; 73];
            nan_a[55] = f64::NAN;
            let got_nan = f64::from_bits(h_dot64.call().ro_slice("a", &nan_a).unwrap().ro_slice("b", &b64[..73]).unwrap().u64("n", 73).unwrap().run_u64().unwrap());
            assert!(got_nan.is_nan(), "dot4_f64 NaN propagation failed");

            // Execute deep24_f64 at N=67 and verify exact numerical match vs Rust scalar!
            let mut out_d24 = vec![0.0f64; 67];
            let kv = 0.35f64;
            h_d24_64.call().ro_slice("x", &a64[..67]).unwrap().ro_slice("y", &b64[..67]).unwrap().rw_slice("out", &mut out_d24).unwrap().u64("n", 67).unwrap().u64("k", kv.to_bits()).unwrap().run_void().unwrap();
            for i in 0..67 {
                let v0 = a64[i] + kv;
                let v1 = b64[i] * 1.5;
                let v2 = v0 + v1;
                let v3 = v2 * 0.75;
                let v4 = v3 + 0.25;
                let v5 = v4 - v1 * 0.2;
                let v6 = v5 * 1.1;
                let v7 = v6 + v3 * 0.1;
                let v8 = v7 - 0.5;
                let v9 = v8 * 0.9;
                let v10 = v9 + v5 * 0.25;
                let v11 = v10 * 1.05;
                let v12 = v11 - v7 * 0.15;
                let v13 = v12 + 0.125;
                let v14 = v13 * 0.85;
                let v15 = v14 + v9 * 0.05;
                let v16 = v15 * 1.2;
                let v17 = v16 - v11 * 0.1;
                let v18 = v17 + v13 * 0.05;
                let v19 = v18 * 0.95;
                let v20 = v19 + v15 * 0.02;
                let v21 = v20 * 1.01;
                let v22 = v21 - v17 * 0.03;
                let exp_v = v22 + v19 * 0.04 + v20 * 0.01 + v21 * 0.01;
                assert!((out_d24[i] - exp_v).abs() <= 1e-11 * (1.0 + exp_v.abs()), "deep24_f64 tier={tier:?} i={i}: got={} exp={exp_v}", out_d24[i]);
            }
        }
    }

    #[test]
    fn post_loop_let_and_norm_pdf_cse_liveness_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. Heavy single-loop transcendental kernel with a post-loop `let` using constants:
        //    verifies AVX-512 spill decoupling never leaves post-loop `let` reading a tail-clobbered ZMM!
        let post_loop_src = r#"
max_bytes 32768
kernel post_loop_heavy(x: f32[n], out: mut f32[n], n: len) -> f32 {
    let mut s = 0.0;
    for i in 0..n {
        let a = x[i];
        let v = exp(a * 0.1) + log(abs(a) + 1.0) + norm_cdf(a) + pow(abs(a) + 1.0, 0.75);
        out[i] = v;
        s = s + v;
    }
    let scaled = s * 0.5 + 1.0;
    return scaled;
}
"#;
        // 2. `norm_cdf(d1)` CSE into both explicit `norm_pdf(d1)` AND `0.39894228 * exp((-0.5)*d1*d1)`
        //    while `d1` is ALSO read afterwards!
        let cse_live_src = r#"
max_bytes 32768
kernel norm_cse_live(x: f32[n], out_c: mut f32[n], out_p1: mut f32[n], out_p2: mut f32[n], out_x: mut f32[n], n: len) {
    for i in 0..n {
        let d1 = x[i] * 0.5;
        let nd1 = norm_cdf(d1);
        let p1 = norm_pdf(d1);
        let p2 = 0.39894228 * exp((-0.5) * d1 * d1);
        out_c[i] = nd1;
        out_p1[i] = p1;
        out_p2[i] = p2;
        out_x[i] = d1 + p1;
    }
}
"#;
        let v_post = compile_and_verify_both(post_loop_src, Abi::host()).expect("post_loop_heavy must verify");
        let v_cse = compile_and_verify_both(cse_live_src, Abi::host()).expect("norm_cse_live must verify");
        let k_post: Vec<&str> = v_post.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_cse: Vec<&str> = v_cse.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let (kp, cp) = reg.register_kasm_text_variants("post_loop", &k_post).unwrap();
            let hp = GenericCtxHandle::new(kp, &cp).unwrap();
            let (kc, cc) = reg.register_kasm_text_variants("cse_live", &k_cse).unwrap();
            let hc = GenericCtxHandle::new(kc, &cc).unwrap();

            for &n in &[0usize, 1, 7, 17, 35] {
                let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.13 - 2.0).collect();
                let mut out = vec![0.0f32; n];
                let got = hp.call().ro_slice("x", &x).unwrap().rw_slice("out", &mut out).unwrap().u64("n", n as u64).unwrap().run_f32().unwrap();
                let ref_sum: f32 = out.iter().sum();
                let want = ref_sum * 0.5 + 1.0;
                assert!((got - want).abs() <= 1e-3 * (1.0 + want.abs()), "post_loop tier={tier:?} n={n}: got={got} want={want}");

                let (mut oc, mut op1, mut op2, mut ox) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
                hc.call()
                    .ro_slice("x", &x).unwrap()
                    .rw_slice("out_c", &mut oc).unwrap()
                    .rw_slice("out_p1", &mut op1).unwrap()
                    .rw_slice("out_p2", &mut op2).unwrap()
                    .rw_slice("out_x", &mut ox).unwrap()
                    .u64("n", n as u64).unwrap()
                    .run_void().unwrap();
                for i in 0..n {
                    let d1 = x[i] * 0.5;
                    let want_pdf = 0.39894228_f64 * (-0.5_f64 * (d1 as f64) * (d1 as f64)).exp();
                    assert!((op1[i] as f64 - want_pdf).abs() <= 1e-5, "p1 tier={tier:?} i={i}");
                    assert!((op2[i] as f64 - want_pdf).abs() <= 1e-5, "p2 tier={tier:?} i={i}");
                    assert!((ox[i] - (d1 + op1[i])).abs() <= 1e-6, "ox tier={tier:?} i={i}");
                }
            }
        }
    }

    #[test]
    fn final_sweep_compiler_correctness_c1_c2_c3_h1_h2_h4_h5_l1_l2() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // C1: Conditionally assigned bool locals in both f32 and f64 (must match across AVX-512 and AVX2!)
        let c1_f32 = r#"
kernel c1_bool_f32(a: f32[n], b: f32[n], c: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let mut ok = a[i] > 0.0;
        if b[i] > 0.0 {
            ok = c[i] > 0.0;
        }
        out[i] = select(ok, 10.0, 20.0);
    }
}
"#;
        let c1_f64 = r#"
kernel c1_bool_f64(a: f64[n], b: f64[n], c: f64[n], out: mut f64[n], n: len) {
    for i in 0..n {
        let mut ok = a[i] > 0.0;
        if b[i] > 0.0 {
            ok = c[i] > 0.0;
        }
        out[i] = select(ok, 10.0, 20.0);
    }
}
"#;
        // C1b: Reassigning a bool local to a float must clear `bool_vars` (subsequent `select(b, ...)` must fail cleanly)
        let c1_stale = r#"
kernel c1_stale_bool(a: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        let mut b = a[i] < 0.0;
        b = 2.0;
        out[i] = select(b, 10.0, 20.0);
    }
}
"#;
        assert!(
            compile_kproof_to_kasm(c1_stale, Target::Avx2).is_err(),
            "C1b: stale bool_vars must be rejected after float reassignment"
        );

        // C2: `if/else` storing exact decimal integer literals into `mut u32[n]` and `mut u8[n]` (two-sided + one-sided)
        let c2_u32 = r#"
kernel c2_u32_if(a: f32[n], out: mut u32[n], out_one: mut u32[n], out_b: mut u8[n], out_b1: mut u8[n], n: len) {
    for i in 0..n {
        if a[i] > 0.0 {
            out[i] = 1;
            out_one[i] = 42;
            out_b[i] = 7;
            out_b1[i] = 255;
        } else {
            out[i] = 2;
            out_b[i] = 9;
        }
    }
}
"#;
        // C3: `u32` `min`/`max` with last-use local variable (must not fail due to stealable_vars double eval)
        let c3_minmax = r#"
kernel c3_u32_minmax(a: u32[n], b: u32[n], out_mn: mut u32[n], out_mx: mut u32[n], n: len) {
    for i in 0..n {
        let x = a[i] ^ 0x1234;
        out_mn[i] = min(x, b[i]);
        let y = a[i] + 5;
        out_mx[i] = max(y, b[i]);
    }
}
"#;
        // H4: Dynamic `gather_masked` in `-> f32` kernel must verify and return 0.0 when `table_len == 0`
        let h4_gather = r#"
kernel h4_gather_sum(idx: u32[n], tbl: f32[m], n: len, m: len) -> f32 {
    let mut acc = 0.0;
    for i in 0..n {
        acc = acc + gather_masked(tbl, idx[i]);
    }
    return acc;
}
"#;
        // H5: `to_i32(x) < -1` signed negative literal comparison + `for_rows` with const-indexed `w[0]` + L1 `out[0 + i]`
        let h5_signed_l1 = r#"
kernel h5_signed_neg(a: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[0 + i] = select(to_i32(a[i]) < -1, 1.0, 0.0);
    }
}
"#;
        let h5_for_rows_const = r#"
kernel h5_fr_const(a: f32[total], w: f32[k], out: mut f32[total], total: len, stride: len(1..=65536), width: len, k: len) {
    for_rows i in 0..total step stride width width {
        out[i] = a[i] * w[0];
    }
}
"#;
        // H3: `-0.0` reduction init preservation when `n == 0` (f32 and f64)
        let h3_negzero_f32 = r#"
kernel h3_nz32(a: f32[n], n: len) -> f32 {
    let mut acc = -0.0;
    for i in 0..n { acc = acc + a[i]; }
    return acc;
}
"#;
        let h3_negzero_f64 = r#"
kernel h3_nz64(a: f64[n], n: len) -> f64 {
    let mut acc = -0.0;
    for i in 0..n { acc = acc + a[i]; }
    return acc;
}
"#;

        // Verify negative compile checks (H1, H2, H5)
        let h1_cases = [
            "kernel h1a(a: f32[n], out: mut f32[n], n: len) { for i in 0..(n - 18446744073709551615) { out[i] = a[i]; } }",
            "kernel h1b(a: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i + 18446744073709551615] = a[i]; } }",
            "kernel h1c(a: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = a[18446744073709551615]; } }",
            "kernel h1d(idx: u32[n], tbl: f32[m], out: mut f32[n], n: len, m: len) { for i in 0..n { out[i] = gather_masked(tbl, idx[i + 18446744073709551615], 3); } }",
            "kernel h1e(idx: u32[n], hist: mut u32[m], n: len, m: len) { for i in 0..n { scatter_add_masked(hist, idx[i + 18446744073709551615], 1, 3); } }",
        ];
        for (ci, src) in h1_cases.iter().enumerate() {
            assert!(compile_kproof_to_kasm(src, Target::Avx2).is_err(), "H1 case {ci} must reject huge offset");
        }
        // H2: Silent loop truncation must be rejected cleanly
        assert!(
            compile_kproof_to_kasm("kernel h2a(a: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = a[i + 2]; } }", Target::Avx2).is_err(),
            "H2 f32: must reject `0..n` accessing `i + 2`"
        );
        assert!(
            compile_kproof_to_kasm("kernel h2b(a: f64[n], out: mut f64[n], n: len) { for i in 0..n { out[i] = a[i + 2]; } }", Target::Avx2).is_err(),
            "H2 f64: must reject `0..n` accessing `i + 2`"
        );
        assert!(
            compile_kproof_to_kasm("kernel h2c(a: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = a[i + 2]; } }", Target::Avx2).is_err(),
            "H2 u8: must reject `0..n` accessing `i + 2`"
        );
        // H5 negative checks: u32->f32 implicit bitcast, EmitIf on u8, f64/u8 shadowing, ForRows reduction
        assert!(
            compile_kproof_to_kasm("kernel h5a(a: u32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = a[i]; } }", Target::Avx2).is_err(),
            "H5: implicit u32->f32 store must be rejected"
        );
        assert!(
            compile_kproof_to_kasm("kernel h5b(a: f32[n], out: mut u8[n], n: len) -> u64 { for i in 0..n { if a[i] > 0.0 { emit(out, 1); } } }", Target::Avx2).is_err(),
            "H5: emit into u8 must be rejected cleanly"
        );
        assert!(
            compile_kproof_to_kasm("kernel h5c(a: f64[n], out: mut f64[n], n: len) { for i in 0..n { let x = a[i]; let x = x + 1.0; out[i] = x; } }", Target::Avx2).is_err(),
            "H5: duplicate variable in f64 must be rejected"
        );
        assert!(
            compile_kproof_to_kasm("kernel h5d(a: u8[n], out: mut u8[n], n: len) { for i in 0..n { let x = a[i]; let x = x + 1; out[i] = x; } }", Target::Avx2).is_err(),
            "H5: duplicate variable in u8 must be rejected"
        );
        assert!(
            compile_kproof_to_kasm("kernel h5e(a: f32[total], total: len, stride: len(1..=65536), width: len) -> f32 { let mut s = 0.0; for_rows i in 0..total step stride width width { s = s + a[i]; } return s; }", Target::Avx2).is_err(),
            "H5: top-level reduction inside for_rows must be rejected"
        );
        // L2: nested EmitIf inside inner loop must NOT qualify for parallel compaction
        let l2_meta = extract_kproof_meta(
            "kernel l2_nest(a: f32[n], out: mut f32[n], n: len) -> u64 { for i in 0..n { for s in 0..2 { if a[i] > 0.0 { emit(out, a[i]); } } } }"
        ).unwrap();
        assert!(l2_meta.compact_ptrs.is_empty(), "L2: nested emit must disable parallel compaction");

        // Compile, TCB-verify, and execute every positive kernel on BOTH AVX-512 and AVX2!
        let v_c1_32 = compile_and_verify_both(c1_f32, Abi::host()).expect("c1_f32 verify");
        let v_c1_64 = compile_and_verify_both(c1_f64, Abi::host()).expect("c1_f64 verify");
        let v_c2 = compile_and_verify_both(c2_u32, Abi::host()).expect("c2_u32 verify");
        let v_c3 = compile_and_verify_both(c3_minmax, Abi::host()).expect("c3_minmax verify");
        let v_h4 = compile_and_verify_both(h4_gather, Abi::host()).expect("h4_gather verify");
        let v_h5_neg = compile_and_verify_both(h5_signed_l1, Abi::host()).expect("h5_signed_l1 verify");
        let v_h5_fr = compile_and_verify_both(h5_for_rows_const, Abi::host()).expect("h5_for_rows_const verify");
        let v_nz32 = compile_and_verify_both(h3_negzero_f32, Abi::host()).expect("h3_nz32 verify");
        let v_nz64 = compile_and_verify_both(h3_negzero_f64, Abi::host()).expect("h3_nz64 verify");

        let k_c1_32: Vec<&str> = v_c1_32.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_c1_64: Vec<&str> = v_c1_64.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_c2: Vec<&str> = v_c2.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_c3: Vec<&str> = v_c3.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_h4: Vec<&str> = v_h4.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_h5_neg: Vec<&str> = v_h5_neg.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_h5_fr: Vec<&str> = v_h5_fr.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_nz32: Vec<&str> = v_nz32.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_nz64: Vec<&str> = v_nz64.iter().map(|v| v.kasm_text.as_str()).collect();

        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let mk = |nm: &str, ks: &[&str]| {
                let (vk, ct) = reg.register_kasm_text_variants(nm, ks).unwrap();
                GenericCtxHandle::new(vk, &ct).unwrap()
            };
            let h_c1_32 = mk("c1_32", &k_c1_32);
            let h_c1_64 = mk("c1_64", &k_c1_64);
            let h_c2 = mk("c2", &k_c2);
            let h_c3 = mk("c3", &k_c3);
            let h_h4 = mk("h4", &k_h4);
            let h_h5_neg = mk("h5_neg", &k_h5_neg);
            let h_h5_fr = mk("h5_fr", &k_h5_fr);
            let h_nz32 = mk("nz32", &k_nz32);
            let h_nz64 = mk("nz64", &k_nz64);

            let n = 35usize;
            let a: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { -1.0 }).collect();
            let b: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let c: Vec<f32> = (0..n).map(|i| if i % 5 == 0 { 1.0 } else { -1.0 }).collect();
            let mut out32 = vec![0.0f32; n];
            h_c1_32.call().ro_slice("a", &a).unwrap().ro_slice("b", &b).unwrap().ro_slice("c", &c).unwrap().rw_slice("out", &mut out32).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                let mut ok = a[i] > 0.0;
                if b[i] > 0.0 { ok = c[i] > 0.0; }
                let want = if ok { 10.0 } else { 20.0 };
                assert_eq!(out32[i], want, "C1 f32 tier={tier:?} i={i}");
            }

            let a64: Vec<f64> = a.iter().map(|&v| v as f64).collect();
            let b64: Vec<f64> = b.iter().map(|&v| v as f64).collect();
            let c64: Vec<f64> = c.iter().map(|&v| v as f64).collect();
            let mut out64 = vec![0.0f64; n];
            h_c1_64.call().ro_slice("a", &a64).unwrap().ro_slice("b", &b64).unwrap().ro_slice("c", &c64).unwrap().rw_slice("out", &mut out64).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                let mut ok = a64[i] > 0.0;
                if b64[i] > 0.0 { ok = c64[i] > 0.0; }
                let want = if ok { 10.0 } else { 20.0 };
                assert_eq!(out64[i], want, "C1 f64 tier={tier:?} i={i}");
            }

            let mut out_u = vec![0u32; n];
            let mut out_u1 = vec![77u32; n];
            let mut out_b = vec![0u8; n];
            let mut out_b1 = vec![88u8; n];
            h_c2.call()
                .ro_slice("a", &a).unwrap()
                .rw_slice("out", &mut out_u).unwrap()
                .rw_slice("out_one", &mut out_u1).unwrap()
                .rw_slice("out_b", &mut out_b).unwrap()
                .rw_slice("out_b1", &mut out_b1).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void().unwrap();
            for i in 0..n {
                assert_eq!(out_u[i], if a[i] > 0.0 { 1 } else { 2 }, "C2 out_u tier={tier:?} i={i}");
                assert_eq!(out_u1[i], if a[i] > 0.0 { 42 } else { 77 }, "C2 out_u1 tier={tier:?} i={i}");
                assert_eq!(out_b[i], if a[i] > 0.0 { 7 } else { 9 }, "C2 out_b tier={tier:?} i={i}");
                assert_eq!(out_b1[i], if a[i] > 0.0 { 255 } else { 88 }, "C2 out_b1 tier={tier:?} i={i}");
            }

            let ua: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(123456789)).collect();
            let ub: Vec<u32> = (0..n).map(|i| 0x8000_0000u32.wrapping_add((i as u32) * 1000)).collect();
            let mut omn = vec![0u32; n];
            let mut omx = vec![0u32; n];
            h_c3.call().ro_slice("a", &ua).unwrap().ro_slice("b", &ub).unwrap().rw_slice("out_mn", &mut omn).unwrap().rw_slice("out_mx", &mut omx).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                assert_eq!(omn[i], (ua[i] ^ 0x1234).min(ub[i]), "C3 min tier={tier:?} i={i}");
                assert_eq!(omx[i], (ua[i].wrapping_add(5)).max(ub[i]), "C3 max tier={tier:?} i={i}");
            }

            // H4: table_len == 0 with n == 17 must return 0.0 cleanly (no UB/uninit xmm0)
            let gidx = vec![0u32; 17];
            let empty_tbl: Vec<f32> = Vec::new();
            let gsum0 = h_h4.call().ro_slice("idx", &gidx).unwrap().ro_slice("tbl", &empty_tbl).unwrap().u64("n", 17).unwrap().u64("m", 0).unwrap().run_f32().unwrap();
            assert_eq!(gsum0, 0.0, "H4 table_len==0 tier={tier:?}");
            let tbl4 = vec![1.0f32, 2.0, 3.0, 4.0];
            let gsum1 = h_h4.call().ro_slice("idx", &gidx).unwrap().ro_slice("tbl", &tbl4).unwrap().u64("n", 17).unwrap().u64("m", 4).unwrap().run_f32().unwrap();
            assert_eq!(gsum1, 17.0, "H4 table_len==4 tier={tier:?}");

            // H5 signed negative literal + L1 `out[0 + i]`
            let neg_in: Vec<f32> = (0..n).map(|i| (i as f32) - 5.0).collect();
            let mut neg_out = vec![0.0f32; n];
            h_h5_neg.call().ro_slice("a", &neg_in).unwrap().rw_slice("out", &mut neg_out).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                let want = if (neg_in[i] as i32) < -1 { 1.0 } else { 0.0 };
                assert_eq!(neg_out[i], want, "H5 signed neg tier={tier:?} i={i}");
            }

            // H5 ForRows with const-indexed `w[0]` (both k=1 and k=0!)
            let fr_a = vec![3.0f32; 40];
            let mut fr_out = vec![99.0f32; 40];
            let w1 = vec![2.5f32];
            h_h5_fr.call().ro_slice("a", &fr_a).unwrap().ro_slice("w", &w1).unwrap().rw_slice("out", &mut fr_out).unwrap().u64("total", 40).unwrap().u64("stride", 10).unwrap().u64("width", 10).unwrap().u64("k", 1).unwrap().run_void().unwrap();
            assert!(fr_out.iter().all(|&v| (v - 7.5).abs() < 1e-6), "H5 for_rows w[0] tier={tier:?}");
            let mut fr_out0 = vec![99.0f32; 40];
            let w0: Vec<f32> = Vec::new();
            h_h5_fr.call().ro_slice("a", &fr_a).unwrap().ro_slice("w", &w0).unwrap().rw_slice("out", &mut fr_out0).unwrap().u64("total", 40).unwrap().u64("stride", 10).unwrap().u64("width", 10).unwrap().u64("k", 0).unwrap().run_void().unwrap();
            assert!(fr_out0.iter().all(|&v| v == 99.0), "H5 for_rows k==0 guard tier={tier:?}");

            // H3: `-0.0` reduction init preservation when n == 0
            let empty32: Vec<f32> = Vec::new();
            let nz32 = h_nz32.call().ro_slice("a", &empty32).unwrap().u64("n", 0).unwrap().run_f32().unwrap();
            assert_eq!(nz32.to_bits(), (-0.0f32).to_bits(), "H3 f32 -0.0 sign lost on n==0 tier={tier:?}");
            let empty64: Vec<f64> = Vec::new();
            let nz64 = h_nz64.call().ro_slice("a", &empty64).unwrap().u64("n", 0).unwrap().run_f64().unwrap();
            assert_eq!(nz64.to_bits(), (-0.0f64).to_bits(), "H3 f64 -0.0 sign lost on n==0 tier={tier:?}");
        }
    }

    #[test]
    fn helper_fns_and_bounded_break_compile_verify_and_execute_both_tiers() {
        // 1. Nested pure helper functions (`f32`) + branching inside helper
        let src_helper_f32 = r#"
fn soft_clip(v: f32, limit: f32) -> f32 {
    let a = abs(v);
    let mut r = a;
    if a > limit {
        r = limit + (a - limit) * 0.25;
    }
    let mut out = r;
    if v < 0.0 {
        out = -r;
    }
    return out;
}

fn gain_and_clip(v: f32, gain: f32, limit: f32) -> f32 {
    return soft_clip(v * gain, limit);
}

kernel helper_dsp(x: f32[n], out: mut f32[n], n: len, gain: f32, limit: f32) {
    for i in 0..n {
        out[i] = gain_and_clip(x[i], gain, limit);
    }
}
"#;

        // 2. Pure helper functions in `f64` kernel
        let src_helper_f64 = r#"
fn poly2(v: f64, c: f64) -> f64 {
    return v * v + c * v + 1.0;
}

kernel helper_f64(x: f64[n], out: mut f64[n], n: len, c: f64) {
    for i in 0..n {
        out[i] = poly2(x[i], c) + poly2(x[i] * 0.5, c);
    }
}
"#;

        // 3. Bounded early-exit `break` inside constant `for step in 0..16` (per-lane convergence!)
        // Tracks BOTH converged Newton-Raphson sqrt AND exact early-exit iteration count per lane.
        let src_break_f32 = r#"
kernel newton_early_exit(x: f32[n], out_val: mut f32[n], out_steps: mut f32[n], n: len) {
    for i in 0..n {
        let v = x[i];
        let mut g = v * 0.5 + 0.5;
        let mut steps = 0.0;
        for step in 0..16 {
            let next = 0.5 * (g + v / g);
            let diff = abs(next - g);
            g = next;
            steps = steps + 1.0;
            if diff < 1e-5 {
                break;
            }
        }
        out_val[i] = g;
        out_steps[i] = steps;
    }
}
"#;

        // 4. Bounded early-exit `break` in `f64` kernel (skipping statement AFTER `break`!)
        let src_break_f64 = r#"
kernel break_f64(x: f64[n], out: mut f64[n], n: len) {
    for i in 0..n {
        let target = x[i];
        let mut acc = 0.0;
        for step in 0..10 {
            if acc >= target {
                break;
            }
            acc = acc + 1.0;
        }
        out[i] = acc;
    }
}
"#;

        // 5. Adversarial safety checks (recursion, inline bomb, impure helper, stray break)
        let bad_cases = [
            // Direct recursion
            r#"fn rec(x: f32) -> f32 { return rec(x); } kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = rec(x[i]); } }"#,
            // Mutual recursion
            r#"fn a(x: f32) -> f32 { return b(x); } fn b(x: f32) -> f32 { return a(x); } kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = a(x[i]); } }"#,
            // Array indexing inside pure helper
            r#"fn bad(x: f32) -> f32 { return arr[0] + x; } kernel k(arr: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = bad(arr[i]); } }"#,
            // Exponential inline bomb (2^10 calls)
            r#"fn f0(x: f32) -> f32 { return x + 1.0; } fn f1(x: f32) -> f32 { return f0(x) + f0(x); } fn f2(x: f32) -> f32 { return f1(x) + f1(x); } fn f3(x: f32) -> f32 { return f2(x) + f2(x); } fn f4(x: f32) -> f32 { return f3(x) + f3(x); } fn f5(x: f32) -> f32 { return f4(x) + f4(x); } fn f6(x: f32) -> f32 { return f5(x) + f5(x); } fn f7(x: f32) -> f32 { return f6(x) + f6(x); } fn f8(x: f32) -> f32 { return f7(x) + f7(x); } fn f9(x: f32) -> f32 { return f8(x) + f8(x); } kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = f9(x[i]); } }"#,
            // Reserved builtin collision
            r#"fn sqrt(x: f32) -> f32 { return x; } kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = sqrt(x[i]); } }"#,
            // Stray `break` in dynamic outer loop
            r#"kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { if x[i] > 1.0 { break; } out[i] = x[i]; } }"#,
        ];
        for (idx, bad) in bad_cases.iter().enumerate() {
            assert!(
                compile_kproof_to_kasm(bad, Target::Avx2).is_err(),
                "adversarial case #{idx} MUST be rejected"
            );
        }

        // Verify both ABIs & both tiers compile and pass TCB verification
        for src in [src_helper_f32, src_helper_f64, src_break_f32, src_break_f64] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi).expect("must verify on both tiers/ABIs");
                assert_eq!(vars.len(), 2);
                for v in vars {
                    assert_eq!(v.certificate.termination, kproof_spec::TerminationStatus::Proven);
                }
            }
        }

        // Live bare-metal execution parity across AVX-512 & AVX2 tiers
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;
        let v_hf32 = compile_and_verify_both(src_helper_f32, Abi::host()).unwrap();
        let v_hf64 = compile_and_verify_both(src_helper_f64, Abi::host()).unwrap();
        let v_bf32 = compile_and_verify_both(src_break_f32, Abi::host()).unwrap();
        let v_bf64 = compile_and_verify_both(src_break_f64, Abi::host()).unwrap();
        let k_hf32: Vec<&str> = v_hf32.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_hf64: Vec<&str> = v_hf64.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_bf32: Vec<&str> = v_bf32.iter().map(|v| v.kasm_text.as_str()).collect();
        let k_bf64: Vec<&str> = v_bf64.iter().map(|v| v.kasm_text.as_str()).collect();

        let n = 37usize; // tests SIMD + scalar tail
        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let mk = |nm: &str, ks: &[&str]| {
                let (vk, ct) = reg.register_kasm_text_variants(nm, ks).unwrap();
                GenericCtxHandle::new(vk, &ct).unwrap()
            };
            let h_hf32 = mk("helper_dsp", &k_hf32);
            let x32: Vec<f32> = (0..n).map(|i| ((i as f32) - 18.0) * 0.25).collect();
            let mut o32 = vec![0.0f32; n];
            h_hf32.call().ro_slice("x", &x32).unwrap().rw_slice("out", &mut o32).unwrap().u64("n", n as u64).unwrap().f32("gain", 1.5).unwrap().f32("limit", 1.0).unwrap().run_void().unwrap();
            for i in 0..n {
                let v = x32[i] * 1.5;
                let a = v.abs();
                let r = if a > 1.0 { 1.0 + (a - 1.0) * 0.25 } else { a };
                let want = if v < 0.0 { -r } else { r };
                assert!((o32[i] - want).abs() < 1e-5, "helper_f32 tier={tier:?} i={i}: got={} want={}", o32[i], want);
            }

            let h_hf64 = mk("helper_f64", &k_hf64);
            let x64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.3 - 2.0).collect();
            let mut o64 = vec![0.0f64; n];
            h_hf64.call().ro_slice("x", &x64).unwrap().rw_slice("out", &mut o64).unwrap().u64("n", n as u64).unwrap().f64("c", 2.25).unwrap().run_void().unwrap();
            for i in 0..n {
                let p = |v: f64| v * v + 2.25 * v + 1.0;
                let want = p(x64[i]) + p(x64[i] * 0.5);
                assert!((o64[i] - want).abs() < 1e-12, "helper_f64 tier={tier:?} i={i}: got={} want={}", o64[i], want);
            }

            let h_bf32 = mk("newton_early_exit", &k_bf32);
            // Mix `1.0` (converges in 1 step!) with `10000.0` (needs ~10 steps!) in the same SIMD vector!
            let bx32: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 10_000.0 + (i as f32) }).collect();
            let mut bv32 = vec![0.0f32; n];
            let mut bs32 = vec![0.0f32; n];
            h_bf32.call().ro_slice("x", &bx32).unwrap().rw_slice("out_val", &mut bv32).unwrap().rw_slice("out_steps", &mut bs32).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                assert!((bv32[i] - bx32[i].sqrt()).abs() < 1e-3, "break_f32 val tier={tier:?} i={i}: got={} want={}", bv32[i], bx32[i].sqrt());
                if i % 2 == 0 {
                    assert_eq!(bs32[i], 1.0, "lane i={i} (x=1.0) should exit in 1 step, got {}", bs32[i]);
                } else {
                    assert!(bs32[i] >= 5.0 && bs32[i] <= 16.0, "lane i={i} (x=10000+) should take >=5 steps, got {}", bs32[i]);
                }
            }

            let h_bf64 = mk("break_f64", &k_bf64);
            let bx64: Vec<f64> = (0..n).map(|i| (i % 12) as f64).collect();
            let mut bo64 = vec![0.0f64; n];
            h_bf64.call().ro_slice("x", &bx64).unwrap().rw_slice("out", &mut bo64).unwrap().u64("n", n as u64).unwrap().run_void().unwrap();
            for i in 0..n {
                let want = ((i % 12) as f64).min(10.0);
                assert_eq!(bo64[i], want, "break_f64 tier={tier:?} i={i}: got={} want={want}", bo64[i]);
            }
        }
    }

    #[test]
    fn math_builtins_early_helper_return_and_nested_guarded_reductions_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. All 10 new f32 builtins (`tanh`, `sigmoid`, `erf`, `trunc`, `floor`, `ceil`, `round`, `copysign`, `isnan`, `isinf`)
        let f32_builtins_src = r#"
            kernel f32_math_all(
                x: f32[n],
                y: f32[n],
                o_tanh: mut f32[n],
                o_sig: mut f32[n],
                o_erf: mut f32[n],
                o_trunc: mut f32[n],
                o_floor: mut f32[n],
                o_ceil: mut f32[n],
                o_round: mut f32[n],
                o_cs: mut f32[n],
                o_nan: mut f32[n],
                o_inf: mut f32[n],
                n: len
            ) {
                for i in 0..n {
                    let v = x[i];
                    o_tanh[i] = tanh(v);
                    o_sig[i] = sigmoid(v);
                    o_erf[i] = erf(v);
                    o_trunc[i] = trunc(v);
                    o_floor[i] = floor(v);
                    o_ceil[i] = ceil(v);
                    o_round[i] = round(v);
                    o_cs[i] = copysign(v, y[i]);
                    o_nan[i] = select(isnan(v), 1.0, 0.0);
                    o_inf[i] = isinf(v);
                }
            }
        "#;

        // 2. All 7 new f64 builtins (`trunc`, `floor`, `ceil`, `round`, `copysign`, `isnan`, `isinf`)
        let f64_builtins_src = r#"
            kernel f64_math_all(
                x: f64[n],
                y: f64[n],
                o_trunc: mut f64[n],
                o_floor: mut f64[n],
                o_ceil: mut f64[n],
                o_round: mut f64[n],
                o_cs: mut f64[n],
                o_nan: mut f64[n],
                o_inf: mut f64[n],
                n: len
            ) {
                for i in 0..n {
                    let v = x[i];
                    o_trunc[i] = trunc(v);
                    o_floor[i] = floor(v);
                    o_ceil[i] = ceil(v);
                    o_round[i] = round(v);
                    o_cs[i] = copysign(v, y[i]);
                    o_nan[i] = select(isnan(v), 1.0, 0.0);
                    o_inf[i] = isinf(v);
                }
            }
        "#;

        // 3. Guard-clause early `return` inside helper `fn` + nested `if` + helper directly inside guarded `f64` reduction!
        let nested_guarded_src = r#"
            fn clipped_ret(curr: f64, prev: f64) -> f64 {
                let r = (curr - prev) / prev;
                if r > 0.10 {
                    return 0.10;
                }
                if r < -0.10 {
                    return -0.10;
                }
                return r;
            }
            kernel nested_pnl(valid: u8[n], close: f64[n], prev: f64[n], qty: f64[n], min_r: f64, n: len) -> f64 {
                let mut acc = 0.0;
                for i in 0..n {
                    if valid[i] == 1 {
                        let r = clipped_ret(close[i], prev[i]);
                        if r >= min_r {
                            acc = acc + r * qty[i];
                        }
                    }
                }
                return acc;
            }
        "#;

        // 4. Reject helper missing return on one branch
        let bad_missing_ret = r#"
            fn bad_h(v: f32) -> f32 {
                if v > 0.0 {
                    return v;
                }
            }
            kernel k(x: f32[n], out: mut f32[n], n: len) {
                for i in 0..n { out[i] = bad_h(x[i]); }
            }
        "#;
        assert!(compile_kproof_to_kasm(bad_missing_ret, Target::Avx512).is_err());

        // Verify metadata auto-detects parallel Sum reduction on nested `if` + early-return helper!
        let meta = extract_kernel_metadata(&parse_kproof(nested_guarded_src).expect("parse nested_pnl"));
        assert_eq!(meta.reduce_op.as_deref(), Some("sum_f64"), "meta={meta:?}");

        // Verify both ABIs & both ISA tiers
        for src in [f32_builtins_src, f64_builtins_src, nested_guarded_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi).expect("verify both tiers");
                assert_eq!(vars.len(), 2);
            }
        }

        let v32 = compile_and_verify_both(f32_builtins_src, Abi::host()).unwrap();
        let v64 = compile_and_verify_both(f64_builtins_src, Abi::host()).unwrap();
        let vng = compile_and_verify_both(nested_guarded_src, Abi::host()).unwrap();
        let k32: Vec<&str> = v32.iter().map(|v| v.kasm_text.as_str()).collect();
        let k64: Vec<&str> = v64.iter().map(|v| v.kasm_text.as_str()).collect();
        let kng: Vec<&str> = vng.iter().map(|v| v.kasm_text.as_str()).collect();

        // Rich edge-case vectors covering vector body + scalar tail
        let x32: Vec<f32> = vec![
            0.0, -0.0, 0.25, -0.25, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5,
            2.7, -2.7, -0.1, 0.1, 10.0, -10.0, 50.0, -50.0, 8_388_607.5, -8_388_607.5,
            8_388_608.0, 1.0e10, -1.0e10, f32::INFINITY, f32::NEG_INFINITY, f32::NAN,
            0.001, -0.001, 1.2345, -1.2345, 4.999,
        ];
        let y32: Vec<f32> = (0..x32.len()).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();

        let x64: Vec<f64> = vec![
            0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 2.7, -2.7,
            -0.1, 0.1, 4_503_599_627_370_495.5, 4_503_599_627_370_496.0, 1.0e18, -1.0e18,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        let y64: Vec<f64> = (0..x64.len()).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let mk = |name: &str, ks: &[&str]| {
                let (k, c) = reg.register_kasm_text_variants(name, ks).unwrap();
                GenericCtxHandle::new(k, &c).unwrap()
            };

            let h32 = mk("f32_math_all", &k32);
            let n = x32.len();
            let (mut o_tanh, mut o_sig, mut o_erf) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            let (mut o_trunc, mut o_floor, mut o_ceil, mut o_round) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            let (mut o_cs, mut o_nan, mut o_inf) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            h32.call()
                .ro_slice("x", &x32).unwrap()
                .ro_slice("y", &y32).unwrap()
                .rw_slice("o_tanh", &mut o_tanh).unwrap()
                .rw_slice("o_sig", &mut o_sig).unwrap()
                .rw_slice("o_erf", &mut o_erf).unwrap()
                .rw_slice("o_trunc", &mut o_trunc).unwrap()
                .rw_slice("o_floor", &mut o_floor).unwrap()
                .rw_slice("o_ceil", &mut o_ceil).unwrap()
                .rw_slice("o_round", &mut o_round).unwrap()
                .rw_slice("o_cs", &mut o_cs).unwrap()
                .rw_slice("o_nan", &mut o_nan).unwrap()
                .rw_slice("o_inf", &mut o_inf).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void().unwrap();
            for i in 0..n {
                let v = x32[i];
                // 0-ULP bit-exact checks for trunc/floor/ceil/round/copysign/isnan/isinf
                if v.is_nan() {
                    assert!(o_trunc[i].is_nan() && o_floor[i].is_nan() && o_ceil[i].is_nan() && o_round[i].is_nan());
                    assert_eq!(o_nan[i], 1.0, "f32 isnan tier={tier:?} i={i}");
                    assert_eq!(o_inf[i], 0.0, "f32 isinf(NaN) must be 0 tier={tier:?} i={i}");
                } else {
                    assert_eq!(o_nan[i], 0.0, "f32 isnan false tier={tier:?} i={i} v={v}");
                    assert_eq!(o_inf[i], if v.is_infinite() { 1.0 } else { 0.0 }, "f32 isinf tier={tier:?} i={i} v={v}");
                    assert_eq!(o_trunc[i].to_bits(), v.trunc().to_bits(), "f32 trunc tier={tier:?} i={i} v={v}");
                    assert_eq!(o_floor[i].to_bits(), v.floor().to_bits(), "f32 floor tier={tier:?} i={i} v={v}");
                    assert_eq!(o_ceil[i].to_bits(), v.ceil().to_bits(), "f32 ceil tier={tier:?} i={i} v={v}");
                    assert_eq!(o_round[i].to_bits(), v.round_ties_even().to_bits(), "f32 round tier={tier:?} i={i} v={v}");
                    assert_eq!(o_cs[i].to_bits(), v.copysign(y32[i]).to_bits(), "f32 copysign tier={tier:?} i={i}");
                    if v.is_finite() && v.abs() <= 50.0 {
                        let w_tanh = v.tanh();
                        let w_sig = 1.0 / (1.0 + (-v).exp());
                        assert!((o_tanh[i] - w_tanh).abs() < 2e-6, "f32 tanh tier={tier:?} v={v} got={} want={w_tanh}", o_tanh[i]);
                        assert!((o_sig[i] - w_sig).abs() < 2e-6, "f32 sigmoid tier={tier:?} v={v} got={} want={w_sig}", o_sig[i]);
                        // Spot-check erf against known exact values
                        if v == 0.0 {
                            assert!(o_erf[i].abs() < 1e-6);
                        } else if (v - 1.0).abs() < 1e-6 || (v - 0.5).abs() < 1e-6 {
                            let w_erf = if (v - 0.5).abs() < 1e-6 { 0.52049987f32 } else { 0.8427008f32 };
                            assert!((o_erf[i] - w_erf).abs() < 2e-6, "f32 erf v={v} got={} want={w_erf}", o_erf[i]);
                        }
                    }
                }
            }

            let h64 = mk("f64_math_all", &k64);
            let n64 = x64.len();
            let (mut d_trunc, mut d_floor, mut d_ceil, mut d_round) = (vec![0.0f64; n64], vec![0.0f64; n64], vec![0.0f64; n64], vec![0.0f64; n64]);
            let (mut d_cs, mut d_nan, mut d_inf) = (vec![0.0f64; n64], vec![0.0f64; n64], vec![0.0f64; n64]);
            h64.call()
                .ro_slice("x", &x64).unwrap()
                .ro_slice("y", &y64).unwrap()
                .rw_slice("o_trunc", &mut d_trunc).unwrap()
                .rw_slice("o_floor", &mut d_floor).unwrap()
                .rw_slice("o_ceil", &mut d_ceil).unwrap()
                .rw_slice("o_round", &mut d_round).unwrap()
                .rw_slice("o_cs", &mut d_cs).unwrap()
                .rw_slice("o_nan", &mut d_nan).unwrap()
                .rw_slice("o_inf", &mut d_inf).unwrap()
                .u64("n", n64 as u64).unwrap()
                .run_void().unwrap();
            for i in 0..n64 {
                let v = x64[i];
                if v.is_nan() {
                    assert!(d_trunc[i].is_nan() && d_floor[i].is_nan() && d_ceil[i].is_nan() && d_round[i].is_nan());
                    assert_eq!(d_nan[i], 1.0);
                    assert_eq!(d_inf[i], 0.0);
                } else {
                    assert_eq!(d_nan[i], 0.0);
                    assert_eq!(d_inf[i], if v.is_infinite() { 1.0 } else { 0.0 });
                    assert_eq!(d_trunc[i].to_bits(), v.trunc().to_bits(), "f64 trunc tier={tier:?} i={i} v={v}");
                    assert_eq!(d_floor[i].to_bits(), v.floor().to_bits(), "f64 floor tier={tier:?} i={i} v={v}");
                    assert_eq!(d_ceil[i].to_bits(), v.ceil().to_bits(), "f64 ceil tier={tier:?} i={i} v={v}");
                    assert_eq!(d_round[i].to_bits(), v.round_ties_even().to_bits(), "f64 round tier={tier:?} i={i} v={v}");
                    assert_eq!(d_cs[i].to_bits(), v.copysign(y64[i]).to_bits(), "f64 copysign tier={tier:?} i={i}");
                }
            }

            let hng = mk("nested_pnl", &kng);
            let m = 73usize;
            let valid: Vec<u8> = (0..m).map(|i| if i % 3 == 0 { 0 } else { 1 }).collect();
            let prev: Vec<f64> = (0..m).map(|i| 100.0 + (i as f64)).collect();
            let close: Vec<f64> = (0..m).map(|i| prev[i] * (1.0 + ((i % 7) as f64 - 3.0) * 0.05)).collect();
            let qty: Vec<f64> = (0..m).map(|i| 10.0 + (i as f64) * 2.5).collect();
            let got_sum = hng.call()
                .ro_slice("valid", &valid).unwrap()
                .ro_slice("close", &close).unwrap()
                .ro_slice("prev", &prev).unwrap()
                .ro_slice("qty", &qty).unwrap()
                .f64("min_r", 0.02).unwrap()
                .u64("n", m as u64).unwrap()
                .run_f64().unwrap();
            let want_sum: f64 = (0..m).map(|i| {
                if valid[i] == 1 {
                    let r = ((close[i] - prev[i]) / prev[i]).clamp(-0.10, 0.10);
                    if r >= 0.02 { r * qty[i] } else { 0.0 }
                } else { 0.0 }
            }).sum();
            assert!((got_sum - want_sum).abs() < 1e-11, "nested_pnl tier={tier:?}: got={got_sum} want={want_sum}");
        }
    }

    #[test]
    fn v013_kasm_roundtrip_and_tcb_verify_new_insns() {
        use kproof_encode::{encode_kasm, format_kasm, parse_kasm_text};
        let kasm = r#"
kernel v013_encode_rt
abi portable
features avx2, fma, bmi1, lzcnt, f16c, avx512f, avx512bw, avx512dq, avx512vl
fp exact
returns u64
region a ro elem=4 len=n
region b rw elem=8 len=n align=64 disjoint=a
param a ptr(a)
param b ptr(b)
param n u64(0..=1048576)

let a = arg0
let b = arg1
let n = arg2

entry:
  xor0 ret0
  mov tmp0, 42
  tzcnt tmp1, tmp0
  lzcnt tmp1, tmp0
  blsr tmp1, tmp0
  bswap tmp1
  rol tmp1, 3
  ror tmp1, 3
  adc ret0, tmp1
  sbb ret0, 0
  cmovo ret0, tmp0
  cmovns ret0, tmp1
  cmp n, 8
  jb done
  vzero zmm0
  vzero zmm1
  vzero zmm2
  vcvtps2pd zmm0, [a + 0]
  vcvtudq2pd zmm1, [a + 0]
  vrndscalepd zmm0, zmm0, 9
  vroundps ymm2, ymm2, 8
  vpsubq zmm0, zmm0, zmm1
  vpminsd zmm2, zmm2, zmm1
  vpmaxud zmm2, zmm2, zmm1
  vpminsq zmm0, zmm0, zmm1
  vpmaxuq zmm0, zmm0, zmm1
  vpsllq zmm0, zmm0, 2
  vpsrlq zmm0, zmm0, 1
  vpsraq zmm0, zmm0, 1
  vandnpd zmm0, zmm0, zmm1
  vpandnq zmm0, zmm0, zmm1
  vporq zmm0, zmm0, zmm1
  vpermd zmm2, zmm0, zmm1
  vpermq zmm0, zmm0, zmm1
  vpcmpq k1, zmm0, zmm1, 1
  knotw k2, k1
  kandnw k3, k1, k2
  vpmovm2q zmm0, k3
  vpcompressq zmm1{k3}{z}, zmm0
  vmovmskpd tmp0, ymm2
  vmovntpd [b + 0], zmm0
  sfence
  vzeroupper
done:
  ret
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let m1 = parse_kasm_text(kasm, abi).expect("parse v013 kasm");
            let formatted = format_kasm(&m1);
            let m2 = parse_kasm_text(&formatted, abi).expect("reparse formatted v013 kasm");
            let (code, proof) = encode_kasm(&m2).expect("encode v013 kasm");
            let cert = kproof_verify::verify(&code, &m2.contract, &proof)
                .unwrap_or_else(|d| panic!("TCB rejected v013 kasm on {abi:?}: {d:?}"));
            assert_eq!(cert.termination, kproof_spec::TerminationStatus::Proven);
        }
    }

    #[test]
    fn v013_hw_rounding_andn_u32_minmax_pow2_hoist_codegen() {
        // 1. Hardware 1-cycle rounding emitted on both f32 & f64 (zero 2^23 / 2^52 emulation!)
        let f32_rnd = r#"
kernel rnd32(x: f32[n], out: mut f32[n], n: len) {
    for i in 0..n {
        out[i] = floor(x[i]) + ceil(x[i]) + round(x[i]) + trunc(x[i])
    }
}
"#;
        let k512 = compile_kproof_to_kasm(f32_rnd, Target::Avx512).unwrap();
        let k256 = compile_kproof_to_kasm(f32_rnd, Target::Avx2).unwrap();
        assert!(k512.contains("vrndscaleps "), "AVX-512 f32 rounding should use vrndscaleps");
        assert!(k256.contains("vroundps "), "AVX2 f32 rounding should use vroundps");
        assert!(!k512.contains("vcvttps2dq "), "f32 rounding should not emulate via vcvttps2dq");
        assert!(!k256.contains("vcvttps2dq "), "f32 rounding should not emulate via vcvttps2dq");

        let f64_rnd = r#"
kernel rnd64(x: f64[n], out: mut f64[n], n: len) {
    for i in 0..n {
        out[i] = floor(x[i]) + ceil(x[i]) + round(x[i]) + trunc(x[i])
    }
}
"#;
        let d512 = compile_kproof_to_kasm(f64_rnd, Target::Avx512).unwrap();
        let d256 = compile_kproof_to_kasm(f64_rnd, Target::Avx2).unwrap();
        assert!(d512.contains("vrndscalepd ") && d512.contains("vroundsd "));
        assert!(d256.contains("vroundpd ") && d256.contains("vroundsd "));

        // 2. Native `vandnps` / `kandnw` / `knotw` and `vpminud` / `vpmaxsd`
        let logic_src = r#"
kernel logic_minmax(a: f32[n], b: f32[n], u: u32[n], v: u32[n], out_f: mut f32[n], out_u: mut u32[n], n: len) {
    for i in 0..n {
        let c1 = a[i] > 0.0
        let c2 = b[i] > 0.0
        let m = c1 && !c2
        out_f[i] = select(!c1, a[i], select(m, b[i], 0.0))
        out_u[i] = min(u[i], v[i])
    }
}
"#;
        let l512 = compile_and_verify_target(logic_src, Target::Avx512, Abi::host()).unwrap();
        let l256 = compile_and_verify_target(logic_src, Target::Avx2, Abi::host()).unwrap();
        assert!(l512.kasm_text.contains("knotw "), "AVX-512 !cond should emit knotw");
        assert!(l512.kasm_text.contains("vpminud "), "AVX-512 u32 min should emit vpminud");
        assert!(l256.kasm_text.contains("vandnps "), "AVX2 a && !b should emit vandnps");
        assert!(l256.kasm_text.contains("vpminud "), "AVX2 u32 min should emit vpminud");

        // 3. Dense bitmask `1u32 << k` synthesis via hoisted `1u32` + `vpslld` on AVX2
        let mut rule_src = String::from("kernel rule_bits(x: f32[n], hits: mut u32[n], n: len) {\n  for i in 0..n {\n    let v = x[i]\n    let mut h = 0x0\n");
        for bit in 0..16u32 {
            rule_src.push_str(&format!(
                "    h = select(v > {}.0, h | 0x{:x}, h)\n",
                bit + 1,
                1u32 << bit
            ));
        }
        rule_src.push_str("    hits[i] = h\n  }\n}\n");
        let r256 = compile_and_verify_target(&rule_src, Target::Avx2, Abi::host()).unwrap();
        let _r512 = compile_and_verify_target(&rule_src, Target::Avx512, Abi::host()).unwrap();
        assert!(
            r256.kasm_text.contains("vpslld "),
            "AVX2 bitmask kernel should synthesize 1u32<<k via vpslld:\n{}",
            r256.kasm_text
        );
    }

    #[test]
    fn v013_live_f64_transcendentals_and_mixed_width_both_tiers() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        let transc_src = r#"
max_bytes 16384
kernel f64_transc_all(
    x: f64[n], y: f64[n],
    o_exp: mut f64[n], o_exp2: mut f64[n],
    o_log: mut f64[n], o_log2: mut f64[n],
    o_sin: mut f64[n], o_cos: mut f64[n],
    o_tanh: mut f64[n], o_sig: mut f64[n],
    o_erf: mut f64[n], o_ncdf: mut f64[n],
    o_npdf: mut f64[n], o_pow: mut f64[n],
    n: len
) {
    for i in 0..n {
        let v = x[i]
        o_exp[i] = exp(v)
        o_exp2[i] = exp2(v)
        o_log[i] = log(y[i])
        o_log2[i] = log2(y[i])
        o_sin[i] = sin(v)
        o_cos[i] = cos(v)
        o_tanh[i] = tanh(v)
        o_sig[i] = sigmoid(v)
        o_erf[i] = erf(v)
        o_ncdf[i] = norm_cdf(v)
        o_npdf[i] = norm_pdf(v)
        o_pow[i] = pow(y[i], 1.75)
    }
}
"#;
        let vt512 = compile_and_verify_target(transc_src, Target::Avx512, Abi::host()).expect("f64 transc avx512");
        let vt256 = compile_and_verify_target(transc_src, Target::Avx2, Abi::host()).expect("f64 transc avx2");

        // Mixed-width f64 + f32 + u32 + u8 + ScalarF32 + streaming (`vmovntpd` / `vmovntps`)!
        let mixed_src = r#"
streaming
kernel mixed_f64_f32_u32_u8(
    a64: f64[n], b32: f32[n], c32: u32[n], flag: u8[n],
    out64: mut f64[n], out32: mut f32[n], outu32: mut u32[n], outu8: mut u8[n],
    n: len, scale: f32
) {
    for i in 0..n {
        let v = a64[i] + b32[i] * scale + c32[i] * 0.25
        let res = select(flag[i] == 1, v, 0.0)
        out64[i] = res
        out32[i] = res
        outu32[i] = floor(abs(res))
        outu8[i] = clamp(res, 0.0, 255.0)
    }
}
"#;
        let vm512 = compile_and_verify_target(mixed_src, Target::Avx512, Abi::host()).expect("mixed avx512");
        let vm256 = compile_and_verify_target(mixed_src, Target::Avx2, Abi::host()).expect("mixed avx2");
        assert!(vm512.kasm_text.contains("vmovntpd "), "f64 streaming should emit vmovntpd");
        assert!(vm512.kasm_text.contains("vcvtps2pd "), "mixed f64+f32 should emit vcvtps2pd");
        assert!(vm512.kasm_text.contains("vcvtudq2pd "), "AVX-512 mixed f64+u32 should emit vcvtudq2pd");
        assert!(vm512.kasm_text.contains("vcvtpd2ps "), "mixed f64->f32 store should emit vcvtpd2ps");

        for tier in [CpuTierOverride::Avx2, CpuTierOverride::Auto] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let mk = |name: &str, ks: &[&str]| {
                let (k, c) = reg.register_kasm_text_variants(name, ks).unwrap();
                GenericCtxHandle::new(k, &c).unwrap()
            };
            let h_tr = mk("f64_transc_all", &[&vt512.kasm_text, &vt256.kasm_text]);

            // 19 lanes -> tests AVX-512 (2x8 + 3 tail) AND AVX2 (4x4 + 3 tail)!
            let x: Vec<f64> = vec![
                -25.0, -6.0, -2.5, -1.0, -0.5, -0.02, -0.0, 0.0, 0.02, 0.5, 1.0,
                1.5, 2.5, 6.0, 25.0, 100.0, -100.0, std::f64::consts::PI, -1234.5,
            ];
            let y: Vec<f64> = vec![
                0.001, 0.25, 0.5, std::f64::consts::FRAC_1_SQRT_2, 1.0, std::f64::consts::SQRT_2, 2.0,
                std::f64::consts::E, 8.0, 10.0, 100.0, 1e12, 1e-12, 0.0, -1.0,
                f64::INFINITY, f64::NAN, 1e-315, 42.125,
            ];
            let n = x.len();
            let (mut o_exp, mut o_exp2, mut o_log, mut o_log2) =
                (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
            let (mut o_sin, mut o_cos, mut o_tanh, mut o_sig) =
                (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
            let (mut o_erf, mut o_ncdf, mut o_npdf, mut o_pow) =
                (vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);

            h_tr.call()
                .ro_slice("x", &x).unwrap()
                .ro_slice("y", &y).unwrap()
                .rw_slice("o_exp", &mut o_exp).unwrap()
                .rw_slice("o_exp2", &mut o_exp2).unwrap()
                .rw_slice("o_log", &mut o_log).unwrap()
                .rw_slice("o_log2", &mut o_log2).unwrap()
                .rw_slice("o_sin", &mut o_sin).unwrap()
                .rw_slice("o_cos", &mut o_cos).unwrap()
                .rw_slice("o_tanh", &mut o_tanh).unwrap()
                .rw_slice("o_sig", &mut o_sig).unwrap()
                .rw_slice("o_erf", &mut o_erf).unwrap()
                .rw_slice("o_ncdf", &mut o_ncdf).unwrap()
                .rw_slice("o_npdf", &mut o_npdf).unwrap()
                .rw_slice("o_pow", &mut o_pow).unwrap()
                .u64("n", n as u64).unwrap()
                .run_void()
                .unwrap();

            for i in 0..n {
                let xv = x[i];
                let yv = y[i];
                let want_exp = xv.exp();
                if want_exp.is_finite() && want_exp > 0.0 {
                    let rel = (o_exp[i] - want_exp).abs() / want_exp;
                    assert!(rel < 1e-13, "f64 exp tier={tier:?} x={xv}: got={} want={want_exp} rel={rel:.3e}", o_exp[i]);
                } else {
                    assert_eq!(o_exp[i], want_exp, "f64 exp edge x={xv}");
                }
                let want_exp2 = xv.exp2();
                if want_exp2.is_finite() && want_exp2 > 0.0 {
                    let rel = (o_exp2[i] - want_exp2).abs() / want_exp2;
                    assert!(rel < 1e-13, "f64 exp2 tier={tier:?} x={xv}: rel={rel:.3e}");
                }
                if yv.is_nan() || yv < 0.0 {
                    assert!(o_log[i].is_nan(), "f64 log({yv}) should be NaN, got {}", o_log[i]);
                    assert!(o_log2[i].is_nan(), "f64 log2({yv}) should be NaN, got {}", o_log2[i]);
                } else if yv == 0.0 {
                    assert!(o_log[i].is_infinite() && o_log[i].is_sign_negative());
                    assert!(o_log2[i].is_infinite() && o_log2[i].is_sign_negative());
                } else if yv.is_infinite() {
                    assert!(o_log[i].is_infinite() && o_log[i].is_sign_positive());
                } else {
                    let wl = yv.ln();
                    assert!((o_log[i] - wl).abs() <= 1e-13 * wl.abs().max(1.0), "f64 log({yv}): got={} want={wl}", o_log[i]);
                    let wl2 = yv.log2();
                    assert!((o_log2[i] - wl2).abs() <= 1e-13 * wl2.abs().max(1.0), "f64 log2({yv}): got={} want={wl2}", o_log2[i]);
                    if yv > 1e-100 && yv < 1e100 {
                        let wp = yv.powf(1.75);
                        assert!((o_pow[i] - wp).abs() / wp < 1e-12, "f64 pow({yv}, 1.75): got={} want={wp}", o_pow[i]);
                    }
                }
                assert!((o_sin[i] - xv.sin()).abs() < 1e-13, "f64 sin({xv}): got={} want={}", o_sin[i], xv.sin());
                assert!((o_cos[i] - xv.cos()).abs() < 1e-13, "f64 cos({xv}): got={} want={}", o_cos[i], xv.cos());
                assert!((o_tanh[i] - xv.tanh()).abs() < 1e-13, "f64 tanh({xv}): got={} want={}", o_tanh[i], xv.tanh());
                let wsig = if xv >= 0.0 { 1.0 / (1.0 + (-xv).exp()) } else { let e = xv.exp(); e / (1.0 + e) };
                assert!((o_sig[i] - wsig).abs() < 1e-13, "f64 sigmoid({xv}): got={} want={wsig}", o_sig[i]);
                let wpdf = 0.3989422804014327_f64 * (-0.5 * xv * xv).exp();
                assert!((o_npdf[i] - wpdf).abs() <= 1e-13 * wpdf.max(1e-15), "f64 norm_pdf({xv}): got={} want={wpdf}", o_npdf[i]);
            }
            // Spot-check high-precision erf & norm_cdf against reference 15-digit values
            assert!((o_erf[7] - 0.0).abs() < 1e-15);
            assert!((o_erf[9] - 0.5204998778130465).abs() < 1e-13, "erf(0.5)={}", o_erf[9]);
            assert!((o_erf[10] - 0.8427007929497149).abs() < 1e-13, "erf(1.0)={}", o_erf[10]);
            assert!((o_erf[11] - 0.9661051464753108).abs() < 1e-13, "erf(1.5)={}", o_erf[11]);
            assert!((o_erf[2] + 0.999593047982555).abs() < 1e-13, "erf(-2.5)={}", o_erf[2]);
            assert!((o_ncdf[7] - 0.5).abs() < 1e-14);
            assert!((o_ncdf[10] - 0.8413447460685429).abs() < 1e-13, "norm_cdf(1.0)={}", o_ncdf[10]);
            assert!((o_ncdf[1] - 9.865876450376982e-10).abs() / 9.865876450376982e-10 < 1e-11, "norm_cdf(-6.0)={}", o_ncdf[1]);

            // Live mixed-width f64 + f32 + u32 + u8 + ScalarF32 + streaming test (aligned buffers!)
            let h_mix = mk("mixed_f64_f32_u32_u8", &[&vm512.kasm_text, &vm256.kasm_text]);
            let m = 37usize;
            let a64: Vec<f64> = (0..m).map(|i| (i as f64) * 1.25 + 0.5).collect();
            let b32: Vec<f32> = (0..m).map(|i| (i as f32) * 0.5).collect();
            let c32: Vec<u32> = (0..m).map(|i| if i == 5 { 0x8000_0004 } else { (i as u32) * 10 }).collect();
            let flag: Vec<u8> = (0..m).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
            // Allocate 64-byte aligned output slices safely (zero unsafe!)
            let mut out64_raw = vec![0.0f64; m + 16];
            let off64 = ((64 - (out64_raw.as_ptr() as usize % 64)) % 64) / 8;
            let out64_slice = &mut out64_raw[off64..off64 + m];
            let mut out32_raw = vec![0.0f32; m + 32];
            let off32 = ((64 - (out32_raw.as_ptr() as usize % 64)) % 64) / 4;
            let out32_slice = &mut out32_raw[off32..off32 + m];
            let mut outu32_raw = vec![0u32; m + 32];
            let offu32 = ((64 - (outu32_raw.as_ptr() as usize % 64)) % 64) / 4;
            let outu32_slice = &mut outu32_raw[offu32..offu32 + m];
            let mut outu8 = vec![0u8; m];
            let scale = 2.0f32;
            h_mix.call()
                .ro_slice("a64", &a64).unwrap()
                .ro_slice("b32", &b32).unwrap()
                .ro_slice("c32", &c32).unwrap()
                .ro_slice("flag", &flag).unwrap()
                .rw_slice("out64", out64_slice).unwrap()
                .rw_slice("out32", out32_slice).unwrap()
                .rw_slice("outu32", outu32_slice).unwrap()
                .rw_slice("outu8", &mut outu8).unwrap()
                .u64("n", m as u64).unwrap()
                .f32("scale", scale).unwrap()
                .run_void()
                .unwrap();
            for i in 0..m {
                let v = a64[i] + (b32[i] as f64) * (scale as f64) + (c32[i] as f64) * 0.25;
                let want = if flag[i] == 1 { v } else { 0.0 };
                assert!((out64_slice[i] - want).abs() < 1e-12, "mixed out64 tier={tier:?} i={i}: got={} want={want}", out64_slice[i]);
                assert_eq!(out32_slice[i], want as f32, "mixed out32 tier={tier:?} i={i}");
                assert_eq!(outu32_slice[i], want.abs().floor() as u32, "mixed outu32 tier={tier:?} i={i}");
                assert_eq!(outu8[i], want.clamp(0.0, 255.0) as u8, "mixed outu8 tier={tier:?} i={i}");
            }
        }
    }

    #[test]
    fn v019_compiler_correctness_sweep() {
        #[allow(unused_imports)]
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // Helper: compile & verify on both AVX-512 & AVX2, then execute on host!
        let run_both_tiers = |name: &str, src: &str, f: &dyn Fn(&GenericCtxHandle, CpuTierOverride)| {
            let v512 = compile_and_verify_target(src, Target::Avx512, Abi::host())
                .unwrap_or_else(|e| panic!("{name} AVX-512 failed: {e}"));
            let v256 = compile_and_verify_target(src, Target::Avx2, Abi::host())
                .unwrap_or_else(|e| panic!("{name} AVX2 failed: {e}"));
            #[cfg(target_arch = "x86_64")]
            for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
                if tier == CpuTierOverride::Avx512 && !std::is_x86_feature_detected!("avx512f") {
                    continue;
                }
                let reg = RuntimeRegistry::new();
                reg.set_tier_override(tier);
                let (vk, c) = reg
                    .register_kasm_text_variants(name, &[&v512.kasm_text, &v256.kasm_text])
                    .unwrap_or_else(|e| panic!("{name} register ({tier:?}) failed: {e}"));
                let h = GenericCtxHandle::new(vk, &c).unwrap();
                f(&h, tier);
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = (&v512, &v256, f);
        };

        // 1. Nested-loop outer reduction (`acc = acc + ...` inside inner `for j`) must NOT drop 15/16 SIMD lanes!
        let nested_red_src = r#"
kernel nested_outer_red(a: f32[n], b: f32[m], n: len, m: len) -> f32 {
  let mut acc = 0.0
  for i in 0..n {
    for j in 0..m {
      acc = acc + a[i] * b[j]
    }
  }
  return acc
}
"#;
        run_both_tiers("nested_outer_red", nested_red_src, &|h, tier| {
            let a: Vec<f32> = (1..=35).map(|i| i as f32).collect();
            let b: Vec<f32> = vec![1.0, 2.0, 3.0];
            let got = h.call().ro_slice("a", &a).unwrap().ro_slice("b", &b).unwrap().run_f32().unwrap();
            let want: f32 = a.iter().sum::<f32>() * b.iter().sum::<f32>();
            assert!((got - want).abs() < 1e-2, "nested_outer_red ({tier:?}): got={got} want={want}");
        });

        // 2. `typed_codegen` rejects array with mismatched len_param on both f64 and u8
        let bad_f64_len = "kernel bad_f64(a: f64[n], b: mut f64[m], n: len, m: len) {\n  for i in 0..n { b[i] = a[i] }\n}\n";
        assert!(compile_and_verify_target(bad_f64_len, Target::Avx2, Abi::host()).is_err());
        let bad_u8_len = "kernel bad_u8(a: u8[n], b: mut u8[m], n: len, m: len) {\n  for i in 0..n { b[i] = a[i] }\n}\n";
        assert!(compile_and_verify_target(bad_u8_len, Target::Avx2, Abi::host()).is_err());

        // 3. Self-referential Assign (`b = select(b, 1.0, 0.0)` and `x = to_f32(x)`) + `to_f32(bool)` + `to_f32(f32)` identity
        let assign_tof32_src = r#"
kernel assign_and_tof32(a: f32[n], u: u32[n], out_b: mut f32[n], out_f: mut f32[n], out_u: mut f32[n], n: len) {
  for i in 0..n {
    let mut b = a[i] > 2.0
    b = select(b, 5.0, 1.0)
    out_b[i] = b
    out_f[i] = to_f32(a[i]) + to_f32(a[i] > 2.0)
    let mut x = u[i]
    x = to_f32(x)
    out_u[i] = x
  }
}
"#;
        run_both_tiers("assign_and_tof32", assign_tof32_src, &|h, tier| {
            let a: Vec<f32> = (0..21).map(|i| i as f32 * 0.5).collect();
            let u: Vec<u32> = (0..21).map(|i| i as u32 * 10).collect();
            let mut ob = vec![0.0f32; 21];
            let mut of = vec![0.0f32; 21];
            let mut ou = vec![0.0f32; 21];
            h.call()
                .ro_slice("a", &a).unwrap()
                .ro_slice("u", &u).unwrap()
                .rw_slice("out_b", &mut ob).unwrap()
                .rw_slice("out_f", &mut of).unwrap()
                .rw_slice("out_u", &mut ou).unwrap()
                .run_void().unwrap();
            for i in 0..21 {
                let want_b = if a[i] > 2.0 { 5.0 } else { 1.0 };
                let want_f = a[i] + if a[i] > 2.0 { 1.0 } else { 0.0 };
                assert_eq!(ob[i], want_b, "out_b ({tier:?}) i={i}");
                assert_eq!(of[i], want_f, "out_f ({tier:?}) i={i}");
                assert_eq!(ou[i], u[i] as f32, "out_u ({tier:?}) i={i}");
            }
        });

        // 4. Unpinned >=10 mutable u8 output array (no `nxt` clobber during tail `st8` / AVX2 `st32`!)
        let wide_u8_src = r#"
kernel wide_u8_11(
  a0: u8[n], a1: u8[n], a2: u8[n], a3: u8[n], a4: u8[n],
  a5: u8[n], a6: u8[n], a7: u8[n], a8: u8[n], a9: u8[n],
  out: mut u8[n], n: len
) {
  for i in 0..n {
    out[i] = a0[i] + a1[i] + a2[i] + a3[i] + a4[i] + a5[i] + a6[i] + a7[i] + a8[i] + a9[i]
  }
}
"#;
        run_both_tiers("wide_u8_11", wide_u8_src, &|h, tier| {
            let n = 67usize; // hits both vector loop and scalar tail!
            let bufs: Vec<Vec<u8>> = (0..10).map(|k| vec![(k + 1) as u8; n]).collect();
            let mut out = vec![0u8; n];
            h.call()
                .ro_slice("a0", &bufs[0]).unwrap().ro_slice("a1", &bufs[1]).unwrap()
                .ro_slice("a2", &bufs[2]).unwrap().ro_slice("a3", &bufs[3]).unwrap()
                .ro_slice("a4", &bufs[4]).unwrap().ro_slice("a5", &bufs[5]).unwrap()
                .ro_slice("a6", &bufs[6]).unwrap().ro_slice("a7", &bufs[7]).unwrap()
                .ro_slice("a8", &bufs[8]).unwrap().ro_slice("a9", &bufs[9]).unwrap()
                .rw_slice("out", &mut out).unwrap()
                .run_void().unwrap();
            assert!(out.iter().all(|&v| v == 55), "wide_u8_11 ({tier:?}) got {out:?}");
        });

        // 5. `f32` -> `f64` reduction routes cleanly to `typed_codegen`
        let f32_to_f64_src = r#"
kernel sum_f32_as_f64(a: f32[n], n: len) -> f64 {
  let mut s = 0.0
  for i in 0..n {
    s = s + a[i]
  }
  return s
}
"#;
        run_both_tiers("sum_f32_as_f64", f32_to_f64_src, &|h, tier| {
            let a = vec![0.125f32; 33];
            let got = f64::from_bits(h.call().ro_slice("a", &a).unwrap().run_u64().unwrap());
            assert!((got - 4.125).abs() < 1e-12, "sum_f32_as_f64 ({tier:?}): got={got}");
        });

        // 6. IEEE math edge cases: f32 exp/exp2 NaN & +Inf, pow(0,0)=1, pow(1,NaN)=1, sin(1e20) in [-1,1], sin(+Inf)=NaN
        let math_edge_src = r#"
kernel math_edges_f32(
  x: f32[n], y: f32[n],
  o_exp: mut f32[n], o_exp2: mut f32[n], o_pow: mut f32[n], o_sin: mut f32[n], o_cos: mut f32[n],
  n: len
) {
  for i in 0..n {
    o_exp[i] = exp(x[i])
    o_exp2[i] = exp2(x[i])
    o_pow[i] = pow(x[i], y[i])
    o_sin[i] = sin(x[i])
    o_cos[i] = cos(x[i])
  }
}
"#;
        run_both_tiers("math_edges_f32", math_edge_src, &|h, tier| {
            let x = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.0, 1.0e20, 0.5];
            let y = vec![0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0, 2.5];
            let n = x.len();
            let mut oe = vec![0.0f32; n];
            let mut oe2 = vec![0.0f32; n];
            let mut op = vec![0.0f32; n];
            let mut os = vec![0.0f32; n];
            let mut oc = vec![0.0f32; n];
            h.call()
                .ro_slice("x", &x).unwrap().ro_slice("y", &y).unwrap()
                .rw_slice("o_exp", &mut oe).unwrap().rw_slice("o_exp2", &mut oe2).unwrap()
                .rw_slice("o_pow", &mut op).unwrap().rw_slice("o_sin", &mut os).unwrap()
                .rw_slice("o_cos", &mut oc).unwrap()
                .run_void().unwrap();
            assert!(oe[0].is_nan(), "exp(NaN) ({tier:?}) = {}", oe[0]);
            assert!(oe[1].is_infinite() && oe[1] > 0.0, "exp(+Inf) ({tier:?}) = {}", oe[1]);
            assert_eq!(oe[2], 0.0, "exp(-Inf) ({tier:?})");
            assert!(oe2[0].is_nan(), "exp2(NaN) ({tier:?}) = {}", oe2[0]);
            assert!(oe2[1].is_infinite() && oe2[1] > 0.0, "exp2(+Inf) ({tier:?}) = {}", oe2[1]);
            assert_eq!(op[0], 1.0, "pow(NaN, 0) ({tier:?})");
            assert_eq!(op[3], 1.0, "pow(0, 0) ({tier:?})");
            assert_eq!(op[4], 1.0, "pow(1, NaN) ({tier:?})");
            assert!(os[1].is_nan() && oc[1].is_nan(), "sin/cos(+Inf) ({tier:?})");
            assert!(os[5].is_finite() && os[5].abs() <= 1.0, "sin(1e20) ({tier:?}) = {}", os[5]);
            assert!(oc[5].is_finite() && oc[5].abs() <= 1.0, "cos(1e20) ({tier:?}) = {}", oc[5]);
        });

        // 7. Helper parameter named `ret` and `max_bytes > 65536` parser rejection + pure u8 with `select`
        let helper_ret_src = r#"
fn h(ret: f32) -> f32 {
  if ret > 0.0 {
    return ret * 2.0
  }
  return 0.0
}
kernel helper_ret_k(x: f32[n], out: mut f32[n], n: len) {
  for i in 0..n { out[i] = h(x[i]) }
}
"#;
        assert!(compile_and_verify_target(helper_ret_src, Target::Avx2, Abi::host()).is_ok());
        let bad_mb = "max_bytes 100000\nkernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] } }\n";
        assert!(parse_kproof(bad_mb).is_err());
        let u8_select_src = "kernel u8_sel(a: u8[n], out: mut u8[n], n: len) {\n  for i in 0..n { out[i] = select(a[i] > 10, 255, 0) }\n}\n";
        assert!(compile_and_verify_target(u8_select_src, Target::Avx2, Abi::host()).is_ok());
    }

    #[test]
    fn security_audit_lang_cse_shadowing_work_terms_early_exit_and_reserved() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. B14: `norm_pdf` CSE MUST invalidate when variable is shadowed or mutated via `Assign`!
        let shadow_src = r#"
kernel norm_pdf_shadow_assign(x: f32[n], out: mut f32[n], n: len) {
  for i in 0..n {
    let mut u = x[i]
    let p1 = norm_pdf(u)
    u = u + 2.0
    let p2 = norm_pdf(u)
    out[i] = p1 - p2
  }
}
"#;
        for tier in [CpuTierOverride::Auto, CpuTierOverride::Avx2] {
            let reg = RuntimeRegistry::with_tier_override(tier);
            let k512 = compile_kproof_to_kasm(shadow_src, Target::Avx512).unwrap();
            let k256 = compile_kproof_to_kasm(shadow_src, Target::Avx2).unwrap();
            let (v, c) = reg.register_kasm_text_variants("norm_pdf_sa", &[&k512, &k256]).unwrap();
            let h = GenericCtxHandle::new(v, &c).unwrap();
            let x = vec![0.0f32, 0.5, -1.0, 1.5];
            let mut out = vec![0.0f32; x.len()];
            h.call()
                .ro_slice("x", &x).unwrap()
                .rw_slice("out", &mut out).unwrap()
                .run_void().unwrap();
            let inv_sqrt_2pi = 1.0f32 / (2.0f32 * std::f32::consts::PI).sqrt();
            for (i, &xv) in x.iter().enumerate() {
                let p1 = inv_sqrt_2pi * (-0.5 * xv * xv).exp();
                let u2 = xv + 2.0;
                let p2 = inv_sqrt_2pi * (-0.5 * u2 * u2).exp();
                let exp = p1 - p2;
                assert!(
                    (out[i] - exp).abs() < 1e-4,
                    "B14 norm_pdf CSE shadowing bug ({tier:?}) at i={i}: got={} exp={exp}",
                    out[i]
                );
            }
        }

        // 2. B7 / Claude M3: `extract_kernel_metadata` captures exact multiplicative `work_terms`!
        let quad_src = r#"
kernel quad_meta(x: f32[n], out: mut f32[n], n: len) {
  for i in 0..n {
    let mut acc = 0.0
    for j in 0..n {
      acc = acc + x[j]
    }
    out[i] = acc
  }
}
"#;
        let q_meta = extract_kernel_metadata(&parse_kproof(quad_src).unwrap());
        assert!(
            q_meta.work_terms.iter().any(|t| t.factors == vec!["n".to_string(), "n".to_string()]),
            "B7/M3: expected quadratic work_term [n, n], got {:?}",
            q_meta.work_terms
        );

        let unroll_src = r#"
kernel unroll_meta(x: f32[n], out: mut f32[n], n: len) {
  for i in 0..n {
    let mut acc = x[i]
    for k in 0..16 {
      acc = acc * 0.99 + 0.01
    }
    out[i] = acc
  }
}
"#;
        let u_meta = extract_kernel_metadata(&parse_kproof(unroll_src).unwrap());
        assert!(
            u_meta.work_terms.iter().any(|t| t.factors == vec!["n".to_string()] && t.const_mult == 16),
            "B7/M3: expected const_mult=16 work_term, got {:?}",
            u_meta.work_terms
        );

        // 3. B20: `full_overwrite_outputs` MUST be empty when loop can exit early via `break`!
        let break_src = r#"
kernel break_overwrite(x: f32[n], out: mut f32[n], n: len) {
  for i in 0..n {
    let v = x[i]
    if v < 0.0 { break }
    out[i] = v
  }
}
"#;
        let b_meta = extract_kernel_metadata(&parse_kproof(break_src).unwrap());
        assert!(
            b_meta.full_overwrite_outputs.is_empty(),
            "B20: early break in outer loop must disable full_overwrite_outputs, got {:?}",
            b_meta.full_overwrite_outputs
        );

        // 4. B20: Reserved register/ABI parameter names (`xmm0`, `k1`, `arg0`) rejected cleanly!
        for bad_param in ["xmm0", "k1", "arg0"] {
            let src_bad = format!(
                "kernel res_chk({bad_param}: f32[n], out: mut f32[n], n: len) {{\n  for i in 0..n {{ out[i] = {bad_param}[i] }}\n}}\n"
            );
            assert!(
                compile_kproof_to_kasm(&src_bad, Target::Avx2).is_err(),
                "B20: reserved parameter identifier `{bad_param}` must be rejected!"
            );
        }
    }

    #[test]
    fn step6_smooths_u8_count_and_f64_scalar_cliffs_and_classifies_owners() {
        // 1. Lift u8->u64 byte-count cliff: 12 targets and 24 targets (||-chained ==) + 12 targets (&&-chained !=)
        let cond12 = (1..=12u8)
            .map(|b| format!("c == {b}"))
            .collect::<Vec<_>>()
            .join(" || ");
        let src_u8_12 = format!(
            "kernel count12(buf: u8[n], n: len) -> u64 {{\n  let mut acc = 0;\n  for i in 0..n {{\n    let c = buf[i];\n    if {cond12} {{ acc = acc + 1; }}\n  }}\n  return acc;\n}}\n"
        );
        let cond24 = (10..34u8)
            .map(|b| format!("c == {b}"))
            .collect::<Vec<_>>()
            .join(" || ");
        let src_u8_24 = format!(
            "kernel count24(buf: u8[n], n: len) -> u64 {{\n  let mut acc = 0;\n  for i in 0..n {{\n    let c = buf[i];\n    if {cond24} {{ acc = acc + 1; }}\n  }}\n  return acc;\n}}\n"
        );
        let cond_ne12 = (0..12u8)
            .map(|b| format!("c != {b}"))
            .collect::<Vec<_>>()
            .join(" && ");
        let src_u8_ne12 = format!(
            "kernel count_ne12(buf: u8[n], n: len) -> u64 {{\n  let mut acc = 0;\n  for i in 0..n {{\n    let c = buf[i];\n    if {cond_ne12} {{ acc = acc + 1; }}\n  }}\n  return acc;\n}}\n"
        );
        for src in [&src_u8_12, &src_u8_24, &src_u8_ne12] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let variants = compile_and_verify_both(src, abi)
                    .unwrap_or_else(|e| panic!("u8 multi-target count failed ({abi:?}): {e}"));
                assert_eq!(variants.len(), 2);
                for v in variants {
                    assert_eq!(v.certificate.termination, kproof_spec::TerminationStatus::Proven);
                }
            }
        }

        // 2. Lift f64 scalar parameter cliff: 12 scalar params (10 f64 + 2 f32) verify cleanly on both AVX2 & AVX-512!
        let src_f64_12 = r#"
kernel f64_twelve_scalars(
    x: f64[n], out: mut f64[n], n: len,
    s0: f64, s1: f64, s2: f64, s3: f64, s4: f64, s5: f64,
    s6: f64, s7: f64, s8: f64, s9: f64, s10: f32, s11: f32
) {
    for i in 0..n {
        let v = x[i] * s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10 + s11;
        out[i] = v;
    }
}
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let variants = compile_and_verify_both(src_f64_12, abi)
                .unwrap_or_else(|e| panic!("12-scalar f64 kernel failed ({abi:?}): {e}"));
            assert_eq!(variants.len(), 2);
            for v in variants {
                assert_eq!(v.certificate.termination, kproof_spec::TerminationStatus::Proven);
            }
        }

        // 3. 4-way rejection ownership classification
        let err_author = compile_and_verify_target("kernel broken(x: f32[n] {", Target::Avx2, Abi::host()).unwrap_err();
        assert_eq!(err_author.owner(), ErrorOwner::Author);
        assert_eq!(classify_codegen_owner("dynamic offset indexing is not yet supported in f64 kernels"), ErrorOwner::Compiler);
        assert_eq!(classify_codegen_owner("f64 index offset 99999 exceeds safety limit of 1024"), ErrorOwner::HostPolicy);
        assert_eq!(kproof_spec::DiagCode::OutOfBoundsAccess.owner(), ErrorOwner::Verifier);
        assert_eq!(kproof_spec::DiagCode::CodeTooLarge.owner(), ErrorOwner::HostPolicy);
    }

    #[test]
    fn to_u8_builtin_f32_f64_u32_and_pure_u8_execute_exact() {
        use kproof_runtime::{GenericCtxHandle, RuntimeRegistry};
        use kproof_spec::CpuTierOverride;

        // 1. f32 -> u8 (including negatives, NaN, +Inf, >255, and RGB-to-gray formula)
        let rgb_src = r#"
kernel rgb_to_gray_to_u8(r: u8[n], g: u8[n], b: u8[n], out: mut u8[n], n: len) {
  for i in 0..n {
    let y = 0.299 * to_f32(r[i]) + 0.587 * to_f32(g[i]) + 0.114 * to_f32(b[i]);
    out[i] = to_u8(round(y));
  }
}
"#;
        let edge_f32_src = r#"
kernel f32_to_u8_edges(x: f32[n], u: u32[n], out_f: mut u8[n], out_u: mut u8[n], out_i: mut u8[n], n: len) {
  for i in 0..n {
    out_f[i] = to_u8(x[i]);
    out_u[i] = to_u8(u[i]);
    out_i[i] = to_u8(to_i32(x[i]));
  }
}
"#;
        let f64_src = r#"
kernel f64_to_u8_edges(x: f64[n], out: mut u8[n], n: len) {
  for i in 0..n {
    out[i] = to_u8(x[i]);
  }
}
"#;
        let pure_u8_src = r#"
kernel pure_u8_id(x: u8[n], out: mut u8[n], n: len) {
  for i in 0..n {
    out[i] = to_u8(x[i]);
  }
}
"#;
        for src in [rgb_src, edge_f32_src, f64_src, pure_u8_src] {
            for abi in [Abi::Win64, Abi::SysV64] {
                let vars = compile_and_verify_both(src, abi)
                    .unwrap_or_else(|e| panic!("to_u8 compile/verify failed ({abi:?}): {e}"));
                assert_eq!(vars.len(), 2);
                for v in vars {
                    assert_eq!(v.certificate.termination, kproof_spec::TerminationStatus::Proven);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        for tier in [CpuTierOverride::Avx512, CpuTierOverride::Avx2] {
            if tier == CpuTierOverride::Avx512 && !std::is_x86_feature_detected!("avx512f") {
                continue;
            }
            let reg = RuntimeRegistry::with_tier_override(tier);

            // Execute RGB-to-gray (vector + scalar tail: n=37)
            let v512 = compile_and_verify_target(rgb_src, Target::Avx512, Abi::host()).unwrap();
            let v256 = compile_and_verify_target(rgb_src, Target::Avx2, Abi::host()).unwrap();
            let (vk, c) = reg.register_kasm_text_variants("rgb_to_gray_to_u8", &[&v512.kasm_text, &v256.kasm_text]).unwrap();
            let h = GenericCtxHandle::new(vk, &c).unwrap();
            let n = 37usize;
            let r: Vec<u8> = (0..n).map(|i| ((i * 7) % 256) as u8).collect();
            let g: Vec<u8> = (0..n).map(|i| ((i * 13 + 5) % 256) as u8).collect();
            let b: Vec<u8> = (0..n).map(|i| ((i * 29 + 11) % 256) as u8).collect();
            let mut out = vec![0u8; n];
            h.call()
                .ro_slice("r", &r).unwrap()
                .ro_slice("g", &g).unwrap()
                .ro_slice("b", &b).unwrap()
                .rw_slice("out", &mut out).unwrap()
                .run_void().unwrap();
            for i in 0..n {
                let y = 0.299f32 * (r[i] as f32) + 0.587f32 * (g[i] as f32) + 0.114f32 * (b[i] as f32);
                let want = y.round_ties_even().clamp(0.0, 255.0) as u8;
                assert_eq!(out[i], want, "rgb_to_gray_to_u8 ({tier:?}) i={i}");
            }

            // Execute f32/u32/i32 edge values (vector + tail: n=19)
            let e512 = compile_and_verify_target(edge_f32_src, Target::Avx512, Abi::host()).unwrap();
            let e256 = compile_and_verify_target(edge_f32_src, Target::Avx2, Abi::host()).unwrap();
            let (vk2, c2) = reg.register_kasm_text_variants("f32_to_u8_edges", &[&e512.kasm_text, &e256.kasm_text]).unwrap();
            let h2 = GenericCtxHandle::new(vk2, &c2).unwrap();
            let mut xs = vec![
                -100.0f32, -0.5, 0.0, 0.9, 1.0, 42.7, 254.9, 255.0, 255.9, 999.0,
                f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 128.0, 64.5, 3.2,
                -1.0, 256.0, 12.9,
            ];
            let us: Vec<u32> = vec![0, 1, 255, 256, 1000, u32::MAX, 42, 128, 200, 300, 7, 8, 9, 10, 11, 12, 999, 0, 255];
            let mut of = vec![0u8; xs.len()];
            let mut ou = vec![0u8; xs.len()];
            let mut oi = vec![0u8; xs.len()];
            h2.call()
                .ro_slice("x", &xs).unwrap()
                .ro_slice("u", &us).unwrap()
                .rw_slice("out_f", &mut of).unwrap()
                .rw_slice("out_u", &mut ou).unwrap()
                .rw_slice("out_i", &mut oi).unwrap()
                .run_void().unwrap();
            let want_f: Vec<u8> = vec![0, 0, 0, 0, 1, 42, 254, 255, 255, 255, 0, 255, 0, 128, 64, 3, 0, 255, 12];
            for i in 0..xs.len() {
                assert_eq!(of[i], want_f[i], "f32->to_u8 ({tier:?}) i={i} x={}", xs[i]);
                assert_eq!(ou[i], us[i].min(255) as u8, "u32->to_u8 ({tier:?}) i={i}");
                if xs[i].is_finite() {
                    let wi = (xs[i] as i32).clamp(0, 255) as u8;
                    assert_eq!(oi[i], wi, "i32->to_u8 ({tier:?}) i={i}");
                }
            }
            xs.clear();

            // Execute f64 edge values (n=11 hits vector + scalar tail)
            let d512 = compile_and_verify_target(f64_src, Target::Avx512, Abi::host()).unwrap();
            let d256 = compile_and_verify_target(f64_src, Target::Avx2, Abi::host()).unwrap();
            let (vk3, c3) = reg.register_kasm_text_variants("f64_to_u8_edges", &[&d512.kasm_text, &d256.kasm_text]).unwrap();
            let h3 = GenericCtxHandle::new(vk3, &c3).unwrap();
            let xd = vec![-10.0f64, 0.0, 12.9, 255.0, 999.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 100.4, 200.9, 7.1];
            let mut od = vec![0u8; xd.len()];
            h3.call().ro_slice("x", &xd).unwrap().rw_slice("out", &mut od).unwrap().run_void().unwrap();
            let want_d: Vec<u8> = vec![0, 0, 12, 255, 255, 0, 255, 0, 100, 200, 7];
            assert_eq!(od, want_d, "f64->to_u8 ({tier:?})");
        }
    }
}
