//! `$0-API` Agent Evaluation Protocol (`kproof eval`) & optional zero-dependency local model bridge.
//!
//! Designed so frontier coding agents (`Antigravity`, `Claude Code`, `Codex CLI`) or local models
//! (`Ollama` / `LM Studio` / `--cmd` pipes) can evaluate a compact `.kasm` candidate in ONE shot:
//!   1. Parse + Encode
//!   2. Independent TCB verification (`kproof-verify`, ~0.1ms) -> exact JSON repair hints on failure
//!   3. Differential testing against safe Rust reference -> exact counterexample on logic mismatch
//!   4. 3-tier bare-metal benchmark (`Portable SSE2`, `LLVM AVX2`, `LLVM AVX-512`)
//!   5. Optional Playbook Memory recording in `kproof-store`

use kproof_encode::{
    encode_kasm, encode_kasm_text_with_map, encode_portable_kasm, format_kasm, KasmModule,
    SourceMap,
};
use crate::baselines::{
    ref_aabb_compact, ref_aabb_overlap, ref_cloth_water_exact, ref_dot_f32, ref_gather_mask,
    ref_memcpy_u8, ref_sum_u32, ref_three_pass_cloth_water_portable,
    ref_two_pass_step_and_aabb_portable, safe_ref_aabb_compact_avx2, safe_ref_aabb_compact_avx512,
    safe_ref_aabb_overlap_avx2, safe_ref_aabb_overlap_avx512, safe_ref_dot_f32_avx2,
    safe_ref_dot_f32_avx512, safe_ref_gather_mask_avx2, safe_ref_sum_u32_avx2,
    safe_ref_sum_u32_avx512, safe_ref_three_pass_cloth_water_avx2,
    safe_ref_three_pass_cloth_water_avx512, safe_ref_two_pass_step_and_aabb_avx2,
    safe_ref_two_pass_step_and_aabb_avx512,
};
use kproof_exec::{
    bench_aabb_batch, bench_aabb_compact, bench_cloth_water, bench_dot_f32, bench_fused_step_aabb,
    bench_gather_mask, bench_memcpy_raw, bench_sum_u32, host_supports_all_with_override,
    run_aabb_compact_once, run_cloth_water_once, run_fused_step_aabb_once, run_gather_mask_once,
    AabbBatchCtx, AabbCompactCtx, ClothWaterCtx, FusedStepAabbCtx, GatherMaskCtx, GuardedBuffer,
    WxCodePage,
};
use kproof_runtime::{AlignedBuf, StaggeredSoa};
use kproof_spec::{
    Abi, CandidateArtifact, Contract, CpuTierOverride, CtxFieldKind, Diagnostic, FpPolicy,
    ParamKind, RegionPerm, ReturnDecl, TerminationStatus, VerificationCertificate,
};
use kproof_store::{PlaybookEntry, VerifiedStore};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::hint::black_box;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct EvalBenchPoint {
    pub size: usize,
    pub verified_ns: f64,
    pub sse2_ns: f64,
    pub avx2_ns: Option<f64>,
    pub avx512_ns: Option<f64>,
    pub vs_sse2: f64,
    pub vs_avx2: Option<f64>,
    pub vs_avx512: Option<f64>,
    pub gib_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalReport {
    pub status: String,
    pub kernel: String,
    pub family: String,
    pub abi: Abi,
    pub encode_us: f64,
    pub verify_us: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub certificate: Option<VerificationCertificate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<Diagnostic>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_line: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
    pub diff_cases: usize,
    pub diff_passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<String>,
    pub benchmarks: Vec<EvalBenchPoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub playbook_rank: Option<usize>,
}

pub fn parse_tier_override(s: &str) -> Result<CpuTierOverride, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(CpuTierOverride::Auto),
        "scalar" => Ok(CpuTierOverride::Scalar),
        "avx2" => Ok(CpuTierOverride::Avx2),
        "avx512" | "avx-512" => Ok(CpuTierOverride::Avx512),
        other => Err(format!(
            "invalid --force-tier '{other}' (expected: auto, scalar, avx2, avx512)"
        )),
    }
}

pub fn infer_family(name: &str) -> &'static str {
    if name.starts_with("sum_u32") || name.starts_with("portable_sum_u32") {
        "sum_u32"
    } else if name.starts_with("dot_f32") {
        "dot_f32"
    } else if name.starts_with("aabb_compact") {
        "aabb_compact"
    } else if name.starts_with("aabb_overlap") {
        "aabb_overlap"
    } else if name.starts_with("fused_step_aabb") {
        "fused_step_aabb"
    } else if name.starts_with("gather_mask") {
        "gather_mask"
    } else if name.starts_with("cloth_water") {
        "cloth_water"
    } else if name.starts_with("memcpy_avx512_nt") {
        "memcpy_avx512_nt"
    } else if name.starts_with("memcpy") {
        "memcpy"
    } else if name.starts_with("const_42") {
        "const_42"
    } else if name.starts_with("add_i64") {
        "add_i64"
    } else {
        "custom"
    }
}

/// Strictly validate that a verified kernel's declared `Contract` matches the exact ABI,
/// parameter layout, region permissions/element sizes/alignments, scalar ranges, and return type
/// expected by the native CLI test/benchmark harness for `family` (`S1`).
pub fn validate_family_contract(
    family: &str,
    c: &Contract,
    max_len: u64,
    buf_align: u64,
) -> Result<(), String> {
    if c.abi != Abi::host_native() {
        return Err(format!(
            "contract ABI {:?} does not match host ABI {:?}",
            c.abi,
            Abi::host_native()
        ));
    }
    let check_ptr_region = |region_id: &str,
                            want_perm: RegionPerm,
                            want_elem: u64,
                            want_len_param: &str,
                            max_align: u64|
     -> Result<(), String> {
        let r = c
            .region(region_id)
            .ok_or_else(|| format!("missing region '{region_id}'"))?;
        if r.perm != want_perm {
            return Err(format!(
                "region '{}' perm {:?} != expected {:?}",
                r.id, r.perm, want_perm
            ));
        }
        if r.elem_size != want_elem {
            return Err(format!(
                "region '{}' elem_size {} != expected {}",
                r.id, r.elem_size, want_elem
            ));
        }
        if r.len_param != want_len_param {
            return Err(format!(
                "region '{}' len_param '{}' != expected '{}'",
                r.id, r.len_param, want_len_param
            ));
        }
        if r.align_bytes > max_align {
            return Err(format!(
                "region '{}' requires {}B alignment > harness buffer alignment {}B",
                r.id, r.align_bytes, max_align
            ));
        }
        Ok(())
    };
    let check_ctx = |expected_ptrs: &[(u64, RegionPerm, u64, u64)],
                     len_off: u64,
                     extra_len_off: Option<(u64, u64)>,
                     f32_offs: &[u64],
                     want_ret: ReturnDecl|
     -> Result<(), String> {
        if c.returns != want_ret {
            return Err(format!(
                "family '{family}' return {:?} != expected {:?}",
                c.returns, want_ret
            ));
        }
        if c.params.len() != 1 {
            return Err(format!(
                "family '{family}' expects 1 ContextStruct param, got {}",
                c.params.len()
            ));
        }
        let ParamKind::ContextStruct { fields } = &c.params[0].kind else {
            return Err(format!("family '{family}' param 0 must be ContextStruct"));
        };
        let want_count = expected_ptrs.len()
            + 1
            + usize::from(extra_len_off.is_some())
            + f32_offs.len();
        if fields.len() != want_count {
            return Err(format!(
                "family '{family}' expects {want_count} ctx fields, got {}",
                fields.len()
            ));
        }
        let len_f = fields
            .iter()
            .find(|f| f.offset == len_off)
            .ok_or_else(|| format!("family '{family}' missing length field at +{len_off}"))?;
        let CtxFieldKind::Scalar64 { min_u64, max_u64 } = len_f.kind else {
            return Err(format!("family '{family}' field at +{len_off} must be Scalar64"));
        };
        if min_u64 > 0 || max_u64 < max_len {
            return Err(format!(
                "family '{family}' len range [{min_u64}, {max_u64}] does not cover [0, {max_len}]"
            ));
        }
        let extra_len_name = if let Some((eoff, emax)) = extra_len_off {
            let ef = fields
                .iter()
                .find(|f| f.offset == eoff)
                .ok_or_else(|| format!("family '{family}' missing length field at +{eoff}"))?;
            let CtxFieldKind::Scalar64 { min_u64, max_u64 } = ef.kind else {
                return Err(format!("family '{family}' field at +{eoff} must be Scalar64"));
            };
            if min_u64 > 0 || max_u64 < emax {
                return Err(format!(
                    "family '{family}' second len range [{min_u64}, {max_u64}] does not cover [0, {emax}]"
                ));
            }
            Some(ef.name.as_str())
        } else {
            None
        };
        for &(poff, perm, esz, max_al) in expected_ptrs {
            let pf = fields
                .iter()
                .find(|f| f.offset == poff)
                .ok_or_else(|| format!("family '{family}' missing ptr field at +{poff}"))?;
            let CtxFieldKind::Ptr { region } = &pf.kind else {
                return Err(format!("family '{family}' field at +{poff} must be Ptr"));
            };
            let lp = if family == "gather_mask" && poff == 8 {
                extra_len_name.unwrap_or(len_f.name.as_str())
            } else {
                len_f.name.as_str()
            };
            check_ptr_region(region, perm, esz, lp, max_al)?;
        }
        for &foff in f32_offs {
            let ff = fields
                .iter()
                .find(|f| f.offset == foff)
                .ok_or_else(|| format!("family '{family}' missing f32 field at +{foff}"))?;
            if !matches!(ff.kind, CtxFieldKind::F32) {
                return Err(format!("family '{family}' field at +{foff} must be F32"));
            }
        }
        Ok(())
    };

    match family {
        "const_42" => {
            if !c.params.is_empty() || !c.regions.is_empty() {
                return Err("const_42 contract must take 0 params and 0 regions".into());
            }
            if c.returns != (ReturnDecl::Scalar { bits: 64 }) {
                return Err(format!("const_42 must return u64, got {:?}", c.returns));
            }
            Ok(())
        }
        "add_i64" => {
            if c.params.len() != 2 || !c.regions.is_empty() {
                return Err("add_i64 contract must take 2 scalar params and 0 regions".into());
            }
            for (i, p) in c.params.iter().enumerate() {
                if !matches!(
                    p.kind,
                    ParamKind::Scalar {
                        bits: 64,
                        min_u64: 0,
                        max_u64: u64::MAX
                    }
                ) {
                    return Err(format!("add_i64 param {i} must be unbounded u64"));
                }
            }
            if c.returns != (ReturnDecl::Scalar { bits: 64 }) {
                return Err(format!("add_i64 must return u64, got {:?}", c.returns));
            }
            Ok(())
        }
        "sum_u32" => {
            if c.params.len() != 2 || c.returns != (ReturnDecl::Scalar { bits: 64 }) {
                return Err("sum_u32 contract must take (ptr, len) and return u64".into());
            }
            let ParamKind::Ptr { region } = &c.params[0].kind else {
                return Err("sum_u32 param 0 must be Ptr".into());
            };
            let ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64,
            } = c.params[1].kind
            else {
                return Err("sum_u32 param 1 must be u64 len starting at 0".into());
            };
            if max_u64 < max_len {
                return Err(format!("sum_u32 max_u64 ({max_u64}) < test len ({max_len})"));
            }
            check_ptr_region(region, RegionPerm::ReadOnly, 4, &c.params[1].name, buf_align)
        }
        "dot_f32" => {
            if c.params.len() != 3 || c.returns != ReturnDecl::Float32 {
                return Err("dot_f32 contract must take (ptr, ptr, len) and return f32".into());
            }
            let ParamKind::Ptr { region: r0 } = &c.params[0].kind else {
                return Err("dot_f32 param 0 must be Ptr".into());
            };
            let ParamKind::Ptr { region: r1 } = &c.params[1].kind else {
                return Err("dot_f32 param 1 must be Ptr".into());
            };
            let ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64,
            } = c.params[2].kind
            else {
                return Err("dot_f32 param 2 must be u64 len starting at 0".into());
            };
            if max_u64 < max_len {
                return Err(format!("dot_f32 max_u64 ({max_u64}) < test len ({max_len})"));
            }
            check_ptr_region(r0, RegionPerm::ReadOnly, 4, &c.params[2].name, buf_align)?;
            check_ptr_region(r1, RegionPerm::ReadOnly, 4, &c.params[2].name, buf_align)
        }
        "memcpy" | "memcpy_u8" | "memcpy_avx512_nt" => {
            if c.params.len() != 3 || c.returns != (ReturnDecl::Scalar { bits: 64 }) {
                return Err(format!("{family} contract must take (dst, src, len) and return u64"));
            }
            let ParamKind::Ptr { region: r0 } = &c.params[0].kind else {
                return Err(format!("{family} param 0 must be Ptr"));
            };
            let ParamKind::Ptr { region: r1 } = &c.params[1].kind else {
                return Err(format!("{family} param 1 must be Ptr"));
            };
            let ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64,
            } = c.params[2].kind
            else {
                return Err(format!("{family} param 2 must be u64 len starting at 0"));
            };
            if max_u64 < max_len {
                return Err(format!("{family} max_u64 ({max_u64}) < test len ({max_len})"));
            }
            check_ptr_region(r0, RegionPerm::ReadWrite, 1, &c.params[2].name, buf_align)?;
            check_ptr_region(r1, RegionPerm::ReadOnly, 1, &c.params[2].name, buf_align)
        }
        "aabb_overlap" => check_ctx(
            &[
                (0, RegionPerm::ReadOnly, 4, 4),
                (8, RegionPerm::ReadOnly, 4, 4),
                (16, RegionPerm::ReadOnly, 4, 4),
                (24, RegionPerm::ReadOnly, 4, 4),
                (32, RegionPerm::ReadOnly, 4, 4),
                (40, RegionPerm::ReadOnly, 4, 4),
                (48, RegionPerm::ReadWrite, 1, 1),
            ],
            56,
            None,
            &[64, 68, 72, 76, 80, 84],
            ReturnDecl::Scalar { bits: 64 },
        ),
        "aabb_compact" => check_ctx(
            &[
                (0, RegionPerm::ReadOnly, 4, 4),
                (8, RegionPerm::ReadOnly, 4, 4),
                (16, RegionPerm::ReadOnly, 4, 4),
                (24, RegionPerm::ReadOnly, 4, 4),
                (32, RegionPerm::ReadOnly, 4, 4),
                (40, RegionPerm::ReadOnly, 4, 4),
                (48, RegionPerm::ReadOnly, 4, 4),
                (56, RegionPerm::ReadWrite, 4, 4),
            ],
            64,
            None,
            &[72, 76, 80, 84, 88, 92],
            ReturnDecl::Scalar { bits: 64 },
        ),
        "fused_step_aabb" => check_ctx(
            &[
                (0, RegionPerm::ReadWrite, 4, 4),
                (8, RegionPerm::ReadWrite, 4, 4),
                (16, RegionPerm::ReadWrite, 4, 4),
                (24, RegionPerm::ReadWrite, 4, 4),
                (32, RegionPerm::ReadWrite, 4, 4),
                (40, RegionPerm::ReadWrite, 4, 4),
                (48, RegionPerm::ReadOnly, 4, 4),
                (56, RegionPerm::ReadOnly, 4, 4),
                (64, RegionPerm::ReadOnly, 4, 4),
                (72, RegionPerm::ReadWrite, 1, 1),
            ],
            80,
            None,
            &[88, 92, 96, 100, 104, 108, 112],
            ReturnDecl::Scalar { bits: 64 },
        ),
        "gather_mask" => check_ctx(
            &[
                (0, RegionPerm::ReadOnly, 4, 4),
                (8, RegionPerm::ReadOnly, 4, 4),
            ],
            16,
            Some((24, 4096)),
            &[],
            ReturnDecl::Float32,
        ),
        "cloth_water" => check_ctx(
            &[
                (0, RegionPerm::ReadWrite, 4, 4),
                (8, RegionPerm::ReadWrite, 4, 4),
                (16, RegionPerm::ReadOnly, 4, 4),
                (24, RegionPerm::ReadOnly, 4, 4),
                (32, RegionPerm::ReadOnly, 4, 4),
                (40, RegionPerm::ReadWrite, 4, 4),
            ],
            48,
            None,
            &[56, 60, 64, 68, 72, 76, 80],
            ReturnDecl::Scalar { bits: 64 },
        ),
        other => Err(format!("unsupported kernel family '{other}'")),
    }
}

fn fp_ok(got: f32, want: f32, policy: FpPolicy) -> bool {
    match policy {
        FpPolicy::ExactBits => got.to_bits() == want.to_bits(),
        FpPolicy::MaxRelErr { rel, abs } => {
            if got.is_nan() || want.is_nan() {
                return false;
            }
            let diff = (got as f64 - want as f64).abs();
            let scale = (got as f64).abs().max((want as f64).abs());
            diff <= abs + rel * scale
        }
    }
}

fn load_source_with_text(
    path: &Path,
) -> Result<(CandidateArtifact, String, u64, Option<SourceMap>), String> {
    let raw = crate::read_regular_text_bounded(path, crate::MAX_CLI_INPUT_BYTES)?;
    let t0 = Instant::now();
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname.ends_with(".kasm") || !raw.trim_start().starts_with('{') {
        let (module, bytes, proof, smap) = encode_kasm_text_with_map(&raw, Abi::host())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            raw,
            encode_ns,
            Some(smap),
        ));
    }
    if fname.ends_with(".portable.json") {
        let (module, bytes, proof) = encode_portable_kasm(&raw, Abi::host())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        let text = format_kasm(&module);
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            text,
            encode_ns,
            None,
        ));
    }
    if let Ok(module) = serde_json::from_str::<KasmModule>(&raw) {
        let (bytes, proof) = encode_kasm(&module).map_err(|e| e.to_string())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        let text = format_kasm(&module);
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            text,
            encode_ns,
            None,
        ));
    }
    let artifact: CandidateArtifact = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse '{}': {e}", path.display()))?;
    Ok((artifact, raw, 0, None))
}

/// Run the full closed-loop evaluation (parse -> TCB verify -> diff-test -> 3-tier bench -> playbook).
#[allow(clippy::too_many_arguments)]
pub fn run_eval(
    file: &Path,
    sizes: &[usize],
    iters: usize,
    diff_cases: usize,
    tier: CpuTierOverride,
    record_playbook: bool,
    cache_dir: &Path,
) -> EvalReport {
    let (artifact, kasm_text, encode_ns, source_map) = match load_source_with_text(file) {
        Ok(v) => v,
        Err(e) => {
            return EvalReport {
                status: "PARSE_ERROR".into(),
                kernel: file.display().to_string(),
                family: "unknown".into(),
                abi: Abi::host(),
                encode_us: 0.0,
                verify_us: 0.0,
                certificate: None,
                diagnostic: None,
                source_line: None,
                source_text: None,
                parse_error: Some(e),
                diff_cases: 0,
                diff_passed: false,
                counterexample: None,
                benchmarks: vec![],
                playbook_rank: None,
            };
        }
    };

    let name = artifact.contract.name.clone();
    let family = infer_family(&name).to_string();
    let abi = artifact.contract.abi;
    let bytes = match artifact.decode_bytes() {
        Ok(b) => b,
        Err(d) => {
            return EvalReport {
                status: "REJECTED".into(),
                kernel: name,
                family,
                abi,
                encode_us: encode_ns as f64 / 1000.0,
                verify_us: 0.0,
                certificate: None,
                diagnostic: Some(d),
                source_line: None,
                source_text: None,
                parse_error: None,
                diff_cases: 0,
                diff_passed: false,
                counterexample: None,
                benchmarks: vec![],
                playbook_rank: None,
            };
        }
    };

    let t_ver = Instant::now();
    let cert = match kproof_verify::verify(&bytes, &artifact.contract, &artifact.proof_map) {
        Ok(c) => c,
        Err(diag) => {
            let loc = diag
                .byte_offset
                .and_then(|off| source_map.as_ref().and_then(|m| m.lookup(off)));
            return EvalReport {
                status: "REJECTED".into(),
                kernel: name,
                family,
                abi,
                encode_us: encode_ns as f64 / 1000.0,
                verify_us: t_ver.elapsed().as_nanos() as f64 / 1000.0,
                certificate: None,
                source_line: loc.map(|l| l.line),
                source_text: loc.map(|l| l.text.clone()),
                diagnostic: Some(diag),
                parse_error: None,
                diff_cases: 0,
                diff_passed: false,
                counterexample: None,
                benchmarks: vec![],
                playbook_rank: None,
            };
        }
    };
    let verify_us = t_ver.elapsed().as_nanos() as f64 / 1000.0;

    if cert.termination != TerminationStatus::Proven {
        return EvalReport {
            status: "REJECTED_NON_TERMINATING".into(),
            kernel: name,
            family,
            abi,
            encode_us: encode_ns as f64 / 1000.0,
            verify_us,
            certificate: Some(cert),
            diagnostic: None,
            source_line: None,
            source_text: None,
            parse_error: None,
            diff_cases: 0,
            diff_passed: false,
            counterexample: Some("kernel termination was not statically proven; refusing native execution".into()),
            benchmarks: vec![],
            playbook_rank: None,
        };
    }

    if !host_supports_all_with_override(&artifact.contract.required_features, tier) {
        return EvalReport {
            status: "VERIFIED_UNSUPPORTED_ON_TIER".into(),
            kernel: name,
            family,
            abi,
            encode_us: encode_ns as f64 / 1000.0,
            verify_us,
            certificate: Some(cert),
            diagnostic: None,
            source_line: None,
            source_text: None,
            parse_error: None,
            diff_cases: 0,
            diff_passed: false,
            counterexample: Some(format!(
                "required {:?} blocked by tier {:?}",
                artifact.contract.required_features, tier
            )),
            benchmarks: vec![],
            playbook_rank: None,
        };
    }

    if family != "custom" {
        let max_sz = sizes.iter().copied().max().unwrap_or(0).max(300) as u64;
        let eval_buf_align = if family == "memcpy" || family == "memcpy_avx512_nt" {
            64
        } else {
            4
        };
        if let Err(msg) = validate_family_contract(&family, &artifact.contract, max_sz, eval_buf_align) {
            let reason = format!("contract does not match '{family}' eval harness: {msg}");
            return EvalReport {
                status: "CONTRACT_MISMATCH".into(),
                kernel: name,
                family,
                abi,
                encode_us: encode_ns as f64 / 1000.0,
                verify_us,
                certificate: Some(cert),
                diagnostic: None,
                source_line: None,
                source_text: None,
                parse_error: None,
                diff_cases: 0,
                diff_passed: false,
                counterexample: Some(reason),
                benchmarks: vec![],
                playbook_rank: None,
            };
        }
    }

    #[allow(unsafe_code)]
    let page = match unsafe { WxCodePage::load(&bytes) } {
        Ok(p) => p,
        Err(e) => {
            return EvalReport {
                status: "LOAD_ERROR".into(),
                kernel: name,
                family,
                abi,
                encode_us: encode_ns as f64 / 1000.0,
                verify_us,
                certificate: Some(cert),
                diagnostic: None,
                source_line: None,
                source_text: None,
                parse_error: Some(e.to_string()),
                diff_cases: 0,
                diff_passed: false,
                counterexample: None,
                benchmarks: vec![],
                playbook_rank: None,
            };
        }
    };

    let is_tested_family = matches!(
        family.as_str(),
        "sum_u32"
            | "memcpy"
            | "memcpy_avx512_nt"
            | "dot_f32"
            | "aabb_overlap"
            | "fused_step_aabb"
            | "aabb_compact"
            | "gather_mask"
            | "cloth_water"
    );
    if !is_tested_family {
        return EvalReport {
            status: "VERIFIED_ONLY".into(),
            kernel: name,
            family,
            abi,
            encode_us: encode_ns as f64 / 1000.0,
            verify_us,
            certificate: Some(cert),
            diagnostic: None,
            source_line: None,
            source_text: None,
            parse_error: None,
            diff_cases: 0,
            diff_passed: false,
            counterexample: Some("no built-in differential reference harness for this kernel family".into()),
            benchmarks: vec![],
            playbook_rank: None,
        };
    }

    let fp = artifact.contract.fp_policy;
    if let Err(ce) = diff_test_family(&family, &page, abi, fp, diff_cases) {
        return EvalReport {
            status: "DIFF_MISMATCH".into(),
            kernel: name,
            family,
            abi,
            encode_us: encode_ns as f64 / 1000.0,
            verify_us,
            certificate: Some(cert),
            diagnostic: None,
            source_line: None,
            source_text: None,
            parse_error: None,
            diff_cases,
            diff_passed: false,
            counterexample: Some(ce),
            benchmarks: vec![],
            playbook_rank: None,
        };
    }

    let benchmarks = bench_family(&family, &page, abi, sizes, iters);
    let mut playbook_rank = None;
    if record_playbook {
        if let (Ok(store), Some(best_pt)) = (VerifiedStore::open(cache_dir), benchmarks.last()) {
            let _ = store.put(&artifact, &cert);
            let entry = PlaybookEntry {
                cache_key: cert.cache_key.clone(),
                kernel_name: name.clone(),
                family: family.clone(),
                host_arch: std::env::consts::ARCH.to_string(),
                abi: abi.to_string(),
                required_features: cert
                    .required_features
                    .iter()
                    .map(|f| f.to_string())
                    .collect(),
                workload_size: best_pt.size,
                verified_ns: best_pt.verified_ns,
                speedup_vs_sse2: best_pt.vs_sse2,
                speedup_vs_avx2: best_pt.vs_avx2.unwrap_or(best_pt.vs_sse2),
                speedup_vs_avx512: best_pt.vs_avx512.unwrap_or(best_pt.vs_sse2),
                kasm_text,
            };
            if let Ok(rank) = store.record_playbook(entry) {
                playbook_rank = Some(rank);
            }
        }
    }

    EvalReport {
        status: "PASS".into(),
        kernel: name,
        family,
        abi,
        encode_us: encode_ns as f64 / 1000.0,
        verify_us,
        certificate: Some(cert),
        diagnostic: None,
        source_line: None,
        source_text: None,
        parse_error: None,
        diff_cases,
        diff_passed: true,
        counterexample: None,
        benchmarks,
        playbook_rank,
    }
}

fn diff_test_family(
    family: &str,
    page: &WxCodePage,
    abi: Abi,
    fp: FpPolicy,
    cases: usize,
) -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x4444_cafe);
    let edges = [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257];
    for c in 0..cases {
        let len = if c < edges.len() {
            edges[c]
        } else {
            rng.gen_range(0..=300)
        };
        match family {
            "sum_u32" => {
                let data: Vec<u32> = (0..len).map(|_| rng.gen()).collect();
                let g = GuardedBuffer::from_u32_slice(&data, true).map_err(|e| e.to_string())?;
                #[allow(unsafe_code)]
                let (got, _) = unsafe { bench_sum_u32(page, abi, &g, len, 1) };
                let want = ref_sum_u32(&data);
                if got != want {
                    return Err(format!("sum_u32(len={len}): got {got}, want {want}"));
                }
            }
            "dot_f32" => {
                let a: Vec<f32> = (0..len).map(|_| rng.gen_range(-4.0f32..4.0)).collect();
                let b: Vec<f32> = (0..len).map(|_| rng.gen_range(-4.0f32..4.0)).collect();
                let ga = GuardedBuffer::from_f32_slice(&a, true).map_err(|e| e.to_string())?;
                let gb = GuardedBuffer::from_f32_slice(&b, true).map_err(|e| e.to_string())?;
                #[allow(unsafe_code)]
                let (got, _) = unsafe { bench_dot_f32(page, abi, &ga, &gb, len, 1) };
                let want = ref_dot_f32(&a, &b);
                if !fp_ok(got, want, fp) {
                    return Err(format!("dot_f32(len={len}): got {got}, want {want}"));
                }
            }
            "aabb_compact" => {
                let mut min_x = Vec::with_capacity(len);
                let mut min_y = Vec::with_capacity(len);
                let mut min_z = Vec::with_capacity(len);
                let mut max_x = Vec::with_capacity(len);
                let mut max_y = Vec::with_capacity(len);
                let mut max_z = Vec::with_capacity(len);
                let mut ids = Vec::with_capacity(len);
                for i in 0..len {
                    let x = rng.gen_range(-80.0f32..80.0);
                    let y = rng.gen_range(-80.0f32..80.0);
                    let z = rng.gen_range(-80.0f32..80.0);
                    min_x.push(x);
                    max_x.push(x + rng.gen_range(0.5f32..15.0));
                    min_y.push(y);
                    max_y.push(y + rng.gen_range(0.5f32..15.0));
                    min_z.push(z);
                    max_z.push(z + rng.gen_range(0.5f32..15.0));
                    ids.push(1000 + i as u32);
                }
                let q = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let mut want_ids = vec![0u32; len];
                let want_cnt = ref_aabb_compact(
                    &min_x, &min_y, &min_z, &max_x, &max_y, &max_z, &ids, &mut want_ids, q,
                ) as usize;
                let mut got_ids = vec![0u32; len];
                let ctx = AabbCompactCtx {
                    min_x: min_x.as_ptr(),
                    min_y: min_y.as_ptr(),
                    min_z: min_z.as_ptr(),
                    max_x: max_x.as_ptr(),
                    max_y: max_y.as_ptr(),
                    max_z: max_z.as_ptr(),
                    entity_ids: ids.as_ptr(),
                    out_ids: got_ids.as_mut_ptr(),
                    len: len as u64,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let got_cnt = unsafe { run_aabb_compact_once(page, abi, &ctx) } as usize;
                if got_cnt > len || got_cnt != want_cnt || got_ids[..got_cnt] != want_ids[..want_cnt] {
                    return Err(format!(
                        "aabb_compact(len={len}): count got {got_cnt} want {want_cnt}"
                    ));
                }
            }
            "gather_mask" => {
                let table_len = if c == 0 {
                    0
                } else {
                    1usize << rng.gen_range(0..=9)
                };
                let indices: Vec<u32> = (0..len).map(|_| rng.gen()).collect();
                let table: Vec<f32> = (0..table_len).map(|_| rng.gen_range(-5.0f32..5.0)).collect();
                let ctx = GatherMaskCtx {
                    indices: indices.as_ptr(),
                    table: table.as_ptr(),
                    idx_len: len as u64,
                    table_len: table_len as u64,
                };
                #[allow(unsafe_code)]
                let got = unsafe { run_gather_mask_once(page, abi, &ctx) };
                let want = ref_gather_mask(&indices, &table);
                if !fp_ok(got, want, fp) {
                    return Err(format!(
                        "gather_mask(len={len}, table={table_len}): got {got}, want {want}"
                    ));
                }
            }
            "memcpy" | "memcpy_avx512_nt" => {
                let src_data: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
                let src = AlignedBuf::from_slice(&src_data);
                let mut dst = AlignedBuf::<u8>::zeroed(len);
                #[allow(unsafe_code)]
                let (ret, _) = unsafe { bench_memcpy_raw(page, abi, dst.as_mut_ptr(), src.as_ptr(), len, 1) };
                if ret != len as u64 || dst.as_slice() != src.as_slice() {
                    return Err(format!("memcpy(len={len}): ret={ret} or byte mismatch"));
                }
            }
            "cloth_water" => {
                let pos_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-2.0f32..3.0)).collect();
                let vel_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
                let water_h: Vec<f32> = (0..len).map(|_| rng.gen_range(0.0f32..1.5)).collect();
                let terrain_h: Vec<f32> = (0..len).map(|_| rng.gen_range(-3.0f32..-0.5)).collect();
                let vert_ids: Vec<u32> = (0..len).map(|i| 5000 + i as u32).collect();
                let (g_dt, dt, buoy, drag, thresh) = (-0.15696f32, 0.016f32, 0.25f32, 0.12f32, 0.05f32);

                let mut r_pos = pos_y.clone();
                let mut r_vel = vel_y.clone();
                let mut r_splash = vec![0u32; len];
                let want_cnt = ref_cloth_water_exact(
                    &mut r_pos,
                    &mut r_vel,
                    &water_h,
                    &terrain_h,
                    &vert_ids,
                    &mut r_splash,
                    g_dt,
                    dt,
                    buoy,
                    drag,
                    thresh,
                ) as usize;

                let mut v_pos = pos_y;
                let mut v_vel = vel_y;
                let mut v_splash = vec![0u32; len];
                let ctx = ClothWaterCtx {
                    pos_y: v_pos.as_mut_ptr(),
                    vel_y: v_vel.as_mut_ptr(),
                    water_h: water_h.as_ptr(),
                    terrain_h: terrain_h.as_ptr(),
                    vert_ids: vert_ids.as_ptr(),
                    out_splash_ids: v_splash.as_mut_ptr(),
                    len: len as u64,
                    gravity_dt: g_dt,
                    dt,
                    buoyancy_dt: buoy,
                    drag_k: drag,
                    zero_f: 0.0,
                    one_f: 1.0,
                    splash_thresh: thresh,
                };
                #[allow(unsafe_code)]
                let got_cnt = unsafe { run_cloth_water_once(page, abi, &ctx) } as usize;
                if got_cnt > len || got_cnt != want_cnt || v_splash[..got_cnt] != r_splash[..want_cnt] {
                    return Err(format!(
                        "cloth_water(len={len}): splash count got {got_cnt} want {want_cnt}"
                    ));
                }
                for i in 0..len {
                    if !fp_ok(v_pos[i], r_pos[i], fp) || !fp_ok(v_vel[i], r_vel[i], fp) {
                        return Err(format!(
                            "cloth_water(len={len}) idx {i}: pos got {} want {}, vel got {} want {}",
                            v_pos[i], r_pos[i], v_vel[i], r_vel[i]
                        ));
                    }
                }
            }
            "aabb_overlap" => {
                let min_x: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let min_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let min_z: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let max_x: Vec<f32> = min_x.iter().map(|&x| x + 5.0).collect();
                let max_y: Vec<f32> = min_y.iter().map(|&y| y + 5.0).collect();
                let max_z: Vec<f32> = min_z.iter().map(|&z| z + 5.0).collect();
                let q = [-20.0f32, -20.0, -20.0, 20.0, 20.0, 20.0];
                let mut r_hits = vec![0u8; len];
                let want = ref_aabb_overlap(&min_x, &min_y, &min_z, &max_x, &max_y, &max_z, &mut r_hits, q);
                let mut g_hits = vec![0u8; len];
                let ctx = AabbBatchCtx {
                    min_x: min_x.as_ptr(),
                    min_y: min_y.as_ptr(),
                    min_z: min_z.as_ptr(),
                    max_x: max_x.as_ptr(),
                    max_y: max_y.as_ptr(),
                    max_z: max_z.as_ptr(),
                    out_hits: g_hits.as_mut_ptr(),
                    len: len as u64,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let (got, _) = unsafe { bench_aabb_batch(page, abi, &ctx, 1) };
                if got != want || g_hits != r_hits {
                    return Err(format!("aabb_overlap(len={len}): got {got}, want {want}"));
                }
            }
            "fused_step_aabb" => {
                let mut min_x: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let mut v_min_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let mut v_min_z: Vec<f32> = (0..len).map(|_| rng.gen_range(-50.0f32..50.0)).collect();
                let mut max_x: Vec<f32> = min_x.iter().map(|&x| x + 5.0).collect();
                let mut v_max_y: Vec<f32> = v_min_y.iter().map(|&y| y + 5.0).collect();
                let mut v_max_z: Vec<f32> = v_min_z.iter().map(|&z| z + 5.0).collect();
                let vx: Vec<f32> = (0..len).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let vy: Vec<f32> = (0..len).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let vz: Vec<f32> = (0..len).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let mut r_min_x = min_x.clone();
                let mut r_min_y = v_min_y.clone();
                let mut r_min_z = v_min_z.clone();
                let mut r_max_x = max_x.clone();
                let mut r_max_y = v_max_y.clone();
                let mut r_max_z = v_max_z.clone();
                let mut r_hits = vec![0u8; len];
                let q = [-20.0f32, -20.0, -20.0, 20.0, 20.0, 20.0];
                let want = ref_two_pass_step_and_aabb_portable(
                    &mut r_min_x, &mut r_min_y, &mut r_min_z, &mut r_max_x, &mut r_max_y, &mut r_max_z,
                    &vx, &vy, &vz, &mut r_hits, 0.016, q,
                );
                let mut v_hits = vec![0u8; len];
                let ctx = FusedStepAabbCtx {
                    min_x: min_x.as_mut_ptr(),
                    min_y: v_min_y.as_mut_ptr(),
                    min_z: v_min_z.as_mut_ptr(),
                    max_x: max_x.as_mut_ptr(),
                    max_y: v_max_y.as_mut_ptr(),
                    max_z: v_max_z.as_mut_ptr(),
                    vx: vx.as_ptr(),
                    vy: vy.as_ptr(),
                    vz: vz.as_ptr(),
                    out_hits: v_hits.as_mut_ptr(),
                    len: len as u64,
                    dt: 0.016,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let got = unsafe { run_fused_step_aabb_once(page, abi, &ctx) };
                if got != want || v_hits != r_hits {
                    return Err(format!("fused_step_aabb(len={len}): got {got}, want {want}"));
                }
            }
            _ => break,
        }
    }
    Ok(())
}

fn bench_family(
    family: &str,
    page: &WxCodePage,
    abi: Abi,
    sizes: &[usize],
    iters: usize,
) -> Vec<EvalBenchPoint> {
    let mut rng = StdRng::seed_from_u64(0x9999_beef);
    let mut out = Vec::new();
    const MAX_EVAL_BENCH_ELEMS: usize = 33_554_432;
    let eff_iters = iters.max(1);
    for &sz in sizes {
        if sz > MAX_EVAL_BENCH_ELEMS {
            continue;
        }
        let reps = if sz <= 1024 {
            eff_iters * 120
        } else if sz <= 65536 {
            eff_iters * 12
        } else {
            eff_iters.max(10)
        };
        match family {
            "sum_u32" => {
                let data: Vec<u32> = (0..sz).map(|_| rng.gen::<u32>() & 0xFFFF).collect();
                let g = GuardedBuffer::from_u32_slice(&data, true).expect("g");
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_sum_u32(page, abi, &g, sz, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_sum_u32(black_box(&data)));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_sum_u32_avx2(black_box(&data)));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_sum_u32_avx512(black_box(&data)));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 4) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            "dot_f32" => {
                let a: Vec<f32> = (0..sz).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let b: Vec<f32> = (0..sz).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let ga = GuardedBuffer::from_f32_slice(&a, true).expect("ga");
                let gb = GuardedBuffer::from_f32_slice(&b, true).expect("gb");
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_dot_f32(page, abi, &ga, &gb, sz, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_dot_f32(black_box(&a), black_box(&b)));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_dot_f32_avx2(black_box(&a), black_box(&b)));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_dot_f32_avx512(black_box(&a), black_box(&b)));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 8) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            "aabb_compact" => {
                let mut slab = StaggeredSoa::<f32, 6>::zeroed(sz);
                for i in 0..sz {
                    let x = rng.gen_range(-100.0f32..100.0);
                    let y = rng.gen_range(-100.0f32..100.0);
                    let z = rng.gen_range(-100.0f32..100.0);
                    slab.col_mut(0)[i] = x;
                    slab.col_mut(1)[i] = y;
                    slab.col_mut(2)[i] = z;
                    slab.col_mut(3)[i] = x + rng.gen_range(1.0f32..15.0);
                    slab.col_mut(4)[i] = y + rng.gen_range(1.0f32..15.0);
                    slab.col_mut(5)[i] = z + rng.gen_range(1.0f32..15.0);
                }
                let ids: Vec<u32> = (0..sz as u32).collect();
                let mut out_ids = vec![0u32; sz];
                let q = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let [c0, c1, c2, c3, c4, c5] = slab.cols();
                let ctx = AabbCompactCtx {
                    min_x: c0.as_ptr(),
                    min_y: c1.as_ptr(),
                    min_z: c2.as_ptr(),
                    max_x: c3.as_ptr(),
                    max_y: c4.as_ptr(),
                    max_z: c5.as_ptr(),
                    entity_ids: ids.as_ptr(),
                    out_ids: out_ids.as_mut_ptr(),
                    len: sz as u64,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_aabb_compact(page, abi, &ctx, reps) };
                let mut ref_out = vec![0u32; sz];
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_aabb_compact(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, q));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_aabb_compact_avx2(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, q));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_aabb_compact_avx512(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, q));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 28) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            "gather_mask" => {
                let table_len = 4096usize;
                let indices: Vec<u32> = (0..sz).map(|_| rng.gen()).collect();
                let table: Vec<f32> = (0..table_len).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let ctx = GatherMaskCtx {
                    indices: indices.as_ptr(),
                    table: table.as_ptr(),
                    idx_len: sz as u64,
                    table_len: table_len as u64,
                };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_gather_mask(page, abi, &ctx, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_gather_mask(black_box(&indices), black_box(&table)));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_gather_mask_avx2(black_box(&indices), black_box(&table)));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 8) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: None,
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: None,
                    gib_s,
                });
            }
            "memcpy" | "memcpy_avx512_nt" => {
                let src_data: Vec<u8> = (0..sz).map(|_| rng.gen()).collect();
                let src = AlignedBuf::from_slice(&src_data);
                let mut dst = AlignedBuf::<u8>::zeroed(sz);
                let mut ref_dst = AlignedBuf::<u8>::zeroed(sz);
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_memcpy_raw(page, abi, dst.as_mut_ptr(), src.as_ptr(), sz, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_memcpy_u8(
                        black_box(ref_dst.as_mut_slice()),
                        black_box(src.as_slice()),
                    ));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = (sz as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: None,
                    avx512_ns: None,
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: None,
                    vs_avx512: None,
                    gib_s,
                });
            }
            "cloth_water" => {
                let mut slab = StaggeredSoa::<f32, 4>::zeroed(sz);
                for i in 0..sz {
                    slab.col_mut(0)[i] = rng.gen_range(-0.5f32..2.0);
                    slab.col_mut(1)[i] = rng.gen_range(-1.0f32..1.0);
                    slab.col_mut(2)[i] = rng.gen_range(0.0f32..1.0);
                    slab.col_mut(3)[i] = -1.5;
                }
                let vert_ids: Vec<u32> = (0..sz as u32).collect();
                let mut splash = vec![0u32; sz];
                let (g_dt, dt, buoy, drag, thresh) = (-0.01f32, 0.001f32, 0.02f32, 0.01f32, 0.25f32);
                let [pos_y, vel_y, water_h, terrain_h] = slab.cols_mut();
                let ctx = ClothWaterCtx {
                    pos_y: pos_y.as_mut_ptr(),
                    vel_y: vel_y.as_mut_ptr(),
                    water_h: water_h.as_ptr(),
                    terrain_h: terrain_h.as_ptr(),
                    vert_ids: vert_ids.as_ptr(),
                    out_splash_ids: splash.as_mut_ptr(),
                    len: sz as u64,
                    gravity_dt: g_dt,
                    dt,
                    buoyancy_dt: buoy,
                    drag_k: drag,
                    zero_f: 0.0,
                    one_f: 1.0,
                    splash_thresh: thresh,
                };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_cloth_water(page, abi, &ctx, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_three_pass_cloth_water_portable(
                        pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy,
                        drag, thresh,
                    ));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_three_pass_cloth_water_avx2(
                        pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy,
                        drag, thresh,
                    ));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_three_pass_cloth_water_avx512(
                        pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy,
                        drag, thresh,
                    ));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 32) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            "aabb_overlap" => {
                let mut slab = StaggeredSoa::<f32, 6>::zeroed(sz);
                for i in 0..sz {
                    let x = rng.gen_range(-100.0f32..100.0);
                    slab.col_mut(0)[i] = x;
                    slab.col_mut(1)[i] = x;
                    slab.col_mut(2)[i] = x;
                    slab.col_mut(3)[i] = x + 5.0;
                    slab.col_mut(4)[i] = x + 5.0;
                    slab.col_mut(5)[i] = x + 5.0;
                }
                let mut hits = vec![0u8; sz];
                let q = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let [c0, c1, c2, c3, c4, c5] = slab.cols();
                let ctx = AabbBatchCtx {
                    min_x: c0.as_ptr(),
                    min_y: c1.as_ptr(),
                    min_z: c2.as_ptr(),
                    max_x: c3.as_ptr(),
                    max_y: c4.as_ptr(),
                    max_z: c5.as_ptr(),
                    out_hits: hits.as_mut_ptr(),
                    len: sz as u64,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_aabb_batch(page, abi, &ctx, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_aabb_overlap(c0, c1, c2, c3, c4, c5, &mut hits, q));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_aabb_overlap_avx2(c0, c1, c2, c3, c4, c5, &mut hits, q));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_aabb_overlap_avx512(c0, c1, c2, c3, c4, c5, &mut hits, q));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 25) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            "fused_step_aabb" => {
                let mut slab = StaggeredSoa::<f32, 9>::zeroed(sz);
                for i in 0..sz {
                    let x = rng.gen_range(-100.0f32..100.0);
                    let y = rng.gen_range(-100.0f32..100.0);
                    let z = rng.gen_range(-100.0f32..100.0);
                    slab.col_mut(0)[i] = x;
                    slab.col_mut(1)[i] = y;
                    slab.col_mut(2)[i] = z;
                    slab.col_mut(3)[i] = x + 5.0;
                    slab.col_mut(4)[i] = y + 5.0;
                    slab.col_mut(5)[i] = z + 5.0;
                    slab.col_mut(6)[i] = 0.5;
                    slab.col_mut(7)[i] = -0.25;
                    slab.col_mut(8)[i] = 0.1;
                }
                let mut hits = vec![0u8; sz];
                let q = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let dt = 0.001f32;
                let [c0, c1, c2, c3, c4, c5, c6, c7, c8] = slab.cols_mut();
                let ctx = FusedStepAabbCtx {
                    min_x: c0.as_mut_ptr(),
                    min_y: c1.as_mut_ptr(),
                    min_z: c2.as_mut_ptr(),
                    max_x: c3.as_mut_ptr(),
                    max_y: c4.as_mut_ptr(),
                    max_z: c5.as_mut_ptr(),
                    vx: c6.as_ptr(),
                    vy: c7.as_ptr(),
                    vz: c8.as_ptr(),
                    out_hits: hits.as_mut_ptr(),
                    len: sz as u64,
                    dt,
                    q_min_x: q[0],
                    q_min_y: q[1],
                    q_min_z: q[2],
                    q_max_x: q[3],
                    q_max_y: q[4],
                    q_max_z: q[5],
                };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_fused_step_aabb(page, abi, &ctx, reps) };
                let t = Instant::now();
                for _ in 0..reps {
                    black_box(ref_two_pass_step_and_aabb_portable(
                        c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, q,
                    ));
                }
                let p_ns = t.elapsed().as_nanos() as f64 / reps as f64;
                let t2 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_two_pass_step_and_aabb_avx2(
                        c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, q,
                    ));
                }
                let a2 = t2.elapsed().as_nanos() as f64 / reps as f64;
                let t5 = Instant::now();
                for _ in 0..reps {
                    black_box(safe_ref_two_pass_cloth_or_aabb_512(
                        c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, q,
                    ));
                }
                let a5 = t5.elapsed().as_nanos() as f64 / reps as f64;
                let gib_s = ((sz * 61) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                out.push(EvalBenchPoint {
                    size: sz,
                    verified_ns: v_ns,
                    sse2_ns: p_ns,
                    avx2_ns: Some(a2),
                    avx512_ns: Some(a5),
                    vs_sse2: p_ns / v_ns,
                    vs_avx2: Some(a2 / v_ns),
                    vs_avx512: Some(a5 / v_ns),
                    gib_s,
                });
            }
            _ => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn safe_ref_two_pass_cloth_or_aabb_512(
    c0: &mut [f32],
    c1: &mut [f32],
    c2: &mut [f32],
    c3: &mut [f32],
    c4: &mut [f32],
    c5: &mut [f32],
    c6: &[f32],
    c7: &[f32],
    c8: &[f32],
    hits: &mut [u8],
    dt: f32,
    q: [f32; 6],
) -> u64 {
    safe_ref_two_pass_step_and_aabb_avx512(c0, c1, c2, c3, c4, c5, c6, c7, c8, hits, dt, q)
}

/// Split a command string supporting single/double quoted arguments (e.g. paths with spaces).
fn split_cmd_args(cmd_line: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd_line.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if c == '\\' && q == '"' {
                    if let Some(&next) = chars.peek() {
                        if next == '"' || next == '\\' {
                            cur.push(chars.next().unwrap());
                        } else {
                            cur.push(c);
                        }
                    } else {
                        cur.push(c);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => {
                if c == '\'' || c == '"' {
                    quote = Some(c);
                    in_token = true;
                } else if c.is_whitespace() {
                    if in_token {
                        args.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else {
                    cur.push(c);
                    in_token = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in --cmd string".into());
    }
    if in_token {
        args.push(cur);
    }
    Ok(args)
}

/// Zero-dependency CLI subprocess provider (`--cmd "..."`): pipes prompt to stdin, returns stdout
/// with bounded output (16 MiB), concurrent pipe draining (zero deadlock), and 120s timeout.
pub fn query_external_cmd(cmd_line: &str, prompt: &str) -> Result<String, String> {
    const MAX_CMD_OUT_BYTES: usize = 16 * 1024 * 1024;
    const CMD_TIMEOUT: Duration = Duration::from_secs(120);

    let tokens = split_cmd_args(cmd_line)?;
    let Some((bin, args)) = tokens.split_first() else {
        return Err("empty --cmd string".to_string());
    };
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn '{bin}': {e}"))?;

    let mut stdin_pipe = child.stdin.take();
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let prompt_bytes = prompt.as_bytes().to_vec();
    let stdin_thread = std::thread::spawn(move || {
        if let Some(mut s) = stdin_pipe.take() {
            let _ = s.write_all(&prompt_bytes);
        }
    });
    let (out_tx, out_rx) = std::sync::mpsc::sync_channel::<(Vec<u8>, bool)>(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut overflow = false;
        if let Some(r) = stdout_pipe {
            let _ = r.take(MAX_CMD_OUT_BYTES as u64 + 1).read_to_end(&mut buf);
            if buf.len() > MAX_CMD_OUT_BYTES {
                overflow = true;
                buf.truncate(MAX_CMD_OUT_BYTES);
            }
        }
        let _ = out_tx.send((buf, overflow));
    });
    let (err_tx, err_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(r) = stderr_pipe {
            let _ = r.take(1024 * 1024).read_to_end(&mut buf);
        }
        let _ = err_tx.send(buf);
    });

    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() > CMD_TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("'{bin}' timed out after {}s", CMD_TIMEOUT.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("failed waiting for '{bin}': {e}"));
            }
        }
    };
    let _ = stdin_thread.join();
    let (stdout_bytes, stdout_overflow) = out_rx
        .recv_timeout(Duration::from_secs(2))
        .map_err(|_| format!("'{bin}' stdout pipe did not close after exit"))?;
    let stderr_bytes = err_rx
        .recv_timeout(Duration::from_millis(500))
        .unwrap_or_default();
    if !status.success() {
        return Err(format!(
            "'{bin}' exited {:?}: {}",
            status.code(),
            String::from_utf8_lossy(&stderr_bytes).trim()
        ));
    }
    if stdout_overflow {
        return Err(format!(
            "'{bin}' stdout exceeded {} byte limit",
            MAX_CMD_OUT_BYTES
        ));
    }
    Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_http_chunked_bytes(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut rest = raw;
    let mut saw_terminator = false;
    while let Some(crlf_pos) = find_bytes(rest, b"\r\n") {
        let sz_line = std::str::from_utf8(&rest[..crlf_pos])
            .map_err(|_| "non-UTF-8 HTTP chunk size header".to_string())?;
        let sz_hex = sz_line.split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(sz_hex, 16)
            .map_err(|_| format!("malformed HTTP chunk size '{sz_hex}'"))?;
        let after_sz = &rest[crlf_pos + 2..];
        if sz == 0 {
            saw_terminator = true;
            break;
        }
        if after_sz.len() < sz {
            return Err("truncated HTTP chunked response from local model server".into());
        }
        out.extend_from_slice(&after_sz[..sz]);
        let tail = &after_sz[sz..];
        if !tail.starts_with(b"\r\n") {
            return Err("malformed HTTP chunk delimiter (missing CRLF)".into());
        }
        rest = &tail[2..];
    }
    if !saw_terminator {
        return Err("truncated HTTP chunked response (missing 0-length terminator chunk)".into());
    }
    Ok(out)
}

/// Strip optional `<think>...</think>` blocks and outer Markdown code fences from a model response.
pub fn strip_markdown_code_fences(raw: &str) -> String {
    let mut s = raw.trim();
    // Drop leading reasoning blocks emitted inline by some thinking models.
    while let Some(start) = s.find("<think>") {
        if let Some(rel_end) = s[start + 7..].find("</think>") {
            let after = &s[start + 7 + rel_end + 8..];
            if start == 0 {
                s = after.trim();
            } else {
                break;
            }
        } else {
            break;
        }
    }
    // Extract inner body if the response is wrapped in ```[lang]\n...\n```.
    if let Some(rest) = s.strip_prefix("```") {
        let body = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        let trimmed = body.trim_end();
        if let Some(inner) = trimmed.strip_suffix("```") {
            return inner.trim().to_string();
        }
        return trimmed.to_string();
    }
    s.to_string()
}

/// Minimal zero-dependency local OpenAI-compatible HTTP/1.1 client (works with Ollama `127.0.0.1:11434`
/// or LM Studio `127.0.0.1:1234` without pulling heavy HTTP/async crates into `kproof`).
/// Enforces loopback-only resolution (anti-SSRF), connect/write/wall-clock deadlines, HTTP 2xx check,
/// and raw-byte RFC 9112 chunked decoding (zero multi-byte UTF-8 boundary panics).
pub fn query_local_ollama(host_port: &str, model: &str, prompt: &str) -> Result<String, String> {
    const MAX_HTTP_BYTES: usize = 16 * 1024 * 1024;
    const TOTAL_DEADLINE: Duration = Duration::from_secs(120);

    if host_port.contains('\r') || host_port.contains('\n') || host_port.chars().any(char::is_whitespace) {
        return Err("invalid host_port: must not contain whitespace or CR/LF".into());
    }
    let allow_remote = std::env::var("KPROOF_ALLOW_REMOTE_OLLAMA")
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
        .unwrap_or(false);
    let addrs: Vec<std::net::SocketAddr> = host_port
        .to_socket_addrs()
        .map_err(|e| format!("failed to resolve local model server '{host_port}': {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("could not resolve '{host_port}'"));
    }
    if !allow_remote && addrs.iter().any(|a| !a.ip().is_loopback()) {
        return Err(format!(
            "refusing non-loopback --ollama-host '{host_port}' (set KPROOF_ALLOW_REMOTE_OLLAMA=1 to opt in)"
        ));
    }

    let deadline = Instant::now() + TOTAL_DEADLINE;
    let mut last_err = String::new();
    let mut stream_opt = None;
    for addr in &addrs {
        match TcpStream::connect_timeout(addr, Duration::from_secs(5)) {
            Ok(s) => {
                stream_opt = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let mut stream = stream_opt.ok_or_else(|| {
        format!("failed to connect to local model server at {host_port}: {last_err}")
    })?;
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));

    let body = serde_json::json!({
        "model": model,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": false},
        "messages": [
            {"role": "system", "content": "Output ONLY valid compact .kasm kernel text without markdown fences."},
            {"role": "user", "content": prompt}
        ]
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.0\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;

    let mut raw_resp: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if Instant::now() >= deadline {
            return Err(format!(
                "local model server '{host_port}' exceeded {}s overall deadline",
                TOTAL_DEADLINE.as_secs()
            ));
        }
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if raw_resp.len().saturating_add(n) > MAX_HTTP_BYTES {
                    return Err(format!(
                        "HTTP response exceeded {MAX_HTTP_BYTES} byte safety limit"
                    ));
                }
                raw_resp.extend_from_slice(&chunk[..n]);
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "local model server '{host_port}' timed out after {}s",
                        TOTAL_DEADLINE.as_secs()
                    ));
                }
                continue;
            }
            Err(e) => return Err(format!("HTTP read failed: {e}")),
        }
    }

    let hdr_end = find_bytes(&raw_resp, b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from local model server".to_string())?;
    let headers = std::str::from_utf8(&raw_resp[..hdr_end])
        .map_err(|_| "non-UTF-8 HTTP response headers from local model server".to_string())?;
    let status_line = headers.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status line: '{status_line}'"))?;
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "local model server returned HTTP {status_code} ({status_line})"
        ));
    }
    let raw_body_bytes = &raw_resp[hdr_end + 4..];
    let is_chunked = headers.lines().any(|l| {
        let lower = l.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let decoded_bytes = if is_chunked {
        decode_http_chunked_bytes(raw_body_bytes)?
    } else {
        raw_body_bytes.to_vec()
    };
    let decoded_body = String::from_utf8(decoded_bytes)
        .map_err(|e| format!("HTTP response body is not valid UTF-8: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&decoded_body)
        .map_err(|e| format!("invalid JSON from model: {e}"))?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(strip_markdown_code_fences)
        .ok_or_else(|| format!("unexpected model response schema: {decoded_body}"))
}
