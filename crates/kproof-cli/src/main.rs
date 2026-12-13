#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod baselines;
mod bindgen;
mod devtools;
mod eval;
mod optimize;

use crate::baselines::{
    ref_aabb_compact, ref_aabb_overlap, ref_add_i64, ref_cloth_water_exact, ref_const_42,
    ref_dot_f32, ref_gather_mask, ref_memcpy_u8, ref_sum_u32,
    ref_three_pass_cloth_water_portable, ref_two_pass_step_and_aabb_portable,
    safe_ref_aabb_compact_avx2, safe_ref_aabb_compact_avx512, safe_ref_gather_mask_avx2,
    safe_ref_three_pass_cloth_water_avx2, safe_ref_three_pass_cloth_water_avx512,
    safe_ref_two_pass_step_and_aabb_avx2, safe_ref_two_pass_step_and_aabb_avx512,
};
use clap::{Parser, Subcommand};
use kproof_encode::{
    encode_kasm, encode_kasm_text_with_map, encode_portable_kasm, KasmModule, SourceMap,
};
use kproof_exec::{
    bench_aabb_batch, bench_aabb_compact, bench_cloth_water, bench_const0, bench_dot_f32,
    bench_fused_step_aabb, bench_gather_mask, bench_memcpy_raw, bench_memcpy_u8, bench_scalar2,
    bench_sum_u32, execute_direct_aligned, execute_in_worker, host_supports_all,
    run_aabb_compact_once,
    run_cloth_water_once, run_fused_step_aabb_once, run_gather_mask_once, AabbBatchCtx,
    AabbCompactCtx, ClothWaterCtx, FusedStepAabbCtx, GatherMaskCtx, GuardedBuffer, WorkerCall,
    WorkerRequest, WxCodePage,
};
use kproof_runtime::{AlignedBuf, StaggeredSoa};
use kproof_spec::{
    Abi, CandidateArtifact, CpuFeature, EquivalenceStatus, FpPolicy, VerificationCertificate,
};
use kproof_store::VerifiedStore;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::hint::black_box;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "kproof",
    version,
    about = "Domain-Agnostic Verified Native-Code Kernel Engine & Developer Toolkit"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Encode (`.kasm` text or JSON) and verify raw machine bytes against contract + ProofMap.
    Verify {
        file: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        disasm: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// Verify, cache, and differentially test a kernel against safe Rust references.
    Run {
        file: PathBuf,
        #[arg(long, default_value_t = 200)]
        cases: usize,
        #[arg(long, default_value_t = 0x5151_cafe)]
        seed: u64,
        #[arg(long)]
        worker: bool,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// Benchmark verified kernels head-to-head against 3-tier `rustc --release` baselines.
    Bench {
        files: Vec<PathBuf>,
        #[arg(long, default_value = "64,1024,65536,1048576")]
        sizes: String,
        #[arg(long, default_value_t = 50)]
        iters: usize,
        /// Use 64-byte-staggered `StaggeredSoa` slabs (eliminates 4K aliasing at 65,536).
        #[arg(long)]
        slab: bool,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// Closed-loop automated verifier-guided repair, variant search, and optional local model hooks.
    Optimize {
        /// Run the 4-fault automated diagnostic-guided repair demo.
        #[arg(long)]
        demo_repair: bool,
        /// Run automated candidate synthesis, verification, and bare-metal race (`sum_u32_avx2` or `sum_u32_avx512`).
        #[arg(long)]
        target: Option<String>,
        #[arg(long, default_value_t = 65536)]
        size: usize,
        #[arg(long, default_value_t = 60)]
        iters: usize,
        /// Optional external CLI command pipe (receives prompt on stdin, returns `.kasm` on stdout).
        #[arg(long)]
        cmd: Option<String>,
        /// Optional local Ollama/LM-Studio model name (e.g. `qwen2.5-coder:14b`) queried on `127.0.0.1:11434`.
        #[arg(long)]
        ollama: Option<String>,
        #[arg(long, default_value = "127.0.0.1:11434")]
        ollama_host: String,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// `$0-API` single-shot agent evaluation: parse -> verify -> diff-test -> 3-tier bench -> Playbook Memory.
    Eval {
        file: PathBuf,
        #[arg(long, default_value = "1024,65536")]
        sizes: String,
        #[arg(long, default_value_t = 40)]
        iters: usize,
        #[arg(long, default_value_t = 120)]
        cases: usize,
        /// Cap host CPU tier (`auto`, `scalar`, `avx2`, `avx512`) to test fallback dispatch.
        #[arg(long, default_value = "auto")]
        force_tier: String,
        /// Record winning verified telemetry & compact `.kasm` into Playbook Memory.
        #[arg(long)]
        record_playbook: bool,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// Generate verified zero-copy C11/C++20 header binding (`--lang c`) + `.bin` artifact.
    Bindgen {
        file: PathBuf,
        #[arg(long, default_value = "c")]
        lang: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect recorded Playbook Memory winners for this CPU (used by agents & `kproof optimize`).
    Playbook {
        #[arg(long)]
        family: Option<String>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = ".kproof-cache")]
        cache_dir: PathBuf,
    },
    /// Scaffold a ready-to-run `kproof` project (`rust`, `python`, or `c`) with verified starter kernels.
    Init {
        dir: PathBuf,
        #[arg(long, default_value = "python")]
        lang: String,
        /// Starter kernel template (`elementwise`, `reduction`, `stencil`, `compact`).
        #[arg(long, default_value = "elementwise")]
        template: String,
    },
    /// Inspect a `.kp` or `.kasm` kernel end-to-end: contract, static perf audit, and generated `.kasm`.
    Explain {
        file: PathBuf,
        #[arg(long, default_value = "avx512")]
        target: String,
    },
    /// Check host CPU ISA/ABI, verify every `.kasm`/`.kp` kernel in a directory, and run `perf_lint`.
    Doctor {
        #[arg(default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Compile a high-level `.kp` micro-kernel DSL file into verified AVX-512 and/or AVX2 `.kasm`.
    Compile {
        file: PathBuf,
        #[arg(long, default_value = "both")]
        target: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        print: bool,
    },
    /// Zero-harness auto-benchmark for ANY `param ctx` `.kasm` or `.kp` kernel (auto-allocates buffers).
    BenchKernel {
        file: PathBuf,
        #[arg(long, default_value_t = 1_048_576)]
        elems: usize,
        #[arg(long, default_value_t = 16)]
        inner: usize,
        #[arg(long, default_value_t = 40)]
        iters: usize,
        /// Run L1 -> L2 -> L3 -> DRAM roofline size sweep (`64 .. 4M`).
        #[arg(long)]
        sweep: bool,
    },
    /// Side-by-side static `perf_audit` + live timing diff between two `.kp`/`.kasm` kernels.
    Diff {
        before: PathBuf,
        after: PathBuf,
        #[arg(long, default_value_t = 1_048_576)]
        elems: usize,
        #[arg(long, default_value_t = 16)]
        inner: usize,
        #[arg(long, default_value_t = 40)]
        iters: usize,
    },
    #[command(hide = true, name = "_worker")]
    Worker,
}

pub(crate) const MAX_CLI_INPUT_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn read_regular_text_bounded(path: &Path, max_bytes: usize) -> Result<String, String> {
    use std::io::Read;
    #[cfg(windows)]
    {
        let raw_s = path.to_string_lossy();
        if raw_s.starts_with(r"\\.\") || raw_s.starts_with(r"\\?\") {
            return Err(format!("refusing to open Windows device/raw path '{}'", path.display()));
        }
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = opts
        .open(path)
        .map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(format!("'{}' is a symlink/reparse point", path.display()));
        }
    }
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!("'{}' is not a regular file", path.display()));
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(max_bytes));
    file.take((max_bytes + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    if bytes.len() > max_bytes {
        return Err(format!(
            "'{}' exceeds {} byte safety limit",
            path.display(),
            max_bytes
        ));
    }
    String::from_utf8(bytes)
        .map_err(|e| format!("'{}' is not valid UTF-8: {e}", path.display()))
}

fn load_input_module(path: &Path) -> Result<(CandidateArtifact, u64), String> {
    load_input_module_with_map(path).map(|(a, ns, _)| (a, ns))
}

fn load_input_module_with_map(
    path: &Path,
) -> Result<(CandidateArtifact, u64, Option<SourceMap>), String> {
    let raw = read_regular_text_bounded(path, MAX_CLI_INPUT_BYTES)?;
    let t0 = Instant::now();
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname.ends_with(".kp") || fname.ends_with(".kproof") || fname.ends_with(".lll") {
        let tgt = if devtools::host_supports_full_avx512() {
            kproof_lang::Target::Avx512
        } else {
            kproof_lang::Target::Avx2
        };
        let kasm_src = kproof_lang::compile_kproof_to_kasm(&raw, tgt)
            .map_err(|e| format!("failed to compile '{}': {e}", path.display()))?;
        let (module, bytes, proof, smap) = encode_kasm_text_with_map(&kasm_src, Abi::host())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            encode_ns,
            Some(smap),
        ));
    }
    if fname.ends_with(".kasm") || !raw.trim_start().starts_with('{') {
        let (module, bytes, proof, smap) = encode_kasm_text_with_map(&raw, Abi::host())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            encode_ns,
            Some(smap),
        ));
    }
    if fname.ends_with(".portable.json") {
        let (module, bytes, proof) = encode_portable_kasm(&raw, Abi::host())?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        return Ok((
            CandidateArtifact::from_bytes(module.contract, &bytes, proof),
            encode_ns,
            None,
        ));
    }
    if let Ok(kasm) = serde_json::from_str::<KasmModule>(&raw) {
        let (bytes, proof) = encode_kasm(&kasm).map_err(|e| format!("encode error: {e}"))?;
        let encode_ns = t0.elapsed().as_nanos() as u64;
        return Ok((
            CandidateArtifact::from_bytes(kasm.contract, &bytes, proof),
            encode_ns,
            None,
        ));
    }
    let artifact: CandidateArtifact = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "failed to parse '{}' as KasmModule or CandidateArtifact: {e}",
            path.display()
        )
    })?;
    Ok((artifact, 0, None))
}

fn fp_matches(got: f32, want: f32, policy: FpPolicy) -> bool {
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

#[derive(Serialize)]
struct VerifyOutput {
    status: &'static str,
    encode_ns: u64,
    verify_ns: u64,
    cache_hit: bool,
    certificate: VerificationCertificate,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    perf_hints: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disassembly: Option<Vec<(usize, String)>>,
}

/// Static micro-architecture performance-opportunity detector (`perf_lint` v2 via `kproof-runtime`).
fn perf_lint(
    code: &[u8],
    contract: &kproof_spec::Contract,
    proof: &kproof_spec::ProofMap,
    source_map: Option<&SourceMap>,
) -> Vec<String> {
    kproof_runtime::analyze_kernel(code, contract, proof, source_map).hints
}

#[derive(Serialize)]
struct RunOutput {
    kernel: String,
    abi: Abi,
    cases_tested: usize,
    worker_isolated_cases: usize,
    all_matched_reference: bool,
    certificate: VerificationCertificate,
}

#[derive(Serialize)]
struct BenchRow {
    kernel: String,
    abi: Abi,
    size: usize,
    encode_us: f64,
    cold_verify_us: f64,
    load_us: f64,
    verified_ns: f64,
    rust_portable_ns: f64,
    rust_avx2_ns: Option<f64>,
    rust_avx512_ns: Option<f64>,
    vs_portable: f64,
    vs_avx2: Option<f64>,
    vs_avx512: Option<f64>,
    verified_gib_s: Option<f64>,
}

fn cmd_verify(file: &Path, as_json: bool, show_disasm: bool, cache_dir: &Path) -> ExitCode {
    let (artifact, encode_ns, source_map) = match load_input_module_with_map(file) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match artifact.decode_bytes() {
        Ok(b) => b,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };
    let store = match VerifiedStore::open(cache_dir) {
        Ok(s) => s,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };
    match store.verify_or_load(&bytes, &artifact.contract, &artifact.proof_map) {
        Ok(outcome) => {
            let code_end = artifact.proof_map.rodata_offset.unwrap_or(bytes.len());
            let disasm = if show_disasm {
                Some(kproof_verify::decode::disassemble_for_arch(
                    &bytes[..code_end],
                    artifact.contract.arch(),
                ))
            } else {
                None
            };
            let perf_hints = perf_lint(
                &bytes,
                &artifact.contract,
                &artifact.proof_map,
                source_map.as_ref(),
            );
            if as_json {
                let out = VerifyOutput {
                    status: "ACCEPTED",
                    encode_ns,
                    verify_ns: outcome.elapsed_ns,
                    cache_hit: outcome.cache_hit,
                    certificate: outcome.certificate,
                    perf_hints,
                    disassembly: disasm,
                };
                println!("{}", serde_json::to_string_pretty(&out).unwrap());
            } else {
                println!(
                    "ACCEPTED  kernel={}  abi={}  features={:?}  bytes={}  insns={}  loops={}  term={:?}  hit={}  verify={:.1}us",
                    artifact.contract.name,
                    outcome.certificate.abi,
                    outcome.certificate.required_features,
                    outcome.certificate.code_bytes,
                    outcome.certificate.instruction_count,
                    outcome.certificate.loop_count,
                    outcome.certificate.termination,
                    outcome.cache_hit,
                    outcome.elapsed_ns as f64 / 1000.0,
                );
                for hint in &perf_hints {
                    println!("  [PERF-HINT] {hint}");
                }
                if let Some(lines) = disasm {
                    println!("--- Decoded Machine Instructions (TCB) ---");
                    for (off, text) in lines {
                        println!("  0x{off:04x}:  {text}");
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Err(diag) => {
            if !as_json {
                if let Some(smap) = &source_map {
                    eprintln!("REJECTED  {}", smap.format_diagnostic(&diag));
                    return ExitCode::FAILURE;
                }
            }
            print_diag(&diag, as_json);
            ExitCode::FAILURE
        }
    }
}

fn cmd_run(
    file: &Path,
    cases: usize,
    seed: u64,
    use_worker: bool,
    as_json: bool,
    cache_dir: &Path,
) -> ExitCode {
    let (artifact, _) = match load_input_module(file) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match artifact.decode_bytes() {
        Ok(b) => b,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };
    let store = match VerifiedStore::open(cache_dir) {
        Ok(s) => s,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };
    let mut cert = match store.verify_or_load(&bytes, &artifact.contract, &artifact.proof_map) {
        Ok(o) => o.certificate,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };

    if cert.termination != kproof_spec::TerminationStatus::Proven {
        eprintln!("refusing to execute kernel '{}': termination not proven ({:?})", artifact.contract.name, cert.termination);
        return ExitCode::FAILURE;
    }

    if !host_supports_all(&artifact.contract.required_features) {
        eprintln!(
            "host CPU lacks required features {:?}",
            artifact.contract.required_features
        );
        return ExitCode::FAILURE;
    }

    let family = eval::infer_family(artifact.contract.name.as_str());
    let run_max_len = if family == "memcpy_avx512_nt" { 2048u64 } else { 513u64 };
    let run_buf_align = if family == "memcpy_avx512_nt" {
        64
    } else if family == "memcpy" {
        1
    } else {
        4
    };
    if let Err(msg) = eval::validate_family_contract(family, &artifact.contract, run_max_len, run_buf_align) {
        eprintln!("refusing to execute kernel '{}': {msg}", artifact.contract.name);
        return ExitCode::FAILURE;
    }

    let exe = std::env::current_exe().expect("current exe path");
    let abi = artifact.contract.abi;
    let name = artifact.contract.name.as_str();
    let fp_policy = artifact.contract.fp_policy;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut worker_cases = 0usize;

    let req_align = artifact
        .contract
        .regions
        .iter()
        .map(|r| r.align_bytes as usize)
        .max()
        .unwrap_or(1);
    let rodata_offset = artifact.proof_map.rodata_offset;
    let run_one =
        |call: &WorkerCall, via_worker: bool| -> Result<(u64, Option<f32>, Option<Vec<u8>>), String> {
            let resp = if via_worker {
                let req = WorkerRequest {
                    abi,
                    code_hex: hex::encode(&bytes),
                    call: call.clone(),
                    min_align: Some(req_align),
                    rodata_offset,
                };
                execute_in_worker(&exe, &req, Duration::from_secs(5))
                    .map_err(|e| format!("worker failed: {e}"))?
            } else {
                #[allow(unsafe_code)]
                unsafe { execute_direct_aligned(&bytes, abi, call, req_align, rodata_offset) }
                    .map_err(|e| format!("direct exec failed: {e}"))?
            };
            let out_bytes = match resp.output_bytes_hex {
                Some(h) => Some(
                    hex::decode(h)
                        .map_err(|e| format!("worker returned invalid hex output_bytes: {e}"))?,
                ),
                None => None,
            };
            let f32_val = resp
                .return_f32
                .or_else(|| resp.return_f32_bits.map(f32::from_bits));
            Ok((resp.return_value, f32_val, out_bytes))
        };

    if name.starts_with("const_42") {
        for i in 0..cases.max(1) {
            let via_w = use_worker && i == 0;
            if via_w {
                worker_cases += 1;
            }
            let (got, _, _) = match run_one(&WorkerCall::Const0, via_w) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if got != ref_const_42() {
                eprintln!("MISMATCH const_42: got {got}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("add_i64") {
        let edge_pairs = [
            (0u64, 0u64),
            (1, 2),
            (u64::MAX, 1),
            (u64::MAX, u64::MAX),
            (i64::MAX as u64, 1),
        ];
        for i in 0..cases.max(edge_pairs.len()) {
            let (a, b) = if i < edge_pairs.len() {
                edge_pairs[i]
            } else {
                (rng.gen(), rng.gen())
            };
            let via_w = use_worker && i < 3;
            if via_w {
                worker_cases += 1;
            }
            let (got, _, _) = match run_one(&WorkerCall::Scalar2 { a, b }, via_w) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if got != ref_add_i64(a, b) {
                eprintln!("MISMATCH add_i64");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("sum_u32") || name.starts_with("portable_sum_u32") {
        let edge_lens = [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 513,
        ];
        for i in 0..cases.max(edge_lens.len()) {
            let len = if i < edge_lens.len() {
                edge_lens[i]
            } else {
                rng.gen_range(0..=512)
            };
            let data: Vec<u32> = if i == 4 {
                vec![u32::MAX; len]
            } else {
                (0..len).map(|_| rng.gen::<u32>()).collect()
            };
            let via_w = use_worker && i < 4;
            if via_w {
                worker_cases += 1;
            }
            let (got, _, _) = match run_one(&WorkerCall::SumU32 { data: data.clone() }, via_w) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let want = ref_sum_u32(&data);
            if got != want {
                eprintln!("MISMATCH {name}(len={len}): got {got}, want {want}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("memcpy_u8") || name.starts_with("portable_memcpy_u8") {
        let edge_lens = [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 65, 513];
        for i in 0..cases.max(edge_lens.len()) {
            let len = if i < edge_lens.len() {
                edge_lens[i]
            } else {
                rng.gen_range(0..=512)
            };
            let src: Vec<u8> = (0..len).map(|_| rng.gen::<u8>()).collect();
            let via_w = use_worker && i < 4;
            if via_w {
                worker_cases += 1;
            }
            let (got_ret, _, got_buf) =
                match run_one(&WorkerCall::MemcpyU8 { src: src.clone() }, via_w) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                };
            let mut want_dst = vec![0u8; len];
            let want_ret = ref_memcpy_u8(&mut want_dst, &src);
            if got_ret != want_ret || got_buf.as_deref() != Some(want_dst.as_slice()) {
                eprintln!("MISMATCH {name}(len={len})");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("dot_f32") || name.starts_with("portable_dot_f32") {
        let edge_lens = [
            0usize, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 129, 513,
        ];
        for i in 0..cases.max(edge_lens.len()) {
            let len = if i < edge_lens.len() {
                edge_lens[i]
            } else {
                rng.gen_range(0..=512)
            };
            let a: Vec<f32> = (0..len).map(|_| rng.gen_range(-10.0f32..10.0)).collect();
            let b: Vec<f32> = (0..len).map(|_| rng.gen_range(-10.0f32..10.0)).collect();
            let via_w = use_worker && i < 4;
            if via_w {
                worker_cases += 1;
            }
            let (_, got_f, _) = match run_one(
                &WorkerCall::DotF32 {
                    a: a.clone(),
                    b: b.clone(),
                },
                via_w,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let Some(got) = got_f else {
                eprintln!("MISMATCH {name}(len={len}): worker did not return an f32 result");
                return ExitCode::FAILURE;
            };
            let want = ref_dot_f32(&a, &b);
            if !fp_matches(got, want, fp_policy) {
                eprintln!("MISMATCH {name}(len={len}): got {got}, want {want}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("aabb_overlap") {
        let edge_lens = [
            0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257,
        ];
        for i in 0..cases.max(edge_lens.len()) {
            let len = if i < edge_lens.len() {
                edge_lens[i]
            } else {
                rng.gen_range(0..=256)
            };
            let mut min_x = Vec::with_capacity(len);
            let mut min_y = Vec::with_capacity(len);
            let mut min_z = Vec::with_capacity(len);
            let mut max_x = Vec::with_capacity(len);
            let mut max_y = Vec::with_capacity(len);
            let mut max_z = Vec::with_capacity(len);
            for _ in 0..len {
                let x = rng.gen_range(-100.0f32..100.0);
                let y = rng.gen_range(-100.0f32..100.0);
                let z = rng.gen_range(-100.0f32..100.0);
                min_x.push(x);
                max_x.push(x + rng.gen_range(0.5f32..15.0));
                min_y.push(y);
                max_y.push(y + rng.gen_range(0.5f32..15.0));
                min_z.push(z);
                max_z.push(z + rng.gen_range(0.5f32..15.0));
            }
            let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
            let via_w = use_worker && i < 4;
            if via_w {
                worker_cases += 1;
            }
            let (got_hits, _, got_flags) = match run_one(
                &WorkerCall::AabbBatch {
                    min_x: min_x.clone(),
                    min_y: min_y.clone(),
                    min_z: min_z.clone(),
                    max_x: max_x.clone(),
                    max_y: max_y.clone(),
                    max_z: max_z.clone(),
                    query,
                },
                via_w,
            ) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut want_flags = vec![0u8; len];
            let want_hits = ref_aabb_overlap(
                &min_x,
                &min_y,
                &min_z,
                &max_x,
                &max_y,
                &max_z,
                &mut want_flags,
                query,
            );
            if got_hits != want_hits || got_flags.as_deref() != Some(want_flags.as_slice()) {
                eprintln!(
                    "MISMATCH {name}(len={len}): hits got {got_hits} want {want_hits}"
                );
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("fused_step_aabb") {
        if use_worker {
            eprintln!("error: --worker subprocess isolation is not supported for '{name}' (use direct mode without --worker)");
            return ExitCode::FAILURE;
        }
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("load fused W^X page");
        let edge_lens = [
            0usize, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257,
        ];
        for i in 0..cases.max(edge_lens.len()) {
            let len = if i < edge_lens.len() {
                edge_lens[i]
            } else {
                rng.gen_range(0..=256)
            };
            let mut min_x = Vec::with_capacity(len);
            let mut min_y = Vec::with_capacity(len);
            let mut min_z = Vec::with_capacity(len);
            let mut max_x = Vec::with_capacity(len);
            let mut max_y = Vec::with_capacity(len);
            let mut max_z = Vec::with_capacity(len);
            let mut vx = Vec::with_capacity(len);
            let mut vy = Vec::with_capacity(len);
            let mut vz = Vec::with_capacity(len);
            for _ in 0..len {
                let x = rng.gen_range(-100.0f32..100.0);
                let y = rng.gen_range(-100.0f32..100.0);
                let z = rng.gen_range(-100.0f32..100.0);
                min_x.push(x);
                max_x.push(x + rng.gen_range(0.5f32..15.0));
                min_y.push(y);
                max_y.push(y + rng.gen_range(0.5f32..15.0));
                min_z.push(z);
                max_z.push(z + rng.gen_range(0.5f32..15.0));
                vx.push(rng.gen_range(-10.0f32..10.0));
                vy.push(rng.gen_range(-10.0f32..10.0));
                vz.push(rng.gen_range(-10.0f32..10.0));
            }
            let dt = 0.016f32;
            let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];

            let mut r_min_x = min_x.clone();
            let mut r_min_y = min_y.clone();
            let mut r_min_z = min_z.clone();
            let mut r_max_x = max_x.clone();
            let mut r_max_y = max_y.clone();
            let mut r_max_z = max_z.clone();
            let mut r_hits = vec![0u8; len];
            let want_hits = ref_two_pass_step_and_aabb_portable(
                &mut r_min_x,
                &mut r_min_y,
                &mut r_min_z,
                &mut r_max_x,
                &mut r_max_y,
                &mut r_max_z,
                &vx,
                &vy,
                &vz,
                &mut r_hits,
                dt,
                query,
            );

            let mut g_min_x = GuardedBuffer::from_f32_slice(&min_x, false).expect("g");
            let mut g_min_y = GuardedBuffer::from_f32_slice(&min_y, false).expect("g");
            let mut g_min_z = GuardedBuffer::from_f32_slice(&min_z, false).expect("g");
            let mut g_max_x = GuardedBuffer::from_f32_slice(&max_x, false).expect("g");
            let mut g_max_y = GuardedBuffer::from_f32_slice(&max_y, false).expect("g");
            let mut g_max_z = GuardedBuffer::from_f32_slice(&max_z, false).expect("g");
            let g_vx = GuardedBuffer::from_f32_slice(&vx, true).expect("g");
            let g_vy = GuardedBuffer::from_f32_slice(&vy, true).expect("g");
            let g_vz = GuardedBuffer::from_f32_slice(&vz, true).expect("g");
            let mut g_hits = GuardedBuffer::from_bytes(&vec![0u8; len], 1, false).expect("g");

            let ctx = FusedStepAabbCtx {
                min_x: g_min_x.as_mut_ptr() as *mut f32,
                min_y: g_min_y.as_mut_ptr() as *mut f32,
                min_z: g_min_z.as_mut_ptr() as *mut f32,
                max_x: g_max_x.as_mut_ptr() as *mut f32,
                max_y: g_max_y.as_mut_ptr() as *mut f32,
                max_z: g_max_z.as_mut_ptr() as *mut f32,
                vx: g_vx.as_ptr() as *const f32,
                vy: g_vy.as_ptr() as *const f32,
                vz: g_vz.as_ptr() as *const f32,
                out_hits: g_hits.as_mut_ptr(),
                len: len as u64,
                dt,
                q_min_x: query[0],
                q_min_y: query[1],
                q_min_z: query[2],
                q_max_x: query[3],
                q_max_y: query[4],
                q_max_z: query[5],
            };
            #[allow(unsafe_code)]
            let got_hits = unsafe { run_fused_step_aabb_once(&page, abi, &ctx) };
            // Verify bit-exact hit count, hit flags, AND updated coordinate arrays!
            let want_min_x_bytes: Vec<u8> = r_min_x.iter().flat_map(|f| f.to_le_bytes()).collect();
            let want_max_z_bytes: Vec<u8> = r_max_z.iter().flat_map(|f| f.to_le_bytes()).collect();
            if got_hits != want_hits
                || g_hits.as_slice() != r_hits.as_slice()
                || g_min_x.as_slice() != want_min_x_bytes.as_slice()
                || g_max_z.as_slice() != want_max_z_bytes.as_slice()
            {
                eprintln!(
                    "MISMATCH {name}(len={len}): hits got {got_hits} want {want_hits}"
                );
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("aabb_compact") {
        if use_worker {
            eprintln!("error: --worker subprocess isolation is not supported for '{name}' (use direct mode without --worker)");
            return ExitCode::FAILURE;
        }
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("wx load");
        let edge_lens = [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 64, 129];
        for i in 0..cases {
            let len = if i < edge_lens.len() { edge_lens[i] } else { rng.gen_range(0..=256) };
            let mut min_x = Vec::with_capacity(len);
            let mut min_y = Vec::with_capacity(len);
            let mut min_z = Vec::with_capacity(len);
            let mut max_x = Vec::with_capacity(len);
            let mut max_y = Vec::with_capacity(len);
            let mut max_z = Vec::with_capacity(len);
            let mut ids = Vec::with_capacity(len);
            for k in 0..len {
                let x = rng.gen_range(-80.0f32..80.0);
                let y = rng.gen_range(-80.0f32..80.0);
                let z = rng.gen_range(-80.0f32..80.0);
                min_x.push(x);
                max_x.push(x + rng.gen_range(0.5f32..15.0));
                min_y.push(y);
                max_y.push(y + rng.gen_range(0.5f32..15.0));
                min_z.push(z);
                max_z.push(z + rng.gen_range(0.5f32..15.0));
                ids.push(1000 + k as u32);
            }
            let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
            let mut want_ids = vec![0u32; len];
            let want_cnt = ref_aabb_compact(&min_x, &min_y, &min_z, &max_x, &max_y, &max_z, &ids, &mut want_ids, query) as usize;
            let mut got_ids = vec![0u32; len];
            let ctx = AabbCompactCtx {
                min_x: min_x.as_ptr(), min_y: min_y.as_ptr(), min_z: min_z.as_ptr(),
                max_x: max_x.as_ptr(), max_y: max_y.as_ptr(), max_z: max_z.as_ptr(),
                entity_ids: ids.as_ptr(), out_ids: got_ids.as_mut_ptr(), len: len as u64,
                q_min_x: query[0], q_min_y: query[1], q_min_z: query[2],
                q_max_x: query[3], q_max_y: query[4], q_max_z: query[5],
            };
            #[allow(unsafe_code)]
            let got_cnt = unsafe { run_aabb_compact_once(&page, abi, &ctx) } as usize;
            if got_cnt > len || got_cnt != want_cnt || got_ids[..got_cnt] != want_ids[..want_cnt] {
                eprintln!("MISMATCH {name}(len={len}): count got {got_cnt} want {want_cnt}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("gather_mask") {
        if use_worker {
            eprintln!("error: --worker subprocess isolation is not supported for '{name}' (use direct mode without --worker)");
            return ExitCode::FAILURE;
        }
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("wx load");
        let edge_lens = [0usize, 1, 2, 3, 4, 5, 7, 16, 65];
        for i in 0..cases {
            let len = if i < edge_lens.len() { edge_lens[i] } else { rng.gen_range(0..=256) };
            let tlen = if i == 0 { 0 } else { 1usize << rng.gen_range(0..=8) };
            let indices: Vec<u32> = (0..len).map(|_| rng.gen()).collect();
            let table: Vec<f32> = (0..tlen).map(|_| rng.gen_range(-4.0f32..4.0)).collect();
            let ctx = GatherMaskCtx {
                indices: indices.as_ptr(), table: table.as_ptr(),
                idx_len: len as u64, table_len: tlen as u64,
            };
            #[allow(unsafe_code)]
            let got = unsafe { run_gather_mask_once(&page, abi, &ctx) };
            let want = ref_gather_mask(&indices, &table);
            if !fp_matches(got, want, artifact.contract.fp_policy) {
                eprintln!("MISMATCH {name}(len={len}, table={tlen}): got {got} want {want}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("memcpy_avx512_nt") {
        if use_worker {
            eprintln!("error: --worker subprocess isolation is not supported for '{name}' (use direct mode without --worker)");
            return ExitCode::FAILURE;
        }
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("wx load");
        let edge_lens = [0usize, 1, 63, 64, 65, 255, 256, 257, 512, 1024];
        for i in 0..cases {
            let len = if i < edge_lens.len() { edge_lens[i] } else { rng.gen_range(0..=2048) };
            let src_data: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
            let src = AlignedBuf::from_slice(&src_data);
            let mut dst = AlignedBuf::<u8>::zeroed(len);
            #[allow(unsafe_code)]
            let (ret, _) = unsafe { bench_memcpy_raw(&page, abi, dst.as_mut_ptr(), src.as_ptr(), len, 1) };
            if ret != len as u64 || dst.as_slice() != src.as_slice() {
                eprintln!("MISMATCH {name}(len={len}): ret={ret}");
                return ExitCode::FAILURE;
            }
        }
    } else if name.starts_with("cloth_water") {
        if use_worker {
            eprintln!("error: --worker subprocess isolation is not supported for '{name}' (use direct mode without --worker)");
            return ExitCode::FAILURE;
        }
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("wx load");
        let edge_lens = [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 64, 129];
        for i in 0..cases {
            let len = if i < edge_lens.len() { edge_lens[i] } else { rng.gen_range(0..=256) };
            let pos_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-2.0f32..3.0)).collect();
            let vel_y: Vec<f32> = (0..len).map(|_| rng.gen_range(-3.0f32..3.0)).collect();
            let water_h: Vec<f32> = (0..len).map(|_| rng.gen_range(0.0f32..1.5)).collect();
            let terrain_h: Vec<f32> = (0..len).map(|_| rng.gen_range(-3.0f32..-0.5)).collect();
            let vert_ids: Vec<u32> = (0..len).map(|k| 5000 + k as u32).collect();
            let (g_dt, dt, buoy, drag, thresh) = (-0.15696f32, 0.016f32, 0.25f32, 0.12f32, 0.05f32);
            let mut r_pos = pos_y.clone();
            let mut r_vel = vel_y.clone();
            let mut r_splash = vec![0u32; len];
            let want_cnt = ref_cloth_water_exact(
                &mut r_pos, &mut r_vel, &water_h, &terrain_h, &vert_ids, &mut r_splash,
                g_dt, dt, buoy, drag, thresh,
            ) as usize;
            let mut v_pos = pos_y;
            let mut v_vel = vel_y;
            let mut v_splash = vec![0u32; len];
            let ctx = ClothWaterCtx {
                pos_y: v_pos.as_mut_ptr(), vel_y: v_vel.as_mut_ptr(),
                water_h: water_h.as_ptr(), terrain_h: terrain_h.as_ptr(),
                vert_ids: vert_ids.as_ptr(), out_splash_ids: v_splash.as_mut_ptr(),
                len: len as u64, gravity_dt: g_dt, dt, buoyancy_dt: buoy, drag_k: drag,
                zero_f: 0.0, one_f: 1.0, splash_thresh: thresh,
            };
            #[allow(unsafe_code)]
            let got_cnt = unsafe { run_cloth_water_once(&page, abi, &ctx) } as usize;
            if got_cnt > len || got_cnt != want_cnt || v_splash[..got_cnt] != r_splash[..want_cnt] {
                eprintln!("MISMATCH {name}(len={len}): splash count got {got_cnt} want {want_cnt}");
                return ExitCode::FAILURE;
            }
            for k in 0..len {
                if !fp_matches(v_pos[k], r_pos[k], artifact.contract.fp_policy)
                    || !fp_matches(v_vel[k], r_vel[k], artifact.contract.fp_policy)
                {
                    eprintln!("MISMATCH {name}(len={len}) idx {k}");
                    return ExitCode::FAILURE;
                }
            }
        }
    } else {
        eprintln!("unsupported kernel family '{name}' in PoC runner");
        return ExitCode::FAILURE;
    }

    cert.equivalence = EquivalenceStatus::DiffTested { cases, seed };
    if as_json {
        let out = RunOutput {
            kernel: artifact.contract.name,
            abi,
            cases_tested: cases,
            worker_isolated_cases: worker_cases,
            all_matched_reference: true,
            certificate: cert,
        };
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    } else {
        println!(
            "PASS  kernel={}  abi={}  cases={}  worker_isolated={}  guard_pages=ON  status=MATCHED_REFERENCE",
            artifact.contract.name, abi, cases, worker_cases
        );
    }
    ExitCode::SUCCESS
}

fn cmd_bench(
    files: &[PathBuf],
    sizes_str: &str,
    iters: usize,
    use_slab: bool,
    as_json: bool,
    cache_dir: &Path,
) -> ExitCode {
    if iters == 0 {
        eprintln!("error: --iters must be >= 1");
        return ExitCode::FAILURE;
    }
    let sizes: Vec<usize> = sizes_str
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    if sizes.is_empty() {
        eprintln!("error: --sizes must contain at least one valid integer");
        return ExitCode::FAILURE;
    }
    let store = match VerifiedStore::open(cache_dir) {
        Ok(s) => s,
        Err(d) => {
            print_diag(&d, as_json);
            return ExitCode::FAILURE;
        }
    };

    let has_avx2 = host_supports_all(&[CpuFeature::Avx2, CpuFeature::Fma, CpuFeature::Popcnt]);
    let has_avx512 = host_supports_all(&[
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Vl,
        CpuFeature::Avx512Dq,
        CpuFeature::Fma,
        CpuFeature::Popcnt,
    ]);

    let mut rows = Vec::new();
    let mut rng = StdRng::seed_from_u64(0xbeef_1337);

    for file in files {
        let (artifact, encode_ns) = match load_input_module(file) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        };
        let bytes = match artifact.decode_bytes() {
            Ok(b) => b,
            Err(d) => {
                print_diag(&d, as_json);
                return ExitCode::FAILURE;
            }
        };
        if !host_supports_all(&artifact.contract.required_features) {
            eprintln!(
                "SKIP {} (host lacks {:?})",
                artifact.contract.name, artifact.contract.required_features
            );
            continue;
        }

        let t_cold = Instant::now();
        let cert = match kproof_verify::verify(&bytes, &artifact.contract, &artifact.proof_map) {
            Ok(c) => c,
            Err(d) => {
                print_diag(&d, as_json);
                return ExitCode::FAILURE;
            }
        };
        let cold_verify_us = t_cold.elapsed().as_nanos() as f64 / 1000.0;
        if cert.termination != kproof_spec::TerminationStatus::Proven {
            eprintln!(
                "refusing to benchmark '{}': termination not proven ({:?})",
                artifact.contract.name, cert.termination
            );
            return ExitCode::FAILURE;
        }
        let bench_family = eval::infer_family(&artifact.contract.name);
        let max_bench_len = sizes.iter().copied().max().unwrap_or(0) as u64;
        let bench_buf_align = if bench_family == "memcpy_avx512_nt" {
            64
        } else if bench_family == "memcpy" {
            1
        } else {
            4
        };
        if let Err(msg) = eval::validate_family_contract(
            bench_family,
            &artifact.contract,
            max_bench_len,
            bench_buf_align,
        ) {
            eprintln!(
                "refusing to benchmark '{}': {msg}",
                artifact.contract.name
            );
            return ExitCode::FAILURE;
        }
        let _ = store.put(&artifact, &cert);

        let t_load = Instant::now();
        #[allow(unsafe_code)]
        let page = unsafe { WxCodePage::load(&bytes) }.expect("load W^X page");
        let load_us = t_load.elapsed().as_nanos() as f64 / 1000.0;

        let abi = artifact.contract.abi;
        let name = artifact.contract.name.clone();
        let fp_policy = artifact.contract.fp_policy;

        if name.starts_with("sum_u32") {
            for &sz in &sizes {
                let data: Vec<u32> = (0..sz).map(|_| rng.gen::<u32>()).collect();
                let guarded = GuardedBuffer::from_u32_slice(&data, true).expect("guarded u32");
                let reps = if sz <= 1024 {
                    iters * 250
                } else if sz <= 65536 {
                    iters * 25
                } else {
                    iters
                };

                #[allow(unsafe_code)]
                let (v_warm, v_ns) = unsafe { bench_sum_u32(&page, abi, &guarded, sz, reps) };
                assert_eq!(v_warm, ref_sum_u32(&data));

                let t_p = Instant::now();
                let mut sp = 0u64;
                for _ in 0..reps {
                    sp = sp.wrapping_add(ref_sum_u32(black_box(&data)));
                }
                black_box(sp);
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;

                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    let mut s = 0u64;
                    for _ in 0..reps {
                        // SAFETY: guarded by `has_avx2`
                        s = s.wrapping_add(run_ref_sum_avx2(black_box(&data)));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                let a512_ns = if has_avx512 {
                    let t = Instant::now();
                    let mut s = 0u64;
                    for _ in 0..reps {
                        s = s.wrapping_add(run_ref_sum_avx512(black_box(&data)));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                let bytes_proc = (sz * 4) as f64;
                let gibs = (bytes_proc / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(),
                    abi,
                    size: sz,
                    encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us,
                    load_us,
                    verified_ns: v_ns,
                    rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns,
                    rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns,
                    vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns),
                    verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("dot_f32") || name.starts_with("portable_dot_f32") {
            for &sz in &sizes {
                let a: Vec<f32> = (0..sz).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let b: Vec<f32> = (0..sz).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let ga = GuardedBuffer::from_f32_slice(&a, true).expect("guarded a");
                let gb = GuardedBuffer::from_f32_slice(&b, true).expect("guarded b");
                let reps = if sz <= 1024 {
                    iters * 250
                } else if sz <= 65536 {
                    iters * 25
                } else {
                    iters
                };

                #[allow(unsafe_code)]
                let (v_warm, v_ns) = unsafe { bench_dot_f32(&page, abi, &ga, &gb, sz, reps) };
                let want = ref_dot_f32(&a, &b);
                assert!(
                    fp_matches(v_warm, want, fp_policy),
                    "dot_f32 mismatch: got {v_warm} want {want}"
                );

                let t_p = Instant::now();
                let mut sp = 0.0f32;
                for _ in 0..reps {
                    sp += ref_dot_f32(black_box(&a), black_box(&b));
                }
                black_box(sp);
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;

                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        s += run_ref_dot_avx2(black_box(&a), black_box(&b));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                let a512_ns = if has_avx512 {
                    let t = Instant::now();
                    let mut s = 0.0f32;
                    for _ in 0..reps {
                        s += run_ref_dot_avx512(black_box(&a), black_box(&b));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                let bytes_proc = (sz * 8) as f64;
                let gibs = (bytes_proc / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(),
                    abi,
                    size: sz,
                    encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us,
                    load_us,
                    verified_ns: v_ns,
                    rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns,
                    rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns,
                    vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns),
                    verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("aabb_overlap") {
            for &sz in &sizes {
                let mut min_x = Vec::with_capacity(sz);
                let mut min_y = Vec::with_capacity(sz);
                let mut min_z = Vec::with_capacity(sz);
                let mut max_x = Vec::with_capacity(sz);
                let mut max_y = Vec::with_capacity(sz);
                let mut max_z = Vec::with_capacity(sz);
                for _ in 0..sz {
                    let x = rng.gen_range(-100.0f32..100.0);
                    let y = rng.gen_range(-100.0f32..100.0);
                    let z = rng.gen_range(-100.0f32..100.0);
                    min_x.push(x);
                    max_x.push(x + rng.gen_range(1.0f32..15.0));
                    min_y.push(y);
                    max_y.push(y + rng.gen_range(1.0f32..15.0));
                    min_z.push(z);
                    max_z.push(z + rng.gen_range(1.0f32..15.0));
                }
                let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let g_min_x = GuardedBuffer::from_f32_slice(&min_x, true).expect("g");
                let g_min_y = GuardedBuffer::from_f32_slice(&min_y, true).expect("g");
                let g_min_z = GuardedBuffer::from_f32_slice(&min_z, true).expect("g");
                let g_max_x = GuardedBuffer::from_f32_slice(&max_x, true).expect("g");
                let g_max_y = GuardedBuffer::from_f32_slice(&max_y, true).expect("g");
                let g_max_z = GuardedBuffer::from_f32_slice(&max_z, true).expect("g");
                let mut g_hits = GuardedBuffer::from_bytes(&vec![0u8; sz], 1, false).expect("g");

                let ctx = AabbBatchCtx {
                    min_x: g_min_x.as_ptr() as *const f32,
                    min_y: g_min_y.as_ptr() as *const f32,
                    min_z: g_min_z.as_ptr() as *const f32,
                    max_x: g_max_x.as_ptr() as *const f32,
                    max_y: g_max_y.as_ptr() as *const f32,
                    max_z: g_max_z.as_ptr() as *const f32,
                    out_hits: g_hits.as_mut_ptr(),
                    len: sz as u64,
                    q_min_x: query[0],
                    q_min_y: query[1],
                    q_min_z: query[2],
                    q_max_x: query[3],
                    q_max_y: query[4],
                    q_max_z: query[5],
                };
                let mut ref_hits = vec![0u8; sz];
                let reps = if sz <= 1024 {
                    iters * 200
                } else if sz <= 65536 {
                    iters * 20
                } else {
                    iters
                };

                #[allow(unsafe_code)]
                let (v_warm, v_ns) = unsafe { bench_aabb_batch(&page, abi, &ctx, reps) };
                let b_warm = ref_aabb_overlap(
                    &min_x,
                    &min_y,
                    &min_z,
                    &max_x,
                    &max_y,
                    &max_z,
                    &mut ref_hits,
                    query,
                );
                assert_eq!(v_warm, b_warm);
                assert_eq!(g_hits.as_slice(), ref_hits.as_slice());

                let t_p = Instant::now();
                let mut sp = 0u64;
                for _ in 0..reps {
                    sp = sp.wrapping_add(ref_aabb_overlap(
                        black_box(&min_x),
                        black_box(&min_y),
                        black_box(&min_z),
                        black_box(&max_x),
                        black_box(&max_y),
                        black_box(&max_z),
                        black_box(&mut ref_hits),
                        black_box(query),
                    ));
                }
                black_box(sp);
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;

                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    let mut s = 0u64;
                    for _ in 0..reps {
                        s = s.wrapping_add(run_ref_aabb_avx2(
                            black_box(&min_x),
                            black_box(&min_y),
                            black_box(&min_z),
                            black_box(&max_x),
                            black_box(&max_y),
                            black_box(&max_z),
                            black_box(&mut ref_hits),
                            black_box(query),
                        ));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                let a512_ns = if has_avx512 {
                    let t = Instant::now();
                    let mut s = 0u64;
                    for _ in 0..reps {
                        s = s.wrapping_add(run_ref_aabb_avx512(
                            black_box(&min_x),
                            black_box(&min_y),
                            black_box(&min_z),
                            black_box(&max_x),
                            black_box(&max_y),
                            black_box(&max_z),
                            black_box(&mut ref_hits),
                            black_box(query),
                        ));
                    }
                    black_box(s);
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else {
                    None
                };

                // 6 f32 reads + 1 u8 write = 25 bytes per entity
                let bytes_proc = (sz * 25) as f64;
                let gibs = (bytes_proc / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(),
                    abi,
                    size: sz,
                    encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us,
                    load_us,
                    verified_ns: v_ns,
                    rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns,
                    rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns,
                    vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns),
                    verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("fused_step_aabb") {
            for &sz in &sizes {
                let dt = 0.001f32;
                let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let reps = if sz <= 1024 {
                    iters * 150
                } else if sz <= 65536 {
                    iters * 15
                } else {
                    iters
                };

                let (v_ns, p_ns, a2_ns, a512_ns) = if use_slab {
                    let mut slab = StaggeredSoa::<f32, 9>::zeroed(sz);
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
                        slab.col_mut(6)[i] = rng.gen_range(-1.0f32..1.0);
                        slab.col_mut(7)[i] = rng.gen_range(-1.0f32..1.0);
                        slab.col_mut(8)[i] = rng.gen_range(-1.0f32..1.0);
                    }
                    let mut hits = vec![0u8; sz];
                    let [c0, c1, c2, c3, c4, c5, c6, c7, c8] = slab.cols_mut();
                    let ctx = FusedStepAabbCtx {
                        min_x: c0.as_mut_ptr(), min_y: c1.as_mut_ptr(), min_z: c2.as_mut_ptr(),
                        max_x: c3.as_mut_ptr(), max_y: c4.as_mut_ptr(), max_z: c5.as_mut_ptr(),
                        vx: c6.as_ptr(), vy: c7.as_ptr(), vz: c8.as_ptr(),
                        out_hits: hits.as_mut_ptr(), len: sz as u64, dt,
                        q_min_x: query[0], q_min_y: query[1], q_min_z: query[2],
                        q_max_x: query[3], q_max_y: query[4], q_max_z: query[5],
                    };
                    #[allow(unsafe_code)]
                    let (_, v_ns) = unsafe { bench_fused_step_aabb(&page, abi, &ctx, reps) };
                    let t_p = Instant::now();
                    for _ in 0..reps {
                        black_box(ref_two_pass_step_and_aabb_portable(
                            c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, query,
                        ));
                    }
                    let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                    let a2_ns = if has_avx2 {
                        let t = Instant::now();
                        for _ in 0..reps {
                            black_box(safe_ref_two_pass_step_and_aabb_avx2(
                                c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, query,
                            ));
                        }
                        Some(t.elapsed().as_nanos() as f64 / reps as f64)
                    } else { None };
                    let a512_ns = if has_avx512 {
                        let t = Instant::now();
                        for _ in 0..reps {
                            black_box(safe_ref_two_pass_step_and_aabb_avx512(
                                c0, c1, c2, c3, c4, c5, c6, c7, c8, &mut hits, dt, query,
                            ));
                        }
                        Some(t.elapsed().as_nanos() as f64 / reps as f64)
                    } else { None };
                    (v_ns, p_ns, a2_ns, a512_ns)
                } else {
                    let mut min_x = Vec::with_capacity(sz);
                    let mut min_y = Vec::with_capacity(sz);
                    let mut min_z = Vec::with_capacity(sz);
                    let mut max_x = Vec::with_capacity(sz);
                    let mut max_y = Vec::with_capacity(sz);
                    let mut max_z = Vec::with_capacity(sz);
                    let mut vx = Vec::with_capacity(sz);
                    let mut vy = Vec::with_capacity(sz);
                    let mut vz = Vec::with_capacity(sz);
                    for _ in 0..sz {
                        let x = rng.gen_range(-100.0f32..100.0);
                        let y = rng.gen_range(-100.0f32..100.0);
                        let z = rng.gen_range(-100.0f32..100.0);
                        min_x.push(x);
                        max_x.push(x + rng.gen_range(1.0f32..15.0));
                        min_y.push(y);
                        max_y.push(y + rng.gen_range(1.0f32..15.0));
                        min_z.push(z);
                        max_z.push(z + rng.gen_range(1.0f32..15.0));
                        vx.push(rng.gen_range(-1.0f32..1.0));
                        vy.push(rng.gen_range(-1.0f32..1.0));
                        vz.push(rng.gen_range(-1.0f32..1.0));
                    }
                    let mut v_min_x = min_x.clone();
                    let mut v_min_y = min_y.clone();
                    let mut v_min_z = min_z.clone();
                    let mut v_max_x = max_x.clone();
                    let mut v_max_y = max_y.clone();
                    let mut v_max_z = max_z.clone();
                    let mut v_hits = vec![0u8; sz];
                    let ctx = FusedStepAabbCtx {
                        min_x: v_min_x.as_mut_ptr(), min_y: v_min_y.as_mut_ptr(), min_z: v_min_z.as_mut_ptr(),
                        max_x: v_max_x.as_mut_ptr(), max_y: v_max_y.as_mut_ptr(), max_z: v_max_z.as_mut_ptr(),
                        vx: vx.as_ptr(), vy: vy.as_ptr(), vz: vz.as_ptr(),
                        out_hits: v_hits.as_mut_ptr(), len: sz as u64, dt,
                        q_min_x: query[0], q_min_y: query[1], q_min_z: query[2],
                        q_max_x: query[3], q_max_y: query[4], q_max_z: query[5],
                    };
                    #[allow(unsafe_code)]
                    let (_, v_ns) = unsafe { bench_fused_step_aabb(&page, abi, &ctx, reps) };
                    let mut r_hits = vec![0u8; sz];
                    let t_p = Instant::now();
                    for _ in 0..reps {
                        black_box(ref_two_pass_step_and_aabb_portable(
                            &mut min_x, &mut min_y, &mut min_z, &mut max_x, &mut max_y, &mut max_z,
                            &vx, &vy, &vz, &mut r_hits, dt, query,
                        ));
                    }
                    let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                    let a2_ns = if has_avx2 {
                        let t = Instant::now();
                        for _ in 0..reps {
                            black_box(safe_ref_two_pass_step_and_aabb_avx2(
                                &mut min_x, &mut min_y, &mut min_z, &mut max_x, &mut max_y, &mut max_z,
                                &vx, &vy, &vz, &mut r_hits, dt, query,
                            ));
                        }
                        Some(t.elapsed().as_nanos() as f64 / reps as f64)
                    } else { None };
                    let a512_ns = if has_avx512 {
                        let t = Instant::now();
                        for _ in 0..reps {
                            black_box(safe_ref_two_pass_step_and_aabb_avx512(
                                &mut min_x, &mut min_y, &mut min_z, &mut max_x, &mut max_y, &mut max_z,
                                &vx, &vy, &vz, &mut r_hits, dt, query,
                            ));
                        }
                        Some(t.elapsed().as_nanos() as f64 / reps as f64)
                    } else { None };
                    (v_ns, p_ns, a2_ns, a512_ns)
                };

                let bytes_proc = (sz * 61) as f64;
                let gibs = (bytes_proc / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: if use_slab { format!("{name}[slab]") } else { name.clone() },
                    abi,
                    size: sz,
                    encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us,
                    load_us,
                    verified_ns: v_ns,
                    rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns,
                    rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns,
                    vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns),
                    verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("aabb_compact") {
            for &sz in &sizes {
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
                let query = [-25.0f32, -25.0, -25.0, 25.0, 25.0, 25.0];
                let [c0, c1, c2, c3, c4, c5] = slab.cols();
                let ctx = AabbCompactCtx {
                    min_x: c0.as_ptr(), min_y: c1.as_ptr(), min_z: c2.as_ptr(),
                    max_x: c3.as_ptr(), max_y: c4.as_ptr(), max_z: c5.as_ptr(),
                    entity_ids: ids.as_ptr(), out_ids: out_ids.as_mut_ptr(), len: sz as u64,
                    q_min_x: query[0], q_min_y: query[1], q_min_z: query[2],
                    q_max_x: query[3], q_max_y: query[4], q_max_z: query[5],
                };
                let reps = if sz <= 1024 { iters * 200 } else if sz <= 65536 { iters * 20 } else { iters };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_aabb_compact(&page, abi, &ctx, reps) };
                let mut ref_out = vec![0u32; sz];
                let t_p = Instant::now();
                for _ in 0..reps {
                    black_box(ref_aabb_compact(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, query));
                }
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    for _ in 0..reps {
                        black_box(safe_ref_aabb_compact_avx2(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, query));
                    }
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else { None };
                let a512_ns = if has_avx512 {
                    let t = Instant::now();
                    for _ in 0..reps {
                        black_box(safe_ref_aabb_compact_avx512(c0, c1, c2, c3, c4, c5, &ids, &mut ref_out, query));
                    }
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else { None };
                let gibs = ((sz * 28) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(), abi, size: sz, encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us, load_us, verified_ns: v_ns, rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns, rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns, vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns), verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("gather_mask") {
            for &sz in &sizes {
                let tlen = 4096usize;
                let indices: Vec<u32> = (0..sz).map(|_| rng.gen()).collect();
                let table: Vec<f32> = (0..tlen).map(|_| rng.gen_range(-2.0f32..2.0)).collect();
                let ctx = GatherMaskCtx {
                    indices: indices.as_ptr(), table: table.as_ptr(),
                    idx_len: sz as u64, table_len: tlen as u64,
                };
                let reps = if sz <= 1024 { iters * 200 } else if sz <= 65536 { iters * 20 } else { iters };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_gather_mask(&page, abi, &ctx, reps) };
                let t_p = Instant::now();
                for _ in 0..reps { black_box(ref_gather_mask(&indices, &table)); }
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    for _ in 0..reps { black_box(safe_ref_gather_mask_avx2(&indices, &table)); }
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else { None };
                let gibs = ((sz * 8) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(), abi, size: sz, encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us, load_us, verified_ns: v_ns, rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns, rust_avx512_ns: None,
                    vs_portable: p_ns / v_ns, vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: None, verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("cloth_water") {
            for &sz in &sizes {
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
                    pos_y: pos_y.as_mut_ptr(), vel_y: vel_y.as_mut_ptr(),
                    water_h: water_h.as_ptr(), terrain_h: terrain_h.as_ptr(),
                    vert_ids: vert_ids.as_ptr(), out_splash_ids: splash.as_mut_ptr(),
                    len: sz as u64, gravity_dt: g_dt, dt, buoyancy_dt: buoy, drag_k: drag,
                    zero_f: 0.0, one_f: 1.0, splash_thresh: thresh,
                };
                let reps = if sz <= 1024 { iters * 150 } else if sz <= 65536 { iters * 15 } else { iters };
                #[allow(unsafe_code)]
                let (_, v_ns) = unsafe { bench_cloth_water(&page, abi, &ctx, reps) };
                let t_p = Instant::now();
                for _ in 0..reps {
                    black_box(ref_three_pass_cloth_water_portable(
                        pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy, drag, thresh,
                    ));
                }
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                let a2_ns = if has_avx2 {
                    let t = Instant::now();
                    for _ in 0..reps {
                        black_box(safe_ref_three_pass_cloth_water_avx2(
                            pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy, drag, thresh,
                        ));
                    }
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else { None };
                let a512_ns = if has_avx512 {
                    let t = Instant::now();
                    for _ in 0..reps {
                        black_box(safe_ref_three_pass_cloth_water_avx512(
                            pos_y, vel_y, water_h, terrain_h, &vert_ids, &mut splash, g_dt, dt, buoy, drag, thresh,
                        ));
                    }
                    Some(t.elapsed().as_nanos() as f64 / reps as f64)
                } else { None };
                let gibs = ((sz * 32) as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(), abi, size: sz, encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us, load_us, verified_ns: v_ns, rust_portable_ns: p_ns,
                    rust_avx2_ns: a2_ns, rust_avx512_ns: a512_ns,
                    vs_portable: p_ns / v_ns, vs_avx2: a2_ns.map(|x| x / v_ns),
                    vs_avx512: a512_ns.map(|x| x / v_ns), verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("memcpy_avx512_nt") {
            for &sz in &sizes {
                let src_data: Vec<u8> = (0..sz).map(|_| rng.gen()).collect();
                let src = AlignedBuf::from_slice(&src_data);
                let mut dst = AlignedBuf::<u8>::zeroed(sz);
                let mut ref_dst = AlignedBuf::<u8>::zeroed(sz);
                let reps = if sz <= 1024 { iters * 200 } else if sz <= 65536 { iters * 20 } else if sz <= 4_194_304 { iters } else { (iters / 5).max(5) };
                #[allow(unsafe_code)]
                let (r_v, v_ns) = unsafe { bench_memcpy_raw(&page, abi, dst.as_mut_ptr(), src.as_ptr(), sz, reps) };
                assert_eq!(r_v, ref_memcpy_u8(ref_dst.as_mut_slice(), src.as_slice()));
                let t_p = Instant::now();
                for _ in 0..reps {
                    black_box(ref_memcpy_u8(black_box(ref_dst.as_mut_slice()), black_box(src.as_slice())));
                }
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                let gibs = (sz as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(), abi, size: sz, encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us, load_us, verified_ns: v_ns, rust_portable_ns: p_ns,
                    rust_avx2_ns: None, rust_avx512_ns: None,
                    vs_portable: p_ns / v_ns, vs_avx2: None, vs_avx512: None, verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("memcpy_u8") || name.starts_with("portable_memcpy_u8") {
            for &sz in &sizes {
                let src: Vec<u8> = (0..sz).map(|_| rng.gen::<u8>()).collect();
                let src_buf = GuardedBuffer::from_bytes(&src, 1, true).expect("guarded src");
                let mut dst_buf =
                    GuardedBuffer::from_bytes(&vec![0u8; sz], 1, false).expect("guarded dst");
                let mut ref_dst = vec![0u8; sz];
                let reps = if sz <= 1024 {
                    iters * 200
                } else if sz <= 65536 {
                    iters * 20
                } else {
                    iters
                };
                #[allow(unsafe_code)]
                let (r_v, v_ns) = unsafe { bench_memcpy_u8(&page, abi, &mut dst_buf, &src_buf, sz, reps) };
                assert_eq!(r_v, ref_memcpy_u8(&mut ref_dst, &src));
                let t_p = Instant::now();
                let mut sp = 0u64;
                for _ in 0..reps {
                    sp = sp.wrapping_add(ref_memcpy_u8(black_box(&mut ref_dst), black_box(&src)));
                }
                black_box(sp);
                let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
                let gibs = (sz as f64 / (1024.0 * 1024.0 * 1024.0)) / (v_ns * 1e-9);
                rows.push(BenchRow {
                    kernel: name.clone(),
                    abi,
                    size: sz,
                    encode_us: encode_ns as f64 / 1000.0,
                    cold_verify_us,
                    load_us,
                    verified_ns: v_ns,
                    rust_portable_ns: p_ns,
                    rust_avx2_ns: None,
                    rust_avx512_ns: None,
                    vs_portable: p_ns / v_ns,
                    vs_avx2: None,
                    vs_avx512: None,
                    verified_gib_s: Some(gibs),
                });
            }
        } else if name.starts_with("add_i64") || name.starts_with("const_42") {
            let reps = iters * 50_000;
            let v_ns = if name.starts_with("const_42") {
                #[allow(unsafe_code)]
                unsafe { bench_const0(&page, abi, reps) }
            } else {
                #[allow(unsafe_code)]
                unsafe { bench_scalar2(&page, abi, reps) }
            };
            let t_p = Instant::now();
            let mut sp = 0u64;
            for i in 0..reps as u64 {
                sp = sp.wrapping_add(if name.starts_with("const_42") {
                    ref_const_42()
                } else {
                    ref_add_i64(black_box(i), black_box(42))
                });
            }
            black_box(sp);
            let p_ns = t_p.elapsed().as_nanos() as f64 / reps as f64;
            rows.push(BenchRow {
                kernel: name,
                abi,
                size: 1,
                encode_us: encode_ns as f64 / 1000.0,
                cold_verify_us,
                load_us,
                verified_ns: v_ns,
                rust_portable_ns: p_ns,
                rust_avx2_ns: None,
                rust_avx512_ns: None,
                vs_portable: p_ns / v_ns,
                vs_avx2: None,
                vs_avx512: None,
                verified_gib_s: None,
            });
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    } else {
        println!(
            "{:<22} {:>8} {:>7} {:>10} {:>10} {:>10} {:>10} {:>7} {:>7} {:>7} {:>8}",
            "Kernel",
            "Size",
            "Ver(us)",
            "Ver(ns)",
            "SSE2(ns)",
            "AVX2(ns)",
            "512(ns)",
            "vsSSE2",
            "vsAVX2",
            "vs512",
            "GiB/s"
        );
        println!("{}", "-".repeat(118));
        for r in &rows {
            let f_opt = |v: Option<f64>| v.map(|x| format!("{x:.1}")).unwrap_or_else(|| "-".into());
            let r_opt = |v: Option<f64>| v.map(|x| format!("{x:.2}x")).unwrap_or_else(|| "-".into());
            let gibs = r
                .verified_gib_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into());
            println!(
                "{:<22} {:>8} {:>7.1} {:>10.1} {:>10.1} {:>10} {:>10} {:>6.2}x {:>7} {:>7} {:>8}",
                r.kernel,
                r.size,
                r.cold_verify_us,
                r.verified_ns,
                r.rust_portable_ns,
                f_opt(r.rust_avx2_ns),
                f_opt(r.rust_avx512_ns),
                r.vs_portable,
                r_opt(r.vs_avx2),
                r_opt(r.vs_avx512),
                gibs
            );
        }
    }
    ExitCode::SUCCESS
}

// Safe wrapper bridges into local `baselines` target_feature loops (keeps `#![deny(unsafe_code)]` across kproof-cli!)
fn run_ref_sum_avx2(data: &[u32]) -> u64 {
    crate::baselines::safe_ref_sum_u32_avx2(data)
}
fn run_ref_sum_avx512(data: &[u32]) -> u64 {
    crate::baselines::safe_ref_sum_u32_avx512(data)
}
fn run_ref_dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    crate::baselines::safe_ref_dot_f32_avx2(a, b)
}
fn run_ref_dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    crate::baselines::safe_ref_dot_f32_avx512(a, b)
}
#[allow(clippy::too_many_arguments)]
fn run_ref_aabb_avx2(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    crate::baselines::safe_ref_aabb_overlap_avx2(
        min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q,
    )
}
#[allow(clippy::too_many_arguments)]
fn run_ref_aabb_avx512(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    crate::baselines::safe_ref_aabb_overlap_avx512(
        min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q,
    )
}

fn cmd_worker() -> ExitCode {
    let authorized = std::env::var(kproof_exec::WORKER_INTERNAL_ENV)
        .ok()
        .as_deref()
        == Some("1")
        || std::env::var("KPROOF_ALLOW_UNVERIFIED_WORKER")
            .ok()
            .as_deref()
            == Some("1");
    if !authorized {
        eprintln!(
            "error: `_worker` is an internal subprocess harness (set KPROOF_ALLOW_UNVERIFIED_WORKER=1 only for isolated negative testing)"
        );
        return ExitCode::FAILURE;
    }
    kproof_exec::harden_worker_process();
    let max_in = kproof_exec::MAX_WORKER_INPUT_BYTES as u64;
    let mut input = Vec::new();
    if let Err(e) = std::io::stdin().take(max_in + 1).read_to_end(&mut input) {
        eprintln!("worker stdin error: {e}");
        return ExitCode::FAILURE;
    }
    if input.len() as u64 > max_in {
        eprintln!("worker stdin exceeded MAX_WORKER_INPUT_BYTES ({max_in} bytes)");
        return ExitCode::FAILURE;
    }
    let req: WorkerRequest = match serde_json::from_slice(&input) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("worker json error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = match hex::decode(&req.code_hex) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("worker hex error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // SAFETY: `_worker` is an isolated disposable subprocess with crash-dialog suppression,
    // cleared environment, and OS rlimits; used intentionally for guarded/negative testing.
    #[allow(unsafe_code)]
    match unsafe {
        execute_direct_aligned(
            &bytes,
            req.abi,
            &req.call,
            req.min_align.unwrap_or(1),
            req.rodata_offset,
        )
    } {
        Ok(resp) => {
            let Ok(json) = serde_json::to_string(&resp) else {
                eprintln!("worker json serialize error");
                return ExitCode::FAILURE;
            };
            println!("{}{}", kproof_exec::WORKER_IPC_SENTINEL, json);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("worker exec error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_diag(diag: &kproof_spec::Diagnostic, as_json: bool) {
    if as_json {
        println!("{}", serde_json::to_string_pretty(diag).unwrap());
    } else {
        eprintln!("REJECTED [{:?}]: {}", diag.code, diag.message);
        if let Some(off) = diag.byte_offset {
            eprintln!(
                "  at 0x{off:x}: {}",
                diag.instruction.as_deref().unwrap_or("<unknown>")
            );
        }
        if let Some(exp) = &diag.expected {
            eprintln!("  expected: {exp}");
        }
        if let Some(act) = &diag.actual {
            eprintln!("  actual:   {act}");
        }
        if let Some(hint) = &diag.repair_hint {
            eprintln!("  repair:   {hint}");
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Verify {
            file,
            json,
            disasm,
            cache_dir,
        } => cmd_verify(&file, json, disasm, &cache_dir),
        Cmd::Run {
            file,
            cases,
            seed,
            worker,
            json,
            cache_dir,
        } => {
            if cases == 0 {
                eprintln!("error: --cases must be >= 1");
                return ExitCode::FAILURE;
            }
            cmd_run(&file, cases, seed, worker, json, &cache_dir)
        }
        Cmd::Bench {
            files,
            sizes,
            iters,
            slab,
            json,
            cache_dir,
        } => cmd_bench(&files, &sizes, iters, slab, json, &cache_dir),
        Cmd::Optimize {
            demo_repair,
            target,
            size,
            iters,
            cmd,
            ollama,
            ollama_host,
            json,
            cache_dir,
        } => {
            if let Some(cmd_str) = cmd {
                let prompt = format!(
                    "Synthesize an optimized compact .kasm kernel for target `{}`.",
                    target.as_deref().unwrap_or("sum_u32_avx512")
                );
                match eval::query_external_cmd(&cmd_str, &prompt) {
                    Ok(out_kasm) => {
                        println!("{out_kasm}");
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("external --cmd error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if let Some(model) = ollama {
                let prompt = format!(
                    "Synthesize an optimized compact .kasm kernel for target `{}`.",
                    target.as_deref().unwrap_or("sum_u32_avx512")
                );
                match eval::query_local_ollama(&ollama_host, &model, &prompt) {
                    Ok(out_kasm) => {
                        println!("{out_kasm}");
                        return ExitCode::SUCCESS;
                    }
                    Err(e) => {
                        eprintln!("local --ollama error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if demo_repair {
                let reports = optimize::run_repair_demo();
                let all_ok = reports.iter().all(|r| r.converged);
                if json {
                    println!("{}", serde_json::to_string_pretty(&reports).unwrap());
                } else {
                    for r in &reports {
                        let status = if r.converged { "CONVERGED" } else { "FAILED" };
                        println!(
                            "[{status}] {:<30} attempts={}",
                            r.case_name, r.total_attempts
                        );
                        for h in &r.history {
                            if h.accepted {
                                println!("   attempt {}: ACCEPTED by kproof-verify", h.attempt);
                            } else {
                                println!(
                                    "   attempt {}: REJECTED [{:?}] -> repair: {}",
                                    h.attempt,
                                    h.diag_code.unwrap(),
                                    h.repair_action.as_deref().unwrap_or("none")
                                );
                            }
                        }
                    }
                }
                if !all_ok {
                    return ExitCode::FAILURE;
                }
            }
            if let Some(t) = target {
                match optimize::run_variant_search(&t, size, iters, &cache_dir) {
                    Ok(rep) => {
                        if json {
                            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                        } else {
                            println!(
                                "=== Variant Search: target={} size={} (verified={}/{} rejected={}) ===",
                                rep.target,
                                rep.workload_size,
                                rep.verified_count,
                                rep.total_candidates,
                                rep.rejected_count
                            );
                            println!(
                                "{:<28} {:>5} {:>6} {:>9} {:>10} {:>8} {:>8} {:>8}",
                                "Variant",
                                "Acc",
                                "Unroll",
                                "Ver(us)",
                                "Time(ns)",
                                "vsSSE2",
                                "vsLLVM",
                                "GiB/s"
                            );
                            println!("{}", "-".repeat(92));
                            for c in &rep.candidates {
                                if !c.verified {
                                    let reason = c
                                        .reject_code
                                        .map(|d| format!("{d:?}"))
                                        .unwrap_or_else(|| "UnprovenTermination".into());
                                    println!(
                                        "{:<28} {:>5} {:>6} {:>9.1}   REJECTED ({reason})",
                                        c.variant_name,
                                        c.accumulators,
                                        c.unroll_loads,
                                        c.verify_us
                                    );
                                } else {
                                    println!(
                                        "{:<28} {:>5} {:>6} {:>9.1} {:>10.1} {:>7.2}x {:>7.2}x {:>8.1}",
                                        c.variant_name,
                                        c.accumulators,
                                        c.unroll_loads,
                                        c.verify_us,
                                        c.ns_per_iter.unwrap(),
                                        c.vs_portable.unwrap(),
                                        c.vs_llvm_tier.unwrap(),
                                        c.gib_s.unwrap()
                                    );
                                }
                            }
                            if let Some(w) = &rep.winner {
                                println!(
                                    "WINNER: {} (cached under key {}...)",
                                    w,
                                    &rep.winner_cache_key.as_deref().unwrap_or("")[..16]
                                );
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("optimize error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            ExitCode::SUCCESS
        }
        Cmd::Eval {
            file,
            sizes,
            iters,
            cases,
            force_tier,
            record_playbook,
            json,
            cache_dir,
        } => {
            let tier = match eval::parse_tier_override(&force_tier) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if iters == 0 || cases == 0 {
                eprintln!("error: --iters and --cases must be >= 1");
                return ExitCode::FAILURE;
            }
            let parsed_sizes: Vec<usize> = sizes
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            if parsed_sizes.is_empty() {
                eprintln!("error: --sizes must contain at least one valid integer");
                return ExitCode::FAILURE;
            }
            let rep = eval::run_eval(&file, &parsed_sizes, iters, cases, tier, record_playbook, &cache_dir);
            if json {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            } else {
                println!(
                    "[{}] kernel={} family={} abi={} verify={:.1}us diff={}({} cases) playbook_rank={:?}",
                    rep.status, rep.kernel, rep.family, rep.abi, rep.verify_us, rep.diff_passed, rep.diff_cases, rep.playbook_rank
                );
                if let Some(d) = &rep.diagnostic {
                    print_diag(d, false);
                }
                if let Some(e) = &rep.parse_error {
                    eprintln!("  parse_error: {e}");
                }
                if let Some(ce) = &rep.counterexample {
                    eprintln!("  counterexample: {ce}");
                }
                for b in &rep.benchmarks {
                    println!(
                        "  size={:<8} ver={:>9.1}ns  vsSSE2={:.2}x  vsAVX2={}  vs512={}  {:.1} GiB/s",
                        b.size,
                        b.verified_ns,
                        b.vs_sse2,
                        b.vs_avx2.map(|x| format!("{x:.2}x")).unwrap_or_else(|| "-".into()),
                        b.vs_avx512.map(|x| format!("{x:.2}x")).unwrap_or_else(|| "-".into()),
                        b.gib_s
                    );
                }
            }
            if rep.status == "PASS" {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Cmd::Bindgen { file, lang, out } => {
            let lang_enum = match bindgen::BindgenLang::parse(&lang) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let raw = match read_regular_text_bounded(&file, MAX_CLI_INPUT_BYTES) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let is_kp = file
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| {
                    e.eq_ignore_ascii_case("kp")
                        || e.eq_ignore_ascii_case("kproof")
                        || e.eq_ignore_ascii_case("lll")
                })
                .unwrap_or(false);
            let (artifact, dsl_meta, kasm_companion) = if is_kp {
                let tgt = if devtools::host_supports_full_avx512() {
                    kproof_lang::Target::Avx512
                } else {
                    kproof_lang::Target::Avx2
                };
                let v = match kproof_lang::compile_and_verify_target(&raw, tgt, Abi::host()) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let dm = kproof_lang::extract_kproof_meta(&raw).ok();
                (
                    CandidateArtifact::from_bytes(v.module.contract, &v.code, v.proof),
                    dm,
                    Some(v.kasm_text),
                )
            } else {
                match load_input_module(&file) {
                    Ok((art, _)) => (art, None, None),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            let bytes = match artifact.decode_bytes() {
                Ok(b) => b,
                Err(d) => {
                    print_diag(&d, false);
                    return ExitCode::FAILURE;
                }
            };
            let cert = match kproof_verify::verify(&bytes, &artifact.contract, &artifact.proof_map) {
                Ok(c) => c,
                Err(d) => {
                    print_diag(&d, false);
                    return ExitCode::FAILURE;
                }
            };
            if cert.termination != kproof_spec::TerminationStatus::Proven {
                eprintln!(
                    "bindgen error: kernel '{}' termination is {:?} (only Proven-terminating kernels are allowed in generated bindings)",
                    artifact.contract.name, cert.termination
                );
                return ExitCode::FAILURE;
            }
            match bindgen::generate_binding_with_meta(&artifact, &cert, lang_enum, &out, dsl_meta.as_ref()) {
                Ok(mut paths) => {
                    if let Some(kasm_txt) = kasm_companion {
                        let kasm_path = out.with_extension("kasm");
                        if let Err(e) = std::fs::write(&kasm_path, kasm_txt) {
                            eprintln!("bindgen error: failed to write companion kasm '{}': {e}", kasm_path.display());
                            return ExitCode::FAILURE;
                        }
                        paths.push(kasm_path.display().to_string());
                    }
                    println!("BINDGEN OK ({lang}): {}", paths.join(", "));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("bindgen error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Cmd::Playbook {
            family,
            limit,
            json,
            cache_dir,
        } => {
            let store = match VerifiedStore::open(&cache_dir) {
                Ok(s) => s,
                Err(d) => {
                    print_diag(&d, json);
                    return ExitCode::FAILURE;
                }
            };
            let entries = store.top_playbook(family.as_deref(), limit);
            if json {
                println!("{}", serde_json::to_string_pretty(&entries).unwrap());
            } else if entries.is_empty() {
                println!("Playbook Memory is empty (run `kproof eval <file> --record-playbook` to populate).");
            } else {
                for (i, e) in entries.iter().enumerate() {
                    println!(
                        "#{:<2} {:<28} family={:<15} size={:<8} ver={:>9.1}ns vsSSE2={:.2}x vs512={:.2}x",
                        i + 1, e.kernel_name, e.family, e.workload_size, e.verified_ns, e.speedup_vs_sse2, e.speedup_vs_avx512
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Cmd::Init { dir, lang, template } => devtools::cmd_init(&dir, &lang, &template),
        Cmd::Explain { file, target } => devtools::cmd_explain(&file, &target),
        Cmd::Doctor { dir, json } => devtools::cmd_doctor(&dir, json, perf_lint),
        Cmd::Compile {
            file,
            target,
            out,
            print,
        } => devtools::cmd_compile(&file, &target, out.as_deref(), print),
        Cmd::BenchKernel {
            file,
            elems,
            inner,
            iters,
            sweep,
        } => devtools::cmd_bench_kernel(&file, elems, inner, iters, sweep),
        Cmd::Diff {
            before,
            after,
            elems,
            inner,
            iters,
        } => devtools::cmd_diff(&before, &after, elems, inner, iters),
        Cmd::Worker => cmd_worker(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kproof_exec::KernelDispatcher;
    use kproof_spec::{
        Gpr, InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, RegionDecl,
        RegionPerm, ReturnDecl, SymFact,
    };
    use std::collections::BTreeMap;

    #[test]
    fn portable_kasm_verifies_and_executes_both_win64_and_sysv64() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let raw = std::fs::read_to_string(
            root.join("examples/kernels/portable_sum_u32_avx512.portable.json"),
        )
        .expect("read portable json");
        let data: Vec<u32> = (0..131).map(|i| i * 29 + 5).collect();
        let want = ref_sum_u32(&data);

        for abi in [Abi::Win64, Abi::SysV64] {
            let (module, bytes, proof) = encode_portable_kasm(&raw, abi).expect("lower+encode");
            let cert = kproof_verify::verify(&bytes, &module.contract, &proof)
                .expect("portable kernel must verify under both Win64 and SysV64");
            assert_eq!(cert.abi, abi);
            if host_supports_all(&module.contract.required_features) {
                #[allow(unsafe_code)]
            let resp = unsafe { kproof_exec::execute_direct(&bytes, abi, &WorkerCall::SumU32 { data: data.clone() }) }
                    .expect("native exec");
                assert_eq!(resp.return_value, want);
            }
        }
    }

    #[test]
    fn kproof_runtime_in_memory_registry_and_zero_copy_handles() {
        use kproof_runtime::{AabbOverlapHandle, RuntimeRegistry, SumU32Handle};
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let reg = RuntimeRegistry::new();

        // Register portable kernel through RuntimeRegistry (fall back to AVX2/scalar sum_u32 on non-AVX-512 hosts)
        let raw_portable = std::fs::read_to_string(
            root.join("examples/kernels/portable_sum_u32_avx512.portable.json"),
        )
        .expect("read portable");
        let (mod_p, bytes_p, proof_p) = encode_portable_kasm(&raw_portable, Abi::host()).expect("lower");
        kproof_verify::verify(&bytes_p, &mod_p.contract, &proof_p).expect("verify portable avx512");

        let (k_sum, sum_contract) = if host_supports_all(&mod_p.contract.required_features) {
            let k = reg
                .register_portable_variants("sum_u32", &[raw_portable.as_str()])
                .expect("register portable");
            (k, mod_p.contract.clone())
        } else {
            let portable_scalar = "kernel sum_u32_portable_scalar\nabi portable\nfeatures none\nreturns u64\n\
                 region arr ro elem=4 len=n\nparam ptr ptr(arr)\nparam n u64(0..=1048576)\n\
                 entry:\n  xor0 ret0\n  xor0 arg2\n\
                 loop:\n  @inv reg arg0 = ptr(arr, 0)\n  @inv reg arg1 = eq(n)\n  @inv reg arg2 = scalar\n  @inv reg ret0 = scalar\n  @inv fact arg2 <= n\n  @inv var n - arg2\n\
                   cmp arg2, arg1\n  jae done\n  ld32 tmp0, [arg0 + arg2*4]\n  add ret0, tmp0\n  add arg2, 1\n  jmp loop\n\
                 done:\n  ret\n";
            reg.register_kasm_text_variants("sum_u32", &[portable_scalar])
                .expect("register portable scalar sum_u32")
        };

        // Measure in-memory lookup (should be sub-microsecond, eliminating disk JSON penalty!)
        let t0 = Instant::now();
        for _ in 0..1000 {
            let hit = reg.get("sum_u32").expect("hit");
            black_box(hit);
        }
        let avg_lookup_ns = t0.elapsed().as_nanos() as f64 / 1000.0;
        assert!(
            avg_lookup_ns < 5_000.0,
            "in-memory registry lookup unexpectedly slow: {avg_lookup_ns}ns"
        );

        let sum_handle = SumU32Handle::new(k_sum, &sum_contract).expect("handle");
        let data: Vec<u32> = (0..500).map(|i| i * 3 + 1).collect();
        assert_eq!(sum_handle.sum(&data).unwrap(), ref_sum_u32(&data));

        // Register pinned AVX-512 AABB handle and verify zero-copy + precondition rejection!
        let raw_aabb = std::fs::read_to_string(
            root.join("examples/kernels/aabb_overlap_avx512_pinned.kasm.json"),
        )
        .expect("read aabb pinned");
        let mod_aabb: KasmModule = serde_json::from_str(&raw_aabb).expect("parse aabb");
        let (b_aabb, p_aabb) = encode_kasm(&mod_aabb).expect("encode aabb");
        kproof_verify::verify(&b_aabb, &mod_aabb.contract, &p_aabb).expect("verify aabb");
        if host_supports_all(&mod_aabb.contract.required_features) {
            let k_aabb = reg
                .register_kasm_variants("aabb", &[&mod_aabb])
                .expect("register pinned aabb");
            let aabb_handle = AabbOverlapHandle::new(k_aabb, &mod_aabb.contract).expect("handle");

            let min_x = vec![0.0f32; 33];
            let max_x = vec![2.0f32; 33];
            let mut hits = vec![0u8; 33];
            let count = aabb_handle
                .overlap_3d(
                    &min_x,
                    &min_x,
                    &min_x,
                    &max_x,
                    &max_x,
                    &max_x,
                    &mut hits,
                    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
                )
                .expect("zero-copy overlap");
            assert_eq!(count, 33);

            // Precondition check: mismatched slice length must return Err(Precondition) safely!
            let bad_hits = &mut hits[..10];
            assert!(aabb_handle
                .overlap_3d(
                    &min_x,
                    &min_x,
                    &min_x,
                    &max_x,
                    &max_x,
                    &max_x,
                    bad_hits,
                    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
                )
                .is_err());
        }
    }

    #[test]
    fn optimizer_repair_loop_converges_on_all_4_fault_classes() {
        let reports = optimize::run_repair_demo();
        assert_eq!(reports.len(), 4);
        for r in &reports {
            assert!(
                r.converged,
                "repair case '{}' failed to converge: {:?}",
                r.case_name, r.history
            );
            assert_eq!(r.total_attempts, 2);
        }
    }

    #[test]
    fn compact_kasm_text_roundtrip_and_dual_abi_phase4_kernels() {
        use kproof_encode::encode_kasm_text;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let kernels = [
            "examples/kernels/sum_u32_avx512_4acc.kasm",
            "examples/kernels/aabb_compact_avx512.kasm",
            "examples/kernels/gather_mask_avx2.kasm",
            "examples/kernels/memcpy_avx512_nt.kasm",
            "examples/kernels/cloth_water_interact_avx512.kasm",
            "examples/kernels/cloth_hinge_avx512.kasm",
            "examples/kernels/obb_min_dist_avx512.kasm",
            "examples/kernels/obb_min_dist_avx2.kasm",
        ];
        for rel in kernels {
            let src = std::fs::read_to_string(root.join(rel)).expect(rel);
            for abi in [Abi::Win64, Abi::SysV64] {
                let (m1, b1, p1) = encode_kasm_text(&src, abi)
                    .unwrap_or_else(|e| panic!("encode failed for {rel} ({abi}): {e}"));
                let cert1 = kproof_verify::verify(&b1, &m1.contract, &p1)
                    .unwrap_or_else(|d| panic!("verify failed for {rel} ({abi}): {d:?}"));
                assert_eq!(cert1.abi, abi);
                assert_eq!(cert1.termination, kproof_spec::TerminationStatus::Proven);
                if rel.ends_with("cloth_hinge_avx512.kasm")
                    || rel.ends_with("obb_min_dist_avx512.kasm")
                    || rel.ends_with("obb_min_dist_avx2.kasm")
                {
                    let hints = perf_lint(&b1, &m1.contract, &p1, None);
                    let severe: Vec<_> = hints
                        .into_iter()
                        .filter(|h| {
                            h.contains("vdivps")
                                || h.contains("vsqrtps")
                                || h.contains("vzeroupper")
                                || h.contains("GPR->vector")
                                || h.contains("narrow 128-bit")
                        })
                        .collect();
                    assert!(severe.is_empty(), "unexpected severe perf hints for {rel} ({abi}): {severe:?}");
                }

                // Lossless format_kasm -> parse_kasm_text round-trip produces identical machine bytes!
                let formatted = kproof_encode::format_kasm(&m1);
                let (m2, b2, p2) = encode_kasm_text(&formatted, abi)
                    .unwrap_or_else(|e| panic!("roundtrip failed for {rel}: {e}"));
                assert_eq!(b1, b2, "roundtrip bytes mismatch for {rel}");
                assert_eq!(p1, p2, "roundtrip proof mismatch for {rel}");
                assert_eq!(m1.contract, m2.contract);
            }
        }

        // Verify perf_lint catches vdivps-in-loop and missing vzeroupper
        let lint_bad = r#"
kernel bad_perf_demo
abi portable
features avx2, avx512f
returns void
region buf rw elem=4 len=len
param p ptr(buf)
param len u64(0..=1024)
entry:
  xor0 tmp0
  vzero zmm0
loop:
  @inv reg arg0 = ptr(buf, 0)
  @inv reg arg1 = eq(len)
  @inv reg tmp0 = scalar
  @inv vec zmm0
  @inv fact tmp0 <= len
  @inv var len - tmp0
  lea tmp1, [tmp0 + 16]
  cmp tmp1, arg1
  ja done
  vmovups zmm1, [arg0 + tmp0*4]
  vdivps zmm1, zmm1, zmm0
  vmovups [arg0 + tmp0*4], zmm1
  add tmp0, 16
  jmp loop
done:
  ret
"#;
        let (ml, bl, pl, smap) = encode_kasm_text_with_map(lint_bad, Abi::host()).unwrap();
        assert!(kproof_verify::verify(&bl, &ml.contract, &pl).is_ok());
        let hints = perf_lint(&bl, &ml.contract, &pl, Some(&smap));
        assert!(
            hints.iter().any(|h| h.contains("vdivps") && h.contains("line ")),
            "expected vdivps-in-loop hint, got {hints:?}"
        );
        assert!(
            hints.iter().any(|h| h.contains("vzeroupper")),
            "expected missing vzeroupper hint, got {hints:?}"
        );
    }

    #[test]
    fn staggered_soa_eliminates_65536_4k_aliasing_and_runtime_handles_work() {
        use kproof_runtime::{
            AabbCompactHandle, ClothWaterHandle, GatherMaskHandle, RuntimeRegistry,
            StreamingCopyHandle,
        };
        let slab = StaggeredSoa::<f32, 10>::zeroed(65536);
        assert!(
            !slab.has_4k_aliasing(),
            "StaggeredSoa must eliminate 4K aliasing across all 10 columns at 65,536"
        );
        assert_eq!(slab.col(0).as_ptr() as usize % 64, 0);
        assert_eq!(slab.col(9).as_ptr() as usize % 64, 0);

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let reg = RuntimeRegistry::new();

        // 1 & 2. Cloth + Water fused handle and AABB compact handle (always verify; execute on AVX-512 hosts)
        let src_cw = std::fs::read_to_string(
            root.join("examples/kernels/cloth_water_interact_avx512.kasm"),
        )
        .unwrap();
        let (mcw, bcw, pcw) = kproof_encode::encode_kasm_text(&src_cw, Abi::host()).unwrap();
        kproof_verify::verify(&bcw, &mcw.contract, &pcw).expect("verify cloth_water");

        let src_ac = std::fs::read_to_string(
            root.join("examples/kernels/aabb_compact_avx512.kasm"),
        )
        .unwrap();
        let (mac, bac, pac) = kproof_encode::encode_kasm_text(&src_ac, Abi::host()).unwrap();
        kproof_verify::verify(&bac, &mac.contract, &pac).expect("verify aabb_compact");

        if host_supports_all(&[CpuFeature::Avx512F]) {
            let (k_cw, c_cw) = reg
                .register_kasm_text_variants("cloth_water", &[&src_cw])
                .expect("register cloth_water");
            let h_cw = ClothWaterHandle::new(k_cw, &c_cw).unwrap();
            let mut pos_y = vec![0.2f32; 35];
            let mut vel_y = vec![-0.5f32; 35];
            let water_h = vec![0.8f32; 35];
            let terrain_h = vec![-1.0f32; 35];
            let vert_ids: Vec<u32> = (0..35).collect();
            let mut splash = vec![0u32; 35];
            let mut r_pos = pos_y.clone();
            let mut r_vel = vel_y.clone();
            let mut r_sp = vec![0u32; 35];
            let want = ref_cloth_water_exact(
                &mut r_pos, &mut r_vel, &water_h, &terrain_h, &vert_ids, &mut r_sp,
                -0.15, 0.016, 0.25, 0.1, 0.05,
            ) as usize;
            let got = h_cw
                .step_and_splash(
                    &mut pos_y, &mut vel_y, &water_h, &terrain_h, &vert_ids, &mut splash,
                    -0.15, 0.016, 0.25, 0.1, 0.05,
                )
                .unwrap();
            assert_eq!(got, want);
            assert_eq!(splash[..got], r_sp[..want]);

            let (k_ac, c_ac) = reg
                .register_kasm_text_variants("aabb_compact", &[&src_ac])
                .unwrap();
            let h_ac = AabbCompactHandle::new(k_ac, &c_ac).unwrap();
            let min_x = vec![0.0f32; 19];
            let max_x = vec![2.0f32; 19];
            let ids: Vec<u32> = (100..119).collect();
            let mut out_ids = vec![0u32; 19];
            let cnt = h_ac
                .compact_ids(&min_x, &min_x, &min_x, &max_x, &max_x, &max_x, &ids, &mut out_ids, [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
                .unwrap();
            assert_eq!(cnt, 19);
            assert_eq!(&out_ids[..19], &ids[..]);
        }

        // 3. Gather mask handle (AVX2 — runs on all modern x86-64 hosts!)
        let src_gm = std::fs::read_to_string(
            root.join("examples/kernels/gather_mask_avx2.kasm"),
        )
        .unwrap();
        let (k_gm, c_gm) = reg
            .register_kasm_text_variants("gather_mask", &[&src_gm])
            .unwrap();
        let h_gm = GatherMaskHandle::new(k_gm, &c_gm).unwrap();
        let indices = vec![0u32, 7, 15, 99999, 42];
        let table = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let got_sum = h_gm.gather_sum(&indices, &table).unwrap();
        assert!(fp_matches(got_sum, ref_gather_mask(&indices, &table), c_gm.fp_policy));

        // 4. Streaming copy handle (always verify; execute on AVX-512 hosts)
        let src_nt = std::fs::read_to_string(
            root.join("examples/kernels/memcpy_avx512_nt.kasm"),
        )
        .unwrap();
        let (mnt, bnt, pnt) = kproof_encode::encode_kasm_text(&src_nt, Abi::host()).unwrap();
        kproof_verify::verify(&bnt, &mnt.contract, &pnt).expect("verify memcpy_nt");
        if host_supports_all(&[CpuFeature::Avx512F]) {
            let (k_nt, c_nt) = reg
                .register_kasm_text_variants("memcpy_nt", &[&src_nt])
                .unwrap();
            let h_nt = StreamingCopyHandle::new(k_nt, &c_nt).unwrap();
            let a_src = AlignedBuf::from_slice(&vec![0xABu8; 321]);
            let mut a_dst = AlignedBuf::<u8>::zeroed(321);
            assert_eq!(h_nt.copy_aligned(a_dst.as_mut_slice(), a_src.as_slice()).unwrap(), 321);
            assert_eq!(a_dst.as_slice(), a_src.as_slice());
            // Unaligned subslice (+1 byte) MUST be safely rejected by StreamingCopyHandle!
            assert!(h_nt.copy_aligned(&mut a_dst.as_mut_slice()[1..], &a_src.as_slice()[1..]).is_err());
        }
    }

    #[test]
    fn force_tier_override_eval_playbook_and_bindgen_work() {
        use kproof_runtime::RuntimeRegistry;
        use kproof_spec::CpuTierOverride;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let load = |rel: &str| {
            let (art, _) = load_input_module(&root.join(rel)).expect("load");
            (art.decode_bytes().unwrap(), art.contract, art.proof_map)
        };
        let (b_sc, c_sc, p_sc) = load("examples/kernels/sum_u32_unrolled4.kasm.json");
        let (b_a2, c_a2, p_a2) = load("examples/kernels/sum_u32_avx2_4acc.kasm.json");
        let (b_512, c_512, p_512) = load("examples/kernels/sum_u32_avx512_4acc.kasm");

        let reg_a2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
        let picked_a2 = reg_a2
            .register_variants("sum", &[(&b_sc, &c_sc, &p_sc), (&b_a2, &c_a2, &p_a2), (&b_512, &c_512, &p_512)])
            .expect("avx2 tier");
        assert_eq!(picked_a2.name(), "sum_u32_avx2_4acc");

        let reg_sc = RuntimeRegistry::with_tier_override(CpuTierOverride::Scalar);
        let picked_sc = reg_sc
            .register_variants("sum", &[(&b_sc, &c_sc, &p_sc), (&b_a2, &c_a2, &p_a2), (&b_512, &c_512, &p_512)])
            .expect("scalar tier");
        assert_eq!(picked_sc.name(), "sum_u32_unrolled4");

        // Test `kproof eval` + Playbook Memory + `kproof bindgen` across all 4 languages in temp dir
        let tmp = std::env::temp_dir().join("kproof_phase4_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let rep = eval::run_eval(
            &root.join("examples/kernels/cloth_water_interact_avx512.kasm"),
            &[1024],
            5,
            30,
            CpuTierOverride::Auto,
            true,
            &tmp,
        );
        if host_supports_all(&[CpuFeature::Avx512F]) {
            assert_eq!(rep.status, "PASS");
            assert!(rep.diff_passed);
            assert_eq!(rep.playbook_rank, Some(1));
            let store = VerifiedStore::open(&tmp).unwrap();
            assert_eq!(store.top_playbook(Some("cloth_water"), 5).len(), 1);
        } else {
            assert_eq!(rep.status, "VERIFIED_UNSUPPORTED_ON_TIER");
            // On AVX2-only hosts, also verify end-to-end Playbook recording with an AVX2 kernel!
            let rep_gm = eval::run_eval(
                &root.join("examples/kernels/gather_mask_avx2.kasm"),
                &[1024],
                5,
                30,
                CpuTierOverride::Auto,
                true,
                &tmp,
            );
            assert_eq!(rep_gm.status, "PASS");
            assert!(rep_gm.diff_passed);
            let store = VerifiedStore::open(&tmp).unwrap();
            assert_eq!(store.top_playbook(Some("gather_mask"), 5).len(), 1);
        }

        let (art, _) = load_input_module(&root.join("examples/kernels/cloth_water_interact_avx512.kasm")).unwrap();
        let bytes = art.decode_bytes().unwrap();
        let cert = kproof_verify::verify(&bytes, &art.contract, &art.proof_map).unwrap();
        let out_p = tmp.join("gen_cloth.h");
        let files = bindgen::generate_binding(&art, &cert, bindgen::BindgenLang::C, &out_p).expect("c bindgen");
        assert_eq!(files.len(), 3);
        assert!(out_p.exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dual_abi_sum_u32_verifies_and_executes_both_win64_and_sysv64() {
        for abi in [Abi::Win64, Abi::SysV64] {
            let ptr_reg = abi.arg_regs()[0];
            let len_reg = abi.arg_regs()[1];
            let mut inv_regs = BTreeMap::new();
            inv_regs.insert(
                Gpr::Rax,
                InvariantReg::Scalar {
                    min_u64: 0,
                    max_u64: u64::MAX,
                    mod_align: 1,
                },
            );
            inv_regs.insert(
                ptr_reg,
                InvariantReg::PtrConst {
                    region: "r0".into(),
                    offset_bytes: 0,
                },
            );
            inv_regs.insert(
                len_reg,
                InvariantReg::EqParam {
                    param: "len".into(),
                },
            );
            inv_regs.insert(
                Gpr::R8,
                InvariantReg::Scalar {
                    min_u64: 0,
                    max_u64: u64::MAX,
                    mod_align: 1,
                },
            );

            let module = KasmModule {
                contract: kproof_spec::Contract {
                    name: format!("sum_u32_{abi}"),
                    abi,
                    required_features: vec![],
                    fp_policy: FpPolicy::ExactBits,
                    params: vec![
                        ParamDecl {
                            name: "ptr".into(),
                            kind: ParamKind::Ptr {
                                region: "r0".into(),
                            },
                        },
                        ParamDecl {
                            name: "len".into(),
                            kind: ParamKind::Scalar {
                                bits: 64,
                                min_u64: 0,
                                max_u64: 1 << 30,
                            },
                        },
                    ],
                    regions: vec![RegionDecl {
                        id: "r0".into(),
                        perm: RegionPerm::ReadOnly,
                        elem_size: 4,
                        len_param: "len".into(),
                        disjoint_from: vec![],
                        align_bytes: 1,
                    }],
                    returns: ReturnDecl::Scalar { bits: 64 },
                    max_bytes: 4096,
                },
                blocks: vec![
                    kproof_encode::KasmBlock {
                        label: "entry".into(),
                        invariant: None,
                        insns: vec![
                            kproof_encode::KasmInsn::XorZero { reg: Gpr::Rax },
                            kproof_encode::KasmInsn::XorZero { reg: Gpr::R8 },
                        ],
                    },
                    kproof_encode::KasmBlock {
                        label: "loop_hdr".into(),
                        invariant: Some(LoopInvariant {
                            regs: inv_regs,
                            vec_regs: vec![],
                            mask_regs: vec![],
                            saved_stack: vec![],
                            saved_xmm: vec![],
                            facts: vec![SymFact::RegLeParam {
                                reg: Gpr::R8,
                                param: "len".into(),
                            }],
                            variant: Some(LoopVariant::ParamMinusReg {
                                param: "len".into(),
                                reg: Gpr::R8,
                            }),
                        }),
                        insns: vec![
                            kproof_encode::KasmInsn::Cmp64 {
                                lhs: Gpr::R8,
                                rhs: len_reg,
                            },
                            kproof_encode::KasmInsn::Jcc {
                                cond: kproof_encode::KasmCond::Ae,
                                target: "done".into(),
                            },
                            kproof_encode::KasmInsn::LoadU32 {
                                dst: Gpr::R9,
                                mem: kproof_encode::KasmMem {
                                    base: ptr_reg,
                                    index: Some((Gpr::R8, 4)),
                                    disp: 0,
                                },
                            },
                            kproof_encode::KasmInsn::Add64 {
                                dst: Gpr::Rax,
                                src: Gpr::R9,
                            },
                            kproof_encode::KasmInsn::AddImm64 {
                                dst: Gpr::R8,
                                imm: 1,
                            },
                            kproof_encode::KasmInsn::Jmp {
                                target: "loop_hdr".into(),
                            },
                        ],
                    },
                    kproof_encode::KasmBlock {
                        label: "done".into(),
                        invariant: None,
                        insns: vec![kproof_encode::KasmInsn::Ret],
                    },
                ],
            };

            let (bytes, proof) = encode_kasm(&module).expect("encode");
            let cert = kproof_verify::verify(&bytes, &module.contract, &proof)
                .expect("dual-ABI verification must pass");
            assert_eq!(cert.abi, abi);
            assert_eq!(cert.termination, kproof_spec::TerminationStatus::Proven);

            let data = vec![10u32, 20, 30, 40, u32::MAX];
            #[allow(unsafe_code)]
            let resp = unsafe { kproof_exec::execute_direct(&bytes, abi, &WorkerCall::SumU32 { data: data.clone() }) }
                .expect("native exec under ABI");
            assert_eq!(resp.return_value, ref_sum_u32(&data));
        }
    }

    #[test]
    fn kernel_dispatcher_verifies_and_picks_best_host_simd_variant() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let load = |rel: &str| {
            let (art, _) = load_input_module(&root.join(rel)).expect("load kernel");
            let bytes = art.decode_bytes().expect("hex");
            (bytes, art.contract, art.proof_map)
        };
        let (b_scalar, c_scalar, p_scalar) = load("examples/kernels/sum_u32_unrolled4.kasm.json");
        let (b_avx2, c_avx2, p_avx2) = load("examples/kernels/sum_u32_avx2.kasm.json");
        let (b_512, c_512, p_512) = load("examples/kernels/sum_u32_avx512.kasm.json");

        let selected = KernelDispatcher::select_best(&[
            (&b_scalar, &c_scalar, &p_scalar),
            (&b_avx2, &c_avx2, &p_avx2),
            (&b_512, &c_512, &p_512),
        ])
        .expect("dispatcher must select best verified variant");

        if host_supports_all(&c_512.required_features) {
            assert_eq!(selected.name(), "sum_u32_avx512");
        } else if host_supports_all(&c_avx2.required_features) {
            assert_eq!(selected.name(), "sum_u32_avx2");
        } else {
            assert_eq!(selected.name(), "sum_u32_unrolled4");
        }

        let data: Vec<u32> = (0..257).map(|i| i * 17 + 3).collect();
        let guarded = GuardedBuffer::from_u32_slice(&data, true).expect("guarded");
        #[allow(unsafe_code)]
        let (got, _) = unsafe { bench_sum_u32(selected.code_page(), selected.abi(), &guarded, data.len(), 1) };
        assert_eq!(got, ref_sum_u32(&data));
    }

    #[test]
    fn v06_devtools_init_doctor_compile_bench_and_encoder_ergonomics_work() {
        // 1. Test @off(field), hex vconst, vband/vbxor/vselect_lt, and depth-2 @inv auto
        let nested_kasm = r#"
kernel nested_auto_test
abi portable
features avx2, fma, avx512f
returns void

region pts ro elem=4 len=n disjoint=out
region ref_v ro elem=4 len=m disjoint=out
region out rw elem=4 len=n disjoint=pts,ref_v

param ctx ctx {
  +0  pts   ptr(pts)
  +8  ref_v ptr(ref_v)
  +16 out   ptr(out)
  +24 n     u64(0..=65536)
  +32 m     u64(0..=1024)
}

let p_pts = arg1
let p_ref = arg2
let p_out = arg3
let n_end = saved0
let m_end = saved1
let idx   = ret0
let s_idx = tmp0
let nxt   = tmp1

entry:
  push n_end
  push m_end
  ld64 p_pts, [arg0 + @off(pts)]
  ld64 p_ref, [arg0 + @off(ref_v)]
  ld64 p_out, [arg0 + @off(out)]
  ld64 n_end, [arg0 + @off(n)]
  ld64 m_end, [arg0 + @off(m)]
  vconst zmm0, 0x7fffffff
  xor0 idx

outer:
  @inv auto
  @inv fact idx <= n
  @inv var n - idx
  lea nxt, [idx + 16]
  cmp nxt, n_end
  ja done
  vmovups zmm1, [p_pts + idx*4 + 0]
  vconst zmm2, 1.0e9
  xor0 s_idx

inner:
  @inv auto
  @inv fact s_idx <= m
  @inv var m - s_idx
  cmp s_idx, m_end
  jae inner_done
  vbroadcastss zmm3, [p_ref + s_idx*4 + 0]
  vsubps zmm3, zmm1, zmm3
  vband zmm3, zmm3, zmm0
  vselect_lt zmm2, zmm3, zmm2, zmm3, zmm2, k1
  add s_idx, 1
  jmp inner

inner_done:
  vmovups [p_out + idx*4 + 0], zmm2
  add idx, 16
  jmp outer

done:
  vzeroupper
  pop m_end
  pop n_end
  ret
"#;
        for abi in [Abi::Win64, Abi::SysV64] {
            let (m, bytes, proof, _) = encode_kasm_text_with_map(nested_kasm, abi).expect("encode nested");
            let cert = kproof_verify::verify(&bytes, &m.contract, &proof).expect("verify depth-2 @inv auto + @off");
            assert_eq!(cert.loop_count, 2);
            assert_eq!(cert.termination, kproof_spec::TerminationStatus::Proven);
        }

        // 2. Test `kproof init`, `kproof doctor`, `kproof compile`, `kproof bench-kernel`
        let tmp = std::env::temp_dir().join("kproof_v06_devtools_test");
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(devtools::cmd_init(&tmp, "python", "elementwise"), ExitCode::SUCCESS);
        assert!(tmp.join("kernels/saxpy.kp").exists());
        assert!(tmp.join("kernels/saxpy_avx512.kasm").exists());
        assert!(tmp.join("kernels/saxpy_avx2.kasm").exists());
        assert!(tmp.join("main.py").exists());
        assert_eq!(devtools::cmd_explain(&tmp.join("kernels/saxpy.kp"), "avx512"), ExitCode::SUCCESS);
        assert_eq!(devtools::cmd_doctor(&tmp, false, perf_lint), ExitCode::SUCCESS);
        assert_eq!(
            devtools::cmd_compile(&tmp.join("kernels/saxpy.kp"), "both", Some(&tmp.join("out")), false),
            ExitCode::SUCCESS
        );
        assert!(tmp.join("out/saxpy_avx512.kasm").exists());
        assert!(tmp.join("out/saxpy_avx2.kasm").exists());
        assert_eq!(
            devtools::cmd_bench_kernel(&tmp.join("kernels/saxpy.kp"), 4096, 8, 5, false),
            ExitCode::SUCCESS
        );
        assert_eq!(
            devtools::cmd_diff(
                &tmp.join("kernels/saxpy.kp"),
                &tmp.join("kernels/saxpy.kp"),
                4096,
                8,
                3,
            ),
            ExitCode::SUCCESS
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave1b_cli_eval_bindgen_and_dos_regressions() {
        let tmp = std::env::temp_dir().join("kproof_wave1b_regressions");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. S1: `sum_u32_*` kernel declaring elem=8 MUST be rejected by eval (never executed with 4B buffer!)
        let bad_sum = tmp.join("sum_u32_mismatch.kasm");
        std::fs::write(
            &bad_sum,
            "kernel sum_u32_mismatch\nabi portable\nreturns u64\n\
             region r0 ro elem=8 len=len\n\
             param ptr ptr(r0)\nparam len u64(0..=1048576)\n\
             entry:\n  xor0 ret0\n  ret\n",
        )
        .unwrap();
        let rep = eval::run_eval(&bad_sum, &[64], 5, 5, kproof_spec::CpuTierOverride::Auto, false, &tmp);
        assert_eq!(
            rep.status, "CONTRACT_MISMATCH",
            "S1: elem_size=8 sum_u32 must be rejected as CONTRACT_MISMATCH, got {:?}",
            rep.status
        );

        // 2. ContextStruct with explicit byte gap (+0, +16) emits explicit `_kproof_pad_0[8]`,
        //    compile-time `offsetof` asserts, and `kproof_make_bufs_*` in C!
        let gap_kasm = "kernel gap_ctx_test\nabi portable\nreturns void\n\
            region x ro elem=4 len=n\nregion y rw elem=4 len=n disjoint=x\n\
            param ctx ctx {\n  +0 x ptr(x)\n  +16 y ptr(y)\n  +24 n u64(1..=1000)\n}\n\
            entry:\n  ret\n";
        let (m_gap, b_gap, p_gap, _) = encode_kasm_text_with_map(gap_kasm, Abi::host()).unwrap();
        let c_gap = kproof_verify::verify(&b_gap, &m_gap.contract, &p_gap).unwrap();
        let art_gap = CandidateArtifact::from_bytes(m_gap.contract, &b_gap, p_gap);

        let c_gap_p = tmp.join("gap_ctx_test.h");
        bindgen::generate_binding(&art_gap, &c_gap, bindgen::BindgenLang::C, &c_gap_p).unwrap();
        let c_gap_src = std::fs::read_to_string(&c_gap_p).unwrap();
        assert!(c_gap_src.contains("uint8_t _kproof_pad_0[8];"), "missing explicit gap pad:\n{c_gap_src}");
        assert!(c_gap_src.contains("offsetof(GapCtxTestCtx, y) == 16"), "missing offsetof assert");
        assert!(c_gap_src.contains("kproof_make_bufs_gap_ctx_test("), "missing make_bufs helper");

        // 3. S6b & S6c: Unroll AST-node blowup and deep binary-chain stack overflow both fail cleanly!
        let mut big_expr = String::from("x[i]");
        for _ in 0..40 {
            big_expr.push_str(" + x[i]");
        }
        let unroll_bomb = format!(
            "kernel bomb(x: f32[n], y: mut f32[n], n: len) {{\n\
               for i in 0..n {{\n\
                 let mut s = 0.0;\n\
                 for a in 0..32 {{ for b in 0..32 {{ s = s + ({big_expr}); }} }}\n\
                 y[i] = s;\n\
               }}\n\
             }}\n"
        );
        let t0 = Instant::now();
        let bomb_res = kproof_lang::compile_kproof_to_kasm(&unroll_bomb, kproof_lang::Target::Avx2);
        assert!(bomb_res.is_err(), "S6b: unroll AST node bomb must fail closed");
        assert!(t0.elapsed() < Duration::from_secs(2), "S6b: unroll bomb took too long: {:?}", t0.elapsed());

        // S6c: Deep alternating paren+chain expression (exceeds MAX_EXPR_DEPTH=80) must fail cleanly without stack overflow
        let mut deep = String::from("x[i]");
        for _ in 0..30 {
            deep = format!("({deep} + x[i] + x[i] + x[i])");
        }
        let deep_src = format!(
            "kernel deep_k(x: f32[n], y: mut f32[n], n: len) {{ for i in 0..n {{ y[i] = {deep}; }} }}\n"
        );
        assert!(
            kproof_lang::compile_kproof_to_kasm(&deep_src, kproof_lang::Target::Avx2).is_err(),
            "S6c: deep binary+paren chain must be rejected cleanly"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave7_cli_worker_ollama_bench_optimize_and_bindgen_regressions() {
        let tmp = std::env::temp_dir().join(format!("kproof_w7_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. SSRF rejection in query_local_ollama (non-loopback IP refused immediately)
        let ssrf = eval::query_local_ollama("169.254.169.254:80", "test", "hi");
        assert!(ssrf.is_err(), "non-loopback --ollama-host MUST be rejected");
        assert!(
            ssrf.unwrap_err().contains("non-loopback"),
            "expected explicit non-loopback SSRF error"
        );

        // 2. Adversarial min_u64 OOM bomb in bench-kernel MUST fail cleanly (no OOM abort!)
        let oom_kasm = "kernel oom_bomb\nabi portable\nreturns void\n\
            region x ro elem=8 len=n\n\
            param ctx ctx {\n  +0 x ptr(x)\n  +8 n u64(9000000000..=9000000000)\n}\n\
            entry:\n  ret\n";
        let oom_path = tmp.join("oom_bomb.kasm");
        std::fs::write(&oom_path, oom_kasm).unwrap();
        let rc = devtools::cmd_bench_kernel(&oom_path, 16, 16, 1, false);
        assert_eq!(rc, ExitCode::FAILURE, "adversarial 9e9 min_u64 MUST fail cleanly instead of OOM");

        // 3. `kproof eval` on `custom` family MUST report VERIFIED_ONLY (diff_passed=false), NEVER fake PASS!
        let custom_kasm = "kernel my_custom_noop\nabi portable\nreturns void\n\
            param ctx ctx {\n  +0 n u64(0..=10)\n}\nentry:\n  ret\n";
        let custom_path = tmp.join("my_custom_noop.kasm");
        std::fs::write(&custom_path, custom_kasm).unwrap();
        let rep = eval::run_eval(
            &custom_path,
            &[16],
            1,
            4,
            kproof_spec::CpuTierOverride::Auto,
            false,
            &tmp,
        );
        assert_eq!(rep.status, "VERIFIED_ONLY", "custom family must not report fake PASS");
        assert!(!rep.diff_passed, "custom family with 0 tests must have diff_passed=false");

        // 4. `kproof init --template reduction` honors template (no hardcoded saxpy in main.py / src/main.rs / main.c)
        let init_py = tmp.join("init_py");
        assert_eq!(devtools::cmd_init(&init_py, "python", "reduction"), ExitCode::SUCCESS);
        let py_txt = std::fs::read_to_string(init_py.join("main.py")).unwrap();
        assert!(py_txt.contains("rmsnorm.kp"), "python reduction template must reference rmsnorm.kp");
        let init_rs = tmp.join("init_rs");
        assert_eq!(devtools::cmd_init(&init_rs, "rust", "compact"), ExitCode::SUCCESS);
        let rs_txt = std::fs::read_to_string(init_rs.join("src").join("main.rs")).unwrap();
        assert!(rs_txt.contains("filter_compact"), "rust compact template must reference filter_compact");

        // 5. C-only Bindgen Wave 7b: zero-poisoning C loader, cross-tier _kproof loader, reserved `_kp_` rejection
        let par_kp = "kernel w7_par_field(x: f32[n], out: mut f32[n], n: len, parallel: f32) { for i in 0..n { out[i] = x[i] * parallel; } }";
        let v = kproof_lang::compile_and_verify_target(par_kp, kproof_lang::Target::Avx2, Abi::host()).unwrap();
        let dm = kproof_lang::extract_kproof_meta(par_kp).unwrap();
        let artp = CandidateArtifact::from_bytes(v.module.contract, &v.code, v.proof);
        let c_out = tmp.join("w7_par.h");
        bindgen::generate_binding_with_meta(&artp, &v.certificate, bindgen::BindgenLang::C, &c_out, Some(&dm)).unwrap();
        let c_txt = std::fs::read_to_string(&c_out).unwrap();
        assert!(c_txt.contains("_kp_tmp = kproof_registry_new()"), "C loader must verify in temp registry before mutating caller reg");
        assert!(c_txt.contains(&format!("kproof_load_{}_kproof", artp.contract.name)), "C bindgen must emit cross-tier _kproof loader");

        // Reserved `_kp_` prefix rejection
        let bad_kp = "kernel w7_bad(x: f32[n], out: mut f32[n], n: len, _kp_x: f32) { for i in 0..n { out[i] = x[i] + _kp_x; } }";
        let vb = kproof_lang::compile_and_verify_target(bad_kp, kproof_lang::Target::Avx2, Abi::host()).unwrap();
        let artb = CandidateArtifact::from_bytes(vb.module.contract, &vb.code, vb.proof);
        assert!(
            bindgen::generate_binding(&artb, &vb.certificate, bindgen::BindgenLang::C, &tmp.join("bad.h")).is_err(),
            "bindgen MUST reject `_kp_` reserved prefix"
        );

        // 6. Reasoning-model `<think>` + Markdown fence stripping in `query_local_ollama`
        assert_eq!(
            eval::strip_markdown_code_fences("<think>pondering...</think>\n```kasm\nkernel foo\nret\n```\n"),
            "kernel foo\nret"
        );
        assert_eq!(
            eval::strip_markdown_code_fences("```text\nkernel bar\n```"),
            "kernel bar"
        );
        assert_eq!(
            eval::strip_markdown_code_fences("  kernel plain\nret  "),
            "kernel plain\nret"
        );

        // 7. F-005: `verify --disasm` disassembles AArch64 artifacts as ARM64 (not x86 garbage!)
        let mut a64_bytes = Vec::new();
        a64_bytes.extend_from_slice(&0xD280_0540u32.to_le_bytes()); // movz x0, #42
        a64_bytes.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        let a64_contract = kproof_spec::Contract {
            name: "f005_a64_disasm".into(),
            abi: Abi::Aapcs64,
            required_features: vec![],
            fp_policy: kproof_spec::FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: kproof_spec::ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let a64_art = CandidateArtifact::from_bytes(a64_contract, &a64_bytes, kproof_spec::ProofMap::default());
        let a64_path = tmp.join("f005_a64.json");
        std::fs::write(&a64_path, serde_json::to_string(&a64_art).unwrap()).unwrap();
        let dis = kproof_verify::decode::disassemble_for_arch(&a64_bytes, a64_art.contract.arch());
        assert_eq!(dis.len(), 2, "expected 2 AArch64 instructions, got {dis:?}");
        assert_eq!(dis[0], (0, ".word 0xd2800540".to_string()));
        assert_eq!(dis[1], (4, ".word 0xd65f03c0".to_string()));
        let rc_a64 = cmd_verify(&a64_path, false, true, &tmp.join("cache_f005"));
        assert_eq!(rc_a64, ExitCode::SUCCESS, "AArch64 artifact must verify cleanly via cmd_verify --disasm");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
