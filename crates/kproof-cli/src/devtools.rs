#![forbid(unsafe_code)]

//! Domain-agnostic developer onboarding, diagnostics, DSL compiler, and zero-harness benchmark tools:
//! - `kproof init <dir> [--lang rust|python|c]`
//! - `kproof doctor [dir]`
//! - `kproof compile <file.kp> [--target avx512|avx2|both] [--out <dir>]`
//! - `kproof bench-kernel <file.kasm|file.kp> [--elems N] [--inner M] [--iters K]`

use kproof_encode::encode_kasm_text_with_map;
use kproof_exec::host_supports;
use kproof_lang::{compile_and_verify_both, compile_and_verify_target, Target};
use kproof_runtime::{AlignedBuf, GenericCtxHandle, RuntimeRegistry};
use kproof_spec::{
    Abi, Contract, CpuFeature, CpuTierOverride, CtxFieldKind, ParamKind, ReturnDecl, POLICY_VERSION,
};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const SAMPLE_KPROOF_ELEMENTWISE: &str = r#"# Sample verified elementwise kernel (`kproof bench-kernel kernels/saxpy.kp`)
kernel saxpy(
    x: f32[n],
    y: mut f32[n],
    n: len,
    alpha: f32,
) {
    for i in 0..n {
        y[i] = alpha * x[i] + y[i]
    }
}
"#;

const SAMPLE_KPROOF_REDUCTION: &str = r#"# Sample verified multi-pass reduction kernel (RMSNorm: sum-squares -> normalize)
kernel rmsnorm(
    x: f32[n],
    w: f32[n],
    out: mut f32[n],
    n: len,
    inv_n: f32,
    eps: f32,
) {
    let mut ss = 0.0
    for i in 0..n {
        let v = x[i]
        ss = ss + v * v
    }
    let inv_rms = rsqrt(ss * inv_n + eps)
    for i in 0..n {
        out[i] = x[i] * inv_rms * w[i]
    }
}
"#;

const SAMPLE_KPROOF_STENCIL: &str = r#"# Sample verified sliding-window 16-tap FIR stencil (`for s in 0..16` unrolled)
kernel fir16(
    x: f32[n],
    taps: f32[m],
    out: mut f32[n],
    n: len,
    m: len,
) {
    for i in 0..(n - 15) {
        let mut acc = 0.0
        for s in 0..16 {
            acc = acc + x[i + s] * taps[s]
        }
        out[i] = acc
    }
}
"#;

const SAMPLE_KPROOF_COMPACT: &str = r#"# Sample verified AVX-512 `vpcompressd` stream compaction filter (with AVX2 fallback)
kernel filter_compact(
    vals: f32[n],
    ids: u32[n],
    out_ids: mut u32[n],
    n: len,
    lo: f32,
    hi: f32,
) -> u64 {
    for i in 0..n {
        let v = vals[i]
        if v >= lo && v <= hi {
            emit(out_ids, ids[i])
        }
    }
}
"#;

pub fn cmd_init(dir: &Path, lang: &str, template: &str) -> ExitCode {
    let lang_l = lang.trim().to_ascii_lowercase();
    if !matches!(lang_l.as_str(), "rust" | "python" | "c") {
        eprintln!("error: unsupported --lang '{lang}' (expected: rust, python, c)");
        return ExitCode::FAILURE;
    }
    let tmpl_l = template.trim().to_ascii_lowercase();
    let (stem, sample_src) = match tmpl_l.as_str() {
        "elementwise" | "saxpy" => ("saxpy", SAMPLE_KPROOF_ELEMENTWISE),
        "reduction" | "rmsnorm" => ("rmsnorm", SAMPLE_KPROOF_REDUCTION),
        "stencil" | "fir" => ("fir16", SAMPLE_KPROOF_STENCIL),
        "compact" | "filter" => ("filter_compact", SAMPLE_KPROOF_COMPACT),
        other => {
            eprintln!("error: unsupported --template '{other}' (expected: elementwise, reduction, stencil, compact)");
            return ExitCode::FAILURE;
        }
    };

    let kdir = dir.join("kernels");
    if let Err(e) = std::fs::create_dir_all(&kdir) {
        eprintln!("error: failed to create '{}': {e}", kdir.display());
        return ExitCode::FAILURE;
    }

    let sample_kproof_path = kdir.join(format!("{stem}.kp"));
    if let Err(e) = std::fs::write(&sample_kproof_path, sample_src) {
        eprintln!("error: failed to write '{}': {e}", sample_kproof_path.display());
        return ExitCode::FAILURE;
    }

    let variants = match compile_and_verify_both(sample_src, Abi::host()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: failed to compile sample kernel: {e}");
            return ExitCode::FAILURE;
        }
    };
    for v in &variants {
        let p = kdir.join(format!("{stem}_{}.kasm", v.target.suffix()));
        if let Err(e) = std::fs::write(&p, &v.kasm_text) {
            eprintln!("error: failed to write '{}': {e}", p.display());
            return ExitCode::FAILURE;
        }
    }

    let write_file = |rel: &str, contents: &str| -> Result<(), String> {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
        }
        if let Ok(meta) = std::fs::symlink_metadata(&p) {
            if is_symlink_or_reparse(&meta) {
                return Err(format!("refusing to overwrite symlinked file '{}'", p.display()));
            }
        }
        std::fs::write(&p, contents)
            .map_err(|e| format!("failed to write '{}': {e}", p.display()))
    };

    let scaffold_res = match lang_l.as_str() {
        "python" => {
            let py_main = match stem {
                "saxpy" => r#"import numpy as np
import kproof

print("Host diagnostics:", kproof.doctor())

@kproof.kernel
def saxpy(x: kproof.f32["n"], y: kproof.mut_f32["n"], n: int, alpha: float):
    for i in range(n):
        y[i] = alpha * x[i] + y[i]

print("Compiled & verified:", saxpy, f"in {saxpy.compile_ms:.2f} ms")
x = np.linspace(0.0, 10.0, 100_003, dtype=np.float32)
y = np.ones_like(x)
ref = 2.5 * x + y
saxpy(x, y, alpha=2.5)
assert float(np.max(np.abs(y - ref))) < 1e-4
print("PASS!")
"#.to_string(),
                _ => format!(
                    "from pathlib import Path\nimport kproof\n\nprint(\"Host diagnostics:\", kproof.doctor())\nsrc = Path(\"kernels/{stem}.kp\").read_text(encoding=\"utf-8\")\nwith kproof.compile_kproof(src) as kern:\n    print(\"Compiled & verified:\", kern, f\"in {{kern.compile_ms:.2f}} ms\")\n    kern.explain()\n"
                ),
            };
            let readme = format!(
                "# kproof Python Starter ({stem})\n\n1. Build `kproof_ffi` (`cargo build --release -p kproof-ffi`) or set `KPROOF_FFI_LIB`.\n2. Run `python main.py`.\n3. Check kernels with `kproof doctor .` and benchmark with `kproof bench-kernel kernels/{stem}.kp`.\n"
            );
            write_file("main.py", &py_main).and_then(|_| write_file("README.md", &readme))
        }
        "rust" => {
            let cargo_toml = r#"[package]
name = "kproof-starter"
version = "0.1.0"
edition = "2021"

[dependencies]
# Update path to point at your local `kproof` checkout or published crate:
# kproof-runtime = { path = "../crates/kproof-runtime" }
# kproof-lang = { path = "../crates/kproof-lang" }
"#;
            let rs_main = format!(
                "// Verified starter for `kernels/{stem}.kp` (`{stem}_avx512.kasm` + `{stem}_avx2.kasm`)\n//\n// const K512: &str = include_str!(\"../kernels/{stem}_avx512.kasm\");\n// const K256: &str = include_str!(\"../kernels/{stem}_avx2.kasm\");\n//\n// Use `kproof_runtime::RuntimeRegistry::global().get_or_register_kasm_text_variants(\"{stem}\", &[K512, K256])`\n// and `kproof_runtime::GenericCtxHandle::new(k, &c)` to invoke without any unsafe code.\n\nfn main() {{\n    println!(\"Starter `{stem}` ready — run `kproof doctor .` and `kproof bench-kernel kernels/{stem}.kp`!\");\n}}\n"
            );
            let readme = format!(
                "# kproof Rust Starter ({stem})\n\n- Edit `kernels/{stem}.kp` and run `kproof compile kernels/{stem}.kp --out kernels`.\n- Run `kproof doctor .` to verify all kernels for Win64 + SysV64.\n- Run `kproof bench-kernel kernels/{stem}.kp` to auto-benchmark AVX-512 vs AVX2.\n"
            );
            write_file("Cargo.toml", cargo_toml)
                .and_then(|_| write_file("src/main.rs", &rs_main))
                .and_then(|_| write_file("README.md", &readme))
        }
        _ => {
            let c_main = if stem == "saxpy" {
                r#"#include <stdio.h>
#include <stdint.h>
#include "kproof.h"

typedef struct {
    const float* x;
    float*       y;
    uint64_t     n;
    float        alpha;
    float        _pad;
} SaxpyCtx;

int main(void) {
    KproofRegistry* reg = kproof_registry_new();
    if (!reg) { fprintf(stderr, "Failed to allocate registry\n"); return 1; }
    const char* src =
        "kernel saxpy(x: f32[n], y: mut f32[n], n: len, alpha: f32) {\n"
        "  for i in 0..n { y[i] = alpha * x[i] + y[i] }\n"
        "}\n";
    if (kproof_register_kproof_str(reg, "saxpy", src) != 0) {
        fprintf(stderr, "Verification failed: %s\n", kproof_last_error());
        kproof_registry_free(reg);
        return 1;
    }
    float x[32], y[32];
    for (int i = 0; i < 32; ++i) { x[i] = (float)i; y[i] = 1.0f; }
    SaxpyCtx ctx = { x, y, 32, 2.5f, 0.0f };
    if (kproof_call_ctx_u64(reg, "saxpy", &ctx, sizeof(ctx), NULL) != 0) {
        fprintf(stderr, "Call failed: %s\n", kproof_last_error());
        kproof_registry_free(reg);
        return 1;
    }
    printf("Verified saxpy y[10] = %.2f (expected 26.00)\n", y[10]);
    kproof_registry_free(reg);
    return 0;
}
"#.to_string()
            } else {
                format!(
                    "#include <stdio.h>\n#include \"kproof.h\"\n\nint main(void) {{\n    KproofRegistry* reg = kproof_registry_new();\n    if (!reg) {{ fprintf(stderr, \"Failed to allocate registry\\n\"); return 1; }}\n    if (kproof_register_kasm_file(reg, \"{stem}\", \"kernels/{stem}_avx2.kasm\") != 0) {{\n        fprintf(stderr, \"Verification failed: %s\\n\", kproof_last_error());\n        kproof_registry_free(reg);\n        return 1;\n    }}\n    printf(\"Verified `{stem}` contract: %s\\n\", kproof_kernel_contract_json(reg, \"{stem}\"));\n    kproof_registry_free(reg);\n    return 0;\n}}\n"
                )
            };
            let readme = format!(
                "# kproof C Starter ({stem})\n\nLink against `kproof_ffi` (`crates/kproof-ffi/include/kproof.h`), run `kproof bindgen kernels/{stem}.kp --lang c --out {stem}.h`, and run `kproof doctor .`.\n"
            );
            write_file("main.c", &c_main).and_then(|_| write_file("README.md", &readme))
        }
    };

    if let Err(e) = scaffold_res {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    println!("Initialized `kproof` {lang_l} project ({tmpl_l} template) in `{}`:", dir.display());
    println!("  - kernels/{stem}.kp");
    println!("  - kernels/{stem}_avx512.kasm (verified)");
    println!("  - kernels/{stem}_avx2.kasm   (verified)");
    println!("Next steps:");
    println!("  kproof doctor {}", dir.display());
    println!("  kproof explain {}", sample_kproof_path.display());
    println!("  kproof bench-kernel {}", sample_kproof_path.display());
    ExitCode::SUCCESS
}

/// Inspect a `.kp` or `.kasm` kernel end-to-end: source -> generated `.kasm` -> verified contract -> static perf audit.
pub fn cmd_explain(file: &Path, target: &str) -> ExitCode {
    let raw = match crate::read_regular_text_bounded(file, crate::MAX_CLI_INPUT_BYTES) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let is_kproof = matches!(file.extension().and_then(|s| s.to_str()), Some("kp" | "kproof" | "lll"));
    println!("=== kproof explain: {} ===", file.display());
    if is_kproof {
        let tgt = match target.trim().to_ascii_lowercase().as_str() {
            "avx2" => Target::Avx2,
            _ => Target::Avx512,
        };
        let v = match compile_and_verify_target(&raw, tgt, Abi::host()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("COMPILE/VERIFY FAILED: {e}");
                return ExitCode::FAILURE;
            }
        };
        let audit = kproof_runtime::analyze_kernel(&v.code, &v.module.contract, &v.proof, None);
        println!("--- 1. Contract ({}) ---", v.module.contract.name);
        println!(
            "  ABI: {:?} | Features: {:?} | Returns: {:?} | Code: {}B | Loops: {} | Term: {:?}",
            v.certificate.abi,
            v.module.contract.required_features,
            v.module.contract.returns,
            v.certificate.code_bytes,
            v.certificate.loop_count,
            v.certificate.termination,
        );
        println!("--- 2. Static Perf Audit ---");
        println!(
            "  Profile: {} (ALU/mem={:.2}, crit-path~{}c) | Loop: {} insns ({} vec ALU, {} mem, {} rodata, {} copies, {} domain-cross, {} div/sqrt) | Free volatile vecs: {}/{}",
            audit.static_profile,
            audit.alu_to_mem_ratio,
            audit.loop_crit_path_cycles,
            audit.loop_insns,
            audit.loop_vec_alu,
            audit.loop_mem_ops,
            audit.loop_rodata_loads,
            audit.loop_reg_copies,
            audit.loop_domain_crossings,
            audit.loop_div_sqrt,
            audit.free_volatile_vecs,
            audit.volatile_vec_budget,
        );
        println!("  Parallelism: {}", audit.parallel_advice);
        for b in &audit.copy_blame {
            println!("  [COPY-BLAME] {b}");
        }
        for h in &audit.hints {
            println!("  [PERF-AUDIT] {h}");
        }
        println!("--- 3. Verified Generated `.kasm` ({:?}) ---", tgt);
        println!("{}", v.kasm_text);
        ExitCode::SUCCESS
    } else {
        let (module, bytes, proof, smap) = match encode_kasm_text_with_map(&raw, Abi::host()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("ENCODE FAILED: {e}");
                return ExitCode::FAILURE;
            }
        };
        let cert = match kproof_verify::verify(&bytes, &module.contract, &proof) {
            Ok(c) => c,
            Err(d) => {
                eprintln!("VERIFY FAILED:\n{}", smap.format_diagnostic(&d));
                return ExitCode::FAILURE;
            }
        };
        let audit = kproof_runtime::analyze_kernel(&bytes, &module.contract, &proof, Some(&smap));
        println!("--- 1. Contract ({}) ---", module.contract.name);
        println!(
            "  ABI: {:?} | Features: {:?} | Returns: {:?} | Code: {}B | Loops: {} | Term: {:?}",
            cert.abi,
            module.contract.required_features,
            module.contract.returns,
            cert.code_bytes,
            cert.loop_count,
            cert.termination,
        );
        println!("--- 2. Static Perf Audit ---");
        println!(
            "  Profile: {} (ALU/mem={:.2}, crit-path~{}c) | Loop: {} insns ({} vec ALU, {} mem, {} rodata, {} copies, {} domain-cross, {} div/sqrt) | Free volatile vecs: {}/{}",
            audit.static_profile,
            audit.alu_to_mem_ratio,
            audit.loop_crit_path_cycles,
            audit.loop_insns,
            audit.loop_vec_alu,
            audit.loop_mem_ops,
            audit.loop_rodata_loads,
            audit.loop_reg_copies,
            audit.loop_domain_crossings,
            audit.loop_div_sqrt,
            audit.free_volatile_vecs,
            audit.volatile_vec_budget,
        );
        println!("  Parallelism: {}", audit.parallel_advice);
        for b in &audit.copy_blame {
            println!("  [COPY-BLAME] {b}");
        }
        for h in &audit.hints {
            println!("  [PERF-AUDIT] {h}");
        }
        ExitCode::SUCCESS
    }
}

#[derive(Serialize)]
struct DoctorKernelEntry {
    path: String,
    kind: &'static str,
    status: &'static str,
    code_bytes: Option<usize>,
    verify_us: f64,
    perf_hints: Vec<String>,
    error: Option<String>,
}

#[derive(Serialize)]
struct DoctorReport {
    policy_version: &'static str,
    abi: String,
    features: Vec<String>,
    kernels_checked: usize,
    kernels_passed: usize,
    kernels_failed: usize,
    missing_avx2_fallbacks: Vec<String>,
    entries: Vec<DoctorKernelEntry>,
}

pub(crate) fn host_supports_full_avx512() -> bool {
    kproof_exec::host_supports_all(&[
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Dq,
        CpuFeature::Avx512Vl,
        CpuFeature::Avx2,
        CpuFeature::Fma,
    ])
}

fn is_symlink_or_reparse(meta: &std::fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

const MAX_DOCTOR_DEPTH: usize = 16;
const MAX_DOCTOR_FILES: usize = 4096;

fn is_kproof_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|e| {
            e.eq_ignore_ascii_case("kp")
                || e.eq_ignore_ascii_case("kproof")
                || e.eq_ignore_ascii_case("lll")
        })
        .unwrap_or(false)
}

fn collect_kernel_files_bounded(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_DOCTOR_DEPTH || out.len() >= MAX_DOCTOR_FILES {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        if out.len() >= MAX_DOCTOR_FILES {
            break;
        }
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if is_symlink_or_reparse(&meta) {
            continue;
        }
        let ft = meta.file_type();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if ft.is_dir() {
            if matches!(name, "target" | ".git" | ".kproof-cache" | "node_modules" | "__pycache__") {
                continue;
            }
            collect_kernel_files_bounded(&p, depth + 1, out);
        } else if ft.is_file() {
            let is_kasm = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case("kasm"))
                .unwrap_or(false);
            if is_kasm || is_kproof_ext(&p) {
                out.push(p);
            }
        }
    }
}

fn collect_kernel_files(dir: &Path, out: &mut Vec<PathBuf>) {
    collect_kernel_files_bounded(dir, 0, out);
}

pub fn cmd_doctor<F>(dir: &Path, as_json: bool, perf_lint_fn: F) -> ExitCode
where
    F: Fn(&[u8], &Contract, &kproof_spec::ProofMap, Option<&kproof_encode::SourceMap>) -> Vec<String>,
{
    let all_feats = [
        CpuFeature::Sse2,
        CpuFeature::Popcnt,
        CpuFeature::Bmi1,
        CpuFeature::Lzcnt,
        CpuFeature::F16c,
        CpuFeature::Avx2,
        CpuFeature::Fma,
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Dq,
        CpuFeature::Avx512Vl,
        CpuFeature::Neon,
        CpuFeature::ArmFp16,
        CpuFeature::ArmSve,
        CpuFeature::ArmSve2,
    ];
    let host_feats: Vec<String> = all_feats
        .iter()
        .copied()
        .filter(|&f| host_supports(f))
        .map(|f| format!("{f}"))
        .collect();

    let Ok(dir_meta) = std::fs::symlink_metadata(dir) else {
        eprintln!("doctor error: path '{}' does not exist", dir.display());
        return ExitCode::FAILURE;
    };
    if is_symlink_or_reparse(&dir_meta) {
        eprintln!("doctor error: refusing to traverse symlink/reparse point '{}'", dir.display());
        return ExitCode::FAILURE;
    }

    let mut files = Vec::new();
    if dir_meta.file_type().is_file() {
        files.push(dir.to_path_buf());
    } else if dir_meta.file_type().is_dir() {
        collect_kernel_files(dir, &mut files);
    } else {
        eprintln!("doctor error: '{}' is neither a regular file nor directory", dir.display());
        return ExitCode::FAILURE;
    }

    let kasm_names: BTreeSet<String> = files
        .iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(|s| s.to_string()))
        .collect();

    let mut missing_avx2 = Vec::new();
    for f in &files {
        if let Some(name) = f.file_name().and_then(|s| s.to_str()) {
            if let Some(prefix) = name.strip_suffix("_avx512.kasm") {
                let avx2_companion = format!("{prefix}_avx2.kasm");
                let kproof_source = format!("{prefix}.kp");
                if !kasm_names.contains(&avx2_companion) && !kasm_names.contains(&kproof_source) {
                    missing_avx2.push(f.display().to_string());
                }
            }
        }
    }

    let mut entries = Vec::new();
    let mut passed = 0usize;
    let mut failed = 0usize;

    for f in &files {
        let is_kproof = is_kproof_ext(f);
        let raw = match crate::read_regular_text_bounded(f, crate::MAX_CLI_INPUT_BYTES) {
            Ok(s) => s,
            Err(e) => {
                failed += 1;
                entries.push(DoctorKernelEntry {
                    path: f.display().to_string(),
                    kind: if is_kproof { "kproof" } else { "kasm" },
                    status: "ERROR",
                    code_bytes: None,
                    verify_us: 0.0,
                    perf_hints: Vec::new(),
                    error: Some(e),
                });
                continue;
            }
        };

        let t0 = Instant::now();
        if is_kproof {
            let alt_abi = match Abi::host() {
                Abi::Win64 => Abi::SysV64,
                Abi::SysV64 => Abi::Win64,
                Abi::Aapcs64 => Abi::Aapcs64,
            };
            match compile_and_verify_both(&raw, Abi::host())
                .and_then(|vars| compile_and_verify_both(&raw, alt_abi).map(|_| vars))
            {
                Ok(vars) => {
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    passed += 1;
                    let bytes = vars.first().map(|v| v.code.len());
                    entries.push(DoctorKernelEntry {
                        path: f.display().to_string(),
                        kind: "kproof",
                        status: "PASS",
                        code_bytes: bytes,
                        verify_us: us,
                        perf_hints: Vec::new(),
                        error: None,
                    });
                }
                Err(e) => {
                    failed += 1;
                    entries.push(DoctorKernelEntry {
                        path: f.display().to_string(),
                        kind: "kproof",
                        status: "FAIL",
                        code_bytes: None,
                        verify_us: t0.elapsed().as_secs_f64() * 1e6,
                        perf_hints: Vec::new(),
                        error: Some(e.to_string()),
                    });
                }
            }
        } else {
            match encode_kasm_text_with_map(&raw, Abi::host()) {
                Ok((module, bytes, proof, smap)) => {
                    match kproof_verify::verify(&bytes, &module.contract, &proof) {
                        Ok(cert) => {
                            let us = t0.elapsed().as_secs_f64() * 1e6;
                            let hints = perf_lint_fn(&bytes, &module.contract, &proof, Some(&smap));
                            // Also verify alternate ABI if kernel is `abi portable`
                            let mut alt_err = None;
                            let is_portable = raw.lines().any(|l| {
                                let cleaned = l.split('#').next().unwrap_or("").trim();
                                let mut toks = cleaned.split_whitespace();
                                matches!(
                                    (toks.next(), toks.next(), toks.next()),
                                    (Some(a), Some(b), None)
                                        if a.eq_ignore_ascii_case("abi") && b.eq_ignore_ascii_case("portable")
                                )
                            });
                            if is_portable {
                                let alt_abi = match Abi::host() {
                                    Abi::Win64 => Abi::SysV64,
                                    Abi::SysV64 => Abi::Win64,
                                    Abi::Aapcs64 => Abi::Aapcs64,
                                };
                                match encode_kasm_text_with_map(&raw, alt_abi) {
                                    Ok((am, ab, ap, _)) => {
                                        if let Err(d) = kproof_verify::verify(&ab, &am.contract, &ap) {
                                            alt_err = Some(format!("alternate ABI {alt_abi:?} failed: {}", d.message));
                                        }
                                    }
                                    Err(e) => {
                                        alt_err = Some(format!("alternate ABI {alt_abi:?} encode failed: {e}"));
                                    }
                                }
                            }
                            if let Some(err) = alt_err {
                                failed += 1;
                                entries.push(DoctorKernelEntry {
                                    path: f.display().to_string(),
                                    kind: "kasm",
                                    status: "FAIL",
                                    code_bytes: Some(cert.code_bytes),
                                    verify_us: us,
                                    perf_hints: hints,
                                    error: Some(err),
                                });
                            } else {
                                passed += 1;
                                entries.push(DoctorKernelEntry {
                                    path: f.display().to_string(),
                                    kind: "kasm",
                                    status: "PASS",
                                    code_bytes: Some(cert.code_bytes),
                                    verify_us: us,
                                    perf_hints: hints,
                                    error: None,
                                });
                            }
                        }
                        Err(diag) => {
                            failed += 1;
                            entries.push(DoctorKernelEntry {
                                path: f.display().to_string(),
                                kind: "kasm",
                                status: "FAIL",
                                code_bytes: None,
                                verify_us: t0.elapsed().as_secs_f64() * 1e6,
                                perf_hints: Vec::new(),
                                error: Some(smap.format_diagnostic(&diag)),
                            });
                        }
                    }
                }
                Err(e) => {
                    failed += 1;
                    entries.push(DoctorKernelEntry {
                        path: f.display().to_string(),
                        kind: "kasm",
                        status: "FAIL",
                        code_bytes: None,
                        verify_us: t0.elapsed().as_secs_f64() * 1e6,
                        perf_hints: Vec::new(),
                        error: Some(e),
                    });
                }
            }
        }
    }

    let report = DoctorReport {
        policy_version: POLICY_VERSION,
        abi: format!("{:?}", Abi::host_native()),
        features: host_feats,
        kernels_checked: files.len(),
        kernels_passed: passed,
        kernels_failed: failed,
        missing_avx2_fallbacks: missing_avx2,
        entries,
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("=== kproof doctor ===");
        println!("Policy:   {}", report.policy_version);
        println!("Host ABI: {}", report.abi);
        println!("Host ISA: {}", report.features.join(", "));
        println!(
            "Kernels:  {} checked, {} passed, {} failed",
            report.kernels_checked, report.kernels_passed, report.kernels_failed
        );
        for e in &report.entries {
            let bstr = e.code_bytes.map(|b| format!("{b}B")).unwrap_or_else(|| "-".into());
            println!(
                "  [{:<4}] {:<4} {:>6} {:>7.1}us  {}",
                e.status, e.kind, bstr, e.verify_us, e.path
            );
            for h in &e.perf_hints {
                println!("         [PERF-HINT] {h}");
            }
            if let Some(ref err) = e.error {
                for line in err.lines() {
                    println!("         {line}");
                }
            }
        }
        if !report.missing_avx2_fallbacks.is_empty() {
            println!("Portability notes (AVX-512 kernels without an AVX2 companion):");
            for m in &report.missing_avx2_fallbacks {
                println!("  [WARN] {m} (consider adding a `*_avx2.kasm` or authoring in `.kp`)");
            }
        }
    }

    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

pub fn cmd_compile(file: &Path, target: &str, out_dir: Option<&Path>, print_stdout: bool) -> ExitCode {
    let raw = match crate::read_regular_text_bounded(file, crate::MAX_CLI_INPUT_BYTES) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let targets: Vec<Target> = match target.trim().to_ascii_lowercase().as_str() {
        "avx512" | "avx-512" => vec![Target::Avx512],
        "avx2" => vec![Target::Avx2],
        "both" => vec![Target::Avx512, Target::Avx2],
        other => {
            eprintln!("error: unknown --target '{other}' (expected: avx512, avx2, both)");
            return ExitCode::FAILURE;
        }
    };

    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel");

    for tgt in targets {
        let t0 = Instant::now();
        match compile_and_verify_target(&raw, tgt, Abi::host()) {
            Ok(v) => {
                // Also double-check the alternate ABI (`abi portable`)!
                let alt_abi = match Abi::host() {
                    Abi::Win64 => Abi::SysV64,
                    Abi::SysV64 => Abi::Win64,
                    Abi::Aapcs64 => Abi::Aapcs64,
                };
                if let Err(e) = compile_and_verify_target(&raw, tgt, alt_abi) {
                    eprintln!("error: alternate ABI {alt_abi:?} check failed: {e}");
                    return ExitCode::FAILURE;
                }
                let us = t0.elapsed().as_secs_f64() * 1e6;
                if print_stdout {
                    println!("{}", v.kasm_text);
                } else {
                    let dest_dir = out_dir
                        .map(|p| p.to_path_buf())
                        .or_else(|| {
                            file.parent()
                                .filter(|p| !p.as_os_str().is_empty())
                                .map(|p| p.to_path_buf())
                        })
                        .unwrap_or_else(|| PathBuf::from("."));
                    if let Err(e) = std::fs::create_dir_all(&dest_dir) {
                        eprintln!("error: failed to create '{}': {e}", dest_dir.display());
                        return ExitCode::FAILURE;
                    }
                    let out_path = dest_dir.join(format!("{stem}_{}.kasm", tgt.suffix()));
                    if let Err(e) = std::fs::write(&out_path, &v.kasm_text) {
                        eprintln!("error: failed to write '{}': {e}", out_path.display());
                        return ExitCode::FAILURE;
                    }
                    println!(
                        "COMPILED & VERIFIED  target={:<6}  bytes={:<5}  insns={:<4}  loops={}  term={:?}  time={:.1}us  -> {}",
                        tgt.suffix(),
                        v.certificate.code_bytes,
                        v.certificate.instruction_count,
                        v.certificate.loop_count,
                        v.certificate.termination,
                        us,
                        out_path.display(),
                    );
                }
            }
            Err(e) => {
                eprintln!("COMPILE FAILED ({tgt:?}): {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

fn bench_single_ctx_kasm(
    kasm_src: &str,
    tier: CpuTierOverride,
    elems: usize,
    inner_elems: usize,
    iters: usize,
) -> Result<(String, Vec<String>, usize, f64, f64, f64), String> {
    let t_ver = Instant::now();
    let reg = RuntimeRegistry::with_tier_override(tier);
    let (vk, contract) = reg
        .register_kasm_text_variants("bench_k", &[kasm_src])
        .map_err(|e| e.to_string())?;
    let verify_us = t_ver.elapsed().as_secs_f64() * 1e6;
    let handle = GenericCtxHandle::new(vk.clone(), &contract).map_err(|e| e.to_string())?;

    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        return Err("`kproof bench-kernel` requires a `param ctx` kernel".into());
    };

    // Identify u64 length parameters vs f64 scalar fields (avoiding feeding small ints into f64 scalars -> subnormal stalls, `M6`)
    let referenced_lens: std::collections::BTreeSet<&str> = contract
        .regions
        .iter()
        .map(|r| r.len_param.as_str())
        .collect();
    let mut len_values: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut u64_idx = 0usize;
    for f in fields {
        if let CtxFieldKind::Scalar64 { min_u64, max_u64 } = f.kind {
            if referenced_lens.contains(f.name.as_str()) {
                let want = if u64_idx == 0 { elems as u64 } else { inner_elems as u64 };
                let clamped = want.clamp(min_u64, max_u64);
                len_values.insert(f.name.clone(), clamped);
                u64_idx += 1;
            } else if min_u64 == 0 && max_u64 == u64::MAX {
                // Unbounded non-length Scalar64 is typically an IEEE-754 f64 scalar parameter
                len_values.insert(f.name.clone(), 0.5f64.to_bits());
            } else {
                len_values.insert(f.name.clone(), (elems as u64).clamp(min_u64, max_u64));
            }
        }
    }

    // Allocate 64B-aligned byte buffers for every region
    enum BufKind {
        F64(AlignedBuf<f64>),
        F32(AlignedBuf<f32>),
        U32(AlignedBuf<u32>),
        U16(AlignedBuf<u16>),
        U8(AlignedBuf<u8>),
    }
    const MAX_BENCH_ALLOC_BYTES: usize = 256 * 1024 * 1024;
    let mut bufs: Vec<(String, bool, BufKind)> = Vec::new();
    let mut total_bytes_moved = 0usize;
    let mut total_alloc_bytes = 0usize;

    for f in fields {
        if let CtxFieldKind::Ptr { region } = &f.kind {
            let r = contract
                .region(region)
                .ok_or_else(|| format!("missing region '{region}'"))?;
            let count_u64 = len_values.get(&r.len_param).copied().unwrap_or(elems as u64);
            let count = usize::try_from(count_u64).map_err(|_| {
                format!(
                    "region '{}' length ({count_u64}) exceeds addressable memory",
                    r.id
                )
            })?;
            let min_elems = match r.elem_size {
                8 | 4 => 16usize,
                2 => 32usize,
                1 => 64usize,
                _ => 16usize,
            };
            let alloc_elems = count.max(min_elems);
            let alloc_esize = match r.elem_size {
                8 => 8usize,
                4 => 4usize,
                2 => 2usize,
                1 => 1usize,
                _ => 4usize,
            };
            let region_bytes = alloc_elems
                .checked_mul(alloc_esize)
                .ok_or_else(|| format!("region '{}' byte size overflow", r.id))?;
            total_alloc_bytes = total_alloc_bytes
                .checked_add(region_bytes)
                .ok_or_else(|| "cumulative bench allocation size overflow".to_string())?;
            if total_alloc_bytes > MAX_BENCH_ALLOC_BYTES {
                return Err(format!(
                    "bench buffer allocation ({total_alloc_bytes} bytes for region '{}') exceeds {} MiB safety limit",
                    r.id,
                    MAX_BENCH_ALLOC_BYTES / (1024 * 1024)
                ));
            }
            let is_rw = r.perm == kproof_spec::RegionPerm::ReadWrite;
            // Count outer-sized arrays for bandwidth estimation
            total_bytes_moved = total_bytes_moved
                .saturating_add(count.saturating_mul(r.elem_size as usize).saturating_mul(if is_rw { 2 } else { 1 }));
            let bk = match r.elem_size {
                8 => {
                    let mut b = AlignedBuf::<f64>::zeroed(alloc_elems);
                    for (i, v) in b.as_mut_slice().iter_mut().enumerate() {
                        *v = 1.0 + ((i % 97) as f64) * 0.01;
                    }
                    BufKind::F64(b)
                }
                4 => {
                    let mut b = AlignedBuf::<f32>::zeroed(alloc_elems);
                    for (i, v) in b.as_mut_slice().iter_mut().enumerate() {
                        *v = 1.0 + ((i % 97) as f32) * 0.01;
                    }
                    BufKind::F32(b)
                }
                2 => BufKind::U16(AlignedBuf::<u16>::zeroed(alloc_elems)),
                1 => BufKind::U8(AlignedBuf::<u8>::zeroed(alloc_elems)),
                _ => BufKind::U32(AlignedBuf::<u32>::zeroed(alloc_elems)),
            };
            bufs.push((f.name.clone(), is_rw, bk));
        }
    }

    let run_once = |bufs: &mut [(String, bool, BufKind)]| -> Result<(), String> {
        let mut call = handle.call();
        for (fname, is_rw, bk) in bufs.iter_mut() {
            match (bk, *is_rw) {
                (BufKind::F64(b), false) => {
                    call.ro_slice(fname, b.as_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::F64(b), true) => {
                    call.rw_slice(fname, b.as_mut_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::F32(b), false) => {
                    call.ro_slice(fname, b.as_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::F32(b), true) => {
                    call.rw_slice(fname, b.as_mut_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U32(b), false) => {
                    call.ro_slice(fname, b.as_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U32(b), true) => {
                    call.rw_slice(fname, b.as_mut_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U16(b), false) => {
                    call.ro_slice(fname, b.as_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U16(b), true) => {
                    call.rw_slice(fname, b.as_mut_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U8(b), false) => {
                    call.ro_slice(fname, b.as_slice()).map_err(|e| e.to_string())?;
                }
                (BufKind::U8(b), true) => {
                    call.rw_slice(fname, b.as_mut_slice()).map_err(|e| e.to_string())?;
                }
            }
        }
        for f in fields {
            match f.kind {
                CtxFieldKind::Scalar64 { .. } => {
                    let v = len_values[&f.name];
                    call.u64(&f.name, v).map_err(|e| e.to_string())?;
                }
                CtxFieldKind::F32 => {
                    call.f32(&f.name, 0.5).map_err(|e| e.to_string())?;
                }
                CtxFieldKind::Ptr { .. } => {}
            }
        }
        match contract.returns {
            ReturnDecl::Void => call.run_void().map_err(|e| e.to_string())?,
            ReturnDecl::Float32 => {
                let _ = std::hint::black_box(call.run_f32().map_err(|e| e.to_string())?);
            }
            ReturnDecl::Scalar { .. } => {
                let _ = std::hint::black_box(call.run_u64().map_err(|e| e.to_string())?);
            }
        }
        Ok(())
    };

    // Warmup
    for _ in 0..5 {
        run_once(&mut bufs)?;
    }

    let mut samples_ns = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        run_once(&mut bufs)?;
        samples_ns.push(t0.elapsed().as_nanos() as f64);
    }
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_ns = samples_ns[samples_ns.len() / 2].max(1e-9);
    let gib_s = (total_bytes_moved as f64 / (1024.0 * 1024.0 * 1024.0)) / (med_ns * 1e-9);
    let feats: Vec<String> = contract
        .required_features
        .iter()
        .map(|f| format!("{f}"))
        .collect();

    Ok((
        contract.name,
        feats,
        vk.certificate().code_bytes,
        verify_us,
        med_ns,
        gib_s,
    ))
}

pub fn cmd_bench_kernel(file: &Path, elems: usize, inner: usize, iters: usize, sweep: bool) -> ExitCode {
    let raw = match crate::read_regular_text_bounded(file, crate::MAX_CLI_INPUT_BYTES) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let is_kproof = matches!(file.extension().and_then(|s| s.to_str()), Some("kp" | "kproof" | "lll"));

    if sweep {
        println!("=== kproof bench-kernel --sweep (L1 -> L2 -> L3 -> DRAM Roofline): {} ===", file.display());
        let sizes = [64usize, 256, 1024, 4096, 16384, 65536, 262144, 1_048_576, 4_194_304];
        println!("  {:>10}  {:>10}  {:>10}  {:>10}  {:>10}  Regime", "N", "AVX-512", "AVX2", "512/AVX2", "GiB/s");
        let mut sweep_ns_per_e: Vec<(usize, f64)> = Vec::new();
        if is_kproof {
            let variants = match compile_and_verify_both(&raw, Abi::host()) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("compile/verify failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let v512 = variants.iter().find(|v| v.target == Target::Avx512);
            let v256 = variants.iter().find(|v| v.target == Target::Avx2);
            for &n in &sizes {
                let sw_iters = if n <= 4096 { iters.max(200) } else if n <= 65536 { iters.max(60) } else { iters.clamp(10, 25) };
                let r512 = v512
                    .filter(|v| kproof_exec::host_supports_all(&v.module.contract.required_features))
                    .and_then(|v| bench_single_ctx_kasm(&v.kasm_text, CpuTierOverride::Avx512, n, inner, sw_iters).ok());
                let r256 = v256
                    .filter(|v| kproof_exec::host_supports_all(&v.module.contract.required_features))
                    .and_then(|v| bench_single_ctx_kasm(&v.kasm_text, CpuTierOverride::Avx2, n, inner, sw_iters).ok());
                let (s512, ns512, bw) = match &r512 {
                    Some((_, _, _, _, ns, g)) => (format!("{:.2}ns/e", ns / n as f64), Some(*ns), *g),
                    None => ("N/A".into(), None, 0.0),
                };
                let (s256, ns256, bw2) = match &r256 {
                    Some((_, _, _, _, ns, g)) => (format!("{:.2}ns/e", ns / n as f64), Some(*ns), *g),
                    None => ("N/A".into(), None, 0.0),
                };
                if let Some(best_ns) = ns512.or(ns256) {
                    sweep_ns_per_e.push((n, best_ns / n as f64));
                }
                let ratio_s = match (ns512, ns256) {
                    (Some(a), Some(b)) if a > 0.0 => format!("{:.2}x", b / a),
                    _ => "-".into(),
                };
                let top_bw = if bw > 0.0 { bw } else { bw2 };
                let regime = if n * 4 <= 32 * 1024 {
                    "L1 cache"
                } else if n * 4 <= 512 * 1024 {
                    "L2 cache"
                } else if n * 4 <= 16 * 1024 * 1024 {
                    "L3 cache"
                } else {
                    "DRAM"
                };
                println!("  {:>10}  {:>10}  {:>10}  {:>10}  {:>8.1}  {}", n, s512, s256, ratio_s, top_bw, regime);
            }
        } else {
            for &n in &sizes {
                let sw_iters = if n <= 4096 { iters.max(200) } else { iters.clamp(10, 30) };
                match bench_single_ctx_kasm(&raw, CpuTierOverride::Auto, n, inner, sw_iters) {
                    Ok((_, _, _, _, ns, g)) => {
                        sweep_ns_per_e.push((n, ns / n as f64));
                        println!("  {:>10}  {:>8.2}ns/e  {:>8.3}ms  {:>8.1} GiB/s", n, ns / n as f64, ns / 1e6, g);
                    }
                    Err(e) => {
                        eprintln!("sweep error at N={n}: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
        }
        // Detect non-monotonic power-of-two latency spikes (>15% worse than both neighbors) -> 4K cache set-aliasing!
        for w in sweep_ns_per_e.windows(3) {
            let ((n_lo, t_lo), (n_mid, t_mid), (n_hi, t_hi)) = (w[0], w[1], w[2]);
            if n_mid >= 4096 && t_mid > t_lo * 1.15 && t_mid > t_hi * 1.12 {
                let pct = ((t_mid / t_lo.max(t_hi)) - 1.0) * 100.0;
                println!(
                    "  [4K-ALIAS] Non-monotonic +{pct:.0}% latency dip at N={n_mid} ({t_mid:.2}ns/e vs {t_lo:.2}ns/e @ {n_lo} & {t_hi:.2}ns/e @ {n_hi}) — likely L1/L2 4K set-aliasing; fix: `StaggeredSoa` (Rust) or `kproof.alloc_staggered()` (Python)"
                );
            }
        }
        return ExitCode::SUCCESS;
    }

    println!(
        "=== kproof bench-kernel: {} (elems={}, inner={}, iters={}) ===",
        file.display(),
        elems,
        inner,
        iters
    );

    if is_kproof {
        let variants = match compile_and_verify_both(&raw, Abi::host()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("compile/verify failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut results: Vec<(Target, f64, f64, kproof_runtime::PerfAuditReport)> = Vec::new();
        for v in variants {
            if !kproof_exec::host_supports_all(&v.module.contract.required_features) {
                println!(
                    "  [SKIP] {:<28} (host lacks {:?})",
                    v.module.contract.name, v.module.contract.required_features
                );
                continue;
            }
            let tier = match v.target {
                Target::Avx512 => CpuTierOverride::Avx512,
                Target::Avx2 => CpuTierOverride::Avx2,
            };
            let audit = kproof_runtime::analyze_kernel(&v.code, &v.module.contract, &v.proof, None);
            match bench_single_ctx_kasm(&v.kasm_text, tier, elems, inner, iters) {
                Ok((name, feats, bytes, ver_us, med_ns, gib_s)) => {
                    println!(
                        "  {:<28} [{:<18}] {:>5}B  ver={:>6.1}us  med={:>7.3}ms  ({:>5.2} ns/elem, {:>5.1} GiB/s, {})",
                        name,
                        feats.join(","),
                        bytes,
                        ver_us,
                        med_ns / 1e6,
                        med_ns / elems.max(1) as f64,
                        gib_s,
                        audit.static_profile,
                    );
                    for h in &audit.hints {
                        println!("    [PERF-AUDIT] {h}");
                    }
                    results.push((v.target, med_ns, gib_s, audit));
                }
                Err(e) => {
                    eprintln!("  [ERR] {:?}: {e}", v.target);
                    return ExitCode::FAILURE;
                }
            }
        }
        if let (Some((_, ns512, bw512, a512)), Some((_, ns256, _, a256))) = (
            results.iter().find(|(t, _, _, _)| *t == Target::Avx512),
            results.iter().find(|(t, _, _, _)| *t == Target::Avx2),
        ) {
            let ratio = ns256 / ns512;
            println!("  AVX-512 vs AVX2 speedup: {:.2}x", ratio);
            if ratio < 1.15 && *bw512 < 35.0 {
                println!(
                    "  [PERF-ANOMALY] AVX-512 scaling ({ratio:.2}x) below expected ~1.5-2.0x while below DRAM ceiling ({bw512:.1} GiB/s)!"
                );
                println!(
                    "    Tier diff: AVX-512(insns={}, mem={}, rodata={}, copies={}, xdomain={}, div/sqrt={}, free_vecs={}) vs AVX2(insns={}, mem={}, rodata={}, copies={}, xdomain={}, div/sqrt={}, free_vecs={})",
                    a512.loop_insns, a512.loop_mem_ops, a512.loop_rodata_loads, a512.loop_reg_copies, a512.loop_domain_crossings, a512.loop_div_sqrt, a512.free_volatile_vecs,
                    a256.loop_insns, a256.loop_mem_ops, a256.loop_rodata_loads, a256.loop_reg_copies, a256.loop_domain_crossings, a256.loop_div_sqrt, a256.free_volatile_vecs,
                );
            } else if *bw512 >= 35.0 {
                println!(
                    "  [ROOFLINE] High single-core bandwidth ({bw512:.1} GiB/s) — near single-core DRAM ceiling; fuse adjacent passes or run multi-core (`run_parallel()`)!"
                );
            }
            if *ns512 >= 1_500_000.0 && a512.static_profile != "Memory-Bound" {
                println!("  [PARALLEL] {:.2}ms {} kernel — native `run_parallel()` (`kproof_call_ctx_parallel`) recommended!", ns512 / 1e6, a512.static_profile);
            } else if *ns512 < 300_000.0 {
                println!("  [PARALLEL] {:.3}ms sub-ms kernel — 1-core is already ultra-fast (or use native Rust `kproof_call_ctx_parallel` ~3us dispatch).", ns512 / 1e6);
            }
        }
        ExitCode::SUCCESS
    } else {
        match bench_single_ctx_kasm(&raw, CpuTierOverride::Auto, elems, inner, iters) {
            Ok((name, feats, bytes, ver_us, med_ns, gib_s)) => {
                println!(
                    "  {:<28} [{:<18}] {:>5}B  ver={:>6.1}us  med={:>7.3}ms  ({:>5.2} ns/elem, {:>5.1} GiB/s)",
                    name,
                    feats.join(","),
                    bytes,
                    ver_us,
                    med_ns / 1e6,
                    med_ns / elems.max(1) as f64,
                    gib_s,
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("bench-kernel error: {e}");
                ExitCode::FAILURE
            }
        }
    }
}

/// Side-by-side static `perf_audit` + live timing diff between two `.kp` or `.kasm` kernels (`kproof diff before after`).
pub fn cmd_diff(before: &Path, after: &Path, elems: usize, inner: usize, iters: usize) -> ExitCode {
    let load_and_measure = |path: &Path| -> Result<(String, usize, kproof_runtime::PerfAuditReport, f64, f64), String> {
        let raw = crate::read_regular_text_bounded(path, crate::MAX_CLI_INPUT_BYTES)?;
        let is_kproof = is_kproof_ext(path);
        let kasm = if is_kproof {
            let tgt = if host_supports_full_avx512() {
                Target::Avx512
            } else {
                Target::Avx2
            };
            let v = compile_and_verify_target(&raw, tgt, Abi::host()).map_err(|e| e.to_string())?;
            v.kasm_text
        } else {
            raw
        };
        let (module, bytes, proof, smap) = encode_kasm_text_with_map(&kasm, Abi::host())?;
        let cert = kproof_verify::verify(&bytes, &module.contract, &proof).map_err(|d| smap.format_diagnostic(&d))?;
        let audit = kproof_runtime::analyze_kernel(&bytes, &module.contract, &proof, Some(&smap));
        let (name, _feats, _sz, _vus, med_ns, gib_s) =
            bench_single_ctx_kasm(&kasm, CpuTierOverride::Auto, elems, inner, iters)?;
        Ok((name, cert.code_bytes, audit, med_ns, gib_s))
    };

    let (nb, sz_b, ab, ns_b, bw_b) = match load_and_measure(before) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("diff error (before '{}'): {e}", before.display());
            return ExitCode::FAILURE;
        }
    };
    let (na, sz_a, aa, ns_a, bw_a) = match load_and_measure(after) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("diff error (after '{}'): {e}", after.display());
            return ExitCode::FAILURE;
        }
    };

    let delta_i = |b: usize, a: usize| -> String {
        let d = a as isize - b as isize;
        if d == 0 {
            "0".into()
        } else if d > 0 {
            format!("+{d}")
        } else {
            format!("{d}")
        }
    };

    println!("=== kproof diff: {} vs {} (N={elems}, iters={iters}) ===", before.display(), after.display());
    println!("  {:<24} {:>14} {:>14} {:>12}", "Metric", nb, na, "Delta");
    println!("  {}", "-".repeat(68));
    println!("  {:<24} {:>13}B {:>13}B {:>12}", "Code bytes", sz_b, sz_a, delta_i(sz_b, sz_a));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Hot loop insns", ab.loop_insns, aa.loop_insns, delta_i(ab.loop_insns, aa.loop_insns));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Loop .rodata loads", ab.loop_rodata_loads, aa.loop_rodata_loads, delta_i(ab.loop_rodata_loads, aa.loop_rodata_loads));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Loop reg copies", ab.loop_reg_copies, aa.loop_reg_copies, delta_i(ab.loop_reg_copies, aa.loop_reg_copies));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Domain crossings", ab.loop_domain_crossings, aa.loop_domain_crossings, delta_i(ab.loop_domain_crossings, aa.loop_domain_crossings));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Div/sqrt ops", ab.loop_div_sqrt, aa.loop_div_sqrt, delta_i(ab.loop_div_sqrt, aa.loop_div_sqrt));
    println!("  {:<24} {:>13}c {:>13}c {:>12}", "Est crit-path", ab.loop_crit_path_cycles, aa.loop_crit_path_cycles, delta_i(ab.loop_crit_path_cycles, aa.loop_crit_path_cycles));
    println!("  {:<24} {:>14} {:>14} {:>12}", "Free volatile vecs", ab.free_volatile_vecs, aa.free_volatile_vecs, delta_i(ab.free_volatile_vecs, aa.free_volatile_vecs));
    let speedup = ns_b / ns_a.max(1.0);
    let pct = (ns_b - ns_a) / ns_b.max(1.0) * 100.0;
    println!("  {}", "-".repeat(68));
    println!(
        "  {:<24} {:>11.3} ms {:>11.3} ms {:>11.2}x ({:+.1}%)",
        "Median runtime",
        ns_b / 1e6,
        ns_a / 1e6,
        speedup,
        pct
    );
    println!(
        "  {:<24} {:>9.1} GiB/s {:>9.1} GiB/s {:>+10.1} GiB/s",
        "Throughput",
        bw_b,
        bw_a,
        bw_a - bw_b
    );
    ExitCode::SUCCESS
}
