#![deny(unsafe_code)]

mod negative;
mod soundness;

use clap::{Parser, Subcommand};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "kproof-qa",
    version,
    about = "Security QA runner for kproof (104-case negative corpus + differential soundness fuzzer)"
)]
struct QaCli {
    #[command(subcommand)]
    cmd: QaCmd,
}

#[derive(Subcommand)]
enum QaCmd {
    /// Execute the full 104-case negative security attack corpus (must reject 100% before native execution).
    NegativeSuite {
        #[arg(long)]
        json: bool,
    },
    /// Differentially fuzz `kproof-verify`'s scalar, branching, memory-loop, SIMD & raw-byte decoder rules.
    CheckSoundness {
        #[arg(long, default_value_t = 2000)]
        iterations: usize,
        #[arg(long, default_value_t = 0x2026_1202)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = QaCli::parse();
    match cli.cmd {
        QaCmd::NegativeSuite { json } => {
            let results = negative::run_negative_suite();
            let passed = results.iter().filter(|r| r.passed).count();
            let total = results.len();
            if json {
                println!("{}", serde_json::to_string_pretty(&results).unwrap());
            } else {
                for r in &results {
                    let tag = if r.passed { "PASS" } else { "FAIL" };
                    println!(
                        "[{tag}] {:<38} expected={:?} actual={:?}",
                        r.name, r.expected_code, r.actual_code
                    );
                }
                println!(
                    "Negative corpus summary: {passed}/{total} rejected with exact expected diagnostic."
                );
            }
            if passed == total {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        QaCmd::CheckSoundness {
            iterations,
            seed,
            json,
        } => {
            let report = soundness::run_soundness_fuzzer(iterations, seed);
            if json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            } else {
                println!(
                    "Scalar fuzzer:  iters={} accepted={} cpu_execs={} violations={}",
                    report.iterations,
                    report.accepted_programs,
                    report.concrete_executions,
                    report.soundness_violations.len()
                );
                println!(
                    "Mem/SIMD loops: mutants={} accepted={} rejected={} guarded_execs={} crashes={}",
                    report.mem_loop_mutants,
                    report.mem_loop_accepted,
                    report.mem_loop_rejected,
                    report.mem_loop_guarded_execs,
                    report.mem_loop_crashes
                );
                println!(
                    "Raw-byte chaos: cases={} rejected={} accepted={} crashes={}",
                    report.raw_byte_chaos_cases,
                    report.raw_byte_chaos_rejected,
                    report.raw_byte_chaos_accepted,
                    report.raw_byte_chaos_crashes
                );
                for v in &report.soundness_violations {
                    eprintln!(
                        "VIOLATION iter={} abi={} inputs={:?} claimed=[{}, {}] actual={}",
                        v.iteration,
                        v.abi,
                        v.inputs,
                        v.claimed_min,
                        v.claimed_max,
                        v.actual_cpu_rax
                    );
                }
            }
            let non_vacuous = report.accepted_programs > 0
                && report.concrete_executions > 0
                && report.mem_loop_rejected > 0
                && report.raw_byte_chaos_rejected > 0;
            if !non_vacuous {
                eprintln!(
                    "VACUOUS SOUNDNESS CHECK: accepted={} execs={} mem_rej={} chaos_rej={}",
                    report.accepted_programs,
                    report.concrete_executions,
                    report.mem_loop_rejected,
                    report.raw_byte_chaos_rejected
                );
                return ExitCode::FAILURE;
            }
            if report.soundness_violations.is_empty()
                && report.mem_loop_crashes == 0
                && report.raw_byte_chaos_crashes == 0
            {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_corpus_all_104_rejected_covering_all_31_diag_codes() {
        let res = negative::run_negative_suite();
        assert_eq!(res.len(), 104);
        let mut seen = std::collections::BTreeSet::new();
        for r in &res {
            assert!(
                r.passed,
                "negative case '{}' failed: expected {:?}, got {:?} ({:?})",
                r.name, r.expected_code, r.actual_code, r.diagnostic
            );
            seen.insert(format!("{:?}", r.expected_code));
        }
        assert_eq!(
            seen.len(),
            31,
            "negative suite must cover ALL 31 DiagCode variants, covered {}: {:?}",
            seen.len(),
            seen
        );
        // Fail-closed unknown Arch & CpuFeature JSON deserialization + backward-compat default Arch::X86_64.
        assert!(serde_json::from_str::<kproof_spec::Arch>("\"arm64\"").is_err());
        assert!(serde_json::from_str::<kproof_spec::CpuFeature>("\"avx10_256\"").is_err());
    }

    #[test]
    fn soundness_and_memory_loop_fuzzers_pass_zero_violations() {
        let report = soundness::run_soundness_fuzzer(400, 0x1234_5678);
        assert!(report.accepted_programs > 100);
        assert!(report.mem_loop_accepted > 0, "expected some valid memory-loop mutants");
        assert!(report.mem_loop_rejected > 50, "expected unsound memory-loop mutants rejected");
        assert!(report.soundness_violations.is_empty());
        assert_eq!(report.mem_loop_crashes, 0);
        assert!(report.raw_byte_chaos_cases >= 2000);
        assert_eq!(report.raw_byte_chaos_crashes, 0);
    }
}
