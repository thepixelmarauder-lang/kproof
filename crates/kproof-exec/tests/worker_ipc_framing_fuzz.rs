//! Gun #7 push-harder — `worker.rs` IPC framing fuzz (malformed/oversized
//! `WorkerRequest`/`WorkerResponse` payloads) against the REAL
//! `execute_in_worker` parent-side logic, using fake `/bin/sh` workers whose
//! stdout/exit behaviour is fully controlled.
//!
//! Attack surface pinned (worker.rs):
//!   - pre-spawn request size cap (`MAX_WORKER_INPUT_BYTES`, 16 MiB) — oversized
//!     requests must be rejected BEFORE spawn (nonexistent worker exe proves it);
//!   - sentinel framing (`WORKER_IPC_SENTINEL` = `__KPROOF_WORKER_JSON_V1__:`):
//!     missing / mid-line spoofing / last-line-wins / malformed & truncated JSON /
//!     missing required fields;
//!   - stdout bound (`MAX_WORKER_OUTPUT_BYTES`, 16 MiB) with truncation + reject;
//!   - non-UTF-8 stdout rejection;
//!   - child failure detail propagation (exit status + stderr text, signal death);
//!   - bounded timeout + process-group kill (no hang on `sleep` child);
//!   - grandchild holding stdout after leader exit (`setsid`) must not hang the
//!     parent beyond the bounded drain budget;
//!   - `env_clear()` + `KPROOF_WORKER_INTERNAL=1` exact child environment;
//!   - `return_f32_bits` -> `return_f32` materialization;
//!   - request-side serde round-trip for every `WorkerCall` variant + a
//!     malformed-JSON matrix that must fail closed (no panic).
//!
//! Unix-only (fake workers are POSIX sh scripts). Runs under normal cargo test,
//! Nightly Rust ASan, and in the v2 Gun #7 push driver.

#![cfg(unix)]

use kproof_exec::{
    execute_in_worker, ExecError, WorkerCall, WorkerRequest, MAX_WORKER_INPUT_BYTES,
    WORKER_IPC_SENTINEL,
};
use kproof_spec::Abi;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Create an executable fake-worker script with the given body.
fn fake_worker(body: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("kp_ipc_fuzz_{}_{}.sh", std::process::id(), n));
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn cleanup(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// One `printf '%s\n' '<line>'` sh line. `line` must avoid single quotes
/// (all payloads here are pure JSON/ASCII without `'`).
fn emit(line: &str) -> String {
    debug_assert!(!line.contains('\''), "single quote in payload: {line:?}");
    format!("printf '%s\\n' '{line}'\n")
}

fn req(code_hex: &str) -> WorkerRequest {
    WorkerRequest {
        abi: Abi::SysV64,
        code_hex: code_hex.to_string(),
        call: WorkerCall::Const0,
        min_align: None,
        rodata_offset: None,
    }
}

const OK_JSON: &str =
    r#"{"return_value":42,"return_f32":null,"return_f32_bits":null,"output_bytes_hex":null,"load_ns":1,"exec_ns":2}"#;

fn assert_crashed(e: &ExecError, needle: &str, ctx: &str) {
    match e {
        ExecError::WorkerCrashed(msg) => assert!(
            msg.contains(needle),
            "{ctx}: WorkerCrashed msg missing {needle:?}: {msg:?}"
        ),
        other => panic!("{ctx}: expected WorkerCrashed({needle:?}), got {other:?}"),
    }
}

fn run_worker(
    w: &Path,
    r: &WorkerRequest,
    timeout: Duration,
) -> Result<kproof_exec::WorkerResponse, ExecError> {
    // Under parallel cargo test, a sibling thread's fork() inside pre_exec can briefly
    // inherit a newly-written script's writable fd, yielding transient Linux ETXTBSY (26).
    for _ in 0..10 {
        match execute_in_worker(w, r, timeout) {
            Err(ExecError::Io(ref e)) if e.raw_os_error() == Some(26) => {
                std::thread::sleep(Duration::from_millis(10));
            }
            other => return other,
        }
    }
    execute_in_worker(w, r, timeout)
}

#[test]
fn ipc_valid_response_ok() {
    let w = fake_worker(&emit(&format!("{WORKER_IPC_SENTINEL}{OK_JSON}")));
    let resp = run_worker(&w, &req("41"), Duration::from_secs(10)).expect("valid response");
    assert_eq!(resp.return_value, 42);
    assert_eq!(resp.load_ns, 1);
    assert_eq!(resp.exec_ns, 2);
    cleanup(&w);
}

#[test]
fn ipc_missing_sentinel_rejected() {
    let w = fake_worker("printf 'hello\\nworld\\n'");
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("no sentinel");
    assert_crashed(&e, "missing framed", "missing-sentinel");
    cleanup(&w);
}

#[test]
fn ipc_sentinel_midline_spoof_rejected() {
    // Sentinel NOT at line start (stdout spoofing attempt) must not count.
    let w = fake_worker(&emit(&format!("xx {WORKER_IPC_SENTINEL}{OK_JSON}")));
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("mid-line sentinel");
    assert_crashed(&e, "missing framed", "mid-line-sentinel");
    cleanup(&w);
}

#[test]
fn ipc_malformed_and_truncated_json_rejected() {
    let w = fake_worker(&emit(&format!("{WORKER_IPC_SENTINEL}{{oops")));
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("malformed json");
    assert!(matches!(e, ExecError::Json(_)), "malformed json: {e:?}");
    cleanup(&w);

    let w2 = fake_worker(&emit(&format!(
        r#"{}{{"abi":"SysV64","code_hex":"41","call":{{"kind":"Const0""#,
        WORKER_IPC_SENTINEL
    )));
    let e2 = run_worker(&w2, &req("41"), Duration::from_secs(10)).expect_err("truncated json");
    assert!(matches!(e2, ExecError::Json(_)), "truncated json: {e2:?}");
    cleanup(&w2);
}

#[test]
fn ipc_missing_required_field_rejected() {
    // exec_ns missing -> serde_json error (fail closed, no silent default).
    let w = fake_worker(&emit(&format!(
        r#"{}{{"return_value":42,"load_ns":1}}"#,
        WORKER_IPC_SENTINEL
    )));
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("missing field");
    assert!(matches!(e, ExecError::Json(_)), "missing field: {e:?}");
    cleanup(&w);
}

#[test]
fn ipc_last_sentinel_line_wins() {
    let w = fake_worker(&format!(
        "{}{}{}",
        emit(&format!(r#"{}{{"return_value":7,"load_ns":0,"exec_ns":0}}"#, WORKER_IPC_SENTINEL)),
        emit("garbage between frames"),
        emit(&format!("{WORKER_IPC_SENTINEL}{OK_JSON}")),
    ));
    let resp = run_worker(&w, &req("41"), Duration::from_secs(10)).expect("last sentinel wins");
    assert_eq!(resp.return_value, 42, "first sentinel line must NOT win");
    cleanup(&w);
}

#[test]
fn ipc_non_utf8_stdout_rejected() {
    let w = fake_worker(&format!(
        "printf '\\377\\376'\n{}",
        emit(&format!("{WORKER_IPC_SENTINEL}{OK_JSON}"))
    ));
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("non-utf8");
    assert_crashed(&e, "not valid UTF-8", "non-utf8");
    cleanup(&w);
}

#[test]
fn ipc_stdout_overflow_capped_and_rejected() {
    // 17,000,000 bytes of 'a' (> 16 MiB cap) + ignore SIGPIPE so the child exits 0
    // after the parent closes the stdout pipe on hitting the cap, allowing worker.rs
    // to report the explicit MAX_WORKER_OUTPUT_BYTES truncation diagnostic.
    let w = fake_worker(&format!(
        "trap '' PIPE\n(head -c 17000000 /dev/zero | tr '\\0' 'a') 2>/dev/null || true\n{} 2>/dev/null || true\nexit 0",
        emit(&format!("{WORKER_IPC_SENTINEL}{OK_JSON}")).trim_end()
    ));
    let e = run_worker(&w, &req("41"), Duration::from_secs(30)).expect_err("stdout overflow");
    assert_crashed(&e, "exceeded MAX_WORKER_OUTPUT_BYTES", "stdout-overflow");
    cleanup(&w);
}

#[test]
fn ipc_child_exit_status_and_stderr_detail() {
    let w = fake_worker("echo boom >&2; exit 3");
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("exit 3");
    assert_crashed(&e, "exit status Some(3)", "exit-status");
    assert_crashed(&e, "boom", "stderr-detail");
    cleanup(&w);
}

#[test]
fn ipc_child_signal_death_detail() {
    let w = fake_worker("kill -9 $$");
    let e = run_worker(&w, &req("41"), Duration::from_secs(10)).expect_err("sigkill");
    assert_crashed(&e, "signal 9", "signal-death");
    cleanup(&w);
}

#[test]
fn ipc_timeout_kills_tree_without_hanging() {
    let w = fake_worker("sleep 5");
    let t0 = Instant::now();
    let e = run_worker(&w, &req("41"), Duration::from_millis(400)).expect_err("timeout");
    assert!(matches!(e, ExecError::Timeout(_)), "timeout: {e:?}");
    assert!(
        t0.elapsed() < Duration::from_secs(3),
        "timeout path waited {:?} (process-group kill failed?)",
        t0.elapsed()
    );
    cleanup(&w);
}

#[test]
fn ipc_grandchild_holding_stdout_does_not_hang_parent() {
    // setsid-detached grandchild keeps the stdout pipe alive past leader exit;
    // the bounded drain budget must turn that into a Timeout, not a hang.
    // Ready-file handshake (post-sign-off fix, 2026-12-11): the leader busy-waits
    // until the detached grandchild has written the ready file, so the parent's
    // process-group kill can never land before `setsid(2)` escapes to a new pgid.
    // (Pre-existing race: under full-workspace parallel load the kill could beat
    // `setsid` — the grandchild died, stdout hit EOF before the 2 s drain budget,
    // and the parent saw WorkerCrashed("missing sentinel") instead of Timeout.)
    if !std::process::Command::new("setsid")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    {
        eprintln!("[skip] setsid not available");
        return;
    }
    let w = fake_worker(
        "rdy=\"$0.rdy\"\n\
         setsid sh -c 'printf x > \"$1\"; exec sleep 3' _ \"$rdy\" &\n\
         while [ ! -s \"$rdy\" ]; do :; done\n\
         rm -f \"$rdy\"\n\
         exit 0",
    );
    let t0 = Instant::now();
    let e = run_worker(&w, &req("41"), Duration::from_secs(5)).expect_err("grandchild timeout");
    assert!(matches!(e, ExecError::Timeout(_)), "grandchild: {e:?}");
    assert!(
        t0.elapsed() < Duration::from_secs(4),
        "grandchild path waited {:?} (drain budget unbounded?)",
        t0.elapsed()
    );
    cleanup(&w);
}

#[test]
fn ipc_env_clear_and_internal_gate_verified() {
    // env_clear() strips inherited parent env vars (HOME, PATH, USER, etc.) and sets
    // KPROOF_WORKER_INTERNAL=1. Note `/bin/sh` itself initializes `PWD` on startup.
    let w = fake_worker(&format!(
        "[ -z \"${{HOME:-}}\" ] || exit 31\n\
         [ -z \"${{USER:-}}\" ] || exit 33\n\
         [ \"$KPROOF_WORKER_INTERNAL\" = \"1\" ] || exit 32\n\
         {}",
        emit(&format!("{WORKER_IPC_SENTINEL}{OK_JSON}"))
    ));
    let resp = run_worker(&w, &req("41"), Duration::from_secs(10))
        .expect("env_clear child environment must strip parent vars and set KPROOF_WORKER_INTERNAL=1");
    assert_eq!(resp.return_value, 42);
    cleanup(&w);
}

#[test]
fn ipc_f32_bits_materialized_into_return_f32() {
    // 0x4000_0000 = 1073741824u32 = 2.0f32
    let w = fake_worker(&emit(&format!(
        r#"{}{{"return_value":0,"return_f32_bits":1073741824,"load_ns":0,"exec_ns":0}}"#,
        WORKER_IPC_SENTINEL
    )));
    let resp = run_worker(&w, &req("41"), Duration::from_secs(10)).expect("bits response");
    assert_eq!(resp.return_f32_bits, Some(1073741824u32));
    assert_eq!(resp.return_f32, Some(2.0f32));
    cleanup(&w);
}

#[test]
fn ipc_oversized_request_rejected_before_spawn() {
    // 17 MiB code_hex payload > MAX_WORKER_INPUT_BYTES (16 MiB): pre-spawn reject.
    // A nonexistent worker exe PROVES the size cap fired before spawn()
    // (otherwise the error would be ExecError::Io(NotFound)).
    let big = req(&"a".repeat(17 * 1024 * 1024));
    let e = execute_in_worker(
        Path::new("/nonexistent/kproof-worker-xyz"),
        &big,
        Duration::from_secs(10),
    )
    .expect_err("oversized request");
    assert_crashed(&e, "exceeds MAX_WORKER_INPUT_BYTES", "oversized-request");
    assert_eq!(MAX_WORKER_INPUT_BYTES, 16 * 1024 * 1024);
}

#[test]
fn ipc_small_request_missing_exe_is_io_error() {
    // Contrast case: a small request DOES attempt spawn -> Io(NotFound),
    // proving the oversized case above was rejected pre-spawn.
    let e = execute_in_worker(
        Path::new("/nonexistent/kproof-worker-xyz"),
        &req("41"),
        Duration::from_secs(10),
    )
    .expect_err("missing exe");
    assert!(matches!(e, ExecError::Io(_)), "missing exe: {e:?}");
}

#[test]
fn request_side_serde_roundtrip_and_malformed_matrix() {
    // Round-trip every WorkerCall variant through the exact framing serde path.
    let reqs = [
        req("41"),
        WorkerRequest {
            abi: Abi::Win64,
            code_hex: "9090".into(),
            call: WorkerCall::Scalar2 { a: 1, b: 2 },
            min_align: Some(64),
            rodata_offset: Some(16),
        },
        WorkerRequest {
            abi: Abi::Aapcs64,
            code_hex: String::new(),
            call: WorkerCall::Scalar4 {
                a: u64::MAX,
                b: 0,
                c: 7,
                d: 8,
            },
            min_align: None,
            rodata_offset: None,
        },
        WorkerRequest {
            abi: Abi::SysV64,
            code_hex: "41".into(),
            call: WorkerCall::SumU32 { data: vec![1, 2, 3] },
            min_align: None,
            rodata_offset: None,
        },
        WorkerRequest {
            abi: Abi::SysV64,
            code_hex: "41".into(),
            call: WorkerCall::MemcpyU8 { src: vec![0, 255, 7] },
            min_align: None,
            rodata_offset: None,
        },
        WorkerRequest {
            abi: Abi::SysV64,
            code_hex: "41".into(),
            call: WorkerCall::DotF32 {
                a: vec![1.5, -2.5],
                b: vec![0.25, 4.0],
            },
            min_align: None,
            rodata_offset: None,
        },
        WorkerRequest {
            abi: Abi::SysV64,
            code_hex: "41".into(),
            call: WorkerCall::AabbBatch {
                min_x: vec![0.0, 1.0],
                min_y: vec![0.0, 1.0],
                min_z: vec![0.0, 1.0],
                max_x: vec![1.0, 2.0],
                max_y: vec![1.0, 2.0],
                max_z: vec![1.0, 2.0],
                query: [0.5, 0.5, 0.5, 1.5, 1.5, 1.5],
            },
            min_align: None,
            rodata_offset: None,
        },
    ];
    for (i, r) in reqs.iter().enumerate() {
        let bytes = serde_json::to_vec(r).unwrap();
        let back: WorkerRequest =
            serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("roundtrip #{i} failed: {e}"));
        assert_eq!(format!("{back:?}"), format!("{r:?}"), "roundtrip #{i} drift");
    }

    // Malformed WorkerRequest JSON matrix: every sample must fail closed.
    let malformed = [
        "",
        "[]",
        "{}",
        r#"{"abi":"SysV64"}"#,
        r#"{"abi":"SysV64","code_hex":"41"}"#,
        r#"{"abi":"Bogus","code_hex":"41","call":{"kind":"Const0"}}"#,
        r#"{"abi":"SysV64","code_hex":"41","call":{"kind":"Bogus"}}"#,
        r#"{"abi":"SysV64","code_hex":"41","call":{}}"#,
        r#"{"abi":5,"code_hex":"41","call":{"kind":"Const0"}}"#,
        r#"{"abi":"SysV64","code_hex":[1,2],"call":{"kind":"Const0"}}"#,
        r#"{"abi":"SysV64","code_hex":"41","call":{"kind":"Scalar2","a":1}}"#,
        r#"{"abi":"SysV64","code_hex":"41","call":{"kind":"Const0""#,
    ];
    for (i, s) in malformed.iter().enumerate() {
        let r: Result<WorkerRequest, _> = serde_json::from_str(s);
        assert!(
            r.is_err(),
            "malformed #{i} ({s:?}) unexpectedly parsed: {:?}",
            r.ok()
        );
    }
}
