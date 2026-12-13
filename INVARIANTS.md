# `kproof` Security & Soundness Invariants

This 1-page specification defines the hard boundaries `kproof` **MUST NEVER** violate.
Use it as the falsification spec for independent security audits: **any proven violation with `file:line` + a failing test/PoC is a P0/P1 bug.**

---

## 1. Trust Boundaries

```text
Untrusted Source / Machine Bytes (Python `@kproof.kernel`, `.kp` DSL, `.kasm`, `.kbin` JSON, raw bytes)
   │  Untrusted compilers (`kproof-lang`, `kproof-encode`, `python/kproof/_lower.py`) are strictly OUTSIDE the TCB.
   ▼
Frozen Verification TCB (`kproof-spec` + `kproof-verify`, `#![forbid(unsafe_code)]`)
   │  Policy `kproof-policy-v0.15.0` | 13 files, 13,575 LOC | SHA-256 `8484e67c...`
   │  x86-64 (`iced-x86 = "=1.22.0"`) + pure-Rust AArch64 (Cargo feature `aarch64`) + Kani/Z3 formal suites
   │  Proves: allowlisted instructions, CFG/target validity, memory provenance & bounds,
   │  alignment, ABI callee-saved preservation, and well-founded loop termination.
   ▼
W^X Loader & OS Runtime (`kproof-exec`, `kproof-runtime`, `kproof-store`)
   │  W^X pages (`.text` RX + `.rodata` RO on separate page boundary, bracketed by guard pages — never RWX).
   │  `VerifiedStore` re-runs live TCB verification before trusting any on-disk entry.
   ▼
Single Rust ABI v19 Boundary (`kproof-ffi`) + Thin Python C-Ext (`_kproof_ext.c`)
   │  Every ContextStruct call passes explicit `KproofBufferDesc[]` extents + `KproofExecOpts`
   │  (`max_work_iters`, `KPROOF_EXEC_FLAG_STRICT_UNTRUSTED`) validated inside Rust after snapshotting.
   │  Compile-time SHA-256 `KPROOF_BUILD_ID` handshake links `_kproof_ext.c` to `kproof_ffi`.
   │  `scripts/check_single_boundary_exec.py` enforces zero direct execution outside authorized Rust sinks.
```

---

## 2. Hard Security Invariants (MUST NEVER HAPPEN)

1. **TCB Immutability & Zero Unsafe:**
   - `crates/kproof-spec` and `crates/kproof-verify` MUST keep `#![forbid(unsafe_code)]` (0 unsafe expressions) and pinned `iced-x86 = "=1.22.0"`.
   - Any change to `crates/kproof-spec/src/lib.rs` or `crates/kproof-verify/src/**/*.rs` MUST intentionally bump `POLICY_VERSION` and update the frozen SHA-256 guardrail in `.github/workflows/ci.yml` and `scripts/audit.sh`.
   - Zero `unsafe` in `kproof-encode`, `kproof-store`, and `kproof-lang` (`cargo-geiger` 0/0).
2. **Verifier Soundness (Zero False Accepts):**
   - No verified x86-64 or AArch64 program may execute a forbidden/privileged/system/indirect-branch instruction, read an uninitialized GPR/vector/opmask, clobber a callee-saved register, perform out-of-bounds or misaligned memory access, write to a `ReadOnly` region or `ContextStruct`, or fail to terminate.
   - Abstract domain arithmetic (`check/arith.rs`, `domain/facts.rs`, `check/step.rs`) must be mathematically sound over all 64-bit bitvector states — checked by 13 Kani CBMC harnesses (6 in `check/arith.rs`, 2 domain, 5 `-Z stubbing` real-TCB V1–V4 proofs), 75/75 Z3 SMT obligations (`tools/z3_domain_smt.py`), N=10k Rust-vs-Z3 verdict differential, `v2_path_probe_arith`, extremal unit proofs, `wave8_tcb_stress_and_oracle`, `iced_crosscheck`, and the bare-metal differential `kproof-qa check-soundness` fuzzer.
   - Verification CPU/memory cost is bounded by structural contract caps (`MAX_CONTRACT_REGIONS = 128`, `MAX_CTX_FIELDS = 128`, `MAX_LOOP_INVARIANTS = 256`, `MAX_INVARIANT_FACTS = 128`) and `MAX_TOTAL_FACT_WORK = 250_000` (failing closed with `PathBudgetExceeded`).
3. **Strict W^X & Guard-Page Hygiene:**
   - Executable pages (`WxCodePage::load_split`) are NEVER mapped simultaneously writable and executable (`RWX`); `.rodata` sits on a strictly non-executable RO page; unused bytes are filled with `0xCC` traps; mappings are freed deterministically on `Drop`.
   - `GuardedBuffer` brackets payload pages with `PAGE_NOACCESS` / `PROT_NONE` guard pages on both sides and tail-aligns payload against the trailing guard page.
4. **Single Rust ABI v19 Boundary & Concurrency Safety:**
   - Every C ABI entry point catches Rust panics (`ffi_catch`), snapshots caller `ContextStruct` and `KproofBufferDesc[]` bytes into private stack storage before validation+invocation (zero caller TOCTOU), rejects short/null/misaligned/wrapping/readonly-as-writable buffers, enforces `max_work_iters` & `KPROOF_EXEC_FLAG_STRICT_UNTRUSTED` (including cumulative budgets in batch dispatch and on `.kbin` reloads), rejects overlapping `ReadWrite` spans in parallel dispatch, and masks sub-64-bit scalar returns.
   - `FastPool` background workers must never suffer lost wakeups, data races, or stack `DispatchState` use-after-free (including on caller unwind or post-`fork()` in child processes via `pthread_atfork` + `getpid()` checks).
   - `_kproof_ext.c` must match `kproof_build_id()` at bind time, never leak CPython buffer/object refcounts, pass full `KproofBufferDesc` extents to Rust, and pass Linux GCC AddressSanitizer + UBSan (`14/14` torture suite).
5. **Integrity-Checked, Always Re-Verified `.kbin` Bundles & Cache Integrity:**
   - All `.kbin` / `.kasm` / store disk reads use `O_NOFOLLOW | O_NONBLOCK` (POSIX) or `FILE_FLAG_OPEN_REPARSE_POINT` (Windows), regular-file `fstat`, and strict byte caps.
   - `kproof.load_bundle_json(..., trust_sdk_meta=False)` ignores untrusted `sdk_meta` hints completely; `trust_sdk_meta=True` requires exact `sdk_meta_sha256` match AND full contract validation (`validate_sdk_meta`).
   - `VerifiedStore::get_checked` and `verify_or_load` always re-verify code bytes through live `kproof-verify` and match all certificate fields before accepting a cache entry.

---

## 3. How to Run a Fresh-Context Audit

1. Collect telemetry: `bash scripts/audit.sh` (or `--strict` for a full release gate).
2. Review [docs/TCB-WALKTHROUGH.md](docs/TCB-WALKTHROUGH.md) for a file-by-file map of the locked TCB.
3. Open a fresh conversation (ideally a second model family) with read-only access and prompt:
   > *"Read `INVARIANTS.md` and `docs/TCB-WALKTHROUGH.md` and audit ONE surface of `kproof` (`kproof-verify` domain | `kproof-verify` decoder | `kproof-exec` & `kproof-store` | `kproof-ffi` ABI v19 & `FastPool` | `python/kproof/_kproof_ext.c`). Only report bugs you can prove with exact `file:line`, concrete failure mechanics, and a reproducible test."*
4. Write the failing regression test **first**, confirm red -> green, and keep it in the workspace suite.
