# Security Policy & Threat Model (`kproof` v0.19.0 / `kproof-policy-v0.15.0`)

`kproof` statically verifies raw x86-64 and AArch64 machine code against a declared memory, ABI, ISA, and termination contract before mapping it into W^X executable memory.

This document defines the trust boundaries, what `kproof-verify` proves, what the runtime boundary enforces, where OS isolation is still required, and how every release is verified. See [SPEC.md](SPEC.md) for the formal specification, [INVARIANTS.md](INVARIANTS.md) for the 1-page falsification spec, [docs/TCB-WALKTHROUGH.md](docs/TCB-WALKTHROUGH.md) for a guided code review of the TCB, and [docs/AUDIT-HISTORY.md](docs/AUDIT-HISTORY.md) for the complete historical audit record (`v0.8.0` – `v0.19.0`).

---

## 1. Trust Boundaries

### Static Verification TCB (`#![forbid(unsafe_code)]`, CI-frozen at `kproof-policy-v0.15.0`)
- **`crates/kproof-spec`** (`#![forbid(unsafe_code)]`, 1 file, 1,877 LOC) — contract schema (`Arch::X86_64` & `Arch::Aarch64`, Win64/SysV64/AAPCS64 ABIs, strict map-only deserialization, `ErrorOwner` classification, structural DoS caps, SHA-256 certificate hashing).
- **`crates/kproof-verify`** (`#![forbid(unsafe_code)]`, 12 files, 11,698 LOC) — fail-closed dual-mode x86-64 decoder (`iced-x86 = "=1.22.0"`, Intel + AMD cross-check, automatic CPUID feature cross-check) + pure-Rust zero-dependency AArch64 decoder (Cargo feature `aarch64`), shared CFI/ABI/stack/bounds/provenance/NT-store `sfence` abstract interpreter (backed by 13 Kani CBMC harnesses across `check/arith.rs` + `tests/`, 75 Z3 SMT obligations, and Rust-vs-Z3 verdict differential), global fact-work DoS cap (`MAX_TOTAL_FACT_WORK = 250_000`), and depth-2 lexicographic termination checker. Zero C FFI, zero SMT/LLVM dependencies, and **zero compile-time dependency on `kproof-encode` or `kproof-lang`**.
- **CI-Frozen TCB SHA-256** (LF-normalized over all 13 files / 13,575 LOC):
  `8484e67cda7709780ad317a99485cbc7d8cd4df527f70fd541b76eb4ae02ccc7`

### Untrusted Code Generators (Outside the TCB)
`kproof-lang` (`.kp` DSL compiler), `kproof-encode` (`.kasm` assembler), `python/kproof/_lower.py` (`@kproof.kernel` Python AST lowerer), `kproof-cli`, and external compilers or LLMs are **untrusted for machine-code safety**. Every byte they produce is independently decoded and verified by `kproof-verify` before W^X loading.

### Single Runtime Invocation Boundary (Trusted for Preconditions & W^X Lifecycle)
- **`crates/kproof-exec`** — W^X page transitions (`RW -> RX`, never `RWX`), `.text` / read-only `.rodata` page splitting bracketed by `PAGE_NOACCESS`/`PROT_NONE` guard pages, and `GuardedBuffer` hardware fault test utilities.
- **`crates/kproof-runtime` & `crates/kproof-ffi` (ABI v19)** — the single canonical runtime safety boundary. Every `ContextStruct` invocation takes explicit `KproofBufferDesc[]` buffer extents and optional `KproofExecOpts` (`max_work_iters`, `KPROOF_EXEC_FLAG_STRICT_UNTRUSTED`, `KPROOF_EXEC_FLAG_FLUSH_DENORMALS`), snapshots caller `ctx` and `bufs` into private stack memory (zero TOCTOU), and enforces bounds, alignment, non-null, writeability, pairwise `disjoint_from` / parallel `ReadWrite` non-aliasing, work budgets, and `pthread_atfork` + `getpid()` pool safety inside Rust before executing verified machine code.
- **`python/kproof/_kproof_ext.c` & `python/kproof/`** — thin NumPy buffer marshalling passing `KproofBufferDesc` extents into `kproof_ffi`, protected by a compile-time SHA-256 `KPROOF_BUILD_ID` handshake (`kproof_build_id()`), deferred UAF-proof handle retirement, and Linux GCC AddressSanitizer + UBSan CI testing. Enforced architecturally by `scripts/check_single_boundary_exec.py`.
- **`.kbin` Bundles & Disk Cache (`kproof-store`):** Loading a `.kbin` bundle or cache entry **never trusts the embedded certificate** — `kproof-verify` always re-runs from scratch on the raw bytes. Pass `trust_sdk_meta=False` (the default) when loading untrusted `.kbin` bundles, and pass an explicit `max_work_iters` budget to `load_verified(..., max_work_iters=...)` so reloaded kernels remain work-capped.

---

## 2. What `kproof-verify` Proves Statically

For every `ACCEPTED` kernel under `kproof-policy-v0.15.0`, `kproof-verify` proves:
1. **Allowlisted Instructions & Hardware Features:** No `syscall`, `int`, `call`, indirect jumps/calls, `ldmxcsr`/`stmxcsr`, `0x66` branch overrides, `0x67` address-size overrides, EVEX `{er}`/`{sae}` rounding, unaligned-faulting ops, or undeclared CPU features (double-checked against `iced-x86::CpuidFeature` on x86-64 and fixed-32-bit tables on AArch64).
2. **Control-Flow Integrity (CFI):** Every branch targets a valid decoded instruction boundary strictly `< code_end` (never into `.rodata`); no fallthrough off `code_end`; every path ends at canonical `ret`.
3. **ABI & Stack Discipline:** Win64 (`rbx, rbp, rdi, rsi, r12..r15`, `xmm6..xmm15`), SysV64 (`rbx, rbp, r12..r15`), and AAPCS64 (`x18`, `x30`, `x19..=x28`, `d8..=d15`) non-volatile registers are preserved on every `ret`; stack frames and pushes are bounded and balanced to zero before `ret`.
4. **Memory Provenance, Bounds, Alignment & NT Fencing:** Every load/store references a declared contract pointer, non-overlapping `ContextStruct` field, or `.rodata` offset, respects `ReadOnly` vs. `ReadWrite`, stays strictly within `[0, elem_size * len_param)`, and enforces alignment + mandatory `sfence` on every CFG path after non-temporal stores.
5. **Loop Termination:** Every back-edge targets a declared `LoopInvariant` with an inductive relational `FactStore` and a nonnegative `LoopVariant` proven to decrease strictly lexicographically.

---

## 3. Threat Model & Deployment Guidance

| Deployment Model | Recommended Isolation | What `kproof` Protects |
| :--- | :--- | :--- |
| **Operator-controlled / AI-assisted formulas** (analytics UDFs, quant pricing, DSP, game/engine formulas where the operator controls inputs and execution) | In-process verified execution (`kproof-ffi` ABI v19 + `max_work_iters` + `check_parity`) | Stops OOB reads/writes, RO mutation, ABI/stack corruption, illegal instructions, unaligned faults, infinite loops, and parallel buffer races before W^X loading. |
| **Mutually untrusted / hostile multi-tenant code** (arbitrary user formulas or raw `.kbin`/`.kasm` alongside secrets in the same host) | **OS process / container / VM + seccomp/AppContainer** (persistent isolated worker over shared memory + pipe, or container) **plus** `kproof-verify` + `KPROOF_EXEC_FLAG_STRICT_UNTRUSTED` + `max_work_iters` + wall-clock watchdog | Defense-in-depth inside the OS sandbox; architectural bounds proofs alone do **not** stop micro-architectural speculative side channels (e.g. Spectre v1) across shared-process secrets. |

### Explicit Non-Goals (Not Proved by `kproof-verify` Alone)
1. **Speculative side channels (Spectre v1):** Use OS process/VM isolation whenever untrusted code shares a host with secrets.
2. **Bounded wall-clock time:** Static termination proves a loop finishes, not that it finishes in `< 10 ms`. Always supply `max_work_iters` (enforced inside Rust ABI v19, including on `load_verified` reloads) and an OS/watchdog timeout for untrusted tenants.
3. **Formula semantic equivalence:** `kproof-verify` proves memory/ABI/ISA/termination safety, not that a formula matches business logic. Pair untrusted or AI-generated formulas with `kproof.check_parity(...)` / `kernel.fuzz_against(...)` (which automatically probes exact threshold and `+-1 ULP` `nextafter` boundary values).
4. **Crash-isolation test helper:** `kproof-exec`'s `_worker` is a crash-isolation harness with OS resource limits (`RLIMIT_*` / Job Objects), **not** a privilege-dropped multi-tenant OS sandbox.

---

## 4. Verification & Continuous Audit Harness

Every release is checked by `.github/workflows/ci.yml`, `scripts/audit.sh`, and `scripts/test-arm64-qemu.sh`:
- **TCB Freeze & Single-Boundary Guard:** Verifies `kproof-policy-v0.15.0` SHA-256 (`0` unsafe in TCB), `iced-x86 = "=1.22.0"`, and `scripts/check_single_boundary_exec.py` (all FFI/Python execution routes through Rust `KproofBufferDesc` validation).
- **Formal & Exhaustive Verifier Checks:** 13 Kani CBMC harnesses (6 in-crate `check/arith.rs`, 2 domain, and 5 `-Z stubbing` real-TCB V1–V4 proofs in `kani_v2_domain_proofs.rs`), 75/75 Z3 BV64/SMT obligations (`tools/z3_domain_smt.py`), N=10k Rust-vs-Z3 verdict differential (`crates/kproof-verify/examples/v2_verdict_diff.rs` + `tools/v2_verdict_diff.py`), `v2_path_probe_arith`, `iced_crosscheck` (`381,000+` decoded-form and EVEX gating checks), `wave8_tcb_stress_and_oracle`, `domain_fuzz`, `kproof-lang` grammar differential fuzzer, and 5 `libFuzzer` targets in `fuzz/`.
- **Adversarial QA Runner (`kproof-qa`):** 104-case negative security corpus covering all 31 `DiagCode`s (`kproof-qa negative-suite`) + bare-metal multi-contract soundness fuzzer (`kproof-qa check-soundness --iterations 5000`).
- **Sanitizers & Hardware Guard Pages:** Linux GCC AddressSanitizer + UBSan over the full 14-test `_kproof_ext.c` torture suite (including `N` vs `N-1` `PAGE_NOACCESS`/`PROT_NONE` guard-paged buffers), C/C++20 `-Wall -Wextra -Werror` + UBSan live bindgen header test, Linux `os.fork()`-after-`FastPool` test, ARM64 `qemu-aarch64` W^X execution (`scripts/test-arm64-qemu.sh`), and scheduled **Miri** + **TSan** runs.
- **Supply Chain & Static Linters (`scripts/audit.sh --strict`):** `cargo clippy`, `cargo-deny`, `cargo-geiger`, `zizmor`, `gitleaks`, and `.semgrep.yml`. Note: `scripts/audit.sh` without `--strict` explicitly reports `PARTIAL KPROOF AUDIT` whenever optional scanners are skipped; use `--strict` for release gating.

---

## 5. Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected soundness bugs, verifier bypasses, or runtime/FFI vulnerabilities. Report security issues privately via GitHub Security Advisories:

- <https://github.com/thepixelmarauder-lang/kproof/security/advisories>

Please include a minimal reproducer (`.kp` / `.kasm` / `.kbin` or raw x86-64/AArch64 bytes plus contract), host CPU/OS details, and `kproof` version / policy ID (`kproof-policy-v0.15.0`).
