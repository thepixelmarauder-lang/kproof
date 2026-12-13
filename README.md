# `kproof`

**Run user-written and AI-generated numeric formulas at native CPU speed — with independent machine-code verification before execution.**

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/thepixelmarauder-lang/kproof?quickstart=1)

When your application lets users or LLMs define custom numeric calculations (DuckDB/Arrow SQL UDFs, pricing & risk rules, scoring pipelines), you usually have to choose between slow Python/NumPy callbacks, unsafe native JITs, or millisecond-heavy containers. `kproof` compiles restricted Python or `.kp` formulas into native SIMD machine code in milliseconds, then **treats its own compiler as untrusted** and statically verifies every final machine byte for memory bounds, allowlisted instructions, ABI preservation, and finite loop termination before mapping it executable.

### Architecture at a Glance (`v0.19.0` / `kproof-policy-v0.15.0`)
- **Frozen Safe-Rust Verification Core:** Every final byte is verified inside a **13-file, 13,575-LOC `#![forbid(unsafe_code)]` Rust TCB** (`kproof-spec` + `kproof-verify`, pinned `iced-x86 = "=1.22.0"`, zero LLVM, zero SMT solvers, zero C FFI). Inspect the entire verifier in one sitting via [TCB Walkthrough](docs/TCB-WALKTHROUGH.md) and try to break the 1-page falsification spec in [INVARIANTS.md](INVARIANTS.md).
- **Single Runtime Boundary (ABI v19):** Every invocation passes through one Rust boundary (`crates/kproof-ffi`) that snapshots and enforces caller buffer extents (`KproofBufferDesc`), alignment, writeability, non-aliasing, and work budgets (`max_work_iters`) before executing W^X (`RW -> RX`) code.
- **Platforms:** Native x86-64 Linux & Windows (AVX-512 / AVX2 compiler + W^X runtime), plus a pure-Rust **AArch64 static verifier & W^X executor** (`Abi::Aapcs64`, NEON/FP16, live-tested under `qemu-aarch64`, Cargo feature `aarch64`). On ARM64 / Apple Silicon, `@kproof.kernel(fallback=...)` falls back cleanly to Python (`FallbackKernel`).

Docs: [SPEC.md](SPEC.md) · [SECURITY.md](SECURITY.md) · [INVARIANTS.md](INVARIANTS.md) · [TCB Walkthrough](docs/TCB-WALKTHROUGH.md) · [LANGUAGE.md](LANGUAGE.md) · [COOKBOOK.md](COOKBOOK.md) · [C# P/Invoke Guide](docs/CSHARP-PINVOKE.md) · [Audit History](docs/AUDIT-HISTORY.md)

---

## Primary Use Case: Sandboxed Analytics & Numeric UDFs

If users or AI models define custom numeric formulas over columns (DuckDB/Arrow analytics, quant pricing, risk rules, DSP filters) and your application controls execution:

```python
import duckdb, pyarrow as pa, numpy as np, kproof

formula = """
def net_amount(valid: u8['n'], price: f64['n'], qty: f64['n'], discount: f64['n'], out: mut_f64['n'], n: int):
    for i in range(n):
        if valid[i] == 1:
            eff_disc = clamp(discount[i], 0.0, 0.50)
            rebate = 0.97 if price[i] >= 150.0 else 1.0
            out[i] = price[i] * qty[i] * (1.0 - eff_disc) * rebate
        else:
            out[i] = 0.0
"""

# 1. Compile untrusted formula with hard host caps (no eval/exec; pure AST -> .kp -> verified machine code)
with kproof.compile_untrusted(formula, max_elems=250_000, max_work_iters=65_536, fast_math=False) as k:
    # 2. Check formula semantics + automatic threshold/ULP boundary probes (150.0, nextafter(150.0, +-inf))
    kproof.check_parity(k, ref_net_amount, valid, price, qty, discount, out, len(price), rtol=1e-12, atol=1e-12)
    # 3. Persist portable .kbin artifact (re-verified from scratch by TCB on reload)
    k.save_verified("net_amount.kbin")

# 4. Reload after restart with explicit host work budget enforced inside Rust ABI v19
with kproof.load_verified("net_amount.kbin", trust_sdk_meta=True, max_work_iters=65_536) as k_live:
    ...  # Register as a zero-copy DuckDB vectorized Arrow SQL UDF (see examples/integrations/arrow_duckdb_udf.py)
```

Run the complete end-to-end DuckDB + PyArrow SQL UDF example (including true SQL `NULL` propagation, hostile formula rejection, `.kbin` reload budget enforcement, and boundary parity):

```bash
python examples/integrations/arrow_duckdb_udf.py --require-duckdb
```

### Authoring Languages
- **Python (`@kproof.kernel` and restricted `def` in `compile_untrusted`)** — recommended for Python, NumPy, DuckDB, Arrow, and PyTorch users. Supports `f32`, `f64`, `u32`, `u8`, `if/elif/else`, helper functions, bounded `break`, reductions, and stream compaction (`emit`).
- **`.kp` DSL (`compile_kproof` / `kproof_register_kproof_str`)** — recommended when embedding `kproof` in Rust, C, C++, or C# hosts without Python.
- **`.kasm` (internal/advanced)** — low-level assembly IR emitted by `kproof-lang`; useful for inspecting generated vector loops (`k.explain()`) or authoring hand-tuned verified kernels, not required for normal use.

---

## Reproducible Apples-to-Apples Benchmarks

Every number below was measured by [`examples/benchmarks/honest_compare.py`](examples/benchmarks/honest_compare.py) on Windows AMD64 (AVX-512F/BW/DQ/VL, 8 FastPool workers, Python 3.14.6, NumPy 2.4.6, DuckDB 2.0.1, PyArrow 26.0.1). Run `python examples/benchmarks/honest_compare.py` to reproduce on your hardware.

### 1. Bulk Black-Scholes `f32` (`N = 1,000,000`) — Matched Core Count & Matched Accuracy
- Cold compile + verify: **4.41 ms** (`fp exact`) · **2.29 ms** (`fast_math`)
- Cold `.kbin` reload + full TCB re-verify: **0.84 ms**

| Variant | Cores | Median Time | vs NumPy 1c | Max Rel Err vs `f64` | Break-Even vs Cold Compile |
| :--- | :---: | ---: | ---: | ---: | ---: |
| NumPy `f32` | 1 | 43.23 ms | 1.00× | `1.58e-05` | — |
| `kproof` (`fp exact`, matched accuracy) | 1 | **1.79 ms** | **24.2×** | `1.56e-05` | **1 call** |
| `kproof` (`fast_math`) | 1 | 1.90 ms | 22.7× | `2.00e-05` | 1 call |
| `kproof` (`fp exact`, `FastPool`) | 8 | **0.225 ms** | **192×** | `1.56e-05` | **1 call** |

### 2. Small-`N` Crossover Sweep (`fp exact` Black-Scholes `f32`)

| `N` | NumPy (1c) | `kproof` (1c) | `kproof` (8c) | 1c Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 28.5 µs | 0.6 µs | 0.7 µs | 47.5× |
| 1,024 | 40.2 µs | 2.3 µs | 2.4 µs | 17.5× |
| 4,096 | 67.9 µs | 7.6 µs | 7.6 µs | 8.9× |
| 16,384 | 453.2 µs | 28.6 µs | **7.7 µs** | 15.9× |
| 262,144 | 12,359 µs | 563.1 µs | **91.0 µs** | 22.0× |

*Note: Multi-core `FastPool` dispatch pays off at `N >= ~16k` for compute-bound kernels; below that, single-core (`parallel="auto"`) avoids wake-up overhead.*

### 3. DuckDB Vectorized Arrow SQL UDF (`Black-Scholes f64`, 250k rows, 5% SQL `NULL`s, `SET threads TO 1`)

| Engine / UDF (strict 1c vs 1c) | Median Time | Speedup | Rel Err |
| :--- | ---: | ---: | ---: |
| DuckDB + NumPy Arrow UDF (1c) | 23.50 ms | 1.00× | baseline |
| DuckDB + `kproof` `fp exact` Arrow UDF (1c) | **13.87 ms** | **1.70×** | `1.73e-16` |

*Honest note on DuckDB UDFs:* For simple arithmetic (`price * qty * (1 - discount)`), DuckDB's built-in C++ SQL engine beats any Python Arrow UDF (5.07 ms vs 16.49 ms across 250k rows because DuckDB invokes Python callbacks in 2,048-row chunks). `kproof` helps inside DuckDB when users need **custom compute-heavy formulas** that would otherwise run as Python/NumPy UDFs, or directly over bulk Arrow buffers (where 1M-row `f64+u8` filtered sums run in 0.06 ms vs 6.48 ms in NumPy).

### 4. Deployment Isolation Reality Check (`N = 4,096` `f32` scale kernel)

Do not compare in-process call latency against container IPC as if they had the same threat model. Pick the deployment boundary that matches your threat model:

| Deployment Boundary | Measured Latency (`N = 4,096`) | Appropriate Threat Model |
| :--- | ---: | :--- |
| **In-process C vectorcall** (`kproof_ffi` ABI v19) | **0.60 µs/call** | Operator-controlled host running user/AI formulas with no shared-process tenant secrets |
| **Persistent OS-isolated worker subprocess** (shared mem + pipe IPC) | **21.1 µs/call** *(185 ms one-time startup)* | Mutually untrusted / multi-tenant workloads requiring OS address-space isolation |
| **Fresh OS subprocess** (`python -c pass`, cold spawn) | **36.1 ms/call** | One-shot strict cold isolation |

---

## What the TCB Proves — And What It Doesn't

`kproof-verify` is a pure-Rust static abstract interpreter over final decoded machine bytes — backed by 13 Kani CBMC harnesses (6 in-crate `check/arith.rs`, 2 domain, and 5 `-Z stubbing` real-TCB V1–V4 proofs), 75/75 Z3 SMT obligations (`tools/z3_domain_smt.py`), N=10k Rust-vs-Z3 verdict differential, `iced_crosscheck` across 381k+ forms, `wave8_tcb_stress_and_oracle`, `domain_fuzz`, 104 negative security cases, and 5 `libFuzzer` targets (with 0 TCB soundness bugs across ~150M combined adversarial executions; see [Audit History](docs/AUDIT-HISTORY.md)). It is **not** a mechanized Coq/Lean proof of the full verifier and does **not** prove formula equivalence.

| Property | Enforced By | Notes |
| :--- | :--- | :--- |
| **Memory bounds, provenance & RO/RW immutability** | Static TCB (`kproof-verify`) | Proven per load/store (`1B..64B`) against contract regions & non-overlapping `ContextStruct` |
| **Allowlisted instructions, CFI & CPUID features** | Static TCB (`kproof-verify`) | Dual Intel + AMD `iced-x86 = "=1.22.0"` decode + CPUID cross-check (and pure-Rust AArch64) |
| **Win64 / SysV64 / AAPCS64 ABI, stack & NT `sfence`** | Static TCB (`kproof-verify`) | Non-volatile GPR/XMM/FP preservation, balanced stack, mandatory `sfence` before `ret` |
| **Finite loop termination (depth-2 nested loops)** | Static TCB (`kproof-verify`) | Proves loops finish, **not** wall-clock time; enforce `max_work_iters` + host timeout for untrusted code |
| **Buffer extents, writeability, aliasing & `max_work_iters`** | Single Rust ABI v19 boundary (`kproof-ffi`) | Snapshots `ctx` + `KproofBufferDesc[]` in Rust; enforced on `.kbin` reloads and checked by `check_single_boundary_exec.py` + Linux ASan |
| **Formula semantic correctness** | Outside TCB (`check_parity` / `fuzz_against`) | Auto-probes source/scalar thresholds (`thr`, `nextafter(thr, +-inf)`) and SIMD tail lengths |
| **Speculative side channels (Spectre v1)** | **OS / container / VM isolation** | Pair `kproof` with OS process/container/seccomp isolation whenever hostile tenants share a host with secrets (see [SECURITY.md](SECURITY.md)) |

### 4-Way Rejection Ownership
Every compilation, verification, or runtime rejection carries a structured `err.owner` (`"author" | "compiler" | "verifier" | "host_policy"`), backed by `DiagCode::owner()` in `kproof-spec`, so operators and AI repair loops know whether to fix the formula (`AuthorError`), simplify a compiler shape (`CompilerLimitError`), tighten invariants (`ProofError`), or adjust host budgets (`HostPolicyError` / `PreconditionError`).

---

## Built For vs. Not Built For

| Built For | Not Built For *(use Polars, Numba, or Rust instead)* |
| :--- | :--- |
| Untrusted or AI-generated 1D numeric UDFs (`compile_untrusted`) | Arbitrary strings, dicts, JSON trees, or Python object graphs |
| Contiguous `f32`, `f64`, `u32`, `u8` maps, reductions, and stream compaction (`emit`) | Unbounded `while` loops, recursion, dynamic heap allocation, or pointer-chasing graphs |
| Quant pricing, columnar Arrow/DuckDB UDFs, DSP, byte-scanning (`u8->u64`) | Dense BLAS GEMM (use OpenBLAS/MKL) or GPU/CUDA kernels |
| Replayable zero-compiler `.kbin` artifacts re-verified cold on load | General-purpose polyglot plugins needing syscalls or I/O |

---

## Quick Install & Verification

Prebuilt native wheels (`manylinux_2_28`, `musllinux_1_2`, and Windows amd64, Python `3.11`–`3.14` — no Rust toolchain required):

```bash
pip install kproof
python -m kproof doctor
```

From source (for development or running the full security audit gate; requires Rust toolchain):

```bash
# Build Rust libraries & CLI
cargo build --release -p kproof-ffi -p kproof-cli -p kproof-qa

# Install Python SDK + compiled CPython vectorcall extension (`_kproof_ext`)
KPROOF_REQUIRE_C_EXT=1 pip install --no-build-isolation --no-deps -e .
python -m kproof doctor

# Run the security audit gate (TCB SHA-256, clippy, workspace tests, 104 negative cases,
# soundness fuzzer, C/C++20 -Werror+UBSan bindgen, Linux ASan _kproof_ext.c torture, boundary guard)
bash scripts/audit.sh
```

### C / C++20 & C# Embedding
- **C / C++20:** Generate a verified, contract-checked C/C++20 header directly from any `.kp` or `.kasm` file:
  ```bash
  target/release/kproof bindgen examples/kernels/hdr_tonemap.kp --lang c --out hdr_tonemap.h
  ```
  Generated headers use ABI v19 `KproofBufferDesc`, atomic `kproof_registry_transfer`, and full handle contract SHA-256 verification. See [`crates/kproof-ffi/include/kproof.h`](crates/kproof-ffi/include/kproof.h) and [`crates/kproof-ffi/include/kproof.hpp`](crates/kproof-ffi/include/kproof.hpp).
- **C# / .NET / Unity / Godot:** Copy-paste ABI v19 P/Invoke template with `Span<T>` pinning and `KproofBufferDesc`: [`docs/CSHARP-PINVOKE.md`](docs/CSHARP-PINVOKE.md).
- **Rust:** Use [`crates/kproof-runtime`](crates/kproof-runtime) (`RuntimeRegistry`, `GenericCtxHandle`, `FastCtx`, zero caller `unsafe`).

---

## Workspace Architecture (10 Crates + Python SDK)

`#![forbid(unsafe_code)]` is enforced across 5 crates (`kproof-spec`, `kproof-verify`, `kproof-encode`, `kproof-lang`, `kproof-store`). All Rust files in `kproof-ffi` and Python modules in `python/kproof` are modularized under ~1,350 lines.

| Component | Role | Trust Boundary |
| :--- | :--- | :--- |
| `crates/kproof-spec` | Contracts (`kproof-policy-v0.15.0`), `Arch::X86_64` & `Arch::Aarch64`, strict map-only JSON, `ErrorOwner`, DoS caps & validation | `#![forbid(unsafe_code)]` (**Frozen TCB**) |
| `crates/kproof-verify` | Modular x86-64 (`iced-x86 = "=1.22.0"`) + AArch64 (`feature = "aarch64"`) verifier, `FactStore`, 13 Kani CBMC harnesses, depth-2 termination | `#![forbid(unsafe_code)]` (**Frozen TCB**) |
| `crates/kproof-encode` | `.kasm` parser, `iced-x86` assembler, `SourceMap` | `#![forbid(unsafe_code)]` (Untrusted) |
| `crates/kproof-lang` | `.kp` compiler (`AVX-512` + `AVX2` + scalar tails, `f64`/`f32`/`u32`/`u8`, `if/elif/else`, helpers, `emit`, `fast_math=False`, `streaming=True`) | `#![forbid(unsafe_code)]` (Untrusted) |
| `crates/kproof-exec` | W^X `RW -> RX` + non-exec `.rodata` loader, `GuardedBuffer`, `ScopedFlushDenormals`, crash-isolation `_worker` | Runtime boundary |
| `crates/kproof-runtime` | Safe Rust host runtime (`RuntimeRegistry`, `GenericCtxHandle`, `FastCtx`, `StaggeredSoa`, `perf_audit`) | Runtime boundary |
| `crates/kproof-ffi` | Single C ABI v19 boundary (`KproofBufferDesc`, `KproofExecOpts`, `KPROOF_BUILD_ID`, `FastPool`, parallel/reduce/compact/batch, `.kbin`) | Runtime boundary |
| `crates/kproof-store` | Content-addressed verified cache with mandatory TCB re-verification on every load | `#![forbid(unsafe_code)]` |
| `crates/kproof-cli` | Developer CLI (`init`, `doctor`, `compile`, `bench-kernel`, `diff`, `explain`, `verify`, `run`, `eval`, `bindgen --lang c`, `bench`) | Untrusted tooling |
| `crates/kproof-qa` | Internal QA & red-team runner (`negative-suite`, `check-soundness`; `publish = false`) | QA / Verification |
| `python/kproof/` | Modular Python SDK (`_ffi`, `_marshal`, `_kernel`, `_compile`, `_lower`, `_verify_ux`, `_kproof_ext.c` Build-ID validated) | Thin marshalling -> Rust boundary |

---

## License & Free Evaluation

`kproof` is dual-licensed (see [LICENSE](LICENSE)):
- **Free Internal Evaluation, Benchmarking & PoC:** Clone, install, benchmark, and evaluate internally with no agreement, registration, or telemetry.
- **Free Community Commercial Tier (`<= $100K USD`):** Solo developers and small organizations with `$100,000 USD` or less in annual gross revenue *and* external funding may use `kproof` in closed-source commercial apps/SaaS for `$0/year` (see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)).
- **Open Source:** [AGPL-3.0-only](LICENSE-AGPL-3.0).
- **Paid Commercial / OEM:** [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) (air-gapped friendly, zero phone-home DRM).
- **Contributions:** [CONTRIBUTING.md](CONTRIBUTING.md) and [CLA.md](CLA.md).
