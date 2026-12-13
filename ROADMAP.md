# `kproof` Roadmap — Domain-Agnostic Verified Kernel Engine & Developer Tooling

Core principle: **`kproof` is 100% domain-agnostic.** The `#![forbid(unsafe_code)]` verifier TCB (`crates/kproof-verify`) stays tiny, auditable, and dependency-free. Compilers (`kproof-lang`), `.kasm` sugar (`kproof-encode`), SDKs (`python/kproof`), CLI tools (`kproof-cli`), and real-world demos (`examples/showcases/`) all sit **outside** the TCB — every single emitted byte is still independently verified before entering executable memory.

---

## Shipped (v0.4.1 – v0.6.0)
- **v0.4.x**: `vrcp14ps`, `.kasm` sugar (`let`, `const`, `vconst` + verified trailing `.rodata` pool via RIP-relative `vbroadcastss`), `SourceMap` line-number diagnostics, `GenericCtxHandle`, `CachedKernel<T>`, `AoSoa16<12>`, `SoaVec3`, generic `kproof_call_ctx_u64`/`f32` C FFI, `KernelStats`/`StatsTable`, static `perf_lint`.
- **v0.5.0**: Verified depth-2 nested loop termination, verified Win64 `xmm6..15` prologue/epilogue frames (`save_xmm`/`restore_xmm`), `.kasm` vector math macros, `@inv auto`, process-wide `RuntimeRegistry::global()`.
- **v0.6.0**: `.kasm` `@off(field)` + hex `vconst` + depth-2 `@inv auto`, `kproof-lang` high-level DSL (one source -> AVX-512 + AVX2 + exact scalar tail), Python SDK (`@kproof.kernel`, zero-copy NumPy), `kproof init`/`doctor`/`compile`/`bench-kernel`/`bindgen`, Showcases `01`–`05`.

---

## Shipped — v0.7.0: Compiler Optimizations, Perf-Boost Detectors, Parallel Python & 14-Industry Stress Suite

Zero TCB edits (`crates/kproof-verify` untouched; deep security pass queued next):

1. **`kproof-lang` Compiler Upgrades (`crates/kproof-lang`)**:
   - **Hot-constant hoisting** (`zmm16..zmm21` on AVX-512, 0 Win64 `save_xmm` overhead) + **in-place accumulation peephole** (`vaddps`/`vsubps`/`vmulps`/`vminps`/`vmaxps`/`vfmadd231ps`/`vfnmadd231ps`). Closed `@kproof.kernel` Black-Scholes gap from `8.5x` -> **`21.2x`** (within 5% of hand-tuned `.kasm`!).
   - **Sequential multi-loop kernels** (e.g. `Softmax` 3-pass max -> exp/sum -> normalize & `RMSNorm` sum-sq -> scale) with horizontal fold + scalar re-broadcast between loops.
   - **Sliding-window stencils (`x[i + s]`, `0..(n - K)`)** with compile-time unrolling of small constant loops (`1..=32`) and safe runtime length guard (`FIR` `12.1x`, `Bollinger Bands` `52.3x`).
   - **`u32` integer SIMD (`u32[n]`/`mut u32[n]`, `& | ^ << >>`, `u32_mul/add/sub`, `to_f32`/`to_i32`)** (`Murmur3 fmix32` `20.2x`, 4.0B keys/s).
   - **Cody-Waite range-reduced `sin`/`cos`** (`FM Synth` `27.1x`, 60,000x real-time audio).
   - Parser hardening (`MAX_EXPR_DEPTH = 64` + 256 KiB source cap).
2. **Performance-Boost Detection Tooling (`crates/kproof-runtime/src/perf_audit.rs`, `kproof-cli`, `kproof-ffi`, Python `.perf_report()`)**:
   - Shared `analyze_kernel()` computing `static_profile` (`Compute-Bound` / `Balanced` / `Memory-Bound`), `loop_insns`, `loop_vec_alu`, `loop_mem_ops`, `loop_rodata_loads`, `loop_reg_copies`, `loop_domain_crossings`, `loop_div_sqrt`, `free_volatile_vecs`, and prioritized optimization hints.
   - `kproof bench-kernel` prints static profile, `[PERF-AUDIT]` hints, `[PERF-ANOMALY]` when AVX-512 `< 1.15x` AVX2 below DRAM ceiling, and `[ROOFLINE]` when `>= 35 GiB/s`.
   - Exposed via `kproof_kernel_perf_audit_json` (C FFI) and `kernel.perf_report()` (Python).
3. **Python SDK & `@inv auto` Upgrades (`python/kproof/`, `crates/kproof-encode`)**:
   - GIL-free multi-core `kernel.run_parallel(...)` (64-element-aligned chunks, 0 copies; 4K HDR jumps from 50 FPS -> **123 FPS**, `56.6x` vs NumPy!).
   - `kernel.verify_against(...)` differential boundary tester (`0, 1, 7, 8, 15, 16, 17, 35, 131`) with automatic input cloning.
   - Graceful non-x86 `@kproof.kernel(fallback=...)` (`FallbackKernel` + `kproof.is_x86_64()`), zero `eval()` in annotation parsing, `kproof.u32`/`kproof.mut_u32`.
   - Fixed `@inv auto` loop-scope leak in `crates/kproof-encode/src/text.rs` (uninitialized loop-body temporaries no longer leak into sibling `tail` loops).
4. **14-Industry Real-World Showcase Suite + 7-Case TCB Security Gauntlet (`examples/showcases/01`–`15`)**:
   - All 14 workloads pass accuracy checks (`0` bit errors to `2e-4`) and outperform vectorized NumPy by **`2.7x` – `74.7x`**, with **7/7** exploits/bugs rejected before execution.

---

## Shipped — v0.8.0: Compiler/FFI Speedups, Numba/Cython-Competitive Ergonomics & Deep Security Audit (`kproof-policy-v0.6.0`)

1. **High-ROI Performance & Compiler Upgrades (`crates/kproof-lang`, `crates/kproof-ffi`, `crates/kproof-runtime`, `crates/kproof-encode`)**:
   - **Read-only hoisted constants (8 slots `zmm16..=zmm23`) + in-place `u32` ops (`vpor` integer moves) + float-domain `vandps` on AVX2** (`Murmur3 fmix32` now has **0 `perf_audit` warnings**; `FM Synth` copies cut `10 -> 4`, `0.80ms -> 0.57ms` / **34.0×**).
   - **Zero-safe AVX-512 fast `sqrt(x)`** (`vrsqrt14ps + 1 NR FMA + x > 0` mask blend; `0 div/sqrt` warnings; LiDAR hits **`1.35ms` / `89.9×`**).
   - **Pure-`std` spin-park worker pool in `kproof-ffi`** (`kproof_call_ctx_parallel` + `kproof_call_ctx_2d_rows`, ~3 µs wakeup vs ~180 µs Python `ThreadPoolExecutor`): **2D Heat Stencil (1024²×20)** jumped from `5.00ms` 1-core / `8.23ms` Python threads → **`2.34ms` (`48.2×`, 8.9 Gcells/s)**!
   - **Fixed RIP-relative `.rodata` counting in `perf_audit.rs`** + added `parallel_advice` + `@inv auto` `EqParamSub` inference.
2. **Numba/Cython-Competitive High-Level Ergonomics (`crates/kproof-lang`, `python/kproof`, `crates/kproof-cli`)**:
   - High-level `@kproof.kernel` / `.kp` support for **stream compaction** (`if cond: out.emit(val)` -> AVX-512 `vpcompressd` + AVX2 fallback; Showcase 08 is now 6 lines of Python!), **masked LUT gather** (`table[idx[i] & mask]`; Showcase 13 is now 4 lines of Python, `1.38ms -> 0.90ms`!), **dynamic-bound sliding windows** (`for s in 0..m` on `x[i + s]`), and **native 2D stencils** (`kproof.f32["h", "w"]` via `kproof_call_ctx_2d_rows`; Showcase 14 is now 6 lines of Python!).
   - Fast positional Python call path (0 per-call dict allocation), `kproof explain <file>` CLI + `kernel.explain()`, zero-boilerplate `kernel.fuzz_against(ref_fn)`, actionable fix-it hints on `PreconditionError`, `--template elementwise|reduction|stencil|compact` in `kproof init`, and side-by-side tier diff on `[PERF-ANOMALY]`.
3. **Deep Security Hardening Audit (`kproof-policy-v0.6.0` — 12 Vulnerabilities Fixed, 50/50 Negative Attack Corpus)**:
   - See [SECURITY.md](SECURITY.md) §3 for the complete 12-item CVE-grade audit table (`SubRspFrame`/`AddRspFrame` flag-killing OOB bypass fix, `NearBranch16` RIP-truncation rejection, `FactStore` + `EqParamSub` poisoning fix, exact `Avx512Dq`/`Avx512Bw`/`Avx512Vl` CPUID gates, `Contract::validate()` overlap + 64-bit `len_param` checks, FFI `validate_raw_ctx()` + anti-data-race parallel/2D-row checks + `min_u64` chunk enforcement, `VerifiedStore` path-traversal guard, `GenericCtxHandle` asymmetric `disjoint_from` fix, Python `threading.local()` thread safety & negative-padding rejection, and `GuardedBuffer` alignment bounds).

---

## Shipped — v0.9.0: Multi-Language Benchmarks (C/Rust/C#/Python), Weak-Spot Fixes, Minimal `u8`/`f64` SIMD & Second Deep Security Sweep (`kproof-policy-v0.7.0`)

1. **4-Language Real-World Benchmarks & Extended 16-Scenario Stress/Weak-Spot Suite (`examples/c_bench/`, `crates/kproof-cli/examples/rust_vs_kproof.rs`, `examples/csharp_bench/`, `examples/showcases/run_stress_suite.py`)**:
   - Benchmarked `kproof` head-to-head against **Native C (MSVC `/O2 /arch:AVX2` & `/arch:AVX512`)**, **Native Rust (`--release / LLVM`)**, **Native C# (`.NET 10 RyuJIT Release` via P/Invoke)**, and **Python/NumPy** across 16 new stress & weak-spot scenarios (`S16`–`S31`), including Ray-Triangle Möller–Trumbore (`76.5×`), 9-Tap Sobel (`138.5×`), Complex FFT (`3.6×`), Quantized `u8→f32` SiLU (`74.3×`), Geospatial Haversine (`36.1×`), ChaCha20 ARX (`74.9×`), Monte Carlo PRNG+GBM (`253.3×`), Irregular CSR SpMV with proven termination+bounds (`6.2×`), Vector-DB Cosine Similarity `100k×256` (`18.4×`), and honest weak-spot probes (200 MB DRAM copy `1.05×`, tiny-N call latency, prefix-sum recurrence).
2. **High-ROI Fixes for Flaws Exposed by Stress & Weak-Spot Testing**:
   - **Zero-alloc direct `KproofKernelHandle` C/C#/Python FFI (`crates/kproof-ffi`, `include/kproof.h`)**: Replaced per-call RwLock + name lookup + `Vec` validation with an immutable `PreparedCtxKernel` + ref-counted `KproofKernelHandle` (`kproof_kernel_get`/`free`, `kproof_call_handle_u64`/`f32`/`parallel`/`2d_rows`). Cut C tiny-N FFI call overhead **`624.9 ns -> 23.9 ns`** (~26×–35× faster) and C# P/Invoke **`820.7 ns -> 21.8 ns`** (**37.6× faster** — now **1.26× faster than RyuJIT C# even at `N=64`!**).
   - **Production `kproof bindgen --lang csharp` (`crates/kproof-cli/src/bindgen.rs`)**: Replaced broken C# stub with compiling `[StructLayout(LayoutKind.Explicit)]` `ContextStruct` + `Span<T>`/`ReadOnlySpan<T>` + `KproofKernelHandle` P/Invoke bindings (verified 0 warnings/0 errors under `dotnet build -c Release`).
   - **Minimal Selective TCB ISA Extensions (`crates/kproof-verify`, `crates/kproof-encode`)**: Added Intel-SDM-gated **`uint8` byte-SIMD** (`vpmovzxbd`, `vpmovusdb`, `vpmaxub`, `vpminub`, `vpsubusb`, `vpaddusb`, `vmovq/d [mem], xmm`) and **`f64` double-precision SIMD** (`vmovupd`, `vmovsd`, `vbroadcastsd`, `vadd/sub/mul/div/min/max/sqrtpd/sd`, `vfmadd/msub/fnmadd231pd/sd`, `vcmppd`, `vblendmpd`, `vand/or/xorpd`) + `vorps`. Unlocked **9× faster 1-core `uint8`** (4K Chroma-Key `9.4×` 1c / `73.2×` 8c vs MSVC `/O2`, `12.7×` 1c vs Rust `--release`; 4K RGB→Gray `216.7×` vs NumPy) and **exact `0.0`-error `f64`** at **`43.7×`** vs NumPy.
   - **`kproof-lang` & Python SDK Upgrades (`crates/kproof-lang`, `python/kproof/`)**: First-class boolean mask locals (`let hit = ... && ... || !...`), masked scatter-add (`hist[ids[i] & mask] += 1` in 3 lines of `@kproof.kernel`, `7.2×`), native 2D row-reductions (`Verified2DRowReductionKernel` for Vector-DB GEMV/Cosine `18.4×`), top-level `out[0] = expr` bounds-checked stores, `kproof.f64`/`kproof.u8` helpers, and **degree-11 `sin`/`cos`** (fixed `3.6e-6` overshoot at `±pi/2` exposed by Haversine, cutting GPS relative error 34× to `5.2e-5`).
3. **Second Deep Security Sweep (`kproof-policy-v0.7.0` — 10 Additional Vulnerabilities Fixed, 22 Total, 62/62 Negative Corpus)**:
   - See [SECURITY.md](SECURITY.md) §3 (`SEC-13`–`SEC-22`): fixed EVEX 128/256-bit feature-gate bypass & `{er}`/`{sae}` rejection, `0x67` `[eip+disp]` address-size override bypass, **`66 C3` (`Code::Retnw` 16-bit return) live `0xC0000005` crash caught by our raw-byte chaos fuzzer**, `call_prepared_2d_rows` full 2D bounding-span data-race check, `apply_range_update`/`TestZero64` empty pre-image soundness, `kproof-lang` exponential unroll OOM bomb (`MAX_UNROLLED_STMTS = 2048`) & block depth cap, `FactStore` transitive closure cap, `FastPool` overflow checks, and `WorkerCall::AabbBatch` length clamping. Verified across **`200,000` scalar CPU runs, `12,500` mem/SIMD loop mutants, and `50,000` raw-byte chaos cases with 0 violations and 0 crashes**.

---

## Shipped — v0.10.0: Structural Security Hardening, Tough Native Compiler Benchmarks, New Structural Kernels & Dual-OS CI (`kproof-policy-v0.8.0`)

1. **Structural TCB Security Hardening (`crates/kproof-verify`, `crates/kproof-ffi`, `fuzz/`, `.github/workflows/ci.yml`)**:
   - **Automatic `iced-x86` `cpuid_features()` Cross-Check (`HARD-01`)**: Every accepted instruction is independently checked against Intel/AMD's official CPUID feature database in `iced-x86`, making missing CPUID feature-gate bugs structurally impossible (`64/64` negative corpus).
   - **Exhaustive Prefix-Mutation Decoder Matrix & Formal Extremal Boundary Proof (`HARD-02`)**: Tests all 27 legacy/segment/LOCK/REP/`0x66`/`0x67`/REX prefixes across every canonical instruction family, plus exhaustive Cartesian `u64`/`i64`/`u32` wrap and signed/unsigned branch boundary soundness proofs.
   - **Multi-Contract Raw-Byte Chaos Fuzzer + Concurrent Hot-Reload Soak + `cargo-fuzz` + Dual-OS CI (`HARD-03`)**: Upgraded `check-soundness` to fuzz Scalar/AVX2/AVX-512/Memory/`ProofMap` contracts on guarded buffers; added 8-thread concurrent hot-reload + 500-registry W^X page-leak soak test; added standalone `fuzz/` (`libFuzzer`) crate and GitHub Actions CI running both `ubuntu-latest` (`SysV64` + `gcc -O3 -march=native` + Cython) and `windows-latest` (`Win64`).
   - **Python SDK Native-Endian & Numeric Dtype Enforcement (`SEC-23`)**: Blocks big-endian (`>f4`/`>u4`/`>f8`) and non-real (`complex64`/`S4`/structured) NumPy arrays across all entrypoints.
2. **New Structural Compute Patterns & `kproof-lang` Compiler Optimizations (`S32`–`S35`)**:
   - **12-Slot Transcendental Constant Hoisting (`zmm16..=zmm27`) + Float-Domain `vandps`/`vorps`**: Cut `.rodata` broadcasts in Black-Scholes (`54 -> 29`), 4K HDR (`60 -> 42`), Softmax (`7 -> 0`, `0.38 ms` / `16.5×`), FM Synth (`26 -> 10`), eliminated LiDAR `perf_audit` warnings (`0`), and sped up 1-core Haversine `34%` (`4.13 ms -> 2.74 ms`) and Quantized SiLU `33%` (`2.80 ms -> 1.88 ms`).
   - **Native `@kproof.kernel` Loop-Carried Scalar Recurrences (`S24` & `S34`)**: Pure 4-line `@kproof.kernel` `prefix_sum` and stateful 1-pole `ema_iir` (`40.6×` vs Python loop, `err=1.34e-7`).
   - **Register-Tiled 4×16 AVX-512 GEMM (`S32`)**: Achieves **`487 GFLOP/s`** (8-core) / **`124 GFLOP/s`** (1-core) with 4 independent ZMM accumulators and full `SEC-15` disjoint tile dispatch.
   - **`u8` Byte-SIMD 64B/iter JSON Structural Scanner (`S33`)**: Verified `vpcmpeqb` + `korq` + `kmovq` + `popcnt64` scanning 20 MB JSON at **`33.6 GB/s` (`60.4×` vs NumPy)**.
   - **Adversarial Numerical + Forced AVX2-Only Torture Suite (`S35`)**: Verified `NaN`/`±Inf`/`-0.0`/subnormals (`len 0..17`), `6/6` bad-buffer rejections, and zero-leak `tier="avx2"`.
3. **Honest Benchmark Against Full-AVX-512 LLVM (`RUSTFLAGS="-C target-cpu=native"`) + Cross-Platform C/Cython Benchmarks**:
   - Even against Zen 4 AVX-512 LLVM (`-C target-cpu=native`), `kproof` wins decisively on Black-Scholes (`9.8×` 1c / `41.0×` 8c), LiDAR (`8.2×`), `vpcompressd` (`5.4×`), Masked Gather (`2.4×`), and 4K `u8` Chroma-Key (`17.3×` 1c), while honestly reporting LLVM's win on pure branchless `u32` Murmur3 (`0.94×`) and tiny-N inlined SAXPY (`N=64..4096`).

---

## Shipped — v0.11.0: Frozen x86-64 TCB (`kproof-policy-v0.9.0`), Zero-Copy FMA, 2× Unrolling, Fused 2D Slabs, Native `f64`/`u8`, Fine-Tuning Tools & Optional `_kproof_ext`

1. **Final x86-64 TCB Additions & Freeze (`crates/kproof-verify`, `crates/kproof-spec` — `kproof-policy-v0.9.0`)**:
   - Added `*213*` FMA variants (`vfmadd213ps/pd/ss/sd`, `vfmsub213*`, `vfnmadd213*`) and RIP-relative 8-byte `.rodata` `vmovsd` (all protected by `HARD-01` `iced-x86` CPUID cross-check; negative corpus expanded **`64 → 66`**). **`crates/kproof-verify` x86-64 ISA is now FROZEN** — future work stays outside the TCB.
2. **Compiler & Runtime Performance Upgrades (`crates/kproof-lang`, `crates/kproof-ffi`)**:
   - **Zero-Copy Horner FMA (`vfmadd213ps`) + Float-Domain `vxorps` + Dynamic 14-Slot Hoisting**: Cut `hdr_tonemap.kp` loop copies **-64%** (`33 → 12`), `.rodata` loads (`60 → 36`), and loop insns (`245 → 215`); `black_scholes` dropped to `196` loop insns / `12` copies (**`10.3×` 1c / `44.0×` 8c vs Zen 4 AVX-512 LLVM**).
   - **2× Elementwise & 2-Accumulator Reduction Unrolling**: Murmur3 `fmix32` jumped to **`0.97×` vs Zen 4 AVX-512 LLVM** (`2.51 ms` vs `2.43 ms`) and **`0.99×` 1c / `1.28×` 8c vs MSVC `/O2`**; `dot_f32` breaks the FMA latency chain with dual accumulators (`12c` crit-path); `N=64` C FFI handle dropped **`23.9 ns → 17.2 ns`**.
   - **Fused Depth-2 `for_rows` 2D Stencil Slabs + Row-Tap Coalescing + `FastPool`**: Replaced per-row FFI calls (`1,022` calls/step) with 1 verified depth-2 slab call/worker (`kproof_call_handle_2d_slab`, pointer taps `6→4` on Heat and `10→4` on Sobel). **2D Heat (`1024²×20`) hit `0.91 ms` (`23.0 Gcells/s`, `14.5×` vs MSVC `/O2`)**, **9-Tap Sobel hit `0.09–0.11 ms` (`145×–170×`)**, and **Tiled 4×16 GEMM hit up to `549 GFLOP/s`**.
   - **Native `@kproof.kernel` / `.kp` `f64` & `u8` Byte-SIMD (`typed_codegen.rs`)**: Pure `f64` (8-wide/16-wide AVX-512, 4-wide/8-wide AVX2) and pure `u8` (64B/128B AVX-512BW, 32B/64B AVX2) plus mixed `u8→f32→u8`. `S27` dropped from 60 lines of AVX-512-only `.kasm` to a **3-line `@kproof.kernel`** (`0.0` err, `0.31 ms`).
3. **Fine-Tuning Tools & Deterministic Test Suites (`crates/kproof-runtime`, `crates/kproof-cli`, `crates/kproof-lang/tests/perf_and_parity.rs`)**:
   - Upgraded `perf_audit` with static critical-path cycle depth (`loop_crit_path_cycles`), single-accumulator reduction detection, `copy_blame` root-cause samples, and pure-integer domain-crossing fix.
   - Added `kproof diff <before> <after>` (static + live latency delta table) and `kproof bench-kernel --sweep` (L1→L2→L3→DRAM roofline sweep).
   - Added 4 permanent Rust test suites: deterministic static perf-regression budgets (7 kernels), cross-tier AVX-512 vs AVX2 parity + IEEE edge torture, unaligned-pointer (`+4B..+60B`) & 4K-aliasing sweep, and a 100-kernel randomized valid `.kp` compiler differential fuzzer (`400` TCB verifications + CPU execs vs Rust reference).
4. **Python Packaging, Ergonomics & Optional `_kproof_ext` (`python/kproof/`, `pyproject.toml`)**:
   - Added `pyproject.toml` (`pip install -e .`), optional zero-dep CPython `Py_TPFLAGS_HAVE_VECTORCALL` C-extension `_kproof_ext` (`python/kproof/_kproof_ext.c` + `build_ext.py`), `parallel=False|True|"auto"`, auto-inferred `n`, `math.*`/`np.*` lane aliases, friendly Python-line fix-it errors, and on-disk `.kasm` cache (`cache=True`, always re-verified by Rust TCB).

---

## Shipped — v0.12.0: Zero-TCB-Touch Polish Pass (Cascading Vector Tails, Zero-Frame `_kproof_ext`, `f64` Reductions, 4K-Alias Auto-Detector & Turnkey Packaging)

Zero edits to `crates/kproof-verify` or `crates/kproof-spec` (`kproof-policy-v0.9.0` remains 100% frozen):

1. **Cascading Straight-Line `ymm` (8-wide) → `xmm` (4-wide) Vector Tails (`crates/kproof-lang/src/codegen.rs`)**: Cuts the 14-iteration scalar tail on every `2^k - 2` 2D stencil row (`1022` cols) and non-multiple-of-16 1D loops down to `1 ymm + 1 xmm4 + <= 3 scalar`. **2D Heat Slab (`1024² × 20`) hit `0.41 ms` (`51.1 Gcells/s`, `50.5×` vs MSVC `/O2`) in C and `1.09 ms` (`19.2 Gcells/s`, `134.6×` vs NumPy) in Python!**
2. **Zero-Python-Frame `FastCallerBase` C-Extension (`python/kproof/_kproof_ext.c`)**: Made `VerifiedKernel` inherit directly from a subclassable `Py_TPFLAGS_HAVE_VECTORCALL` C base class (zero Python stack frames, zero tuple/dict allocs, zero refcycles via `PyObject_VectorcallMethod("_call_py")` fallback for kwargs/`parallel=`/auto-`n`).
3. **Native `f64` Reductions (`-> f64`) with Zero TCB Changes (`crates/kproof-lang/src/typed_codegen.rs`, `python/kproof/__init__.py`)**: 2-accumulator unrolled `dot_f64`/`sum`/`min`/`max` with `vextracti64x4`/`vextractf128`/`vpsrldq` horizontal fold and exact IEEE-754 `u64` bit return via `vmovq` (`rel_err = 3.08e-16` on `N=4099`).
4. **4K Set-Aliasing Auto-Detector & Python Mitigation (`crates/kproof-cli/src/devtools.rs`, `python/kproof/__init__.py`)**: `kproof bench-kernel --sweep` automatically flags non-monotonic power-of-two latency spikes (`[4K-ALIAS]`, catching `hdr_tonemap` `+17%` at `N=65536` live!), paired with `kproof.alloc_staggered(n, count, dtype)`.
5. **Core-Count-Aware `parallel="auto"`, Innermost-Loop `perf_audit`, Strict Clippy & Turnkey `setup.py`**: Prevents 2-core memory-bound threading regressions, eliminates false `xmm` warnings on `for_rows` slabs (`heat_slab`: `0` rodata / `0` copies / `0` warnings), enforces `-D clippy::correctness -D clippy::suspicious -D clippy::perf` in CI, and ships `setup.py` + `pyproject.toml` so `pip install -e .` automatically builds `_kproof_ext` with graceful `ctypes` fallback.

---

## Shipped — v0.13.0: First-Class AVX2 & Hybrid-CPU Readiness, Chained 4K ISP Pipeline & Cross-Machine Benchmark Kit

Zero edits to `crates/kproof-verify` or `crates/kproof-spec` (`kproof-policy-v0.9.0` remains 100% frozen):

1. **Adaptive AVX2 Constant Hoisting + 8-Wide Pure-AVX2 `u8` Pack/Store (`crates/kproof-lang/src/codegen.rs`, `typed_codegen.rs`)**:
   - Adaptive `[8, 6, 4, 2, 0]` (`f32`/`u32`) and `[6, 4, 2, 0]` (`f64`) AVX2 constant hoisting into high `ymm15..ymm8`, cutting 1-core AVX2 4K HDR latency ~25–30% (`~4.0 → 2.62–3.14 ns/elem`).
   - Vectorized `mut u8[n]` float-to-byte stores on pure AVX2 (8 pixels/iter via `vmaxps/vminps + vcvttps2dq + vpshufb + vmovq + st32 + vextracti128` — replaces scalar 1 px/iter fallback with zero TCB edits!).
2. **Dynamic `AtomicUsize` Micro-Tile Work-Stealing in `FastPool` (`crates/kproof-ffi/src/lib.rs`)**:
   - Replaced static equal chunks across `Linear1D`, `Rows2D`, and `Slab2D` with lock-free ~4× micro-tiles (preserving all `SEC-04` `min_u64`/alignment invariants), eliminating straggler stalls on hybrid Intel P/E-core CPUs (12th/13th/14th-gen) and dual-CCX AMD CPUs.
3. **100% AVX2-Only Host Safety Across All Showcases, Stress Suite & C Benchmarks**:
   - Guarded every showcase (`01`–`16`) cleanly on `host_has_avx512()` and added pure-AVX2 verified fallback kernels for 4K `u8` Chroma-Key (`bench_kproof_vs_c.c` #6, 32B/iter), `S28` 4K `u8` RGB→Gray (`195×` vs NumPy), `S29` 200 MB `vmovntdq` DRAM copy (`46.0 GB/s`), `S32` Tiled 4×8 AVX2 GEMM (`540 GFLOP/s`), and `S33` 32B/iter AVX2 JSON structural scanner (`47.7 GB/s`). Verified 100% passing under `KPROOF_SIMULATE_AVX2_ONLY=1` and continuously tested in Linux CI.
4. **Turnkey Single-Command `setup.py`, 2D `alloc_staggered()`, Sharp `@kproof.kernel` Hints, Showcase 16 & `bench_machine.py`**:
   - `pip install -e .` / `pip install .` now auto-builds `cargo build --release -p kproof-ffi` if missing and bundles the native library into wheel builds alongside `_kproof_ext`.
   - `kproof.alloc_staggered()` accepts 2D/N-D shape tuples `(H, W)`, and `@kproof.kernel` emits line-numbered fix-it hints for `while`, `print`, `if/else`, `break`/`continue`, and unsupported `f64` transcendentals.
   - Added [16_chained_4k_image_pipeline.py](examples/showcases/16_chained_4k_image_pipeline.py) (4 chained `@kproof.kernel` stages at **25.8×** / **43.6 FPS 4K**, 0 B temp allocs) and [bench_machine.py](examples/bench_machine.py) (one-command cross-machine Markdown + JSON hardware benchmark runner).

---

## Shipped — v0.14.0: Tiny TCB AVX2 Reciprocal Upgrade (`kproof-policy-v0.10.0`), L2 Strip-Tiled `kproof.Pipeline`, Portable `.kbin` Bundles, Natural `if/else` SIMD, DX & Deep Security Audit

1. **Minimal Audited TCB Upgrade (`kproof-policy-v0.10.0`):**
   - Added VEX register-to-register `vrcpps` & `vrsqrtps` (`W128`/`W256`, `CpuFeature::Avx2` gated, EVEX/memory forms rejected), verified by `HARD-01` `iced-x86` CPUID cross-checks and the exhaustive prefix-mutation matrix.
   - Added structural DoS caps (`MAX_CONTRACT_REGIONS = 64`, `MAX_CTX_FIELDS = 64`, `MAX_LOOP_INVARIANTS = 256`) and expanded the negative attack corpus to **70/70** cases.
2. **Compiler & Algorithmic Wins (`crates/kproof-lang`):**
   - Lowered AVX2 `rcp`/`rsqrt`/div via `vrcpps`/`vrsqrtps` + 1 NR FMA + `1/sqrt(x)` fusion, added direct `emit_log2` + constant-exponent `pow()` strength reduction (`hdr_tonemap` down to `206` insns / `33` `.rodata` loads), implemented **4-wide branchless SIMD AVX2 stream compaction** (**2.1× faster** on AVX2: `9.70 ms → 4.64 ms`, `1,077 M rows/s`!), and added structured **`if / elif / else` auto-masked SIMD** lowering (`S39` Audio Compressor at **234×** vs NumPy with `err = 0.0`).
   - Upgraded DNA GC-Content (`11_genomics_dna_gc_scan.py`) to 64B AVX-512BW / 32B AVX2 byte-SIMD (**54× / 104 GB/s** AVX-512BW, **39× / 75 GB/s** AVX2) and `S32` GEMM to `4×32` AVX-512 / `4×16` AVX2 (**>800 GFLOP/s** 8-core).
3. **L2 Strip-Tiled Multi-Stage `kproof.Pipeline`, Portable `.kbin` Bundles & C ABI Handshake (`crates/kproof-ffi`, `python/kproof/`):**
   - Added `kproof_call_pipeline_2d_strips` & `kproof.Pipeline` with per-worker 64B-aligned 4K-staggered L2 scratch arenas — full 4K 4-stage ISP dropped from `22.9 ms` to **`~1.9 ms` (~300× vs NumPy / 535 FPS)** with **0 B** full-frame temp RAM!
   - Added `KPROOF_ABI_VERSION = 14`, `kproof_abi_version()`, `KPROOF_THREADS` + `kproof_pool_workers()`, and portable `.kbin` bundles (`export_bundle`/`save_verified`/`load_verified` — always re-verified from raw machine bytes by TCB).
   - Added `compile_untrusted(max_elems=..., max_bytes=...)`, `run_new()`, `range(len(x))`, `python -m kproof`, `py.typed`, incremental Cargo check in `setup.py` (`KPROOF_REQUIRE_C_EXT=1`), `.[bench]` extra, and upgraded `bench_machine.py` (`[7/7]` Rust bench, Linux power/governor telemetry, `--tag`, `--diff`).
4. **Expanded Real-World & Security Test Suite (`S36`–`S40`) + `v0.14.0` Deep Security Audit:**
   - Added `S36` (Untrusted AI sandbox), `S37` (Multi-threaded GIL + `close()` UAF torture — caught & fixed real concurrent UAF races on BOTH `_kproof_ext` and `ctypes`!), `S38` (`.kbin` bundle + 4× tamper gate), `S39` (`if/elif/else` audio compressor), and `S40` (`kproof.Pipeline` + halo/overlap safety).
   - Added formal [SPEC.md](SPEC.md) and [CHANGELOG.md](CHANGELOG.md).

---

## Shipped — v0.15.0: Zero-TCB Codegen Polish, 8-Wide AVX2 Compaction, `f64` `if/elif/else`, `fast_math=False`, `FastCtx`, Per-Worker `FastPool`, `S41`–`S46` & Dual Licensing

1. **Zero TCB Growth (`kproof-policy-v0.10.0` Frozen):** Zero changes to `crates/kproof-verify` — every `v0.15.0` capability rides on already-verified hardware primitives (`vcmppd`, `vblendmpd`, `vfnmadd213ps`, `vxorps`, `vdivps`/`vsqrtps`, 8-wide YMM `vmovmskps`).
2. **Compiler & Runtime Performance (`crates/kproof-lang`, `crates/kproof-encode`, `crates/kproof-runtime`, `crates/kproof-ffi`):**
   - Zero-copy `vfnmadd213ps` NR FMA + subnormal-safe fast `sqrt` + `vxorps` zeroing (**0 domain crossings** across all 7 static perf budgets; `hdr_tonemap` copies `12 → 6`, `black_scholes` copies `12 → 8`).
   - Entry-hoisted `f32` scalar parameters + expanded 16-slot AVX-512 / 10-slot AVX2 constant hoisting (`fm_synth` `100 → 68` insns **-32%** & `0` `.rodata` loads; `heat_slab` `49` insns & `0` `.rodata` loads).
   - Upgraded AVX2 stream compaction from 4-wide (`xmm`) to **8-wide full-YMM (`ymm`)** with all-0 skip, all-8 32B store, and split lo4/hi4 compaction (verified against all 256 8-bit lane masks).
   - Added explicit `@kproof.kernel(fast_math=False)` (`fp exact` -> 0-ULP IEEE `vdivps`/`vsqrtps`) and native **`f64` structured `if / elif / else` & `select(...)`**.
   - Added stack-compact pre-validated Rust `FastCtx<T, RO, RW, F32S>` (`< 10 ns` overhead) and per-worker `WorkerSlot` `FastPool` wakeups (unused threads stay asleep at 0% CPU on hybrid P+E laptops).
3. **High-Value Real-World & Torture Suite (`S41`–`S46`) & Dual Licensing:**
   - Added `S41` (Columnar DB / Arrow-Style SQL UDF with packed `u8` null bitmap), `S42` (Fused LLM Transformer Attention Core, 0 temp attention matrix), `S43` (Quant Multi-Asset Portfolio Risk + Exact `f64` `if/elif/else` PnL + Cross-Tier `.kbin` Parity), `S44` (Real-Time Audio Block DSP 64/128/256 frames), `S45` (Transcendental IEEE Edge & ULP Accuracy Torture Matrix + `fast_math=False`), and `S46` (8-thread `Pipeline` + `run_parallel()` + 2D Slab Concurrent `close()` Torture).
   - Configured Dual Licensing: [GNU AGPLv3](LICENSE-AGPL-3.0) OR [Commercial / OEM License](COMMERCIAL-LICENSE.md) + [CLA.md](CLA.md).

---

## Shipped — v0.16.0: Symmetric 2-FMA `log`/`log2`, Multi-Core Parallel Reductions, MSVC `_kproof_ext`, 140-Kernel Fuzzer, ULP Report, Multi-Tenant UDF Demo (`S47`) & Prebuilt Wheels CI

1. **Zero TCB Growth (`kproof-policy-v0.10.0` Frozen):** Zero changes to `crates/kproof-verify`.
2. **Compiler & Runtime Performance (`crates/kproof-lang`, `crates/kproof-ffi`, `crates/kproof-runtime`):**
   - Symmetric `[√0.5, √2]` 2-FMA odd minimax `log`/`log2`/`pow` + priority constant hoisting (`hdr_tonemap`: `182` insns / **0 copies** / `106c` crit; `black_scholes`: `184` insns / `4` copies / `115c` crit; 10× tighter `log` accuracy `< 1.8e-7`).
   - Deterministic multi-core parallel reductions (`kproof_call_handle_parallel_reduce`, `KPROOF_ABI_VERSION = 15`, `SUM`/`MIN`/`MAX` × `f32`/`f64`/`u64`) wired into Python `parallel="auto"`/`run_parallel(..., reduce=...)`, DNA GC, `S33` JSON scanner, `S41` SQL `SUM`, and `S43` `total_risk_f64` (plus cached Pass-1 logits in `S42`).
   - MSVC C11 `/std:c11 /W3` hardened `_kproof_ext.c` (`SEC-34`) + `FastCtx` `u64`/`f64` scalar support (`prepare_fast_scalars()`, `run_void_f64()`, `run_f64_with_f64s()`).
3. **Verification, Demos & Distribution (`examples/`, `.github/workflows/`):**
   - Expanded randomized compiler differential fuzzer to **140 kernels** (`f32`/`f64` nested `if/else if/else`, `fp exact` 0-ULP bit equality, 8-wide AVX2 & 16-wide AVX-512 compound compaction across both tiers and ABIs) and added publishable [examples/ulp_accuracy_report.py](examples/ulp_accuracy_report.py).
   - Added end-to-end multi-tenant [examples/sandboxed_udf_server.py](examples/sandboxed_udf_server.py) + `S47`, enabled full Windows Python + MSVC `_kproof_ext` CI in `.github/workflows/ci.yml`, added manual-trigger prebuilt wheels workflow `.github/workflows/wheels.yml`, and completed the Fifth Security Pass (`SEC-34`–`SEC-37`).

---

## Shipped — v0.17.0: `<= 3 ULP` Cody-Waite `exp`/`exp2`, Arrow `f64`+`u8` Masks, Pure-Python Byte-SIMD Counts, Contention-Free `FastPool::try_lock()`, Zero-Alloc Parallel Compaction (`S48`–`S50`) & Sixth Security Pass

1. **Zero TCB Growth (`kproof-policy-v0.10.0` Frozen):** Zero changes to `crates/kproof-verify`.
2. **Compiler & Precision (`crates/kproof-lang`):**
   - Upgraded `emit_exp` / `emit_exp2` to 2-part Cody-Waite `LN2_HI + LN2_LO` + `1.5*2^23` magic round-to-nearest + degree-5 Chebyshev minimax (`exp <= 3 ULP` across `[-80, 80]`, `pow <= 28 ULP`, zero `vcvttps2dq` conversions).
   - Added native read-only `u8[n]` validity masks inside `f64` kernels (8-wide AVX-512 `vpcmpeqb` + `vblendmpd`, 4×-unrolled AVX2 fallback) and pure `@kproof.kernel`/`.kp` `u8 → u64` byte-SIMD counting reductions (128B/iter AVX-512BW & 64B/iter AVX2 `vpcmpeqb` + `popcnt`).
3. **Runtime Concurrency, Zero-Alloc Parallel Compaction & Benchmarks (`crates/kproof-ffi`, `python/kproof/`, `examples/`):**
   - Upgraded `FastPool::dispatch` to contention-free `try_lock()` fallback (multi-tenant threads never stall on global mutex) and added zero-allocation 2-phase in-place `kproof_call_handle_parallel_compact` (`KPROOF_ABI_VERSION = 16`, deterministic order, `SEC-38`/`SEC-39` fail-closed safety), wired automatically into Python `parallel=True|"auto"` / `.kbin`, Showcase #08, and `S41`.
   - Hardened `compile_untrusted(..., max_source_bytes=65536)`, added `S48`–`S50`, upgraded `examples/sandboxed_udf_server.py` & `examples/bench_machine.py` (9 sections), and completed the Sixth Security Pass (`SEC-38`–`SEC-41`).

---

## Shipped — v0.18.0: Final Locked x86-64 TCB (`kproof-policy-v0.12.0`), Multi-Pass Security Hardening (`SEC-42`–`SEC-65`), 4-Wide AVX2 Arrow `f64+u8`, `<= 3 ULP` `cos(x)`, UX Autotuning & `manylinux_2_28` Wheels

1. **Final Locked x86-64 TCB (`kproof-policy-v0.12.0`, `78/78` Negative Corpus):**
   - Closed AMD64 multi-prefix `0x66` short-branch CFI escape (`DecoderOptions::AMD` cross-decode + exact `(code, len)` pairs), transactional `FactStore`, `TestZero64` guard, bounded CFG exploration (`100,000` steps) + adjacency-list SCC BFS, duplicate `RegionDecl` rejection, and `MAX_INVARIANT_FACTS = 128` / `MAX_REQUIRED_FEATURES = 12`.
   - Bundled the final 4 surgical AVX2 TCB ops (`vblendvps`, `vblendvpd`, `vpmovzxbq`, `vpcmpeqq`) unlocking 1-insn AVX2 `select`/`if/else` and full **4-wide 256-bit AVX2 SIMD for Arrow `f64 + u8` validity masks**, after which `crates/kproof-verify` is **permanently locked** entering hardening.
2. **Full-Stack Security Hardening (`SEC-42`–`SEC-65`, PC + Laptop Dual Audits):**
   - Hardened `kproof-runtime` (`RegionPerm::ReadOnly`, `contract_sha256` & exact schema checks on all 10 handles, sealed `PodElem`, `!Send + !Sync` `GenericCtxCall`), `kproof-exec` (private `VerifiedKernel` fields, `unsafe` raw executors, dynamic OS page size, hardened `_worker`), `kproof-store` (mandatory TCB re-verify on disk load/store + symlink/size/atomic-tmp), `kproof-ffi` (`KPROOF_ABI_VERSION = 17`, atomic `KproofRegistry`, 35+ `ffi_catch`, panic-safe `FastPool`, unconditional `ReadWrite` non-aliasing, `2d_slab` `len_param`, legacy FFI alignment/overlap, TOCTOU-free file open, `deny_unknown_fields` `KproofBundle`), `_kproof_ext.c` (re-entrancy + one-shot configure + signed overflow), `python/kproof` (AUD-01 comment-injection fix, `cache=False` isolation, atomic 64-hex cache, CLI fork-bomb fix, hardened reduce/compact detection), and `kproof-lang`/`kproof-encode` (UTF-8 panic fix, AST/OOM caps, `zmm0` fix).
3. **Numerical, Performance & UX Polish + `manylinux_2_28` PyPI Wheels:**
   - Fixed `cos(x)` phase-shift cancellation via 3-part half-integer Cody-Waite reduction (`<= 3 ULP` / `1.79e-7` abs, 0 `.rodata` loads), eliminated `vmovups` copy regressions via dead-variable register stealing, and capped short-2D auto-workers (`S32` hybrid P/E fix).
   - Added `k.bench()` (with live 4K aliasing detector), `k.autotune()` / `pipe.autotune()`, `kproof.set_workers(n)` / `with kproof.workers(n):` / `kproof.pool_stats()`, `kproof.check_parity()`, context managers + `FallbackKernel` API parity, dtype-aware `Pipeline.scratch(..., width=, dtype=)` + `pipe.summary()`, plain-English `perf_report()["advice"]`, Jupyter `_repr_html_()`, self-sufficient `python -m kproof` (`init`, `ulp`, `diff`, `audit`), 1-page [COOKBOOK.md](COOKBOOK.md), 8-core parallel compaction in C & Rust benchmarks, and PyPI-compatible **`manylinux_2_28_x86_64` + Windows amd64** wheels for **Python `3.11`–`3.14`**.

---

## Shipped — `kproof-policy-v0.14.0` & ABI v18: Arch-Agnostic Modular TCB, Pure-Rust AArch64 Backend, Full `f64` Transcendentals, Mixed-Width SIMD, Scoped FTZ/DAZ & Multi-Job Batch Dispatch

1. **Modular x86-64 + Pure-Rust AArch64 TCB (`kproof-policy-v0.14.0`, 13 files, 12,838 LOC, `104/104` Negative Corpus):**
   - Modularized `crates/kproof-verify` into arch-agnostic `decode/` (`iced_x86` quarantined in `decode/x86_64/` + zero-dependency pure-Rust fixed-32-bit `decode/aarch64/`), `domain/`, and `check/`, added `Arch::X86_64`/`Arch::Aarch64` and `Abi::Aapcs64`, and bumped contract headroom from `64 → 128` regions & fields (`MAX_REQUIRED_FEATURES = 24`).
   - Added `Bmi1`, `Lzcnt`, `F16c`, `Neon`, `ArmFp16`, mixed-width FP/int conversions, `i8`/`i16` widening loads, 64-bit integer SIMD + mask ops, 1-cycle hardware rounding (`vrndscale*`/`vround*` with SPE enforcement), `vmovntpd`, global `0x67` rejection, unified EVEX `Avx512F` gating, bottom-propagating intervals, closure-budgeted `FactStore`, and bitmask-bounded read-only LUT/bitset indexing (`r_idx = x & (pow2 - 1)`).
2. **Non-TCB Compiler & Runtime Upgrades (Zero TCB Impact):**
   - Shipped full vectorized double-precision `f64` transcendentals (`exp`, `exp2`, `log`/`ln`, `log2`, `pow`, `sin`, `cos`, `tanh`, `sigmoid`, `erf`, `norm_cdf`, `norm_pdf`, `rcp`, `rsqrt`), mixed-width `f64 + f32/u32/u8` single-loop lowering, 1-cycle hardware rounding & `u32` min/max, `vandnp*`/`knotw`/`kandnw` fusion, and smarter AVX2 constant hoisting / `1u32 << k` synthesis.
   - Added opt-in RAII `ScopedFlushDenormals` (`kproof-exec`/`kproof-runtime`), `struct_size`-versioned `KproofExecOpts` (`KPROOF_EXEC_FLAG_FLUSH_DENORMALS`), and single-barrier `kproof_call_handle_batch` (`KPROOF_ABI_VERSION = 18`, `kproof.h`, `kproof.hpp`).

---

## Shipped — `v0.19.0` (`kproof-policy-v0.15.0` & ABI v19): Single Rust Boundary, Surface Reduction & Independent Adversarial/Formal Verification

1. **Frozen TCB Lock (`kproof-policy-v0.15.0`, 13 files, 13,575 LOC, `0` `unsafe`, SHA-256 `8484e67c…ccc7`):**
   - Strict map-only JSON deserialization, `ErrorOwner` 4-way diagnostic ownership, `MAX_TOTAL_FACT_WORK = 250_000`, unreachable loop-header pre-validation, removal of 13 dead unemitted x86-64 SIMD mnemonics, optional `aarch64` Cargo feature gate, and 6 in-crate Kani CBMC proofs over `check/arith.rs`.
2. **Single Rust ABI v19 Boundary & ~10k LOC Surface Reduction:**
   - Consolidated all caller buffer-extent (`KproofBufferDesc`), writeability, alignment, disjointness, and `max_work_iters` enforcement inside `kproof-ffi` (guarded by `scripts/check_single_boundary_exec.py` and `KPROOF_BUILD_ID`), shipped the end-to-end DuckDB + PyArrow vectorized SQL UDF integration, extracted `kproof-qa`, trimmed `kproof bindgen` to `--lang c` (+ [docs/CSHARP-PINVOKE.md](docs/CSHARP-PINVOKE.md)), and deleted `kproof.Pipeline`, 2-D stencil / 2-D row-reduction dispatchers, and `summarize.rs`.
3. **Zero-TCB-Change Adversarial & Formal Verification Campaigns (v1 + v2):**
   - Confirmed **0 TCB soundness bugs and 0 verdict flips** across ~150M combined fuzz/oracle executions, 75/75 Z3 SMT obligations (`tools/z3_domain_smt.py`), 5 real-TCB `-Z stubbing` Kani proofs (`kani_v2_domain_proofs.rs`, 13 Kani harnesses total), N=10k Rust-vs-Z3 verdict differential, QEMU ARM64, ABI canaries, and Linux ASan/UBSan/TSan/`os.fork()` stress.
   - Closed all outside-TCB findings (`F-001`–`F-008`, `V2-001`–`V2-007`) with permanent regression and hardening suites (full log in [docs/AUDIT-HISTORY.md](docs/AUDIT-HISTORY.md)).

---

## Next Phase (Adoption, External Review & Focused Polish)

With `kproof-policy-v0.15.0` frozen on both x86-64 and AArch64 (`104/104` negative corpus, `381k+` `iced_crosscheck` checks, 13 Kani CBMC harnesses, 75/75 Z3 obligations, N=10k Rust-vs-Z3 differential, single Rust ABI v19 boundary, and dual-OS + QEMU CI green):
- **Real-world adoption & focused wedges:** Prioritize embedded analytics UDFs (DuckDB / Arrow) and sandboxed AI-generated numeric formulas (including an upcoming companion MCP server), letting concrete user workloads drive future compiler/SDK ergonomics rather than expanding the ISA.
- **Independent external security review & versioned releases:** Encourage third-party audits of the 13.5k-LOC TCB ([INVARIANTS.md](INVARIANTS.md), [docs/TCB-WALKTHROUGH.md](docs/TCB-WALKTHROUGH.md)) and publish versioned PyPI / GitHub Releases (`manylinux_2_28`, `musllinux`, Windows `py3.11`–`3.14` wheels).
- **Native ARM64 compiler & CI runners:** Build a native `.kp` → AArch64 NEON codegen backend atop the already-shipped pure-Rust `decode/aarch64/` verifier + W^X executor once native ARM64 CI runners are targeted — keeping `decode/x86_64/` untouched.
- **Deferred completeness backlog (next planned policy bump / demand-driven):** Optionally preserve symbolic `expr` on `scalar_add_imm`'s `is_const()` fast path (`check/arith.rs`) at `kproof-policy-v0.16.0`, and revisit nested-loop gather/compaction usability (`V2-004`/`V2-005`) if real workloads need them.

---

## Explicitly Skipped (Not Worth the Bloat)
- General Python object / dict / string / dynamic-container JIT (stick to typed contiguous buffers; let Numba/Cython/PyPy own dynamic Python).
- GPU / CUDA / Triton backend (different execution & threat model; keep `kproof` focused on verified zero-overhead CPU native kernels).
- OS PMU / ETW / `perf` kernel drivers or background autotuning daemons.
