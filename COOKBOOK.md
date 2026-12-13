# `kproof` 1-Page Cookbook (`v0.19.0`)

Every recipe below compiles in ~1–4 ms and is independently verified by the pure-Rust `#![forbid(unsafe_code)]` TCB (`kproof-verify`, `kproof-policy-v0.15.0`) before a single byte enters W^X memory.

---

## Which API Should I Use?

| Your Workload | Recommended API | Why |
| :--- | :--- | :--- |
| Fused 1D NumPy loop (`f32`/`f64`/`u32`/`u8`, branches, math) | `@kproof.kernel` | Zero-copy AVX-512 & AVX2, sub-microsecond C-ext vectorcall dispatch, automatic `parallel="auto"` |
| Sandboxed DuckDB / PyArrow vectorized SQL UDF | `kproof.compile_untrusted(..., max_elems=..., max_work_iters=...)` | Runs custom user/AI formulas natively over Arrow buffers with hard host work caps |
| Untrusted / AI-generated / multi-tenant UDF | `kproof.compile_untrusted(src, max_elems=..., max_work_iters=..., max_bytes=...)` | Hard DoS caps on source size, code size, and loop bounds + zero disk cache |
| Ship pre-verified kernel across machines or cold restarts | `k.save_verified("op.kbin")` + `kproof.load_verified("op.kbin", trust_sdk_meta=False, max_work_iters=...)` | Portable `.kbin` re-verified cold by the TCB in < 1 ms (zero compiler needed; keep `trust_sdk_meta=False` for untrusted bundles) |
| Cross-platform Python package (x86-64 + ARM64 Mac) | `@kproof.kernel(fallback=numpy_fn)` | Native verified AVX-512/AVX2 on x86-64, identical `FallbackKernel` API on ARM64 |

---

## 1. Fused Elementwise + `if/elif/else` + `bench()` & `autotune()`

```python
import numpy as np
import kproof

@kproof.kernel
def audio_compressor(x: kproof.f32["n"], out: kproof.mut_f32["n"], thr: float, ratio: float):
    for i in range(len(x)):
        ax = abs(x[i])
        if ax > thr:
            gain = (thr + (ax - thr) * ratio) / ax
            out[i] = x[i] * gain
        else:
            out[i] = x[i]

# Staggered 64B-aligned allocation avoids 4K cache-set aliasing on power-of-two sizes
x, out = kproof.alloc_staggered(1_048_576, 2, np.float32)
x[:] = np.random.default_rng(0).standard_normal(len(x), dtype=np.float32)

with audio_compressor as kern:
    # 1. Verify bit/ULP parity across AVX-512, AVX2, 1-core, and multi-core
    kproof.check_parity(
        kern,
        lambda a, o, t, r: o.__setitem__(slice(None), np.where(np.abs(a) > t, a * (t + (np.abs(a) - t) * r) / np.maximum(np.abs(a), 1e-30), a)),
        x, out, 0.5, 0.25,
    )
    # 2. Benchmark 1c vs multi-core + live 4K aliasing detector + plain-English advice
    kern.bench(x, out, 0.5, 0.25)
    print(kern.perf_report()["advice"])
    # 3. Empirically pick the fastest worker count on this CPU & cache it for parallel="auto"
    kern.autotune(x, out, 0.5, 0.25)
    kern(x, out, 0.5, 0.25, parallel="auto")
```

## 2. Parallel Reduction (`sum`/`min`/`max`) & Arrow `f64 + u8` Validity Mask

```python
@kproof.kernel
def arrow_revenue(valid: kproof.u8["n"], price: kproof.f64["n"], qty: kproof.f64["n"]) -> kproof.f64:
    acc = 0.0
    for i in range(len(price)):
        acc = acc + select(valid[i] == 1, price[i] * qty[i], 0.0)
    return acc

# Runs 8-wide on AVX-512 and 4-wide 256-bit SIMD on AVX2; automatically parallelizes via FastPool!
total = arrow_revenue(valid_u8, price_f64, qty_f64, parallel="auto")
```

## 3. Zero-Allocation Parallel Stream Compaction (`emit`)

```python
@kproof.kernel
def filter_trades(price: kproof.f32["n"], ids: kproof.u32["n"], out: kproof.mut_u32["n"], lo: float) -> int:
    for i in range(len(price)):
        if price[i] >= lo:
            out.emit(ids[i])

# 2-phase zero-allocation parallel compaction (100% deterministic output order!)
count = filter_trades(price, ids, out, 50.0, parallel=True)
matched_ids = out[:count]
```

## 4. Untrusted / AI Formula Sandbox + Portable `.kbin` Reload

```python
# Compile untrusted Restricted Python or `.kp` source with hard bounds & zero disk cache (no eval/exec)
udf_src = """
def score(x: f64['n'], out: mut_f64['n'], n: int):
    for i in range(n):
        out[i] = exp(-x[i] * x[i])
"""
with kproof.compile_untrusted(
    udf_src,
    max_elems=1_000_000,
    max_work_iters=1_000_000,
    max_bytes=16384,
    fast_math=False,
) as udf:
    kproof.check_parity(udf, lambda a, o, n: o.__setitem__(slice(None), np.exp(-a * a)), x, out, len(x))
    udf.save_verified("score.kbin")

# Reload after restart: TCB re-verifies from scratch and ABI v19 enforces max_work_iters
with kproof.load_verified("score.kbin", trust_sdk_meta=False, max_work_iters=1_000_000) as udf_live:
    udf_live(x, out, len(x))
```

For a complete DuckDB + PyArrow vectorized SQL UDF example (including SQL `NULL` propagation and hostile-formula rejection), run:

```bash
python examples/integrations/arrow_duckdb_udf.py --require-duckdb
```

## 5. Worker Pool Controls

```python
# Temporarily cap native FastPool workers (e.g. inside a latency-sensitive request handler)
with kproof.workers(2):
    kern(x, out, parallel=True)
print(kproof.pool_stats())  # {'max_workers': 8, 'active_workers': 8, 'total_dispatches': ..., 'inline_fallbacks': ...}
```

## 6. Self-Sufficient CLI (`python -m kproof`)

```bash
python -m kproof doctor                 # Host ISA, ABI v19, policy v0.15.0, C-ext & worker pool
python -m kproof init my_kernel.py      # Generate a runnable starter script
python -m kproof audit my_kernel.kp     # TCB verification summary + plain-English perf advice
python -m kproof diff my_kernel.kp      # Cross-check AVX-512 vs AVX2 parity & code sizes
python -m kproof ulp                    # Live ULP accuracy report for exp/log/sin/cos/sqrt/rsqrt
```
