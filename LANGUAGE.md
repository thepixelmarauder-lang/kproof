# `kproof` Language & Restricted-Python Reference (`v0.19.0` / `kproof-policy-v0.15.0`)

`kproof` accepts two equivalent high-level input syntaxes — **Restricted Python** (`@kproof.kernel` or `compile_untrusted(..., syntax="python"|"auto")`) and the **`.kp` DSL** (`compile_kproof(...)` or `compile_untrusted(..., syntax="kp")`). Both lower to the same verified x86-64 AVX-512 / AVX2 machine code checked instruction-by-instruction by the frozen `kproof-verify` TCB (`kproof-policy-v0.15.0`).

---

## 1. Entry Points & Syntax Modes

| Mode | Entry Point | Trusted / Untrusted | Notes |
| :--- | :--- | :--- | :--- |
| **Decorated Python** | `@kproof.kernel` | Trusted source | Standard Python `def`; undecorated function remains valid Python for fallback/debugging |
| **Untrusted Restricted Python** | `kproof.compile_untrusted(src, syntax="auto"\|"python", ...)` | Untrusted / AI | Pure `ast.parse()` allowlist — **zero `eval`/`exec`**, capped AST nodes (`2048`), depth (`32`), functions (`16`) |
| **Native `.kp` DSL** | `kproof.compile_kproof(src)` / `compile_untrusted(src, syntax="kp")` / Rust `kproof-lang` / C++ `kproof.hpp` | Both | Language-neutral syntax usable from Python, Rust, C, C++, C#, and CLI |

---

## 2. Types, Arrays & Annotations

Arrays are flat C-contiguous native-endian numeric buffers (`1D` or C-contiguous `N-D`, length-bound to a declared `len` parameter).

| Concept | Restricted Python (`@kproof.kernel` / `compile_untrusted`) | `.kp` DSL | Notes |
| :--- | :--- | :--- | :--- |
| Read-only `float32` | `x: f32["n"]` (or `kproof.f32["n"]`) | `x: f32[n]` | Primary 16-wide AVX-512 / 8-wide AVX2 SIMD type |
| Mutable `float32` | `out: mut_f32["n"]` | `out: mut f32[n]` | Strictly disjoint from all other buffers |
| Read-only `float64` | `x: f64["n"]` | `x: f64[n]` | 8-wide AVX-512 / 4-wide AVX2 SIMD; supports mixed `f32`/`u32`/`u8` arrays & full `f64` math |
| Mutable `float64` | `out: mut_f64["n"]` | `out: mut f64[n]` | Strictly disjoint from all other buffers |
| Read-only / Mut `uint32` | `x: u32["n"]`, `out: mut_u32["n"]` | `x: u32[n]`, `out: mut u32[n]` | Bitwise, shift, mul, hex literals (`0x85ebca6b`), masked gather indices |
| Read-only / Mut `uint8` | `x: u8["n"]`, `out: mut_u8["n"]` | `x: u8[n]`, `out: mut u8[n]` | 64B/32B byte-SIMD scans (`u8 -> u64`), saturating arithmetic, Arrow validity masks |
| Length parameter | Inferred from `len(x)` (or explicit `n: int`) | `n: len` or `n: len(0..=1048576)` | Every array `[n]` binds to a declared `len` parameter |
| Immutable scalar | `a: float` (`f32` in f32 kernels, `f64` in f64 kernels), `t: f64`, `k: int` | `a: f32`, `t: f64` | Scalars cannot be mutated; `NaN`/`Inf` allowed in floats unless caller forbids |
| Return type | Omitted (`void`), `-> float` (`f32`), `-> f64`, `-> int` (`u64`) | Omitted (`void`), `-> f32`, `-> f64`, `-> u64` | Scalar reductions & stream compaction counts |

> **Mixed-width kernels:** `f64` kernels natively accept mixed `f64`, `f32`, `u32`, and `u8` arrays (plus `f32` and `f64` scalars) in a single fused loop, automatically converting widths via verified `vcvtps2pd`/`vcvtpd2ps`/`vcvtudq2pd`/`vcvttpd2dq` instructions (up to `128` contract fields per kernel).

---

## 3. Directives & Precision Controls

| Feature | Python | `.kp` DSL | Effect |
| :--- | :--- | :--- | :--- |
| **Strict IEEE-754 div/sqrt** | `@kproof.kernel(fast_math=False)` or `compile_untrusted(..., fast_math=False)` | `fp exact` | Disables NR `rcp`/`rsqrt` approximations and FMA contraction; emits 0-ULP `vdivps`/`vsqrtps` |
| **Non-temporal stores** | `streaming=True` | `streaming` | Emits 64B-aligned `vmovntps`/`vmovntpd`/`vmovntdq` + mandatory TCB-verified `sfence` before `ret` (for outputs exceeding LLC) |
| **Code-size cap** | `compile_untrusted(..., max_bytes=16384)` | `max_bytes 16384` | Hard machine-code byte cap (overridden & enforced by `compile_untrusted`) |

---

## 4. Statements, Control Flow & Bounded Loops

### Variables & Assignments
- `.kp`: `let v = expr;` (immutable), `let mut acc = 0.0;` (mutable), `acc = expr;`, `acc += expr;`, `out[i] = expr;`. Semicolons `;` are optional.
- Restricted Python: `v = expr`, `acc = acc + expr`, `acc += expr`, `out[i] = expr`.

### Branchless Conditionals (`if / elif / else`)
- All `if / elif / else` inside SIMD loops lower to **100% branchless masked SIMD** (`vblendmps` / `vblendmpd` on AVX-512, `vblendvps` / `vblendvpd` on AVX2) — zero branch mispredictions.
- In `.kp`, declare shared mutable variables (`let mut g = 0.0;`) before an `if/else` block that assigns them.

### Bounded `for` Loops (Provably Terminating)
- **Full array loop:** `for i in 0..n` / `for i in range(len(x)):`
- **Shifted stencil loop:** `for i in 0..(n - K)` / `for i in range(len(x) - K):` (proves `x[i + K]` is statically in bounds!)
- **Depth-2 nested loop:** Up to depth 2 (`for i in 0..n { for j in 0..m { ... } }`), verified with lexicographic termination variants.
- **Constant-bound unrolled loop (`1 <= K <= 32`) with bounded `break`:**
  ```python
  for _step in range(12):
      nxt = newton_step(g, v)
      if abs(nxt - g) < 1e-6:
          g = nxt
          break
      g = nxt
  ```
  `break` inside constant `0..K` (`K <= 32`) loops lowers to a **per-lane SIMD active mask** — converged lanes freeze cleanly while unconverged lanes in the same vector finish remaining iterations, preserving static termination with zero branch divergence. `break` is rejected in dynamic `0..n` loops.

---

## 5. Pure Scalar Helper Functions (`fn` / `def`)

Define reusable pure scalar helpers above the kernel (compile-time hygienically inlined, max 32 helpers, max nesting depth 8, zero recursion, zero array indexing):

```python
def clipped_return(curr: float, prev: float) -> float:
    r = (curr - prev) / prev
    if r > 0.10:
        return 0.10
    if r < -0.10:
        return -0.10
    return r
```

Equivalent `.kp`:
```kp
fn clipped_return(curr: f64, prev: f64) -> f64 {
    let r = (curr - prev) / prev;
    if r > 0.10 { return 0.10; }
    if r < -0.10 { return -0.10; }
    return r;
}
```
- Early guard-clause `return` statements inside `if/else` (and constant `0..K` loops) lower branchlessly; every control-flow path must return a value.

---

## 6. Reductions, Stream Compaction & Masked Gather/Scatter

### Parallel Associative Reductions (`-> f64`, `-> f32`, `-> u64`)
- Supported automatically with `parallel=True|"auto"`:
  - **Direct & guarded float sums** (including nested `if` and pure helpers inside the guard!):
    ```python
    acc = 0.0
    for i in range(len(close)):
        if valid[i] == 1:
            r = clipped_return(close[i], prev[i])
            if r >= min_r:
                acc = acc + r * qty[i]
    return acc
    ```
  - **Min / Max reductions:** `acc = min(acc, val)` / `acc = max(acc, val)` or `if val < acc: acc = val`.
  - **`u8 -> u64` byte-SIMD counts:** `if seq[i] == 67 or seq[i] == 71: acc = acc + 1` (compiles to 128B/iter AVX-512BW or 64B/iter AVX2 `popcnt`).

### Branchless SIMD Stream Compaction (`emit`)
- `.kp`: `if x[i] > thresh { emit(out, x[i]); }` (or `emit_if(cond, out, val);`)
- Python: `if x[i] > thresh: out.emit(x[i])`
- Automatically returns `-> u64` count of emitted elements (do not write a manual counter or `return`). Supports zero-allocation 2-phase `parallel=True` compaction.

### Masked Indirect Gather & Scatter-Add
- `gather_masked(table, idx[i])` — statically masks index to power-of-2 table size so OOB indirect loads are impossible.
- `scatter_add_masked(hist, idx[i], val)` — bounded power-of-2 histogram accumulation.

---

## 7. Complete Built-in Reference Table

### Operators
- Arithmetic: `+`, `-`, `*`, `/` (note: integer `/` on `u32` is rejected; use `>>` or `to_f32(...)`)
- Comparisons: `<`, `<=`, `>`, `>=`, `==`, `!=` (`!=` uses IEEE-754 `NEQ_UQ`, so `NaN != x` is `true`)
- Logical: `&&` (`and`), `||` (`or`), `!` (`not`)
- Bitwise (`u32`/`u8`): `&`, `|`, `^`, `<<`, `>>`

### Built-in Functions by Kernel Dtype

| Built-in | Arity | `f32` | `f64` | `u32` / `u8` | Precision / Semantics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `abs(x)` *(alias `fabs`)* | 1 | Yes | Yes | — | 0-ULP bitwise sign clear |
| `min(a, b)`, `max(a, b)` | 2 | Yes | Yes | Yes | Hardware `vmin*`/`vmax*` |
| `clamp(x, lo, hi)` | 3 | Yes | Yes | Yes | `min(max(x, lo), hi)` |
| `select(cond, t, f)` | 3 | Yes | Yes | `u32` | Branchless SIMD blend |
| `fma(a, b, c)` | 3 | Yes | Yes | — | `a * b + c` (hardware FMA) |
| `lerp(a, b, t)` | 3 | Yes | Yes | — | `a + (b - a) * t` |
| `sqrt(x)` | 1 | Yes | Yes | — | `f64` & `fp exact f32`: **0-ULP** IEEE `vsqrt*`; `fast_math f32`: NR FMA (`[0, FLT_MIN)` -> `+0.0`, `< 0` -> `qNaN`, AVX-512 `<= 1 ULP`) |
| `rsqrt(x)`, `rcp(x)` | 1 | Yes | Yes | — | Vectorized `1/sqrt(x)` and `1/x` (`fp exact` / `f64` use hardware `vdiv*`/`vsqrt*`) |
| `trunc(x)` | 1 | Yes | Yes | — | **0-ULP bit-exact** 1-cycle hardware `vrndscale*`/`vround*` |
| `floor(x)`, `ceil(x)` | 1 | Yes | Yes | — | **0-ULP bit-exact** 1-cycle hardware `vrndscale*`/`vround*` |
| `round(x)` *(alias `np.rint`)* | 1 | Yes | Yes | — | **0-ULP bit-exact** 1-cycle hardware round-to-nearest-even |
| `copysign(x, y)` | 2 | Yes | Yes | — | **0-ULP bit-exact** sign transfer |
| `isnan(x)`, `isinf(x)` | 1 | Yes | Yes | — | **Exact** IEEE-754 boolean predicates (`1.0`/`0.0` in numeric contexts) |
| `exp(x)`, `exp2(x)` | 1 | Yes | Yes | — | `f32`: `<= 3 ULP` (`[-80, 80]`); `f64`: `< 1e-13` rel (`[-708, 709]`, exact `0`/`+Inf`/`NaN`) |
| `log(x)` *(alias `ln`)*, `log2(x)` | 1 | Yes | Yes | — | `f32`: `<= 3 ULP`; `f64`: `< 1e-13` abs/rel symmetric odd minimax |
| `pow(x, y)` | 2 | Yes | Yes | — | `exp2(y * log2(x))` (linear fast paths for small integer exponents) |
| `sin(x)`, `cos(x)` | 1 | Yes | Yes | — | `f32`: `<= 3 ULP`; `f64`: `<= 1 ULP` (`2.2e-16`) 3-part Cody-Waite |
| `tanh(x)`, `sigmoid(x)` | 1 | Yes | Yes | — | Monotonic, NaN-free, exact saturation (`f32`: `< 2e-6`; `f64`: `< 1e-13`) |
| `erf(x)` | 1 | Yes | Yes | — | `f32`: `< 2e-6`; `f64`: 2-piece Chebyshev minimax (`< 1e-13`) |
| `norm_cdf(x)`, `norm_pdf(x)` | 1 | Yes | Yes | — | `f32`: Abramowitz & Stegun + CSE; `f64`: exact `0.5 * (1 + erf(x / sqrt(2)))` (`< 1e-13`) |
| `to_f32(x)`, `to_f64(x)`, `to_i32(x)`, `to_u32(x)`, `to_u8(x)` | 1 | Yes | Yes | `u32`/`u8` | Verified SIMD conversions (`vcvtps2pd`, `vcvtpd2ps`, `vcvtudq2pd`, `vcvttpd2dq`, `vcvttps2dq`, `vpmovusdb`) |
| `u32_add`, `u32_sub`, `u32_mul`, `u32_and`, `u32_or`, `u32_xor`, `u32_shl`, `u32_shr` | 2 | — | — | `u32` | Explicit unsigned 32-bit SIMD ops |
| `u8_add_sat`, `u8_sub_sat` | 2 | — | — | `u8` | Unsigned 8-bit saturating add/sub |

---

## 8. Untrusted Compilation DoS Caps (`compile_untrusted`)

```python
kern = kproof.compile_untrusted(
    untrusted_src,
    syntax="auto",           # "auto" | "python" | "kp"
    max_elems=2_000_000,     # caps every array `len` parameter in the TCB contract
    max_work_iters=50_000_000, # caps product of all `len` params (blocks O(N*M) depth-2 stalls)
    max_bytes=16384,         # caps final verified x86-64 machine-code size
    max_source_bytes=65536,  # caps UTF-8 input source bytes before parsing
    fast_math=True,
)
```

---

## 9. Deliberate Restrictions & Common Errors

| Disallowed Construct | Reason | Fix |
| :--- | :--- | :--- |
| `while` / `loop` / recursion | Undecidable termination without SMT/fuel | Use bounded `for i in range(n)` or `for step in range(K): ... break` (`K <= 32`) |
| `import`, `open`, `print`, strings, dicts, lists, dunders | No ambient I/O or heap allocation | Pass numeric arrays (`f32`/`f64`/`u32`/`u8`) and scalar parameters |
| `x[i] = ...` on read-only input (`WriteToReadOnly`) | Inputs are statically immutable | Add a `mut` output buffer (`out: mut f32[n]` / `out: mut_f32["n"]`) |
| `x[i + K]` inside `for i in 0..n` (`OutOfBoundsAccess`) | Last `K` elements exceed `n` | Tighten loop bound to `for i in 0..(n - K)` / `range(len(x) - K)` |
| Non-contiguous array passed at call time | Zero-copy SIMD requires C-contiguous layout | Pass `np.ascontiguousarray(x)` or `allow_copy=True` (read-only inputs only) |
