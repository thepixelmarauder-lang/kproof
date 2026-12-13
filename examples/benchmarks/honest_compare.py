"""Reproducible apples-to-apples benchmark suite for `kproof`.

Measures what adopters actually need to decide whether `kproof` fits their workload:
  1. Matched-core (1c vs 1c, 8c vs 8c) and matched-accuracy (`fast_math=False` vs `fast_math=True`)
     comparisons on both a compute-heavy DuckDB Arrow SQL UDF and bulk NumPy arrays.
  2. Time-to-first-result (cold compile+verify, warm `.kbin` reload+re-verify) and exact break-even call count.
  3. Small-N crossover sweep (`N = 64 .. 262,144`) showing where 1c and multi-core win or lose.
  4. Deployment isolation reality check: in-process call vs persistent OS-isolated worker subprocess
     (shared memory + pipe IPC) vs fresh OS subprocess spawn — matched explicitly to threat model.

Run:
    python examples/benchmarks/honest_compare.py
"""

from __future__ import annotations

import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import kproof


def _median_ms(fn: Callable[[], Any], *, warmup: int = 3, reps: int = 15) -> float:
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


# ---------------------------------------------------------------------------
# Workload A & B: Black-Scholes European Call Pricing (f32 and f64)
# ---------------------------------------------------------------------------

BS_F32_SRC = """
kernel bs_call_f32(
    s: f32[n], k: f32[n], t: f32[n], r: f32[n], v: f32[n],
    out: mut f32[n], n: len
) {
    for i in 0..n {
        let st = sqrt(t[i]);
        let d1 = (log(s[i] / k[i]) + (r[i] + 0.5 * v[i] * v[i]) * t[i]) / (v[i] * st);
        let d2 = d1 - v[i] * st;
        // Abramowitz-Stegun 7.1.26 normal CDF polynomial (pure scalar/SIMD)
        let a1 = abs(d1) * 0.7071067811865475;
        let t1 = 1.0 / (1.0 + 0.3275911 * a1);
        let p1 = (((((1.061405429 * t1 - 1.453152027) * t1) + 1.421413741) * t1 - 0.284496736) * t1 + 0.254829592) * t1;
        let e1 = 1.0 - p1 * exp(-a1 * a1);
        let c1 = 0.5 * (1.0 + select(d1 >= 0.0, e1, -e1));

        let a2 = abs(d2) * 0.7071067811865475;
        let t2 = 1.0 / (1.0 + 0.3275911 * a2);
        let p2 = (((((1.061405429 * t2 - 1.453152027) * t2) + 1.421413741) * t2 - 0.284496736) * t2 + 0.254829592) * t2;
        let e2 = 1.0 - p2 * exp(-a2 * a2);
        let c2 = 0.5 * (1.0 + select(d2 >= 0.0, e2, -e2));

        out[i] = s[i] * c1 - k[i] * exp(-r[i] * t[i]) * c2;
    }
}
"""

BS_F64_SRC = """
kernel bs_call_f64(
    valid: u8[n], s: f64[n], k: f64[n], t: f64[n], r: f64[n], v: f64[n],
    out: mut f64[n], n: len
) {
    for i in 0..n {
        if valid[i] == 1 {
            let st = sqrt(t[i]);
            let d1 = (log(s[i] / k[i]) + (r[i] + 0.5 * v[i] * v[i]) * t[i]) / (v[i] * st);
            let d2 = d1 - v[i] * st;
            let a1 = abs(d1) * 0.7071067811865475;
            let t1 = 1.0 / (1.0 + 0.3275911 * a1);
            let p1 = (((((1.061405429 * t1 - 1.453152027) * t1) + 1.421413741) * t1 - 0.284496736) * t1 + 0.254829592) * t1;
            let e1 = 1.0 - p1 * exp(-a1 * a1);
            let c1 = 0.5 * (1.0 + select(d1 >= 0.0, e1, -e1));

            let a2 = abs(d2) * 0.7071067811865475;
            let t2 = 1.0 / (1.0 + 0.3275911 * a2);
            let p2 = (((((1.061405429 * t2 - 1.453152027) * t2) + 1.421413741) * t2 - 0.284496736) * t2 + 0.254829592) * t2;
            let e2 = 1.0 - p2 * exp(-a2 * a2);
            let c2 = 0.5 * (1.0 + select(d2 >= 0.0, e2, -e2));

            out[i] = s[i] * c1 - k[i] * exp(-r[i] * t[i]) * c2;
        } else {
            out[i] = 0.0;
        }
    }
}
"""


def _bs_numpy(s: np.ndarray, k: np.ndarray, t: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    dt = s.dtype.type
    st = np.sqrt(t)
    d1 = (np.log(s / k) + (r + dt(0.5) * v * v) * t) / (v * st)
    d2 = d1 - v * st
    inv_s2 = dt(0.7071067811865475)
    a1 = np.abs(d1) * inv_s2
    t1 = dt(1.0) / (dt(1.0) + dt(0.3275911) * a1)
    p1 = (((((dt(1.061405429) * t1 - dt(1.453152027)) * t1) + dt(1.421413741)) * t1 - dt(0.284496736)) * t1 + dt(0.254829592)) * t1
    e1 = dt(1.0) - p1 * np.exp(-a1 * a1)
    c1 = dt(0.5) * (dt(1.0) + np.where(d1 >= dt(0.0), e1, -e1))

    a2 = np.abs(d2) * inv_s2
    t2 = dt(1.0) / (dt(1.0) + dt(0.3275911) * a2)
    p2 = (((((dt(1.061405429) * t2 - dt(1.453152027)) * t2) + dt(1.421413741)) * t2 - dt(0.284496736)) * t2 + dt(0.254829592)) * t2
    e2 = dt(1.0) - p2 * np.exp(-a2 * a2)
    c2 = dt(0.5) * (dt(1.0) + np.where(d2 >= dt(0.0), e2, -e2))
    return s * c1 - k * np.exp(-r * t) * c2


# ---------------------------------------------------------------------------
# Persistent OS-isolated worker subprocess (for honest multi-tenant IPC cost)
# ---------------------------------------------------------------------------


def _isolated_worker_loop(
    kbin_json: str,
    shm_in_name: str,
    shm_out_name: str,
    n_elems: int,
    conn: Any,
) -> None:
    """Runs inside a separate OS process; loads `.kbin`, re-verifies via TCB, and executes on shared memory."""
    sys.path.insert(0, str(ROOT / "python"))
    import kproof as _kp

    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    try:
        arr_in = np.ndarray((n_elems,), dtype=np.float32, buffer=shm_in.buf)
        arr_out = np.ndarray((n_elems,), dtype=np.float32, buffer=shm_out.buf)
        with _kp.load_bundle_json(kbin_json, trust_sdk_meta=True, max_work_iters=n_elems * 4) as kern:
            conn.send("READY")
            while True:
                msg = conn.recv()
                if msg is None:
                    break
                n_call = int(msg)
                kern(arr_in, arr_out, n_call)
                conn.send(0)
    finally:
        shm_in.close()
        shm_out.close()
        conn.close()


def run_isolation_benchmark(n_elems: int = 4096) -> Dict[str, float]:
    """Compare in-process verified call vs persistent OS-isolated worker IPC vs fresh subprocess spawn."""
    src = "kernel iso_scale(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.5 + 1.0; } }"
    with kproof.compile_untrusted(src, max_elems=65536, max_work_iters=n_elems * 4) as kern:
        kbin = kern.export_bundle()
        x = np.linspace(0.0, 10.0, n_elems, dtype=np.float32)
        out = np.zeros_like(x)

        # 1. In-process verified C vectorcall (operator-controlled / trusted-host model)
        inproc_ms = _median_ms(lambda: kern(x, out, n_elems), warmup=20, reps=200)

        # 2. Persistent OS-isolated worker subprocess via shared memory + pipe IPC
        shm_in = shared_memory.SharedMemory(create=True, size=x.nbytes)
        shm_out = shared_memory.SharedMemory(create=True, size=out.nbytes)
        np.ndarray((n_elems,), dtype=np.float32, buffer=shm_in.buf)[:] = x
        parent_conn, child_conn = mp.Pipe(duplex=True)
        ctx = mp.get_context("spawn")
        proc = ctx.Process(
            target=_isolated_worker_loop,
            args=(kbin, shm_in.name, shm_out.name, n_elems, child_conn),
        )
        t_spawn0 = time.perf_counter()
        proc.start()
        ready = parent_conn.recv()
        spawn_ready_ms = (time.perf_counter() - t_spawn0) * 1000.0
        assert ready == "READY"
        try:
            def _ipc_call() -> None:
                parent_conn.send(n_elems)
                rc = parent_conn.recv()
                assert rc == 0

            ipc_ms = _median_ms(_ipc_call, warmup=10, reps=100)
            got_shm = np.ndarray((n_elems,), dtype=np.float32, buffer=shm_out.buf)
            assert np.allclose(got_shm, x * 2.5 + 1.0, rtol=1e-5)
        finally:
            parent_conn.send(None)
            proc.join(timeout=10)
            parent_conn.close()
            child_conn.close()
            shm_in.close()
            shm_out.close()
            shm_in.unlink()
            shm_out.unlink()

        # 3. Fresh OS subprocess cold spawn (Python one-shot worker)
        t_fresh0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", "pass"], check=True)
        fresh_py_ms = (time.perf_counter() - t_fresh0) * 1000.0

    return {
        "n_elems": float(n_elems),
        "inproc_us": inproc_ms * 1000.0,
        "persistent_ipc_us": ipc_ms * 1000.0,
        "worker_startup_ms": spawn_ready_ms,
        "fresh_subprocess_ms": fresh_py_ms,
    }


def run_duckdb_udf_benchmark(n_rows: int = 250_000) -> Dict[str, Any]:
    """Matched-core (1c vs 1c) compute-heavy DuckDB Arrow SQL UDF: NumPy UDF vs kproof UDF (f64)."""
    try:
        import duckdb  # type: ignore
        import pyarrow as pa  # type: ignore
    except ImportError as exc:
        return {"available": False, "reason": str(exc)}

    sys.path.insert(0, str(ROOT / "examples" / "integrations"))
    from arrow_duckdb_udf import _arrow_array_from_f64_and_mask, arrow_column_to_kproof

    rng = np.random.default_rng(123)
    s = rng.uniform(50.0, 150.0, n_rows).astype(np.float64)
    k = rng.uniform(50.0, 150.0, n_rows).astype(np.float64)
    t = rng.uniform(0.1, 2.0, n_rows).astype(np.float64)
    r = rng.uniform(0.01, 0.08, n_rows).astype(np.float64)
    v = rng.uniform(0.15, 0.45, n_rows).astype(np.float64)
    null_mask = rng.random(n_rows) < 0.05

    tbl = pa.table(
        {
            "s": pa.array(s, mask=null_mask),
            "k": pa.array(k),
            "t": pa.array(t),
            "r": pa.array(r),
            "v": pa.array(v),
        }
    )

    with kproof.compile_kproof("fp exact\n" + BS_F64_SRC, cache=False) as k_exact, kproof.compile_kproof(
        BS_F64_SRC, cache=False
    ) as k_fast:
        def _make_kp_udf(kern):
            def _udf(sc, kc, tc, rc, vc):
                sv, sok = arrow_column_to_kproof(sc)
                kv, _ = arrow_column_to_kproof(kc)
                tv, _ = arrow_column_to_kproof(tc)
                rv, _ = arrow_column_to_kproof(rc)
                vv, _ = arrow_column_to_kproof(vc)
                n = len(sv)
                out = np.empty(n, dtype=np.float64)
                kern(sok, sv, kv, tv, rv, vv, out, n)
                return _arrow_array_from_f64_and_mask(out, sok)
            return _udf

        def _np_udf(sc, kc, tc, rc, vc):
            sv, sok = arrow_column_to_kproof(sc)
            kv, _ = arrow_column_to_kproof(kc)
            tv, _ = arrow_column_to_kproof(tc)
            rv, _ = arrow_column_to_kproof(rc)
            vv, _ = arrow_column_to_kproof(vc)
            out = np.where(sok == 1, _bs_numpy(sv, kv, tv, rv, vv), 0.0)
            return _arrow_array_from_f64_and_mask(np.ascontiguousarray(out, dtype=np.float64), sok)

        con = duckdb.connect()
        con.execute("SET threads TO 1")  # Strict 1c vs 1c apples-to-apples!
        con.register("opts", tbl)
        con.create_function("bs_np", _np_udf, ["DOUBLE"] * 5, "DOUBLE", type="arrow", null_handling="special")
        con.create_function("bs_kp_exact", _make_kp_udf(k_exact), ["DOUBLE"] * 5, "DOUBLE", type="arrow", null_handling="special")
        con.create_function("bs_kp_fast", _make_kp_udf(k_fast), ["DOUBLE"] * 5, "DOUBLE", type="arrow", null_handling="special")

        r_np = con.execute("SELECT sum(bs_np(s,k,t,r,v)), count(bs_np(s,k,t,r,v)) FROM opts").fetchone()
        r_ex = con.execute("SELECT sum(bs_kp_exact(s,k,t,r,v)), count(bs_kp_exact(s,k,t,r,v)) FROM opts").fetchone()
        r_fa = con.execute("SELECT sum(bs_kp_fast(s,k,t,r,v)), count(bs_kp_fast(s,k,t,r,v)) FROM opts").fetchone()
        assert r_np[1] == r_ex[1] == r_fa[1]
        rel_ex = abs(r_ex[0] - r_np[0]) / max(abs(r_np[0]), 1.0)
        rel_fa = abs(r_fa[0] - r_np[0]) / max(abs(r_np[0]), 1.0)
        assert rel_ex < 1e-12 and rel_fa < 1e-12

        ms_np = _median_ms(lambda: con.execute("SELECT sum(bs_np(s,k,t,r,v)) FROM opts").fetchone(), warmup=2, reps=5)
        ms_ex = _median_ms(lambda: con.execute("SELECT sum(bs_kp_exact(s,k,t,r,v)) FROM opts").fetchone(), warmup=2, reps=5)
        ms_fa = _median_ms(lambda: con.execute("SELECT sum(bs_kp_fast(s,k,t,r,v)) FROM opts").fetchone(), warmup=2, reps=5)
        con.close()

    return {
        "available": True,
        "duckdb_version": duckdb.__version__,
        "pyarrow_version": pa.__version__,
        "n_rows": n_rows,
        "numpy_arrow_udf_1c_ms": ms_np,
        "kproof_exact_udf_1c_ms": ms_ex,
        "kproof_fast_udf_1c_ms": ms_fa,
        "speedup_exact_1c": ms_np / max(ms_ex, 1e-9),
        "speedup_fast_1c": ms_np / max(ms_fa, 1e-9),
        "rel_err_exact": rel_ex,
        "rel_err_fast": rel_fa,
    }


def main() -> int:
    doc = kproof.doctor()
    n_workers = int(doc["active_workers"])
    feats = [k.upper() for k, v in sorted((doc.get("features") or {}).items()) if v]
    print("=" * 88)
    print(f"kproof v{kproof.__version__} — Honest Apples-to-Apples Benchmark Report")
    print(f"Host: {platform.system()} {platform.machine()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"CPU features: {', '.join(feats)} | FastPool workers: {n_workers} | C-ext: {doc['fast_c_ext']}")
    print("=" * 88)

    # 1. Cold compile+verify & .kbin reload+re-verify times
    t0 = time.perf_counter()
    k_exact = kproof.compile_kproof("fp exact\n" + BS_F32_SRC, cache=False)
    compile_exact_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    k_fast = kproof.compile_kproof(BS_F32_SRC, cache=False)
    compile_fast_ms = (time.perf_counter() - t0) * 1000.0

    bundle = k_exact.export_bundle()
    t0 = time.perf_counter()
    k_reload = kproof.load_bundle_json(bundle, trust_sdk_meta=True, max_work_iters=2_000_000)
    reload_ms = (time.perf_counter() - t0) * 1000.0
    k_reload.close()

    # 2. Matched-core & matched-accuracy Black-Scholes f32 (N = 1,000,000)
    n_big = 1_000_000
    rng = np.random.default_rng(42)
    s = rng.uniform(50.0, 150.0, n_big).astype(np.float32)
    k = rng.uniform(50.0, 150.0, n_big).astype(np.float32)
    t = rng.uniform(0.1, 2.0, n_big).astype(np.float32)
    r = rng.uniform(0.01, 0.08, n_big).astype(np.float32)
    v = rng.uniform(0.15, 0.45, n_big).astype(np.float32)
    out_ex = np.empty(n_big, dtype=np.float32)
    out_fa = np.empty(n_big, dtype=np.float32)

    ref_f64 = _bs_numpy(s.astype(np.float64), k.astype(np.float64), t.astype(np.float64), r.astype(np.float64), v.astype(np.float64))
    ref_f32 = _bs_numpy(s, k, t, r, v)

    with k_exact, k_fast:
        k_exact(s, k, t, r, v, out_ex, n_big)
        k_fast(s, k, t, r, v, out_fa, n_big)
        rel_np = float(np.max(np.abs(ref_f32.astype(np.float64) - ref_f64) / np.maximum(np.abs(ref_f64), 1.0)))
        rel_ex = float(np.max(np.abs(out_ex.astype(np.float64) - ref_f64) / np.maximum(np.abs(ref_f64), 1.0)))
        rel_fa = float(np.max(np.abs(out_fa.astype(np.float64) - ref_f64) / np.maximum(np.abs(ref_f64), 1.0)))

        ms_np_1c = _median_ms(lambda: _bs_numpy(s, k, t, r, v), warmup=2, reps=10)
        ms_ex_1c = _median_ms(lambda: k_exact(s, k, t, r, v, out_ex, n_big), warmup=3, reps=15)
        ms_fa_1c = _median_ms(lambda: k_fast(s, k, t, r, v, out_fa, n_big), warmup=3, reps=15)
        ms_ex_mc = _median_ms(lambda: k_exact(s, k, t, r, v, out_ex, n_big, parallel=True), warmup=3, reps=15)
        ms_fa_mc = _median_ms(lambda: k_fast(s, k, t, r, v, out_fa, n_big, parallel=True), warmup=3, reps=15)

        be_ex_1c = math.ceil(compile_exact_ms / max(ms_np_1c - ms_ex_1c, 1e-9)) if ms_np_1c > ms_ex_1c else -1
        be_ex_mc = math.ceil(compile_exact_ms / max(ms_np_1c - ms_ex_mc, 1e-9)) if ms_np_1c > ms_ex_mc else -1
        be_reload_1c = math.ceil(reload_ms / max(ms_np_1c - ms_ex_1c, 1e-9)) if ms_np_1c > ms_ex_1c else -1

        print("\n[1] Bulk Black-Scholes f32 (N = 1,000,000) — Matched Core & Matched Accuracy")
        print(f"    Compile+Verify (cold): exact={compile_exact_ms:.2f} ms | fast={compile_fast_ms:.2f} ms")
        print(f"    Reload+Re-verify (.kbin): {reload_ms:.2f} ms")
        print(f"    {'Variant':<34} {'Time (ms)':>10} {'vs NumPy 1c':>12} {'Max Rel Err vs f64':>20}")
        print(f"    {'-'*78}")
        print(f"    {'NumPy f32 (1c)':<34} {ms_np_1c:>10.3f} {'1.00x':>12} {rel_np:>20.2e}")
        print(f"    {'kproof fp exact (1c, matched)':<34} {ms_ex_1c:>10.3f} {ms_np_1c/ms_ex_1c:>11.2f}x {rel_ex:>20.2e}")
        print(f"    {'kproof fast_math (1c)':<34} {ms_fa_1c:>10.3f} {ms_np_1c/ms_fa_1c:>11.2f}x {rel_fa:>20.2e}")
        print(f"    {f'kproof fp exact ({n_workers}c FastPool)':<34} {ms_ex_mc:>10.3f} {ms_np_1c/ms_ex_mc:>11.2f}x {rel_ex:>20.2e}")
        print(f"    {f'kproof fast_math ({n_workers}c FastPool)':<34} {ms_fa_mc:>10.3f} {ms_np_1c/ms_fa_mc:>11.2f}x {rel_fa:>20.2e}")
        print(f"    Break-even calls (cold compile -> 1c exact / {n_workers}c exact): {be_ex_1c} / {be_ex_mc} calls")
        print(f"    Break-even calls (.kbin reload -> 1c exact): {be_reload_1c} call(s)")

        # 3. Small-N crossover sweep (matched 1c vs 1c + multi-core)
        print("\n[2] Small-N Crossover Sweep — Black-Scholes f32 (fp exact)")
        print(f"    {'N':>10} {'NumPy 1c (us)':>15} {'kproof 1c (us)':>16} {f'kproof {n_workers}c (us)':>16} {'1c Speedup':>12}")
        print(f"    {'-'*72}")
        for n_sz in (64, 256, 1024, 4096, 16384, 65536, 262144):
            ss, kk, tt, rr, vv = s[:n_sz], k[:n_sz], t[:n_sz], r[:n_sz], v[:n_sz]
            oo = out_ex[:n_sz]
            us_np = _median_ms(lambda: _bs_numpy(ss, kk, tt, rr, vv), warmup=5, reps=40) * 1000.0
            us_1c = _median_ms(lambda: k_exact(ss, kk, tt, rr, vv, oo, n_sz), warmup=5, reps=40) * 1000.0
            us_mc = _median_ms(lambda: k_exact(ss, kk, tt, rr, vv, oo, n_sz, parallel=True), warmup=5, reps=40) * 1000.0
            print(f"    {n_sz:>10,d} {us_np:>15.1f} {us_1c:>16.1f} {us_mc:>16.1f} {us_np/max(us_1c,1e-9):>11.2f}x")

    # 4. Matched 1c DuckDB Arrow SQL UDF benchmark
    duck = run_duckdb_udf_benchmark()
    print("\n[3] DuckDB Vectorized Arrow SQL UDF — Black-Scholes f64 (1c vs 1c, 250k rows, 5% SQL NULLs)")
    if duck.get("available"):
        print(f"    Engine: DuckDB {duck['duckdb_version']} + PyArrow {duck['pyarrow_version']} (SET threads TO 1)")
        print(f"    NumPy Arrow UDF (1c)        : {duck['numpy_arrow_udf_1c_ms']:.2f} ms (baseline 1.00x)")
        print(f"    kproof fp exact UDF (1c)    : {duck['kproof_exact_udf_1c_ms']:.2f} ms ({duck['speedup_exact_1c']:.2f}x, rel_err={duck['rel_err_exact']:.2e})")
        print(f"    kproof fast_math UDF (1c)   : {duck['kproof_fast_udf_1c_ms']:.2f} ms ({duck['speedup_fast_1c']:.2f}x, rel_err={duck['rel_err_fast']:.2e})")
    else:
        print(f"    (skipped: {duck.get('reason')})")

    # 5. Deployment Isolation Reality Check
    iso = run_isolation_benchmark(n_elems=4096)
    print("\n[4] Deployment Isolation Reality Check (N = 4,096 f32 scale kernel)")
    print(f"    In-process C vectorcall (operator-controlled host)       : {iso['inproc_us']:>8.2f} us/call")
    print(f"    Persistent OS-isolated worker (shared mem + pipe IPC)    : {iso['persistent_ipc_us']:>8.2f} us/call (startup: {iso['worker_startup_ms']:.1f} ms)")
    print(f"    Fresh OS subprocess spawn (`python -c pass`, cold)       : {iso['fresh_subprocess_ms']*1000.0:>8.0f} us/call ({iso['fresh_subprocess_ms']:.1f} ms)")
    print("    Note: Use OS process/container isolation for mutually untrusted or hostile tenants (see SECURITY.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
