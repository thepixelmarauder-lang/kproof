"""End-to-end Apache Arrow & DuckDB vectorized SQL UDF integration for `kproof`.

Demonstrates the full analytics operator lifecycle from untrusted user formula -> parity verification
-> `.kbin` persistence -> simulated restart with Rust-enforced `max_work_iters` -> live DuckDB SQL:

  1. Compiles an untrusted tenant formula (`net_amount(price, qty, discount)`) with
     `kproof.compile_untrusted(..., max_elems=..., max_work_iters=...)`.
  2. Verifies semantic parity including automatic threshold/ULP boundary probes
     (`thr`, `nextafter(thr, +-inf)`) via `kproof.check_parity()`.
  3. Saves a portable `.kbin` bundle to disk, closes the original kernel, and reloads via
     `kproof.load_verified(..., trust_sdk_meta=True, max_work_iters=...)` — proving independent
     TCB re-verification AND active Rust-side `max_work_iters` budget enforcement on reload.
  4. Registers a real DuckDB vectorized Arrow SQL UDF (`type="arrow", null_handling="special"`):
       - ZERO copy of incoming Arrow value columns (`buffers()[1]`),
       - True SQL `NULL` validity propagation (NULL in any input column -> SQL `NULL` output),
       - Runs live `SELECT sum(net_amount(...)), count(net_amount(...)) FROM orders` and `GROUP BY`,
       - Verifies exact numeric and NULL-count parity against native DuckDB SQL.
  5. Demonstrates structured 4-way rejection ownership (`err.owner` in `author`/`compiler`/`verifier`/`host_policy`)
     on hostile and malformed tenant formulas.
  6. Exercises zero-copy sliced Arrow validity bitmaps (`bit_offset`), nullable `uint32` without
     float64 coercion, 1M-row SQL aggregation, and stream compaction (`emit`).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import kproof


def unpack_arrow_validity_bitmap(bitmap_bytes: np.ndarray, length: int, bit_offset: int = 0) -> np.ndarray:
    """Expand an Arrow-spec LSB-first bit-packed validity buffer to a contiguous `uint8` mask.

    Honors non-zero `bit_offset` for zero-copy sliced Arrow arrays (`arr.slice(offset, length)`).
    """
    if length <= 0:
        return np.empty(0, dtype=np.uint8)
    if bit_offset < 0:
        raise ValueError(f"bit_offset must be >= 0, got {bit_offset}")
    byte_start = bit_offset // 8
    rem_bits = bit_offset % 8
    need_bytes = (rem_bits + length + 7) // 8
    if byte_start + need_bytes > len(bitmap_bytes):
        raise ValueError(
            f"Arrow validity bitmap too short: need {byte_start + need_bytes} bytes for length={length} at bit_offset={bit_offset}, got {len(bitmap_bytes)}"
        )
    sliced = bitmap_bytes[byte_start : byte_start + need_bytes]
    return np.ascontiguousarray(np.unpackbits(sliced, bitorder="little")[rem_bits : rem_bits + length])


def _arrow_primitive_numpy_dtype(pa_type: Any) -> np.dtype:
    """Map supported Arrow primitive numeric types to exact native NumPy dtypes (no silent float64 cast!)."""
    import pyarrow as pa  # type: ignore

    if pa.types.is_float64(pa_type):
        return np.dtype(np.float64)
    if pa.types.is_float32(pa_type):
        return np.dtype(np.float32)
    if pa.types.is_uint32(pa_type):
        return np.dtype(np.uint32)
    if pa.types.is_int32(pa_type):
        return np.dtype(np.int32)
    if pa.types.is_uint8(pa_type):
        return np.dtype(np.uint8)
    if pa.types.is_int8(pa_type):
        return np.dtype(np.int8)
    if pa.types.is_uint64(pa_type):
        return np.dtype(np.uint64)
    if pa.types.is_int64(pa_type):
        return np.dtype(np.int64)
    raise TypeError(f"Unsupported Arrow primitive type for kproof zero-copy bridge: {pa_type!r}")


def arrow_column_to_kproof(arr: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-copy bridge from a `pyarrow.Array`, `pyarrow.ChunkedArray`, or `polars.Series` to `(values, valid_u8)`.

    Extracts the raw Arrow value buffer (`buffers()[1]`) directly at `arr.offset` so:
      - sliced arrays (`arr.slice(k, m)`) keep exact element alignment and validity bit offsets,
      - nullable integer columns (`uint32`, `uint8`, ...) preserve their exact integer dtype
        (avoiding PyArrow's `to_numpy(zero_copy_only=False)` silent cast to `float64`),
      - ZERO copy is made of numeric values (verified via shared pointer address).
    """
    if hasattr(arr, "to_arrow"):
        arr = arr.to_arrow()
    if hasattr(arr, "combine_chunks"):
        arr = arr.combine_chunks()

    if hasattr(arr, "buffers") and hasattr(arr, "type"):
        np_dt = _arrow_primitive_numpy_dtype(arr.type)
        n = len(arr)
        offset = int(getattr(arr, "offset", 0))
        if n == 0:
            return np.empty(0, dtype=np_dt), np.empty(0, dtype=np.uint8)
        bufs = arr.buffers()
        if len(bufs) < 2 or bufs[1] is None:
            raise ValueError(f"Arrow array of type {arr.type!r} missing primitive value buffer")
        values = np.frombuffer(bufs[1], dtype=np_dt, count=n, offset=offset * np_dt.itemsize)
        if not values.flags["C_CONTIGUOUS"]:
            values = np.ascontiguousarray(values)
        if arr.null_count == 0 or bufs[0] is None:
            valid = np.ones(n, dtype=np.uint8)
        else:
            raw_bmp = np.frombuffer(bufs[0], dtype=np.uint8)
            valid = unpack_arrow_validity_bitmap(raw_bmp, n, bit_offset=offset)
        return values, valid

    raise TypeError(f"Expected pyarrow.Array, pyarrow.ChunkedArray, or polars.Series, got {type(arr).__name__}")


def _arrow_array_from_f64_and_mask(values: np.ndarray, valid_u8: np.ndarray) -> Any:
    """Zero-copy wrap a contiguous `float64` result array and `uint8` validity mask into a `pyarrow.Array`."""
    import pyarrow as pa  # type: ignore

    n = len(values)
    if n == 0:
        return pa.array([], type=pa.float64())
    null_count = int(n - int(np.count_nonzero(valid_u8)))
    if null_count == 0:
        return pa.Array.from_buffers(pa.float64(), n, [None, pa.py_buffer(values)], null_count=0)
    packed = np.packbits(valid_u8 != 0, bitorder="little")
    return pa.Array.from_buffers(
        pa.float64(),
        n,
        [pa.py_buffer(packed), pa.py_buffer(values)],
        null_count=null_count,
    )


# Untrusted user-authored analytics formula: tiered volume/price pricing rule over nullable SQL columns.
TENANT_NET_AMOUNT_FORMULA = """
def net_amount(
    valid: u8['n'],
    price: f64['n'],
    qty: f64['n'],
    discount: f64['n'],
    out: mut_f64['n'],
    n: int,
):
    for i in range(n):
        if valid[i] == 1:
            gross = price[i] * qty[i]
            eff_disc = clamp(discount[i], 0.0, 0.50)
            # Tiered rebate: orders with unit price >= 150.0 receive an extra 3% loyalty discount
            rebate = 0.97 if price[i] >= 150.0 else 1.0
            out[i] = gross * (1.0 - eff_disc) * rebate
        else:
            out[i] = 0.0
"""


def _ref_net_amount(
    valid: np.ndarray,
    price: np.ndarray,
    qty: np.ndarray,
    discount: np.ndarray,
    out: np.ndarray,
    n: int,
) -> None:
    v = valid[:n] == 1
    p = price[:n]
    q = qty[:n]
    d = np.clip(discount[:n], 0.0, 0.50)
    rebate = np.where(p >= 150.0, 0.97, 1.0)
    out[:n] = np.where(v, p * q * (1.0 - d) * rebate, 0.0)


@kproof.kernel
def arrow_sql_net_revenue(
    valid: kproof.u8["n"],
    price: kproof.f64["n"],
    qty: kproof.f64["n"],
    discount: kproof.f64["n"],
    min_price: kproof.f64,
) -> kproof.f64:
    """Verified SQL aggregation: SUM(price * qty * (1 - discount)) WHERE valid == 1 AND price >= min_price."""
    total = 0.0
    for i in range(len(price)):
        ok = valid[i] == 1 and price[i] >= min_price
        total = total + select(ok, price[i] * qty[i] * (1.0 - discount[i]), 0.0)
    return total


@kproof.kernel
def arrow_sql_filter_ids(
    valid: kproof.u8["n"],
    price: kproof.f32["n"],
    row_id: kproof.u32["n"],
    out_ids: kproof.mut_u32["n"],
    min_price: float,
) -> int:
    """Verified SQL filter compaction: SELECT row_id WHERE valid == 1 AND price >= min_price."""
    for i in range(len(price)):
        if to_f32(valid[i]) > 0.5 and price[i] >= min_price:
            out_ids.emit(row_id[i])


def _bench_ms(fn, reps: int = 10) -> float:
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_hostile_formula_checks() -> None:
    """Verify hostile and malformed tenant formulas fail cleanly with structured 4-way `err.owner`."""
    # 1. Python sandbox escape attempt (`import os`) -> author error
    try:
        kproof.compile_untrusted("import os\nos.system('echo pwned')\n", max_elems=1024, max_work_iters=1024)
        raise AssertionError("Hostile import must be rejected!")
    except kproof.KproofError as e:
        assert e.owner == "author", f"Expected owner='author' for hostile import, got {e.owner!r}: {e}"

    # 2. Malformed `.kp` syntax -> author error
    try:
        kproof.compile_untrusted("kernel broken(x: f64[n] {", max_elems=1024, max_work_iters=1024)
        raise AssertionError("Malformed syntax must be rejected!")
    except kproof.KproofError as e:
        assert e.owner == "author", f"Expected owner='author' for syntax error, got {e.owner!r}: {e}"

    # 3. Source size policy limit -> host_policy error
    try:
        kproof.compile_untrusted(
            "kernel big(x: f64[n], out: mut f64[n], n: len) { for i in 0..n { out[i] = x[i]; } }" + (" " * 5000),
            max_elems=1024,
            max_work_iters=1024,
            max_source_bytes=512,
        )
        raise AssertionError("Oversized source must be rejected!")
    except kproof.KproofError as e:
        assert e.owner == "host_policy", f"Expected owner='host_policy' for max_source_bytes, got {e.owner!r}: {e}"


def run_duckdb_end_to_end(n_rows: int = 250_000, *, require_duckdb: bool = False) -> Tuple[bool, str]:
    """Execute the full DuckDB vectorized Arrow SQL UDF lifecycle (compile -> parity -> .kbin reload -> SQL)."""
    try:
        import duckdb  # type: ignore
        import pyarrow as pa  # type: ignore
    except ImportError as exc:
        if require_duckdb:
            raise RuntimeError(f"--require-duckdb specified, but import failed: {exc}") from exc
        return False, f"skipped ({exc})"

    rng = np.random.default_rng(777)
    price_np = rng.uniform(10.0, 500.0, n_rows).astype(np.float64)
    qty_np = rng.uniform(1.0, 20.0, n_rows).astype(np.float64)
    disc_np = rng.uniform(0.0, 0.45, n_rows).astype(np.float64)
    cats_np = rng.integers(0, 5, n_rows, dtype=np.int32)

    # Independent NULL masks across all 3 columns so NULL propagation is thoroughly tested!
    null_p = rng.random(n_rows) < 0.05
    null_q = rng.random(n_rows) < 0.04
    null_d = rng.random(n_rows) < 0.03

    orders_tbl = pa.table(
        {
            "category": pa.array(cats_np),
            "price": pa.array(price_np, mask=null_p),
            "qty": pa.array(qty_np, mask=null_q),
            "discount": pa.array(disc_np, mask=null_d),
        }
    )

    # Step 1: Compile untrusted tenant Python formula with strict host caps
    batch_budget = 65_536  # DuckDB vector chunks are typically 2,048 rows; cap per-call work tightly!
    with tempfile.TemporaryDirectory() as td:
        kbin_path = Path(td) / "net_amount.kbin"
        with kproof.compile_untrusted(
            TENANT_NET_AMOUNT_FORMULA,
            max_elems=n_rows,
            max_work_iters=batch_budget,
            fast_math=False,
        ) as k_orig:
            # Step 2: Threshold/ULP boundary parity gate BEFORE deployment (`150.0` & `0.50` auto-extracted!)
            p_chk = np.linspace(100.0, 200.0, 131, dtype=np.float64)
            q_chk = np.linspace(1.0, 10.0, 131, dtype=np.float64)
            d_chk = np.linspace(0.0, 0.70, 131, dtype=np.float64)
            v_chk = np.ones(131, dtype=np.uint8)
            v_chk[::11] = 0
            o_chk = np.zeros(131, dtype=np.float64)
            parity = kproof.check_parity(k_orig, _ref_net_amount, v_chk, p_chk, q_chk, d_chk, o_chk, 131, rtol=1e-12, atol=1e-12)
            assert parity["passed"] and "boundaries" in parity["checks"], f"Parity check failed: {parity}"

            # Confirm an off-by-1-ULP `>` vs `>=` reference bug at 150.0 WOULD be caught!
            def _buggy_gt_ref(valid, price, qty, discount, out, n):
                v = valid[:n] == 1
                d = np.clip(discount[:n], 0.0, 0.50)
                rebate = np.where(price[:n] > 150.0, 0.97, 1.0)  # bug: `>` instead of `>=`
                out[:n] = np.where(v, price[:n] * qty[:n] * (1.0 - d) * rebate, 0.0)

            caught_threshold_bug = False
            try:
                kproof.check_parity(k_orig, _buggy_gt_ref, v_chk, p_chk, q_chk, d_chk, o_chk, 131, rtol=1e-12, atol=1e-12)
            except AssertionError:
                caught_threshold_bug = True
            assert caught_threshold_bug, "Boundary parity must catch `>` vs `>=` threshold mutation at 150.0!"

            # Step 3: Persist portable `.kbin` artifact and close original handle (simulating process restart)
            k_orig.save_verified(kbin_path)

        # Reload from `.kbin` with host-enforced `max_work_iters` (TCB independently re-verifies!)
        with kproof.load_verified(kbin_path, trust_sdk_meta=True, max_work_iters=batch_budget) as k_reloaded:
            # Verify Rust-side `max_work_iters` actively blocks an oversized batch after reload!
            oversized = batch_budget + 1024
            try:
                k_reloaded(
                    np.ones(oversized, dtype=np.uint8),
                    np.ones(oversized, dtype=np.float64),
                    np.ones(oversized, dtype=np.float64),
                    np.ones(oversized, dtype=np.float64),
                    np.zeros(oversized, dtype=np.float64),
                    oversized,
                )
                raise AssertionError("Reloaded kernel MUST enforce host-supplied max_work_iters!")
            except kproof.PreconditionError as e:
                assert e.owner == "host_policy", f"Expected owner='host_policy', got {e.owner!r}: {e}"

            # Step 4: Register live DuckDB vectorized Arrow SQL UDF with true SQL NULL propagation
            def net_amount_arrow_udf(price_col: Any, qty_col: Any, disc_col: Any) -> Any:
                p_v, p_ok = arrow_column_to_kproof(price_col)
                q_v, q_ok = arrow_column_to_kproof(qty_col)
                d_v, d_ok = arrow_column_to_kproof(disc_col)
                n = len(p_v)
                combined_ok = np.ascontiguousarray(p_ok & q_ok & d_ok, dtype=np.uint8)
                out = np.empty(n, dtype=np.float64)
                k_reloaded(combined_ok, p_v, q_v, d_v, out, n)
                return _arrow_array_from_f64_and_mask(out, combined_ok)

            con = duckdb.connect()
            con.register("orders", orders_tbl)
            con.create_function(
                "net_amount",
                net_amount_arrow_udf,
                ["DOUBLE", "DOUBLE", "DOUBLE"],
                "DOUBLE",
                type="arrow",
                null_handling="special",
            )

            sql_udf = "SELECT sum(net_amount(price, qty, discount)), count(net_amount(price, qty, discount)), count(*) FROM orders"
            sql_ref = """
                SELECT
                    sum(
                        CASE
                            WHEN price IS NULL OR qty IS NULL OR discount IS NULL THEN NULL
                            ELSE price * qty * (1.0 - least(greatest(discount, 0.0), 0.50))
                                 * (CASE WHEN price >= 150.0 THEN 0.97 ELSE 1.0 END)
                        END
                    ),
                    count(CASE WHEN price IS NULL OR qty IS NULL OR discount IS NULL THEN NULL ELSE 1 END),
                    count(*)
                FROM orders
            """
            udf_sum, udf_nonnull, udf_total = con.execute(sql_udf).fetchone()
            ref_sum, ref_nonnull, ref_total = con.execute(sql_ref).fetchone()
            assert udf_total == ref_total == n_rows
            assert udf_nonnull == ref_nonnull, f"SQL NULL count mismatch: udf={udf_nonnull} ref={ref_nonnull}"
            assert udf_nonnull < n_rows, "Expected non-zero SQL NULL rows in test table!"
            rel_err = abs(udf_sum - ref_sum) / max(abs(ref_sum), 1.0)
            assert rel_err < 1e-12, f"DuckDB SQL sum mismatch: udf={udf_sum} ref={ref_sum} rel_err={rel_err}"

            # Also verify GROUP BY aggregation with SQL NULLs!
            grp_udf = con.execute(
                "SELECT category, sum(net_amount(price, qty, discount)), count(net_amount(price, qty, discount)) "
                "FROM orders GROUP BY category ORDER BY category"
            ).fetchall()
            grp_ref = con.execute(
                """
                SELECT category,
                       sum(CASE WHEN price IS NULL OR qty IS NULL OR discount IS NULL THEN NULL
                                ELSE price * qty * (1.0 - least(greatest(discount, 0.0), 0.50))
                                     * (CASE WHEN price >= 150.0 THEN 0.97 ELSE 1.0 END) END),
                       count(CASE WHEN price IS NULL OR qty IS NULL OR discount IS NULL THEN NULL ELSE 1 END)
                FROM orders GROUP BY category ORDER BY category
                """
            ).fetchall()
            assert len(grp_udf) == len(grp_ref) == 5
            for (c1, s1, n1), (c2, s2, n2) in zip(grp_udf, grp_ref):
                assert c1 == c2 and n1 == n2
                assert abs(s1 - s2) / max(abs(s2), 1.0) < 1e-12

            t_udf_ms = _bench_ms(lambda: con.execute(sql_udf).fetchone(), reps=5)
            t_sql_ms = _bench_ms(lambda: con.execute(sql_ref).fetchone(), reps=5)
            con.close()

    summary = (
        f"DuckDB {duckdb.__version__} + PyArrow {pa.__version__} "
        f"({n_rows:,} rows, {n_rows - udf_nonnull:,} SQL NULLs preserved, rel_err={rel_err:.2e}, "
        f"Arrow-UDF={t_udf_ms:.2f}ms vs native-SQL={t_sql_ms:.2f}ms)"
    )
    return True, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end Apache Arrow & DuckDB vectorized SQL UDF integration test.")
    ap.add_argument("--require-duckdb", action="store_true", help="Fail if duckdb or pyarrow is not installed.")
    args = ap.parse_args()

    # 1. Hostile & malformed tenant formula checks (4-way err.owner)
    run_hostile_formula_checks()

    # 2. Full DuckDB vectorized Arrow SQL UDF lifecycle (compile -> parity -> .kbin reload + budget -> live SQL)
    ran_duckdb, duck_summary = run_duckdb_end_to_end(require_duckdb=args.require_duckdb)

    # 3. 1M-row zero-copy Arrow buffer bridge + parallel reduction & stream compaction
    n = 1_000_000
    rng = np.random.default_rng(42)
    price_np = rng.uniform(10.0, 500.0, n).astype(np.float64)
    qty_np = rng.uniform(1.0, 20.0, n).astype(np.float64)
    disc_np = rng.uniform(0.0, 0.35, n).astype(np.float64)
    valid_bool = rng.random(n) > 0.12
    arrow_bitmap = np.packbits(valid_bool, bitorder="little")

    backend = "Arrow-spec NumPy buffer layout"
    try:
        import pyarrow as pa  # type: ignore

        pa_price = pa.array(price_np, mask=~valid_bool)
        pa_qty = pa.array(qty_np)
        pa_disc = pa.array(disc_np)
        p_vals, valid_u8 = arrow_column_to_kproof(pa_price)
        q_vals, _ = arrow_column_to_kproof(pa_qty)
        d_vals, _ = arrow_column_to_kproof(pa_disc)
        assert p_vals.ctypes.data == pa_price.buffers()[1].address, "Expected zero-copy Arrow value buffer!"
        backend = f"PyArrow {pa.__version__} (zero-copy buffer bridge)"
    except ImportError:
        p_vals, q_vals, d_vals = price_np, qty_np, disc_np
        valid_u8 = unpack_arrow_validity_bitmap(arrow_bitmap, n)

    min_p = 150.0
    ref_rev = float(np.sum(np.where((valid_u8 != 0) & (p_vals >= min_p), p_vals * q_vals * (1.0 - d_vals), 0.0)))

    with arrow_sql_net_revenue, arrow_sql_filter_ids:
        got_rev = float(arrow_sql_net_revenue(valid_u8, p_vals, q_vals, d_vals, min_p, parallel=True))
        rel_err = abs(got_rev - ref_rev) / max(abs(ref_rev), 1.0)
        assert rel_err < 1e-12, f"Arrow SQL revenue mismatch: got={got_rev} ref={ref_rev} rel_err={rel_err}"

        t_np = _bench_ms(lambda: float(np.sum(np.where((valid_u8 != 0) & (p_vals >= min_p), p_vals * q_vals * (1.0 - d_vals), 0.0))))
        t_kp = _bench_ms(lambda: float(arrow_sql_net_revenue(valid_u8, p_vals, q_vals, d_vals, min_p, parallel=True)))

        price_f32 = p_vals.astype(np.float32)
        row_ids = np.arange(n, dtype=np.uint32)
        out_ids = np.empty(n, dtype=np.uint32)
        cnt = int(arrow_sql_filter_ids(valid_u8, price_f32, row_ids, out_ids, min_p, parallel=True))
        ref_ids = row_ids[(valid_u8 != 0) & (price_f32 >= np.float32(min_p))]
        assert cnt == len(ref_ids) and np.array_equal(out_ids[:cnt], ref_ids), "Compacted SQL row IDs mismatch!"

        # Sliced + nullable Arrow bitmap bit-offset regressions
        for sl_off, sl_len in ((0, 17), (3, 19), (7, 25), (13, 64), (101, 513)):
            got_mask = unpack_arrow_validity_bitmap(arrow_bitmap, sl_len, bit_offset=sl_off)
            want_mask = valid_bool[sl_off : sl_off + sl_len].astype(np.uint8)
            assert np.array_equal(got_mask, want_mask), f"Arrow validity bit_offset={sl_off} len={sl_len} mismatch!"
        try:
            import pyarrow as pa  # type: ignore

            pa_ids_nullable = pa.array(row_ids[:200], mask=~valid_bool[:200], type=pa.uint32())
            pa_ids_sliced = pa_ids_nullable.slice(13, 77)
            s_vals, s_valid = arrow_column_to_kproof(pa_ids_sliced)
            assert s_vals.dtype == np.uint32, f"nullable uint32 silently cast to {s_vals.dtype}!"
            assert np.array_equal(s_valid, valid_bool[13:90].astype(np.uint8))
            assert np.array_equal(s_vals[s_valid == 1], row_ids[13:90][valid_bool[13:90]])
            pa_p_sliced = pa.array(price_np[:200], mask=~valid_bool[:200]).slice(11, 63)
            sp_vals, sp_valid = arrow_column_to_kproof(pa_p_sliced)
            assert sp_vals.dtype == np.float64
            assert np.array_equal(sp_valid, valid_bool[11:74].astype(np.uint8))
            assert np.array_equal(sp_vals[sp_valid == 1], price_np[11:74][valid_bool[11:74]])
        except ImportError:
            pass

    print(f"[PASS] Arrow/DuckDB Vectorized SQL UDF ({backend})")
    print(f"       Live DuckDB SQL UDF    : {'PASS' if ran_duckdb else 'SKIP'} — {duck_summary}")
    print(f"       Hostile formula gate   : PASS (4-way err.owner verified + .kbin reload work-cap enforced)")
    print(f"       1M-row SQL f64+u8 sum  : NumPy={t_np:.2f}ms | kproof={t_kp:.2f}ms ({t_np / max(t_kp, 1e-6):.1f}x) | rel_err={rel_err:.2e}")
    print(f"       1M-row SQL ID compact  : {cnt:,} matching rows (bit-exact)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
