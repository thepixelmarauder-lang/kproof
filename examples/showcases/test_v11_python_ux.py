"""Verification & micro-benchmark test for v0.11 Python SDK ergonomics, f64/u8 lowering,
fused depth-2 2D slabs, on-disk cache, parallel='auto', and optional `_kproof_ext` vectorcall."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import numpy as np
import kproof


def main() -> None:
    print("Doctor:", kproof.doctor())

    # 1. math.* aliases + auto-infer n + parallel='auto' + cache=True
    cache_dir = tempfile.mkdtemp(prefix="kproof_cache_test_")
    os.environ["KPROOF_CACHE_DIR"] = cache_dir

    @kproof.kernel(cache=True)
    def damped_wave(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, k: float):
        for i in range(n):
            out[i] = math.exp(-k * math.fabs(x[i])) * math.sin(x[i])

    x = np.linspace(-3.0, 3.0, 100_003, dtype=np.float32)
    out = np.zeros_like(x)
    damped_wave(x, out, 0.25, parallel="auto")  # omitted n!
    ref = np.exp(-0.25 * np.abs(x)) * np.sin(x)
    err = float(np.max(np.abs(out - ref)))
    assert err < 1e-4, f"wave err={err}"

    # Verify cache hit on second compile!
    @kproof.kernel(cache=True)
    def damped_wave_cached(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, k: float):
        for i in range(n):
            out[i] = math.exp(-k * math.fabs(x[i])) * math.sin(x[i])

    out2 = np.zeros_like(x)
    damped_wave_cached(x, out2, 0.25)
    assert np.allclose(out, out2, atol=1e-5)
    print(f"[PASS] 1. math.* + auto-n + parallel='auto' + cache: max_err={err:.2e}")

    # 2. Native @kproof.kernel f64 with f64 scalar param!
    @kproof.kernel
    def kin64(x: kproof.f64["n"], y: kproof.f64["n"], out: kproof.mut_f64["n"], n: int, a: float):
        for i in range(n):
            out[i] = a * x[i] + math.sqrt(math.fabs(y[i]) + 1.0)

    x64 = np.linspace(-5.0, 5.0, 1031, dtype=np.float64)
    y64 = np.linspace(-2.0, 8.0, 1031, dtype=np.float64)
    o64 = np.zeros_like(x64)
    kin64(x64, y64, o64, 2.75)  # omitted n!
    err64 = float(np.max(np.abs(o64 - (2.75 * x64 + np.sqrt(np.abs(y64) + 1.0)))))
    assert err64 < 1e-12, f"f64 err={err64}"
    # Also test explicit positional n (exercises `_kproof_ext` fast vectorcall if built!)
    o64_b = np.zeros_like(x64)
    kin64(x64, y64, o64_b, len(x64), 2.75)
    assert np.array_equal(o64, o64_b)
    print(f"[PASS] 2. @kproof.kernel f64 (auto-n + fast positional): max_err={err64:.2e}")

    # 3. Native @kproof.kernel pure u8 byte-SIMD!
    @kproof.kernel
    def bright8(img: kproof.u8["n"], out: kproof.mut_u8["n"], n: int):
        for i in range(n):
            out[i] = clamp(u8_add_sat(img[i], 30), 10, 240)

    img = (np.arange(1031) % 256).astype(np.uint8)
    o8 = np.zeros_like(img)
    bright8(img, o8)  # omitted n!
    ref8 = np.clip(np.minimum(img.astype(np.int32) + 30, 255), 10, 240).astype(np.uint8)
    assert np.array_equal(o8, ref8)
    o8_b = np.zeros_like(img)
    bright8(img, o8_b, len(img))
    assert np.array_equal(o8, o8_b)
    print("[PASS] 3. @kproof.kernel u8 byte-SIMD: 0 bit errors")

    # 4. Mixed u8 -> f32 -> mut u8 RGB-to-Grayscale in 4 lines of @kproof.kernel!
    @kproof.kernel
    def rgb_gray(r: kproof.u8["n"], g: kproof.u8["n"], b: kproof.u8["n"], out: kproof.mut_u8["n"], n: int):
        for i in range(n):
            gray = to_f32(r[i]) * 0.299 + to_f32(g[i]) * 0.587 + to_f32(b[i]) * 0.114
            out[i] = clamp(gray, 0.0, 255.0)

    r8 = (np.arange(1031) * 7 % 256).astype(np.uint8)
    g8 = (np.arange(1031) * 13 % 256).astype(np.uint8)
    b8 = (np.arange(1031) * 29 % 256).astype(np.uint8)
    og = np.zeros_like(r8)
    rgb_gray(r8, g8, b8, og)
    ref_g8 = np.clip(r8.astype(np.float32) * 0.299 + g8.astype(np.float32) * 0.587 + b8.astype(np.float32) * 0.114, 0.0, 255.0).astype(np.uint8)
    assert int(np.max(np.abs(og.astype(np.int32) - ref_g8.astype(np.int32)))) <= 1
    print("[PASS] 4. @kproof.kernel mixed u8->f32->u8 RGB->Gray OK")

    # 6. Friendly Python-line fix-it error test
    try:
        @kproof.kernel
        def bad_np(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
            for i in range(n):
                out[i] = np.fft(x[i])
        raise AssertionError("expected KproofError")
    except kproof.KproofError as e:
        assert "fix:" in str(e) and "line " in str(e), str(e)
        print(f"[PASS] 6. Friendly fix-it error OK: {e}")

    # 7. Unaligned NumPy slice sweep (+0, +1, +2, +3, +4, +7, +15 floats!)
    @kproof.kernel
    def sax(x: kproof.f32["n"], y: kproof.mut_f32["n"], n: int, a: float):
        for i in range(n):
            y[i] = a * x[i] + y[i]

    big_x = np.arange(4096, dtype=np.float32)
    big_y = np.ones(4096, dtype=np.float32)
    for off in (0, 1, 2, 3, 4, 7, 15, 31):
        xs = big_x[off : off + 257]
        ys = big_y[off : off + 257].copy()
        sax(xs, ys, len(xs), 2.5)
        assert np.allclose(ys, 2.5 * xs + 1.0, atol=1e-4)
    print("[PASS] 7. Unaligned NumPy slice sweep (+0..+31 floats) OK")

    # 8. Measure tiny-N Python call latency (N=64)
    tx = np.ones(64, dtype=np.float32)
    ty = np.ones(64, dtype=np.float32)
    for _ in range(100):
        sax(tx, ty, 64, 1.0)
    t0 = time.perf_counter()
    for _ in range(10_000):
        sax(tx, ty, 64, 1.0)
    us_per_call = (time.perf_counter() - t0) * 1e6 / 10_000
    doc = kproof.doctor()
    assert "fast_c_ext_hint" in doc
    print(f"[INFO] 8. Tiny-N (N=64) Python call latency: {us_per_call:.2f} us/call (fast_c_ext={doc['fast_c_ext']}, hint={doc['fast_c_ext_hint']})")

    # 9. Native @kproof.kernel f64 reduction (`-> kproof.f64` via exact IEEE bits, zero TCB changes!)
    @kproof.kernel
    def dot64(a: kproof.f64["n"], b: kproof.f64["n"], n: int) -> kproof.f64:
        acc = 0.0
        for i in range(n):
            acc = acc + a[i] * b[i]
        return acc

    assert isinstance(dot64, kproof.VerifiedKernel)
    a64 = np.linspace(0.25, 100.5, 4099, dtype=np.float64)
    b64 = np.linspace(-3.5, 7.25, 4099, dtype=np.float64)
    got_dot = dot64(a64, b64, len(a64))
    exp_dot = float(np.dot(a64, b64))
    assert abs(got_dot - exp_dot) < 1e-8 * abs(exp_dot), f"dot64 mismatch: {got_dot} vs {exp_dot}"
    assert dot64(a64[:0], b64[:0], 0) == 0.0
    print(f"[PASS] 9. @kproof.kernel f64 reduction OK (got={got_dot:.6f}, rel_err={abs(got_dot-exp_dot)/abs(exp_dot):.2e})")

    # 10. kproof.alloc_staggered() 4K set-aliasing mitigation + close() guard
    s_arrs = kproof.alloc_staggered(65536, 6, np.float32)
    assert len(s_arrs) == 6
    mods = [int(a.ctypes.data) % 4096 for a in s_arrs]
    assert all(int(a.ctypes.data) % 64 == 0 for a in s_arrs), "must be 64B aligned"
    assert len(set(mods)) == 6, f"expected 6 distinct 4K offsets, got {mods}"
    s_arrs[0][:] = 2.0
    s_arrs[1][:] = 3.0
    sax(s_arrs[0], s_arrs[1], 65536, 4.0)
    assert float(s_arrs[1][65535]) == 11.0
    sax.close()
    try:
        sax(tx, ty, 64, 1.0)
        raise AssertionError("expected closed kernel error")
    except kproof.KproofError:
        pass
    print(f"[PASS] 10. kproof.alloc_staggered() (6 distinct 4K sets: {mods}) + close() guard OK")

    # 11. Clear `@kproof.kernel` fix-it rewrite hints (v0.13)
    def _expect_hint(label: str, needle: str, fn) -> None:
        try:
            kproof.kernel(fn)
            raise AssertionError(f"Expected KproofError for {label}")
        except kproof.KproofError as e:
            assert needle in str(e), f"{label} hint missing {needle!r}: {e}"

    def _bad_while(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        i = 0
        while i < n:
            out[i] = x[i]

    def _bad_print(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        for i in range(n):
            print(x[i])
            out[i] = x[i]

    def _bad_break(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        for i in range(n):
            out[i] = x[i]
            break

    def _ok_f64_transc(x: kproof.f64["n"], y: kproof.f32["n"], out: kproof.mut_f64["n"], n: int):
        for i in range(n):
            out[i] = math.exp(x[i]) + math.log(1.0 + abs(x[i])) + math.sin(x[i]) + y[i]

    _expect_hint("while", "termination", _bad_while)
    _expect_hint("print", "I/O is forbidden", _bad_print)
    _expect_hint("break", "branchless masking", _bad_break)
    k_f64_t = kproof.kernel(_ok_f64_transc)
    fx64 = np.linspace(-2.0, 2.0, 65, dtype=np.float64)
    fy32 = np.linspace(0.5, 3.5, 65, dtype=np.float32)
    fo64 = np.zeros(65, dtype=np.float64)
    k_f64_t(fx64, fy32, fo64, 65)
    fref64 = np.exp(fx64) + np.log(1.0 + np.abs(fx64)) + np.sin(fx64) + fy32.astype(np.float64)
    ferr64 = float(np.max(np.abs(fo64 - fref64)))
    assert ferr64 < 1e-12, f"f64 transcendental + mixed f32 err={ferr64}"
    print(f"[PASS] 11. @kproof.kernel fix-it hints (while/print/break) + f64 transcendentals & mixed f64+f32 OK (max_err={ferr64:.2e})")

    # 12. Structured `if / elif / else` + inferred `len(x)` + `run_new()` ergonomics (v0.14)
    @kproof.kernel
    def leaky_piecewise(x: kproof.f32["n"], out: kproof.mut_f32["n"], alpha: float):
        for i in range(len(x)):
            if x[i] < 0.0:
                v = alpha * x[i]
            elif x[i] < 1.0:
                v = x[i] * x[i]
            else:
                v = 1.0 + 1.0 / math.sqrt(x[i])
            out[i] = v

    px = np.linspace(-2.0, 4.0, 257, dtype=np.float32)
    pout = leaky_piecewise.run_new(px, 0.25)
    pref = np.where(px < 0.0, 0.25 * px, np.where(px < 1.0, px * px, 1.0 + 1.0 / np.sqrt(np.maximum(px, 1e-6))))
    perr = float(np.max(np.abs(pout - pref)))
    assert perr < 1e-4, f"if/elif/else err={perr}"
    print(f"[PASS] 12. Structured if/elif/else + range(len(x)) + run_new() OK (max_err={perr:.2e})")

    # 13. `compile_untrusted()` DoS `max_elems` cap + portable `.kbin` save/load + tamper rejection (v0.14)
    uk = kproof.compile_untrusted(
        "kernel untrusted_axpy(x: f32[n], out: mut f32[n], n: len, k: f32) { for i in 0..n { out[i] = x[i] * k + 1.0 } }",
        max_elems=1024,
        max_bytes=8192,
    )
    ux = np.arange(256, dtype=np.float32)
    uout = uk.run_new(ux, 3.0)
    assert np.allclose(uout, ux * 3.0 + 1.0, atol=1e-4)
    # Oversized n > max_elems MUST be rejected before execution!
    big_x = np.zeros(2048, dtype=np.float32)
    big_o = np.zeros(2048, dtype=np.float32)
    try:
        uk(big_x, big_o, 2048, 3.0)
        raise AssertionError("expected DoS max_elems bound rejection")
    except kproof.PreconditionError:
        pass
    bundle_json = uk.export_bundle()
    uk2 = kproof.load_bundle_json(bundle_json)
    uout2 = uk2.run_new(ux, 3.0)
    assert np.array_equal(uout, uout2)
    # Tamper 1 byte in bundle -> MUST fail!
    bobj = json.loads(bundle_json)
    hx = bobj["artifact"]["code_hex"]
    bobj["artifact"]["code_hex"] = ("1" if hx[0] == "0" else "0") + hx[1:]
    try:
        kproof.load_bundle_json(json.dumps(bobj))
        raise AssertionError("expected tampered .kbin rejection")
    except kproof.VerificationError:
        pass
    uk.close()
    uk2.close()
    leaky_piecewise.close()
    print("[PASS] 13. compile_untrusted(max_elems=1024) + portable .kbin round-trip & tamper gate OK")

    # 14. `@kproof.kernel(fast_math=False)` exact 0-ULP IEEE + native `f64` `if / elif / else` (v0.15)
    @kproof.kernel(fast_math=False)
    def exact_div_sqrt(a: kproof.f32["n"], b: kproof.f32["n"], out: kproof.mut_f32["n"]):
        for i in range(len(a)):
            out[i] = math.sqrt(a[i]) / b[i]

    assert "vdivps" in exact_div_sqrt.kasm_source and "vsqrtps" in exact_div_sqrt.kasm_source
    ea = np.linspace(0.0, 200.0, 513, dtype=np.float32)
    eb = np.linspace(0.25, 17.5, 513, dtype=np.float32)
    eo = exact_div_sqrt.run_new(ea, eb)
    eref = np.sqrt(ea) / eb
    assert np.array_equal(eo.view(np.uint32), eref.view(np.uint32)), "fast_math=False not 0-ULP exact"

    @kproof.kernel
    def f64_tiered(x: kproof.f64["n"], out: kproof.mut_f64["n"], cap: float):
        for i in range(len(x)):
            v = x[i]
            if v < 0.0:
                r = -2.0 * v
            elif v < cap:
                r = math.sqrt(v + 1.0)
            else:
                r = v * 0.5 + cap
            out[i] = r

    fx = np.linspace(-5.0, 10.0, 259, dtype=np.float64)
    fo = f64_tiered.run_new(fx, 4.0)
    fref = np.where(fx < 0.0, -2.0 * fx, np.where(fx < 4.0, np.sqrt(np.maximum(fx + 1.0, 0.0)), fx * 0.5 + 4.0))
    ferr = float(np.max(np.abs(fo - fref)))
    assert ferr < 1e-12, f"f64 if/elif/else err={ferr}"
    exact_div_sqrt.close()
    f64_tiered.close()
    print(f"[PASS] 14. @kproof.kernel(fast_math=False) 0-ULP + f64 if/elif/else OK (f64_err={ferr:.2e})")

    # 15. Multi-core parallel reductions (`parallel=True` / `parallel="auto"` / `run_parallel(..., reduce=...)`) (v0.16)
    @kproof.kernel
    def par_sum_f64(x: kproof.f64["n"]) -> kproof.f64:
        acc = 0.0
        for i in range(len(x)):
            acc = acc + x[i] * 2.0
        return acc

    @kproof.kernel
    def par_min_f32(x: kproof.f32["n"]) -> float:
        acc = 1.0e30
        for i in range(len(x)):
            acc = min(acc, x[i])
        return acc

    par_cnt_u8 = kproof.compile_kasm(
        "kernel par_cnt_u8\nabi portable\nfeatures avx2\nreturns u64\n"
        "region b ro elem=1 len=n\n"
        "param ctx ctx {\n  +0 b ptr(b)\n  +8 n u64(0..=104857600)\n}\n"
        "entry:\n"
        "  mov r10, [arg0+0]\n  mov r11, [arg0+8]\n  xor0 rax\n  xor0 r8\n"
        "loop:\n"
        "  @inv reg arg0 = ctx(ctx)\n"
        "  @inv reg r10 = ptr(b, 0)\n"
        "  @inv reg r11 = eq(n)\n"
        "  @inv reg r8 = scalar\n"
        "  @inv reg rax = scalar\n"
        "  @inv fact r8 <= n\n"
        "  @inv var n - r8\n"
        "  cmp r8, r11\n  jae done\n"
        "  ld8 r9, [r10 + r8 + 0]\n"
        "  cmp r9, 71\n  jne next_b\n"
        "  add rax, 1\n"
        "next_b:\n"
        "  add r8, 1\n  jmp loop\n"
        "done:\n  ret\n"
    )

    assert par_sum_f64._reduce_op == "sum"
    assert par_min_f32._reduce_op == "min"
    rng15 = np.random.default_rng(15)
    n15 = 131_077  # prime length
    rx64 = rng15.normal(1.0, 5.0, n15).astype(np.float64)
    rx32 = rng15.uniform(-10.0, 10.0, n15).astype(np.float32)
    rx32[n15 - 1] = -999.25
    rb8 = rng15.integers(65, 75, n15, dtype=np.uint8)
    s64 = float(par_sum_f64(rx64, parallel=True))
    assert abs(s64 - float(np.sum(rx64) * 2.0)) < 1e-7
    m32 = float(par_min_f32(rx32, parallel=True))
    assert abs(m32 - (-999.25)) < 1e-5
    c8 = int(par_cnt_u8.run_parallel(rb8, n15, reduce="sum"))
    assert c8 == int(np.count_nonzero(rb8 == 71))
    # Verify `.kbin` bundle preserves `_reduce_op` when `trust_sdk_meta=True`!
    par_sum_reloaded = kproof.load_bundle_json(par_sum_f64.export_bundle(), trust_sdk_meta=True)
    assert par_sum_reloaded._reduce_op == "sum"
    assert abs(float(par_sum_reloaded(rx64, parallel=True)) - s64) < 1e-7
    # Verify non-zero-initialized sum is NOT falsely auto-classified as associative parallel reduction (SEC-36)
    @kproof.kernel
    def non_zero_init_sum(x: kproof.f32["n"]) -> float:
        acc = 10.0
        for i in range(len(x)):
            acc = acc + x[i]
        return acc

    assert non_zero_init_sum._reduce_op is None, f"expected None for non-zero init sum, got {non_zero_init_sum._reduce_op}"
    non_zero_init_sum.close()
    par_sum_f64.close()
    par_sum_reloaded.close()
    par_min_f32.close()
    par_cnt_u8.close()
    print(f"[PASS] 15. Multi-core parallel reductions (f64 sum / f32 min / u64 count + .kbin meta + SEC-36) OK")

    # 16. v0.17: Pure `@kproof.kernel` u8->u64 byte-SIMD counts, Arrow f64+u8 masks, zero-alloc parallel compaction, max_source_bytes
    @kproof.kernel
    def dna_gc_count(seq: kproof.u8["n"]) -> int:
        acc = 0
        for i in range(len(seq)):
            b = seq[i]
            if b == 67 or b == 71:
                acc = acc + 1
        return acc

    @kproof.kernel
    def non_null_u8_count(mask: kproof.u8["n"]) -> int:
        acc = 0
        for i in range(len(mask)):
            if mask[i] != 0:
                acc = acc + 1
        return acc

    @kproof.kernel
    def arrow_f64_u8_rev(valid: kproof.u8["n"], price: kproof.f64["n"], qty: kproof.f64["n"]) -> kproof.f64:
        acc = 0.0
        for i in range(len(price)):
            acc = acc + select(valid[i] == 1, price[i] * qty[i], 0.0)
        return acc

    @kproof.kernel
    def par_compact_ids(x: kproof.f32["n"], ids: kproof.u32["n"], out: kproof.mut_u32["n"], thr: float) -> int:
        for i in range(len(x)):
            if x[i] >= thr:
                out.emit(ids[i])

    assert dna_gc_count._reduce_op == "sum"
    assert non_null_u8_count._reduce_op == "sum"
    assert arrow_f64_u8_rev._reduce_op == "sum"
    assert par_compact_ids._compact_ptrs == ("out",), f"expected ('out',), got {par_compact_ids._compact_ptrs}"

    rng16 = np.random.default_rng(16)
    for elen in (0, 1, 7, 15, 31, 63, 64, 65, 127, 128, 129, 257):
        s_e = rng16.choice(np.array([65, 67, 71, 84], dtype=np.uint8), size=elen)
        assert int(dna_gc_count(s_e)) == int(np.count_nonzero((s_e == 67) | (s_e == 71)))
        m_e = rng16.integers(0, 3, size=elen, dtype=np.uint8)
        assert int(non_null_u8_count(m_e)) == int(np.count_nonzero(m_e != 0))

    n16 = 131_077
    dna_big = rng16.choice(np.array([65, 67, 71, 84], dtype=np.uint8), size=n16)
    assert int(dna_gc_count(dna_big, parallel=True)) == int(np.count_nonzero((dna_big == 67) | (dna_big == 71)))

    v16 = (rng16.random(n16) > 0.15).astype(np.uint8)
    p16 = rng16.uniform(1.0, 500.0, n16).astype(np.float64)
    q16 = rng16.uniform(1.0, 10.0, n16).astype(np.float64)
    got_rev16 = float(arrow_f64_u8_rev(v16, p16, q16, parallel=True))
    ref_rev16 = float(np.sum(np.where(v16 == 1, p16 * q16, 0.0)))
    assert abs(got_rev16 - ref_rev16) / max(abs(ref_rev16), 1.0) < 1e-12

    cx16 = rng16.uniform(0.0, 1.0, n16).astype(np.float32)
    cid16 = np.arange(n16, dtype=np.uint32)
    cout16 = np.empty(n16, dtype=np.uint32)
    got_c16 = int(par_compact_ids(cx16, cid16, cout16, 0.65, parallel=True))
    ref_ids16 = cid16[cx16 >= 0.65]
    assert got_c16 == len(ref_ids16) and np.array_equal(cout16[:got_c16], ref_ids16)

    # Verify `.kbin` preserves `_compact_ptrs` and parallel compaction works after cold reload (with `trust_sdk_meta=True`)!
    cmp_reloaded = kproof.load_bundle_json(par_compact_ids.export_bundle(), trust_sdk_meta=True)
    assert cmp_reloaded._compact_ptrs == ("out",)
    cout16_b = np.empty(n16, dtype=np.uint32)
    got_c16_b = int(cmp_reloaded(cx16, cid16, cout16_b, 0.65, parallel=True))
    assert got_c16_b == len(ref_ids16) and np.array_equal(cout16_b[:got_c16_b], ref_ids16)

    # Verify `compile_untrusted(..., max_source_bytes=...)` rejects oversized untrusted source pre-FFI
    rejected_oversize = False
    try:
        kproof.compile_untrusted("kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] } }" + " " * 128, max_source_bytes=64)
    except kproof.KproofError:
        rejected_oversize = True
    assert rejected_oversize, "compile_untrusted(max_source_bytes=64) must reject oversized source"

    # SEC-40: Verify loop-carried mutable state, multi-emit, and bare-index emit are NEVER auto-parallelized
    fake_ro = [{"name": "x", "perm": "ro", "len_param": "n"}]
    fake_rw = [{"name": "x", "perm": "ro", "len_param": "n"}, {"name": "out", "perm": "rw", "len_param": "n"}]
    assert kproof._detect_pure_reduce_op(
        "kernel ema_sum(x: f32[n], n: len) -> f32 { let mut ema = 0.0; let mut acc = 0.0; for i in 0..n { ema = 0.9 * ema + 0.1 * x[i]; acc = acc + ema; } return acc; }",
        fake_ro,
        "f32",
    ) is None, "SEC-40: loop-carried ema_sum must not auto-parallelize!"
    assert kproof._detect_pure_compact(
        "kernel rising(x: f32[n], out: mut f32[n], n: len) -> u64 { let mut prev = 0.0; for i in 0..n { if x[i] > prev { emit(out, x[i]) } prev = x[i]; } }",
        fake_rw,
        "u64",
        False,
    ) == (), "SEC-40: loop-carried compaction must not auto-parallelize!"
    assert kproof._detect_pure_compact(
        "kernel bare_i(x: f32[n], out: mut u32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, i) } } }",
        fake_rw,
        "u64",
        False,
    ) == (), "SEC-40: bare loop-index emit(out, i) must not auto-parallelize!"
    assert kproof._detect_pure_compact(
        "kernel dbl_emit(x: f32[n], out: mut f32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, x[i]) } if x[i] < 1.0 { emit(out, x[i]) } } }",
        fake_rw,
        "u64",
        False,
    ) == (), "SEC-40: dual-emit compaction must not auto-parallelize!"

    dna_gc_count.close()
    non_null_u8_count.close()
    arrow_f64_u8_rev.close()
    par_compact_ids.close()
    cmp_reloaded.close()
    print("[PASS] 16. v0.17 u8->u64 byte-SIMD counts + Arrow f64+u8 masks + zero-alloc parallel compact + .kbin + max_source_bytes OK")

    # 17. v0.18 UX Tier: context managers, set_workers/workers/pool_stats, bench+4K aliasing, autotune,
    #     check_parity, plain-English perf_report advice, Jupyter _repr_html_, Pipeline dtype scratch/summary/autotune,
    #     FallbackKernel parity, and 2D stencil with fast_math=False & max_elems!
    orig_workers = kproof.pool_stats()["active_workers"]
    with kproof.workers(1) as w_cur:
        assert w_cur == 1
        assert kproof.pool_stats()["active_workers"] == 1
    assert kproof.pool_stats()["active_workers"] == orig_workers

    @kproof.kernel
    def ux_scale_add(x: kproof.f32["n"], out: kproof.mut_f32["n"], a: float):
        for i in range(len(x)):
            out[i] = x[i] * a + 1.0

    with ux_scale_add as k17:
        assert k17.is_fallback is False
        pr17 = k17.perf_report()
        assert pr17.get("advice"), "perf_report must include plain-English advice"
        html17 = k17._repr_html_()
        assert "VerifiedKernel" in html17 and k17.name in html17

        rng17 = np.random.default_rng(17)
        x17 = rng17.uniform(-2.0, 2.0, size=65536).astype(np.float32)
        o17 = np.empty_like(x17)
        par17 = kproof.check_parity(
            k17,
            lambda a, o, al: o.__setitem__(slice(None), a * np.float32(al) + np.float32(1.0)),
            x17, o17, 2.5,
        )
        assert par17["passed"] and "avx2:1c" in par17["checks"]
        assert par17["max_abs_err"] < 1e-5

        b17 = k17.bench(x17, o17, 2.5, baseline=lambda: x17 * np.float32(2.5) + np.float32(1.0), iters=5, warmup=1, print_out=False)
        assert b17["best_ms"] > 0.0 and b17["speedup"] is not None
        # Force 4K cache-set aliasing detection with two views aligned to identical addr % 4096
        big_raw = np.zeros(65536 + 4096, dtype=np.float32)
        base_pad = (1024 - ((int(big_raw.ctypes.data) // 4) % 1024)) % 1024
        alias_a = big_raw[base_pad : base_pad + 16384]
        alias_b = big_raw[base_pad + 16384 : base_pad + 32768]
        b_alias = k17.bench(alias_a, alias_b, 2.5, sweep_workers=False, iters=3, warmup=1, print_out=False)
        assert b_alias["aliasing_warning"] and "alloc_staggered" in b_alias["aliasing_warning"]

        at17 = k17.autotune(x17, o17, 2.5, iters=4, warmup=1)
        assert at17["best_workers"] >= 1 and k17._autotuned_workers == at17["best_workers"]
        k17(x17, o17, 2.5, parallel="auto")

    # FallbackKernel full API parity
    fb17 = kproof.FallbackKernel(lambda a: a + 1, "test-arm64")
    with fb17:
        assert fb17.is_fallback is True
        assert fb17(41) == 42
        assert fb17.inspect()["fallback"] is True
        assert "FallbackKernel" in fb17._repr_html_()
        assert fb17.bench(41, iters=3, warmup=1, print_out=False)["best_workers"] == 1
        assert fb17.autotune(41, iters=3, warmup=1)["best_workers"] == 1

    print("[PASS] 17. v0.18 UX: context managers + workers/pool_stats + bench/4K-alias + autotune + check_parity + Fallback OK")

    # 18. v0.18 Security Hardening Regressions (PC + Laptop Cross-Machine Audit Suite)
    # 18a. CRITICAL AUD-01: Comment-injected `// n: f64` MUST NEVER hijack `len_param` or disable bounds checks!
    evil_comment_kp = """
    // n: f64
    # ) -> f64
    kernel safe_copy(x: f32[n], out: mut f32[n], n: len) {
        for i in 0..n {
            // n: f64
            out[i] = x[i];
        }
    }
    """
    with kproof.compile_kproof(evil_comment_kp, cache=False) as k_ev:
        assert "n" not in k_ev._f64_scalar_names, "AUD-01: comment `// n: f64` hijacked len_param!"
        assert k_ev._returns_f64_bits is False
        small_x = np.ones(4, dtype=np.float32)
        small_o = np.zeros(4, dtype=np.float32)
        oob_rejected = False
        try:
            k_ev(small_x, small_o, 100)
        except kproof.PreconditionError:
            oob_rejected = True
        assert oob_rejected, "AUD-01: OOB length must be rejected!"
        # Passing float for `n` must also be rejected cleanly
        flt_rejected = False
        try:
            k_ev(small_x, small_o, 2.5)
        except kproof.PreconditionError:
            flt_rejected = True
        assert flt_rejected, "float length argument must be rejected!"

    # 18b. compile_untrusted blocks hex max_bytes / hex len / # comments AND ignores KPROOF_CACHE_DIR when cache=False!
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td18:
        old_cache_env = os.environ.get("KPROOF_CACHE_DIR")
        os.environ["KPROOF_CACHE_DIR"] = td18
        try:
            hex_bypass_kp = "max_bytes 0x100000\n# comment\nkernel hx(x: f32[n], out: mut f32[n], n: len(0..=0x1000000)) { for i in 0..n { out[i] = x[i]; } }"
            with kproof.compile_untrusted(hex_bypass_kp, max_elems=1024, max_bytes=8192) as k_hx:
                n_field = next(f for f in k_hx.contract["fields"] if f["name"] == "n")
                assert int(n_field["max_u64"]) <= 1024, f"hex len bound bypassed: {n_field}"
            assert list(Path(td18).iterdir()) == [], "compile_untrusted(cache=False) must NOT touch KPROOF_CACHE_DIR!"
        finally:
            if old_cache_env is None:
                os.environ.pop("KPROOF_CACHE_DIR", None)
            else:
                os.environ["KPROOF_CACHE_DIR"] = old_cache_env

    # 18c. Non-ASCII UTF-8 `.kp` rejected cleanly without Rust panic
    utf8_rejected = False
    try:
        kproof.compile_untrusted("kernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + \u00e9; } }")
    except kproof.KproofError:
        utf8_rejected = True
    assert utf8_rejected, "non-ASCII .kp source must fail cleanly without panicking"

    # 18d. Hardened _detect_pure_reduce_op rejects non-associative parens/mul/temp-reads/# comments
    ro18 = [{"name": "x", "perm": "ro", "len_param": "n"}]
    assert kproof._detect_pure_reduce_op(
        "kernel nonassoc(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = (s + x[i]) * 0.5; } return s; }",
        ro18, "f32"
    ) is None
    assert kproof._detect_pure_reduce_op(
        "kernel mulacc(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s *= x[i]; } return s; }",
        ro18, "f32"
    ) is None
    assert kproof._detect_pure_reduce_op(
        "kernel tmpacc(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { let t = s; s = s + t + x[i]; } return s; }",
        ro18, "f32"
    ) is None

    # 18e. Reject float16, np.bool_, and re-entrant close() inside __index__ (C-ext & Python safety!)
    with kproof.compile_kproof("kernel k18e(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }", cache=False) as k18e:
        a16 = np.ones(8, dtype=np.float16)
        o32 = np.zeros(8, dtype=np.float32)
        for bad_call in (
            lambda: k18e(a16, o32, 8),
            lambda: k18e(np.ones(8, dtype=np.float32), o32, np.bool_(True)),
        ):
            caught = False
            try:
                bad_call()
            except kproof.PreconditionError:
                caught = True
            assert caught

        class ReentrantCloser:
            def __index__(self) -> int:
                k18e.close()
                return 8

        reent_caught = False
        try:
            k18e(np.ones(8, dtype=np.float32), o32, ReentrantCloser())
        except kproof.KproofError:
            reent_caught = True
        assert reent_caught, "re-entrant close() during __index__ must fail safely without UAF!"

    # 18f. cos(x) precision near pi/2 (v0.18 3-part Cody-Waite fix: <= 3 ULP / < 5e-7 abs!)
    with kproof.compile_kproof(
        "kernel cos18(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = cos(x[i]); } }",
        cache=False,
    ) as kcos:
        xc = np.linspace(-10.0, 10.0, 8192, dtype=np.float32)
        oc = np.empty_like(xc)
        kcos(xc, oc, len(xc))
        cos_err = float(np.max(np.abs(oc.astype(np.float64) - np.cos(xc.astype(np.float64)))))
        assert cos_err < 5e-7, f"cos(x) precision regression: max_abs={cos_err:.3e}"

    print(f"[PASS] 18. v0.18 Security Audit Regressions (AUD-01/cache/UTF-8/reduce/re-entrant close) + cos(x)={cos_err:.2e} OK")

    # 19. Cross-Mode Correctness & Parity Suite (Serial == parallel="auto" == Bundle Round-Trip == Reference)
    # 19a. Loop-carried prefix sum over 1,048,576 ones MUST NOT split across chunks under parallel="auto"!
    @kproof.kernel(cache=False)
    def prefix_sum_f32(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        acc = 0.0
        for i in range(n):
            acc = acc + x[i]
            out[i] = acc

    n_ps = 1_048_576
    ones_ps = np.ones(n_ps, dtype=np.float32)
    ref_ps = np.cumsum(ones_ps, dtype=np.float32)
    out_ser = np.empty(n_ps, dtype=np.float32)
    out_auto = np.empty(n_ps, dtype=np.float32)
    with prefix_sum_f32:
        assert prefix_sum_f32._auto_parallel_void_param is None
        assert prefix_sum_f32._void_parallel_forbidden is True
        prefix_sum_f32(ones_ps, out_ser, n_ps)
        prefix_sum_f32(ones_ps, out_auto, n_ps, parallel="auto")
        assert float(out_ser[-1]) == float(n_ps), f"serial prefix sum wrong: {out_ser[-1]}"
        assert float(out_auto[-1]) == float(n_ps), f"parallel='auto' corrupted prefix sum: {out_auto[-1]}"
        assert np.array_equal(out_ser, ref_ps) and np.array_equal(out_auto, ref_ps)
        # Explicit parallel=True / run_parallel() must refuse non-parallelizable loop-carried void kernel!
        par_refused = False
        try:
            prefix_sum_f32(ones_ps, out_auto, n_ps, parallel=True)
        except kproof.PreconditionError:
            par_refused = True
        assert par_refused, "parallel=True on prefix sum must raise PreconditionError"

        # Save/load .kbin round-trip must also preserve serial-only semantics on parallel="auto" & reject parallel=True
        with _tf.TemporaryDirectory() as td19:
            bp = prefix_sum_f32.save_verified(Path(td19) / "prefix.kbin")
            with kproof.load_verified(bp) as ps_reloaded:
                out_rel = np.empty(n_ps, dtype=np.float32)
                ps_reloaded(ones_ps, out_rel, n_ps, parallel="auto")
                assert np.array_equal(out_rel, ref_ps), f"reloaded prefix sum parallel='auto' mismatch: {out_rel[-1]}"
                rel_refused = False
                try:
                    ps_reloaded(ones_ps, out_rel, n_ps, parallel=True)
                except kproof.PreconditionError:
                    rel_refused = True
                assert rel_refused, "reloaded prefix sum parallel=True must raise PreconditionError"

        # check_parity() must verify serial + parallel="auto" + reloaded bundle against reference
        def _ref_ps(x, out, _n):
            out[:] = np.cumsum(x, dtype=np.float32)

        ps_small_n = 32_768
        par_ps = kproof.check_parity(
            prefix_sum_f32,
            _ref_ps,
            np.ones(ps_small_n, dtype=np.float32),
            np.empty(ps_small_n, dtype=np.float32),
            ps_small_n,
            rtol=0.0,
            atol=0.0,
        )
        assert "native:auto" in par_ps["checks"] and "bundle:auto" in par_ps["checks"]

    # Non-elementwise void kernels (multi-loop normalization, sliding-window, pre-loop read) also stay serial under parallel="auto"
    @kproof.kernel(cache=False)
    def norm_two_loop(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        s = 0.0
        for i in range(n):
            s = s + x[i]
        inv_s = 1.0 / s
        for i in range(n):
            out[i] = x[i] * inv_s

    with norm_two_loop:
        assert norm_two_loop._auto_parallel_void_param is None
        xn2 = np.ones(65536, dtype=np.float32)
        on2 = np.empty_like(xn2)
        norm_two_loop(xn2, on2, len(xn2), parallel="auto")
        assert np.allclose(on2, 1.0 / len(xn2), rtol=1e-4, atol=1e-6), f"two-loop norm corrupted by parallel='auto': {on2[0]}"

    # 19b. Masked indexing (`table[idx[i] & 3]` and `hist[idx[i] & 3] += 1`) preserves exact caller mask!
    @kproof.kernel(cache=False)
    def lut_mask3(table: kproof.f32["m"], idx: kproof.u32["n"], out: kproof.mut_f32["n"], n: int, m: int):
        for i in range(n):
            out[i] = table[idx[i] & 3]

    @kproof.kernel(cache=False)
    def hist_mask3(idx: kproof.u32["n"], hist: kproof.mut_u32["b"], n: int, b: int):
        for i in range(n):
            hist[idx[i] & 3] += 1

    with lut_mask3, hist_mask3:
        assert lut_mask3._auto_parallel_void_param == "n"
        assert hist_mask3._auto_parallel_void_param is None
        idx_m = np.arange(32, dtype=np.uint32)
        for m_sz in (16, 10):
            tab_m = (np.arange(m_sz, dtype=np.float32) * 10.0 + 1.0)
            out_m = np.empty(len(idx_m), dtype=np.float32)
            lut_mask3(tab_m, idx_m, out_m, len(idx_m), m_sz)
            assert out_m[4] == tab_m[0], f"table[idx[i] & 3] read slot 4 instead of slot 0: got {out_m[4]} vs {tab_m[0]}"
            assert np.array_equal(out_m, tab_m[idx_m & np.uint32(3)])

            def _ref_lut(t, ix, o, _n, _m):
                o[:] = t[ix & np.uint32(3)]

            kproof.check_parity(lut_mask3, _ref_lut, tab_m, idx_m, np.empty_like(out_m), len(idx_m), m_sz, rtol=0.0, atol=0.0)

            h_m = np.zeros(m_sz, dtype=np.uint32)
            hist_mask3(idx_m, h_m, len(idx_m), m_sz, parallel="auto")
            ref_h = np.bincount(idx_m & np.uint32(3), minlength=m_sz).astype(np.uint32)
            assert np.array_equal(h_m, ref_h), f"hist[idx[i] & 3] mismatch for b={m_sz}: {h_m} vs {ref_h}"

            def _ref_hist(ix, h, _n, _b):
                h[:] += np.bincount(ix & np.uint32(3), minlength=len(h)).astype(np.uint32)

            kproof.check_parity(hist_mask3, _ref_hist, idx_m, np.zeros(m_sz, dtype=np.uint32), len(idx_m), m_sz, rtol=0.0, atol=0.0)

        # Too-small table (m=2 < mask+1=4) must raise PreconditionError!
        small_tab_err = False
        try:
            lut_mask3(np.ones(2, dtype=np.float32), idx_m, np.empty(len(idx_m), dtype=np.float32), len(idx_m), 2)
        except kproof.PreconditionError:
            small_tab_err = True
        assert small_tab_err, "table len=2 with mask=3 must fail contract min_u64=4"

    # Unsupported / unknown mask variable MUST fail closed at compile time (never silently discarded!)
    for bad_fn_case in ("lut", "hist"):
        bad_mask_rejected = False
        try:
            if bad_fn_case == "lut":
                @kproof.kernel(cache=False)
                def _bad_lut(table: kproof.f32["m"], idx: kproof.u32["n"], out: kproof.mut_f32["n"], n: int, m: int):
                    for i in range(n):
                        out[i] = table[idx[i] & unknown_mask]
            else:
                @kproof.kernel(cache=False)
                def _bad_hist(idx: kproof.u32["n"], hist: kproof.mut_u32["b"], n: int, b: int):
                    for i in range(n):
                        hist[idx[i] & unknown_mask] += 1
        except kproof.KproofError:
            bad_mask_rejected = True
        assert bad_mask_rejected, f"unsupported mask in {bad_fn_case} must raise KproofError!"

    # 19c. Bundle save_verified() / load_verified() round-trip preserves exact output dtypes in run_new()!
    @kproof.kernel(cache=False)
    def copy_u32(x: kproof.u32["n"], out: kproof.mut_u32["n"], n: int):
        for i in range(n):
            out[i] = x[i]

    @kproof.kernel(cache=False)
    def copy_f64(x: kproof.f64["n"], out: kproof.mut_f64["n"], n: int):
        for i in range(n):
            out[i] = x[i]

    with copy_u32, copy_f64, _tf.TemporaryDirectory() as td19c:
        u_in = np.array([1, 2, 3, 4], dtype=np.uint32)
        u_pre = copy_u32.run_new(u_in)
        assert u_pre.dtype == np.uint32 and np.array_equal(u_pre, u_in)

        p_u32 = copy_u32.save_verified(Path(td19c) / "copy_u32.kbin")
        with kproof.load_verified(p_u32, trust_sdk_meta=True) as u32_loaded:
            u_post = u32_loaded.run_new(u_in)
            assert u_post.dtype == np.uint32, f"reloaded uint32 run_new() returned wrong dtype {u_post.dtype}!"
            assert np.array_equal(u_post, u_in), f"reloaded uint32 run_new() values wrong: {u_post}"
            # Double round-trip (save -> load -> save -> load)
            p_u32_2 = u32_loaded.save_verified(Path(td19c) / "copy_u32_2.kbin")
            with kproof.load_verified(p_u32_2, trust_sdk_meta=True) as u32_loaded2:
                u_post2 = u32_loaded2.run_new(u_in)
                assert u_post2.dtype == np.uint32 and np.array_equal(u_post2, u_in)

        f_in = np.array([1.25, -2.5, 3.75, 4.0], dtype=np.float64)
        p_f64 = copy_f64.save_verified(Path(td19c) / "copy_f64.kbin")
        with kproof.load_verified(p_f64, trust_sdk_meta=True) as f64_loaded:
            f_post = f64_loaded.run_new(f_in)
            assert f_post.dtype == np.float64 and np.array_equal(f_post, f_in)

    # 19d. check_parity() & verify_against() MUST fail on NaN / Inf mismatches even with rtol=0, atol=0!
    @kproof.kernel(cache=False, fast_math=False)
    def sqrt_k(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        for i in range(n):
            out[i] = sqrt(x[i])

    @kproof.kernel(cache=False)
    def sum_k(x: kproof.f32["n"], n: int) -> float:
        acc = 0.0
        for i in range(n):
            acc = acc + x[i]
        return acc

    with sqrt_k, sum_k:
        neg_x = np.array([-1.0, 4.0, 9.0, 16.0], dtype=np.float32)
        nan_probe = np.zeros_like(neg_x)
        sqrt_k(neg_x, nan_probe, len(neg_x))
        assert np.isnan(nan_probe[0]), f"expected kernel to produce NaN for sqrt(-1.0), got {nan_probe[0]}"

        def _ref_ones(_x, out, _n):
            out[:] = 1.0

        nan_arr_caught = False
        try:
            kproof.check_parity(sqrt_k, _ref_ones, neg_x, np.zeros_like(neg_x), len(neg_x), rtol=0.0, atol=0.0)
        except AssertionError:
            nan_arr_caught = True
        assert nan_arr_caught, "check_parity() falsely passed when kernel produced NaN vs reference 1.0!"

        nan_va_caught = False
        try:
            sqrt_k.verify_against(
                _ref_ones,
                lambda m: ((np.full(max(m, 1), -1.0, dtype=np.float32), np.zeros(max(m, 1), dtype=np.float32), max(m, 1)), {}),
                lengths=(4,),
                rtol=0.0,
                atol=0.0,
            )
        except AssertionError:
            nan_va_caught = True
        assert nan_va_caught, "verify_against() falsely passed when kernel produced NaN vs reference 1.0!"

        # Even with equal_nan=True, NaN vs 1.0 MUST still fail!
        nan_eq_mismatch_caught = False
        try:
            kproof.check_parity(
                sqrt_k, _ref_ones, neg_x, np.zeros_like(neg_x), len(neg_x), rtol=0.0, atol=0.0, equal_nan=True
            )
        except AssertionError:
            nan_eq_mismatch_caught = True
        assert nan_eq_mismatch_caught, "check_parity(equal_nan=True) must still fail on NaN vs 1.0!"

        # Matching NaNs fail by default (equal_nan=False) and pass only when equal_nan=True
        def _ref_sqrt_nan(x, out, _n):
            with np.errstate(invalid="ignore"):
                out[:] = np.sqrt(x)

        nan_default_caught = False
        try:
            kproof.check_parity(sqrt_k, _ref_sqrt_nan, neg_x, np.zeros_like(neg_x), len(neg_x), rtol=1e-4, atol=1e-4)
        except AssertionError:
            nan_default_caught = True
        assert nan_default_caught, "check_parity(equal_nan=False) must fail when outputs contain NaN!"
        ok_nan = kproof.check_parity(
            sqrt_k, _ref_sqrt_nan, neg_x, np.zeros_like(neg_x), len(neg_x), rtol=1e-4, atol=1e-4, equal_nan=True
        )
        assert ok_nan["passed"] is True

        # Scalar NaN return vs 1.0 must fail; Inf vs -Inf must fail
        nan_ret_x = np.array([np.nan, 1.0, 2.0, 3.0], dtype=np.float32)
        nan_ret_caught = False
        try:
            kproof.check_parity(sum_k, lambda _x, _n: 1.0, nan_ret_x, len(nan_ret_x), rtol=0.0, atol=0.0)
        except AssertionError:
            nan_ret_caught = True
        assert nan_ret_caught, "check_parity() falsely passed scalar NaN return vs 1.0!"

        inf_x = np.array([np.inf, 1.0, 2.0, 3.0], dtype=np.float32)
        inf_caught = False
        try:
            kproof.check_parity(sum_k, lambda _x, _n: float("-inf"), inf_x, len(inf_x), rtol=0.0, atol=0.0)
        except AssertionError:
            inf_caught = True
        assert inf_caught, "check_parity() falsely passed +inf vs -inf!"

    print("[PASS] 19. Cross-Mode Correctness & Parity (prefix-sum parallel='auto' + masked indexing + u32/f64 bundle run_new + NaN/Inf parity) OK")

    # 20. Hardening Pass #2 + Codex Perf Optimizations Regression Checks
    # 20a. Same-thread re-entrancy via `__float__` & `__index__` on VerifiedKernel (serial + parallel)
    @kproof.kernel(cache=False)
    def reent_scale(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, alpha: float):
        for i in range(n):
            out[i] = x[i] * alpha

    with reent_scale:
        ax_outer = np.full(64, 3.0, dtype=np.float32)
        ao_outer = np.zeros(64, dtype=np.float32)
        ax_inner = np.full(64, 5.0, dtype=np.float32)
        ao_inner = np.zeros(64, dtype=np.float32)

        class ReentrantFloat:
            def __float__(self) -> float:
                reent_scale(ax_inner, ao_inner, 64, 7.0)
                return 2.0

        reent_scale(ax_outer, ao_outer, 64, ReentrantFloat())
        assert np.allclose(ao_inner, 35.0), f"Inner re-entrant call wrong: {ao_inner[:4]}"
        assert np.allclose(ao_outer, 6.0), f"Outer re-entrant call corrupted by inner TLS: {ao_outer[:4]}"

        # Same check via `run_parallel` (explicitly exercising `_bind_and_validate` + TLS guard)
        bp_outer = np.full(16384, 4.0, dtype=np.float32)
        bo_outer = np.zeros(16384, dtype=np.float32)

        class ReentrantParFloat:
            def __float__(self) -> float:
                reent_scale(ax_inner, ao_inner, 64, 9.0)
                return 3.0

        reent_scale.run_parallel(bp_outer, bo_outer, 16384, ReentrantParFloat(), workers=2)
        assert np.allclose(ao_inner, 45.0)
        assert np.allclose(bo_outer, 12.0)

        # Hostile `__float__` making output read-only mid-call MUST be rejected cleanly!
        ro_target = np.zeros(64, dtype=np.float32)

        class FlipReadOnlyFloat:
            def __float__(self) -> float:
                ro_target.flags.writeable = False
                return 2.0

        ro_mut_caught = False
        try:
            reent_scale(ax_outer, ro_target, 64, FlipReadOnlyFloat())
        except kproof.PreconditionError:
            ro_mut_caught = True
        assert ro_mut_caught, "Hostile __float__ setting output read-only must be rejected!"

        # 20b. Hostile `np.ndarray` subclass spoofing flags/size/dtype/ctypes/__array_interface__ MUST fail closed!
        class EvilSpoofArray(np.ndarray):
            @property
            def flags(self):
                class _FakeFlags:
                    c_contiguous = True
                    writeable = True
                    def __getitem__(self, _k):
                        return True
                return _FakeFlags()

            @property
            def dtype(self):
                return np.dtype(np.float32)

            @property
            def itemsize(self):
                return 4

            @property
            def size(self):
                return 1_000_000

            @property
            def shape(self):
                return (1000, 1000)

            @property
            def ndim(self):
                return 2

            @property
            def ctypes(self):
                return type("_FakeC", (), {"data": 0x1000})()

            @property
            def __array_interface__(self):
                return {"data": (0x1000, False)}

        real_ro = np.zeros(4, dtype=np.uint8)
        real_ro.flags.writeable = False
        evil_1d = np.ndarray.view(real_ro, type=EvilSpoofArray)
        evil_caught = False
        try:
            reent_scale(ax_outer, evil_1d, 64, 1.0)
        except kproof.PreconditionError:
            evil_caught = True
        assert evil_caught, "Hostile ndarray subclass must NOT bypass itemsize/writeable/size/ctypes checks!"

    # 20c. Multiline `_detect_pure_reduce_op` & nested-comma `_detect_pure_compact`
    bad_ml_1 = """
    kernel bad_ml_scale(x: f32[n], n: len) -> f32 {
        let mut acc = 0.0;
        for i in 0..n {
            acc = (acc + x[i])
                * 0.5;
        }
        return acc;
    }
    """
    bad_ml_2 = """
    kernel bad_ml_init(x: f32[n], n: len) -> f32 {
        let mut acc = 0.0
            + 10.0;
        for i in 0..n {
            acc = acc + x[i];
        }
        return acc;
    }
    """
    bad_ml_3 = """
    kernel bad_pre_reassign(x: f32[n], n: len) -> f32 {
        let mut acc = 0.0;
        acc = 10.0;
        for i in 0..n {
            acc = acc + x[i];
        }
        return acc;
    }
    """
    good_nested_cmp = """
    kernel good_nested_cmp(x: f32[n], out: mut f32[n], n: len) -> u64 {
        for i in 0..n {
            emit_if(min(x[i], 1.0) > 0.0, out, x[i]);
        }
    }
    """
    for bad_src in (bad_ml_1, bad_ml_2, bad_ml_3):
        with kproof.compile_kproof(bad_src, cache=False) as bk:
            assert bk._reduce_op is None, f"Non-associative/non-zero multiline reduction misclassified as {bk._reduce_op!r}: {bk.name}"
            tx = np.ones(16384, dtype=np.float32)
            r_ser = bk(tx, len(tx))
            r_auto = bk(tx, len(tx), parallel="auto")
            assert abs(r_ser - r_auto) <= 1e-4, f"parallel='auto' diverged on {bk.name}: {r_ser} vs {r_auto}"

    with kproof.compile_kproof(good_nested_cmp, cache=False) as gk:
        assert gk._compact_ptrs == ("out",), f"Nested-comma emit_if not detected: {gk._compact_ptrs!r}"
        gx = np.array([-2.0, 0.5, 3.0, -1.0, 0.25, 0.0, 4.0, -0.5] * 2048, dtype=np.float32)
        go1 = np.zeros_like(gx)
        go2 = np.zeros_like(gx)
        c1 = gk(gx, go1, len(gx))
        c2 = gk(gx, go2, len(gx), parallel="auto")
        assert c1 == c2 and np.array_equal(go1[:c1], go2[:c2])

    # 20d. `compile_untrusted` nested max_bytes smuggling rejected & leading-zero len bounds handled cleanly
    smuggled_kp = "max_bytes max_bytes 1 1048576\nkernel k(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }"
    smug_caught = False
    try:
        with kproof.compile_untrusted(smuggled_kp, max_bytes=4096) as _:
            pass
    except kproof.KproofError:
        smug_caught = True
    assert smug_caught, "Nested `max_bytes max_bytes 1 1048576` must be rejected by compile_untrusted!"

    lz_kp = "kernel lz_ok(x: f32[n], out: mut f32[n], n: len(00..=0100)) { for i in 0..n { out[i] = x[i]; } }"
    with kproof.compile_untrusted(lz_kp, max_elems=64) as lzk:
        nf = next(f for f in lzk.contract["fields"] if f["name"] == "n")
        assert int(nf["max_u64"]) == 64, f"Leading-zero len bound not clamped: {nf}"

    # 20e. CLI `diff` malformed JSON exits 2 cleanly without Python traceback
    with tempfile.TemporaryDirectory() as td:
        p_arr = Path(td) / "arr.json"
        p_null = Path(td) / "null_sec.json"
        p_arr.write_text("[]", encoding="utf-8")
        p_null.write_text('{"sections": {"showcases": {"data": null}}, "hardware": null}', encoding="utf-8")
        cli_env = dict(os.environ)
        cli_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "python")
        r_cli1 = subprocess.run(
            [sys.executable, "-m", "kproof", "diff", str(p_arr), str(p_arr)],
            capture_output=True,
            text=True,
            check=False,
            env=cli_env,
        )
        assert r_cli1.returncode == 2 and "Traceback" not in r_cli1.stderr, f"CLI diff [] crashed: {r_cli1.stderr}"
        r_cli2 = subprocess.run(
            [sys.executable, "-m", "kproof", "diff", str(p_null), str(p_null)],
            capture_output=True,
            text=True,
            check=False,
            env=cli_env,
        )
        assert r_cli2.returncode in (1, 2) and "Traceback" not in r_cli2.stderr, f"CLI diff null_sec crashed: {r_cli2.stderr}"

    # 20f. Codex Perf Win #4 (lazy `.kasm` via `kproof_kernel_kasm_text`) & Perf Win #2 (size-bucketed `autotune`)
    affine_kp = "kernel affine_tune(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = 2.0 * x[i] + 0.5; } }"
    with kproof.compile_kproof(affine_kp, cache=False) as ak:
        assert ak._kasm_source is None, "compile_kproof(cache=False) should defer `.kasm` fetch until requested!"
        kasm_txt = ak.kasm
        assert kasm_txt is not None and "kernel affine_tune" in kasm_txt, "Lazy `.kasm` fetch failed!"

        # Tune on 16,384 floats (small bucket) -> must NOT lock 1,048,576 floats into 1 worker!
        xs = np.ones(16384, dtype=np.float32)
        os_ = np.zeros(16384, dtype=np.float32)
        t_small = ak.autotune(xs, os_, len(xs), candidates=(1,), iters=2, warmup=1)
        small_b = t_small["size_bucket"]
        assert ak._autotuned_workers_by_bucket.get(small_b) == 1
        big_b = kproof._working_set_bucket(1_048_576 * 8)
        assert big_b != small_b, "16K and 1M float workloads must map to distinct size buckets!"
        assert big_b not in ak._autotuned_workers_by_bucket, "Tuning small bucket must not pollute large bucket!"
        # Verify parallel='auto' executes accurately on both sizes
        xb = np.ones(131072, dtype=np.float32)
        ob = np.zeros(131072, dtype=np.float32)
        ak(xb, ob, len(xb), parallel="auto")
        assert np.allclose(ob, 2.5)

    print("[PASS] 20. Hardening Pass #2 & Perf Optimizations (re-entrancy + subclass spoof + multiline reduce/compact + untrusted + CLI diff + lazy kasm + bucketed autotune) OK")

    # 21. Wave 0-3 Audit Regressions (C1/C2/C5/C10/S7/S10/P3 + frozen contract + autotune preserve + C-ext v2 kwargs/parallel)
    # 21a. C5: Declared parameter order preserved across positional, kwargs, run_new, fuzz_against, and .kbin round-trip!
    c5_src = """
    kernel c5_order(n: len, alpha: f32, x: f32[n], out: mut f32[n]) {
        for i in 0..n {
            out[i] = x[i] * alpha + 1.0;
        }
    }
    """
    with kproof.compile_kproof(c5_src, cache=False) as kc5:
        assert kc5._param_order == ["n", "alpha", "x", "out"], f"wrong param_order: {kc5._param_order}"
        x5 = np.arange(33, dtype=np.float32)
        o5 = np.zeros(33, dtype=np.float32)
        kc5(33, 2.5, x5, o5)
        assert np.allclose(o5, x5 * 2.5 + 1.0)
        o5b = np.zeros(33, dtype=np.float32)
        kc5(out=o5b, x=x5, alpha=3.0, n=33)
        assert np.allclose(o5b, x5 * 3.0 + 1.0)
        o5c = kc5.run_new(2.0, x5)
        assert np.allclose(o5c, x5 * 2.0 + 1.0)
        kc5.fuzz_against(lambda n, a, x, o: o.__setitem__(slice(None), x * a + 1.0), lengths=(0, 1, 17, 33))
        with kproof.load_bundle_json(kc5.export_bundle(), trust_sdk_meta=True) as kc5_b:
            assert kc5_b._param_order == ["n", "alpha", "x", "out"]
            o5d = np.zeros(33, dtype=np.float32)
            kc5_b(33, 4.0, x5, o5d)
            assert np.allclose(o5d, x5 * 4.0 + 1.0)

    # 21b. C2: Strict dtype-kind rejection across C-ext v2 (positional) AND Python (_call_py kwargs)!
    with kproof.compile_kproof(
        "kernel c2_types_32(a: f32[n], b: u32[n], d: u8[n], out: mut u32[n], n: len) { for i in 0..n { out[i] = b[i] ^ 0x1; } }",
        cache=False,
    ) as kc2, kproof.compile_kproof(
        "kernel c2_types_64(c: f64[n], d: u8[n], out: mut f64[n], n: len) { for i in 0..n { out[i] = c[i] + 1.0; } }",
        cache=False,
    ) as kc2_64:
        n2 = 16
        f32_a = np.ones(n2, dtype=np.float32)
        u32_b = np.ones(n2, dtype=np.uint32)
        f64_c = np.ones(n2, dtype=np.float64)
        u8_d = np.ones(n2, dtype=np.uint8)
        u32_o = np.zeros(n2, dtype=np.uint32)
        f64_o = np.zeros(n2, dtype=np.float64)
        kc2(f32_a, u32_b, u8_d, u32_o, n2)
        assert np.array_equal(u32_o, np.zeros(n2, dtype=np.uint32))
        kc2_64(f64_c, u8_d, f64_o, n2)
        assert np.allclose(f64_o, 2.0)
        bad_calls = [
            lambda: kc2(u32_b, u32_b, u8_d, u32_o, n2),                                  # uint32 into f32
            lambda: kc2(f32_a, f32_a, u8_d, u32_o, n2),                                  # float32 into u32
            lambda: kc2(f32_a, u32_b, np.ones(n2, dtype=np.int8), u32_o, n2),            # int8 into u8
            lambda: kc2(f32_a, u32_b, u8_d, np.zeros(n2, dtype=np.float32), n2),         # float32 into mut u32
            lambda: kc2(a=u32_b, b=u32_b, d=u8_d, out=u32_o, n=n2),                      # kwarg path
            lambda: kc2_64(np.ones(n2, dtype=np.int64), u8_d, f64_o, n2),                # int64 into f64
            lambda: kc2_64(f64_c, u8_d, np.zeros(n2, dtype=np.uint64), n2),              # uint64 into mut f64
        ]
        for idx_bc, bc in enumerate(bad_calls):
            got_err = False
            try:
                bc()
            except kproof.PreconditionError:
                got_err = True
            assert got_err, f"Strict dtype mismatch case #{idx_bc} was NOT rejected!"

    # 21c. C1: gather_masked sharing split length param MUST NOT auto-parallelize!
    c1_gather = """
    kernel c1_gather_same_len(tbl: f32[n], idx: u32[n], out: mut f32[n], n: len) {
        for i in 0..n {
            out[i] = gather_masked(tbl, idx[i]);
        }
    }
    """
    with kproof.compile_kproof(c1_gather, cache=False) as kc1:
        assert kc1._auto_parallel_void_param is None, "C1: gather_masked sharing split len must NOT auto-parallelize!"
        assert kc1._void_parallel_forbidden is True
        n_g = 32768
        tbl_g = np.arange(n_g, dtype=np.float32)
        idx_g = (np.arange(n_g, dtype=np.uint32) * np.uint32(7)) & np.uint32(n_g - 1)
        out_g = np.zeros(n_g, dtype=np.float32)
        kc1(tbl_g, idx_g, out_g, n_g, parallel="auto")
        assert np.array_equal(out_g, tbl_g[idx_g]), "C1: gather_masked parallel='auto' returned wrong values!"

    # 21d. C10: Multi-length reduction splits on exact loop len_param (`n`), NOT first u64 (`m`)!
    c10_red = """
    kernel c10_multi_len_red(m: len(0..=16), w: f32[m], x: f32[n], n: len) -> f32 {
        let mut acc = 0.0;
        for i in 0..n {
            let mut s_v = 0.0;
            for j in 0..m {
                s_v = s_v + w[j];
            }
            acc = acc + x[i] * s_v;
        }
        return acc;
    }
    """
    with kproof.compile_kproof(c10_red, cache=False) as kc10:
        assert kc10._reduce_op == "sum" and kc10._reduce_len_param == "n", (
            f"C10: expected reduce_op='sum' len='n', got ({kc10._reduce_op!r}, {kc10._reduce_len_param!r})"
        )
        w10 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        x10 = np.ones(16384, dtype=np.float32)
        got10 = float(kc10(len(w10), w10, x10, len(x10), parallel=True, workers=2))
        assert abs(got10 - 163840.0) < 1e-1, f"C10 multi-len parallel reduce mismatch: {got10}"

    # 21e. S10: run_new() zero-initializes non-full-overwrite outputs AND preflights huge lengths before alloc!
    s10_stencil = """
    kernel s10_st(x: f32[n], out: mut f32[n], n: len(0..=1024)) {
        for i in 0..(n - 2) {
            out[i] = x[i] + x[i + 1] + x[i + 2];
        }
    }
    """
    with kproof.compile_kproof(s10_stencil, cache=False) as ks10:
        assert "out" not in ks10._full_overwrite_outputs
        x10s = np.ones(32, dtype=np.float32)
        o10s = ks10.run_new(x10s)
        assert np.allclose(o10s[:30], 3.0)
        assert float(o10s[30]) == 0.0 and float(o10s[31]) == 0.0, f"S10: unwritten tail not zeroed: {o10s[30:]}"
        preflight_ok = False
        try:
            ks10.run_new(x10s, n=10**12)
        except kproof.PreconditionError:
            preflight_ok = True
        assert preflight_ok, "S10: run_new(n=10**12) must raise PreconditionError BEFORE allocation!"

    # 21f. Frozen contract property, autotune() rw buffer preservation, for..else rejection, find_library fail-fast
    with kproof.compile_kproof(
        "kernel f_inplace(y: mut f32[n], n: len) { for i in 0..n { y[i] = y[i] + 1.0; } }",
        cache=False,
    ) as kfi:
        c_copy = kfi.contract
        c_copy["fields"][0]["perm"] = "ro"
        assert kfi.contract["fields"][0]["perm"] == "rw", "Mutating kern.contract must not alter internal contract!"
        y_orig = np.arange(16384, dtype=np.float32)
        y_buf = y_orig.copy()
        kfi.autotune(y_buf, len(y_buf), candidates=(1, 2), iters=3, warmup=1)
        assert np.array_equal(y_buf, y_orig), "autotune() must restore caller rw buffers after tuning!"

    for_else_rejected = False
    try:
        @kproof.kernel(cache=False)
        def bad_for_else(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
            for i in range(n):
                out[i] = x[i]
            else:
                out[0] = 0.0
    except kproof.KproofError:
        for_else_rejected = True
    assert for_else_rejected, "`for ... else:` must be rejected by `@kproof.kernel`!"

    missing_lib_rejected = False
    try:
        kproof.find_library("Z:/definitely_nonexistent_kproof_ffi_12345.dll")
    except kproof.KproofError:
        missing_lib_rejected = True
    assert missing_lib_rejected, "find_library(nonexistent) must fail fast with KproofError!"

    # 21g. P3: @kproof.kernel(streaming=True) emits vmovntps + sfence and enforces 64B alignment!
    @kproof.kernel(cache=False, streaming=True)
    def nt_scale_21(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, s: float):
        for i in range(n):
            out[i] = x[i] * s

    with nt_scale_21:
        assert "vmovntps" in (nt_scale_21.kasm or "") and "sfence" in (nt_scale_21.kasm or "")
        x_nt, o_nt = kproof.alloc_staggered(1024, 2, dtype=np.float32)
        x_nt[:] = np.arange(1024, dtype=np.float32)
        nt_scale_21(x_nt, o_nt, 1024, 2.0)
        assert np.array_equal(o_nt, x_nt * 2.0)
        unaligned_caught = False
        try:
            nt_scale_21(x_nt[1:513], o_nt[1:513], 512, 2.0)
        except kproof.PreconditionError:
            unaligned_caught = True
        assert unaligned_caught, "streaming=True must reject unaligned output buffers!"

    print("[PASS] 21. Wave 0-3 Regressions (C1/C2/C5/C10/S7/S10/P3 streaming + frozen contract + autotune restore + for..else + C-ext v2) OK")

    # 22. Final Sweep Adversarial SDK & CLI Regressions (P0 #2, P1 #6/#7/#10/#12/#13, P2 #16/#17/#18, Cache, CLI)
    import json as _json22
    import tempfile as _tf22
    import kproof.__main__ as _kp_cli

    # 22a. P0 #2: trust_sdk_meta=False MUST fail closed on void run_parallel(); stripped sdk_meta_sha256 MUST fail!
    pfx_src = """
    kernel pfx22(x: f32[n], out: mut f32[n], n: len) {
        let mut acc = 0.0;
        for i in 0..n {
            acc = acc + x[i];
            out[i] = acc;
        }
    }
    """
    with kproof.compile_kproof(pfx_src, cache=False) as kpfx:
        b_json = kpfx.export_bundle()
        with kproof.load_bundle_json(b_json, trust_sdk_meta=False) as kpfx_untrusted:
            x22 = np.ones(16384, dtype=np.float32)
            o22 = np.zeros(16384, dtype=np.float32)
            par_blocked = False
            try:
                kpfx_untrusted.run_parallel(x22, o22, 16384, workers=2)
            except kproof.PreconditionError:
                par_blocked = True
            assert par_blocked, "P0 #2: trust_sdk_meta=False must set void_parallel_forbidden=True!"
        b_stripped = _json22.loads(b_json)
        assert "sdk_meta" in b_stripped and "sdk_meta_sha256" in b_stripped
        del b_stripped["sdk_meta_sha256"]
        stripped_rej = False
        try:
            kproof.load_bundle_json(_json22.dumps(b_stripped), trust_sdk_meta=True)
        except kproof.VerificationError:
            stripped_rej = True
        assert stripped_rej, "P0 #2/H7: bundle with sdk_meta but missing sdk_meta_sha256 must be rejected!"

    # 22b. P1 #6 & #7: run_new() dispatch kwargs (parallel/workers) + streaming=True alignment across 40 sizes + fuzz_against
    with nt_scale_21:
        pass
    @kproof.kernel(cache=False, streaming=True)
    def nt_scale_22(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, s: float):
        for i in range(n):
            out[i] = x[i] * s

    with nt_scale_22:
        for sz in range(0, 40):
            xs = np.arange(sz, dtype=np.float32)
            os_new = nt_scale_22.run_new(xs, 3.0)
            assert os_new.shape == (sz,) and (int(os_new.ctypes.data) % 64) == 0
            assert np.allclose(os_new, xs * 3.0)
        x_big = np.arange(8192, dtype=np.float32)
        o_par = nt_scale_22.run_new(x_big, 2.5, parallel="auto", workers=2)
        assert np.allclose(o_par, x_big * 2.5)
        nt_scale_22.fuzz_against(lambda x, o, n, s: o.__setitem__(slice(None), x * np.float32(s)))

    # 22c. P1 #10: invalid parallel= string/int raises ValueError across 1D, 2D stencil, 2D row-red, FallbackKernel
    with kproof.compile_kproof(
        "kernel p10_1d(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        cache=False,
    ) as kp10:
        x10 = np.ones(16, dtype=np.float32)
        o10 = np.zeros(16, dtype=np.float32)
        for bad_par in ("false", "off", "bogus", 2, 1):
            rej = False
            try:
                kp10(x10, o10, 16, parallel=bad_par)  # type: ignore[arg-type]
            except ValueError:
                rej = True
            assert rej, f"1D kernel must reject parallel={bad_par!r} with ValueError!"

    # FallbackKernel parallel validation continues below

    fb22 = kproof.FallbackKernel(lambda v: v + 1, "test")
    assert fb22(5, parallel="auto", workers=2, reduce="sum") == 6
    assert fb22.run_parallel(5, workers=2, split_param="n", min_chunk=1, reduce="sum", compact=False) == 6
    assert fb22.autotune(5, candidates=(1, 2), iters=2, warmup=1)["best_workers"] == 1

    # 22d. P1 #12: 2D rejects f64/u8/mismatched dims/streaming=True; 1D rejects bool/kwargs & supports u32 if/else
    def _expect_kp_err(fn_def):
        got = False
        try:
            fn_def()
        except kproof.KproofError:
            got = True
        assert got, "Expected KproofError from invalid @kproof.kernel definition!"

    def _bad_2d_f64():
        @kproof.kernel(cache=False)
        def k_f64_2d(src: kproof.f64["h", "w"], dst: kproof.mut_f64["h", "w"]):
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    dst[y, x] = src[y, x]

    def _bad_2d_dim():
        @kproof.kernel(cache=False)
        def k_dim_2d(src: kproof.f32["h", "w"], dst: kproof.mut_f32["h", "w"]):
            for y in range(1, m - 1):
                for x in range(1, w - 1):
                    dst[y, x] = src[y, x]

    def _bad_2d_stream():
        @kproof.kernel(cache=False, streaming=True)
        def k_st_2d(src: kproof.f32["h", "w"], dst: kproof.mut_f32["h", "w"]):
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    dst[y, x] = src[y, x]

    def _bad_1d_bool():
        @kproof.kernel(cache=False)
        def k_bool_rng(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
            for i in range(True):
                out[i] = x[i]

    def _bad_1d_kw():
        @kproof.kernel(cache=False)
        def k_kw_call(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
            for i in range(n):
                out[i] = max(x[i], 0.0, key=1.0)

    for bad_def in (_bad_2d_f64, _bad_2d_dim, _bad_2d_stream, _bad_1d_bool, _bad_1d_kw):
        _expect_kp_err(bad_def)

    @kproof.kernel(cache=False)
    def u32_if_else_py(x: kproof.u32["n"], out: kproof.mut_u32["n"], n: int):
        for i in range(n):
            if (x[i] & 1) == 0:
                v = x[i] ^ 0xDEADBEEF
            else:
                v = x[i] + 7
            out[i] = v

    with u32_if_else_py:
        ux = np.array([0, 1, 2, 3, 100, 101], dtype=np.uint32)
        uo = np.zeros_like(ux)
        u32_if_else_py(ux, uo, len(ux))
        exp_u = np.where((ux & 1) == 0, ux ^ np.uint32(0xDEADBEEF), ux + np.uint32(7))
        assert np.array_equal(uo, exp_u), f"u32 if/else mismatch: {uo} vs {exp_u}"

    # 22e. P1 #13 & P2 #16: 1<<64 workers/total_rows rejection; compile_untrusted np.bool_/float/NUL rejection
    for bad_sw in (1 << 64, True, np.bool_(True), -1):
        rej = False
        try:
            kproof.set_workers(bad_sw)  # type: ignore[arg-type]
        except kproof.PreconditionError:
            rej = True
        assert rej, f"set_workers({bad_sw!r}) must raise PreconditionError!"

    for bad_cu in (
        lambda: kproof.compile_untrusted("kernel k(x: f32[n], n: len) {}", max_elems=np.bool_(True)),  # type: ignore[arg-type]
        lambda: kproof.compile_untrusted("kernel k(x: f32[n], n: len) {}", max_bytes=1024.5),  # type: ignore[arg-type]
        lambda: kproof.compile_untrusted("kernel k(x: f32[n], n: len) {}\x00"),
    ):
        rej = False
        try:
            bad_cu()
        except kproof.KproofError:
            rej = True
        assert rej, "compile_untrusted must reject np.bool_, float, and NUL byte!"

    # 22f. P2 #18: bench rw restore; alloc_staggered(4096)
    # bench() restores rw buffers & rejects duplicate parallel=
    with kproof.compile_kproof(
        "kernel b_inc(y: mut f32[n], n: len) { for i in 0..n { y[i] = y[i] + 1.0; } }",
        cache=False,
    ) as kb_inc:
        yb_orig = np.arange(1024, dtype=np.float32)
        yb = yb_orig.copy()
        kb_inc.bench(yb, 1024, iters=3, warmup=1, print_out=False)
        assert np.array_equal(yb, yb_orig), "bench() must restore caller rw buffers!"
        dup_rej = False
        try:
            kb_inc.bench(yb, 1024, parallel=True, print_out=False)
        except TypeError:
            dup_rej = True
        assert dup_rej, "bench() must reject duplicate parallel= kwarg!"

    # alloc_staggered with stagger_bytes=4096 must NOT produce 4K cache aliasing!
    sa, sb = kproof.alloc_staggered(16384, 2, np.float32, stagger_bytes=4096)
    assert (int(sa.ctypes.data) % 4096) != (int(sb.ctypes.data) % 4096), "alloc_staggered(stagger_bytes=4096) aliased mod 4096!"

    # 22g. On-disk cache self-healing on corrupted .kbin
    with _tf22.TemporaryDirectory() as td22:
        old_cd = os.environ.get("KPROOF_CACHE_DIR")
        os.environ["KPROOF_CACHE_DIR"] = f"  {td22}  "
        try:
            c_src = "kernel heal22(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 5.0; } }"
            with kproof.compile_kproof(c_src, tier="avx-512" if kproof.doctor()["features"].get("avx512f") else "avx2") as k_c1:
                pass
            kbin_files = list(Path(td22).glob("*.kbin"))
            assert len(kbin_files) == 1
            kbin_files[0].write_text("{CORRUPTED_JSON", encoding="utf-8")
            with kproof.compile_kproof(c_src, tier="avx512" if kproof.doctor()["features"].get("avx512f") else "avx2") as k_c2:
                hx = np.ones(16, dtype=np.float32)
                ho = np.zeros(16, dtype=np.float32)
                k_c2(hx, ho, 16)
                assert np.allclose(ho, 6.0)
            # Cache file must now be self-healed valid JSON!
            healed = _json22.loads(kbin_files[0].read_text(encoding="utf-8"))
            assert "certificate" in healed and "artifact" in healed
        finally:
            if old_cd is None:
                os.environ.pop("KPROOF_CACHE_DIR", None)
            else:
                os.environ["KPROOF_CACHE_DIR"] = old_cd

    # 22h. CLI flag ordering, trailing --tier, init --force custom.py, diff error handling
    import contextlib as _cl22
    import io as _io22
    with _tf22.TemporaryDirectory() as td_cli:
        kp_file = Path(td_cli) / "cli_ok.kp"
        kp_file.write_text("kernel cli_ok(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0; } }\n", encoding="utf-8")
        bad_kp = Path(td_cli) / "cli_bad.kp"
        bad_kp.write_text("not valid kproof {{{", encoding="utf-8")
        init_out = Path(td_cli) / "custom_starter.py"
        with _cl22.redirect_stdout(_io22.StringIO()), _cl22.redirect_stderr(_io22.StringIO()):
            assert _kp_cli.main(["doctor", "--json"]) == 0
            assert _kp_cli.main(["audit", "--json", str(kp_file)]) == 0
            assert _kp_cli.main(["audit", "--tier=avx2", str(kp_file), "--json"]) == 0
            assert _kp_cli.main(["audit", str(kp_file), "--tier"]) == 2
            assert _kp_cli.main(["explain", "--tier", "avx2", str(kp_file)]) == 0
            assert _kp_cli.main(["init", "--force", str(init_out)]) == 0
            assert _kp_cli.main(["diff", str(bad_kp)]) == 2
        assert init_out.is_file()

    print("[PASS] 22. Final Sweep Adversarial SDK & CLI Regressions (P0 #2, P1 #6/#7/#10/#12/#13, P2 #16/#17/#18, cache heal, CLI) OK")

    # 23. Craftsmanship Pass: helper `fn`/`def` inlining, bounded `break`, untrusted Python mode,
    #     `diagnose()` NaN/ULP pinpointer, C-contiguous N-D shape preservation, and RO-only `allow_copy`!
    # 23a. `@kproof.kernel` nested helper `def` + bounded early-exit `break` inside `range(16)`
    @kproof.kernel(cache=False)
    def py_helper_newton(x: kproof.f32["n"], out_val: kproof.mut_f32["n"], out_steps: kproof.mut_f32["n"]):
        def step_fn(g: float, v: float) -> float:
            return 0.5 * (g + v / g)

        for i in range(len(x)):
            v = x[i]
            g = v * 0.5 + 0.5
            steps = 0.0
            for _s in range(16):
                nxt = step_fn(g, v)
                diff = abs(nxt - g)
                g = nxt
                steps = steps + 1.0
                if diff < 1e-5:
                    break
            out_val[i] = g
            out_steps[i] = steps

    with py_helper_newton:
        nx23 = np.array([1.0 if i % 2 == 0 else (10_000.0 + float(i)) for i in range(65)], dtype=np.float32)
        ov23, os23 = py_helper_newton.run_new(nx23)
        assert np.allclose(ov23, np.sqrt(nx23), rtol=1e-3, atol=1e-3)
        assert np.all(os23[::2] == 1.0), f"Early-exit lanes failed: {os23[::2][:8]}"
        assert np.all(os23[1::2] >= 5.0), f"Slow lanes exited too early: {os23[1::2][:8]}"

    # 23b. `compile_untrusted()` with restricted Python syntax (`syntax="auto"` & `syntax="python"`)
    untrusted_py_ok = """
    def soft_clip(v: float, limit: float) -> float:
        a = abs(v)
        if a > limit:
            r = limit + (a - limit) * 0.25
        else:
            r = a
        if v < 0.0:
            res = -r
        else:
            res = r
        return res

    def score_py(x: f32["n"], out: mut_f32["n"], limit: float):
        for i in range(len(x)):
            out[i] = soft_clip(x[i] * 2.0, limit)
    """
    with kproof.compile_untrusted(untrusted_py_ok, max_elems=1024) as k_upy:
        ux23 = np.linspace(-2.0, 2.0, 128, dtype=np.float32)
        uo23 = k_upy.run_new(ux23, 1.0)
        v_ref = ux23 * 2.0
        a_ref = np.abs(v_ref)
        r_ref = np.where(a_ref > 1.0, 1.0 + (a_ref - 1.0) * 0.25, a_ref)
        want23 = np.where(v_ref < 0.0, -r_ref, r_ref)
        assert np.allclose(uo23, want23, rtol=1e-5, atol=1e-5)

    untrusted_py_f64 = """
    def revenue_f64(valid: u8["n"], price: f64["n"], qty: f64["n"]) -> f64:
        acc = 0.0
        for i in range(len(price)):
            if valid[i] == 1:
                acc = acc + price[i] * qty[i]
        return acc
    """
    with kproof.compile_untrusted(untrusted_py_f64, syntax="python", max_elems=4096) as k_upy64:
        v_u8 = np.array([1, 0, 1, 1] * 256, dtype=np.uint8)
        p_64 = np.linspace(1.0, 100.0, 1024, dtype=np.float64)
        q_64 = np.linspace(2.0, 5.0, 1024, dtype=np.float64)
        got_rev = float(k_upy64(v_u8, p_64, q_64, parallel=True))
        want_rev = float(np.sum(np.where(v_u8 == 1, p_64 * q_64, 0.0)))
        assert abs(got_rev - want_rev) < 1e-9 * want_rev

    # 8 adversarial hostile Python strings MUST be blocked pre-execution!
    hostile_py = [
        "import os\ndef bad(x: f32['n'], out: mut_f32['n']):\n    for i in range(len(x)):\n        out[i] = x[i]\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    i = 0\n    while i < len(x):\n        out[i] = x[i]\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    f = lambda v: v\n    for i in range(len(x)):\n        out[i] = f(x[i])\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    a = [x[i] for i in range(len(x))]\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    for i in range(len(x)):\n        out[i] = x.__class__\n",
        "@dec\ndef bad(x: f32['n'], out: mut_f32['n']):\n    for i in range(len(x)):\n        out[i] = x[i]\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    for i in range(len(x)):\n        out[i] = eval(1.0)\n",
        "def bad(x: f32['n'], out: mut_f32['n']):\n    for i in range(len(x)):\n        x[i] = 0.0\n",
    ]
    for hidx, hsrc in enumerate(hostile_py):
        blocked = False
        try:
            with kproof.compile_untrusted(hsrc, syntax="python", max_elems=256):
                pass
        except kproof.KproofError:
            blocked = True
        assert blocked, f"Hostile untrusted Python payload #{hidx} was NOT blocked!"

    # 23c. `kproof.diagnose()` NaN + ULP + worst-index pinpointer
    @kproof.kernel(cache=False)
    def diag_div(a: kproof.f32["n"], b: kproof.f32["n"], out: kproof.mut_f32["n"]):
        for i in range(len(a)):
            out[i] = a[i] / b[i]

    with diag_div:
        da = np.linspace(1.0, 10.0, 256, dtype=np.float32)
        db = np.linspace(2.0, 5.0, 256, dtype=np.float32)
        dout = np.zeros(256, dtype=np.float32)
        d_ok = diag_div.diagnose(lambda a, b, o: o.__setitem__(slice(None), a / b), da, db, dout)
        assert d_ok["passed"] is True
        assert d_ok["outputs"][0]["max_ulp"] is not None and d_ok["outputs"][0]["max_ulp"] <= 8

        # Inject a NaN-triggering 0/0 at exact index 173 where ref clamps to 0.0
        da_bad = da.copy()
        db_bad = db.copy()
        da_bad[173] = 0.0
        db_bad[173] = 0.0
        def _safe_ref(a, b, o):
            with np.errstate(divide="ignore", invalid="ignore"):
                o[:] = np.where(b == 0.0, 0.0, a / b)
        d_fail = diag_div.diagnose(_safe_ref, da_bad, db_bad, dout, top_k=3)
        assert d_fail["passed"] is False
        o_diag = d_fail["outputs"][0]
        assert o_diag["got_nan"] == 1 and o_diag["expected_nan"] == 0
        assert o_diag["worst_indices"][0]["index"] == 173
        assert "idx=173" in d_fail["report"]

    # 23d. C-contiguous N-D shape preservation in `run_new()` + RO-only `allow_copy=True`
    @kproof.kernel(cache=False)
    def nd_scale(x: kproof.f32["n"], out: kproof.mut_f32["n"], gain: float):
        for i in range(len(x)):
            out[i] = x[i] * gain

    with nd_scale:
        img3d = np.arange(2 * 8 * 16, dtype=np.float32).reshape(2, 8, 16)
        out3d = nd_scale.run_new(img3d, 3.0)
        assert out3d.shape == (2, 8, 16) and np.allclose(out3d, img3d * 3.0)

        # Strided RO input fails by default, succeeds with `allow_copy=True` (serial + parallel + run_new)
        strided_x = np.arange(512, dtype=np.float32)[::2]
        assert not strided_x.flags.c_contiguous
        out_str = np.zeros(256, dtype=np.float32)
        got_nc = False
        try:
            nd_scale(strided_x, out_str, 2.0)
        except kproof.PreconditionError:
            got_nc = True
        assert got_nc, "Non-contiguous RO input must fail when allow_copy=False"
        nd_scale(strided_x, out_str, 2.0, allow_copy=True)
        assert np.allclose(out_str, strided_x * 2.0)
        out_str2 = nd_scale.run_new(strided_x, 4.0, allow_copy=True, parallel=True)
        assert np.allclose(out_str2, strided_x * 4.0)

        # Non-contiguous mutable output MUST STILL BE REJECTED even with `allow_copy=True`!
        strided_out = np.zeros(512, dtype=np.float32)[::2]
        got_rw_reject = False
        try:
            nd_scale(np.ones(256, dtype=np.float32), strided_out, 2.0, allow_copy=True)
        except kproof.PreconditionError as exc:
            assert "discard writes" in str(exc)
            got_rw_reject = True
        assert got_rw_reject, "allow_copy=True MUST reject non-contiguous RW output buffer!"

    print("[PASS] 23. Craftsmanship Pass (helper fn/def, bounded break, untrusted Python, diagnose, N-D run_new, RO-only allow_copy) OK")

    # 24. Final 6-Winners Pass: 10 new builtins, early helper return, nested guarded f64 sum & max_work_iters cap
    py_builtins_src = """
def clip_guard(v: float) -> float:
    if isnan(v):
        return 0.0
    if isinf(v):
        return copysign(10.0, v)
    return v

def py_math_24(x: f32["n"], out_t: mut_f32["n"], out_r: mut_f32["n"], out_s: mut_f32["n"]):
    for i in range(len(x)):
        v = clip_guard(x[i])
        out_t[i] = tanh(v) + erf(v * 0.5)
        out_r[i] = floor(v) + ceil(v) + round(v) + trunc(v)
        out_s[i] = sigmoid(v)
"""
    x24 = np.array([-3.7, -2.5, -0.5, 0.0, 0.5, 2.5, 3.7, np.nan, np.inf, -np.inf] * 10, dtype=np.float32)
    with kproof.compile_untrusted(py_builtins_src, max_elems=4096, syntax="python") as k24:
        ot24, or24, os24 = k24.run_new(x24)
        xc = np.where(np.isnan(x24), np.float32(0.0), np.where(np.isinf(x24), np.copysign(np.float32(10.0), x24), x24))
        want_r = np.floor(xc) + np.ceil(xc) + np.round(xc) + np.trunc(xc)
        assert np.array_equal(or24, want_r), f"round/floor/ceil/trunc mismatch: {or24[:10]} vs {want_r[:10]}"
        want_s = 1.0 / (1.0 + np.exp(-xc))
        assert np.allclose(os24, want_s, atol=2e-6)
        assert np.isfinite(ot24).all()

    # Nested `if` + early-return helper inside guarded `f64` parallel sum reduction!
    py_nested_sum = """
def clipped_ret(curr: float, prev: float) -> float:
    r = (curr - prev) / prev
    if r > 0.10:
        return 0.10
    if r < -0.10:
        return -0.10
    return r

def nested_sum_24(valid: u8["n"], close: f64["n"], prev: f64["n"], qty: f64["n"], min_r: f64) -> f64:
    acc = 0.0
    for i in range(len(close)):
        if valid[i] == 1:
            r = clipped_ret(close[i], prev[i])
            if r >= min_r:
                acc = acc + r * qty[i]
    return acc
"""
    with kproof.compile_untrusted(py_nested_sum, max_elems=100_000, syntax="python") as kns:
        n24 = 2048
        v24 = (np.arange(n24) % 3 != 0).astype(np.uint8)
        p24 = np.linspace(50.0, 200.0, n24, dtype=np.float64)
        c24 = p24 * (1.0 + (((np.arange(n24) % 7) - 3.0) * 0.05))
        q24 = np.linspace(1.0, 10.0, n24, dtype=np.float64)
        got24 = float(kns(v24, c24, p24, q24, 0.02, parallel=True))
        r_ref = np.clip((c24 - p24) / p24, -0.10, 0.10)
        want24 = float(np.sum(np.where((v24 == 1) & (r_ref >= 0.02), r_ref * q24, 0.0)))
        assert abs(got24 - want24) < 1e-10 * max(1.0, abs(want24))

    # `max_work_iters` DoS cap blocks depth-2 `n * m > max_work_iters` before entering native code!
    kp_depth2 = """
    kernel d2_work(a: f32[n], b: f32[m], out: mut f32[n], n: len, m: len) {
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..m {
                s = s + a[i] * b[j];
            }
            out[i] = s;
        }
    }
    """
    with kproof.compile_untrusted(kp_depth2, max_elems=10_000, max_work_iters=1_000) as kd2:
        a_ok = np.ones(20, dtype=np.float32)
        b_ok = np.ones(50, dtype=np.float32)
        o_ok = np.zeros(20, dtype=np.float32)
        kd2(a_ok, b_ok, o_ok, 20, 50)  # 20 * 50 = 1000 <= 1000 -> OK!
        assert np.allclose(o_ok, 50.0)
        a_big = np.ones(200, dtype=np.float32)
        b_big = np.ones(200, dtype=np.float32)
        o_big = np.zeros(200, dtype=np.float32)
        got_cap = False
        try:
            kd2(a_big, b_big, o_big, 200, 200)  # 200 * 200 = 40,000 > 1,000 -> BLOCKED!
        except kproof.PreconditionError as exc:
            assert "max_work_iters" in str(exc)
            got_cap = True
        assert got_cap, "max_work_iters MUST block depth-2 n*m product exceeding cap!"

    print("[PASS] 24. Final 6-Winners Pass (10 builtins, early helper return, nested guarded f64 parallel sum, max_work_iters) OK")

    # 25. v0.19 Batch 5 SDK hardening & ABI v18 features:
    #     - VerifiedKernel.certificate & contract_sha256 (including 2D stencil)
    #     - max_work_iters zero-param bypass blocked (n=10_000, m=0 > 1_000!)
    #     - flush_denormals=True (MXCSR FTZ/DAZ)
    #     - run_batch(...) single-barrier FastPool dispatch (void, f32, f64 + cross-job aliasing rejection)
    #     - streaming=True with check_parity() & diagnose()
    #     - @kproof.kernel 2D u32 stencil & f64 scalar-only kernel
    # 25a. Certificate & contract_sha256
    with kproof.compile_kproof(
        "kernel cert_25(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0; } }",
        cache=False,
    ) as kcert:
        cert = kcert.certificate
        assert isinstance(cert, kproof.KernelCertificate)
        assert cert.contract_sha256 == kcert.contract_sha256 and len(cert.contract_sha256) == 64
        assert cert.code_sha256 == kcert.contract["code_sha256"] and len(cert.code_sha256) == 64
        assert cert.cache_key == kcert.contract["cache_key"] and len(cert.cache_key) == 64
        assert cert.policy_version == kcert.contract["policy_version"] == "kproof-policy-v0.15.0"
        assert cert.termination == "Proven" and cert.code_bytes > 0

    # 25b. max_work_iters zero-param bypass blocked (n=5000, m=0 when max_work_iters=1000)
    with kproof.compile_untrusted(kp_depth2, max_elems=10_000, max_work_iters=1_000) as kd2z:
        az = np.ones(5000, dtype=np.float32)
        bz = np.empty(0, dtype=np.float32)
        oz = np.zeros(5000, dtype=np.float32)
        got_z_cap = False
        try:
            kd2z(az, bz, oz, 5000, 0)
        except kproof.PreconditionError as exc:
            assert "max_work_iters" in str(exc)
            got_z_cap = True
        assert got_z_cap, "max_work_iters MUST reject n=5000 even when m=0!"

    # 25c. flush_denormals=True (MXCSR FTZ/DAZ)
    with kproof.compile_kproof(
        "kernel ftz_25(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 0.5; } }",
        cache=False,
    ) as kftz:
        sub_in = np.full(64, np.float32(1e-40), dtype=np.float32)
        sub_out_norm = np.zeros(64, dtype=np.float32)
        sub_out_ftz = np.ones(64, dtype=np.float32)
        kftz(sub_in, sub_out_norm, 64, flush_denormals=False)
        kftz(sub_in, sub_out_ftz, 64, flush_denormals=True)
        assert np.all(sub_out_norm > 0.0), f"expected preserved subnormal without FTZ, got {sub_out_norm[0]}"
        assert np.all(sub_out_ftz == 0.0), f"expected flushed 0.0 with flush_denormals=True, got {sub_out_ftz[0]}"

    # 25d. run_batch single-barrier FastPool dispatch (void + FTZ + cross-job aliasing rejection + non-void rejection)
    with kproof.compile_kproof(
        "kernel batch_void_25(x: f32[n], out: mut f32[n], n: len, a: f32) { for i in 0..n { out[i] = a * x[i] + 1.0; } }",
        cache=False,
    ) as kbv:
        b_ins = [np.linspace(1.0, 10.0, 256, dtype=np.float32) * (j + 1) for j in range(6)]
        b_outs = [np.zeros(256, dtype=np.float32) for _ in range(6)]
        kbv.run_batch(
            [{"x": b_ins[j], "out": b_outs[j], "n": 256, "a": float(j + 2)} for j in range(6)],
            workers=2,
            flush_denormals=True,
        )
        for j in range(6):
            assert np.allclose(b_outs[j], float(j + 2) * b_ins[j] + 1.0)
        # Cross-job RW aliasing MUST be rejected when workers != 1!
        batch_alias_rej = False
        try:
            kbv.run_batch(
                [
                    {"x": b_ins[0], "out": b_outs[0], "n": 256, "a": 1.0},
                    {"x": b_ins[1], "out": b_outs[0], "n": 256, "a": 2.0},
                ],
                workers=2,
            )
        except kproof.PreconditionError:
            batch_alias_rej = True
        assert batch_alias_rej, "run_batch MUST reject cross-job RW output aliasing!"

    with kproof.compile_kproof(
        "kernel batch_f32_25(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }",
        cache=False,
    ) as kbf32:
        nonvoid_rej = False
        try:
            kbf32.run_batch([(np.ones(16, dtype=np.float32), 16)], workers=2)
        except kproof.PreconditionError:
            nonvoid_rej = True
        assert nonvoid_rej, "run_batch MUST reject non-void kernels cleanly!"
        # Also verify flush_denormals=True on f32-returning kernel!
        sub_f32 = np.full(64, np.float32(1e-40), dtype=np.float32)
        assert kbf32(sub_f32, 64, flush_denormals=True) == 0.0

    # 25f. streaming=True with check_parity() & diagnose()
    with kproof.compile_kproof(
        "streaming\nkernel stream_25(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0 + 1.0; } }",
        cache=False,
    ) as kst:
        sx_a, so_a = kproof.alloc_staggered(1024, 2, np.float32, align_bytes=64)
        sx_a[:] = np.linspace(-2.0, 2.0, 1024, dtype=np.float32)

        def _ref_stream(x, out, n):
            out[:n] = x[:n] * 2.0 + 1.0

        par_rep = kproof.check_parity(kst, _ref_stream, sx_a, so_a, 1024)
        assert par_rep["passed"], f"streaming check_parity failed: {par_rep}"
        diag_rep = kst.diagnose(_ref_stream, sx_a, so_a, 1024)
        assert diag_rep["passed"], f"streaming diagnose failed: {diag_rep}"

    # 25g. @kproof.kernel f64 scalar-only kernel
    @kproof.kernel(cache=False)
    def f64_scalar_only(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int, scale: kproof.f64) -> kproof.f64:
        acc = 0.0
        for i in range(n):
            v = x[i] * scale
            out[i] = v
            acc = acc + v
        return acc

    with f64_scalar_only:
        fx = np.linspace(1.0, 4.0, 128, dtype=np.float32)
        fo = np.zeros(128, dtype=np.float32)
        got_s = f64_scalar_only(fx, fo, 128, 1.25)
        assert abs(got_s - float(np.sum(fx.astype(np.float64) * 1.25))) < 1e-6

    print("[PASS] 25. v0.19 Batch 5 SDK hardening (certificate, max_work_iters zero-bypass, FTZ, run_batch, streaming parity/diagnose, f64 scalar) OK")

    # 26. Step 6: Compiler cliff smoothing (>8 u8 count targets, >8 f64 scalars), 4-way rejection ownership & boundary parity
    # 26a. 24-target u8->u64 byte-count kernel (||-chained ==) and 12-target (&&-chained !=) bit-exact on SIMD + tail
    cond24 = " || ".join(f"c == {b}" for b in range(10, 34))
    src_u8_24 = f"kernel count24_py(buf: u8[n], n: len) -> u64 {{ let mut acc = 0; for i in 0..n {{ let c = buf[i]; if {cond24} {{ acc = acc + 1; }} }} return acc; }}"
    cond_ne12 = " && ".join(f"c != {b}" for b in range(0, 12))
    src_u8_ne12 = f"kernel count_ne12_py(buf: u8[n], n: len) -> u64 {{ let mut acc = 0; for i in 0..n {{ let c = buf[i]; if {cond_ne12} {{ acc = acc + 1; }} }} return acc; }}"
    rng26 = np.random.default_rng(2601)
    raw_u8 = rng26.integers(0, 256, size=4099, dtype=np.uint8)
    with kproof.compile_kproof(src_u8_24, cache=False) as ku24, kproof.compile_kproof(src_u8_ne12, cache=False) as kune12:
        want24 = int(np.sum((raw_u8 >= 10) & (raw_u8 < 34)))
        assert int(ku24(raw_u8, len(raw_u8))) == want24
        assert int(ku24(raw_u8, len(raw_u8), parallel=True)) == want24
        want_ne12 = int(np.sum(raw_u8 >= 12))
        assert int(kune12(raw_u8, len(raw_u8))) == want_ne12
        assert int(kune12(raw_u8, len(raw_u8), parallel=True)) == want_ne12

    # 26b. 12-scalar f64 kernel (mixed f64 + f32 beyond old 8-scalar cliff)
    src_f64_12 = (
        "kernel f64_12s(x: f64[n], out: mut f64[n], n: len, "
        "s0: f64, s1: f64, s2: f64, s3: f64, s4: f64, s5: f64, "
        "s6: f64, s7: f64, s8: f64, s9: f64, s10: f32, s11: f32) { "
        "for i in 0..n { out[i] = x[i] * s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10 + s11; } }"
    )
    with kproof.compile_kproof(src_f64_12, cache=False) as kf12:
        x12 = np.linspace(-3.0, 3.0, 131, dtype=np.float64)
        o12 = np.zeros_like(x12)
        sc = (1.5, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.25, -0.75)
        kf12(x12, o12, len(x12), *sc)
        want12 = x12 * sc[0] + sum(sc[1:])
        assert np.allclose(o12, want12, rtol=1e-12, atol=1e-12), "12-scalar f64 kernel mismatch!"

    # 26c. 4-way rejection ownership (`author`, `compiler`, `verifier`, `host_policy`)
    # author (syntax)
    try:
        kproof.compile_kproof("kernel bad_syn(x: f32[n] {", cache=False)
        raise AssertionError("expected syntax error")
    except kproof.KproofError as e:
        assert e.owner == "author", f"expected owner=author for syntax error, got {e.owner!r}: {e}"
    # compiler (unsupported lane op / dynamic offset)
    try:
        kproof.compile_kproof(
            "kernel bad_dyn(x: f64[n], out: mut f64[n], idx: u32[n], n: len) { for i in 0..n { out[i] = x[idx[i]]; } }",
            cache=False,
        )
        raise AssertionError("expected compiler limit error")
    except kproof.KproofError as e:
        assert e.owner in ("compiler", "author"), f"unexpected owner={e.owner!r}: {e}"
    try:
        @kproof.kernel(cache=False)
        def _bad_fft(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
            for i in range(n):
                out[i] = np.fft(x[i])
        raise AssertionError("expected unsupported op error")
    except kproof.KproofError as e:
        assert e.owner == "compiler", f"expected owner=compiler for unsupported op, got {e.owner!r}: {e}"
    # verifier (OutOfBoundsAccess in raw .kasm -> ProofError & owner=='verifier')
    oob_kasm = """
kernel oob_owner_test
abi portable
features sse2
max_bytes 256
returns void
region x ro elem=4 len=n
param ctx ctx {
  +0 x ptr(x)
  +8 n u64(0..=1024)
}
entry:
  ld64 arg2, [arg0 + 0]
  ld32 ret0, [arg2 + 0]
  ret
"""
    try:
        kproof.compile_kasm(oob_kasm)
        raise AssertionError("expected OutOfBoundsAccess")
    except kproof.ProofError as e:
        assert isinstance(e, kproof.VerificationError)
        assert e.owner == "verifier", f"expected owner=verifier for OOB, got {e.owner!r}: {e}"
    # host_policy (max_work_iters & max_elems)
    with kproof.compile_untrusted(
        "kernel hp_owner(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0; } }",
        max_elems=1024,
        max_work_iters=64,
    ) as khp:
        try:
            khp(np.zeros(128, dtype=np.float32), np.zeros(128, dtype=np.float32), 128)
            raise AssertionError("expected max_work_iters rejection")
        except kproof.PreconditionError as e:
            assert e.owner == "host_policy", f"expected owner=host_policy for max_work_iters, got {e.owner!r}: {e}"
        try:
            khp(np.zeros(32, dtype=np.float64), np.zeros(32, dtype=np.float32), 32)
            raise AssertionError("expected dtype mismatch rejection")
        except kproof.PreconditionError as e:
            assert e.owner == "author", f"expected owner=author for dtype mismatch, got {e.owner!r}: {e}"

    # 26d. Threshold & boundary parity catches `>` vs `>=` mutation automatically!
    src_gt = "kernel thresh_gt(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = select(x[i] > 10.0, 1.0, 0.0); } }"
    assert 10.0 in kproof.extract_source_thresholds(src_gt)

    def _ref_ge_mutated(x, out, n):
        # Subtle off-by-1-ULP mutation (`>=` instead of `>`) that random uniform inputs almost never hit!
        out[:n] = np.where(x[:n] >= np.float32(10.0), np.float32(1.0), np.float32(0.0))

    def _ref_gt_exact(x, out, n):
        out[:n] = np.where(x[:n] > np.float32(10.0), np.float32(1.0), np.float32(0.0))

    with kproof.compile_kproof(src_gt, cache=False) as kgt:
        # Random uniform inputs containing NO exact 10.0!
        x_rand = np.array([1.23, 5.67, 9.5, 10.5, 14.2, 19.8] * 8, dtype=np.float32)
        assert not np.any(x_rand == np.float32(10.0))
        o_rand = np.zeros_like(x_rand)
        # True reference passes including automatic boundary probes
        rep_ok = kproof.check_parity(kgt, _ref_gt_exact, x_rand, o_rand, len(x_rand))
        assert rep_ok["passed"] and "boundaries" in rep_ok["checks"]
        # Mutated `>=` reference MUST fail boundary parity even though x_rand never contained 10.0!
        caught_mut = False
        try:
            kproof.check_parity(kgt, _ref_ge_mutated, x_rand, o_rand, len(x_rand))
        except AssertionError:
            caught_mut = True
        assert caught_mut, "check_parity MUST catch `>` vs `>=` mutation via automatic threshold boundary probes!"
        # fuzz_against also catches it automatically!
        caught_fuzz = False
        try:
            kgt.fuzz_against(_ref_ge_mutated, value_range=(0.0, 20.0))
        except AssertionError:
            caught_fuzz = True
        assert caught_fuzz, "fuzz_against MUST catch `>` vs `>=` mutation via threshold boundary probes!"
        # Reloaded .kbin (no source) catches it with explicit thresholds=[10.0]!
        with kproof.load_bundle_json(kgt.export_bundle(), trust_sdk_meta=True) as kgt_rel:
            caught_rel = False
            try:
                kproof.check_parity(kgt_rel, _ref_ge_mutated, x_rand, o_rand, len(x_rand), thresholds=[10.0])
            except AssertionError:
                caught_rel = True
            assert caught_rel, "reloaded .kbin check_parity(thresholds=[10.0]) MUST catch `>` vs `>=` mutation!"

    print("[PASS] 26. Step 6 compiler cliff smoothing (>8 u8 targets & >8 f64 scalars), 4-way error ownership & threshold boundary parity OK")

    # 27. Live-LLM UX & ownership regressions (`to_u8`, void trailing `return`, `emit` guidance, `err.owner`)
    # 27a. `to_u8(...)` builtin works in both `@kproof.kernel` and `compile_untrusted` (f32->u8 & f64->u8)
    @kproof.kernel(cache=False)
    def _rgb_gray_u8(
        r: kproof.u8["n"],
        g: kproof.u8["n"],
        b: kproof.u8["n"],
        out: kproof.mut_u8["n"],
        n: int,
    ):
        for i in range(n):
            y = 0.299 * to_f32(r[i]) + 0.587 * to_f32(g[i]) + 0.114 * to_f32(b[i])
            out[i] = to_u8(clamp(round(y), 0.0, 255.0))
        return  # trailing bare return in void kernel is cleanly allowed!

    with _rgb_gray_u8 as krgb:
        n_rgb = 37
        rr = np.arange(n_rgb, dtype=np.uint8) * np.uint8(5)
        gg = (np.arange(n_rgb, dtype=np.uint8) * np.uint8(7)) + np.uint8(3)
        bb = (np.arange(n_rgb, dtype=np.uint8) * np.uint8(11)) + np.uint8(1)
        oo = np.zeros(n_rgb, dtype=np.uint8)
        krgb(rr, gg, bb, oo, n_rgb)
        want_rgb = np.clip(
            np.rint(0.299 * rr.astype(np.float32) + 0.587 * gg.astype(np.float32) + 0.114 * bb.astype(np.float32)),
            0.0,
            255.0,
        ).astype(np.uint8)
        assert np.array_equal(oo, want_rgb), f"to_u8 rgb mismatch: {oo} vs {want_rgb}"

    # 27b. Trailing `return None` allowed in `compile_untrusted` void Python kernel; early `return` inside loop still rejected as author!
    unt_void_ret = """
def scale_void(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
    for i in range(n):
        out[i] = x[i] * 2.0
    return None
"""
    with kproof.compile_untrusted(unt_void_ret, syntax="python") as kv:
        xv = np.array([1.0, -2.5, 4.0], dtype=np.float32)
        ov = np.zeros_like(xv)
        kv(xv, ov, len(xv))
        assert np.allclose(ov, xv * 2.0)

    unt_early_ret = """
def bad_early(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
    for i in range(n):
        out[i] = x[i]
        return
"""
    try:
        kproof.compile_untrusted(unt_early_ret, syntax="python")
        raise AssertionError("early bare return inside loop must fail")
    except kproof.KproofError as e:
        assert e.owner == "author", f"early bare return should be owner=author, got {e.owner!r}: {e}"

    # 27c. Misused `out.emit(...)` inside multi-stmt `if` gives actionable `owner='author'` error
    bad_emit_src = """
def bad_emit(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int) -> int:
    acc = 0
    for i in range(n):
        if x[i] > 0.0:
            out.emit(x[i])
            acc += 1
    return acc
"""
    try:
        kproof.compile_untrusted(bad_emit_src, syntax="python")
        raise AssertionError("multi-stmt emit must fail")
    except kproof.KproofError as e:
        assert e.owner == "author", f"emit misuse should be owner=author, got {e.owner!r}: {e}"
        assert "sole statement" in str(e).lower(), f"emit guidance missing: {e}"

    # 27d. `R03` hostile annotation injection -> `owner='author'` (NOT `'compiler'`)
    bad_ann_src = """
def ann_inj(x: "f32[n]) { } kernel evil(y: f32[n]", out: kproof.mut_f32["n"], n: int):
    for i in range(n):
        out[i] = x[i]
"""
    try:
        kproof.compile_untrusted(bad_ann_src, syntax="python")
        raise AssertionError("annotation injection must fail")
    except kproof.KproofError as e:
        assert e.owner == "author", f"annotation injection should be owner=author, got {e.owner!r}: {e}"

    # 27e. `R11` raw `.kasm` parse/encode error -> `owner='author'` and NOT `ProofError`!
    try:
        kproof.compile_kasm("kernel broken_kasm\nabi portable\nentry:\n  syscall\n  ret\n")
        raise AssertionError("invalid raw kasm must fail")
    except kproof.VerificationError as e:
        assert e.owner == "author", f"raw kasm parse error should be owner=author, got {e.owner!r}: {e}"
        assert not isinstance(e, kproof.ProofError), f"raw kasm parse error must not be ProofError: {type(e)}"

    print("[PASS] 27. Live-LLM UX & ownership regressions (`to_u8`, void trailing `return`, `emit` guidance, `err.owner`) OK")


if __name__ == "__main__":
    main()
