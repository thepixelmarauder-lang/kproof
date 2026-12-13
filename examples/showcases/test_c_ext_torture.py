"""Dedicated torture & refcount-leak test for the CPython `_kproof_ext.c` vectorcall fast path.

Tests hostile Python protocol hooks (`__index__`, `__float__`, `__buffer__`) that re-entrantly
call `close()` or raise custom exceptions mid-call, refcount stability across thousands of
passing and failing fast-path invocations, strict precondition enforcement, and multi-threaded
GIL-release + `close()` UAF races directly through positional vectorcall arguments.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
from pathlib import Path

import numpy as np

if not os.environ.get("KPROOF_PREFER_PYTHONPATH"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import kproof


class CustomHookError(RuntimeError):
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Torture-test `_kproof_ext.c` vectorcall safety & refcounts.")
    ap.add_argument("--require-c-ext", action="store_true", help="Fail if `_kproof_ext` C extension is not active.")
    args = ap.parse_args()

    doc = kproof.doctor()
    has_ext = bool(doc.get("fast_c_ext"))
    print(f"[_kproof_ext torture] fast_c_ext={has_ext} ({doc.get('fast_c_ext_hint')})")
    if args.require_c_ext and not has_ext:
        raise AssertionError(f"--require-c-ext specified, but `_kproof_ext` is not active: {doc}")

    saxpy_kp = """
    kernel torture_saxpy(x: f32[n], y: mut f32[n], n: len(0..=100000), a: f32) {
        for i in 0..n {
            y[i] = a * x[i] + y[i];
        }
    }
    """

    # 1. Hostile `__index__` re-entrantly calls `kern.close()` mid-vectorcall (must fail cleanly, 0 crash/UAF)
    k1 = kproof.compile_kproof(saxpy_kp, cache=False)
    x = np.ones(16, dtype=np.float32)
    y = np.zeros(16, dtype=np.float32)

    class EvilIndexCloser:
        def __index__(self) -> int:
            k1.close()
            return 16

    closed_err = False
    try:
        k1(x, y, EvilIndexCloser(), 2.0)
    except kproof.KproofError:
        closed_err = True
    assert closed_err, "Re-entrant close() inside __index__ must raise KproofError"
    still_closed = False
    try:
        k1(x, y, 16, 2.0)
    except kproof.KproofError:
        still_closed = True
    assert still_closed, "Kernel must remain closed after re-entrant close()"

    # 2. Hostile `__float__` re-entrantly calls `kern.close()` AFTER Py_buffer views are acquired!
    k2 = kproof.compile_kproof(saxpy_kp, cache=False)

    class EvilFloatCloser:
        def __float__(self) -> float:
            k2.close()
            return 2.0

    closed_err2 = False
    try:
        k2(x, y, 16, EvilFloatCloser())
    except kproof.KproofError:
        closed_err2 = True
    assert closed_err2, "Re-entrant close() inside __float__ must raise KproofError and release buffers"
    # Verify buffers were cleanly released (resizing/mutating y must not fail with BufferError)
    y_check = bytearray(64)
    k2b = kproof.compile_kproof(saxpy_kp, cache=False)

    class EvilFloatCloser2:
        def __float__(self) -> float:
            k2b.close()
            return 1.5

    try:
        k2b(x, np.frombuffer(y_check, dtype=np.float32), 16, EvilFloatCloser2())
    except kproof.KproofError:
        pass
    y_check.extend(b"\x00\x00\x00\x00")  # Raises BufferError if any Py_buffer view leaked!
    print("[PASS] 1. Re-entrant close() in __index__ & __float__ (0 UAF, 0 buffer view leaks)")

    # 3. Hostile exceptions inside `__index__` and `__float__` propagate cleanly with 0 leaks
    with kproof.compile_kproof(saxpy_kp, cache=False) as k3:
        class BoomIndex:
            def __index__(self) -> int:
                raise CustomHookError("boom index")

        class BoomFloat:
            def __float__(self) -> float:
                raise CustomHookError("boom float")

        # Note: _kproof_ext maps non-indexable to PreconditionError; __float__ propagates CustomHookError
        caught_idx = False
        try:
            k3(x, y, BoomIndex(), 1.0)
        except (CustomHookError, kproof.PreconditionError):
            caught_idx = True
        assert caught_idx

        caught_flt = False
        try:
            k3(x, y, 16, BoomFloat())
        except CustomHookError:
            caught_flt = True
        assert caught_flt
    print("[PASS] 2. Hostile __index__ / __float__ exception propagation OK")

    # 4. Strict precondition matrix directly on positional vectorcall fast path
    with kproof.compile_kproof(saxpy_kp, cache=False) as k4:
        # 4a. bool length rejected
        for bad_n in (True, False, -1, 100001, 2.5):
            ok_rej = False
            try:
                k4(x, y, bad_n, 1.0)
            except kproof.PreconditionError:
                ok_rej = True
            assert ok_rej, f"Expected PreconditionError for bad length {bad_n!r}"

        # 4b. Read-only output buffer rejected
        y_ro = y.copy()
        y_ro.flags.writeable = False
        ro_rej = False
        try:
            k4(x, y_ro, 16, 1.0)
        except kproof.PreconditionError:
            ro_rej = True
        assert ro_rej, "Read-only output buffer must be rejected"

        # 4c. Big-endian >f4 and complex/bool buffers rejected
        for bad_arr in (
            np.ones(16, dtype=">f4"),
            np.ones(16, dtype=np.bool_),
            np.ones(16, dtype=np.float16),
            np.ones(16, dtype=np.complex64),
        ):
            fmt_rej = False
            try:
                k4(bad_arr, y, 16, 1.0)
            except kproof.PreconditionError:
                fmt_rej = True
            assert fmt_rej, f"Bad dtype {bad_arr.dtype} must be rejected"

        # 4d. Aliasing (same buffer for x and y) rejected
        alias_rej = False
        try:
            k4(y, y, 16, 1.0)
        except kproof.PreconditionError:
            alias_rej = True
        assert alias_rej, "Aliasing x and y must be rejected"

        # 4e. Refcount leak invariance across 5,000 passing + 5,000 failing fast-path calls
        # Warm up once
        k4(x, y, 16, 1.0)
        gc.collect()
        rc_k0 = sys.getrefcount(k4)
        rc_x0 = sys.getrefcount(x)
        rc_y0 = sys.getrefcount(y)
        for _ in range(5000):
            k4(x, y, 16, 1.0)
        for _ in range(5000):
            try:
                k4(y, y, 16, 1.0)
            except kproof.PreconditionError:
                pass
        gc.collect()
        rc_k1 = sys.getrefcount(k4)
        rc_x1 = sys.getrefcount(x)
        rc_y1 = sys.getrefcount(y)
        assert rc_k1 == rc_k0, f"Kernel refcount leaked: {rc_k0} -> {rc_k1}"
        assert rc_x1 == rc_x0, f"x buffer refcount leaked: {rc_x0} -> {rc_x1}"
        assert rc_y1 == rc_y0, f"y buffer refcount leaked: {rc_y0} -> {rc_y1}"
    print("[PASS] 3. Precondition matrix + 10,000-call zero-refcount-leak check OK")

    # 5. Multi-threaded GIL-release (`max_req_bytes >= 16384`) + concurrent close() UAF torture
    big_n = 16384
    bx = np.ones(big_n, dtype=np.float32)
    clean_rejects = 0
    for _round in range(20):
        kr = kproof.compile_kproof(saxpy_kp, cache=False)
        barrier = threading.Barrier(7)
        errs = []

        def worker(tid: int) -> None:
            nonlocal clean_rejects
            by = np.zeros(big_n, dtype=np.float32)
            barrier.wait()
            for _ in range(15):
                try:
                    kr(bx, by, big_n, 2.0)
                except kproof.KproofError:
                    clean_rejects += 1
                    return
                except Exception as exc:
                    errs.append(exc)
                    return

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        barrier.wait()
        kr.close()
        for t in threads:
            t.join()
        assert not errs, f"Unexpected worker exceptions during close race: {errs}"
    print(f"[PASS] 4. 6-thread GIL-release + concurrent close() UAF torture (20 rounds, {clean_rejects} clean rejects, 0 crashes)")

    # 6. Codex Perf Win #1: Inferred-length C vectorcall fast path + float overflow clamp + `_configure_fast` hardening
    with kproof.compile_kproof(saxpy_kp, cache=False) as k5:
        x64 = np.arange(64, dtype=np.float32)
        y64 = np.ones(64, dtype=np.float32)
        y64_ref = y64.copy()
        # Omit `n` -> 3 positional args `(x, y, a)` routed through inferred-length vectorcall!
        k5(x64, y64, 2.5)
        k5(x64, y64_ref, 64, 2.5)
        assert np.allclose(y64, y64_ref), "Inferred-length vectorcall diverged from explicit-length call!"

        # Wave 6 P0 #7: Mismatched buffer lengths MUST raise PreconditionError when `n` is omitted
        # (silent truncation is rejected; explicit `n=32` still works cleanly!)
        x32 = np.full(32, 3.0, dtype=np.float32)
        y64_min = np.zeros(64, dtype=np.float32)
        mm_rej = False
        try:
            k5(x32, y64_min, 2.0)
        except kproof.PreconditionError:
            mm_rej = True
        assert mm_rej, "Mismatched buffer lengths with omitted `n` MUST raise PreconditionError!"
        k5(x32, y64_min, 32, 2.0)
        assert np.allclose(y64_min[:32], 6.0) and np.all(y64_min[32:] == 0.0), "Explicit partial length failed!"

        # Bounds check on inferred length (> max_u64 = 100000)
        x_over = np.zeros(100001, dtype=np.float32)
        y_over = np.zeros(100001, dtype=np.float32)
        over_rej = False
        try:
            k5(x_over, y_over, 1.0)
        except kproof.PreconditionError:
            over_rej = True
        assert over_rej, "Inferred length > max_u64 must raise PreconditionError!"

        # Aliasing & read-only rejection on inferred-length path
        alias_short_rej = False
        try:
            k5(y64, y64, 1.0)
        except kproof.PreconditionError:
            alias_short_rej = True
        assert alias_short_rej, "Inferred-length aliasing must raise PreconditionError!"

        y64_ro = y64.copy()
        y64_ro.flags.writeable = False
        ro_short_rej = False
        try:
            k5(x64, y64_ro, 1.0)
        except kproof.PreconditionError:
            ro_short_rej = True
        assert ro_short_rej, "Inferred-length read-only output must raise PreconditionError!"

        # Finite double > FLT_MAX clamps cleanly to +inf / -inf without UBSan float-cast-overflow
        y_ovf = np.zeros(8, dtype=np.float32)
        k5(np.ones(8, dtype=np.float32), y_ovf, 1e308)
        assert np.all(np.isposinf(y_ovf)), f"Expected +inf on 1e308 f32 clamp, got {y_ovf}"
        y_ovf2 = np.zeros(8, dtype=np.float32)
        k5(np.ones(8, dtype=np.float32), y_ovf2, -1e308)
        assert np.all(np.isneginf(y_ovf2)), f"Expected -inf on -1e308 f32 clamp, got {y_ovf2}"

        # Refcount invariance across 5,000 passing + 5,000 failing inferred-length calls
        k5(x64, y64, 1.0)
        gc.collect()
        rc_k0, rc_x0, rc_y0 = sys.getrefcount(k5), sys.getrefcount(x64), sys.getrefcount(y64)
        for _ in range(5000):
            k5(x64, y64, 1.0)
        for _ in range(5000):
            try:
                k5(y64, y64, 1.0)
            except kproof.PreconditionError:
                pass
        gc.collect()
        assert sys.getrefcount(k5) == rc_k0, "Inferred-length kernel refcount leaked!"
        assert sys.getrefcount(x64) == rc_x0, "Inferred-length x refcount leaked!"
        assert sys.getrefcount(y64) == rc_y0, "Inferred-length y refcount leaked!"

        # `_configure_fast` re-configuration & non-tuple validation (when C ext active)
        if has_ext and hasattr(k5, "_configure_fast"):
            reconf_rej = False
            try:
                k5._configure_fast(1, 64, 0, 1, [], [], [], [], kproof.PreconditionError, kproof.KproofError)
            except RuntimeError:
                reconf_rej = True
            assert reconf_rej, "_configure_fast must refuse re-configuration on already-configured kernel!"
            ext_mod = kproof._KPROOF_EXT
            bad_spec_rej = False
            try:
                ext_mod.make_fast_caller(1, 64, 0, 1, [123], [], [], [], kproof.PreconditionError, kproof.KproofError)
            except TypeError:
                bad_spec_rej = True
            assert bad_spec_rej, "make_fast_caller must reject non-tuple spec items with TypeError (not crash)!"
            # B4: ABI v4 removed raw function-pointer argument; old 11-arg form with raw fn_addr must fail TypeError!
            raw_fn_rej = False
            try:
                ext_mod.make_fast_caller(1, 1, 64, 0, 1, [], [], [], [], kproof.PreconditionError, kproof.KproofError)
            except TypeError:
                raw_fn_rej = True
            assert raw_fn_rej, "B4: make_fast_caller must reject legacy raw fn_addr positional layout!"
    print("[PASS] 5. Inferred-length C vectorcall fast path + f32 overflow clamp + _configure_fast hardening OK")

    # ------------------------------------------------------------------
    # 6. ABI v4 + sdk_meta_sha256 tamper rejection
    # ------------------------------------------------------------------
    if has_ext:
        assert int(getattr(kproof._KPROOF_EXT, "EXT_ABI_VERSION", 0)) >= 5, "Expected _kproof_ext ABI v5!"

    import weakref as _weakref

    @kproof.kernel(cache=False)
    def p_add1(x: kproof.f32["n"], out: kproof.mut_f32["n"], n: int):
        for i in range(n):
            out[i] = x[i] + 1.0

    with p_add1:
        # `sdk_meta_sha256` tamper rejection via Python `load_bundle_json`
        import json as _json
        b_obj = _json.loads(p_add1.export_bundle())
        assert "sdk_meta_sha256" in b_obj, "export_bundle() must include sdk_meta_sha256!"
        b_obj["sdk_meta"]["streaming"] = True
        tamper_rej = False
        try:
            kproof.load_bundle_json(_json.dumps(b_obj))
        except kproof.VerificationError:
            tamper_rej = True
        assert tamper_rej, "load_bundle_json must reject tampered sdk_meta via sdk_meta_sha256!"
    print("[PASS] 6. ABI v4 & sdk_meta_sha256 tamper rejection OK")

    # ------------------------------------------------------------------
    # 7. par_mode=3 C-ext parallel compaction + kproof.summarize_slice torture & refcount check
    # ------------------------------------------------------------------
    cmp_src = """
    kernel cmp_torture(x: f32[n], out: mut f32[n], n: len, thr: f32) -> u64 {
        for i in 0..n {
            if x[i] > thr {
                emit(out, x[i]);
            }
        }
    }
    """
    with kproof.compile_kproof(cmp_src, cache=False) as k_cmp:
        cx = np.linspace(-50.0, 50.0, 16_384, dtype=np.float32)
        co_1c = np.zeros_like(cx)
        co_mc = np.zeros_like(cx)
        co_kw = np.zeros_like(cx)
        c1 = k_cmp(cx, co_1c, 16_384, 10.0, parallel=False)
        cm = k_cmp(cx, co_mc, 16_384, 10.0, parallel=True)
        ck = k_cmp(x=cx, out=co_kw, thr=10.0, parallel="auto")
        assert c1 == cm == ck, f"par_mode=3 count mismatch: {c1} vs {cm} vs {ck}"
        assert np.array_equal(co_1c[:c1], co_mc[:cm]) and np.array_equal(co_1c[:c1], co_kw[:ck])

        # Aliasing & read-only rejection on par_mode=3 path
        co_ro = co_mc.copy()
        co_ro.flags.writeable = False
        for lbl, bad_cmp in (
            ("alias", lambda: k_cmp(co_mc, co_mc, 16_384, 10.0, parallel=True)),
            ("ro", lambda: k_cmp(cx, co_ro, 16_384, 10.0, parallel=True)),
            ("reduce+compact", lambda: k_cmp.run_parallel(cx, co_mc, 16_384, 10.0, reduce="sum", compact=True)),
        ):
            rej = False
            try:
                bad_cmp()
            except kproof.PreconditionError:
                rej = True
            assert rej, f"par_mode=3 must reject {lbl}!"

        # Refcount invariance across 2,000 passing + 2,000 failing par_mode=3 calls
        gc.collect()
        rc_kc0, rc_cx0, rc_co0 = sys.getrefcount(k_cmp), sys.getrefcount(cx), sys.getrefcount(co_mc)
        for _ in range(2000):
            k_cmp(cx, co_mc, 16_384, 10.0, parallel=True)
        for _ in range(2000):
            try:
                k_cmp(co_mc, co_mc, 16_384, 10.0, parallel=True)
            except kproof.PreconditionError:
                pass
        gc.collect()
        assert sys.getrefcount(k_cmp) == rc_kc0, "par_mode=3 kernel refcount leaked!"
        assert sys.getrefcount(cx) == rc_cx0, "par_mode=3 input refcount leaked!"
        assert sys.getrefcount(co_mc) == rc_co0, "par_mode=3 output refcount leaked!"

    print("[PASS] 7. par_mode=3 C-ext compaction & zero-refcount-leak OK")

    # 8. Final Adversarial Sweep Regressions (P1 #8/#9, P2 #15)
    # 8d. P1 #8: saxpy(x, y, 2) with Python int scalar and omitted auto-length `n`
    with kproof.compile_kproof(
        "kernel saxpy_i(x: f32[n], y: mut f32[n], n: len, alpha: f32) { for i in 0..n { y[i] = alpha * x[i] + y[i]; } }",
        cache=False,
    ) as ksax:
        sx = np.arange(32, dtype=np.float32)
        sy1 = np.ones(32, dtype=np.float32)
        ksax(sx, sy1, 2)  # C vectorcall path with Python int `2`
        assert np.allclose(sy1, 2.0 * sx + 1.0)
        sy2 = np.ones(32, dtype=np.float32)
        ksax(sx, sy2, 2, parallel=False)  # Python fallback path with Python int `2`
        assert np.allclose(sy2, 2.0 * sx + 1.0)
        sy3 = np.ones(32, dtype=np.float32)
        ksax(sx, sy3, 16, alpha=2)  # explicit n=16 + kwarg alpha=2 must NOT skip n
        assert np.allclose(sy3[:16], 2.0 * sx[:16] + 1.0) and np.allclose(sy3[16:], 1.0)

    # 8e. v0.19 128-slot expansion: 17-pointer AND 34-pointer (>512 disjoint pairs, heap DisjPair*)
    # kernels run cleanly on native FastPool with parallel="auto" and parallel=True!
    params_17 = ", ".join(f"a{i}: f32[n]" for i in range(16)) + ", out: mut f32[n], n: len"
    sum_17 = " + ".join(f"a{i}[i]" for i in range(16))
    with kproof.compile_kproof(
        f"kernel k17p({params_17}) {{ for i in 0..n {{ out[i] = {sum_17}; }} }}",
        cache=False,
    ) as k17p:
        ins17 = [np.full(16384, float(i + 1), dtype=np.float32) for i in range(16)]
        out17 = np.zeros(16384, dtype=np.float32)
        k17p(*ins17, out17, 16384, parallel="auto")
        assert np.allclose(out17, float(sum(range(1, 17))))
        out17[:] = 0.0
        k17p(*ins17, out17, 16384, parallel=True, workers=2)
        assert np.allclose(out17, float(sum(range(1, 17))))

    # 8g. P2 #15: Custom exceptions from __index__/__buffer__ propagate cleanly (never masked as PreconditionError!)
    class MyHostileErr(Exception):
        pass

    class BadIdxObj:
        def __index__(self):
            raise MyHostileErr("boom-index")

    class BadBufObj:
        def __buffer__(self, flags):
            raise MyHostileErr("boom-buffer")

    with kproof.compile_kproof(
        "kernel k_prop(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        cache=False,
    ) as kprop:
        px = np.ones(8, dtype=np.float32)
        po = np.zeros(8, dtype=np.float32)
        caught_idx = False
        try:
            kprop(px, po, BadIdxObj())
        except MyHostileErr:
            caught_idx = True
        assert caught_idx, "Custom exception in __index__ must propagate unaltered!"
        caught_buf = False
        try:
            kprop(BadBufObj(), po, 8)
        except MyHostileErr:
            caught_buf = True
        assert caught_buf, "Custom exception in __buffer__ must propagate unaltered!"

    print("[PASS] 8. Final adversarial C-ext regressions (P1 #8/#9, P2 #15) OK")

    # 9. v0.19 C-ext hardening: 34-pointer & 40-pointer heap DisjPair* (660 pairs)
    params_34 = ", ".join(f"a{i}: f32[n]" for i in range(18)) + ", " + ", ".join(f"o{i}: mut f32[n]" for i in range(16)) + ", n: len"
    body_34 = "\n".join(f"            o{i}[i] = a{i}[i] + a{(i + 2) % 18}[i];" for i in range(16))
    with kproof.compile_kproof(
        f"kernel k34_disj({params_34}) {{\n        for i in 0..n {{\n{body_34}\n        }}\n    }}",
        cache=False,
    ) as k34:
        # 16 rw * 18 ro + C(16,2) = 288 + 120 = 408 pairs; test 24 rw + 16 ro -> 24*16 + C(24,2) = 384 + 276 = 660 > 512!
        ins34 = [np.full(4096, float(i + 1), dtype=np.float32) for i in range(18)]
        outs34 = [np.zeros(4096, dtype=np.float32) for _ in range(16)]
        k34(*ins34, *outs34, 4096, parallel=True, workers=2)
        for i in range(16):
            assert np.allclose(outs34[i], float((i + 1) + (((i + 2) % 18) + 1)))

    params_40 = ", ".join(f"a{i}: f32[n]" for i in range(16)) + ", " + ", ".join(f"o{i}: mut f32[n]" for i in range(24)) + ", n: len"
    body_40 = "\n".join(f"            o{i}[i] = a{i % 16}[i] + {float(i)};" for i in range(24))
    with kproof.compile_kproof(
        f"kernel k40_heap_disj({params_40}) {{\n        for i in 0..n {{\n{body_40}\n        }}\n    }}",
        cache=False,
    ) as k40:
        # 24 rw * 16 ro + C(24, 2) = 384 + 276 = 660 > 512 disjoint pairs!
        ins40 = [np.full(2048, float(i + 1), dtype=np.float32) for i in range(16)]
        outs40 = [np.zeros(2048, dtype=np.float32) for _ in range(24)]
        for _ in range(20):
            k40(*ins40, *outs40, 2048, parallel=True, workers=2)
        for i in range(24):
            assert np.allclose(outs40[i], float((i % 16) + 1 + i))
        # Verify aliasing between out[23] and in[15] is still caught cleanly!
        alias40_rej = False
        try:
            outs40_bad = list(outs40)
            outs40_bad[23] = ins40[15]
            k40(*ins40, *outs40_bad, 2048, parallel=True, workers=2)
        except kproof.PreconditionError:
            alias40_rej = True
        assert alias40_rej, "Heap DisjPair* (660 pairs) MUST catch aliasing on pair #660!"
    gc.collect()
    print("[PASS] 9. v0.19 C-ext hardening (40-ptr/660-pair heap DisjPair* + aliasing check) OK")

    # 10. Wave 1 Step 2: FastCallerBase cyclic GC, PEP 3118 buffer matrix, C-ext vs ctypes parity,
    #     run_batch/flush_denormals, KPROOF_UNTRUSTED_BUNDLES=1!
    import array as _array
    import os as _os_w1

    # 10a. FastCallerBase cyclic GC collection (verifies Py_TPFLAGS_HAVE_GC + tp_traverse + tp_clear!)
    k_gc_fc = kproof.compile_kproof(
        "kernel k_gc_fc(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0; } }",
        cache=False,
    )
    k_gc_fc._self_cycle = k_gc_fc
    w_fc = _weakref.ref(k_gc_fc)
    del k_gc_fc
    gc.collect()
    assert w_fc() is None, "FastCallerBase reference cycle was not collected by cyclic GC!"

    # 10e. PEP 3118 buffer matrix + C-ext vs pure-ctypes differential parity!
    with kproof.compile_kproof(
        "kernel buf_scale(x: f32[n], out: mut f32[n], n: len, s: f32) { for i in 0..n { out[i] = x[i] * s; } }",
        cache=False,
    ) as kbuf:
        x_base = np.arange(32, dtype=np.float32)
        # memoryview(ndarray) & array.array('f') & writable bytearray viewed as f32 memoryview
        out_mv_arr = np.zeros(32, dtype=np.float32)
        kbuf(memoryview(x_base), memoryview(out_mv_arr), 32, 2.5)
        assert np.allclose(out_mv_arr, x_base * 2.5)

        arr_f_in = _array.array("f", x_base.tolist())
        arr_f_out = _array.array("f", [0.0] * 32)
        kbuf(arr_f_in, arr_f_out, 32, 3.0)
        assert np.allclose(np.frombuffer(arr_f_out, dtype=np.float32), x_base * 3.0)

        # Read-only bytes & read-only memoryview as RW output MUST fail with PreconditionError
        ro_bytes = bytes(32 * 4)
        ro_arr = x_base.copy()
        ro_arr.flags.writeable = False
        for bad_out in (ro_bytes, memoryview(ro_bytes), memoryview(ro_arr)):
            rej_ro = False
            try:
                kbuf(x_base, bad_out, 32, 1.0)
            except kproof.PreconditionError:
                rej_ro = True
            assert rej_ro, f"read-only buffer {type(bad_out)} MUST be rejected for RW output!"

        # Non-contiguous Fortran order, negative stride, 0-dim scalar array, unaligned view
        f_mat = np.asfortranarray(np.arange(64, dtype=np.float32).reshape(8, 8))
        neg_str = x_base[::-1]
        zero_d = np.array(1.0, dtype=np.float32)
        raw_u8 = np.zeros(32 * 4 + 1, dtype=np.uint8)
        unaligned_f32 = np.ndarray((32,), dtype=np.float32, buffer=raw_u8.data, offset=1)
        for bad_in in (f_mat, neg_str, zero_d):
            rej_nc = False
            try:
                kbuf(bad_in, out_mv_arr, 32, 1.0)
            except kproof.PreconditionError:
                rej_nc = True
            assert rej_nc, "non-contiguous/negative-stride/0-dim input MUST raise PreconditionError!"
        # Unaligned f32 buffer (offset +1 byte): align=1 kernel runs cleanly, while align=16 kernel MUST reject!
        unaligned_f32[:] = x_base
        out_mv_arr[:] = 0.0
        kbuf(unaligned_f32, out_mv_arr, 32, 2.0)
        assert np.allclose(out_mv_arr, x_base * 2.0), "align=1 kernel must handle 1-byte-unaligned f32 cleanly!"
        with kproof.compile_kasm(
            "kernel k_al16\nabi portable\nreturns void\nregion x_r ro elem=4 len=n align=16\n"
            "param ctx ctx {\n  +0 x ptr(x_r)\n  +8 n u64(0..=1024)\n}\ncode:\n  ret\n"
        ) as kal16:
            rej_ua = False
            try:
                kal16(unaligned_f32, 32)
            except kproof.PreconditionError:
                rej_ua = True
            assert rej_ua, "1-byte-unaligned f32 buffer MUST be rejected by align=16 contract!"

        # Differential C-ext vs pure-Python/ctypes (_call_py) parity
        out_c = np.zeros(32, dtype=np.float32)
        out_py = np.zeros(32, dtype=np.float32)
        kbuf(x_base, out_c, 32, 4.25)
        kbuf._call_py(x_base, out_py, 32, 4.25)
        assert np.array_equal(out_c, out_py), "C-ext and pure-ctypes _call_py diverged!"

        # 10f. run_batch + hostile close-during-batch + flush_denormals
        outs_b = [np.zeros(32, dtype=np.float32) for _ in range(4)]
        kbuf.run_batch([(x_base, outs_b[i], 32, float(i + 1)) for i in range(4)], workers=2)
        for i in range(4):
            assert np.allclose(outs_b[i], x_base * float(i + 1))

        # flush_denormals via run_batch
        sub_x = np.full(32, np.float32(1e-40), dtype=np.float32)
        sub_y = np.ones(32, dtype=np.float32)
        kbuf.run_batch([(sub_x, sub_y, 32, 1.0)], workers=2, flush_denormals=True)
        assert np.all(sub_y == 0.0), "run_batch flush_denormals=True did not flush subnormals to zero!"

        # 10g. KPROOF_UNTRUSTED_BUNDLES=1 forces trust_sdk_meta=False AND bundle never skips zero-init
        b_json = kbuf.export_bundle()
        with kproof.load_bundle_json(b_json, trust_sdk_meta=True) as kb_t:
            assert len(kb_t._full_overwrite_outputs) == 0, "bundle-loaded kernel must NOT trust full_overwrite_outputs!"
        prev_ub = _os_w1.environ.get("KPROOF_UNTRUSTED_BUNDLES")
        try:
            _os_w1.environ["KPROOF_UNTRUSTED_BUNDLES"] = "1"
            with kproof.load_bundle_json(b_json, trust_sdk_meta=True) as kb_u:
                assert kb_u._void_parallel_forbidden, "KPROOF_UNTRUSTED_BUNDLES=1 must force trust_sdk_meta=False!"
        finally:
            if prev_ub is None:
                _os_w1.environ.pop("KPROOF_UNTRUSTED_BUNDLES", None)
            else:
                _os_w1.environ["KPROOF_UNTRUSTED_BUNDLES"] = prev_ub

    # Hostile __float__ closing kernel during run_batch MUST raise KproofError (never run closed handle!)
    k_close_b = kproof.compile_kproof(
        "kernel close_b(x: f32[n], out: mut f32[n], n: len, s: f32) { for i in 0..n { out[i] = x[i] * s; } }",
        cache=False,
    )
    class ClosingFloat:
        def __float__(self):
            k_close_b.close()
            return 2.0

    cb_caught = False
    try:
        k_close_b.run_batch([(np.ones(16, dtype=np.float32), np.zeros(16, dtype=np.float32), 16, ClosingFloat())])
    except kproof.KproofError:
        cb_caught = True
    assert cb_caught, "run_batch MUST reject kernel closed re-entrantly during argument binding!"

    gc.collect()
    print("[PASS] 10. Wave 1 Step 2 C-ext overflow/GC/autotune, PEP 3118 matrix, ctypes parity, run_batch/untrusted OK")

    # ── 11. Wave 6 Python SDK, AST, C-Ext & Security Regressions ──────────────────────
    # 11a. Mismatched buffer lengths & 0-D arrays rejected on BOTH C-ext and _call_py and run_new!
    with kproof.compile_kproof(
        "kernel w6_add(a: f32[n], b: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = a[i] + b[i]; } }",
        cache=False,
    ) as kw6:
        a16 = np.ones(16, dtype=np.float32)
        b8 = np.ones(8, dtype=np.float32)
        o16 = np.zeros(16, dtype=np.float32)
        for label, fn in [
            ("c_ext_mismatch", lambda: kw6(a16, b8, o16)),
            ("py_mismatch", lambda: kw6._call_py(a16, b8, o16)),
            ("run_new_mismatch", lambda: kw6.run_new(a16, b8)),
        ]:
            caught = False
            try:
                fn()
            except kproof.PreconditionError:
                caught = True
            assert caught, f"Wave 6 {label} MUST raise PreconditionError on mismatched lengths!"

        # Explicit n=8 still allowed!
        kw6(a16, b8, o16, 8)
        assert np.all(o16[:8] == 2.0)

        # 0-D ndarray rejected even with n=1 or omitted!
        z0 = np.array(3.0, dtype=np.float32)
        z0_out = np.array(0.0, dtype=np.float32)
        for label, fn in [
            ("c_ext_0d_n1", lambda: kw6(z0, z0, z0_out, 1)),
            ("c_ext_0d_infer", lambda: kw6(z0, z0, z0_out)),
            ("py_0d_n1", lambda: kw6._call_py(z0, z0, z0_out, 1)),
        ]:
            caught = False
            try:
                fn()
            except kproof.PreconditionError:
                caught = True
            assert caught, f"Wave 6 {label} MUST reject 0-D ndarray!"

        # PEP 3118 memoryview in _call_py (with flush_denormals=True)
        o_mv = np.zeros(16, dtype=np.float32)
        kw6._call_py(memoryview(a16), memoryview(a16), memoryview(o_mv), 16, flush_denormals=True)
        assert np.all(o_mv == 2.0), "Wave 6 _call_py must accept PEP 3118 memoryview!"

    # 11b. 0-length array accepted on align=64 / streaming=True contract (both C-ext & _call_py)
    with kproof.compile_kproof(
        "streaming\nkernel w6_stream(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        cache=False,
    ) as kst:
        e0 = np.empty(0, dtype=np.float32)
        o0 = np.empty(0, dtype=np.float32)
        kst(e0, o0, 0)
        kst._call_py(e0, o0, 0)

    # 11c. Kernel param named `parallel` or `workers` is NOT hijacked as dispatch kwarg!
    with kproof.compile_kproof(
        "kernel w6_kw(x: f32[n], out: mut f32[n], n: len, parallel: f32) { for i in 0..n { out[i] = x[i] * parallel; } }",
        cache=False,
    ) as kkw:
        xk = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        ok = np.zeros(4, dtype=np.float32)
        kkw(xk, ok, 4, parallel=5.0)
        assert np.allclose(ok, xk * 5.0), "Wave 6 kernel param named `parallel` was hijacked!"

    # 11d. max_work_iters enforced on run_new (before alloc)!
    with kproof.compile_untrusted(
        "kernel w6_lim(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 1.0; } }",
        max_elems=1024,
        max_work_iters=64,
    ) as klim:
        big_x = np.ones(128, dtype=np.float32)
        lim_rn = False
        try:
            klim.run_new(big_x)
        except kproof.PreconditionError:
            lim_rn = True
        assert lim_rn, "Wave 6 run_new MUST enforce max_work_iters before allocating!"

    # 11e. run_batch([]) rejects closed kernels!
    k_cl = kproof.compile_kproof(
        "kernel w6_cl(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        cache=False,
    )
    k_cl.close()
    for lbl, fn in [
        ("closed_run_batch_empty", lambda: k_cl.run_batch([])),
    ]:
        caught = False
        try:
            fn()
        except kproof.KproofError:
            caught = True
        assert caught, f"Wave 6 {lbl} MUST raise KproofError on closed kernel!"

    # 11f. export_bundle on raw `.kasm` u32 kernel preserves untyped u32 without corrupting to strict f32!
    with kproof.compile_kasm(
        "kernel w6_raw_u32\nabi portable\nreturns void\nregion a ro elem=4 len=n\n"
        "param ctx ctx {\n  +0 a ptr(a)\n  +8 n u64(0..=1024)\n}\ncode:\n  ret\n"
    ) as kraw:
        braw = kraw.export_bundle()
        with kproof.load_bundle_json(braw, trust_sdk_meta=True) as kraw2:
            kraw2(np.arange(8, dtype=np.uint32), 8)

    # 11g. AST transpiler regressions: u32 bounds, unknown attr receiver, defaults, bitwise AugAssign, to_f32(u+1), x**-1, fast_math=False NaN min/max
    for lbl, fn_def in [
        ("u32_lit_overflow", "def k(u: kproof.u32['n'], o: kproof.mut_u32['n']):\n  for i in range(len(u)):\n    o[i] = u[i] & 4294967296\n"),
        ("u32_neg_cmp", "def k(u: kproof.u32['n'], o: kproof.mut_u32['n']):\n  for i in range(len(u)):\n    o[i] = 1 if u[i] > -1 else 0\n"),
        ("unknown_attr_call", "def k(x: kproof.f32['n'], o: kproof.mut_f32['n']):\n  for i in range(len(x)):\n    o[i] = bogus.exp(x[i])\n"),
    ]:
        bad_ok = False
        try:
            kproof.lower_untrusted_python(fn_def)
        except kproof.KproofError:
            bad_ok = True
        assert bad_ok, f"Wave 6 AST {lbl} MUST be rejected!"

    def _bad_default(x: kproof.f32["n"], out: kproof.mut_f32["n"], a: float = 1.0):
        for i in range(len(x)):
            out[i] = x[i] + a

    def_caught = False
    try:
        kproof.kernel(cache=False)(_bad_default)
    except kproof.KproofError:
        def_caught = True
    assert def_caught, "Wave 6 @kproof.kernel MUST reject default parameter values!"

    @kproof.kernel(cache=False)
    def w6_bit_aug(u: kproof.u32["n"], out: kproof.mut_f32["n"]):
        for i in range(len(u)):
            h = u[i]
            h ^= h >> 4
            h &= 0xFF
            out[i] = to_f32(h + 1)

    with w6_bit_aug:
        u_in = np.array([0, 16, 255, 0x1234], dtype=np.uint32)
        f_out = np.zeros(4, dtype=np.float32)
        w6_bit_aug(u_in, f_out)
        ref_h = ((u_in ^ (u_in >> 4)) & 0xFF) + 1
        assert np.allclose(f_out, ref_h.astype(np.float32)), f"Wave 6 bitwise AugAssign / to_f32(u+1) mismatch: {f_out}"

    @kproof.kernel(cache=False, fast_math=False)
    def w6_exact_nan_and_pow(x: kproof.f32["n"], y: kproof.f32["n"], o_min: kproof.mut_f32["n"], o_pow: kproof.mut_f32["n"]):
        for i in range(len(x)):
            o_min[i] = min(x[i], y[i])
            o_pow[i] = x[i] ** -1

    with w6_exact_nan_and_pow:
        px = np.array([-2.0, np.nan, 4.0, -0.5], dtype=np.float32)
        py = np.array([1.0, 2.0, np.nan, 3.0], dtype=np.float32)
        pm = np.zeros(4, dtype=np.float32)
        pp = np.zeros(4, dtype=np.float32)
        w6_exact_nan_and_pow(px, py, pm, pp)
        assert pm[0] == -2.0 and np.isnan(pm[1]) and np.isnan(pm[2]) and pm[3] == -0.5, f"Wave 6 exact min NaN: {pm}"
        assert np.isclose(pp[0], -0.5) and np.isnan(pp[1]) and np.isclose(pp[2], 0.25) and np.isclose(pp[3], -2.0), f"Wave 6 x**-1: {pp}"

    print("[PASS] 11. Wave 6 SDK, AST, C-ext, max_work_iters, 0-D/mismatch, bitwise AugAssign & NaN/pow regressions OK")

    # ------------------------------------------------------------------
    # 12. Security Audit Regressions (Gemini R2 + Codex + Claude M2/M3/L1/L6/L7)
    # ------------------------------------------------------------------
    # 12b. B1 / Claude L1: Resizable bytearray passed through pure-Python ctypes path stays pinned!
    with kproof.compile_kproof(
        "kernel pin_ba(x: u8[n], out: mut u8[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
        cache=False,
    ) as k_pin:
        ba_x = bytearray(range(1, 17))
        ba_o = bytearray(16)
        k_pin._call_py(ba_x, ba_o, 16)
        assert ba_o == ba_x
        # Verify _bind_and_validate pins the unwrapped np.ndarray views back into `bound` so resizing blocks with BufferError!
        bound_ba, _, _, _ = k_pin._bind_and_validate((ba_x, ba_o, 16), {})
        resize_blocked = False
        try:
            ba_x.clear()
        except BufferError:
            resize_blocked = True
        assert resize_blocked, "B1/L1: bound bytearray MUST remain buffer-pinned during pure-Python invocation!"
        del bound_ba
        ba_x.clear()  # releases cleanly once unbound

    # 12c. B2: Deeply nested `** 2` lowers in linear size (no exponential AST blowup) and computes exact math!
    @kproof.kernel(cache=False)
    def pow2_chain(x: kproof.f32["n"], out: kproof.mut_f32["n"]):
        for i in range(len(x)):
            v = (((((((((((x[i] + 1.0) ** 2) ** 2) ** 2) ** 2) ** 2) ** 2) ** 2) ** 2) ** 2) ** 2)
            out[i] = v

    with pow2_chain:
        assert len(pow2_chain.kproof_source) < 4096, f"B2: ** 2 lowered source blew up: {len(pow2_chain.kproof_source)} bytes"
        px2 = np.array([-2.0, -1.0, 0.0, 0.0], dtype=np.float32)
        po2 = np.zeros(4, dtype=np.float32)
        pow2_chain(px2, po2)
        # (-2+1)^2048 = 1.0, (-1+1)^2048 = 0.0, (0+1)^2048 = 1.0
        assert np.allclose(po2, np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)), f"B2 wrong values: {po2}"

    # 12d. B3: VerifiedKernel.close() actually frees handles (no leak across repeated open/close)
    for _ in range(8):
        k_cl = kproof.compile_kproof(
            "kernel cl_test(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }",
            cache=False,
        )
        k_cl(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32), 4)
        k_cl.close()
        assert k_cl._handle == 0 and k_cl._reg == 0, "B3: close() must clear native handle & registry!"
        closed_err = False
        try:
            k_cl(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32), 4)
        except RuntimeError:
            closed_err = True
        assert closed_err, "B3: calling a closed VerifiedKernel must raise RuntimeError!"

    # 12e. B6 / Claude L6: String-annotation DSL injection rejected with KproofError!
    inj_caught = False
    try:
        def _bad_inj(x: "f32[n], evil: len(0..=999999)", out: kproof.mut_f32["n"]):
            for i in range(len(x)):
                out[i] = x[i]
        kproof.kernel(cache=False)(_bad_inj)
    except kproof.KproofError:
        inj_caught = True
    assert inj_caught, "B6/L6: DSL injection inside string annotation MUST raise KproofError!"

    # 12f. B7 / Claude M3 / Codex Medium 2: O(n^2) max_work_iters enforced live AND after .kbin reload (both trust modes) + run_batch!
    import tempfile as _tf12
    from pathlib import Path as _P12
    n2_src = """
    kernel quad_work(x: f32[n], out: mut f32[n], n: len) {
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc = acc + x[j];
            }
            out[i] = acc;
        }
    }
    """
    with kproof.compile_untrusted(n2_src, max_elems=10_000, max_work_iters=1000) as k_n2:
        # n = 30 -> n^2 = 900 <= 1000 -> OK; n = 40 -> n^2 = 1600 > 1000 -> MUST REJECT!
        x30 = np.ones(30, dtype=np.float32)
        o30 = np.zeros(30, dtype=np.float32)
        k_n2(x30, o30, 30)
        assert np.allclose(o30, 30.0)
        x40 = np.ones(40, dtype=np.float32)
        o40 = np.zeros(40, dtype=np.float32)
        for lbl_n2, fn_n2 in (
            ("live_n2", lambda: k_n2(x40, o40, 40)),
            ("batch_cumul", lambda: k_n2.run_batch([(x30, o30, 30), (x30, o30, 30)])),  # 900 + 900 = 1800 > 1000
        ):
            n2_rej = False
            try:
                fn_n2()
            except kproof.PreconditionError:
                n2_rej = True
            assert n2_rej, f"M3/B7: {lbl_n2} MUST raise PreconditionError when n^2 or batch work exceeds max_work_iters!"
        with _tf12.TemporaryDirectory() as td12:
            kbin_n2 = k_n2.save_verified(_P12(td12) / "quad.kbin")
            for trust_flag in (False, True):
                with kproof.load_verified(kbin_n2, trust_sdk_meta=trust_flag, max_work_iters=1000) as k_n2_rel:
                    k_n2_rel(x30, o30, 30)
                    rel_n2_rej = False
                    try:
                        k_n2_rel(x40, o40, 40)
                    except kproof.PreconditionError:
                        rel_n2_rej = True
                    assert rel_n2_rej, f"M3/CodexM2: reloaded quad.kbin (trust_sdk_meta={trust_flag}) MUST reject n^2 > max_work_iters!"

    # 12g. B8: compile_untrusted enforces fast_math=False & streaming=False on .kp syntax!
    for b8_lbl, b8_src in (
        ("fp_fast", "fp fast\nkernel bf(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }"),
        ("streaming_dir", "streaming;\nkernel bs(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i]; } }"),
    ):
        b8_rej = False
        try:
            k_b8 = kproof.compile_untrusted(b8_src, max_elems=1024, fast_math=False, streaming=False)
            k_b8.close()
        except kproof.KproofError:
            b8_rej = True
        assert b8_rej, f"B8: compile_untrusted MUST reject {b8_lbl} when fast_math=False / streaming=False!"

    # 12h. B9: load_bundle_json & load_verified default to trust_sdk_meta=False!
    with kproof.compile_kproof(
        "kernel b9_def(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] + 2.0; } }",
        cache=False,
    ) as k_b9:
        with kproof.load_bundle_json(k_b9.export_bundle()) as k_b9_rel:
            assert k_b9_rel._void_parallel_forbidden is True, "B9: load_bundle_json must default to trust_sdk_meta=False!"

    # 12i. B15: On-disk .kbin cache actually HITS on second compile_kproof(..., cache=True)!
    import os as _os12
    with _tf12.TemporaryDirectory() as td_cache12:
        old_cdir = _os12.environ.get("KPROOF_CACHE_DIR")
        _os12.environ["KPROOF_CACHE_DIR"] = td_cache12
        _orig_lbj = kproof.load_bundle_json
        _cache_hits = [0]
        def _spy_lbj(*a, **kw):
            _cache_hits[0] += 1
            return _orig_lbj(*a, **kw)
        try:
            src_c15 = "kernel cache_hit_b15(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 7.0; } }"
            kproof.load_bundle_json = _spy_lbj
            with kproof.compile_kproof(src_c15, cache=True) as k_c1:
                assert _cache_hits[0] == 0, "first compile should be a cache miss"
            with kproof.compile_kproof(src_c15, cache=True) as k_c2:
                assert _cache_hits[0] == 1, f"B15: second compile_kproof(cache=True) missed on-disk cache (hits={_cache_hits[0]})!"
                xc15 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
                oc15 = np.zeros(4, dtype=np.float32)
                k_c2(xc15, oc15, 4)
                assert np.allclose(oc15, xc15 * 7.0)
        finally:
            kproof.load_bundle_json = _orig_lbj
            if old_cdir is None:
                _os12.environ.pop("KPROOF_CACHE_DIR", None)
            else:
                _os12.environ["KPROOF_CACHE_DIR"] = old_cdir

    # 12j. B18 / Claude L7: 10**400 literal and lone surrogate raise KproofError (not uncaught OverflowError/UnicodeEncodeError)
    for l7_lbl, l7_fn in (
        ("overflow_float", lambda: kproof.compile_untrusted("def k(x: kproof.f32['n'], out: kproof.mut_f32['n']):\n  for i in range(len(x)):\n    out[i] = x[i] + " + ("9" * 400) + ".0\n", max_elems=64)),
        ("surrogate_src", lambda: kproof.compile_untrusted("kernel k(x: f32[n], out: mut f32[n], n: len) { /* \ud800 */ for i in 0..n { out[i] = x[i]; } }", max_elems=64)),
    ):
        l7_rej = False
        try:
            k_l7 = l7_fn()
            k_l7.close()
        except kproof.KproofError:
            l7_rej = True
        assert l7_rej, f"B18/L7: {l7_lbl} must raise KproofError!"

    # 12k. B19: Kernel parameter literally named `parallel` is NOT swallowed by dispatcher kwarg!
    with kproof.compile_kproof(
        "kernel kw_shadow(x: f32[n], out: mut f32[n], n: len, parallel: f32) { for i in 0..n { out[i] = x[i] * parallel; } }",
        cache=False,
    ) as k_kw:
        x_kw = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        o_kw = np.zeros(4, dtype=np.float32)
        k_kw(x=x_kw, out=o_kw, n=4, parallel=5.0)
        assert np.allclose(o_kw, x_kw * 5.0), f"B19: kwarg `parallel` was swallowed instead of binding kernel param: {o_kw}"

    # 12l. Claude M2: Untrusted / reloaded kernels release GIL even when total_n < 4096!
    if has_ext:
        import threading as _th12
        # Quadratic loop with n = 2000 (< 4096 threshold!) executes 4,000,000 inner steps per call (~3-10ms).
        # Without always_release_gil=True, the C fast path would hold the GIL and starve _ticker (0 ticks)!
        gil_src = """
        kernel gil_probe(x: f32[n], out: mut f32[n], n: len) {
            for i in 0..n {
                let mut v = x[i];
                for j in 0..n {
                    v = v * 0.999999 + x[j] * 0.000001;
                }
                out[i] = v;
            }
        }
        """
        with kproof.compile_untrusted(gil_src, max_elems=2048) as k_gil:
            xg = np.ones(2000, dtype=np.float32)
            og = np.zeros(2000, dtype=np.float32)
            ticks = [0]
            started = _th12.Event()
            stop_ev = _th12.Event()
            def _ticker():
                started.set()
                while not stop_ev.is_set():
                    ticks[0] += 1
            t_bg = _th12.Thread(target=_ticker, daemon=True)
            t_bg.start()
            started.wait(timeout=2.0)
            t_before = ticks[0]
            k_gil(xg, og, 2000)
            t_after = ticks[0]
            stop_ev.set()
            t_bg.join(timeout=2.0)
            assert t_after > t_before, f"Claude M2: untrusted kernel held GIL during n=2000 (<4096) call ({t_before} -> {t_after})!"

    print("[PASS] 12. Security Audit Regressions (Claude H1/M2/M3/L1/L6/L7, Codex M2, Gemini B1-B19) OK")

    # 13. ABI v19 Single Rust Boundary: Build-ID Handshake + Hardware Guard-Paged N vs N-1 Conformance
    import ctypes as _ct13
    import os as _os13
    doc13 = kproof.doctor()
    assert doc13["abi_version"] == 19, f"Expected ABI v19, got {doc13}"
    bid13 = doc13.get("build_id", "")
    assert isinstance(bid13, str) and len(bid13) == 64, f"Invalid build_id: {bid13!r}"
    if has_ext:
        assert kproof._KPROOF_EXT.EXT_ABI_VERSION == 5
        assert kproof._KPROOF_EXT._bound_build_id() == bid13, "Bound Build-ID mismatch!"
        if kproof._KPROOF_EXT.EXPECTED_BUILD_ID is not None:
            assert kproof._KPROOF_EXT.EXPECTED_BUILD_ID == bid13, "Compiled EXPECTED_BUILD_ID != Rust build_id!"

    # Allocate real OS guard-paged buffers tail-aligned immediately against a trailing NOACCESS guard page!
    class _GuardBuf:
        def __init__(self, n_elems: int, dtype=np.float32, read_only: bool = False):
            self.dtype = np.dtype(dtype)
            self.n_bytes = n_elems * self.dtype.itemsize
            self.page = 4096
            payload_pages = ((self.n_bytes + self.page - 1) // self.page) * self.page
            self.total = payload_pages + self.page
            self._is_win = _os13.name == "nt"
            if self._is_win:
                k32 = _ct13.WinDLL("kernel32", use_last_error=True)
                k32.VirtualAlloc.argtypes = [_ct13.c_void_p, _ct13.c_size_t, _ct13.c_uint32, _ct13.c_uint32]
                k32.VirtualAlloc.restype = _ct13.c_void_p
                k32.VirtualProtect.argtypes = [_ct13.c_void_p, _ct13.c_size_t, _ct13.c_uint32, _ct13.POINTER(_ct13.c_uint32)]
                k32.VirtualProtect.restype = _ct13.c_int
                k32.VirtualFree.argtypes = [_ct13.c_void_p, _ct13.c_size_t, _ct13.c_uint32]
                k32.VirtualFree.restype = _ct13.c_int
                self._k32 = k32
                base = k32.VirtualAlloc(None, self.total, 0x3000, 0x04)  # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
                assert base, f"VirtualAlloc failed: {_ct13.get_last_error()}"
                old = _ct13.c_uint32(0)
                ok = k32.VirtualProtect(base + payload_pages, self.page, 0x01, _ct13.byref(old))  # PAGE_NOACCESS
                assert ok, f"VirtualProtect(NOACCESS) failed: {_ct13.get_last_error()}"
            else:
                libc = _ct13.CDLL(None, use_errno=True)
                libc.mmap.argtypes = [_ct13.c_void_p, _ct13.c_size_t, _ct13.c_int, _ct13.c_int, _ct13.c_int, _ct13.c_longlong]
                libc.mmap.restype = _ct13.c_void_p
                libc.mprotect.argtypes = [_ct13.c_void_p, _ct13.c_size_t, _ct13.c_int]
                libc.mprotect.restype = _ct13.c_int
                libc.munmap.argtypes = [_ct13.c_void_p, _ct13.c_size_t]
                libc.munmap.restype = _ct13.c_int
                self._libc = libc
                MAP_ANON = 0x1000 if sys.platform == "darwin" else 0x20
                base = libc.mmap(None, self.total, 3, 0x02 | MAP_ANON, -1, 0)
                assert base and base != (1 << 64) - 1, f"mmap failed: {_ct13.get_errno()}"
                assert libc.mprotect(base + payload_pages, self.page, 0) == 0, "mprotect(PROT_NONE) failed"
            self.base = base
            # Tail-align right against the trailing NOACCESS guard page (aligned to itemsize)
            start = (base + payload_pages - self.n_bytes) & ~(self.dtype.itemsize - 1)
            raw_t = _ct13.c_ubyte * self.n_bytes
            self._buf = raw_t.from_address(start)
            self.arr = np.frombuffer(self._buf, dtype=self.dtype)
            self.arr[:] = np.arange(1, n_elems + 1, dtype=self.dtype)
            if read_only:
                self.arr.flags.writeable = False
                if self._is_win:
                    old2 = _ct13.c_uint32(0)
                    assert self._k32.VirtualProtect(base, payload_pages, 0x02, _ct13.byref(old2))  # PAGE_READONLY
                else:
                    assert self._libc.mprotect(base, payload_pages, 1) == 0  # PROT_READ

        def close(self):
            if self.base:
                self.arr = None
                self._buf = None
                if self._is_win:
                    self._k32.VirtualFree(self.base, 0, 0x8000)  # MEM_RELEASE
                else:
                    self._libc.munmap(self.base, self.total)
                self.base = 0

        def __enter__(self):
            return self.arr

        def __exit__(self, *_):
            self.close()

    N13 = 8193  # crosses page, SIMD, and parallel tile boundaries
    with (
        _GuardBuf(N13, np.float32, read_only=True) as gx13,
        _GuardBuf(N13, np.float32, read_only=False) as go13,
        _GuardBuf(N13 - 1, np.float32, read_only=False) as go13_short,
        kproof.compile_kproof(
            "kernel g13_map(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0 + 1.0; } }",
            cache=False,
        ) as kg_map,
        kproof.compile_kproof(
            "kernel g13_red(x: f32[n], n: len) -> f32 { let mut s = 0.0; for i in 0..n { s = s + x[i]; } return s; }",
            cache=False,
        ) as kg_red,
        kproof.compile_kproof(
            "kernel g13_cmp(x: f32[n], out: mut f32[n], n: len) -> u64 { for i in 0..n { if x[i] > 0.0 { emit(out, x[i]); } } }",
            cache=False,
        ) as kg_cmp,
    ):
        # Exact N passes across EVERY execution path with ZERO guard-page faults!
        kg_map(gx13, go13, N13)
        assert np.allclose(go13, gx13 * 2.0 + 1.0)
        kg_map(gx13, go13)
        kg_map(gx13, go13, N13, parallel=True, workers=2)
        kg_map._call_py(gx13, go13, N13)
        kg_map.run_parallel(gx13, go13, N13, workers=2)
        kg_map.run_batch([(gx13, go13, N13)], workers=2)
        exp_sum13 = float(np.sum(gx13, dtype=np.float64))
        assert np.isclose(kg_red(gx13, N13), exp_sum13, rtol=1e-5)
        assert np.isclose(kg_red.run_parallel(gx13, N13, workers=2, reduce="sum"), exp_sum13, rtol=1e-5)
        assert kg_cmp.run_parallel(gx13, go13, N13, workers=2, compact=True) == N13

        # N-1 short guard-paged output (or N+1 length on exact N buffer) MUST raise PreconditionError with ZERO faults!
        for lbl13, fn13 in (
            ("c_fast_short_out", lambda: kg_map(gx13, go13_short, N13)),
            ("c_fast_par_short_out", lambda: kg_map(gx13, go13_short, N13, parallel=True, workers=2)),
            ("py_call_short_out", lambda: kg_map._call_py(gx13, go13_short, N13)),
            ("run_parallel_short_out", lambda: kg_map.run_parallel(gx13, go13_short, N13, workers=2)),
            ("run_batch_short_out", lambda: kg_map.run_batch([(gx13, go13_short, N13)], workers=2)),
            ("red_oversize_n", lambda: kg_red(gx13, N13 + 1)),
            ("red_par_oversize_n", lambda: kg_red.run_parallel(gx13, N13 + 1, workers=2, reduce="sum")),
            ("cmp_par_short_out", lambda: kg_cmp.run_parallel(gx13, go13_short, N13, workers=2, compact=True)),
        ):
            rej13 = False
            try:
                fn13()
            except kproof.PreconditionError:
                rej13 = True
            assert rej13, f"ABI v19 guard-page conformance: {lbl13} did NOT raise PreconditionError!"

        # Direct raw Rust FFI boundary check (bypassing Python SDK checks completely!)
        raw_ctx = (_ct13.c_uint64 * 3)(gx13.ctypes.data, go13.ctypes.data, N13)
        raw_out = _ct13.c_uint64(0)
        b_ok = (kproof._KproofBufferDesc * 2)(
            kproof._KproofBufferDesc(0, gx13.ctypes.data, gx13.nbytes, 0, 0),
            kproof._KproofBufferDesc(8, go13.ctypes.data, go13.nbytes, 1, 0),
        )
        assert kg_map._lib.kproof_call_handle_u64(kg_map._handle, raw_ctx, 24, b_ok, 2, _ct13.byref(raw_out), None) == 0
        # 1 byte too short -> Rust rejects (-4) BEFORE entering machine code!
        b_short = (kproof._KproofBufferDesc * 2)(
            kproof._KproofBufferDesc(0, gx13.ctypes.data, gx13.nbytes, 0, 0),
            kproof._KproofBufferDesc(8, go13.ctypes.data, go13.nbytes - 1, 1, 0),
        )
        assert kg_map._lib.kproof_call_handle_u64(kg_map._handle, raw_ctx, 24, b_short, 2, _ct13.byref(raw_out), None) == -4
        # ReadOnly descriptor on RW output -> Rust rejects (-4)!
        b_ro = (kproof._KproofBufferDesc * 2)(
            kproof._KproofBufferDesc(0, gx13.ctypes.data, gx13.nbytes, 0, 0),
            kproof._KproofBufferDesc(8, go13.ctypes.data, go13.nbytes, 0, 0),
        )
        assert kg_map._lib.kproof_call_handle_u64(kg_map._handle, raw_ctx, 24, b_ro, 2, _ct13.byref(raw_out), None) == -4
        # STRICT_UNTRUSTED with max_work_iters=0 -> Rust rejects (-4)!
        bad_strict = kproof._KproofExecOpts(_ct13.sizeof(kproof._KproofExecOpts), kproof.EXEC_FLAG_STRICT_UNTRUSTED, 0)
        assert kg_map._lib.kproof_call_handle_u64(kg_map._handle, raw_ctx, 24, b_ok, 2, _ct13.byref(raw_out), _ct13.byref(bad_strict)) == -4

    print("[PASS] 13. ABI v19 Single Rust Boundary, Build-ID Handshake & Hardware Guard-Paged N vs N-1 Conformance OK")

    # 14. F-006 / F-007: C-ext fast path vs pure-Python scalar coercion & error-unit parity
    with kproof.compile_kproof(saxpy_kp, cache=False) as k14:
        x14 = np.arange(8, dtype=np.float32)
        y14 = np.zeros(8, dtype=np.float32)
        for bad_s in ("1.0", "1e999", b"1.0", bytearray(b"1.0"), None, [1.0]):
            for mode_lbl, fn14 in (
                ("c_ext", lambda s=bad_s: k14(x14, y14, 8, s)),
                ("py_pos", lambda s=bad_s: k14._call_py(x14, y14, 8, s)),
                ("py_kw", lambda s=bad_s: k14(x14, y14, 8, a=s)),
            ):
                got_pre = False
                try:
                    fn14()
                except kproof.PreconditionError as exc:
                    got_pre = True
                    assert exc.owner == "author", f"{mode_lbl} bad scalar {bad_s!r} owner={exc.owner}"
                    assert str(exc).isascii(), f"{mode_lbl} error must be pure ASCII: {exc!r}"
                assert got_pre, f"F-006: {mode_lbl} must reject {bad_s!r} with PreconditionError!"
        # Short-buffer error reports BOTH elements and bytes on BOTH paths (pure ASCII)
        short_y = np.zeros(7, dtype=np.float32)
        for mode_lbl, fn14 in (
            ("c_ext", lambda: k14(x14, short_y, 8, 1.0)),
            ("py_pos", lambda: k14._call_py(x14, short_y, 8, 1.0)),
            ("py_kw", lambda: k14(x14, short_y, 8, a=1.0)),
        ):
            try:
                fn14()
                raise AssertionError(f"{mode_lbl} short buffer must fail")
            except kproof.PreconditionError as exc:
                msg = str(exc)
                assert "7 elements" in msg and "28 bytes" in msg and "8 elements" in msg and "32 bytes" in msg, (
                    f"F-007: {mode_lbl} short-buffer message must show both elements and bytes: {msg!r}"
                )
                assert msg.isascii(), f"F-007: {mode_lbl} message must be pure ASCII: {msg!r}"
    print("[PASS] 14. F-006/F-007 C-ext vs pure-Python float-scalar rejection & unit-consistent ASCII diagnostics OK")

    print("[PASS] All `_kproof_ext.c` vectorcall torture & refcount checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
