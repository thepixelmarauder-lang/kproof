"""Command-line entry point for `python -m kproof` (and the `kproof` console script).

Usage:
    python -m kproof doctor [--json]               # Show host CPU ISA, ABI, policy, _kproof_ext, workers
    python -m kproof init [file.py|--stdout]       # Generate a runnable starter `@kproof.kernel` script
    python -m kproof audit <file> [--json]         # Verify & print security + static perf audit summary
    python -m kproof explain <file> [--tier ...]   # Compile, TCB-verify, and inspect full `.kasm` + audit
    python -m kproof diff <file.kp>                # Cross-check AVX-512 vs AVX2 parity & code sizes
    python -m kproof diff <a.json> <b.json>        # Side-by-side diff of two hardware benchmark reports
    python -m kproof ulp                           # Run built-in transcendental ULP accuracy report
    python -m kproof negative-suite                # Run the Rust kproof-qa 104-case negative security corpus
    python -m kproof bench                         # Run the apples-to-apples benchmark suite (honest_compare.py)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import kproof


def _find_repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "Cargo.toml").is_file() and (p / "crates" / "kproof-verify" / "Cargo.toml").is_file():
            return p
    return None


def _is_native_rust_cli(cand: Path) -> bool:
    """Return True iff `cand` is a native compiled binary and NOT this Python CLI script/launcher."""
    try:
        if not cand.is_file():
            return False
        argv0 = Path(sys.argv[0]) if sys.argv else None
        if argv0 and argv0.exists() and os.path.samefile(cand, argv0):
            return False
        # Reject pip console-script shims living inside the active Python environment (`Scripts/` / `bin/`)
        resolved = cand.resolve()
        for prefix in {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(sys.executable).resolve().parent}:
            try:
                resolved.relative_to(prefix)
                return False
            except ValueError:
                pass
        with cand.open("rb") as f:
            head = f.read(4)
        if head.startswith(b"#!"):
            return False
        if sys.platform.startswith("win"):
            # Reject pip-generated Python launcher exes that have a sibling `kproof-script.py` or embed `python`
            if not head.startswith(b"MZ"):
                return False
            if (cand.parent / f"{cand.stem}-script.py").is_file():
                return False
            return True
        if sys.platform == "darwin":
            return head in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe")
        return head.startswith(b"\x7fELF")
    except OSError:
        return False


def _find_rust_cli() -> Path | None:
    if os.environ.get("KPROOF_CLI_DELEGATED") == "1":
        return None
    exe = "kproof.exe" if sys.platform.startswith("win") else "kproof"
    root = _find_repo_root()
    if root:
        for sub in ("release", "debug"):
            cand = root / "target" / sub / exe
            if _is_native_rust_cli(cand):
                return cand
    # Search explicit absolute PATH entries only — NEVER implicitly resolve from CWD (Windows shutil.which trap / SEC S7)
    try:
        cwd_res = Path.cwd().resolve()
    except OSError:
        cwd_res = None
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        p_entry = Path(entry)
        if not p_entry.is_absolute():
            continue
        try:
            if cwd_res is not None and p_entry.resolve() == cwd_res:
                continue
        except OSError:
            continue
        cand = p_entry / exe
        if _is_native_rust_cli(cand):
            return cand
    return None


def _read_linux_power() -> dict[str, str]:
    if not sys.platform.startswith("linux"):
        return {}
    out: dict[str, str] = {}
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if gov.is_file():
            out["scaling_governor"] = gov.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        epp = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
        if epp.is_file():
            out["energy_performance_preference"] = epp.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        ps_dir = Path("/sys/class/power_supply")
        if ps_dir.is_dir():
            for p in sorted(ps_dir.iterdir()):
                try:
                    online = p / "online"
                    ptype = p / "type"
                    if online.is_file() and ptype.is_file() and ptype.read_text(encoding="utf-8").strip() == "Mains":
                        out["ac_online"] = online.read_text(encoding="utf-8").strip()
                        break
                except OSError:
                    continue
    except OSError:
        pass
    return out


def cmd_doctor(as_json: bool) -> int:
    try:
        info = kproof.doctor()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    pwr = _read_linux_power()
    if pwr:
        info["power"] = pwr
    if as_json:
        print(json.dumps(info, indent=2, allow_nan=False))
        return 0
    feats = [k.upper() for k, v in sorted(info.get("features", {}).items()) if v]
    print(f"kproof v{info.get('python_sdk_version')}  (policy={info.get('policy_version')}, abi_v={info.get('abi_version')})")
    print(f"  ABI / Host     : {info.get('abi')} | CPUs={info.get('cpu_count')} | FastPool workers={info.get('active_workers')}")
    print(f"  Host ISA       : {', '.join(feats) or 'scalar'}")
    print(f"  Native FFI lib : {info.get('library_path')}")
    print(f"  Fast C-ext     : {info.get('fast_c_ext')} ({info.get('fast_c_ext_hint')})")
    if pwr:
        print(f"  Linux Power    : {pwr}")
        if pwr.get("ac_online") == "0":
            print("  [WARN] Running on battery power; benchmark timings may be throttled.")
        if pwr.get("scaling_governor") == "powersave":
            print("  [TIP] CPU governor is `powersave`; for locked turbo clocks run: echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")
    return 0


def _load_any_kernel(path_str: str, tier: str) -> kproof.VerifiedKernel:
    p = Path(path_str)
    if p.suffix.lower() == ".kbin":
        return kproof.load_verified(p, trust_sdk_meta=False)
    src = kproof._read_regular_text_bounded(p, 4 * 1024 * 1024)
    if p.suffix.lower() == ".kasm":
        return kproof.compile_kasm(src, tier=tier)
    return kproof.compile_kproof(src, tier=tier)


def cmd_explain(path_str: str, tier: str) -> int:
    try:
        kern = _load_any_kernel(path_str, tier)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with kern:
        kern.explain(print_out=True)
    return 0


_INIT_TEMPLATE = '''"""Starter statically verified native SIMD kernel built with `kproof`."""

import numpy as np
import kproof


@kproof.kernel
def fused_saxpy_relu(
    x: kproof.f32["n"],
    y: kproof.f32["n"],
    out: kproof.mut_f32["n"],
    alpha: float,
):
    for i in range(len(x)):
        v = alpha * x[i] + y[i]
        out[i] = max(v, 0.0)


def main() -> None:
    n = 1_000_000
    x, y, out = kproof.alloc_staggered(n, 3, np.float32)
    rng = np.random.default_rng(0)
    x[:] = rng.standard_normal(n, dtype=np.float32)
    y[:] = rng.standard_normal(n, dtype=np.float32)

    with fused_saxpy_relu as kern:
        res = kproof.check_parity(
            kern,
            lambda a, b, o, al: o.__setitem__(slice(None), np.maximum(al * a + b, 0.0)),
            x, y, out, 2.5,
        )
        print("Parity checks:", res["checks"], f"max_abs_err={res['max_abs_err']:.2e}")
        kern.bench(x, y, out, 2.5, baseline=lambda: np.maximum(np.float32(2.5) * x + y, np.float32(0.0)))


if __name__ == "__main__":
    main()
'''


def cmd_init(extra: list[str]) -> int:
    use_stdout = False
    force = False
    pos: list[str] = []
    for a in extra:
        if a == "--stdout":
            use_stdout = True
        elif a == "--force":
            force = True
        elif a.startswith("-"):
            print(f"error: unknown option {a!r} for `init` (supported: --stdout, --force)", file=sys.stderr)
            return 2
        else:
            pos.append(a)
    if len(pos) > 1:
        print("usage: python -m kproof init [file.py] [--force] [--stdout]", file=sys.stderr)
        return 2
    if use_stdout:
        print(_INIT_TEMPLATE)
        return 0
    target = Path(pos[0]) if pos else Path("kproof_starter.py")
    if kproof._is_link_or_junction(target):
        print(f"error: refusing to overwrite symlinked target {target}", file=sys.stderr)
        return 2
    if target.exists() and not force:
        print(f"error: {target} already exists (pass --force to overwrite or --stdout to print)", file=sys.stderr)
        return 2
    try:
        kproof._atomic_write_text(target, _INIT_TEMPLATE)
    except OSError as exc:
        print(f"error: failed to write {target}: {exc}", file=sys.stderr)
        return 2
    print(f"Created {target}. Run it with: {sys.executable} {target}")
    return 0


def cmd_audit(path_str: str, tier: str, as_json: bool) -> int:
    try:
        kern = _load_any_kernel(path_str, tier)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with kern:
        info = kproof.doctor()
        report = kern.perf_report()
        payload = {
            "name": kern.name,
            "policy_version": info.get("policy_version"),
            "abi_version": info.get("abi_version"),
            "contract": kern.contract,
            "perf_report": report,
        }
        if as_json:
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        c = kern.contract
        raw_ratio = report.get("alu_to_mem_ratio")
        ratio_s = (
            f"{float(raw_ratio):.2f}"
            if isinstance(raw_ratio, (int, float)) and not isinstance(raw_ratio, bool) and math.isfinite(float(raw_ratio))
            else "N/A"
        )
        print(f"kproof audit: {kern.name}  [PASS — TCB {info.get('policy_version')}]")
        print(f"  Code / ISA   : {c.get('code_bytes')}B, {c.get('insns')} insns, features={c.get('features')}")
        print(f"  Proof        : loops={c.get('loops')} termination={c.get('termination')} sha256={str(c.get('code_sha256', ''))[:16]}...")
        print(f"  Profile      : {report.get('static_profile')} (ALU/mem={ratio_s})")
        for tip in report.get("advice") or []:
            print(f"  [ADVICE]     {tip}")
    return 0


def cmd_ulp() -> int:
    try:
        import numpy as np

        cases = [
            ("exp",   "exp(x[i])",   (-10.0, 10.0),  np.exp),
            ("log",   "log(x[i])",   (0.05, 50.0),   np.log),
            ("sin",   "sin(x[i])",   (-10.0, 10.0),  np.sin),
            ("cos",   "cos(x[i])",   (-10.0, 10.0),  np.cos),
            ("sqrt",  "sqrt(x[i])",  (0.01, 1000.0), np.sqrt),
            ("rsqrt", "rsqrt(x[i])", (0.01, 1000.0), lambda v: 1.0 / np.sqrt(v)),
        ]
        rng = np.random.default_rng(18)
        print(f"{'Op':<8} {'Max ULP (away from 0)':>22} {'Max Abs Err':>14} {'Status':>8}")
        print("-" * 58)
        any_warn = False
        for name, expr, (lo, hi), ref_fn in cases:
            src = f"kernel ulp_{name}(x: f32[n], out: mut f32[n], n: len) {{ for i in 0..n {{ out[i] = {expr}; }} }}"
            with kproof.compile_kproof(src, cache=False) as kern:
                x = rng.uniform(lo, hi, size=16384).astype(np.float32)
                out = np.empty_like(x)
                kern(x, out, len(x))
                ref64 = ref_fn(x.astype(np.float64))
                ref32 = ref64.astype(np.float32)
                abs_err = np.abs(out.astype(np.float64) - ref64)
                max_abs = float(np.max(abs_err))
                # Measure ULP where |ref| > 1e-3 (at trig zero-crossings abs err is ~1e-7 while ULP is scaled by ~0)
                mask = np.abs(ref32) > 1e-3
                if np.any(mask):
                    u_got = out[mask].view(np.uint32).astype(np.int64)
                    u_ref = ref32[mask].view(np.uint32).astype(np.int64)
                    # Convert IEEE-754 sign-magnitude float bits to monotonically ordered int64 (NumPy 1.x & 2.x safe)
                    sign_bit = np.int64(0x80000000)
                    o_got = np.where(u_got >= sign_bit, sign_bit - u_got, u_got)
                    o_ref = np.where(u_ref >= sign_bit, sign_bit - u_ref, u_ref)
                    max_ulp = int(np.max(np.abs(o_got - o_ref)))
                else:
                    max_ulp = 0
                rel_err = abs_err / np.maximum(np.abs(ref64), 1e-6)
                max_rel = float(np.max(rel_err))
                status = "PASS" if (max_ulp <= 8 and max_rel < 5e-6) else "WARN"
                if status != "PASS":
                    any_warn = True
                print(f"{name:<8} {max_ulp:>22d} {max_abs:>14.3e} {status:>8}")
        return 1 if any_warn else 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _cmd_diff_reports(path_a: Path, path_b: Path) -> int:
    try:
        rep_a = json.loads(kproof._read_regular_text_bounded(path_a, 16 * 1024 * 1024))
        rep_b = json.loads(kproof._read_regular_text_bounded(path_b, 16 * 1024 * 1024))
    except Exception as exc:
        print(f"error: failed to parse JSON benchmark report: {exc}", file=sys.stderr)
        return 2
    if not isinstance(rep_a, dict) or not isinstance(rep_b, dict):
        print("error: benchmark report JSON must be a top-level object", file=sys.stderr)
        return 2

    def _as_dict(val: object) -> dict:
        return val if isinstance(val, dict) else {}

    def _as_list(val: object) -> list:
        return val if isinstance(val, list) else []

    def _finite_float(val: object) -> float:
        if isinstance(val, bool) or val is None:
            return 0.0
        v = float(val)  # type: ignore[arg-type]
        return v if math.isfinite(v) else 0.0

    try:
        hw_a = _as_dict(rep_a.get("hardware"))
        hw_b = _as_dict(rep_b.get("hardware"))
        ver_a = str(hw_a.get("kproof_version", "A"))
        ver_b = str(hw_b.get("kproof_version", "B"))
        cpu_a = str(hw_a.get("cpu_model", path_a.name))
        cpu_b = str(hw_b.get("cpu_model", path_b.name))
        print(f"Benchmark Diff: A={path_a.name} (v{ver_a}, {cpu_a})")
        print(f"             vs B={path_b.name} (v{ver_b}, {cpu_b})")
        print()

        # 1. Showcases (Section 4)
        sh_a_rows = _as_list(_as_dict(_as_dict(_as_dict(rep_a.get("sections")).get("showcases")).get("data")).get("benchmarks"))
        sh_b_rows = _as_list(_as_dict(_as_dict(_as_dict(rep_b.get("sections")).get("showcases")).get("data")).get("benchmarks"))
        sh_a = {str(r["workload"]): r for r in sh_a_rows if isinstance(r, dict) and isinstance(r.get("workload"), str) and r["workload"]}
        sh_b = {str(r["workload"]): r for r in sh_b_rows if isinstance(r, dict) and isinstance(r.get("workload"), str) and r["workload"]}
        common_sh = [w for w in sh_a if w in sh_b]
        if common_sh:
            print(f"{'Showcase Workload':<44} {'A (ms)':>9} {'B (ms)':>9} {'Gain (A/B)':>11}")
            print("-" * 77)
            for w in common_sh:
                ta = _finite_float(sh_a[w].get("peak_ms", 0.0))
                tb = _finite_float(sh_b[w].get("peak_ms", 0.0))
                if ta > 0 and tb > 0:
                    ratio = ta / tb
                    tag = "faster" if ratio >= 1.03 else ("slower" if ratio <= 0.97 else "~same")
                    print(f"{w[:44]:<44} {ta:>9.2f} {tb:>9.2f} {ratio:>8.2f}x {tag}")
                else:
                    print(f"{w[:44]:<44} {ta:>9.2f} {tb:>9.2f} {'N/A':>11}")
            print()

        # 2. Stress suite S16-S50 (Section 5)
        st_a_rows = _as_list(_as_dict(_as_dict(rep_a.get("sections")).get("stress_suite")).get("results"))
        st_b_rows = _as_list(_as_dict(_as_dict(rep_b.get("sections")).get("stress_suite")).get("results"))
        st_a = {str(r["id"]): r for r in st_a_rows if isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"]}
        st_b = {str(r["id"]): r for r in st_b_rows if isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"]}
        common_st = [sid for sid in st_a if sid in st_b]
        if common_st:
            print(f"{'ID':<5} {'Stress Scenario':<38} {'A (ms)':>9} {'B (ms)':>9} {'Gain (A/B)':>11}")
            print("-" * 77)
            for sid in common_st:
                ra, rb = st_a[sid], st_b[sid]
                ta = _finite_float(ra.get("kproof_ms", 0.0))
                tb = _finite_float(rb.get("kproof_ms", 0.0))
                name = str(rb.get("name") or ra.get("name") or sid)[:38]
                if ta > 0 and tb > 0:
                    ratio = ta / tb
                    tag = "faster" if ratio >= 1.03 else ("slower" if ratio <= 0.97 else "~same")
                    print(f"{sid:<5} {name:<38} {ta:>9.2f} {tb:>9.2f} {ratio:>8.2f}x {tag}")
                else:
                    print(f"{sid:<5} {name:<38} {'-':>9} {'-':>9} {'N/A':>11}")
        if not common_sh and not common_st:
            print("No matching showcase or stress_suite sections found in the two JSON reports.")
            return 1
        return 0
    except (TypeError, ValueError, AttributeError) as exc:
        print(f"error: malformed benchmark report JSON: {exc}", file=sys.stderr)
        return 2


def cmd_diff(diff_args: list[str]) -> int:
    if len(diff_args) == 2 and diff_args[0].lower().endswith(".json") and diff_args[1].lower().endswith(".json"):
        pa, pb = Path(diff_args[0]), Path(diff_args[1])
        return _cmd_diff_reports(pa, pb)
    if len(diff_args) != 1:
        print("usage: python -m kproof diff <file.kp|file.kasm> | <report_a.json> <report_b.json>", file=sys.stderr)
        return 2

    p = Path(diff_args[0])
    suf = p.suffix.lower()
    if suf == ".json":
        print("usage: python -m kproof diff <report_a.json> <report_b.json>", file=sys.stderr)
        return 2
    if suf == ".kbin":
        print("error: `.kbin` bundles contain a single pre-encoded ISA variant; pass a `.kp` or `.kasm` file to diff tiers", file=sys.stderr)
        return 2
    try:
        src = kproof._read_regular_text_bounded(p, 4 * 1024 * 1024)
        info = kproof.doctor()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    has_512 = bool((info.get("features") or {}).get("avx512f"))
    k2: kproof.VerifiedKernel | None = None
    k5: kproof.VerifiedKernel | None = None
    try:
        if suf == ".kasm":
            k2 = kproof.compile_kasm(src, tier="avx2")
            if has_512:
                k5 = kproof.compile_kasm(src, tier="avx512")
        else:
            k2 = kproof.compile_kproof(src, tier="avx2", cache=False)
            if has_512:
                k5 = kproof.compile_kproof(src, tier="avx512", cache=False)
        print(f"AVX2   : {k2.name} ({k2.contract.get('code_bytes')}B, {k2.contract.get('insns')} insns, {k2.compile_ms:.2f}ms)")
        if k5 is None:
            print("AVX-512: not supported on this host (skipped live execution diff)")
            return 0
        print(f"AVX-512: {k5.name} ({k5.contract.get('code_bytes')}B, {k5.contract.get('insns')} insns, {k5.compile_ms:.2f}ms)")
        res = k5.fuzz_against(k2, lengths=(0, 1, 7, 8, 15, 16, 17, 63, 257), rtol=1e-4, atol=1e-4)
        print(f"Cross-tier parity: PASS ({res['cases_passed']} edge lengths, max_abs_err={res['max_abs_err']:.3e})")
    except AssertionError as exc:
        print(f"Cross-tier parity: FAIL ({exc})", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if k2 is not None:
            k2.close()
        if k5 is not None:
            k5.close()
    return 0


def _parse_kernel_cli_args(
    raw_args: list[str], *, allow_json: bool, usage: str
) -> tuple[str, str, bool] | None:
    """Parse `<file> [--tier auto|avx2|avx512] [--json]` in any flag/positional order."""
    tier = "auto"
    as_json = False
    files: list[str] = []
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a == "--tier":
            if i + 1 >= len(raw_args) or raw_args[i + 1].startswith("-"):
                print("error: --tier requires a value (auto, avx2, avx512, scalar)", file=sys.stderr)
                return None
            tier = raw_args[i + 1]
            i += 2
        elif a.startswith("--tier="):
            tier = a.split("=", 1)[1]
            if not tier:
                print("error: --tier= requires a non-empty value (auto, avx2, avx512, scalar)", file=sys.stderr)
                return None
            i += 1
        elif allow_json and a == "--json":
            as_json = True
            i += 1
        elif a.startswith("-"):
            print(f"error: unknown option {a!r}\n{usage}", file=sys.stderr)
            return None
        else:
            files.append(a)
            i += 1
    if len(files) != 1:
        print(usage, file=sys.stderr)
        return None
    return files[0], tier, as_json


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0
    sub = args[0]
    if sub == "doctor":
        rest = args[1:]
        if any(a != "--json" for a in rest):
            print("usage: python -m kproof doctor [--json]", file=sys.stderr)
            return 2
        return cmd_doctor("--json" in rest)
    if sub == "init":
        return cmd_init(args[1:])
    if sub == "ulp":
        return cmd_ulp()
    if sub == "diff":
        if len(args) < 2:
            print("usage: python -m kproof diff <file.kp|file.kasm> | <report_a.json> <report_b.json>", file=sys.stderr)
            return 2
        return cmd_diff(args[1:])
    if sub == "audit":
        parsed = _parse_kernel_cli_args(
            args[1:],
            allow_json=True,
            usage="usage: python -m kproof audit <file.kp|file.kasm|file.kbin> [--tier auto|avx2|avx512] [--json]",
        )
        if parsed is None:
            return 2
        path_str, tier, as_json = parsed
        return cmd_audit(path_str, tier, as_json)
    if sub == "explain":
        parsed = _parse_kernel_cli_args(
            args[1:],
            allow_json=False,
            usage="usage: python -m kproof explain <file.kp|file.kasm|file.kbin> [--tier auto|avx2|avx512]",
        )
        if parsed is None:
            return 2
        path_str, tier, _ = parsed
        return cmd_explain(path_str, tier)
    if sub == "negative-suite":
        root = _find_repo_root()
        qa_exe = "kproof-qa.exe" if sys.platform.startswith("win") else "kproof-qa"
        qa_bin = None
        if root:
            for sub_dir in ("release", "debug"):
                cand = root / "target" / sub_dir / qa_exe
                if _is_native_rust_cli(cand):
                    qa_bin = cand
                    break
        if not qa_bin:
            print("error: Rust `kproof-qa` binary not built yet. Run `cargo build --release -p kproof-qa`.", file=sys.stderr)
            return 2
        return subprocess.run([str(qa_bin), "negative-suite"], check=False).returncode
    if sub == "bench":
        root = _find_repo_root()
        if not root or not (root / "examples" / "benchmarks" / "honest_compare.py").is_file():
            print("error: `examples/benchmarks/honest_compare.py` only available in a source checkout.", file=sys.stderr)
            return 2
        return subprocess.run([sys.executable, str(root / "examples" / "benchmarks" / "honest_compare.py"), *args[1:]], check=False).returncode
    print(f"unknown subcommand: {sub!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
