"""Build optional `_kproof_ext` CPython vectorcall fast-path extension in-place (zero external deps)."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


def compute_expected_build_id(repo_root: Path) -> str | None:
    """Compute the exact SHA-256 Build-ID produced by `crates/kproof-ffi/build.rs`."""
    env_id = os.environ.get("KPROOF_EXPECTED_BUILD_ID", "").strip().lower()
    if len(env_id) == 64 and all(c in "0123456789abcdef" for c in env_id):
        return env_id
    hdr_path = repo_root / "crates" / "kproof-ffi" / "include" / "kproof.h"
    spec_path = repo_root / "crates" / "kproof-spec" / "src" / "lib.rs"
    cargo_path = repo_root / "Cargo.toml"
    if not (hdr_path.is_file() and spec_path.is_file() and cargo_path.is_file()):
        return None
    norm_hdr = hdr_path.read_bytes().replace(b"\r", b"")
    spec_txt = spec_path.read_text(encoding="utf-8")
    m_pol = re.search(r'pub const POLICY_VERSION:\s*&str\s*=\s*"([^"]+)"', spec_txt)
    if not m_pol:
        return None
    policy_ver = m_pol.group(1)
    cargo_txt = cargo_path.read_text(encoding="utf-8")
    m_ver = re.search(r'^\s*version\s*=\s*"([^"]+)"', cargo_txt, re.MULTILINE)
    if not m_ver:
        return None
    pkg_ver = m_ver.group(1)
    payload = norm_hdr + b"\n" + policy_ver.encode("utf-8") + b"\n" + pkg_ver.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build() -> Path:
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    expected_build_id = compute_expected_build_id(repo_root)
    src = here / "_kproof_ext.c"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    out = here / f"_kproof_ext{ext_suffix}"
    tmp_out = here / f"_kproof_ext_staging_{os.getpid()}{ext_suffix}"
    inc = sysconfig.get_path("include")
    plat_inc = sysconfig.get_path("platinclude")

    # Clean up any leftover renamed `.old.*` extension files from prior Windows rebuilds
    for stale in here.glob("_kproof_ext*.old.*"):
        try:
            stale.unlink()
        except OSError:
            pass

    if os.name == "nt":
        # Find Python libs directory and MSVC `cl.exe`
        py_base = Path(sys.base_prefix)
        lib_dir = py_base / "libs"
        cl = shutil.which("cl")
        if cl is None:
            raise RuntimeError("MSVC `cl.exe` not on PATH (run from Developer Prompt or let `kproof` use pure-ctypes fallback)")
        cmd = [
            cl,
            "/O2",
            "/MD",
            "/std:c11",
            "/W3",
            "/LD",
            "/nologo",
            f"/I{inc}",
        ]
        if expected_build_id:
            cmd.append(f"/DKPROOF_EXPECTED_BUILD_ID_RAW={expected_build_id}")
        if plat_inc and plat_inc != inc:
            cmd.append(f"/I{plat_inc}")
        cmd.extend([
            str(src),
            f"/Fe:{tmp_out}",
            "/link",
            f"/LIBPATH:{lib_dir}",
        ])
    else:
        cc_raw = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or "cc"
        cmd = [
            *shlex.split(cc_raw),
            "-O3",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            f"-I{inc}",
        ]
        if expected_build_id:
            cmd.append(f"-DKPROOF_EXPECTED_BUILD_ID_RAW={expected_build_id}")
        if plat_inc and plat_inc != inc:
            cmd.append(f"-I{plat_inc}")
        cmd.extend([
            str(src),
            "-o",
            str(tmp_out),
        ])
        if sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        elif sys.platform.startswith("linux"):
            cmd.append("-ldl")
    print("Building _kproof_ext:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(here))
        try:
            os.replace(str(tmp_out), str(out))
        except PermissionError:
            if os.name != "nt" or not out.exists():
                raise
            # Windows allows renaming an already-loaded `.pyd` (e.g. when run as `python -m kproof.build_ext`)
            backup = here / f"_kproof_ext{ext_suffix}.old.{os.getpid()}"
            os.replace(str(out), str(backup))
            os.replace(str(tmp_out), str(out))
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        if os.name == "nt":
            for ext in (".obj", ".lib", ".exp"):
                for junk in (
                    here / f"_kproof_ext{ext}",
                    out.with_suffix(ext),
                    tmp_out.with_suffix(ext),
                ):
                    try:
                        if junk.is_file():
                            junk.unlink()
                    except OSError:
                        pass
    print("Built:", out)
    return out


if __name__ == "__main__":
    build()
