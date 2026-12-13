"""Turnkey setuptools build script for `kproof`.

Running `pip install -e .` or `pip install .` automatically:
  1. Builds the Rust TCB native library (`cargo build --release -p kproof-ffi`) if not already present,
     and bundles it into the installed package for non-editable wheel/sdist installs.
  2. Compiles the optional zero-dependency CPython vectorcall C-extension (`kproof._kproof_ext`)
     whenever a C compiler and `Python.h` are available, gracefully falling back to pure-ctypes.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _native_lib_name() -> str:
    if sys.platform.startswith("win"):
        return "kproof_ffi.dll"
    if sys.platform == "darwin":
        return "libkproof_ffi.dylib"
    return "libkproof_ffi.so"


def _ensure_rust_ffi_lib(inplace: bool, build_lib: str | None) -> None:
    repo_root = Path(__file__).resolve().parent
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.is_file():
        return

    lib_name = _native_lib_name()
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if os.environ.get("CARGO_TARGET_DIR") else (repo_root / "target")
    cargo_target = (os.environ.get("CARGO_BUILD_TARGET") or "").strip()
    built_lib = (target_dir / cargo_target / "release" / lib_name) if cargo_target else (target_dir / "release" / lib_name)
    skip_rust = os.environ.get("KPROOF_SKIP_RUST_BUILD") == "1"

    if not skip_rust:
        cargo = shutil.which("cargo")
        if cargo is None:
            if not built_lib.is_file():
                raise RuntimeError(
                    f"[kproof] error: `{lib_name}` not found at {built_lib} and `cargo` is not on PATH. "
                    "Install Rust (https://rustup.rs) so `setup.py` can compile `kproof-ffi`, "
                    "or set `KPROOF_SKIP_RUST_BUILD=1` only when installing in non-x86 FallbackKernel mode."
                )
        else:
            # Always run Cargo's fast incremental check (~0.2s no-op when up-to-date) so `git pull && pip install -e .`
            # never silently runs against a stale `libkproof_ffi.so` / `kproof_ffi.dll`.
            cmd = [cargo, "build", "--release", "-p", "kproof-ffi"]
            if (repo_root / "Cargo.lock").is_file():
                cmd.insert(3, "--locked")
            if cargo_target:
                cmd.extend(["--target", cargo_target])
            print(f"[kproof] Ensuring Rust TCB native library is up to date (`{' '.join(cmd)}`)...")
            subprocess.run(
                cmd,
                cwd=str(repo_root),
                check=True,
            )

    if not inplace and build_lib:
        if built_lib.is_file():
            dst_dir = Path(build_lib) / "kproof"
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / lib_name
            shutil.copy2(built_lib, dst)
            print(f"[kproof] Bundled native TCB library into {dst}")
        elif not skip_rust or (platform.machine().lower() in ("amd64", "x86_64", "x64") and os.environ.get("KPROOF_ALLOW_MISSING_NATIVE_LIB") != "1"):
            raise RuntimeError(
                f"[kproof] error: expected built native library `{built_lib}` to bundle into wheel, but it was not found."
            )


class OptionalBuildExt(build_ext):
    def run(self) -> None:
        _ensure_rust_ffi_lib(bool(self.inplace), self.build_lib)
        require_c_ext = os.environ.get("KPROOF_REQUIRE_C_EXT") == "1"
        if sysconfig.get_config_var("Py_GIL_DISABLED") and not require_c_ext:
            print("[kproof] free-threaded Python detected; skipping optional GIL-only _kproof_ext (using thread-safe ctypes).")
            return
        try:
            super().run()
        except Exception as exc:
            if require_c_ext:
                raise
            print(f"[kproof] optional _kproof_ext C-extension skipped ({exc}); using pure-ctypes fallback.")

    def build_extension(self, ext: Extension) -> None:
        require_c_ext = os.environ.get("KPROOF_REQUIRE_C_EXT") == "1"
        is_msvc = getattr(self.compiler, "compiler_type", "") == "msvc"
        ext.extra_compile_args = ["/O2", "/std:c11", "/W3"] if is_msvc else ["-O3", "-std=c11", "-Wall", "-Wextra"]
        try:
            super().build_extension(ext)
        except Exception as exc:
            if require_c_ext:
                raise
            print(f"[kproof] optional _kproof_ext C-extension build failed ({exc}); using pure-ctypes fallback.")


setup(
    ext_modules=[
        Extension(
            "kproof._kproof_ext",
            sources=["python/kproof/_kproof_ext.c"],
        )
    ],
    cmdclass={"build_ext": OptionalBuildExt},
)
