#!/usr/bin/env python3
"""CI guardrail enforcing kproof's single-Rust-boundary execution invariant.

Verifies that:
1. No non-test Rust code outside `kproof-exec`, `kproof-runtime`, `kproof-qa`, and the two
   authorized FFI execution sinks (`kproof-ffi/src/dispatch.rs`, `kproof-ffi/src/pool.rs`)
   touches raw executable pointers (`.code_ptr()`, `call_0..4`, `call_raw_*`, `transmute`).
2. Even inside `kproof-ffi/src/{dispatch,pool}.rs`, `.code_ptr()`, `call_0..4`, and `transmute`
   are forbidden; only `call_raw_{u64,f32}` are allowed, and `dispatch.rs`, `parallel.rs`, and
   `batch.rs` all invoke `validate_with_buffers(`.
3. No Python module in `python/kproof/` casts executable addresses via `ctypes.CFUNCTYPE`.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

FORBIDDEN_ANYWHERE_NON_EXEC = re.compile(
    r"\.code_ptr\s*\(|\bcall_(?:0|1|1_f32|2|3|3_f32|4)\s*\(|\btransmute\b"
)
FORBIDDEN_CALL_RAW = re.compile(r"\bcall_raw_(?:u64|f32)\s*\(")
PY_FORBIDDEN = re.compile(r"\bCFUNCTYPE\b")

ALLOWED_EXEC_CRATES = {"kproof-exec", "kproof-runtime", "kproof-qa"}
ALLOWED_CALL_RAW_FILES = {
    "crates/kproof-ffi/src/dispatch.rs",
    "crates/kproof-ffi/src/pool.rs",
}
REQUIRED_VALIDATE_FILES = {
    "crates/kproof-ffi/src/dispatch.rs": 2,   # call_prepared_u64 + call_prepared_f32
    "crates/kproof-ffi/src/parallel.rs": 3,   # 1D, reduce, compact
    "crates/kproof-ffi/src/batch.rs": 1,      # kproof_call_handle_batch_inner
}


def strip_cfg_test_tail(text: str) -> str:
    """Truncate trailing `#[cfg(test)] mod tests` blocks from non-test source files."""
    m = re.search(r"(?m)^#\[cfg\(test\)\]\s*\n\s*mod\s+tests\b", text)
    return text[: m.start()] if m else text


def strip_line_comment(line: str) -> str:
    return line.split("//", 1)[0]


def main() -> int:
    errors: list[str] = []

    for rs in sorted((ROOT / "crates").rglob("*.rs")):
        rel = rs.relative_to(ROOT).as_posix()
        parts = rel.split("/")
        crate = parts[1] if len(parts) > 1 else ""
        if crate in ALLOWED_EXEC_CRATES:
            continue
        if "/tests/" in f"/{rel}" or re.search(r"/tests[^/]*\.rs$", rel):
            continue

        body = strip_cfg_test_tail(rs.read_text(encoding="utf-8"))
        for lineno, line in enumerate(body.splitlines(), 1):
            code = strip_line_comment(line)
            if FORBIDDEN_ANYWHERE_NON_EXEC.search(code):
                errors.append(f"{rel}:{lineno}: forbidden direct exec primitive outside exec/runtime: {line.strip()}")
            if rel not in ALLOWED_CALL_RAW_FILES and FORBIDDEN_CALL_RAW.search(code):
                errors.append(f"{rel}:{lineno}: forbidden call_raw_* outside authorized FFI sinks: {line.strip()}")

    for rel, min_hits in REQUIRED_VALIDATE_FILES.items():
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"missing expected FFI boundary file: {rel}")
            continue
        body = strip_cfg_test_tail(path.read_text(encoding="utf-8"))
        hits = len(re.findall(r"\bvalidate_with_buffers\s*\(", body))
        if hits < min_hits:
            errors.append(
                f"{rel}: expected at least {min_hits} validate_with_buffers(...) calls, found {hits}"
            )

    for py in sorted((ROOT / "python" / "kproof").rglob("*.py")):
        rel = py.relative_to(ROOT).as_posix()
        text = py.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            code = line.split("#", 1)[0]
            if PY_FORBIDDEN.search(code):
                errors.append(f"{rel}:{lineno}: forbidden CFUNCTYPE raw code call in Python SDK: {line.strip()}")

    if errors:
        print("FAIL: single-boundary-exec guard detected violations:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OK: single-boundary-exec guard passed (all FFI/Python execution routes through Rust KproofBufferDesc boundary).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
