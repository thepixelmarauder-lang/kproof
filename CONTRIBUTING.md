# Contributing to `kproof`

Thank you for your interest in contributing to `kproof`!

## 1. Frozen TCB Policy (`kproof-policy-v0.15.0`)

`crates/kproof-spec` and `crates/kproof-verify` form the CI-frozen **Static Verification TCB** (13 modular files, 13,575 LOC, `#![forbid(unsafe_code)]`, pinned `iced-x86 = "=1.22.0"`).

- **PRs outside the TCB are welcome:** compiler optimizations (`crates/kproof-lang`, `crates/kproof-encode`), Python SDK ergonomics (`python/kproof`), runtime/CLI tools, benchmarks, documentation, and ecosystem integrations (Arrow/Polars/DuckDB/PyTorch/C/C#).
- **Changes to the TCB** require a deliberate policy bump and security audit — please open an issue to discuss before modifying `crates/kproof-spec` or `crates/kproof-verify`.

## 2. Security Vulnerabilities

Please **do not** open a public GitHub issue for security bugs (especially verifier soundness escapes, CFI/decoder issues, or FFI memory-safety bugs). Report vulnerabilities privately via [GitHub Security Advisories](https://github.com/thepixelmarauder-lang/kproof/security/advisories) — see [SECURITY.md](SECURITY.md) for our threat model.

## 3. Local Development & Verification

```bash
# Rust workspace tests & strict Clippy:
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D clippy::correctness -D clippy::suspicious -D clippy::perf -A clippy::result_large_err

# Python SDK editable install + tests:
python3 -m venv .venv
.venv/bin/pip install -U pip setuptools wheel numpy
.venv/bin/pip install --no-build-isolation -e .
.venv/bin/python -m kproof doctor
cargo run --locked --release -p kproof-qa -- negative-suite
.venv/bin/python examples/showcases/test_v11_python_ux.py
.venv/bin/python examples/showcases/test_c_ext_torture.py

# Full 10-step pre-release audit (Linux / WSL2 / Codespaces):
bash scripts/audit.sh
```

## 4. Contributor License Agreement (CLA)

Because `kproof` is dual-licensed (`AGPL-3.0-only` and Commercial/OEM), external pull requests require agreement to [CLA.md](CLA.md). You retain full copyright ownership of your contributions. Include the following line in your PR description:

```text
I have read and agree to the kproof Contributor License Agreement (CLA.md).
```
