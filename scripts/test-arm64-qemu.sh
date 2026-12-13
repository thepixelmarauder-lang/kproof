#!/usr/bin/env bash
# Local zero-cost AArch64 (ARM64) cross-compilation & live QEMU (`-cpu max`) test runner.
# Runs the entire workspace cross-check, pure-Rust TCB & verifier tests, live AArch64
# W^X page execution (`brk #0` trap padding + I-cache invalidation + `PROT_NONE` guard pages),
# FFI validator tests, and the 104-case ARM64 `kproof-qa negative-suite`.
#
# Prerequisites on Ubuntu / WSL2:
#   rustup target add aarch64-unknown-linux-gnu
#   sudo apt-get install -y --no-install-recommends gcc-aarch64-linux-gnu libc6-dev-arm64-cross qemu-user
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"

for tool in cargo aarch64-linux-gnu-gcc qemu-aarch64; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: required tool '$tool' not found on PATH." >&2
    exit 1
  fi
done

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/kproof_arm64_target}"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER:-aarch64-linux-gnu-gcc}"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="${CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER:-qemu-aarch64 -cpu max -L /usr/aarch64-linux-gnu}"
TARGET="aarch64-unknown-linux-gnu"

echo "==> [ARM64 1/6] Cross-checking entire workspace ($TARGET)"
cargo check --locked --workspace --all-targets --target "$TARGET"

echo "==> [ARM64 2/6] Running kproof-spec & kproof-verify tests live under qemu-aarch64 -cpu max"
cargo test --locked -p kproof-spec --target "$TARGET"
cargo test --locked -p kproof-verify --lib --test domain_edge_cases --test v013_policy_tests --test wave8_tcb_stress_and_oracle --test security_audit_regressions --target "$TARGET"

echo "==> [ARM64 3/6] Running kproof-encode & kproof-store (single-process) tests live on ARM64"
cargo test --locked -p kproof-encode --target "$TARGET"
cargo test --locked -p kproof-store --lib --target "$TARGET" -- --skip multi_process_playbook_lock_and_cache_storm

echo "==> [ARM64 4/6] Running kproof-exec live AArch64 W^X + GuardedBuffer + verified AArch64 kernel execution tests"
cargo test --locked -p kproof-exec --lib --target "$TARGET" -- wx_mem::tests mxcsr::aarch64_tests dispatcher_tier_overrides_empty_and_fail_closed_unselected_variant
cargo test --locked -p kproof-exec --test aarch64_verify_and_exec --target "$TARGET"

echo "==> [ARM64 5/6] Running kproof-ffi live AArch64 validator tests"
cargo test --locked -p kproof-ffi --lib --target "$TARGET" -- raw_slice_span_and_rw_aliasing_validator_edge_cases

echo "==> [ARM64 6/6] Running ARM64 kproof-qa 104-case negative-suite"
cargo build --locked -p kproof-qa --target "$TARGET"
qemu-aarch64 -cpu max -L /usr/aarch64-linux-gnu "$CARGO_TARGET_DIR/$TARGET/debug/kproof-qa" negative-suite | tail -n 5

echo "==> ALL LOCAL ARM64 QEMU TESTS PASSED."
