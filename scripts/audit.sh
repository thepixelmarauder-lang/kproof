#!/usr/bin/env bash
# One-command security audit & pre-release telemetry runner for kproof.
# Runs locked TCB SHA-256 check, supply-chain/unsafe/workflow/secret/invariant scans,
# C/C++20 -Werror + UBSan + live bindgen gate, 104-case negative corpus (all 31 DiagCodes),
# soundness fuzzer, and Python torture (incl. optional --strict fail-on-missing-scanner mode).
set -euo pipefail

STRICT=0
if [ "${CI:-}" = "true" ] || [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  STRICT=1
fi
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    *) echo "Unknown argument: $arg (supported: --strict)" >&2; exit 2 ;;
  esac
done

SKIPPED_COUNT=0
SKIPPED_REASONS=()

skip_or_fail() {
  local msg="$1"
  if [ "$STRICT" -eq 1 ]; then
    echo "    FAIL (--strict): $msg" >&2
    exit 1
  fi
  SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
  SKIPPED_REASONS+=("$msg")
  echo "    (skipped: $msg)"
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

echo "==> [1/10] Locked TCB Freeze & Zero-Unsafe Guardrail (kproof-policy-v0.15.0)"
"$PYTHON" - <<'PY'
import hashlib, pathlib, re, sys

FROZEN_TCB_SHA256 = "8484e67cda7709780ad317a99485cbc7d8cd4df527f70fd541b76eb4ae02ccc7"
FROZEN_POLICY = "kproof-policy-v0.15.0"

cargo_toml = pathlib.Path("Cargo.toml").read_text(encoding="utf-8")
assert re.search(r'iced-x86\s*=\s*(?:"=1\.22\.0"|\{[^}]*version\s*=\s*"=1\.22\.0")', cargo_toml), "iced-x86 pin drifted"
cargo_lock = pathlib.Path("Cargo.lock").read_text(encoding="utf-8")
assert 'name = "iced-x86"\nversion = "1.22.0"' in cargo_lock.replace("\r\n", "\n"), "Cargo.lock iced-x86 drifted"

spec_path = pathlib.Path("crates/kproof-spec/src/lib.rs")
spec_src = spec_path.read_text(encoding="utf-8")
assert f'POLICY_VERSION: &str = "{FROZEN_POLICY}"' in spec_src, "POLICY_VERSION drifted"
assert "#![forbid(unsafe_code)]" in spec_src[:600], "kproof-spec missing #![forbid(unsafe_code)]"

tcb_files = [spec_path] + sorted(pathlib.Path("crates/kproof-verify/src").rglob("*.rs"), key=lambda p: p.as_posix())
h = hashlib.sha256()
loc = 0
for f in tcb_files:
    raw = f.read_bytes().replace(b"\r\n", b"\n")
    rel = f.as_posix()
    h.update(rel.encode() + b"\0" + raw)
    txt = raw.decode("utf-8")
    loc += len(txt.splitlines())
    for lineno, line in enumerate(txt.splitlines(), 1):
        code_only = line.split("//", 1)[0]
        if re.search(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b)", code_only):
            sys.exit(f"FAIL: forbidden unsafe in TCB {rel}:{lineno}: {line}")

actual = h.hexdigest()
if actual != FROZEN_TCB_SHA256:
    sys.exit(f"FAIL: TCB SHA-256 drifted!\n  expected={FROZEN_TCB_SHA256}\n  actual  ={actual}")
print(f"    OK: policy={FROZEN_POLICY} files={len(tcb_files)} loc={loc} sha256={actual[:16]}...")
PY
"$PYTHON" scripts/check_single_boundary_exec.py

echo "==> [2/10] Strict Clippy lint check"
cargo clippy --locked --workspace --all-targets -- -D clippy::correctness -D clippy::suspicious -D clippy::perf -A clippy::result_large_err

echo "==> [3/10] Workspace tests + release CLI, QA & FFI build"
cargo test --locked --workspace
cargo build --locked --release -p kproof-cli -p kproof-qa -p kproof-ffi

echo "==> [4/10] 104-case negative security corpus (all 31 DiagCodes) + soundness fuzzer"
"$TARGET_DIR/release/kproof-qa" negative-suite
"$TARGET_DIR/release/kproof-qa" check-soundness --iterations 5000

echo "==> [5/10] C/C++20 ABI strict -Wall -Wextra -Werror, UBSan & live bindgen gate"
if command -v gcc >/dev/null 2>&1; then
  PY_INC="$("$PYTHON" -c "import sysconfig; print(sysconfig.get_path('include'))")"
  gcc -O2 -Wall -Wextra -Werror -fPIC -shared -I"$PY_INC" python/kproof/_kproof_ext.c -o /tmp/_kproof_ext_audit.so -ldl
  rm -f /tmp/_kproof_ext_audit.so
  if [ -f "$TARGET_DIR/release/libkproof_ffi.so" ] && "$PYTHON" -c "import numpy" >/dev/null 2>&1; then
    ASAN_LIB="$(gcc -print-file-name=libasan.so 2>/dev/null || true)"
    if [ -n "$ASAN_LIB" ] && [ -f "$ASAN_LIB" ]; then
      BID="$("$PYTHON" -c "import pathlib, sys; sys.path.insert(0, 'python/kproof'); import build_ext; print(build_ext.compute_expected_build_id(pathlib.Path('.')))")"
      TMP_ASAN="$(mktemp -d)"
      gcc -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
        -Wall -Wextra -Werror -fPIC -shared -I"$PY_INC" \
        -DKPROOF_EXPECTED_BUILD_ID_RAW="$BID" \
        python/kproof/_kproof_ext.c -o "$TMP_ASAN/_kproof_ext.so" -ldl
      cp -r python/kproof "$TMP_ASAN/kproof"
      rm -f "$TMP_ASAN/kproof"/_kproof_ext*.so "$TMP_ASAN/kproof"/_kproof_ext*.pyd
      cp "$TMP_ASAN/_kproof_ext.so" "$TMP_ASAN/kproof/_kproof_ext.so"
      LD_PRELOAD="$ASAN_LIB" ASAN_OPTIONS="detect_leaks=0:halt_on_error=1" \
        KPROOF_PREFER_PYTHONPATH=1 PYTHONPATH="$TMP_ASAN:${PYTHONPATH:-}" \
        KPROOF_FFI_LIB="$TARGET_DIR/release/libkproof_ffi.so" \
        "$PYTHON" examples/showcases/test_c_ext_torture.py --require-c-ext >/dev/null
      rm -rf "$TMP_ASAN"
      echo "    OK: _kproof_ext.c live ASan+UBSan torture (14/14)"
    else
      skip_or_fail "libasan.so not found for _kproof_ext.c ASan torture"
    fi
  fi
  gcc -O2 -g -fsanitize=undefined -fno-sanitize-recover=all -Wall -Wextra \
    -Icrates/kproof-ffi/include examples/c_bench/bench_kproof_vs_c.c \
    -L"$TARGET_DIR/release" -lkproof_ffi -Wl,-rpath,"$TARGET_DIR/release" -lm \
    -o /tmp/bench_kproof_vs_c_ubsan
  /tmp/bench_kproof_vs_c_ubsan >/dev/null
  rm -f /tmp/bench_kproof_vs_c_ubsan

  TMP_BG="$(mktemp -d)"
  "$TARGET_DIR/release/kproof" bindgen examples/kernels/aabb_overlap_avx2.kasm.json --lang c --out "$TMP_BG/aabb_overlap.h"
  gcc -fsyntax-only -Wall -Wextra -Werror -Icrates/kproof-ffi/include -I"$TMP_BG" -x c "$TMP_BG/aabb_overlap.h"
  if command -v g++ >/dev/null 2>&1; then
    g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -Icrates/kproof-ffi/include -I"$TMP_BG" -x c++ "$TMP_BG/aabb_overlap.h"
  fi
  "$TARGET_DIR/release/kproof" bindgen examples/kernels/gather_mask_avx2.kasm --lang c --out "$TMP_BG/gather_mask.h"
  sed 's/u64(0..=1073741824)/u64(0..=1024)/' examples/kernels/gather_mask_avx2.kasm > "$TMP_BG/gather_tampered.kasm"
  cat > "$TMP_BG/test_gather.c" <<CEOF
#include <math.h>
#include <stdio.h>
#include "gather_mask.h"
int main(void) {
    KproofRegistry* reg = kproof_registry_new();
    if (!reg) return 1;
    if (kproof_load_gather_mask_avx2(reg, "examples/kernels/gather_mask_avx2.kasm") != 0) return 2;
    const uint32_t indices[8] = {0u, 1u, 2u, 3u, 5u, 7u, 100u, 103u};
    const float table[4] = {1.5f, 2.25f, 3.5f, 4.75f};
    GatherMaskAvx2Ctx ctx = { indices, table, 8u, 4u };
    KproofBufferDesc bufs[2];
    kproof_make_bufs_gather_mask_avx2(&ctx, sizeof(indices), sizeof(table), bufs);
    float want = 0.0f;
    for (int i = 0; i < 8; ++i) want += table[indices[i] & 3u];
    float r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (kproof_run_gather_mask_avx2(reg, &ctx, bufs, 2, &r1) != 0) return 3;
    KproofKernelHandle* h = kproof_kernel_get(reg, "gather_mask_avx2");
    if (!h) return 4;
    if (kproof_run_handle_gather_mask_avx2(h, &ctx, bufs, 2, &r2) != 0) return 5;
    KproofExecOpts opts = { (uint32_t)sizeof(KproofExecOpts), KPROOF_EXEC_FLAG_FLUSH_DENORMALS, 0u };
    if (kproof_run_handle_gather_mask_avx2_opts(h, &ctx, bufs, 2, &opts, &r3) != 0) return 6;
    if (fabsf(r1 - want) > 1e-4f || fabsf(r2 - want) > 1e-4f || fabsf(r3 - want) > 1e-4f) return 7;
    /* Short buffer (N-1 bytes) MUST be rejected by Rust boundary (-4) */
    KproofBufferDesc short_bufs[2] = { bufs[0], bufs[1] };
    short_bufs[0].byte_len = sizeof(indices) - 1u;
    if (kproof_run_handle_gather_mask_avx2(h, &ctx, short_bufs, 2, &r2) != -4) return 9;
    kproof_kernel_free(h);
    kproof_registry_free(reg);
    KproofRegistry* reg2 = kproof_registry_new();
    int tamper_rc = kproof_load_gather_mask_avx2(reg2, "$TMP_BG/gather_tampered.kasm");
    kproof_registry_free(reg2);
    if (tamper_rc != -3) return 8;
    return 0;
}
CEOF
  gcc -O2 -g -fsanitize=undefined -fno-sanitize-recover=all -Wall -Wextra -Werror \
    -Icrates/kproof-ffi/include -I"$TMP_BG" "$TMP_BG/test_gather.c" \
    -L"$TARGET_DIR/release" -lkproof_ffi -Wl,-rpath,"$TARGET_DIR/release" -lm \
    -o "$TMP_BG/test_gather_c"
  "$TMP_BG/test_gather_c"
  if command -v g++ >/dev/null 2>&1; then
    g++ -std=c++20 -O2 -Wall -Wextra -Werror \
      -Icrates/kproof-ffi/include -I"$TMP_BG" -x c++ "$TMP_BG/test_gather.c" \
      -L"$TARGET_DIR/release" -lkproof_ffi -Wl,-rpath,"$TARGET_DIR/release" -lm \
      -o "$TMP_BG/test_gather_cpp20"
    "$TMP_BG/test_gather_cpp20"
  fi
  rm -rf "$TMP_BG"
  echo "    OK: _kproof_ext.c (-Werror) + bench_kproof_vs_c (UBSan) + C/C++20 live bindgen"
else
  skip_or_fail "gcc not installed"
fi

echo "==> [6/10] Supply-chain audit (cargo-deny, if installed)"
if command -v cargo-deny >/dev/null 2>&1 && [ -f deny.toml ]; then
  cargo deny check
else
  skip_or_fail "cargo-deny or deny.toml not present"
fi

echo "==> [7/10] Unsafe surface audit (cargo-geiger on 0-unsafe crates, if installed)"
if command -v cargo-geiger >/dev/null 2>&1; then
  for c in kproof-spec kproof-verify kproof-encode kproof-store kproof-lang; do
    echo "    checking $c..."
    cargo geiger --manifest-path "$ROOT/crates/$c/Cargo.toml" --output-format Ascii --forbid-only >/dev/null
  done
  echo "    OK: cargo-geiger checked non-OS crates"
else
  skip_or_fail "cargo-geiger not installed"
fi

echo "==> [8/10] GitHub Actions security lint (zizmor, if installed)"
if command -v zizmor >/dev/null 2>&1; then
  zizmor --no-online-audits .github/workflows/
else
  skip_or_fail "zizmor not installed"
fi

echo "==> [9/10] Secret scan (gitleaks, if installed)"
if command -v gitleaks >/dev/null 2>&1; then
  for d in crates python examples .github scripts; do
    [ -d "$d" ] && gitleaks dir --no-banner "$d"
  done
else
  skip_or_fail "gitleaks not installed"
fi

echo "==> [10/10] Python custom invariant lint (semgrep, if installed) & C-ext torture"
if command -v semgrep >/dev/null 2>&1 && [ -f .semgrep.yml ]; then
  semgrep --config .semgrep.yml --metrics=off --no-git-ignore --error --quiet python/kproof setup.py
  semgrep --config .semgrep.yml --severity ERROR --metrics=off --no-git-ignore --error --quiet examples
else
  skip_or_fail "semgrep not installed"
fi
if "$PYTHON" -c "import kproof; assert kproof.doctor()['fast_c_ext']" >/dev/null 2>&1; then
  FFI_LIB_PATH=""
  if [ -f "$TARGET_DIR/release/libkproof_ffi.so" ]; then
    FFI_LIB_PATH="$TARGET_DIR/release/libkproof_ffi.so"
  elif [ -f "$TARGET_DIR/release/kproof_ffi.dll" ]; then
    FFI_LIB_PATH="$TARGET_DIR/release/kproof_ffi.dll"
  elif [ -f "$TARGET_DIR/release/libkproof_ffi.dylib" ]; then
    FFI_LIB_PATH="$TARGET_DIR/release/libkproof_ffi.dylib"
  fi
  if [ -n "$FFI_LIB_PATH" ] && (ls python/kproof/_kproof_ext*.so >/dev/null 2>&1 || ls python/kproof/_kproof_ext*.pyd >/dev/null 2>&1); then
    KPROOF_FFI_LIB="$FFI_LIB_PATH" "$PYTHON" examples/showcases/test_c_ext_torture.py --require-c-ext
  else
    KPROOF_FFI_LIB="${KPROOF_FFI_LIB:-$FFI_LIB_PATH}" "$PYTHON" -c "
import kproof, numpy as np
d = kproof.doctor()
assert d['fast_c_ext'] and d['abi_version'] == kproof.EXPECTED_ABI_VERSION
k = kproof.compile_untrusted('kernel smoke(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i] * 2.0; } }')
with k:
    x = np.arange(64, dtype=np.float32); out = np.zeros(64, dtype=np.float32)
    k(x, out, 64)
    assert np.allclose(out, x * 2.0)
print('    OK: installed kproof C-ext smoke verified:', d['policy_version'])
"
  fi
else
  skip_or_fail "Python kproof C-ext not installed in $PYTHON"
fi

if [ "$SKIPPED_COUNT" -gt 0 ]; then
  echo "==> PARTIAL KPROOF AUDIT: ${SKIPPED_COUNT} check(s) skipped (not a full release gate):"
  for reason in "${SKIPPED_REASONS[@]}"; do
    echo "    - $reason"
  done
  echo "    Install missing tools and re-run with \`bash scripts/audit.sh --strict\` before release."
else
  echo "==> ALL KPROOF AUDIT CHECKS PASSED."
fi
