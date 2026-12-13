/* Minimal turnkey C consumer embedding `libkproof_ffi` (ABI v19, kproof-policy-v0.15.0). */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "kproof.h"

typedef struct {
    const float* x;
    float*       y;
    uint64_t     n;
    float        a;
    float        _pad;
} SaxpyCtx;

int main(void) {
    if (kproof_abi_version() != KPROOF_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: header=%u lib=%u\n", KPROOF_ABI_VERSION, kproof_abi_version());
        return 1;
    }
    KproofRegistry* reg = kproof_registry_new();
    if (!reg) {
        fprintf(stderr, "kproof_registry_new failed\n");
        return 1;
    }
    const char* src =
        "kernel c_saxpy(x: f32[n], y: mut f32[n], n: len, a: f32) {\n"
        "  for i in 0..n { y[i] = a * x[i] + y[i]; }\n"
        "}\n";
    if (kproof_register_kproof_str(reg, "c_saxpy", src) != 0) {
        fprintf(stderr, "verify failed: %s\n", kproof_last_error());
        kproof_registry_free(reg);
        return 1;
    }
    KproofKernelHandle* h = kproof_kernel_get(reg, "c_saxpy");
    if (!h) {
        fprintf(stderr, "kproof_kernel_get failed: %s\n", kproof_last_error());
        kproof_registry_free(reg);
        return 1;
    }
    float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float y[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    SaxpyCtx ctx = { x, y, 8, 2.5f, 0.0f };
    const KproofBufferDesc bufs[2] = {
        { offsetof(SaxpyCtx, x), (uint64_t)(uintptr_t)x, sizeof(x), 0u, 0u },
        { offsetof(SaxpyCtx, y), (uint64_t)(uintptr_t)y, sizeof(y), 1u, 0u },
    };
    if (kproof_call_handle_u64(h, &ctx, sizeof(ctx), bufs, 2, NULL, NULL) != 0) {
        fprintf(stderr, "call failed: %s\n", kproof_last_error());
        kproof_kernel_free(h);
        kproof_registry_free(reg);
        return 1;
    }
    printf("kproof C consumer OK: y[7]=%.1f (expected 30.0)\n", y[7]);
    kproof_kernel_free(h);
    kproof_registry_free(reg);
    return (fabsf(y[7] - 30.0f) < 1e-5f) ? 0 : 1;
}
