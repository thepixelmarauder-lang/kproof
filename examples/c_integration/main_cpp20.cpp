/*
 * C++20 zero-copy integration example for `kproof.hpp` (`std::span<T>` + RAII + `.kbin` replay).
 *
 * Build (Linux GCC / Clang):
 *   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Icrates/kproof-ffi/include \
 *       examples/c_integration/main_cpp20.cpp -Ltarget/release -lkproof_ffi \
 *       -Wl,-rpath,$PWD/target/release -o /tmp/kproof_cpp20_demo && /tmp/kproof_cpp20_demo
 *
 * Build (Windows MSVC Developer Prompt):
 *   cl /nologo /O2 /std:c++20 /EHsc /W4 /WX /Icrates\kproof-ffi\include \
 *       examples\c_integration\main_cpp20.cpp /link target\release\kproof_ffi.dll.lib
 */

#include "kproof.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

struct ScaleBiasCtx {
    const float* x;
    float* out;
    uint64_t n;
    float gain;
};

int main() {
    kproof::Registry reg;

    const char* kp_src = R"KP(
fn soft_sat(v: f32) -> f32 {
    if v > 4.0 { return 4.0; }
    if v < -4.0 { return -4.0; }
    return tanh(v);
}

kernel cpp_sat_scale(x: f32[n], out: mut f32[n], n: len, gain: f32) {
    for i in 0..n {
        out[i] = soft_sat(x[i] * gain);
    }
}
)KP";

    // 1. Compile + statically verify via frozen kproof-verify TCB
    kproof::Kernel kern = reg.compile_kproof("cpp_sat_scale", kp_src);
    const std::string bundle = reg.export_bundle_json("cpp_sat_scale");

    // 2. Cold zero-compiler reload from portable `.kbin` bundle
    kproof::Registry cold_reg;
    kproof::Kernel cold_kern = cold_reg.load_bundle_json("cpp_sat_scale", bundle);

    constexpr size_t N = 4096;
    std::vector<float> x(N);
    std::vector<float> out(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        x[i] = -3.0f + 6.0f * (static_cast<float>(i) / static_cast<float>(N));
    }

    ScaleBiasCtx ctx{x.data(), out.data(), static_cast<uint64_t>(N), 1.5f};

    // Execute across FastPool worker threads
    const std::array<KproofBufferDesc, 2> bufs = {
        kproof::make_ro_buf<float>(offsetof(ScaleBiasCtx, x), x),
        kproof::make_rw_buf<float>(offsetof(ScaleBiasCtx, out), out),
    };
    const std::array<size_t, 2> ptr_offs = {
        offsetof(ScaleBiasCtx, x),
        offsetof(ScaleBiasCtx, out),
    };
    const std::array<size_t, 2> ptr_eszs = {sizeof(float), sizeof(float)};
    cold_kern.call_parallel(ctx, bufs, offsetof(ScaleBiasCtx, n), N, ptr_offs, ptr_eszs, /*workers=*/2);

    // 3. Verify parity
    double max_err = 0.0;
    double sum_out = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const float scaled = x[i] * 1.5f;
        const float want = (scaled > 4.0f) ? 4.0f : (scaled < -4.0f ? -4.0f : std::tanh(scaled));
        const double err = std::abs(static_cast<double>(out[i]) - static_cast<double>(want));
        if (err > max_err) max_err = err;
        sum_out += static_cast<double>(out[i]);
    }
    if (max_err > 1e-5) {
        std::cerr << "FAIL: max_err=" << max_err << "\n";
        return 1;
    }

    // 4. Exercise single-barrier multi-job batch dispatch + scoped FTZ/DAZ exec options
    constexpr size_t BATCH_W = 64;
    std::vector<float> b_in0(BATCH_W, 0.5f);
    std::vector<float> b_in1(BATCH_W, 1.0f);
    std::vector<float> b_out0(BATCH_W, -99.0f);
    std::vector<float> b_out1(BATCH_W, -99.0f);
    ScaleBiasCtx b_ctx0{b_in0.data(), b_out0.data(), static_cast<uint64_t>(BATCH_W), 1.0f};
    ScaleBiasCtx b_ctx1{b_in1.data(), b_out1.data(), static_cast<uint64_t>(BATCH_W), 1.5f};
    const std::array<KproofBufferDesc, 2> b_bufs0 = {
        kproof::make_ro_buf<float>(offsetof(ScaleBiasCtx, x), b_in0),
        kproof::make_rw_buf<float>(offsetof(ScaleBiasCtx, out), b_out0),
    };
    const std::array<KproofBufferDesc, 2> b_bufs1 = {
        kproof::make_ro_buf<float>(offsetof(ScaleBiasCtx, x), b_in1),
        kproof::make_rw_buf<float>(offsetof(ScaleBiasCtx, out), b_out1),
    };
    const std::array<KproofBatchJob, 2> batch_jobs = {{
        KproofBatchJob{cold_kern.raw(), &b_ctx0, sizeof(ScaleBiasCtx), b_bufs0.data(), b_bufs0.size(), 0, 0, 0, nullptr, nullptr, 0},
        KproofBatchJob{cold_kern.raw(), &b_ctx1, sizeof(ScaleBiasCtx), b_bufs1.data(), b_bufs1.size(), 0, 0, 0, nullptr, nullptr, 0},
    }};
    kproof::call_batch(batch_jobs, /*workers=*/2, KPROOF_EXEC_FLAG_FLUSH_DENORMALS);
    if (std::abs(b_out0[0] - std::tanh(0.5f)) > 1e-5f ||
        std::abs(b_out1[0] - std::tanh(1.5f)) > 1e-5f) {
        std::cerr << "FAIL: batch dispatch parity mismatch\n";
        return 1;
    }

    // 5. Confirm hostile OOB kernel is rejected with kproof::Error
    bool blocked = false;
    try {
        (void)reg.compile_kproof(
            "bad_oob",
            "kernel bad_oob(x: f32[n], out: mut f32[n], n: len) { for i in 0..n { out[i] = x[i + 5]; } }");
    } catch (const kproof::Error&) {
        blocked = true;
    }
    if (!blocked) {
        std::cerr << "FAIL: hostile OOB kernel was not rejected!\n";
        return 1;
    }

    std::cout << "[PASS] C++20 kproof.hpp demo: ABI v" << kproof::abi_version()
              << ", N=" << N << ", mean=" << (sum_out / static_cast<double>(N))
              << ", max_err=" << max_err << ", hostile OOB blocked=true\n";
    return 0;
}
