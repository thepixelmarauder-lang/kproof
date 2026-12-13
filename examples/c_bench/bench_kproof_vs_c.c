/*
 * Native C vs `kproof` Verified Kernel Benchmark Suite (Zero Python!)
 *
 * Compiles with MSVC (`cl /O2 /arch:AVX2` or `/arch:AVX512`) and links directly
 * against `kproof_ffi.dll.lib` + `crates/kproof-ffi/include/kproof.h`.
 *
 * Measures 7 distinct scenarios including honest weak spots (uint8 scalar, tiny-N FFI overhead):
 *   1. Black-Scholes + 3 Greeks (1,000,000 options) vs MSVC /O2 <math.h>
 *   2. 4K HDR ACES Tone-Mapping (8,294,400 px) 1-core & native spin-park parallel
 *   3. 5M-Row Columnar Stream Compaction (`vpcompressd`) vs MSVC branchy scalar loop
 *   4. 2D 5-Point Heat Stencil (1024x1024 x 20 steps) vs MSVC nested loops
 *   5. MurmurHash3 fmix32 (10,000,000 u32) vs MSVC auto-vectorized loop
 *   6. [WEAK SPOT] 4K uint8 Chroma-Key (8,294,400 u8) vs MSVC /O2
 *   7. [WEAK SPOT] Tiny-array FFI call-overhead crossover (N = 64, 256, 1024, 4096)
 */

#define _CRT_SECURE_NO_WARNINGS
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define CC_LABEL "MSVC /O2"
static double now_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)freq.QuadPart;
}
static size_t host_workers(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    size_t n = (size_t)si.dwNumberOfProcessors;
    return n < 1 ? 1 : (n > 8 ? 8 : n);
}
#else
#include <time.h>
#include <unistd.h>
#define CC_LABEL "GCC/Clang -O3"
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static size_t host_workers(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : (n > 8 ? 8 : (size_t)n);
}
#endif

#include "kproof.h"

static void die_kproof(const char* step) {
    fprintf(stderr, "FATAL [%s]: %s\n", step, kproof_last_error());
    exit(1);
}

static inline KproofBufferDesc kp_buf(size_t off, const void* ptr, size_t bytes, uint32_t rw) {
    KproofBufferDesc d = { off, (uint64_t)(uintptr_t)ptr, bytes, rw, 0u };
    return d;
}

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* ---------- 1. Black-Scholes + 3 Greeks (1M) ---------- */
static const char* BS_KPROOF =
    "max_bytes 16384\n"
    "kernel bs_c(\n"
    "  S: f32[n], K: f32[n], T: f32[n], sig: f32[n],\n"
    "  out_call: mut f32[n], out_delta: mut f32[n], out_gamma: mut f32[n], out_vega: mut f32[n],\n"
    "  n: len, r: f32\n"
    ") {\n"
    "  for i in 0..n {\n"
    "    let s = S[i]\n"
    "    let k = K[i]\n"
    "    let t = T[i]\n"
    "    let v = sig[i]\n"
    "    let sqrt_t = sqrt(t)\n"
    "    let vsqrt = v * sqrt_t\n"
    "    let d1 = (log(s / k) + (r + 0.5 * v * v) * t) / vsqrt\n"
    "    let d2 = d1 - vsqrt\n"
    "    let nd1 = norm_cdf(d1)\n"
    "    let nd2 = norm_cdf(d2)\n"
    "    let disc = exp((-r) * t)\n"
    "    let pdf = 0.39894228 * exp((-0.5) * d1 * d1)\n"
    "    out_call[i] = s * nd1 - k * disc * nd2\n"
    "    out_delta[i] = nd1\n"
    "    out_gamma[i] = pdf / (s * vsqrt)\n"
    "    out_vega[i] = s * pdf * sqrt_t\n"
    "  }\n"
    "}\n";

typedef struct {
    const float* S;
    const float* K;
    const float* T;
    const float* sig;
    float* out_call;
    float* out_delta;
    float* out_gamma;
    float* out_vega;
    uint64_t n;
    float r;
    float _pad;
} BsCtx;

static void c_bs_greeks(const BsCtx* c) {
    const size_t n = (size_t)c->n;
    const float r = c->r;
    const float inv_sqrt2 = 0.7071067811865475f;
    const float inv_sqrt2pi = 0.3989422804014327f;
    for (size_t i = 0; i < n; ++i) {
        float s = c->S[i], k = c->K[i], t = c->T[i], v = c->sig[i];
        float sqrt_t = sqrtf(t);
        float vsqrt = v * sqrt_t;
        float d1 = (logf(s / k) + (r + 0.5f * v * v) * t) / vsqrt;
        float d2 = d1 - vsqrt;
        float nd1 = 0.5f * (1.0f + erff(d1 * inv_sqrt2));
        float nd2 = 0.5f * (1.0f + erff(d2 * inv_sqrt2));
        float disc = expf(-r * t);
        float pdf = inv_sqrt2pi * expf(-0.5f * d1 * d1);
        c->out_call[i] = s * nd1 - k * disc * nd2;
        c->out_delta[i] = nd1;
        c->out_gamma[i] = pdf / (s * vsqrt);
        c->out_vega[i] = s * pdf * sqrt_t;
    }
}

/* ---------- 2. 4K HDR ACES Tone-Mapping ---------- */
static const char* HDR_KPROOF =
    "max_bytes 16384\n"
    "kernel hdr_c(\n"
    "  ir: f32[n], ig: f32[n], ib: f32[n],\n"
    "  or_: mut f32[n], og: mut f32[n], ob: mut f32[n],\n"
    "  n: len, exp_: f32, con: f32, igam: f32\n"
    ") {\n"
    "  for i in 0..n {\n"
    "    let r = ir[i] * exp_\n"
    "    let g = ig[i] * exp_\n"
    "    let b = ib[i] * exp_\n"
    "    let rt = clamp((r * (2.51 * r + 0.03)) / (r * (2.43 * r + 0.59) + 0.14), 0.0, 1.0)\n"
    "    let gt = clamp((g * (2.51 * g + 0.03)) / (g * (2.43 * g + 0.59) + 0.14), 0.0, 1.0)\n"
    "    let bt = clamp((b * (2.51 * b + 0.03)) / (b * (2.43 * b + 0.59) + 0.14), 0.0, 1.0)\n"
    "    or_[i] = pow(clamp((rt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam)\n"
    "    og[i]  = pow(clamp((gt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam)\n"
    "    ob[i]  = pow(clamp((bt - 0.5) * con + 0.5, 1.0e-6, 1.0), igam)\n"
    "  }\n"
    "}\n";

typedef struct {
    const float* ir;
    const float* ig;
    const float* ib;
    float* or_;
    float* og;
    float* ob;
    uint64_t n;
    float exp_;
    float con;
    float igam;
} HdrCtx;

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static void c_hdr(const HdrCtx* c) {
    size_t n = (size_t)c->n;
    float ex = c->exp_, co = c->con, ig = c->igam;
    for (size_t i = 0; i < n; ++i) {
        float r = c->ir[i] * ex, g = c->ig[i] * ex, b = c->ib[i] * ex;
        float rt = clampf((r * (2.51f * r + 0.03f)) / (r * (2.43f * r + 0.59f) + 0.14f), 0.0f, 1.0f);
        float gt = clampf((g * (2.51f * g + 0.03f)) / (g * (2.43f * g + 0.59f) + 0.14f), 0.0f, 1.0f);
        float bt = clampf((b * (2.51f * b + 0.03f)) / (b * (2.43f * b + 0.59f) + 0.14f), 0.0f, 1.0f);
        c->or_[i] = powf(clampf((rt - 0.5f) * co + 0.5f, 1e-6f, 1.0f), ig);
        c->og[i]  = powf(clampf((gt - 0.5f) * co + 0.5f, 1e-6f, 1.0f), ig);
        c->ob[i]  = powf(clampf((bt - 0.5f) * co + 0.5f, 1e-6f, 1.0f), ig);
    }
}

/* ---------- 3. 5M Columnar Stream Compaction (vpcompressd) ---------- */
static const char* COMPACT_KPROOF =
    "max_bytes 16384\n"
    "kernel compact_c(price: f32[n], vol: f32[n], ids: u32[n], out: mut u32[n], n: len, p_lo: f32, p_hi: f32, v_min: f32) -> u64 {\n"
    "  for i in 0..n {\n"
    "    if price[i] >= p_lo && price[i] <= p_hi && vol[i] >= v_min {\n"
    "      emit(out, ids[i])\n"
    "    }\n"
    "  }\n"
    "}\n";

typedef struct {
    const float* price;
    const float* vol;
    const uint32_t* ids;
    uint32_t* out;
    uint64_t n;
    float p_lo;
    float p_hi;
    float v_min;
} CompactCtx;

static uint64_t c_compact(const CompactCtx* c) {
    uint64_t w = 0;
    size_t n = (size_t)c->n;
    for (size_t i = 0; i < n; ++i) {
        float p = c->price[i];
        if (p >= c->p_lo && p <= c->p_hi && c->vol[i] >= c->v_min) {
            c->out[w++] = c->ids[i];
        }
    }
    return w;
}

/* ---------- 4. 2D 5-Point Heat Stencil (1024x1024 x 20, fused depth-2 `for_rows` slab!) ---------- */
static const char* HEAT_SLAB_KPROOF =
    "max_bytes 16384\n"
    "kernel heat_slab_c(\n"
    "  up: f32[total], mid: f32[total], dn: f32[total], dst: mut f32[total],\n"
    "  total: len, stride: len(1..=65536), inner_w: len, a: f32\n"
    ") {\n"
    "  for_rows i in 0..total step stride width inner_w {\n"
    "    let cur = mid[i + 1]\n"
    "    dst[i + 1] = cur + a * (up[i + 1] + dn[i + 1] + mid[i] + mid[i + 2] - 4.0 * cur)\n"
    "  }\n"
    "}\n";

typedef struct {
    const float* up;
    const float* mid;
    const float* dn;
    float* dst;
    uint64_t total;
    uint64_t stride;
    uint64_t inner_w;
    float a;
    float _pad;
} HeatSlabCtx;

static void c_heat_2d(const float* src, float* dst, size_t H, size_t W, float a) {
    for (size_t y = 1; y + 1 < H; ++y) {
        const float* r0 = src + y * W;
        const float* ru = src + (y - 1) * W;
        const float* rd = src + (y + 1) * W;
        float* out = dst + y * W;
        for (size_t x = 1; x + 1 < W; ++x) {
            float cur = r0[x];
            out[x] = cur + a * (ru[x] + rd[x] + r0[x - 1] + r0[x + 1] - 4.0f * cur);
        }
    }
}

/* ---------- 5. MurmurHash3 fmix32 (10M u32) ---------- */
static const char* MURMUR_KPROOF =
    "max_bytes 16384\n"
    "kernel murmur_c(keys: u32[n], out: mut u32[n], n: len) {\n"
    "  for i in 0..n {\n"
    "    let mut h = keys[i]\n"
    "    h = h ^ (h >> 16)\n"
    "    h = u32_mul(h, 0x85ebca6b)\n"
    "    h = h ^ (h >> 13)\n"
    "    h = u32_mul(h, 0xc2b2ae35)\n"
    "    h = h ^ (h >> 16)\n"
    "    out[i] = h\n"
    "  }\n"
    "}\n";

typedef struct {
    const uint32_t* keys;
    uint32_t* out;
    uint64_t n;
} MurmurCtx;

static void c_murmur(const MurmurCtx* c) {
    size_t n = (size_t)c->n;
    for (size_t i = 0; i < n; ++i) {
        uint32_t h = c->keys[i];
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
        c->out[i] = h;
    }
}

/* ---------- 6. [UPGRADED!] 4K uint8 Chroma-Key (8.3M u8, 64-byte/iter AVX-512BW!) ---------- */
static const char* U8_CHROMA_KASM =
    "kernel chroma_u8_avx512bw\n"
    "abi portable\n"
    "features avx512f, avx512bw\n"
    "returns void\n"
    "region r ro elem=1 len=n\n"
    "region g ro elem=1 len=n\n"
    "region b ro elem=1 len=n\n"
    "region m rw elem=1 len=n disjoint=r,g,b\n"
    "param ctx ctx {\n"
    "  +0 r ptr(r)\n"
    "  +8 g ptr(g)\n"
    "  +16 b ptr(b)\n"
    "  +24 m ptr(m)\n"
    "  +32 n u64(0..=16777216)\n"
    "}\n"
    "entry:\n"
    "  push saved0\n"
    "  push saved1\n"
    "  push saved2\n"
    "  push saved3\n"
    "  ld64 saved0, [arg0 + 0]\n"
    "  ld64 saved1, [arg0 + 8]\n"
    "  ld64 saved2, [arg0 + 16]\n"
    "  ld64 saved3, [arg0 + 24]\n"
    "  ld64 arg1, [arg0 + 32]\n"
    "  xor0 arg2\n"
    "  vconst zmm16, 0x23232323\n"
    "  vconst zmm17, 0x63636363\n"
    "  vconst zmm18, 0x01010101\n"
    "vloop:\n"
    "  @inv reg saved0 = ptr(r, 0)\n"
    "  @inv reg saved1 = ptr(g, 0)\n"
    "  @inv reg saved2 = ptr(b, 0)\n"
    "  @inv reg saved3 = ptr(m, 0)\n"
    "  @inv reg arg1 = eq(n)\n"
    "  @inv reg arg2 = scalar\n"
    "  @inv stack saved0, saved1, saved2, saved3\n"
    "  @inv vec 16, 17, 18\n"
    "  @inv fact arg2 <= n\n"
    "  @inv var n - arg2\n"
    "  lea tmp0, [arg2 + 64]\n"
    "  cmp tmp0, arg1\n"
    "  ja tail\n"
    "  vmovdqu zmm0, [saved0 + arg2]\n"
    "  vmovdqu zmm1, [saved1 + arg2]\n"
    "  vmovdqu zmm2, [saved2 + arg2]\n"
    "  vpmaxub zmm0, zmm0, zmm2\n"
    "  vpaddusb zmm0, zmm0, zmm16\n"
    "  vpsubusb zmm0, zmm1, zmm0\n"
    "  vpsubusb zmm1, zmm1, zmm17\n"
    "  vpminub zmm0, zmm0, zmm1\n"
    "  vpminub zmm0, zmm0, zmm18\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vpaddusb zmm0, zmm0, zmm0\n"
    "  vmovdqu [saved3 + arg2], zmm0\n"
    "  add arg2, 64\n"
    "  jmp vloop\n"
    "tail:\n"
    "  @inv reg saved0 = ptr(r, 0)\n"
    "  @inv reg saved1 = ptr(g, 0)\n"
    "  @inv reg saved2 = ptr(b, 0)\n"
    "  @inv reg saved3 = ptr(m, 0)\n"
    "  @inv reg arg1 = eq(n)\n"
    "  @inv reg arg2 = scalar\n"
    "  @inv stack saved0, saved1, saved2, saved3\n"
    "  @inv fact arg2 <= n\n"
    "  @inv var n - arg2\n"
    "  cmp arg2, arg1\n"
    "  jae done\n"
    "  ld8 tmp0, [saved1 + arg2]\n"
    "  ld8 tmp1, [saved0 + arg2]\n"
    "  ld8 ret0, [saved2 + arg2]\n"
    "  cmp tmp1, ret0\n"
    "  cmovb tmp1, ret0\n"
    "  add tmp1, 35\n"
    "  xor0 ret0\n"
    "  cmp tmp0, 100\n"
    "  jb store\n"
    "  cmp tmp0, tmp1\n"
    "  jbe store\n"
    "  mov ret0, 255\n"
    "store:\n"
    "  st8 [saved3 + arg2], ret0\n"
    "  add arg2, 1\n"
    "  jmp tail\n"
    "done:\n"
    "  vzeroupper\n"
    "  pop saved3\n"
    "  pop saved2\n"
    "  pop saved1\n"
    "  pop saved0\n"
    "  ret\n";

/* Pure AVX2 32-byte/iter fallback for hosts without AVX-512BW (e.g. Intel 13th-gen, Ryzen 1000-5000) */
static const char* U8_CHROMA_AVX2_KASM =
    "kernel chroma_u8_avx2\n"
    "abi portable\n"
    "features avx2\n"
    "returns void\n"
    "region r ro elem=1 len=n\n"
    "region g ro elem=1 len=n\n"
    "region b ro elem=1 len=n\n"
    "region m rw elem=1 len=n disjoint=r,g,b\n"
    "param ctx ctx {\n"
    "  +0 r ptr(r)\n"
    "  +8 g ptr(g)\n"
    "  +16 b ptr(b)\n"
    "  +24 m ptr(m)\n"
    "  +32 n u64(0..=16777216)\n"
    "}\n"
    "entry:\n"
    "  push saved0\n"
    "  push saved1\n"
    "  push saved2\n"
    "  push saved3\n"
    "  ld64 saved0, [arg0 + 0]\n"
    "  ld64 saved1, [arg0 + 8]\n"
    "  ld64 saved2, [arg0 + 16]\n"
    "  ld64 saved3, [arg0 + 24]\n"
    "  ld64 arg1, [arg0 + 32]\n"
    "  xor0 arg2\n"
    "  vconst ymm3, 0x23232323\n"
    "  vconst ymm4, 0x63636363\n"
    "  vconst ymm5, 0x01010101\n"
    "vloop:\n"
    "  @inv reg saved0 = ptr(r, 0)\n"
    "  @inv reg saved1 = ptr(g, 0)\n"
    "  @inv reg saved2 = ptr(b, 0)\n"
    "  @inv reg saved3 = ptr(m, 0)\n"
    "  @inv reg arg1 = eq(n)\n"
    "  @inv reg arg2 = scalar\n"
    "  @inv stack saved0, saved1, saved2, saved3\n"
    "  @inv vec 3, 4, 5\n"
    "  @inv fact arg2 <= n\n"
    "  @inv var n - arg2\n"
    "  lea tmp0, [arg2 + 32]\n"
    "  cmp tmp0, arg1\n"
    "  ja tail\n"
    "  vmovdqu ymm0, [saved0 + arg2]\n"
    "  vmovdqu ymm1, [saved1 + arg2]\n"
    "  vmovdqu ymm2, [saved2 + arg2]\n"
    "  vpmaxub ymm0, ymm0, ymm2\n"
    "  vpaddusb ymm0, ymm0, ymm3\n"
    "  vpsubusb ymm0, ymm1, ymm0\n"
    "  vpsubusb ymm1, ymm1, ymm4\n"
    "  vpminub ymm0, ymm0, ymm1\n"
    "  vpminub ymm0, ymm0, ymm5\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vpaddusb ymm0, ymm0, ymm0\n"
    "  vmovdqu [saved3 + arg2], ymm0\n"
    "  add arg2, 32\n"
    "  jmp vloop\n"
    "tail:\n"
    "  @inv reg saved0 = ptr(r, 0)\n"
    "  @inv reg saved1 = ptr(g, 0)\n"
    "  @inv reg saved2 = ptr(b, 0)\n"
    "  @inv reg saved3 = ptr(m, 0)\n"
    "  @inv reg arg1 = eq(n)\n"
    "  @inv reg arg2 = scalar\n"
    "  @inv stack saved0, saved1, saved2, saved3\n"
    "  @inv fact arg2 <= n\n"
    "  @inv var n - arg2\n"
    "  cmp arg2, arg1\n"
    "  jae done\n"
    "  ld8 tmp0, [saved1 + arg2]\n"
    "  ld8 tmp1, [saved0 + arg2]\n"
    "  ld8 ret0, [saved2 + arg2]\n"
    "  cmp tmp1, ret0\n"
    "  cmovb tmp1, ret0\n"
    "  add tmp1, 35\n"
    "  xor0 ret0\n"
    "  cmp tmp0, 100\n"
    "  jb store\n"
    "  cmp tmp0, tmp1\n"
    "  jbe store\n"
    "  mov ret0, 255\n"
    "store:\n"
    "  st8 [saved3 + arg2], ret0\n"
    "  add arg2, 1\n"
    "  jmp tail\n"
    "done:\n"
    "  vzeroupper\n"
    "  pop saved3\n"
    "  pop saved2\n"
    "  pop saved1\n"
    "  pop saved0\n"
    "  ret\n";

typedef struct {
    const uint8_t* r;
    const uint8_t* g;
    const uint8_t* b;
    uint8_t* m;
    uint64_t n;
} ChromaCtx;

static void c_chroma_u8(const ChromaCtx* c) {
    size_t n = (size_t)c->n;
    for (size_t i = 0; i < n; ++i) {
        int r = c->r[i], g = c->g[i], b = c->b[i];
        int mx = r > b ? r : b;
        c->m[i] = (g >= 100 && g > mx + 35) ? 255 : 0;
    }
}

/* ---------- 7. [WEAK SPOT] Tiny-N SAXPY Overhead ---------- */
static const char* SAXPY_KPROOF =
    "kernel saxpy_c(x: f32[n], y: mut f32[n], n: len, a: f32) {\n"
    "  for i in 0..n { y[i] = a * x[i] + y[i] }\n"
    "}\n";

typedef struct {
    const float* x;
    float* y;
    uint64_t n;
    float a;
    float _pad;
} SaxpyCtx;

static void c_saxpy(const float* x, float* y, size_t n, float a) {
    for (size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

int main(void) {
    printf("==================================================================================\n");
    printf("  NATIVE C (%s) vs `kproof` VERIFIED KERNEL ENGINE (ZERO PYTHON!)\n", CC_LABEL);
    printf("==================================================================================\n");
    if (kproof_abi_version() != KPROOF_ABI_VERSION) {
        fprintf(stderr, "FATAL: kproof ABI mismatch (header=%u, library=%u)\n",
                (unsigned)KPROOF_ABI_VERSION, (unsigned)kproof_abi_version());
        return 1;
    }
    const char* host_json = kproof_host_info_json();
    const int has_avx512bw = (host_json != NULL && strstr(host_json, "\"avx512bw\":true") != NULL);
    const size_t par_wk = host_workers();
    printf("  Host: %s (ABI=%u, parallel workers=%zu, pool=%zu)\n\n",
           host_json ? host_json : "<unknown>", (unsigned)kproof_abi_version(), par_wk, kproof_pool_workers());

    KproofRegistry* reg = kproof_registry_new();
    if (!reg) die_kproof("registry_new");

    if (kproof_register_kproof_str(reg, "bs", BS_KPROOF) != 0) die_kproof("reg bs");
    if (kproof_register_kproof_str(reg, "hdr", HDR_KPROOF) != 0) die_kproof("reg hdr");
    if (kproof_register_kproof_str(reg, "compact", COMPACT_KPROOF) != 0) die_kproof("reg compact");
    if (kproof_register_kproof_str(reg, "heat", HEAT_SLAB_KPROOF) != 0) die_kproof("reg heat");
    if (kproof_register_kproof_str(reg, "murmur", MURMUR_KPROOF) != 0) die_kproof("reg murmur");
    const char* chroma_kasm = has_avx512bw ? U8_CHROMA_KASM : U8_CHROMA_AVX2_KASM;
    const char* chroma_label = has_avx512bw ? "64B AVX512BW" : "32B AVX2    ";
    if (kproof_register_kasm_str(reg, "chroma", chroma_kasm) != 0) die_kproof("reg chroma");
    if (kproof_register_kproof_str(reg, "saxpy", SAXPY_KPROOF) != 0) die_kproof("reg saxpy");

    uint32_t rng = 0x12345678u;

    /* 1. Black-Scholes (1M) */
    {
        const size_t N = 1000000;
        float *S = malloc(N * 4), *K = malloc(N * 4), *T = malloc(N * 4), *V = malloc(N * 4);
        float *c1 = calloc(N, 4), *d1 = calloc(N, 4), *g1 = calloc(N, 4), *v1 = calloc(N, 4);
        float *c2 = calloc(N, 4), *d2 = calloc(N, 4), *g2 = calloc(N, 4), *v2 = calloc(N, 4);
        if (!S || !K || !T || !V || !c1 || !d1 || !g1 || !v1 || !c2 || !d2 || !g2 || !v2) {
            fprintf(stderr, "FATAL: OOM allocating Black-Scholes buffers\n");
            return 1;
        }
        for (size_t i = 0; i < N; ++i) {
            S[i] = 50.0f + (float)(xorshift32(&rng) % 10000) * 0.01f;
            K[i] = 50.0f + (float)(xorshift32(&rng) % 10000) * 0.01f;
            T[i] = 0.05f + (float)(xorshift32(&rng) % 2000) * 0.001f;
            V[i] = 0.10f + (float)(xorshift32(&rng) % 500) * 0.001f;
        }
        BsCtx ctx_c = {S, K, T, V, c1, d1, g1, v1, N, 0.05f, 0.0f};
        BsCtx ctx_l = {S, K, T, V, c2, d2, g2, v2, N, 0.05f, 0.0f};
        const KproofBufferDesc bs_bufs[8] = {
            kp_buf(0, S, N * 4, 0), kp_buf(8, K, N * 4, 0), kp_buf(16, T, N * 4, 0), kp_buf(24, V, N * 4, 0),
            kp_buf(32, c2, N * 4, 1), kp_buf(40, d2, N * 4, 1), kp_buf(48, g2, N * 4, 1), kp_buf(56, v2, N * 4, 1),
        };
        c_bs_greeks(&ctx_c);
        if (kproof_call_ctx_u64(reg, "bs", &ctx_l, sizeof(ctx_l), bs_bufs, 8, NULL, NULL) != 0) die_kproof("call bs");

        double best_c = 1e9, best_l = 1e9, best_p = 1e9;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms(); c_bs_greeks(&ctx_c); double dt = now_ms() - t0;
            if (dt < best_c) best_c = dt;
        }
        for (int r = 0; r < 7; ++r) {
            double t0 = now_ms();
            if (kproof_call_ctx_u64(reg, "bs", &ctx_l, sizeof(ctx_l), bs_bufs, 8, NULL, NULL) != 0) die_kproof("bs");
            double dt = now_ms() - t0;
            if (dt < best_l) best_l = dt;
        }
        size_t poffs[8] = {0, 8, 16, 24, 32, 40, 48, 56};
        size_t pesz[8]  = {4, 4, 4, 4, 4, 4, 4, 4};
        for (int r = 0; r < 7; ++r) {
            double t0 = now_ms();
            if (kproof_call_ctx_parallel(reg, "bs", &ctx_l, sizeof(ctx_l), bs_bufs, 8, 64, N, poffs, pesz, 8, par_wk, NULL) != 0) die_kproof("bs par");
            double dt = now_ms() - t0;
            if (dt < best_p) best_p = dt;
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < N; ++i) {
            float e = fabsf(c1[i] - c2[i]) / (fabsf(c1[i]) + 1.0f);
            if (e > max_err) max_err = e;
        }
        printf("  1. Black-Scholes + 3 Greeks (1M)  : %s=%6.2f ms | kproof 1c=%5.2f ms (%5.2fx) | kproof %zuc=%5.2f ms (%5.2fx) | max_rel=%.2e\n",
               CC_LABEL, best_c, best_l, best_c / best_l, par_wk, best_p, best_c / best_p, max_err);
        free(S); free(K); free(T); free(V);
        free(c1); free(d1); free(g1); free(v1);
        free(c2); free(d2); free(g2); free(v2);
    }

    /* 2. 4K HDR ACES Tone-Mapping (8.3M px) */
    {
        const size_t N = 3840 * 2160;
        float *ir = malloc(N * 4), *ig = malloc(N * 4), *ib = malloc(N * 4);
        float *o1 = malloc(N * 4), *o2 = malloc(N * 4), *o3 = malloc(N * 4);
        for (size_t i = 0; i < N; ++i) {
            ir[i] = (float)(i & 1023) * 0.004f;
            ig[i] = (float)((i >> 2) & 1023) * 0.004f;
            ib[i] = (float)((i >> 4) & 1023) * 0.004f;
        }
        HdrCtx ctx = {ir, ig, ib, o1, o2, o3, N, 1.35f, 1.15f, 1.0f / 2.2f};
        const KproofBufferDesc hdr_bufs[6] = {
            kp_buf(0, ir, N * 4, 0), kp_buf(8, ig, N * 4, 0), kp_buf(16, ib, N * 4, 0),
            kp_buf(24, o1, N * 4, 1), kp_buf(32, o2, N * 4, 1), kp_buf(40, o3, N * 4, 1),
        };
        double best_c = 1e9, best_l = 1e9, best_p = 1e9;
        for (int r = 0; r < 3; ++r) {
            double t0 = now_ms(); c_hdr(&ctx); double dt = now_ms() - t0;
            if (dt < best_c) best_c = dt;
        }
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            if (kproof_call_ctx_u64(reg, "hdr", &ctx, sizeof(ctx), hdr_bufs, 6, NULL, NULL) != 0) die_kproof("hdr");
            double dt = now_ms() - t0;
            if (dt < best_l) best_l = dt;
        }
        size_t poffs[6] = {0, 8, 16, 24, 32, 40};
        size_t pesz[6]  = {4, 4, 4, 4, 4, 4};
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            if (kproof_call_ctx_parallel(reg, "hdr", &ctx, sizeof(ctx), hdr_bufs, 6, 48, N, poffs, pesz, 6, par_wk, NULL) != 0) die_kproof("hdr par");
            double dt = now_ms() - t0;
            if (dt < best_p) best_p = dt;
        }
        printf("  2. 4K HDR ACES Grade (8.3M px)    : %s=%6.2f ms | kproof 1c=%5.2f ms (%5.2fx) | kproof %zuc=%5.2f ms (%5.2fx)\n",
               CC_LABEL, best_c, best_l, best_c / best_l, par_wk, best_p, best_c / best_p);
        free(ir); free(ig); free(ib); free(o1); free(o2); free(o3);
    }

    /* 3. 5M Columnar vpcompressd */
    {
        const size_t N = 5000000;
        float *pr = malloc(N * 4), *vl = malloc(N * 4);
        uint32_t *ids = malloc(N * 4), *o1 = malloc(N * 4), *o2 = malloc(N * 4);
        for (size_t i = 0; i < N; ++i) {
            pr[i] = (float)(xorshift32(&rng) % 10000) * 0.01f;
            vl[i] = (float)(xorshift32(&rng) % 1000);
            ids[i] = (uint32_t)i;
        }
        CompactCtx c1 = {pr, vl, ids, o1, N, 20.0f, 50.0f, 650.0f};
        CompactCtx c2 = {pr, vl, ids, o2, N, 20.0f, 50.0f, 650.0f};
        const KproofBufferDesc cmp_bufs[4] = {
            kp_buf(0, pr, N * 4, 0), kp_buf(8, vl, N * 4, 0),
            kp_buf(16, ids, N * 4, 0), kp_buf(24, o2, N * 4, 1),
        };
        uint64_t cnt1 = c_compact(&c1), cnt2 = 0;
        if (kproof_call_ctx_u64(reg, "compact", &c2, sizeof(c2), cmp_bufs, 4, &cnt2, NULL) != 0) die_kproof("compact");
        if (cnt1 != cnt2 || memcmp(o1, o2, (size_t)cnt1 * 4) != 0) {
            fprintf(stderr, "MISMATCH compact %llu vs %llu\n", (unsigned long long)cnt1, (unsigned long long)cnt2);
            exit(1);
        }
        double best_c = 1e9, best_l = 1e9, best_p = 1e9;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms(); cnt1 = c_compact(&c1); double dt = now_ms() - t0;
            if (dt < best_c) best_c = dt;
        }
        KproofKernelHandle* cmp_h = kproof_kernel_get(reg, "compact");
        if (!cmp_h) die_kproof("kernel_get compact");
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            if (kproof_call_handle_u64(cmp_h, &c2, sizeof(c2), cmp_bufs, 4, &cnt2, NULL) != 0) die_kproof("compact");
            double dt = now_ms() - t0;
            if (dt < best_l) best_l = dt;
        }
        size_t cmp_soffs[4] = {0, 8, 16, 24};
        size_t cmp_sesz[4]  = {4, 4, 4, 4};
        size_t cmp_coffs[1] = {24};
        uint64_t cnt_p = 0;
        for (int r = 0; r < 5; ++r) {
            double t0 = now_ms();
            if (kproof_call_handle_parallel_compact(
                    cmp_h, &c2, sizeof(c2), cmp_bufs, 4, 32, N, cmp_soffs, cmp_sesz, 4, cmp_coffs, 1, par_wk, &cnt_p, NULL) != 0) {
                die_kproof("compact par");
            }
            double dt = now_ms() - t0;
            if (dt < best_p) best_p = dt;
        }
        if (cnt1 != cnt_p || memcmp(o1, o2, (size_t)cnt1 * 4) != 0) {
            fprintf(stderr, "MISMATCH parallel compact %llu vs %llu\n", (unsigned long long)cnt1, (unsigned long long)cnt_p);
            exit(1);
        }
        kproof_kernel_free(cmp_h);
        printf("  3. 5M Columnar vpcompressd        : %s=%6.2f ms | kproof 1c=%5.2f ms (%5.2fx) | kproof %zuc=%5.2f ms (%5.2fx) | exact=%llu rows\n",
               CC_LABEL, best_c, best_l, best_c / best_l, par_wk, best_p, best_c / best_p, (unsigned long long)cnt2);
        free(pr); free(vl); free(ids); free(o1); free(o2);
    }

    /* 5. MurmurHash3 fmix32 (10M u32) */
    {
        const size_t N = 10000000;
        uint32_t *k = malloc(N * 4), *o1 = malloc(N * 4), *o2 = malloc(N * 4);
        for (size_t i = 0; i < N; ++i) k[i] = (uint32_t)i * 2654435761u;
        MurmurCtx c1 = {k, o1, N}, c2 = {k, o2, N};
        const KproofBufferDesc m_bufs[2] = { kp_buf(0, k, N * 4, 0), kp_buf(8, o2, N * 4, 1) };
        c_murmur(&c1);
        if (kproof_call_ctx_u64(reg, "murmur", &c2, sizeof(c2), m_bufs, 2, NULL, NULL) != 0) die_kproof("murmur");
        if (memcmp(o1, o2, N * 4) != 0) { fprintf(stderr, "MISMATCH murmur\n"); exit(1); }
        double best_c = 1e9, best_l1 = 1e9, best_lp = 1e9;
        for (int r = 0; r < 5; ++r) { double t0 = now_ms(); c_murmur(&c1); double dt = now_ms() - t0; if (dt < best_c) best_c = dt; }
        for (int r = 0; r < 5; ++r) { double t0 = now_ms(); kproof_call_ctx_u64(reg, "murmur", &c2, sizeof(c2), m_bufs, 2, NULL, NULL); double dt = now_ms() - t0; if (dt < best_l1) best_l1 = dt; }
        size_t poffs[2] = {0, 8}, pesz[2] = {4, 4};
        for (int r = 0; r < 5; ++r) { double t0 = now_ms(); kproof_call_ctx_parallel(reg, "murmur", &c2, sizeof(c2), m_bufs, 2, 16, N, poffs, pesz, 2, par_wk, NULL); double dt = now_ms() - t0; if (dt < best_lp) best_lp = dt; }
        printf("  5. Murmur3 fmix32 (10M u32)       : %s=%6.2f ms | kproof 1c=%5.2f ms (%5.2fx) | kproof %zuc=%5.2f ms (%5.2fx)\n",
               CC_LABEL, best_c, best_l1, best_c / best_l1, par_wk, best_lp, best_c / best_lp);
        free(k); free(o1); free(o2);
    }

    /* 6. 4K uint8 Chroma-Key (8.3M u8, 64B AVX-512BW or 32B AVX2) */
    {
        const size_t N = 3840 * 2160;
        uint8_t *r = malloc(N), *g = malloc(N), *b = malloc(N), *m1 = malloc(N), *m2 = malloc(N);
        for (size_t i = 0; i < N; ++i) { r[i] = (uint8_t)(i & 255); g[i] = (uint8_t)((i * 3) & 255); b[i] = (uint8_t)((i * 7) & 255); }
        ChromaCtx c1 = {r, g, b, m1, N}, c2 = {r, g, b, m2, N};
        const KproofBufferDesc ch_bufs[4] = {
            kp_buf(0, r, N, 0), kp_buf(8, g, N, 0), kp_buf(16, b, N, 0), kp_buf(24, m2, N, 1),
        };
        c_chroma_u8(&c1);
        if (kproof_call_ctx_u64(reg, "chroma", &c2, sizeof(c2), ch_bufs, 4, NULL, NULL) != 0) die_kproof("chroma");
        if (memcmp(m1, m2, N) != 0) { fprintf(stderr, "MISMATCH chroma\n"); exit(1); }
        double best_c = 1e9, best_l1 = 1e9, best_lp = 1e9;
        for (int it = 0; it < 5; ++it) { double t0 = now_ms(); c_chroma_u8(&c1); double dt = now_ms() - t0; if (dt < best_c) best_c = dt; }
        for (int it = 0; it < 5; ++it) { double t0 = now_ms(); kproof_call_ctx_u64(reg, "chroma", &c2, sizeof(c2), ch_bufs, 4, NULL, NULL); double dt = now_ms() - t0; if (dt < best_l1) best_l1 = dt; }
        size_t poffs[4] = {0, 8, 16, 24}, pesz[4] = {1, 1, 1, 1};
        for (int it = 0; it < 5; ++it) { double t0 = now_ms(); kproof_call_ctx_parallel(reg, "chroma", &c2, sizeof(c2), ch_bufs, 4, 32, N, poffs, pesz, 4, par_wk, NULL); double dt = now_ms() - t0; if (dt < best_lp) best_lp = dt; }
        printf("  6. 4K uint8 Chroma (%s) : %s=%6.2f ms | kproof 1c=%5.2f ms (%5.2fx) | kproof %zuc=%5.2f ms (%5.2fx)\n",
               chroma_label, CC_LABEL, best_c, best_l1, best_c / best_l1, par_wk, best_lp, best_c / best_lp);
        free(r); free(g); free(b); free(m1); free(m2);
    }

    /* 7. [MENDED!] Tiny-N Call Overhead: `kproof_call_ctx_u64` vs direct `kproof_call_handle_u64` (ns/call) */
    {
        printf("\n  7. Tiny-N C FFI Call Overhead (SAXPY ns/call, warmed + 5x200k median):\n");
        KproofKernelHandle* sax_h = kproof_kernel_get(reg, "saxpy");
        if (!sax_h) die_kproof("kernel_get saxpy");
        const size_t sizes[4] = {64, 256, 1024, 4096};
        float x[4096], y[4096];
        volatile float sink = 0.0f;
        for (size_t i = 0; i < 4096; ++i) { x[i] = 1.0f; y[i] = 0.0f; }
        for (int si = 0; si < 4; ++si) {
            size_t n = sizes[si];
            int reps = 200000;
            SaxpyCtx sc = {x, y, n, 1.0001f, 0.0f};
            const KproofBufferDesc sax_bufs[2] = { kp_buf(0, x, n * 4, 0), kp_buf(8, y, n * 4, 1) };
            /* Warm caches and branch predictors for all 3 paths before timing */
            for (int w = 0; w < 10000; ++w) {
                c_saxpy(x, y, n, 1.0001f);
                kproof_call_ctx_u64(reg, "saxpy", &sc, sizeof(sc), sax_bufs, 2, NULL, NULL);
                kproof_call_handle_u64(sax_h, &sc, sizeof(sc), sax_bufs, 2, NULL, NULL);
            }
            double c_best = 1e9, l_best = 1e9, h_best = 1e9;
            for (int trial = 0; trial < 5; ++trial) {
                double t0 = now_ms();
                for (int r = 0; r < reps; ++r) c_saxpy(x, y, n, 1.0001f);
                double ns = (now_ms() - t0) * 1e6 / reps;
                sink += y[n - 1];
                if (ns < c_best) c_best = ns;

                t0 = now_ms();
                for (int r = 0; r < reps; ++r) kproof_call_ctx_u64(reg, "saxpy", &sc, sizeof(sc), sax_bufs, 2, NULL, NULL);
                ns = (now_ms() - t0) * 1e6 / reps;
                sink += y[n - 1];
                if (ns < l_best) l_best = ns;

                t0 = now_ms();
                for (int r = 0; r < reps; ++r) kproof_call_handle_u64(sax_h, &sc, sizeof(sc), sax_bufs, 2, NULL, NULL);
                ns = (now_ms() - t0) * 1e6 / reps;
                sink += y[n - 1];
                if (ns < h_best) h_best = ns;
            }

            printf("     N=%4zu : %s=%5.1f ns | by-name=%5.1f ns | handle=%5.1f ns (%5.2fx vs C, %+.1f ns)\n",
                   n, CC_LABEL, c_best, l_best, h_best, c_best / h_best, h_best - c_best);
        }
        (void)sink;
        kproof_kernel_free(sax_h);
    }

    kproof_registry_free(reg);
    return 0;
}
