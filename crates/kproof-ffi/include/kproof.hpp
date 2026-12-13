#pragma once

// Zero-dependency header-only C++20 wrapper for `kproof` (`kproof.h`, ABI v19).
//
// Provides RAII ownership (`kproof::Registry`, `kproof::Kernel`), typed exceptions
// (`kproof::Error`), zero-copy `std::span<T>` helpers, and portable `.kbin` bundle export/import.
//
// Requirements: C++20 (`-std=c++20` / `/std:c++20`) + link against `kproof_ffi`.

#include "kproof.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace kproof {

class Error : public std::runtime_error {
  public:
    explicit Error(const std::string& msg, int code = -1)
        : std::runtime_error(msg), code_(code) {}

    [[nodiscard]] int code() const noexcept { return code_; }

  private:
    int code_;
};

[[nodiscard]] inline std::string last_error() {
    const char* err = kproof_last_error();
    return (err != nullptr && err[0] != '\0') ? std::string(err) : std::string("unknown kproof FFI error");
}

inline void check_rc(int rc, const char* context) {
    if (rc != 0) {
        throw Error(std::string(context) + ": " + last_error(), rc);
    }
}

[[nodiscard]] inline uint32_t abi_version() noexcept { return kproof_abi_version(); }

[[nodiscard]] inline std::string_view build_id() noexcept {
    const char* s = kproof_build_id();
    return s != nullptr ? std::string_view(s) : std::string_view{};
}

/// Construct a read-only `KproofBufferDesc` from a `std::span<const T>` at `ctx_offset`.
template <typename T>
[[nodiscard]] inline KproofBufferDesc make_ro_buf(size_t ctx_offset, std::span<const T> s) noexcept {
    return KproofBufferDesc{
        ctx_offset,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.data())),
        s.size_bytes(),
        0u,
        0u,
    };
}

/// Construct a read-write `KproofBufferDesc` from a `std::span<T>` at `ctx_offset`.
template <typename T>
    requires(!std::is_const_v<T>)
[[nodiscard]] inline KproofBufferDesc make_rw_buf(size_t ctx_offset, std::span<T> s) noexcept {
    return KproofBufferDesc{
        ctx_offset,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s.data())),
        s.size_bytes(),
        1u,
        0u,
    };
}

[[nodiscard]] inline size_t pool_workers() noexcept { return kproof_pool_workers(); }

inline size_t set_pool_workers(size_t workers) noexcept { return kproof_set_pool_workers(workers); }

[[nodiscard]] inline std::string host_info_json() {
    const char* s = kproof_host_info_json();
    if (s == nullptr) {
        throw Error("kproof_host_info_json returned NULL: " + last_error());
    }
    return std::string(s);
}

[[nodiscard]] inline std::string pool_stats_json() {
    const char* s = kproof_pool_stats_json();
    if (s == nullptr) {
        throw Error("kproof_pool_stats_json returned NULL: " + last_error());
    }
    return std::string(s);
}

/// Pack an IEEE-754 `double` into its `uint64_t` bit representation for `f64` ContextStruct scalar fields.
[[nodiscard]] inline uint64_t pack_f64_bits(double v) noexcept {
    return std::bit_cast<uint64_t>(v);
}

/// Unpack a `uint64_t` return value from a `-> f64` kernel back into an IEEE-754 `double`.
[[nodiscard]] inline double unpack_f64_bits(uint64_t bits) noexcept {
    return std::bit_cast<double>(bits);
}

enum class Tier : int {
    Auto   = KPROOF_TIER_AUTO,
    Scalar = KPROOF_TIER_SCALAR,
    Avx2   = KPROOF_TIER_AVX2,
    Avx512 = KPROOF_TIER_AVX512,
};

/// Move-only RAII handle to a statically verified, W^X-loaded kernel (~17 ns call overhead).
/// Independently reference-counted: safe to use even after the originating `Registry` is destroyed,
/// and safe to call concurrently from multiple threads until destroyed.
class Kernel {
  public:
    Kernel() noexcept = default;
    explicit Kernel(KproofKernelHandle* raw) noexcept : handle_(raw) {}

    ~Kernel() { reset(); }

    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    Kernel(Kernel&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Kernel& operator=(Kernel&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (handle_ != nullptr) {
            kproof_kernel_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] const KproofKernelHandle* raw() const noexcept { return handle_; }

    /// Invoke a `void` or `-> u64` kernel with a trivially-copyable ContextStruct `Ctx`
    /// and explicit caller-supplied `KproofBufferDesc` extents verified in Rust.
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    uint64_t call_u64(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        const KproofExecOpts opts{static_cast<uint32_t>(sizeof(KproofExecOpts)), flags, max_work_iters};
        const KproofExecOpts* opts_ptr = (flags != 0 || max_work_iters != 0) ? &opts : nullptr;
        uint64_t ret = 0;
        check_rc(
            kproof_call_handle_u64(handle_, &ctx, sizeof(Ctx), bufs.data(), bufs.size(), &ret, opts_ptr),
            "kproof_call_handle_u64");
        return ret;
    }

    /// Invoke a `void` kernel with a trivially-copyable ContextStruct `Ctx`.
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    void call_void(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        if (kproof_kernel_return_kind(handle_) != KPROOF_RET_VOID) {
            throw Error("call_void: kernel contract does not return void", -4);
        }
        (void)call_u64(ctx, bufs, flags, max_work_iters);
    }

    /// Invoke a `-> f32` kernel with a trivially-copyable ContextStruct `Ctx`.
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    float call_f32(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        const KproofExecOpts opts{static_cast<uint32_t>(sizeof(KproofExecOpts)), flags, max_work_iters};
        const KproofExecOpts* opts_ptr = (flags != 0 || max_work_iters != 0) ? &opts : nullptr;
        float ret = 0.0f;
        check_rc(
            kproof_call_handle_f32(handle_, &ctx, sizeof(Ctx), bufs.data(), bufs.size(), &ret, opts_ptr),
            "kproof_call_handle_f32");
        return ret;
    }

    /// Invoke a `-> f64` kernel (returned as IEEE-754 bit-carrier `u64`) with a ContextStruct `Ctx`.
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    double call_f64(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        if (kproof_kernel_return_kind(handle_) != KPROOF_RET_U64) {
            throw Error("call_f64: kernel contract does not return a 64-bit scalar/f64 bit-carrier", -4);
        }
        return unpack_f64_bits(call_u64(ctx, bufs, flags, max_work_iters));
    }

    /// Execute a shift-invariant 1D `void` kernel across `FastPool` worker threads (`workers == 0` -> auto).
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    void call_parallel(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        size_t len_field_offset,
        uint64_t total_len,
        std::span<const size_t> ptr_field_offsets,
        std::span<const size_t> ptr_elem_sizes,
        size_t workers = 0,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        if (ptr_field_offsets.size() != ptr_elem_sizes.size()) {
            throw Error("call_parallel: ptr_field_offsets and ptr_elem_sizes size mismatch");
        }
        const KproofExecOpts opts{static_cast<uint32_t>(sizeof(KproofExecOpts)), flags, max_work_iters};
        const KproofExecOpts* opts_ptr = (flags != 0 || max_work_iters != 0) ? &opts : nullptr;
        check_rc(
            kproof_call_handle_parallel(
                handle_,
                &ctx,
                sizeof(Ctx),
                bufs.data(),
                bufs.size(),
                len_field_offset,
                total_len,
                ptr_field_offsets.data(),
                ptr_elem_sizes.data(),
                ptr_field_offsets.size(),
                workers,
                opts_ptr),
            "kproof_call_handle_parallel");
    }

    /// Execute an associative parallel reduction (`KPROOF_REDUCE_*`) returning raw `uint64_t` / bit-carrier.
    template <typename Ctx>
        requires std::is_trivially_copyable_v<Ctx>
    uint64_t call_parallel_reduce_bits(
        const Ctx& ctx,
        std::span<const KproofBufferDesc> bufs,
        size_t len_field_offset,
        uint64_t total_len,
        std::span<const size_t> ptr_field_offsets,
        std::span<const size_t> ptr_elem_sizes,
        KproofReduceOp reduce_op,
        size_t workers = 0,
        uint32_t flags = 0,
        uint64_t max_work_iters = 0) const {
        ensure_valid();
        if (ptr_field_offsets.size() != ptr_elem_sizes.size()) {
            throw Error("call_parallel_reduce_bits: ptr_field_offsets and ptr_elem_sizes size mismatch");
        }
        const KproofExecOpts opts{static_cast<uint32_t>(sizeof(KproofExecOpts)), flags, max_work_iters};
        const KproofExecOpts* opts_ptr = (flags != 0 || max_work_iters != 0) ? &opts : nullptr;
        uint64_t bits = 0;
        check_rc(
            kproof_call_handle_parallel_reduce(
                handle_,
                &ctx,
                sizeof(Ctx),
                bufs.data(),
                bufs.size(),
                len_field_offset,
                total_len,
                ptr_field_offsets.data(),
                ptr_elem_sizes.data(),
                ptr_field_offsets.size(),
                workers,
                static_cast<uint32_t>(reduce_op),
                &bits,
                opts_ptr),
            "kproof_call_handle_parallel_reduce");
        return bits;
    }

  private:
    void ensure_valid() const {
        if (handle_ == nullptr) {
            throw Error("kproof::Kernel handle is null or moved-from");
        }
    }

    KproofKernelHandle* handle_ = nullptr;
};

/// Move-only RAII wrapper around `KproofRegistry*` with `.kp` compilation and `.kbin` bundle I/O.
class Registry {
  public:
    Registry() {
        if (kproof_abi_version() != KPROOF_ABI_VERSION) {
            throw Error(
                "kproof ABI mismatch: header expects v" + std::to_string(KPROOF_ABI_VERSION) +
                ", loaded library reports v" + std::to_string(kproof_abi_version()));
        }
        reg_ = kproof_registry_new();
        if (reg_ == nullptr) {
            throw Error("kproof_registry_new failed: " + last_error());
        }
    }

    ~Registry() { reset(); }

    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;

    Registry(Registry&& other) noexcept : reg_(std::exchange(other.reg_, nullptr)) {}
    Registry& operator=(Registry&& other) noexcept {
        if (this != &other) {
            reset();
            reg_ = std::exchange(other.reg_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (reg_ != nullptr) {
            kproof_registry_free(reg_);
            reg_ = nullptr;
        }
    }

    [[nodiscard]] KproofRegistry* raw() const noexcept { return reg_; }

    void set_tier(Tier tier) {
        ensure_valid();
        check_rc(kproof_registry_set_tier(reg_, static_cast<int>(tier)), "kproof_registry_set_tier");
    }

    /// Compile `.kp` source to AVX-512 + AVX2, statically TCB-verify every byte, and register under `key`.
    Kernel compile_kproof(std::string_view key, std::string_view kp_source) {
        ensure_valid();
        std::string key_s(key);
        std::string src_s(kp_source);
        check_rc(kproof_register_kproof_str(reg_, key_s.c_str(), src_s.c_str()), "kproof_register_kproof_str");
        return get_kernel(key_s);
    }

    /// Verify and load a portable `.kbin` JSON bundle directly through `kproof-verify` (zero compiler).
    Kernel load_bundle_json(std::string_view key, std::string_view bundle_json) {
        ensure_valid();
        std::string key_s(key);
        std::string b_s(bundle_json);
        check_rc(kproof_register_bundle_str(reg_, key_s.c_str(), b_s.c_str()), "kproof_register_bundle_str");
        return get_kernel(key_s);
    }

    [[nodiscard]] Kernel get_kernel(std::string_view key) const {
        ensure_valid();
        std::string key_s(key);
        KproofKernelHandle* h = kproof_kernel_get(reg_, key_s.c_str());
        if (h == nullptr) {
            throw Error("kproof_kernel_get('" + key_s + "') failed: " + last_error());
        }
        return Kernel(h);
    }

    [[nodiscard]] std::string export_bundle_json(std::string_view key) const {
        ensure_valid();
        std::string key_s(key);
        const char* s = kproof_export_bundle_json(reg_, key_s.c_str());
        if (s == nullptr) {
            throw Error("kproof_export_bundle_json('" + key_s + "') failed: " + last_error());
        }
        return std::string(s);
    }

    [[nodiscard]] std::string contract_json(std::string_view key) const {
        ensure_valid();
        std::string key_s(key);
        const char* s = kproof_kernel_contract_json(reg_, key_s.c_str());
        if (s == nullptr) {
            throw Error("kproof_kernel_contract_json('" + key_s + "') failed: " + last_error());
        }
        return std::string(s);
    }

  private:
    void ensure_valid() const {
        if (reg_ == nullptr) {
            throw Error("kproof::Registry is null or moved-from");
        }
    }

    KproofRegistry* reg_ = nullptr;
};

/// Execute a batch of heterogeneous verified `void` kernel jobs sharing ONE single FastPool barrier.
inline void call_batch(
    std::span<const KproofBatchJob> jobs,
    size_t workers = 0,
    uint32_t exec_flags = 0,
    uint64_t max_work_iters = 0) {
    const KproofExecOpts opts{static_cast<uint32_t>(sizeof(KproofExecOpts)), exec_flags, max_work_iters};
    check_rc(
        kproof_call_handle_batch(
            jobs.data(),
            jobs.size(),
            workers,
            (exec_flags == 0 && max_work_iters == 0) ? nullptr : &opts),
        "kproof_call_handle_batch");
}

}  // namespace kproof
