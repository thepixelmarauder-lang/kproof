#ifndef KPROOF_FFI_H
#define KPROOF_FFI_H

/*
 * kproof Stable C ABI (`kproof_ffi`, ABI v19)
 *
 * CALLER SAFETY OBLIGATIONS (RUNTIME INVOCATION BOUNDARY):
 *  1. Buffer Backing & Bounds: Every `ContextStruct` invocation passes an explicit
 *     `KproofBufferDesc` array reporting `(ctx_offset, ptr, byte_len, writable)` for every
 *     contract pointer field. Rust enforces 1-to-1 coverage, `desc.ptr == ctx[ctx_offset]`,
 *     `writable == 1` for every `rw` region, `desc.byte_len >= len * elem_size`, alignment,
 *     address overflow, pairwise disjointness, and optional `max_work_iters` BEFORE any
 *     verified machine code executes. The host caller is responsible for ensuring that each
 *     supplied `(ptr, byte_len, writable)` descriptor truthfully reflects live backing memory.
 *  2. Lifetimes & Handle Disposal: Every `KproofRegistry*` and `KproofKernelHandle*` must remain
 *     valid and un-freed for the entire duration of any concurrent call using it. Handles from
 *     `kproof_kernel_get` are reference-counted independently of the registry (`kproof_registry_free`
 *     may be called before `kproof_kernel_free`), and may be called concurrently from multiple
 *     threads until `kproof_kernel_free` is invoked (which must not race with active calls).
 *  3. Threading & Immutability: Input buffers must not be concurrently mutated by other threads
 *     during execution, and `rw` output buffers must not be read or written concurrently by other
 *     threads. Context structs and buffer descriptors are snapshotted before validation, so
 *     caller-side mutation after entry cannot bypass contract checks, but pointers passed to
 *     C entry points must remain readable until the function returns.
 *  4. Alignment & Output Pointers: Output scalar pointers (`out_sum`, `out_dot`, `out_ret`,
 *     `out_bits`, `out_count`, `out_splash_count`) must be naturally aligned for their C type
 *     and must not alias any input/output data buffer.
 *  5. Thread-Local Strings: All `const char*` return values (`kproof_last_error`,
 *     `kproof_kernel_contract_json`, `kproof_export_bundle_json`, etc.) point into thread-local
 *     buffers overwritten on the next `kproof_*` call on the same thread (except `kproof_build_id`,
 *     which points to an immutable static string); copy them if needed.
 *  6. Return Values & Compaction Counts: All `int`-returning functions return `0` on success
 *     and a negative error code on failure (`-1` null/alignment, `-2` UTF-8, `-3` missing/invalid
 *     input or tamper, `-4` contract/verification/precondition failure, `-99` internal panic).
 *     For `void` kernels called via `kproof_call_*_u64`, `*out_ret` (if non-NULL) is set to `0`.
 *  7. Process Forking & Dynamic Unload: After Unix `fork()`, background worker threads do not
 *     exist in the child and `FastPool` falls back to inline execution automatically. Once
 *     `FastPool` spawns background worker threads, the shared library pins itself in process
 *     memory (`GET_MODULE_HANDLE_EX_FLAG_PIN` on Windows, `RTLD_NODELETE` on glibc/macOS) so
 *     host calls to `FreeLibrary()`/`dlclose()` before exit never unmap live worker code.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KPROOF_ABI_VERSION      19u

/* Opt-in execution flags for KproofExecOpts (strictly outside the TCB). */
#define KPROOF_EXEC_FLAG_FLUSH_DENORMALS  (1u << 0)
#define KPROOF_EXEC_FLAG_STRICT_UNTRUSTED (1u << 1)

/* Return kind codes returned by kproof_kernel_return_kind(). */
#define KPROOF_RET_VOID         0
#define KPROOF_RET_U64          1
#define KPROOF_RET_SCALAR_SUB64 2
#define KPROOF_RET_F32          3

/* Compilation target codes accepted by kproof_compile_kproof_to_kasm(). */
#define KPROOF_COMPILE_TARGET_AVX512 0
#define KPROOF_COMPILE_TARGET_AVX2   1

/* Static profile codes returned by kproof_kernel_static_profile(). */
#define KPROOF_PROFILE_MEMORY_BOUND  0
#define KPROOF_PROFILE_BALANCED      1
#define KPROOF_PROFILE_COMPUTE_BOUND 2
#define KPROOF_PROFILE_NO_LOOP       3

/* Explicit caller-supplied buffer extent descriptor verified inside Rust before execution. */
typedef struct KproofBufferDesc {
    size_t   ctx_offset; /* Byte offset of pointer field in ContextStruct */
    uint64_t ptr;        /* Base address; MUST match pointer stored at ctx + ctx_offset */
    size_t   byte_len;   /* Allocated byte extent of the backing buffer */
    uint32_t writable;   /* 1 if backing buffer is writable, 0 if read-only */
    uint32_t _reserved;  /* Must be 0 */
} KproofBufferDesc;

typedef struct KproofExecOpts {
    uint32_t struct_size;    /* Must equal sizeof(KproofExecOpts) */
    uint32_t flags;          /* Bitmask of KPROOF_EXEC_FLAG_* */
    uint64_t max_work_iters; /* Host work budget (0 = unlimited; required > 0 if STRICT_UNTRUSTED) */
} KproofExecOpts;

typedef struct KproofRegistry KproofRegistry;
typedef struct KproofKernelHandle KproofKernelHandle;

/* Descriptor for a single verified void kernel job inside kproof_call_handle_batch(). */
typedef struct KproofBatchJob {
    const KproofKernelHandle* handle;
    const void*               base_ctx;
    size_t                    ctx_bytes;
    const KproofBufferDesc*   bufs;
    size_t                    num_bufs;
    size_t                    len_field_offset;
    uint64_t                  total_len;
    uint64_t                  min_chunk;
    const size_t*             ptr_field_offsets;
    const size_t*             ptr_elem_sizes;
    size_t                    num_split_ptrs;
} KproofBatchJob;

enum KproofTierOverride {
    KPROOF_TIER_AUTO   = 0,
    KPROOF_TIER_SCALAR = 1,
    KPROOF_TIER_AVX2   = 2,
    KPROOF_TIER_AVX512 = 3
};

enum KproofReduceOp {
    KPROOF_REDUCE_SUM_F32 = 0,
    KPROOF_REDUCE_MIN_F32 = 1,
    KPROOF_REDUCE_MAX_F32 = 2,
    KPROOF_REDUCE_SUM_F64 = 3,
    KPROOF_REDUCE_MIN_F64 = 4,
    KPROOF_REDUCE_MAX_F64 = 5,
    KPROOF_REDUCE_SUM_U64 = 6,
    KPROOF_REDUCE_MIN_U64 = 7,
    KPROOF_REDUCE_MAX_U64 = 8
};

uint32_t    kproof_abi_version(void);
const char* kproof_build_id(void);
size_t      kproof_pool_workers(void);
size_t      kproof_set_pool_workers(size_t workers);
const char* kproof_pool_stats_json(void);
const char* kproof_last_error(void);
const char* kproof_host_info_json(void);

KproofRegistry* kproof_registry_new(void);
void         kproof_registry_free(KproofRegistry* reg);
int          kproof_registry_set_tier(KproofRegistry* reg, int tier);
int          kproof_registry_transfer(KproofRegistry* dst, const KproofRegistry* src, const char* key);

int kproof_register_kasm_str(KproofRegistry* reg, const char* key, const char* source);
int kproof_register_kasm_file(KproofRegistry* reg, const char* key, const char* path);
int kproof_register_kproof_str(KproofRegistry* reg, const char* key, const char* source);
const char* kproof_compile_kproof_to_kasm(const char* source, int target);
const char* kproof_extract_kproof_meta_json(const char* source);
const char* kproof_kernel_contract_json(const KproofRegistry* reg, const char* key);
const char* kproof_kernel_dsl_meta_json(const KproofRegistry* reg, const char* key);
const char* kproof_kernel_perf_audit_json(const KproofRegistry* reg, const char* key);
int         kproof_kernel_static_profile(const KproofRegistry* reg, const char* key);
const char* kproof_kernel_kasm_text(const KproofRegistry* reg, const char* key);

/* Portable self-contained verified `.kbin` bundle export & tamper-checked re-verifying import */
const char* kproof_export_bundle_json(const KproofRegistry* reg, const char* key);
int         kproof_register_bundle_str(KproofRegistry* reg, const char* key, const char* bundle_json);

int kproof_call_sum_u32(
    const KproofRegistry* reg,
    const char* key,
    const uint32_t* data,
    size_t len,
    uint64_t* out_sum);

int kproof_call_dot_f32(
    const KproofRegistry* reg,
    const char* key,
    const float* a,
    const float* b,
    size_t len,
    float* out_dot);

int kproof_call_aabb_compact(
    const KproofRegistry* reg,
    const char* key,
    const float* min_x,
    const float* min_y,
    const float* min_z,
    const float* max_x,
    const float* max_y,
    const float* max_z,
    const uint32_t* entity_ids,
    uint32_t* out_ids,
    size_t len,
    float q_min_x, float q_min_y, float q_min_z,
    float q_max_x, float q_max_y, float q_max_z,
    size_t* out_count);

int kproof_call_cloth_water(
    const KproofRegistry* reg,
    const char* key,
    float* pos_y,
    float* vel_y,
    const float* water_h,
    const float* terrain_h,
    const uint32_t* vert_ids,
    uint32_t* out_splash_ids,
    size_t len,
    float gravity_dt,
    float dt,
    float buoyancy_dt,
    float drag_k,
    float splash_thresh,
    size_t* out_splash_count);

/* Direct, lock-free, reference-counted kernel handles */
KproofKernelHandle* kproof_kernel_get(const KproofRegistry* reg, const char* key);
void             kproof_kernel_free(KproofKernelHandle* handle);
int              kproof_kernel_return_kind(const KproofKernelHandle* handle);
const char*      kproof_kernel_handle_contract_json(const KproofKernelHandle* handle);

/* Single Rust buffer-length & option-checked execution boundary (`opts` may be NULL). */
int kproof_call_handle_u64(
    const KproofKernelHandle* handle,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    uint64_t* out_ret,
    const KproofExecOpts* opts);

int kproof_call_handle_f32(
    const KproofKernelHandle* handle,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    float* out_ret,
    const KproofExecOpts* opts);

/* Multi-job single-barrier FastPool dispatcher for heterogeneous verified void kernels. */
int kproof_call_handle_batch(
    const KproofBatchJob* jobs,
    size_t num_jobs,
    size_t workers,
    const KproofExecOpts* opts);

int kproof_call_handle_parallel(
    const KproofKernelHandle* handle,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    size_t len_field_offset,
    uint64_t total_len,
    const size_t* ptr_field_offsets,
    const size_t* ptr_elem_sizes,
    size_t num_split_ptrs,
    size_t workers,
    const KproofExecOpts* opts);

int kproof_call_handle_parallel_reduce(
    const KproofKernelHandle* handle,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    size_t len_field_offset,
    uint64_t total_len,
    const size_t* ptr_field_offsets,
    const size_t* ptr_elem_sizes,
    size_t num_split_ptrs,
    size_t workers,
    uint32_t reduce_op,
    uint64_t* out_bits,
    const KproofExecOpts* opts);

int kproof_call_handle_parallel_compact(
    const KproofKernelHandle* handle,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    size_t len_field_offset,
    uint64_t total_len,
    const size_t* ptr_field_offsets,
    const size_t* ptr_elem_sizes,
    size_t num_split_ptrs,
    const size_t* compact_ptr_offsets,
    size_t num_compact_ptrs,
    size_t workers,
    uint64_t* out_count,
    const KproofExecOpts* opts);

/* Generic zero-copy C ABI trampolines by registry key (`opts` may be NULL). */
int kproof_call_ctx_u64(
    const KproofRegistry* reg,
    const char* key,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    uint64_t* out_ret,
    const KproofExecOpts* opts);

int kproof_call_ctx_f32(
    const KproofRegistry* reg,
    const char* key,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    float* out_ret,
    const KproofExecOpts* opts);

/* Native Rust low-latency spin-park multi-core dispatcher for 1D elementwise `void` kernels. */
int kproof_call_ctx_parallel(
    const KproofRegistry* reg,
    const char* key,
    const void* ctx_ptr,
    size_t ctx_bytes,
    const KproofBufferDesc* bufs,
    size_t num_bufs,
    size_t len_field_offset,
    uint64_t total_len,
    const size_t* ptr_field_offsets,
    const size_t* ptr_elem_sizes,
    size_t num_split_ptrs,
    size_t workers,
    const KproofExecOpts* opts);

#ifdef __cplusplus
}
#endif

#endif /* KPROOF_FFI_H */
