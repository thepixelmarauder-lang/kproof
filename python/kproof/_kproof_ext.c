/*
 * Optional zero-dependency CPython C-extension fast dispatcher for `kproof` (ABI v2).
 *
 * Provides `FastCallerBase` (subclassable `Py_TPFLAGS_HAVE_VECTORCALL` C base class) so calling
 * a `VerifiedKernel` — positionally, with omitted auto-length, with keyword arguments, OR with
 * `parallel=False|True|"auto"` and `workers=...` — enters C `vectorcall` directly with ZERO
 * Python stack frames, ZERO tuple/dict allocation, ZERO `PyBUF_FORMAT` heap `malloc/free` on
 * exact `np.ndarray` inputs, and ZERO reference cycles.
 *
 * Enforces 100% of `kproof`'s security preconditions in C before invoking `kproof_call_handle_*`:
 *   - C-contiguity, writeability, exact native numeric dtype kind (`f32`/`u32`/`f64`/`u8`),
 *   - integer/float scalar bounds & conversion BEFORE buffer acquisition (re-entrancy safe),
 *   - pointer bounds, alignment, address-overflow, and pairwise region disjointness,
 *   - UAF-proof deferred native handle retirement across `Py_BEGIN_ALLOW_THREADS`.
 *
 * Purely optional: if not compiled, `python/kproof/__init__.py` transparently uses pure-Python `ctypes`.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define KPROOF_EXT_ABI_VERSION 5
#define KPROOF_EXPECTED_FFI_ABI 19u
#define KPROOF_EXT_MAX_CTX     1024
#define KPROOF_EXT_MAX_FIELDS  128
#define KPROOF_EXT_MAX_PAR_PTRS 128
#define KPROOF_EXT_MAX_PAIRS   8192

#define KPROOF_EXEC_FLAG_FLUSH_DENORMALS  (1u << 0)
#define KPROOF_EXEC_FLAG_STRICT_UNTRUSTED (1u << 1)

#if defined(KPROOF_EXPECTED_BUILD_ID_RAW) && !defined(KPROOF_EXPECTED_BUILD_ID)
#define KPROOF_STR_IMPL(x) #x
#define KPROOF_STR(x) KPROOF_STR_IMPL(x)
#define KPROOF_EXPECTED_BUILD_ID KPROOF_STR(KPROOF_EXPECTED_BUILD_ID_RAW)
#endif

typedef struct {
    size_t   ctx_offset;
    uint64_t ptr;
    size_t   byte_len;
    uint32_t writable;
    uint32_t _reserved;
} KproofBufferDescC;

typedef struct {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t max_work_iters;
} KproofExecOptsC;

typedef int (*kproof_call_u64_fn)(
    const void*, const uint8_t*, size_t,
    const KproofBufferDescC*, size_t,
    uint64_t*, const KproofExecOptsC*
);
typedef int (*kproof_call_f32_fn)(
    const void*, const uint8_t*, size_t,
    const KproofBufferDescC*, size_t,
    float*, const KproofExecOptsC*
);
typedef int (*kproof_call_par_fn)(
    const void*, const uint8_t*, size_t,
    const KproofBufferDescC*, size_t,
    size_t, uint64_t,
    const size_t*, const size_t*, size_t, size_t,
    const KproofExecOptsC*
);
typedef int (*kproof_call_par_red_fn)(
    const void*, const uint8_t*, size_t,
    const KproofBufferDescC*, size_t,
    size_t, uint64_t,
    const size_t*, const size_t*, size_t, size_t, uint32_t, uint64_t*,
    const KproofExecOptsC*
);
typedef int (*kproof_call_par_cmp_fn)(
    const void*, const uint8_t*, size_t,
    const KproofBufferDescC*, size_t,
    size_t, uint64_t,
    const size_t*, const size_t*, size_t,
    const size_t*, size_t, size_t, uint64_t*,
    const KproofExecOptsC*
);
typedef uint32_t (*kproof_abi_version_fn)(void);
typedef const char* (*kproof_build_id_fn)(void);
typedef size_t (*kproof_pool_workers_fn)(void);
typedef const char* (*kproof_last_err_fn)(void);
typedef void (*kproof_free_fn)(void*);

/* Process-wide FFI symbol table resolved strictly inside C from a single bound kproof_ffi
 * shared library (`_bind_library`). Eliminates all Python-supplied raw C function-pointer
 * execution gadgets (`B4`) and verifies ABI v19 + Build-ID handshake on bind. */
typedef struct {
    int                       bound;
#ifdef _WIN32
    HMODULE                   lib_handle;
#else
    void*                     lib_handle;
#endif
    kproof_abi_version_fn     abi_version;
    kproof_build_id_fn        build_id;
    kproof_call_u64_fn        call_handle_u64;
    kproof_call_f32_fn        call_handle_f32;
    kproof_call_par_fn        call_handle_parallel;
    kproof_call_par_red_fn    call_handle_parallel_reduce;
    kproof_call_par_cmp_fn    call_handle_parallel_compact;
    kproof_pool_workers_fn    pool_workers;
    kproof_last_err_fn        last_error;
    kproof_free_fn            kernel_free;
    kproof_free_fn            registry_free;
    char                      bound_build_id[65];
} KproofFfiTable;

static KproofFfiTable g_ffi = {0};

static int load_ffi_sym(void* lib, const char* name, void* dst_fn_ptr, size_t ptr_size) {
#ifdef _WIN32
    FARPROC sym = GetProcAddress((HMODULE)lib, name);
    if (!sym) {
        PyErr_Format(PyExc_RuntimeError, "_kproof_ext: required FFI symbol '%s' not found", name);
        return -1;
    }
    memcpy(dst_fn_ptr, &sym, ptr_size);
    return 0;
#else
    void* sym = dlsym(lib, name);
    if (!sym) {
        PyErr_Format(PyExc_RuntimeError, "_kproof_ext: required FFI symbol '%s' not found", name);
        return -1;
    }
    memcpy(dst_fn_ptr, &sym, ptr_size);
    return 0;
#endif
}

static PyObject* py_bind_library(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* path_obj = NULL;
    if (!PyArg_ParseTuple(args, "O", &path_obj)) {
        return NULL;
    }
    if (!PyUnicode_Check(path_obj)) {
        PyErr_SetString(PyExc_TypeError, "_bind_library expects a str path to kproof_ffi");
        return NULL;
    }
    if (g_ffi.bound) {
        Py_RETURN_NONE;
    }

#ifdef _WIN32
    wchar_t* wpath = PyUnicode_AsWideCharString(path_obj, NULL);
    if (!wpath) {
        return NULL;
    }
    HMODULE hlib = LoadLibraryW(wpath);
    PyMem_Free(wpath);
    if (!hlib) {
        PyErr_Format(PyExc_OSError, "_kproof_ext: LoadLibraryW failed (err=%lu)", (unsigned long)GetLastError());
        return NULL;
    }
    void* raw_lib = (void*)hlib;
#else
    PyObject* fs_bytes = PyUnicode_EncodeFSDefault(path_obj);
    if (!fs_bytes) {
        return NULL;
    }
    void* raw_lib = dlopen(PyBytes_AS_STRING(fs_bytes), RTLD_NOW | RTLD_LOCAL);
    Py_DECREF(fs_bytes);
    if (!raw_lib) {
        const char* dlerr = dlerror();
        PyErr_Format(PyExc_OSError, "_kproof_ext: dlopen failed: %s", dlerr ? dlerr : "unknown");
        return NULL;
    }
#endif

    KproofFfiTable tmp;
    memset(&tmp, 0, sizeof(tmp));
    if (load_ffi_sym(raw_lib, "kproof_abi_version", &tmp.abi_version, sizeof(tmp.abi_version)) < 0
        || load_ffi_sym(raw_lib, "kproof_build_id", &tmp.build_id, sizeof(tmp.build_id)) < 0
        || load_ffi_sym(raw_lib, "kproof_call_handle_u64", &tmp.call_handle_u64, sizeof(tmp.call_handle_u64)) < 0
        || load_ffi_sym(raw_lib, "kproof_call_handle_f32", &tmp.call_handle_f32, sizeof(tmp.call_handle_f32)) < 0
        || load_ffi_sym(raw_lib, "kproof_call_handle_parallel", &tmp.call_handle_parallel, sizeof(tmp.call_handle_parallel)) < 0
        || load_ffi_sym(raw_lib, "kproof_call_handle_parallel_reduce", &tmp.call_handle_parallel_reduce, sizeof(tmp.call_handle_parallel_reduce)) < 0
        || load_ffi_sym(raw_lib, "kproof_call_handle_parallel_compact", &tmp.call_handle_parallel_compact, sizeof(tmp.call_handle_parallel_compact)) < 0
        || load_ffi_sym(raw_lib, "kproof_pool_workers", &tmp.pool_workers, sizeof(tmp.pool_workers)) < 0
        || load_ffi_sym(raw_lib, "kproof_last_error", &tmp.last_error, sizeof(tmp.last_error)) < 0
        || load_ffi_sym(raw_lib, "kproof_kernel_free", &tmp.kernel_free, sizeof(tmp.kernel_free)) < 0
        || load_ffi_sym(raw_lib, "kproof_registry_free", &tmp.registry_free, sizeof(tmp.registry_free)) < 0) {
#ifdef _WIN32
        FreeLibrary(hlib);
#else
        dlclose(raw_lib);
#endif
        return NULL;
    }

    uint32_t got_abi = tmp.abi_version();
    if (got_abi != KPROOF_EXPECTED_FFI_ABI) {
#ifdef _WIN32
        FreeLibrary(hlib);
#else
        dlclose(raw_lib);
#endif
        PyErr_Format(
            PyExc_RuntimeError,
            "_kproof_ext: kproof_ffi ABI mismatch (got %u, expected %u)",
            (unsigned)got_abi,
            (unsigned)KPROOF_EXPECTED_FFI_ABI
        );
        return NULL;
    }

    const char* got_bid = tmp.build_id();
    if (!got_bid || strlen(got_bid) != 64) {
#ifdef _WIN32
        FreeLibrary(hlib);
#else
        dlclose(raw_lib);
#endif
        PyErr_SetString(PyExc_RuntimeError, "_kproof_ext: kproof_build_id() returned invalid build fingerprint");
        return NULL;
    }
#ifdef KPROOF_EXPECTED_BUILD_ID
    if (strcmp(got_bid, KPROOF_EXPECTED_BUILD_ID) != 0) {
#ifdef _WIN32
        FreeLibrary(hlib);
#else
        dlclose(raw_lib);
#endif
        PyErr_Format(
            PyExc_RuntimeError,
            "_kproof_ext: kproof_ffi Build-ID mismatch (got %.16s..., expected %.16s...) -- rebuild _kproof_ext with `python -m kproof.build_ext`",
            got_bid,
            KPROOF_EXPECTED_BUILD_ID
        );
        return NULL;
    }
#endif
    memcpy(tmp.bound_build_id, got_bid, 64);
    tmp.bound_build_id[64] = '\0';

#ifdef _WIN32
    tmp.lib_handle = hlib;
#else
    tmp.lib_handle = raw_lib;
#endif
    tmp.bound = 1;
    g_ffi = tmp;
    Py_RETURN_NONE;
}

static int ensure_ffi_bound(void) {
    if (!g_ffi.bound) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "_kproof_ext: native kproof_ffi library is not bound (call _bind_library first)"
        );
        return -1;
    }
    return 0;
}

/* dtype_kind codes matching Python `_KP_DTYPE_CODE`:
 * 0 = any native numeric matching elem_size (raw .kasm)
 * 1 = f32 (float32)
 * 2 = u32 (uint32)
 * 3 = f64 (float64)
 * 4 = u8  (uint8)
 */
typedef struct {
    int      arg_idx;
    int      short_arg_idx; /* -1 if auto-inferred from pointer buffer lengths */
    int      inferrable;    /* 1 if at least one pointer references this length spec */
    size_t   offset;
    uint64_t min_u64;
    uint64_t max_u64;
} LenSpec;

typedef struct {
    int     arg_idx;
    int     short_arg_idx;
    size_t  offset;
    size_t  elem_size;
    int     is_rw;
    int     len_spec_idx; /* index into self->lens */
    size_t  align;
    uint8_t dtype_kind;   /* 0=any, 1=f32, 2=u32, 3=f64, 4=u8 */
} PtrSpec;

typedef struct {
    int    arg_idx;
    int    short_arg_idx;
    size_t offset;
    int    is_f64; /* 0 = f32 (4B), 1 = f64 stored as 8B IEEE bits */
} FloatSpec;

typedef struct {
    int a;
    int b;
} DisjPair;

typedef struct {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    void*     handle;
    kproof_call_u64_fn fn_u64;
    kproof_call_f32_fn fn_f32;
    kproof_call_par_fn fn_par;
    kproof_call_par_red_fn fn_par_red;
    kproof_call_par_cmp_fn fn_par_cmp;
    kproof_pool_workers_fn fn_pool_workers;
    size_t    ctx_bytes;
    int       ret_kind; /* 0=void, 1=u64, 2=f32, 3=f64 (returned via u64 IEEE bits) */
    int       configured;
    int       configuring;
    int       closed;
    int       retired;           /* 1 once native handle/registry retirement was scheduled (`B3`) */
    int       always_release_gil;/* 1 for untrusted/bundle/.kasm kernels (Claude `M2`) */
    uint64_t  max_work_iters;    /* 0 = uncapped, >0 = Rust-enforced work budget (ABI v19) */
    int       strict_untrusted;  /* 1 = pass KPROOF_EXEC_FLAG_STRICT_UNTRUSTED to Rust */
    int       in_flight;
    void*     deferred_handle;
    void*     deferred_reg;
    kproof_free_fn deferred_free_handle;
    kproof_free_fn deferred_free_reg;
    int       n_fields;
    int       n_short_fields;
    int       first_auto_len_idx;
    int       n_lens;
    int       n_ptrs;
    int       n_floats;
    int       n_disjoint;
    LenSpec   lens[KPROOF_EXT_MAX_FIELDS];
    PtrSpec   ptrs[KPROOF_EXT_MAX_FIELDS];
    FloatSpec floats[KPROOF_EXT_MAX_FIELDS];
    DisjPair* disjoint;
    PyObject* precond_exc;
    PyObject* kproof_exc;
    /* v2 fast-path metadata: exact ndarray/dtype caches, field names, and native parallel config */
    PyObject* ndarray_type;      /* exact `numpy.ndarray` type object (rejects subclasses!) */
    PyObject* dt_cache[4];       /* 0=f32, 1=u32, 2=f64, 3=u8 singleton np.dtype objects */
    PyObject* field_names[KPROOF_EXT_MAX_FIELDS]; /* interned parameter names in declared order */
    int       has_v2;
    int       par_mode;          /* 0=none, 1=void elementwise, 2=associative reduce, 3=stream compact */
    int       par_len_spec;      /* index into self->lens */
    uint32_t  par_reduce_code;
    int       par_profile_code;  /* 0=Memory-Bound, 1=Balanced, 2=Compute-Bound */
    size_t    par_split_bytes_per_elem;
    int       n_par_ptrs;
    size_t    par_ptr_offs[KPROOF_EXT_MAX_FIELDS];
    size_t    par_ptr_eszs[KPROOF_EXT_MAX_FIELDS];
    int       n_par_cmp_ptrs;
    size_t    par_cmp_offs[KPROOF_EXT_MAX_FIELDS];
    int       tuned_workers[6];  /* cached autotune() worker count per working-set bucket */
} FastCallerObject;

static PyObject* g_call_py_name = NULL;
static PyObject* g_dtype_name = NULL;
static PyObject* g_kw_parallel = NULL;
static PyObject* g_kw_workers = NULL;
static PyObject* g_kw_reduce = NULL;
static PyObject* g_str_auto = NULL;

static int is_valid_format_for_kind(const char* fmt, size_t elem_size, uint8_t dtype_kind) {
    char code = 'B';
    if (fmt && fmt[0]) {
        const char* p = fmt;
        /* Reject explicit big-endian '>' or network '!' on x86-64 little-endian */
        if (*p == '>' || *p == '!') {
            return 0;
        }
        if (*p == '@' || *p == '=' || *p == '<') {
            p++;
        }
        /* Must be a single real numeric type code (reject complex, bool, bytes, objects, structs) */
        if (!p[0] || p[1] != '\0') {
            return 0;
        }
        code = p[0];
    }

    if (dtype_kind == 1) {
        return elem_size == 4 && code == 'f';
    }
    if (dtype_kind == 2) {
        return elem_size == 4 && (code == 'I' || (code == 'L' && sizeof(unsigned long) == 4));
    }
    if (dtype_kind == 3) {
        return elem_size == 8 && code == 'd';
    }
    if (dtype_kind == 4) {
        return elem_size == 1 && code == 'B';
    }

    switch (code) {
        case 'b': case 'B':
        case 'h': case 'H':
        case 'i': case 'I':
        case 'l': case 'L':
        case 'q': case 'Q':
        case 'n': case 'N':
        case 'f': case 'd':
            return 1;
        default:
            return 0;
    }
}

static const char* dtype_kind_name(uint8_t dtype_kind) {
    switch (dtype_kind) {
        case 1: return "float32";
        case 2: return "uint32";
        case 3: return "float64";
        case 4: return "uint8";
        default: return "native numeric";
    }
}

static int working_set_bucket(uint64_t total_bytes) {
    if (total_bytes < 32ULL * 1024ULL) return 0;
    if (total_bytes < 128ULL * 1024ULL) return 1;
    if (total_bytes < 512ULL * 1024ULL) return 2;
    if (total_bytes < 2ULL * 1024ULL * 1024ULL) return 3;
    if (total_bytes < 8ULL * 1024ULL * 1024ULL) return 4;
    return 5;
}

static size_t auto_workers_c(int profile_code, uint64_t total_elems, uint64_t total_bytes, size_t cpus) {
    if (cpus <= 1 || total_elems == 0) {
        return 1;
    }
    if (profile_code == 2) { /* Compute-Bound */
        return (total_elems >= 32768ULL) ? cpus : 1;
    }
    if (profile_code == 1) { /* Balanced */
        if (cpus >= 4) {
            return (total_elems >= 131072ULL) ? cpus : 1;
        }
        return (total_elems >= 524288ULL) ? (cpus < 2 ? cpus : 2) : 1;
    }
    /* Memory-Bound: use total working-set bytes across ALL split buffers */
    if (cpus <= 2) {
        return (total_bytes >= 32ULL * 1024ULL * 1024ULL) ? cpus : 1;
    }
    return (total_bytes >= 2ULL * 1024ULL * 1024ULL) ? cpus : 1;
}

static void FastCaller_run_deferred_free(FastCallerObject* self) {
    if (self->in_flight != 0) {
        return;
    }
    if (self->deferred_handle && self->deferred_free_handle) {
        kproof_free_fn fn = self->deferred_free_handle;
        void* ptr = self->deferred_handle;
        self->deferred_handle = NULL;
        self->deferred_free_handle = NULL;
        fn(ptr);
    }
    if (self->deferred_reg && self->deferred_free_reg) {
        kproof_free_fn fn = self->deferred_free_reg;
        void* ptr = self->deferred_reg;
        self->deferred_reg = NULL;
        self->deferred_free_reg = NULL;
        fn(ptr);
    }
}

/* par_req: 0=serial, 1=parallel="auto", 2=parallel=True
 * workers_req: 0=default, >0=explicit worker count */
static PyObject* FastCaller_call_fast(
    FastCallerObject* self,
    PyObject* const* args,
    Py_ssize_t nargs,
    int infer_lens,
    int par_req,
    size_t workers_req
) {
    (void)nargs;
    if (self->closed || !self->handle) {
        PyErr_SetString(self->kproof_exc ? self->kproof_exc : PyExc_RuntimeError, "VerifiedKernel has been closed");
        return NULL;
    }

    /* Hold strong ref & in_flight guard BEFORE any Python protocol calls (__index__, __buffer__, __float__)
     * so re-entrant close() or __del__ cannot free the native handle or destroy `self` mid-call! */
    Py_INCREF(self);
    self->in_flight++;

    void* handle = self->handle;
    kproof_call_u64_fn fn_u64 = self->fn_u64;
    kproof_call_f32_fn fn_f32 = self->fn_f32;
    size_t ctx_bytes = self->ctx_bytes;
    int ret_kind = self->ret_kind;
    Py_buffer views[KPROOF_EXT_MAX_FIELDS];
    int acquired = 0;

    if (!handle || (ret_kind == 2 ? !fn_f32 : !fn_u64)) {
        PyErr_SetString(self->kproof_exc ? self->kproof_exc : PyExc_RuntimeError, "VerifiedKernel has been closed");
        goto fail_release;
    }

    uint8_t ctx[KPROOF_EXT_MAX_CTX];
    memset(ctx, 0, ctx_bytes);

    uint64_t len_vals[KPROOF_EXT_MAX_FIELDS];
    uint8_t  len_seen[KPROOF_EXT_MAX_FIELDS];
    memset(len_vals, 0, sizeof(len_vals));
    memset(len_seen, 0, sizeof(len_seen));

    for (int i = 0; i < self->n_lens; ++i) {
        const LenSpec* ls = &self->lens[i];
        if (infer_lens && ls->inferrable) {
            continue;
        }
        int aidx = infer_lens ? ls->short_arg_idx : ls->arg_idx;
        PyObject* obj = args[aidx];
        if (PyBool_Check(obj)) {
            PyErr_SetString(self->precond_exc, "Length/scalar argument must be an integer, not bool");
            goto fail_release;
        }
        unsigned long long v = 0;
        if (PyLong_CheckExact(obj)) {
            v = PyLong_AsUnsignedLongLong(obj);
        } else {
            PyObject* idx_obj = PyNumber_Index(obj);
            if (!idx_obj) {
                /* Only remap TypeError to PreconditionError; let KeyboardInterrupt / custom __index__ exceptions propagate (P2 #15). */
                if (PyErr_ExceptionMatches(PyExc_TypeError)) {
                    PyErr_Clear();
                    PyErr_SetString(self->precond_exc, "Length/scalar argument must be a non-negative integer within u64 range");
                }
                goto fail_release;
            }
            v = PyLong_AsUnsignedLongLong(idx_obj);
            Py_DECREF(idx_obj);
        }
        if (v == (unsigned long long)-1 && PyErr_Occurred()) {
            PyErr_Clear();
            PyErr_SetString(self->precond_exc, "Length/scalar argument must be a non-negative integer within u64 range");
            goto fail_release;
        }
        if ((uint64_t)v < ls->min_u64 || (uint64_t)v > ls->max_u64) {
            PyErr_Format(
                self->precond_exc,
                "Length/scalar = %llu outside verified contract range [%llu, %llu]",
                v,
                (unsigned long long)ls->min_u64,
                (unsigned long long)ls->max_u64
            );
            goto fail_release;
        }
        len_vals[i] = (uint64_t)v;
        len_seen[i] = 1;
        uint64_t u = (uint64_t)v;
        memcpy(ctx + ls->offset, &u, sizeof(uint64_t));
    }

    /* Convert all float scalars BEFORE acquiring buffers so hostile __float__ hooks cannot mutate array flags/size post-check */
    for (int i = 0; i < self->n_floats; ++i) {
        const FloatSpec* fs = &self->floats[i];
        int aidx = infer_lens ? fs->short_arg_idx : fs->arg_idx;
        PyObject* fobj = args[aidx];
        if (PyUnicode_Check(fobj) || PyBytes_Check(fobj) || PyByteArray_Check(fobj)) {
            PyErr_Format(
                self->precond_exc,
                "Scalar argument must be a real number, not %.100s",
                Py_TYPE(fobj)->tp_name
            );
            goto fail_release;
        }
        double dv = PyFloat_AsDouble(fobj);
        if (dv == -1.0 && PyErr_Occurred()) {
            if (PyErr_ExceptionMatches(PyExc_TypeError)) {
                PyErr_Clear();
                PyErr_Format(
                    self->precond_exc,
                    "Scalar argument must be a real number, got %.100s",
                    Py_TYPE(fobj)->tp_name
                );
            }
            goto fail_release;
        }
        if (fs->is_f64) {
            uint64_t bits;
            memcpy(&bits, &dv, sizeof(uint64_t));
            memcpy(ctx + fs->offset, &bits, sizeof(uint64_t));
        } else {
            /* Clamp finite overflow before (float) cast to avoid UBSan float-cast-overflow UB */
            float fv;
            if (isfinite(dv) && dv > (double)FLT_MAX) {
                fv = INFINITY;
            } else if (isfinite(dv) && dv < -(double)FLT_MAX) {
                fv = -INFINITY;
            } else {
                fv = (float)dv;
            }
            memcpy(ctx + fs->offset, &fv, sizeof(float));
        }
    }

    PyObject* nd_type = self->ndarray_type;
    for (int i = 0; i < self->n_ptrs; ++i) {
        const PtrSpec* ps = &self->ptrs[i];
        int aidx = infer_lens ? ps->short_arg_idx : ps->arg_idx;
        PyObject* obj = args[aidx];
        Py_buffer* v = &views[acquired];
        int fast_dtype_ok = 0;

        /* Zero-malloc fast path for exact `numpy.ndarray` (rejects subclasses!) with cached singleton `dtype`!
         * Using `PyBUF_SIMPLE` (without `PyBUF_FORMAT` / `PyBUF_STRIDES`) enforces C-contiguity and
         * writeability inside NumPy's `array_getbuffer` with ZERO heap allocation per array argument! */
        if (nd_type != NULL && (PyObject*)Py_TYPE(obj) == nd_type) {
            PyObject* dt_obj = PyObject_GetAttr(obj, g_dtype_name);
            if (dt_obj != NULL) {
                if (ps->dtype_kind >= 1 && ps->dtype_kind <= 4) {
                    if (dt_obj == self->dt_cache[ps->dtype_kind - 1]) {
                        fast_dtype_ok = 1;
                    }
                } else {
                    for (int k = 0; k < 4; ++k) {
                        if (dt_obj == self->dt_cache[k]) {
                            size_t csz = (k == 2) ? 8 : ((k == 3) ? 1 : 4);
                            if (csz == ps->elem_size) {
                                fast_dtype_ok = 1;
                            }
                            break;
                        }
                    }
                }
                Py_DECREF(dt_obj);
            } else {
                PyErr_Clear();
            }
        }

        if (fast_dtype_ok) {
            int sflags = PyBUF_ND | (ps->is_rw ? PyBUF_WRITABLE : 0);
            if (PyObject_GetBuffer(obj, v, sflags) != 0) {
                if (!PyErr_ExceptionMatches(PyExc_TypeError)
                    && !PyErr_ExceptionMatches(PyExc_BufferError)
                    && !PyErr_ExceptionMatches(PyExc_ValueError)) {
                    goto fail_release;
                }
                PyErr_Clear();
                if (ps->is_rw) {
                    Py_buffer ro_probe;
                    if (PyObject_GetBuffer(obj, &ro_probe, PyBUF_ND) == 0) {
                        PyBuffer_Release(&ro_probe);
                        PyErr_SetString(self->precond_exc, "Read-write output buffer is read-only -- fix: pass `arr.copy()`");
                    } else {
                        if (!PyErr_ExceptionMatches(PyExc_TypeError)
                            && !PyErr_ExceptionMatches(PyExc_BufferError)
                            && !PyErr_ExceptionMatches(PyExc_ValueError)) {
                            goto fail_release;
                        }
                        PyErr_Clear();
                        PyErr_SetString(self->precond_exc, "Buffer argument must be a C-contiguous writable NumPy array -- fix: pass `np.ascontiguousarray(arr)`");
                    }
                } else {
                    PyErr_SetString(self->precond_exc, "Buffer argument must be a C-contiguous NumPy array -- fix: pass `np.ascontiguousarray(arr)`");
                }
                goto fail_release;
            }
            acquired++;
            if (ps->is_rw && v->readonly) {
                PyErr_SetString(self->precond_exc, "Read-write output buffer is read-only -- fix: pass `arr.copy()`");
                goto fail_release;
            }
            if (v->itemsize <= 0 || (size_t)v->itemsize != ps->elem_size) {
                PyErr_Format(
                    self->precond_exc,
                    "Buffer itemsize %zdB does not match verified contract element size %zuB",
                    v->itemsize,
                    ps->elem_size
                );
                goto fail_release;
            }
        } else {
            int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (ps->is_rw ? PyBUF_WRITABLE : 0);
            if (PyObject_GetBuffer(obj, v, flags) != 0) {
                if (!PyErr_ExceptionMatches(PyExc_TypeError)
                    && !PyErr_ExceptionMatches(PyExc_BufferError)
                    && !PyErr_ExceptionMatches(PyExc_ValueError)) {
                    goto fail_release;
                }
                PyErr_Clear();
                if (ps->is_rw) {
                    Py_buffer ro_probe;
                    if (PyObject_GetBuffer(obj, &ro_probe, PyBUF_C_CONTIGUOUS) == 0) {
                        PyBuffer_Release(&ro_probe);
                        PyErr_SetString(self->precond_exc, "Read-write output buffer is read-only -- fix: pass `arr.copy()`");
                    } else {
                        if (!PyErr_ExceptionMatches(PyExc_TypeError)
                            && !PyErr_ExceptionMatches(PyExc_BufferError)
                            && !PyErr_ExceptionMatches(PyExc_ValueError)) {
                            goto fail_release;
                        }
                        PyErr_Clear();
                        PyErr_SetString(self->precond_exc, "Buffer argument must be a C-contiguous writable NumPy array -- fix: pass `np.ascontiguousarray(arr)`");
                    }
                } else {
                    PyErr_SetString(self->precond_exc, "Buffer argument must be a C-contiguous NumPy array -- fix: pass `np.ascontiguousarray(arr)`");
                }
                goto fail_release;
            }
            acquired++;

            if (ps->is_rw && v->readonly) {
                PyErr_SetString(self->precond_exc, "Read-write output buffer is read-only -- fix: pass `arr.copy()`");
                goto fail_release;
            }
            if (v->itemsize <= 0 || (size_t)v->itemsize != ps->elem_size) {
                PyErr_Format(
                    self->precond_exc,
                    "Buffer itemsize %zdB does not match verified contract element size %zuB (expected %s)",
                    v->itemsize,
                    ps->elem_size,
                    dtype_kind_name(ps->dtype_kind)
                );
                goto fail_release;
            }
            if (!is_valid_format_for_kind(v->format, ps->elem_size, ps->dtype_kind)) {
                PyErr_Format(
                    self->precond_exc,
                    "Buffer dtype format '%s' does not match contract dtype (%s)",
                    v->format ? v->format : "",
                    dtype_kind_name(ps->dtype_kind)
                );
                goto fail_release;
            }
        }

        if (v->ndim == 0) {
            PyErr_SetString(self->precond_exc, "Buffer argument must be at least 1-D (got 0-D scalar ndarray)");
            goto fail_release;
        }
        if (v->len < 0) {
            PyErr_SetString(self->precond_exc, "Buffer reported negative byte length");
            goto fail_release;
        }
        if (ps->len_spec_idx < 0 || ps->len_spec_idx >= self->n_lens) {
            PyErr_SetString(self->kproof_exc, "Invalid pointer length specification");
            goto fail_release;
        }
        if (infer_lens && self->lens[ps->len_spec_idx].inferrable) {
            uint64_t arr_elems = (uint64_t)v->len / (uint64_t)ps->elem_size;
            int li = ps->len_spec_idx;
            if (!len_seen[li]) {
                len_vals[li] = arr_elems;
                len_seen[li] = 1;
            } else if (arr_elems != len_vals[li]) {
                PyErr_Format(
                    self->precond_exc,
                    "Mismatched buffer lengths for inferred length parameter (%llu vs %llu elements) -- pass length explicitly if partial length is intended",
                    (unsigned long long)len_vals[li],
                    (unsigned long long)arr_elems
                );
                goto fail_release;
            }
        }
    }

    if (infer_lens) {
        for (int i = 0; i < self->n_lens; ++i) {
            const LenSpec* ls = &self->lens[i];
            if (!ls->inferrable) {
                continue;
            }
            if (!len_seen[i]) {
                PyErr_SetString(self->kproof_exc, "Could not infer required length parameter from buffers");
                goto fail_release;
            }
            uint64_t u = len_vals[i];
            if (u < ls->min_u64 || u > ls->max_u64) {
                PyErr_Format(
                    self->precond_exc,
                    "Inferred length = %llu outside verified contract range [%llu, %llu]",
                    (unsigned long long)u,
                    (unsigned long long)ls->min_u64,
                    (unsigned long long)ls->max_u64
                );
                goto fail_release;
            }
            memcpy(ctx + ls->offset, &u, sizeof(uint64_t));
        }
    }

    uintptr_t s0[KPROOF_EXT_MAX_FIELDS];
    uintptr_t s1[KPROOF_EXT_MAX_FIELDS];
    KproofBufferDescC bufs[KPROOF_EXT_MAX_FIELDS];
    size_t max_req_bytes = 0;

    for (int i = 0; i < self->n_ptrs; ++i) {
        const PtrSpec* ps = &self->ptrs[i];
        const Py_buffer* v = &views[i];
        uint64_t req_elems = len_vals[ps->len_spec_idx];
        if (req_elems > (uint64_t)(SIZE_MAX / ps->elem_size)) {
            PyErr_SetString(self->precond_exc, "Required buffer byte length overflows size_t");
            goto fail_release;
        }
        size_t req_bytes = (size_t)req_elems * ps->elem_size;
        if (req_bytes > max_req_bytes) {
            max_req_bytes = req_bytes;
        }
        if ((size_t)v->len < req_bytes) {
            size_t got_elems = ps->elem_size > 0 ? ((size_t)v->len / ps->elem_size) : 0;
            PyErr_Format(
                self->precond_exc,
                "Buffer has %zu elements (%zd bytes), fewer than required %llu elements (%zu bytes)",
                got_elems,
                v->len,
                (unsigned long long)req_elems,
                req_bytes
            );
            goto fail_release;
        }
        uintptr_t addr = (uintptr_t)v->buf;
        if (req_bytes > 0 && ps->align > 1 && (addr % ps->align) != 0) {
            PyErr_Format(self->precond_exc, "Buffer address 0x%zx is not %zu-byte aligned", (size_t)addr, ps->align);
            goto fail_release;
        }
        if (req_bytes > UINTPTR_MAX - addr) {
            PyErr_SetString(self->precond_exc, "Buffer address + byte length overflows pointer range");
            goto fail_release;
        }
        uint64_t addr64 = (uint64_t)addr;
        memcpy(ctx + ps->offset, &addr64, sizeof(uint64_t));
        s0[i] = addr;
        s1[i] = addr + req_bytes;
        bufs[i].ctx_offset = ps->offset;
        bufs[i].ptr = addr64;
        bufs[i].byte_len = (size_t)v->len;
        bufs[i].writable = v->readonly ? 0u : 1u;
        bufs[i]._reserved = 0u;
    }

    for (int i = 0; i < self->n_disjoint; ++i) {
        int ia = self->disjoint[i].a;
        int ib = self->disjoint[i].b;
        uintptr_t a0 = s0[ia], a1 = s1[ia];
        uintptr_t b0 = s0[ib], b1 = s1[ib];
        if (a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1) {
            PyErr_SetString(self->precond_exc, "Aliasing violation: disjoint contract buffers overlap -- fix: pass separate buffers or `arr.copy()`");
            goto fail_release;
        }
    }

    /* Re-check closed status in case a user __index__/__buffer__/__float__ hook closed `self` re-entrantly */
    if (self->closed) {
        PyErr_SetString(self->kproof_exc ? self->kproof_exc : PyExc_RuntimeError, "VerifiedKernel has been closed");
        goto fail_release;
    }

    /* Resolve native multi-core parallel dispatch directly in C when requested (`parallel="auto"` or `True`) */
    size_t eff_workers = 1;
    uint64_t par_total = 0;
    int do_par = 0;
    if (par_req != 0 && self->par_mode != 0 && self->par_len_spec >= 0 && self->par_len_spec < self->n_lens) {
        par_total = len_vals[self->par_len_spec];
        size_t cpus = self->fn_pool_workers ? self->fn_pool_workers() : 1;
        if (cpus < 1) cpus = 1;
        if (par_req == 1) { /* parallel="auto" */
            if (workers_req > 0) {
                eff_workers = workers_req;
            } else {
                uint64_t bpe = (uint64_t)(self->par_split_bytes_per_elem > 0 ? self->par_split_bytes_per_elem : 4);
                uint64_t tot_bytes = (par_total > (UINT64_MAX / bpe)) ? UINT64_MAX : (par_total * bpe);
                int bkt = working_set_bucket(tot_bytes);
                if (self->tuned_workers[bkt] > 0) {
                    size_t tw = (size_t)self->tuned_workers[bkt];
                    eff_workers = (tw < cpus) ? tw : cpus;
                } else {
                    eff_workers = auto_workers_c(self->par_profile_code, par_total, tot_bytes, cpus);
                }
            }
        } else { /* parallel=True */
            eff_workers = (workers_req > 0) ? workers_req : cpus;
        }
        if (eff_workers > 1 && par_total >= 8192ULL) {
            if ((self->par_mode == 1 && self->fn_par != NULL)
                || (self->par_mode == 2 && self->fn_par_red != NULL)
                || (self->par_mode == 3 && self->fn_par_cmp != NULL && self->n_par_cmp_ptrs > 0)) {
                do_par = 1;
            }
        }
    }

    KproofExecOptsC exec_opts;
    exec_opts.struct_size = (uint32_t)sizeof(KproofExecOptsC);
    exec_opts.flags = self->strict_untrusted ? KPROOF_EXEC_FLAG_STRICT_UNTRUSTED : 0u;
    exec_opts.max_work_iters = self->max_work_iters;
    const KproofExecOptsC* opts_ptr = (exec_opts.flags != 0u || exec_opts.max_work_iters != 0u) ? &exec_opts : NULL;
    const KproofBufferDescC* bufs_ptr = (self->n_ptrs > 0) ? bufs : NULL;
    size_t n_bufs = (size_t)self->n_ptrs;

    int rc = 0;
    uint64_t u64_out = 0;
    float f32_out = 0.0f;
    if (do_par) {
        size_t len_off = self->lens[self->par_len_spec].offset;
        if (self->par_mode == 1) {
            kproof_call_par_fn fpar = self->fn_par;
            Py_BEGIN_ALLOW_THREADS
            rc = fpar(
                handle,
                ctx,
                ctx_bytes,
                bufs_ptr,
                n_bufs,
                len_off,
                par_total,
                self->par_ptr_offs,
                self->par_ptr_eszs,
                (size_t)self->n_par_ptrs,
                eff_workers,
                opts_ptr
            );
            Py_END_ALLOW_THREADS
        } else if (self->par_mode == 3) {
            kproof_call_par_cmp_fn fpcmp = self->fn_par_cmp;
            Py_BEGIN_ALLOW_THREADS
            rc = fpcmp(
                handle,
                ctx,
                ctx_bytes,
                bufs_ptr,
                n_bufs,
                len_off,
                par_total,
                self->par_ptr_offs,
                self->par_ptr_eszs,
                (size_t)self->n_par_ptrs,
                self->par_cmp_offs,
                (size_t)self->n_par_cmp_ptrs,
                eff_workers,
                &u64_out,
                opts_ptr
            );
            Py_END_ALLOW_THREADS
        } else {
            kproof_call_par_red_fn fpred = self->fn_par_red;
            uint32_t rcode = self->par_reduce_code;
            Py_BEGIN_ALLOW_THREADS
            rc = fpred(
                handle,
                ctx,
                ctx_bytes,
                bufs_ptr,
                n_bufs,
                len_off,
                par_total,
                self->par_ptr_offs,
                self->par_ptr_eszs,
                (size_t)self->n_par_ptrs,
                eff_workers,
                rcode,
                &u64_out,
                opts_ptr
            );
            Py_END_ALLOW_THREADS
            if (rc == 0 && ret_kind == 2) {
                uint32_t fbits = (uint32_t)(u64_out & 0xFFFFFFFFULL);
                memcpy(&f32_out, &fbits, sizeof(float));
            }
        }
    } else if (self->always_release_gil || max_req_bytes >= 4096 || self->n_lens >= 2 || self->par_profile_code == 2) {
        Py_BEGIN_ALLOW_THREADS
        if (ret_kind == 2) {
            rc = fn_f32(handle, ctx, ctx_bytes, bufs_ptr, n_bufs, &f32_out, opts_ptr);
        } else {
            rc = fn_u64(handle, ctx, ctx_bytes, bufs_ptr, n_bufs, &u64_out, opts_ptr);
        }
        Py_END_ALLOW_THREADS
    } else if (ret_kind == 2) {
        rc = fn_f32(handle, ctx, ctx_bytes, bufs_ptr, n_bufs, &f32_out, opts_ptr);
    } else {
        rc = fn_u64(handle, ctx, ctx_bytes, bufs_ptr, n_bufs, &u64_out, opts_ptr);
    }

    self->in_flight--;
    if (self->closed && self->in_flight == 0) {
        FastCaller_run_deferred_free(self);
    }

    for (int i = 0; i < acquired; ++i) {
        PyBuffer_Release(&views[i]);
    }
    PyObject* ret_obj = NULL;
    if (rc != 0) {
        const char* emsg = g_ffi.last_error ? g_ffi.last_error() : NULL;
        PyObject* exc_cls = (rc == -4 && self->precond_exc) ? self->precond_exc : self->kproof_exc;
        if (emsg && emsg[0]) {
            PyErr_Format(exc_cls, "%s (rc=%d)", emsg, rc);
        } else {
            PyErr_Format(exc_cls, "kproof_call_handle returned error code %d", rc);
        }
    } else if (ret_kind == 2) {
        ret_obj = PyFloat_FromDouble((double)f32_out);
    } else if (ret_kind == 3) {
        double d_out = 0.0;
        memcpy(&d_out, &u64_out, sizeof(double));
        ret_obj = PyFloat_FromDouble(d_out);
    } else if (ret_kind == 0) {
        Py_INCREF(Py_None);
        ret_obj = Py_None;
    } else {
        ret_obj = PyLong_FromUnsignedLongLong((unsigned long long)u64_out);
    }
    Py_DECREF(self);
    return ret_obj;

fail_release:
    for (int i = 0; i < acquired; ++i) {
        PyBuffer_Release(&views[i]);
    }
    self->in_flight--;
    if (self->closed && self->in_flight == 0) {
        FastCaller_run_deferred_free(self);
    }
    Py_DECREF(self);
    return NULL;
}

static PyObject* FastCaller_delegate_py(
    PyObject* callable,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames
) {
    Py_ssize_t nkw = (kwnames != NULL) ? PyTuple_GET_SIZE(kwnames) : 0;
    Py_ssize_t total = nargs + nkw;
    if (total + 1 <= 32) {
        PyObject* stack_args[32];
        stack_args[0] = callable;
        for (Py_ssize_t i = 0; i < total; ++i) {
            stack_args[i + 1] = args[i];
        }
        return PyObject_VectorcallMethod(g_call_py_name, stack_args, (size_t)(nargs + 1), kwnames);
    }
    PyObject** heap_args = (PyObject**)PyMem_Malloc((size_t)(total + 1) * sizeof(PyObject*));
    if (!heap_args) {
        return PyErr_NoMemory();
    }
    heap_args[0] = callable;
    memcpy(heap_args + 1, args, (size_t)total * sizeof(PyObject*));
    PyObject* res = PyObject_VectorcallMethod(g_call_py_name, heap_args, (size_t)(nargs + 1), kwnames);
    PyMem_Free(heap_args);
    return res;
}

static int kw_eq(PyObject* kw, PyObject* interned) {
    if (kw == interned) return 1;
    if (!PyUnicode_Check(kw) || !PyUnicode_Check(interned)) return 0;
    int cmp = PyUnicode_Compare(kw, interned);
    if (cmp == -1 && PyErr_Occurred()) {
        return -1;
    }
    return cmp == 0;
}

static PyObject* FastCaller_call_vectorcall(PyObject* callable, PyObject* const* args, size_t nargsf, PyObject* kwnames) {
    FastCallerObject* self = (FastCallerObject*)callable;
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);

    if (!self->configured) {
        return FastCaller_delegate_py(callable, args, nargs, kwnames);
    }

    if (kwnames == NULL) {
        if (nargs == (Py_ssize_t)self->n_fields) {
            return FastCaller_call_fast(self, args, nargs, 0, 0, 0);
        }
        if (self->n_short_fields < self->n_fields && nargs == (Py_ssize_t)self->n_short_fields) {
            /* With no kwargs, exact `nargs == n_short_fields` unambiguously omits auto-inferred lengths,
             * even when a Python `int` is passed for a trailing float/scalar parameter (`saxpy(x, y, 2)`, P1 #8). */
            return FastCaller_call_fast(self, args, nargs, 1, 0, 0);
        }
        return FastCaller_delegate_py(callable, args, nargs, NULL);
    }

    /* Fast C parsing of keyword arguments (`parallel=`, `workers=`, and named kernel parameters!) */
    if (self->has_v2) {
        Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
        int par_req = 0;        /* 0=False, 1="auto", 2=True */
        size_t workers_req = 0; /* 0=None/default */
        int has_field_kw = 0;
        PyObject* resolved[KPROOF_EXT_MAX_FIELDS];
        uint8_t seen[KPROOF_EXT_MAX_FIELDS];

        if (nargs > self->n_fields) {
            return FastCaller_delegate_py(callable, args, nargs, kwnames);
        }
        memset(seen, 0, (size_t)self->n_fields);
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            resolved[i] = args[i];
            seen[i] = 1;
        }

        int can_handle = 1;
        for (Py_ssize_t k = 0; k < nkw; ++k) {
            PyObject* kname = PyTuple_GET_ITEM(kwnames, k);
            PyObject* kval = args[nargs + k];
            /* Match declared kernel parameter names FIRST so kernels with parameters named
             * `parallel`, `workers`, or `reduce` are never shadowed by dispatch kwargs (`B19`). */
            int matched = -1;
            for (int fi = 0; fi < self->n_fields; ++fi) {
                if (self->field_names[fi] != NULL) {
                    int feq = kw_eq(kname, self->field_names[fi]);
                    if (feq < 0) return NULL;
                    if (feq) {
                        matched = fi;
                        break;
                    }
                }
            }
            if (matched >= 0) {
                if (seen[matched]) {
                    can_handle = 0;
                    break;
                }
                resolved[matched] = kval;
                seen[matched] = 1;
                has_field_kw = 1;
                continue;
            }
            int eq = kw_eq(kname, g_kw_parallel);
            if (eq < 0) return NULL;
            if (eq) {
                if (kval == Py_False || kval == Py_None) {
                    par_req = 0;
                } else if (kval == Py_True) {
                    if (self->par_mode == 0) {
                        /* Delegate to Python for compaction or exact PreconditionError/KproofError */
                        can_handle = 0;
                        break;
                    }
                    par_req = 2;
                } else if (PyUnicode_Check(kval)) {
                    int aeq = kw_eq(kval, g_str_auto);
                    if (aeq < 0) return NULL;
                    if (aeq) {
                        /* If this kernel uses compaction (`par_mode == 0` with `compact_ptrs`), delegate ONLY
                         * when Python might run compaction (`ret_kind == 1`), else handle serial directly in C! */
                        if (self->par_mode == 0 && self->ret_kind == 1) {
                            can_handle = 0;
                            break;
                        }
                        par_req = 1;
                    } else {
                        can_handle = 0;
                        break;
                    }
                } else {
                    can_handle = 0;
                    break;
                }
            } else {
                eq = kw_eq(kname, g_kw_workers);
                if (eq < 0) return NULL;
                if (eq) {
                    if (kval == Py_None) {
                        workers_req = 0;
                    } else if (PyLong_CheckExact(kval) && !PyBool_Check(kval)) {
                        long long wv = PyLong_AsLongLong(kval);
                        if (wv <= 0 || PyErr_Occurred()) {
                            PyErr_Clear();
                            can_handle = 0;
                            break;
                        }
                        workers_req = (size_t)wv;
                    } else {
                        can_handle = 0;
                        break;
                    }
                } else {
                    eq = kw_eq(kname, g_kw_reduce);
                    if (eq < 0) return NULL;
                    if (eq) {
                        if (kval != Py_None) {
                            can_handle = 0;
                            break;
                        }
                    } else {
                        can_handle = 0;
                        break;
                    }
                }
            }
        }

        if (can_handle && par_req == 1 && workers_req == 0 && self->par_mode != 0 && self->par_profile_code < 0) {
            /* Deferred static profile: delegate ONCE to Python so it queries
             * `kproof_kernel_static_profile` and populates `par_profile_code` via `_set_fast_profile`. */
            can_handle = 0;
        }

        if (can_handle) {
            if (!has_field_kw) {
                /* Only `parallel=` / `workers=` kwargs: reuse exact positional / auto-len fast paths! */
                if (nargs == (Py_ssize_t)self->n_fields) {
                    return FastCaller_call_fast(self, args, nargs, 0, par_req, workers_req);
                }
                if (self->n_short_fields < self->n_fields && nargs == (Py_ssize_t)self->n_short_fields) {
                    return FastCaller_call_fast(self, args, nargs, 1, par_req, workers_req);
                }
            } else {
                /* Named kernel kwargs: check if all fields were bound */
                int all_bound = 1;
                for (int fi = 0; fi < self->n_fields; ++fi) {
                    if (!seen[fi]) {
                        all_bound = 0;
                        break;
                    }
                }
                if (all_bound) {
                    return FastCaller_call_fast(self, resolved, self->n_fields, 0, par_req, workers_req);
                }
                /* Also support named kwargs with auto-inferred lengths omitted */
                if (self->n_short_fields < self->n_fields) {
                    PyObject* short_resolved[KPROOF_EXT_MAX_FIELDS];
                    int short_ok = 1;
                    int si = 0;
                    for (int fi = 0; fi < self->n_fields; ++fi) {
                        int is_auto = 0;
                        for (int li = 0; li < self->n_lens; ++li) {
                            if (self->lens[li].arg_idx == fi && self->lens[li].inferrable) {
                                is_auto = 1;
                                break;
                            }
                        }
                        if (is_auto) {
                            if (seen[fi]) {
                                short_ok = 0;
                                break;
                            }
                        } else {
                            if (!seen[fi]) {
                                short_ok = 0;
                                break;
                            }
                            short_resolved[si++] = resolved[fi];
                        }
                    }
                    if (short_ok && si == self->n_short_fields) {
                        return FastCaller_call_fast(self, short_resolved, self->n_short_fields, 1, par_req, workers_req);
                    }
                }
            }
        }
    }

    return FastCaller_delegate_py(callable, args, nargs, kwnames);
}

static PyObject* FastCaller_new(PyTypeObject* subtype, PyObject* args, PyObject* kwds) {
    (void)args;
    (void)kwds;
    FastCallerObject* self = (FastCallerObject*)subtype->tp_alloc(subtype, 0);
    if (!self) {
        return NULL;
    }
    self->vectorcall = FastCaller_call_vectorcall;
    self->handle = NULL;
    self->fn_u64 = NULL;
    self->fn_f32 = NULL;
    self->fn_par = NULL;
    self->fn_par_red = NULL;
    self->fn_par_cmp = NULL;
    self->fn_pool_workers = NULL;
    self->configured = 0;
    self->configuring = 0;
    self->closed = 0;
    self->retired = 0;
    self->always_release_gil = 0;
    self->max_work_iters = 0;
    self->strict_untrusted = 0;
    self->in_flight = 0;
    self->n_short_fields = 0;
    self->first_auto_len_idx = -1;
    self->n_disjoint = 0;
    self->disjoint = NULL;
    self->deferred_handle = NULL;
    self->deferred_reg = NULL;
    self->deferred_free_handle = NULL;
    self->deferred_free_reg = NULL;
    self->ndarray_type = NULL;
    for (int i = 0; i < 4; ++i) self->dt_cache[i] = NULL;
    for (int i = 0; i < KPROOF_EXT_MAX_FIELDS; ++i) self->field_names[i] = NULL;
    self->has_v2 = 0;
    self->par_mode = 0;
    self->par_len_spec = -1;
    self->par_reduce_code = 0;
    self->par_profile_code = 1;
    self->par_split_bytes_per_elem = 4;
    self->n_par_ptrs = 0;
    self->n_par_cmp_ptrs = 0;
    for (int i = 0; i < 6; ++i) self->tuned_workers[i] = 0;
    return (PyObject*)self;
}

static int FastCaller_traverse(FastCallerObject* self, visitproc visit, void* arg) {
    Py_VISIT(self->precond_exc);
    Py_VISIT(self->kproof_exc);
    Py_VISIT(self->ndarray_type);
    for (int i = 0; i < 4; ++i) {
        Py_VISIT(self->dt_cache[i]);
    }
    for (int i = 0; i < KPROOF_EXT_MAX_FIELDS; ++i) {
        Py_VISIT(self->field_names[i]);
    }
    return 0;
}

static int FastCaller_clear(FastCallerObject* self) {
    self->closed = 1;
    self->handle = NULL;
    FastCaller_run_deferred_free(self);
    Py_CLEAR(self->precond_exc);
    Py_CLEAR(self->kproof_exc);
    Py_CLEAR(self->ndarray_type);
    for (int i = 0; i < 4; ++i) {
        Py_CLEAR(self->dt_cache[i]);
    }
    for (int i = 0; i < KPROOF_EXT_MAX_FIELDS; ++i) {
        Py_CLEAR(self->field_names[i]);
    }
    return 0;
}

static void FastCaller_dealloc(FastCallerObject* self) {
    PyObject_GC_UnTrack(self);
    FastCaller_clear(self);
    if (self->disjoint) {
        PyMem_Free(self->disjoint);
        self->disjoint = NULL;
        self->n_disjoint = 0;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int FastCaller_configure_impl(FastCallerObject* obj, PyObject* args) {
    unsigned long long handle_u = 0;
    Py_ssize_t ctx_bytes = 0;
    int ret_kind = 0, n_fields = 0, always_release_gil = 0, strict_untrusted = 0;
    unsigned long long max_work_iters = 0;
    PyObject *len_list, *ptr_list, *flt_list, *disj_list, *precond_exc, *kproof_exc;

    if (ensure_ffi_bound() < 0) {
        return -1;
    }
    if (!PyArg_ParseTuple(
            args,
            "KniiOOOOOO|iKi",
            &handle_u,
            &ctx_bytes,
            &ret_kind,
            &n_fields,
            &len_list,
            &ptr_list,
            &flt_list,
            &disj_list,
            &precond_exc,
            &kproof_exc,
            &always_release_gil,
            &max_work_iters,
            &strict_untrusted)) {
        return -1;
    }
    if (obj->configured || obj->configuring || obj->closed || obj->in_flight > 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller can only be configured once before execution/close");
        return -1;
    }
    if (handle_u == 0) {
        PyErr_SetString(PyExc_ValueError, "handle pointer must be non-null");
        return -1;
    }
    if (!PyExceptionClass_Check(precond_exc) || !PyExceptionClass_Check(kproof_exc)) {
        PyErr_SetString(PyExc_TypeError, "precond_exc and kproof_exc must be exception classes");
        return -1;
    }
    if (ctx_bytes <= 0 || ctx_bytes > KPROOF_EXT_MAX_CTX) {
        PyErr_SetString(PyExc_ValueError, "ctx_bytes exceeds _kproof_ext limit (1024B)");
        return -1;
    }
    if (n_fields < 0 || n_fields > KPROOF_EXT_MAX_FIELDS) {
        PyErr_SetString(PyExc_ValueError, "n_fields out of range");
        return -1;
    }
    if (ret_kind < 0 || ret_kind > 3) {
        PyErr_SetString(PyExc_ValueError, "ret_kind out of range");
        return -1;
    }

    DisjPair* disj_tmp = NULL;
    obj->configuring = 1;

    Py_ssize_t nl = PySequence_Size(len_list);
    if (nl < 0) goto cfg_fail;
    Py_ssize_t np = PySequence_Size(ptr_list);
    if (np < 0) goto cfg_fail;
    Py_ssize_t nf = PySequence_Size(flt_list);
    if (nf < 0) goto cfg_fail;
    Py_ssize_t nd = PySequence_Size(disj_list);
    if (nd < 0) goto cfg_fail;
    if (nl > KPROOF_EXT_MAX_FIELDS || np > KPROOF_EXT_MAX_FIELDS ||
        nf > KPROOF_EXT_MAX_FIELDS || nd > KPROOF_EXT_MAX_PAIRS) {
        PyErr_SetString(PyExc_ValueError, "spec list exceeds _kproof_ext capacity");
        goto cfg_fail;
    }

    LenSpec   lens_tmp[KPROOF_EXT_MAX_FIELDS];
    PtrSpec   ptrs_tmp[KPROOF_EXT_MAX_FIELDS];
    FloatSpec flts_tmp[KPROOF_EXT_MAX_FIELDS];
    memset(lens_tmp, 0, sizeof(lens_tmp));
    memset(ptrs_tmp, 0, sizeof(ptrs_tmp));
    memset(flts_tmp, 0, sizeof(flts_tmp));
    if (nd > 0) {
        disj_tmp = (DisjPair*)PyMem_Malloc((size_t)nd * sizeof(DisjPair));
        if (!disj_tmp) {
            PyErr_NoMemory();
            goto cfg_fail;
        }
        memset(disj_tmp, 0, (size_t)nd * sizeof(DisjPair));
    }

    for (Py_ssize_t i = 0; i < nl; ++i) {
        PyObject* item = PySequence_GetItem(len_list, i);
        if (!item) goto cfg_fail;
        if (!PyTuple_Check(item)) {
            Py_DECREF(item);
            PyErr_SetString(PyExc_TypeError, "len spec item must be a tuple");
            goto cfg_fail;
        }
        unsigned long long lo = 0, hi = 0;
        Py_ssize_t off = 0;
        int idx = 0;
        int ok = PyArg_ParseTuple(item, "inKK", &idx, &off, &lo, &hi);
        Py_DECREF(item);
        if (!ok || idx < 0 || idx >= n_fields || off < 0 || ctx_bytes < 8 || off > ctx_bytes - 8) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid len spec");
            goto cfg_fail;
        }
        lens_tmp[i].arg_idx = idx;
        lens_tmp[i].short_arg_idx = -1;
        lens_tmp[i].inferrable = 0;
        lens_tmp[i].offset = (size_t)off;
        lens_tmp[i].min_u64 = (uint64_t)lo;
        lens_tmp[i].max_u64 = (uint64_t)hi;
    }

    for (Py_ssize_t i = 0; i < np; ++i) {
        PyObject* item = PySequence_GetItem(ptr_list, i);
        if (!item) goto cfg_fail;
        if (!PyTuple_Check(item)) {
            Py_DECREF(item);
            PyErr_SetString(PyExc_TypeError, "ptr spec item must be a tuple");
            goto cfg_fail;
        }
        int idx = 0, is_rw = 0, lp_idx = -1, dt_code = 0;
        Py_ssize_t off = 0, esz = 0, align = 1;
        int ok = PyArg_ParseTuple(item, "inniin|i", &idx, &off, &esz, &is_rw, &lp_idx, &align, &dt_code);
        Py_DECREF(item);
        if (!ok || idx < 0 || idx >= n_fields || off < 0 || ctx_bytes < 8 || off > ctx_bytes - 8 || esz <= 0 ||
            lp_idx < 0 || lp_idx >= (int)nl || align < 0 || dt_code < 0 || dt_code > 4) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid ptr spec");
            goto cfg_fail;
        }
        ptrs_tmp[i].arg_idx = idx;
        ptrs_tmp[i].short_arg_idx = -1;
        ptrs_tmp[i].offset = (size_t)off;
        ptrs_tmp[i].elem_size = (size_t)esz;
        ptrs_tmp[i].is_rw = is_rw;
        ptrs_tmp[i].len_spec_idx = lp_idx;
        ptrs_tmp[i].align = (size_t)align;
        ptrs_tmp[i].dtype_kind = (uint8_t)dt_code;
        lens_tmp[lp_idx].inferrable = 1;
    }
    for (Py_ssize_t i = 0; i < nf; ++i) {
        PyObject* item = PySequence_GetItem(flt_list, i);
        if (!item) goto cfg_fail;
        if (!PyTuple_Check(item)) {
            Py_DECREF(item);
            PyErr_SetString(PyExc_TypeError, "float spec item must be a tuple");
            goto cfg_fail;
        }
        int idx = 0, is_f64 = 0;
        Py_ssize_t off = 0;
        int ok = PyArg_ParseTuple(item, "ini", &idx, &off, &is_f64);
        Py_DECREF(item);
        Py_ssize_t fwidth = is_f64 ? 8 : 4;
        if (!ok || idx < 0 || idx >= n_fields || off < 0 || ctx_bytes < fwidth || off > ctx_bytes - fwidth) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid float spec");
            goto cfg_fail;
        }
        flts_tmp[i].arg_idx = idx;
        flts_tmp[i].short_arg_idx = -1;
        flts_tmp[i].offset = (size_t)off;
        flts_tmp[i].is_f64 = is_f64;
    }
    for (Py_ssize_t i = 0; i < nd; ++i) {
        PyObject* item = PySequence_GetItem(disj_list, i);
        if (!item) goto cfg_fail;
        if (!PyTuple_Check(item)) {
            Py_DECREF(item);
            PyErr_SetString(PyExc_TypeError, "disjoint spec item must be a tuple");
            goto cfg_fail;
        }
        int a = 0, b = 0;
        int ok = PyArg_ParseTuple(item, "ii", &a, &b);
        Py_DECREF(item);
        if (!ok || a < 0 || a >= (int)np || b < 0 || b >= (int)np) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid disjoint spec");
            goto cfg_fail;
        }
        disj_tmp[i].a = a;
        disj_tmp[i].b = b;
    }

    /* Precompute omitted-auto-length positional mapping for zero-overhead inferred-length C vectorcalls! */
    int is_auto_len_field[KPROOF_EXT_MAX_FIELDS];
    int short_idx_of_field[KPROOF_EXT_MAX_FIELDS];
    memset(is_auto_len_field, 0, sizeof(is_auto_len_field));
    for (int i = 0; i < (int)nl; ++i) {
        if (lens_tmp[i].inferrable) {
            is_auto_len_field[lens_tmp[i].arg_idx] = 1;
        }
    }
    int n_short = 0;
    int first_auto = -1;
    for (int f = 0; f < n_fields; ++f) {
        if (is_auto_len_field[f]) {
            short_idx_of_field[f] = -1;
            if (first_auto < 0) first_auto = f;
        } else {
            short_idx_of_field[f] = n_short++;
        }
    }
    for (int i = 0; i < (int)nl; ++i) {
        lens_tmp[i].short_arg_idx = short_idx_of_field[lens_tmp[i].arg_idx];
    }
    for (int i = 0; i < (int)np; ++i) {
        ptrs_tmp[i].short_arg_idx = short_idx_of_field[ptrs_tmp[i].arg_idx];
        if (ptrs_tmp[i].short_arg_idx < 0 || ptrs_tmp[i].short_arg_idx >= n_short) {
            PyErr_SetString(PyExc_ValueError, "invalid pointer short_arg_idx");
            goto cfg_fail;
        }
    }
    for (int i = 0; i < (int)nf; ++i) {
        flts_tmp[i].short_arg_idx = short_idx_of_field[flts_tmp[i].arg_idx];
        if (flts_tmp[i].short_arg_idx < 0 || flts_tmp[i].short_arg_idx >= n_short) {
            PyErr_SetString(PyExc_ValueError, "invalid float short_arg_idx");
            goto cfg_fail;
        }
    }

    /* Re-verify state in case a Python __len__/__getitem__ callback mutated/closed `obj` during parsing! */
    if (obj->configured || obj->closed || obj->in_flight > 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller was closed or re-entrantly modified during configuration");
        goto cfg_fail;
    }

    obj->handle = (void*)(uintptr_t)handle_u;
    if (ret_kind == 2) {
        obj->fn_f32 = g_ffi.call_handle_f32;
        obj->fn_u64 = NULL;
    } else {
        obj->fn_u64 = g_ffi.call_handle_u64;
        obj->fn_f32 = NULL;
    }
    obj->always_release_gil = always_release_gil ? 1 : 0;
    obj->max_work_iters = (uint64_t)max_work_iters;
    obj->strict_untrusted = strict_untrusted ? 1 : 0;
    obj->ctx_bytes = (size_t)ctx_bytes;
    obj->ret_kind = ret_kind;
    obj->n_fields = n_fields;
    obj->n_short_fields = n_short;
    obj->first_auto_len_idx = first_auto;
    obj->n_lens = (int)nl;
    obj->n_ptrs = (int)np;
    obj->n_floats = (int)nf;
    obj->n_disjoint = (int)nd;
    if (nl > 0) memcpy(obj->lens, lens_tmp, (size_t)nl * sizeof(LenSpec));
    if (np > 0) memcpy(obj->ptrs, ptrs_tmp, (size_t)np * sizeof(PtrSpec));
    if (nf > 0) memcpy(obj->floats, flts_tmp, (size_t)nf * sizeof(FloatSpec));
    if (obj->disjoint) {
        PyMem_Free(obj->disjoint);
    }
    obj->disjoint = disj_tmp;
    disj_tmp = NULL;
    Py_INCREF(precond_exc);
    Py_XSETREF(obj->precond_exc, precond_exc);
    Py_INCREF(kproof_exc);
    Py_XSETREF(obj->kproof_exc, kproof_exc);
    obj->configuring = 0;
    obj->configured = 1;
    return 0;

cfg_fail:
    if (disj_tmp) {
        PyMem_Free(disj_tmp);
    }
    obj->configuring = 0;
    return -1;
}

static PyObject* FastCaller_configure(FastCallerObject* self, PyObject* args) {
    if (FastCaller_configure_impl(self, args) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* FastCaller_configure_v2(FastCallerObject* self, PyObject* args) {
    PyObject *nd_type, *dt_tuple, *fname_tuple, *par_offs_seq, *par_eszs_seq;
    int par_mode = 0, par_len_spec = -1, par_reduce_code = -1, prof_code = 1;
    Py_ssize_t split_bpe = 4;

    if (ensure_ffi_bound() < 0) {
        return NULL;
    }
    if (!PyArg_ParseTuple(
            args,
            "OOOiiiinOO",
            &nd_type,
            &dt_tuple,
            &fname_tuple,
            &par_mode,
            &par_len_spec,
            &par_reduce_code,
            &prof_code,
            &split_bpe,
            &par_offs_seq,
            &par_eszs_seq)) {
        return NULL;
    }
    if (!self->configured || self->configuring || self->closed || self->has_v2 || self->in_flight > 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller_configure_v2 requires configured, active instance (once)");
        return NULL;
    }
    if (!PyType_Check(nd_type) || !PyTuple_Check(dt_tuple) || PyTuple_GET_SIZE(dt_tuple) != 4) {
        PyErr_SetString(PyExc_ValueError, "invalid ndarray_type or dt_tuple");
        return NULL;
    }
    if (!PyTuple_Check(fname_tuple) || PyTuple_GET_SIZE(fname_tuple) != self->n_fields) {
        PyErr_SetString(PyExc_ValueError, "field_names tuple length must equal n_fields");
        return NULL;
    }
    if (par_mode < 0 || par_mode > 2) {
        PyErr_SetString(PyExc_ValueError, "invalid par_mode");
        return NULL;
    }
    /* Validate all field names up front so partial failure never mutates `self->field_names` (P0 #5). */
    for (int i = 0; i < self->n_fields; ++i) {
        PyObject* fnm = PyTuple_GET_ITEM(fname_tuple, i);
        if (!PyUnicode_Check(fnm)) {
            PyErr_SetString(PyExc_TypeError, "field name must be str");
            return NULL;
        }
    }

    self->configuring = 1;
    Py_ssize_t npo = PySequence_Size(par_offs_seq);
    if (npo < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid parallel pointer offset sequence");
        goto fail_v2;
    }
    Py_ssize_t npe = PySequence_Size(par_eszs_seq);
    if (npe < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid parallel pointer elem_size sequence");
        goto fail_v2;
    }
    if (npo != npe || npo > KPROOF_EXT_MAX_FIELDS) {
        PyErr_SetString(PyExc_ValueError, "invalid parallel pointer offset/elem_size sequences");
        goto fail_v2;
    }
    if (par_mode != 0 && npo > KPROOF_EXT_MAX_PAR_PTRS) {
        par_mode = 0;
        npo = 0;
    }
    if (par_mode != 0 && (par_len_spec < 0 || par_len_spec >= self->n_lens)) {
        PyErr_SetString(PyExc_ValueError, "invalid par_len_spec");
        goto fail_v2;
    }

    size_t offs_tmp[KPROOF_EXT_MAX_FIELDS];
    size_t eszs_tmp[KPROOF_EXT_MAX_FIELDS];
    for (Py_ssize_t i = 0; i < npo; ++i) {
        PyObject* oi = PySequence_GetItem(par_offs_seq, i);
        PyObject* ei = PySequence_GetItem(par_eszs_seq, i);
        if (!oi || !ei) {
            Py_XDECREF(oi);
            Py_XDECREF(ei);
            goto fail_v2;
        }
        Py_ssize_t ov = PyLong_AsSsize_t(oi);
        int ov_err = (ov == -1 && PyErr_Occurred());
        Py_ssize_t ev = ov_err ? -1 : PyLong_AsSsize_t(ei);
        int ev_err = (!ov_err && ev == -1 && PyErr_Occurred());
        Py_DECREF(oi);
        Py_DECREF(ei);
        if (ov_err || ev_err) {
            goto fail_v2;
        }
        if (ov < 0 || self->ctx_bytes < 8 || (size_t)ov > self->ctx_bytes - 8 || ev <= 0) {
            PyErr_SetString(PyExc_ValueError, "invalid parallel pointer offset/elem_size");
            goto fail_v2;
        }
        offs_tmp[i] = (size_t)ov;
        eszs_tmp[i] = (size_t)ev;
    }

    if (!self->configured || self->closed || self->has_v2 || self->in_flight > 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller was closed or re-entrantly modified during configure_v2");
        goto fail_v2;
    }

    for (int i = 0; i < self->n_fields; ++i) {
        PyObject* fnm = PyTuple_GET_ITEM(fname_tuple, i);
        Py_INCREF(fnm);
        PyUnicode_InternInPlace(&fnm);
        Py_XSETREF(self->field_names[i], fnm);
    }

    Py_INCREF(nd_type);
    Py_XSETREF(self->ndarray_type, nd_type);
    for (int i = 0; i < 4; ++i) {
        PyObject* d = PyTuple_GET_ITEM(dt_tuple, i);
        Py_INCREF(d);
        Py_XSETREF(self->dt_cache[i], d);
    }

    self->par_mode = par_mode;
    self->par_len_spec = par_len_spec;
    self->par_reduce_code = (par_reduce_code >= 0) ? (uint32_t)par_reduce_code : 0;
    self->par_profile_code = prof_code;
    self->par_split_bytes_per_elem = (split_bpe > 0) ? (size_t)split_bpe : 4;
    self->n_par_ptrs = (int)npo;
    if (npo > 0) {
        memcpy(self->par_ptr_offs, offs_tmp, (size_t)npo * sizeof(size_t));
        memcpy(self->par_ptr_eszs, eszs_tmp, (size_t)npo * sizeof(size_t));
    }
    self->fn_par = g_ffi.call_handle_parallel;
    self->fn_par_red = g_ffi.call_handle_parallel_reduce;
    self->fn_pool_workers = g_ffi.pool_workers;
    self->configuring = 0;
    self->has_v2 = 1;
    Py_RETURN_NONE;

fail_v2:
    self->configuring = 0;
    return NULL;
}

static PyObject* FastCaller_configure_compact(FastCallerObject* self, PyObject* args) {
    int par_len_spec = -1;
    Py_ssize_t split_bpe = 4;
    PyObject *par_offs_seq, *par_eszs_seq, *cmp_offs_seq;

    if (ensure_ffi_bound() < 0) {
        return NULL;
    }
    if (!PyArg_ParseTuple(
            args,
            "inOOO",
            &par_len_spec,
            &split_bpe,
            &par_offs_seq,
            &par_eszs_seq,
            &cmp_offs_seq)) {
        return NULL;
    }
    if (!self->configured || self->configuring || !self->has_v2 || self->closed || self->in_flight > 0 || self->par_mode != 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller_configure_compact requires configured v2 instance with par_mode==0");
        return NULL;
    }
    if (par_len_spec < 0 || par_len_spec >= self->n_lens) {
        PyErr_SetString(PyExc_ValueError, "invalid par_len_spec");
        return NULL;
    }
    self->configuring = 1;
    Py_ssize_t npo = PySequence_Size(par_offs_seq);
    if (npo < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid parallel compact pointer sequence");
        goto fail_cmp;
    }
    Py_ssize_t npe = PySequence_Size(par_eszs_seq);
    if (npe < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid parallel compact elem_size sequence");
        goto fail_cmp;
    }
    Py_ssize_t nco = PySequence_Size(cmp_offs_seq);
    if (nco < 0) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid compact output pointer sequence");
        goto fail_cmp;
    }
    if (nco <= 0 || npo != npe
        || npo > KPROOF_EXT_MAX_PAR_PTRS || nco > KPROOF_EXT_MAX_PAR_PTRS) {
        PyErr_SetString(PyExc_ValueError, "invalid parallel compact pointer sequences (max 128 split ptrs)");
        goto fail_cmp;
    }
    size_t offs_tmp[KPROOF_EXT_MAX_FIELDS];
    size_t eszs_tmp[KPROOF_EXT_MAX_FIELDS];
    size_t cmp_tmp[KPROOF_EXT_MAX_FIELDS];
    for (Py_ssize_t i = 0; i < npo; ++i) {
        PyObject* oi = PySequence_GetItem(par_offs_seq, i);
        PyObject* ei = PySequence_GetItem(par_eszs_seq, i);
        if (!oi || !ei) {
            Py_XDECREF(oi);
            Py_XDECREF(ei);
            goto fail_cmp;
        }
        Py_ssize_t ov = PyLong_AsSsize_t(oi);
        int ov_err = (ov == -1 && PyErr_Occurred());
        Py_ssize_t ev = ov_err ? -1 : PyLong_AsSsize_t(ei);
        int ev_err = (!ov_err && ev == -1 && PyErr_Occurred());
        Py_DECREF(oi);
        Py_DECREF(ei);
        if (ov_err || ev_err) {
            goto fail_cmp;
        }
        if (ov < 0 || self->ctx_bytes < 8 || (size_t)ov > self->ctx_bytes - 8 || ev <= 0) {
            PyErr_SetString(PyExc_ValueError, "invalid parallel pointer offset/elem_size");
            goto fail_cmp;
        }
        offs_tmp[i] = (size_t)ov;
        eszs_tmp[i] = (size_t)ev;
    }
    for (Py_ssize_t i = 0; i < nco; ++i) {
        PyObject* ci = PySequence_GetItem(cmp_offs_seq, i);
        if (!ci) {
            goto fail_cmp;
        }
        Py_ssize_t cv = PyLong_AsSsize_t(ci);
        int cv_err = (cv == -1 && PyErr_Occurred());
        Py_DECREF(ci);
        if (cv_err) {
            goto fail_cmp;
        }
        if (cv < 0 || self->ctx_bytes < 8 || (size_t)cv > self->ctx_bytes - 8) {
            PyErr_SetString(PyExc_ValueError, "invalid compact output pointer offset");
            goto fail_cmp;
        }
        cmp_tmp[i] = (size_t)cv;
    }

    if (!self->configured || !self->has_v2 || self->closed || self->in_flight > 0 || self->par_mode != 0) {
        PyErr_SetString(PyExc_RuntimeError, "FastCaller was closed or re-entrantly modified during configure_compact");
        goto fail_cmp;
    }

    self->par_mode = 3;
    self->par_len_spec = par_len_spec;
    self->par_split_bytes_per_elem = (split_bpe > 0) ? (size_t)split_bpe : 4;
    self->n_par_ptrs = (int)npo;
    if (npo > 0) {
        memcpy(self->par_ptr_offs, offs_tmp, (size_t)npo * sizeof(size_t));
        memcpy(self->par_ptr_eszs, eszs_tmp, (size_t)npo * sizeof(size_t));
    }
    self->n_par_cmp_ptrs = (int)nco;
    memcpy(self->par_cmp_offs, cmp_tmp, (size_t)nco * sizeof(size_t));
    self->fn_par_cmp = g_ffi.call_handle_parallel_compact;
    self->configuring = 0;
    Py_RETURN_NONE;

fail_cmp:
    self->configuring = 0;
    return NULL;
}

static PyObject* FastCaller_set_autotuned_worker(FastCallerObject* self, PyObject* args) {
    int bucket = 0, w = 0;
    if (!PyArg_ParseTuple(args, "ii", &bucket, &w)) {
        return NULL;
    }
    if (bucket >= 0 && bucket < 6 && w >= 0) {
        self->tuned_workers[bucket] = w;
    }
    Py_RETURN_NONE;
}

static PyObject* FastCaller_set_profile(FastCallerObject* self, PyObject* args) {
    int pcode = 1;
    if (!PyArg_ParseTuple(args, "i", &pcode)) {
        return NULL;
    }
    self->par_profile_code = pcode;
    Py_RETURN_NONE;
}

static PyObject* FastCaller_invalidate(FastCallerObject* self, PyObject* Py_UNUSED(ignored)) {
    self->handle = NULL;
    self->fn_u64 = NULL;
    self->fn_f32 = NULL;
    self->fn_par = NULL;
    self->fn_par_red = NULL;
    self->fn_par_cmp = NULL;
    self->closed = 1;
    Py_RETURN_NONE;
}

/* Thread-safe native handle/registry retirement: frees immediately if no thread is in-flight
 * inside Py_BEGIN_ALLOW_THREADS, otherwise defers free to the last exiting call (zero UAF!).
 * Uses a dedicated `retired` flag so prior `_invalidate_fast()` never leaks handles (`B3`),
 * and calls only the bound `kproof_ffi` free functions (`B4`). */
static PyObject* FastCaller_close_native(FastCallerObject* self, PyObject* args) {
    unsigned long long h_ptr = 0, r_ptr = 0;
    if (ensure_ffi_bound() < 0) {
        return NULL;
    }
    if (!PyArg_ParseTuple(args, "KK", &h_ptr, &r_ptr)) {
        return NULL;
    }
    if (self->retired) {
        Py_RETURN_TRUE;
    }
    self->closed = 1;
    self->retired = 1;
    self->handle = NULL;
    if (h_ptr && self->deferred_handle == NULL) {
        self->deferred_handle = (void*)(uintptr_t)h_ptr;
        self->deferred_free_handle = g_ffi.kernel_free;
    }
    if (r_ptr && self->deferred_reg == NULL) {
        self->deferred_reg = (void*)(uintptr_t)r_ptr;
        self->deferred_free_reg = g_ffi.registry_free;
    }
    if (self->in_flight == 0) {
        FastCaller_run_deferred_free(self);
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyMethodDef FastCaller_methods[] = {
    {"_configure_fast", (PyCFunction)FastCaller_configure, METH_VARARGS, "Configure C vectorcall fast-path specs on this VerifiedKernel."},
    {"_configure_fast_v2", (PyCFunction)FastCaller_configure_v2, METH_VARARGS, "Configure v2 zero-malloc ndarray cache, kwarg names, and native parallel hooks."},
    {"_configure_fast_compact", (PyCFunction)FastCaller_configure_compact, METH_VARARGS, "Configure direct C-vectorcall parallel stream compaction (par_mode=3)."},
    {"_set_autotuned_worker_fast", (PyCFunction)FastCaller_set_autotuned_worker, METH_VARARGS, "Update cached autotune worker count for a working-set bucket."},
    {"_set_fast_profile", (PyCFunction)FastCaller_set_profile, METH_VARARGS, "Update cached static micro-arch profile code (0=Memory, 1=Balanced, 2=Compute)."},
    {"_invalidate_fast", (PyCFunction)FastCaller_invalidate, METH_NOARGS, "Invalidate native handle pointer on close."},
    {"_close_native_fast", (PyCFunction)FastCaller_close_native, METH_VARARGS, "Thread-safe deferred native handle/registry close (UAF-proof across GIL release)."},
    {"invalidate", (PyCFunction)FastCaller_invalidate, METH_NOARGS, "Alias for _invalidate_fast."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject FastCallerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_kproof_ext.FastCallerBase",
    .tp_basicsize = sizeof(FastCallerObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC,
    .tp_new = FastCaller_new,
    .tp_dealloc = (destructor)FastCaller_dealloc,
    .tp_traverse = (traverseproc)FastCaller_traverse,
    .tp_clear = (inquiry)FastCaller_clear,
    .tp_vectorcall_offset = offsetof(FastCallerObject, vectorcall),
    .tp_call = PyVectorcall_Call,
    .tp_methods = FastCaller_methods,
};

static PyObject* py_make_fast_caller(PyObject* self, PyObject* args) {
    (void)self;
    FastCallerObject* obj = (FastCallerObject*)FastCallerType.tp_alloc(&FastCallerType, 0);
    if (!obj) {
        return NULL;
    }
    obj->vectorcall = FastCaller_call_vectorcall;
    obj->configured = 0;
    obj->configuring = 0;
    obj->closed = 0;
    obj->retired = 0;
    obj->always_release_gil = 0;
    obj->max_work_iters = 0;
    obj->strict_untrusted = 0;
    obj->in_flight = 0;
    obj->n_short_fields = 0;
    obj->first_auto_len_idx = -1;
    obj->n_disjoint = 0;
    obj->disjoint = NULL;
    obj->ndarray_type = NULL;
    for (int i = 0; i < 4; ++i) obj->dt_cache[i] = NULL;
    for (int i = 0; i < KPROOF_EXT_MAX_FIELDS; ++i) obj->field_names[i] = NULL;
    obj->has_v2 = 0;
    obj->par_mode = 0;
    obj->par_len_spec = -1;
    obj->n_par_cmp_ptrs = 0;
    obj->fn_par_cmp = NULL;
    for (int i = 0; i < 6; ++i) obj->tuned_workers[i] = 0;
    if (FastCaller_configure_impl(obj, args) < 0) {
        Py_DECREF(obj);
        return NULL;
    }
    return (PyObject*)obj;
}

static PyObject* py_bound_build_id(PyObject* self, PyObject* Py_UNUSED(ignored)) {
    (void)self;
    if (!g_ffi.bound || g_ffi.bound_build_id[0] == '\0') {
        Py_RETURN_NONE;
    }
    return PyUnicode_FromString(g_ffi.bound_build_id);
}

static PyMethodDef module_methods[] = {
    {"_bind_library", py_bind_library, METH_VARARGS, "Bind the native kproof_ffi shared library once (resolves all FFI symbols inside C and checks ABI v19 + Build-ID)."},
    {"_bound_build_id", py_bound_build_id, METH_NOARGS, "Return the 64-hex Build-ID of the bound kproof_ffi library, or None if unbound."},
    {"make_fast_caller", py_make_fast_caller, METH_VARARGS, "Create a standalone C vectorcall dispatcher for a verified `kproof` kernel handle."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef kproof_ext_module = {
    PyModuleDef_HEAD_INIT,
    "_kproof_ext",
    "Optional zero-Python-frame CPython C-extension vectorcall dispatcher for `kproof` verified native kernels.",
    -1,
    module_methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__kproof_ext(void) {
#ifdef Py_GIL_DISABLED
    PyErr_SetString(
        PyExc_ImportError,
        "_kproof_ext requires a GIL-enabled CPython build; falling back to pure-Python ctypes"
    );
    return NULL;
#else
    if (!g_call_py_name) {
        g_call_py_name = PyUnicode_InternFromString("_call_py");
        g_dtype_name = PyUnicode_InternFromString("dtype");
        g_kw_parallel = PyUnicode_InternFromString("parallel");
        g_kw_workers = PyUnicode_InternFromString("workers");
        g_kw_reduce = PyUnicode_InternFromString("reduce");
        g_str_auto = PyUnicode_InternFromString("auto");
        if (!g_call_py_name || !g_dtype_name || !g_kw_parallel
            || !g_kw_workers || !g_kw_reduce || !g_str_auto) {
            Py_CLEAR(g_call_py_name);
            Py_CLEAR(g_dtype_name);
            Py_CLEAR(g_kw_parallel);
            Py_CLEAR(g_kw_workers);
            Py_CLEAR(g_kw_reduce);
            Py_CLEAR(g_str_auto);
            return NULL;
        }
    }
    if (PyType_Ready(&FastCallerType) < 0) {
        return NULL;
    }
    PyObject* m = PyModule_Create(&kproof_ext_module);
    if (!m) {
        return NULL;
    }
    if (PyModule_AddIntConstant(m, "EXT_ABI_VERSION", KPROOF_EXT_ABI_VERSION) < 0) {
        Py_DECREF(m);
        return NULL;
    }
#ifdef KPROOF_EXPECTED_BUILD_ID
    if (PyModule_AddStringConstant(m, "EXPECTED_BUILD_ID", KPROOF_EXPECTED_BUILD_ID) < 0) {
        Py_DECREF(m);
        return NULL;
    }
#else
    Py_INCREF(Py_None);
    if (PyModule_AddObject(m, "EXPECTED_BUILD_ID", Py_None) < 0) {
        Py_DECREF(Py_None);
        Py_DECREF(m);
        return NULL;
    }
#endif
    Py_INCREF(&FastCallerType);
    if (PyModule_AddObject(m, "FastCallerBase", (PyObject*)&FastCallerType) < 0) {
        Py_DECREF(&FastCallerType);
        Py_DECREF(m);
        return NULL;
    }
    Py_INCREF(&FastCallerType);
    if (PyModule_AddObject(m, "FastCaller", (PyObject*)&FastCallerType) < 0) {
        Py_DECREF(&FastCallerType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
#endif
}
