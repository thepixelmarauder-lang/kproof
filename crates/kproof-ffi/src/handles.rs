#![allow(unused_imports)]
use crate::*;
use kproof_encode::{encode_kasm_text_with_map, encode_portable_kasm, KasmModule, SourceMap};
use kproof_exec::{
    host_supports, KernelDispatcher, ScopedFlushDenormals, ScopedMxcsrMode, VerifiedKernel,
    MXCSR_FTZ_DAZ_MASK,
};
use kproof_lang::{
    compile_to_kasm, extract_kernel_metadata, extract_kproof_meta, parse_kproof,
    KernelDslMetadata, Target,
};
use kproof_runtime::{
    analyze_kernel, AabbCompactHandle, ClothWaterHandle, DotF32Handle, GenericCtxHandle,
    PerfAuditReport, RuntimeRegistry, SumU32Handle,
};
use kproof_spec::{
    sha256_bytes, Abi, CandidateArtifact, Contract, CpuFeature, CpuTierOverride, CtxFieldKind,
    ParamKind, ProofMap, RegionPerm, ReturnDecl, VerificationCertificate, MAX_CTX_FIELDS,
    POLICY_VERSION,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Read;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

/// 64-shard generational opaque handle table (`B5`): eliminates raw `Box::from_raw` double-free,
/// stale-pointer dereference, forged-pointer dereference, and concurrent-free-while-in-FastPool UAF.
/// Every minted handle ID is a monotonic non-zero multiple of 16 (`seq << 4`), so IDs are never
/// reused and cannot collide with NULL or misaligned sentinel pointers.
const HANDLE_SHARDS: usize = 64;

#[repr(align(64))]
struct HandleShard<T>(RwLock<HashMap<usize, Arc<T>>>);

pub(crate) struct HandleTable<T> {
    next_id: AtomicUsize,
    shards: [HandleShard<T>; HANDLE_SHARDS],
}

impl<T> HandleTable<T> {
    pub(crate) fn new() -> Self {
        Self {
            next_id: AtomicUsize::new(1),
            shards: std::array::from_fn(|_| HandleShard(RwLock::new(HashMap::new()))),
        }
    }

    #[inline]
    pub(crate) fn insert(&self, val: Arc<T>) -> usize {
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        assert!(
            seq != 0 && (seq >> (usize::BITS - 4)) == 0,
            "kproof FFI handle table ID space exhausted"
        );
        let key = seq << 4;
        let shard = seq & (HANDLE_SHARDS - 1);
        self.shards[shard]
            .0
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, val);
        key
    }

    #[inline]
    pub(crate) fn get(&self, key: usize) -> Option<Arc<T>> {
        if key == 0 || (key & 0xF) != 0 {
            return None;
        }
        let shard = (key >> 4) & (HANDLE_SHARDS - 1);
        self.shards[shard]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    }

    #[inline]
    pub(crate) fn remove(&self, key: usize) -> Option<Arc<T>> {
        if key == 0 || (key & 0xF) != 0 {
            return None;
        }
        let shard = (key >> 4) & (HANDLE_SHARDS - 1);
        self.shards[shard]
            .0
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key)
    }
}

static REG_HANDLES: OnceLock<HandleTable<KproofRegistry>> = OnceLock::new();
static KERN_HANDLES: OnceLock<HandleTable<PreparedCtxKernel>> = OnceLock::new();

#[inline]
pub(crate) fn reg_handles() -> &'static HandleTable<KproofRegistry> {
    REG_HANDLES.get_or_init(HandleTable::new)
}

#[inline]
pub(crate) fn kern_handles() -> &'static HandleTable<PreparedCtxKernel> {
    KERN_HANDLES.get_or_init(HandleTable::new)
}

#[inline]
pub(crate) fn lookup_registry(reg: *const KproofRegistry) -> Option<Arc<KproofRegistry>> {
    reg_handles().get(reg as usize)
}

#[inline]
pub(crate) fn lookup_kernel(handle: *const KproofKernelHandle) -> Option<Arc<PreparedCtxKernel>> {
    kern_handles().get(handle as usize)
}

#[inline]
pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
pub(crate) fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd_u64(a, b);
    (a / g).checked_mul(b)
}

/// Opaque direct handle to a verified, immutable `ContextStruct` kernel (`Send + Sync`, zero lock/lookup per call!).
pub struct KproofKernelHandle(#[allow(dead_code)] usize);

pub(crate) struct LazyPerfAuditInput {
    pub(crate) code: Vec<u8>,
    pub(crate) proof_map: ProofMap,
    pub(crate) smap: Option<SourceMap>,
}

/// Atomic, immutable registry snapshot combining verified machine code, contract, prepared handle,
/// lazy static performance audit, cached typed handles, and lazy exportable `.kbin` bundle.
pub(crate) struct RegisteredEntry {
    pub(crate) kernel: Arc<VerifiedKernel>,
    pub(crate) prepared: Option<Arc<PreparedCtxKernel>>,
    pub(crate) perf_audit_input: Option<LazyPerfAuditInput>,
    pub(crate) perf_audit_cache: OnceLock<PerfAuditReport>,
    pub(crate) bundle_cache: OnceLock<KproofBundle>,
    pub(crate) bundle_sdk_meta: Option<SdkMeta>,
    pub(crate) kasm_text: Option<String>,
    pub(crate) dsl_meta: Option<KernelDslMetadata>,
    pub(crate) sum_u32: OnceLock<Result<SumU32Handle, String>>,
    pub(crate) dot_f32: OnceLock<Result<DotF32Handle, String>>,
    pub(crate) aabb_compact: OnceLock<Result<AabbCompactHandle, String>>,
    pub(crate) cloth_water: OnceLock<Result<ClothWaterHandle, String>>,
}

impl RegisteredEntry {
    pub(crate) fn new(
        kernel: Arc<VerifiedKernel>,
        perf_audit_input: Option<LazyPerfAuditInput>,
        bundle: Option<KproofBundle>,
        kasm_text: Option<String>,
    ) -> Self {
        Self::with_dsl_meta(kernel, perf_audit_input, bundle, None, kasm_text, None)
    }

    pub(crate) fn with_dsl_meta(
        kernel: Arc<VerifiedKernel>,
        perf_audit_input: Option<LazyPerfAuditInput>,
        bundle: Option<KproofBundle>,
        bundle_sdk_meta: Option<SdkMeta>,
        kasm_text: Option<String>,
        dsl_meta: Option<KernelDslMetadata>,
    ) -> Self {
        let code_bytes = perf_audit_input.as_ref().map(|p| p.code.len()).unwrap_or(0);
        let perf_audit_cache = OnceLock::new();
        let max_loop_depth = if let Some(ref inp) = perf_audit_input {
            let report = analyze_kernel(
                &inp.code,
                kernel.contract(),
                &inp.proof_map,
                inp.smap.as_ref(),
            );
            let depth = report.max_loop_depth;
            let _ = perf_audit_cache.set(report);
            depth
        } else {
            kernel.certificate().loop_count as usize
        };
        let (raw_work_terms, trusted_work_terms) = if let Some(ref dm) = dsl_meta {
            (Some(dm.work_terms.as_slice()), true)
        } else if let Some(ref bm) = bundle_sdk_meta {
            (Some(bm.work_terms.as_slice()), false)
        } else if let Some(ref b) = bundle {
            (b.sdk_meta.as_ref().map(|m| m.work_terms.as_slice()), false)
        } else {
            (None, false)
        };
        let prepared = GenericCtxHandle::new(Arc::clone(&kernel), kernel.contract())
            .ok()
            .and_then(|h| {
                PreparedCtxKernel::build(
                    Arc::clone(&kernel),
                    h,
                    kernel.contract().clone(),
                    code_bytes,
                    raw_work_terms,
                    trusted_work_terms,
                    max_loop_depth,
                )
                .ok()
            })
            .map(Arc::new);
        let bundle_cache = OnceLock::new();
        if let Some(b) = bundle {
            let _ = bundle_cache.set(b);
        }
        Self {
            kernel,
            prepared,
            perf_audit_input,
            perf_audit_cache,
            bundle_cache,
            bundle_sdk_meta,
            kasm_text,
            dsl_meta,
            sum_u32: OnceLock::new(),
            dot_f32: OnceLock::new(),
            aabb_compact: OnceLock::new(),
            cloth_water: OnceLock::new(),
        }
    }

    pub(crate) fn export_bundle(&self) -> Option<&KproofBundle> {
        if let Some(b) = self.bundle_cache.get() {
            return Some(b);
        }
        let inp = self.perf_audit_input.as_ref()?;
        Some(self.bundle_cache.get_or_init(|| {
            let sdk_meta = self.bundle_sdk_meta.clone();
            let sdk_meta_sha256 = sdk_meta.as_ref().and_then(compute_sdk_meta_sha256);
            KproofBundle {
                format_version: KPROOF_BUNDLE_FORMAT_VERSION,
                policy_version: POLICY_VERSION.to_string(),
                certificate: self.kernel.certificate().clone(),
                artifact: CandidateArtifact::from_bytes(
                    self.kernel.contract().clone(),
                    &inp.code,
                    inp.proof_map.clone(),
                ),
                sdk_meta,
                sdk_meta_sha256,
            }
        }))
    }

    pub(crate) fn perf_audit(&self) -> Option<&PerfAuditReport> {
        let inp = self.perf_audit_input.as_ref()?;
        Some(self.perf_audit_cache.get_or_init(|| {
            analyze_kernel(
                &inp.code,
                self.kernel.contract(),
                &inp.proof_map,
                inp.smap.as_ref(),
            )
        }))
    }

    pub(crate) fn sum_u32_handle(&self) -> Result<&SumU32Handle, &str> {
        self.sum_u32
            .get_or_init(|| {
                SumU32Handle::new(Arc::clone(&self.kernel), self.kernel.contract())
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|s| s.as_str())
    }

    pub(crate) fn dot_f32_handle(&self) -> Result<&DotF32Handle, &str> {
        self.dot_f32
            .get_or_init(|| {
                DotF32Handle::new(Arc::clone(&self.kernel), self.kernel.contract())
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|s| s.as_str())
    }

    pub(crate) fn aabb_compact_handle(&self) -> Result<&AabbCompactHandle, &str> {
        self.aabb_compact
            .get_or_init(|| {
                AabbCompactHandle::new(Arc::clone(&self.kernel), self.kernel.contract())
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|s| s.as_str())
    }

    pub(crate) fn cloth_water_handle(&self) -> Result<&ClothWaterHandle, &str> {
        self.cloth_water
            .get_or_init(|| {
                ClothWaterHandle::new(Arc::clone(&self.kernel), self.kernel.contract())
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|s| s.as_str())
    }
}

/// Opaque handle holding an atomic thread-safe map of verified kernels and CPU tier override.
pub struct KproofRegistry {
    pub(crate) entries: RwLock<HashMap<String, Arc<RegisteredEntry>>>,
    pub(crate) tier_override: RwLock<CpuTierOverride>,
}

impl KproofRegistry {
    pub(crate) fn tier(&self) -> CpuTierOverride {
        *self.tier_override.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn get_entry(&self, key: &str) -> Option<Arc<RegisteredEntry>> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    pub(crate) fn insert_entry(&self, key: String, entry: RegisteredEntry) {
        self.insert_arc_entry(key, Arc::new(entry));
    }

    pub(crate) fn insert_arc_entry(&self, key: String, entry: Arc<RegisteredEntry>) {
        self.entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, entry);
    }
}
