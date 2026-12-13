//! Drop-in, zero-copy, thread-safe in-memory runtime for calling statically verified native kernels
//! from any safe Rust application (game engines, dedicated servers, databases, codecs, etc.).
//!
//! All machine code is independently verified by `kproof-verify` before W^X loading, CPU-dispatched
//! once at registration time (`AVX-512 -> AVX2 -> Scalar`), kept hot in RAM (<0.1 µs lookup),
//! and invoked directly on caller Rust slices after checking contract preconditions.

#![deny(missing_docs)]

pub mod ctx;
pub mod perf_audit;
pub mod slab;
pub mod stats;
pub use ctx::{
    CachedKernel, FastCtx, GenericCtxCall, GenericCtxHandle, MAX_FAST_CTX_BYTES,
    MAX_GENERIC_CTX_BYTES,
};
pub use kproof_exec::ScopedFlushDenormals;
pub use perf_audit::{analyze_kernel, PerfAuditReport};
pub use slab::{AlignedBuf, AoSoa16, PodElem, QuadGatherMap, SoaVec3, StaggeredSoa};
pub use stats::{KernelStats, StatsSnapshot, StatsTable};

use kproof_encode::{
    encode_kasm, encode_kasm_text_with_map, encode_portable_kasm, KasmModule,
};
use kproof_exec::{
    call_1, call_1_f32, call_2, call_3, call_3_f32, AabbBatchCtx, AabbCompactCtx, ClothHingeCtx,
    ClothWaterCtx, DispatchError, FusedStepAabbCtx, GatherMaskCtx, KernelDispatcher,
    VerifiedKernel,
};
use kproof_spec::{
    sha256_json, Abi, Contract, CpuTierOverride, CtxField, CtxFieldKind, ParamKind, ProofMap,
    RegionDecl, RegionPerm, ReturnDecl, VerificationCertificate,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Errors returned by `kproof-runtime` during registration or contract precondition validation.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// Failed to encode a KASM or portable KASM module.
    #[error("encode error: {0}")]
    Encode(String),
    /// Verification or CPU dispatch failed.
    #[error("dispatch/verification error: {0}")]
    Dispatch(#[from] DispatchError),
    /// Caller-supplied slices violated the verified kernel's contract preconditions.
    #[error("contract precondition violated: {0}")]
    Precondition(String),
    /// Requested kernel key was not found in the in-memory registry.
    #[error("kernel '{0}' not registered")]
    NotFound(String),
}

/// Thread-safe in-memory registry holding verified, immutable, W^X executable kernels.
///
/// Handles cloned from `RuntimeRegistry` wrap `Arc<VerifiedKernel>` (immutable W^X memory with its
/// embedded verified [`Contract`]), so multi-core callers can safely split slices across standard
/// `std::thread::scope` or Rayon worker threads with zero locks on the hot path.
#[derive(Default)]
pub struct RuntimeRegistry {
    kernels: RwLock<HashMap<String, (Arc<VerifiedKernel>, Option<String>)>>,
    tier_override: RwLock<CpuTierOverride>,
    register_lock: Mutex<()>,
}

impl RuntimeRegistry {
    /// Access the shared process-wide [`RuntimeRegistry`] singleton so independent subsystems
    /// share verified 4 KB executable pages (`Arc<VerifiedKernel>`) and CPU-tier settings.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<RuntimeRegistry> = OnceLock::new();
        GLOBAL.get_or_init(RuntimeRegistry::new)
    }

    /// Access the shared process-wide [`StatsTable`] for unified multi-subsystem profiling.
    pub fn global_stats() -> &'static StatsTable {
        static STATS: OnceLock<StatsTable> = OnceLock::new();
        STATS.get_or_init(StatsTable::new)
    }

    /// Create a new empty in-memory kernel registry using live host CPU auto-dispatch.
    pub fn new() -> Self {
        Self {
            kernels: RwLock::new(HashMap::new()),
            tier_override: RwLock::new(CpuTierOverride::Auto),
            register_lock: Mutex::new(()),
        }
    }

    /// Create a registry capped at `tier` (e.g., force `Avx2` or `Scalar` fallback on an AVX-512 host).
    pub fn with_tier_override(tier: CpuTierOverride) -> Self {
        Self {
            kernels: RwLock::new(HashMap::new()),
            tier_override: RwLock::new(tier),
            register_lock: Mutex::new(()),
        }
    }

    /// Update the active CPU tier override used by subsequent `register_*` calls.
    pub fn set_tier_override(&self, tier: CpuTierOverride) {
        *self
            .tier_override
            .write()
            .unwrap_or_else(|e| e.into_inner()) = tier;
    }

    /// Inspect the active CPU tier override.
    pub fn tier_override(&self) -> CpuTierOverride {
        *self
            .tier_override
            .read()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn insert_variant(
        &self,
        key: String,
        variants: &[(&[u8], &Contract, &ProofMap)],
        source_digest: Option<String>,
    ) -> Result<Arc<VerifiedKernel>, RuntimeError> {
        let tier = self.tier_override();
        let best = KernelDispatcher::select_best_with_override(variants, tier)?;
        let arc = Arc::new(best);
        let mut map = self.kernels.write().unwrap_or_else(|e| e.into_inner());
        map.insert(key, (Arc::clone(&arc), source_digest));
        Ok(arc)
    }

    /// Verify all candidate raw-byte variants, select the highest-tier host-supported variant
    /// (respecting `tier_override`), load it into immutable W^X memory, and store it hot in RAM.
    pub fn register_variants(
        &self,
        key: impl Into<String>,
        variants: &[(&[u8], &Contract, &ProofMap)],
    ) -> Result<Arc<VerifiedKernel>, RuntimeError> {
        self.insert_variant(key.into(), variants, None)
    }

    /// Encode, verify, CPU-dispatch, and register a set of KASM modules under `key`.
    pub fn register_kasm_variants(
        &self,
        key: impl Into<String>,
        modules: &[&KasmModule],
    ) -> Result<Arc<VerifiedKernel>, RuntimeError> {
        let mut encoded = Vec::with_capacity(modules.len());
        for m in modules {
            let (bytes, proof) =
                encode_kasm(m).map_err(|e| RuntimeError::Encode(e.to_string()))?;
            encoded.push((bytes, &m.contract, proof));
        }
        let refs: Vec<(&[u8], &Contract, &ProofMap)> = encoded
            .iter()
            .map(|(b, c, p)| (b.as_slice(), *c, p))
            .collect();
        self.register_variants(key, &refs)
    }

    /// Parse compact `.kasm` text sources for `Abi::host_native()`, verify, dispatch, and register under `key`.
    /// On verification failure, returns an error enriched with `.kasm` source line numbers.
    pub fn register_kasm_text_variants(
        &self,
        key: impl Into<String>,
        kasm_texts: &[&str],
    ) -> Result<(Arc<VerifiedKernel>, Contract), RuntimeError> {
        let abi = Abi::host_native();
        let mut encoded = Vec::with_capacity(kasm_texts.len());
        let mut smaps = Vec::with_capacity(kasm_texts.len());
        for src in kasm_texts {
            let (module, bytes, proof, smap) =
                encode_kasm_text_with_map(src, abi).map_err(RuntimeError::Encode)?;
            encoded.push((bytes, module.contract, proof));
            smaps.push(smap);
        }
        let refs: Vec<(&[u8], &Contract, &ProofMap)> = encoded
            .iter()
            .map(|(b, c, p)| (b.as_slice(), c, p))
            .collect();
        let tier = self.tier_override();
        let src_digest = sha256_json(&(kasm_texts, format!("{tier:?}")));
        let best = match self.insert_variant(key.into(), &refs, Some(src_digest)) {
            Ok(v) => v,
            Err(RuntimeError::Dispatch(kproof_exec::DispatchError::Verify(diag)))
                if encoded.len() == 1 =>
            {
                return Err(RuntimeError::Encode(format!(
                    "verification failed:\n{}",
                    smaps[0].format_diagnostic(&diag)
                )));
            }
            Err(e) => return Err(e),
        };
        let matched_contract = best.contract().clone();
        Ok((best, matched_contract))
    }

    /// Return an already-registered verified kernel + contract for `key` (sharing the exact same
    /// 4 KB `WxCodePage`), or verify, dispatch, and register it once if absent.
    ///
    /// Fails closed if `key` is already registered with different `.kasm` sources so callers
    /// cannot silently invoke the wrong verified kernel under a collided key.
    pub fn get_or_register_kasm_text_variants(
        &self,
        key: &str,
        kasm_texts: &[&str],
    ) -> Result<(Arc<VerifiedKernel>, Contract), RuntimeError> {
        let tier = self.tier_override();
        let src_digest = sha256_json(&(kasm_texts, format!("{tier:?}")));
        {
            let map = self.kernels.read().unwrap_or_else(|e| e.into_inner());
            if let Some((k, existing_digest)) = map.get(key) {
                if existing_digest.as_deref() == Some(src_digest.as_str()) {
                    return Ok((Arc::clone(k), k.contract().clone()));
                }
                return Err(RuntimeError::Precondition(format!(
                    "kernel key '{key}' is already registered with different source (refusing silent reuse)"
                )));
            }
        }
        // Double-checked locking avoids duplicate concurrent W^X allocation on first call.
        let _reg_guard = self.register_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let map = self.kernels.read().unwrap_or_else(|e| e.into_inner());
            if let Some((k, existing_digest)) = map.get(key) {
                if existing_digest.as_deref() == Some(src_digest.as_str()) {
                    return Ok((Arc::clone(k), k.contract().clone()));
                }
                return Err(RuntimeError::Precondition(format!(
                    "kernel key '{key}' is already registered with different source (refusing silent reuse)"
                )));
            }
        }
        self.register_kasm_text_variants(key, kasm_texts)
    }

    /// Lower, encode, verify, CPU-dispatch, and register ABI-neutral portable KASM JSON sources
    /// for the current host ABI (`Abi::host_native()`).
    pub fn register_portable_variants(
        &self,
        key: impl Into<String>,
        portable_jsons: &[&str],
    ) -> Result<Arc<VerifiedKernel>, RuntimeError> {
        let abi = Abi::host_native();
        let mut encoded = Vec::with_capacity(portable_jsons.len());
        for src in portable_jsons {
            let (module, bytes, proof) =
                encode_portable_kasm(src, abi).map_err(RuntimeError::Encode)?;
            encoded.push((bytes, module.contract, proof));
        }
        let refs: Vec<(&[u8], &Contract, &ProofMap)> = encoded
            .iter()
            .map(|(b, c, p)| (b.as_slice(), c, p))
            .collect();
        self.register_variants(key, &refs)
    }

    /// Sub-microsecond in-memory lookup of an already-verified executable kernel.
    pub fn get(&self, key: &str) -> Option<Arc<VerifiedKernel>> {
        let map = self.kernels.read().unwrap_or_else(|e| e.into_inner());
        map.get(key).map(|(k, _)| Arc::clone(k))
    }

    /// Number of verified kernels currently resident in memory.
    pub fn len(&self) -> usize {
        self.kernels.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Returns `true` if no kernels are registered yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Summary returned by [`diff_f32_slices`] comparing a SIMD kernel's output against a scalar reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliceDiff {
    /// Maximum absolute error across all elements.
    pub max_abs: f32,
    /// Maximum relative error `|got - want| / max(|want|, 1e-12)`.
    pub max_rel: f32,
    /// Index of the worst absolute-error lane.
    pub worst_idx: usize,
    /// Observed value at `worst_idx`.
    pub worst_got: f32,
    /// Reference value at `worst_idx`.
    pub worst_want: f32,
}

/// Compute element-wise max absolute/relative error between `got` and `want` (for differential kernel tests).
pub fn diff_f32_slices(got: &[f32], want: &[f32]) -> Result<SliceDiff, RuntimeError> {
    if got.len() != want.len() {
        return Err(RuntimeError::Precondition(format!(
            "diff_f32_slices length mismatch: got {} vs want {}",
            got.len(),
            want.len()
        )));
    }
    let mut diff = SliceDiff {
        max_abs: 0.0,
        max_rel: 0.0,
        worst_idx: 0,
        worst_got: 0.0,
        worst_want: 0.0,
    };
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(RuntimeError::Precondition(format!(
                "non-finite value at lane {i}: got={g}, want={w}"
            )));
        }
        let abs64 = ((g as f64) - (w as f64)).abs();
        let rel64 = abs64 / (w as f64).abs().max(1e-12);
        let abs = abs64.min(f32::MAX as f64) as f32;
        let rel = rel64.min(f32::MAX as f64) as f32;
        if abs > diff.max_abs || (i == 0 && diff.max_abs == 0.0) {
            diff.max_abs = abs;
            diff.worst_idx = i;
            diff.worst_got = g;
            diff.worst_want = w;
        }
        if rel > diff.max_rel {
            diff.max_rel = rel;
        }
    }
    Ok(diff)
}

/// Assert every lane of `got` matches `want` within `|got - want| <= abs_tol + rel_tol * |want|`.
pub fn assert_f32_close(
    label: &str,
    got: &[f32],
    want: &[f32],
    abs_tol: f32,
    rel_tol: f32,
) -> Result<SliceDiff, RuntimeError> {
    if !abs_tol.is_finite() || abs_tol < 0.0 || !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err(RuntimeError::Precondition(format!(
            "{label}: invalid tolerance abs_tol={abs_tol} rel_tol={rel_tol} (must be finite and >= 0)"
        )));
    }
    let diff = diff_f32_slices(got, want)?;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let err = ((g as f64) - (w as f64)).abs();
        let lim = (abs_tol as f64) + (rel_tol as f64) * (w as f64).abs();
        if !(err <= lim) {
            return Err(RuntimeError::Precondition(format!(
                "{label} lane {i} mismatch: got={g} want={w} (err={err:.3e} > tol={lim:.3e})"
            )));
        }
    }
    Ok(diff)
}

fn verify_kernel_contract(
    handle_name: &str,
    kernel: &VerifiedKernel,
    contract: &Contract,
) -> Result<(), RuntimeError> {
    contract.validate().map_err(|d| {
        RuntimeError::Precondition(format!("{handle_name}: invalid contract: {d}"))
    })?;
    let got_sha = sha256_json(contract);
    if got_sha != kernel.certificate().contract_sha256 {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: contract hash mismatch (got {got_sha}, kernel verified against {})",
            kernel.certificate().contract_sha256
        )));
    }
    if contract.abi != kernel.abi() {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: ABI mismatch (contract {:?} != kernel {:?})",
            contract.abi,
            kernel.abi()
        )));
    }
    Ok(())
}

fn require_scalar_param(
    handle_name: &str,
    contract: &Contract,
    idx: usize,
) -> Result<(String, u64, u64), RuntimeError> {
    let p = contract.params.get(idx).ok_or_else(|| {
        RuntimeError::Precondition(format!("{handle_name}: missing scalar param at index {idx}"))
    })?;
    let ParamKind::Scalar {
        bits: 64,
        min_u64,
        max_u64,
    } = p.kind
    else {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: param {idx} ('{}') must be 64-bit Scalar",
            p.name
        )));
    };
    Ok((p.name.clone(), min_u64, max_u64))
}

fn require_ptr_param<'a>(
    handle_name: &str,
    contract: &'a Contract,
    idx: usize,
    perm: RegionPerm,
    elem_size: u64,
    len_param: &str,
) -> Result<&'a RegionDecl, RuntimeError> {
    let p = contract.params.get(idx).ok_or_else(|| {
        RuntimeError::Precondition(format!("{handle_name}: missing ptr param at index {idx}"))
    })?;
    let ParamKind::Ptr { region } = &p.kind else {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: param {idx} ('{}') must be Ptr",
            p.name
        )));
    };
    let r = contract.region(region).ok_or_else(|| {
        RuntimeError::Precondition(format!(
            "{handle_name}: param {idx} references unknown region '{region}'"
        ))
    })?;
    if r.perm != perm || r.elem_size != elem_size || r.len_param != len_param {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: region '{}' mismatch (got perm={:?} elem={} len={}, expected perm={perm:?} elem={elem_size} len={len_param})",
            r.id, r.perm, r.elem_size, r.len_param
        )));
    }
    Ok(r)
}

fn regions_disjoint(a: &RegionDecl, b: &RegionDecl) -> bool {
    a.disjoint_from.iter().any(|x| x == &b.id) || b.disjoint_from.iter().any(|x| x == &a.id)
}

fn check_align(label: &str, ptr: usize, align: u64) -> Result<(), RuntimeError> {
    if align > 1 && (ptr % align as usize) != 0 {
        return Err(RuntimeError::Precondition(format!(
            "{label} pointer 0x{ptr:x} violates verified contract alignment {align}B"
        )));
    }
    Ok(())
}

fn check_non_overlap(
    label_a: &str,
    a_ptr: usize,
    a_bytes: usize,
    label_b: &str,
    b_ptr: usize,
    b_bytes: usize,
) -> Result<(), RuntimeError> {
    if a_bytes == 0 || b_bytes == 0 {
        return Ok(());
    }
    let a0 = a_ptr as u128;
    let b0 = b_ptr as u128;
    let a1 = a0 + (a_bytes as u128);
    let b1 = b0 + (b_bytes as u128);
    if a0 < b1 && b0 < a1 {
        return Err(RuntimeError::Precondition(format!(
            "disjoint regions '{label_a}' and '{label_b}' overlap in memory"
        )));
    }
    Ok(())
}

fn get_ctx_fields<'a>(
    handle_name: &str,
    contract: &'a Contract,
    expected_count: usize,
) -> Result<&'a [CtxField], RuntimeError> {
    if contract.params.len() != 1 {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: expected 1 ContextStruct param, found {}",
            contract.params.len()
        )));
    }
    let ParamKind::ContextStruct { fields } = &contract.params[0].kind else {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: param 0 must be a ContextStruct"
        )));
    };
    if fields.len() != expected_count {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: expected {expected_count} ContextStruct fields, found {}",
            fields.len()
        )));
    }
    Ok(fields)
}

fn require_ctx_ptr<'a>(
    handle_name: &str,
    contract: &'a Contract,
    fields: &[CtxField],
    offset: u64,
    perm: RegionPerm,
    elem_size: u64,
    len_param: &str,
) -> Result<&'a RegionDecl, RuntimeError> {
    let f = fields.iter().find(|f| f.offset == offset).ok_or_else(|| {
        RuntimeError::Precondition(format!(
            "{handle_name}: missing ContextStruct ptr field at offset +{offset}"
        ))
    })?;
    let CtxFieldKind::Ptr { region } = &f.kind else {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: field '{}' at +{offset} must be Ptr",
            f.name
        )));
    };
    let r = contract.region(region).ok_or_else(|| {
        RuntimeError::Precondition(format!(
            "{handle_name}: field '{}' at +{offset} references unknown region '{region}'",
            f.name
        ))
    })?;
    if r.perm != perm || r.elem_size != elem_size || r.len_param != len_param {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: field '{}' (+{offset}) region '{}' mismatch (got perm={:?} elem={} len={}, expected perm={perm:?} elem={elem_size} len={len_param})",
            f.name, r.id, r.perm, r.elem_size, r.len_param
        )));
    }
    Ok(r)
}

fn require_ctx_scalar(
    handle_name: &str,
    fields: &[CtxField],
    offset: u64,
) -> Result<(String, u64, u64), RuntimeError> {
    let f = fields.iter().find(|f| f.offset == offset).ok_or_else(|| {
        RuntimeError::Precondition(format!(
            "{handle_name}: missing ContextStruct Scalar64 field at offset +{offset}"
        ))
    })?;
    let CtxFieldKind::Scalar64 { min_u64, max_u64 } = f.kind else {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: field '{}' at +{offset} must be Scalar64",
            f.name
        )));
    };
    Ok((f.name.clone(), min_u64, max_u64))
}

fn require_ctx_f32(handle_name: &str, fields: &[CtxField], offset: u64) -> Result<(), RuntimeError> {
    let f = fields.iter().find(|f| f.offset == offset).ok_or_else(|| {
        RuntimeError::Precondition(format!(
            "{handle_name}: missing ContextStruct F32 field at offset +{offset}"
        ))
    })?;
    if !matches!(f.kind, CtxFieldKind::F32) {
        return Err(RuntimeError::Precondition(format!(
            "{handle_name}: field '{}' at +{offset} must be F32",
            f.name
        )));
    }
    Ok(())
}

fn collect_ro_disjoint_pairs(regions: &[&RegionDecl]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for i in 0..regions.len() {
        for j in (i + 1)..regions.len() {
            if regions_disjoint(regions[i], regions[j]) {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

fn scalar_ret_mask(handle_name: &str, ret: &ReturnDecl) -> Result<u64, RuntimeError> {
    match *ret {
        ReturnDecl::Scalar { bits } => Ok(if bits >= 64 {
            u64::MAX
        } else if bits == 0 {
            0
        } else {
            (1u64 << bits) - 1
        }),
        _ => Err(RuntimeError::Precondition(format!(
            "{handle_name} contract must return a scalar integer"
        ))),
    }
}

/// Safe, zero-copy handle for verified `sum_u32(&[u32]) -> u64` kernels.
pub struct SumU32Handle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    align_bytes: u64,
    ret_mask: u64,
}

impl SumU32Handle {
    /// Wrap a verified `sum_u32` kernel after verifying its exact contract hash, ABI, and schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("SumU32Handle", &kernel, contract)?;
        if contract.params.len() != 2 {
            return Err(RuntimeError::Precondition(
                "sum_u32 contract must have 2 parameters (ptr, len)".into(),
            ));
        }
        let ret_mask = scalar_ret_mask("SumU32Handle", &contract.returns)?;
        let (len_name, min_len, max_len) = require_scalar_param("SumU32Handle", contract, 1)?;
        let reg = require_ptr_param("SumU32Handle", contract, 0, RegionPerm::ReadOnly, 4, &len_name)?;
        Ok(Self {
            kernel,
            min_len,
            max_len,
            align_bytes: reg.align_bytes,
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate of the active dispatched kernel variant.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Execute directly on `data` with zero copies after checking contract bounds & alignment.
    #[inline]
    pub fn sum(&self, data: &[u32]) -> Result<u64, RuntimeError> {
        let len = data.len() as u64;
        if len < self.min_len || len > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "slice length {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let ptr = data.as_ptr() as usize;
        if len > 0 {
            check_align("data", ptr, self.align_bytes)?;
        }
        Ok(unsafe {
            call_2(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                ptr as u64,
                len,
            )
        } & self.ret_mask)
    }
}

/// Safe, zero-copy handle for verified `dot_f32(&[f32], &[f32]) -> f32` kernels.
pub struct DotF32Handle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    align_a: u64,
    align_b: u64,
    disjoint_ab: bool,
}

impl DotF32Handle {
    /// Wrap a verified `dot_f32` kernel after verifying its exact contract hash, ABI, and schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("DotF32Handle", &kernel, contract)?;
        if contract.params.len() != 3 {
            return Err(RuntimeError::Precondition(
                "dot_f32 contract must have 3 parameters (a, b, len)".into(),
            ));
        }
        if contract.returns != ReturnDecl::Float32 {
            return Err(RuntimeError::Precondition(
                "dot_f32 contract must return Float32".into(),
            ));
        }
        let (len_name, min_len, max_len) = require_scalar_param("DotF32Handle", contract, 2)?;
        let ra = require_ptr_param("DotF32Handle", contract, 0, RegionPerm::ReadOnly, 4, &len_name)?;
        let rb = require_ptr_param("DotF32Handle", contract, 1, RegionPerm::ReadOnly, 4, &len_name)?;
        Ok(Self {
            kernel,
            min_len,
            max_len,
            align_a: ra.align_bytes,
            align_b: rb.align_bytes,
            disjoint_ab: regions_disjoint(ra, rb),
        })
    }

    /// Inspect the TCB verification certificate of the active dispatched kernel variant.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Execute directly on equal-length slices `a` and `b` with zero copies.
    #[inline]
    pub fn dot(&self, a: &[f32], b: &[f32]) -> Result<f32, RuntimeError> {
        if a.len() != b.len() {
            return Err(RuntimeError::Precondition(format!(
                "dot_f32 slice length mismatch: a.len()={} != b.len()={}",
                a.len(),
                b.len()
            )));
        }
        let len = a.len() as u64;
        if len < self.min_len || len > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "slice length {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let pa = a.as_ptr() as usize;
        let pb = b.as_ptr() as usize;
        if len > 0 {
            check_align("a", pa, self.align_a)?;
            check_align("b", pb, self.align_b)?;
        }
        if self.disjoint_ab {
            let bytes = a.len().saturating_mul(4);
            check_non_overlap("a", pa, bytes, "b", pb, bytes)?;
        }
        Ok(unsafe {
            call_3_f32(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                pa as u64,
                pb as u64,
                len,
            )
        })
    }
}

/// Safe, zero-copy handle for verified 3D SoA AABB overlap kernels (`ContextStruct` ABI).
pub struct AabbOverlapHandle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    ro_aligns: [u64; 6],
    hits_align: u64,
    ro_disjoint: Vec<(usize, usize)>,
    ret_mask: u64,
}

impl AabbOverlapHandle {
    /// Wrap a verified `aabb_overlap` kernel after verifying its exact `AabbBatchCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("AabbOverlapHandle", &kernel, contract)?;
        let ret_mask = scalar_ret_mask("AabbOverlapHandle", &contract.returns)?;
        let fields = get_ctx_fields("AabbOverlapHandle", contract, 14)?;
        let (len_name, min_len, max_len) = require_ctx_scalar("AabbOverlapHandle", fields, 56)?;
        let r0 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 0, RegionPerm::ReadOnly, 4, &len_name)?;
        let r1 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 8, RegionPerm::ReadOnly, 4, &len_name)?;
        let r2 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 16, RegionPerm::ReadOnly, 4, &len_name)?;
        let r3 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 24, RegionPerm::ReadOnly, 4, &len_name)?;
        let r4 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 32, RegionPerm::ReadOnly, 4, &len_name)?;
        let r5 = require_ctx_ptr("AabbOverlapHandle", contract, fields, 40, RegionPerm::ReadOnly, 4, &len_name)?;
        let rh = require_ctx_ptr("AabbOverlapHandle", contract, fields, 48, RegionPerm::ReadWrite, 1, &len_name)?;
        for off in [64u64, 68, 72, 76, 80, 84] {
            require_ctx_f32("AabbOverlapHandle", fields, off)?;
        }
        let ro_regs = [r0, r1, r2, r3, r4, r5];
        Ok(Self {
            kernel,
            min_len,
            max_len,
            ro_aligns: [
                r0.align_bytes,
                r1.align_bytes,
                r2.align_bytes,
                r3.align_bytes,
                r4.align_bytes,
                r5.align_bytes,
            ],
            hits_align: rh.align_bytes,
            ro_disjoint: collect_ro_disjoint_pairs(&ro_regs),
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate of the active dispatched kernel variant.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Check `N` 3D AABBs against `query = [min_x, min_y, min_z, max_x, max_y, max_z]`,
    /// writing `0`/`1` into `out_hits` and returning total hit count—zero copies!
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn overlap_3d(
        &self,
        min_x: &[f32],
        min_y: &[f32],
        min_z: &[f32],
        max_x: &[f32],
        max_y: &[f32],
        max_z: &[f32],
        out_hits: &mut [u8],
        query: [f32; 6],
    ) -> Result<u64, RuntimeError> {
        let len = min_x.len();
        if min_y.len() != len
            || min_z.len() != len
            || max_x.len() != len
            || max_y.len() != len
            || max_z.len() != len
            || out_hits.len() != len
        {
            return Err(RuntimeError::Precondition(
                "all 6 AABB coordinate slices and out_hits must have identical length".into(),
            ));
        }
        if (len as u64) < self.min_len || (len as u64) > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "entity count {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let ro_ptrs = [
            min_x.as_ptr() as usize,
            min_y.as_ptr() as usize,
            min_z.as_ptr() as usize,
            max_x.as_ptr() as usize,
            max_y.as_ptr() as usize,
            max_z.as_ptr() as usize,
        ];
        if len > 0 {
            for i in 0..6 {
                check_align("aabb_ro", ro_ptrs[i], self.ro_aligns[i])?;
            }
            check_align("out_hits", out_hits.as_mut_ptr() as usize, self.hits_align)?;
        }
        if !self.ro_disjoint.is_empty() {
            let bytes = len.saturating_mul(4);
            for &(a, b) in &self.ro_disjoint {
                check_non_overlap("aabb_ro", ro_ptrs[a], bytes, "aabb_ro", ro_ptrs[b], bytes)?;
            }
        }
        let ctx = AabbBatchCtx {
            min_x: min_x.as_ptr(),
            min_y: min_y.as_ptr(),
            min_z: min_z.as_ptr(),
            max_x: max_x.as_ptr(),
            max_y: max_y.as_ptr(),
            max_z: max_z.as_ptr(),
            out_hits: out_hits.as_mut_ptr(),
            len: len as u64,
            q_min_x: query[0],
            q_min_y: query[1],
            q_min_z: query[2],
            q_max_x: query[3],
            q_max_y: query[4],
            q_max_z: query[5],
        };
        Ok(unsafe {
            call_1(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const AabbBatchCtx as u64,
            )
        } & self.ret_mask)
    }
}

/// Safe, zero-copy handle for fused single-pass AABB position-step + overlap kernels.
pub struct FusedStepAabbHandle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    rw_aligns: [u64; 6],
    ro_aligns: [u64; 3],
    hits_align: u64,
    ro_disjoint: Vec<(usize, usize)>,
    ret_mask: u64,
}

impl FusedStepAabbHandle {
    /// Wrap a verified `fused_step_aabb` kernel after verifying its exact `FusedStepAabbCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("FusedStepAabbHandle", &kernel, contract)?;
        let ret_mask = scalar_ret_mask("FusedStepAabbHandle", &contract.returns)?;
        let fields = get_ctx_fields("FusedStepAabbHandle", contract, 18)?;
        let (len_name, min_len, max_len) = require_ctx_scalar("FusedStepAabbHandle", fields, 80)?;
        let rw0 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 0, RegionPerm::ReadWrite, 4, &len_name)?;
        let rw1 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 8, RegionPerm::ReadWrite, 4, &len_name)?;
        let rw2 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 16, RegionPerm::ReadWrite, 4, &len_name)?;
        let rw3 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 24, RegionPerm::ReadWrite, 4, &len_name)?;
        let rw4 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 32, RegionPerm::ReadWrite, 4, &len_name)?;
        let rw5 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 40, RegionPerm::ReadWrite, 4, &len_name)?;
        let ro0 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 48, RegionPerm::ReadOnly, 4, &len_name)?;
        let ro1 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 56, RegionPerm::ReadOnly, 4, &len_name)?;
        let ro2 = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 64, RegionPerm::ReadOnly, 4, &len_name)?;
        let rh = require_ctx_ptr("FusedStepAabbHandle", contract, fields, 72, RegionPerm::ReadWrite, 1, &len_name)?;
        for off in [88u64, 92, 96, 100, 104, 108, 112] {
            require_ctx_f32("FusedStepAabbHandle", fields, off)?;
        }
        let ro_regs = [ro0, ro1, ro2];
        Ok(Self {
            kernel,
            min_len,
            max_len,
            rw_aligns: [
                rw0.align_bytes,
                rw1.align_bytes,
                rw2.align_bytes,
                rw3.align_bytes,
                rw4.align_bytes,
                rw5.align_bytes,
            ],
            ro_aligns: [ro0.align_bytes, ro1.align_bytes, ro2.align_bytes],
            hits_align: rh.align_bytes,
            ro_disjoint: collect_ro_disjoint_pairs(&ro_regs),
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Integrate `min/max += v * dt` in place AND compute 3D AABB overlaps in ONE memory pass.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_overlap_3d(
        &self,
        min_x: &mut [f32],
        min_y: &mut [f32],
        min_z: &mut [f32],
        max_x: &mut [f32],
        max_y: &mut [f32],
        max_z: &mut [f32],
        vx: &[f32],
        vy: &[f32],
        vz: &[f32],
        out_hits: &mut [u8],
        dt: f32,
        query: [f32; 6],
    ) -> Result<u64, RuntimeError> {
        let len = min_x.len();
        if min_y.len() != len
            || min_z.len() != len
            || max_x.len() != len
            || max_y.len() != len
            || max_z.len() != len
            || vx.len() != len
            || vy.len() != len
            || vz.len() != len
            || out_hits.len() != len
        {
            return Err(RuntimeError::Precondition(
                "all 9 SoA slices and out_hits must have identical length".into(),
            ));
        }
        if (len as u64) < self.min_len || (len as u64) > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "entity count {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let rw_ptrs = [
            min_x.as_mut_ptr() as usize,
            min_y.as_mut_ptr() as usize,
            min_z.as_mut_ptr() as usize,
            max_x.as_mut_ptr() as usize,
            max_y.as_mut_ptr() as usize,
            max_z.as_mut_ptr() as usize,
        ];
        let ro_ptrs = [vx.as_ptr() as usize, vy.as_ptr() as usize, vz.as_ptr() as usize];
        if len > 0 {
            for i in 0..6 {
                check_align("aabb_rw", rw_ptrs[i], self.rw_aligns[i])?;
            }
            for i in 0..3 {
                check_align("vel_ro", ro_ptrs[i], self.ro_aligns[i])?;
            }
            check_align("out_hits", out_hits.as_mut_ptr() as usize, self.hits_align)?;
        }
        if !self.ro_disjoint.is_empty() {
            let bytes = len.saturating_mul(4);
            for &(a, b) in &self.ro_disjoint {
                check_non_overlap("vel_ro", ro_ptrs[a], bytes, "vel_ro", ro_ptrs[b], bytes)?;
            }
        }
        let ctx = FusedStepAabbCtx {
            min_x: min_x.as_mut_ptr(),
            min_y: min_y.as_mut_ptr(),
            min_z: min_z.as_mut_ptr(),
            max_x: max_x.as_mut_ptr(),
            max_y: max_y.as_mut_ptr(),
            max_z: max_z.as_mut_ptr(),
            vx: vx.as_ptr(),
            vy: vy.as_ptr(),
            vz: vz.as_ptr(),
            out_hits: out_hits.as_mut_ptr(),
            len: len as u64,
            dt,
            q_min_x: query[0],
            q_min_y: query[1],
            q_min_z: query[2],
            q_max_x: query[3],
            q_max_y: query[4],
            q_max_z: query[5],
        };
        Ok(unsafe {
            call_1(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const FusedStepAabbCtx as u64,
            )
        } & self.ret_mask)
    }
}

/// Safe, zero-copy handle for verified AVX-512 `vpcompressd` 3D AABB stream compaction kernels.
pub struct AabbCompactHandle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    ro_aligns: [u64; 7],
    out_align: u64,
    ro_disjoint: Vec<(usize, usize)>,
    ret_mask: u64,
}

impl AabbCompactHandle {
    /// Wrap a verified `aabb_compact` kernel after verifying its exact `AabbCompactCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("AabbCompactHandle", &kernel, contract)?;
        let ret_mask = scalar_ret_mask("AabbCompactHandle", &contract.returns)?;
        let fields = get_ctx_fields("AabbCompactHandle", contract, 15)?;
        let (len_name, min_len, max_len) = require_ctx_scalar("AabbCompactHandle", fields, 64)?;
        let r0 = require_ctx_ptr("AabbCompactHandle", contract, fields, 0, RegionPerm::ReadOnly, 4, &len_name)?;
        let r1 = require_ctx_ptr("AabbCompactHandle", contract, fields, 8, RegionPerm::ReadOnly, 4, &len_name)?;
        let r2 = require_ctx_ptr("AabbCompactHandle", contract, fields, 16, RegionPerm::ReadOnly, 4, &len_name)?;
        let r3 = require_ctx_ptr("AabbCompactHandle", contract, fields, 24, RegionPerm::ReadOnly, 4, &len_name)?;
        let r4 = require_ctx_ptr("AabbCompactHandle", contract, fields, 32, RegionPerm::ReadOnly, 4, &len_name)?;
        let r5 = require_ctx_ptr("AabbCompactHandle", contract, fields, 40, RegionPerm::ReadOnly, 4, &len_name)?;
        let r6 = require_ctx_ptr("AabbCompactHandle", contract, fields, 48, RegionPerm::ReadOnly, 4, &len_name)?;
        let rout = require_ctx_ptr("AabbCompactHandle", contract, fields, 56, RegionPerm::ReadWrite, 4, &len_name)?;
        for off in [72u64, 76, 80, 84, 88, 92] {
            require_ctx_f32("AabbCompactHandle", fields, off)?;
        }
        let ro_regs = [r0, r1, r2, r3, r4, r5, r6];
        Ok(Self {
            kernel,
            min_len,
            max_len,
            ro_aligns: [
                r0.align_bytes,
                r1.align_bytes,
                r2.align_bytes,
                r3.align_bytes,
                r4.align_bytes,
                r5.align_bytes,
                r6.align_bytes,
            ],
            out_align: rout.align_bytes,
            ro_disjoint: collect_ro_disjoint_pairs(&ro_regs),
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Compact matching 3D entity IDs densely into `out_ids[..count]` and return `count`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn compact_ids(
        &self,
        min_x: &[f32],
        min_y: &[f32],
        min_z: &[f32],
        max_x: &[f32],
        max_y: &[f32],
        max_z: &[f32],
        entity_ids: &[u32],
        out_ids: &mut [u32],
        query: [f32; 6],
    ) -> Result<usize, RuntimeError> {
        let len = min_x.len();
        if min_y.len() != len
            || min_z.len() != len
            || max_x.len() != len
            || max_y.len() != len
            || max_z.len() != len
            || entity_ids.len() != len
            || out_ids.len() < len
        {
            return Err(RuntimeError::Precondition(
                "all 6 AABB coordinate slices and entity_ids must match len, and out_ids.len() >= len".into(),
            ));
        }
        if (len as u64) < self.min_len || (len as u64) > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "entity count {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let ro_ptrs = [
            min_x.as_ptr() as usize,
            min_y.as_ptr() as usize,
            min_z.as_ptr() as usize,
            max_x.as_ptr() as usize,
            max_y.as_ptr() as usize,
            max_z.as_ptr() as usize,
            entity_ids.as_ptr() as usize,
        ];
        if len > 0 {
            for i in 0..7 {
                check_align("aabb_compact_ro", ro_ptrs[i], self.ro_aligns[i])?;
            }
            check_align("out_ids", out_ids.as_mut_ptr() as usize, self.out_align)?;
        }
        if !self.ro_disjoint.is_empty() {
            let bytes = len.saturating_mul(4);
            for &(a, b) in &self.ro_disjoint {
                check_non_overlap("aabb_compact_ro", ro_ptrs[a], bytes, "aabb_compact_ro", ro_ptrs[b], bytes)?;
            }
        }
        let ctx = AabbCompactCtx {
            min_x: min_x.as_ptr(),
            min_y: min_y.as_ptr(),
            min_z: min_z.as_ptr(),
            max_x: max_x.as_ptr(),
            max_y: max_y.as_ptr(),
            max_z: max_z.as_ptr(),
            entity_ids: entity_ids.as_ptr(),
            out_ids: out_ids.as_mut_ptr(),
            len: len as u64,
            q_min_x: query[0],
            q_min_y: query[1],
            q_min_z: query[2],
            q_max_x: query[3],
            q_max_y: query[4],
            q_max_z: query[5],
        };
        let count = unsafe {
            call_1(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const AabbCompactCtx as u64,
            )
        } & self.ret_mask;
        if count > len as u64 || count > out_ids.len() as u64 {
            return Err(RuntimeError::Precondition(format!(
                "aabb_compact kernel returned count ({count}) exceeding output capacity (len={len}, out_ids={})",
                out_ids.len()
            )));
        }
        Ok(count as usize)
    }
}

/// Safe, zero-copy handle for dynamic bounds-narrowed indirect gather kernels (`table[idx & mask]`).
pub struct GatherMaskHandle {
    kernel: Arc<VerifiedKernel>,
    min_idx_len: u64,
    max_idx_len: u64,
    min_table_len: u64,
    max_table_len: u64,
    idx_align: u64,
    table_align: u64,
    disjoint_it: bool,
}

impl GatherMaskHandle {
    /// Wrap a verified `gather_mask` kernel after verifying its exact `GatherMaskCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("GatherMaskHandle", &kernel, contract)?;
        if contract.returns != ReturnDecl::Float32 {
            return Err(RuntimeError::Precondition(
                "GatherMaskHandle contract must return Float32".into(),
            ));
        }
        let fields = get_ctx_fields("GatherMaskHandle", contract, 4)?;
        let (idx_len_name, min_idx_len, max_idx_len) =
            require_ctx_scalar("GatherMaskHandle", fields, 16)?;
        let (tbl_len_name, min_table_len, max_table_len) =
            require_ctx_scalar("GatherMaskHandle", fields, 24)?;
        let ri = require_ctx_ptr("GatherMaskHandle", contract, fields, 0, RegionPerm::ReadOnly, 4, &idx_len_name)?;
        let rt = require_ctx_ptr("GatherMaskHandle", contract, fields, 8, RegionPerm::ReadOnly, 4, &tbl_len_name)?;
        Ok(Self {
            kernel,
            min_idx_len,
            max_idx_len,
            min_table_len,
            max_table_len,
            idx_align: ri.align_bytes,
            table_align: rt.align_bytes,
            disjoint_it: regions_disjoint(ri, rt),
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Sum `table[indices[i] & (table.len() - 1)]` safely with zero copies.
    #[inline]
    pub fn gather_sum(&self, indices: &[u32], table: &[f32]) -> Result<f32, RuntimeError> {
        let ilen = indices.len() as u64;
        let tlen = table.len() as u64;
        if ilen < self.min_idx_len
            || ilen > self.max_idx_len
            || tlen < self.min_table_len
            || tlen > self.max_table_len
        {
            return Err(RuntimeError::Precondition(format!(
                "slice lengths ({ilen}, {tlen}) outside verified contract ranges ({}..={}, {}..={})",
                self.min_idx_len, self.max_idx_len, self.min_table_len, self.max_table_len
            )));
        }
        let pi = indices.as_ptr() as usize;
        let pt = table.as_ptr() as usize;
        if ilen > 0 {
            check_align("indices", pi, self.idx_align)?;
        }
        if tlen > 0 {
            check_align("table", pt, self.table_align)?;
        }
        if self.disjoint_it {
            check_non_overlap(
                "indices",
                pi,
                indices.len().saturating_mul(4),
                "table",
                pt,
                table.len().saturating_mul(4),
            )?;
        }
        let ctx = GatherMaskCtx {
            indices: indices.as_ptr(),
            table: table.as_ptr(),
            idx_len: ilen,
            table_len: tlen,
        };
        Ok(unsafe {
            call_1_f32(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const GatherMaskCtx as u64,
            )
        })
    }
}

/// Safe, zero-copy handle for alignment-proven non-temporal streaming copy kernels (`vmovntdq`).
pub struct StreamingCopyHandle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    dst_align: u64,
    src_align: u64,
    ret_mask: u64,
}

impl StreamingCopyHandle {
    /// Wrap a verified streaming copy kernel after verifying its exact contract hash, ABI, and schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("StreamingCopyHandle", &kernel, contract)?;
        if contract.params.len() != 3 {
            return Err(RuntimeError::Precondition(
                "StreamingCopyHandle contract must have 3 parameters (dst, src, len)".into(),
            ));
        }
        let ret_mask = scalar_ret_mask("StreamingCopyHandle", &contract.returns)?;
        let (len_name, min_len, max_len) =
            require_scalar_param("StreamingCopyHandle", contract, 2)?;
        let rdst = require_ptr_param(
            "StreamingCopyHandle",
            contract,
            0,
            RegionPerm::ReadWrite,
            1,
            &len_name,
        )?;
        let rsrc = require_ptr_param(
            "StreamingCopyHandle",
            contract,
            1,
            RegionPerm::ReadOnly,
            1,
            &len_name,
        )?;
        Ok(Self {
            kernel,
            min_len,
            max_len,
            dst_align: rdst.align_bytes,
            src_align: rsrc.align_bytes,
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Copy `src` into `dst` after checking equal lengths, `min_len..=max_len`, AND declared alignment!
    #[inline]
    pub fn copy_aligned(&self, dst: &mut [u8], src: &[u8]) -> Result<u64, RuntimeError> {
        if dst.len() != src.len() {
            return Err(RuntimeError::Precondition(format!(
                "dst.len()={} != src.len()={}",
                dst.len(),
                src.len()
            )));
        }
        let len = src.len() as u64;
        if len < self.min_len || len > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "copy length {len} outside verified range {}..={}",
                self.min_len, self.max_len
            )));
        }
        if len > 0 {
            check_align("dst", dst.as_ptr() as usize, self.dst_align)?;
            check_align("src", src.as_ptr() as usize, self.src_align)?;
        }
        let ret = unsafe {
            let v = call_3(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                dst.as_mut_ptr() as u64,
                src.as_ptr() as u64,
                len,
            );
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
            v
        } & self.ret_mask;
        Ok(ret)
    }
}

/// Safe, zero-copy handle for fused cloth + water surface interaction + `vpcompressd` splash compaction.
pub struct ClothWaterHandle {
    kernel: Arc<VerifiedKernel>,
    min_len: u64,
    max_len: u64,
    rw_aligns: [u64; 3],
    ro_aligns: [u64; 3],
    ro_disjoint: Vec<(usize, usize)>,
    ret_mask: u64,
}

impl ClothWaterHandle {
    /// Wrap a verified `cloth_water_interact` kernel after verifying its exact `ClothWaterCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("ClothWaterHandle", &kernel, contract)?;
        let ret_mask = scalar_ret_mask("ClothWaterHandle", &contract.returns)?;
        let fields = get_ctx_fields("ClothWaterHandle", contract, 14)?;
        let (len_name, min_len, max_len) = require_ctx_scalar("ClothWaterHandle", fields, 48)?;
        let rpos = require_ctx_ptr("ClothWaterHandle", contract, fields, 0, RegionPerm::ReadWrite, 4, &len_name)?;
        let rvel = require_ctx_ptr("ClothWaterHandle", contract, fields, 8, RegionPerm::ReadWrite, 4, &len_name)?;
        let rwat = require_ctx_ptr("ClothWaterHandle", contract, fields, 16, RegionPerm::ReadOnly, 4, &len_name)?;
        let rter = require_ctx_ptr("ClothWaterHandle", contract, fields, 24, RegionPerm::ReadOnly, 4, &len_name)?;
        let rvid = require_ctx_ptr("ClothWaterHandle", contract, fields, 32, RegionPerm::ReadOnly, 4, &len_name)?;
        let rout = require_ctx_ptr("ClothWaterHandle", contract, fields, 40, RegionPerm::ReadWrite, 4, &len_name)?;
        for off in [56u64, 60, 64, 68, 72, 76, 80] {
            require_ctx_f32("ClothWaterHandle", fields, off)?;
        }
        let ro_regs = [rwat, rter, rvid];
        Ok(Self {
            kernel,
            min_len,
            max_len,
            rw_aligns: [rpos.align_bytes, rvel.align_bytes, rout.align_bytes],
            ro_aligns: [rwat.align_bytes, rter.align_bytes, rvid.align_bytes],
            ro_disjoint: collect_ro_disjoint_pairs(&ro_regs),
            ret_mask,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Run fused cloth gravity step + water buoyancy/drag + terrain floor clamp + dense splash
    /// vertex compaction in ONE pass, returning the count of splashing vertices written to `out_splash_ids`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_splash(
        &self,
        pos_y: &mut [f32],
        vel_y: &mut [f32],
        water_h: &[f32],
        terrain_h: &[f32],
        vert_ids: &[u32],
        out_splash_ids: &mut [u32],
        gravity_dt: f32,
        dt: f32,
        buoyancy_dt: f32,
        drag_k: f32,
        splash_thresh: f32,
    ) -> Result<usize, RuntimeError> {
        let len = pos_y.len();
        if vel_y.len() != len
            || water_h.len() != len
            || terrain_h.len() != len
            || vert_ids.len() != len
            || out_splash_ids.len() < len
        {
            return Err(RuntimeError::Precondition(
                "all cloth/water slices must match len and out_splash_ids.len() >= len".into(),
            ));
        }
        if (len as u64) < self.min_len || (len as u64) > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "vertex count {len} outside verified contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        let ro_ptrs = [
            water_h.as_ptr() as usize,
            terrain_h.as_ptr() as usize,
            vert_ids.as_ptr() as usize,
        ];
        if len > 0 {
            check_align("pos_y", pos_y.as_mut_ptr() as usize, self.rw_aligns[0])?;
            check_align("vel_y", vel_y.as_mut_ptr() as usize, self.rw_aligns[1])?;
            check_align("out_splash_ids", out_splash_ids.as_mut_ptr() as usize, self.rw_aligns[2])?;
            for i in 0..3 {
                check_align("cloth_water_ro", ro_ptrs[i], self.ro_aligns[i])?;
            }
        }
        if !self.ro_disjoint.is_empty() {
            let bytes = len.saturating_mul(4);
            for &(a, b) in &self.ro_disjoint {
                check_non_overlap("cloth_water_ro", ro_ptrs[a], bytes, "cloth_water_ro", ro_ptrs[b], bytes)?;
            }
        }
        let ctx = ClothWaterCtx {
            pos_y: pos_y.as_mut_ptr(),
            vel_y: vel_y.as_mut_ptr(),
            water_h: water_h.as_ptr(),
            terrain_h: terrain_h.as_ptr(),
            vert_ids: vert_ids.as_ptr(),
            out_splash_ids: out_splash_ids.as_mut_ptr(),
            len: len as u64,
            gravity_dt,
            dt,
            buoyancy_dt,
            drag_k,
            zero_f: 0.0,
            one_f: 1.0,
            splash_thresh,
        };
        let count = unsafe {
            call_1(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const ClothWaterCtx as u64,
            )
        } & self.ret_mask;
        if count > len as u64 || count > out_splash_ids.len() as u64 {
            return Err(RuntimeError::Precondition(format!(
                "cloth_water kernel returned splash count ({count}) exceeding output capacity (len={len}, out_splash_ids={})",
                out_splash_ids.len()
            )));
        }
        Ok(count as usize)
    }
}

/// Built-in compact `.kasm` source for the 16-wide AoSoA-16 AVX-512F cloth dihedral hinge kernel.
pub const CLOTH_HINGE_AVX512_KASM: &str = include_str!("../kernels/cloth_hinge_avx512.kasm");

/// Built-in compact `.kasm` source for the 16-wide AVX-512F 3D OBB / slab / capsule / sphere
/// minimum squared distance kernel over SoA point clouds (`returns f32`, called via `GenericCtxHandle`).
pub const OBB_MIN_DIST_AVX512_KASM: &str = include_str!("../kernels/obb_min_dist_avx512.kasm");

/// Built-in compact `.kasm` source for the 8-wide AVX2+FMA companion 3D OBB / slab / capsule / sphere
/// minimum squared distance kernel (Win64 + SysV64 portable; identical `ctx` contract to AVX-512).
pub const OBB_MIN_DIST_AVX2_KASM: &str = include_str!("../kernels/obb_min_dist_avx2.kasm");

/// Ordered variant list (`[AVX-512F, AVX2+FMA]`) for automatic best-host-tier CPU dispatch via
/// [`CachedKernel::get_or_init_kasm`] or [`GenericCtxHandle::from_kasm_text_variants`].
pub const OBB_MIN_DIST_VARIANTS: &[&str] = &[OBB_MIN_DIST_AVX512_KASM, OBB_MIN_DIST_AVX2_KASM];

/// Safe, zero-copy handle for verified 16-wide AoSoA-16 XPBD cloth dihedral bending hinge kernels.
pub struct ClothHingeHandle {
    kernel: Arc<VerifiedKernel>,
    min_pos_len: u64,
    max_pos_len: u64,
    min_par_len: u64,
    max_par_len: u64,
    pos_align: u64,
    par_align: u64,
}

impl ClothHingeHandle {
    /// Parse, verify, CPU-dispatch, and wrap the built-in 16-wide AVX-512F cloth hinge kernel.
    /// Returns `Err(RuntimeError::Dispatch(_))` cleanly on CPUs without AVX-512F so callers can
    /// fall back to scalar code.
    pub fn builtin_avx512() -> Result<Self, RuntimeError> {
        let (kernel, contract) = RuntimeRegistry::global()
            .get_or_register_kasm_text_variants("cloth_hinge_avx512", &[CLOTH_HINGE_AVX512_KASM])?;
        Self::new(kernel, &contract)
    }

    /// Wrap a verified `cloth_hinge` kernel after verifying its exact `ClothHingeCtx` schema.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        verify_kernel_contract("ClothHingeHandle", &kernel, contract)?;
        if contract.returns != ReturnDecl::Void {
            return Err(RuntimeError::Precondition(
                "ClothHingeHandle contract must return Void".into(),
            ));
        }
        let fields = get_ctx_fields("ClothHingeHandle", contract, 5)?;
        let (pos_len_name, min_pos_len, max_pos_len) =
            require_ctx_scalar("ClothHingeHandle", fields, 8)?;
        let (par_len_name, min_par_len, max_par_len) =
            require_ctx_scalar("ClothHingeHandle", fields, 24)?;
        let rpos = require_ctx_ptr("ClothHingeHandle", contract, fields, 0, RegionPerm::ReadWrite, 4, &pos_len_name)?;
        let rpar = require_ctx_ptr("ClothHingeHandle", contract, fields, 16, RegionPerm::ReadOnly, 4, &par_len_name)?;
        require_ctx_f32("ClothHingeHandle", fields, 32)?;
        if max_pos_len == 0 || max_par_len == 0 {
            return Err(RuntimeError::Precondition(
                "cloth_hinge contract must declare positive pos_len and par_len bounds".into(),
            ));
        }
        Ok(Self {
            kernel,
            min_pos_len,
            max_pos_len,
            min_par_len,
            max_par_len,
            pos_align: rpos.align_bytes,
            par_align: rpar.align_bytes,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Solve `tiles` conflict-free 16-hinge AoSoA-16 batches in place.
    ///
    /// Layout per tile (16 hinges):
    /// - `pos`: 192 `f32` (`x0x, x0y, x0z, x1x, ..., x3z`, each 16 consecutive `f32`)
    /// - `par`: 96 `f32` (`w0, w1, w2, w3, rest, soft`, each 16 consecutive `f32`)
    #[inline]
    pub fn solve_tiles(
        &self,
        pos: &mut [f32],
        par: &[f32],
        bend_over: f32,
    ) -> Result<(), RuntimeError> {
        if pos.len() % 192 != 0 || par.len() % 96 != 0 || pos.len() / 192 != par.len() / 96 {
            return Err(RuntimeError::Precondition(format!(
                "cloth_hinge tile length mismatch: pos.len()={} (expect 192*tiles), par.len()={} (expect 96*tiles)",
                pos.len(),
                par.len()
            )));
        }
        let plen = pos.len() as u64;
        let rlen = par.len() as u64;
        if plen < self.min_pos_len
            || plen > self.max_pos_len
            || rlen < self.min_par_len
            || rlen > self.max_par_len
        {
            return Err(RuntimeError::Precondition(format!(
                "cloth_hinge slice lengths ({plen}, {rlen}) outside verified bounds ({}..={}, {}..={})",
                self.min_pos_len, self.max_pos_len, self.min_par_len, self.max_par_len
            )));
        }
        if plen > 0 {
            check_align("pos", pos.as_mut_ptr() as usize, self.pos_align)?;
        }
        if rlen > 0 {
            check_align("par", par.as_ptr() as usize, self.par_align)?;
        }
        let ctx = ClothHingeCtx {
            pos: pos.as_mut_ptr(),
            pos_len: plen,
            par: par.as_ptr(),
            par_len: rlen,
            bend_over,
            _pad: 0.0,
        };
        unsafe {
            call_1(
                self.kernel.code_page().code_ptr(),
                self.kernel.abi(),
                &ctx as *const ClothHingeCtx as u64,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atan2_quick_ref(y: f32, x: f32) -> f32 {
        let (ax, ay) = (x.abs(), y.abs());
        let (most, least) = if ax >= ay { (ax, ay) } else { (ay, ax) };
        if most == 0.0 {
            return 0.0;
        }
        let a = least / most;
        let s = a * a;
        let mut r = a
            * (0.999_977_26
                + s * (-0.332_623_47
                    + s * (0.193_543_46
                        + s * (-0.116_432_87 + s * (0.052_653_32 + s * -0.011_721_20)))));
        if ay > ax {
            r = std::f32::consts::FRAC_PI_2 - r;
        }
        if x < 0.0 {
            r = std::f32::consts::PI - r;
        }
        if y < 0.0 { -r } else { r }
    }

    fn vsub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn vadd(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    fn vmul(a: [f32; 3], s: f32) -> [f32; 3] {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    fn vdot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn vcross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn hinge_scalar_ref(
        x: &mut [[f32; 3]; 4],
        w: [f32; 4],
        rest: f32,
        alpha: f32,
    ) {
        let [x0, x1, x2, x3] = *x;
        let e = vsub(x1, x0);
        let d2 = vsub(x2, x0);
        let d3 = vsub(x3, x0);
        let ma = vcross(e, d2);
        let mb = vcross(d3, e);
        let el2 = vdot(e, e);
        let la2 = vdot(ma, ma);
        let lb2 = vdot(mb, mb);
        let both = la2 * lb2;
        if el2 < 1e-16 || both < 1e-30 {
            return;
        }
        let inv_el = 1.0 / el2.sqrt();
        let mut off = atan2_quick_ref(vdot(vcross(ma, mb), e) * inv_el, vdot(ma, mb)) - rest;
        if off > std::f32::consts::PI {
            off -= std::f32::consts::TAU;
        } else if off < -std::f32::consts::PI {
            off += std::f32::consts::TAU;
        }
        let el = el2 * inv_el;
        let over = 1.0 / both;
        let (ia, ib) = (lb2 * over, la2 * over);
        let g2 = vmul(ma, -el * ia);
        let g3 = vmul(mb, -el * ib);
        let inv_el2 = inv_el * inv_el;
        let (sa, sb) = (vdot(d2, e) * inv_el2, vdot(d3, e) * inv_el2);
        let g0 = vadd(vmul(g2, sa - 1.0), vmul(g3, sb - 1.0));
        let g1 = vmul(vadd(vmul(g2, sa), vmul(g3, sb)), -1.0);
        let sum = alpha
            + w[0] * vdot(g0, g0)
            + w[1] * vdot(g1, g1)
            + (w[2] * ia + w[3] * ib) * el2;
        if sum <= 1e-20 {
            return;
        }
        let s = -off / sum;
        x[0] = vadd(x0, vmul(g0, w[0] * s));
        x[1] = vadd(x1, vmul(g1, w[1] * s));
        x[2] = vadd(x2, vmul(g2, w[2] * s));
        x[3] = vadd(x3, vmul(g3, w[3] * s));
    }

    #[test]
    fn cloth_hinge_avx512_matches_scalar_reference() {
        let src = CLOTH_HINGE_AVX512_KASM;
        // Verify dual-ABI (Win64 + SysV64) compilation & TCB verification
        for abi in [Abi::Win64, Abi::SysV64] {
            let (module, bytes, proof, smap) =
                encode_kasm_text_with_map(src, abi).expect("encode cloth_hinge");
            assert!(!smap.offsets.is_empty());
            kproof_verify::verify(&bytes, &module.contract, &proof).expect("verify cloth_hinge");
        }
        if !kproof_exec::host_supports(kproof_spec::CpuFeature::Avx512F) {
            return;
        }
        let reg = RuntimeRegistry::new();
        let (k, c) = reg
            .register_kasm_text_variants("cloth_hinge", &[src])
            .expect("register cloth_hinge");
        let handle = ClothHingeHandle::new(k, &c).expect("ClothHingeHandle::new");

        let tiles = 32usize;
        let count = tiles * 16;
        let mut pos = vec![0.0f32; tiles * 192];
        let mut par = vec![0.0f32; tiles * 96];
        let mut ref_x = vec![[[0.0f32; 3]; 4]; count];
        let mut ref_w = vec![[0.0f32; 4]; count];
        let mut ref_rest = vec![0.0f32; count];
        let mut ref_soft = vec![0.0f32; count];

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        let bend_over = 12.5f32;
        for h in 0..count {
            let tile = h / 16;
            let lane = h % 16;
            let mut x = [[0.0f32; 3]; 4];
            if h == 0 {
                // Degenerate zero-length edge
                x = [[0.0; 3]; 4];
            } else if h == 1 {
                // Collinear zero-area triangle
                x = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0]];
            } else {
                for p in 0..4 {
                    for c in 0..3 {
                        x[p][c] = next_f();
                    }
                }
            }
            let w = if h == 2 {
                [0.0; 4] // All pinned (zero weight, tests sum <= 1e-20 if alpha=0)
            } else {
                [
                    (next_f().abs() + 0.1) * 20.0,
                    (next_f().abs() + 0.1) * 20.0,
                    (next_f().abs() + 0.1) * 20.0,
                    (next_f().abs() + 0.1) * 20.0,
                ]
            };
            let rest = next_f() * std::f32::consts::PI;
            let soft = if h == 2 { 0.0 } else { next_f().abs() * 0.5 + 0.01 };

            ref_x[h] = x;
            ref_w[h] = w;
            ref_rest[h] = rest;
            ref_soft[h] = soft;

            let pbase = tile * 192;
            for p in 0..4 {
                for c in 0..3 {
                    pos[pbase + (p * 3 + c) * 16 + lane] = x[p][c];
                }
            }
            let rbase = tile * 96;
            for p in 0..4 {
                par[rbase + p * 16 + lane] = w[p];
            }
            par[rbase + 64 + lane] = rest;
            par[rbase + 80 + lane] = soft;
        }

        handle.solve_tiles(&mut pos, &par, bend_over).expect("solve_tiles");

        let mut max_err = 0.0f32;
        for h in 0..count {
            hinge_scalar_ref(&mut ref_x[h], ref_w[h], ref_rest[h], bend_over * ref_soft[h]);
            let tile = h / 16;
            let lane = h % 16;
            let pbase = tile * 192;
            for p in 0..4 {
                for c in 0..3 {
                    let got = pos[pbase + (p * 3 + c) * 16 + lane];
                    let exp = ref_x[h][p][c];
                    assert!(got.is_finite(), "NaN/Inf at hinge {h} p{p} c{c}");
                    let err = (got - exp).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(
                        err <= 1e-4 + 1e-4 * exp.abs(),
                        "mismatch at hinge {h} p{p} c{c}: got={got}, exp={exp}, err={err}"
                    );
                }
            }
        }
        assert!(max_err < 1e-4, "max_err too large: {max_err}");
    }

    #[test]
    fn generic_ctx_cached_kernel_aosoa16_stats_and_sourcemap_work() {
        // 1. SourceMap line-number diagnostic on an intentional out-of-bounds .kasm bug
        let bad_kasm = r#"
kernel bad_oob
abi portable
features none
returns u64
region data ro elem=4 len=len
param ptr ptr(data)
param len u64(0..=1024)
entry:
  ld32 ret0, [arg0 + 0]
  ret
"#;
        let err = RuntimeRegistry::new()
            .register_kasm_text_variants("bad_oob", &[bad_kasm])
            .err()
            .expect("expected verification rejection");
        let msg = err.to_string();
        assert!(
            msg.contains(".kasm line 10") && msg.contains("ld32 ret0, [arg0 + 0]"),
            "expected .kasm line number in error, got:\n{msg}"
        );

        // 2. AoSoa16 + QuadGatherMap round-trip (covers full 16-lane AVX2/SSE2 tile + partial tail)
        let mut verts = [[0.0f32; 3]; 80];
        for (i, v) in verts.iter_mut().enumerate() {
            *v = [i as f32, i as f32 * 2.0, i as f32 * 3.0];
        }
        let quads: Vec<[u32; 4]> = (0..20)
            .map(|q| [(q * 4) as u32, (q * 4 + 1) as u32, (q * 4 + 2) as u32, (q * 4 + 3) as u32])
            .collect();
        let map = QuadGatherMap::new(quads);
        let mut aosoa = AoSoa16::<12>::zeroed(2);
        let tiles = aosoa.gather_quad_vec3(&map, 0..20, &verts, |v| v);
        assert_eq!(tiles, 2);
        assert_eq!(aosoa.as_slice()[0], 0.0);
        assert_eq!(aosoa.as_slice()[1], 4.0);
        assert_eq!(aosoa.as_slice()[15], 60.0);
        assert_eq!(aosoa.as_slice()[192 + 4], 0.0); // zeroed tail lane in tile 1
        let mut out_verts = [[0.0f32; 3]; 80];
        aosoa.scatter_quad_vec3(&map, 0..20, &mut out_verts, |v| v);
        assert_eq!(out_verts, verts);

        // 2b. Reusable SoaVec3 pack/unpack/filter with 16-lane padding and capacity reuse
        let mut soa = SoaVec3::with_capacity(32);
        soa.pack_aos(&verts[..19], |v| v, true);
        assert_eq!(soa.len(), 19);
        assert_eq!(soa.padded_len(), 32);
        assert_eq!(soa.as_slices().0[19], verts[0][0]); // padded with first element
        let mut unpacked = [[0.0f32; 3]; 19];
        soa.unpack_aos(&mut unpacked, |v| v);
        assert_eq!(&unpacked[..], &verts[..19]);
        let (ctr, rad) = soa.pack_filtered(verts[..10].iter().copied(), |v| v, true);
        assert_eq!(soa.len(), 10);
        assert_eq!(soa.padded_len(), 16);
        assert!(rad > 0.0 && ctr[0] > 0.0);

        // 3. KernelStats bottleneck diagnosis
        let stats = KernelStats::new("cloth_hinge_avx512");
        stats.record_call(4160, 8_000);
        stats.record_pack(20_000);
        let snap = stats.snapshot();
        assert!(snap.pack_share_pct() > 70.0);
        assert!(snap.diagnosis().contains("pack/unpack"));
        assert!(snap.format_line().contains("cloth_hinge_avx512"));

        // 4. CachedKernel + GenericCtxHandle calling cloth_hinge_avx512.kasm with ZERO custom handle!
        if !kproof_exec::host_supports(kproof_spec::CpuFeature::Avx512F) {
            return;
        }
        static CACHED: CachedKernel<GenericCtxHandle> = CachedKernel::new();
        let handle = CACHED
            .get_or_init_kasm("cloth_hinge_generic", &[CLOTH_HINGE_AVX512_KASM])
            .expect("GenericCtxHandle cached init");
        let mut pos = AlignedBuf::<f32>::zeroed(192);
        let mut par = AlignedBuf::<f32>::zeroed(96);
        // Set lane 0 to a bent hinge
        let p = pos.as_mut_slice();
        p[0] = 0.0; p[16] = 0.0; p[32] = 0.0; // x0
        p[48] = 1.0; p[64] = 0.0; p[80] = 0.0; // x1
        p[96] = 0.5; p[112] = 1.0; p[128] = 0.0; // x2
        p[144] = 0.5; p[160] = -1.0; p[176] = 0.5; // x3
        let r = par.as_mut_slice();
        r[0] = 1.0; r[16] = 1.0; r[32] = 1.0; r[48] = 1.0; // w0..w3
        r[64] = 0.0; // rest = 0 (flat)
        r[80] = 0.1; // soft
        handle
            .call()
            .rw_slice("pos", pos.as_mut_slice())
            .unwrap()
            .ro_slice("par", par.as_slice())
            .unwrap()
            .f32("bend_over", 10.0)
            .unwrap()
            .run_void()
            .unwrap();
        // Bent hinge should move x3.z toward 0 (flat)
        assert!(pos.as_slice()[176] < 0.5 && pos.as_slice()[176].is_finite());

        // 5. Verified .rodata pool security checks (OOB read, code-section read, missing rodata_offset all rejected)
        {
            let (module, bytes, mut proof, _map) =
                kproof_encode::encode_kasm_text_with_map(CLOTH_HINGE_AVX512_KASM, kproof_spec::Abi::host())
                    .expect("encode cloth_hinge");
            let contract = &module.contract;
            let rodata_off = proof.rodata_offset.expect("cloth_hinge uses .rodata pool");
            assert!(kproof_verify::verify(&bytes, contract, &proof).is_ok());

            // Truncating 2 bytes off .rodata must reject RIP-relative vbroadcastss as OOB
            let truncated = &bytes[..bytes.len() - 2];
            assert!(
                kproof_verify::verify(truncated, contract, &proof).is_err(),
                "truncated .rodata must be rejected"
            );

            // Shifting rodata_offset past the first constant (into the middle of .rodata) must reject
            let mut shifted_proof = proof.clone();
            shifted_proof.rodata_offset = Some(rodata_off + 4);
            assert!(
                kproof_verify::verify(&bytes, contract, &shifted_proof).is_err(),
                "RIP-relative vbroadcastss targeting before rodata_offset must be rejected"
            );

            // Removing rodata_offset (so .rodata bytes look like executable tail / OOB) must reject
            proof.rodata_offset = None;
            assert!(
                kproof_verify::verify(&bytes, contract, &proof).is_err(),
                "missing rodata_offset with RIP-relative vbroadcastss must be rejected"
            );
        }

        // 6. StatsTable ranked multi-phase hotspot + spike reporting
        {
            let table = StatsTable::new();
            let k = table.register("obb_min_dist");
            let p = table.phase("solve_edges");
            k.record_call(1024, 2_000);
            for _ in 0..9 {
                p.record_phase(10_000);
            }
            p.record_phase(100_000); // >5x spike!
            let report = table.report();
            assert!(report.contains("solve_edges") && report.contains("SPIKE(>5x)"), "{report}");
            let ranked = table.ranked_snapshots();
            assert_eq!(ranked[0].name, "solve_edges");
        }

        // 7. GenericCtxHandle calling BOTH obb_min_dist_avx512 AND obb_min_dist_avx2 (`returns f32`)
        {
            let mut soa = SoaVec3::with_capacity(64);
            let pts: Vec<[f32; 3]> = (0..53)
                .map(|i| {
                    [
                        (i as f32 - 23.0) * 0.13 + 0.04,
                        ((i * 7) % 19) as f32 * 0.05 - 0.35,
                        ((i * 11) % 13) as f32 * 0.04 - 0.20,
                    ]
                })
                .collect();
            soa.pack_aos(&pts, |v| v, true);
            let (px, py, pz) = soa.as_slices();
            // Orthogonal OBB axes (exact match across both AVX2 and AVX-512)
            let c = [0.02f32, -0.05, 0.01];
            let u = [0.04f32, 0.03, 0.0];
            let v = [-0.03f32, 0.04, 0.0];
            let w = [0.0f32, 0.0, 0.025];
            let inv = |a: [f32; 3]| {
                let l2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
                if l2 > 1e-12 { 1.0 / l2 } else { 0.0 }
            };
            let shp = [
                u[0], u[1], u[2], v[0], v[1], v[2], w[0], w[1], w[2], inv(u), inv(v), inv(w),
            ];
            let mut expected = f32::MAX;
            for p in &pts {
                let r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                let mut cl = [0.0f32; 3];
                for (ax, inv2) in [(u, inv(u)), (v, inv(v)), (w, inv(w))] {
                    let t = ((r[0] * ax[0] + r[1] * ax[1] + r[2] * ax[2]) * inv2).clamp(-1.0, 1.0);
                    cl[0] += ax[0] * t;
                    cl[1] += ax[1] * t;
                    cl[2] += ax[2] * t;
                }
                let d = [r[0] - cl[0], r[1] - cl[1], r[2] - cl[2]];
                expected = expected.min(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            }
            for (label, kasm_src) in [
                ("obb_min_dist_avx512", OBB_MIN_DIST_AVX512_KASM),
                ("obb_min_dist_avx2", OBB_MIN_DIST_AVX2_KASM),
            ] {
                let handle = GenericCtxHandle::from_kasm_text_variants(label, &[kasm_src])
                    .unwrap_or_else(|e| panic!("{label} init failed: {e}"));
                let got = handle
                    .call()
                    .ro_slice("px", px)
                    .unwrap()
                    .ro_slice("py", py)
                    .unwrap()
                    .ro_slice("pz", pz)
                    .unwrap()
                    .ro_slice("shp", &shp)
                    .unwrap()
                    .f32("cx", c[0])
                    .unwrap()
                    .f32("cy", c[1])
                    .unwrap()
                    .f32("cz", c[2])
                    .unwrap()
                    .run_f32()
                    .unwrap();
                assert!(
                    (got - expected).abs() < 1e-6,
                    "{label} mismatch: got={got}, expected={expected}"
                );
            }
            // Verify CpuTierOverride::Avx2 selects obb_min_dist_avx2 automatically from OBB_MIN_DIST_VARIANTS!
            let reg_avx2 = RuntimeRegistry::with_tier_override(CpuTierOverride::Avx2);
            let (_, picked_contract) = reg_avx2
                .register_kasm_text_variants("obb_auto", OBB_MIN_DIST_VARIANTS)
                .expect("AVX2 fallback dispatch");
            assert_eq!(picked_contract.name, "obb_min_dist_avx2");
        }
    }

    #[test]
    fn v050_xmm_saves_nested_loops_macros_auto_inv_and_global_registry() {
        // 1. Win64 save_xmm / restore_xmm + @inv auto + math macros (vclamp, vdot3, vcross3)
        let xmm_avx2_kasm = r#"
kernel xmm_saved_avx2_demo
abi portable
features avx2, fma
returns void
region out rw elem=4 len=len disjoint=a,b
region a   ro elem=4 len=len disjoint=out
region b   ro elem=4 len=len disjoint=out
param ctx ctx {
  +0  out ptr(out)
  +8  a   ptr(a)
  +16 b   ptr(b)
  +24 len u64(0..=65536)
}
const LO = -2.0
const HI = 2.0
let p_out = arg1
let p_a   = arg2
let p_b   = arg3
let end   = tmp0
let idx   = arg0
let nxt   = ret0
entry:
  save_xmm xmm6, xmm7, xmm8
  ld64 p_out, [arg0 + 0]
  ld64 p_a,   [arg0 + 8]
  ld64 p_b,   [arg0 + 16]
  ld64 end,   [arg0 + 24]
  vconst ymm6, LO
  vconst ymm7, HI
  xor0 idx
vloop:
  @inv auto
  @inv fact idx <= len
  @inv var len - idx
  lea nxt, [idx + 8]
  cmp nxt, end
  ja done
  vmovups ymm0, [p_a + idx*4 + 0]
  vmovups ymm8, [p_b + idx*4 + 0]
  vaddps  ymm8, ymm0, ymm8
  vclamp  ymm8, ymm8, ymm6, ymm7
  vmovups [p_out + idx*4 + 0], ymm8
  add idx, 8
  jmp vloop
done:
  vzeroupper
  restore_xmm xmm6, xmm7, xmm8
  ret
"#;
        // Must verify on BOTH Win64 and SysV64!
        for target in [kproof_spec::Abi::Win64, kproof_spec::Abi::SysV64] {
            let (m, bytes, proof, smap) =
                kproof_encode::encode_kasm_text_with_map(xmm_avx2_kasm, target)
                    .expect("encode xmm_saved_avx2_demo");
            kproof_verify::verify(&bytes, &m.contract, &proof).unwrap_or_else(|d| {
                panic!("verify failed on {target:?}:\n{}", smap.format_diagnostic(&d))
            });
        }
        // Negative check: missing restore_xmm on Win64 MUST fail verification!
        let bad_missing_restore = xmm_avx2_kasm.replace("restore_xmm xmm6, xmm7, xmm8", "nop");
        let (bm, bbytes, bproof, _) =
            kproof_encode::encode_kasm_text_with_map(&bad_missing_restore, kproof_spec::Abi::Win64)
                .expect("encode bad_missing_restore");
        assert!(
            kproof_verify::verify(&bbytes, &bm.contract, &bproof).is_err(),
            "missing restore_xmm on Win64 must be rejected"
        );

        // Execute live on host via global registry deduplication
        if kproof_exec::host_supports(kproof_spec::CpuFeature::Avx2) {
            let h1 = GenericCtxHandle::from_kasm_text_variants("v050_xmm_demo", &[xmm_avx2_kasm])
                .expect("init v050_xmm_demo");
            let before = RuntimeRegistry::global().len();
            let h2 = GenericCtxHandle::from_kasm_text_variants("v050_xmm_demo", &[xmm_avx2_kasm])
                .expect("dedup v050_xmm_demo");
            assert_eq!(RuntimeRegistry::global().len(), before);
            assert_eq!(h1.certificate().code_sha256, h2.certificate().code_sha256);

            let a: Vec<f32> = (0..16).map(|i| i as f32 * 0.5 - 3.0).collect();
            let b: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.0).collect();
            let mut out = vec![0.0f32; 16];
            let want: Vec<f32> = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x + y).clamp(-2.0, 2.0))
                .collect();
            h1.call()
                .rw_slice("out", &mut out)
                .unwrap()
                .ro_slice("a", &a)
                .unwrap()
                .ro_slice("b", &b)
                .unwrap()
                .run_void()
                .unwrap();
            assert_f32_close("xmm_saved_avx2_demo", &out, &want, 1e-6, 1e-6).unwrap();
        }

        // 2. Depth-2 nested loop verification (outer `oi < m` x inner `ii < n`) + negative test
        let nested_kasm = r#"
kernel nested_sum_u64
abi portable
features none
returns u64
region data ro elem=4 len=n
param ctx ctx {
  +0  data ptr(data)
  +8  n    u64(0..=4096)
  +16 m    u64(0..=256)
}
let p_data = arg1
let n_end  = arg2
let m_end  = arg3
let oi     = tmp0
let ii     = tmp1
let acc    = ret0
let val    = arg0
entry:
  ld64 p_data, [arg0 + 0]
  ld64 n_end,  [arg0 + 8]
  ld64 m_end,  [arg0 + 16]
  xor0 acc
  xor0 oi
outer_loop:
  @inv reg p_data = ptr(data, 0)
  @inv reg n_end  = eq(n)
  @inv reg m_end  = eq(m)
  @inv reg oi     = scalar
  @inv reg acc    = scalar
  @inv fact oi <= m
  @inv var m - oi
  cmp oi, m_end
  jae done
  xor0 ii
inner_loop:
  @inv reg p_data = ptr(data, 0)
  @inv reg n_end  = eq(n)
  @inv reg m_end  = eq(m)
  @inv reg oi     = scalar
  @inv reg ii     = scalar
  @inv reg acc    = scalar
  @inv fact oi < m
  @inv fact ii <= n
  @inv var n - ii
  cmp ii, n_end
  jae outer_next
  ld32 val, [p_data + ii*4 + 0]
  add acc, val
  add ii, 1
  jmp inner_loop
outer_next:
  add oi, 1
  jmp outer_loop
done:
  ret
"#;
        let hn = GenericCtxHandle::from_kasm_text_variants("v050_nested_sum", &[nested_kasm])
            .expect("nested_sum_u64 verify");
        assert_eq!(hn.certificate().termination, kproof_spec::TerminationStatus::Proven);
        let data = [1u32, 2, 3, 4, 5];
        let total = hn
            .call()
            .ro_slice("data", &data)
            .unwrap()
            .u64("m", 4)
            .unwrap()
            .run_u64()
            .unwrap();
        assert_eq!(total, 15 * 4);

        // Negative nested loop: forgetting `add oi, 1` before `jmp outer_loop` must fail with VariantNotDecreasing!
        let bad_nested = nested_kasm.replace("add oi, 1", "nop");
        let (bnm, bnbytes, bnproof, _) =
            kproof_encode::encode_kasm_text_with_map(&bad_nested, kproof_spec::Abi::host())
                .expect("encode bad_nested");
        let diag = kproof_verify::verify(&bnbytes, &bnm.contract, &bnproof)
            .expect_err("non-advancing outer loop must be rejected");
        assert_eq!(diag.code, kproof_spec::DiagCode::VariantNotDecreasing);

        // 3. Math macros (vrcp_nr, vrsqrt_nr, vdot3, vcross3) on AVX-512
        if kproof_exec::host_supports(kproof_spec::CpuFeature::Avx512F) {
            let macro_kasm = r#"
kernel macro_math_avx512
abi portable
features avx2, fma, avx512f
returns void
region out rw elem=4 len=len disjoint=a
region a   ro elem=4 len=len disjoint=out
param ctx ctx {
  +0  out ptr(out)
  +8  a   ptr(a)
  +16 len u64(0..=65536)
}
const TWO   = 2.0
const THREE = 3.0
const HALF  = 0.5
let p_out = arg1
let p_a   = arg2
let end   = arg3
let idx   = arg0
let nxt   = ret0
entry:
  ld64 p_out, [arg0 + 0]
  ld64 p_a,   [arg0 + 8]
  ld64 end,   [arg0 + 16]
  vconst zmm0, TWO
  vconst zmm1, THREE
  vconst zmm2, HALF
  xor0 idx
vloop:
  @inv auto
  @inv fact idx <= len
  @inv var len - idx
  lea nxt, [idx + 16]
  cmp nxt, end
  ja done
  vmovups zmm16, [p_a + idx*4 + 0]
  vrcp_nr zmm17, zmm16, zmm0, zmm18
  vrsqrt_nr zmm19, zmm16, zmm1, zmm2, zmm20, zmm21
  vaddps zmm17, zmm17, zmm19
  vmovups [p_out + idx*4 + 0], zmm17
  add idx, 16
  jmp vloop
done:
  vzeroupper
  ret
"#;
            let hm = GenericCtxHandle::from_kasm_text_variants("v050_macros", &[macro_kasm])
                .expect("macro_math_avx512 verify");
            let a: Vec<f32> = (1..=16).map(|i| i as f32 * 0.75).collect();
            let mut out = vec![0.0f32; 16];
            let want: Vec<f32> = a.iter().map(|&x| 1.0 / x + 1.0 / x.sqrt()).collect();
            hm.call()
                .rw_slice("out", &mut out)
                .unwrap()
                .ro_slice("a", &a)
                .unwrap()
                .run_void()
                .unwrap();
            assert_f32_close("macro_math_avx512", &out, &want, 1e-5, 1e-5).unwrap();
        }
    }

    #[test]
    fn v018_runtime_security_soundness_regressions() {
        let reg = RuntimeRegistry::new();
        let rw_kasm = r#"
kernel rw_copy_sec
abi portable
features sse2
returns void
region src ro elem=4 len=n disjoint=dst
region dst rw elem=4 len=n disjoint=src
param ctx ctx {
  +0  src ptr(src)
  +8  dst ptr(dst)
  +16 n   u64(0..=1024)
}
let p_src = arg1
let p_dst = arg2
let end   = arg3
let idx   = arg0
entry:
  ld64 p_src, [arg0 + 0]
  ld64 p_dst, [arg0 + 8]
  ld64 end,   [arg0 + 16]
  xor0 idx
loop:
  @inv reg p_src = ptr(src, 0)
  @inv reg p_dst = ptr(dst, 0)
  @inv reg end   = eq(n)
  @inv reg idx   = scalar
  @inv fact idx <= n
  @inv var n - idx
  cmp idx, end
  jae done
  ld32 ret0, [p_src + idx*4 + 0]
  st32 [p_dst + idx*4 + 0], ret0
  add idx, 1
  jmp loop
done:
  ret
"#;
        let (vk, contract) = reg
            .register_kasm_text_variants("rw_copy_sec", &[rw_kasm])
            .expect("verify rw_copy_sec");
        let h = GenericCtxHandle::new(vk.clone(), &contract).expect("GenericCtxHandle::new");

        // 1. SEC-44 / AUD-02: `ro_slice` MUST reject binding a ReadWrite region to immutable `&[T]`
        let ro_buf = [1u32; 8];
        let mut rw_buf = [0u32; 8];
        let mut call = h.call();
        assert!(
            call.ro_slice("dst", &ro_buf).is_err(),
            "ro_slice MUST reject ReadWrite region `dst`"
        );
        // `prepare_fast_scalars` MUST also reject putting a ReadWrite region in `ro_names`
        assert!(
            h.prepare_fast_scalars::<u32, 2, 0, 0, 0>(["src", "dst"], [], "n", [], [])
                .is_err(),
            "prepare_fast_scalars MUST reject ReadWrite region in ro_names"
        );
        // Valid execution works cleanly
        h.call()
            .ro_slice("src", &ro_buf)
            .unwrap()
            .rw_slice("dst", &mut rw_buf)
            .unwrap()
            .u64("n", 8)
            .unwrap()
            .run_void()
            .unwrap();
        assert_eq!(rw_buf, ro_buf);

        // 2. SEC-45: Wrong return-type runners must fail closed
        assert!(
            h.call()
                .ro_slice("src", &ro_buf)
                .unwrap()
                .rw_slice("dst", &mut rw_buf)
                .unwrap()
                .u64("n", 8)
                .unwrap()
                .run_u64()
                .is_err(),
            "run_u64 must reject ReturnDecl::Void kernel"
        );
        assert!(
            h.call()
                .ro_slice("src", &ro_buf)
                .unwrap()
                .rw_slice("dst", &mut rw_buf)
                .unwrap()
                .u64("n", 8)
                .unwrap()
                .run_f32()
                .is_err(),
            "run_f32 must reject ReturnDecl::Void kernel"
        );

        // 3. SEC-45 / AUD-03: Pairing a verified kernel with a forged/mutated contract MUST fail
        let mut forged = contract.clone();
        forged.regions[1].perm = kproof_spec::RegionPerm::ReadOnly;
        assert!(
            GenericCtxHandle::new(vk.clone(), &forged).is_err(),
            "GenericCtxHandle::new MUST reject mismatched contract_sha256"
        );
        assert!(
            SumU32Handle::new(vk.clone(), &contract).is_err(),
            "SumU32Handle::new MUST reject incompatible contract schema"
        );
        assert!(
            DotF32Handle::new(vk.clone(), &contract).is_err(),
            "DotF32Handle::new MUST reject incompatible contract schema"
        );
        assert!(
            ClothWaterHandle::new(vk, &contract).is_err(),
            "ClothWaterHandle::new MUST reject incompatible contract schema"
        );

        // 4. C16: get_or_register_kasm_text_variants must reject reusing a key with different source!
        let alt_kasm = rw_kasm.replace("rw_copy_sec", "rw_copy_other");
        assert!(
            reg.get_or_register_kasm_text_variants("rw_copy_sec", &[rw_kasm])
                .is_ok(),
            "same key + same source must hit cache"
        );
        assert!(
            reg.get_or_register_kasm_text_variants("rw_copy_sec", &[&alt_kasm])
                .is_err(),
            "C16: same key + different source MUST be rejected"
        );
    }

    #[test]
    fn v019_kasm_ergonomics_roundtrip() {
        // 0. New `.kasm` aliases (`vmovdqu8`/`vmovdqu32`/`vmovdqu64`) & reg-source forms
        //    (`VmovdquReg`, `VpbroadcastdReg`, `VpmovzxbdReg`, `VpmovzxbqReg`) round-trip & dual-ABI verify.
        let ergonomics_kasm = r#"
kernel v019_kasm_ergonomics_roundtrip
abi portable
features avx2, avx512f, avx512bw, avx512vl
returns void
region src ro elem=1 len=n disjoint=dst
region dst rw elem=1 len=n disjoint=src
param ctx ctx {
  +0  src ptr(src)
  +8  dst ptr(dst)
  +16 n   u64(64..=4096)
}
let p_src = arg1
let p_dst = arg2
entry:
  ld64 p_src, [arg0 + @off(src)]
  ld64 p_dst, [arg0 + @off(dst)]
  vmovdqu64 zmm16, [p_src]
  vmovdqu32 zmm17, zmm16
  vmovdqu   ymm0,  [p_src]
  vmovdqu   ymm1,  ymm0
  vmovdqu32 ymm18, ymm17
  vpbroadcastd zmm19, xmm16
  vpbroadcastd ymm2,  xmm0
  vpbroadcastd xmm20, xmm16
  vpmovzxbd zmm21, xmm16
  vpmovzxbd ymm3,  xmm0
  vpmovzxbq zmm22, xmm16
  vpmovzxbq ymm4,  xmm0
  vpaddd zmm17, zmm17, zmm19
  vpaddd zmm17, zmm17, zmm21
  vpaddq zmm17, zmm17, zmm22
  vmovdqu8 [p_dst], zmm17
  vzeroupper
  ret
"#;
        for target in [kproof_spec::Abi::Win64, kproof_spec::Abi::SysV64] {
            let parsed1 = kproof_encode::parse_kasm_text(ergonomics_kasm, target)
                .expect("parse v019_kasm_ergonomics_roundtrip");
            let formatted = kproof_encode::format_kasm(&parsed1);
            let parsed2 = kproof_encode::parse_kasm_text(&formatted, target)
                .expect("reparse formatted v019_kasm_ergonomics_roundtrip");
            assert_eq!(parsed1, parsed2, "round-trip mismatch on {target:?}");

            let (m, bytes, proof, smap) =
                kproof_encode::encode_kasm_text_with_map(ergonomics_kasm, target)
                    .expect("encode v019_kasm_ergonomics_roundtrip");
            let cert = kproof_verify::verify(&bytes, &m.contract, &proof).unwrap_or_else(|d| {
                panic!(
                    "v019_kasm_ergonomics_roundtrip verify failed on {target:?}:\n{}",
                    smap.format_diagnostic(&d)
                )
            });
            assert_eq!(cert.termination, kproof_spec::TerminationStatus::Proven);
        }
        // Reject invalid non-xmm vector sources on vpbroadcastd/vpmovzxbd/vpmovzxbq.
        for bad_line in [
            "vpbroadcastd zmm19, zmm16",
            "vpmovzxbd zmm21, zmm16",
            "vpmovzxbq zmm22, zmm16",
        ] {
            let bad = ergonomics_kasm.replace("vpbroadcastd zmm19, xmm16", bad_line);
            assert!(
                kproof_encode::parse_kasm_text(&bad, kproof_spec::Abi::Win64).is_err(),
                "expected parse error for `{bad_line}`"
            );
        }
    }

    #[test]
    fn v019_evex_high_xmm_ymm_sweep() {
        // 1. Verify high-reg (`xmm16..27` / `ymm16..27`) automatic EVEX lowering across all
        //    EVEX-capable XMM/YMM instructions on BOTH Win64 and SysV64.
        let evex_sweep_kasm = r#"
kernel v019_evex_high_xmm_ymm_sweep
abi portable
features avx2, fma, f16c, avx512f, avx512bw, avx512dq, avx512vl
returns void
region src ro elem=1 len=n disjoint=dst
region dst rw elem=1 len=n disjoint=src
param ctx ctx {
  +0  src ptr(src)
  +8  dst ptr(dst)
  +16 n   u64(64..=4096)
}
let p_src = arg1
let p_dst = arg2
entry:
  ld64 p_src, [arg0 + @off(src)]
  ld64 p_dst, [arg0 + @off(dst)]
  # Loads, moves, broadcasts, widening extends into xmm16..23 / ymm16..23
  vmovups xmm16, [p_src]
  vmovups ymm17, [p_src]
  vmovups xmm18, xmm16
  vmovups ymm19, ymm17
  vmovupd xmm20, [p_src]
  vmovupd ymm21, [p_src]
  vmovupd ymm22, ymm21
  vpbroadcastb xmm23, xmm16
  vpbroadcastb ymm23, xmm16
  vpbroadcastw xmm23, [p_src]
  vpbroadcastw ymm23, xmm16
  vpbroadcastq xmm24, [p_src]
  vpbroadcastq ymm24, xmm24
  vbroadcastsd ymm25, [p_src]
  vbroadcastsd ymm25, xmm20
  vpmovzxdq xmm26, [p_src]
  vpmovzxdq ymm26, xmm16
  vpmovsxbw xmm26, [p_src]
  vpmovsxbw ymm26, xmm16
  vpmovzxbw xmm26, [p_src]
  vpmovzxbw ymm26, xmm16
  vpmovsxwd xmm26, [p_src]
  vpmovsxwd ymm26, xmm16
  vpmovzxwd xmm26, [p_src]
  vpmovzxwd ymm26, xmm16
  vpmovsxbd xmm26, [p_src]
  vpmovsxbd ymm26, xmm16
  vpmovsxwq xmm26, [p_src]
  vpmovsxwq ymm26, xmm16
  # Integer ALU, byte/word ALU, shuffles, shifts, aligns on xmm/ymm >= 16
  vpaddd ymm17, ymm17, ymm19
  vpsubd ymm17, ymm17, ymm26
  vpaddq ymm17, ymm17, ymm24
  vpsubq ymm17, ymm17, ymm24
  vpmulld ymm17, ymm17, ymm19
  vpmuludq ymm17, ymm17, ymm19
  vpminsd ymm17, ymm17, ymm19
  vpmaxsd ymm17, ymm17, ymm19
  vpminud ymm17, ymm17, ymm19
  vpmaxud ymm17, ymm17, ymm19
  vpaddw ymm17, ymm17, ymm23
  vpsubw ymm17, ymm17, ymm23
  vpmullw ymm17, ymm17, ymm23
  vpabsb ymm17, ymm17
  vpackuswb ymm17, ymm17, ymm23
  vpunpcklbw ymm17, ymm17, ymm23
  vpunpckhbw ymm17, ymm17, ymm23
  vpmaxub ymm17, ymm17, ymm23
  vpminub ymm17, ymm17, ymm23
  vpsubusb ymm17, ymm17, ymm23
  vpaddusb ymm17, ymm17, ymm23
  vpermd ymm17, ymm17, ymm19
  vpermq ymm17, ymm17, 0x1B
  vpshufb xmm16, xmm16, xmm18
  vpshufb ymm17, ymm17, ymm19
  vpshufd xmm16, xmm16, 0x4E
  vpshufd ymm17, ymm17, 0xB1
  vpslld ymm17, ymm17, 1
  vpsrld ymm17, ymm17, 1
  vpsllq ymm17, ymm17, 1
  vpsrlq ymm17, ymm17, 1
  vpsllw ymm17, ymm17, 1
  vpsrlw ymm17, ymm17, 1
  vpsraw ymm17, ymm17, 1
  vpsrldq xmm16, xmm16, 4
  vpsrldq ymm17, ymm17, 4
  vpalignr xmm16, xmm18, xmm16, 8
  vpalignr ymm17, ymm19, ymm17, 8
  vmovshdup xmm16, xmm16
  vmovshdup ymm17, ymm17
  vmovhlps xmm16, xmm16, xmm18
  # Float/double ALU, logicals, conversions, FMA on xmm/ymm >= 16
  vaddps ymm17, ymm17, ymm19
  vsubps ymm17, ymm17, ymm19
  vmulps ymm17, ymm17, ymm19
  vdivps ymm17, ymm17, ymm19
  vminps ymm17, ymm17, ymm19
  vmaxps ymm17, ymm17, ymm19
  vsqrtps ymm17, ymm17
  vcvttps2dq ymm17, ymm17
  vcvtdq2ps ymm17, ymm17
  vcvtps2pd ymm21, xmm16
  vcvtps2pd ymm21, [p_src]
  vcvtdq2pd ymm21, xmm16
  vcvtdq2pd ymm21, [p_src]
  vcvtpd2ps xmm16, ymm21
  vcvttpd2dq xmm16, ymm21
  vcvtsd2ss xmm16, xmm16, xmm20
  vcvtss2sd xmm20, xmm20, xmm16
  vcvtph2ps ymm17, xmm16
  vcvtph2ps ymm17, [p_src]
  vcvtps2ph xmm16, ymm17, 0
  vcvtps2ph [p_dst], ymm17, 0
  vandps ymm17, ymm17, ymm19
  vandnps ymm17, ymm17, ymm19
  vorps ymm17, ymm17, ymm19
  vxorps ymm17, ymm17, ymm19
  vandpd ymm21, ymm21, ymm22
  vandnpd ymm21, ymm21, ymm22
  vorpd ymm21, ymm21, ymm22
  vxorpd ymm21, ymm21, ymm22
  vaddpd ymm21, ymm21, ymm22
  vsubpd ymm21, ymm21, ymm22
  vmulpd ymm21, ymm21, ymm22
  vdivpd ymm21, ymm21, ymm22
  vminpd ymm21, ymm21, ymm22
  vmaxpd ymm21, ymm21, ymm22
  vsqrtpd ymm21, ymm21
  vaddsd xmm20, xmm20, xmm24
  vsubsd xmm20, xmm20, xmm24
  vmulsd xmm20, xmm20, xmm24
  vdivsd xmm20, xmm20, xmm24
  vminsd xmm20, xmm20, xmm24
  vmaxsd xmm20, xmm20, xmm24
  vsqrtsd xmm20, xmm20, xmm24
  vfmadd231ps ymm17, ymm19, ymm23
  vfmadd231ps ymm17, ymm19, [p_src]
  vfmsub231ps ymm17, ymm19, ymm23
  vfnmadd231ps ymm17, ymm19, ymm23
  vfnmsub231ps ymm17, ymm19, ymm23
  vfmadd213ps ymm17, ymm19, ymm23
  vfmsub213ps ymm17, ymm19, ymm23
  vfnmadd213ps ymm17, ymm19, ymm23
  vfnmsub213ps ymm17, ymm19, ymm23
  vfmadd231pd ymm21, ymm22, ymm25
  vfmsub231pd ymm21, ymm22, ymm25
  vfnmadd231pd ymm21, ymm22, ymm25
  vfnmsub231pd ymm21, ymm22, ymm25
  vfmadd213pd ymm21, ymm22, ymm25
  vfmsub213pd ymm21, ymm22, ymm25
  vfnmadd213pd ymm21, ymm22, ymm25
  vfnmsub213pd ymm21, ymm22, ymm25
  vfmadd231sd xmm20, xmm24, xmm16
  vfmsub231sd xmm20, xmm24, xmm16
  vfnmadd231sd xmm20, xmm24, xmm16
  vmovups [p_dst], ymm17
  vmovupd [p_dst + 32], ymm21
  vzeroupper
  ret
"#;
        for target in [kproof_spec::Abi::Win64, kproof_spec::Abi::SysV64] {
            let (m, bytes, proof, smap) =
                kproof_encode::encode_kasm_text_with_map(evex_sweep_kasm, target)
                    .expect("encode v019_evex_high_xmm_ymm_sweep");
            let cert = kproof_verify::verify(&bytes, &m.contract, &proof).unwrap_or_else(|d| {
                panic!(
                    "v019_evex_high_xmm_ymm_sweep verify failed on {target:?}:\n{}",
                    smap.format_diagnostic(&d)
                )
            });
            assert_eq!(cert.termination, kproof_spec::TerminationStatus::Proven);
        }

        // Verify `vmovdqu` store with high XMM/YMM (`>= 16`) emits `vmovdqu32` (needs only
        // `avx512f, avx512vl` — NOT `avx512bw`).
        let vmovdqu32_store_kasm = r#"
kernel v019_vmovdqu32_store_no_bw
abi portable
features avx512f, avx512vl
returns void
region src ro elem=1 len=n disjoint=dst
region dst rw elem=1 len=n disjoint=src
param ctx ctx {
  +0  src ptr(src)
  +8  dst ptr(dst)
  +16 n   u64(64..=4096)
}
entry:
  ld64 arg1, [arg0 + @off(src)]
  ld64 arg2, [arg0 + @off(dst)]
  vmovdqu xmm16, [arg1]
  vmovdqu ymm17, [arg1 + 16]
  vmovdqu [arg2], xmm16
  vmovdqu [arg2 + 16], ymm17
  vzeroupper
  ret
"#;
        for target in [kproof_spec::Abi::Win64, kproof_spec::Abi::SysV64] {
            let (m, bytes, proof, smap) =
                kproof_encode::encode_kasm_text_with_map(vmovdqu32_store_kasm, target)
                    .expect("encode v019_vmovdqu32_store_no_bw");
            kproof_verify::verify(&bytes, &m.contract, &proof).unwrap_or_else(|d| {
                panic!(
                    "v019_vmovdqu32_store_no_bw verify failed on {target:?}:\n{}",
                    smap.format_diagnostic(&d)
                )
            });
        }

    }
}
