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

/// Optional validated Python/host SDK marshalling hints carried alongside a `.kbin` bundle.
/// Strictly type-checked and contract-validated on import; never trusted for memory safety.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SdkMeta {
    #[serde(default)]
    pub(crate) param_order: Vec<String>,
    #[serde(default)]
    pub(crate) f64_scalars: Vec<String>,
    #[serde(default)]
    returns_f64: bool,
    #[serde(default)]
    pub(crate) reduce_op: Option<String>,
    #[serde(default)]
    reduce_len_param: Option<String>,
    #[serde(default)]
    compact_ptrs: Vec<String>,
    #[serde(default)]
    compact_len_param: Option<String>,
    #[serde(default)]
    ptr_dtypes: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    auto_parallel_void_param: Option<String>,
    #[serde(default)]
    void_parallel_forbidden: bool,
    #[serde(default)]
    pub(crate) full_overwrite_outputs: Vec<String>,
    #[serde(default)]
    streaming: bool,
    #[serde(default)]
    pub(crate) work_terms: Vec<kproof_lang::WorkTerm>,
}

impl From<&KernelDslMetadata> for SdkMeta {
    fn from(m: &KernelDslMetadata) -> Self {
        Self {
            param_order: m.param_order.clone(),
            f64_scalars: m.f64_scalars.clone(),
            returns_f64: m.returns_f64,
            reduce_op: m.reduce_op.clone(),
            reduce_len_param: m.reduce_len_param.clone(),
            compact_ptrs: m.compact_ptrs.clone(),
            compact_len_param: m.compact_len_param.clone(),
            ptr_dtypes: m.ptr_dtypes.clone(),
            auto_parallel_void_param: m.auto_parallel_void_param.clone(),
            void_parallel_forbidden: m.void_parallel_forbidden,
            full_overwrite_outputs: m.full_overwrite_outputs.clone(),
            streaming: m.streaming,
            work_terms: m.work_terms.clone(),
        }
    }
}

/// Self-contained portable verified `.kbin` bundle (machine bytes + contract + proof map + SHA-256 certificate).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct KproofBundle {
    pub(crate) format_version: u32,
    pub(crate) policy_version: String,
    pub(crate) certificate: VerificationCertificate,
    pub(crate) artifact: CandidateArtifact,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) sdk_meta: Option<SdkMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) sdk_meta_sha256: Option<String>,
}

pub(crate) fn compute_sdk_meta_sha256(meta: &SdkMeta) -> Option<String> {
    serde_json::to_vec(meta).ok().map(|b| sha256_bytes(&b))
}

pub(crate) fn validate_sdk_meta(meta: &SdkMeta, contract: &Contract) -> Result<(), String> {
    let any_meta = !meta.param_order.is_empty()
        || !meta.f64_scalars.is_empty()
        || meta.returns_f64
        || meta.reduce_op.is_some()
        || meta.reduce_len_param.is_some()
        || !meta.compact_ptrs.is_empty()
        || meta.compact_len_param.is_some()
        || !meta.ptr_dtypes.is_empty()
        || meta.auto_parallel_void_param.is_some()
        || meta.void_parallel_forbidden
        || !meta.full_overwrite_outputs.is_empty()
        || meta.streaming
        || !meta.work_terms.is_empty();
    if !any_meta {
        return Ok(());
    }
    if meta.param_order.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta.param_order exceeds limit {MAX_CTX_FIELDS}"));
    }
    if meta.f64_scalars.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta.f64_scalars exceeds limit {MAX_CTX_FIELDS}"));
    }
    if meta.compact_ptrs.len() > MAX_PAR_PTRS {
        return Err(format!("sdk_meta.compact_ptrs exceeds limit {MAX_PAR_PTRS}"));
    }
    if meta.ptr_dtypes.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta.ptr_dtypes exceeds limit {MAX_CTX_FIELDS}"));
    }
    if meta.full_overwrite_outputs.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta.full_overwrite_outputs exceeds limit {MAX_CTX_FIELDS}"));
    }
    if contract.params.len() != 1 {
        return Err("sdk_meta requires a single ContextStruct parameter".into());
    }
    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        return Err("sdk_meta requires a ContextStruct contract".into());
    };
    if fields.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta ContextStruct exceeds {MAX_CTX_FIELDS}-field limit"));
    }
    if !meta.param_order.is_empty() {
        if meta.param_order.len() != fields.len() {
            return Err(format!(
                "sdk_meta.param_order length ({}) != contract field count ({})",
                meta.param_order.len(),
                fields.len()
            ));
        }
        let mut seen_po = std::collections::HashSet::new();
        for pname in &meta.param_order {
            if !seen_po.insert(pname.as_str()) {
                return Err(format!("duplicate entry '{pname}' in sdk_meta.param_order"));
            }
            if !fields.iter().any(|f| &f.name == pname) {
                return Err(format!(
                    "sdk_meta.param_order references unknown field '{pname}'"
                ));
            }
        }
    }
    let mut seen_f64 = std::collections::HashSet::new();
    for name in &meta.f64_scalars {
        if !seen_f64.insert(name.as_str()) {
            return Err(format!("duplicate entry '{name}' in sdk_meta.f64_scalars"));
        }
        let Some(f) = fields.iter().find(|f| &f.name == name) else {
            return Err(format!("sdk_meta.f64_scalars references unknown field '{name}'"));
        };
        if !matches!(
            f.kind,
            CtxFieldKind::Scalar64 {
                min_u64: 0,
                max_u64: u64::MAX
            }
        ) {
            return Err(format!(
                "sdk_meta.f64_scalars '{name}' must be an unbounded Scalar64 (0..=u64::MAX) field"
            ));
        }
        if contract.regions.iter().any(|r| &r.len_param == name) {
            return Err(format!(
                "sdk_meta.f64_scalars cannot include length parameter '{name}'"
            ));
        }
    }
    if meta.returns_f64 && !matches!(contract.returns, ReturnDecl::Scalar { bits: 64 }) {
        return Err("sdk_meta.returns_f64 requires a 64-bit scalar return contract".into());
    }
    let shared_len_param: Option<&str> = {
        let mut iter = contract.regions.iter().map(|r| r.len_param.as_str());
        match iter.next() {
            Some(first) if !first.is_empty() && iter.all(|lp| lp == first) => Some(first),
            _ => None,
        }
    };
    if let Some(ref op) = meta.reduce_op {
        let is_generic = matches!(op.as_str(), "sum" | "min" | "max");
        let is_f32 = matches!(op.as_str(), "sum_f32" | "min_f32" | "max_f32");
        let is_f64 = matches!(op.as_str(), "sum_f64" | "min_f64" | "max_f64");
        let is_u64 = matches!(op.as_str(), "sum_u64" | "min_u64" | "max_u64");
        if !is_generic && !is_f32 && !is_f64 && !is_u64 {
            return Err(format!("unknown sdk_meta.reduce_op '{op}'"));
        }
        if is_generic
            && !matches!(
                contract.returns,
                ReturnDecl::Float32 | ReturnDecl::Scalar { bits: 64 }
            )
        {
            return Err(format!(
                "sdk_meta.reduce_op '{op}' requires f32 or 64-bit scalar return contract"
            ));
        }
        if is_f32 && (contract.returns != ReturnDecl::Float32 || meta.returns_f64) {
            return Err(format!("sdk_meta.reduce_op '{op}' requires f32 return contract"));
        }
        if is_f64
            && (!matches!(contract.returns, ReturnDecl::Scalar { bits: 64 }) || !meta.returns_f64)
        {
            return Err(format!(
                "sdk_meta.reduce_op '{op}' requires 64-bit scalar return contract with returns_f64=true"
            ));
        }
        if is_u64
            && (!matches!(contract.returns, ReturnDecl::Scalar { bits: 64 }) || meta.returns_f64)
        {
            return Err(format!(
                "sdk_meta.reduce_op '{op}' requires 64-bit integer scalar return contract (returns_f64=false)"
            ));
        }
        if contract.regions.iter().any(|r| r.perm == RegionPerm::ReadWrite) {
            return Err("sdk_meta.reduce_op is not allowed on kernels with ReadWrite regions".into());
        }
        if let Some(ref lp) = meta.reduce_len_param {
            let Some(lf) = fields.iter().find(|f| &f.name == lp) else {
                return Err(format!("sdk_meta.reduce_len_param references unknown field '{lp}'"));
            };
            if !matches!(lf.kind, CtxFieldKind::Scalar64 { .. }) {
                return Err(format!("sdk_meta.reduce_len_param '{lp}' is not a Scalar64 field"));
            }
            if !contract.regions.iter().any(|r| &r.len_param == lp) {
                return Err(format!(
                    "sdk_meta.reduce_len_param '{lp}' is not referenced by any contract region"
                ));
            }
        } else if contract.regions.is_empty() || shared_len_param.is_none() {
            return Err("sdk_meta.reduce_op requires non-empty regions sharing one len_param (or explicit reduce_len_param)".into());
        }
    } else if meta.reduce_len_param.is_some() {
        return Err("sdk_meta.reduce_len_param requires sdk_meta.reduce_op".into());
    }
    if !meta.compact_ptrs.is_empty() {
        if meta.reduce_op.is_some() {
            return Err("sdk_meta cannot combine reduce_op and compact_ptrs".into());
        }
        if !matches!(contract.returns, ReturnDecl::Scalar { bits: 64 }) || meta.returns_f64 {
            return Err(
                "sdk_meta.compact_ptrs requires a 64-bit unsigned scalar count return contract (returns_f64=false)"
                    .into(),
            );
        }
        let target_lp: Option<&str> = if let Some(ref lp) = meta.compact_len_param {
            let Some(lf) = fields.iter().find(|f| &f.name == lp) else {
                return Err(format!("sdk_meta.compact_len_param references unknown field '{lp}'"));
            };
            if !matches!(lf.kind, CtxFieldKind::Scalar64 { .. }) {
                return Err(format!("sdk_meta.compact_len_param '{lp}' is not a Scalar64 field"));
            }
            Some(lp.as_str())
        } else {
            shared_len_param
        };
        let Some(clp) = target_lp else {
            return Err("sdk_meta.compact_ptrs requires all regions to share a single len_param (or explicit compact_len_param)".into());
        };
        let mut seen_cmp = std::collections::HashSet::new();
        for pname in &meta.compact_ptrs {
            if !seen_cmp.insert(pname.as_str()) {
                return Err(format!("duplicate entry '{pname}' in sdk_meta.compact_ptrs"));
            }
            let Some(f) = fields.iter().find(|f| &f.name == pname) else {
                return Err(format!("sdk_meta.compact_ptrs references unknown field '{pname}'"));
            };
            let CtxFieldKind::Ptr { ref region } = f.kind else {
                return Err(format!("sdk_meta.compact_ptrs '{pname}' is not a Ptr field"));
            };
            let Some(rd) = contract.region(region) else {
                return Err(format!("sdk_meta.compact_ptrs missing region '{region}'"));
            };
            if rd.perm != RegionPerm::ReadWrite {
                return Err(format!("sdk_meta.compact_ptrs '{pname}' must be a ReadWrite region"));
            }
            if rd.len_param != clp {
                return Err(format!(
                    "sdk_meta.compact_ptrs '{pname}' len_param '{}' != compact_len_param '{clp}'",
                    rd.len_param
                ));
            }
        }
        // Every ReadWrite region in a compacting kernel must be governed by `clp` so
        // chunk-splitting cannot race on an unsplit ReadWrite buffer governed by another length.
        for r in &contract.regions {
            if r.perm == RegionPerm::ReadWrite && r.len_param != clp {
                return Err(format!(
                    "sdk_meta.compact_ptrs requires all ReadWrite regions to share compact_len_param '{clp}' (region '{}' uses '{}')",
                    r.id, r.len_param
                ));
            }
        }
    } else if meta.compact_len_param.is_some() {
        return Err("sdk_meta.compact_len_param requires non-empty sdk_meta.compact_ptrs".into());
    }
    for (pname, dt) in &meta.ptr_dtypes {
        let Some(f) = fields.iter().find(|f| &f.name == pname) else {
            return Err(format!("sdk_meta.ptr_dtypes references unknown field '{pname}'"));
        };
        let CtxFieldKind::Ptr { ref region } = f.kind else {
            return Err(format!("sdk_meta.ptr_dtypes '{pname}' is not a Ptr field"));
        };
        let Some(rd) = contract.region(region) else {
            return Err(format!("sdk_meta.ptr_dtypes missing region '{region}'"));
        };
        let expected_sz: u64 = match dt.as_str() {
            "u8" => 1,
            "f32" | "u32" => 4,
            "f64" => 8,
            _ => return Err(format!("unknown sdk_meta.ptr_dtypes value '{dt}' for '{pname}'")),
        };
        if rd.elem_size != expected_sz {
            return Err(format!(
                "sdk_meta.ptr_dtypes '{pname}'='{dt}' ({expected_sz}B) disagrees with contract elem_size {}B",
                rd.elem_size
            ));
        }
    }
    if meta.void_parallel_forbidden && meta.auto_parallel_void_param.is_some() {
        return Err("sdk_meta cannot set both void_parallel_forbidden and auto_parallel_void_param".into());
    }
    if let Some(ref lp) = meta.auto_parallel_void_param {
        if contract.returns != ReturnDecl::Void {
            return Err("sdk_meta.auto_parallel_void_param requires a void return contract".into());
        }
        let Some(lf) = fields.iter().find(|f| &f.name == lp) else {
            return Err(format!("sdk_meta.auto_parallel_void_param references unknown field '{lp}'"));
        };
        if !matches!(lf.kind, CtxFieldKind::Scalar64 { .. }) {
            return Err(format!("sdk_meta.auto_parallel_void_param '{lp}' is not a Scalar64 field"));
        }
        let rw_regions: Vec<_> = contract
            .regions
            .iter()
            .filter(|r| r.perm == RegionPerm::ReadWrite)
            .collect();
        if rw_regions.is_empty() || !rw_regions.iter().all(|r| &r.len_param == lp) {
            return Err(format!(
                "sdk_meta.auto_parallel_void_param '{lp}' must match len_param of all ReadWrite regions"
            ));
        }
    }
    let mut seen_fo = std::collections::HashSet::new();
    for pname in &meta.full_overwrite_outputs {
        if !seen_fo.insert(pname.as_str()) {
            return Err(format!(
                "duplicate entry '{pname}' in sdk_meta.full_overwrite_outputs"
            ));
        }
        let Some(f) = fields.iter().find(|f| &f.name == pname) else {
            return Err(format!(
                "sdk_meta.full_overwrite_outputs references unknown field '{pname}'"
            ));
        };
        let CtxFieldKind::Ptr { ref region } = f.kind else {
            return Err(format!(
                "sdk_meta.full_overwrite_outputs '{pname}' is not a Ptr field"
            ));
        };
        let Some(rd) = contract.region(region) else {
            return Err(format!(
                "sdk_meta.full_overwrite_outputs missing region '{region}'"
            ));
        };
        if rd.perm != RegionPerm::ReadWrite {
            return Err(format!(
                "sdk_meta.full_overwrite_outputs '{pname}' must be a ReadWrite region"
            ));
        }
    }
    if meta.work_terms.len() > MAX_CTX_FIELDS {
        return Err(format!("sdk_meta.work_terms exceeds limit {MAX_CTX_FIELDS}"));
    }
    for term in &meta.work_terms {
        if term.factors.len() > 16 {
            return Err("sdk_meta.work_terms factor depth exceeds limit 16".into());
        }
        if term.const_mult == 0 {
            return Err("sdk_meta.work_terms const_mult must be >= 1".into());
        }
        for fname in &term.factors {
            let Some(f) = fields.iter().find(|f| &f.name == fname) else {
                return Err(format!(
                    "sdk_meta.work_terms references unknown field '{fname}'"
                ));
            };
            if !matches!(f.kind, CtxFieldKind::Scalar64 { .. }) {
                return Err(format!(
                    "sdk_meta.work_terms factor '{fname}' is not a Scalar64 field"
                ));
            }
        }
    }
    Ok(())
}

/// Export a registered kernel as a self-contained portable `.kbin` JSON bundle
/// (machine bytes + contract + proof map + SHA-256 certificate). Returns NULL on error.
#[no_mangle]
pub unsafe extern "C" fn kproof_export_bundle_json(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_export_bundle_json");
            return std::ptr::null();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null();
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("no exportable bundle recorded for '{key_str}'"));
            return std::ptr::null();
        };
        let Some(bundle) = entry.export_bundle() else {
            set_last_error(format!("no exportable bundle recorded for '{key_str}'"));
            return std::ptr::null();
        };
        match serde_json::to_string(bundle) {
            Ok(json) => {
                clear_last_error();
                set_last_str(json)
            }
            Err(e) => {
                set_last_error(format!("failed to serialize bundle: {e}"));
                std::ptr::null()
            }
        }
    })
}

/// Register a portable `.kbin` bundle JSON string under `key`: verifies SHA-256 integrity,
/// policy version, ABI match, `sdk_meta` schema, and ALWAYS independently re-runs `kproof-verify` before W^X mapping!
#[no_mangle]
pub unsafe extern "C" fn kproof_register_bundle_str(
    reg: *mut KproofRegistry,
    key: *const c_char,
    bundle_json: *const c_char,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k), Some(b)) = (lookup_registry(reg), key.as_ref(), bundle_json.as_ref()) else {
            set_last_error("null or invalid argument to kproof_register_bundle_str");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Ok(json_str) = CStr::from_ptr(b).to_str() else {
            set_last_error("bundle_json is not valid UTF-8");
            return -2;
        };
        if json_str.len() > MAX_JSON_INPUT_BYTES {
            set_last_error("bundle JSON exceeds 512 KiB safety limit");
            return -3;
        }
        let mut bundle: KproofBundle = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(format!("invalid .kbin bundle JSON: {e}"));
                return -3;
            }
        };
        if bundle.format_version != KPROOF_BUNDLE_FORMAT_VERSION {
            set_last_error(format!(
                "unsupported .kbin format_version {} (expected {KPROOF_BUNDLE_FORMAT_VERSION})",
                bundle.format_version
            ));
            return -3;
        }
        if bundle.policy_version != POLICY_VERSION
            || bundle.certificate.policy_version != POLICY_VERSION
        {
            set_last_error(format!(
                "bundle policy_version '{}' does not match active TCB policy '{POLICY_VERSION}'",
                bundle.policy_version
            ));
            return -3;
        }
        if bundle.artifact.arch != bundle.artifact.contract.arch() {
            set_last_error(format!(
                "bundle artifact.arch '{}' does not match contract arch '{}'",
                bundle.artifact.arch,
                bundle.artifact.contract.arch()
            ));
            return -3;
        }
        if bundle.artifact.contract.abi != Abi::host_native() {
            set_last_error(format!(
                "bundle ABI {:?} does not match host ABI {:?}",
                bundle.artifact.contract.abi,
                Abi::host_native()
            ));
            return -3;
        }
        if let Err(d) = bundle.artifact.contract.validate() {
            set_last_error(format!("invalid bundle contract: [{:?}] {}", d.code, d.message));
            return -3;
        }
        if let Some(ref meta) = bundle.sdk_meta {
            if let Err(msg) = validate_sdk_meta(meta, &bundle.artifact.contract) {
                set_last_error(format!("invalid .kbin sdk_meta: {msg}"));
                return -3;
            }
            let Some(ref expected_hash) = bundle.sdk_meta_sha256 else {
                set_last_error(
                    "bundle integrity check failed (sdk_meta present without sdk_meta_sha256)",
                );
                return -3;
            };
            let actual = compute_sdk_meta_sha256(meta).unwrap_or_default();
            if actual != *expected_hash {
                set_last_error(
                    "bundle integrity check failed (sdk_meta SHA-256 tamper detected!)",
                );
                return -3;
            }
        } else if bundle.sdk_meta_sha256.is_some() {
            set_last_error(
                "bundle integrity check failed (sdk_meta_sha256 present without sdk_meta)",
            );
            return -3;
        }
        let code = match bundle.artifact.decode_bytes() {
            Ok(c) => c,
            Err(d) => {
                set_last_error(format!(
                    "bundle code decode failed: [{:?}] {}",
                    d.code, d.message
                ));
                return -3;
            }
        };
        // Fast code-bytes tamper check (~0.2 us) before full TCB re-verification.
        // `select_best_with_override` runs `kproof_verify::verify` once, computing authoritative
        // contract/proof/cache_key SHA-256 digests without redundant pre-verify JSON serialization.
        if sha256_bytes(&code) != bundle.certificate.code_sha256 {
            set_last_error_owned(
                kproof_spec::ErrorOwner::HostPolicy,
                "bundle integrity check failed (code SHA-256 tamper detected!)",
            );
            return -3;
        }
        // Verify independently BEFORE mutating registry!
        let vk = match KernelDispatcher::select_best_with_override(
            &[(&code, &bundle.artifact.contract, &bundle.artifact.proof_map)],
            r.tier(),
        ) {
            Ok(v) => Arc::new(v),
            Err(e) => {
                set_last_error_owned(e.owner(), format!("bundle TCB re-verification failed: {e}"));
                return -4;
            }
        };
        let cert = vk.certificate();
        if cert.cache_key != bundle.certificate.cache_key
            || cert.code_sha256 != bundle.certificate.code_sha256
            || cert.contract_sha256 != bundle.certificate.contract_sha256
            || cert.proof_sha256 != bundle.certificate.proof_sha256
            || cert.policy_version != bundle.certificate.policy_version
            || cert.arch != bundle.certificate.arch
            || cert.abi != bundle.certificate.abi
            || cert.required_features != bundle.certificate.required_features
            || cert.instruction_count != bundle.certificate.instruction_count
            || cert.code_bytes != bundle.certificate.code_bytes
            || cert.loop_count != bundle.certificate.loop_count
            || cert.safety != bundle.certificate.safety
            || cert.termination != bundle.certificate.termination
            || cert.equivalence != bundle.certificate.equivalence
        {
            set_last_error("bundle integrity check failed (certificate/SHA-256 tamper detected!)");
            return -3;
        }
        // Replace untrusted incoming certificate struct with freshly TCB-computed certificate.
        // Also strip unverified `full_overwrite_outputs` hints from external `.kbin` metadata so
        // callers never allocate uninitialized memory based on an untrusted bundle (`B9`), and
        // recompute `sdk_meta_sha256` to keep any subsequent re-export internally consistent.
        bundle.certificate = cert.clone();
        if let Some(ref mut meta) = bundle.sdk_meta {
            if !meta.full_overwrite_outputs.is_empty() {
                meta.full_overwrite_outputs.clear();
                bundle.sdk_meta_sha256 = compute_sdk_meta_sha256(meta);
            }
        }
        let audit_in = LazyPerfAuditInput {
            code,
            proof_map: bundle.artifact.proof_map.clone(),
            smap: None,
        };
        r.insert_entry(
            key_str.to_string(),
            RegisteredEntry::new(vk, Some(audit_in), Some(bundle), None),
        );
        clear_last_error();
        0
    })
}
