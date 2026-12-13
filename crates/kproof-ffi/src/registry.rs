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

/// Return the C ABI version number compiled into this library (matches `KPROOF_ABI_VERSION` in `kproof.h`).
#[no_mangle]
pub extern "C" fn kproof_abi_version() -> u32 {
    ffi_catch(0, || KPROOF_ABI_VERSION)
}

/// Return the deterministic 64-hex SHA-256 build fingerprint (`kproof.h` + `POLICY_VERSION` + crate version).
/// Points to an immutable static string; safe to read concurrently across threads.
#[no_mangle]
pub extern "C" fn kproof_build_id() -> *const c_char {
    KPROOF_BUILD_ID_CSTR.as_ptr() as *const c_char
}

/// Return the active worker count configured for the native `FastPool` (honors `KPROOF_THREADS` and `kproof_set_pool_workers`).
/// Does NOT spawn background worker threads or pin the shared library.
#[no_mangle]
pub extern "C" fn kproof_pool_workers() -> usize {
    ffi_catch(1, || FastPool::query_effective_workers())
}

/// Dynamically cap active worker threads used by the native `FastPool` (`0` resets to default `max_workers`).
/// Returns the resulting active worker count (`1..=max_workers`).
/// Does NOT eagerly spawn background worker threads if the pool has not been initialized yet.
#[no_mangle]
pub extern "C" fn kproof_set_pool_workers(workers: usize) -> usize {
    ffi_catch(1, || {
        let w = FastPool::configure_workers(workers);
        clear_last_error();
        w
    })
}

/// Return a NUL-terminated JSON string reporting native `FastPool` worker capacity and dispatch telemetry.
/// Does NOT spawn background worker threads or pin the shared library.
#[no_mangle]
pub extern "C" fn kproof_pool_stats_json() -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (max_w, active_w, total_d, par_d, inline_f) = FastPool::query_stats();
        let stats = serde_json::json!({
            "max_workers": max_w,
            "active_workers": active_w,
            "total_dispatches": total_d,
            "parallel_dispatches": par_d,
            "inline_fallbacks": inline_f,
        });
        clear_last_error();
        set_last_str(stats.to_string())
    })
}

/// Return a NUL-terminated UTF-8 string describing the most recent error on the calling thread.
#[no_mangle]
pub extern "C" fn kproof_last_error() -> *const c_char {
    ffi_catch(EMPTY_CSTR.as_ptr() as *const c_char, || {
        let is_set = LAST_ERR_SET.try_with(|f| f.get()).unwrap_or(false);
        if is_set {
            LAST_ERR
                .try_with(|cell| {
                    cell.try_borrow()
                        .map(|s| s.as_ptr())
                        .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
                })
                .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
        } else {
            EMPTY_CSTR.as_ptr() as *const c_char
        }
    })
}

/// Create a new empty verified kernel registry (must be freed with `kproof_registry_free`).
#[no_mangle]
pub extern "C" fn kproof_registry_new() -> *mut KproofRegistry {
    ffi_catch(std::ptr::null_mut(), || {
        clear_last_error();
        let reg = Arc::new(KproofRegistry {
            entries: RwLock::new(HashMap::new()),
            tier_override: RwLock::new(CpuTierOverride::Auto),
        });
        reg_handles().insert(reg) as *mut KproofRegistry
    })
}

/// Destroy a registry previously returned by `kproof_registry_new`.
/// Safe on null, stale, double-freed, or forged pointers (generational handle table).
#[no_mangle]
pub unsafe extern "C" fn kproof_registry_free(reg: *mut KproofRegistry) {
    ffi_catch((), || {
        let _ = reg_handles().remove(reg as usize);
    });
}

/// Transfer an already-verified immutable kernel entry from `src` to `dst` under `key` with zero
/// file reopening, zero re-parsing, and zero TOCTOU race. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn kproof_registry_transfer(
    dst: *mut KproofRegistry,
    src: *const KproofRegistry,
    key: *const c_char,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(d), Some(s), Some(k)) = (lookup_registry(dst), lookup_registry(src), key.as_ref()) else {
            set_last_error("null or invalid handle argument to kproof_registry_transfer");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Some(entry) = s.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered in source registry"));
            return -3;
        };
        d.insert_arc_entry(key_str.to_string(), entry);
        clear_last_error();
        0
    })
}

/// Override CPU dispatch tier (`0=Auto, 1=Scalar, 2=AVX2, 3=AVX-512`). Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn kproof_registry_set_tier(reg: *mut KproofRegistry, tier: c_int) -> c_int {
    ffi_catch(-99, || {
        let Some(r) = lookup_registry(reg) else {
            set_last_error("null or invalid registry handle");
            return -1;
        };
        let parsed = match tier {
            0 => CpuTierOverride::Auto,
            1 => CpuTierOverride::Scalar,
            2 => CpuTierOverride::Avx2,
            3 => CpuTierOverride::Avx512,
            _ => {
                set_last_error(format!("invalid tier override {tier} (expected 0..=3)"));
                return -2;
            }
        };
        *r.tier_override.write().unwrap_or_else(|e| e.into_inner()) = parsed;
        clear_last_error();
        0
    })
}

pub(crate) fn register_source(reg: &KproofRegistry, key: &str, src: &str) -> Result<(), String> {
    if src.len() > MAX_KASM_TEXT_BYTES {
        return Err(tag_error_owner(
            kproof_spec::ErrorOwner::HostPolicy,
            format!("source size ({} B) exceeds 4 MiB safety limit", src.len()),
        ));
    }
    let abi = Abi::host_native();
    let tier = reg.tier();
    let trimmed = src.trim_start();
    if trimmed.starts_with('{') {
        if src.len() > MAX_JSON_INPUT_BYTES {
            return Err(format!(
                "JSON kernel input ({} B) exceeds 512 KiB safety limit",
                src.len()
            ));
        }
        if let Ok(art) = serde_json::from_str::<kproof_spec::CandidateArtifact>(src) {
            if art.contract.abi != abi {
                return Err(format!(
                    "artifact ABI {:?} does not match host ABI {abi:?}",
                    art.contract.abi
                ));
            }
            let bytes = art
                .decode_bytes()
                .map_err(|d| format!("[{:?}] {}", d.code, d.message))?;
            let vk = Arc::new(
                KernelDispatcher::select_best_with_override(
                    &[(&bytes, &art.contract, &art.proof_map)],
                    tier,
                )
                .map_err(|e| tag_error_owner(e.owner(), e.to_string()))?,
            );
            let audit_in = LazyPerfAuditInput {
                code: bytes,
                proof_map: art.proof_map,
                smap: None,
            };
            reg.insert_entry(
                key.to_string(),
                RegisteredEntry::new(vk, Some(audit_in), None, None),
            );
            return Ok(());
        }
        if let Ok(module) = serde_json::from_str::<KasmModule>(src) {
            if module.contract.abi != abi {
                return Err(format!(
                    "KASM module ABI {:?} does not match host ABI {abi:?}",
                    module.contract.abi
                ));
            }
            let tmp = RuntimeRegistry::with_tier_override(tier);
            let vk = tmp
                .register_kasm_variants(key, &[&module])
                .map_err(|e| e.to_string())?;
            reg.insert_entry(key.to_string(), RegisteredEntry::new(vk, None, None, None));
            return Ok(());
        }
        let (module, bytes, proof) = encode_portable_kasm(src, abi)
            .map_err(|e| tag_error_owner(kproof_spec::ErrorOwner::Author, e))?;
        if module.contract.abi != abi {
            return Err(format!(
                "portable KASM ABI {:?} does not match host ABI {abi:?}",
                module.contract.abi
            ));
        }
        let vk = Arc::new(
            KernelDispatcher::select_best_with_override(
                &[(&bytes, &module.contract, &proof)],
                tier,
            )
            .map_err(|e| tag_error_owner(e.owner(), e.to_string()))?,
        );
        let audit_in = LazyPerfAuditInput {
            code: bytes,
            proof_map: proof,
            smap: None,
        };
        reg.insert_entry(
            key.to_string(),
            RegisteredEntry::new(vk, Some(audit_in), None, None),
        );
        Ok(())
    } else {
        let (module, bytes, proof, smap) = encode_kasm_text_with_map(src, abi)
            .map_err(|e| tag_error_owner(kproof_spec::ErrorOwner::Author, e))?;
        if module.contract.abi != abi {
            return Err(format!(
                "KASM ABI {:?} does not match host ABI {abi:?}",
                module.contract.abi
            ));
        }
        let vk = Arc::new(
            KernelDispatcher::select_best_with_override(
                &[(&bytes, &module.contract, &proof)],
                tier,
            )
            .map_err(|e| tag_error_owner(e.owner(), e.to_string()))?,
        );
        let audit_in = LazyPerfAuditInput {
            code: bytes,
            proof_map: proof,
            smap: Some(smap),
        };
        reg.insert_entry(
            key.to_string(),
            RegisteredEntry::new(vk, Some(audit_in), None, Some(src.to_string())),
        );
        Ok(())
    }
}

/// Return a NUL-terminated JSON string describing host CPU ISA features, ABI, worker pool, and verifier policy version.
#[no_mangle]
pub extern "C" fn kproof_host_info_json() -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (max_w, active_w, _, _, _) = FastPool::query_stats();
        let info = serde_json::json!({
            "policy_version": POLICY_VERSION,
            "abi_version": KPROOF_ABI_VERSION,
            "build_id": env!("KPROOF_BUILD_ID"),
            "abi": format!("{:?}", Abi::host_native()),
            "active_workers": active_w,
            "max_workers": max_w,
            "features": {
                "sse2": host_supports(CpuFeature::Sse2),
                "popcnt": host_supports(CpuFeature::Popcnt),
                "bmi1": host_supports(CpuFeature::Bmi1),
                "lzcnt": host_supports(CpuFeature::Lzcnt),
                "f16c": host_supports(CpuFeature::F16c),
                "avx2": host_supports(CpuFeature::Avx2),
                "fma": host_supports(CpuFeature::Fma),
                "avx512f": host_supports(CpuFeature::Avx512F),
                "avx512bw": host_supports(CpuFeature::Avx512Bw),
                "avx512dq": host_supports(CpuFeature::Avx512Dq),
                "avx512vl": host_supports(CpuFeature::Avx512Vl),
            }
        });
        clear_last_error();
        set_last_str(info.to_string())
    })
}

/// Compile `.kp` micro-kernel DSL source into BOTH AVX-512 and AVX2 `.kasm`, independently verify
/// both through `kproof-verify`, select the best variant matching the registry's CPU tier, and register under `key`.
#[no_mangle]
pub unsafe extern "C" fn kproof_register_kproof_str(
    reg: *mut KproofRegistry,
    key: *const c_char,
    source: *const c_char,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k), Some(s)) = (lookup_registry(reg), key.as_ref(), source.as_ref()) else {
            set_last_error("null or invalid argument to kproof_register_kproof_str");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Ok(src_str) = CStr::from_ptr(s).to_str() else {
            set_last_error("source is not valid UTF-8");
            return -2;
        };
        if src_str.len() > MAX_JSON_INPUT_BYTES {
            set_last_error_owned(
                kproof_spec::ErrorOwner::HostPolicy,
                "kproof DSL source exceeds 512 KiB safety limit",
            );
            return -3;
        }
        let prog = match parse_kproof(src_str) {
            Ok(p) => p,
            Err(e) => {
                set_last_error_owned(kproof_spec::ErrorOwner::Author, format!("parse error: {e}"));
                return -4;
            }
        };
        let dsl_meta = extract_kernel_metadata(&prog);
        let tier = r.tier();
        let try_512_first =
            !matches!(tier, CpuTierOverride::Avx2 | CpuTierOverride::Scalar)
                && host_supports(CpuFeature::Avx512F);
        let targets: &[Target] = if try_512_first {
            if tier == CpuTierOverride::Avx512 {
                &[Target::Avx512]
            } else {
                &[Target::Avx512, Target::Avx2]
            }
        } else {
            &[Target::Avx2]
        };
        let mut last_err = String::new();
        for &tgt in targets {
            let kasm = match compile_to_kasm(&prog, tgt) {
                Ok(k) => k,
                Err(e) => {
                    let owner = kproof_lang::classify_codegen_owner(&e);
                    last_err = tag_error_owner(owner, format!("codegen error: {e}"));
                    continue;
                }
            };
            let (module, bytes, proof, smap) = match encode_kasm_text_with_map(&kasm, Abi::host_native()) {
                Ok(v) => v,
                Err(e) => {
                    last_err = tag_error_owner(kproof_spec::ErrorOwner::Compiler, e);
                    continue;
                }
            };
            match KernelDispatcher::select_best_with_override(
                &[(&bytes, &module.contract, &proof)],
                tier,
            ) {
                Ok(vk_raw) => {
                    let vk = Arc::new(vk_raw);
                    let audit_in = LazyPerfAuditInput {
                        code: bytes,
                        proof_map: proof,
                        smap: Some(smap),
                    };
                    let candidate_sdk_meta = SdkMeta::from(&dsl_meta);
                    let validated_sdk_meta =
                        if validate_sdk_meta(&candidate_sdk_meta, &module.contract).is_ok() {
                            Some(candidate_sdk_meta)
                        } else {
                            None
                        };
                    r.insert_entry(
                        key_str.to_string(),
                        RegisteredEntry::with_dsl_meta(
                            vk,
                            Some(audit_in),
                            None,
                            validated_sdk_meta,
                            Some(kasm),
                            Some(dsl_meta),
                        ),
                    );
                    clear_last_error();
                    return 0;
                }
                Err(e) => {
                    last_err = tag_error_owner(e.owner(), e.to_string());
                }
            }
        }
        set_last_error(if last_err.is_empty() {
            "failed to compile and verify kproof kernel".to_string()
        } else {
            last_err
        });
        -4
    })
}

/// Compile `.kp` DSL source into `.kasm` text for `target` (`0 = AVX-512`, `1 = AVX2`), verify it,
/// and return a thread-local NUL-terminated `.kasm` string (or NULL on error; inspect `kproof_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn kproof_compile_kproof_to_kasm(
    source: *const c_char,
    target: c_int,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let Some(s) = source.as_ref() else {
            set_last_error("null source pointer");
            return std::ptr::null();
        };
        let Ok(src_str) = CStr::from_ptr(s).to_str() else {
            set_last_error("source is not valid UTF-8");
            return std::ptr::null();
        };
        if src_str.len() > MAX_JSON_INPUT_BYTES {
            set_last_error("kproof DSL source exceeds 512 KiB safety limit");
            return std::ptr::null();
        }
        let tgt = match target {
            0 => Target::Avx512,
            1 => Target::Avx2,
            _ => {
                set_last_error(format!(
                    "invalid target {target} (expected 0=AVX-512, 1=AVX2)"
                ));
                return std::ptr::null();
            }
        };
        match kproof_lang::compile_and_verify_target(src_str, tgt, Abi::host()) {
            Ok(v) => {
                clear_last_error();
                set_last_str(v.kasm_text)
            }
            Err(e) => {
                set_last_error(e.to_string());
                std::ptr::null()
            }
        }
    })
}

pub(crate) fn format_contract_json(vk: &VerifiedKernel) -> Result<String, &'static str> {
    let contract = vk.contract();

    let ret_str = match contract.returns {
        ReturnDecl::Void => "void",
        ReturnDecl::Float32 => "f32",
        ReturnDecl::Scalar { bits: 64 } => "u64",
        ReturnDecl::Scalar { bits: 32 } => "u32",
        ReturnDecl::Scalar { bits: 16 } => "u16",
        ReturnDecl::Scalar { bits: 8 } => "u8",
        ReturnDecl::Scalar { .. } => "u64",
    };

    let mut ctx_bytes = 0usize;
    let mut fields_json = Vec::new();
    if contract.params.len() > 1
        && contract
            .params
            .iter()
            .any(|p| matches!(p.kind, ParamKind::ContextStruct { .. }))
    {
        return Err(
            "multi-ContextStruct kernels are not representable as a single ContextStruct FFI schema",
        );
    }
    if let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) {
        for f in fields {
            let fsize = match f.kind {
                CtxFieldKind::Ptr { .. } | CtxFieldKind::Scalar64 { .. } => 8usize,
                CtxFieldKind::F32 => 4usize,
            };
            ctx_bytes = ctx_bytes.max(f.offset as usize + fsize);
            match &f.kind {
                CtxFieldKind::Ptr { region } => {
                    let reg_decl = contract.region(region);
                    let perm = reg_decl
                        .map(|rd| match rd.perm {
                            RegionPerm::ReadOnly => "ro",
                            RegionPerm::ReadWrite => "rw",
                        })
                        .unwrap_or("ro");
                    let mut sym_disjoint = std::collections::BTreeSet::new();
                    if let Some(rd) = reg_decl {
                        for d in &rd.disjoint_from {
                            sym_disjoint.insert(d.clone());
                        }
                    }
                    for peer in &contract.regions {
                        if peer.id != *region && peer.disjoint_from.iter().any(|d| d == region) {
                            sym_disjoint.insert(peer.id.clone());
                        }
                    }
                    let sym_disjoint_vec: Vec<String> = sym_disjoint.into_iter().collect();
                    fields_json.push(serde_json::json!({
                        "name": f.name,
                        "offset": f.offset,
                        "kind": "ptr",
                        "region": region,
                        "perm": perm,
                        "elem_size": reg_decl.map(|rd| rd.elem_size).unwrap_or(4),
                        "len_param": reg_decl.map(|rd| rd.len_param.as_str()).unwrap_or(""),
                        "align_bytes": reg_decl.map(|rd| rd.align_bytes).unwrap_or(1),
                        "disjoint_from": sym_disjoint_vec,
                    }));
                }
                CtxFieldKind::Scalar64 { min_u64, max_u64 } => {
                    fields_json.push(serde_json::json!({
                        "name": f.name,
                        "offset": f.offset,
                        "kind": "u64",
                        "min_u64": min_u64,
                        "max_u64": max_u64,
                    }));
                }
                CtxFieldKind::F32 => {
                    fields_json.push(serde_json::json!({
                        "name": f.name,
                        "offset": f.offset,
                        "kind": "f32",
                    }));
                }
            }
        }
    }
    ctx_bytes = (ctx_bytes + 7) & !7;

    let feats: Vec<String> = contract
        .required_features
        .iter()
        .map(|f| format!("{f}"))
        .collect();
    let cert = vk.certificate();
    let obj = serde_json::json!({
        "name": contract.name,
        "abi": format!("{:?}", contract.abi),
        "features": feats,
        "returns": ret_str,
        "code_bytes": cert.code_bytes,
        "insns": cert.instruction_count,
        "loops": cert.loop_count,
        "termination": format!("{:?}", cert.termination),
        "code_sha256": cert.code_sha256,
        "contract_sha256": cert.contract_sha256,
        "cache_key": cert.cache_key,
        "policy_version": cert.policy_version,
        "ctx_bytes": ctx_bytes,
        "fields": fields_json,
    });
    Ok(obj.to_string())
}

/// Inspect a registered kernel's verified contract and `param ctx` layout as JSON.
/// Returns NULL if `key` is not registered.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_contract_json(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_contract_json");
            return std::ptr::null();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null();
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return std::ptr::null();
        };
        match format_contract_json(&entry.kernel) {
            Ok(json) => {
                clear_last_error();
                set_last_str(json)
            }
            Err(msg) => {
                set_last_error(msg);
                std::ptr::null()
            }
        }
    })
}

/// Inspect the verified contract and complete `param ctx` layout of an exact `KproofKernelHandle` as JSON.
/// Allows generated C/C# wrappers to verify the exact kernel handle that will be executed.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_handle_contract_json(
    handle: *const KproofKernelHandle,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let Some(prep) = lookup_kernel(handle) else {
            set_last_error("null or invalid handle in kproof_kernel_handle_contract_json");
            return std::ptr::null();
        };
        match format_contract_json(&prep.kernel) {
            Ok(json) => {
                clear_last_error();
                set_last_str(json)
            }
            Err(msg) => {
                set_last_error(msg);
                std::ptr::null()
            }
        }
    })
}

/// Inspect static micro-architecture performance audit & optimization hints for a registered kernel as JSON.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_perf_audit_json(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_perf_audit_json");
            return std::ptr::null();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null();
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("no perf audit recorded for '{key_str}'"));
            return std::ptr::null();
        };
        let Some(audit) = entry.perf_audit() else {
            set_last_error(format!("no perf audit recorded for '{key_str}'"));
            return std::ptr::null();
        };
        let s = serde_json::to_string(audit).unwrap_or_else(|_| "{}".into());
        clear_last_error();
        set_last_str(s)
    })
}

/// Lightweight static profile code for `parallel="auto"` without JSON serialization:
/// `0 = Memory-Bound`, `1 = Balanced`, `2 = Compute-Bound`, `3 = No-Loop`, `-1 = unavailable/error`.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_static_profile(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> c_int {
    ffi_catch(-1, || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_static_profile");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -1;
        };
        let Some(entry) = r.get_entry(key_str) else {
            set_last_error(format!("kernel '{key_str}' not registered"));
            return -1;
        };
        let Some(audit) = entry.perf_audit() else {
            set_last_error(format!("no perf audit recorded for '{key_str}'"));
            return -1;
        };
        clear_last_error();
        match audit.static_profile {
            "Memory-Bound" => 0,
            "Balanced" => 1,
            "Compute-Bound" => 2,
            "No-Loop" => 3,
            _ => 1,
        }
    })
}

/// Return the authoritative AST-derived DSL metadata JSON recorded during `kproof_register_kproof_str`.
/// Returns NULL if `key` was not registered from `.kp` DSL source.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_dsl_meta_json(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_dsl_meta_json");
            return std::ptr::null();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null();
        };
        let Some(meta) = r.get_entry(key_str).and_then(|e| e.dsl_meta.clone()) else {
            set_last_error(format!("no DSL AST metadata recorded for '{key_str}'"));
            return std::ptr::null();
        };
        match serde_json::to_string(&meta) {
            Ok(s) => {
                clear_last_error();
                set_last_str(s)
            }
            Err(e) => {
                set_last_error(format!("failed to serialize DSL metadata: {e}"));
                std::ptr::null()
            }
        }
    })
}

/// Parse `.kp` DSL source and return authoritative AST-derived metadata JSON without compiling.
#[no_mangle]
pub unsafe extern "C" fn kproof_extract_kproof_meta_json(source: *const c_char) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let Some(s) = source.as_ref() else {
            set_last_error("null source pointer");
            return std::ptr::null();
        };
        let Ok(src_str) = CStr::from_ptr(s).to_str() else {
            set_last_error("source is not valid UTF-8");
            return std::ptr::null();
        };
        if src_str.len() > MAX_JSON_INPUT_BYTES {
            set_last_error("kproof DSL source exceeds 512 KiB safety limit");
            return std::ptr::null();
        }
        match extract_kproof_meta(src_str) {
            Ok(meta) => match serde_json::to_string(&meta) {
                Ok(json) => {
                    clear_last_error();
                    set_last_str(json)
                }
                Err(e) => {
                    set_last_error(format!("failed to serialize DSL metadata: {e}"));
                    std::ptr::null()
                }
            },
            Err(e) => {
                set_last_error(e.to_string());
                std::ptr::null()
            }
        }
    })
}

/// Return the selected `.kasm` text already compiled during `kproof_register_kproof_str` / `kproof_register_kasm_str`
/// (eliminating redundant re-compilation in host SDKs). Returns NULL if no `.kasm` text was recorded.
#[no_mangle]
pub unsafe extern "C" fn kproof_kernel_kasm_text(
    reg: *const KproofRegistry,
    key: *const c_char,
) -> *const c_char {
    ffi_catch(std::ptr::null(), || {
        let (Some(r), Some(k)) = (lookup_registry(reg), key.as_ref()) else {
            set_last_error("null or invalid argument to kproof_kernel_kasm_text");
            return std::ptr::null();
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return std::ptr::null();
        };
        let Some(kasm) = r.get_entry(key_str).and_then(|e| e.kasm_text.clone()) else {
            set_last_error(format!("no kasm text recorded for '{key_str}'"));
            return std::ptr::null();
        };
        clear_last_error();
        set_last_str(kasm)
    })
}

/// Parse, TCB-verify, W^X-load, and register a `.kasm` text or JSON kernel string under `key`.
/// Returns `0` on success, non-zero on error (inspect `kproof_last_error()`).
#[no_mangle]
pub unsafe extern "C" fn kproof_register_kasm_str(
    reg: *mut KproofRegistry,
    key: *const c_char,
    source: *const c_char,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k), Some(s)) = (lookup_registry(reg), key.as_ref(), source.as_ref()) else {
            set_last_error("null or invalid argument to kproof_register_kasm_str");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Ok(src_str) = CStr::from_ptr(s).to_str() else {
            set_last_error("source is not valid UTF-8");
            return -2;
        };
        match register_source(&r, key_str, src_str) {
            Ok(()) => {
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e);
                -3
            }
        }
    })
}

/// Read, TCB-verify, W^X-load, and register a `.kasm` or `.json` file from disk under `key`.
/// Opens once, verifies regular file, and enforces a strict bounded read (4 MiB) with zero TOCTOU!
#[no_mangle]
pub unsafe extern "C" fn kproof_register_kasm_file(
    reg: *mut KproofRegistry,
    key: *const c_char,
    path: *const c_char,
) -> c_int {
    ffi_catch(-99, || {
        let (Some(r), Some(k), Some(p)) = (lookup_registry(reg), key.as_ref(), path.as_ref()) else {
            set_last_error("null or invalid argument to kproof_register_kasm_file");
            return -1;
        };
        let Ok(key_str) = CStr::from_ptr(k).to_str() else {
            set_last_error("key is not valid UTF-8");
            return -2;
        };
        let Ok(path_str) = CStr::from_ptr(p).to_str() else {
            set_last_error("path is not valid UTF-8");
            return -2;
        };
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            opts.custom_flags(0x0020_0000);
        }
        let file = match opts.open(path_str) {
            Ok(f) => f,
            Err(e) => {
                set_last_error(format!("failed to open '{path_str}': {e}"));
                return -4;
            }
        };
        let meta = match file.metadata() {
            Ok(m) => m,
            Err(e) => {
                set_last_error(format!("failed to stat open file '{path_str}': {e}"));
                return -4;
            }
        };
        #[cfg(windows)]
        let is_reparse = {
            use std::os::windows::fs::MetadataExt;
            (meta.file_attributes() & 0x0400) != 0
        };
        #[cfg(not(windows))]
        let is_reparse = false;
        if meta.file_type().is_symlink() || is_reparse || !meta.file_type().is_file() {
            set_last_error(format!("path '{path_str}' is not a regular file"));
            return -4;
        }
        let mut bytes = Vec::with_capacity((meta.len() as usize).min(MAX_KASM_TEXT_BYTES));
        if let Err(e) = file
            .take((MAX_KASM_TEXT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
        {
            set_last_error(format!("failed to read '{path_str}': {e}"));
            return -4;
        }
        if bytes.len() > MAX_KASM_TEXT_BYTES {
            set_last_error(format!(
                "file '{path_str}' exceeds 4 MiB safety limit"
            ));
            return -4;
        }
        let raw = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(format!("file '{path_str}' is not valid UTF-8: {e}"));
                return -4;
            }
        };
        match register_source(&r, key_str, &raw) {
            Ok(()) => {
                clear_last_error();
                0
            }
            Err(e) => {
                set_last_error(e);
                -3
            }
        }
    })
}
