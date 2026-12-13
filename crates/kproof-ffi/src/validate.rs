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

pub(crate) fn validate_raw_slice_span<T>(ptr: *const T, len: usize, label: &str) -> Result<(u64, u64), String> {
    if len == 0 {
        return Ok((0, 0));
    }
    if ptr.is_null() {
        return Err(format!("null {label} pointer with non-zero len {len}"));
    }
    let align = std::mem::align_of::<T>();
    if align > 1 && (ptr as usize) % align != 0 {
        return Err(format!(
            "misaligned {label} pointer 0x{:x} (required {align}-byte alignment)",
            ptr as usize
        ));
    }
    let Some(byte_len) = len.checked_mul(std::mem::size_of::<T>()) else {
        return Err(format!("{label} byte length overflow for len {len}"));
    };
    if byte_len > isize::MAX as usize {
        return Err(format!("{label} byte length ({byte_len}) exceeds isize::MAX"));
    }
    let start = ptr as u64;
    let Some(end) = start.checked_add(byte_len as u64) else {
        return Err(format!("{label} address wraparound"));
    };
    Ok((start, end))
}

pub(crate) fn check_rw_spans_non_overlapping(spans: &[(u64, u64, bool)]) -> Result<(), String> {
    for i in 0..spans.len() {
        let (a0, a1, arw) = spans[i];
        if a0 == a1 {
            continue;
        }
        for &(b0, b1, brw) in &spans[i + 1..] {
            if (!arw && !brw) || b0 == b1 {
                continue;
            }
            if a0 < b1 && b0 < a1 {
                return Err(format!(
                    "aliasing violation: ReadWrite span [0x{a0:x}..0x{a1:x}) overlaps [0x{b0:x}..0x{b1:x})"
                ));
            }
        }
    }
    Ok(())
}

#[inline]
pub(crate) unsafe fn check_out_ptr_no_alias(
    prep: &PreparedCtxKernel,
    local_ptr: *const u8,
    out_addr: u64,
    out_bytes: u64,
    label: &str,
) -> Result<(), String> {
    if out_addr == 0 || out_bytes == 0 {
        return Ok(());
    }
    let Some(out_end) = out_addr.checked_add(out_bytes) else {
        return Err(format!("{label} pointer address wraparound"));
    };
    for p in &prep.ptrs {
        let base = std::ptr::read_unaligned(local_ptr.add(p.offset) as *const u64);
        let len_off = prep.scalars[p.len_scalar_idx].offset;
        let len = std::ptr::read_unaligned(local_ptr.add(len_off) as *const u64);
        let Some(bytes) = len.checked_mul(p.elem_size) else {
            continue;
        };
        if bytes == 0 {
            continue;
        }
        let end = base.saturating_add(bytes);
        if out_addr < end && base < out_end {
            return Err(format!(
                "{label} [0x{out_addr:x}..0x{out_end:x}) overlaps kernel region at ctx +{} [0x{base:x}..0x{end:x})",
                p.offset
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct FastScalarSpec {
    pub(crate) offset: usize,
    pub(crate) min_u64: u64,
    pub(crate) max_u64: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct FastPtrSpec {
    pub(crate) offset: usize,
    pub(crate) elem_size: u64,
    pub(crate) align_bytes: u64,
    pub(crate) len_scalar_idx: usize,
    pub(crate) is_rw: bool,
}

/// Immutable, pre-flattened, zero-allocation call descriptor shared across FFI calls and threads.
pub(crate) struct PreparedCtxKernel {
    pub(crate) kernel: Arc<VerifiedKernel>,
    pub(crate) handle: GenericCtxHandle,
    pub(crate) contract: Contract,
    pub(crate) returns: ReturnDecl,
    pub(crate) ctx_bytes: usize,
    pub(crate) scalars: Vec<FastScalarSpec>,
    pub(crate) ptrs: Vec<FastPtrSpec>,
    pub(crate) disjoint_pairs: Vec<(usize, usize)>,
    pub(crate) len_scalar_indices: Vec<usize>,
    pub(crate) work_terms: Vec<(u64, Vec<usize>)>,
    pub(crate) trusted_work_terms: bool,
    pub(crate) max_loop_depth: usize,
    pub(crate) min_tile_elems: u64,
}

impl PreparedCtxKernel {
    pub(crate) fn build(
        kernel: Arc<VerifiedKernel>,
        handle: GenericCtxHandle,
        contract: Contract,
        code_bytes: usize,
        raw_work_terms: Option<&[kproof_lang::WorkTerm]>,
        trusted_work_terms: bool,
        max_loop_depth: usize,
    ) -> Result<Self, String> {
        contract
            .validate()
            .map_err(|e| format!("contract validation failed: {e}"))?;
        if contract.params.len() != 1 {
            return Err("ContextStruct kernel must take exactly 1 parameter".into());
        }
        let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
            return Err("kernel does not take a ContextStruct".into());
        };
        let mut scalars = Vec::new();
        let mut scalar_name_to_idx: HashMap<&str, usize> = HashMap::new();
        for f in fields {
            if let CtxFieldKind::Scalar64 { min_u64, max_u64 } = f.kind {
                let idx = scalars.len();
                scalar_name_to_idx.insert(f.name.as_str(), idx);
                scalars.push(FastScalarSpec {
                    offset: f.offset as usize,
                    min_u64,
                    max_u64,
                });
            }
        }
        let mut ptrs = Vec::new();
        let mut region_to_ptr_indices: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut is_len_scalar = vec![false; scalars.len()];
        for f in fields {
            if let CtxFieldKind::Ptr { ref region } = f.kind {
                let Some(rd) = contract.region(region) else {
                    return Err(format!("missing contract region '{region}'"));
                };
                if !rd.align_bytes.is_power_of_two() {
                    return Err(format!(
                        "region '{region}' align_bytes ({}) must be a power of two",
                        rd.align_bytes
                    ));
                }
                let Some(&len_scalar_idx) = scalar_name_to_idx.get(rd.len_param.as_str()) else {
                    return Err(format!(
                        "region '{region}' len_param '{}' is not a ContextStruct Scalar64 field",
                        rd.len_param
                    ));
                };
                is_len_scalar[len_scalar_idx] = true;
                let pidx = ptrs.len();
                region_to_ptr_indices
                    .entry(region.as_str())
                    .or_default()
                    .push(pidx);
                ptrs.push(FastPtrSpec {
                    offset: f.offset as usize,
                    elem_size: rd.elem_size,
                    align_bytes: rd.align_bytes,
                    len_scalar_idx,
                    is_rw: rd.perm == RegionPerm::ReadWrite,
                });
            }
        }
        if scalars.len() > MAX_CTX_FIELDS {
            return Err(format!("too many ctx scalars ({} > {MAX_CTX_FIELDS})", scalars.len()));
        }
        if ptrs.len() > MAX_CTX_FIELDS {
            return Err(format!("too many ctx pointers ({} > {MAX_CTX_FIELDS})", ptrs.len()));
        }
        // Track every region `len_param` AND every bounded integer Scalar64 (`max_u64 < u64::MAX`,
        // excluding unbounded `0..=u64::MAX` f64 bit-carriers) for Rust-side `max_work_iters`.
        let mut len_scalar_indices = Vec::new();
        for (idx, s) in scalars.iter().enumerate() {
            if is_len_scalar[idx] || s.max_u64 < u64::MAX {
                len_scalar_indices.push(idx);
            }
        }
        let mut work_terms = Vec::new();
        if let Some(terms) = raw_work_terms {
            for t in terms {
                let mut facs = Vec::with_capacity(t.factors.len());
                let mut ok = true;
                for fname in &t.factors {
                    if let Some(&sidx) = scalar_name_to_idx.get(fname.as_str()) {
                        facs.push(sidx);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    work_terms.push((t.const_mult.max(1), facs));
                }
            }
        }
        let mut disjoint_pairs = Vec::new();
        for r in &contract.regions {
            if let Some(a_indices) = region_to_ptr_indices.get(r.id.as_str()) {
                for other in &r.disjoint_from {
                    if let Some(b_indices) = region_to_ptr_indices.get(other.as_str()) {
                        for &a in a_indices {
                            for &b in b_indices {
                                if a != b {
                                    disjoint_pairs.push((a.min(b), a.max(b)));
                                }
                            }
                        }
                    }
                }
            }
        }
        disjoint_pairs.sort_unstable();
        disjoint_pairs.dedup();
        let ctx_bytes = handle.ctx_bytes();
        if ctx_bytes > MAX_PAR_CTX_BYTES {
            return Err(format!(
                "ctx_bytes ({ctx_bytes}) exceeds maximum {MAX_PAR_CTX_BYTES}"
            ));
        }
        let returns = contract.returns.clone();
        // Compute-heavy transcendental / multi-stage kernels (`>= 1 KiB` machine code) benefit
        // from finer 1024-elem micro-tiles so medium-N (8K..32K) batches engage all cores cleanly,
        // while lightweight memory-bound kernels stay at 4096-elem tiles to minimize dispatch overhead.
        let min_tile_elems = if code_bytes >= 1024 { 1024u64 } else { 4096u64 };
        Ok(Self {
            kernel,
            handle,
            contract,
            returns,
            ctx_bytes,
            scalars,
            ptrs,
            disjoint_pairs,
            len_scalar_indices,
            work_terms,
            trusted_work_terms,
            max_loop_depth,
            min_tile_elems,
        })
    }

    #[inline]
    pub(crate) fn estimate_work_iters(&self, scalar_vals: &[u64]) -> u64 {
        let mut poly_est = 0u64;
        if !self.work_terms.is_empty() {
            for (cm, facs) in &self.work_terms {
                let mut prod = *cm;
                for &fi in facs {
                    prod = prod.saturating_mul(scalar_vals[fi]);
                }
                poly_est = poly_est.saturating_add(prod);
            }
        }
        if self.trusted_work_terms && !self.work_terms.is_empty() {
            return poly_est;
        }
        // Conservative verified-CFG fallback (un-bypassable by untrusted `.kbin` / `.kasm` metadata!)
        let mut max_dim = 0u64;
        let mut prod_nonzero = 1u64;
        let mut any_nonzero = false;
        for &si in &self.len_scalar_indices {
            let v = scalar_vals[si];
            if v > max_dim {
                max_dim = v;
            }
            if v > 0 {
                any_nonzero = true;
                prod_nonzero = prod_nonzero.saturating_mul(v);
            }
        }
        let cfg_est = if self.max_loop_depth == 0 || !any_nonzero {
            0u64
        } else if self.max_loop_depth == 1 {
            max_dim
        } else {
            let depth = self.max_loop_depth.min(8) as u32;
            prod_nonzero.max(max_dim.saturating_pow(depth))
        };
        cfg_est.max(poly_est)
    }

    /// Single canonical zero-allocation Rust sandbox validator enforcing:
    /// - `ctx_bytes >= contract.ctx_bytes`,
    /// - every `Scalar64` field within `[min_u64, max_u64]`,
    /// - 1-to-1 `KproofBufferDesc` coverage for every contract pointer (`_reserved == 0`,
    ///   `writable <= 1`, exact `desc.ptr == ctx_ptr`, `is_rw => writable == 1`,
    ///   `desc.byte_len >= len * elem_size`, `desc.byte_len <= isize::MAX`),
    /// - non-null, declared alignment, address wraparound, and symmetric pairwise disjointness,
    /// - optional Rust-side `max_work_iters` work budget (returns estimated work iterations).
    #[inline]
    pub(crate) unsafe fn validate_with_buffers(
        &self,
        ctx_ptr: *const u8,
        ctx_bytes: usize,
        bufs: &[KproofBufferDesc],
        max_work_iters: u64,
    ) -> Result<u64, String> {
        if ctx_bytes < self.ctx_bytes {
            return Err(format!(
                "ctx_bytes ({ctx_bytes}) smaller than contract ctx size ({})",
                self.ctx_bytes
            ));
        }
        let mut scalar_vals = [0u64; MAX_CTX_FIELDS];
        for (i, s) in self.scalars.iter().enumerate() {
            let v = std::ptr::read_unaligned(ctx_ptr.add(s.offset) as *const u64);
            if v < s.min_u64 || v > s.max_u64 {
                return Err(format!(
                    "ctx scalar at +{} = {v} outside verified range [{}, {}]",
                    s.offset, s.min_u64, s.max_u64
                ));
            }
            scalar_vals[i] = v;
        }
        if bufs.len() != self.ptrs.len() {
            return Err(format!(
                "buffer descriptor count ({}) does not match contract pointer count ({})",
                bufs.len(),
                self.ptrs.len()
            ));
        }
        let mut matched = [false; MAX_CTX_FIELDS];
        let mut desc_by_ptr = [KproofBufferDesc::default(); MAX_CTX_FIELDS];
        for desc in bufs {
            if desc._reserved != 0 {
                return Err(format!(
                    "non-zero KproofBufferDesc._reserved (0x{:x}) at ctx +{}",
                    desc._reserved, desc.ctx_offset
                ));
            }
            if desc.writable > 1 {
                return Err(format!(
                    "invalid KproofBufferDesc.writable ({}) at ctx +{} (expected 0 or 1)",
                    desc.writable, desc.ctx_offset
                ));
            }
            let Some(pidx) = self.ptrs.iter().position(|p| p.offset == desc.ctx_offset) else {
                return Err(format!(
                    "KproofBufferDesc ctx_offset {} does not match any contract pointer field",
                    desc.ctx_offset
                ));
            };
            if matched[pidx] {
                return Err(format!(
                    "duplicate KproofBufferDesc for ctx_offset {}",
                    desc.ctx_offset
                ));
            }
            matched[pidx] = true;
            desc_by_ptr[pidx] = *desc;
        }
        let mut spans = [(0u64, 0u64); MAX_CTX_FIELDS];
        for (i, p) in self.ptrs.iter().enumerate() {
            let desc = &desc_by_ptr[i];
            let ptr = std::ptr::read_unaligned(ctx_ptr.add(p.offset) as *const u64);
            if desc.ptr != ptr {
                return Err(format!(
                    "buffer descriptor ptr mismatch at ctx +{} (desc=0x{:x} != ctx=0x{ptr:x})",
                    p.offset, desc.ptr
                ));
            }
            if p.is_rw && desc.writable == 0 {
                return Err(format!(
                    "read-only buffer passed for ReadWrite region at ctx +{}",
                    p.offset
                ));
            }
            if desc.byte_len > isize::MAX as usize {
                return Err(format!(
                    "buffer descriptor byte_len ({}) exceeds isize::MAX at ctx +{}",
                    desc.byte_len, p.offset
                ));
            }
            let len = scalar_vals[p.len_scalar_idx];
            let Some(bytes) = len.checked_mul(p.elem_size) else {
                return Err("byte length overflow in ctx pointer validation".into());
            };
            if (desc.byte_len as u64) < bytes {
                return Err(format!(
                    "buffer at ctx +{} too small: {} bytes < {} required bytes ({len} elems * {}B)",
                    p.offset, desc.byte_len, bytes, p.elem_size
                ));
            }
            if bytes > 0 && ptr == 0 {
                return Err(format!("null pointer at ctx +{} with non-zero len {len}", p.offset));
            }
            if bytes > 0 && p.align_bytes > 1 && (ptr & (p.align_bytes - 1)) != 0 {
                return Err(format!(
                    "ctx pointer at +{} (0x{ptr:x}) violates {}-byte alignment",
                    p.offset, p.align_bytes
                ));
            }
            let Some(end) = ptr.checked_add(bytes) else {
                return Err("address wraparound in ctx pointer validation".into());
            };
            if desc.byte_len > 0 && ptr != 0 && ptr.checked_add(desc.byte_len as u64).is_none() {
                return Err(format!(
                    "buffer descriptor span address wraparound at ctx +{}",
                    p.offset
                ));
            }
            spans[i] = (ptr, end);
        }
        for &(a, b) in &self.disjoint_pairs {
            let (a0, a1) = spans[a];
            let (b0, b1) = spans[b];
            if a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1 {
                return Err(format!(
                    "aliasing violation: disjoint regions [0x{a0:x}..0x{a1:x}) and [0x{b0:x}..0x{b1:x}) overlap"
                ));
            }
        }
        let est_work = self.estimate_work_iters(&scalar_vals[..self.scalars.len()]);
        if max_work_iters > 0 {
            for &si in &self.len_scalar_indices {
                if scalar_vals[si] > max_work_iters {
                    return Err(format!(
                        "ctx length/scalar at +{} ({}) exceeds max_work_iters ({max_work_iters})",
                        self.scalars[si].offset, scalar_vals[si]
                    ));
                }
            }
            if est_work > max_work_iters {
                return Err(format!(
                    "estimated work iterations ({est_work}) exceeds max_work_iters ({max_work_iters}) [owner=host_policy]"
                ));
            }
        }
        Ok(est_work)
    }
}

pub(crate) fn check_1d_rw_non_aliasing(prep: &PreparedCtxKernel, base_ctx: &[u8]) -> Result<(), String> {
    let mut spans = [(0u64, 0u64, false); MAX_CTX_FIELDS];
    for (i, p) in prep.ptrs.iter().enumerate() {
        let ptr = u64::from_ne_bytes(base_ctx[p.offset..p.offset + 8].try_into().unwrap());
        let len_off = prep.scalars[p.len_scalar_idx].offset;
        let len = u64::from_ne_bytes(base_ctx[len_off..len_off + 8].try_into().unwrap());
        let Some(bytes) = len.checked_mul(p.elem_size) else {
            return Err("byte length overflow in parallel ReadWrite aliasing check".into());
        };
        let Some(end) = ptr.checked_add(bytes) else {
            return Err("address wraparound in parallel ReadWrite aliasing check".into());
        };
        spans[i] = (ptr, end, p.is_rw);
    }
    check_rw_spans_non_overlapping(&spans[..prep.ptrs.len()])
}

pub(crate) fn resolve_prepared_ctx(
    r: &KproofRegistry,
    key_str: &str,
) -> Result<Arc<PreparedCtxKernel>, (c_int, String)> {
    let Some(entry) = r.get_entry(key_str) else {
        return Err((-3, format!("kernel '{key_str}' not registered")));
    };
    if let Some(ref prep) = entry.prepared {
        return Ok(Arc::clone(prep));
    }
    let handle = GenericCtxHandle::new(Arc::clone(&entry.kernel), entry.kernel.contract())
        .map_err(|e| (-4, e.to_string()))?;
    let code_bytes = entry.perf_audit_input.as_ref().map(|p| p.code.len()).unwrap_or(0);
    let max_loop_depth = entry
        .perf_audit()
        .map(|r| r.max_loop_depth)
        .unwrap_or(entry.kernel.certificate().loop_count as usize);
    let (raw_work_terms, trusted_work_terms) = if let Some(ref dm) = entry.dsl_meta {
        (Some(dm.work_terms.as_slice()), true)
    } else if let Some(ref bm) = entry.bundle_sdk_meta {
        (Some(bm.work_terms.as_slice()), false)
    } else if let Some(b) = entry.bundle_cache.get() {
        (b.sdk_meta.as_ref().map(|m| m.work_terms.as_slice()), false)
    } else {
        (None, false)
    };
    let prep = Arc::new(
        PreparedCtxKernel::build(
            Arc::clone(&entry.kernel),
            handle,
            entry.kernel.contract().clone(),
            code_bytes,
            raw_work_terms,
            trusted_work_terms,
            max_loop_depth,
        )
        .map_err(|e| (-4, e))?,
    );
    Ok(prep)
}
