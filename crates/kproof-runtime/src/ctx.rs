//! Generic, zero-allocation `ContextStruct` kernel handle (`GenericCtxHandle`) and one-line
//! `OnceLock` kernel cache (`CachedKernel`).
//!
//! Allows any Rust application to load and safely call **arbitrary** `.kasm` kernels using
//! `param ctx ctx { ... }` without adding custom context structs or wrappers to `kproof` itself.

use crate::slab::PodElem;
use crate::{RuntimeError, RuntimeRegistry};
use kproof_exec::{call_1, call_1_f32, VerifiedKernel};
use kproof_spec::{
    sha256_json, Abi, Contract, CtxFieldKind, ParamKind, RegionPerm, ReturnDecl,
    VerificationCertificate, MAX_CTX_FIELDS,
};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::{Arc, OnceLock};

/// Maximum supported `ContextStruct` byte size on the stack (`1024` bytes = up to 128 pointer/u64 fields).
pub const MAX_GENERIC_CTX_BYTES: usize = 1024;

#[derive(Debug, Clone, Copy)]
enum FieldMeta {
    Ptr {
        offset: usize,
        perm: RegionPerm,
        elem_size: u64,
        align_bytes: u64,
        len_field_idx: Option<usize>,
    },
    Scalar64 {
        offset: usize,
        min_u64: u64,
        max_u64: u64,
    },
    F32 {
        offset: usize,
    },
}

/// Safe, zero-allocation handle for **any** verified `.kasm` kernel taking a single `ContextStruct`
/// parameter. Enforces every contract precondition (element size, slice length, alignment,
/// read/write permissions, disjointness, scalar bounds, and completeness) automatically at call time.
pub struct GenericCtxHandle {
    kernel: Arc<VerifiedKernel>,
    code_ptr: *const u8,
    abi: Abi,
    fields: Vec<FieldMeta>,
    by_name: HashMap<String, usize>,
    /// Precomputed `(ptr_slot, len_field_byte_offset)` pairs for fast length validation.
    len_checks: Vec<(usize, usize)>,
    disjoint_pairs: Vec<(usize, usize)>,
    full_mask: u128,
    returns: ReturnDecl,
    ctx_bytes: usize,
}

// SAFETY: `kernel` owns the immutable W^X executable page to which `code_ptr` points.
unsafe impl Send for GenericCtxHandle {}
unsafe impl Sync for GenericCtxHandle {}

impl GenericCtxHandle {
    /// Compile, verify, CPU-dispatch, and wrap one or more `.kasm` text variants via the
    /// shared process-wide [`RuntimeRegistry::global()`] (deduplicating identical keys into one W^X page).
    pub fn from_kasm_text_variants(
        key: &str,
        kasm_texts: &[&str],
    ) -> Result<Self, RuntimeError> {
        Self::from_kasm_text_variants_in(RuntimeRegistry::global(), key, kasm_texts)
    }

    /// Compile, verify, CPU-dispatch, and wrap `.kasm` text variants inside a specific [`RuntimeRegistry`].
    pub fn from_kasm_text_variants_in(
        reg: &RuntimeRegistry,
        key: &str,
        kasm_texts: &[&str],
    ) -> Result<Self, RuntimeError> {
        let (kernel, contract) = reg.get_or_register_kasm_text_variants(key, kasm_texts)?;
        Self::new(kernel, &contract)
    }

    /// Wrap an already-verified `ContextStruct` kernel using its verified `Contract`.
    /// Verifies `contract.validate()`, `sha256_json(contract) == kernel.certificate().contract_sha256`,
    /// and `contract.abi == kernel.abi()` so a mismatched contract can never be paired with a kernel.
    pub fn new(kernel: Arc<VerifiedKernel>, contract: &Contract) -> Result<Self, RuntimeError> {
        contract.validate().map_err(|d| {
            RuntimeError::Precondition(format!("invalid contract for GenericCtxHandle: {d}"))
        })?;
        let got_sha = sha256_json(contract);
        if got_sha != kernel.certificate().contract_sha256 {
            return Err(RuntimeError::Precondition(format!(
                "GenericCtxHandle contract hash mismatch: got {got_sha}, kernel was verified against {}",
                kernel.certificate().contract_sha256
            )));
        }
        if contract.abi != kernel.abi() {
            return Err(RuntimeError::Precondition(format!(
                "GenericCtxHandle ABI mismatch: contract {:?} != kernel {:?}",
                contract.abi,
                kernel.abi()
            )));
        }
        if contract.params.len() != 1 {
            return Err(RuntimeError::Precondition(format!(
                "GenericCtxHandle requires 1 ContextStruct param, found {}",
                contract.params.len()
            )));
        }
        let ParamKind::ContextStruct { fields } = &contract.params[0].kind else {
            return Err(RuntimeError::Precondition(
                "GenericCtxHandle requires a ContextStruct parameter".into(),
            ));
        };

        let mut by_name = HashMap::with_capacity(fields.len());
        let mut scalar_idx_by_name = HashMap::new();
        for (i, f) in fields.iter().enumerate() {
            by_name.insert(f.name.clone(), i);
            if matches!(f.kind, CtxFieldKind::Scalar64 { .. }) {
                scalar_idx_by_name.insert(f.name.clone(), i);
            }
        }

        let mut metas = Vec::with_capacity(fields.len());
        let mut region_to_fields: HashMap<String, Vec<usize>> = HashMap::new();
        let mut ctx_bytes = 0usize;

        for (i, f) in fields.iter().enumerate() {
            let off = f.offset as usize;
            let sz = match f.kind {
                CtxFieldKind::Ptr { .. } | CtxFieldKind::Scalar64 { .. } => 8usize,
                CtxFieldKind::F32 => 4usize,
            };
            let end = off.checked_add(sz).ok_or_else(|| {
                RuntimeError::Precondition("ctx field offset overflow".into())
            })?;
            if end > MAX_GENERIC_CTX_BYTES {
                return Err(RuntimeError::Precondition(format!(
                    "ctx struct size {end} exceeds MAX_GENERIC_CTX_BYTES ({MAX_GENERIC_CTX_BYTES})"
                )));
            }
            ctx_bytes = ctx_bytes.max(end);

            match &f.kind {
                CtxFieldKind::Ptr { region } => {
                    let Some(rdecl) = contract.regions.iter().find(|r| &r.id == region) else {
                        return Err(RuntimeError::Precondition(format!(
                            "ctx ptr field '{}' references unknown region '{region}'",
                            f.name
                        )));
                    };
                    let Some(&len_field_idx) = scalar_idx_by_name.get(&rdecl.len_param) else {
                        return Err(RuntimeError::Precondition(format!(
                            "ctx ptr field '{}' references missing Scalar64 len_param '{}'",
                            f.name, rdecl.len_param
                        )));
                    };
                    region_to_fields.entry(region.clone()).or_default().push(i);
                    metas.push(FieldMeta::Ptr {
                        offset: off,
                        perm: rdecl.perm,
                        elem_size: rdecl.elem_size,
                        align_bytes: rdecl.align_bytes,
                        len_field_idx: Some(len_field_idx),
                    });
                }
                CtxFieldKind::Scalar64 { min_u64, max_u64 } => {
                    metas.push(FieldMeta::Scalar64 {
                        offset: off,
                        min_u64: *min_u64,
                        max_u64: *max_u64,
                    });
                }
                CtxFieldKind::F32 => {
                    metas.push(FieldMeta::F32 { offset: off });
                }
            }
        }

        let mut disjoint_pairs = Vec::new();
        for r in &contract.regions {
            if let Some(fas) = region_to_fields.get(&r.id) {
                for other in &r.disjoint_from {
                    if let Some(fbs) = region_to_fields.get(other) {
                        for &fa in fas {
                            for &fb in fbs {
                                if fa != fb {
                                    disjoint_pairs.push((fa.min(fb), fa.max(fb)));
                                }
                            }
                        }
                    }
                }
            }
        }
        disjoint_pairs.sort_unstable();
        disjoint_pairs.dedup();

        if fields.len() > MAX_CTX_FIELDS {
            return Err(RuntimeError::Precondition(
                format!("GenericCtxHandle supports at most {MAX_CTX_FIELDS} ctx fields"),
            ));
        }

        let mut len_checks = Vec::new();
        for (slot, meta) in metas.iter().enumerate() {
            if let FieldMeta::Ptr {
                len_field_idx: Some(lslot),
                ..
            } = *meta
            {
                if let FieldMeta::Scalar64 { offset, .. } = metas[lslot] {
                    len_checks.push((slot, offset));
                }
            }
        }
        let full_mask = if metas.len() == 128 {
            u128::MAX
        } else {
            (1u128 << metas.len()) - 1
        };
        let code_ptr = kernel.code_page().code_ptr();
        let abi = kernel.abi();

        Ok(Self {
            kernel,
            code_ptr,
            abi,
            fields: metas,
            by_name,
            len_checks,
            disjoint_pairs,
            full_mask,
            returns: contract.returns.clone(),
            ctx_bytes,
        })
    }

    /// Inspect the TCB verification certificate.
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    /// Look up a field's numeric slot index once for zero-hash-lookup hot loops.
    #[inline]
    pub fn field_slot(&self, name: &str) -> Result<usize, RuntimeError> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| RuntimeError::Precondition(format!("unknown ctx field '{name}'")))
    }

    /// Begin building a zero-allocation, zero-memset, lifetime-checked call frame.
    #[inline]
    pub fn call(&self) -> GenericCtxCall<'_> {
        GenericCtxCall {
            handle: self,
            buf: [MaybeUninit::uninit(); MAX_GENERIC_CTX_BYTES / 8],
            set_mask: 0,
            ptr_ranges: [MaybeUninit::uninit(); MAX_CTX_FIELDS],
            slice_lens: [MaybeUninit::uninit(); MAX_CTX_FIELDS],
            _marker: PhantomData,
        }
    }

    /// Raw byte size of the `#[repr(C)]` context buffer expected by this kernel.
    #[inline]
    pub fn ctx_bytes(&self) -> usize {
        self.ctx_bytes
    }

    /// Pre-validate and bind a fixed-arity 1D kernel into a stack-compact [`FastCtx`] for
    /// ultra-low-latency (`< 10 ns` overhead) calls in hot Rust loops.
    ///
    /// Validates once up front that:
    /// - `ctx_bytes <= 128` (16 `u64` stack words),
    /// - `RO + RW >= 1`,
    /// - every `ro_names`, `rw_names`, `len_name`, and `f32_names` field exists, matches its
    ///   expected type / element size / read-write permission, and binds to `len_name`,
    /// - every field in the verified contract is covered exactly once (zero uninitialized fields).
    pub fn prepare_fast<T: PodElem, const RO: usize, const RW: usize, const F32S: usize>(
        &self,
        ro_names: [&str; RO],
        rw_names: [&str; RW],
        len_name: &str,
        f32_names: [&str; F32S],
    ) -> Result<FastCtx<T, RO, RW, F32S, 0>, RuntimeError> {
        self.prepare_fast_scalars(ro_names, rw_names, len_name, f32_names, [])
    }

    /// Pre-validate and bind a fixed-arity 1D kernel with additional `u64` / IEEE-754 `f64`
    /// scalar fields into a stack-compact [`FastCtx`].
    ///
    /// Every field in `u64_names` must refer to a `Scalar64` field in the verified contract
    /// (including `f64` scalar parameters compiled by `kproof-lang`, which are passed as `u64`
    /// IEEE-754 bit patterns); its verified `min_u64..=max_u64` range is enforced on every call.
    pub fn prepare_fast_scalars<
        T: PodElem,
        const RO: usize,
        const RW: usize,
        const F32S: usize,
        const U64S: usize,
    >(
        &self,
        ro_names: [&str; RO],
        rw_names: [&str; RW],
        len_name: &str,
        f32_names: [&str; F32S],
        u64_names: [&str; U64S],
    ) -> Result<FastCtx<T, RO, RW, F32S, U64S>, RuntimeError> {
        if RO + RW == 0 {
            return Err(RuntimeError::Precondition(
                "FastCtx requires at least one read-only or read-write slice".into(),
            ));
        }
        if self.ctx_bytes > MAX_FAST_CTX_BYTES {
            return Err(RuntimeError::Precondition(format!(
                "ctx size {}B exceeds FastCtx limit ({MAX_FAST_CTX_BYTES}B); use GenericCtxHandle::call()",
                self.ctx_bytes
            )));
        }

        let len_slot = self.field_slot(len_name)?;
        let FieldMeta::Scalar64 {
            offset: len_off,
            min_u64: min_len,
            max_u64: max_len,
        } = self.fields[len_slot]
        else {
            return Err(RuntimeError::Precondition(format!(
                "FastCtx len field '{len_name}' is not a Scalar64 field"
            )));
        };
        let mut bound_mask = 1u128 << len_slot;

        let elem_sz = std::mem::size_of::<T>() as u64;
        let mut ro_slots = [0usize; RO];
        let mut ro_offs = [0usize; RO];
        let mut ro_aligns = [1usize; RO];
        let mut has_align_check = false;

        for i in 0..RO {
            let slot = self.field_slot(ro_names[i])?;
            if (bound_mask & (1u128 << slot)) != 0 {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx duplicate field '{}'",
                    ro_names[i]
                )));
            }
            let FieldMeta::Ptr {
                offset,
                perm,
                elem_size,
                align_bytes,
                len_field_idx,
            } = self.fields[slot]
            else {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx ro field '{}' is not a Ptr field",
                    ro_names[i]
                )));
            };
            if perm != RegionPerm::ReadOnly {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx ro field '{}' is ReadWrite in contract; bind via rw_names",
                    ro_names[i]
                )));
            }
            if elem_size != elem_sz {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx ro field '{}' element size mismatch: got {elem_sz}B, contract expects {elem_size}B",
                    ro_names[i]
                )));
            }
            if len_field_idx != Some(len_slot) {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx ro field '{}' does not use len field '{len_name}'",
                    ro_names[i]
                )));
            }
            bound_mask |= 1u128 << slot;
            ro_slots[i] = slot;
            ro_offs[i] = offset;
            ro_aligns[i] = align_bytes as usize;
            if align_bytes > 1 {
                has_align_check = true;
            }
        }

        let mut rw_offs = [0usize; RW];
        let mut rw_aligns = [1usize; RW];
        for i in 0..RW {
            let slot = self.field_slot(rw_names[i])?;
            if (bound_mask & (1u128 << slot)) != 0 {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx duplicate field '{}'",
                    rw_names[i]
                )));
            }
            let FieldMeta::Ptr {
                offset,
                perm,
                elem_size,
                align_bytes,
                len_field_idx,
            } = self.fields[slot]
            else {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx rw field '{}' is not a Ptr field",
                    rw_names[i]
                )));
            };
            if perm != RegionPerm::ReadWrite {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx rw field '{}' is ReadOnly in contract",
                    rw_names[i]
                )));
            }
            if elem_size != elem_sz {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx rw field '{}' element size mismatch: got {elem_sz}B, contract expects {elem_size}B",
                    rw_names[i]
                )));
            }
            if len_field_idx != Some(len_slot) {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx rw field '{}' does not use len field '{len_name}'",
                    rw_names[i]
                )));
            }
            bound_mask |= 1u128 << slot;
            rw_offs[i] = offset;
            rw_aligns[i] = align_bytes as usize;
            if align_bytes > 1 {
                has_align_check = true;
            }
        }

        let mut f32_offs = [0usize; F32S];
        for i in 0..F32S {
            let slot = self.field_slot(f32_names[i])?;
            if (bound_mask & (1u128 << slot)) != 0 {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx duplicate field '{}'",
                    f32_names[i]
                )));
            }
            let FieldMeta::F32 { offset } = self.fields[slot] else {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx f32 field '{}' is not an F32 field",
                    f32_names[i]
                )));
            };
            bound_mask |= 1u128 << slot;
            f32_offs[i] = offset;
        }

        let mut u64_specs = [(0usize, 0u64, u64::MAX); U64S];
        for i in 0..U64S {
            let slot = self.field_slot(u64_names[i])?;
            if (bound_mask & (1u128 << slot)) != 0 {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx duplicate field '{}'",
                    u64_names[i]
                )));
            }
            let FieldMeta::Scalar64 {
                offset,
                min_u64,
                max_u64,
            } = self.fields[slot]
            else {
                return Err(RuntimeError::Precondition(format!(
                    "FastCtx u64/f64 field '{}' is not a Scalar64 field",
                    u64_names[i]
                )));
            };
            bound_mask |= 1u128 << slot;
            u64_specs[i] = (offset, min_u64, max_u64);
        }

        if bound_mask != self.full_mask {
            return Err(RuntimeError::Precondition(format!(
                "FastCtx does not bind all contract fields (bound 0x{bound_mask:x} != expected 0x{:x})",
                self.full_mask
            )));
        }

        // Collect any declared disjoint pairs between two RO slices (RO-vs-RW and RW-vs-RW
        // are already guaranteed disjoint for non-empty slices by Rust `&`/`&mut` aliasing).
        let mut ro_disjoint_pairs = Vec::new();
        for &(fa, fb) in &self.disjoint_pairs {
            let ia = ro_slots.iter().position(|&s| s == fa);
            let ib = ro_slots.iter().position(|&s| s == fb);
            if let (Some(a), Some(b)) = (ia, ib) {
                ro_disjoint_pairs.push((a, b));
            }
        }

        Ok(FastCtx {
            kernel: Arc::clone(&self.kernel),
            code_ptr: self.code_ptr,
            abi: self.abi,
            returns: self.returns.clone(),
            ro_offs,
            rw_offs,
            f32_offs,
            u64_specs,
            ro_aligns,
            rw_aligns,
            len_off,
            min_len,
            max_len,
            has_align_check,
            ro_disjoint_pairs,
            _marker: PhantomData,
        })
    }

    /// Execute with a pre-built raw context struct pointer (used internally by `kproof-ffi`).
    ///
    /// # Safety
    /// Caller must ensure `ctx_ptr` points to a valid `#[repr(C)]` buffer of at least
    /// `self.ctx_bytes()` bytes satisfying every pointer, length, alignment, and disjointness
    /// precondition in the verified contract.
    #[inline]
    pub unsafe fn call_raw_u64(&self, ctx_ptr: *const u8) -> u64 {
        unsafe { call_1(self.code_ptr, self.abi, ctx_ptr as u64) }
    }

    /// Execute with a pre-built raw context struct pointer returning `f32` (used internally by `kproof-ffi`).
    ///
    /// # Safety
    /// Same requirements as [`Self::call_raw_u64`].
    #[inline]
    pub unsafe fn call_raw_f32(&self, ctx_ptr: *const u8) -> f32 {
        unsafe { call_1_f32(self.code_ptr, self.abi, ctx_ptr as u64) }
    }
}

/// Lifetime-bound, stack-allocated, zero-memset call builder for [`GenericCtxHandle`].
///
/// Strictly `!Send` and `!Sync` because it holds raw pointers to caller `&mut` buffers:
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<kproof_runtime::GenericCtxCall<'static>>();
/// ```
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<kproof_runtime::GenericCtxCall<'static>>();
/// ```
pub struct GenericCtxCall<'a> {
    handle: &'a GenericCtxHandle,
    buf: [MaybeUninit<u64>; MAX_GENERIC_CTX_BYTES / 8],
    set_mask: u128,
    ptr_ranges: [MaybeUninit<(usize, usize)>; MAX_CTX_FIELDS],
    slice_lens: [MaybeUninit<u64>; MAX_CTX_FIELDS],
    _marker: PhantomData<(&'a mut [u8], *mut u8)>,
}

impl<'a> GenericCtxCall<'a> {
    #[inline]
    fn write_u64_at(&mut self, offset: usize, val: u64) {
        if (offset & 7) == 0 {
            self.buf[offset >> 3].write(val);
        } else {
            let bytes = val.to_le_bytes();
            unsafe {
                let dst = (self.buf.as_mut_ptr() as *mut u8).add(offset);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, 8);
            }
        }
    }

    #[inline]
    fn read_u64_at(&self, offset: usize) -> u64 {
        if (offset & 7) == 0 {
            unsafe { self.buf[offset >> 3].assume_init() }
        } else {
            let mut arr = [0u8; 8];
            unsafe {
                let src = (self.buf.as_ptr() as *const u8).add(offset);
                std::ptr::copy_nonoverlapping(src, arr.as_mut_ptr(), 8);
            }
            u64::from_le_bytes(arr)
        }
    }

    #[inline]
    fn write_f32_at(&mut self, offset: usize, val: f32) {
        if (offset & 3) == 0 {
            unsafe {
                let dst = (self.buf.as_mut_ptr() as *mut u32).add(offset >> 2);
                dst.write(val.to_bits());
            }
        } else {
            let bytes = val.to_le_bytes();
            unsafe {
                let dst = (self.buf.as_mut_ptr() as *mut u8).add(offset);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, 4);
            }
        }
    }

    /// Bind a read-only slice to context pointer field `name` (auto-populates its `len_param` if unset).
    #[inline]
    pub fn ro_slice<T: PodElem>(&mut self, name: &str, slice: &'a [T]) -> Result<&mut Self, RuntimeError> {
        let slot = self.handle.field_slot(name)?;
        self.ro_slice_slot(slot, slice)
    }

    /// Bind a read-only slice by pre-resolved slot index (zero string lookup).
    #[inline]
    pub fn ro_slice_slot<T: PodElem>(
        &mut self,
        slot: usize,
        slice: &'a [T],
    ) -> Result<&mut Self, RuntimeError> {
        let Some(FieldMeta::Ptr {
            offset,
            perm,
            elem_size,
            align_bytes,
            len_field_idx,
        }) = self.handle.fields.get(slot).copied()
        else {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is not a Ptr field"
            )));
        };
        if perm != RegionPerm::ReadOnly {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is ReadWrite in contract; use rw_slice"
            )));
        }
        if std::mem::size_of::<T>() as u64 != elem_size {
            return Err(RuntimeError::Precondition(format!(
                "element size mismatch on slot {slot}: got {}B, contract expects {elem_size}B",
                std::mem::size_of::<T>()
            )));
        }
        let ptr = slice.as_ptr() as usize;
        if !slice.is_empty() && align_bytes > 1 && (ptr % align_bytes as usize) != 0 {
            return Err(RuntimeError::Precondition(format!(
                "pointer 0x{ptr:x} on slot {slot} violates contract alignment {align_bytes}B"
            )));
        }
        let byte_len = slice.len().saturating_mul(std::mem::size_of::<T>());
        if let Some(lslot) = len_field_idx {
            if (self.set_mask & (1u128 << lslot)) == 0 {
                self.u64_slot(lslot, slice.len() as u64)?;
            }
        }
        self.write_u64_at(offset, ptr as u64);
        self.set_mask |= 1u128 << slot;
        self.ptr_ranges[slot].write((ptr, ptr.saturating_add(byte_len)));
        self.slice_lens[slot].write(slice.len() as u64);
        Ok(self)
    }

    /// Bind a read-write slice to context pointer field `name` (auto-populates its `len_param` if unset).
    #[inline]
    pub fn rw_slice<T: PodElem>(
        &mut self,
        name: &str,
        slice: &'a mut [T],
    ) -> Result<&mut Self, RuntimeError> {
        let slot = self.handle.field_slot(name)?;
        self.rw_slice_slot(slot, slice)
    }

    /// Bind a read-write slice by pre-resolved slot index (zero string lookup).
    #[inline]
    pub fn rw_slice_slot<T: PodElem>(
        &mut self,
        slot: usize,
        slice: &'a mut [T],
    ) -> Result<&mut Self, RuntimeError> {
        let Some(FieldMeta::Ptr {
            offset,
            perm,
            elem_size,
            align_bytes,
            len_field_idx,
            ..
        }) = self.handle.fields.get(slot).copied()
        else {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is not a Ptr field"
            )));
        };
        if perm != RegionPerm::ReadWrite {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is ReadOnly in contract; use ro_slice"
            )));
        }
        if std::mem::size_of::<T>() as u64 != elem_size {
            return Err(RuntimeError::Precondition(format!(
                "element size mismatch on slot {slot}: got {}B, contract expects {elem_size}B",
                std::mem::size_of::<T>()
            )));
        }
        let ptr = slice.as_mut_ptr() as usize;
        if !slice.is_empty() && align_bytes > 1 && (ptr % align_bytes as usize) != 0 {
            return Err(RuntimeError::Precondition(format!(
                "pointer 0x{ptr:x} on slot {slot} violates contract alignment {align_bytes}B"
            )));
        }
        let byte_len = slice.len().saturating_mul(std::mem::size_of::<T>());
        if let Some(lslot) = len_field_idx {
            if (self.set_mask & (1u128 << lslot)) == 0 {
                self.u64_slot(lslot, slice.len() as u64)?;
            }
        }
        self.write_u64_at(offset, ptr as u64);
        self.set_mask |= 1u128 << slot;
        self.ptr_ranges[slot].write((ptr, ptr.saturating_add(byte_len)));
        self.slice_lens[slot].write(slice.len() as u64);
        Ok(self)
    }

    /// Bind a `u64` scalar field by name.
    #[inline]
    pub fn u64(&mut self, name: &str, val: u64) -> Result<&mut Self, RuntimeError> {
        let slot = self.handle.field_slot(name)?;
        self.u64_slot(slot, val)
    }

    /// Bind a `u64` scalar field by pre-resolved slot index.
    #[inline]
    pub fn u64_slot(&mut self, slot: usize, val: u64) -> Result<&mut Self, RuntimeError> {
        let Some(FieldMeta::Scalar64 {
            offset,
            min_u64,
            max_u64,
        }) = self.handle.fields.get(slot).copied()
        else {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is not a Scalar64 field"
            )));
        };
        if val < min_u64 || val > max_u64 {
            return Err(RuntimeError::Precondition(format!(
                "scalar value {val} on slot {slot} outside contract range {min_u64}..={max_u64}"
            )));
        }
        self.write_u64_at(offset, val);
        self.set_mask |= 1u128 << slot;
        Ok(self)
    }

    /// Bind an `f32` scalar field by name.
    #[inline]
    pub fn f32(&mut self, name: &str, val: f32) -> Result<&mut Self, RuntimeError> {
        let slot = self.handle.field_slot(name)?;
        self.f32_slot(slot, val)
    }

    /// Bind an `f32` scalar field by pre-resolved slot index.
    #[inline]
    pub fn f32_slot(&mut self, slot: usize, val: f32) -> Result<&mut Self, RuntimeError> {
        let Some(FieldMeta::F32 { offset }) = self.handle.fields.get(slot).copied() else {
            return Err(RuntimeError::Precondition(format!(
                "slot {slot} is not an F32 field"
            )));
        };
        self.write_f32_at(offset, val);
        self.set_mask |= 1u128 << slot;
        Ok(self)
    }

    /// Bind an `f64` scalar field (packed as IEEE-754 `u64` bits in a `Scalar64` field) by name.
    #[inline]
    pub fn f64(&mut self, name: &str, val: f64) -> Result<&mut Self, RuntimeError> {
        self.u64(name, val.to_bits())
    }

    /// Bind an `f64` scalar field (packed as IEEE-754 `u64` bits) by pre-resolved slot index.
    #[inline]
    pub fn f64_slot(&mut self, slot: usize, val: f64) -> Result<&mut Self, RuntimeError> {
        self.u64_slot(slot, val.to_bits())
    }

    #[inline]
    fn validate_all(&self) -> Result<(), RuntimeError> {
        if self.set_mask != self.handle.full_mask {
            return Err(RuntimeError::Precondition(format!(
                "missing ctx fields before call (bound mask 0x{:x} != expected 0x{:x})",
                self.set_mask, self.handle.full_mask
            )));
        }
        // Verify every bound pointer slice is at least as large as its bound len_param scalar!
        for &(slot, len_offset) in &self.handle.len_checks {
            let req_len = self.read_u64_at(len_offset);
            // SAFETY: `self.set_mask == full_mask` guarantees `slot` was written.
            let slen = unsafe { self.slice_lens[slot].assume_init() };
            if slen < req_len {
                return Err(RuntimeError::Precondition(format!(
                    "slice on slot {slot} has len {slen} < contract len field {req_len}",
                )));
            }
        }
        // Verify disjointness across any contract-declared disjoint regions
        if !self.handle.disjoint_pairs.is_empty() {
            for &(fa, fb) in &self.handle.disjoint_pairs {
                // SAFETY: `self.set_mask == full_mask` guarantees both `fa` and `fb` were written.
                let (a0, a1) = unsafe { self.ptr_ranges[fa].assume_init() };
                let (b0, b1) = unsafe { self.ptr_ranges[fb].assume_init() };
                if a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1 {
                    return Err(RuntimeError::Precondition(format!(
                        "disjoint regions on slots {fa} and {fb} overlap in memory"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Execute a verified `returns void` kernel.
    #[inline]
    pub fn run_void(&mut self) -> Result<(), RuntimeError> {
        self.validate_all()?;
        if self.handle.returns != ReturnDecl::Void {
            return Err(RuntimeError::Precondition(
                "run_void called on non-void-returning kernel".into(),
            ));
        }
        let _ = unsafe { self.handle.call_raw_u64(self.buf.as_ptr() as *const u8) };
        Ok(())
    }

    /// Execute a verified `returns u64`/`u32` kernel (masking sub-64-bit returns cleanly).
    #[inline]
    pub fn run_u64(&mut self) -> Result<u64, RuntimeError> {
        self.validate_all()?;
        let ReturnDecl::Scalar { bits } = self.handle.returns else {
            return Err(RuntimeError::Precondition(
                "run_u64 called on non-scalar-returning kernel".into(),
            ));
        };
        let raw = unsafe { self.handle.call_raw_u64(self.buf.as_ptr() as *const u8) };
        let masked = if bits < 64 {
            raw & ((1u64 << bits) - 1)
        } else {
            raw
        };
        Ok(masked)
    }

    /// Execute a verified `returns f32` kernel.
    #[inline]
    pub fn run_f32(&mut self) -> Result<f32, RuntimeError> {
        self.validate_all()?;
        if self.handle.returns != ReturnDecl::Float32 {
            return Err(RuntimeError::Precondition(
                "run_f32 called on non-f32-returning kernel".into(),
            ));
        }
        Ok(unsafe { self.handle.call_raw_f32(self.buf.as_ptr() as *const u8) })
    }

    /// Execute a verified `f64`-returning kernel (ABI-packed as `u64` IEEE-754 bits in `rax`).
    #[inline]
    pub fn run_f64(&mut self) -> Result<f64, RuntimeError> {
        if !matches!(self.handle.returns, ReturnDecl::Scalar { bits: 64 }) {
            return Err(RuntimeError::Precondition(
                "run_f64 called on non-64-bit-scalar-returning kernel".into(),
            ));
        }
        self.run_u64().map(f64::from_bits)
    }
}

/// Maximum `ContextStruct` byte size supported by stack-compact [`FastCtx`].
pub const MAX_FAST_CTX_BYTES: usize = 128;

/// Pre-validated, fixed-arity, stack-compact handle for ultra-low-latency (`< 10 ns` overhead)
/// calls to verified 1D `ContextStruct` kernels from Rust hot loops.
///
/// Created once via [`GenericCtxHandle::prepare_fast`] or [`GenericCtxHandle::prepare_fast_scalars`];
/// enforces every contract precondition (slice lengths, scalar bounds, optional pointer alignment,
/// and `RO`-vs-`RO` disjointness; `RO`-vs-`RW` and `RW`-vs-`RW` disjointness are already guaranteed
/// by Rust's `&`/`&mut` rules).
pub struct FastCtx<
    T: PodElem,
    const RO: usize,
    const RW: usize,
    const F32S: usize,
    const U64S: usize = 0,
> {
    kernel: Arc<VerifiedKernel>,
    code_ptr: *const u8,
    abi: Abi,
    returns: ReturnDecl,
    ro_offs: [usize; RO],
    rw_offs: [usize; RW],
    f32_offs: [usize; F32S],
    u64_specs: [(usize, u64, u64); U64S],
    ro_aligns: [usize; RO],
    rw_aligns: [usize; RW],
    len_off: usize,
    min_len: u64,
    max_len: u64,
    has_align_check: bool,
    ro_disjoint_pairs: Vec<(usize, usize)>,
    _marker: PhantomData<fn(&[T], &mut [T])>,
}

// SAFETY: `kernel` owns the immutable W^X executable page to which `code_ptr` points.
unsafe impl<T: PodElem, const RO: usize, const RW: usize, const F32S: usize, const U64S: usize> Send
    for FastCtx<T, RO, RW, F32S, U64S>
{}
unsafe impl<T: PodElem, const RO: usize, const RW: usize, const F32S: usize, const U64S: usize> Sync
    for FastCtx<T, RO, RW, F32S, U64S>
{}

impl<T: PodElem, const RO: usize, const RW: usize, const F32S: usize, const U64S: usize>
    FastCtx<T, RO, RW, F32S, U64S>
{
    /// Inspect the TCB verification certificate of the bound kernel.
    #[inline]
    pub fn certificate(&self) -> &VerificationCertificate {
        self.kernel.certificate()
    }

    #[inline(always)]
    fn write_u64(buf: &mut [MaybeUninit<u64>; MAX_FAST_CTX_BYTES / 8], offset: usize, val: u64) {
        if (offset & 7) == 0 {
            buf[offset >> 3].write(val);
        } else {
            let bytes = val.to_le_bytes();
            unsafe {
                let dst = (buf.as_mut_ptr() as *mut u8).add(offset);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, 8);
            }
        }
    }

    #[inline(always)]
    fn write_f32(buf: &mut [MaybeUninit<u64>; MAX_FAST_CTX_BYTES / 8], offset: usize, val: f32) {
        if (offset & 3) == 0 {
            unsafe {
                let dst = (buf.as_mut_ptr() as *mut u32).add(offset >> 2);
                dst.write(val.to_bits());
            }
        } else {
            let bytes = val.to_le_bytes();
            unsafe {
                let dst = (buf.as_mut_ptr() as *mut u8).add(offset);
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, 4);
            }
        }
    }

    #[inline(always)]
    fn build_frame(
        &self,
        ro: &[&[T]; RO],
        rw: &mut [&mut [T]; RW],
        f32s: [f32; F32S],
        u64s: [u64; U64S],
        buf: &mut [MaybeUninit<u64>; MAX_FAST_CTX_BYTES / 8],
    ) -> Result<(), RuntimeError> {
        let n = ro
            .first()
            .map(|s| s.len())
            .or_else(|| rw.first().map(|s| s.len()))
            .unwrap_or(0);
        let n_u64 = n as u64;
        if n_u64 < self.min_len || n_u64 > self.max_len {
            return Err(RuntimeError::Precondition(format!(
                "length {n} outside contract range {}..={}",
                self.min_len, self.max_len
            )));
        }
        for i in 0..RO {
            if ro[i].len() < n {
                return Err(RuntimeError::Precondition(format!(
                    "ro slice {i} len {} < {n}",
                    ro[i].len()
                )));
            }
            Self::write_u64(buf, self.ro_offs[i], ro[i].as_ptr() as u64);
        }
        for i in 0..RW {
            if rw[i].len() < n {
                return Err(RuntimeError::Precondition(format!(
                    "rw slice {i} len {} < {n}",
                    rw[i].len()
                )));
            }
            Self::write_u64(buf, self.rw_offs[i], rw[i].as_mut_ptr() as u64);
        }
        if self.has_align_check && n > 0 {
            for i in 0..RO {
                let align = self.ro_aligns[i];
                if align > 1 && (ro[i].as_ptr() as usize) % align != 0 {
                    return Err(RuntimeError::Precondition(format!(
                        "ro slice {i} violates contract alignment {align}B"
                    )));
                }
            }
            for i in 0..RW {
                let align = self.rw_aligns[i];
                if align > 1 && (rw[i].as_ptr() as usize) % align != 0 {
                    return Err(RuntimeError::Precondition(format!(
                        "rw slice {i} violates contract alignment {align}B"
                    )));
                }
            }
        }
        if !self.ro_disjoint_pairs.is_empty() {
            let elem_bytes = std::mem::size_of::<T>();
            for &(ia, ib) in &self.ro_disjoint_pairs {
                let a0 = ro[ia].as_ptr() as usize;
                let a1 = a0.saturating_add(ro[ia].len().saturating_mul(elem_bytes));
                let b0 = ro[ib].as_ptr() as usize;
                let b1 = b0.saturating_add(ro[ib].len().saturating_mul(elem_bytes));
                if a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1 {
                    return Err(RuntimeError::Precondition(format!(
                        "disjoint ro slices {ia} and {ib} overlap in memory"
                    )));
                }
            }
        }
        Self::write_u64(buf, self.len_off, n_u64);
        for i in 0..F32S {
            Self::write_f32(buf, self.f32_offs[i], f32s[i]);
        }
        for i in 0..U64S {
            let (off, lo, hi) = self.u64_specs[i];
            let v = u64s[i];
            if v < lo || v > hi {
                return Err(RuntimeError::Precondition(format!(
                    "u64 scalar {i} value {v} outside contract range {lo}..={hi}"
                )));
            }
            Self::write_u64(buf, off, v);
        }
        Ok(())
    }

    /// Execute a verified `returns void` kernel with `f32` and `u64` scalar parameters.
    #[inline(always)]
    pub fn run_void_with_u64s(
        &self,
        ro: [&[T]; RO],
        mut rw: [&mut [T]; RW],
        f32s: [f32; F32S],
        u64s: [u64; U64S],
    ) -> Result<(), RuntimeError> {
        if self.returns != ReturnDecl::Void {
            return Err(RuntimeError::Precondition(
                "run_void called on non-void-returning kernel".into(),
            ));
        }
        let mut buf = [MaybeUninit::<u64>::uninit(); MAX_FAST_CTX_BYTES / 8];
        self.build_frame(&ro, &mut rw, f32s, u64s, &mut buf)?;
        let _ = unsafe { call_1(self.code_ptr, self.abi, buf.as_ptr() as u64) };
        Ok(())
    }

    /// Execute a verified `returns u64`/`u32` kernel with `f32` and `u64` scalar parameters.
    #[inline(always)]
    pub fn run_u64_with_u64s(
        &self,
        ro: [&[T]; RO],
        mut rw: [&mut [T]; RW],
        f32s: [f32; F32S],
        u64s: [u64; U64S],
    ) -> Result<u64, RuntimeError> {
        let ReturnDecl::Scalar { bits } = self.returns else {
            return Err(RuntimeError::Precondition(
                "run_u64 called on non-scalar-returning kernel".into(),
            ));
        };
        let mut buf = [MaybeUninit::<u64>::uninit(); MAX_FAST_CTX_BYTES / 8];
        self.build_frame(&ro, &mut rw, f32s, u64s, &mut buf)?;
        let raw = unsafe { call_1(self.code_ptr, self.abi, buf.as_ptr() as u64) };
        let masked = if bits < 64 {
            raw & ((1u64 << bits) - 1)
        } else {
            raw
        };
        Ok(masked)
    }

    /// Execute a verified `returns f32` kernel with `f32` and `u64` scalar parameters.
    #[inline(always)]
    pub fn run_f32_with_u64s(
        &self,
        ro: [&[T]; RO],
        mut rw: [&mut [T]; RW],
        f32s: [f32; F32S],
        u64s: [u64; U64S],
    ) -> Result<f32, RuntimeError> {
        if self.returns != ReturnDecl::Float32 {
            return Err(RuntimeError::Precondition(
                "run_f32 called on non-f32-returning kernel".into(),
            ));
        }
        let mut buf = [MaybeUninit::<u64>::uninit(); MAX_FAST_CTX_BYTES / 8];
        self.build_frame(&ro, &mut rw, f32s, u64s, &mut buf)?;
        Ok(unsafe { call_1_f32(self.code_ptr, self.abi, buf.as_ptr() as u64) })
    }

    /// Execute a verified `f64`-returning kernel (IEEE-754 bits packed in `u64`) with `f32` and `u64` scalars.
    #[inline(always)]
    pub fn run_f64_with_u64s(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f32s: [f32; F32S],
        u64s: [u64; U64S],
    ) -> Result<f64, RuntimeError> {
        if !matches!(self.returns, ReturnDecl::Scalar { bits: 64 }) {
            return Err(RuntimeError::Precondition(
                "run_f64 called on non-64-bit-scalar-returning kernel".into(),
            ));
        }
        self.run_u64_with_u64s(ro, rw, f32s, u64s).map(f64::from_bits)
    }
}

impl<T: PodElem, const RO: usize, const RW: usize, const F32S: usize> FastCtx<T, RO, RW, F32S, 0> {
    /// Execute a verified `returns void` kernel with minimal stack & check overhead.
    #[inline(always)]
    pub fn run_void(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f32s: [f32; F32S],
    ) -> Result<(), RuntimeError> {
        self.run_void_with_u64s(ro, rw, f32s, [])
    }

    /// Execute a verified `returns u64`/`u32` kernel with minimal stack & check overhead.
    #[inline(always)]
    pub fn run_u64(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f32s: [f32; F32S],
    ) -> Result<u64, RuntimeError> {
        self.run_u64_with_u64s(ro, rw, f32s, [])
    }

    /// Execute a verified `returns f32` kernel with minimal stack & check overhead.
    #[inline(always)]
    pub fn run_f32(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f32s: [f32; F32S],
    ) -> Result<f32, RuntimeError> {
        self.run_f32_with_u64s(ro, rw, f32s, [])
    }

    /// Execute a verified `f64`-returning kernel (IEEE-754 bits packed in `u64`) with minimal stack overhead.
    #[inline(always)]
    pub fn run_f64(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f32s: [f32; F32S],
    ) -> Result<f64, RuntimeError> {
        self.run_f64_with_u64s(ro, rw, f32s, [])
    }
}

impl<T: PodElem, const RO: usize, const RW: usize, const F64S: usize> FastCtx<T, RO, RW, 0, F64S> {
    /// Execute a verified `returns void` kernel with `f64` scalar parameters (packed as IEEE-754 `u64` bits).
    #[inline(always)]
    pub fn run_void_f64(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f64s: [f64; F64S],
    ) -> Result<(), RuntimeError> {
        let mut bits = [0u64; F64S];
        for i in 0..F64S {
            bits[i] = f64s[i].to_bits();
        }
        self.run_void_with_u64s(ro, rw, [], bits)
    }

    /// Execute a verified `f64`-returning kernel with `f64` scalar parameters (packed as IEEE-754 `u64` bits).
    #[inline(always)]
    pub fn run_f64_with_f64s(
        &self,
        ro: [&[T]; RO],
        rw: [&mut [T]; RW],
        f64s: [f64; F64S],
    ) -> Result<f64, RuntimeError> {
        let mut bits = [0u64; F64S];
        for i in 0..F64S {
            bits[i] = f64s[i].to_bits();
        }
        self.run_f64_with_u64s(ro, rw, [], bits)
    }
}

/// One-line static `OnceLock` cache for any verified kernel handle (e.g. `GenericCtxHandle` or
/// `ClothHingeHandle`). Verifies once on first call, then returns in `< 1 ns` across all threads;
/// caches `None` cleanly if the host CPU lacks required SIMD features so callers fall back safely.
pub struct CachedKernel<T> {
    cell: OnceLock<(Option<(String, String)>, Option<T>)>,
}

impl<T> CachedKernel<T> {
    /// Create an empty `const`-constructible `CachedKernel` suitable for `static` items.
    pub const fn new() -> Self {
        Self {
            cell: OnceLock::new(),
        }
    }

    /// Initialize once via `init`, caching `Some(handle)` on success or `None` on fallback.
    #[inline]
    pub fn get_or_init(&self, init: impl FnOnce() -> Result<T, RuntimeError>) -> Option<&T> {
        self.cell.get_or_init(|| (None, init().ok())).1.as_ref()
    }
}

impl CachedKernel<GenericCtxHandle> {
    /// One-line `.kasm` verify + CPU-dispatch + cache for any `ContextStruct` kernel.
    ///
    /// Atomically binds `(key, kasm_texts)` together with the compiled handle inside a single
    /// `OnceLock`, returning `None` if called with a different `(key, kasm_texts)` pair so
    /// concurrent callers can never silently bind a mismatched signature to a handle (`C4`).
    #[inline]
    pub fn get_or_init_kasm(&self, key: &str, kasm_texts: &[&str]) -> Option<&GenericCtxHandle> {
        let digest = sha256_json(&kasm_texts);
        let entry = self.cell.get_or_init(|| {
            let handle = GenericCtxHandle::from_kasm_text_variants(key, kasm_texts).ok();
            (Some((key.to_string(), digest.clone())), handle)
        });
        match &entry.0 {
            Some((prev_key, prev_digest)) if prev_key == key && prev_digest == &digest => {
                entry.1.as_ref()
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_ctx_enforces_asymmetric_disjoint_from() {
        // Region `dst` (slot 1) declares `disjoint=src` (slot 0), while `src` does NOT declare `disjoint=dst`.
        let kasm = "kernel asym_disj\nabi portable\nfeatures avx2\nreturns void\n\
            region src ro elem=4 len=n\n\
            region dst rw elem=4 len=n disjoint=src\n\
            param ctx ctx {\n  +0 src ptr(src)\n  +8 dst ptr(dst)\n  +16 n u64(0..=1048576)\n}\n\
            entry:\n  ret\n";
        let reg = RuntimeRegistry::new();
        let h = GenericCtxHandle::from_kasm_text_variants_in(&reg, "asym_disj", &[kasm])
            .expect("verifies");
        let mut buf = vec![1.0f32; 16];
        let mut out = vec![0.0f32; 16];
        // Disjoint buffers succeed
        h.call()
            .ro_slice("src", &buf)
            .unwrap()
            .rw_slice("dst", &mut out)
            .unwrap()
            .run_void()
            .expect("disjoint buffers must succeed");
        // Verify disjoint_pairs captured (0, 1) despite declaration being on slot 1 only!
        assert_eq!(h.disjoint_pairs, vec![(0, 1)]);
        // Verify auto-len failure does NOT pollute set_mask on GenericCtxCall:
        let mut call = h.call();
        let big = vec![0.0f32; 1_048_577]; // exceeds max_u64 = 1_048_576!
        assert!(call.ro_slice("src", &big).is_err());
        assert_eq!(call.set_mask, 0, "failed ro_slice auto-len must NOT leave slot bit set in set_mask!");
        // Verify assert_f32_close rejects NaN tolerances and NaN values!
        assert!(crate::assert_f32_close("nan_tol", &[1.0], &[2.0], f32::NAN, 0.0).is_err());
        assert!(crate::assert_f32_close("nan_val", &[f32::NAN], &[1.0], 1e-3, 1e-3).is_err());
        let _ = &mut buf;
    }

    #[test]
    fn fast_ctx_enforces_bounds_types_return_kind_and_ro_disjointness() {
        let kasm = "kernel fast_ro_disj\nabi portable\nfeatures avx2\nreturns void\n\
            region a ro elem=4 len=n disjoint=b\n\
            region b ro elem=4 len=n disjoint=a\n\
            region out rw elem=4 len=n disjoint=a,b\n\
            param ctx ctx {\n  +0 a ptr(a)\n  +8 b ptr(b)\n  +16 out ptr(out)\n  +24 n u64(0..=1024)\n  +32 k f32\n}\n\
            entry:\n  ret\n";
        let reg = RuntimeRegistry::new();
        let h = GenericCtxHandle::from_kasm_text_variants_in(&reg, "fast_ro_disj", &[kasm])
            .expect("verifies");
        // Missing field rejected
        assert!(h.prepare_fast::<f32, 2, 1, 0>(["a", "b"], ["out"], "n", []).is_err());
        // Wrong element size rejected
        assert!(h.prepare_fast::<f64, 2, 1, 1>(["a", "b"], ["out"], "n", ["k"]).is_err());
        // ReadOnly bound as RW rejected
        assert!(h.prepare_fast::<f32, 1, 2, 1>(["a"], ["b", "out"], "n", ["k"]).is_err());
        // Duplicate field rejected
        assert!(h.prepare_fast::<f32, 2, 1, 1>(["a", "a"], ["out"], "n", ["k"]).is_err());

        let fast = h
            .prepare_fast::<f32, 2, 1, 1>(["a", "b"], ["out"], "n", ["k"])
            .expect("prepare_fast");
        let a = vec![1.0f32; 16];
        let b = vec![2.0f32; 16];
        let mut out = vec![0.0f32; 16];
        // Valid disjoint call succeeds
        fast.run_void([&a, &b], [&mut out], [3.0]).expect("valid call");
        // Overlapping RO-vs-RO slices MUST be rejected!
        assert!(fast.run_void([&a, &a], [&mut out], [3.0]).is_err());
        // Shorter RW slice rejected!
        let mut short_out = vec![0.0f32; 8];
        assert!(fast.run_void([&a, &b], [&mut short_out], [3.0]).is_err());
        // Exceeding max_len (1024) rejected!
        let big_a = vec![1.0f32; 1025];
        let big_b = vec![2.0f32; 1025];
        let mut big_out = vec![0.0f32; 1025];
        assert!(fast.run_void([&big_a, &big_b], [&mut big_out], [3.0]).is_err());
        // Wrong return kind rejected!
        assert!(fast.run_f32([&a, &b], [&mut out], [3.0]).is_err());
        assert!(fast.run_u64([&a, &b], [&mut out], [3.0]).is_err());

        // In-place `RO == 0, RW == 1` kernel compiles and runs cleanly (SEC-32)
        let kasm_inplace = "kernel fast_inplace\nabi portable\nfeatures avx2\nreturns void\n\
            region buf rw elem=4 len=n\n\
            param ctx ctx {\n  +0 buf ptr(buf)\n  +8 n u64(0..=1024)\n}\n\
            entry:\n  ret\n";
        let h_in = GenericCtxHandle::from_kasm_text_variants_in(&reg, "fast_inplace", &[kasm_inplace])
            .expect("verifies");
        let f_in = h_in.prepare_fast::<f32, 0, 1, 0>([], ["buf"], "n", []).expect("prepare inplace");
        f_in.run_void([], [&mut out], []).expect("run inplace");

        // FastCtx with extra u64/f64 scalar fields enforces verified scalar bounds and round-trips f64 bits
        let kasm_f64 = "kernel fast_f64_scalar\nabi portable\nfeatures avx2\nreturns u64\n\
            region xs ro elem=8 len=n\n\
            param ctx ctx {\n  +0 xs ptr(xs)\n  +8 n u64(0..=1024)\n  +16 scale u64(0..=18446744073709551615)\n  +24 mode u64(1..=3)\n}\n\
            entry:\n  mov rax, [arg0+16]\n  ret\n";
        let h_f64 = GenericCtxHandle::from_kasm_text_variants_in(&reg, "fast_f64_scalar", &[kasm_f64])
            .expect("verifies");
        // Reject non-Scalar64 as u64 field, and reject missing scalar
        assert!(h_f64.prepare_fast_scalars::<f64, 1, 0, 0, 1>(["xs"], [], "n", [], ["scale"]).is_err());
        assert!(h_f64.prepare_fast_scalars::<f64, 1, 0, 0, 2>(["xs"], [], "n", [], ["scale", "scale"]).is_err());
        let fast_u64 = h_f64
            .prepare_fast_scalars::<f64, 1, 0, 0, 2>(["xs"], [], "n", [], ["scale", "mode"])
            .expect("prepare_fast_scalars");
        let xs = vec![1.0f64; 8];
        // Mode out-of-range (0 or 4) rejected!
        assert!(fast_u64.run_u64_with_u64s([&xs], [], [], [3.25f64.to_bits(), 0]).is_err());
        assert!(fast_u64.run_u64_with_u64s([&xs], [], [], [3.25f64.to_bits(), 4]).is_err());
        let got_f64 = fast_u64
            .run_f64_with_u64s([&xs], [], [], [3.25f64.to_bits(), 2])
            .expect("valid f64 roundtrip");
        assert_eq!(got_f64, 3.25f64);
        // GenericCtxCall f64/run_f64 convenience also round-trips cleanly
        let got_generic = h_f64
            .call()
            .ro_slice("xs", &xs)
            .unwrap()
            .f64("scale", -42.5)
            .unwrap()
            .u64("mode", 1)
            .unwrap()
            .run_f64()
            .expect("generic run_f64");
        assert_eq!(got_generic, -42.5f64);

        // Audit security regressions:
        // 1. Binding a ReadWrite region via `ro_slice` or `prepare_fast(ro_names=...)` MUST fail!
        assert!(h_in.call().ro_slice("buf", &a).is_err());
        assert!(h_in.prepare_fast::<f32, 1, 0, 0>(["buf"], [], "n", []).is_err());
        // 2. `run_void` on a non-void-returning kernel MUST fail!
        assert!(fast_u64.run_void_with_u64s([&xs], [], [], [1.0f64.to_bits(), 1]).is_err());
        assert!(h_f64
            .call()
            .ro_slice("xs", &xs)
            .unwrap()
            .f64("scale", 1.0)
            .unwrap()
            .u64("mode", 1)
            .unwrap()
            .run_void()
            .is_err());
        // 3. `GenericCtxHandle::new` MUST reject a mismatched Contract (contract_sha256 check)!
        let (k_f64, mut forged_contract) = reg
            .get_or_register_kasm_text_variants("fast_f64_scalar", &[kasm_f64])
            .unwrap();
        forged_contract.name = "forged_name".into();
        assert!(GenericCtxHandle::new(k_f64, &forged_contract).is_err());
    }

    #[test]
    fn final_sweep_cached_kernel_race_and_m5_regressions() {
        use std::sync::{Arc, Barrier};

        // C4: Concurrent `get_or_init_kasm` with two distinct (key, kasm) pairs must NEVER bind
        // the wrong signature to a handle.
        let kasm_a = "kernel c4_a\nabi portable\nfeatures avx2\nreturns u64\n\
            param ctx ctx {\n  +0 n u64(0..=100)\n}\n\
            entry:\n  mov ret0, 111\n  ret\n";
        let kasm_b = "kernel c4_b\nabi portable\nfeatures avx2\nreturns u64\n\
            param ctx ctx {\n  +0 n u64(0..=100)\n}\n\
            entry:\n  mov ret0, 222\n  ret\n";
        for _ in 0..40 {
            let ck: Arc<CachedKernel<GenericCtxHandle>> = Arc::new(CachedKernel::new());
            let bar = Arc::new(Barrier::new(2));
            let cka = Arc::clone(&ck);
            let ba = Arc::clone(&bar);
            let t1 = std::thread::spawn(move || {
                ba.wait();
                cka.get_or_init_kasm("c4_a", &[kasm_a]).map(|h| {
                    h.call().u64("n", 0).unwrap().run_u64().unwrap()
                })
            });
            let ckb = Arc::clone(&ck);
            let bb = Arc::clone(&bar);
            let t2 = std::thread::spawn(move || {
                bb.wait();
                ckb.get_or_init_kasm("c4_b", &[kasm_b]).map(|h| {
                    h.call().u64("n", 0).unwrap().run_u64().unwrap()
                })
            });
            let r1 = t1.join().unwrap();
            let r2 = t2.join().unwrap();
            assert_ne!(r1.is_some(), r2.is_some(), "C4: exactly one concurrent key must win");
            if let Some(v) = r1 {
                assert_eq!(v, 111, "C4: key c4_a ran wrong kernel");
                assert!(ck.get_or_init_kasm("c4_b", &[kasm_b]).is_none());
            }
            if let Some(v) = r2 {
                assert_eq!(v, 222, "C4: key c4_b ran wrong kernel");
                assert!(ck.get_or_init_kasm("c4_a", &[kasm_a]).is_none());
            }
        }

        // M5.1: `run_f64()` MUST reject a `returns u32` kernel
        let reg = RuntimeRegistry::new();
        let kasm_u32 = "kernel m5_u32\nabi portable\nfeatures avx2\nreturns u32\n\
            region x ro elem=4 len=n\n\
            param ctx ctx {\n  +0 x ptr(x)\n  +8 n u64(0..=100)\n}\n\
            entry:\n  mov32 ret0, 7\n  ret\n";
        let h_u32 = GenericCtxHandle::from_kasm_text_variants_in(&reg, "m5_u32", &[kasm_u32]).unwrap();
        let xs = [1.0f32; 4];
        assert!(h_u32.call().ro_slice("x", &xs).unwrap().run_f64().is_err());
        let fast_u32 = h_u32.prepare_fast::<f32, 1, 0, 0>(["x"], [], "n", []).unwrap();
        assert!(fast_u32.run_f64([&xs], [], []).is_err());

        // M5.2: Empty `&[]` (dangling ptr=4) MUST succeed on an `align=64` kernel via `FastCtx`
        let kasm_al64 = "kernel m5_al64\nabi portable\nfeatures avx2\nreturns void\n\
            region out rw elem=4 len=n align=64\n\
            param ctx ctx {\n  +0 out ptr(out)\n  +8 n u64(0..=100)\n}\n\
            entry:\n  ret\n";
        let h_al64 = GenericCtxHandle::from_kasm_text_variants_in(&reg, "m5_al64", &[kasm_al64]).unwrap();
        let fast_al64 = h_al64.prepare_fast::<f32, 0, 1, 0>([], ["out"], "n", []).unwrap();
        let mut empty: [f32; 0] = [];
        fast_al64.run_void([], [&mut empty], []).expect("M5: empty slice on align=64 must succeed");
    }
}
