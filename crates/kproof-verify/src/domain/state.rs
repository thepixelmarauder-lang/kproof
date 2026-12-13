#![forbid(unsafe_code)]

use super::facts::{pow2_align, FactStore, SymAtom, SymExpr, SymScalar};
use crate::decode::{MemAddr, MemSize};
use kproof_spec::{
    Arch, Contract, CpuFeature, CtxFieldKind, DiagCode, Diagnostic, Gpr, InvariantReg,
    LoopInvariant, LoopVariant, ParamKind, RegionPerm, SymFact, MAX_PROLOGUE_SAVES,
    MAX_SAFE_REGION_BYTES, MAX_XMM_SAVES,
};
use std::collections::BTreeMap;

/// Abstract pointer strictly tied to a single declared memory region (provenance).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymPtr {
    pub region_idx: usize,
    /// Fixed byte offset from region start (proven non-negative, <= MAX_SAFE_REGION_BYTES).
    pub offset_bytes: u64,
}

/// Abstract value held by a 64-bit general-purpose register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbsVal {
    Uninit,
    Initial(Gpr),
    Scalar(SymScalar),
    Ptr(SymPtr),
    /// Read-only pointer to `contract.params[param_idx]` (which MUST be `ParamKind::ContextStruct`).
    CtxPtr { param_idx: usize },
}

/// Relational difference-bound fact store over immutable `SymAtom`s.
/// Entry `(a, b) -> c` represents the proven mathematical inequality `a + c <= b` (in Z, with a,b >= 0).

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlagsState {
    Unknown,
    Cmp64 {
        lhs_reg: Option<Gpr>,
        lhs: SymScalar,
        rhs_reg: Option<Gpr>,
        rhs: SymScalar,
    },
    TestZero64 {
        reg: Option<Gpr>,
        val: SymScalar,
    },
}

/// Complete abstract machine state at a program point (GPRs + bounded saved stack + flags + facts + SIMD/mask init).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbstractState {
    pub regs: [AbsVal; Gpr::COUNT],
    /// Exact LIFO stack of pushed pristine callee-saved GPRs (`len <= MAX_PROLOGUE_SAVES`).
    pub saved_stack: Vec<Gpr>,
    /// Fixed prologue vector save frame slots (`[rsp/sp + 16*i]`): `Some((k, saved_bytes))`
    /// holds original callee-saved vector reg `k` along with the exact byte width stored (8 or 16).
    pub saved_xmm_slots: Vec<Option<(u8, u8)>>,
    /// True while callee-saved vector reg `k` still holds (or has restored) its ABI entry value.
    pub xmm_pristine: [bool; 32],
    pub vec_init: [bool; 32],
    pub mask_init: [bool; 8],
    pub flags: FlagsState,
    pub facts: FactStore,
    pub next_temp_id: u32,
}

impl AbstractState {
    pub fn from_contract(contract: &Contract) -> Self {
        let mut regs = std::array::from_fn(|_| AbsVal::Uninit);
        let mut facts = FactStore::default();

        // Seed all 64-bit scalar symbols (both top-level params and ContextStruct Scalar64 fields)
        for (_, info) in contract.scalar_sym_table() {
            if info.bits == 64 {
                facts.set_atom_bounds(SymAtom::Param(info.sym_id), info.min_u64, info.max_u64);
            }
        }

        let sp_reg = contract.abi.stack_reg();
        regs[sp_reg.index()] = AbsVal::Initial(sp_reg);
        for &cs in contract.abi.callee_saved() {
            regs[cs.index()] = AbsVal::Initial(cs);
        }

        let arg_regs = contract.abi.arg_regs();
        for (i, param) in contract.params.iter().enumerate() {
            let reg = arg_regs[i];
            match &param.kind {
                ParamKind::Scalar {
                    bits,
                    min_u64,
                    max_u64,
                } => {
                    if *bits == 64 {
                        let sym = contract
                            .scalar_sym_by_name(&param.name)
                            .expect("scalar param in table");
                        regs[reg.index()] = AbsVal::Scalar(SymScalar {
                            min: *min_u64,
                            max: *max_u64,
                            expr: Some(SymExpr {
                                atom: SymAtom::Param(sym.sym_id),
                                delta: 0,
                            }),
                            align_mult: if min_u64 == max_u64 { pow2_align(*min_u64) } else { 1 },
                        });
                    } else {
                        regs[reg.index()] = AbsVal::Scalar(SymScalar::top());
                    }
                }
                ParamKind::Ptr { region } => {
                    let region_idx = contract
                        .regions
                        .iter()
                        .position(|r| &r.id == region)
                        .expect("validated contract region");
                    regs[reg.index()] = AbsVal::Ptr(SymPtr {
                        region_idx,
                        offset_bytes: 0,
                    });
                }
                ParamKind::ContextStruct { .. } => {
                    regs[reg.index()] = AbsVal::CtxPtr { param_idx: i };
                }
            }
        }

        let mut xmm_pristine = [false; 32];
        for &kv in contract.abi.callee_saved_vec() {
            xmm_pristine[kv as usize] = true;
        }

        Self {
            regs,
            saved_stack: Vec::new(),
            saved_xmm_slots: Vec::new(),
            xmm_pristine,
            vec_init: [false; 32],
            mask_init: [false; 8],
            flags: FlagsState::Unknown,
            facts,
            next_temp_id: 1,
        }
    }

    pub fn fresh_temp(&mut self) -> SymAtom {
        let id = self.next_temp_id;
        self.next_temp_id = self.next_temp_id.wrapping_add(1).max(1);
        SymAtom::Temp(id)
    }

    pub fn get(&self, gpr: Gpr) -> &AbsVal {
        &self.regs[gpr.index()]
    }

    pub fn set(&mut self, gpr: Gpr, val: AbsVal) {
        self.regs[gpr.index()] = val;
        match &mut self.flags {
            FlagsState::Unknown => {}
            FlagsState::Cmp64 {
                lhs_reg, rhs_reg, ..
            } => {
                if *lhs_reg == Some(gpr) {
                    *lhs_reg = None;
                }
                if *rhs_reg == Some(gpr) {
                    *rhs_reg = None;
                }
            }
            FlagsState::TestZero64 { reg, .. } => {
                if *reg == Some(gpr) {
                    *reg = None;
                }
            }
        }
    }

    pub fn kill_flags(&mut self) {
        self.flags = FlagsState::Unknown;
    }

    pub fn write_vec(
        &mut self,
        dst: u8,
        contract: &Contract,
        offset: usize,
        text: &str,
    ) -> Result<(), Diagnostic> {
        if contract.abi.callee_saved_vec().contains(&dst)
            && !self
                .saved_xmm_slots
                .iter()
                .any(|s| matches!(s, Some((k, _)) if *k == dst))
        {
            return Err(Diagnostic::at_insn(
                DiagCode::CalleeSavedClobber,
                offset,
                text,
                format!(
                    "vector register xmm{dst}/ymm{dst}/zmm{dst} is callee-saved under {} ABI and may not be clobbered without saving on the prologue XMM frame",
                    contract.abi
                ),
                Some("volatile vector register (0..=5 or 16..=31 on Win64) or saved xmm6..=xmm15".into()),
                Some(format!("vec{dst}")),
                Some("use volatile vector registers or save xmm6..=xmm15 with `save_xmm` / `sub rsp, 16*N; vmovups [rsp + 16*i], xmmK`"),
            ));
        }
        if (dst as usize) < 32 {
            self.vec_init[dst as usize] = true;
            self.xmm_pristine[dst as usize] = false;
        }
        Ok(())
    }

    pub fn require_vec(&self, idx: u8, offset: usize, text: &str) -> Result<(), Diagnostic> {
        if (idx as usize) >= 32 || !self.vec_init[idx as usize] {
            return Err(Diagnostic::at_insn(
                DiagCode::UninitVecRead,
                offset,
                text,
                format!("read of uninitialized vector register xmm{idx}/ymm{idx}/zmm{idx}"),
                Some(format!("initialized vec{idx}")),
                Some("Uninit".into()),
                Some("zero or load vector register before reading it (and list live loop vectors in LoopInvariant.vec_regs)"),
            ));
        }
        Ok(())
    }

    pub fn require_mask(&self, idx: u8, offset: usize, text: &str) -> Result<(), Diagnostic> {
        if (idx as usize) >= 8 || !self.mask_init[idx as usize] {
            return Err(Diagnostic::at_insn(
                DiagCode::UninitVecRead,
                offset,
                text,
                format!("read of uninitialized opmask register k{idx}"),
                Some(format!("initialized k{idx}")),
                Some("Uninit".into()),
                Some("produce opmask via `vcmpps` before consuming it"),
            ));
        }
        Ok(())
    }

    pub fn try_tightened_scalar(&self, mut s: SymScalar) -> Option<SymScalar> {
        if let Some(expr) = s.expr {
            let a_min = self.facts.atom_min(expr.atom) as i128 + expr.delta as i128;
            let a_max = self.facts.atom_max(expr.atom) as i128 + expr.delta as i128;
            if a_min > s.min as i128 {
                if a_min > u64::MAX as i128 {
                    return None;
                }
                s.min = a_min as u64;
            }
            if a_max < s.max as i128 {
                if a_max < 0 {
                    return None;
                }
                s.max = a_max as u64;
            }
        }
        if s.min > s.max {
            None
        } else {
            Some(s)
        }
    }

    pub fn tightened_scalar(&self, s: SymScalar) -> SymScalar {
        // Sound over-approximation on empty intervals: never fabricate a bogus singleton `[max, max]`.
        self.try_tightened_scalar(s).unwrap_or_else(SymScalar::top)
    }

    /// Resolve a read from a `ContextStruct` pointer at fixed offset `mem.disp`.
    pub fn load_ctx_field(
        &self,
        param_idx: usize,
        mem: MemAddr,
        size: MemSize,
        for_vec_f32: bool,
        contract: &Contract,
        offset: usize,
        text: &str,
    ) -> Result<AbsVal, Diagnostic> {
        if mem.index.is_some() || mem.disp < 0 {
            return Err(Diagnostic::at_insn(
                DiagCode::InvalidContextField,
                offset,
                text,
                "ContextStruct loads must use a non-negative constant field offset without indexing",
                Some("[ctx + field_offset]".into()),
                Some(text.into()),
                Some("load declared fields using constant displacements only"),
            ));
        }
        let field_off = mem.disp as u64;
        let ParamKind::ContextStruct { fields } = &contract.params[param_idx].kind else {
            unreachable!("CtxPtr must reference ContextStruct param");
        };
        let Some(field) = fields.iter().find(|f| f.offset == field_off) else {
            return Err(Diagnostic::at_insn(
                DiagCode::InvalidContextField,
                offset,
                text,
                format!(
                    "no ContextStruct field declared at byte offset +{field_off} in parameter '{}'",
                    contract.params[param_idx].name
                ),
                Some("declared ContextStruct field offset".into()),
                Some(format!("+{field_off}")),
                Some("verify field offset matches `#[repr(C)]` ContextStruct declaration"),
            ));
        };

        match &field.kind {
            CtxFieldKind::Ptr { region } => {
                if for_vec_f32 || size != MemSize::U64 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidContextField,
                        offset,
                        text,
                        format!("ContextStruct Ptr field '{}' must be loaded with 64-bit GPR load", field.name),
                        Some("8-byte GPR load".into()),
                        Some(format!("{size:?}")),
                        None,
                    ));
                }
                let ridx = contract
                    .regions
                    .iter()
                    .position(|r| &r.id == region)
                    .expect("validated region");
                Ok(AbsVal::Ptr(SymPtr {
                    region_idx: ridx,
                    offset_bytes: 0,
                }))
            }
            CtxFieldKind::Scalar64 { min_u64, max_u64 } => {
                if for_vec_f32 || size != MemSize::U64 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidContextField,
                        offset,
                        text,
                        format!("ContextStruct Scalar64 field '{}' must be loaded with 64-bit GPR load", field.name),
                        Some("8-byte GPR load".into()),
                        Some(format!("{size:?}")),
                        None,
                    ));
                }
                let sym = contract
                    .scalar_sym_by_name(&field.name)
                    .expect("validated context scalar");
                let lo = self.facts.atom_min(SymAtom::Param(sym.sym_id)).max(*min_u64);
                let hi = self.facts.atom_max(SymAtom::Param(sym.sym_id)).min(*max_u64);
                Ok(AbsVal::Scalar(SymScalar {
                    min: lo,
                    max: hi,
                    expr: Some(SymExpr {
                        atom: SymAtom::Param(sym.sym_id),
                        delta: 0,
                    }),
                    align_mult: if lo == hi { pow2_align(lo) } else { 1 },
                }))
            }
            CtxFieldKind::F32 => {
                if size != MemSize::U32 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidContextField,
                        offset,
                        text,
                        format!("ContextStruct F32 field '{}' must be loaded with 32-bit load (`vmovss`/`vbroadcastss`/`mov r32`)", field.name),
                        Some("4-byte load".into()),
                        Some(format!("{size:?}")),
                        None,
                    ));
                }
                Ok(AbsVal::Scalar(SymScalar::top32()))
            }
        }
    }

    pub fn from_loop_invariant(
        inv: &LoopInvariant,
        contract: &Contract,
        next_var_id: &mut u32,
    ) -> Result<(Self, BTreeMap<Gpr, SymAtom>), Diagnostic> {
        let mut regs = std::array::from_fn(|_| AbsVal::Uninit);
        let mut facts = FactStore::default();
        let mut loop_vars = BTreeMap::new();
        let mut vec_init = [false; 32];
        let mut mask_init = [false; 8];

        for (_, info) in contract.scalar_sym_table() {
            if info.bits == 64 {
                facts.set_atom_bounds(SymAtom::Param(info.sym_id), info.min_u64, info.max_u64);
            }
        }

        if inv.saved_stack.len() > MAX_PROLOGUE_SAVES {
            return Err(Diagnostic::simple(
                DiagCode::StackDepthExceeded,
                format!(
                    "LoopInvariant.saved_stack depth {} exceeds MAX_PROLOGUE_SAVES ({})",
                    inv.saved_stack.len(),
                    MAX_PROLOGUE_SAVES
                ),
                Some("push at most 8 callee-saved registers in the prologue"),
            ));
        }
        let mut seen_saved = std::collections::BTreeSet::new();
        for &r in &inv.saved_stack {
            if !contract.abi.callee_saved().contains(&r) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!(
                        "LoopInvariant.saved_stack contains non-callee-saved register {r} under {}",
                        contract.abi
                    ),
                    Some("only ABI callee-saved GPRs may appear in saved_stack"),
                ));
            }
            if !seen_saved.insert(r) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("duplicate register {r} in LoopInvariant.saved_stack"),
                    Some("list each saved callee-saved GPR at most once"),
                ));
            }
        }

        let max_saved_xmm = contract.abi.callee_saved_vec().len().min(MAX_XMM_SAVES);
        if inv.saved_xmm.len() > MAX_XMM_SAVES {
            return Err(Diagnostic::simple(
                DiagCode::StackDepthExceeded,
                format!(
                    "LoopInvariant.saved_xmm depth {} exceeds MAX_XMM_SAVES ({})",
                    inv.saved_xmm.len(),
                    MAX_XMM_SAVES
                ),
                Some("save at most 10 callee-saved XMM registers (xmm6..=xmm15)"),
            ));
        }
        if inv.saved_xmm.len() > max_saved_xmm {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!(
                    "LoopInvariant.saved_xmm depth {} exceeds {} callee-saved vector registers for {}",
                    inv.saved_xmm.len(),
                    max_saved_xmm,
                    contract.abi
                ),
                Some("list only callee-saved vector registers belonging to the contract ABI"),
            ));
        }
        let mut seen_xmm = std::collections::BTreeSet::new();
        for &kv in &inv.saved_xmm {
            if !contract.abi.callee_saved_vec().contains(&kv) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!(
                        "LoopInvariant.saved_xmm contains non-callee-saved vector register xmm{kv} under {}",
                        contract.abi
                    ),
                    Some("only ABI callee-saved XMM registers (xmm6..=xmm15 on Win64) may appear in saved_xmm"),
                ));
            }
            if !seen_xmm.insert(kv) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("duplicate xmm{kv} in LoopInvariant.saved_xmm"),
                    Some("list each saved XMM register at most once"),
                ));
            }
        }
        let mut xmm_pristine = [false; 32];
        for &kv in contract.abi.callee_saved_vec() {
            if !inv.saved_xmm.contains(&kv) {
                xmm_pristine[kv as usize] = true;
            }
        }

        let sp_reg = contract.abi.stack_reg();
        let arch = contract.arch();
        regs[sp_reg.index()] = AbsVal::Initial(sp_reg);
        for &cs in contract.abi.callee_saved() {
            if !inv.saved_stack.contains(&cs) {
                regs[cs.index()] = AbsVal::Initial(cs);
            }
        }

        if inv.vec_regs.len() > 32 {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!("LoopInvariant declares {} vec_regs, exceeding limit of 32", inv.vec_regs.len()),
                None,
            ));
        }
        if inv.mask_regs.len() > 8 {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!("LoopInvariant declares {} mask_regs, exceeding limit of 8", inv.mask_regs.len()),
                None,
            ));
        }
        if inv.facts.len() > kproof_spec::MAX_INVARIANT_FACTS {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                format!(
                    "LoopInvariant declares {} facts, exceeding limit of {}",
                    inv.facts.len(),
                    kproof_spec::MAX_INVARIANT_FACTS
                ),
                None,
            ));
        }
        for &v in &inv.vec_regs {
            if (v as usize) >= 32 {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("invalid vec_regs index {v} (must be 0..=31)"),
                    None,
                ));
            }
            if arch == Arch::X86_64 && v >= 16 && !contract.has_feature(CpuFeature::Avx512F) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!(
                        "LoopInvariant.vec_regs references high vector register {v} without Avx512F"
                    ),
                    Some("declare CpuFeature::Avx512F or restrict vec_regs to 0..=15"),
                ));
            }
            if vec_init[v as usize] {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("duplicate vec_regs index {v} in LoopInvariant"),
                    None,
                ));
            }
            if contract.abi.callee_saved_vec().contains(&v) && !inv.saved_xmm.contains(&v) {
                return Err(Diagnostic::simple(
                    DiagCode::CalleeSavedClobber,
                    format!("LoopInvariant.vec_regs cannot claim unsaved callee-saved vector register {v} under {}", contract.abi),
                    Some("save xmm6..=xmm15 in prologue and declare it in `@inv xmm_stack`"),
                ));
            }
            vec_init[v as usize] = true;
        }
        if !inv.mask_regs.is_empty()
            && (arch != Arch::X86_64 || !contract.has_feature(CpuFeature::Avx512F))
        {
            return Err(Diagnostic::simple(
                DiagCode::InvalidLoopInvariant,
                "LoopInvariant.mask_regs requires x86-64 with Avx512F",
                Some("omit mask_regs unless targeting x86-64 AVX-512"),
            ));
        }
        for &k in &inv.mask_regs {
            if (k as usize) >= 8 {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("invalid mask_regs index {k} (must be 0..=7)"),
                    None,
                ));
            }
            if mask_init[k as usize] {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("duplicate mask_regs index {k} in LoopInvariant"),
                    None,
                ));
            }
            mask_init[k as usize] = true;
        }

        for (&gpr, ireg) in &inv.regs {
            if gpr.arch() != arch {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!(
                        "LoopInvariant.regs references register {gpr} which does not belong to contract architecture {arch:?}"
                    ),
                    Some("use only registers matching the contract ABI architecture"),
                ));
            }
            if gpr == sp_reg {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("LoopInvariant.regs cannot declare or override stack pointer {sp_reg}"),
                    Some("omit the stack pointer from loop invariants; it is tracked automatically"),
                ));
            }
            match ireg {
                InvariantReg::Scalar {
                    min_u64,
                    max_u64,
                    mod_align,
                } => {
                    if min_u64 > max_u64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant for {gpr} has min_u64 > max_u64"),
                            Some("ensure min_u64 <= max_u64"),
                        ));
                    }
                    if !matches!(*mod_align, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant for {gpr} has invalid mod_align {mod_align} (allowed: 1..=64 power of 2)"),
                            Some("set mod_align to 1, 2, 4, 8, 16, 32, or 64"),
                        ));
                    }
                    if *mod_align > 1
                        && min_u64
                            .checked_next_multiple_of(*mod_align)
                            .map_or(true, |m| m > *max_u64)
                    {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "invariant for {gpr} has contradictory range [{min_u64}, {max_u64}] with mod_align {mod_align} (no multiple exists in range)"
                            ),
                            Some("ensure at least one multiple of mod_align lies within [min_u64, max_u64]"),
                        ));
                    }
                    let id = *next_var_id;
                    *next_var_id += 1;
                    let atom = SymAtom::LoopVar(id);
                    facts.set_atom_bounds(atom, *min_u64, *max_u64);
                    loop_vars.insert(gpr, atom);
                    let eff_align = if min_u64 == max_u64 {
                        pow2_align(*min_u64).max(*mod_align)
                    } else {
                        *mod_align
                    };
                    regs[gpr.index()] = AbsVal::Scalar(SymScalar {
                        min: *min_u64,
                        max: *max_u64,
                        expr: Some(SymExpr { atom, delta: 0 }),
                        align_mult: eff_align,
                    });
                }
                InvariantReg::EqParam { param } => {
                    let Some(sym) = contract.scalar_sym_by_name(param) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant EqParam references unknown scalar param '{param}'"),
                            Some("reference a declared Scalar parameter or ContextStruct Scalar64 field"),
                        ));
                    };
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant EqParam '{param}' must reference a 64-bit scalar parameter"),
                            Some("use 64-bit scalar parameters for symbolic loop bounds"),
                        ));
                    }
                    let atom = SymAtom::Param(sym.sym_id);
                    let lo = facts.atom_min(atom);
                    let hi = facts.atom_max(atom);
                    regs[gpr.index()] = AbsVal::Scalar(SymScalar {
                        min: lo,
                        max: hi,
                        expr: Some(SymExpr { atom, delta: 0 }),
                        align_mult: if lo == hi { pow2_align(lo) } else { 1 },
                    });
                }
                InvariantReg::EqParamSub { param, delta } => {
                    let Some(sym) = contract.scalar_sym_by_name(param) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant EqParamSub references unknown scalar param '{param}'"),
                            Some("reference a declared Scalar parameter or ContextStruct Scalar64 field"),
                        ));
                    };
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant EqParamSub '{param}' must reference a 64-bit scalar parameter"),
                            Some("use 64-bit scalar parameters for symbolic loop bounds"),
                        ));
                    }
                    let Ok(delta_i64) = i64::try_from(*delta) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            "EqParamSub delta too large",
                            None,
                        ));
                    };
                    let atom = SymAtom::Param(sym.sym_id);
                    if !facts.set_atom_bounds(atom, *delta, facts.atom_max(atom)) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "EqParamSub({param}, {delta}) contradicts parameter upper bound {}",
                                facts.atom_max(atom)
                            ),
                            Some("ensure EqParamSub delta <= param max_u64"),
                        ));
                    }
                    let min = facts.atom_min(atom).saturating_sub(*delta);
                    let max = facts.atom_max(atom).saturating_sub(*delta);
                    regs[gpr.index()] = AbsVal::Scalar(SymScalar {
                        min,
                        max,
                        expr: Some(SymExpr {
                            atom,
                            delta: -delta_i64,
                        }),
                        align_mult: if min == max { pow2_align(min) } else { 1 },
                    });
                }
                InvariantReg::PtrConst {
                    region,
                    offset_bytes,
                } => {
                    if *offset_bytes > MAX_SAFE_REGION_BYTES {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "invariant PtrConst offset_bytes ({offset_bytes}) exceeds MAX_SAFE_REGION_BYTES ({MAX_SAFE_REGION_BYTES})"
                            ),
                            None,
                        ));
                    }
                    let Some(ridx) = contract.regions.iter().position(|r| &r.id == region) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant PtrConst references unknown region '{region}'"),
                            Some("reference a declared contract region"),
                        ));
                    };
                    regs[gpr.index()] = AbsVal::Ptr(SymPtr {
                        region_idx: ridx,
                        offset_bytes: *offset_bytes,
                    });
                }
                InvariantReg::CtxPtr { param } => {
                    let Some(pidx) = contract.param_index(param) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant CtxPtr references unknown param '{param}'"),
                            None,
                        ));
                    };
                    if !matches!(contract.params[pidx].kind, ParamKind::ContextStruct { .. }) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("invariant CtxPtr param '{param}' is not a ContextStruct"),
                            None,
                        ));
                    }
                    regs[gpr.index()] = AbsVal::CtxPtr { param_idx: pidx };
                }
                InvariantReg::Initial { reg } => {
                    if reg.arch() != arch || !contract.abi.callee_saved().contains(reg) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "invariant Initial({reg}) must reference a callee-saved register under {}",
                                contract.abi
                            ),
                            Some("only ABI callee-saved GPRs may be tracked with Initial(reg)"),
                        ));
                    }
                    regs[gpr.index()] = AbsVal::Initial(*reg);
                }
            }
        }

        for fact in &inv.facts {
            let ok = match fact {
                SymFact::RegLeParam { reg, param } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact references unknown param '{param}'"),
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLeParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                        ));
                    }
                    let AbsVal::Scalar(s) = regs[reg.index()] else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLeParam requires {reg} to be Scalar in invariant"),
                            None,
                        ));
                    };
                    if let Some(expr) = s.expr {
                        facts.add_le_strict(expr.atom, expr.delta, SymAtom::Param(sym.sym_id))
                    } else {
                        false
                    }
                }
                SymFact::RegLtParam { reg, param } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact references unknown param '{param}'"),
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLtParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                        ));
                    }
                    let AbsVal::Scalar(s) = regs[reg.index()] else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLtParam requires {reg} to be Scalar in invariant"),
                            None,
                        ));
                    };
                    if let Some(expr) = s.expr {
                        expr.delta.checked_add(1).map_or(false, |d| {
                            facts.add_le_strict(expr.atom, d, SymAtom::Param(sym.sym_id))
                        })
                    } else {
                        false
                    }
                }
                SymFact::RegPlusLeParam {
                    reg,
                    offset,
                    param,
                } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact references unknown param '{param}'"),
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegPlusLeParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                        ));
                    }
                    let AbsVal::Scalar(s) = regs[reg.index()] else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegPlusLeParam requires {reg} to be Scalar in invariant"),
                            None,
                        ));
                    };
                    let Ok(off_i64) = i64::try_from(*offset) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            "RegPlusLeParam offset too large",
                            None,
                        ));
                    };
                    if let Some(expr) = s.expr {
                        expr.delta.checked_add(off_i64).map_or(false, |d| {
                            facts.add_le_strict(expr.atom, d, SymAtom::Param(sym.sym_id))
                        })
                    } else {
                        false
                    }
                }
                SymFact::RegLeReg { lhs, rhs } => {
                    let (AbsVal::Scalar(ls), AbsVal::Scalar(rs)) =
                        (regs[lhs.index()].clone(), regs[rhs.index()].clone())
                    else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLeReg requires {lhs} and {rhs} to be Scalar"),
                            None,
                        ));
                    };
                    match (ls.expr, rs.expr) {
                        (Some(le), Some(re)) => le
                            .delta
                            .checked_sub(re.delta)
                            .map_or(false, |d| facts.add_le_strict(le.atom, d, re.atom)),
                        _ => false,
                    }
                }
                SymFact::RegLtReg { lhs, rhs } => {
                    let (AbsVal::Scalar(ls), AbsVal::Scalar(rs)) =
                        (regs[lhs.index()].clone(), regs[rhs.index()].clone())
                    else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("fact RegLtReg requires {lhs} and {rhs} to be Scalar"),
                            None,
                        ));
                    };
                    match (ls.expr, rs.expr) {
                        (Some(le), Some(re)) => le
                            .delta
                            .checked_sub(re.delta)
                            .and_then(|d| d.checked_add(1))
                            .map_or(false, |d| facts.add_le_strict(le.atom, d, re.atom)),
                        _ => false,
                    }
                }
            };
            if !ok {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidLoopInvariant,
                    format!("contradictory or invalid invariant fact: {fact:?}"),
                    Some("ensure invariant facts are consistent and reference Scalar registers"),
                ));
            }
        }

        // Unconditionally validate `inv.variant` upfront so bogus cross-arch, SP, unknown-param,
        // or undeclared-reg variants can never pass verification on cutpoints or dead back-edges.
        if let Some(ref variant) = inv.variant {
            match variant {
                LoopVariant::ParamMinusReg { param, reg } => {
                    let Some(sym) = contract.scalar_sym_by_name(param) else {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!("LoopInvariant.variant references unknown param '{param}'"),
                            Some("reference a declared 64-bit scalar parameter"),
                        ));
                    };
                    if sym.bits != 64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "LoopInvariant.variant param '{param}' must be 64-bit, got {}-bit",
                                sym.bits
                            ),
                            Some("use a 64-bit scalar parameter in LoopVariant::ParamMinusReg"),
                        ));
                    }
                    if reg.arch() != arch || *reg == sp_reg || !loop_vars.contains_key(reg) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "LoopInvariant.variant register {reg} must be a non-SP Scalar register in LoopInvariant.regs for {arch:?}"
                            ),
                            Some("declare the loop counter register as Scalar in LoopInvariant.regs"),
                        ));
                    }
                }
                LoopVariant::RegDecreasing { reg } => {
                    if reg.arch() != arch || *reg == sp_reg || !loop_vars.contains_key(reg) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidLoopInvariant,
                            format!(
                                "LoopInvariant.variant register {reg} must be a non-SP Scalar register in LoopInvariant.regs for {arch:?}"
                            ),
                            Some("declare the loop counter register as Scalar in LoopInvariant.regs"),
                        ));
                    }
                }
            }
        }

        // Across loop boundaries on AArch64, only the 8-byte AAPCS64 callee-saved d8..=d15 width
        // is guaranteed initialized (preventing `str d8` before a loop -> `ldr q8` after a loop).
        let default_saved_bytes = if arch == Arch::Aarch64 { 8u8 } else { 16u8 };
        let mut st = Self {
            regs,
            saved_stack: inv.saved_stack.clone(),
            saved_xmm_slots: inv
                .saved_xmm
                .iter()
                .map(|&k| Some((k, default_saved_bytes)))
                .collect(),
            xmm_pristine,
            vec_init,
            mask_init,
            flags: FlagsState::Unknown,
            facts,
            next_temp_id: 1,
        };
        for &gpr in Gpr::for_arch(arch) {
            if let AbsVal::Scalar(s) = st.regs[gpr.index()] {
                let Some(tight) = st.try_tightened_scalar(s) else {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidLoopInvariant,
                        format!("contradictory bounds for {gpr} after tightening loop invariant facts"),
                        Some("ensure register range and relational facts admit at least one valid value"),
                    ));
                };
                if tight.align_mult > 1
                    && tight
                        .min
                        .checked_next_multiple_of(tight.align_mult)
                        .map_or(true, |m| m > tight.max)
                {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidLoopInvariant,
                        format!(
                            "contradictory alignment for {gpr}: tightened range [{}, {}] contains no multiple of {}",
                            tight.min, tight.max, tight.align_mult
                        ),
                        Some("ensure tightened register bounds admit at least one multiple of mod_align"),
                    ));
                }
                st.regs[gpr.index()] = AbsVal::Scalar(tight);
            }
        }
        Ok((st, loop_vars))
    }

    pub fn check_subsumes(
        &self,
        inv: &LoopInvariant,
        contract: &Contract,
        code: DiagCode,
        offset: usize,
        insn_text: &str,
    ) -> Result<(), Diagnostic> {
        let sp_reg = contract.abi.stack_reg();
        if *self.get(sp_reg) != AbsVal::Initial(sp_reg) {
            return Err(Diagnostic::at_insn(
                code,
                offset,
                insn_text,
                format!("{sp_reg} does not match required Initial({sp_reg}) at loop invariant"),
                Some(format!("Initial({sp_reg})")),
                Some(format!("{:?}", self.get(sp_reg))),
                None,
            ));
        }
        if self.saved_stack != inv.saved_stack {
            return Err(Diagnostic::at_insn(
                code,
                offset,
                insn_text,
                "prologue saved_stack does not match LoopInvariant.saved_stack",
                Some(format!("{:?}", inv.saved_stack)),
                Some(format!("{:?}", self.saved_stack)),
                Some("declare exact pushed callee-saved registers in LoopInvariant.saved_stack and never push/pop inside loops"),
            ));
        }
        let default_saved_bytes = if contract.arch() == Arch::Aarch64 {
            8u8
        } else {
            16u8
        };
        if self.saved_xmm_slots.len() != inv.saved_xmm.len()
            || !self
                .saved_xmm_slots
                .iter()
                .zip(inv.saved_xmm.iter())
                .all(|(&slot, &k)| matches!(slot, Some((rk, sb)) if rk == k && sb >= default_saved_bytes))
        {
            return Err(Diagnostic::at_insn(
                code,
                offset,
                insn_text,
                "prologue saved_xmm frame does not match LoopInvariant.saved_xmm",
                Some(format!("{} saved XMM slot(s)", inv.saved_xmm.len())),
                Some(format!("{:?}", self.saved_xmm_slots)),
                Some("declare exact prologue-saved XMM registers in `@inv xmm_stack` and never modify the XMM frame inside loops"),
            ));
        }
        for &kv in contract.abi.callee_saved_vec() {
            if !inv.saved_xmm.contains(&kv) && !self.xmm_pristine[kv as usize] {
                return Err(Diagnostic::at_insn(
                    code,
                    offset,
                    insn_text,
                    format!("callee-saved xmm{kv} was clobbered without being declared in LoopInvariant.saved_xmm"),
                    Some(format!("pristine xmm{kv}")),
                    Some(format!("clobbered xmm{kv}")),
                    Some("save xmm6..=xmm15 in prologue and list in `@inv xmm_stack`"),
                ));
            }
        }
        for &cs in contract.abi.callee_saved() {
            if !inv.regs.contains_key(&cs)
                && !inv.saved_stack.contains(&cs)
                && *self.get(cs) != AbsVal::Initial(cs)
            {
                return Err(Diagnostic::at_insn(
                    code,
                    offset,
                    insn_text,
                    format!("callee-saved register {cs} was modified before loop invariant without being saved on stack"),
                    Some(format!("Initial({cs})")),
                    Some(format!("{:?}", self.get(cs))),
                    Some("push callee-saved registers in prologue (and list them in saved_stack) or leave them unmodified"),
                ));
            }
        }

        for &v in &inv.vec_regs {
            if (v as usize) >= 32 || !self.vec_init[v as usize] {
                return Err(Diagnostic::at_insn(
                    code,
                    offset,
                    insn_text,
                    format!("vector register vec{v} required by LoopInvariant.vec_regs is uninitialized"),
                    Some(format!("vec{v} initialized")),
                    Some("Uninit".into()),
                    Some("initialize live vector accumulators/broadcasts before entering the loop"),
                ));
            }
        }
        for &k in &inv.mask_regs {
            if (k as usize) >= 8 || !self.mask_init[k as usize] {
                return Err(Diagnostic::at_insn(
                    code,
                    offset,
                    insn_text,
                    format!("opmask register k{k} required by LoopInvariant.mask_regs is uninitialized"),
                    Some(format!("k{k} initialized")),
                    Some("Uninit".into()),
                    None,
                ));
            }
        }

        for (&gpr, req) in &inv.regs {
            let actual = self.get(gpr);
            match req {
                InvariantReg::Initial { reg } => {
                    if *actual != AbsVal::Initial(*reg) {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} failed invariant Initial({reg})"),
                            Some(format!("Initial({reg})")),
                            Some(format!("{actual:?}")),
                            None,
                        ));
                    }
                }
                InvariantReg::Scalar {
                    min_u64,
                    max_u64,
                    mod_align,
                } => {
                    let AbsVal::Scalar(s) = actual else {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} must be initialized Scalar for loop invariant"),
                            Some(format!("Scalar[{min_u64}..={max_u64}]")),
                            Some(format!("{actual:?}")),
                            Some("initialize the register before entering the loop"),
                        ));
                    };
                    let s = self.tightened_scalar(*s);
                    if s.min < *min_u64 || s.max > *max_u64 {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} range violates loop invariant bounds"),
                            Some(format!("[{min_u64}, {max_u64}]")),
                            Some(format!("[{}, {}]", s.min, s.max)),
                            Some("tighten register initialization or bounds check before jump"),
                        ));
                    }
                    if s.align_mult < *mod_align {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!(
                                "register {gpr} divisibility alignment {} is weaker than loop invariant mod_align {mod_align}",
                                s.align_mult
                            ),
                            Some(format!("multiple of {mod_align}")),
                            Some(format!("multiple of {}", s.align_mult)),
                            Some("initialize and step the loop counter by a multiple of mod_align"),
                        ));
                    }
                }
                InvariantReg::EqParam { param } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("invariant EqParam references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("invariant EqParam '{param}' must reference a 64-bit scalar param"),
                            None,
                            None,
                            None,
                        ));
                    }
                    let ok = matches!(
                        actual,
                        AbsVal::Scalar(SymScalar {
                            expr: Some(SymExpr { atom, delta: 0 }),
                            ..
                        }) if *atom == SymAtom::Param(sym.sym_id)
                    );
                    if !ok {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} does not equal parameter '{param}'"),
                            Some(format!("EqParam({param})")),
                            Some(format!("{actual:?}")),
                            Some("do not clobber the length parameter register inside the loop"),
                        ));
                    }
                }
                InvariantReg::EqParamSub { param, delta } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("invariant EqParamSub references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("invariant EqParamSub '{param}' must reference a 64-bit scalar param"),
                            None,
                            None,
                            None,
                        ));
                    }
                    let Ok(delta_i64) = i64::try_from(*delta) else {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            "EqParamSub delta too large",
                            None,
                            None,
                            None,
                        ));
                    };
                    let target_delta = -delta_i64;
                    let ok = matches!(
                        actual,
                        AbsVal::Scalar(SymScalar {
                            expr: Some(SymExpr { atom, delta: d }),
                            ..
                        }) if *atom == SymAtom::Param(sym.sym_id) && *d == target_delta
                    );
                    if !ok {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} does not equal '{param} - {delta}'"),
                            Some(format!("EqParamSub({param}, {delta})")),
                            Some(format!("{actual:?}")),
                            Some("compute `param - delta` after proving `param >= delta`"),
                        ));
                    }
                }
                InvariantReg::PtrConst {
                    region,
                    offset_bytes,
                } => {
                    let ridx = contract
                        .regions
                        .iter()
                        .position(|r| &r.id == region)
                        .ok_or_else(|| {
                            Diagnostic::at_insn(
                                DiagCode::InvalidLoopInvariant,
                                offset,
                                insn_text,
                                format!("invariant PtrConst references unknown region '{region}'"),
                                None,
                                None,
                                None,
                            )
                        })?;
                    let ok = matches!(
                        actual,
                        AbsVal::Ptr(SymPtr {
                            region_idx,
                            offset_bytes: off
                        }) if *region_idx == ridx && *off == *offset_bytes
                    );
                    if !ok {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} does not hold Ptr({region}, +{offset_bytes})"),
                            Some(format!("Ptr({region}, +{offset_bytes})")),
                            Some(format!("{actual:?}")),
                            Some("preserve base region pointer across loop iterations"),
                        ));
                    }
                }
                InvariantReg::CtxPtr { param } => {
                    let pidx = contract.param_index(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("invariant CtxPtr references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if *actual != (AbsVal::CtxPtr { param_idx: pidx }) {
                        return Err(Diagnostic::at_insn(
                            code,
                            offset,
                            insn_text,
                            format!("register {gpr} does not hold ContextStruct pointer '{param}'"),
                            Some(format!("CtxPtr({param})")),
                            Some(format!("{actual:?}")),
                            None,
                        ));
                    }
                }
            }
        }

        for fact in &inv.facts {
            let holds = match fact {
                SymFact::RegLeParam { reg, param } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegLeParam references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegLeParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                            None,
                            None,
                        ));
                    }
                    match self.get(*reg) {
                        AbsVal::Scalar(s) => self.facts.proves_scalar_plus_le_param(
                            self.tightened_scalar(*s),
                            0,
                            sym.sym_id,
                        ),
                        _ => false,
                    }
                }
                SymFact::RegLtParam { reg, param } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegLtParam references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegLtParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                            None,
                            None,
                        ));
                    }
                    match self.get(*reg) {
                        AbsVal::Scalar(s) => self.facts.proves_scalar_plus_le_param(
                            self.tightened_scalar(*s),
                            1,
                            sym.sym_id,
                        ),
                        _ => false,
                    }
                }
                SymFact::RegPlusLeParam {
                    reg,
                    offset: fact_off,
                    param,
                } => {
                    let sym = contract.scalar_sym_by_name(param).ok_or_else(|| {
                        Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegPlusLeParam references unknown param '{param}'"),
                            None,
                            None,
                            None,
                        )
                    })?;
                    if sym.bits != 64 {
                        return Err(Diagnostic::at_insn(
                            DiagCode::InvalidLoopInvariant,
                            offset,
                            insn_text,
                            format!("fact RegPlusLeParam requires 64-bit param '{param}', got {}-bit", sym.bits),
                            None,
                            None,
                            None,
                        ));
                    }
                    match self.get(*reg) {
                        AbsVal::Scalar(s) => self.facts.proves_scalar_plus_le_param(
                            self.tightened_scalar(*s),
                            *fact_off,
                            sym.sym_id,
                        ),
                        _ => false,
                    }
                }
                SymFact::RegLeReg { lhs, rhs } => match (self.get(*lhs), self.get(*rhs)) {
                    (AbsVal::Scalar(ls), AbsVal::Scalar(rs)) => self.facts.proves_scalar_le_scalar(
                        self.tightened_scalar(*ls),
                        0,
                        self.tightened_scalar(*rs),
                    ),
                    _ => false,
                },
                SymFact::RegLtReg { lhs, rhs } => match (self.get(*lhs), self.get(*rhs)) {
                    (AbsVal::Scalar(ls), AbsVal::Scalar(rs)) => self.facts.proves_scalar_le_scalar(
                        self.tightened_scalar(*ls),
                        1,
                        self.tightened_scalar(*rs),
                    ),
                    _ => false,
                },
            };
            if !holds {
                return Err(Diagnostic::at_insn(
                    code,
                    offset,
                    insn_text,
                    format!("loop invariant relational fact {fact:?} is not established"),
                    Some(format!("{fact:?}")),
                    Some(format!("state={:?}", self.regs)),
                    Some("ensure loop counter update and branch guard maintain the relational invariant"),
                ));
            }
        }

        Ok(())
    }

    pub fn check_variant_decreases(
        &self,
        variant: &LoopVariant,
        header_loop_vars: &BTreeMap<Gpr, SymAtom>,
        contract: &Contract,
        offset: usize,
        insn_text: &str,
    ) -> Result<(), Diagnostic> {
        match variant {
            LoopVariant::ParamMinusReg { param, reg } => {
                let Some(sym) = contract.scalar_sym_by_name(param) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant references unknown param '{param}'"),
                        None,
                        None,
                        None,
                    ));
                };
                if sym.bits != 64 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant param '{param}' must be 64-bit, got {}-bit", sym.bits),
                        None,
                        None,
                        None,
                    ));
                }
                let Some(&header_atom) = header_loop_vars.get(reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant reg {reg} must be declared Scalar in LoopInvariant"),
                        None,
                        None,
                        Some("declare the loop counter as Scalar in LoopInvariant.regs"),
                    ));
                };
                let AbsVal::Scalar(s) = self.get(*reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("variant register {reg} is not Scalar on back-edge"),
                        None,
                        None,
                        None,
                    ));
                };
                let s = self.tightened_scalar(*s);
                let nonneg = self.facts.proves_scalar_plus_le_param(s, 0, sym.sym_id);
                let strictly_increased = matches!(
                    s.expr,
                    Some(SymExpr { atom, delta }) if atom == header_atom && delta > 0
                );
                if !(nonneg && strictly_increased) {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!(
                            "loop variant `{param} - {reg}` did not provably decrease on back-edge"
                        ),
                        Some(format!("{reg}_next == {reg}_prev + k (k > 0) and {reg}_next <= {param}")),
                        Some(format!("{s:?}")),
                        Some("increment the loop counter by a positive constant within bounds before jumping back"),
                    ));
                }
                Ok(())
            }
            LoopVariant::RegDecreasing { reg } => {
                let Some(&header_atom) = header_loop_vars.get(reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant reg {reg} must be declared Scalar in LoopInvariant"),
                        None,
                        None,
                        None,
                    ));
                };
                let AbsVal::Scalar(s) = self.get(*reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("variant register {reg} is not Scalar on back-edge"),
                        None,
                        None,
                        None,
                    ));
                };
                let s = self.tightened_scalar(*s);
                let strictly_decreased = matches!(
                    s.expr,
                    Some(SymExpr { atom, delta }) if atom == header_atom && delta < 0
                );
                if !strictly_decreased {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("loop variant `{reg}` did not provably decrease without underflow"),
                        Some(format!("{reg}_next == {reg}_prev - k (k > 0, no underflow)")),
                        Some(format!("{s:?}")),
                        Some("guard `{reg} >= k` before subtracting `k` on every loop iteration"),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Check that `variant` did not increase relative to `header_loop_vars` (used to prove
    /// lexicographic termination across nested inner loops).
    pub fn check_variant_non_increasing(
        &self,
        variant: &LoopVariant,
        header_loop_vars: &BTreeMap<Gpr, SymAtom>,
        contract: &Contract,
        offset: usize,
        insn_text: &str,
    ) -> Result<(), Diagnostic> {
        match variant {
            LoopVariant::ParamMinusReg { param, reg } => {
                let Some(sym) = contract.scalar_sym_by_name(param) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant references unknown param '{param}'"),
                        None,
                        None,
                        None,
                    ));
                };
                if sym.bits != 64 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::InvalidLoopInvariant,
                        offset,
                        insn_text,
                        format!("variant param '{param}' must be 64-bit, got {}-bit", sym.bits),
                        None,
                        None,
                        None,
                    ));
                }
                let Some(&header_atom) = header_loop_vars.get(reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer variant reg {reg} must be preserved as Scalar across inner loop"),
                        None,
                        None,
                        Some("keep outer loop counter live as Scalar in inner loop `@inv`"),
                    ));
                };
                let AbsVal::Scalar(s) = self.get(*reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer variant register {reg} is not Scalar"),
                        None,
                        None,
                        None,
                    ));
                };
                let s = self.tightened_scalar(*s);
                let nonneg = self.facts.proves_scalar_plus_le_param(s, 0, sym.sym_id);
                let non_dec_reg = matches!(
                    s.expr,
                    Some(SymExpr { atom, delta }) if atom == header_atom && delta >= 0
                );
                if !(nonneg && non_dec_reg) {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer loop variant `{param} - {reg}` was not preserved non-increasing across inner loop"),
                        Some(format!("{reg}_next == {reg}_prev + k (k >= 0) and {reg}_next <= {param}")),
                        Some(format!("{s:?}")),
                        Some("do not decrement or clobber the outer loop counter inside the inner loop"),
                    ));
                }
                Ok(())
            }
            LoopVariant::RegDecreasing { reg } => {
                let Some(&header_atom) = header_loop_vars.get(reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer variant reg {reg} must be preserved as Scalar across inner loop"),
                        None,
                        None,
                        Some("keep outer loop counter live as Scalar in inner loop `@inv`"),
                    ));
                };
                let AbsVal::Scalar(s) = self.get(*reg) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer variant register {reg} is not Scalar"),
                        None,
                        None,
                        None,
                    ));
                };
                let s = self.tightened_scalar(*s);
                let non_inc = matches!(
                    s.expr,
                    Some(SymExpr { atom, delta }) if atom == header_atom && delta <= 0
                );
                if !non_inc {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        offset,
                        insn_text,
                        format!("outer loop variant `{reg}` was not preserved non-increasing across inner loop"),
                        Some(format!("{reg}_next == {reg}_prev - k (k >= 0)")),
                        Some(format!("{s:?}")),
                        Some("do not increment or clobber the outer loop counter inside the inner loop"),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Prove that a memory load or store `[base + index*scale + disp]` of width `size`
    /// (1B..=64B for scalar, AVX2, or AVX-512) has valid pointer provenance, sufficient
    /// permission, zero wraparound, stays strictly within `[0, elem_size * len_param)`,
    /// and (when `require_aligned` is true, e.g. `vmovnt*`) is statically aligned to `size`.
    pub fn check_memory_access(
        &self,
        mem: MemAddr,
        size: MemSize,
        is_write: bool,
        require_aligned: bool,
        contract: &Contract,
        offset: usize,
        insn_text: &str,
    ) -> Result<(), Diagnostic> {
        if let AbsVal::CtxPtr { .. } = self.get(mem.base) {
            if is_write {
                return Err(Diagnostic::at_insn(
                    DiagCode::WriteToReadOnly,
                    offset,
                    insn_text,
                    "cannot write to read-only ContextStruct",
                    Some("ReadWrite region pointer".into()),
                    Some("ContextStruct (read-only)".into()),
                    Some("load a ReadWrite output buffer pointer from the ContextStruct instead"),
                ));
            }
        }

        let AbsVal::Ptr(ptr) = self.get(mem.base) else {
            return Err(Diagnostic::at_insn(
                DiagCode::InvalidPointerBase,
                offset,
                insn_text,
                format!("memory base register {} does not hold a verified region pointer", mem.base),
                Some("Ptr(region_id, offset)".into()),
                Some(format!("{:?}", self.get(mem.base))),
                Some("never dereference an integer scalar or uninitialized register; use a contract pointer parameter"),
            ));
        };

        let region = &contract.regions[ptr.region_idx];
        if is_write && region.perm != RegionPerm::ReadWrite {
            return Err(Diagnostic::at_insn(
                DiagCode::WriteToReadOnly,
                offset,
                insn_text,
                format!("cannot write to ReadOnly region '{}'", region.id),
                Some("RegionPerm::ReadWrite".into()),
                Some(format!("{:?}", region.perm)),
                Some("write only to regions declared ReadWrite in the contract"),
            ));
        }

        let len_sym = contract
            .scalar_sym_by_name(&region.len_param)
            .expect("validated region len_param");
        let len_atom = SymAtom::Param(len_sym.sym_id);
        let len_min = self.facts.atom_min(len_atom) as i128;
        let elem_size = region.elem_size as i128;
        let width = size.bytes() as i128;
        let base_off = ptr.offset_bytes as i128;
        let disp = mem.disp as i128;

        if require_aligned {
            if region.align_bytes < size.bytes() {
                return Err(Diagnostic::at_insn(
                    DiagCode::AlignmentNotProven,
                    offset,
                    insn_text,
                    format!(
                        "aligned streaming access ({width}B) requires region '{}' align_bytes >= {width} (declared {})",
                        region.id, region.align_bytes
                    ),
                    Some(format!("region.align_bytes >= {width}")),
                    Some(format!("align_bytes = {}", region.align_bytes)),
                    Some("declare `align_bytes: 64` (or 32) on the region and enforce alignment at the runtime boundary, or use unaligned `vmovdqu`/`vmovups`"),
                ));
            }
            if (base_off + disp).rem_euclid(width) != 0 {
                return Err(Diagnostic::at_insn(
                    DiagCode::AlignmentNotProven,
                    offset,
                    insn_text,
                    format!(
                        "aligned streaming access ({width}B) has unaligned constant byte offset ({})",
                        base_off + disp
                    ),
                    Some(format!("(base_off + disp) % {width} == 0")),
                    Some(format!("base_off={base_off}, disp={disp}")),
                    Some("use a displacement that is a multiple of the vector store width"),
                ));
            }
        }

        match mem.index {
            None => {
                let start = base_off + disp;
                let end = start + width;
                let guaranteed_bytes = elem_size * len_min;
                if start < 0 || end > guaranteed_bytes {
                    return Err(Diagnostic::at_insn(
                        DiagCode::OutOfBoundsAccess,
                        offset,
                        insn_text,
                        format!(
                            "unindexed access [{start}, {end}) exceeds proven byte length {guaranteed_bytes} of region '{}'",
                            region.id
                        ),
                        Some(format!("0 <= offset and offset + {width} <= {elem_size} * {}", region.len_param)),
                        Some(format!("access [{start}, {end}) with min region bytes {guaranteed_bytes}")),
                        Some("guard the length parameter before performing fixed-offset loads/stores"),
                    ));
                }
                Ok(())
            }
            Some((idx_gpr, scale_u64)) => {
                let AbsVal::Scalar(idx_raw) = self.get(idx_gpr) else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::UninitRegRead,
                        offset,
                        insn_text,
                        format!("memory index register {idx_gpr} must be an initialized Scalar"),
                        Some("Scalar index".into()),
                        Some(format!("{:?}", self.get(idx_gpr))),
                        Some("initialize index register before using it in a memory operand"),
                    ));
                };
                let idx = self.tightened_scalar(*idx_raw);
                let scale = scale_u64 as i128;

                if require_aligned && ((idx.align_mult as i128) * scale) % width != 0 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::AlignmentNotProven,
                        offset,
                        insn_text,
                        format!(
                            "aligned streaming access ({width}B) cannot prove index {idx_gpr} * {scale} is a multiple of {width} (proven align_mult={})",
                            idx.align_mult
                        ),
                        Some(format!("({idx_gpr}.align_mult * {scale}) % {width} == 0")),
                        Some(format!("align_mult = {}, scale = {scale}", idx.align_mult)),
                        Some("declare `mod_align` on the loop counter invariant (e.g. mod_align=64 for scale=1 or mod_align=16 for scale=4)"),
                    ));
                }

                let min_eff = base_off + (idx.min as i128) * scale + disp;
                if min_eff < 0 {
                    return Err(Diagnostic::at_insn(
                        DiagCode::OutOfBoundsAccess,
                        offset,
                        insn_text,
                        format!(
                            "minimum effective byte offset ({min_eff}) may underflow region '{}'",
                            region.id
                        ),
                        Some("effective byte offset >= 0".into()),
                        Some(format!("min_eff = {min_eff}")),
                        Some("avoid negative displacement exceeding base + min_index * scale"),
                    ));
                }

                let max_eff_end = base_off + (idx.max as i128) * scale + disp + width;
                if max_eff_end <= elem_size * len_min {
                    return Ok(());
                }

                if let Some(expr) = idx.expr {
                    if let Some(k_i64) = self.facts.proven_offset(expr.atom, len_atom) {
                        let k = k_i64 as i128;
                        let delta = expr.delta as i128;
                        if scale <= elem_size {
                            let min_possible_len = len_min.max(k).max(0);
                            let slack = base_off + (delta - k) * scale + disp + width;
                            let allowed_slack = (elem_size - scale) * min_possible_len;
                            if slack <= allowed_slack {
                                return Ok(());
                            }
                            return Err(Diagnostic::at_insn(
                                DiagCode::OutOfBoundsAccess,
                                offset,
                                insn_text,
                                format!(
                                    "memory access on region '{}' exceeds proven upper bound by {} byte(s)",
                                    region.id,
                                    slack - allowed_slack
                                ),
                                Some(format!(
                                    "slack <= {allowed_slack} (need {} + offset <= {} with sufficient margin)",
                                    idx_gpr, region.len_param
                                )),
                                Some(format!(
                                    "proven {idx_gpr} <= {} - ({k} - {delta}), access disp={disp}, width={width}",
                                    region.len_param
                                )),
                                Some("tighten loop guard (e.g. `cmp idx, len` with `jae` or `len - unroll + 1`) so every unrolled/SIMD access stays within region bounds"),
                            ));
                        }
                    }
                }

                Err(Diagnostic::at_insn(
                    DiagCode::OutOfBoundsAccess,
                    offset,
                    insn_text,
                    format!(
                        "cannot prove memory access [{}, {}*{} + {}] (width {width}) is within region '{}'",
                        mem.base, idx_gpr, scale_u64, mem.disp, region.id
                    ),
                    Some(format!(
                        "proven relational bound connecting {idx_gpr} to '{}'",
                        region.len_param
                    )),
                    Some(format!("{idx_gpr} = {idx:?}")),
                    Some("compare index against region length before dereferencing and declare the relational loop invariant"),
                ))
            }
        }
    }

    #[cfg(kani)]
    pub fn default_empty_for_proof() -> Self {
        Self {
            regs: [const { AbsVal::Uninit }; Gpr::COUNT],
            saved_stack: Vec::new(),
            saved_xmm_slots: Vec::new(),
            xmm_pristine: [true; 32],
            vec_init: [false; 32],
            mask_init: [false; 8],
            flags: FlagsState::Unknown,
            facts: FactStore::default(),
            next_temp_id: 1,
        }
    }
}
