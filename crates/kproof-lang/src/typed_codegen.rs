#![forbid(unsafe_code)]

//! Native `f64` double-precision SIMD and `u8` byte-SIMD codegen for `kproof-lang`.
//!
//! 100% outside the TCB (`kproof-verify`) — every emitted instruction is verified independently.
//! - `f64` kernels: AVX-512 (8-wide + 2x unroll 16-wide), AVX2 (4-wide + 2x unroll 8-wide), exact `vmovsd` scalar tail.
//! - `u8` kernels: AVX-512BW (64B/iter + 2x unroll 128B/iter), AVX2 (32B/iter + 2x unroll 64B/iter), exact 1-byte XMM-lane tail.

use crate::ast::{BinOp, ElemTy, Expr, IndexOffset, KernelParam, LoopBound, Program, RetType, Stmt, Target, UnOp};
use kproof_spec::FpPolicy;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum W {
    W128,
    W256,
    W512,
}

impl W {
    fn r(self, reg: u8) -> String {
        match self {
            W::W128 => format!("xmm{reg}"),
            W::W256 => format!("ymm{reg}"),
            W::W512 => format!("zmm{reg}"),
        }
    }
}

struct VAlloc {
    pool: Vec<u8>,
    in_use: [bool; 32],
    ever_used: [bool; 32],
}

impl VAlloc {
    fn new(pool: Vec<u8>) -> Self {
        Self {
            pool,
            in_use: [false; 32],
            ever_used: [false; 32],
        }
    }
    fn reserve(&mut self, r: u8) {
        self.in_use[r as usize] = true;
        self.ever_used[r as usize] = true;
    }
    fn alloc(&mut self) -> Result<u8, String> {
        for &r in &self.pool {
            if !self.in_use[r as usize] {
                self.in_use[r as usize] = true;
                self.ever_used[r as usize] = true;
                return Ok(r);
            }
        }
        Err("typed kernel exceeded available SIMD vector registers; simplify intermediate expressions".into())
    }
    fn alloc_low(&mut self) -> Result<u8, String> {
        for &r in &self.pool {
            if r < 16 && !self.in_use[r as usize] {
                self.in_use[r as usize] = true;
                self.ever_used[r as usize] = true;
                return Ok(r);
            }
        }
        Err("typed kernel exceeded available low xmm0..15 registers; simplify intermediate expressions".into())
    }
    fn free(&mut self, r: u8) {
        self.in_use[r as usize] = false;
    }
}

struct ArrMeta {
    elem_ty: ElemTy,
    mutable: bool,
    pinned_gpr: Option<String>,
}

const XMM_MARKER: &str = "  __KPROOF_TYPED_XMM_INV__\n";
const MAX_TYPED_INDEX_OFFSET: u64 = 65_536;
const MAX_TYPED_KASM_BYTES: usize = 512 * 1024;

// ===========================================================================
// 1. Native `f64` double-precision SIMD compiler
// ===========================================================================

struct F64Emitter<'a> {
    w: W,
    is_tail: bool,
    fp_exact: bool,
    streaming: bool,
    outer_var: &'a str,
    extra_offset: u64,
    arrays: &'a BTreeMap<String, ArrMeta>,
    scalar_regs: &'a BTreeMap<String, u8>,
    spill_scalars: &'a BTreeMap<String, bool>,
    hoisted: &'a BTreeMap<u64, u8>,
    vars: BTreeMap<String, u8>,
    mut_vars: BTreeSet<String>,
    bool_vars: BTreeSet<String>,
    stealable_vars: BTreeSet<String>,
    alloc: VAlloc,
    mask_in_use: [bool; 8],
    out: String,
    out_overflow: bool,
    used_avx512dq: bool,
    used_avx512bw: bool,
    used_avx512vl: bool,
    emitted_nt_store: bool,
}

const SCALAR_F64_FALLBACK: &str = "__KPROOF_FALLBACK_SCALAR_F64__";

impl<'a> F64Emitter<'a> {
    fn rn(&self, r: u8) -> String {
        self.w.r(r)
    }
    fn emit(&mut self, s: &str) {
        if self.out.len() > MAX_TYPED_KASM_BYTES {
            self.out_overflow = true;
            return;
        }
        self.out.push_str("  ");
        self.out.push_str(s);
        self.out.push('\n');
        if self.out.len() > MAX_TYPED_KASM_BYTES {
            self.out_overflow = true;
        }
    }
    fn free_if(&mut self, r: u8, tmp: bool) {
        if tmp {
            self.alloc.free(r);
        }
    }
    fn alloc_mask(&mut self) -> Result<u8, String> {
        for k in 1..8u8 {
            if !self.mask_in_use[k as usize] {
                self.mask_in_use[k as usize] = true;
                return Ok(k);
            }
        }
        Err("f64 kernel exceeded available AVX-512 opmask registers k1..k7".into())
    }
    fn free_mask(&mut self, k: u8) {
        if (1..8).contains(&k) {
            self.mask_in_use[k as usize] = false;
        }
    }
    fn free_mask_count(&self) -> usize {
        (1..8).filter(|&k| !self.mask_in_use[k]).count()
    }
    fn mat_const(&mut self, bits: u64) -> Result<(u8, bool), String> {
        if let Some(&hr) = self.hoisted.get(&bits) {
            return Ok((hr, false));
        }
        let dst = self.alloc.alloc()?;
        let d = self.rn(dst);
        if bits == 0 {
            self.emit(&format!("vzero {d}"));
        } else {
            self.emit(&format!("vconst64 {d}, 0x{bits:016x}"));
        }
        Ok((dst, true))
    }
    fn emit_const_into(&mut self, dst: u8, bits: u64) {
        let d = self.rn(dst);
        if bits == 0 {
            self.emit(&format!("vzero {d}"));
            return;
        }
        if let Some(&hr) = self.hoisted.get(&bits) {
            if hr != dst {
                let h = self.rn(hr);
                self.emit(&format!("vmovupd {d}, {h}"));
            }
            return;
        }
        self.emit(&format!("vconst64 {d}, 0x{bits:016x}"));
    }
    fn emit_fma213_const(&mut self, acc: u8, mul: u8, bits: u64) -> Result<(), String> {
        let (cr, ct) = self.mat_const(bits)?;
        let (a, m, c) = (self.rn(acc), self.rn(mul), self.rn(cr));
        self.emit(&format!("vfmadd213pd {a}, {m}, {c}"));
        self.free_if(cr, ct);
        Ok(())
    }
    fn emit_fnmadd231_const(&mut self, acc: u8, a: u8, bits: u64) -> Result<(), String> {
        let (cr, ct) = self.mat_const(bits)?;
        let (dr, ar, cr_s) = (self.rn(acc), self.rn(a), self.rn(cr));
        self.emit(&format!("vfnmadd231pd {dr}, {ar}, {cr_s}"));
        self.free_if(cr, ct);
        Ok(())
    }
    fn emit_bin_const(&mut self, vmnem: &str, smnem: &str, dst: u8, lhs: u8, bits: u64) -> Result<(), String> {
        let (cr, ct) = self.mat_const(bits)?;
        let (d, l, c) = (self.rn(dst), self.rn(lhs), self.rn(cr));
        let mnem = if self.is_tail { smnem } else { vmnem };
        self.emit(&format!("{mnem} {d}, {l}, {c}"));
        self.free_if(cr, ct);
        Ok(())
    }
    fn emit_pd_sd(&mut self, vmnem: &str, smnem: &str, dst: u8, a: u8, b: u8) {
        let (d, sa, sb) = (self.rn(dst), self.rn(a), self.rn(b));
        let mnem = if self.is_tail { smnem } else { vmnem };
        self.emit(&format!("{mnem} {d}, {sa}, {sb}"));
    }
    fn load_arr_base(&mut self, name: &str) -> Result<String, String> {
        let info = self.arrays.get(name).ok_or_else(|| format!("unknown f64 array `{name}`"))?;
        if let Some(ref g) = info.pinned_gpr {
            Ok(g.clone())
        } else {
            self.emit(&format!("ld64 nxt, [ctx_ptr + @off({name})]"));
            Ok("nxt".to_string())
        }
    }
    fn cmp_imm(op: BinOp) -> Result<u8, String> {
        match op {
            BinOp::Eq => Ok(0),
            BinOp::Lt => Ok(17),
            BinOp::Le => Ok(18),
            // IEEE 754 `!=` is unordered-not-equal (NEQ_UQ = 4), so `NaN != y` is true (`C7`).
            BinOp::Ne => Ok(4),
            BinOp::Gt => Ok(30),
            BinOp::Ge => Ok(29),
            _ => Err("expected comparison in f64 boolean expression".into()),
        }
    }
    fn expr_is_bool(&self, e: &Expr) -> bool {
        match e {
            Expr::Var(v) => self.bool_vars.contains(v),
            Expr::Unary { op: UnOp::Not, .. } => true,
            Expr::Binary { op, .. } => op.is_bool_op(),
            Expr::Call { name, args }
                if (name == "isnan" || name == "isinf") && args.len() == 1 =>
            {
                true
            }
            Expr::Call { name, args }
                if name == "select"
                    && args.len() == 3
                    && self.expr_is_bool(&args[0])
                    && self.expr_is_bool(&args[1])
                    && self.expr_is_bool(&args[2]) =>
            {
                true
            }
            _ => false,
        }
    }
    fn emit_f64_bit(&mut self, mnem: &str, dst: u8, a: u8, b: u8) {
        if self.w == W::W512 {
            self.used_avx512dq = true;
        }
        let (d, sa, sb) = (self.rn(dst), self.rn(a), self.rn(b));
        self.emit(&format!("{mnem} {d}, {sa}, {sb}"));
    }
    fn extract_u8_cmp<'b>(&self, op: BinOp, lhs: &'b Expr, rhs: &'b Expr) -> Option<(&'b str, u64, u8, bool)> {
        if !matches!(op, BinOp::Eq | BinOp::Ne) {
            return None;
        }
        let is_eq = op == BinOp::Eq;
        let parse_u8_lit = |e: &Expr| -> Option<u8> {
            match e {
                Expr::U32Lit(v) if *v <= 255 => Some(*v as u8),
                Expr::FloatLit(v) if *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0 => Some(*v as u8),
                _ => None,
            }
        };
        let check_pair = |a: &'b Expr, b: &'b Expr| -> Option<(&'b str, u64, u8, bool)> {
            if let Expr::Index {
                array,
                index,
                offset: IndexOffset::Const(c),
            } = a
            {
                if index == self.outer_var
                    && self.arrays.get(array).is_some_and(|m| m.elem_ty == ElemTy::U8)
                {
                    if let Some(bv) = parse_u8_lit(b) {
                        return Some((array.as_str(), *c, bv, is_eq));
                    }
                }
            }
            None
        };
        check_pair(lhs, rhs).or_else(|| check_pair(rhs, lhs))
    }

    fn emit_u8_cmp_mask(&mut self, arr: &str, c_off: u64, byte_val: u8, kreg: u8) -> Result<(), String> {
        if c_off > MAX_TYPED_INDEX_OFFSET {
            return Err(format!("u8 offset {c_off} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
        }
        let base = self.load_arr_base(arr)?;
        let disp = c_off
            .checked_add(self.extra_offset)
            .ok_or_else(|| "u8 byte displacement overflow".to_string())?;
        let tb = self.alloc.alloc_low()?;
        let tc = self.alloc.alloc_low()?;
        self.emit(&format!("ld64 nxt, [{base} + idx + {disp}]"));
        self.emit(&format!("vmovq xmm{tb}, nxt"));
        if byte_val == 0 {
            self.emit(&format!("vzero xmm{tc}"));
        } else {
            self.emit(&format!("mov32 nxt, {byte_val}"));
            self.emit(&format!("vmovd xmm{tc}, nxt"));
            self.emit(&format!("vpbroadcastb xmm{tc}, xmm{tc}"));
        }
        self.emit(&format!("vpcmpeqb k{kreg}, xmm{tb}, xmm{tc}"));
        self.used_avx512bw = true;
        self.used_avx512vl = true;
        self.alloc.free(tc);
        self.alloc.free(tb);
        Ok(())
    }

    /// Full 4-wide 256-bit AVX2 validity-mask comparison: `vpmovzxbq` (4 bytes -> 4x u64) + `vpcmpeqq`.
    fn emit_u8_cmp_avx2(&mut self, arr: &str, c_off: u64, byte_val: u8) -> Result<u8, String> {
        if c_off > MAX_TYPED_INDEX_OFFSET {
            return Err(format!("u8 offset {c_off} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
        }
        let base = self.load_arr_base(arr)?;
        let disp = c_off
            .checked_add(self.extra_offset)
            .ok_or_else(|| "u8 byte displacement overflow".to_string())?;
        let dst = self.alloc.alloc()?;
        self.emit(&format!("vpmovzxbq ymm{dst}, [{base} + idx + {disp}]"));
        let (cv, cvt) = self.mat_const(byte_val as u64)?;
        self.emit(&format!("vpcmpeqq ymm{dst}, ymm{dst}, ymm{cv}"));
        self.free_if(cv, cvt);
        Ok(dst)
    }

    fn eval_bool_vec(&mut self, expr: &Expr) -> Result<(u8, bool), String> {
        match expr {
            Expr::Var(v) if self.bool_vars.contains(v) => Ok((self.vars[v], false)),
            Expr::Unary { op: UnOp::Not, expr: inner } => {
                let (ri, ti) = self.eval_bool_vec(inner)?;
                let tb_bits: u64 = if self.w == W::W512 && !self.is_tail {
                    1.0f64.to_bits()
                } else {
                    u64::MAX
                };
                let (tb, tbt) = self.mat_const(tb_bits)?;
                let dst = if ti { ri } else { self.alloc.alloc()? };
                self.emit_f64_bit("vxorpd", dst, ri, tb);
                self.free_if(tb, tbt);
                Ok((dst, true))
            }
            Expr::Binary { op: op @ (BinOp::LogAnd | BinOp::LogOr), lhs, rhs } => {
                // Fuse `(!a) && b` and `a && (!b)` into a single 1-cycle `vandnpd`!
                if *op == BinOp::LogAnd {
                    if let Expr::Unary { op: UnOp::Not, expr: inner } = lhs.as_ref() {
                        let (r_not, t_not) = self.eval_bool_vec(inner)?;
                        let (r_pos, t_pos) = self.eval_bool_vec(rhs)?;
                        let dst = if t_not { r_not } else if t_pos { r_pos } else { self.alloc.alloc()? };
                        self.emit_f64_bit("vandnpd", dst, r_not, r_pos);
                        if t_not && dst != r_not { self.alloc.free(r_not); }
                        if t_pos && dst != r_pos { self.alloc.free(r_pos); }
                        return Ok((dst, true));
                    }
                    if let Expr::Unary { op: UnOp::Not, expr: inner } = rhs.as_ref() {
                        let (r_pos, t_pos) = self.eval_bool_vec(lhs)?;
                        let (r_not, t_not) = self.eval_bool_vec(inner)?;
                        let dst = if t_pos { r_pos } else if t_not { r_not } else { self.alloc.alloc()? };
                        self.emit_f64_bit("vandnpd", dst, r_not, r_pos);
                        if t_pos && dst != r_pos { self.alloc.free(r_pos); }
                        if t_not && dst != r_not { self.alloc.free(r_not); }
                        return Ok((dst, true));
                    }
                }
                let (rl, tl) = self.eval_bool_vec(lhs)?;
                let (rr, tr) = self.eval_bool_vec(rhs)?;
                let dst = if tl { rl } else if tr { rr } else { self.alloc.alloc()? };
                let mnem = if *op == BinOp::LogAnd { "vandpd" } else { "vorpd" };
                self.emit_f64_bit(mnem, dst, rl, rr);
                if tl && dst != rl { self.alloc.free(rl); }
                if tr && dst != rr { self.alloc.free(rr); }
                Ok((dst, true))
            }
            Expr::Binary { op, lhs, rhs } if op.is_cmp() => {
                if !self.is_tail {
                    if let Some((arr, c_off, bv, is_eq)) = self.extract_u8_cmp(*op, lhs, rhs) {
                        if self.w == W::W512 {
                            let k = self.alloc_mask()?;
                            self.emit_u8_cmp_mask(arr, c_off, bv, k)?;
                            let dst = self.alloc.alloc()?;
                            let (zr, zt) = self.mat_const(0u64)?;
                            let (one, ot) = self.mat_const(1.0f64.to_bits())?;
                            let (d, zs, os) = (self.rn(dst), self.rn(zr), self.rn(one));
                            if is_eq {
                                self.emit(&format!("vblendmpd {d}{{k{k}}}, {zs}, {os}"));
                            } else {
                                self.emit(&format!("vblendmpd {d}{{k{k}}}, {os}, {zs}"));
                            }
                            self.free_mask(k);
                            self.free_if(one, ot);
                            self.free_if(zr, zt);
                            return Ok((dst, true));
                        } else if self.w == W::W256 {
                            let dst = self.emit_u8_cmp_avx2(arr, c_off, bv)?;
                            if !is_eq {
                                let (ones, ot) = self.mat_const(u64::MAX)?;
                                self.emit_f64_bit("vxorpd", dst, dst, ones);
                                self.free_if(ones, ot);
                            }
                            return Ok((dst, true));
                        }
                    }
                }
                let imm = Self::cmp_imm(*op)?;
                let (ra, ta) = self.eval(lhs)?;
                let (rb, tb) = self.eval(rhs)?;
                let dst = if ta { ra } else if tb { rb } else { self.alloc.alloc()? };
                let (d, a, b) = (self.rn(dst), self.rn(ra), self.rn(rb));
                if self.w == W::W512 && !self.is_tail {
                    let k = self.alloc_mask()?;
                    self.emit(&format!("vcmppd k{k}, {a}, {b}, {imm}"));
                    let (zr, zt) = self.mat_const(0u64)?;
                    let (one, ot) = self.mat_const(1.0f64.to_bits())?;
                    let (zs, os) = (self.rn(zr), self.rn(one));
                    self.emit(&format!("vblendmpd {d}{{k{k}}}, {zs}, {os}"));
                    self.free_mask(k);
                    self.free_if(one, ot);
                    self.free_if(zr, zt);
                } else {
                    self.emit(&format!("vcmppd {d}, {a}, {b}, {imm}"));
                }
                if ta && dst != ra { self.alloc.free(ra); }
                if tb && dst != rb { self.alloc.free(rb); }
                Ok((dst, true))
            }
            Expr::Call { name, args } if name == "isnan" && args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x) = (self.rn(dst), self.rn(rx));
                if self.w == W::W512 && !self.is_tail {
                    let k = self.alloc_mask()?;
                    self.emit(&format!("vcmppd k{k}, {x}, {x}, 4"));
                    let (zr, zt) = self.mat_const(0u64)?;
                    let (one, ot) = self.mat_const(1.0f64.to_bits())?;
                    let (zs, os) = (self.rn(zr), self.rn(one));
                    self.emit(&format!("vblendmpd {d}{{k{k}}}, {zs}, {os}"));
                    self.free_mask(k);
                    self.free_if(one, ot);
                    self.free_if(zr, zt);
                } else {
                    self.emit(&format!("vcmppd {d}, {x}, {x}, 4"));
                }
                Ok((dst, true))
            }
            Expr::Call { name, args } if name == "isinf" && args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let ax = if tx { rx } else { self.alloc.alloc()? };
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", ax, rx, am);
                self.free_if(am, amt);
                let (mx, mxt) = self.mat_const(f64::MAX.to_bits())?;
                let (axr, mxr) = (self.rn(ax), self.rn(mx));
                if self.w == W::W512 && !self.is_tail {
                    let k = self.alloc_mask()?;
                    self.emit(&format!("vcmppd k{k}, {axr}, {mxr}, 30"));
                    let (zr, zt) = self.mat_const(0u64)?;
                    let (one, ot) = self.mat_const(1.0f64.to_bits())?;
                    let (zs, os) = (self.rn(zr), self.rn(one));
                    self.emit(&format!("vblendmpd {axr}{{k{k}}}, {zs}, {os}"));
                    self.free_mask(k);
                    self.free_if(one, ot);
                    self.free_if(zr, zt);
                } else {
                    self.emit(&format!("vcmppd {axr}, {axr}, {mxr}, 30"));
                }
                self.free_if(mx, mxt);
                Ok((ax, true))
            }
            Expr::Call { name, args }
                if name == "select"
                    && args.len() == 3
                    && self.expr_is_bool(&args[0])
                    && self.expr_is_bool(&args[1])
                    && self.expr_is_bool(&args[2]) =>
            {
                let (rt, tt) = self.eval_bool_vec(&args[1])?;
                let (rf, tf) = self.eval_bool_vec(&args[2])?;
                let dst = self.alloc.alloc()?;
                self.emit_select_bool(&args[0], rt, rf, dst)?;
                self.free_if(rf, tf);
                self.free_if(rt, tt);
                Ok((dst, true))
            }
            _ => Err("expected boolean condition in f64 kernel".into()),
        }
    }
    fn emit_select_cmp_f64(&mut self, op: BinOp, a: u8, b: u8, t: u8, f: u8, dst: u8) -> Result<(), String> {
        let imm = Self::cmp_imm(op)?;
        let (d, ar, br, tr, fr) = (self.rn(dst), self.rn(a), self.rn(b), self.rn(t), self.rn(f));
        if self.w == W::W512 && !self.is_tail {
            let k = self.alloc_mask()?;
            self.emit(&format!("vcmppd k{k}, {ar}, {br}, {imm}"));
            self.emit(&format!("vblendmpd {d}{{k{k}}}, {fr}, {tr}"));
            self.free_mask(k);
        } else {
            let mask = self.alloc.alloc()?;
            let mr = self.rn(mask);
            self.emit(&format!("vcmppd {mr}, {ar}, {br}, {imm}"));
            self.emit(&format!("vblendvpd {d}, {fr}, {tr}, {mr}"));
            self.alloc.free(mask);
        }
        Ok(())
    }
    fn eval_cond_to_mask_f64(&mut self, cond: &Expr) -> Result<u8, String> {
        if let Expr::Unary { op: UnOp::Not, expr: inner } = cond {
            let k = self.eval_cond_to_mask_f64(inner)?;
            self.emit(&format!("knotw k{k}, k{k}"));
            return Ok(k);
        }
        if let Expr::Binary { op, lhs, rhs } = cond {
            if let Some((arr, c_off, bv, is_eq)) = self.extract_u8_cmp(*op, lhs, rhs) {
                let k = self.alloc_mask()?;
                self.emit_u8_cmp_mask(arr, c_off, bv, k)?;
                if !is_eq {
                    self.emit(&format!("knotw k{k}, k{k}"));
                }
                return Ok(k);
            }
            if op.is_cmp() {
                let imm = Self::cmp_imm(*op)?;
                let (ra, ta) = self.eval(lhs)?;
                let (rb, tb) = self.eval(rhs)?;
                let k = self.alloc_mask()?;
                let (a, b) = (self.rn(ra), self.rn(rb));
                self.emit(&format!("vcmppd k{k}, {a}, {b}, {imm}"));
                self.free_if(rb, tb);
                self.free_if(ra, ta);
                return Ok(k);
            }
            if matches!(op, BinOp::LogAnd | BinOp::LogOr) && self.free_mask_count() >= 3 {
                if *op == BinOp::LogAnd {
                    if let Expr::Unary { op: UnOp::Not, expr: inner } = lhs.as_ref() {
                        let k_not = self.eval_cond_to_mask_f64(inner)?;
                        let k_pos = self.eval_cond_to_mask_f64(rhs)?;
                        self.emit(&format!("kandnw k{k_not}, k{k_not}, k{k_pos}"));
                        self.free_mask(k_pos);
                        return Ok(k_not);
                    }
                    if let Expr::Unary { op: UnOp::Not, expr: inner } = rhs.as_ref() {
                        let k_pos = self.eval_cond_to_mask_f64(lhs)?;
                        let k_not = self.eval_cond_to_mask_f64(inner)?;
                        self.emit(&format!("kandnw k{k_not}, k{k_not}, k{k_pos}"));
                        self.free_mask(k_pos);
                        return Ok(k_not);
                    }
                    let k1 = self.eval_cond_to_mask_f64(lhs)?;
                    let k2 = self.eval_cond_to_mask_f64(rhs)?;
                    self.emit(&format!("kandw k{k1}, k{k1}, k{k2}"));
                    self.free_mask(k2);
                    return Ok(k1);
                } else {
                    let k1 = self.eval_cond_to_mask_f64(lhs)?;
                    let k2 = self.eval_cond_to_mask_f64(rhs)?;
                    self.emit(&format!("korw k{k1}, k{k1}, k{k2}"));
                    self.free_mask(k2);
                    return Ok(k1);
                }
            }
        }
        let (rm, tm) = self.eval_bool_vec(cond)?;
        let (zr, zt) = self.mat_const(0u64)?;
        let k = self.alloc_mask()?;
        let (mr, zr_s) = (self.rn(rm), self.rn(zr));
        self.emit(&format!("vcmppd k{k}, {mr}, {zr_s}, 4"));
        self.free_if(zr, zt);
        self.free_if(rm, tm);
        Ok(k)
    }
    fn emit_select_bool(&mut self, cond: &Expr, rt: u8, rf: u8, dst: u8) -> Result<(), String> {
        if self.w == W::W512 && !self.is_tail {
            let k = self.eval_cond_to_mask_f64(cond)?;
            let (d, t_r, f_r) = (self.rn(dst), self.rn(rt), self.rn(rf));
            self.emit(&format!("vblendmpd {d}{{k{k}}}, {f_r}, {t_r}"));
            self.free_mask(k);
        } else {
            // Direct 4-wide AVX2 `u8` mask blend: `vpmovzxbq` + `vpcmpeqq` + `vblendvpd` (0 extra XOR on `!=`!)
            if self.w == W::W256 && !self.is_tail {
                if let Expr::Binary { op, lhs, rhs } = cond {
                    if let Some((arr, c_off, bv, is_eq)) = self.extract_u8_cmp(*op, lhs, rhs) {
                        let rm = self.emit_u8_cmp_avx2(arr, c_off, bv)?;
                        let (d, t_r, f_r, mr) = (self.rn(dst), self.rn(rt), self.rn(rf), self.rn(rm));
                        if is_eq {
                            self.emit(&format!("vblendvpd {d}, {f_r}, {t_r}, {mr}"));
                        } else {
                            self.emit(&format!("vblendvpd {d}, {t_r}, {f_r}, {mr}"));
                        }
                        self.alloc.free(rm);
                        return Ok(());
                    }
                }
            }
            let (rm, tm) = self.eval_bool_vec(cond)?;
            let (d, t_r, f_r, mr) = (self.rn(dst), self.rn(rt), self.rn(rf), self.rn(rm));
            self.emit(&format!("vblendvpd {d}, {f_r}, {t_r}, {mr}"));
            self.free_if(rm, tm);
        }
        Ok(())
    }
    /// Normalize a boolean vector to canonical `1.0f64` / `0.0f64` when used as a numeric value or stored (`C9`).
    fn eval_bool_as_f64(&mut self, expr: &Expr) -> Result<(u8, bool), String> {
        let (rm, tm) = self.eval_bool_vec(expr)?;
        if self.w == W::W512 && !self.is_tail {
            return Ok((rm, tm));
        }
        let (one, ot) = self.mat_const(1.0f64.to_bits())?;
        let dst = if tm { rm } else { self.alloc.alloc()? };
        self.emit_f64_bit("vandpd", dst, rm, one);
        self.free_if(one, ot);
        Ok((dst, true))
    }
    fn eval(&mut self, expr: &Expr) -> Result<(u8, bool), String> {
        match expr {
            Expr::FloatLit(v) => self.mat_const(v.to_bits()),
            Expr::U32Lit(v) => self.mat_const((*v as f64).to_bits()),
            Expr::Var(name) => {
                if self.bool_vars.contains(name) {
                    return self.eval_bool_as_f64(expr);
                }
                if let Some(&r) = self.vars.get(name) {
                    if self.stealable_vars.remove(name) {
                        self.vars.remove(name);
                        self.mut_vars.remove(name);
                        self.bool_vars.remove(name);
                        return Ok((r, true));
                    }
                    return Ok((r, false));
                }
                if let Some(&r) = self.scalar_regs.get(name) {
                    return Ok((r, false));
                }
                if let Some(&is_f64) = self.spill_scalars.get(name) {
                    let dst = self.alloc.alloc()?;
                    if is_f64 {
                        self.emit(&format!("ld64 nxt, [ctx_ptr + @off({name})]"));
                        self.emit(&format!("vmovq xmm{dst}, nxt"));
                    } else {
                        self.emit(&format!("vmovss xmm{dst}, [ctx_ptr + @off({name})]"));
                        self.emit(&format!("vcvtss2sd xmm{dst}, xmm{dst}, xmm{dst}"));
                    }
                    if !self.is_tail {
                        let d = self.rn(dst);
                        self.emit(&format!("vbroadcastsd {d}, xmm{dst}"));
                    }
                    return Ok((dst, true));
                }
                Err(format!("unknown variable `{name}` in f64 kernel"))
            }
            Expr::Index { array, index, offset } => {
                if index != self.outer_var {
                    return Err(format!("f64 kernel expects outer index `{}`, got `{index}`", self.outer_var));
                }
                let IndexOffset::Const(c) = offset else {
                    return Err("dynamic offset indexing is not yet supported in f64 kernels".into());
                };
                if *c > MAX_TYPED_INDEX_OFFSET {
                    return Err(format!("f64 index offset {c} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
                }
                let elem_ty = self
                    .arrays
                    .get(array)
                    .ok_or_else(|| format!("unknown array `{array}` in f64 kernel"))?
                    .elem_ty;
                let base = self.load_arr_base(array)?;
                match elem_ty {
                    ElemTy::U8 => {
                        let disp = c
                            .checked_add(self.extra_offset)
                            .ok_or_else(|| "u8 offset overflow".to_string())?;
                        if self.is_tail {
                            let dst = self.alloc.alloc_low()?;
                            self.emit(&format!("ld8 nxt, [{base} + idx + {disp}]"));
                            self.emit(&format!("vmovq xmm{dst}, nxt"));
                            let (magic, mt) = self.mat_const(0x4330_0000_0000_0000)?;
                            let mr = self.rn(magic);
                            self.emit(&format!("vorpd xmm{dst}, xmm{dst}, {mr}"));
                            self.emit(&format!("vsubsd xmm{dst}, xmm{dst}, {mr}"));
                            self.free_if(magic, mt);
                            return Ok((dst, true));
                        }
                        let dst = self.alloc.alloc()?;
                        let d = self.rn(dst);
                        self.emit(&format!("vpmovzxbq {d}, [{base} + idx + {disp}]"));
                        let (magic, mt) = self.mat_const(0x4330_0000_0000_0000)?;
                        let mr = self.rn(magic);
                        self.emit_f64_bit("vorpd", dst, dst, magic);
                        self.emit(&format!("vsubpd {d}, {d}, {mr}"));
                        self.free_if(magic, mt);
                        Ok((dst, true))
                    }
                    ElemTy::F32 => {
                        let disp = c
                            .checked_add(self.extra_offset)
                            .and_then(|v| v.checked_mul(4))
                            .ok_or_else(|| "f32 byte displacement overflow".to_string())?;
                        if self.is_tail {
                            let dst = self.alloc.alloc_low()?;
                            self.emit(&format!("vmovss xmm{dst}, [{base} + idx*4 + {disp}]"));
                            self.emit(&format!("vcvtss2sd xmm{dst}, xmm{dst}, xmm{dst}"));
                            return Ok((dst, true));
                        }
                        let dst = self.alloc.alloc()?;
                        let d = self.rn(dst);
                        self.emit(&format!("vcvtps2pd {d}, [{base} + idx*4 + {disp}]"));
                        Ok((dst, true))
                    }
                    ElemTy::U32 => {
                        let disp = c
                            .checked_add(self.extra_offset)
                            .and_then(|v| v.checked_mul(4))
                            .ok_or_else(|| "u32 byte displacement overflow".to_string())?;
                        if self.is_tail {
                            let dst = self.alloc.alloc_low()?;
                            self.emit(&format!("ld32 nxt, [{base} + idx*4 + {disp}]"));
                            self.emit(&format!("vmovq xmm{dst}, nxt"));
                            let (magic, mt) = self.mat_const(0x4330_0000_0000_0000)?;
                            let mr = self.rn(magic);
                            self.emit(&format!("vorpd xmm{dst}, xmm{dst}, {mr}"));
                            self.emit(&format!("vsubsd xmm{dst}, xmm{dst}, {mr}"));
                            self.free_if(magic, mt);
                            return Ok((dst, true));
                        }
                        let dst = self.alloc.alloc()?;
                        let d = self.rn(dst);
                        if self.w == W::W512 {
                            self.emit(&format!("vcvtudq2pd {d}, [{base} + idx*4 + {disp}]"));
                        } else {
                            self.emit(&format!("vpmovzxdq {d}, [{base} + idx*4 + {disp}]"));
                            let (magic, mt) = self.mat_const(0x4330_0000_0000_0000)?;
                            let mr = self.rn(magic);
                            self.emit_f64_bit("vorpd", dst, dst, magic);
                            self.emit(&format!("vsubpd {d}, {d}, {mr}"));
                            self.free_if(magic, mt);
                        }
                        Ok((dst, true))
                    }
                    ElemTy::F64 => {
                        let dst = self.alloc.alloc()?;
                        let disp = c
                            .checked_add(self.extra_offset)
                            .and_then(|v| v.checked_mul(8))
                            .ok_or_else(|| "f64 byte displacement overflow".to_string())?;
                        if self.is_tail {
                            self.emit(&format!("vmovsd xmm{dst}, [{base} + idx*8 + {disp}]"));
                        } else {
                            let d = self.rn(dst);
                            self.emit(&format!("vmovupd {d}, [{base} + idx*8 + {disp}]"));
                        }
                        Ok((dst, true))
                    }
                }
            }
            Expr::Unary { op: UnOp::Neg, expr: inner } => {
                let (rs, ts) = self.eval(inner)?;
                let (m, mt) = self.mat_const(0x8000_0000_0000_0000)?;
                let dst = if ts { rs } else { self.alloc.alloc()? };
                if self.w == W::W512 {
                    self.used_avx512dq = true;
                }
                let (d, s, mr) = (self.rn(dst), self.rn(rs), self.rn(m));
                self.emit(&format!("vxorpd {d}, {s}, {mr}"));
                self.free_if(m, mt);
                Ok((dst, true))
            }
            Expr::Unary { op: UnOp::Not, .. } => self.eval_bool_as_f64(expr),
            Expr::Binary { op, lhs, rhs } => {
                if op.is_bool_op() {
                    self.eval_bool_as_f64(expr)
                } else {
                    self.eval_bin(*op, lhs, rhs)
                }
            }
            Expr::Call { name, args } => self.eval_call(name, args),
            _ => Err("unsupported expression form in f64 kernel".into()),
        }
    }
    fn eval_fma(&mut self, a: &Expr, b: &Expr, c: &Expr, kind: u8) -> Result<(u8, bool), String> {
        // kind: 0 = a*b + c, 1 = a*b - c, 2 = c - a*b
        let (ra, ta) = self.eval(a)?;
        let (rb, tb) = self.eval(b)?;
        let (rc, tc) = self.eval(c)?;
        if self.is_tail {
            // Scalar tail MUST use the exact same fused FMA rounding as the SIMD loop (`C8`).
            let dst = if tc {
                rc
            } else {
                let d = self.alloc.alloc()?;
                self.emit(&format!("vmovupd xmm{d}, xmm{rc}"));
                d
            };
            let mnem = match kind {
                0 => "vfmadd231sd",
                1 => "vfmsub231sd",
                _ => "vfnmadd231sd",
            };
            self.emit(&format!("{mnem} xmm{dst}, xmm{ra}, xmm{rb}"));
            self.free_if(rb, tb);
            self.free_if(ra, ta);
            return Ok((dst, true));
        }
        let (m231, m213) = match kind {
            0 => ("vfmadd231pd", "vfmadd213pd"),
            1 => ("vfmsub231pd", "vfmsub213pd"),
            _ => ("vfnmadd231pd", "vfnmadd213pd"),
        };
        if tc {
            let (d, sa, sb) = (self.rn(rc), self.rn(ra), self.rn(rb));
            self.emit(&format!("{m231} {d}, {sa}, {sb}"));
            self.free_if(rb, tb);
            self.free_if(ra, ta);
            Ok((rc, true))
        } else if ta {
            let (d, sb, sc) = (self.rn(ra), self.rn(rb), self.rn(rc));
            self.emit(&format!("{m213} {d}, {sb}, {sc}"));
            self.free_if(rb, tb);
            Ok((ra, true))
        } else if tb {
            let (d, sa, sc) = (self.rn(rb), self.rn(ra), self.rn(rc));
            self.emit(&format!("{m213} {d}, {sa}, {sc}"));
            Ok((rb, true))
        } else {
            let dst = self.alloc.alloc()?;
            let (d, sa, sb, sc) = (self.rn(dst), self.rn(ra), self.rn(rb), self.rn(rc));
            self.emit(&format!("vmovupd {d}, {sc}"));
            self.emit(&format!("{m231} {d}, {sa}, {sb}"));
            Ok((dst, true))
        }
    }
    fn eval_bin(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<(u8, bool), String> {
        if !self.fp_exact {
            match op {
                BinOp::Add => {
                    if let Expr::Binary { op: BinOp::Mul, lhs: a, rhs: b } = lhs {
                        return self.eval_fma(a, b, rhs, 0);
                    }
                    if let Expr::Binary { op: BinOp::Mul, lhs: a, rhs: b } = rhs {
                        return self.eval_fma(a, b, lhs, 0);
                    }
                }
                BinOp::Sub => {
                    if let Expr::Binary { op: BinOp::Mul, lhs: a, rhs: b } = rhs {
                        return self.eval_fma(a, b, lhs, 2);
                    }
                    if let Expr::Binary { op: BinOp::Mul, lhs: a, rhs: b } = lhs {
                        return self.eval_fma(a, b, rhs, 1);
                    }
                }
                _ => {}
            }
        }
        let ((rl, tl), (rr, tr)) = if crate::codegen::expr_reg_need(rhs) > crate::codegen::expr_reg_need(lhs) {
            let r = self.eval(rhs)?;
            let l = self.eval(lhs)?;
            (l, r)
        } else {
            let l = self.eval(lhs)?;
            let r = self.eval(rhs)?;
            (l, r)
        };
        let dst = if tl { rl } else if tr { rr } else { self.alloc.alloc()? };
        let (d, l, r) = (self.rn(dst), self.rn(rl), self.rn(rr));
        let mnem = match (op, self.is_tail) {
            (BinOp::Add, false) => "vaddpd",
            (BinOp::Sub, false) => "vsubpd",
            (BinOp::Mul, false) => "vmulpd",
            (BinOp::Div, false) => "vdivpd",
            (BinOp::Add, true) => "vaddsd",
            (BinOp::Sub, true) => "vsubsd",
            (BinOp::Mul, true) => "vmulsd",
            (BinOp::Div, true) => "vdivsd",
            _ => return Err(format!("unsupported binary operator `{op:?}` in f64 kernel")),
        };
        self.emit(&format!("{mnem} {d}, {l}, {r}"));
        if tl && dst != rl { self.alloc.free(rl); }
        if tr && dst != rr { self.alloc.free(rr); }
        Ok((dst, true))
    }
    fn emit_exp_f64(&mut self, dst: u8, rx: u8, is_exp2: bool) -> Result<(), String> {
        const MAGIC: u64 = 0x4338_0000_0000_0000; // 1.5 * 2^52
        const LN2_HI: u64 = 0x3fe6_2e42_fee0_0000;
        const LN2_LO: u64 = 0x3dea_39ef_3579_3c76;
        const EXP_C: [u64; 11] = [
            (1.0_f64 / 479_001_600.0).to_bits(), // 1/12!
            (1.0_f64 / 39_916_800.0).to_bits(),  // 1/11!
            (1.0_f64 / 3_628_800.0).to_bits(),   // 1/10!
            (1.0_f64 / 362_880.0).to_bits(),     // 1/9!
            (1.0_f64 / 40_320.0).to_bits(),      // 1/8!
            (1.0_f64 / 5_040.0).to_bits(),       // 1/7!
            (1.0_f64 / 720.0).to_bits(),         // 1/6!
            (1.0_f64 / 120.0).to_bits(),         // 1/5!
            (1.0_f64 / 24.0).to_bits(),          // 1/4!
            (1.0_f64 / 6.0).to_bits(),           // 1/3!
            0.5_f64.to_bits(),                   // 1/2!
        ];
        let xc = self.alloc.alloc()?;
        let t_magic = self.alloc.alloc()?;
        let lo_bits = if is_exp2 { (-1076.0_f64).to_bits() } else { (-746.0_f64).to_bits() };
        let hi_bits = if is_exp2 { 1024.0_f64.to_bits() } else { 709.7827128933841_f64.to_bits() };
        // Preserve NaN in rx by passing rx as operand 2 of vmax/vmin!
        let (lo, lot) = self.mat_const(lo_bits)?;
        self.emit_pd_sd("vmaxpd", "vmaxsd", xc, lo, rx);
        self.free_if(lo, lot);
        let (hi, hit) = self.mat_const(hi_bits)?;
        self.emit_pd_sd("vminpd", "vminsd", xc, hi, xc);
        self.free_if(hi, hit);

        if is_exp2 {
            self.emit_bin_const("vaddpd", "vaddsd", t_magic, xc, MAGIC)?;
        } else {
            self.emit_bin_const("vmulpd", "vmulsd", t_magic, xc, std::f64::consts::LOG2_E.to_bits())?;
            self.emit_bin_const("vaddpd", "vaddsd", t_magic, t_magic, MAGIC)?;
        }
        // kf = t_magic - MAGIC (into dst temporarily)
        self.emit_bin_const("vsubpd", "vsubsd", dst, t_magic, MAGIC)?;
        if is_exp2 {
            self.emit_pd_sd("vsubpd", "vsubsd", xc, xc, dst);
            self.emit_bin_const("vmulpd", "vmulsd", xc, xc, std::f64::consts::LN_2.to_bits())?;
        } else {
            self.emit_fnmadd231_const(xc, dst, LN2_HI)?;
            self.emit_fnmadd231_const(xc, dst, LN2_LO)?;
        }
        // Horner polynomial p(r) in dst (xc holds r)
        self.emit_const_into(dst, EXP_C[0]);
        for &cb in &EXP_C[1..] {
            self.emit_fma213_const(dst, xc, cb)?;
        }
        self.emit_fma213_const(dst, xc, 1.0_f64.to_bits())?;
        self.emit_fma213_const(dst, xc, 1.0_f64.to_bits())?;
        // Split 2^k = s1 * s2 cleanly across [-1076, +1024] using ki = (bits(t_magic) + 2046) & 0xfff
        let (c2046, c2t) = self.mat_const(2046u64)?;
        let (tm_s, c2_s) = (self.rn(t_magic), self.rn(c2046));
        self.emit(&format!("vpaddq {tm_s}, {tm_s}, {c2_s}"));
        self.free_if(c2046, c2t);
        let (mask, mkt) = self.mat_const(0xfffu64)?;
        self.emit_f64_bit("vandpd", t_magic, t_magic, mask);
        self.free_if(mask, mkt);
        // xc is now free to hold k_lo -> s1; t_magic holds k_hi -> s2
        let (xc_s, tm_s) = (self.rn(xc), self.rn(t_magic));
        self.emit(&format!("vpsrlq {xc_s}, {tm_s}, 1"));
        self.emit(&format!("vpsubq {tm_s}, {tm_s}, {xc_s}"));
        self.emit(&format!("vpsllq {xc_s}, {xc_s}, 52"));
        self.emit(&format!("vpsllq {tm_s}, {tm_s}, 52"));
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, xc);
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, t_magic);
        self.alloc.free(t_magic);
        self.alloc.free(xc);
        Ok(())
    }

    fn emit_log_f64(&mut self, dst: u8, rx: u8, is_log2: bool) -> Result<(), String> {
        const LN2_HI: u64 = 0x3fe6_2e42_fee0_0000;
        const LN2_LO: u64 = 0x3dea_39ef_3579_3c76;
        const MIN_NORM: u64 = 0x0010_0000_0000_0000; // 2^-1022
        const POW2_54: u64 = 0x4350_0000_0000_0000;  // 2^54
        const BIAS_NORM: u64 = (4_503_599_627_370_496.0_f64 + 1023.0).to_bits();
        const BIAS_SUB: u64 = (4_503_599_627_370_496.0_f64 + 1023.0 + 54.0).to_bits();
        const LOG_C: [u64; 9] = [
            (1.0_f64 / 17.0).to_bits(),
            (1.0_f64 / 15.0).to_bits(),
            (1.0_f64 / 13.0).to_bits(),
            (1.0_f64 / 11.0).to_bits(),
            (1.0_f64 / 9.0).to_bits(),
            (1.0_f64 / 7.0).to_bits(),
            (1.0_f64 / 5.0).to_bits(),
            (1.0_f64 / 3.0).to_bits(),
            1.0_f64.to_bits(),
        ];
        // Note: rx must remain intact until end so special cases (<=0, +Inf, NaN) inspect original rx!
        let xw = self.alloc.alloc()?;
        let ef = self.alloc.alloc()?;
        let m = self.alloc.alloc()?;
        // Handle subnormal positive inputs cleanly by scaling by 2^54 when rx < 2^-1022
        let (mn, mnt) = self.mat_const(MIN_NORM)?;
        self.emit_bin_const("vmulpd", "vmulsd", xw, rx, POW2_54)?;
        self.emit_select_cmp_f64(BinOp::Lt, rx, mn, xw, rx, xw)?;
        let (bn, bnt) = self.mat_const(BIAS_NORM)?;
        let (bs, bst) = self.mat_const(BIAS_SUB)?;
        self.emit_select_cmp_f64(BinOp::Lt, rx, mn, bs, bn, m)?; // m holds bias temporarily
        self.free_if(bs, bst);
        self.free_if(bn, bnt);
        self.free_if(mn, mnt);

        // Extract exponent ef = (bits(xw) >> 52) | 2^52 - bias
        let (ef_s, xw_s) = (self.rn(ef), self.rn(xw));
        self.emit(&format!("vpsrlq {ef_s}, {xw_s}, 52"));
        let (c252, c252t) = self.mat_const(0x4330_0000_0000_0000)?;
        self.emit_f64_bit("vorpd", ef, ef, c252);
        self.free_if(c252, c252t);
        self.emit_pd_sd("vsubpd", "vsubsd", ef, ef, m);

        // Extract mantissa m in [1.0, 2.0)
        let (mm, mmt) = self.mat_const(0x000f_ffff_ffff_ffff)?;
        self.emit_f64_bit("vandpd", m, xw, mm);
        self.free_if(mm, mmt);
        let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
        self.emit_f64_bit("vorpd", m, m, one);

        // Center mantissa into [sqrt(0.5), sqrt(2.0)): if m >= sqrt(2), m *= 0.5 and ef += 1.0
        let (sq2, sq2t) = self.mat_const(std::f64::consts::SQRT_2.to_bits())?;
        self.emit_bin_const("vmulpd", "vmulsd", xw, m, 0.5_f64.to_bits())?;
        self.emit_pd_sd("vaddpd", "vaddsd", dst, ef, one);
        self.emit_select_cmp_f64(BinOp::Ge, m, sq2, dst, ef, ef)?;
        self.emit_select_cmp_f64(BinOp::Ge, m, sq2, xw, m, m)?;
        self.free_if(sq2, sq2t);

        // u = (m - 1) / (m + 1) -> xw; u2 = u * u -> m
        self.emit_pd_sd("vsubpd", "vsubsd", xw, m, one);
        self.emit_pd_sd("vaddpd", "vaddsd", m, m, one);
        self.free_if(one, ot);
        self.emit_pd_sd("vdivpd", "vdivsd", xw, xw, m);
        self.emit_pd_sd("vmulpd", "vmulsd", m, xw, xw);

        // Horner polynomial p(u2) in dst
        self.emit_const_into(dst, LOG_C[0]);
        for &cb in &LOG_C[1..] {
            self.emit_fma213_const(dst, m, cb)?;
        }
        // ln_m = (2 * u) * p -> dst
        self.emit_pd_sd("vaddpd", "vaddsd", xw, xw, xw);
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, xw);

        if is_log2 {
            // ef + ln_m * LOG2_E
            let (l2e, l2et) = self.mat_const(std::f64::consts::LOG2_E.to_bits())?;
            let (d, l, e) = (self.rn(dst), self.rn(l2e), self.rn(ef));
            self.emit(&format!("vfmadd213pd {d}, {l}, {e}"));
            self.free_if(l2e, l2et);
        } else {
            // ef * LN2_HI + (ef * LN2_LO + ln_m)
            let (llo, llot) = self.mat_const(LN2_LO)?;
            let (d, e, l) = (self.rn(dst), self.rn(ef), self.rn(llo));
            self.emit(&format!("vfmadd231pd {d}, {e}, {l}"));
            self.free_if(llo, llot);
            let (lhi, lhit) = self.mat_const(LN2_HI)?;
            let (d, e, l) = (self.rn(dst), self.rn(ef), self.rn(lhi));
            self.emit(&format!("vfmadd231pd {d}, {e}, {l}"));
            self.free_if(lhi, lhit);
        }

        // Special IEEE-754 cases: x == 0 -> -Inf, x == +Inf -> +Inf, !(x >= 0) -> qNaN
        self.alloc.free(m);
        self.alloc.free(ef);
        self.alloc.free(xw);
        let (zr, zt) = self.mat_const(0u64)?;
        let (ninf, nit) = self.mat_const(f64::NEG_INFINITY.to_bits())?;
        self.emit_select_cmp_f64(BinOp::Eq, rx, zr, ninf, dst, dst)?;
        self.free_if(ninf, nit);
        let (pinf, pit) = self.mat_const(f64::INFINITY.to_bits())?;
        self.emit_select_cmp_f64(BinOp::Eq, rx, pinf, pinf, dst, dst)?;
        self.free_if(pinf, pit);
        let (qnan, qnt) = self.mat_const(0x7ff8_0000_0000_0000)?;
        self.emit_select_cmp_f64(BinOp::Ge, rx, zr, dst, qnan, dst)?;
        self.free_if(qnan, qnt);
        self.free_if(zr, zt);
        Ok(())
    }

    fn emit_trig_f64(&mut self, dst: u8, rx: u8, is_cos: bool) -> Result<(), String> {
        const MAGIC: u64 = 0x4338_0000_0000_0000;
        const PIO2_1: u64 = 0x3ff9_21fb_5440_0000;
        const PIO2_2: u64 = 0x3dd0_b461_1a60_0000;
        const PIO2_3: u64 = 0x3ba3_198a_2e03_7073;
        const SIN_C: [u64; 7] = [
            (-1.0_f64 / 1_307_674_368_000.0).to_bits(), // -1/15!
            (1.0_f64 / 6_227_020_800.0).to_bits(),      // +1/13!
            (-1.0_f64 / 39_916_800.0).to_bits(),        // -1/11!
            (1.0_f64 / 362_880.0).to_bits(),            // +1/9!
            (-1.0_f64 / 5_040.0).to_bits(),             // -1/7!
            (1.0_f64 / 120.0).to_bits(),                // +1/5!
            (-1.0_f64 / 6.0).to_bits(),                 // -1/3!
        ];
        const COS_C: [u64; 7] = [
            (1.0_f64 / 20_922_789_888_000.0).to_bits(), // +1/16!
            (-1.0_f64 / 87_178_291_200.0).to_bits(),    // -1/14!
            (1.0_f64 / 479_001_600.0).to_bits(),        // +1/12!
            (-1.0_f64 / 3_628_800.0).to_bits(),         // -1/10!
            (1.0_f64 / 40_320.0).to_bits(),             // +1/8!
            (-1.0_f64 / 720.0).to_bits(),               // -1/6!
            (1.0_f64 / 24.0).to_bits(),                 // +1/4!
        ];
        let qm = self.alloc.alloc()?;
        let r = self.alloc.alloc()?;
        let r2 = self.alloc.alloc()?;
        let cp = self.alloc.alloc()?;

        self.emit_bin_const("vmulpd", "vmulsd", qm, rx, std::f64::consts::FRAC_2_PI.to_bits())?;
        self.emit_bin_const("vaddpd", "vaddsd", qm, qm, MAGIC)?;
        // qf = qm - MAGIC (temporarily in r2)
        self.emit_bin_const("vsubpd", "vsubsd", r2, qm, MAGIC)?;
        if r != rx {
            let (rs, xs) = (self.rn(r), self.rn(rx));
            self.emit(&format!("vmovupd {rs}, {xs}"));
        }
        self.emit_fnmadd231_const(r, r2, PIO2_1)?;
        self.emit_fnmadd231_const(r, r2, PIO2_2)?;
        self.emit_fnmadd231_const(r, r2, PIO2_3)?;

        // Guard huge finite inputs (`|x| >= 2^50 && |x| < +Inf`) where MAGIC rounding loses integer bits:
        // keep exact Cody-Waite `r` for `|x| < 2^50`, keep `NaN` for `±Inf`/`NaN`, clamp huge finite `r` to `0.0`.
        let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
        self.emit_f64_bit("vandpd", cp, rx, am);
        self.free_if(am, amt);
        let (pinf, pt) = self.mat_const(f64::INFINITY.to_bits())?;
        let (zr, zt) = self.mat_const(0u64)?;
        self.emit_select_cmp_f64(BinOp::Lt, cp, pinf, zr, r, r2)?;
        self.free_if(zr, zt);
        self.free_if(pinf, pt);
        let (lim, lt) = self.mat_const(1_125_899_906_842_624.0_f64.to_bits())?;
        self.emit_select_cmp_f64(BinOp::Ge, cp, lim, r2, r, r)?;
        self.free_if(lim, lt);

        self.emit_pd_sd("vmulpd", "vmulsd", r2, r, r);

        // sin(r) = r + (r * r2) * sp -> dst
        self.emit_const_into(dst, SIN_C[0]);
        for &cb in &SIN_C[1..] {
            self.emit_fma213_const(dst, r2, cb)?;
        }
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, r2);
        let (ds, rs) = (self.rn(dst), self.rn(r));
        self.emit(&format!("vfmadd213pd {ds}, {rs}, {rs}"));

        // cos(r) = (1 - 0.5*r2) + (r2*r2) * cp -> cp
        self.emit_const_into(cp, COS_C[0]);
        for &cb in &COS_C[1..] {
            self.emit_fma213_const(cp, r2, cb)?;
        }
        // r is dead now: use r to hold 1 - 0.5*r2
        self.emit_const_into(r, 1.0_f64.to_bits());
        self.emit_fnmadd231_const(r, r2, 0.5_f64.to_bits())?;
        self.emit_pd_sd("vmulpd", "vmulsd", r2, r2, r2);
        let (cps, r2s, rs) = (self.rn(cp), self.rn(r2), self.rn(r));
        self.emit(&format!("vfmadd213pd {cps}, {r2s}, {rs}"));

        // Quadrant select: for cos(x), q' = q + 1
        if is_cos {
            let (one_i, oit) = self.mat_const(1u64)?;
            let (qms, ois) = (self.rn(qm), self.rn(one_i));
            self.emit(&format!("vpaddq {qms}, {qms}, {ois}"));
            self.free_if(one_i, oit);
        }
        if self.w == W::W512 && !self.is_tail {
            let (one_i, oit) = self.mat_const(1u64)?;
            self.emit_f64_bit("vandpd", r, qm, one_i);
            let k = self.alloc_mask()?;
            let (rs, ois, ds, cps) = (self.rn(r), self.rn(one_i), self.rn(dst), self.rn(cp));
            self.emit(&format!("vpcmpeqq k{k}, {rs}, {ois}"));
            self.emit(&format!("vblendmpd {ds}{{k{k}}}, {ds}, {cps}"));
            self.free_mask(k);
            self.free_if(one_i, oit);
        } else {
            let (rs, qms, ds, cps) = (self.rn(r), self.rn(qm), self.rn(dst), self.rn(cp));
            self.emit(&format!("vpsllq {rs}, {qms}, 63"));
            self.emit(&format!("vblendvpd {ds}, {ds}, {cps}, {rs}"));
        }
        // Sign flip when bit 1 of q' is set: sgn = (qm << 62) & 0x8000_0000_0000_0000
        let (qms, sm_bits) = (self.rn(qm), 0x8000_0000_0000_0000u64);
        self.emit(&format!("vpsllq {qms}, {qms}, 62"));
        let (sm, smt) = self.mat_const(sm_bits)?;
        self.emit_f64_bit("vandpd", qm, qm, sm);
        self.free_if(sm, smt);
        self.emit_f64_bit("vxorpd", dst, dst, qm);

        self.alloc.free(cp);
        self.alloc.free(r2);
        self.alloc.free(r);
        self.alloc.free(qm);
        Ok(())
    }

    /// Evaluate `erf(a)` for `0 <= a <= 1.0` (`<= 5.6e-16` max abs error) into `dst`.
    fn emit_erf_poly_a(&mut self, dst: u8, a: u8) -> Result<(), String> {
        const CA: [u64; 14] = [
            0xbe33d6f3ebfdaa4c, // -4.61928068005823220e-09
            0x3e601df98c7223fd, //  3.00204177567777328e-08
            0xbe77624577caa6dc, // -8.71117133519857694e-08
            0x3e85413a8cea72e1, //  1.58360597930869057e-07
            0xbe956007ec50dc01, // -3.18514122024866169e-07
            0x3ebd8338134d5df0, //  1.75908651308352625e-06
            0xbeef6b867d85e309, // -1.49822334811629938e-05
            0x3f1f9b811297d5c9, //  1.20572808235262040e-04
            0xbf4c02e4f494899e, // -8.54837221741445085e-04
            0x3f7565bcff979ccf, //  5.22397830488970007e-03
            0xbf9b82ce32373e4d, // -2.68661707066811146e-02
            0x3fbce2f21a075c3e, //  1.12837916712451553e-01
            0xbfd812746b037d1c, // -3.76126389031883113e-01
            0x3ff20dd750429b6b, //  1.12837916709551211e+00
        ];
        let a2 = self.alloc.alloc()?;
        self.emit_pd_sd("vmulpd", "vmulsd", a2, a, a);
        self.emit_const_into(dst, CA[0]);
        for &cb in &CA[1..] {
            self.emit_fma213_const(dst, a2, cb)?;
        }
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, a);
        self.alloc.free(a2);
        Ok(())
    }

    /// Evaluate `erfc(a)` for `a >= 1.0` (`<= 1.8e-15` abs, `<= 8.5e-14` rel on `[1.0, 26.5]`, `0.0` beyond) into `dst`.
    fn emit_erfc_poly_b(&mut self, dst: u8, a: u8) -> Result<(), String> {
        const CB: [u64; 16] = [
            0xbf846c6257b990bd, // -9.97235136237183996e-03
            0x3fa27f1cac705bdc, //  3.61260376450258380e-02
            0xbf8dfaf40b94d95a, // -1.46388116869330849e-02
            0xbfc036d8594e6ad6, // -1.26673740011787828e-01
            0x3fd13b23c9228c1e, //  2.69234606190538517e-01
            0xbfce72ab208bdca6, // -2.37874403850331706e-01
            0x3fc100cd395f06f5, //  1.32836964619904713e-01
            0xbfb6b652d802d6fa, // -8.87195374842483508e-02
            0x3f7b79b969f1b7f2, //  6.70788218768157869e-03
            0x3f8b2253419268a2, //  1.32490639100988940e-02
            0x3fb151799780976e, //  6.76494593504608221e-02
            0x3fbf1facb30141bc, //  1.21577066137667111e-01
            0x3fc5f478a2b1b708, //  1.71523169937636277e-01
            0x3fca9354e5366846, //  2.07621204300098394e-01
            0x3fcce2f2444eecdd, //  2.25675853112853014e-01
            0x3fcce2f2195a75f1, //  2.25675833110400542e-01
        ];
        // t = 1.0 / (1.0 + 0.4 * a)
        let t = self.alloc.alloc()?;
        self.emit_const_into(t, 0.4_f64.to_bits());
        self.emit_fma213_const(t, a, 1.0_f64.to_bits())?;
        let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
        self.emit_pd_sd("vdivpd", "vdivsd", t, one, t);
        self.free_if(one, ot);

        self.emit_const_into(dst, CB[0]);
        for &cb in &CB[1..] {
            self.emit_fma213_const(dst, t, cb)?;
        }
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, t);
        // Reuse `t` for exp(-a^2)
        self.emit_pd_sd("vmulpd", "vmulsd", t, a, a);
        let (sm, smt) = self.mat_const(0x8000_0000_0000_0000)?;
        self.emit_f64_bit("vxorpd", t, t, sm);
        self.free_if(sm, smt);
        self.emit_exp_f64(t, t, false)?;
        self.emit_pd_sd("vmulpd", "vmulsd", dst, dst, t);
        self.alloc.free(t);
        Ok(())
    }

    fn eval_call(&mut self, name: &str, args: &[Expr]) -> Result<(u8, bool), String> {
        match name {
            "min" | "max" if args.len() == 2 => {
                let (ra, ta) = self.eval(&args[0])?;
                let (rb, tb) = self.eval(&args[1])?;
                let dst = if ta && !self.fp_exact {
                    ra
                } else if tb && !self.fp_exact {
                    rb
                } else {
                    self.alloc.alloc()?
                };
                let (d, a, b) = (self.rn(dst), self.rn(ra), self.rn(rb));
                let mnem = match (name, self.is_tail) {
                    ("min", false) => "vminpd",
                    ("max", false) => "vmaxpd",
                    ("min", true) => "vminsd",
                    _ => "vmaxsd",
                };
                self.emit(&format!("{mnem} {d}, {a}, {b}"));
                if self.fp_exact {
                    // IEEE/NumPy NaN propagation: vminpd/vmaxpd already returns `b` when `b` is NaN;
                    // if `a` is NaN (`a != a`), select `a` so NaN is never swallowed.
                    self.emit_select_cmp_f64(BinOp::Ne, ra, ra, ra, dst, dst)?;
                }
                if ta && dst != ra { self.alloc.free(ra); }
                if tb && dst != rb { self.alloc.free(rb); }
                Ok((dst, true))
            }
            "clamp" if args.len() == 3 => {
                let (rx, tx) = self.eval(&args[0])?;
                let (rlo, tlo) = self.eval(&args[1])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x, lo) = (self.rn(dst), self.rn(rx), self.rn(rlo));
                if self.fp_exact {
                    // Place `x` in operand 2 so x=NaN propagates cleanly, then also propagate NaN in `lo`/`hi`.
                    self.emit(&format!("{} {d}, {lo}, {x}", if self.is_tail { "vmaxsd" } else { "vmaxpd" }));
                    self.emit_select_cmp_f64(BinOp::Ne, rlo, rlo, rlo, dst, dst)?;
                    self.free_if(rlo, tlo);
                    let (rhi, thi) = self.eval(&args[2])?;
                    let hi = self.rn(rhi);
                    self.emit(&format!("{} {d}, {hi}, {d}", if self.is_tail { "vminsd" } else { "vminpd" }));
                    self.emit_select_cmp_f64(BinOp::Ne, rhi, rhi, rhi, dst, dst)?;
                    self.free_if(rhi, thi);
                } else {
                    self.emit(&format!("{} {d}, {x}, {lo}", if self.is_tail { "vmaxsd" } else { "vmaxpd" }));
                    self.free_if(rlo, tlo);
                    let (rhi, thi) = self.eval(&args[2])?;
                    let hi = self.rn(rhi);
                    self.emit(&format!("{} {d}, {d}, {hi}", if self.is_tail { "vminsd" } else { "vminpd" }));
                    self.free_if(rhi, thi);
                }
                Ok((dst, true))
            }
            "sqrt" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x) = (self.rn(dst), self.rn(rx));
                if self.is_tail {
                    self.emit(&format!("vsqrtsd {d}, {x}, {x}"));
                } else {
                    self.emit(&format!("vsqrtpd {d}, {x}"));
                }
                Ok((dst, true))
            }
            "abs" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let (m, mt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                if self.w == W::W512 {
                    self.used_avx512dq = true;
                }
                let (d, x, mr) = (self.rn(dst), self.rn(rx), self.rn(m));
                self.emit(&format!("vandpd {d}, {x}, {mr}"));
                self.free_if(m, mt);
                Ok((dst, true))
            }
            "fma" if args.len() == 3 => self.eval_fma(&args[0], &args[1], &args[2], 0),
            "lerp" if args.len() == 3 => {
                let (ra, ta) = self.eval(&args[0])?;
                let (rb, tb) = self.eval(&args[1])?;
                let diff = if tb { rb } else { self.alloc.alloc()? };
                let (df, ar, br) = (self.rn(diff), self.rn(ra), self.rn(rb));
                self.emit(&format!("{} {df}, {br}, {ar}", if self.is_tail { "vsubsd" } else { "vsubpd" }));
                let (rt, tt) = self.eval(&args[2])?;
                let tr = self.rn(rt);
                if self.fp_exact {
                    self.emit(&format!("{} {df}, {df}, {tr}", if self.is_tail { "vmulsd" } else { "vmulpd" }));
                    self.emit(&format!("{} {df}, {df}, {ar}", if self.is_tail { "vaddsd" } else { "vaddpd" }));
                    self.free_if(rt, tt);
                    self.free_if(ra, ta);
                    Ok((diff, true))
                } else if self.is_tail {
                    let dst = if ta { ra } else { self.alloc.alloc()? };
                    if dst != ra {
                        self.emit(&format!("vmovupd xmm{dst}, xmm{ra}"));
                    }
                    self.emit(&format!("vfmadd231sd xmm{dst}, {df}, {tr}"));
                    self.free_if(rt, tt);
                    self.alloc.free(diff);
                    Ok((dst, true))
                } else {
                    self.emit(&format!("vfmadd213pd {df}, {tr}, {ar}"));
                    self.free_if(rt, tt);
                    self.free_if(ra, ta);
                    Ok((diff, true))
                }
            }
            "copysign" if args.len() == 2 => {
                let (rx, tx) = self.eval(&args[0])?;
                let (ry, ty) = self.eval(&args[1])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let sy = if ty { ry } else { self.alloc.alloc()? };
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", dst, rx, am);
                self.free_if(am, amt);
                let (sm, smt) = self.mat_const(0x8000_0000_0000_0000)?;
                self.emit_f64_bit("vandpd", sy, ry, sm);
                self.free_if(sm, smt);
                self.emit_f64_bit("vorpd", dst, dst, sy);
                self.alloc.free(sy);
                Ok((dst, true))
            }
            "round" | "floor" | "ceil" | "trunc" if args.len() == 1 => {
                // 1-cycle hardware IEEE-754 f64 rounding (`vrndscalepd` AVX-512, `vroundpd` AVX2, `vroundsd` tail):
                // 0-ULP exact on -0.0, +/-2.5, +/-3.5, |x|>=2^52, +/-Inf, NaN with zero constants!
                let imm: u8 = match name {
                    "round" => 0x08,
                    "floor" => 0x09,
                    "ceil" => 0x0A,
                    "trunc" => 0x0B,
                    _ => unreachable!(),
                };
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x) = (self.rn(dst), self.rn(rx));
                if self.is_tail {
                    self.emit(&format!("vroundsd {d}, {x}, {x}, {imm}"));
                } else if self.w == W::W512 {
                    self.emit(&format!("vrndscalepd {d}, {x}, {imm}"));
                } else {
                    self.emit(&format!("vroundpd {d}, {x}, {imm}"));
                }
                Ok((dst, true))
            }
            "rcp" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_pd_sd("vdivpd", "vdivsd", dst, one, rx);
                self.free_if(one, ot);
                Ok((dst, true))
            }
            "rsqrt" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x) = (self.rn(dst), self.rn(rx));
                if self.is_tail {
                    self.emit(&format!("vsqrtsd {d}, {x}, {x}"));
                } else {
                    self.emit(&format!("vsqrtpd {d}, {x}"));
                }
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_pd_sd("vdivpd", "vdivsd", dst, one, dst);
                self.free_if(one, ot);
                Ok((dst, true))
            }
            "exp" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                self.emit_exp_f64(dst, rx, false)?;
                Ok((dst, true))
            }
            "exp2" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                self.emit_exp_f64(dst, rx, true)?;
                Ok((dst, true))
            }
            "log" | "ln" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = self.alloc.alloc()?;
                self.emit_log_f64(dst, rx, false)?;
                self.free_if(rx, tx);
                Ok((dst, true))
            }
            "log2" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = self.alloc.alloc()?;
                self.emit_log_f64(dst, rx, true)?;
                self.free_if(rx, tx);
                Ok((dst, true))
            }
            "sin" | "cos" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                self.emit_trig_f64(dst, rx, name == "cos")?;
                Ok((dst, true))
            }
            "pow" if args.len() == 2 => {
                let const_exp: Option<f64> = match &args[1] {
                    Expr::FloatLit(c) => Some(*c),
                    Expr::Unary { op: UnOp::Neg, expr } => match expr.as_ref() {
                        Expr::FloatLit(c) => Some(-*c),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(c) = const_exp {
                    if c == 0.0 {
                        let dst = self.alloc.alloc()?;
                        self.emit_const_into(dst, 1.0_f64.to_bits());
                        return Ok((dst, true));
                    } else if c == 1.0 {
                        return self.eval(&args[0]);
                    } else if c == 0.5 {
                        return self.eval_call("sqrt", &args[0..1]);
                    } else if c == -0.5 {
                        return self.eval_call("rsqrt", &args[0..1]);
                    } else if c == -1.0 {
                        return self.eval_call("rcp", &args[0..1]);
                    } else if c.fract() == 0.0 && c >= -8.0 && c <= 8.0 {
                        // Exact integer power via repeated squaring (works cleanly for negative bases!)
                        let exp_n = c.abs() as u32;
                        let (rx, tx) = self.eval(&args[0])?;
                        let base = if tx { rx } else {
                            let b = self.alloc.alloc()?;
                            let (bs, xs) = (self.rn(b), self.rn(rx));
                            self.emit(&format!("vmovupd {bs}, {xs}"));
                            b
                        };
                        let acc = self.alloc.alloc()?;
                        let mut acc_init = false;
                        let mut n = exp_n;
                        while n > 0 {
                            if (n & 1) != 0 {
                                if !acc_init {
                                    let (as_, bs) = (self.rn(acc), self.rn(base));
                                    self.emit(&format!("vmovupd {as_}, {bs}"));
                                    acc_init = true;
                                } else {
                                    self.emit_pd_sd("vmulpd", "vmulsd", acc, acc, base);
                                }
                            }
                            n >>= 1;
                            if n > 0 {
                                self.emit_pd_sd("vmulpd", "vmulsd", base, base, base);
                            }
                        }
                        self.alloc.free(base);
                        if c < 0.0 {
                            let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                            let dst = self.alloc.alloc()?;
                            self.emit_pd_sd("vdivpd", "vdivsd", dst, one, acc);
                            self.free_if(one, ot);
                            self.alloc.free(acc);
                            return Ok((dst, true));
                        }
                        return Ok((acc, true));
                    }
                }
                let (rx, tx) = self.eval(&args[0])?;
                let l2x = self.alloc.alloc()?;
                self.emit_log_f64(l2x, rx, true)?;
                let (ry, ty) = self.eval(&args[1])?;
                self.emit_pd_sd("vmulpd", "vmulsd", l2x, l2x, ry);
                self.emit_exp_f64(l2x, l2x, true)?;
                // IEEE-754 edge cases: pow(1.0, y) = 1.0 and pow(x, 0.0) = 1.0 (even for x=0/NaN/Inf!)
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_select_cmp_f64(BinOp::Eq, rx, one, one, l2x, l2x)?;
                let (zr, zt) = self.mat_const(0u64)?;
                self.emit_select_cmp_f64(BinOp::Eq, ry, zr, one, l2x, l2x)?;
                self.free_if(zr, zt);
                self.free_if(one, ot);
                self.free_if(ry, ty);
                self.free_if(rx, tx);
                Ok((l2x, true))
            }
            "sigmoid" if args.len() == 1 => {
                // Overflow-free f64 sigmoid: e = exp(-|x|), p = 1/(1+e), select(x >= 0, p, e*p)
                let (rx, tx) = self.eval(&args[0])?;
                let e = self.alloc.alloc()?;
                let p = self.alloc.alloc()?;
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", e, rx, am);
                self.free_if(am, amt);
                let (sm, smt) = self.mat_const(0x8000_0000_0000_0000)?;
                self.emit_f64_bit("vxorpd", e, e, sm);
                self.free_if(sm, smt);
                self.emit_exp_f64(e, e, false)?;
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_pd_sd("vaddpd", "vaddsd", p, e, one);
                self.emit_pd_sd("vdivpd", "vdivsd", p, one, p);
                self.free_if(one, ot);
                self.emit_pd_sd("vmulpd", "vmulsd", e, e, p);
                let (zr, zt) = self.mat_const(0u64)?;
                self.emit_select_cmp_f64(BinOp::Ge, rx, zr, p, e, p)?;
                self.free_if(zr, zt);
                self.alloc.free(e);
                self.free_if(rx, tx);
                Ok((p, true))
            }
            "tanh" if args.len() == 1 => {
                // Cancellation-free f64 tanh (< 1e-15 across all f64):
                // |x| < 0.05 -> odd Taylor polynomial; |x| >= 0.05 -> copysign((1-e)/(1+e), x), e = exp(-2|x|)
                let (rx, tx) = self.eval(&args[0])?;
                let a = self.alloc.alloc()?;
                let e = self.alloc.alloc()?;
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", a, rx, am);
                self.free_if(am, amt);
                self.emit_bin_const("vmulpd", "vmulsd", e, a, (-2.0_f64).to_bits())?;
                self.emit_exp_f64(e, e, false)?;
                let den = self.alloc.alloc()?;
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_pd_sd("vaddpd", "vaddsd", den, one, e);
                self.emit_pd_sd("vsubpd", "vsubsd", e, one, e);
                self.free_if(one, ot);
                self.emit_pd_sd("vdivpd", "vdivsd", e, e, den);
                // Small-|x| odd polynomial in `den` using `x2` (reusing `den` after division)
                let x2 = self.alloc.alloc()?;
                self.emit_pd_sd("vmulpd", "vmulsd", x2, a, a);
                self.emit_const_into(den, (-1382.0_f64 / 155925.0).to_bits());
                self.emit_fma213_const(den, x2, (62.0_f64 / 2835.0).to_bits())?;
                self.emit_fma213_const(den, x2, (-17.0_f64 / 315.0).to_bits())?;
                self.emit_fma213_const(den, x2, (2.0_f64 / 15.0).to_bits())?;
                self.emit_fma213_const(den, x2, (-1.0_f64 / 3.0).to_bits())?;
                self.emit_fma213_const(den, x2, 1.0_f64.to_bits())?;
                self.emit_pd_sd("vmulpd", "vmulsd", den, den, a);
                self.alloc.free(x2);
                let (thr, thrt) = self.mat_const(0.05_f64.to_bits())?;
                self.emit_select_cmp_f64(BinOp::Lt, a, thr, den, e, e)?;
                self.free_if(thr, thrt);
                self.alloc.free(den);
                // Restore sign of rx
                let (sm, smt) = self.mat_const(0x8000_0000_0000_0000)?;
                self.emit_f64_bit("vandpd", a, rx, sm);
                self.free_if(sm, smt);
                self.emit_f64_bit("vorpd", e, e, a);
                self.alloc.free(a);
                self.free_if(rx, tx);
                Ok((e, true))
            }
            "norm_pdf" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                self.emit_pd_sd("vmulpd", "vmulsd", dst, rx, rx);
                self.emit_bin_const("vmulpd", "vmulsd", dst, dst, (-0.5_f64).to_bits())?;
                self.emit_exp_f64(dst, dst, false)?;
                self.emit_bin_const("vmulpd", "vmulsd", dst, dst, 0.3989422804014327_f64.to_bits())?;
                Ok((dst, true))
            }
            "erf" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let a = self.alloc.alloc()?;
                let ra = self.alloc.alloc()?;
                let rb = self.alloc.alloc()?;
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", a, rx, am);
                self.free_if(am, amt);
                self.emit_erf_poly_a(ra, a)?;
                self.emit_erfc_poly_b(rb, a)?;
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_pd_sd("vsubpd", "vsubsd", rb, one, rb);
                self.emit_select_cmp_f64(BinOp::Le, a, one, ra, rb, ra)?;
                self.free_if(one, ot);
                self.alloc.free(rb);
                let (sm, smt) = self.mat_const(0x8000_0000_0000_0000)?;
                self.emit_f64_bit("vandpd", a, rx, sm);
                self.free_if(sm, smt);
                self.emit_f64_bit("vorpd", ra, ra, a);
                self.alloc.free(a);
                self.free_if(rx, tx);
                Ok((ra, true))
            }
            "norm_cdf" if args.len() == 1 => {
                // High-precision f64 norm_cdf with zero negative-tail cancellation down to x = -37!
                let (rx, tx) = self.eval(&args[0])?;
                let z = self.alloc.alloc()?;
                let ra = self.alloc.alloc()?;
                let rb = self.alloc.alloc()?;
                let (am, amt) = self.mat_const(0x7fff_ffff_ffff_ffff)?;
                self.emit_f64_bit("vandpd", z, rx, am);
                self.free_if(am, amt);
                self.emit_bin_const("vmulpd", "vmulsd", z, z, std::f64::consts::FRAC_1_SQRT_2.to_bits())?;
                // Piece A (z <= 1.0): half_erfc = 0.5 - 0.5 * erf(z)
                self.emit_erf_poly_a(ra, z)?;
                self.emit_bin_const("vmulpd", "vmulsd", ra, ra, (-0.5_f64).to_bits())?;
                self.emit_bin_const("vaddpd", "vaddsd", ra, ra, 0.5_f64.to_bits())?;
                // Piece B (z > 1.0): half_erfc = 0.5 * erfc(z)
                self.emit_erfc_poly_b(rb, z)?;
                self.emit_bin_const("vmulpd", "vmulsd", rb, rb, 0.5_f64.to_bits())?;
                // Select half_erfc into ra
                let (one, ot) = self.mat_const(1.0_f64.to_bits())?;
                self.emit_select_cmp_f64(BinOp::Le, z, one, ra, rb, ra)?;
                // Positive x -> 1.0 - half_erfc; negative x -> half_erfc
                self.emit_pd_sd("vsubpd", "vsubsd", rb, one, ra);
                self.free_if(one, ot);
                let (zr, zt) = self.mat_const(0u64)?;
                self.emit_select_cmp_f64(BinOp::Ge, rx, zr, rb, ra, ra)?;
                self.free_if(zr, zt);
                self.alloc.free(rb);
                self.alloc.free(z);
                self.free_if(rx, tx);
                Ok((ra, true))
            }
            "to_f64" if args.len() == 1 => self.eval(&args[0]),
            "to_f32" if args.len() == 1 => {
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                if self.is_tail {
                    self.emit(&format!("vcvtsd2ss xmm{dst}, xmm{rx}, xmm{rx}"));
                    self.emit(&format!("vcvtss2sd xmm{dst}, xmm{dst}, xmm{dst}"));
                } else {
                    let t = self.alloc.alloc_low()?;
                    let (d, x) = (self.rn(dst), self.rn(rx));
                    if self.w == W::W512 {
                        self.emit(&format!("vcvtpd2ps ymm{t}, {x}"));
                        self.emit(&format!("vcvtps2pd {d}, ymm{t}"));
                    } else {
                        self.emit(&format!("vcvtpd2ps xmm{t}, {x}"));
                        self.emit(&format!("vcvtps2pd {d}, xmm{t}"));
                    }
                    self.alloc.free(t);
                }
                Ok((dst, true))
            }
            "to_i32" | "to_u32" if args.len() == 1 => self.eval_call("trunc", args),
            "to_u8" if args.len() == 1 => {
                // Saturating f64 -> u8 value in [0.0, 255.0] (NaN/negatives -> 0.0, >255/+Inf -> 255.0), truncated.
                let (rx, tx) = self.eval(&args[0])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (zr, zt) = self.mat_const(0u64)?;
                let (c255, ct) = self.mat_const(255.0_f64.to_bits())?;
                self.emit_pd_sd("vmaxpd", "vmaxsd", dst, rx, zr);
                self.emit_pd_sd("vminpd", "vminsd", dst, dst, c255);
                self.free_if(c255, ct);
                self.free_if(zr, zt);
                let d = self.rn(dst);
                if self.is_tail {
                    self.emit(&format!("vroundsd {d}, {d}, {d}, 11"));
                } else if self.w == W::W512 {
                    self.emit(&format!("vrndscalepd {d}, {d}, 11"));
                } else {
                    self.emit(&format!("vroundpd {d}, {d}, 11"));
                }
                Ok((dst, true))
            }
            "isnan" | "isinf" if args.len() == 1 => {
                let call_expr = Expr::Call {
                    name: name.to_string(),
                    args: args.to_vec(),
                };
                self.eval_bool_as_f64(&call_expr)
            }
            "select" if args.len() == 3 => {
                if !self.expr_is_bool(&args[0]) {
                    return Err("`select(cond, t, f)` in f64 kernel requires a boolean condition".into());
                }
                let (rt, tt) = self.eval(&args[1])?;
                let (rf, tf) = self.eval(&args[2])?;
                let dst = self.alloc.alloc()?;
                self.emit_select_bool(&args[0], rt, rf, dst)?;
                self.free_if(rf, tf);
                self.free_if(rt, tt);
                Ok((dst, true))
            }
            _ => Err(format!("unsupported builtin `{name}` in f64 kernel (supported: min, max, clamp, sqrt, rcp, rsqrt, abs, floor, ceil, round, trunc, copysign, isnan, isinf, fma, lerp, select, exp, exp2, log, ln, log2, pow, sin, cos, tanh, sigmoid, erf, norm_cdf, norm_pdf, to_f32, to_f64, to_i32, to_u32, to_u8)")),
        }
    }
    fn emit_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let outer_protected: BTreeSet<String> = self.vars.keys().cloned().collect();
        let last_uses = crate::codegen::compute_last_uses(stmts);
        let mut local_vars: Vec<String> = Vec::new();
        for (si, st) in stmts.iter().enumerate() {
            if self.out_overflow {
                return Err(format!(
                    "generated u8 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
                ));
            }
            self.stealable_vars.clear();
            let mut read_counts: BTreeMap<String, usize> = BTreeMap::new();
            crate::codegen::count_stmt_var_reads(st, &mut read_counts);
            let assign_target = match st {
                Stmt::Assign { name, .. } => Some(name.as_str()),
                _ => None,
            };
            for vname in &local_vars {
                if outer_protected.contains(vname) || assign_target == Some(vname.as_str()) {
                    continue;
                }
                if last_uses.get(vname) == Some(&si) && read_counts.get(vname) == Some(&1) {
                    self.stealable_vars.insert(vname.clone());
                }
            }
            if self.out_overflow {
                return Err(format!(
                    "generated f64 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
                ));
            }
            match st {
                Stmt::Let { name, mutable, expr } => {
                    if self.vars.contains_key(name)
                        || self.scalar_regs.contains_key(name)
                        || self.spill_scalars.contains_key(name)
                        || self.arrays.contains_key(name)
                    {
                        return Err(format!("duplicate variable name `{name}` in f64 kernel"));
                    }
                    let is_bool = self.expr_is_bool(expr);
                    let (r, is_tmp) = if is_bool {
                        self.eval_bool_vec(expr)?
                    } else {
                        self.eval(expr)?
                    };
                    let dst = if is_tmp {
                        r
                    } else {
                        let nr = self.alloc.alloc()?;
                        let (d, s) = (self.rn(nr), self.rn(r));
                        self.emit(&format!("vmovupd {d}, {s}"));
                        nr
                    };
                    self.vars.insert(name.clone(), dst);
                    if *mutable {
                        self.mut_vars.insert(name.clone());
                    }
                    if is_bool {
                        self.bool_vars.insert(name.clone());
                    }
                    local_vars.push(name.clone());
                }
                Stmt::Assign { name, expr } => {
                    if !self.mut_vars.contains(name) {
                        return Err(format!("cannot assign to immutable variable `{name}`"));
                    }
                    let dst = self.vars[name];
                    let target_is_bool = self.bool_vars.contains(name) && self.expr_is_bool(expr);
                    // Evaluate RHS BEFORE mutating `self.bool_vars` so self-referential assignments
                    // (`b = select(b, 1.0, 0.0)`) observe the variable's pre-assignment bool state!
                    // Also refuse in-place ops when `name` is currently a raw bool mask (`qNaN` on AVX2/tail!).
                    if target_is_bool || self.bool_vars.contains(name) || !self.try_emit_inplace_assign(name, dst, expr)? {
                        let (r, is_tmp) = if target_is_bool {
                            self.eval_bool_vec(expr)?
                        } else {
                            self.eval(expr)?
                        };
                        if r != dst {
                            let (d, s) = (self.rn(dst), self.rn(r));
                            self.emit(&format!("vmovupd {d}, {s}"));
                            self.free_if(r, is_tmp);
                        }
                    }
                    if !target_is_bool {
                        self.bool_vars.remove(name);
                    }
                }
                Stmt::Store { array, index, offset, expr } => {
                    if index != self.outer_var {
                        return Err(format!("f64 store expects outer index `{}`", self.outer_var));
                    }
                    if *offset > MAX_TYPED_INDEX_OFFSET {
                        return Err(format!("f64 store offset {offset} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
                    }
                    let info = self.arrays.get(array).ok_or_else(|| format!("unknown array `{array}` in f64 kernel"))?;
                    if !info.mutable {
                        return Err(format!("cannot write to read-only array `{array}`"));
                    }
                    let elem_ty = info.elem_ty;
                    let (val, val_tmp) = self.eval(expr)?;
                    let base = self.load_arr_base(array)?;
                    match elem_ty {
                        ElemTy::F64 => {
                            let disp = offset
                                .checked_add(self.extra_offset)
                                .and_then(|v| v.checked_mul(8))
                                .ok_or_else(|| "f64 store displacement overflow".to_string())?;
                            if self.is_tail {
                                self.emit(&format!("vmovsd [{base} + idx*8 + {disp}], xmm{val}"));
                            } else {
                                let v = self.rn(val);
                                let req_align = if self.w == W::W512 { 64 } else { 32 };
                                if self.streaming && *offset == 0 && disp % req_align == 0 {
                                    self.emit(&format!("vmovntpd [{base} + idx*8 + {disp}], {v}"));
                                    self.emitted_nt_store = true;
                                } else {
                                    self.emit(&format!("vmovupd [{base} + idx*8 + {disp}], {v}"));
                                }
                            }
                        }
                        ElemTy::F32 => {
                            let disp = offset
                                .checked_add(self.extra_offset)
                                .and_then(|v| v.checked_mul(4))
                                .ok_or_else(|| "f32 store displacement overflow".to_string())?;
                            let t = self.alloc.alloc_low()?;
                            if self.is_tail {
                                self.emit(&format!("vcvtsd2ss xmm{t}, xmm{val}, xmm{val}"));
                                self.emit(&format!("vmovss [{base} + idx*4 + {disp}], xmm{t}"));
                            } else if self.w == W::W512 {
                                self.emit(&format!("vcvtpd2ps ymm{t}, zmm{val}"));
                                if self.streaming && *offset == 0 && disp % 32 == 0 {
                                    self.emit(&format!("vmovntps [{base} + idx*4 + {disp}], ymm{t}"));
                                    self.emitted_nt_store = true;
                                } else {
                                    self.emit(&format!("vmovups [{base} + idx*4 + {disp}], ymm{t}"));
                                }
                            } else {
                                self.emit(&format!("vcvtpd2ps xmm{t}, ymm{val}"));
                                if self.streaming && *offset == 0 && disp % 16 == 0 {
                                    self.emit(&format!("vmovntps [{base} + idx*4 + {disp}], xmm{t}"));
                                    self.emitted_nt_store = true;
                                } else {
                                    self.emit(&format!("vmovups [{base} + idx*4 + {disp}], xmm{t}"));
                                }
                            }
                            self.alloc.free(t);
                        }
                        ElemTy::U32 => {
                            // Full signed i32 + unsigned u32 range conversion from f64 with saturation
                            // on out-of-range (`>= 2^32` / `+Inf` -> `u32::MAX`, `<= -2^31` / `-Inf` -> `-2^31`, `NaN` -> `0`):
                            let disp = offset
                                .checked_add(self.extra_offset)
                                .and_then(|v| v.checked_mul(4))
                                .ok_or_else(|| "u32 store displacement overflow".to_string())?;
                            let adj = self.alloc.alloc()?;
                            let mneg0 = self.alloc.alloc()?;
                            let t = self.alloc.alloc_low()?;
                            let (clo, clt) = self.mat_const((-2_147_483_648.0_f64).to_bits())?;
                            let (chi, cht) = self.mat_const(4_294_967_295.0_f64.to_bits())?;
                            self.emit_pd_sd("vmaxpd", "vmaxsd", adj, val, clo);
                            self.emit_pd_sd("vminpd", "vminsd", adj, adj, chi);
                            self.free_if(chi, cht);
                            self.free_if(clo, clt);
                            let (zr, zt) = self.mat_const(0u64)?;
                            // NaN -> 0.0 so NaN never wraps unpredictably
                            self.emit_select_cmp_f64(BinOp::Ne, val, val, zr, adj, adj)?;
                            let (c2p31, ct) = self.mat_const(2_147_483_648.0_f64.to_bits())?;
                            let (neg0, nt) = self.mat_const(0x8000_0000_0000_0000)?;
                            let shifted = self.alloc.alloc()?;
                            self.emit_pd_sd("vsubpd", "vsubsd", shifted, adj, c2p31);
                            self.emit_select_cmp_f64(BinOp::Ge, adj, c2p31, neg0, zr, mneg0)?;
                            self.emit_select_cmp_f64(BinOp::Ge, adj, c2p31, shifted, adj, adj)?;
                            self.alloc.free(shifted);
                            self.free_if(neg0, nt);
                            self.free_if(c2p31, ct);
                            self.free_if(zr, zt);
                            let t2 = self.alloc.alloc_low()?;
                            if self.is_tail {
                                self.emit(&format!("vcvttpd2dq xmm{t}, xmm{adj}"));
                                self.emit(&format!("vcvtpd2ps xmm{t2}, xmm{mneg0}"));
                                self.emit(&format!("vxorps xmm{t}, xmm{t}, xmm{t2}"));
                                self.emit(&format!("vmovss [{base} + idx*4 + {disp}], xmm{t}"));
                            } else if self.w == W::W512 {
                                self.emit(&format!("vcvttpd2dq ymm{t}, zmm{adj}"));
                                self.emit(&format!("vcvtpd2ps ymm{t2}, zmm{mneg0}"));
                                self.emit(&format!("vxorps ymm{t}, ymm{t}, ymm{t2}"));
                                if self.streaming && *offset == 0 && disp % 32 == 0 {
                                    self.emit(&format!("vmovntdq [{base} + idx*4 + {disp}], ymm{t}"));
                                    self.emitted_nt_store = true;
                                } else {
                                    self.emit(&format!("vmovdqu [{base} + idx*4 + {disp}], ymm{t}"));
                                }
                            } else {
                                self.emit(&format!("vcvttpd2dq xmm{t}, ymm{adj}"));
                                self.emit(&format!("vcvtpd2ps xmm{t2}, ymm{mneg0}"));
                                self.emit(&format!("vxorps xmm{t}, xmm{t}, xmm{t2}"));
                                if self.streaming && *offset == 0 && disp % 16 == 0 {
                                    self.emit(&format!("vmovntdq [{base} + idx*4 + {disp}], xmm{t}"));
                                    self.emitted_nt_store = true;
                                } else {
                                    self.emit(&format!("vmovdqu [{base} + idx*4 + {disp}], xmm{t}"));
                                }
                            }
                            self.alloc.free(t2);
                            self.alloc.free(t);
                            self.alloc.free(mneg0);
                            self.alloc.free(adj);
                        }
                        ElemTy::U8 => {
                            let disp = offset
                                .checked_add(self.extra_offset)
                                .ok_or_else(|| "u8 store displacement overflow".to_string())?;
                            let cl = self.alloc.alloc()?;
                            let t = self.alloc.alloc_low()?;
                            let (zr, zt) = self.mat_const(0u64)?;
                            let (c255, ct) = self.mat_const(255.0_f64.to_bits())?;
                            self.emit_pd_sd("vmaxpd", "vmaxsd", cl, val, zr);
                            self.emit_pd_sd("vminpd", "vminsd", cl, cl, c255);
                            self.free_if(c255, ct);
                            self.free_if(zr, zt);
                            let val_gpr = if base == "nxt" { "tmp0" } else { "nxt" };
                            if self.is_tail {
                                self.emit(&format!("vcvttpd2dq xmm{t}, xmm{cl}"));
                                self.emit(&format!("vmovq {val_gpr}, xmm{t}"));
                                self.emit(&format!("st8 [{base} + idx + {disp}], {val_gpr}"));
                            } else if self.w == W::W512 {
                                self.emit(&format!("vcvttpd2dq ymm{t}, zmm{cl}"));
                                self.emit(&format!("vpmovusdb [{base} + idx + {disp}], ymm{t}"));
                                self.used_avx512vl = true;
                            } else {
                                let (pm, pmt) = self.mat_const(0x8080_8080_0c08_0400)?;
                                self.emit(&format!("vcvttpd2dq xmm{t}, ymm{cl}"));
                                self.emit(&format!("vpshufb xmm{t}, xmm{t}, xmm{pm}"));
                                self.free_if(pm, pmt);
                                self.emit(&format!("vmovq {val_gpr}, xmm{t}"));
                                self.emit(&format!("st32 [{base} + idx + {disp}], {val_gpr}"));
                            }
                            self.alloc.free(t);
                            self.alloc.free(cl);
                        }
                    }
                    self.free_if(val, val_tmp);
                }
                _ => return Err("f64 kernel currently supports single-loop elementwise/stencil bodies".into()),
            }
            self.stealable_vars.clear();
            let mut to_remove = Vec::new();
            for vname in &local_vars {
                if outer_protected.contains(vname) {
                    continue;
                }
                let last = last_uses.get(vname).copied().unwrap_or(0);
                if last <= si {
                    to_remove.push(vname.clone());
                }
            }
            for vname in to_remove {
                if let Some(reg) = self.vars.remove(&vname) {
                    self.alloc.free(reg);
                }
                self.mut_vars.remove(&vname);
                self.bool_vars.remove(&vname);
                local_vars.retain(|x| x != &vname);
            }
        }
        for name in local_vars {
            if !outer_protected.contains(&name) {
                if let Some(r) = self.vars.remove(&name) {
                    self.alloc.free(r);
                }
                self.mut_vars.remove(&name);
                self.bool_vars.remove(&name);
            }
        }
        Ok(())
    }

    fn try_emit_inplace_assign(&mut self, name: &str, dst: u8, expr: &Expr) -> Result<bool, String> {
        let d = self.rn(dst);
        match expr {
            Expr::Binary { op: BinOp::Add, lhs, rhs } => {
                let other = if matches!(lhs.as_ref(), Expr::Var(v) if v == name) {
                    Some(rhs.as_ref())
                } else if matches!(rhs.as_ref(), Expr::Var(v) if v == name) {
                    Some(lhs.as_ref())
                } else {
                    None
                };
                if let Some(o) = other {
                    if !self.fp_exact {
                        if let Expr::Binary { op: BinOp::Mul, lhs: a, rhs: b } = o {
                            let (ra, ta) = self.eval(a)?;
                            let (rb, tb) = self.eval(b)?;
                            let (sa, sb) = (self.rn(ra), self.rn(rb));
                            let mnem = if self.is_tail { "vfmadd231sd" } else { "vfmadd231pd" };
                            self.emit(&format!("{mnem} {d}, {sa}, {sb}"));
                            self.free_if(rb, tb);
                            self.free_if(ra, ta);
                            return Ok(true);
                        }
                    }
                    let (ro, to) = self.eval(o)?;
                    let sr = self.rn(ro);
                    let mnem = if self.is_tail { "vaddsd" } else { "vaddpd" };
                    self.emit(&format!("{mnem} {d}, {d}, {sr}"));
                    self.free_if(ro, to);
                    return Ok(true);
                }
            }
            Expr::Call { name: cname, args }
                if !self.fp_exact && (cname == "min" || cname == "max") && args.len() == 2 =>
            {
                let other = if matches!(&args[0], Expr::Var(v) if v == name) {
                    Some(&args[1])
                } else if matches!(&args[1], Expr::Var(v) if v == name) {
                    Some(&args[0])
                } else {
                    None
                };
                if let Some(o) = other {
                    let (ro, to) = self.eval(o)?;
                    let sr = self.rn(ro);
                    let mnem = match (cname.as_str(), self.is_tail) {
                        ("min", false) => "vminpd",
                        ("max", false) => "vmaxpd",
                        ("min", true) => "vminsd",
                        _ => "vmaxsd",
                    };
                    self.emit(&format!("{mnem} {d}, {d}, {sr}"));
                    self.free_if(ro, to);
                    return Ok(true);
                }
            }
            _ => {}
        }
        Ok(false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum F64ReduceOp {
    Sum,
    Min,
    Max,
}

fn expr_reads_var_f64(e: &Expr, target: &str) -> bool {
    match e {
        Expr::Var(v) => v == target,
        Expr::Unary { expr, .. } => expr_reads_var_f64(expr, target),
        Expr::Binary { lhs, rhs, .. } => expr_reads_var_f64(lhs, target) || expr_reads_var_f64(rhs, target),
        Expr::Call { args, .. } => args.iter().any(|a| expr_reads_var_f64(a, target)),
        _ => false,
    }
}

fn detect_f64_reduction(body: &[Stmt], var: &str) -> Result<F64ReduceOp, String> {
    let mut found: Option<F64ReduceOp> = None;
    for st in body {
        match st {
            Stmt::Assign { name, expr } if name == var => {
                let (op, other_expr) = match expr {
                    Expr::Binary { op: BinOp::Add, lhs, rhs }
                        if matches!(lhs.as_ref(), Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Sum, rhs.as_ref())
                    }
                    Expr::Binary { op: BinOp::Add, lhs, rhs }
                        if matches!(rhs.as_ref(), Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Sum, lhs.as_ref())
                    }
                    Expr::Call { name: cname, args }
                        if cname == "min"
                            && args.len() == 2
                            && matches!(&args[0], Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Min, &args[1])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "min"
                            && args.len() == 2
                            && matches!(&args[1], Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Min, &args[0])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "max"
                            && args.len() == 2
                            && matches!(&args[0], Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Max, &args[1])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "max"
                            && args.len() == 2
                            && matches!(&args[1], Expr::Var(v) if v == var) =>
                    {
                        (F64ReduceOp::Max, &args[0])
                    }
                    _ => {
                        return Err(format!(
                            "f64 reduction on `{var}` must use `acc = acc + ...`, `min(acc, ...)`, or `max(acc, ...)`"
                        ));
                    }
                };
                if expr_reads_var_f64(other_expr, var) {
                    return Err(format!(
                        "f64 reduction on `{var}` cannot reference `{var}` on both sides (non-associative recurrence)"
                    ));
                }
                if let Some(prev) = found {
                    if prev != op {
                        return Err(format!("conflicting reduction operators on f64 accumulator `{var}`"));
                    }
                } else {
                    found = Some(op);
                }
            }
            Stmt::Let { expr, .. }
            | Stmt::Assign { expr, .. }
            | Stmt::Store { expr, .. }
            | Stmt::Return { expr } => {
                if expr_reads_var_f64(expr, var) {
                    return Err(format!(
                        "f64 reduction accumulator `{var}` cannot be read outside its own reduction update"
                    ));
                }
            }
            Stmt::EmitIf { cond, expr, .. } => {
                if expr_reads_var_f64(cond, var) || expr_reads_var_f64(expr, var) {
                    return Err(format!("f64 reduction accumulator `{var}` cannot be read inside `emit`"));
                }
            }
            Stmt::IfElse { cond, then_body, else_body } => {
                if expr_reads_var_f64(cond, var) {
                    return Err(format!("f64 reduction accumulator `{var}` cannot be read in branch condition"));
                }
                let _ = (then_body, else_body);
                return Err("f64 reduction loop does not support unlowered `if/else` reading accumulator".into());
            }
            _ => {}
        }
    }
    found.ok_or_else(|| format!("f64 kernel returns `{var}` without updating it inside the loop"))
}

fn collect_f64_consts(stmts: &[Stmt], out: &mut BTreeMap<u64, usize>) {
    fn walk(e: &Expr, out: &mut BTreeMap<u64, usize>) {
        match e {
            Expr::FloatLit(v) => *out.entry(v.to_bits()).or_insert(0) += 1,
            Expr::Unary { op: UnOp::Neg, expr } => {
                *out.entry(0x8000_0000_0000_0000).or_insert(0) += 1;
                walk(expr, out);
            }
            Expr::Unary { expr, .. } => walk(expr, out),
            Expr::Binary { lhs, rhs, .. } => {
                walk(lhs, out);
                walk(rhs, out);
            }
            Expr::Call { name, args } => {
                match name.as_str() {
                    "abs" => {
                        *out.entry(0x7fff_ffff_ffff_ffff).or_insert(0) += 1;
                    }
                    "exp" | "exp2" | "sigmoid" | "tanh" | "norm_pdf" => {
                        *out.entry(0x4338_0000_0000_0000).or_insert(0) += 2;
                        *out.entry(1.0_f64.to_bits()).or_insert(0) += 2;
                        *out.entry(2046u64).or_insert(0) += 1;
                        *out.entry(0xfffu64).or_insert(0) += 1;
                        if name != "exp2" {
                            *out.entry(std::f64::consts::LOG2_E.to_bits()).or_insert(0) += 1;
                            *out.entry(0x3fe6_2e42_fee0_0000).or_insert(0) += 1;
                            *out.entry(0x3dea_39ef_3579_3c76).or_insert(0) += 1;
                        }
                    }
                    "log" | "ln" | "log2" | "pow" => {
                        *out.entry(0x4330_0000_0000_0000).or_insert(0) += 1;
                        *out.entry(1.0_f64.to_bits()).or_insert(0) += 2;
                        *out.entry(0x000f_ffff_ffff_ffff).or_insert(0) += 1;
                    }
                    "sin" | "cos" => {
                        *out.entry(0x4338_0000_0000_0000).or_insert(0) += 2;
                        *out.entry(std::f64::consts::FRAC_2_PI.to_bits()).or_insert(0) += 1;
                        *out.entry(0x3ff9_21fb_5440_0000).or_insert(0) += 1;
                        *out.entry(0x3dd0_b461_1a60_0000).or_insert(0) += 1;
                        *out.entry(0x3ba3_198a_2e03_7073).or_insert(0) += 1;
                    }
                    "erf" | "norm_cdf" => {
                        *out.entry(0x7fff_ffff_ffff_ffff).or_insert(0) += 1;
                        *out.entry(1.0_f64.to_bits()).or_insert(0) += 2;
                        *out.entry(0x4338_0000_0000_0000).or_insert(0) += 2;
                    }
                    _ => {}
                }
                for a in args {
                    walk(a, out);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::Store { expr, .. } => walk(expr, out),
            Stmt::For { body, .. } => collect_f64_consts(body, out),
            _ => {}
        }
    }
}

fn max_index_offset_in(stmts: &[Stmt], var: &str) -> u64 {
    fn walk(e: &Expr, var: &str, m: &mut u64) {
        match e {
            Expr::Index { index, offset: IndexOffset::Const(c), .. } if index == var => {
                *m = (*m).max(*c);
            }
            Expr::Unary { expr, .. } => walk(expr, var, m),
            Expr::Binary { lhs, rhs, .. } => {
                walk(lhs, var, m);
                walk(rhs, var, m);
            }
            Expr::Call { args, .. } => {
                for a in args {
                    walk(a, var, m);
                }
            }
            _ => {}
        }
    }
    let mut m = 0u64;
    for s in stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } => walk(expr, var, &mut m),
            Stmt::Store { index, offset, expr, .. } => {
                if index == var {
                    m = m.max(*offset);
                }
                walk(expr, var, &mut m);
            }
            _ => {}
        }
    }
    m
}

pub fn compile_f64_to_kasm(prog: &Program, target: Target) -> Result<String, String> {
    let k = &prog.kernel;
    let mut arr_types: BTreeMap<String, ElemTy> = BTreeMap::new();
    for p in &k.params {
        if let KernelParam::Array { name, elem_ty, .. } = p {
            arr_types.insert(name.clone(), *elem_ty);
        }
    }
    let mut unroll_uid = 0usize;
    let mut unroll_budget = 0usize;
    let mut unroll_nodes = 0usize;
    let unrolled_body = crate::codegen::unroll_const_loops(
        &k.body,
        &mut unroll_uid,
        &mut unroll_budget,
        &mut unroll_nodes,
        1,
    )?;
    let mut if_uid = 0usize;
    let mut if_total = 0usize;
    let lowered_body = crate::codegen::lower_if_else_stmts_f64(&unrolled_body, &arr_types, &mut if_uid, &mut if_total)?;
    if crate::codegen::count_stmt_expr_nodes(&lowered_body) > crate::codegen::MAX_UNROLLED_EXPR_NODES {
        return Err(format!(
            "lowered f64 kernel AST node count exceeds safety limit of {}",
            crate::codegen::MAX_UNROLLED_EXPR_NODES
        ));
    }

    let is_vec_reg_err = |e: &str| e.contains("SIMD") || e.contains("xmm0..15") || e.contains("XMM");
    if target == Target::Avx2 {
        let est_peak = crate::codegen::compute_peak_live_locals(&lowered_body);
        let max_start = 16usize.saturating_sub(est_peak.saturating_add(1));
        for cap in [12usize, 11, 10, 9, 8, 6, 4, 2, 0] {
            if cap > 0 && cap > max_start {
                continue;
            }
            match compile_f64_to_kasm_inner(prog, &lowered_body, target, cap) {
                Ok(kasm) => return Ok(kasm),
                Err(e) if cap > 0 && is_vec_reg_err(&e) => continue,
                Err(e) => return Err(e),
            }
        }
    } else {
        // Adaptive AVX-512 constant hoisting: fill all 16 volatile high ZMMs (`zmm16..=zmm31`, 0 XMM saves!)
        // first, then adaptively spill overflow constants into unused `zmm15..=zmm6` (eliminating
        // 3-uop `vbroadcastsd` Zn4FP1 stalls inside hot `vloop2x` loops).
        for cap in [26usize, 22, 18, 16, 14, 10, 0] {
            match compile_f64_to_kasm_inner(prog, &lowered_body, target, cap) {
                Ok(kasm) => return Ok(kasm),
                Err(e) if cap > 0 && is_vec_reg_err(&e) => continue,
                Err(e) => return Err(e),
            }
        }
    }
    Err("f64 kernel exceeded available SIMD vector registers".into())
}

fn compile_f64_to_kasm_inner(
    prog: &Program,
    lowered_body: &[Stmt],
    target: Target,
    avx2_hoist_cap: usize,
) -> Result<String, String> {
    let k = &prog.kernel;
    let (acc_init, loop_stmt, ret_is_f64): (Option<(String, f64, F64ReduceOp)>, &Stmt, bool) = match k.ret {
        RetType::Void => {
            if lowered_body.len() != 1 {
                return Err("void f64 `.kp` kernel must contain a single top-level `for i in 0..n { ... }` loop".into());
            }
            (None, &lowered_body[0], false)
        }
        RetType::F64 => {
            if lowered_body.len() != 3 {
                return Err("f64 reduction kernel must have `let mut acc = <const>; for i in 0..n { ... }; return acc;`".into());
            }
            let Stmt::Let { name: acc_name, mutable: true, expr: init_expr } = &lowered_body[0] else {
                return Err("f64 reduction kernel must start with `let mut acc = <const>;`".into());
            };
            let init_val = match init_expr {
                Expr::FloatLit(v) => *v,
                Expr::Unary { op: UnOp::Neg, expr } => match expr.as_ref() {
                    Expr::FloatLit(v) => -*v,
                    _ => return Err("f64 reduction initializer must be a numeric constant".into()),
                },
                Expr::U32Lit(v) => *v as f64,
                _ => return Err("f64 reduction initializer must be a numeric constant".into()),
            };
            let Stmt::For { body: fbody, .. } = &lowered_body[1] else {
                return Err("f64 reduction kernel requires a `for i in 0..n { ... }` loop".into());
            };
            let Stmt::Return { expr: Expr::Var(rname) } = &lowered_body[2] else {
                return Err("f64 reduction kernel must end with `return <acc>;`".into());
            };
            if rname != acc_name {
                return Err(format!("f64 reduction kernel returned `{rname}`, expected `{acc_name}`"));
            }
            let rop = detect_f64_reduction(fbody, acc_name)?;
            (Some((acc_name.clone(), init_val, rop)), &lowered_body[1], true)
        }
        _ => return Err("f64 `.kp` kernels must return `void` or `f64`".into()),
    };
    let Stmt::For { var, bound: LoopBound::Param { name: outer_len, sub_const }, body } = loop_stmt else {
        return Err("f64 `.kp` kernel must contain a `for i in 0..n { ... }` loop".into());
    };

    let mut arrays_order: Vec<(String, ElemTy, bool, String)> = Vec::new();
    let mut lens = BTreeMap::new();
    let mut lens_order = Vec::new();
    let mut scalars_f64 = Vec::new();
    let mut scalars_f32 = Vec::new();
    let mut has_u8_or_u32_in = false;
    let mut has_mut_u8_out = false;
    for p in &k.params {
        match p {
            KernelParam::Array { name, elem_ty, mutable, len_param } => {
                if matches!(elem_ty, ElemTy::U8 | ElemTy::U32) && !*mutable {
                    has_u8_or_u32_in = true;
                }
                if *elem_ty == ElemTy::U8 && *mutable {
                    has_mut_u8_out = true;
                }
                arrays_order.push((name.clone(), *elem_ty, *mutable, len_param.clone()));
            }
            KernelParam::Len { name, min_u64, max_u64 } => {
                lens.insert(name.clone(), (*min_u64, *max_u64));
                lens_order.push(name.clone());
            }
            KernelParam::ScalarF64 { name } => scalars_f64.push(name.clone()),
            KernelParam::ScalarF32 { name } => scalars_f32.push(name.clone()),
        }
    }
    if !lens.contains_key(outer_len) {
        return Err(format!("loop bound `{outer_len}` is not a declared `len` parameter"));
    }

    let mut candidate_gprs = vec!["arg2", "arg3", "tmp0", "saved0", "saved1", "saved2", "saved3", "saved4", "saved5"];
    // When >9 arrays exist, keep `tmp0` free as a scratch value GPR so unpinned `u8` stores
    // (`base == "nxt"`) never clobber `nxt` during `vmovq` + `st8`/`st32`!
    if arrays_order.len() > 9 {
        candidate_gprs.retain(|&g| g != "tmp0");
    }
    let mut saved_gprs = Vec::new();
    let mut pinned = Vec::new();
    let mut arrays = BTreeMap::new();
    for (name, elem_ty, mutable, lp) in &arrays_order {
        if !lens.contains_key(lp) {
            return Err(format!("array `{name}` references undeclared len `{lp}`"));
        }
        if lp != outer_len {
            return Err(format!(
                "array `{name}` has length `{lp}`, which does not match loop bound `{outer_len}`"
            ));
        }
        let pg = if !candidate_gprs.is_empty() {
            let g = candidate_gprs.remove(0).to_string();
            if g.starts_with("saved") {
                saved_gprs.push(g.clone());
            }
            pinned.push((g.clone(), name.clone()));
            Some(g)
        } else {
            None
        };
        arrays.insert(name.clone(), ArrMeta { elem_ty: *elem_ty, mutable: *mutable, pinned_gpr: pg });
    }

    let main_w = match target {
        Target::Avx512 => W::W512,
        Target::Avx2 => W::W256,
    };
    let main_lanes: usize = match target {
        Target::Avx512 => 8,
        Target::Avx2 => 4,
    };
    let max_off = max_index_offset_in(body, var);
    if *sub_const > MAX_TYPED_INDEX_OFFSET {
        return Err(format!(
            "f64 loop subtraction offset {sub_const} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"
        ));
    }
    if max_off > MAX_TYPED_INDEX_OFFSET {
        return Err(format!(
            "f64 loop index offset {max_off} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"
        ));
    }
    if max_off > *sub_const {
        return Err(format!(
            "loop `for {var} in 0..{outer_len}{}` accesses `{var} + {max_off}`, which exceeds the loop bound; declare `for {var} in 0..({outer_len} - {max_off})` explicitly",
            if *sub_const > 0 { format!(" - {sub_const}") } else { String::new() }
        ));
    }
    let outer_extra = *sub_const;

    let mut ever_used = [false; 32];
    let mut ever_dq = false;
    let mut ever_bw = false;
    let mut ever_vl = false;
    let mut entry_setup = String::new();

    // Load up to 8 scalar f64 & f32 parameters into broadcast f64 vector registers;
    // any additional scalars beyond 8 are loaded on-demand from `ctx_ptr` (zero artificial cliff!).
    const MAX_HOISTED_F64_SCALARS: usize = 8;
    let mut scalar_regs = BTreeMap::new();
    let mut spill_scalars: BTreeMap<String, bool> = BTreeMap::new();
    let mut live_vecs = BTreeSet::new();
    let mut next_scalar_reg = 0u8;
    for sname in &scalars_f64 {
        if (next_scalar_reg as usize) < MAX_HOISTED_F64_SCALARS {
            let reg = next_scalar_reg;
            next_scalar_reg += 1;
            scalar_regs.insert(sname.clone(), reg);
            live_vecs.insert(reg);
            ever_used[reg as usize] = true;
            let _ = writeln!(entry_setup, "  ld64 nxt, [ctx_ptr + @off({sname})]");
            let _ = writeln!(entry_setup, "  vmovq xmm{reg}, nxt");
            let _ = writeln!(entry_setup, "  vbroadcastsd {}, xmm{reg}", main_w.r(reg));
        } else {
            spill_scalars.insert(sname.clone(), true);
        }
    }
    for sname in &scalars_f32 {
        if (next_scalar_reg as usize) < MAX_HOISTED_F64_SCALARS {
            let reg = next_scalar_reg;
            next_scalar_reg += 1;
            scalar_regs.insert(sname.clone(), reg);
            live_vecs.insert(reg);
            ever_used[reg as usize] = true;
            let _ = writeln!(entry_setup, "  vmovss xmm{reg}, [ctx_ptr + @off({sname})]");
            let _ = writeln!(entry_setup, "  vcvtss2sd xmm{reg}, xmm{reg}, xmm{reg}");
            let _ = writeln!(entry_setup, "  vbroadcastsd {}, xmm{reg}", main_w.r(reg));
        } else {
            spill_scalars.insert(sname.clone(), false);
        }
    }

    // Reserve reduction accumulator register (in low xmm0..5 volatile range so horizontal fold stays VEX!)
    let mut acc_info: Option<(String, u8, f64, F64ReduceOp)> = None;
    let mut base_vars: BTreeMap<String, u8> = BTreeMap::new();
    let mut base_muts: BTreeSet<String> = BTreeSet::new();
    if let Some((ref aname, init_v, rop)) = acc_init {
        let reg = next_scalar_reg;
        acc_info = Some((aname.clone(), reg, init_v, rop));
        base_vars.insert(aname.clone(), reg);
        base_muts.insert(aname.clone());
        live_vecs.insert(reg);
        ever_used[reg as usize] = true;
        let rname = main_w.r(reg);
        if rop == F64ReduceOp::Sum {
            if init_v.to_bits() == 0 {
                let _ = writeln!(entry_setup, "  vzero {rname}");
            } else if init_v == 0.0 {
                let _ = writeln!(entry_setup, "  vconst64 {rname}, 0x{:016x}", init_v.to_bits());
            } else {
                let _ = writeln!(entry_setup, "  vzero {rname}");
            }
        } else if init_v.to_bits() == 0 {
            let _ = writeln!(entry_setup, "  vzero {rname}");
        } else {
            let _ = writeln!(entry_setup, "  vconst64 {rname}, 0x{:016x}", init_v.to_bits());
        }
    }

    // Hoist f64 constants (AVX-512: all 16 volatile zmm16..=zmm31 first, then adaptive spill into zmm15..=zmm6;
    // AVX2: adaptive high ymm15..ymm4 shared with tail!)
    let mut hoisted = BTreeMap::new();
    let mut tail_hoisted = BTreeMap::new();
    if target == Target::Avx512 && avx2_hoist_cap > 0 {
        let mut counts = BTreeMap::new();
        collect_f64_consts(body, &mut counts);
        let mut ranked: Vec<(usize, u64)> = counts.into_iter().map(|(b, c)| (c, b)).collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let high_cap = avx2_hoist_cap.min(16);
        for (i, &(_, bits)) in ranked.iter().take(high_cap).enumerate() {
            let reg = 16 + i as u8;
            hoisted.insert(bits, reg);
            live_vecs.insert(reg);
            ever_used[reg as usize] = true;
            if bits == 0 {
                let _ = writeln!(entry_setup, "  vzero zmm{reg}");
            } else {
                let _ = writeln!(entry_setup, "  vconst64 zmm{reg}, 0x{bits:016x}");
            }
        }
        let spill_cap = avx2_hoist_cap.saturating_sub(16).min(10);
        if spill_cap > 0 && ranked.len() > high_cap {
            let mut next_spill = 15u8;
            for &(_, bits) in ranked.iter().skip(high_cap).take(spill_cap) {
                while next_spill >= 6 && live_vecs.contains(&next_spill) {
                    next_spill -= 1;
                }
                if next_spill < 6 || live_vecs.contains(&next_spill) {
                    break;
                }
                let reg = next_spill;
                next_spill = next_spill.saturating_sub(1);
                hoisted.insert(bits, reg);
                tail_hoisted.insert(bits, reg);
                live_vecs.insert(reg);
                ever_used[reg as usize] = true;
                if bits == 0 {
                    let _ = writeln!(entry_setup, "  vzero zmm{reg}");
                } else {
                    let _ = writeln!(entry_setup, "  vconst64 zmm{reg}, 0x{bits:016x}");
                }
            }
        }
    } else if avx2_hoist_cap > 0 {
        let mut counts = BTreeMap::new();
        collect_f64_consts(body, &mut counts);
        if has_u8_or_u32_in {
            *counts.entry(0x4330_0000_0000_0000).or_insert(0) += 4;
        }
        if has_mut_u8_out {
            *counts.entry(0x8080_8080_0c08_0400).or_insert(0) += 4;
        }
        let mut ranked: Vec<(usize, u64)> = counts.into_iter().map(|(b, c)| (c, b)).collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (i, &(_, bits)) in ranked.iter().take(avx2_hoist_cap.min(12)).enumerate() {
            let reg = 15u8 - i as u8;
            if live_vecs.contains(&reg) {
                continue;
            }
            hoisted.insert(bits, reg);
            tail_hoisted.insert(bits, reg);
            live_vecs.insert(reg);
            ever_used[reg as usize] = true;
            if bits == 0 {
                let _ = writeln!(entry_setup, "  vzero ymm{reg}");
            } else {
                let _ = writeln!(entry_setup, "  vconst64 ymm{reg}, 0x{bits:016x}");
            }
        }
    }

    let make_pool = |is_avx512: bool| -> Vec<u8> {
        if is_avx512 {
            let mut p = vec![0, 1, 2, 3, 4, 5];
            p.extend(16..=31);
            p.extend(6..=15);
            p
        } else {
            (0..=15).collect()
        }
    };

    let fp_exact = matches!(prog.fp_policy, FpPolicy::ExactBits);
    let want_streaming = prog.streaming && outer_extra == 0;
    let mut ever_nt_store = false;

    let mut alloc1 = VAlloc::new(make_pool(target == Target::Avx512));
    for &r in &live_vecs { alloc1.reserve(r); }
    let mut em1 = F64Emitter {
        w: main_w,
        is_tail: false,
        fp_exact,
        streaming: want_streaming,
        outer_var: var,
        extra_offset: 0,
        arrays: &arrays,
        scalar_regs: &scalar_regs,
        spill_scalars: &spill_scalars,
        hoisted: &hoisted,
        vars: base_vars.clone(),
        mut_vars: base_muts.clone(),
        bool_vars: BTreeSet::new(),
        stealable_vars: BTreeSet::new(),
        alloc: alloc1,
        mask_in_use: [false; 8],
        out: String::new(),
        out_overflow: false,
        used_avx512dq: false,
        used_avx512bw: false,
        used_avx512vl: false,
        emitted_nt_store: false,
    };
    let mut scalar_u8_fallback = fp_exact && acc_info.is_some();
    if !scalar_u8_fallback {
        match em1.emit_stmts(body) {
            Ok(()) => {
                for r in 0..32 { if em1.alloc.ever_used[r] { ever_used[r] = true; } }
                ever_dq |= em1.used_avx512dq;
                ever_bw |= em1.used_avx512bw;
                ever_vl |= em1.used_avx512vl;
                ever_nt_store |= em1.emitted_nt_store;
            }
            Err(ref e) if e == SCALAR_F64_FALLBACK => {
                scalar_u8_fallback = true;
                em1.out.clear();
            }
            Err(e) => return Err(e),
        }
    }

    // 4x unrolled (for compact f64 reductions) or 2x unrolled main loop when body is compact
    // (or 4x-unrolled scalar vmovsd when `u8` forces scalar fallback; disabled for `fp exact` reductions!)
    let mut em_unroll_out: Option<(usize, Vec<String>, Vec<u8>)> = None;
    let mut scalar4_out: Option<(String, Option<u8>)> = None;
    if scalar_u8_fallback && !(fp_exact && acc_info.is_some()) {
        let mut s_acc2: Option<u8> = None;
        let mut s_vars2 = base_vars.clone();
        if let Some((ref aname, _, _, _)) = acc_info {
            if let Some(r2) = (0..=15u8).find(|r| !live_vecs.contains(r)) {
                s_vars2.insert(aname.clone(), r2);
                s_acc2 = Some(r2);
            }
        }
        let mut s_body = String::new();
        let mut ok_all = true;
        for lane in 0u64..4 {
            let mut s_alloc = VAlloc::new((0..=15).collect());
            for &r in scalar_regs.values() { s_alloc.reserve(r); }
            for &r in tail_hoisted.values() { s_alloc.reserve(r); }
            if let Some((_, acc_r, _, _)) = acc_info { s_alloc.reserve(acc_r); }
            if let Some(r2) = s_acc2 { s_alloc.reserve(r2); }
            let use_vars = if lane >= 2 && s_acc2.is_some() { s_vars2.clone() } else { base_vars.clone() };
            let mut ems = F64Emitter {
                w: W::W128,
                is_tail: true,
                fp_exact,
                streaming: false,
                outer_var: var,
                extra_offset: lane,
                arrays: &arrays,
                scalar_regs: &scalar_regs,
                spill_scalars: &spill_scalars,
                hoisted: &tail_hoisted,
                vars: use_vars,
                mut_vars: base_muts.clone(),
                bool_vars: BTreeSet::new(),
                stealable_vars: BTreeSet::new(),
                alloc: s_alloc,
                mask_in_use: [false; 8],
                out: String::new(),
                out_overflow: false,
                used_avx512dq: false,
                used_avx512bw: false,
                used_avx512vl: false,
                emitted_nt_store: false,
            };
            if ems.emit_stmts(body).is_ok() {
                for r in 0..32 { if ems.alloc.ever_used[r] { ever_used[r] = true; } }
                s_body.push_str(&ems.out);
            } else {
                ok_all = false;
                break;
            }
        }
        if ok_all {
            if let Some(r2) = s_acc2 { ever_used[r2 as usize] = true; }
            scalar4_out = Some((s_body, s_acc2));
        }
    } else if prog.max_bytes >= 2048 && em1.out.lines().count() <= 36 {
        let unroll_candidates: &[usize] =
            if acc_info.is_some() && em1.out.lines().count() <= 14 {
                &[4, 2]
            } else {
                &[2]
            };
        let cand_pool: Vec<u8> = if target == Target::Avx512 {
            (16..=31).chain(0..=5).collect()
        } else {
            (0..=5).collect()
        };
        for &unroll in unroll_candidates {
            let mut extra_accs: Vec<u8> = Vec::new();
            let mut reserved = live_vecs.clone();
            let mut ok_acc = true;
            if acc_info.is_some() {
                for _ in 1..unroll {
                    if let Some(&r_k) = cand_pool.iter().find(|r| !reserved.contains(r)) {
                        reserved.insert(r_k);
                        extra_accs.push(r_k);
                    } else {
                        ok_acc = false;
                        break;
                    }
                }
            }
            if !ok_acc {
                continue;
            }
            let mut ems: Vec<F64Emitter<'_>> = Vec::with_capacity(unroll);
            let mut all_ok = true;
            for ui in 0..unroll {
                let mut alloc_u = VAlloc::new(make_pool(target == Target::Avx512));
                for &r in &reserved {
                    alloc_u.reserve(r);
                }
                let mut vars_u = base_vars.clone();
                if let Some((ref aname, _, _, _)) = acc_info {
                    if ui > 0 {
                        vars_u.insert(aname.clone(), extra_accs[ui - 1]);
                    }
                }
                let mut em_u = F64Emitter {
                    w: main_w,
                    is_tail: false,
                    fp_exact,
                    streaming: want_streaming,
                    outer_var: var,
                    extra_offset: (ui * main_lanes) as u64,
                    arrays: &arrays,
                    scalar_regs: &scalar_regs,
                    spill_scalars: &spill_scalars,
                    hoisted: &hoisted,
                    vars: vars_u,
                    mut_vars: base_muts.clone(),
                    bool_vars: BTreeSet::new(),
                    stealable_vars: BTreeSet::new(),
                    alloc: alloc_u,
                    mask_in_use: [false; 8],
                    out: String::new(),
                    out_overflow: false,
                    used_avx512dq: false,
                    used_avx512bw: false,
                    used_avx512vl: false,
                    emitted_nt_store: false,
                };
                if em_u.emit_stmts(body).is_ok() {
                    ems.push(em_u);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                for em_u in &ems {
                    for r in 0..32 {
                        if em_u.alloc.ever_used[r] {
                            ever_used[r] = true;
                        }
                    }
                    ever_dq |= em_u.used_avx512dq;
                    ever_bw |= em_u.used_avx512bw;
                    ever_vl |= em_u.used_avx512vl;
                    ever_nt_store |= em_u.emitted_nt_store;
                }
                for &r_k in &extra_accs {
                    ever_used[r_k as usize] = true;
                }
                let outs = ems.into_iter().map(|e| e.out).collect();
                em_unroll_out = Some((unroll, outs, extra_accs));
                break;
            }
        }
    }

    // Scalar 1-lane f64 tail (`vmovsd`, xmm0..15)
    let mut tail_alloc = VAlloc::new((0..=15).collect());
    for &r in scalar_regs.values() { tail_alloc.reserve(r); }
    for &r in tail_hoisted.values() { tail_alloc.reserve(r); }
    if let Some((_, acc_r, _, _)) = acc_info { tail_alloc.reserve(acc_r); }
    let mut em_tail = F64Emitter {
        w: W::W128,
        is_tail: true,
        fp_exact,
        streaming: false,
        outer_var: var,
        extra_offset: 0,
        arrays: &arrays,
        scalar_regs: &scalar_regs,
        spill_scalars: &spill_scalars,
        hoisted: &tail_hoisted,
        vars: base_vars.clone(),
        mut_vars: base_muts.clone(),
        bool_vars: BTreeSet::new(),
        stealable_vars: BTreeSet::new(),
        alloc: tail_alloc,
        mask_in_use: [false; 8],
        out: String::new(),
        out_overflow: false,
        used_avx512dq: false,
        used_avx512bw: false,
        used_avx512vl: false,
        emitted_nt_store: false,
    };
    em_tail.emit_stmts(body)?;
    for r in 0..32 { if em_tail.alloc.ever_used[r] { ever_used[r] = true; } }

    let mut fold_scratch: Option<u8> = None;
    if acc_info.is_some() {
        let s = (0..=15u8)
            .find(|r| !live_vecs.contains(r))
            .ok_or_else(|| "no free XMM scratch register for f64 horizontal reduction fold".to_string())?;
        ever_used[s as usize] = true;
        fold_scratch = Some(s);
    }

    let saved_xmms: Vec<u8> = (6..=15u8).filter(|&r| ever_used[r as usize]).collect();
    let xmm_inv = if saved_xmms.is_empty() {
        String::new()
    } else {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        format!("  @inv xmm_stack {}\n", xs.join(", "))
    };

    let mut out = String::new();
    let _ = writeln!(out, "# Auto-generated f64 SIMD kernel by `kproof-lang` ({target:?})");
    let _ = writeln!(out, "kernel {}_{}", k.name, target.suffix());
    let _ = writeln!(out, "abi portable");
    match target {
        Target::Avx512 => {
            let mut feats = vec!["avx2", "fma", "avx512f"];
            if ever_dq { feats.push("avx512dq"); }
            if ever_bw { feats.push("avx512bw"); }
            if ever_vl { feats.push("avx512vl"); }
            let _ = writeln!(out, "features {}", feats.join(", "));
        }
        Target::Avx2 => {
            let _ = writeln!(out, "features avx2, fma");
        }
    }
    match prog.fp_policy {
        FpPolicy::ExactBits => { let _ = writeln!(out, "fp exact"); }
        FpPolicy::MaxRelErr { rel, abs } => { let _ = writeln!(out, "fp rel({rel}, {abs})"); }
    }
    let _ = writeln!(out, "max_bytes {}", prog.max_bytes);
    if ret_is_f64 {
        let _ = writeln!(out, "returns u64\n");
    } else {
        let _ = writeln!(out, "returns void\n");
    }

    let rw_names: Vec<String> = arrays_order.iter().filter(|a| a.2).map(|a| a.0.clone()).collect();
    for (aname, elem_ty, mutable, lparam) in &arrays_order {
        let access = if *mutable { "rw" } else { "ro" };
        let esz = elem_ty.byte_size();
        let mut disj = Vec::new();
        for rw in &rw_names {
            if rw != aname && (*mutable || rw_names.contains(rw)) {
                disj.push(rw.as_str());
            }
        }
        if *mutable {
            for (other, _, _, _) in &arrays_order {
                if other != aname && !disj.contains(&other.as_str()) {
                    disj.push(other.as_str());
                }
            }
        }
        let dstr = if disj.is_empty() { String::new() } else { format!(" disjoint={}", disj.join(",")) };
        let astr = if *mutable && ever_nt_store && *elem_ty != ElemTy::U8 { " align=64" } else { "" };
        let _ = writeln!(out, "region {aname} {access} elem={esz} len={lparam}{astr}{dstr}");
    }
    let _ = writeln!(out, "param ctx ctx {{");
    let mut off = 0u64;
    for (aname, _, _, _) in &arrays_order {
        let _ = writeln!(out, "  +{off} {aname} ptr({aname})");
        off += 8;
    }
    for lname in &lens_order {
        let (lo, hi) = lens[lname];
        let _ = writeln!(out, "  +{off} {lname} u64({lo}..={hi})");
        off += 8;
    }
    for sname in &scalars_f64 {
        let _ = writeln!(out, "  +{off} {sname} u64");
        off += 8;
    }
    for sname in &scalars_f32 {
        let _ = writeln!(out, "  +{off} {sname} f32");
        off += 4;
    }
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "\nlet ctx_ptr = arg0");
    let _ = writeln!(out, "let idx = ret0");
    let _ = writeln!(out, "let nxt = tmp1");
    let _ = writeln!(out, "let end = arg1\n");

    let _ = writeln!(out, "entry:");
    for g in &saved_gprs { let _ = writeln!(out, "  push {g}"); }
    if !saved_xmms.is_empty() {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        let _ = writeln!(out, "  save_xmm {}", xs.join(", "));
    }
    for (g, aname) in &pinned {
        let _ = writeln!(out, "  ld64 {g}, [ctx_ptr + @off({aname})]");
    }
    out.push_str(&entry_setup);
    let _ = writeln!(out, "  ld64 end, [ctx_ptr + @off({outer_len})]");
    let _ = writeln!(out, "  xor0 idx");

    let emit_inv = |dst: &mut String, lbl: &str, extra_vecs: &[u8], idx_mod: Option<usize>| {
        let _ = writeln!(dst, "\n{lbl}:");
        let _ = writeln!(dst, "  @inv reg ctx_ptr = ctx(ctx)");
        if let Some(m) = idx_mod {
            let _ = writeln!(dst, "  @inv reg idx = scalar mod={m}");
        } else {
            let _ = writeln!(dst, "  @inv reg idx = scalar");
        }
        let _ = writeln!(dst, "  @inv reg end = eq({outer_len})");
        for (g, reg) in &pinned {
            let _ = writeln!(dst, "  @inv reg {g} = ptr({reg}, 0)");
        }
        if !saved_gprs.is_empty() {
            let _ = writeln!(dst, "  @inv stack {}", saved_gprs.join(", "));
        }
        dst.push_str(XMM_MARKER);
        let mut all_v = live_vecs.clone();
        for &ev in extra_vecs {
            all_v.insert(ev);
        }
        if !all_v.is_empty() {
            let vs: Vec<String> = all_v.iter().map(|v| v.to_string()).collect();
            let _ = writeln!(dst, "  @inv vec {}", vs.join(", "));
        }
        let _ = writeln!(dst, "  @inv fact idx <= {outer_len}");
        let _ = writeln!(dst, "  @inv var {outer_len} - idx");
    };

    if scalar_u8_fallback {
        if let Some((ref s4_body, s_acc2)) = scalar4_out {
            if let (Some((_, acc0, _, rop)), Some(r2)) = (&acc_info, s_acc2) {
                match rop {
                    F64ReduceOp::Sum => { let _ = writeln!(out, "  vzero xmm{r2}"); }
                    F64ReduceOp::Min | F64ReduceOp::Max => { let _ = writeln!(out, "  vmovupd xmm{r2}, xmm{acc0}"); }
                }
            }
            let s_extra: Vec<u8> = s_acc2.into_iter().collect();
            emit_inv(&mut out, "vloop", &s_extra, None);
            let req4 = 4u64 + outer_extra;
            let _ = writeln!(out, "  lea nxt, [idx + {req4}]");
            let _ = writeln!(out, "  cmp nxt, end");
            let _ = writeln!(out, "  ja vloop_done");
            out.push_str(s4_body);
            let _ = writeln!(out, "  add idx, 4");
            let _ = writeln!(out, "  jmp vloop");
            let _ = writeln!(out, "\nvloop_done:");
            if let (Some((_, acc0, _, rop)), Some(r2)) = (&acc_info, s_acc2) {
                let sop = match rop {
                    F64ReduceOp::Sum => "vaddsd",
                    F64ReduceOp::Min => "vminsd",
                    F64ReduceOp::Max => "vmaxsd",
                };
                let _ = writeln!(out, "  {sop} xmm{acc0}, xmm{acc0}, xmm{r2}");
            } else {
                let _ = writeln!(out, "  nop");
            }
        }
        if let (Some((_, acc0, init_v, F64ReduceOp::Sum)), Some(scratch)) = (&acc_info, fold_scratch) {
            if *init_v != 0.0 {
                let _ = writeln!(out, "  vconst64 xmm{scratch}, 0x{:016x}", init_v.to_bits());
                let _ = writeln!(out, "  vaddsd xmm{acc0}, xmm{acc0}, xmm{scratch}");
            }
        }
    } else {
        let vec_mod = if ever_nt_store { Some(main_lanes) } else { None };
        if let Some((unroll, ref body_outs, ref extra_accs)) = em_unroll_out {
            if let Some((_, acc0, init_v, rop)) = &acc_info {
                let r0n = main_w.r(*acc0);
                let is_neg_zero = init_v.to_bits() == (-0.0f64).to_bits();
                for &rk in extra_accs {
                    let rkn = main_w.r(rk);
                    match rop {
                        F64ReduceOp::Sum if !is_neg_zero => { let _ = writeln!(out, "  vzero {rkn}"); }
                        F64ReduceOp::Sum | F64ReduceOp::Min | F64ReduceOp::Max => { let _ = writeln!(out, "  vmovupd {rkn}, {r0n}"); }
                    }
                }
            }
            let u_lbl = if unroll == 4 { "vloop4x" } else { "vloop2x" };
            let u_done_lbl = if unroll == 4 { "vloop4x_done" } else { "vloop2x_done" };
            emit_inv(&mut out, u_lbl, extra_accs, vec_mod);
            let req_u = ((main_lanes * unroll) as u64)
                .checked_add(outer_extra)
                .ok_or_else(|| "f64 unrolled loop bound overflow".to_string())?;
            let _ = writeln!(out, "  lea nxt, [idx + {req_u}]");
            let _ = writeln!(out, "  cmp nxt, end");
            let _ = writeln!(out, "  ja {u_done_lbl}");
            for b in body_outs {
                out.push_str(b);
            }
            let _ = writeln!(out, "  add idx, {}", main_lanes * unroll);
            let _ = writeln!(out, "  jmp {u_lbl}");
            let _ = writeln!(out, "\n{u_done_lbl}:");
            if let Some((_, acc0, _, rop)) = &acc_info {
                let vop = match rop {
                    F64ReduceOp::Sum => "vaddpd",
                    F64ReduceOp::Min => "vminpd",
                    F64ReduceOp::Max => "vmaxpd",
                };
                if extra_accs.len() == 3 {
                    let r0n = main_w.r(*acc0);
                    let r1n = main_w.r(extra_accs[0]);
                    let r2n = main_w.r(extra_accs[1]);
                    let r3n = main_w.r(extra_accs[2]);
                    let _ = writeln!(out, "  {vop} {r0n}, {r0n}, {r1n}");
                    let _ = writeln!(out, "  {vop} {r2n}, {r2n}, {r3n}");
                    let _ = writeln!(out, "  {vop} {r0n}, {r0n}, {r2n}");
                } else if !extra_accs.is_empty() {
                    let r0n = main_w.r(*acc0);
                    for &rk in extra_accs {
                        let rkn = main_w.r(rk);
                        let _ = writeln!(out, "  {vop} {r0n}, {r0n}, {rkn}");
                    }
                } else {
                    let _ = writeln!(out, "  nop");
                }
            } else {
                let _ = writeln!(out, "  nop");
            }
        }

        emit_inv(&mut out, "vloop", &[], vec_mod);
        let req1 = (main_lanes as u64)
            .checked_add(outer_extra)
            .ok_or_else(|| "f64 vector loop bound overflow".to_string())?;
        let _ = writeln!(out, "  lea nxt, [idx + {req1}]");
        let _ = writeln!(out, "  cmp nxt, end");
        let _ = writeln!(out, "  ja vloop_done");
        out.push_str(&em1.out);
        let _ = writeln!(out, "  add idx, {main_lanes}");
        let _ = writeln!(out, "  jmp vloop");

        let _ = writeln!(out, "\nvloop_done:");
        if let (Some((_, acc0, init_v, rop)), Some(scratch)) = (&acc_info, fold_scratch) {
            let (vop, sop) = match rop {
                F64ReduceOp::Sum => ("vaddpd", "vaddsd"),
                F64ReduceOp::Min => ("vminpd", "vminsd"),
                F64ReduceOp::Max => ("vmaxpd", "vmaxsd"),
            };
            if target == Target::Avx512 {
                let _ = writeln!(out, "  vextracti64x4 ymm{scratch}, zmm{acc0}, 1");
                let _ = writeln!(out, "  {vop} ymm{acc0}, ymm{acc0}, ymm{scratch}");
            }
            let _ = writeln!(out, "  vextractf128 xmm{scratch}, ymm{acc0}, 1");
            let _ = writeln!(out, "  {vop} xmm{acc0}, xmm{acc0}, xmm{scratch}");
            let _ = writeln!(out, "  vpsrldq xmm{scratch}, xmm{acc0}, 8");
            let _ = writeln!(out, "  {sop} xmm{acc0}, xmm{acc0}, xmm{scratch}");
            if *rop == F64ReduceOp::Sum && *init_v != 0.0 {
                let _ = writeln!(out, "  vconst64 xmm{scratch}, 0x{:016x}", init_v.to_bits());
                let _ = writeln!(out, "  vaddsd xmm{acc0}, xmm{acc0}, xmm{scratch}");
            }
        } else {
            let _ = writeln!(out, "  nop");
        }
    }

    emit_inv(&mut out, "tail", &[], None);
    if outer_extra == 0 {
        let _ = writeln!(out, "  cmp idx, end");
        let _ = writeln!(out, "  jae done");
    } else {
        let tail_req = 1u64
            .checked_add(outer_extra)
            .ok_or_else(|| "f64 tail loop bound overflow".to_string())?;
        let _ = writeln!(out, "  lea nxt, [idx + {tail_req}]");
        let _ = writeln!(out, "  cmp nxt, end");
        let _ = writeln!(out, "  ja done");
    }
    out.push_str(&em_tail.out);
    let _ = writeln!(out, "  add idx, 1");
    let _ = writeln!(out, "  jmp tail");

    let _ = writeln!(out, "\ndone:");
    if let Some((_, acc0, _, _)) = acc_info {
        let _ = writeln!(out, "  vmovq ret0, xmm{acc0}");
    }
    if ever_nt_store {
        let _ = writeln!(out, "  sfence");
    }
    let _ = writeln!(out, "  vzeroupper");
    if !saved_xmms.is_empty() {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        let _ = writeln!(out, "  restore_xmm {}", xs.join(", "));
    }
    for g in saved_gprs.iter().rev() {
        let _ = writeln!(out, "  pop {g}");
    }
    let _ = writeln!(out, "  ret");

    if out.len() > MAX_TYPED_KASM_BYTES {
        return Err(format!(
            "generated f64 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
        ));
    }
    Ok(out.replace(XMM_MARKER, &xmm_inv))
}

// ===========================================================================
// 2. Native `u8` byte-SIMD compiler (64B/128B AVX-512BW, 32B/64B AVX2, 1B tail)
// ===========================================================================

struct U8Emitter<'a> {
    w: W,
    is_tail: bool,
    streaming: bool,
    outer_var: &'a str,
    extra_offset: u64,
    arrays: &'a BTreeMap<String, ArrMeta>,
    hoisted_bytes: &'a BTreeMap<u8, u8>,
    vars: BTreeMap<String, u8>,
    mut_vars: BTreeSet<String>,
    stealable_vars: BTreeSet<String>,
    alloc: VAlloc,
    out: String,
    out_overflow: bool,
    emitted_nt_store: bool,
}

impl<'a> U8Emitter<'a> {
    fn rn(&self, r: u8) -> String {
        self.w.r(r)
    }
    fn emit(&mut self, s: &str) {
        if self.out.len() > MAX_TYPED_KASM_BYTES {
            self.out_overflow = true;
            return;
        }
        self.out.push_str("  ");
        self.out.push_str(s);
        self.out.push('\n');
        if self.out.len() > MAX_TYPED_KASM_BYTES {
            self.out_overflow = true;
        }
    }
    fn free_if(&mut self, r: u8, tmp: bool) {
        if tmp { self.alloc.free(r); }
    }
    fn mat_byte(&mut self, b: u8) -> Result<(u8, bool), String> {
        if let Some(&hr) = self.hoisted_bytes.get(&b) {
            return Ok((hr, false));
        }
        let dst = self.alloc.alloc()?;
        let d = self.rn(dst);
        if b == 0 {
            self.emit(&format!("vzero {d}"));
        } else {
            self.emit(&format!("mov32 nxt, {b}"));
            if dst < 16 {
                self.emit(&format!("vmovd xmm{dst}, nxt"));
                self.emit(&format!("vpbroadcastb {d}, xmm{dst}"));
            } else {
                // Allocate a dedicated free low XMM register instead of clobbering live xmm0/zmm0!
                let tmp_x = self.alloc.alloc_low()?;
                self.emit(&format!("vmovd xmm{tmp_x}, nxt"));
                self.emit(&format!("vpbroadcastb {d}, xmm{tmp_x}"));
                self.alloc.free(tmp_x);
            }
        }
        Ok((dst, true))
    }
    fn load_arr_base(&mut self, name: &str) -> Result<String, String> {
        let info = self.arrays.get(name).ok_or_else(|| format!("unknown u8 array `{name}`"))?;
        if let Some(ref g) = info.pinned_gpr {
            Ok(g.clone())
        } else {
            self.emit(&format!("ld64 nxt, [ctx_ptr + @off({name})]"));
            Ok("nxt".to_string())
        }
    }
    fn eval(&mut self, expr: &Expr) -> Result<(u8, bool), String> {
        match expr {
            Expr::FloatLit(v) => {
                if !v.is_finite() || *v < 0.0 || *v > 255.0 || v.fract() != 0.0 {
                    return Err(format!("u8 literal `{v}` must be an exact integer in 0..=255"));
                }
                self.mat_byte(*v as u8)
            }
            Expr::U32Lit(v) => {
                if *v > 255 {
                    return Err(format!("u8 literal `0x{v:x}` must be in 0..=255"));
                }
                self.mat_byte(*v as u8)
            }
            Expr::Var(name) => {
                let r = *self.vars.get(name).ok_or_else(|| format!("unknown variable `{name}` in u8 kernel"))?;
                if self.stealable_vars.remove(name) {
                    self.vars.remove(name);
                    self.mut_vars.remove(name);
                    return Ok((r, true));
                }
                Ok((r, false))
            }
            Expr::Index { array, index, offset } => {
                if index != self.outer_var {
                    return Err(format!("u8 kernel expects outer index `{}`", self.outer_var));
                }
                let IndexOffset::Const(c) = offset else {
                    return Err("dynamic offset indexing is not supported in pure u8 kernels".into());
                };
                if *c > MAX_TYPED_INDEX_OFFSET {
                    return Err(format!("u8 index offset {c} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
                }
                let base = self.load_arr_base(array)?;
                let dst = self.alloc.alloc()?;
                let disp = c
                    .checked_add(self.extra_offset)
                    .ok_or_else(|| "u8 index displacement overflow".to_string())?;
                if self.is_tail {
                    self.emit(&format!("ld8 nxt, [{base} + idx*1 + {disp}]"));
                    self.emit(&format!("vmovd xmm{dst}, nxt"));
                } else {
                    let d = self.rn(dst);
                    self.emit(&format!("vmovdqu {d}, [{base} + idx*1 + {disp}]"));
                }
                Ok((dst, true))
            }
            Expr::Binary { op, lhs, rhs } => {
                let (rl, tl) = self.eval(lhs)?;
                let (rr, tr) = self.eval(rhs)?;
                let dst = if tl { rl } else if tr { rr } else { self.alloc.alloc()? };
                let (d, l, r) = (self.rn(dst), self.rn(rl), self.rn(rr));
                let mnem = match op {
                    BinOp::Add => "vpaddusb",
                    BinOp::Sub => "vpsubusb",
                    BinOp::BitAnd => "vpand",
                    BinOp::BitOr => "vpor",
                    BinOp::BitXor => "vpxor",
                    _ => return Err(format!("unsupported operator `{op:?}` in pure u8 kernel (supported: +, -, &, |, ^, min, max, u8_add_sat, u8_sub_sat)")),
                };
                self.emit(&format!("{mnem} {d}, {l}, {r}"));
                if tl && dst != rl { self.alloc.free(rl); }
                if tr && dst != rr { self.alloc.free(rr); }
                Ok((dst, true))
            }
            Expr::Call { name, args } if name == "to_u8" && args.len() == 1 => {
                self.eval(&args[0])
            }
            Expr::Call { name, args } if args.len() == 2 => {
                let (ra, ta) = self.eval(&args[0])?;
                let (rb, tb) = self.eval(&args[1])?;
                let dst = if ta { ra } else if tb { rb } else { self.alloc.alloc()? };
                let (d, a, b) = (self.rn(dst), self.rn(ra), self.rn(rb));
                let mnem = match name.as_str() {
                    "min" | "u8_min" => "vpminub",
                    "max" | "u8_max" => "vpmaxub",
                    "u8_add_sat" => "vpaddusb",
                    "u8_sub_sat" => "vpsubusb",
                    _ => return Err(format!("unsupported builtin `{name}` in pure u8 kernel")),
                };
                self.emit(&format!("{mnem} {d}, {a}, {b}"));
                if ta && dst != ra { self.alloc.free(ra); }
                if tb && dst != rb { self.alloc.free(rb); }
                Ok((dst, true))
            }
            Expr::Call { name, args } if name == "clamp" && args.len() == 3 => {
                let (rx, tx) = self.eval(&args[0])?;
                let (rlo, tlo) = self.eval(&args[1])?;
                let dst = if tx { rx } else { self.alloc.alloc()? };
                let (d, x, lo) = (self.rn(dst), self.rn(rx), self.rn(rlo));
                self.emit(&format!("vpmaxub {d}, {x}, {lo}"));
                self.free_if(rlo, tlo);
                let (rhi, thi) = self.eval(&args[2])?;
                let hi = self.rn(rhi);
                self.emit(&format!("vpminub {d}, {d}, {hi}"));
                self.free_if(rhi, thi);
                Ok((dst, true))
            }
            _ => Err("unsupported expression in pure u8 kernel".into()),
        }
    }
    fn emit_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let outer_protected: BTreeSet<String> = self.vars.keys().cloned().collect();
        let last_uses = crate::codegen::compute_last_uses(stmts);
        let mut local_vars: Vec<String> = Vec::new();
        for (si, st) in stmts.iter().enumerate() {
            if self.out_overflow {
                return Err(format!(
                    "generated u8 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
                ));
            }
            self.stealable_vars.clear();
            let mut read_counts: BTreeMap<String, usize> = BTreeMap::new();
            crate::codegen::count_stmt_var_reads(st, &mut read_counts);
            let assign_target = match st {
                Stmt::Assign { name, .. } => Some(name.as_str()),
                _ => None,
            };
            for vname in &local_vars {
                if outer_protected.contains(vname) || assign_target == Some(vname.as_str()) {
                    continue;
                }
                if last_uses.get(vname) == Some(&si) && read_counts.get(vname) == Some(&1) {
                    self.stealable_vars.insert(vname.clone());
                }
            }
            if self.out_overflow {
                return Err(format!(
                    "generated f64 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
                ));
            }
            match st {
                Stmt::Let { name, mutable, expr } => {
                    if self.vars.contains_key(name) || self.arrays.contains_key(name) {
                        return Err(format!("duplicate variable name `{name}` in u8 kernel"));
                    }
                    let (r, is_tmp) = self.eval(expr)?;
                    let dst = if is_tmp {
                        r
                    } else {
                        let nr = self.alloc.alloc()?;
                        let (d, s) = (self.rn(nr), self.rn(r));
                        self.emit(&format!("vpor {d}, {s}, {s}"));
                        nr
                    };
                    self.vars.insert(name.clone(), dst);
                    if *mutable { self.mut_vars.insert(name.clone()); }
                    local_vars.push(name.clone());
                }
                Stmt::Assign { name, expr } => {
                    if !self.mut_vars.contains(name) {
                        return Err(format!("cannot assign to immutable variable `{name}`"));
                    }
                    let dst = self.vars[name];
                    let (r, is_tmp) = self.eval(expr)?;
                    if r != dst {
                        let (d, s) = (self.rn(dst), self.rn(r));
                        self.emit(&format!("vpor {d}, {s}, {s}"));
                        self.free_if(r, is_tmp);
                    }
                }
                Stmt::Store { array, index, offset, expr } => {
                    if index != self.outer_var {
                        return Err(format!("u8 store expects outer index `{}`", self.outer_var));
                    }
                    let info = self.arrays.get(array).ok_or_else(|| format!("unknown u8 array `{array}`"))?;
                    if !info.mutable {
                        return Err(format!("cannot write to read-only array `{array}`"));
                    }
                    if *offset > MAX_TYPED_INDEX_OFFSET {
                        return Err(format!("u8 store offset {offset} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"));
                    }
                    let (val, val_tmp) = self.eval(expr)?;
                    let base = self.load_arr_base(array)?;
                    let disp = offset
                        .checked_add(self.extra_offset)
                        .ok_or_else(|| "u8 store displacement overflow".to_string())?;
                    if self.is_tail {
                        let val_gpr = if base == "nxt" { "tmp0" } else { "nxt" };
                        self.emit(&format!("vmovq {val_gpr}, xmm{val}"));
                        self.emit(&format!("st8 [{base} + idx*1 + {disp}], {val_gpr}"));
                    } else {
                        let v = self.rn(val);
                        let req_align = if self.w == W::W512 { 64 } else { 32 };
                        if self.streaming && *offset == 0 && disp % req_align == 0 {
                            self.emit(&format!("vmovntdq [{base} + idx*1 + {disp}], {v}"));
                            self.emitted_nt_store = true;
                        } else {
                            self.emit(&format!("vmovdqu [{base} + idx*1 + {disp}], {v}"));
                        }
                    }
                    self.free_if(val, val_tmp);
                }
                _ => return Err("pure u8 kernel currently supports single-loop elementwise bodies".into()),
            }
            self.stealable_vars.clear();
            let mut to_remove = Vec::new();
            for vname in &local_vars {
                if outer_protected.contains(vname) {
                    continue;
                }
                let last = last_uses.get(vname).copied().unwrap_or(0);
                if last <= si {
                    to_remove.push(vname.clone());
                }
            }
            for vname in to_remove {
                if let Some(reg) = self.vars.remove(&vname) {
                    self.alloc.free(reg);
                }
                self.mut_vars.remove(&vname);
                local_vars.retain(|x| x != &vname);
            }
        }
        for name in local_vars {
            if !outer_protected.contains(&name) {
                if let Some(r) = self.vars.remove(&name) {
                    self.alloc.free(r);
                }
                self.mut_vars.remove(&name);
            }
        }
        Ok(())
    }
}

fn collect_u8_consts(stmts: &[Stmt], out: &mut BTreeSet<u8>) {
    fn walk(e: &Expr, out: &mut BTreeSet<u8>) {
        match e {
            Expr::FloatLit(v) => {
                let iv = v.round() as i64;
                if (1..=255).contains(&iv) {
                    out.insert(iv as u8);
                }
            }
            Expr::U32Lit(v) if *v >= 1 && *v <= 255 => {
                out.insert(*v as u8);
            }
            Expr::Unary { expr, .. } => walk(expr, out),
            Expr::Binary { lhs, rhs, .. } => {
                walk(lhs, out);
                walk(rhs, out);
            }
            Expr::Call { args, .. } => {
                for a in args { walk(a, out); }
            }
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::Store { expr, .. } => walk(expr, out),
            Stmt::For { body, .. } => collect_u8_consts(body, out),
            _ => {}
        }
    }
}

pub fn compile_u8_to_kasm(prog: &Program, target: Target) -> Result<String, String> {
    let k = &prog.kernel;
    if k.ret != RetType::Void {
        return Err("pure u8 `.kp` kernels currently must return `void`".into());
    }
    if k.body.len() != 1 {
        return Err("pure u8 `.kp` kernel must contain a single `for i in 0..n { ... }` loop".into());
    }
    let Stmt::For { var, bound: LoopBound::Param { name: outer_len, sub_const }, body } = &k.body[0] else {
        return Err("pure u8 `.kp` kernel must contain a `for i in 0..n { ... }` loop".into());
    };

    let mut arrays_order = Vec::new();
    let mut lens = BTreeMap::new();
    let mut lens_order = Vec::new();
    for p in &k.params {
        match p {
            KernelParam::Array { name, elem_ty, mutable, len_param } => {
                if *elem_ty != ElemTy::U8 {
                    return Err("internal: compile_u8_to_kasm requires all arrays to be u8".into());
                }
                arrays_order.push((name.clone(), *mutable, len_param.clone()));
            }
            KernelParam::Len { name, min_u64, max_u64 } => {
                lens.insert(name.clone(), (*min_u64, *max_u64));
                lens_order.push(name.clone());
            }
            _ => return Err("pure u8 kernels support `u8[n]`, `mut u8[n]`, and `len` parameters".into()),
        }
    }
    if !lens.contains_key(outer_len) {
        return Err(format!("loop bound `{outer_len}` is not a declared `len` parameter"));
    }

    let mut candidate_gprs = vec!["arg2", "arg3", "tmp0", "saved0", "saved1", "saved2", "saved3", "saved4", "saved5"];
    // Keep `tmp0` unpinned when >9 arrays exist so tail `st8` on unpinned outputs (`base == "nxt"`) never clobbers `nxt`.
    if arrays_order.len() > 9 {
        candidate_gprs.retain(|&g| g != "tmp0");
    }
    let mut saved_gprs = Vec::new();
    let mut pinned = Vec::new();
    let mut arrays = BTreeMap::new();
    for (name, mutable, lp) in &arrays_order {
        if !lens.contains_key(lp) {
            return Err(format!("array `{name}` references undeclared len `{lp}`"));
        }
        if lp != outer_len {
            return Err(format!(
                "array `{name}` has length `{lp}`, which does not match loop bound `{outer_len}`"
            ));
        }
        let pg = if !candidate_gprs.is_empty() {
            let g = candidate_gprs.remove(0).to_string();
            if g.starts_with("saved") { saved_gprs.push(g.clone()); }
            pinned.push((g.clone(), name.clone()));
            Some(g)
        } else {
            None
        };
        arrays.insert(name.clone(), ArrMeta { elem_ty: ElemTy::U8, mutable: *mutable, pinned_gpr: pg });
    }

    let main_w = match target {
        Target::Avx512 => W::W512,
        Target::Avx2 => W::W256,
    };
    let main_lanes: usize = match target {
        Target::Avx512 => 64,
        Target::Avx2 => 32,
    };
    let max_off = max_index_offset_in(body, var);
    if *sub_const > MAX_TYPED_INDEX_OFFSET {
        return Err(format!(
            "u8 loop subtraction offset {sub_const} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"
        ));
    }
    if max_off > MAX_TYPED_INDEX_OFFSET {
        return Err(format!(
            "u8 loop index offset {max_off} exceeds safety limit of {MAX_TYPED_INDEX_OFFSET}"
        ));
    }
    if max_off > *sub_const {
        return Err(format!(
            "loop `for {var} in 0..{outer_len}{}` accesses `{var} + {max_off}`, which exceeds the loop bound; declare `for {var} in 0..({outer_len} - {max_off})` explicitly",
            if *sub_const > 0 { format!(" - {sub_const}") } else { String::new() }
        ));
    }
    let outer_extra = *sub_const;

    let mut ever_used = [false; 32];
    let mut entry_setup = String::new();
    let mut hoisted_bytes = BTreeMap::new();
    let mut live_vecs = BTreeSet::new();
    let mut byte_consts = BTreeSet::new();
    collect_u8_consts(body, &mut byte_consts);
    // Hoist splatted byte constants into low volatile regs (ymm/zmm 12..15 or zmm16..23)
    for (i, &b) in byte_consts.iter().take(6).enumerate() {
        let reg = if target == Target::Avx512 { 16 + i as u8 } else { 5 - i as u8 };
        hoisted_bytes.insert(b, reg);
        live_vecs.insert(reg);
        ever_used[reg as usize] = true;
        // Load into xmm0 then broadcast so vmovd always uses xmm0 (< 16)
        ever_used[0] = true;
        let _ = writeln!(entry_setup, "  mov32 nxt, {b}");
        let _ = writeln!(entry_setup, "  vmovd xmm0, nxt");
        let _ = writeln!(entry_setup, "  vpbroadcastb {}, xmm0", main_w.r(reg));
    }

    let make_pool = |is_avx512: bool| -> Vec<u8> {
        if is_avx512 {
            let mut p = vec![0, 1, 2, 3, 4, 5];
            p.extend(16..=31);
            p.extend(6..=15);
            p
        } else {
            (0..=15).collect()
        }
    };

    let want_streaming = prog.streaming && outer_extra == 0;
    let mut ever_nt_store = false;

    let mut alloc1 = VAlloc::new(make_pool(target == Target::Avx512));
    for &r in &live_vecs { alloc1.reserve(r); }
    let mut em1 = U8Emitter {
        w: main_w,
        is_tail: false,
        streaming: want_streaming,
        outer_var: var,
        extra_offset: 0,
        arrays: &arrays,
        hoisted_bytes: &hoisted_bytes,
        vars: BTreeMap::new(),
        mut_vars: BTreeSet::new(),
        stealable_vars: BTreeSet::new(),
        alloc: alloc1,
        out: String::new(),
        out_overflow: false,
        emitted_nt_store: false,
    };
    em1.emit_stmts(body)?;
    for r in 0..32 { if em1.alloc.ever_used[r] { ever_used[r] = true; } }
    ever_nt_store |= em1.emitted_nt_store;

    let mut em2_out: Option<String> = None;
    if prog.max_bytes >= 2048 && em1.out.lines().count() <= 32 {
        let mut alloc2 = VAlloc::new(make_pool(target == Target::Avx512));
        for &r in &live_vecs { alloc2.reserve(r); }
        let mut em2 = U8Emitter {
            w: main_w,
            is_tail: false,
            streaming: want_streaming,
            outer_var: var,
            extra_offset: main_lanes as u64,
            arrays: &arrays,
            hoisted_bytes: &hoisted_bytes,
            vars: BTreeMap::new(),
            mut_vars: BTreeSet::new(),
            stealable_vars: BTreeSet::new(),
            alloc: alloc2,
            out: String::new(),
            out_overflow: false,
            emitted_nt_store: false,
        };
        if em2.emit_stmts(body).is_ok() {
            for r in 0..32 { if em2.alloc.ever_used[r] { ever_used[r] = true; } }
            ever_nt_store |= em2.emitted_nt_store;
            em2_out = Some(em2.out);
        }
    }

    // Scalar 1-byte tail via xmm0..15 (never uses zmm16..31)
    let tail_hoist = if target == Target::Avx2 { hoisted_bytes.clone() } else { BTreeMap::new() };
    let mut tail_alloc = VAlloc::new((0..=15).collect());
    for &r in tail_hoist.values() { tail_alloc.reserve(r); }
    let mut em_tail = U8Emitter {
        w: W::W128,
        is_tail: true,
        streaming: false,
        outer_var: var,
        extra_offset: 0,
        arrays: &arrays,
        hoisted_bytes: &tail_hoist,
        vars: BTreeMap::new(),
        mut_vars: BTreeSet::new(),
        stealable_vars: BTreeSet::new(),
        alloc: tail_alloc,
        out: String::new(),
        out_overflow: false,
        emitted_nt_store: false,
    };
    em_tail.emit_stmts(body)?;
    for r in 0..32 { if em_tail.alloc.ever_used[r] { ever_used[r] = true; } }

    let saved_xmms: Vec<u8> = (6..=15u8).filter(|&r| ever_used[r as usize]).collect();
    let xmm_inv = if saved_xmms.is_empty() {
        String::new()
    } else {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        format!("  @inv xmm_stack {}\n", xs.join(", "))
    };

    let mut out = String::new();
    let _ = writeln!(out, "# Auto-generated u8 byte-SIMD kernel by `kproof-lang` ({target:?})");
    let _ = writeln!(out, "kernel {}_{}", k.name, target.suffix());
    let _ = writeln!(out, "abi portable");
    match target {
        Target::Avx512 => {
            let _ = writeln!(out, "features avx2, avx512f, avx512bw");
        }
        Target::Avx2 => {
            let _ = writeln!(out, "features avx2");
        }
    }
    let _ = writeln!(out, "fp exact");
    let _ = writeln!(out, "max_bytes {}", prog.max_bytes);
    let _ = writeln!(out, "returns void\n");

    let rw_names: Vec<String> = arrays_order.iter().filter(|a| a.1).map(|a| a.0.clone()).collect();
    for (aname, mutable, lparam) in &arrays_order {
        let access = if *mutable { "rw" } else { "ro" };
        let mut disj = Vec::new();
        for rw in &rw_names {
            if rw != aname && (*mutable || rw_names.contains(rw)) {
                disj.push(rw.as_str());
            }
        }
        if *mutable {
            for (other, _, _) in &arrays_order {
                if other != aname && !disj.contains(&other.as_str()) {
                    disj.push(other.as_str());
                }
            }
        }
        let dstr = if disj.is_empty() { String::new() } else { format!(" disjoint={}", disj.join(",")) };
        let astr = if *mutable && ever_nt_store { " align=64" } else { "" };
        let _ = writeln!(out, "region {aname} {access} elem=1 len={lparam}{astr}{dstr}");
    }
    let _ = writeln!(out, "param ctx ctx {{");
    let mut off = 0u64;
    for (aname, _, _) in &arrays_order {
        let _ = writeln!(out, "  +{off} {aname} ptr({aname})");
        off += 8;
    }
    for lname in &lens_order {
        let (lo, hi) = lens[lname];
        let _ = writeln!(out, "  +{off} {lname} u64({lo}..={hi})");
        off += 8;
    }
    let _ = writeln!(out, "}}");
    let _ = writeln!(out, "\nlet ctx_ptr = arg0");
    let _ = writeln!(out, "let idx = ret0");
    let _ = writeln!(out, "let nxt = tmp1");
    let _ = writeln!(out, "let end = arg1\n");

    let _ = writeln!(out, "entry:");
    for g in &saved_gprs { let _ = writeln!(out, "  push {g}"); }
    if !saved_xmms.is_empty() {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        let _ = writeln!(out, "  save_xmm {}", xs.join(", "));
    }
    for (g, aname) in &pinned {
        let _ = writeln!(out, "  ld64 {g}, [ctx_ptr + @off({aname})]");
    }
    out.push_str(&entry_setup);
    let _ = writeln!(out, "  ld64 end, [ctx_ptr + @off({outer_len})]");
    let _ = writeln!(out, "  xor0 idx");

    let emit_inv = |dst: &mut String, lbl: &str, idx_mod: Option<usize>| {
        let _ = writeln!(dst, "\n{lbl}:");
        let _ = writeln!(dst, "  @inv reg ctx_ptr = ctx(ctx)");
        if let Some(m) = idx_mod {
            let _ = writeln!(dst, "  @inv reg idx = scalar mod={m}");
        } else {
            let _ = writeln!(dst, "  @inv reg idx = scalar");
        }
        let _ = writeln!(dst, "  @inv reg end = eq({outer_len})");
        for (g, reg) in &pinned {
            let _ = writeln!(dst, "  @inv reg {g} = ptr({reg}, 0)");
        }
        if !saved_gprs.is_empty() {
            let _ = writeln!(dst, "  @inv stack {}", saved_gprs.join(", "));
        }
        dst.push_str(XMM_MARKER);
        if !live_vecs.is_empty() {
            let vs: Vec<String> = live_vecs.iter().map(|v| v.to_string()).collect();
            let _ = writeln!(dst, "  @inv vec {}", vs.join(", "));
        }
        let _ = writeln!(dst, "  @inv fact idx <= {outer_len}");
        let _ = writeln!(dst, "  @inv var {outer_len} - idx");
    };

    let vec_mod = if ever_nt_store { Some(main_lanes) } else { None };
    if let Some(ref e2) = em2_out {
        emit_inv(&mut out, "vloop2x", vec_mod);
        let req2 = ((main_lanes * 2) as u64)
            .checked_add(outer_extra)
            .ok_or_else(|| "u8 unrolled loop bound overflow".to_string())?;
        let _ = writeln!(out, "  lea nxt, [idx + {req2}]");
        let _ = writeln!(out, "  cmp nxt, end");
        let _ = writeln!(out, "  ja vloop");
        out.push_str(&em1.out);
        out.push_str(e2);
        let _ = writeln!(out, "  add idx, {}", main_lanes * 2);
        let _ = writeln!(out, "  jmp vloop2x");
    }

    emit_inv(&mut out, "vloop", vec_mod);
    let req1 = (main_lanes as u64)
        .checked_add(outer_extra)
        .ok_or_else(|| "u8 vector loop bound overflow".to_string())?;
    let _ = writeln!(out, "  lea nxt, [idx + {req1}]");
    let _ = writeln!(out, "  cmp nxt, end");
    let _ = writeln!(out, "  ja tail");
    out.push_str(&em1.out);
    let _ = writeln!(out, "  add idx, {main_lanes}");
    let _ = writeln!(out, "  jmp vloop");

    emit_inv(&mut out, "tail", None);
    if outer_extra == 0 {
        let _ = writeln!(out, "  cmp idx, end");
        let _ = writeln!(out, "  jae done");
    } else {
        let tail_req = 1u64
            .checked_add(outer_extra)
            .ok_or_else(|| "u8 tail loop bound overflow".to_string())?;
        let _ = writeln!(out, "  lea nxt, [idx + {tail_req}]");
        let _ = writeln!(out, "  cmp nxt, end");
        let _ = writeln!(out, "  ja done");
    }
    out.push_str(&em_tail.out);
    let _ = writeln!(out, "  add idx, 1");
    let _ = writeln!(out, "  jmp tail");

    let _ = writeln!(out, "\ndone:");
    if ever_nt_store {
        let _ = writeln!(out, "  sfence");
    }
    let _ = writeln!(out, "  vzeroupper");
    if !saved_xmms.is_empty() {
        let xs: Vec<String> = saved_xmms.iter().map(|r| format!("xmm{r}")).collect();
        let _ = writeln!(out, "  restore_xmm {}", xs.join(", "));
    }
    for g in saved_gprs.iter().rev() {
        let _ = writeln!(out, "  pop {g}");
    }
    let _ = writeln!(out, "  ret");

    if out.len() > MAX_TYPED_KASM_BYTES {
        return Err(format!(
            "generated f64 KASM exceeded safety size limit of {MAX_TYPED_KASM_BYTES} bytes"
        ));
    }
    Ok(out.replace(XMM_MARKER, &xmm_inv))
}

// ===========================================================================
// 3. Pure `u8 -> u64` byte-SIMD counting reductions (128B AVX-512BW / 64B AVX2)
// ===========================================================================

fn extract_u8_count_targets(
    cond: &Expr,
    arr_name: &str,
    iv: &str,
    aliases: &BTreeSet<String>,
) -> Result<(Vec<u8>, bool), String> {
    let is_byte_src = |e: &Expr| -> bool {
        match e {
            Expr::Index { array, index, offset: IndexOffset::Const(0) } => array == arr_name && index == iv,
            Expr::Var(v) => aliases.contains(v),
            _ => false,
        }
    };
    let parse_byte = |e: &Expr| -> Option<u8> {
        match e {
            Expr::U32Lit(v) if *v <= 255 => Some(*v as u8),
            Expr::FloatLit(v) if *v >= 0.0 && *v <= 255.0 && v.fract() == 0.0 => Some(*v as u8),
            _ => None,
        }
    };
    match cond {
        Expr::Binary { op: BinOp::Ne, lhs, rhs } => {
            if is_byte_src(lhs) {
                if let Some(b) = parse_byte(rhs) {
                    return Ok((vec![b], true));
                }
            }
            if is_byte_src(rhs) {
                if let Some(b) = parse_byte(lhs) {
                    return Ok((vec![b], true));
                }
            }
            Err("u8 counting condition must compare `arr[i]` against byte constants 0..=255".into())
        }
        Expr::Binary { op: BinOp::Eq, lhs, rhs } => {
            if is_byte_src(lhs) {
                if let Some(b) = parse_byte(rhs) {
                    return Ok((vec![b], false));
                }
            }
            if is_byte_src(rhs) {
                if let Some(b) = parse_byte(lhs) {
                    return Ok((vec![b], false));
                }
            }
            Err("u8 counting condition must compare `arr[i]` against byte constants 0..=255".into())
        }
        Expr::Binary { op: BinOp::LogOr, lhs, rhs } => {
            let (mut l, inv_l) = extract_u8_count_targets(lhs, arr_name, iv, aliases)?;
            let (r, inv_r) = extract_u8_count_targets(rhs, arr_name, iv, aliases)?;
            if inv_l || inv_r {
                return Err("`!=` cannot be combined with `||` in u8 counting reduction".into());
            }
            for b in r {
                if !l.contains(&b) {
                    l.push(b);
                }
            }
            Ok((l, false))
        }
        Expr::Binary { op: BinOp::LogAnd, lhs, rhs } => {
            let (mut l, inv_l) = extract_u8_count_targets(lhs, arr_name, iv, aliases)?;
            let (r, inv_r) = extract_u8_count_targets(rhs, arr_name, iv, aliases)?;
            if !inv_l || !inv_r {
                return Err("`==` cannot be combined with `&&` in u8 counting reduction".into());
            }
            for b in r {
                if !l.contains(&b) {
                    l.push(b);
                }
            }
            Ok((l, true))
        }
        _ => Err("u8->u64 counting kernel expects `arr[i] == C` (`||`-chained, up to 64) or `arr[i] != C` (`&&`-chained, up to 64)".into()),
    }
}

pub fn compile_u8_count_to_kasm(prog: &Program, target: Target) -> Result<String, String> {
    let k = &prog.kernel;
    let mut arr_param: Option<(String, String)> = None;
    let mut len_param: Option<(String, u64, u64)> = None;
    for p in &k.params {
        match p {
            KernelParam::Array { name, elem_ty: ElemTy::U8, mutable: false, len_param: lp } => {
                if arr_param.is_some() {
                    return Err("u8->u64 counting kernel supports a single read-only `u8[n]` input array".into());
                }
                arr_param = Some((name.clone(), lp.clone()));
            }
            KernelParam::Len { name, min_u64, max_u64 } => {
                if len_param.is_some() {
                    return Err("u8->u64 counting kernel supports a single `len` parameter".into());
                }
                len_param = Some((name.clone(), *min_u64, *max_u64));
            }
            _ => return Err("u8->u64 counting kernel only supports `(arr: u8[n], n: len) -> u64`".into()),
        }
    }
    let Some((arr_name, arr_len)) = arr_param else {
        return Err("u8->u64 counting kernel requires a read-only `u8[n]` array".into());
    };
    let Some((lname, lmin, lmax)) = len_param else {
        return Err("u8->u64 counting kernel requires a `len` parameter".into());
    };
    if arr_len != lname {
        return Err(format!("u8 array `{arr_name}` length `{arr_len}` does not match `{lname}`"));
    }

    if k.body.len() != 3 {
        return Err("u8->u64 counting kernel must have `let mut acc = 0; for i in 0..n { ... }; return acc;`".into());
    }
    let Stmt::Let { name: acc_name, mutable: true, expr: init_expr } = &k.body[0] else {
        return Err("u8->u64 counting kernel must start with `let mut acc = 0;`".into());
    };
    let init_zero = matches!(init_expr, Expr::U32Lit(0))
        || matches!(init_expr, Expr::FloatLit(v) if *v == 0.0);
    if !init_zero {
        return Err("u8->u64 counting kernel must initialize accumulator to `0`".into());
    }
    let Stmt::For { var: iv, bound: LoopBound::Param { name: loop_len, sub_const: 0 }, body } = &k.body[1] else {
        return Err("u8->u64 counting kernel requires `for i in 0..n { ... }`".into());
    };
    if loop_len != &lname {
        return Err(format!("u8 counting loop bound `{loop_len}` != `{lname}`"));
    }
    let Stmt::Return { expr: Expr::Var(rname) } = &k.body[2] else {
        return Err("u8->u64 counting kernel must end with `return <acc>;`".into());
    };
    if rname != acc_name {
        return Err(format!("u8 counting kernel returned `{rname}`, expected `{acc_name}`"));
    }

    let mut aliases = BTreeSet::new();
    let mut found_cond: Option<&Expr> = None;
    for st in body {
        match st {
            Stmt::Let { name, mutable: _, expr: Expr::Index { array, index, offset: IndexOffset::Const(0) } }
                if found_cond.is_none() && name != acc_name && array == &arr_name && index == iv =>
            {
                aliases.insert(name.clone());
            }
            Stmt::IfElse { cond, then_body, else_body } if else_body.is_empty() && then_body.len() == 1 => {
                let is_one = |e: &Expr| matches!(e, Expr::U32Lit(1)) || matches!(e, Expr::FloatLit(v) if *v == 1.0);
                let ok_inc = match &then_body[0] {
                    Stmt::Assign { name, expr: Expr::Binary { op: BinOp::Add, lhs, rhs } } if name == acc_name => {
                        (matches!(lhs.as_ref(), Expr::Var(v) if v == acc_name) && is_one(rhs))
                            || (matches!(rhs.as_ref(), Expr::Var(v) if v == acc_name) && is_one(lhs))
                    }
                    _ => false,
                };
                if !ok_inc || found_cond.is_some() {
                    return Err("u8->u64 counting loop body must contain a single `if <cond> { acc = acc + 1; }`".into());
                }
                found_cond = Some(cond);
            }
            _ => return Err("unsupported statement in u8->u64 counting loop body".into()),
        }
    }
    let Some(cond_expr) = found_cond else {
        return Err("u8->u64 counting loop body missing `if <cond> { acc = acc + 1; }`".into());
    };
    let (targets, inverted) = extract_u8_count_targets(cond_expr, &arr_name, iv, &aliases)?;
    const MAX_U8_COUNT_TARGETS: usize = 64;
    if targets.is_empty() || targets.len() > MAX_U8_COUNT_TARGETS {
        return Err(format!(
            "u8->u64 counting supports 1..={MAX_U8_COUNT_TARGETS} distinct target bytes, got {}",
            targets.len()
        ));
    }

    let is_512 = target == Target::Avx512;
    let lanes: usize = if is_512 { 64 } else { 32 };
    let mut out = String::new();
    let _ = writeln!(out, "# Auto-generated u8->u64 byte-SIMD counting kernel by `kproof-lang` ({target:?})");
    let _ = writeln!(out, "kernel {}_{}", k.name, target.suffix());
    let _ = writeln!(out, "abi portable");
    if is_512 {
        let _ = writeln!(out, "features avx2, avx512f, avx512bw, popcnt");
    } else {
        let _ = writeln!(out, "features avx2, popcnt");
    }
    let _ = writeln!(out, "fp exact");
    let _ = writeln!(out, "max_bytes {}", prog.max_bytes);
    let _ = writeln!(out, "returns u64\n");
    let _ = writeln!(out, "region {arr_name} ro elem=1 len={lname}");
    let _ = writeln!(out, "param ctx ctx {{");
    let _ = writeln!(out, "  +0 {arr_name} ptr({arr_name})");
    let _ = writeln!(out, "  +8 {lname} u64({lmin}..={lmax})");
    let _ = writeln!(out, "}}\n");
    let _ = writeln!(out, "let ctx_ptr = arg0");
    let _ = writeln!(out, "let p_arr = arg2");
    let _ = writeln!(out, "let end = arg1");
    let _ = writeln!(out, "let idx = arg3");
    let _ = writeln!(out, "let acc = ret0");
    let _ = writeln!(out, "let t0 = tmp0");
    let _ = writeln!(out, "let t1 = tmp1\n");

    // Preload up to 14 target bytes into caller-saved ZMM16..29 (AVX-512) or up to 10 into
    // YMM3..12 (AVX2); any additional target bytes beyond the preloaded register budget are
    // materialized on-the-fly into the scratch vector (`zmm1` / `ymm2`) via `vconst` + `vpcmpeqb` + `korq`/`vpor`.
    let max_preloaded = if is_512 { 14 } else { 10 };
    let n_preloaded = targets.len().min(max_preloaded);
    let const_regs: Vec<u8> = if is_512 {
        (0..n_preloaded).map(|i| 16 + i as u8).collect()
    } else {
        (0..n_preloaded).map(|i| 3 + i as u8).collect()
    };
    let overflow_targets: &[u8] = &targets[n_preloaded..];
    let saved_xmms: Vec<u8> = if is_512 {
        Vec::new()
    } else {
        const_regs.iter().copied().filter(|&r| r >= 6 && r <= 15).collect()
    };
    let vec_inv_str = const_regs.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(", ");
    let xmm_inv_line = if saved_xmms.is_empty() {
        String::new()
    } else {
        format!("  @inv xmm_stack {}\n", saved_xmms.iter().map(|r| format!("xmm{r}")).collect::<Vec<_>>().join(", "))
    };

    let _ = writeln!(out, "entry:");
    if !saved_xmms.is_empty() {
        let _ = writeln!(out, "  save_xmm {}", saved_xmms.iter().map(|r| format!("xmm{r}")).collect::<Vec<_>>().join(", "));
    }
    let _ = writeln!(out, "  ld64 p_arr, [ctx_ptr + @off({arr_name})]");
    let _ = writeln!(out, "  ld64 end, [ctx_ptr + @off({lname})]");
    let _ = writeln!(out, "  xor0 idx");
    let _ = writeln!(out, "  xor0 acc");
    for (&b, &reg) in targets.iter().take(n_preloaded).zip(&const_regs) {
        let splat = u32::from_ne_bytes([b, b, b, b]);
        let rname = if is_512 { format!("zmm{reg}") } else { format!("ymm{reg}") };
        let _ = writeln!(out, "  vconst {rname}, 0x{splat:08x}");
    }

    let emit_vec_chunk = |dst: &mut String, disp: usize| {
        if is_512 {
            let _ = writeln!(dst, "  vmovdqu zmm0, [p_arr + idx + {disp}]");
            let _ = writeln!(dst, "  vpcmpeqb k1, zmm0, zmm{}", const_regs[0]);
            for &reg in &const_regs[1..] {
                let _ = writeln!(dst, "  vpcmpeqb k2, zmm0, zmm{reg}");
                let _ = writeln!(dst, "  korq k1, k1, k2");
            }
            for &b in overflow_targets {
                let splat = u32::from_ne_bytes([b, b, b, b]);
                let _ = writeln!(dst, "  vconst zmm1, 0x{splat:08x}");
                let _ = writeln!(dst, "  vpcmpeqb k2, zmm0, zmm1");
                let _ = writeln!(dst, "  korq k1, k1, k2");
            }
            let _ = writeln!(dst, "  kmovq t0, k1");
            let _ = writeln!(dst, "  popcnt64 t0, t0");
        } else {
            let _ = writeln!(dst, "  vmovdqu ymm0, [p_arr + idx + {disp}]");
            let _ = writeln!(dst, "  vpcmpeqb ymm1, ymm0, ymm{}", const_regs[0]);
            for &reg in &const_regs[1..] {
                let _ = writeln!(dst, "  vpcmpeqb ymm2, ymm0, ymm{reg}");
                let _ = writeln!(dst, "  vpor ymm1, ymm1, ymm2");
            }
            for &b in overflow_targets {
                let splat = u32::from_ne_bytes([b, b, b, b]);
                let _ = writeln!(dst, "  vconst ymm2, 0x{splat:08x}");
                let _ = writeln!(dst, "  vpcmpeqb ymm2, ymm0, ymm2");
                let _ = writeln!(dst, "  vpor ymm1, ymm1, ymm2");
            }
            let _ = writeln!(dst, "  vpmovmskb t0, ymm1");
            let _ = writeln!(dst, "  popcnt32 t0, t0");
        }
        if inverted {
            let _ = writeln!(dst, "  mov t1, {lanes}");
            let _ = writeln!(dst, "  sub t1, t0");
            let _ = writeln!(dst, "  add acc, t1");
        } else {
            let _ = writeln!(dst, "  add acc, t0");
        }
    };

    let emit_inv = |dst: &mut String, lbl: &str, with_vecs: bool| {
        let _ = writeln!(dst, "\n{lbl}:");
        let _ = writeln!(dst, "  @inv reg ctx_ptr = ctx(ctx)");
        let _ = writeln!(dst, "  @inv reg p_arr = ptr({arr_name}, 0)");
        let _ = writeln!(dst, "  @inv reg end = eq({lname})");
        let _ = writeln!(dst, "  @inv reg idx = scalar");
        let _ = writeln!(dst, "  @inv reg acc = scalar");
        dst.push_str(&xmm_inv_line);
        if with_vecs {
            let _ = writeln!(dst, "  @inv vec {vec_inv_str}");
        }
        let _ = writeln!(dst, "  @inv fact idx <= {lname}");
        let _ = writeln!(dst, "  @inv var {lname} - idx");
    };

    // 2x unrolled main loop for <= 16 targets; 1x loop for larger target sets to keep code size compact.
    if targets.len() <= 16 {
        emit_inv(&mut out, "vloop2x", true);
        let _ = writeln!(out, "  lea t0, [idx + {}]", lanes * 2);
        let _ = writeln!(out, "  cmp t0, end");
        let _ = writeln!(out, "  ja vloop");
        emit_vec_chunk(&mut out, 0);
        emit_vec_chunk(&mut out, lanes);
        let _ = writeln!(out, "  add idx, {}", lanes * 2);
        let _ = writeln!(out, "  jmp vloop2x");
    }

    emit_inv(&mut out, "vloop", true);
    let _ = writeln!(out, "  lea t0, [idx + {lanes}]");
    let _ = writeln!(out, "  cmp t0, end");
    let _ = writeln!(out, "  ja tail");
    emit_vec_chunk(&mut out, 0);
    let _ = writeln!(out, "  add idx, {lanes}");
    let _ = writeln!(out, "  jmp vloop");

    emit_inv(&mut out, "tail", false);
    let _ = writeln!(out, "  cmp idx, end");
    let _ = writeln!(out, "  jae done");
    let _ = writeln!(out, "  ld8 t0, [p_arr + idx + 0]");
    if inverted {
        for &b in &targets {
            let _ = writeln!(out, "  cmp t0, {b}");
            let _ = writeln!(out, "  je tail_next");
        }
        let _ = writeln!(out, "  add acc, 1");
    } else {
        for &b in &targets {
            let _ = writeln!(out, "  cmp t0, {b}");
            let _ = writeln!(out, "  je tail_hit");
        }
        let _ = writeln!(out, "  jmp tail_next");
        let _ = writeln!(out, "tail_hit:");
        let _ = writeln!(out, "  add acc, 1");
    }
    let _ = writeln!(out, "tail_next:");
    let _ = writeln!(out, "  add idx, 1");
    let _ = writeln!(out, "  jmp tail");

    let _ = writeln!(out, "\ndone:");
    let _ = writeln!(out, "  vzeroupper");
    if !saved_xmms.is_empty() {
        let _ = writeln!(out, "  restore_xmm {}", saved_xmms.iter().map(|r| format!("xmm{r}")).collect::<Vec<_>>().join(", "));
    }
    let _ = writeln!(out, "  ret");
    Ok(out)
}
