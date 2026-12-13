#![forbid(unsafe_code)]

//! Authoritative AST-derived metadata for `.kp` DSL kernels.
//!
//! Replaces fragile regex classification in host SDKs (Python/C/C#) with exact structural
//! analysis of the parsed `Program` AST:
//! - exact declared parameter signature order (`param_order`, fixes `C5`)
//! - pointer element dtypes (`ptr_dtypes`) and `f64` scalar/return flags
//! - exact associative reduction operator & split length parameter (`reduce_op`, `reduce_len_param`, fixes `C10`)
//! - exact compaction outputs & split length parameter (`compact_ptrs`, `compact_len_param`)
//! - sound auto-parallel eligibility checking for `void`, reduction, and compaction kernels
//!   (rejects stencils, recurrences, `scatter_add_masked`, `for_rows`, multi-pass loops,
//!   and `gather_masked` / inner-indexed tables sharing the split length parameter — fixes `C1` & `C12`)
//! - exact set of `mut` outputs unconditionally written across `0..len_param` (`full_overwrite_outputs`)
//!   so `run_new()` uses `np.zeros` whenever an output may have unwritten elements (fixes `S10`).

use crate::ast::{BinOp, ElemTy, Expr, IndexOffset, KernelParam, LoopBound, Program, RetType, Stmt, UnOp};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Structural loop-work monomial `const_mult * prod(factors)` extracted from a `.kp` AST.
/// Allows host SDKs to charge nested loops (`n * n`, `n * m`, `16 * n`, sequential loops) accurately
/// against `max_work_iters` instead of multiplying distinct parameter names once (`B7` / Claude `M3`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkTerm {
    /// Dynamic `len` parameter names multiplied together by this loop nest (with multiplicity).
    #[serde(default)]
    pub factors: Vec<String>,
    /// Product of enclosing compile-time constant loop bounds (`>= 1`).
    #[serde(default = "default_work_mult")]
    pub const_mult: u64,
}

fn default_work_mult() -> u64 {
    1
}

/// Structured metadata extracted from a `.kp` AST for host SDK marshalling and parallel dispatch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelDslMetadata {
    /// Declared parameter names in exact `kernel f(...)` source signature order.
    #[serde(default)]
    pub param_order: Vec<String>,
    /// Map from pointer parameter name to DSL dtype (`"f32"`, `"u32"`, `"f64"`, `"u8"`).
    #[serde(default)]
    pub ptr_dtypes: BTreeMap<String, String>,
    /// Names of `f64` scalar parameters (encoded as IEEE-754 u64 bits in `ContextStruct`).
    #[serde(default)]
    pub f64_scalars: Vec<String>,
    /// Whether the kernel returns `f64` (encoded as IEEE-754 u64 bits in `rax`).
    #[serde(default)]
    pub returns_f64: bool,
    /// Associative reduction kind (`"sum_f32"`, `"min_f32"`, `"max_f32"`, `"sum_f64"`,
    /// `"min_f64"`, `"max_f64"`, `"sum_u64"`) when safe to split in parallel.
    #[serde(default)]
    pub reduce_op: Option<String>,
    /// Exact `len` parameter governing the parallelizable reduction loop.
    #[serde(default)]
    pub reduce_len_param: Option<String>,
    /// Mutable output pointer names populated by `emit(out, ...)` in a single-loop compaction kernel.
    #[serde(default)]
    pub compact_ptrs: Vec<String>,
    /// Exact `len` parameter governing the parallelizable compaction loop.
    #[serde(default)]
    pub compact_len_param: Option<String>,
    /// Exact `len` parameter safe to split for `void` elementwise parallel dispatch.
    #[serde(default)]
    pub auto_parallel_void_param: Option<String>,
    /// True when a `void` kernel cannot be safely split in parallel across 1D chunks.
    #[serde(default)]
    pub void_parallel_forbidden: bool,
    /// Mutable output pointer names proven to be unconditionally written at every element `0..len_param`.
    #[serde(default)]
    pub full_overwrite_outputs: Vec<String>,
    /// Whether the kernel requested non-temporal `streaming` stores (`vmovntps` / `vmovntdq`).
    #[serde(default)]
    pub streaming: bool,
    /// Structural sum-of-products loop work polynomial extracted from the inlined AST.
    #[serde(default)]
    pub work_terms: Vec<WorkTerm>,
}

#[derive(Debug, Default)]
struct LoopScan {
    has_scatter: bool,
    has_emit: bool,
    emit_count: usize,
    has_for_rows: bool,
    has_store: bool,
    has_nonzero_outer_offset: bool,
    has_dyn_offset: bool,
    has_const_index: bool,
    has_dynamic_gather_mask: bool,
    has_early_exit: bool,
    has_bare_outer_var: bool,
    /// Bare `Expr::Var` names read anywhere in the scanned region (used to catch split-length dependence).
    var_reads: BTreeSet<String>,
    /// All array names read anywhere in the scanned region (Index or GatherMasked).
    read_arrays: BTreeSet<String>,
    /// Arrays accessed via `gather_masked(table, ...)` or via an index other than `outer_var`
    /// (including inner-loop indices or constant indices).
    non_outer_arrays: BTreeSet<String>,
    /// Arrays written via `Store` with `index != outer_var || offset != 0`.
    bad_store_arrays: BTreeSet<String>,
    /// Arrays written via `Store` at any nesting depth.
    stored_arrays: BTreeSet<String>,
    /// Arrays written via `EmitIf`.
    emit_arrays: Vec<String>,
}

fn scan_expr(expr: &Expr, outer_var: &str, scan: &mut LoopScan) {
    match expr {
        Expr::FloatLit(_) | Expr::U32Lit(_) => {}
        Expr::Var(v) => {
            scan.var_reads.insert(v.clone());
            if v == outer_var {
                scan.has_bare_outer_var = true;
            }
        }
        Expr::Index { array, index, offset } => {
            scan.read_arrays.insert(array.clone());
            if index == "__const_zero__" {
                scan.has_const_index = true;
                scan.non_outer_arrays.insert(array.clone());
            } else if index == outer_var {
                match offset {
                    IndexOffset::Const(0) => {}
                    IndexOffset::Const(_) => {
                        scan.has_nonzero_outer_offset = true;
                    }
                    IndexOffset::Var(_) => {
                        scan.has_dyn_offset = true;
                    }
                }
            } else {
                // Indexed by an inner loop variable (constant-unrolled or dynamic)
                scan.non_outer_arrays.insert(array.clone());
                if matches!(offset, IndexOffset::Var(_)) {
                    scan.has_dyn_offset = true;
                }
            }
        }
        Expr::GatherMasked {
            table,
            idx_array,
            index,
            offset,
            const_mask,
        } => {
            scan.read_arrays.insert(table.clone());
            scan.read_arrays.insert(idx_array.clone());
            scan.non_outer_arrays.insert(table.clone());
            if const_mask.is_none() {
                scan.has_dynamic_gather_mask = true;
            }
            if index != outer_var {
                scan.non_outer_arrays.insert(idx_array.clone());
            } else if *offset != 0 {
                scan.has_nonzero_outer_offset = true;
            }
        }
        Expr::Unary { expr, .. } => scan_expr(expr, outer_var, scan),
        Expr::Binary { lhs, rhs, .. } => {
            scan_expr(lhs, outer_var, scan);
            scan_expr(rhs, outer_var, scan);
        }
        Expr::Call { args, .. } => {
            for a in args {
                scan_expr(a, outer_var, scan);
            }
        }
    }
}

fn scan_stmts(stmts: &[Stmt], outer_var: &str, scan: &mut LoopScan) {
    scan_stmts_inner(stmts, outer_var, false, scan);
}

fn scan_stmts_inner(stmts: &[Stmt], outer_var: &str, in_nested_loop: bool, scan: &mut LoopScan) {
    for st in stmts {
        match st {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } => {
                scan_expr(expr, outer_var, scan);
            }
            Stmt::Return { expr } => {
                scan.has_early_exit = true;
                scan_expr(expr, outer_var, scan);
            }
            Stmt::Store {
                array,
                index,
                offset,
                expr,
            } => {
                scan.has_store = true;
                scan.stored_arrays.insert(array.clone());
                if index != outer_var || *offset != 0 {
                    scan.bad_store_arrays.insert(array.clone());
                    if index == outer_var && *offset != 0 {
                        scan.has_nonzero_outer_offset = true;
                    }
                }
                scan_expr(expr, outer_var, scan);
            }
            Stmt::For { var: inner_var, bound, body } => {
                if let LoopBound::Param { name, .. } = bound {
                    // An inner loop bounded by `lp` makes each outer iteration depend on full `lp`,
                    // so splitting `lp` across workers would silently compute 1/T of the true work!
                    scan.var_reads.insert(name.clone());
                }
                let eff_outer = if inner_var == outer_var { "__shadowed__" } else { outer_var };
                if matches!(bound, LoopBound::Const(_)) {
                    // Constant inner loops that index another array `w[s]` create runtime `len >= C` guards.
                    // We detect those via `non_outer_arrays` + `has_const_index` below.
                    let mut inner_scan = LoopScan::default();
                    scan_stmts_inner(body, eff_outer, true, &mut inner_scan);
                    if !inner_scan.non_outer_arrays.is_empty() {
                        scan.has_const_index = true;
                    }
                }
                scan_stmts_inner(body, eff_outer, true, scan);
            }
            Stmt::ForRows { var: inner_var, body, .. } => {
                scan.has_for_rows = true;
                let eff_outer = if inner_var == outer_var { "__shadowed__" } else { outer_var };
                scan_stmts_inner(body, eff_outer, true, scan);
            }
            Stmt::EmitIf { cond, array, expr } => {
                scan.has_emit = true;
                // An `emit(...)` inside a nested loop can emit > 1 element per outer iteration,
                // violating the `0 <= count <= chunk_len` invariant required for parallel compaction.
                scan.emit_count += if in_nested_loop { 2 } else { 1 };
                if !scan.emit_arrays.contains(array) {
                    scan.emit_arrays.push(array.clone());
                }
                scan_expr(cond, outer_var, scan);
                scan_expr(expr, outer_var, scan);
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr(cond, outer_var, scan);
                scan_stmts_inner(then_body, outer_var, in_nested_loop, scan);
                scan_stmts_inner(else_body, outer_var, in_nested_loop, scan);
            }
            Stmt::ScatterAddMasked {
                array,
                idx_array,
                index,
                offset,
                value,
                const_mask,
            } => {
                scan.has_scatter = true;
                scan.non_outer_arrays.insert(array.clone());
                if const_mask.is_none() {
                    scan.has_dynamic_gather_mask = true;
                }
                if index != outer_var {
                    scan.non_outer_arrays.insert(idx_array.clone());
                } else if *offset != 0 {
                    scan.has_nonzero_outer_offset = true;
                }
                scan_expr(value, outer_var, scan);
            }
            Stmt::Break => {
                scan.has_early_exit = true;
            }
        }
    }
}

fn collect_work_terms(
    stmts: &[Stmt],
    active_factors: &mut Vec<String>,
    active_const: u64,
    out: &mut Vec<WorkTerm>,
) -> bool {
    let mut found_loop = false;
    for st in stmts {
        match st {
            Stmt::For { bound, body, .. } => {
                found_loop = true;
                match bound {
                    LoopBound::Param { name, .. } => {
                        active_factors.push(name.clone());
                        let had_child = collect_work_terms(body, active_factors, active_const, out);
                        if !had_child {
                            out.push(WorkTerm {
                                factors: active_factors.clone(),
                                const_mult: active_const,
                            });
                        }
                        active_factors.pop();
                    }
                    LoopBound::Const(c) => {
                        let next_const = active_const.saturating_mul((*c).max(1));
                        let had_child = collect_work_terms(body, active_factors, next_const, out);
                        if !had_child {
                            out.push(WorkTerm {
                                factors: active_factors.clone(),
                                const_mult: next_const,
                            });
                        }
                    }
                }
            }
            Stmt::ForRows { total_param, body, .. } => {
                found_loop = true;
                active_factors.push(total_param.clone());
                let had_child = collect_work_terms(body, active_factors, active_const, out);
                if !had_child {
                    out.push(WorkTerm {
                        factors: active_factors.clone(),
                        const_mult: active_const,
                    });
                }
                active_factors.pop();
            }
            Stmt::IfElse { then_body, else_body, .. } => {
                let a = collect_work_terms(then_body, active_factors, active_const, out);
                let b = collect_work_terms(else_body, active_factors, active_const, out);
                found_loop |= a || b;
            }
            _ => {}
        }
    }
    found_loop
}

fn expr_structurally_eq(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::FloatLit(x), Expr::FloatLit(y)) => x.to_bits() == y.to_bits(),
        (Expr::U32Lit(x), Expr::U32Lit(y)) => x == y,
        (Expr::Var(x), Expr::Var(y)) => x == y,
        (
            Expr::Index { array: a1, index: i1, offset: o1 },
            Expr::Index { array: a2, index: i2, offset: o2 },
        ) => {
            a1 == a2
                && i1 == i2
                && match (o1, o2) {
                    (IndexOffset::Const(c1), IndexOffset::Const(c2)) => c1 == c2,
                    (IndexOffset::Var(v1), IndexOffset::Var(v2)) => v1 == v2,
                    _ => false,
                }
        }
        (
            Expr::GatherMasked { table: t1, idx_array: i1, index: x1, offset: o1, const_mask: m1 },
            Expr::GatherMasked { table: t2, idx_array: i2, index: x2, offset: o2, const_mask: m2 },
        ) => t1 == t2 && i1 == i2 && x1 == x2 && o1 == o2 && m1 == m2,
        (
            Expr::Unary { op: o1, expr: e1 },
            Expr::Unary { op: o2, expr: e2 },
        ) => o1 == o2 && expr_structurally_eq(e1, e2),
        (
            Expr::Binary { op: o1, lhs: l1, rhs: r1 },
            Expr::Binary { op: o2, lhs: l2, rhs: r2 },
        ) => o1 == o2 && expr_structurally_eq(l1, l2) && expr_structurally_eq(r1, r2),
        (
            Expr::Call { name: n1, args: a1 },
            Expr::Call { name: n2, args: a2 },
        ) => {
            n1 == n2
                && a1.len() == a2.len()
                && a1.iter().zip(a2.iter()).all(|(x, y)| expr_structurally_eq(x, y))
        }
        _ => false,
    }
}

fn expr_reads_var(expr: &Expr, target: &str) -> bool {
    match expr {
        Expr::Var(v) => v == target,
        Expr::Unary { expr, .. } => expr_reads_var(expr, target),
        Expr::Binary { lhs, rhs, .. } => expr_reads_var(lhs, target) || expr_reads_var(rhs, target),
        Expr::Call { args, .. } => args.iter().any(|a| expr_reads_var(a, target)),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReduceKind {
    Sum,
    Min,
    Max,
}

fn detect_simple_reduction(
    body: &[Stmt],
    acc: &str,
    ret: RetType,
) -> Option<ReduceKind> {
    if ret == RetType::U64 {
        // Pure `u8 -> u64` counting reduction: `if <cond> { acc = acc + 1 }`
        let mut found_inc = false;
        for st in body {
            match st {
                Stmt::Let { name, expr, .. } => {
                    if name == acc || expr_reads_var(expr, acc) {
                        return None;
                    }
                }
                Stmt::IfElse {
                    cond,
                    then_body,
                    else_body,
                } if else_body.is_empty() && then_body.len() == 1 => {
                    if expr_reads_var(cond, acc) {
                        return None;
                    }
                    let is_one = |e: &Expr| {
                        matches!(e, Expr::U32Lit(1))
                            || matches!(e, Expr::FloatLit(v) if *v == 1.0)
                    };
                    let ok = match &then_body[0] {
                        Stmt::Assign {
                            name,
                            expr: Expr::Binary { op: BinOp::Add, lhs, rhs },
                        } if name == acc => {
                            (matches!(lhs.as_ref(), Expr::Var(v) if v == acc) && is_one(rhs))
                                || (matches!(rhs.as_ref(), Expr::Var(v) if v == acc) && is_one(lhs))
                        }
                        _ => false,
                    };
                    if !ok || found_inc {
                        return None;
                    }
                    found_inc = true;
                }
                _ => return None,
            }
        }
        return if found_inc { Some(ReduceKind::Sum) } else { None };
    }

    // Float reduction (`f32` or `f64`): inspect straight-line statements, pure local `IfElse`s,
    // and nested guarded additive reductions (`if c1 { let t = ...; if c2 { acc = acc + t; } }`).
    fn mentions_acc(stmts: &[Stmt], acc: &str) -> bool {
        for s in stmts {
            match s {
                Stmt::Let { name, expr, .. } | Stmt::Assign { name, expr } => {
                    if name == acc || expr_reads_var(expr, acc) {
                        return true;
                    }
                }
                Stmt::Store { expr, .. } | Stmt::Return { expr } => {
                    if expr_reads_var(expr, acc) {
                        return true;
                    }
                }
                Stmt::EmitIf { cond, expr, .. } => {
                    if expr_reads_var(cond, acc) || expr_reads_var(expr, acc) {
                        return true;
                    }
                }
                Stmt::IfElse {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if expr_reads_var(cond, acc)
                        || mentions_acc(then_body, acc)
                        || mentions_acc(else_body, acc)
                    {
                        return true;
                    }
                }
                Stmt::For { body, .. } | Stmt::ForRows { body, .. } => {
                    if mentions_acc(body, acc) {
                        return true;
                    }
                }
                Stmt::ScatterAddMasked { value, .. } => {
                    if expr_reads_var(value, acc) {
                        return true;
                    }
                }
                Stmt::Break => {}
            }
        }
        false
    }

    fn is_guarded_float_sum_if(
        cond: &Expr,
        then_body: &[Stmt],
        else_body: &[Stmt],
        acc: &str,
    ) -> bool {
        if !else_body.is_empty() || then_body.is_empty() || expr_reads_var(cond, acc) {
            return false;
        }
        let Some((last, prefix)) = then_body.split_last() else {
            return false;
        };
        let mut local_vars = std::collections::BTreeSet::new();
        for st in prefix {
            match st {
                Stmt::Let { name, expr, .. } => {
                    if name == acc || expr_reads_var(expr, acc) {
                        return false;
                    }
                    local_vars.insert(name.clone());
                }
                Stmt::Assign { name, expr } => {
                    if name == acc || !local_vars.contains(name) || expr_reads_var(expr, acc) {
                        return false;
                    }
                }
                Stmt::IfElse {
                    cond: ic,
                    then_body: it,
                    else_body: ie,
                } => {
                    if expr_reads_var(ic, acc) || mentions_acc(it, acc) || mentions_acc(ie, acc) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        match last {
            Stmt::Assign {
                name,
                expr: Expr::Binary { op: BinOp::Add, lhs, rhs },
            } if name == acc => {
                (matches!(lhs.as_ref(), Expr::Var(v) if v == acc) && !expr_reads_var(rhs, acc))
                    || (matches!(rhs.as_ref(), Expr::Var(v) if v == acc) && !expr_reads_var(lhs, acc))
            }
            Stmt::IfElse {
                cond: ic,
                then_body: it,
                else_body: ie,
            } => is_guarded_float_sum_if(ic, it, ie, acc),
            _ => false,
        }
    }

    let mut found: Option<ReduceKind> = None;
    for st in body {
        match st {
            Stmt::Assign { name, expr } if name == acc => {
                let (op, other) = match expr {
                    Expr::Binary {
                        op: BinOp::Add,
                        lhs,
                        rhs,
                    } if matches!(lhs.as_ref(), Expr::Var(v) if v == acc) => {
                        (ReduceKind::Sum, rhs.as_ref())
                    }
                    Expr::Binary {
                        op: BinOp::Add,
                        lhs,
                        rhs,
                    } if matches!(rhs.as_ref(), Expr::Var(v) if v == acc) => {
                        (ReduceKind::Sum, lhs.as_ref())
                    }
                    Expr::Call { name: cname, args }
                        if cname == "min"
                            && args.len() == 2
                            && matches!(&args[0], Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Min, &args[1])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "min"
                            && args.len() == 2
                            && matches!(&args[1], Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Min, &args[0])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "max"
                            && args.len() == 2
                            && matches!(&args[0], Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Max, &args[1])
                    }
                    Expr::Call { name: cname, args }
                        if cname == "max"
                            && args.len() == 2
                            && matches!(&args[1], Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Max, &args[0])
                    }
                    _ => return None,
                };
                if expr_reads_var(other, acc) {
                    return None;
                }
                if let Some(prev) = found {
                    if prev != op {
                        return None;
                    }
                } else {
                    found = Some(op);
                }
            }
            Stmt::Let { name, expr, .. } => {
                if name == acc || expr_reads_var(expr, acc) {
                    return None;
                }
            }
            Stmt::Assign { expr, .. } | Stmt::Store { expr, .. } | Stmt::Return { expr } => {
                if expr_reads_var(expr, acc) {
                    return None;
                }
            }
            Stmt::For { body: ibody, .. } => {
                // Inner loop cannot read or write the outer reduction accumulator
                if mentions_acc(ibody, acc) {
                    return None;
                }
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                // 0. Pure local-only `if/else` (e.g. inlined helper branching) that never touches `acc`
                if !expr_reads_var(cond, acc)
                    && !mentions_acc(then_body, acc)
                    && !mentions_acc(else_body, acc)
                {
                    continue;
                }
                // 1. Guarded (possibly nested) additive reduction: `if c1 { ...; acc = acc + term }` (Sum)
                if is_guarded_float_sum_if(cond, then_body, else_body, acc) {
                    if let Some(prev) = found {
                        if prev != ReduceKind::Sum {
                            return None;
                        }
                    } else {
                        found = Some(ReduceKind::Sum);
                    }
                    continue;
                }
                if !else_body.is_empty() || then_body.len() != 1 || ret == RetType::F64 {
                    return None;
                }
                // 2. Recognize branchless `if expr < acc { acc = expr }` (Min) or `if expr > acc { acc = expr }` (Max)
                let (op, cmp_other) = match cond {
                    Expr::Binary { op: BinOp::Lt, lhs, rhs }
                        if matches!(rhs.as_ref(), Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Min, lhs.as_ref())
                    }
                    Expr::Binary { op: BinOp::Gt, lhs, rhs }
                        if matches!(lhs.as_ref(), Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Min, rhs.as_ref())
                    }
                    Expr::Binary { op: BinOp::Gt, lhs, rhs }
                        if matches!(rhs.as_ref(), Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Max, lhs.as_ref())
                    }
                    Expr::Binary { op: BinOp::Lt, lhs, rhs }
                        if matches!(lhs.as_ref(), Expr::Var(v) if v == acc) =>
                    {
                        (ReduceKind::Max, rhs.as_ref())
                    }
                    _ => return None,
                };
                if expr_reads_var(cmp_other, acc) {
                    return None;
                }
                let ok = match &then_body[0] {
                    Stmt::Assign { name, expr } if name == acc => expr_structurally_eq(expr, cmp_other),
                    _ => false,
                };
                if !ok {
                    return None;
                }
                if let Some(prev) = found {
                    if prev != op {
                        return None;
                    }
                } else {
                    found = Some(op);
                }
            }
            Stmt::EmitIf { .. }
            | Stmt::ScatterAddMasked { .. }
            | Stmt::ForRows { .. }
            | Stmt::Break => return None,
        }
    }
    found
}

fn eval_const_init(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::FloatLit(v) if v.is_finite() => Some(*v),
        Expr::U32Lit(v) => Some(*v as f64),
        Expr::Unary { op: UnOp::Neg, expr } => match expr.as_ref() {
            Expr::FloatLit(v) if v.is_finite() => Some(-*v),
            _ => None,
        },
        _ => None,
    }
}

/// Extract authoritative AST metadata from a parsed `.kp` `Program`.
pub fn extract_kernel_metadata(prog: &Program) -> KernelDslMetadata {
    let inlined_owned;
    let mut inline_failed = false;
    let prog = if prog.helpers.is_empty() {
        prog
    } else {
        match crate::codegen::inline_helper_fns(prog) {
            Ok(p) => {
                inlined_owned = p;
                &inlined_owned
            }
            Err(_) => {
                inline_failed = true;
                prog
            }
        }
    };
    let k = &prog.kernel;
    let mut meta = KernelDslMetadata {
        returns_f64: k.ret == RetType::F64,
        streaming: prog.streaming,
        ..KernelDslMetadata::default()
    };

    struct ArrDecl<'a> {
        name: &'a str,
        mutable: bool,
        len_param: &'a str,
    }
    let mut arrays: BTreeMap<&str, ArrDecl<'_>> = BTreeMap::new();
    let mut rw_arrays: Vec<&ArrDecl<'_>> = Vec::new();
    let mut len_params: BTreeSet<&str> = BTreeSet::new();

    for p in &k.params {
        meta.param_order.push(p.name().to_string());
        match p {
            KernelParam::Array {
                name,
                elem_ty,
                mutable,
                len_param,
            } => {
                let dt = match elem_ty {
                    ElemTy::F32 => "f32",
                    ElemTy::U32 => "u32",
                    ElemTy::F64 => "f64",
                    ElemTy::U8 => "u8",
                };
                meta.ptr_dtypes.insert(name.clone(), dt.to_string());
                arrays.insert(
                    name.as_str(),
                    ArrDecl {
                        name: name.as_str(),
                        mutable: *mutable,
                        len_param: len_param.as_str(),
                    },
                );
            }
            KernelParam::Len { name, .. } => {
                len_params.insert(name.as_str());
            }
            KernelParam::ScalarF64 { name } => {
                meta.f64_scalars.push(name.clone());
            }
            KernelParam::ScalarF32 { .. } => {}
        }
    }
    for a in arrays.values() {
        if a.mutable {
            rw_arrays.push(a);
        }
    }

    // Helper: check whether splitting `lp` across workers is alias/table-safe:
    // Every array accessed via `gather_masked(table, ...)` or via an index other than `outer_var`
    // MUST NOT share `len_param == lp` (fixes `C1` and N-body `for s in 0..n`!), and `lp` must
    // not be referenced as a scalar value inside the loop body.
    let split_lp_safe = |lp: &str, scan: &LoopScan| -> bool {
        if !len_params.contains(lp) {
            return false;
        }
        if scan.has_scatter
            || scan.has_for_rows
            || scan.has_nonzero_outer_offset
            || scan.has_dyn_offset
            || scan.has_bare_outer_var
            || scan.var_reads.contains(lp)
        {
            return false;
        }
        for arr_name in &scan.non_outer_arrays {
            if let Some(ad) = arrays.get(arr_name.as_str()) {
                if ad.len_param == lp {
                    return false;
                }
            }
        }
        true
    };

    // Helper: verify leading hoisted immutable scalar `let` statements before a loop have no
    // mutable state, no array accesses, and no dependence on split length `lp`.
    let pure_hoisted_lets = |stmts: &[Stmt], lp: &str| -> bool {
        for st in stmts {
            let Stmt::Let { mutable: false, expr, .. } = st else {
                return false;
            };
            let mut s = LoopScan::default();
            scan_expr(expr, "__none__", &mut s);
            if !s.non_outer_arrays.is_empty()
                || s.has_const_index
                || s.has_dynamic_gather_mask
                || s.var_reads.contains(lp)
            {
                return false;
            }
        }
        true
    };

    if inline_failed {
        meta.void_parallel_forbidden = true;
        return meta;
    }

    // 1. Void auto-parallel analysis (fixes `C1` & `C12`)
    if k.ret == RetType::Void {
        let mut eligible_lp: Option<String> = None;
        if let Some((last, prefix)) = k.body.split_last() {
            if let Stmt::For {
                var,
                bound: LoopBound::Param { name: lp, sub_const: 0 },
                body,
            } = last
            {
                if pure_hoisted_lets(prefix, lp) {
                    let mut scan = LoopScan::default();
                    scan_stmts(body, var, &mut scan);
                    let all_rw_match_lp = !rw_arrays.is_empty()
                        && rw_arrays.iter().all(|a| a.len_param == lp.as_str());
                    let all_stores_ok = scan.bad_store_arrays.is_empty()
                        && scan.stored_arrays.iter().all(|a| {
                            arrays
                                .get(a.as_str())
                                .is_some_and(|ad| ad.mutable && ad.len_param == lp.as_str())
                        });
                    if !scan.has_emit
                        && all_rw_match_lp
                        && all_stores_ok
                        && split_lp_safe(lp, &scan)
                    {
                        eligible_lp = Some(lp.clone());
                    }
                }
            }
        }
        if let Some(lp) = eligible_lp {
            meta.auto_parallel_void_param = Some(lp);
            meta.void_parallel_forbidden = false;
        } else {
            meta.void_parallel_forbidden = true;
        }
    }

    // 2. Reduction auto-parallel analysis (fixes `C1` & `C10`; disabled under `fp exact` so
    //    parallel chunking cannot reassociate bit-exact sequential IEEE-754 reductions!)
    if prog.fp_policy != kproof_spec::FpPolicy::ExactBits
        && matches!(k.ret, RetType::F32 | RetType::F64 | RetType::U64)
        && rw_arrays.is_empty()
        && k.body.len() >= 3
    {
        let n_st = k.body.len();
        let pre_lets = &k.body[..n_st - 3];
        if let (
            Stmt::Let {
                name: acc_name,
                mutable: true,
                expr: init_expr,
            },
            Stmt::For {
                var,
                bound: LoopBound::Param { name: lp, sub_const: 0 },
                body,
            },
            Stmt::Return {
                expr: Expr::Var(rname),
            },
        ) = (&k.body[n_st - 3], &k.body[n_st - 2], &k.body[n_st - 1])
        {
            if rname == acc_name && pure_hoisted_lets(pre_lets, lp) {
                if let Some(init_v) = eval_const_init(init_expr) {
                    let mut scan = LoopScan::default();
                    scan_stmts(body, var, &mut scan);
                    let any_arr_uses_lp = arrays.values().any(|a| a.len_param == lp.as_str());
                    if any_arr_uses_lp
                        && !scan.has_emit
                        && !scan.has_store
                        && split_lp_safe(lp, &scan)
                    {
                        if let Some(rkind) = detect_simple_reduction(body, acc_name, k.ret) {
                            // Sum is only split-invariant when initialized to 0.0 (otherwise
                            // each worker chunk would add `init_v` once!). Min/Max are idempotent.
                            let init_ok = rkind != ReduceKind::Sum || init_v == 0.0;
                            if init_ok {
                                let op_str = match (rkind, k.ret) {
                                    (ReduceKind::Sum, RetType::F32) => "sum_f32",
                                    (ReduceKind::Min, RetType::F32) => "min_f32",
                                    (ReduceKind::Max, RetType::F32) => "max_f32",
                                    (ReduceKind::Sum, RetType::F64) => "sum_f64",
                                    (ReduceKind::Min, RetType::F64) => "min_f64",
                                    (ReduceKind::Max, RetType::F64) => "max_f64",
                                    (ReduceKind::Sum, RetType::U64) => "sum_u64",
                                    _ => "",
                                };
                                if !op_str.is_empty() {
                                    meta.reduce_op = Some(op_str.to_string());
                                    meta.reduce_len_param = Some(lp.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Stream compaction analysis (`if cond { emit(out, ...) } -> u64`)
    if k.ret == RetType::U64 && meta.reduce_op.is_none() {
        if let Some((last, prefix)) = k.body.split_last() {
            if let Stmt::For {
                var,
                bound: LoopBound::Param { name: lp, sub_const: 0 },
                body,
            } = last
            {
                if pure_hoisted_lets(prefix, lp) {
                    let mut scan = LoopScan::default();
                    scan_stmts(body, var, &mut scan);
                    // Require exactly ONE emit site per iteration so `0 <= count <= chunk_len` holds unconditionally!
                    let all_rw_are_emits = scan.emit_count == 1
                        && !rw_arrays.is_empty()
                        && !scan.emit_arrays.is_empty()
                        && !scan.has_store
                        && scan.emit_arrays.iter().all(|e| {
                            arrays
                                .get(e.as_str())
                                .is_some_and(|ad| ad.mutable && ad.len_param == lp.as_str())
                        })
                        && rw_arrays.iter().all(|a| {
                            a.len_param == lp.as_str()
                                && scan.emit_arrays.iter().any(|e| e == a.name)
                        });
                    if all_rw_are_emits && split_lp_safe(lp, &scan) {
                        meta.compact_ptrs = scan.emit_arrays;
                        meta.compact_len_param = Some(lp.clone());
                    }
                }
            }
        }
    }

    // 4. Full-overwrite output analysis (for safe `run_new()` allocation — fixes `S10` / Codex #5).
    // An output array `out` (with `len_param == lp`) is guaranteed fully overwritten iff there is a
    // top-level `for i in 0..lp` (sub_const == 0) that:
    //   - never skips due to dynamic gather table empty check (`has_dynamic_gather_mask`)
    //   - never skips due to const-indexed array length check (`has_const_index`)
    //   - never skips trailing elements due to stencil/sliding offsets (`has_nonzero_outer_offset` / `has_dyn_offset`)
    //   - contains an unconditional top-level `Stmt::Store { array: out, index: i, offset: 0, .. }`
    // Note: we also check that NO top-level dynamic gather exists anywhere in the kernel, because
    // `codegen.rs` emits `test tlen, tlen; je done` in `entry:` before ANY loop runs!
    let mut global_has_dyn_gather = false;
    for st in &k.body {
        let mut s = LoopScan::default();
        scan_stmts(std::slice::from_ref(st), "__none__", &mut s);
        if s.has_dynamic_gather_mask {
            global_has_dyn_gather = true;
            break;
        }
    }
    if !global_has_dyn_gather {
        let mut guaranteed = BTreeSet::new();
        // Track any output array read before being unconditionally overwritten so read-modify-write
        // kernels (`out[i] = out[i] + x[i]`) NEVER receive uninitialized `np.empty` heap buffers!
        let mut tainted_reads = BTreeSet::new();
        for st in &k.body {
            if let Stmt::For {
                var,
                bound: LoopBound::Param { name: lp, sub_const: 0 },
                body,
            } = st
            {
                let mut scan = LoopScan::default();
                scan_stmts(body, var, &mut scan);
                let loop_runs_all_elems = !scan.has_nonzero_outer_offset
                    && !scan.has_dyn_offset
                    && !scan.has_const_index
                    && !scan.has_dynamic_gather_mask
                    && !scan.has_early_exit;
                if loop_runs_all_elems {
                    let mut loop_tainted = tainted_reads.clone();
                    for bst in body {
                        let mut bs = LoopScan::default();
                        scan_stmts(std::slice::from_ref(bst), var, &mut bs);
                        if let Stmt::Store {
                            array,
                            index,
                            offset: 0,
                            expr,
                        } = bst
                        {
                            let mut rhs_scan = LoopScan::default();
                            scan_expr(expr, var, &mut rhs_scan);
                            if index == var
                                && !loop_tainted.contains(array)
                                && !rhs_scan.read_arrays.contains(array)
                            {
                                if let Some(ad) = arrays.get(array.as_str()) {
                                    if ad.mutable && ad.len_param == lp.as_str() {
                                        guaranteed.insert(array.clone());
                                    }
                                }
                            }
                        }
                        loop_tainted.extend(bs.read_arrays);
                    }
                }
                tainted_reads.extend(scan.read_arrays);
            } else {
                let mut s = LoopScan::default();
                scan_stmts(std::slice::from_ref(st), "__none__", &mut s);
                tainted_reads.extend(s.read_arrays);
            }
        }
        // Preserve declared parameter order
        for p in &k.params {
            if let KernelParam::Array { name, mutable: true, .. } = p {
                if guaranteed.contains(name) {
                    meta.full_overwrite_outputs.push(name.clone());
                }
            }
        }
    }

    // 5. Structural loop-work polynomial (`B7` / Claude `M3`)
    {
        let mut active_factors = Vec::new();
        let _ = collect_work_terms(&k.body, &mut active_factors, 1, &mut meta.work_terms);
    }

    meta
}
