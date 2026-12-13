#![forbid(unsafe_code)]

//! AST for the `.kp` domain-agnostic numeric micro-kernel DSL.

use kproof_spec::FpPolicy;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Avx512,
    Avx2,
}

impl Target {
    pub fn suffix(self) -> &'static str {
        match self {
            Target::Avx512 => "avx512",
            Target::Avx2 => "avx2",
        }
    }

    pub fn vec_lanes(self) -> usize {
        match self {
            Target::Avx512 => 16,
            Target::Avx2 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HelperFnDef {
    pub name: String,
    pub params: Vec<(String, ElemTy)>,
    pub ret_ty: ElemTy,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub fp_policy: FpPolicy,
    pub max_bytes: usize,
    pub streaming: bool,
    pub helpers: Vec<HelperFnDef>,
    pub kernel: KernelDef,
}

#[derive(Debug, Clone)]
pub struct KernelDef {
    pub name: String,
    pub params: Vec<KernelParam>,
    pub ret: RetType,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetType {
    Void,
    F32,
    F64,
    U64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemTy {
    F32,
    U32,
    F64,
    U8,
}

impl ElemTy {
    pub fn byte_size(self) -> u64 {
        match self {
            ElemTy::U8 => 1,
            ElemTy::F32 | ElemTy::U32 => 4,
            ElemTy::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelParam {
    Array {
        name: String,
        elem_ty: ElemTy,
        mutable: bool,
        len_param: String,
    },
    Len {
        name: String,
        min_u64: u64,
        max_u64: u64,
    },
    ScalarF32 {
        name: String,
    },
    ScalarF64 {
        name: String,
    },
}

impl KernelParam {
    pub fn name(&self) -> &str {
        match self {
            KernelParam::Array { name, .. }
            | KernelParam::Len { name, .. }
            | KernelParam::ScalarF32 { name }
            | KernelParam::ScalarF64 { name } => name,
        }
    }
}

#[derive(Debug, Clone)]
pub enum LoopBound {
    /// `0..n` or `0..(n - k)` where `n` is a `len` parameter and `sub_const >= 0`.
    Param { name: String, sub_const: u64 },
    /// Compile-time small constant bound `0..16` (unrolled cleanly at compile time for FIR/stencils).
    Const(u64),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        mutable: bool,
        expr: Expr,
    },
    Assign {
        name: String,
        expr: Expr,
    },
    Store {
        array: String,
        index: String,
        offset: u64,
        expr: Expr,
    },
    For {
        var: String,
        bound: LoopBound,
        body: Vec<Stmt>,
    },
    /// Fused depth-2 2D row-slab loop:
    /// `for_rows i in 0..total step stride width inner_w { ... }`
    /// Executes an entire multi-row 2D stencil slab in ONE verified depth-2 kernel call (zero per-row FFI calls!).
    ForRows {
        var: String,
        total_param: String,
        stride_param: String,
        width_param: String,
        body: Vec<Stmt>,
    },
    /// Stream compaction: `if cond { emit(out, expr) }` -> AVX-512 `vpcompressd` / AVX2 SIMD compaction!
    EmitIf {
        cond: Expr,
        array: String,
        expr: Expr,
    },
    /// Structured branchless SIMD conditional (`if cond { ... } else { ... }`) lowered to `select(...)`.
    IfElse {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    /// Verified branchless masked indirect scatter-add:
    /// `scatter_add_masked(hist, idx[i], val)` -> `hist[idx[i] & (hist_len - 1)] += val`,
    /// or `scatter_add_masked(hist, idx[i], val, C)` -> `hist[idx[i] & C] += val` (enforcing `hist_len >= C + 1`).
    ScatterAddMasked {
        array: String,
        idx_array: String,
        index: String,
        offset: u64,
        value: Expr,
        const_mask: Option<u32>,
    },
    Return {
        expr: Expr,
    },
    /// Bounded early exit inside a constant-bound unrolled `for` loop (`for step in 0..K`),
    /// lowered to a branchless per-lane active mask so all SIMD lanes converge independently.
    Break,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    LogAnd,
    LogOr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl BinOp {
    pub fn is_cmp(self) -> bool {
        matches!(
            self,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        )
    }

    pub fn is_bool_op(self) -> bool {
        self.is_cmp() || matches!(self, BinOp::LogAnd | BinOp::LogOr)
    }
}

#[derive(Debug, Clone)]
pub enum Expr {
    FloatLit(f64),
    /// Raw 32-bit unsigned integer / bitmask literal (e.g. `0x85ebca6b`).
    U32Lit(u32),
    Var(String),
    Index {
        array: String,
        index: String,
        /// Optional non-negative constant element offset (e.g. `arr[i + 3]`) or dynamic inner index var (`arr[i + s]`).
        offset: IndexOffset,
    },
    /// Verified branchless masked indirect LUT gather:
    /// `gather_masked(table, idx[i])` -> `table[idx[i] & (table_len - 1)]`,
    /// or `gather_masked(table, idx[i], C)` -> `table[idx[i] & C]` (enforcing `table_len >= C + 1`).
    GatherMasked {
        table: String,
        idx_array: String,
        index: String,
        offset: u64,
        const_mask: Option<u32>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexOffset {
    Const(u64),
    Var(String),
}
