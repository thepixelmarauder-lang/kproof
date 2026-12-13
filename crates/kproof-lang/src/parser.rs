#![forbid(unsafe_code)]

//! Clean recursive-descent parser for `.kp` numeric micro-kernels.

use crate::ast::{
    BinOp, ElemTy, Expr, HelperFnDef, IndexOffset, KernelDef, KernelParam, LoopBound, Program,
    RetType, Stmt, UnOp,
};
use kproof_spec::FpPolicy;

const MAX_EXPR_DEPTH: usize = 80;
const MAX_BLOCK_DEPTH: usize = 16;
const MAX_BIN_CHAIN: usize = 64;
const MAX_EXPR_NODES: usize = 4096;
const MAX_STMTS: usize = 2048;
const MAX_KERNEL_PARAMS: usize = 128;
const MAX_HELPER_FNS: usize = 32;

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    Number(String),
    HexInt(u32),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Semi,
    DotDot,
    DotDotEq,
    Arrow,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    AmpAmp,
    PipePipe,
    Bang,
    Amp,
    Pipe,
    Caret,
    Plus,
    Minus,
    Star,
    Slash,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    Eof,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' || (b == b'/' && i + 1 < n && bytes[i + 1] == b'/') {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok {
                kind: TokKind::Ident(src[start..i].to_string()),
                line,
            });
            continue;
        }
        if b == b'0' && i + 1 < n && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
            let start = i + 2;
            i += 2;
            while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                i += 1;
            }
            let hex_s: String = src[start..i].chars().filter(|&c| c != '_').collect();
            let val = u32::from_str_radix(&hex_s, 16)
                .map_err(|e| format!("line {line}: invalid hex u32 literal '0x{hex_s}': {e}"))?;
            out.push(Tok {
                kind: TokKind::HexInt(val),
                line,
            });
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            if i < n && bytes[i] == b'.' && !(i + 1 < n && bytes[i + 1] == b'.') {
                i += 1;
                while i < n && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                i += 1;
                if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_clean: String = src[start..i].chars().filter(|&c| c != '_').collect();
            out.push(Tok {
                kind: TokKind::Number(num_clean),
                line,
            });
            continue;
        }

        if !b.is_ascii() {
            return Err(format!(
                "line {line}: unexpected non-ASCII byte 0x{b:02x} in `.kp` source"
            ));
        }

        let two = if i + 1 < n { Some(&bytes[i..i + 2]) } else { None };
        let three = if i + 2 < n { Some(&bytes[i..i + 3]) } else { None };

        if three == Some(b"..=".as_slice()) {
            out.push(Tok { kind: TokKind::DotDotEq, line });
            i += 3;
            continue;
        }
        match two {
            Some(b"..") => { out.push(Tok { kind: TokKind::DotDot, line }); i += 2; continue; }
            Some(b"->") => { out.push(Tok { kind: TokKind::Arrow, line }); i += 2; continue; }
            Some(b"==") => { out.push(Tok { kind: TokKind::EqEq, line }); i += 2; continue; }
            Some(b"!=") => { out.push(Tok { kind: TokKind::BangEq, line }); i += 2; continue; }
            Some(b"<=") => { out.push(Tok { kind: TokKind::Le, line }); i += 2; continue; }
            Some(b">=") => { out.push(Tok { kind: TokKind::Ge, line }); i += 2; continue; }
            Some(b"<<") => { out.push(Tok { kind: TokKind::Shl, line }); i += 2; continue; }
            Some(b">>") => { out.push(Tok { kind: TokKind::Shr, line }); i += 2; continue; }
            Some(b"&&") => { out.push(Tok { kind: TokKind::AmpAmp, line }); i += 2; continue; }
            Some(b"||") => { out.push(Tok { kind: TokKind::PipePipe, line }); i += 2; continue; }
            Some(b"+=") => { out.push(Tok { kind: TokKind::PlusEq, line }); i += 2; continue; }
            Some(b"-=") => { out.push(Tok { kind: TokKind::MinusEq, line }); i += 2; continue; }
            Some(b"*=") => { out.push(Tok { kind: TokKind::StarEq, line }); i += 2; continue; }
            Some(b"/=") => { out.push(Tok { kind: TokKind::SlashEq, line }); i += 2; continue; }
            _ => {}
        }

        let kind = match b {
            b'(' => TokKind::LParen,
            b')' => TokKind::RParen,
            b'[' => TokKind::LBracket,
            b']' => TokKind::RBracket,
            b'{' => TokKind::LBrace,
            b'}' => TokKind::RBrace,
            b',' => TokKind::Comma,
            b':' => TokKind::Colon,
            b';' => TokKind::Semi,
            b'=' => TokKind::Eq,
            b'<' => TokKind::Lt,
            b'>' => TokKind::Gt,
            b'&' => TokKind::Amp,
            b'|' => TokKind::Pipe,
            b'!' => TokKind::Bang,
            b'^' => TokKind::Caret,
            b'+' => TokKind::Plus,
            b'-' => TokKind::Minus,
            b'*' => TokKind::Star,
            b'/' => TokKind::Slash,
            other => {
                return Err(format!(
                    "line {line}: unexpected character '{}'",
                    other as char
                ));
            }
        };
        out.push(Tok { kind, line });
        i += 1;
    }

    out.push(Tok { kind: TokKind::Eof, line });
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
    block_depth: usize,
    expr_nodes: usize,
    stmt_count: usize,
}

impl Parser {
    fn bump_expr_node(&mut self) -> Result<(), String> {
        self.expr_nodes += 1;
        if self.expr_nodes > MAX_EXPR_NODES {
            return Err(format!(
                "line {}: total expression node count exceeds limit of {MAX_EXPR_NODES}",
                self.line()
            ));
        }
        Ok(())
    }

    fn bump_stmt(&mut self) -> Result<(), String> {
        self.stmt_count += 1;
        if self.stmt_count > MAX_STMTS {
            return Err(format!(
                "line {}: total statement count exceeds limit of {MAX_STMTS}",
                self.line()
            ));
        }
        Ok(())
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos]
    }

    fn peek2(&self) -> &Tok {
        self.toks
            .get(self.pos + 1)
            .unwrap_or_else(|| self.toks.last().unwrap())
    }

    fn line(&self) -> usize {
        self.peek().line
    }

    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, kind: &TokKind) -> bool {
        if &self.peek().kind == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokKind, msg: &str) -> Result<(), String> {
        if &self.peek().kind == kind {
            self.bump();
            Ok(())
        } else {
            Err(format!(
                "line {}: expected {msg}, got {:?}",
                self.line(),
                self.peek().kind
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<String, String> {
        let ln = self.line();
        match self.bump().kind {
            TokKind::Ident(s) => Ok(s),
            other => Err(format!("line {ln}: expected {what}, got {other:?}")),
        }
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if matches!(&self.peek().kind, TokKind::Ident(s) if s == kw) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), String> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(format!(
                "line {}: expected keyword `{kw}`, got {:?}",
                self.line(),
                self.peek().kind
            ))
        }
    }

    fn peek3(&self) -> &Tok {
        self.toks.get(self.pos + 2).unwrap_or_else(|| self.toks.last().unwrap())
    }

    fn parse_f64(&mut self) -> Result<f64, String> {
        let neg = self.eat(&TokKind::Minus);
        let ln = self.line();
        match self.bump().kind {
            TokKind::Number(s) => {
                let v: f64 = s
                    .parse()
                    .map_err(|e| format!("line {ln}: invalid number '{s}': {e}"))?;
                Ok(if neg { -v } else { v })
            }
            other => Err(format!("line {ln}: expected number, got {other:?}")),
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let ln = self.line();
        match self.bump().kind {
            TokKind::Number(s) => s
                .parse()
                .map_err(|e| format!("line {ln}: invalid integer '{s}': {e}")),
            TokKind::HexInt(v) => Ok(v as u64),
            other => Err(format!("line {ln}: expected integer, got {other:?}")),
        }
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        let mut fp_policy = FpPolicy::MaxRelErr {
            rel: 1e-4,
            abs: 1e-5,
        };
        let mut max_bytes = 16384usize;
        let mut streaming = false;

        let mut helpers: Vec<HelperFnDef> = Vec::new();
        let mut seen_helpers = std::collections::HashSet::new();
        while matches!(
            &self.peek().kind,
            TokKind::Ident(s) if s == "fp" || s == "max_bytes" || s == "streaming" || s == "fn"
        ) {
            if self.eat_kw("fp") {
                if self.eat_kw("exact") {
                    fp_policy = FpPolicy::ExactBits;
                } else if self.eat_kw("rel") {
                    self.expect(&TokKind::LParen, "`(`")?;
                    let rel = self.parse_f64()?;
                    self.expect(&TokKind::Comma, "`,`")?;
                    let abs = self.parse_f64()?;
                    self.expect(&TokKind::RParen, "`)`")?;
                    if !rel.is_finite() || !abs.is_finite() || rel < 0.0 || abs < 0.0 {
                        return Err(format!(
                            "line {}: `fp rel(r, a)` requires finite non-negative tolerances",
                            self.line()
                        ));
                    }
                    fp_policy = FpPolicy::MaxRelErr {
                        rel: if rel == 0.0 { 0.0 } else { rel },
                        abs: if abs == 0.0 { 0.0 } else { abs },
                    };
                } else {
                    return Err(format!(
                        "line {}: expected `exact` or `rel(r, a)` after `fp`",
                        self.line()
                    ));
                }
            } else if self.eat_kw("max_bytes") {
                let mb = self.parse_u64()?;
                if mb == 0 || mb > 65_536 {
                    return Err(format!(
                        "line {}: `max_bytes` {mb} out of allowed range 1..=65536",
                        self.line()
                    ));
                }
                max_bytes = mb as usize;
            } else if self.eat_kw("streaming") {
                streaming = true;
            } else if self.eat_kw("fn") {
                if helpers.len() >= MAX_HELPER_FNS {
                    return Err(format!(
                        "line {}: helper function count exceeds limit of {MAX_HELPER_FNS}",
                        self.line()
                    ));
                }
                let h = self.parse_helper_fn()?;
                if !seen_helpers.insert(h.name.clone()) {
                    return Err(format!(
                        "line {}: duplicate helper function name `{}`",
                        self.line(),
                        h.name
                    ));
                }
                helpers.push(h);
            }
            let _ = self.eat(&TokKind::Semi);
        }

        let kernel = self.parse_kernel()?;
        while self.eat(&TokKind::Semi) {}
        if self.peek().kind != TokKind::Eof {
            return Err(format!(
                "line {}: unexpected trailing token {:?}",
                self.line(),
                self.peek().kind
            ));
        }

        Ok(Program {
            fp_policy,
            max_bytes,
            streaming,
            helpers,
            kernel,
        })
    }

    fn parse_helper_fn(&mut self) -> Result<HelperFnDef, String> {
        let ln = self.line();
        let name = self.expect_ident("helper function name")?;
        const RESERVED_BUILTINS: &[&str] = &[
            "sqrt", "rsqrt", "rcp", "exp", "exp2", "log", "ln", "log2", "pow", "sin", "cos",
            "tanh", "sigmoid", "erf", "floor", "ceil", "round", "trunc", "copysign", "isnan", "isinf",
            "abs", "min", "max", "clamp", "fma", "lerp", "select", "norm_cdf", "norm_pdf",
            "to_f32", "to_i32", "to_u32", "to_u8", "bitcast_f32", "bitcast_u32",
            "u32_add", "u32_sub", "u32_mul", "u32_and", "u32_or", "u32_xor", "u32_shl", "u32_shr",
            "emit", "emit_if", "gather_masked", "scatter_add_masked", "kernel", "fn",
        ];
        if RESERVED_BUILTINS.contains(&name.as_str()) {
            return Err(format!(
                "line {ln}: helper function name `{name}` collides with a reserved builtin/keyword"
            ));
        }
        self.expect(&TokKind::LParen, "`(`")?;
        let mut params = Vec::new();
        let mut seen = std::collections::HashSet::new();
        while self.peek().kind != TokKind::RParen {
            if params.len() >= MAX_KERNEL_PARAMS {
                return Err(format!(
                    "line {}: helper `{name}` parameter count exceeds limit of {MAX_KERNEL_PARAMS}",
                    self.line()
                ));
            }
            let pname = self.expect_ident("helper parameter name")?;
            if !seen.insert(pname.clone()) {
                return Err(format!(
                    "line {}: duplicate helper parameter `{pname}` in `{name}`",
                    self.line()
                ));
            }
            self.expect(&TokKind::Colon, "`:`")?;
            let ty = self.expect_ident("helper parameter type (`f32`, `f64`, `u32`, `u8`)")?;
            let elem_ty = match ty.as_str() {
                "f32" => ElemTy::F32,
                "f64" => ElemTy::F64,
                "u32" => ElemTy::U32,
                "u8" => ElemTy::U8,
                other => {
                    return Err(format!(
                        "line {}: helper `{name}` parameter `{pname}` has unsupported type `{other}` (expected scalar `f32`, `f64`, `u32`, or `u8`)",
                        self.line()
                    ));
                }
            };
            params.push((pname, elem_ty));
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.expect(&TokKind::RParen, "`)`")?;
        let ret_ty = if self.eat(&TokKind::Arrow) {
            let rty = self.expect_ident("helper return type (`f32`, `f64`, `u32`, `u8`)")?;
            match rty.as_str() {
                "f32" => ElemTy::F32,
                "f64" => ElemTy::F64,
                "u32" => ElemTy::U32,
                "u8" => ElemTy::U8,
                other => {
                    return Err(format!(
                        "line {}: helper `{name}` has unsupported return type `{other}` (expected `f32`, `f64`, `u32`, or `u8`)",
                        self.line()
                    ));
                }
            }
        } else {
            ElemTy::F32
        };
        let body = self.parse_block()?;
        Ok(HelperFnDef {
            name,
            params,
            ret_ty,
            body,
        })
    }

    fn parse_kernel(&mut self) -> Result<KernelDef, String> {
        self.expect_kw("kernel")?;
        let name = self.expect_ident("kernel name")?;
        self.expect(&TokKind::LParen, "`(`")?;
        let mut params = Vec::new();
        let mut seen_params = std::collections::HashSet::new();
        while self.peek().kind != TokKind::RParen {
            if params.len() >= MAX_KERNEL_PARAMS {
                return Err(format!(
                    "line {}: kernel parameter count exceeds limit of {MAX_KERNEL_PARAMS}",
                    self.line()
                ));
            }
            let pname = self.expect_ident("parameter name")?;
            if !seen_params.insert(pname.clone()) {
                return Err(format!(
                    "line {}: duplicate parameter name `{pname}`",
                    self.line()
                ));
            }
            self.expect(&TokKind::Colon, "`:`")?;
            let mutable = self.eat_kw("mut");
            let ty = self.expect_ident("parameter type (`f32`, `u32`, `f64`, `u8`, `len`)")?;
            let param = match ty.as_str() {
                "f32" | "u32" | "f64" | "u8" => {
                    let elem_ty = match ty.as_str() {
                        "u32" => ElemTy::U32,
                        "f64" => ElemTy::F64,
                        "u8" => ElemTy::U8,
                        _ => ElemTy::F32,
                    };
                    if self.eat(&TokKind::LBracket) {
                        let len_param = self.expect_ident("length parameter name inside `T[len]`")?;
                        self.expect(&TokKind::RBracket, "`]`")?;
                        KernelParam::Array {
                            name: pname,
                            elem_ty,
                            mutable,
                            len_param,
                        }
                    } else {
                        if mutable || matches!(elem_ty, ElemTy::U32 | ElemTy::U8) {
                            return Err(format!(
                                "line {}: scalar parameter `{pname}` must be immutable `f32` or `f64` (use `len` for integer bounds)",
                                self.line()
                            ));
                        }
                        if elem_ty == ElemTy::F64 {
                            KernelParam::ScalarF64 { name: pname }
                        } else {
                            KernelParam::ScalarF32 { name: pname }
                        }
                    }
                }
                "len" => {
                    if mutable {
                        return Err(format!(
                            "line {}: `len` parameter `{pname}` cannot be `mut`",
                            self.line()
                        ));
                    }
                    let (min_u64, max_u64) = if self.eat(&TokKind::LParen) {
                        let lo = self.parse_u64()?;
                        self.expect(&TokKind::DotDotEq, "`..=`")?;
                        let hi = self.parse_u64()?;
                        if lo > hi {
                            return Err(format!(
                                "line {}: `len` lower bound {lo} exceeds upper bound {hi}",
                                self.line()
                            ));
                        }
                        self.expect(&TokKind::RParen, "`)`")?;
                        (lo, hi)
                    } else {
                        (0, 67_108_864)
                    };
                    KernelParam::Len {
                        name: pname,
                        min_u64,
                        max_u64,
                    }
                }
                other => {
                    return Err(format!(
                        "line {}: unsupported parameter type `{other}` (expected `f32`, `f64`, `f32[n]`, `u32[n]`, `f64[n]`, `u8[n]`, or `len`)",
                        self.line()
                    ));
                }
            };
            params.push(param);
            if !self.eat(&TokKind::Comma) {
                break;
            }
        }
        self.expect(&TokKind::RParen, "`)`")?;

        let ret = if self.eat(&TokKind::Arrow) {
            let rty = self.expect_ident("return type (`void`, `f32`, `f64`, or `u64`)")?;
            match rty.as_str() {
                "void" => RetType::Void,
                "f32" => RetType::F32,
                "f64" => RetType::F64,
                "u64" => RetType::U64,
                other => {
                    return Err(format!(
                        "line {}: unsupported return type `{other}` (expected `void`, `f32`, `f64`, or `u64`)",
                        self.line()
                    ));
                }
            }
        } else {
            RetType::Void
        };

        let body = self.parse_block()?;
        Ok(KernelDef {
            name,
            params,
            ret,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.block_depth += 1;
        if self.block_depth > MAX_BLOCK_DEPTH {
            return Err(format!(
                "line {}: block nesting depth exceeds limit of {MAX_BLOCK_DEPTH}",
                self.line()
            ));
        }
        self.expect(&TokKind::LBrace, "`{`")?;
        let mut stmts = Vec::new();
        while self.peek().kind != TokKind::RBrace && self.peek().kind != TokKind::Eof {
            if self.eat(&TokKind::Semi) {
                continue;
            }
            stmts.push(self.parse_stmt()?);
            let _ = self.eat(&TokKind::Semi);
        }
        self.expect(&TokKind::RBrace, "`}`")?;
        self.block_depth -= 1;
        Ok(stmts)
    }

    fn parse_loop_bound(&mut self) -> Result<LoopBound, String> {
        let had_paren = self.eat(&TokKind::LParen);
        let bound = match self.peek().kind.clone() {
            TokKind::Number(_) | TokKind::HexInt(_) => {
                let c = self.parse_u64()?;
                LoopBound::Const(c)
            }
            TokKind::Ident(name) => {
                self.bump();
                let sub_const = if self.eat(&TokKind::Minus) {
                    self.parse_u64()?
                } else {
                    0
                };
                LoopBound::Param { name, sub_const }
            }
            other => {
                return Err(format!(
                    "line {}: expected loop bound parameter or constant integer, got {other:?}",
                    self.line()
                ));
            }
        };
        if had_paren {
            self.expect(&TokKind::RParen, "`)`")?;
        }
        Ok(bound)
    }

    fn parse_index_inner(&mut self) -> Result<(String, IndexOffset), String> {
        if matches!(&self.peek().kind, TokKind::Number(_) | TokKind::HexInt(_)) {
            let c = self.parse_u64()?;
            if self.eat(&TokKind::Plus) {
                let idx = self.expect_ident("array index variable after constant offset")?;
                return Ok((idx, IndexOffset::Const(c)));
            }
            return Ok(("__const_zero__".to_string(), IndexOffset::Const(c)));
        }
        let idx = self.expect_ident("array index variable")?;
        let offset = if self.eat(&TokKind::Plus) {
            match self.peek().kind.clone() {
                TokKind::Number(_) | TokKind::HexInt(_) => IndexOffset::Const(self.parse_u64()?),
                TokKind::Ident(v) => {
                    self.bump();
                    IndexOffset::Var(v)
                }
                other => {
                    return Err(format!(
                        "line {}: expected constant or variable offset after `{idx} +`, got {other:?}",
                        self.line()
                    ));
                }
            }
        } else {
            IndexOffset::Const(0)
        };
        Ok((idx, offset))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        self.bump_stmt()?;
        if self.eat_kw("let") {
            let mutable = self.eat_kw("mut");
            let name = self.expect_ident("variable name")?;
            self.expect(&TokKind::Eq, "`=`")?;
            let expr = self.parse_expr()?;
            return Ok(Stmt::Let {
                name,
                mutable,
                expr,
            });
        }
        if self.eat_kw("for_rows") {
            let var = self.expect_ident("loop index variable")?;
            self.expect_kw("in")?;
            let lo = self.parse_u64()?;
            if lo != 0 {
                return Err(format!(
                    "line {}: `for_rows` loop must start at `0..total`, got `{lo}`",
                    self.line()
                ));
            }
            self.expect(&TokKind::DotDot, "`..`")?;
            let total_param = self.expect_ident("total length parameter")?;
            self.expect_kw("step")?;
            let stride_param = self.expect_ident("row stride parameter")?;
            self.expect_kw("width")?;
            let width_param = self.expect_ident("inner width parameter")?;
            let body = self.parse_block()?;
            return Ok(Stmt::ForRows {
                var,
                total_param,
                stride_param,
                width_param,
                body,
            });
        }
        if self.eat_kw("for") {
            let var = self.expect_ident("loop index variable")?;
            if var == "__const_zero__" {
                return Err(format!(
                    "line {}: reserved internal sentinel `__const_zero__` cannot be used as a loop variable",
                    self.line()
                ));
            }
            self.expect_kw("in")?;
            let lo = self.parse_u64()?;
            if lo != 0 {
                return Err(format!(
                    "line {}: `for` loop must start at `0..bound`, got `{lo}`",
                    self.line()
                ));
            }
            self.expect(&TokKind::DotDot, "`..`")?;
            let bound = self.parse_loop_bound()?;
            let body = self.parse_block()?;
            return Ok(Stmt::For { var, bound, body });
        }
        if self.eat_kw("if") {
            let cond = self.parse_expr()?;
            // Special case: stream compaction `if cond { emit(out, expr) }` (single `emit(...)` call without `else`)
            let is_emit_block = self.peek().kind == TokKind::LBrace
                && matches!(&self.peek2().kind, TokKind::Ident(s) if s == "emit")
                && self.peek3().kind == TokKind::LParen;
            if is_emit_block {
                self.expect(&TokKind::LBrace, "`{`")?;
                self.expect_kw("emit")?;
                self.expect(&TokKind::LParen, "`(`")?;
                let array = self.expect_ident("output array name in `emit(out, val)`")?;
                self.expect(&TokKind::Comma, "`,`")?;
                let expr = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                let _ = self.eat(&TokKind::Semi);
                self.expect(&TokKind::RBrace, "`}`")?;
                return Ok(Stmt::EmitIf { cond, array, expr });
            }
            let then_body = self.parse_block()?;
            let else_body = if self.eat_kw("else") {
                if matches!(&self.peek().kind, TokKind::Ident(s) if s == "if") {
                    self.block_depth += 1;
                    if self.block_depth > MAX_BLOCK_DEPTH {
                        return Err(format!(
                            "line {}: `else if` chain depth exceeds safety limit ({MAX_BLOCK_DEPTH})",
                            self.line()
                        ));
                    }
                    let nested = self.parse_stmt();
                    self.block_depth -= 1;
                    vec![nested?]
                } else {
                    self.parse_block()?
                }
            } else {
                Vec::new()
            };
            return Ok(Stmt::IfElse {
                cond,
                then_body,
                else_body,
            });
        }
        if self.eat_kw("emit_if") {
            self.expect(&TokKind::LParen, "`(`")?;
            let cond = self.parse_expr()?;
            self.expect(&TokKind::Comma, "`,`")?;
            let array = self.expect_ident("output array name in `emit_if(cond, out, val)`")?;
            self.expect(&TokKind::Comma, "`,`")?;
            let expr = self.parse_expr()?;
            self.expect(&TokKind::RParen, "`)`")?;
            return Ok(Stmt::EmitIf { cond, array, expr });
        }
        if self.eat_kw("scatter_add_masked") {
            let ln = self.line();
            self.expect(&TokKind::LParen, "`(`")?;
            let array = self.expect_ident("target mutable array name in `scatter_add_masked(hist, idx[i], val[, mask])`")?;
            self.expect(&TokKind::Comma, "`,`")?;
            let idx_expr = self.parse_expr()?;
            let Expr::Index {
                array: idx_array,
                index,
                offset: IndexOffset::Const(offset),
            } = idx_expr
            else {
                return Err(format!(
                    "line {ln}: second arg to `scatter_add_masked` must be `idx_arr[i]`"
                ));
            };
            self.expect(&TokKind::Comma, "`,`")?;
            let value = self.parse_expr()?;
            let const_mask = if self.eat(&TokKind::Comma) {
                let mask_expr = self.parse_expr()?;
                Some(parse_const_mask_arg(&mask_expr, ln, "scatter_add_masked")?)
            } else {
                None
            };
            self.expect(&TokKind::RParen, "`)`")?;
            return Ok(Stmt::ScatterAddMasked {
                array,
                idx_array,
                index,
                offset,
                value,
                const_mask,
            });
        }
        if self.eat_kw("return") {
            let expr = self.parse_expr()?;
            return Ok(Stmt::Return { expr });
        }
        if self.eat_kw("break") {
            return Ok(Stmt::Break);
        }

        let name = self.expect_ident("statement")?;
        if self.eat(&TokKind::LBracket) {
            let (index, off_const) = if matches!(&self.peek().kind, TokKind::Number(s) if s == "0")
                && self.peek2().kind == TokKind::RBracket
            {
                self.bump();
                self.expect(&TokKind::RBracket, "`]`")?;
                ("__const_zero__".to_string(), 0u64)
            } else {
                let (idx, off) = self.parse_index_inner()?;
                self.expect(&TokKind::RBracket, "`]`")?;
                let oc = match off {
                    IndexOffset::Const(c) => c,
                    IndexOffset::Var(v) => {
                        return Err(format!(
                            "line {}: store index cannot have variable offset `+{v}`",
                            self.line()
                        ));
                    }
                };
                (idx, oc)
            };
            let op_opt = self.eat_compound_assign()?;
            let rhs = self.parse_expr()?;
            let expr = match op_opt {
                None => rhs,
                Some(op) => Expr::Binary {
                    op,
                    lhs: Box::new(Expr::Index {
                        array: name.clone(),
                        index: index.clone(),
                        offset: IndexOffset::Const(off_const),
                    }),
                    rhs: Box::new(rhs),
                },
            };
            Ok(Stmt::Store {
                array: name,
                index,
                offset: off_const,
                expr,
            })
        } else {
            let op_opt = self.eat_compound_assign()?;
            let rhs = self.parse_expr()?;
            let expr = match op_opt {
                None => rhs,
                Some(op) => Expr::Binary {
                    op,
                    lhs: Box::new(Expr::Var(name.clone())),
                    rhs: Box::new(rhs),
                },
            };
            Ok(Stmt::Assign { name, expr })
        }
    }

    fn eat_compound_assign(&mut self) -> Result<Option<BinOp>, String> {
        let ln = self.line();
        match self.bump().kind {
            TokKind::Eq => Ok(None),
            TokKind::PlusEq => Ok(Some(BinOp::Add)),
            TokKind::MinusEq => Ok(Some(BinOp::Sub)),
            TokKind::StarEq => Ok(Some(BinOp::Mul)),
            TokKind::SlashEq => Ok(Some(BinOp::Div)),
            other => Err(format!(
                "line {ln}: expected `=`, `+=`, `-=`, `*=`, or `/=`, got {other:?}"
            )),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let is_top = self.depth == 0;
        self.depth += 1;
        if self.depth > MAX_EXPR_DEPTH {
            return Err(format!(
                "line {}: expression nesting depth exceeds limit of {MAX_EXPR_DEPTH}",
                self.line()
            ));
        }
        let res = self.parse_logor();
        self.depth -= 1;
        let expr = res?;
        if is_top {
            // Iterative AST tree-height check catches combined left-leaning binary chains +
            // parenthesized nesting before recursive codegen/drop can ever blow the stack (`S6c`).
            let mut stack: Vec<(&Expr, usize)> = vec![(&expr, 1)];
            while let Some((node, d)) = stack.pop() {
                if d > MAX_EXPR_DEPTH {
                    return Err(format!(
                        "line {}: expression tree depth exceeds safety limit of {MAX_EXPR_DEPTH}",
                        self.line()
                    ));
                }
                match node {
                    Expr::Unary { expr: inner, .. } => stack.push((inner, d + 1)),
                    Expr::Binary { lhs, rhs, .. } => {
                        stack.push((lhs, d + 1));
                        stack.push((rhs, d + 1));
                    }
                    Expr::Call { args, .. } => {
                        for a in args {
                            stack.push((a, d + 1));
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(expr)
    }

    fn parse_logor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_logand()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::PipePipe) || self.eat_kw("or") {
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: binary expression depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.depth += chain;
            let rhs = self.parse_logand();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op: BinOp::LogOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_logand(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_lognot()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::AmpAmp) || self.eat_kw("and") {
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: binary expression depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.depth += chain;
            let rhs = self.parse_lognot();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op: BinOp::LogAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_lognot(&mut self) -> Result<Expr, String> {
        if self.eat(&TokKind::Bang) || self.eat_kw("not") {
            self.bump_expr_node()?;
            self.depth += 1;
            if self.depth > MAX_EXPR_DEPTH {
                return Err(format!(
                    "line {}: expression nesting depth exceeds limit of {MAX_EXPR_DEPTH}",
                    self.line()
                ));
            }
            let inner = self.parse_lognot();
            self.depth -= 1;
            return Ok(Expr::Unary {
                op: UnOp::Not,
                expr: Box::new(inner?),
            });
        }
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitor()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().kind {
                TokKind::Lt => BinOp::Lt,
                TokKind::Le => BinOp::Le,
                TokKind::Gt => BinOp::Gt,
                TokKind::Ge => BinOp::Ge,
                TokKind::EqEq => BinOp::Eq,
                TokKind::BangEq => BinOp::Ne,
                _ => break,
            };
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: comparison depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.bump();
            self.depth += chain;
            let rhs = self.parse_bitor();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitxor()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Pipe) {
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: bitwise OR depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.depth += chain;
            let rhs = self.parse_bitxor();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op: BinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitand()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Caret) {
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: bitwise XOR depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.depth += chain;
            let rhs = self.parse_bitand();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op: BinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        let mut chain = 0usize;
        while self.eat(&TokKind::Amp) {
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: bitwise AND depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.depth += chain;
            let rhs = self.parse_shift();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op: BinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().kind {
                TokKind::Shl => BinOp::Shl,
                TokKind::Shr => BinOp::Shr,
                _ => break,
            };
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: shift depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.bump();
            self.depth += chain;
            let rhs = self.parse_add();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: additive expression depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.bump();
            self.depth += chain;
            let rhs = self.parse_mul();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        let mut chain = 0usize;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => BinOp::Mul,
                TokKind::Slash => BinOp::Div,
                _ => break,
            };
            chain += 1;
            if chain > MAX_BIN_CHAIN || self.depth + chain > MAX_EXPR_DEPTH {
                return Err(format!("line {}: multiplicative expression depth/chain exceeds safety limit", self.line()));
            }
            self.bump_expr_node()?;
            self.bump();
            self.depth += chain;
            let rhs = self.parse_unary();
            self.depth -= chain;
            let rhs = rhs?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&TokKind::Minus) {
            self.bump_expr_node()?;
            self.depth += 1;
            if self.depth > MAX_EXPR_DEPTH {
                return Err(format!(
                    "line {}: expression nesting depth exceeds limit of {MAX_EXPR_DEPTH}",
                    self.line()
                ));
            }
            let inner = self.parse_unary();
            self.depth -= 1;
            let inner = inner?;
            if let Expr::FloatLit(v) = inner {
                return Ok(Expr::FloatLit(-v));
            }
            return Ok(Expr::Unary {
                op: UnOp::Neg,
                expr: Box::new(inner),
            });
        }
        if self.eat(&TokKind::Plus) {
            self.bump_expr_node()?;
            self.depth += 1;
            if self.depth > MAX_EXPR_DEPTH {
                return Err(format!(
                    "line {}: expression nesting depth exceeds limit of {MAX_EXPR_DEPTH}",
                    self.line()
                ));
            }
            let inner = self.parse_unary();
            self.depth -= 1;
            return inner;
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        self.bump_expr_node()?;
        let ln = self.line();
        match self.peek().kind.clone() {
            TokKind::HexInt(v) => {
                self.bump();
                Ok(Expr::U32Lit(v))
            }
            TokKind::Number(s) => {
                self.bump();
                let v: f64 = s
                    .parse()
                    .map_err(|e| format!("line {ln}: invalid numeric literal '{s}': {e}"))?;
                Ok(Expr::FloatLit(v))
            }
            TokKind::LParen => {
                self.bump();
                let e = self.parse_expr()?;
                self.expect(&TokKind::RParen, "`)`")?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                if self.peek2().kind == TokKind::LParen {
                    self.bump();
                    self.bump(); // `(`
                    let mut args = Vec::new();
                    while self.peek().kind != TokKind::RParen {
                        args.push(self.parse_expr()?);
                        if !self.eat(&TokKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokKind::RParen, "`)`")?;
                    if name == "gather_masked" {
                        if args.len() != 2 && args.len() != 3 {
                            return Err(format!("line {ln}: `gather_masked(table, idx[i][, mask])` expects 2 or 3 arguments"));
                        }
                        let Expr::Var(table) = &args[0] else {
                            return Err(format!("line {ln}: first arg to `gather_masked` must be a table array parameter"));
                        };
                        let Expr::Index { array: idx_array, index, offset: IndexOffset::Const(off) } = &args[1] else {
                            return Err(format!("line {ln}: second arg to `gather_masked` must be `idx_arr[i]`"));
                        };
                        let const_mask = if args.len() == 3 {
                            Some(parse_const_mask_arg(&args[2], ln, "gather_masked")?)
                        } else {
                            None
                        };
                        return Ok(Expr::GatherMasked {
                            table: table.clone(),
                            idx_array: idx_array.clone(),
                            index: index.clone(),
                            offset: *off,
                            const_mask,
                        });
                    }
                    Ok(Expr::Call { name, args })
                } else if self.peek2().kind == TokKind::LBracket {
                    self.bump();
                    self.bump(); // `[`
                    let (index, offset) = self.parse_index_inner()?;
                    self.expect(&TokKind::RBracket, "`]`")?;
                    Ok(Expr::Index {
                        array: name,
                        index,
                        offset,
                    })
                } else {
                    self.bump();
                    Ok(Expr::Var(name))
                }
            }
            other => Err(format!("line {ln}: unexpected token in expression: {other:?}")),
        }
    }
}

fn parse_const_mask_arg(expr: &Expr, ln: usize, ctx: &str) -> Result<u32, String> {
    match expr {
        Expr::U32Lit(m) if *m <= i32::MAX as u32 => Ok(*m),
        Expr::FloatLit(f)
            if f.is_finite()
                && *f >= 0.0
                && *f <= i32::MAX as f64
                && (*f as u32 as f64) == *f =>
        {
            Ok(*f as u32)
        }
        _ => Err(format!(
            "line {ln}: constant mask arg to `{ctx}` must be a non-negative integer in 0..=0x7FFFFFFF"
        )),
    }
}

pub fn parse_kproof(src: &str) -> Result<Program, String> {
    if src.len() > 256 * 1024 {
        return Err("`.kp` source exceeds 256 KiB limit".into());
    }
    let toks = lex(src)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        depth: 0,
        block_depth: 0,
        expr_nodes: 0,
        stmt_count: 0,
    };
    parser.parse_program()
}
