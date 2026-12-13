#![forbid(unsafe_code)]

//! Compact, human- and LLM-friendly `.kasm` text syntax parser & pretty-printer.
//!
//! Replaces 300-line JSON ASTs with ~35-line readable assembly-style kernel files while remaining
//! 100% lossless with `KasmModule` (and supporting ABI-neutral `abi portable` aliases).

use crate::encode::{encode_kasm, encode_kasm_with_offsets, EncodeError};
use crate::ir::{KasmBlock, KasmCond, KasmInsn, KasmMem, KasmModule, KasmVecWidth};
use crate::portable::resolve_alias;
use kproof_spec::{
    is_valid_ident, Abi, Contract, CpuFeature, CtxField, CtxFieldKind, Diagnostic, FpPolicy, Gpr,
    InvariantReg, LoopInvariant, LoopVariant, ParamDecl, ParamKind, ProofMap, RegionDecl,
    RegionPerm, ReturnDecl, SymFact, MAX_IDENT_LEN,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

const MAX_TEXT_BYTES: usize = 512 * 1024;

/// A `.kasm` source location recorded by `encode_kasm_text_with_map`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLoc {
    /// 1-based line number in the `.kasm` source text.
    pub line: usize,
    /// Trimmed source text on that line.
    pub text: String,
}

/// Maps encoded machine-code byte offsets back to `.kasm` source line numbers for readable diagnostics.
#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    pub offsets: BTreeMap<usize, SourceLoc>,
}

impl SourceMap {
    /// Look up the `.kasm` source location for a machine-code byte offset.
    pub fn lookup(&self, byte_offset: usize) -> Option<&SourceLoc> {
        self.offsets
            .get(&byte_offset)
            .or_else(|| self.offsets.range(..=byte_offset).next_back().map(|(_, v)| v))
    }

    /// Format a `kproof_verify` diagnostic enriched with `.kasm` source line number & original source text.
    pub fn format_diagnostic(&self, diag: &Diagnostic) -> String {
        let mut out = format!("[{:?}] {}", diag.code, diag.message);
        if let Some(off) = diag.byte_offset {
            if let Some(loc) = self.lookup(off) {
                let _ = write!(
                    out,
                    "\n  --> .kasm line {}: `{}` (byte 0x{:x})",
                    loc.line, loc.text, off
                );
            } else {
                let _ = write!(out, "\n  --> byte 0x{:x}", off);
            }
        }
        if let Some(insn) = &diag.instruction {
            let _ = write!(out, "\n  asm: {insn}");
        }
        if let Some(exp) = &diag.expected {
            let _ = write!(out, "\n  expected: {exp}");
        }
        if let Some(act) = &diag.actual {
            let _ = write!(out, "\n  actual:   {act}");
        }
        if let Some(hint) = &diag.repair_hint {
            let _ = write!(out, "\n  hint:     {hint}");
        }
        out
    }
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

/// Validate a captured region / parameter / context-field name against the TCB identifier charset
/// (`[A-Za-z_][A-Za-z0-9_]*`, length `1..=MAX_IDENT_LEN`), returning an owned `String` on success.
///
/// Closes the V2-001 `format_kasm -> parse_kasm_text` drift class: the `.kasm` text parser previously
/// accepted arbitrary text (spaces, `=`, `(`, `)`, `,`, `{`, `}`, ...) as an `@inv reg ... = ptr(...)`
/// region or `eq(...)`/`eqsub(...)`/`ctx(...)`/`@inv fact`/`@inv var` parameter. Because `format_kasm`
/// re-embeds such a capture as `ptr(<region>, <off>)` / `eq(<param>)` / etc., a capture with unbalanced
/// or comma-bearing characters re-tokenizes differently on the second parse, so `parse(format(parse(s)))`
/// drifted from `parse(s)`. The TCB (`kproof_spec::Contract::validate`) already charset-validates every
/// *declared* region/param/field name, so constraining invariant-captured names to the same charset
/// makes the text round-trip lossless and rejects garbage at parse time with a clear diagnostic.
fn require_ident(tok: &str, what: &str) -> Result<String, String> {
    let t = tok.trim();
    if is_valid_ident(t) {
        Ok(t.to_string())
    } else {
        Err(format!(
            "invalid {what} '{tok}' (expected ASCII identifier [A-Za-z_][A-Za-z0-9_]*, max {MAX_IDENT_LEN} chars)"
        ))
    }
}


fn is_reserved_reg_name(tok: &str) -> bool {
    let l = tok.to_ascii_lowercase();
    matches!(
        l.as_str(),
        "rax" | "rcx" | "rdx" | "rbx" | "rsp" | "rbp" | "rsi" | "rdi"
            | "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14" | "r15"
            | "arg0" | "arg1" | "arg2" | "arg3" | "arg4" | "arg5"
            | "saved0" | "saved1" | "saved2" | "saved3" | "saved4" | "saved5" | "saved6" | "saved7"
            | "tmp0" | "tmp1" | "tmp2" | "tmp3" | "ret0" | "z"
    ) || parse_vec(&l).is_ok()
        || parse_mask(&l).is_ok()
}

fn resolve_alias_tok<'a>(tok: &'a str, aliases: &'a BTreeMap<String, String>) -> &'a str {
    let t = tok.trim();
    aliases.get(t).map(|s| s.as_str()).unwrap_or(t)
}

/// Replace whole-identifier tokens matching `aliases` inside an operand string (never touching mnemonics or labels).
fn substitute_aliases(s: &str, aliases: &BTreeMap<String, String>) -> String {
    if aliases.is_empty() {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut String| {
        if !cur.is_empty() {
            if let Some(rep) = aliases.get(cur.as_str()) {
                out.push_str(rep);
            } else {
                out.push_str(cur);
            }
            cur.clear();
        }
    };
    for ch in s.chars() {
        if is_ident_char(ch) {
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out);
            out.push(ch);
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn parse_let_directive(
    rest: &str,
    aliases: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let (lhs, rhs) = rest
        .split_once('=')
        .ok_or_else(|| format!("expected `let <alias> = <reg>`, got `let {rest}`"))?;
    let name = lhs.trim();
    let target_raw = rhs.trim();
    if name.is_empty()
        || !name.chars().next().unwrap().is_ascii_alphabetic()
        || !name.chars().all(is_ident_char)
    {
        return Err(format!("invalid `let` alias name '{name}'"));
    }
    if is_reserved_reg_name(name) {
        let extra = if name.starts_with('k') && name.len() == 2 && name.as_bytes()[1].is_ascii_digit() {
            format!(" (note: k0..k7 are AVX-512 opmask registers; try '{name}_idx' or 'v_{name}')")
        } else {
            String::new()
        };
        return Err(format!(
            "`let` alias '{name}' cannot shadow a hardware/portable register{extra}"
        ));
    }
    let resolved = resolve_alias_tok(target_raw, aliases).to_string();
    if parse_gpr(&resolved, Abi::Win64).is_err()
        && parse_vec(&resolved).is_err()
        && parse_mask(&resolved).is_err()
    {
        return Err(format!(
            "`let {name} = {target_raw}` target must be a valid GPR, portable alias, vector, or opmask register"
        ));
    }
    aliases.insert(name.to_string(), resolved);
    Ok(())
}

/// Replace `@off(field)` or `@off(ctx.field)` with decimal byte offsets from declared `param ctx` blocks.
fn substitute_ctx_offsets(s: &str, ctx_offsets: &BTreeMap<String, u64>) -> Result<String, String> {
    if !s.contains("@off(") {
        return Ok(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find("@off(") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 5..];
        let close = after
            .find(')')
            .ok_or_else(|| format!("unclosed `@off(...)` in `{s}`"))?;
        let key = after[..close].trim();
        let off = ctx_offsets.get(key).ok_or_else(|| {
            format!("unknown ctx field '{key}' in `@off({key})` (not declared in `param ... ctx {{ ... }}`)")
        })?;
        let _ = write!(out, "{off}");
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn parse_const_bits(val_str: &str) -> Result<u32, String> {
    let t = val_str.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
            .map_err(|e| format!("invalid hex u32 bitmask '{val_str}': {e}"))
    } else {
        t.parse::<f32>()
            .map(f32::to_bits)
            .map_err(|e| format!("invalid f32 constant '{val_str}': {e}"))
    }
}

fn parse_const_directive(
    rest: &str,
    consts: &mut BTreeMap<String, u32>,
) -> Result<(), String> {
    let (lhs, rhs) = rest
        .split_once('=')
        .ok_or_else(|| format!("expected `const <name> = <f32|0xHEX>`, got `const {rest}`"))?;
    let name = lhs.trim();
    let val_str = rhs.trim();
    if name.is_empty()
        || !name.chars().next().unwrap().is_ascii_alphabetic()
        || !name.chars().all(is_ident_char)
    {
        return Err(format!("invalid `const` name '{name}'"));
    }
    let bits = parse_const_bits(val_str)
        .map_err(|e| format!("for `const {name}`: {e}"))?;
    consts.insert(name.to_string(), bits);
    Ok(())
}

fn parse_gpr(tok: &str, abi: Abi) -> Result<Gpr, String> {
    parse_gpr_checked(tok, abi, 0)
}

fn parse_gpr_checked(tok: &str, abi: Abi, param_count: usize) -> Result<Gpr, String> {
    let lower = tok.trim().to_ascii_lowercase();
    if param_count > 0 {
        crate::portable::check_alias_conflict(&lower, abi, param_count)?;
    }
    let resolved = resolve_alias(&lower, abi).unwrap_or(lower.as_str());
    match resolved {
        "rax" => Ok(Gpr::Rax),
        "rcx" => Ok(Gpr::Rcx),
        "rdx" => Ok(Gpr::Rdx),
        "rbx" => Ok(Gpr::Rbx),
        "rsp" => Ok(Gpr::Rsp),
        "rbp" => Ok(Gpr::Rbp),
        "rsi" => Ok(Gpr::Rsi),
        "rdi" => Ok(Gpr::Rdi),
        "r8" => Ok(Gpr::R8),
        "r9" => Ok(Gpr::R9),
        "r10" => Ok(Gpr::R10),
        "r11" => Ok(Gpr::R11),
        "r12" => Ok(Gpr::R12),
        "r13" => Ok(Gpr::R13),
        "r14" => Ok(Gpr::R14),
        "r15" => Ok(Gpr::R15),
        _ => Err(format!("unknown GPR or portable alias '{tok}'")),
    }
}

fn parse_vec(tok: &str) -> Result<(KasmVecWidth, u8), String> {
    let s = tok.trim().to_ascii_lowercase();
    let (w, rest) = if let Some(r) = s.strip_prefix("xmm") {
        (KasmVecWidth::W128, r)
    } else if let Some(r) = s.strip_prefix("ymm") {
        (KasmVecWidth::W256, r)
    } else if let Some(r) = s.strip_prefix("zmm") {
        (KasmVecWidth::W512, r)
    } else {
        return Err(format!("expected xmmN/ymmN/zmmN vector register, got '{tok}'"));
    };
    let idx: u8 = rest
        .parse()
        .map_err(|_| format!("invalid vector register number in '{tok}'"))?;
    if idx >= 32 {
        return Err(format!("vector register index {idx} out of range 0..=31"));
    }
    Ok((w, idx))
}

fn parse_vec_expect(
    tok: &str,
    expected: KasmVecWidth,
    mnem: &str,
    line: &str,
) -> Result<u8, String> {
    let (w, idx) = parse_vec(tok)?;
    if w != expected {
        let exp_name = match expected {
            KasmVecWidth::W128 => "xmmN",
            KasmVecWidth::W256 => "ymmN",
            KasmVecWidth::W512 => "zmmN",
        };
        return Err(format!(
            "{mnem} vector width mismatch: expected {exp_name}, got '{tok}' in `{line}`"
        ));
    }
    Ok(idx)
}

fn parse_xmm(tok: &str, mnem: &str, line: &str) -> Result<u8, String> {
    parse_vec_expect(tok, KasmVecWidth::W128, mnem, line)
}

#[inline]
fn expected_half_width(w: KasmVecWidth) -> KasmVecWidth {
    match w {
        KasmVecWidth::W128 | KasmVecWidth::W256 => KasmVecWidth::W128,
        KasmVecWidth::W512 => KasmVecWidth::W256,
    }
}

fn parse_mask(tok: &str) -> Result<u8, String> {
    let s = tok.trim().to_ascii_lowercase();
    let rest = s
        .strip_prefix('k')
        .ok_or_else(|| format!("expected opmask register k0..k7, got '{tok}'"))?;
    let idx: u8 = rest
        .parse()
        .map_err(|_| format!("invalid opmask index in '{tok}'"))?;
    if idx >= 8 {
        return Err(format!("opmask index {idx} out of range 0..=7"));
    }
    Ok(idx)
}

/// Parse `k1` or `k1{k2}` returning `(dst_k, merge_k)`.
fn parse_mask_with_merge(tok: &str) -> Result<(u8, Option<u8>), String> {
    let t = tok.trim();
    if let Some((base, rest)) = t.split_once('{') {
        let inner = rest
            .strip_suffix('}')
            .ok_or_else(|| format!("unclosed merge mask brace in '{tok}'"))?;
        let mk = parse_mask(inner)?;
        if mk == 0 {
            return Err(format!("merge opmask `{{k0}}` is forbidden in '{tok}'"));
        }
        Ok((parse_mask(base)?, Some(mk)))
    } else {
        Ok((parse_mask(t)?, None))
    }
}

/// Parse `zmm1{k1}{z}` or `zmm1{k1}` returning `(width, reg, mask_k, zeroing)`.
fn parse_vec_with_mask(tok: &str) -> Result<(KasmVecWidth, u8, u8, bool), String> {
    let t = tok.trim();
    let (base, mut rest) = t
        .split_once('{')
        .ok_or_else(|| format!("expected masked vector operand like `zmm1{{k1}}{{z}}`, got '{tok}'"))?;
    let (w, reg) = parse_vec(base)?;
    let (k_part, after_k) = rest
        .split_once('}')
        .ok_or_else(|| format!("unclosed mask brace in '{tok}'"))?;
    let mask_k = parse_mask(k_part)?;
    if mask_k == 0 {
        return Err(format!("opmask `{{k0}}` cannot be used as predicate mask in '{tok}'"));
    }
    rest = after_k.trim();
    let zeroing = if rest.is_empty() {
        false
    } else if rest.eq_ignore_ascii_case("{z}") {
        true
    } else {
        return Err(format!("unexpected trailing mask modifier '{rest}' in '{tok}'"));
    };
    Ok((w, reg, mask_k, zeroing))
}

fn parse_int_i64(tok: &str) -> Result<i64, String> {
    let t = tok.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        if hex.is_empty() || hex.starts_with('-') || hex.starts_with('+') {
            return Err(format!("invalid hex int '{tok}'"));
        }
        i64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex int '{tok}': {e}"))
    } else if let Some(hex) = t.strip_prefix("-0x").or_else(|| t.strip_prefix("-0X")) {
        if hex.is_empty() || hex.starts_with('-') || hex.starts_with('+') {
            return Err(format!("invalid hex int '{tok}'"));
        }
        let mag = u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex int '{tok}': {e}"))?;
        if mag == 0x8000_0000_0000_0000 {
            Ok(i64::MIN)
        } else if mag < 0x8000_0000_0000_0000 {
            Ok(-(mag as i64))
        } else {
            Err(format!("hex int '{tok}' overflows i64"))
        }
    } else {
        t.parse::<i64>().map_err(|e| format!("invalid int '{tok}': {e}"))
    }
}

fn parse_u64(tok: &str) -> Result<u64, String> {
    let t = tok.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex u64 '{tok}': {e}"))
    } else {
        t.parse::<u64>().map_err(|e| format!("invalid u64 '{tok}': {e}"))
    }
}

fn parse_u8(tok: &str) -> Result<u8, String> {
    let v = parse_u64(tok)?;
    u8::try_from(v).map_err(|_| format!("8-bit immediate '{tok}' ({v}) out of range 0..=255"))
}

/// Parse memory operand `[base]`, `[base + disp]`, `[base - disp]`, `[base + idx*scale + disp]`.
fn parse_mem_checked(tok: &str, abi: Abi, param_count: usize) -> Result<KasmMem, String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected memory operand `[...]`, got '{tok}'"))?
        .trim();

    // Split on `+` and `-` while keeping signs and rejecting consecutive/trailing signs.
    let mut parts: Vec<(i32, String)> = Vec::new();
    let mut cur = String::new();
    let mut sign = 1i32;
    let mut expecting_term = true;
    let mut seen_sign_for_term = false;
    for ch in inner.chars() {
        if ch == '+' || ch == '-' {
            let trimmed = cur.trim();
            if trimmed.is_empty() {
                if seen_sign_for_term || !parts.is_empty() {
                    return Err(format!("consecutive signs in memory operand '{tok}'"));
                }
                seen_sign_for_term = true;
                sign = if ch == '+' { 1 } else { -1 };
            } else {
                parts.push((sign, trimmed.to_string()));
                cur.clear();
                sign = if ch == '+' { 1 } else { -1 };
                expecting_term = true;
                seen_sign_for_term = true;
            }
        } else {
            if !ch.is_whitespace() {
                expecting_term = false;
            }
            cur.push(ch);
        }
    }
    let trimmed = cur.trim();
    if trimmed.is_empty() {
        if expecting_term {
            return Err(format!("trailing sign or empty term in memory operand '{tok}'"));
        }
    } else {
        parts.push((sign, trimmed.to_string()));
    }
    if parts.is_empty() {
        return Err(format!("empty memory operand '{tok}'"));
    }

    let mut base: Option<Gpr> = None;
    let mut index: Option<(Gpr, u8)> = None;
    let mut disp: i64 = 0;

    for (s, p) in parts {
        if let Some((reg_str, scale_str)) = p.split_once('*') {
            if s < 0 {
                return Err(format!("negative scaled index not allowed in '{tok}'"));
            }
            let r = parse_gpr_checked(reg_str, abi, param_count)?;
            if r == Gpr::Rsp {
                return Err(format!("RSP cannot be used as memory index register in '{tok}'"));
            }
            let sc: u8 = scale_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid scale in '{tok}'"))?;
            if index.is_some() {
                return Err(format!("multiple index terms in '{tok}'"));
            }
            index = Some((r, sc));
        } else if let Ok(num) = parse_int_i64(&p) {
            let term = num
                .checked_mul(s as i64)
                .ok_or_else(|| format!("displacement term overflow in '{tok}'"))?;
            disp = disp
                .checked_add(term)
                .ok_or_else(|| format!("displacement sum overflow in '{tok}'"))?;
        } else {
            if s < 0 {
                return Err(format!("negative register term not allowed in '{tok}'"));
            }
            let r = parse_gpr_checked(&p, abi, param_count)?;
            if base.is_none() {
                base = Some(r);
            } else if index.is_none() {
                if r == Gpr::Rsp {
                    return Err(format!("RSP cannot be used as memory index register in '{tok}'"));
                }
                index = Some((r, 1));
            } else {
                return Err(format!("too many register terms in '{tok}'"));
            }
        }
    }

    let base = base.ok_or_else(|| format!("memory operand '{tok}' requires a base register"))?;
    let disp_i32 = i32::try_from(disp).map_err(|_| format!("displacement {disp} out of i32 range"))?;
    Ok(KasmMem {
        base,
        index,
        disp: disp_i32,
    })
}

/// Split comma-separated operands without breaking inside `[...]` or `(...)` or `{...}`.
fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '[' | '(' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ']' | ')' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

fn strip_comment(line: &str) -> &str {
    let mut end = line.len();
    for (i, ch) in line.char_indices() {
        if ch == '#' || ch == ';' {
            end = i;
            break;
        }
    }
    line[..end].trim()
}

fn parse_feature(tok: &str) -> Result<CpuFeature, String> {
    match tok.trim().to_ascii_lowercase().replace('-', "").as_str() {
        "sse2" => Ok(CpuFeature::Sse2),
        "popcnt" => Ok(CpuFeature::Popcnt),
        "bmi1" => Ok(CpuFeature::Bmi1),
        "lzcnt" => Ok(CpuFeature::Lzcnt),
        "f16c" => Ok(CpuFeature::F16c),
        "avx2" => Ok(CpuFeature::Avx2),
        "fma" => Ok(CpuFeature::Fma),
        "avx512f" => Ok(CpuFeature::Avx512F),
        "avx512bw" => Ok(CpuFeature::Avx512Bw),
        "avx512dq" => Ok(CpuFeature::Avx512Dq),
        "avx512vl" => Ok(CpuFeature::Avx512Vl),
        other => Err(format!("unknown CpuFeature '{other}'")),
    }
}

fn parse_range_parens(s: &str) -> Result<(u64, u64), String> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .ok_or_else(|| format!("expected `(min..=max)`, got '{s}'"))?;
    let (lo, hi) = inner
        .split_once("..=")
        .ok_or_else(|| format!("expected `min..=max` inside '{s}'"))?;
    Ok((parse_u64(lo)?, parse_u64(hi)?))
}

fn parse_cond(s: &str) -> Result<KasmCond, String> {
    match s.to_ascii_lowercase().as_str() {
        "e" | "z" => Ok(KasmCond::E),
        "ne" | "nz" => Ok(KasmCond::Ne),
        "b" | "c" => Ok(KasmCond::B),
        "be" | "na" => Ok(KasmCond::Be),
        "a" | "nbe" => Ok(KasmCond::A),
        "ae" | "nb" | "nc" => Ok(KasmCond::Ae),
        "l" => Ok(KasmCond::L),
        "le" => Ok(KasmCond::Le),
        "g" => Ok(KasmCond::G),
        "ge" => Ok(KasmCond::Ge),
        "o" => Ok(KasmCond::O),
        "no" => Ok(KasmCond::No),
        "s" => Ok(KasmCond::S),
        "ns" => Ok(KasmCond::Ns),
        _ => Err(format!("unknown branch/cmov condition '{s}'")),
    }
}

fn parse_inv_line(
    rest: &str,
    inv: &mut LoopInvariant,
    abi: Abi,
    abi_is_portable: bool,
    param_count: usize,
    aliases: &BTreeMap<String, String>,
    scalar_params: &BTreeSet<String>,
) -> Result<(), String> {
    let parse_gpr = |tok: &str, abi: Abi| parse_gpr_checked(tok, abi, param_count);
    let rest = rest.trim();
    if let Some(body) = rest.strip_prefix("reg ") {
        let (lhs, rhs) = body
            .split_once('=')
            .ok_or_else(|| format!("`@inv reg` requires `<reg> = <spec>`, got '{body}'"))?;
        let gpr = parse_gpr(resolve_alias_tok(lhs, aliases), abi)?;
        let spec = rhs.trim();
        let ireg = if spec == "scalar" || spec.starts_with("scalar") {
            let mut min_u64 = 0u64;
            let mut max_u64 = u64::MAX;
            let mut mod_align = 1u64;
            let mut rem = spec.strip_prefix("scalar").unwrap().trim();
            if rem.starts_with('(') {
                let close = rem
                    .find(')')
                    .ok_or_else(|| format!("unclosed `(` in '{spec}'"))?;
                let (lo, hi) = parse_range_parens(&rem[..=close])?;
                min_u64 = lo;
                max_u64 = hi;
                rem = rem[close + 1..].trim();
            }
            for tok in rem.split_whitespace() {
                if let Some(a) = tok.strip_prefix("mod=") {
                    mod_align = parse_u64(a)?;
                } else {
                    return Err(format!("unexpected token '{tok}' in `@inv reg` scalar spec"));
                }
            }
            InvariantReg::Scalar {
                min_u64,
                max_u64,
                mod_align,
            }
        } else if let Some(inner) = spec.strip_prefix("eq(").and_then(|s| s.strip_suffix(')')) {
            InvariantReg::EqParam {
                param: require_ident(inner, "`@inv reg ... = eq(...)` parameter")?,
            }
        } else if let Some(inner) = spec
            .strip_prefix("eqsub(")
            .or_else(|| spec.strip_prefix("eq_sub("))
            .and_then(|s| s.strip_suffix(')'))
        {
            let ops = split_operands(inner);
            if ops.len() != 2 {
                return Err(format!("`eqsub(param, delta)` expects 2 args, got '{spec}'"));
            }
            InvariantReg::EqParamSub {
                param: require_ident(&ops[0], "`eqsub(...)` parameter")?,
                delta: parse_u64(&ops[1])?,
            }
        } else if let Some(inner) = spec.strip_prefix("ptr(").and_then(|s| s.strip_suffix(')')) {
            let ops = split_operands(inner);
            if ops.is_empty() || ops.len() > 2 {
                return Err(format!("`ptr(region[, off])` expects 1-2 args, got '{spec}'"));
            }
            let off = if ops.len() == 2 { parse_u64(&ops[1])? } else { 0 };
            InvariantReg::PtrConst {
                region: require_ident(&ops[0], "`@inv reg ... = ptr(...)` region")?,
                offset_bytes: off,
            }
        } else if let Some(inner) = spec.strip_prefix("ctx(").and_then(|s| s.strip_suffix(')')) {
            InvariantReg::CtxPtr {
                param: require_ident(inner, "`@inv reg ... = ctx(...)` parameter")?,
            }
        } else if let Some(inner) = spec.strip_prefix("initial(").and_then(|s| s.strip_suffix(')'))
        {
            InvariantReg::Initial {
                reg: parse_gpr(resolve_alias_tok(inner, aliases), abi)?,
            }
        } else {
            return Err(format!("unknown `@inv reg` spec '{spec}'"));
        };
        inv.regs.insert(gpr, ireg);
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("vec ") {
        let toks = split_operands(body);
        if toks.is_empty() {
            return Err("`@inv vec` requires at least one register".into());
        }
        for tok in toks {
            let resolved = resolve_alias_tok(&tok, aliases);
            let idx: u8 = if let Ok((_, v)) = parse_vec(resolved) {
                v
            } else {
                resolved
                    .parse()
                    .map_err(|_| format!("invalid vec index '{tok}' in `@inv vec`"))?
            };
            inv.vec_regs.push(idx);
        }
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("mask ") {
        let toks = split_operands(body);
        if toks.is_empty() {
            return Err("`@inv mask` requires at least one mask register".into());
        }
        for tok in toks {
            let resolved = resolve_alias_tok(&tok, aliases);
            let idx: u8 = if let Ok(k) = parse_mask(resolved) {
                k
            } else {
                resolved
                    .parse()
                    .map_err(|_| format!("invalid mask index '{tok}' in `@inv mask`"))?
            };
            inv.mask_regs.push(idx);
        }
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("stack ") {
        let toks = split_operands(body);
        if toks.is_empty() {
            return Err("`@inv stack` requires at least one register".into());
        }
        for tok in toks {
            inv.saved_stack
                .push(parse_gpr(resolve_alias_tok(&tok, aliases), abi)?);
        }
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("xmm_stack ") {
        let toks = split_operands(body);
        if toks.is_empty() {
            return Err("`@inv xmm_stack` requires at least one register".into());
        }
        for tok in toks {
            let resolved = resolve_alias_tok(&tok, aliases);
            let idx: u8 = if let Ok((_, v)) = parse_vec(resolved) {
                v
            } else {
                resolved
                    .parse()
                    .map_err(|_| format!("invalid xmm index '{tok}' in `@inv xmm_stack`"))?
            };
            if abi.callee_saved_vec().contains(&idx) {
                inv.saved_xmm.push(idx);
            } else if abi_is_portable && (6..=15).contains(&idx) {
                // Under `abi portable`, Win64 callee-saved xmm6..=xmm15 frames expand to 0 insns
                // on SysV64 (matching `save_xmm`/`restore_xmm`), so filter them cleanly on SysV64.
            } else {
                return Err(format!(
                    "register xmm{idx} in `@inv xmm_stack` is not callee-saved under {abi:?}"
                ));
            }
        }
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("fact ") {
        let fact = if let Some((lhs_s, rhs_s)) = body.split_once("<=") {
            let lhs_t = lhs_s.trim();
            let rhs_t = rhs_s.trim();
            if let Some((reg_s, off_s)) = lhs_t.split_once('+') {
                SymFact::RegPlusLeParam {
                    reg: parse_gpr(resolve_alias_tok(reg_s, aliases), abi)?,
                    offset: parse_u64(off_s)?,
                    param: require_ident(rhs_t, "`@inv fact ... <= ...` parameter")?,
                }
            } else if !scalar_params.contains(rhs_t)
                && parse_gpr(resolve_alias_tok(rhs_t, aliases), abi).is_ok()
            {
                let rhs_reg = parse_gpr(resolve_alias_tok(rhs_t, aliases), abi)?;
                SymFact::RegLeReg {
                    lhs: parse_gpr(resolve_alias_tok(lhs_t, aliases), abi)?,
                    rhs: rhs_reg,
                }
            } else {
                SymFact::RegLeParam {
                    reg: parse_gpr(resolve_alias_tok(lhs_t, aliases), abi)?,
                    param: require_ident(rhs_t, "`@inv fact ... <= ...` parameter")?,
                }
            }
        } else if let Some((lhs_s, rhs_s)) = body.split_once('<') {
            let lhs_t = lhs_s.trim();
            let rhs_t = rhs_s.trim();
            if !scalar_params.contains(rhs_t)
                && parse_gpr(resolve_alias_tok(rhs_t, aliases), abi).is_ok()
            {
                let rhs_reg = parse_gpr(resolve_alias_tok(rhs_t, aliases), abi)?;
                SymFact::RegLtReg {
                    lhs: parse_gpr(resolve_alias_tok(lhs_t, aliases), abi)?,
                    rhs: rhs_reg,
                }
            } else {
                SymFact::RegLtParam {
                    reg: parse_gpr(resolve_alias_tok(lhs_t, aliases), abi)?,
                    param: require_ident(rhs_t, "`@inv fact ... < ...` parameter")?,
                }
            }
        } else {
            return Err(format!("invalid `@inv fact` expression '{body}'"));
        };
        inv.facts.push(fact);
        return Ok(());
    }

    if let Some(body) = rest.strip_prefix("var ") {
        let b = body.trim();
        if let Some(inner) = b.strip_prefix("dec(").and_then(|s| s.strip_suffix(')')) {
            inv.variant = Some(LoopVariant::RegDecreasing {
                reg: parse_gpr(resolve_alias_tok(inner, aliases), abi)?,
            });
        } else if let Some((p, r)) = b.split_once('-') {
            inv.variant = Some(LoopVariant::ParamMinusReg {
                param: require_ident(p, "`@inv var <param> - <reg>` parameter")?,
                reg: parse_gpr(resolve_alias_tok(r, aliases), abi)?,
            });
        } else {
            return Err(format!("invalid `@inv var` expression '{b}' (use `<param> - <reg>` or `dec(<reg>)`)"));
        }
        return Ok(());
    }

    Err(format!("unknown `@inv` directive '@inv {rest}'"))
}

fn parse_insn_line(line: &str, abi: Abi, param_count: usize) -> Result<KasmInsn, String> {
    let parse_gpr = |tok: &str, abi: Abi| parse_gpr_checked(tok, abi, param_count);
    let parse_mem = |tok: &str, abi: Abi| parse_mem_checked(tok, abi, param_count);
    let mut split = line.splitn(2, char::is_whitespace);
    let mnem = split.next().unwrap_or("").trim().to_ascii_lowercase();
    let ops_str = split.next().unwrap_or("").trim();
    let ops = split_operands(ops_str);

    let req_n = |n: usize| -> Result<(), String> {
        if ops.len() != n {
            Err(format!("instruction `{mnem}` expects {n} operand(s), got {} in `{line}`", ops.len()))
        } else {
            Ok(())
        }
    };

    match mnem.as_str() {
        "nop" => {
            req_n(0)?;
            Ok(KasmInsn::Nop)
        }
        "ret" => {
            req_n(0)?;
            Ok(KasmInsn::Ret)
        }
        "vzeroupper" => {
            req_n(0)?;
            Ok(KasmInsn::Vzeroupper)
        }
        "sfence" => {
            req_n(0)?;
            Ok(KasmInsn::Sfence)
        }
        "xor0" => {
            req_n(1)?;
            Ok(KasmInsn::XorZero {
                reg: parse_gpr(&ops[0], abi)?,
            })
        }
        "vzero" => {
            req_n(1)?;
            let (width, dst) = parse_vec(&ops[0])?;
            Ok(KasmInsn::VecZero { width, dst })
        }
        "push" => {
            req_n(1)?;
            Ok(KasmInsn::Push64 {
                reg: parse_gpr(&ops[0], abi)?,
            })
        }
        "pop" => {
            req_n(1)?;
            Ok(KasmInsn::Pop64 {
                reg: parse_gpr(&ops[0], abi)?,
            })
        }
        "inc" => {
            req_n(1)?;
            Ok(KasmInsn::Inc64 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "dec" => {
            req_n(1)?;
            Ok(KasmInsn::Dec64 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "neg" => {
            req_n(1)?;
            Ok(KasmInsn::Neg64 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "not" => {
            req_n(1)?;
            Ok(KasmInsn::Not64 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "prefetcht0" => {
            req_n(1)?;
            Ok(KasmInsn::PrefetchT0 {
                mem: parse_mem(&ops[0], abi)?,
            })
        }
        "prefetchnta" => {
            req_n(1)?;
            Ok(KasmInsn::PrefetchNta {
                mem: parse_mem(&ops[0], abi)?,
            })
        }
        "jmp" => {
            req_n(1)?;
            Ok(KasmInsn::Jmp {
                target: ops[0].clone(),
            })
        }
        s if s.starts_with('j') && s.len() >= 2 && ops.len() == 1 => {
            let cond = parse_cond(&s[1..])?;
            if matches!(cond, KasmCond::S | KasmCond::Ns) {
                return Err(format!(
                    "conditional jump `{mnem}` is not supported by verified policy in `{line}`"
                ));
            }
            Ok(KasmInsn::Jcc {
                cond,
                target: ops[0].clone(),
            })
        }
        s if s.starts_with("cmov") && ops.len() == 2 => {
            let cond = parse_cond(&s[4..])?;
            Ok(KasmInsn::Cmov64 {
                cond,
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }

        // Scalar moves, loads, stores
        "mov" | "mov64" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                Ok(KasmInsn::StoreU64 {
                    mem: parse_mem(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            } else if ops[1].starts_with('[') {
                Ok(KasmInsn::LoadU64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::MovImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm,
                })
            } else {
                Ok(KasmInsn::Mov64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "mov32" => {
            req_n(2)?;
            if let Ok(imm) = parse_u64(&ops[1]) {
                Ok(KasmInsn::MovImm32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: u32::try_from(imm).map_err(|_| format!("mov32 imm out of u32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Mov32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "ld8" | "load8" => {
            req_n(2)?;
            Ok(KasmInsn::LoadU8 {
                dst: parse_gpr(&ops[0], abi)?,
                mem: parse_mem(&ops[1], abi)?,
            })
        }
        "ld16" | "load16" => {
            req_n(2)?;
            Ok(KasmInsn::LoadU16 {
                dst: parse_gpr(&ops[0], abi)?,
                mem: parse_mem(&ops[1], abi)?,
            })
        }
        "ld32" | "load32" => {
            req_n(2)?;
            Ok(KasmInsn::LoadU32 {
                dst: parse_gpr(&ops[0], abi)?,
                mem: parse_mem(&ops[1], abi)?,
            })
        }
        "ld64" | "load64" => {
            req_n(2)?;
            Ok(KasmInsn::LoadU64 {
                dst: parse_gpr(&ops[0], abi)?,
                mem: parse_mem(&ops[1], abi)?,
            })
        }
        "ldsx8" | "movsx8" => {
            req_n(2)?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::LoadI8 {
                    dst: parse_gpr(&ops[0], abi)?,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                Ok(KasmInsn::Movsx8Reg {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "ldsx16" | "movsx16" => {
            req_n(2)?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::LoadI16 {
                    dst: parse_gpr(&ops[0], abi)?,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                Ok(KasmInsn::Movsx16Reg {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "ldsx32" | "movsxd" => {
            req_n(2)?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::LoadI32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                Ok(KasmInsn::MovsxdReg {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "st8" | "store8" => {
            req_n(2)?;
            Ok(KasmInsn::StoreU8 {
                mem: parse_mem(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "st16" | "store16" => {
            req_n(2)?;
            Ok(KasmInsn::StoreU16 {
                mem: parse_mem(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "st32" | "store32" => {
            req_n(2)?;
            Ok(KasmInsn::StoreU32 {
                mem: parse_mem(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "st64" | "store64" => {
            req_n(2)?;
            Ok(KasmInsn::StoreU64 {
                mem: parse_mem(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }

        // Scalar ALU & compares
        "add" | "add64" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::AddImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("add imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Add64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "add32" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::AddImm32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("add32 imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Add32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "sub" | "sub64" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::SubImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("sub imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Sub64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "sub32" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::SubImm32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("sub32 imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Sub32 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "adc" | "adc64" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::AdcImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("adc imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Adc64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "sbb" | "sbb64" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::SbbImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("sbb imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Sbb64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "and" | "and64" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::AndImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("and imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::And64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "or" | "or64" => {
            req_n(2)?;
            Ok(KasmInsn::Or64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "xor" | "xor64" => {
            req_n(2)?;
            Ok(KasmInsn::Xor64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "imul" => {
            if ops.len() == 2 {
                Ok(KasmInsn::Imul64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            } else if ops.len() == 3 {
                let imm = parse_int_i64(&ops[2])?;
                Ok(KasmInsn::ImulImm64 {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_gpr(&ops[1], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("imul imm out of i32: {imm}"))?,
                })
            } else {
                Err(format!("imul expects 2 or 3 operands in `{line}`"))
            }
        }
        "shl" => {
            req_n(2)?;
            Ok(KasmInsn::ShlImm64 {
                dst: parse_gpr(&ops[0], abi)?,
                count: parse_u8(&ops[1])?,
            })
        }
        "shr" => {
            req_n(2)?;
            Ok(KasmInsn::ShrImm64 {
                dst: parse_gpr(&ops[0], abi)?,
                count: parse_u8(&ops[1])?,
            })
        }
        "sar" => {
            req_n(2)?;
            Ok(KasmInsn::SarImm64 {
                dst: parse_gpr(&ops[0], abi)?,
                count: parse_u8(&ops[1])?,
            })
        }
        "rol" => {
            req_n(2)?;
            Ok(KasmInsn::RolImm64 {
                dst: parse_gpr(&ops[0], abi)?,
                count: parse_u8(&ops[1])?,
            })
        }
        "ror" => {
            req_n(2)?;
            Ok(KasmInsn::RorImm64 {
                dst: parse_gpr(&ops[0], abi)?,
                count: parse_u8(&ops[1])?,
            })
        }
        "popcnt32" => {
            req_n(2)?;
            Ok(KasmInsn::Popcnt32 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "popcnt" | "popcnt64" => {
            req_n(2)?;
            Ok(KasmInsn::Popcnt64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "tzcnt32" => {
            req_n(2)?;
            Ok(KasmInsn::Tzcnt32 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "tzcnt" | "tzcnt64" => {
            req_n(2)?;
            Ok(KasmInsn::Tzcnt64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "lzcnt32" => {
            req_n(2)?;
            Ok(KasmInsn::Lzcnt32 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "lzcnt" | "lzcnt64" => {
            req_n(2)?;
            Ok(KasmInsn::Lzcnt64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "blsr32" => {
            req_n(2)?;
            Ok(KasmInsn::Blsr32 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "blsr" | "blsr64" => {
            req_n(2)?;
            Ok(KasmInsn::Blsr64 {
                dst: parse_gpr(&ops[0], abi)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "bswap32" => {
            req_n(1)?;
            Ok(KasmInsn::Bswap32 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "bswap" | "bswap64" => {
            req_n(1)?;
            Ok(KasmInsn::Bswap64 {
                dst: parse_gpr(&ops[0], abi)?,
            })
        }
        "lea" => {
            req_n(2)?;
            Ok(KasmInsn::Lea64 {
                dst: parse_gpr(&ops[0], abi)?,
                mem: parse_mem(&ops[1], abi)?,
            })
        }
        "cmp" => {
            req_n(2)?;
            if let Ok(imm) = parse_int_i64(&ops[1]) {
                Ok(KasmInsn::CmpImm64 {
                    lhs: parse_gpr(&ops[0], abi)?,
                    imm: i32::try_from(imm).map_err(|_| format!("cmp imm out of i32: {imm}"))?,
                })
            } else {
                Ok(KasmInsn::Cmp64 {
                    lhs: parse_gpr(&ops[0], abi)?,
                    rhs: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "test" => {
            req_n(2)?;
            Ok(KasmInsn::Test64 {
                lhs: parse_gpr(&ops[0], abi)?,
                rhs: parse_gpr(&ops[1], abi)?,
            })
        }

        // SIMD loads, stores, broadcasts
        "vmovups" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let (width, src) = parse_vec(&ops[1])?;
                Ok(KasmInsn::VmovupsStore {
                    width,
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else if ops[1].starts_with('[') {
                let (width, dst) = parse_vec(&ops[0])?;
                Ok(KasmInsn::VmovupsLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let (w1, src) = parse_vec(&ops[1])?;
                if width != w1 {
                    return Err(format!("vmovups width mismatch in `{line}`"));
                }
                Ok(KasmInsn::VmovupsReg { width, dst, src })
            }
        }
        "vmovdqu8" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let (width, src) = parse_vec(&ops[1])?;
                Ok(KasmInsn::Vmovdqu8Store {
                    width,
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else if ops[1].starts_with('[') {
                let (width, dst) = parse_vec(&ops[0])?;
                Ok(KasmInsn::Vmovdqu8Load {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
                Ok(KasmInsn::Vmovdqu8Reg { width, dst, src })
            }
        }
        "vmovdqu" | "vmovdqu32" | "vmovdqu64" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let (width, src) = parse_vec(&ops[1])?;
                Ok(KasmInsn::VmovdquStore {
                    width,
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else if ops[1].starts_with('[') {
                let (width, dst) = parse_vec(&ops[0])?;
                Ok(KasmInsn::VmovdquLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
                Ok(KasmInsn::VmovdquReg { width, dst, src })
            }
        }
        "vmovntdq" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::VmovntdqStore {
                width,
                mem: parse_mem(&ops[0], abi)?,
                src,
            })
        }
        "vmovntps" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::VmovntpsStore {
                width,
                mem: parse_mem(&ops[0], abi)?,
                src,
            })
        }
        "vmovntpd" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::VmovntpdStore {
                width,
                mem: parse_mem(&ops[0], abi)?,
                src,
            })
        }
        "vmovss" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VmovssStore {
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else {
                let dst = parse_xmm(&ops[0], &mnem, line)?;
                Ok(KasmInsn::VmovssLoad {
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            }
        }
        "vbroadcastss" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VbroadcastssMem {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VbroadcastssReg { width, dst, src })
            }
        }
        "vpbroadcastb" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_xmm(&ops[1], &mnem, line)?;
            Ok(KasmInsn::VpbroadcastbReg { width, dst, src })
        }
        "vpbroadcastw" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpbroadcastwMem {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else if let Ok((w1, src)) = parse_vec(&ops[1]) {
                if w1 != KasmVecWidth::W128 {
                    return Err(format!("vpbroadcastw reg source must be xmmN in `{line}`"));
                }
                Ok(KasmInsn::VpbroadcastwReg { width, dst, src })
            } else {
                Ok(KasmInsn::VpbroadcastwGpr {
                    width,
                    dst,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "vpbroadcastd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpbroadcastdMem {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else if let Ok((w1, src)) = parse_vec(&ops[1]) {
                if w1 != KasmVecWidth::W128 {
                    return Err(format!("vpbroadcastd reg source must be xmmN in `{line}`"));
                }
                Ok(KasmInsn::VpbroadcastdReg { width, dst, src })
            } else {
                Ok(KasmInsn::VpbroadcastdGpr {
                    width,
                    dst,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "vpbroadcastq" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpbroadcastqMem {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else if let Ok((w1, src)) = parse_vec(&ops[1]) {
                if w1 != KasmVecWidth::W128 {
                    return Err(format!("vpbroadcastq reg source must be xmmN in `{line}`"));
                }
                Ok(KasmInsn::VpbroadcastqReg { width, dst, src })
            } else {
                Ok(KasmInsn::VpbroadcastqGpr {
                    width,
                    dst,
                    src: parse_gpr(&ops[1], abi)?,
                })
            }
        }
        "vpmovzxdq" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovzxdqLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::VpmovzxdqReg { width, dst, src })
            }
        }
        "vpmovsxbw" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovsxbwLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::VpmovsxbwReg { width, dst, src })
            }
        }
        "vpmovzxbw" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovzxbwLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::VpmovzxbwReg { width, dst, src })
            }
        }
        "vpmovsxwd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovsxwdLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::VpmovsxwdReg { width, dst, src })
            }
        }
        "vpmovzxwd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovzxwdLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::VpmovzxwdReg { width, dst, src })
            }
        }
        "vpmovsxbd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovsxbdLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VpmovsxbdReg { width, dst, src })
            }
        }
        "vpmovsxwq" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovsxwqLoad { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VpmovsxwqReg { width, dst, src })
            }
        }

        // Vector ALU & math
        "vpaddd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpaddd { width, dst, src1, src2 })
        }
        "vpsubd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpsubd { width, dst, src1, src2 })
        }
        "vpaddq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpaddq { width, dst, src1, src2 })
        }
        "vpsubq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpsubq { width, dst, src1, src2 })
        }
        "vpmulld" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmulld { width, dst, src1, src2 })
        }
        "vpmuludq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmuludq { width, dst, src1, src2 })
        }
        "vpminsd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpminsd { width, dst, src1, src2 })
        }
        "vpmaxsd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmaxsd { width, dst, src1, src2 })
        }
        "vpminud" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpminud { width, dst, src1, src2 })
        }
        "vpmaxud" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmaxud { width, dst, src1, src2 })
        }
        "vpminsq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpminsq { width, dst, src1, src2 })
        }
        "vpmaxsq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmaxsq { width, dst, src1, src2 })
        }
        "vpminuq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpminuq { width, dst, src1, src2 })
        }
        "vpmaxuq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmaxuq { width, dst, src1, src2 })
        }
        "vpaddw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpaddw { width, dst, src1, src2 })
        }
        "vpsubw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpsubw { width, dst, src1, src2 })
        }
        "vpmullw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmullw { width, dst, src1, src2 })
        }
        "vpabsb" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vpabsb { width, dst, src })
        }
        "vpsignb" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpsignb { width, dst, src1, src2 })
        }
        "vpackuswb" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpackuswb { width, dst, src1, src2 })
        }
        "vpunpcklbw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpunpcklbw { width, dst, src1, src2 })
        }
        "vpunpckhbw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpunpckhbw { width, dst, src1, src2 })
        }
        "vpermd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpermd { width, dst, src1, src2 })
        }
        "vpermq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            if let Ok(imm) = parse_u64(&ops[2]) {
                let imm = u8::try_from(imm)
                    .map_err(|_| format!("vpermq imm8 ({imm}) out of range 0..=255 in `{line}`"))?;
                Ok(KasmInsn::VpermqImm { width, dst, src: src1, imm })
            } else {
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpermqReg { width, dst, src1, src2 })
            }
        }
        "vpshufb" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpshufb { width, dst, src1, src2 })
        }
        "vpshufd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpshufdImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpslld" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpslldImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsrld" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsrldImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsllq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsllqImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsrlq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsrlqImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsraq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsraqImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsllw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsllwImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsrlw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsrlwImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpsraw" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::VpsrawImm { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vpand" | "vpandd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpand { width, dst, src1, src2 })
        }
        "vpandn" | "vpandnd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpandn { width, dst, src1, src2 })
        }
        "vpandq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpandq { width, dst, src1, src2 })
        }
        "vpandnq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpandnq { width, dst, src1, src2 })
        }
        "vpor" | "vpord" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpor { width, dst, src1, src2 })
        }
        "vporq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vporq { width, dst, src1, src2 })
        }
        "vpxor" | "vpxord" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpxor { width, dst, src1, src2 })
        }
        "vpxorq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpxorq { width, dst, src1, src2 })
        }
        "vaddps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vaddps { width, dst, src1, src2 })
        }
        "vsubps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vsubps { width, dst, src1, src2 })
        }
        "vaddss" => {
            req_n(3)?;
            Ok(KasmInsn::Vaddss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vsubss" => {
            req_n(3)?;
            Ok(KasmInsn::Vsubss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vmulps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vmulps { width, dst, src1, src2 })
        }
        "vmulss" => {
            req_n(3)?;
            Ok(KasmInsn::Vmulss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vdivps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vdivps { width, dst, src1, src2 })
        }
        "vdivss" => {
            req_n(3)?;
            Ok(KasmInsn::Vdivss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vminps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vminps { width, dst, src1, src2 })
        }
        "vmaxps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vmaxps { width, dst, src1, src2 })
        }
        "vminss" => {
            req_n(3)?;
            Ok(KasmInsn::Vminss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vmaxss" => {
            req_n(3)?;
            Ok(KasmInsn::Vmaxss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vsqrtps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vsqrtps { width, dst, src })
        }
        "vsqrtss" => {
            req_n(3)?;
            Ok(KasmInsn::Vsqrtss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vrsqrt14ps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vrsqrt14ps { width, dst, src })
        }
        "vrcp14ps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vrcp14ps { width, dst, src })
        }
        "vrsqrtps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            if width == KasmVecWidth::W512 {
                return Err("`vrsqrtps` only supports xmm/ymm (AVX2); use `vrsqrt14ps` for zmm".into());
            }
            Ok(KasmInsn::Vrsqrtps { width, dst, src })
        }
        "vrcpps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            if width == KasmVecWidth::W512 {
                return Err("`vrcpps` only supports xmm/ymm (AVX2); use `vrcp14ps` for zmm".into());
            }
            Ok(KasmInsn::Vrcpps { width, dst, src })
        }
        "vcvttps2dq" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vcvttps2dq { width, dst, src })
        }
        "vcvtdq2ps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vcvtdq2ps { width, dst, src })
        }
        "vcvtudq2ps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vcvtudq2ps { width, dst, src })
        }
        "vcvtps2pd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::Vcvtps2pdMem { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::Vcvtps2pdReg { width, dst, src })
            }
        }
        "vcvtdq2pd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::Vcvtdq2pdMem { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::Vcvtdq2pdReg { width, dst, src })
            }
        }
        "vcvtudq2pd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::Vcvtudq2pdMem { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::Vcvtudq2pdReg { width, dst, src })
            }
        }
        "vcvtpd2ps" => {
            req_n(2)?;
            let (src_width, src) = parse_vec(&ops[1])?;
            let dst = parse_vec_expect(&ops[0], expected_half_width(src_width), &mnem, line)?;
            Ok(KasmInsn::Vcvtpd2ps { src_width, dst, src })
        }
        "vcvttpd2dq" => {
            req_n(2)?;
            let (src_width, src) = parse_vec(&ops[1])?;
            let dst = parse_vec_expect(&ops[0], expected_half_width(src_width), &mnem, line)?;
            Ok(KasmInsn::Vcvttpd2dq { src_width, dst, src })
        }
        "vcvtsd2ss" => {
            req_n(3)?;
            Ok(KasmInsn::Vcvtsd2ss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vcvtss2sd" => {
            req_n(3)?;
            Ok(KasmInsn::Vcvtss2sd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vcvtph2ps" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::Vcvtph2psMem { width, dst, mem: parse_mem(&ops[1], abi)? })
            } else {
                let src = parse_vec_expect(&ops[1], expected_half_width(width), &mnem, line)?;
                Ok(KasmInsn::Vcvtph2psReg { width, dst, src })
            }
        }
        "vcvtps2ph" => {
            req_n(3)?;
            let (src_width, src) = parse_vec(&ops[1])?;
            let imm = parse_u8(&ops[2])?;
            if ops[0].starts_with('[') {
                Ok(KasmInsn::Vcvtps2phMem { src_width, mem: parse_mem(&ops[0], abi)?, src, imm })
            } else {
                let dst = parse_vec_expect(&ops[0], expected_half_width(src_width), &mnem, line)?;
                Ok(KasmInsn::Vcvtps2phReg { src_width, dst, src, imm })
            }
        }
        "vpmovqd" => {
            req_n(2)?;
            let (src_width, src) = parse_vec(&ops[1])?;
            if ops[0].starts_with('[') {
                Ok(KasmInsn::VpmovqdMem { src_width, mem: parse_mem(&ops[0], abi)?, src })
            } else {
                let dst = parse_vec_expect(&ops[0], expected_half_width(src_width), &mnem, line)?;
                Ok(KasmInsn::VpmovqdReg { src_width, dst, src })
            }
        }
        "vroundps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vroundps { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vroundpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vroundpd { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vroundss" => {
            req_n(4)?;
            Ok(KasmInsn::Vroundss {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vroundsd" => {
            req_n(4)?;
            Ok(KasmInsn::Vroundsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vrndscaleps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vrndscaleps { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vrndscalepd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vrndscalepd { width, dst, src, imm: parse_u8(&ops[2])? })
        }
        "vrndscaless" => {
            req_n(4)?;
            Ok(KasmInsn::Vrndscaless {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vrndscalesd" => {
            req_n(4)?;
            Ok(KasmInsn::Vrndscalesd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vandps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vandps { width, dst, src1, src2 })
        }
        "vandnps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vandnps { width, dst, src1, src2 })
        }
        "vorps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vorps { width, dst, src1, src2 })
        }
        "vxorps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vxorps { width, dst, src1, src2 })
        }
        "vandpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vandpd { width, dst, src1, src2 })
        }
        "vandnpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vandnpd { width, dst, src1, src2 })
        }
        "vorpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vorpd { width, dst, src1, src2 })
        }
        "vxorpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vxorpd { width, dst, src1, src2 })
        }
        "vpmovzxbd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovzxbdLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (w1, src) = parse_vec(&ops[1])?;
                if w1 != KasmVecWidth::W128 {
                    return Err(format!("vpmovzxbd reg source must be xmmN in `{line}`"));
                }
                Ok(KasmInsn::VpmovzxbdReg { width, dst, src })
            }
        }
        "vpmovzxbq" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if width == KasmVecWidth::W128 {
                return Err(format!("vpmovzxbq destination must be ymmN or zmmN (not xmmN) in `{line}`"));
            }
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VpmovzxbqLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (w1, src) = parse_vec(&ops[1])?;
                if w1 != KasmVecWidth::W128 {
                    return Err(format!("vpmovzxbq reg source must be xmmN in `{line}`"));
                }
                Ok(KasmInsn::VpmovzxbqReg { width, dst, src })
            }
        }
        "vpmovusdb" => {
            req_n(2)?;
            let mem = parse_mem(&ops[0], abi)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::VpmovusdbStore { width, mem, src })
        }
        "vpmaxub" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpmaxub { width, dst, src1, src2 })
        }
        "vpminub" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpminub { width, dst, src1, src2 })
        }
        "vpsubusb" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpsubusb { width, dst, src1, src2 })
        }
        "vpaddusb" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpaddusb { width, dst, src1, src2 })
        }
        "vmovupd" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let (width, src) = parse_vec(&ops[1])?;
                Ok(KasmInsn::VmovupdStore {
                    width,
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else if ops[1].starts_with('[') {
                let (width, dst) = parse_vec(&ops[0])?;
                Ok(KasmInsn::VmovupdLoad {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
                Ok(KasmInsn::VmovupdReg { width, dst, src })
            }
        }
        "vmovsd" => {
            req_n(2)?;
            if ops[0].starts_with('[') {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VmovsdStore {
                    mem: parse_mem(&ops[0], abi)?,
                    src,
                })
            } else {
                let dst = parse_xmm(&ops[0], &mnem, line)?;
                Ok(KasmInsn::VmovsdLoad {
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            }
        }
        "vbroadcastsd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            if width == KasmVecWidth::W128 {
                return Err(format!("vbroadcastsd destination must be ymmN or zmmN in `{line}`"));
            }
            if ops[1].starts_with('[') {
                Ok(KasmInsn::VbroadcastsdMem {
                    width,
                    dst,
                    mem: parse_mem(&ops[1], abi)?,
                })
            } else {
                let src = parse_xmm(&ops[1], &mnem, line)?;
                Ok(KasmInsn::VbroadcastsdReg { width, dst, src })
            }
        }
        "vaddpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vaddpd { width, dst, src1, src2 })
        }
        "vsubpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vsubpd { width, dst, src1, src2 })
        }
        "vmulpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vmulpd { width, dst, src1, src2 })
        }
        "vdivpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vdivpd { width, dst, src1, src2 })
        }
        "vminpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vminpd { width, dst, src1, src2 })
        }
        "vmaxpd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vmaxpd { width, dst, src1, src2 })
        }
        "vsqrtpd" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vsqrtpd { width, dst, src })
        }
        "vaddsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vaddsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vsubsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vsubsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vmulsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vmulsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vdivsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vdivsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vminsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vminsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vmaxsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vmaxsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vsqrtsd" => {
            req_n(3)?;
            Ok(KasmInsn::Vsqrtsd {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vfmadd231pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmadd231pdReg { width, dst, src1, src2 })
        }
        "vfmsub231pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmsub231pdReg { width, dst, src1, src2 })
        }
        "vfnmadd231pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmadd231pdReg { width, dst, src1, src2 })
        }
        "vfmadd213pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmadd213pdReg { width, dst, src1, src2 })
        }
        "vfmsub213pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmsub213pdReg { width, dst, src1, src2 })
        }
        "vfnmadd213pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmadd213pdReg { width, dst, src1, src2 })
        }
        "vfnmsub231pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmsub231pdReg { width, dst, src1, src2 })
        }
        "vfnmsub213pd" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmsub213pdReg { width, dst, src1, src2 })
        }
        "vfmadd231sd" => {
            req_n(3)?;
            Ok(KasmInsn::Vfmadd231sdReg {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vfmsub231sd" => {
            req_n(3)?;
            Ok(KasmInsn::Vfmsub231sdReg {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vfnmadd231sd" => {
            req_n(3)?;
            Ok(KasmInsn::Vfnmadd231sdReg {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vfmadd231ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            if ops[2].starts_with('[') {
                Ok(KasmInsn::Vfmadd231psMem {
                    width,
                    dst,
                    src1,
                    mem: parse_mem(&ops[2], abi)?,
                })
            } else {
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::Vfmadd231psReg {
                    width,
                    dst,
                    src1,
                    src2,
                })
            }
        }
        "vfmadd231ss" => {
            req_n(3)?;
            let dst = parse_xmm(&ops[0], &mnem, line)?;
            let src1 = parse_xmm(&ops[1], &mnem, line)?;
            if ops[2].starts_with('[') {
                Ok(KasmInsn::Vfmadd231ssMem {
                    dst,
                    src1,
                    mem: parse_mem(&ops[2], abi)?,
                })
            } else {
                let src2 = parse_xmm(&ops[2], &mnem, line)?;
                Ok(KasmInsn::Vfmadd231ssReg { dst, src1, src2 })
            }
        }
        "vfmsub231ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmsub231psReg { width, dst, src1, src2 })
        }
        "vfnmadd231ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmadd231psReg { width, dst, src1, src2 })
        }
        "vfnmsub231ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmsub231psReg { width, dst, src1, src2 })
        }
        "vfmadd213ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmadd213psReg { width, dst, src1, src2 })
        }
        "vfmsub213ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfmsub213psReg { width, dst, src1, src2 })
        }
        "vfnmadd213ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmadd213psReg { width, dst, src1, src2 })
        }
        "vfnmsub213ps" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vfnmsub213psReg { width, dst, src1, src2 })
        }
        "vblendmps" => {
            req_n(3)?;
            let (width, dst, mask_k, zeroing) = parse_vec_with_mask(&ops[0])?;
            if zeroing {
                return Err(format!("vblendmps does not allow {{z}} in `{line}`"));
            }
            let (w1, src1) = parse_vec(&ops[1])?;
            let (w2, src2) = parse_vec(&ops[2])?;
            if width != w1 || width != w2 {
                return Err(format!("vblendmps width mismatch in `{line}`"));
            }
            Ok(KasmInsn::Vblendmps { width, dst, mask_k, src1, src2 })
        }
        "vblendmpd" => {
            req_n(3)?;
            let (width, dst, mask_k, zeroing) = parse_vec_with_mask(&ops[0])?;
            if zeroing {
                return Err(format!("vblendmpd does not allow {{z}} in `{line}`"));
            }
            let (w1, src1) = parse_vec(&ops[1])?;
            let (w2, src2) = parse_vec(&ops[2])?;
            if width != w1 || width != w2 {
                return Err(format!("vblendmpd width mismatch in `{line}`"));
            }
            Ok(KasmInsn::Vblendmpd { width, dst, mask_k, src1, src2 })
        }
        "vblendvps" => {
            req_n(4)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let (w1, src1) = parse_vec(&ops[1])?;
            let (w2, src2) = parse_vec(&ops[2])?;
            let (w3, mask) = parse_vec(&ops[3])?;
            if width != w1 || width != w2 || width != w3 {
                return Err(format!("vblendvps width mismatch in `{line}`"));
            }
            Ok(KasmInsn::Vblendvps { width, dst, src1, src2, mask })
        }
        "vblendvpd" => {
            req_n(4)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let (w1, src1) = parse_vec(&ops[1])?;
            let (w2, src2) = parse_vec(&ops[2])?;
            let (w3, mask) = parse_vec(&ops[3])?;
            if width != w1 || width != w2 || width != w3 {
                return Err(format!("vblendvpd width mismatch in `{line}`"));
            }
            Ok(KasmInsn::Vblendvpd { width, dst, src1, src2, mask })
        }

        // Reductions & lane helpers
        "vextracti128" => {
            req_n(3)?;
            Ok(KasmInsn::Vextracti128 {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src: parse_vec_expect(&ops[1], KasmVecWidth::W256, &mnem, line)?,
                imm: parse_u8(&ops[2])?,
            })
        }
        "vextracti64x4" => {
            req_n(3)?;
            Ok(KasmInsn::Vextracti64x4 {
                dst: parse_vec_expect(&ops[0], KasmVecWidth::W256, &mnem, line)?,
                src: parse_vec_expect(&ops[1], KasmVecWidth::W512, &mnem, line)?,
                imm: parse_u8(&ops[2])?,
            })
        }
        "vextractf128" => {
            req_n(3)?;
            Ok(KasmInsn::Vextractf128 {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src: parse_vec_expect(&ops[1], KasmVecWidth::W256, &mnem, line)?,
                imm: parse_u8(&ops[2])?,
            })
        }
        "vextractf32x8" => {
            req_n(3)?;
            Ok(KasmInsn::Vextractf32x8 {
                dst: parse_vec_expect(&ops[0], KasmVecWidth::W256, &mnem, line)?,
                src: parse_vec_expect(&ops[1], KasmVecWidth::W512, &mnem, line)?,
                imm: parse_u8(&ops[2])?,
            })
        }
        "vinserti128" => {
            req_n(4)?;
            Ok(KasmInsn::Vinserti128 {
                dst: parse_vec_expect(&ops[0], KasmVecWidth::W256, &mnem, line)?,
                src1: parse_vec_expect(&ops[1], KasmVecWidth::W256, &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vinserti64x4" => {
            req_n(4)?;
            Ok(KasmInsn::Vinserti64x4 {
                dst: parse_vec_expect(&ops[0], KasmVecWidth::W512, &mnem, line)?,
                src1: parse_vec_expect(&ops[1], KasmVecWidth::W512, &mnem, line)?,
                src2: parse_vec_expect(&ops[2], KasmVecWidth::W256, &mnem, line)?,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vpsrldq" => {
            req_n(3)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vpsrldq {
                width,
                dst,
                src,
                imm: parse_u8(&ops[2])?,
            })
        }
        "valignd" => {
            req_n(4)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Valignd {
                width,
                dst,
                src1,
                src2,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vpalignr" => {
            req_n(4)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::Vpalignr {
                width,
                dst,
                src1,
                src2,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vmovshdup" => {
            req_n(2)?;
            let (width, dst) = parse_vec(&ops[0])?;
            let src = parse_vec_expect(&ops[1], width, &mnem, line)?;
            Ok(KasmInsn::Vmovshdup { width, dst, src })
        }
        "vmovhlps" => {
            req_n(3)?;
            Ok(KasmInsn::Vmovhlps {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src1: parse_xmm(&ops[1], &mnem, line)?,
                src2: parse_xmm(&ops[2], &mnem, line)?,
            })
        }
        "vmovq" => {
            req_n(2)?;
            if ops[0].to_ascii_lowercase().starts_with("xmm") {
                Ok(KasmInsn::VmovqFromGpr {
                    dst: parse_xmm(&ops[0], &mnem, line)?,
                    src: parse_gpr(&ops[1], abi)?,
                })
            } else {
                Ok(KasmInsn::VmovqToGpr {
                    dst: parse_gpr(&ops[0], abi)?,
                    src: parse_xmm(&ops[1], &mnem, line)?,
                })
            }
        }
        "vmovd" => {
            req_n(2)?;
            Ok(KasmInsn::VmovdFromGpr {
                dst: parse_xmm(&ops[0], &mnem, line)?,
                src: parse_gpr(&ops[1], abi)?,
            })
        }
        "vmovmskps" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::Vmovmskps {
                width,
                dst: parse_gpr(&ops[0], abi)?,
                src,
            })
        }
        "vmovmskpd" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::Vmovmskpd {
                width,
                dst: parse_gpr(&ops[0], abi)?,
                src,
            })
        }
        "vpmovmskb" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            Ok(KasmInsn::Vpmovmskb {
                width,
                dst: parse_gpr(&ops[0], abi)?,
                src,
            })
        }
        "vpcmpeqb" => {
            req_n(3)?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqbMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqbReg {
                    width,
                    dst,
                    src1,
                    src2,
                })
            }
        }
        "vpcmpeqd" => {
            req_n(3)?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqdReg {
                    width,
                    dst,
                    src1,
                    src2,
                })
            }
        }
        "vpcmpgtd" => {
            req_n(3)?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpgtdMaskReg {
                    width,
                    dst_k,
                    merge_k,
                    src1,
                    src2,
                })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpgtdReg {
                    width,
                    dst,
                    src1,
                    src2,
                })
            }
        }
        "vpcmpd" => {
            req_n(4)?;
            let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
            let (width, src1) = parse_vec(&ops[1])?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            let imm = parse_u8(&ops[3])?;
            Ok(KasmInsn::VpcmpdMaskReg {
                width,
                dst_k,
                merge_k,
                src1,
                src2,
                imm,
            })
        }
        "vpcmpud" => {
            req_n(4)?;
            let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
            let (width, src1) = parse_vec(&ops[1])?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            let imm = parse_u8(&ops[3])?;
            Ok(KasmInsn::VpcmpudMaskReg {
                width,
                dst_k,
                merge_k,
                src1,
                src2,
                imm,
            })
        }
        "vpcmpeqq" => {
            req_n(3)?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqqMaskReg { width, dst_k, merge_k, src1, src2 })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpeqqReg { width, dst, src1, src2 })
            }
        }
        "vpcmpgtq" => {
            req_n(3)?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpgtqMaskReg { width, dst_k, merge_k, src1, src2 })
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                Ok(KasmInsn::VpcmpgtqReg { width, dst, src1, src2 })
            }
        }
        "vpcmpq" => {
            req_n(4)?;
            let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
            let (width, src1) = parse_vec(&ops[1])?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::VpcmpqMaskReg {
                width,
                dst_k,
                merge_k,
                src1,
                src2,
                imm: parse_u8(&ops[3])?,
            })
        }
        "vpcmpuq" => {
            req_n(4)?;
            let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
            let (width, src1) = parse_vec(&ops[1])?;
            let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
            Ok(KasmInsn::VpcmpuqMaskReg {
                width,
                dst_k,
                merge_k,
                src1,
                src2,
                imm: parse_u8(&ops[3])?,
            })
        }

        // Comparisons, opmasks, stream compaction
        "vcmpps" => {
            req_n(4)?;
            let imm = parse_u8(&ops[3])?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                if ops[2].starts_with('[') {
                    Ok(KasmInsn::VcmppsMaskMem {
                        width,
                        dst_k,
                        merge_k,
                        src1,
                        mem: parse_mem(&ops[2], abi)?,
                        imm,
                    })
                } else {
                    let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                    Ok(KasmInsn::VcmppsMaskReg {
                        width,
                        dst_k,
                        merge_k,
                        src1,
                        src2,
                        imm,
                    })
                }
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                if ops[2].starts_with('[') {
                    Ok(KasmInsn::VcmppsMem {
                        width,
                        dst,
                        src1,
                        mem: parse_mem(&ops[2], abi)?,
                        imm,
                    })
                } else {
                    let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                    Ok(KasmInsn::VcmppsReg {
                        width,
                        dst,
                        src1,
                        src2,
                        imm,
                    })
                }
            }
        }
        "vcmppd" => {
            req_n(4)?;
            let imm = parse_u8(&ops[3])?;
            if ops[0].to_ascii_lowercase().starts_with('k') {
                let (dst_k, merge_k) = parse_mask_with_merge(&ops[0])?;
                let (width, src1) = parse_vec(&ops[1])?;
                if ops[2].starts_with('[') {
                    Ok(KasmInsn::VcmppdMaskMem {
                        width,
                        dst_k,
                        merge_k,
                        src1,
                        mem: parse_mem(&ops[2], abi)?,
                        imm,
                    })
                } else {
                    let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                    Ok(KasmInsn::VcmppdMaskReg {
                        width,
                        dst_k,
                        merge_k,
                        src1,
                        src2,
                        imm,
                    })
                }
            } else {
                let (width, dst) = parse_vec(&ops[0])?;
                let src1 = parse_vec_expect(&ops[1], width, &mnem, line)?;
                if ops[2].starts_with('[') {
                    Ok(KasmInsn::VcmppdMem {
                        width,
                        dst,
                        src1,
                        mem: parse_mem(&ops[2], abi)?,
                        imm,
                    })
                } else {
                    let src2 = parse_vec_expect(&ops[2], width, &mnem, line)?;
                    Ok(KasmInsn::VcmppdReg {
                        width,
                        dst,
                        src1,
                        src2,
                        imm,
                    })
                }
            }
        }
        "kandw" => {
            req_n(3)?;
            Ok(KasmInsn::Kandw {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "kandnw" => {
            req_n(3)?;
            Ok(KasmInsn::Kandnw {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "korw" => {
            req_n(3)?;
            Ok(KasmInsn::Korw {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "knotw" => {
            req_n(2)?;
            Ok(KasmInsn::Knotw {
                dst_k: parse_mask(&ops[0])?,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "kmovw" => {
            req_n(2)?;
            Ok(KasmInsn::KmovwToGpr {
                dst: parse_gpr(&ops[0], abi)?,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "kandq" => {
            req_n(3)?;
            Ok(KasmInsn::Kandq {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "kandnq" => {
            req_n(3)?;
            Ok(KasmInsn::Kandnq {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "korq" => {
            req_n(3)?;
            Ok(KasmInsn::Korq {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "kxorq" => {
            req_n(3)?;
            Ok(KasmInsn::Kxorq {
                dst_k: parse_mask(&ops[0])?,
                src1_k: parse_mask(&ops[1])?,
                src2_k: parse_mask(&ops[2])?,
            })
        }
        "knotq" => {
            req_n(2)?;
            Ok(KasmInsn::Knotq {
                dst_k: parse_mask(&ops[0])?,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "kmovq" => {
            req_n(2)?;
            Ok(KasmInsn::KmovqToGpr {
                dst: parse_gpr(&ops[0], abi)?,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "vpmovm2b" => {
            req_n(2)?;
            let (width, dst_vec) = parse_vec(&ops[0])?;
            Ok(KasmInsn::Vpmovm2b {
                width,
                dst_vec,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "vpmovm2d" => {
            req_n(2)?;
            let (width, dst_vec) = parse_vec(&ops[0])?;
            Ok(KasmInsn::Vpmovm2d {
                width,
                dst_vec,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "vpmovm2q" => {
            req_n(2)?;
            let (width, dst_vec) = parse_vec(&ops[0])?;
            Ok(KasmInsn::Vpmovm2q {
                width,
                dst_vec,
                src_k: parse_mask(&ops[1])?,
            })
        }
        "vpcompressd" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            if ops[0].starts_with('[') {
                let (mem_part, mask_part) = ops[0]
                    .split_once('{')
                    .ok_or_else(|| format!("vpcompressd memory dest requires `{{kN}}`: `{line}`"))?;
                let k_str = mask_part
                    .strip_suffix('}')
                    .ok_or_else(|| format!("unclosed mask brace in `{line}`"))?;
                let mask_k = parse_mask(k_str)?;
                if mask_k == 0 {
                    return Err(format!("vpcompressd memory dest forbids `{{k0}}` in `{line}`"));
                }
                Ok(KasmInsn::VpcompressdMem {
                    width,
                    mem: parse_mem(mem_part, abi)?,
                    src,
                    mask_k,
                })
            } else {
                let (w0, dst, mask_k, zeroing) = parse_vec_with_mask(&ops[0])?;
                if w0 != width {
                    return Err(format!("vpcompressd width mismatch in `{line}`"));
                }
                Ok(KasmInsn::VpcompressdReg {
                    width,
                    dst,
                    src,
                    mask_k,
                    zeroing,
                })
            }
        }
        "vpcompressq" => {
            req_n(2)?;
            let (width, src) = parse_vec(&ops[1])?;
            if ops[0].starts_with('[') {
                let (mem_part, mask_part) = ops[0]
                    .split_once('{')
                    .ok_or_else(|| format!("vpcompressq memory dest requires `{{kN}}`: `{line}`"))?;
                let k_str = mask_part
                    .strip_suffix('}')
                    .ok_or_else(|| format!("unclosed mask brace in `{line}`"))?;
                let mask_k = parse_mask(k_str)?;
                if mask_k == 0 {
                    return Err(format!("vpcompressq memory dest forbids `{{k0}}` in `{line}`"));
                }
                Ok(KasmInsn::VpcompressqMem {
                    width,
                    mem: parse_mem(mem_part, abi)?,
                    src,
                    mask_k,
                })
            } else {
                let (w0, dst, mask_k, zeroing) = parse_vec_with_mask(&ops[0])?;
                if w0 != width {
                    return Err(format!("vpcompressq width mismatch in `{line}`"));
                }
                Ok(KasmInsn::VpcompressqReg {
                    width,
                    dst,
                    src,
                    mask_k,
                    zeroing,
                })
            }
        }

        _ => Err(format!("unknown KASM mnemonic '{mnem}' in `{line}`")),
    }
}

/// Expand portable `.kasm` prologue/epilogue and vector math shorthand macros into verified `KasmInsn`s.
/// Zero TCB impact: macros expand strictly to standard whitelisted x86-64 instructions verified by `kproof-verify`.
fn expand_kasm_macro(
    mnem: &str,
    ops_raw: &str,
    abi: Abi,
    aliases: &BTreeMap<String, String>,
) -> Result<Option<Vec<KasmInsn>>, String> {
    let sub_ops = || -> Vec<String> {
        split_operands(ops_raw)
            .into_iter()
            .map(|o| substitute_aliases(&o, aliases))
            .collect()
    };

    match mnem {
        // Portable Win64 callee-saved XMM frame helpers (zero instructions emitted on SysV64!).
        "save_xmm" | "restore_xmm" => {
            let ops = sub_ops();
            if ops.is_empty() {
                return Err(format!("`{mnem}` requires at least one xmm6..=xmm15 register"));
            }
            let mut regs = Vec::with_capacity(ops.len());
            for tok in &ops {
                let (_, idx) = parse_vec(tok)?;
                if !(6..=15).contains(&idx) {
                    return Err(format!(
                        "`{mnem}` only accepts Win64 callee-saved xmm6..=xmm15, got '{tok}'"
                    ));
                }
                if regs.contains(&idx) {
                    return Err(format!("duplicate register '{tok}' in `{mnem}`"));
                }
                regs.push(idx);
            }
            if abi.callee_saved_vec().is_empty() {
                return Ok(Some(Vec::new()));
            }
            let frame_bytes = (regs.len() as i32) * 16;
            let mut out = Vec::with_capacity(regs.len() + 1);
            if mnem == "save_xmm" {
                out.push(KasmInsn::SubImm64 {
                    dst: Gpr::Rsp,
                    imm: frame_bytes,
                });
                for (i, &r) in regs.iter().enumerate() {
                    out.push(KasmInsn::VmovupsStore {
                        width: KasmVecWidth::W128,
                        mem: KasmMem {
                            base: Gpr::Rsp,
                            index: None,
                            disp: (i as i32) * 16,
                        },
                        src: r,
                    });
                }
            } else {
                for (i, &r) in regs.iter().enumerate() {
                    out.push(KasmInsn::VmovupsLoad {
                        width: KasmVecWidth::W128,
                        dst: r,
                        mem: KasmMem {
                            base: Gpr::Rsp,
                            index: None,
                            disp: (i as i32) * 16,
                        },
                    });
                }
                out.push(KasmInsn::AddImm64 {
                    dst: Gpr::Rsp,
                    imm: frame_bytes,
                });
            }
            Ok(Some(out))
        }

        // `vrcp_nr dst, src, two, tmp`: 23-bit reciprocal.
        // Uses `vrcp14ps` + 1 NR FMA on W512 (AVX-512), and `vrcpps` + 1 NR FMA on W256/W128 (AVX2).
        "vrcp_nr" => {
            let ops = sub_ops();
            if ops.len() != 4 {
                return Err(format!(
                    "`vrcp_nr dst, src, two, tmp` expects 4 operands, got {}",
                    ops.len()
                ));
            }
            let (w, dst) = parse_vec(&ops[0])?;
            let (w1, src) = parse_vec(&ops[1])?;
            let (w2, two) = parse_vec(&ops[2])?;
            let (w3, tmp) = parse_vec(&ops[3])?;
            if w1 != w || w2 != w || w3 != w {
                return Err("`vrcp_nr`: all vector operands must share the same width".into());
            }
            if dst == src || dst == two || dst == tmp || tmp == src || tmp == two {
                return Err("`vrcp_nr`: dst, src, two, and tmp must not alias destructively".into());
            }
            if w != KasmVecWidth::W512 && (dst >= 16 || src >= 16 || two >= 16 || tmp >= 16) {
                return Err("`vrcp_nr` on AVX2/SSE (xmm/ymm) requires registers 0..=15".into());
            }
            let rcp_insn = if w == KasmVecWidth::W512 {
                KasmInsn::Vrcp14ps { width: w, dst, src }
            } else {
                KasmInsn::Vrcpps { width: w, dst, src }
            };
            Ok(Some(vec![
                rcp_insn,
                KasmInsn::VmovupsReg { width: w, dst: tmp, src: two },
                KasmInsn::Vfnmadd231psReg { width: w, dst: tmp, src1: src, src2: dst },
                KasmInsn::Vmulps { width: w, dst, src1: dst, src2: tmp },
            ]))
        }

        // `vrsqrt_nr dst, src, three, half, tmp1, tmp2`: 23-bit inverse sqrt.
        // Uses `vrsqrt14ps` + 1 NR FMA on W512 (AVX-512), and `vrsqrtps` + 1 NR FMA on W256/W128 (AVX2).
        "vrsqrt_nr" => {
            let ops = sub_ops();
            if ops.len() != 6 {
                return Err(format!(
                    "`vrsqrt_nr dst, src, three, half, tmp1, tmp2` expects 6 operands, got {}",
                    ops.len()
                ));
            }
            let (w, dst) = parse_vec(&ops[0])?;
            let (w1, src) = parse_vec(&ops[1])?;
            let (w2, three) = parse_vec(&ops[2])?;
            let (w3, half) = parse_vec(&ops[3])?;
            let (w4, tmp1) = parse_vec(&ops[4])?;
            let (w5, tmp2) = parse_vec(&ops[5])?;
            if w1 != w || w2 != w || w3 != w || w4 != w || w5 != w {
                return Err("`vrsqrt_nr`: all vector operands must share the same width".into());
            }
            if dst == src
                || dst == three
                || dst == half
                || dst == tmp1
                || dst == tmp2
                || tmp1 == src
                || tmp1 == three
                || tmp1 == half
                || tmp1 == tmp2
                || tmp2 == src
                || tmp2 == three
                || tmp2 == half
            {
                return Err(
                    "`vrsqrt_nr`: dst/tmp1/tmp2 must not alias src, three, half, or each other".into(),
                );
            }
            if w != KasmVecWidth::W512
                && (dst >= 16 || src >= 16 || three >= 16 || half >= 16 || tmp1 >= 16 || tmp2 >= 16)
            {
                return Err("`vrsqrt_nr` on AVX2/SSE (xmm/ymm) requires registers 0..=15".into());
            }
            let rsqrt_insn = if w == KasmVecWidth::W512 {
                KasmInsn::Vrsqrt14ps { width: w, dst, src }
            } else {
                KasmInsn::Vrsqrtps { width: w, dst, src }
            };
            Ok(Some(vec![
                rsqrt_insn,
                KasmInsn::Vmulps { width: w, dst: tmp1, src1: dst, src2: dst },
                KasmInsn::VmovupsReg { width: w, dst: tmp2, src: three },
                KasmInsn::Vfnmadd231psReg { width: w, dst: tmp2, src1: src, src2: tmp1 },
                KasmInsn::Vmulps { width: w, dst, src1: dst, src2: half },
                KasmInsn::Vmulps { width: w, dst, src1: dst, src2: tmp2 },
            ]))
        }

        // Portable bitwise vector operations across W128 / W256 (AVX2) / W512 (AVX-512).
        "vband" | "vbor" | "vbxor" => {
            let ops = sub_ops();
            if ops.len() != 3 {
                return Err(format!("`{mnem} dst, src1, src2` expects 3 operands, got {}", ops.len()));
            }
            let (width, dst) = parse_vec(&ops[0])?;
            let (w1, src1) = parse_vec(&ops[1])?;
            let (w2, src2) = parse_vec(&ops[2])?;
            if w1 != width || w2 != width {
                return Err(format!("`{mnem}`: all vector operands must share the same width"));
            }
            let insn = match mnem {
                "vband" => KasmInsn::Vpand { width, dst, src1, src2 },
                "vbor" => KasmInsn::Vpor { width, dst, src1, src2 },
                _ => KasmInsn::Vpxor { width, dst, src1, src2 },
            };
            Ok(Some(vec![insn]))
        }

        // Portable branchless vector select: `vselect_<cmp> dst, a, b, true_val, false_val, mask_or_tmp`
        //   - On W512 (AVX-512): `mask_or_tmp` is an opmask `k1..k7`; emits `vcmpps` + `vblendmps`.
        //   - On W256/W128 (AVX2): `mask_or_tmp` is a scratch `ymm`/`xmm`; emits `vcmpps` + bitwise blend.
        "vselect_eq" | "vselect_lt" | "vselect_le" | "vselect_ne" | "vselect_gt" | "vselect_ge" => {
            let ops = sub_ops();
            if ops.len() != 6 {
                return Err(format!(
                    "`{mnem} dst, a, b, true_val, false_val, mask_or_tmp` expects 6 operands, got {}",
                    ops.len()
                ));
            }
            let (w, dst) = parse_vec(&ops[0])?;
            let (w1, a) = parse_vec(&ops[1])?;
            let (w2, b) = parse_vec(&ops[2])?;
            let (w3, t) = parse_vec(&ops[3])?;
            let (w4, f) = parse_vec(&ops[4])?;
            if w1 != w || w2 != w || w3 != w || w4 != w {
                return Err(format!("`{mnem}`: all vector operands must share the same width"));
            }
            // IEEE-754 non-signaling compare predicates:
            //   0=EQ_OQ, 17=LT_OQ, 18=LE_OQ, 4=NEQ_UQ (so NaN != x is true), 30=GT_OQ, 29=GE_OQ
            let imm: u8 = match mnem {
                "vselect_eq" => 0,
                "vselect_lt" => 17,
                "vselect_le" => 18,
                "vselect_ne" => 4,
                "vselect_gt" => 30,
                _ => 29,
            };
            if w == KasmVecWidth::W512 {
                let k = parse_mask(&ops[5])?;
                if k == 0 {
                    return Err(format!("`{mnem}` requires predicate mask k1..k7 (k0 is forbidden)"));
                }
                Ok(Some(vec![
                    KasmInsn::VcmppsMaskReg { width: w, dst_k: k, merge_k: None, src1: a, src2: b, imm },
                    KasmInsn::Vblendmps { width: w, dst, mask_k: k, src1: f, src2: t },
                ]))
            } else {
                let (w5, tmp) = parse_vec(&ops[5])?;
                if w5 != w {
                    return Err(format!("`{mnem}`: scratch vector must share width with dst"));
                }
                if dst == tmp || tmp == t || tmp == f {
                    return Err(format!(
                        "`{mnem}` on AVX2 requires `tmp` distinct from `dst`, `true_val`, `false_val`"
                    ));
                }
                if dst >= 16 || a >= 16 || b >= 16 || t >= 16 || f >= 16 || tmp >= 16 {
                    return Err(format!(
                        "`{mnem}` on AVX2/SSE (xmm/ymm) requires registers 0..=15"
                    ));
                }
                Ok(Some(vec![
                    KasmInsn::VcmppsReg { width: w, dst: tmp, src1: a, src2: b, imm },
                    KasmInsn::Vblendvps { width: w, dst, src1: f, src2: t, mask: tmp },
                ]))
            }
        }

        // `vclamp dst, src, lo, hi`: `dst = min(max(src, lo), hi)`.
        "vclamp" => {
            let ops = sub_ops();
            if ops.len() != 4 {
                return Err(format!(
                    "`vclamp dst, src, lo, hi` expects 4 operands, got {}",
                    ops.len()
                ));
            }
            let (w, dst) = parse_vec(&ops[0])?;
            let (w1, src) = parse_vec(&ops[1])?;
            let (w2, lo) = parse_vec(&ops[2])?;
            let (w3, hi) = parse_vec(&ops[3])?;
            if w1 != w || w2 != w || w3 != w {
                return Err("`vclamp`: all vector operands must share the same width".into());
            }
            if dst == hi {
                return Err("`vclamp`: dst cannot alias hi".into());
            }
            Ok(Some(vec![
                KasmInsn::Vmaxps { width: w, dst, src1: src, src2: lo },
                KasmInsn::Vminps { width: w, dst, src1: dst, src2: hi },
            ]))
        }

        // `vdot3 dst, ax, ay, az, bx, by, bz`: `dst = ax*bx + ay*by + az*bz`.
        "vdot3" => {
            let ops = sub_ops();
            if ops.len() != 7 {
                return Err(format!(
                    "`vdot3 dst, ax, ay, az, bx, by, bz` expects 7 operands, got {}",
                    ops.len()
                ));
            }
            let (w, dst) = parse_vec(&ops[0])?;
            let (w1, ax) = parse_vec(&ops[1])?;
            let (w2, ay) = parse_vec(&ops[2])?;
            let (w3, az) = parse_vec(&ops[3])?;
            let (w4, bx) = parse_vec(&ops[4])?;
            let (w5, by) = parse_vec(&ops[5])?;
            let (w6, bz) = parse_vec(&ops[6])?;
            if w1 != w || w2 != w || w3 != w || w4 != w || w5 != w || w6 != w {
                return Err("`vdot3`: all vector operands must share the same width".into());
            }
            if [ay, az, by, bz].contains(&dst) {
                return Err("`vdot3`: dst cannot alias ay, az, by, or bz".into());
            }
            Ok(Some(vec![
                KasmInsn::Vmulps { width: w, dst, src1: ax, src2: bx },
                KasmInsn::Vfmadd231psReg { width: w, dst, src1: ay, src2: by },
                KasmInsn::Vfmadd231psReg { width: w, dst, src1: az, src2: bz },
            ]))
        }

        // `vcross3 rx, ry, rz, ax, ay, az, bx, by, bz`: 3D vector cross product `r = a x b`.
        "vcross3" => {
            let ops = sub_ops();
            if ops.len() != 9 {
                return Err(format!(
                    "`vcross3 rx, ry, rz, ax, ay, az, bx, by, bz` expects 9 operands, got {}",
                    ops.len()
                ));
            }
            let (w, rx) = parse_vec(&ops[0])?;
            let (w1, ry) = parse_vec(&ops[1])?;
            let (w2, rz) = parse_vec(&ops[2])?;
            let (w3, ax) = parse_vec(&ops[3])?;
            let (w4, ay) = parse_vec(&ops[4])?;
            let (w5, az) = parse_vec(&ops[5])?;
            let (w6, bx) = parse_vec(&ops[6])?;
            let (w7, by) = parse_vec(&ops[7])?;
            let (w8, bz) = parse_vec(&ops[8])?;
            if [w1, w2, w3, w4, w5, w6, w7, w8].iter().any(|&wi| wi != w) {
                return Err("`vcross3`: all vector operands must share the same width".into());
            }
            let ins = [ax, ay, az, bx, by, bz];
            if ins.contains(&rx) || ins.contains(&ry) || ins.contains(&rz) || rx == ry || ry == rz || rx == rz {
                return Err("`vcross3`: output registers (rx, ry, rz) must be distinct from inputs".into());
            }
            Ok(Some(vec![
                KasmInsn::Vmulps { width: w, dst: rx, src1: ay, src2: bz },
                KasmInsn::Vfnmadd231psReg { width: w, dst: rx, src1: az, src2: by },
                KasmInsn::Vmulps { width: w, dst: ry, src1: az, src2: bx },
                KasmInsn::Vfnmadd231psReg { width: w, dst: ry, src1: ax, src2: bz },
                KasmInsn::Vmulps { width: w, dst: rz, src1: ax, src2: by },
                KasmInsn::Vfnmadd231psReg { width: w, dst: rz, src1: ay, src2: bx },
            ]))
        }

        _ => Ok(None),
    }
}

/// Best-effort `@inv auto` inference from preceding entry and outer-loop blocks (supports depth-1 & depth-2 nested loops).
/// Never weakens soundness: `kproof-verify` independently checks every inferred invariant.
fn infer_auto_invariants(
    contract: &Contract,
    blocks: &mut [KasmBlock],
    auto_blocks: &BTreeSet<usize>,
) {
    // DoS cap: skip heuristic auto-inference on pathologically huge block graphs (`kproof-verify` still enforces all invariants).
    const MAX_AUTO_INV_BLOCKS: usize = 2048;
    const MAX_AUTO_INV_SNAPSHOTS: usize = 64;
    if blocks.len() > MAX_AUTO_INV_BLOCKS {
        return;
    }
    let mut gprs: BTreeMap<Gpr, InvariantReg> = BTreeMap::new();
    let mut vecs: BTreeSet<u8> = BTreeSet::new();
    let mut masks: BTreeSet<u8> = BTreeSet::new();
    let mut saved_stack: Vec<Gpr> = Vec::new();
    let mut saved_xmm: Vec<u8> = Vec::new();
    let mut saved_xmm_slots: BTreeMap<usize, u8> = BTreeMap::new();
    let mut active_facts: Vec<SymFact> = Vec::new();
    // Track `lea tmp, [base + disp]` so `cmp tmp, end; ja done` infers `base + disp <= param` for nested inner loops!
    let mut lea_plus: BTreeMap<Gpr, (Gpr, u64)> = BTreeMap::new();
    let mut last_cmp: Option<(Gpr, Gpr)> = None;

    // Precompute block label -> index so we know which loops enclose inner blocks.
    let label_to_idx: BTreeMap<String, usize> = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label.clone(), i))
        .collect();
    // For each block `bi`, record the max block index that jumps back to `bi`.
    let mut loop_span_end: BTreeMap<usize, usize> = BTreeMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        for insn in &blk.insns {
            let target = match insn {
                KasmInsn::Jmp { target } | KasmInsn::Jcc { target, .. } => Some(target),
                _ => None,
            };
            if let Some(t) = target {
                if let Some(&ti) = label_to_idx.get(t) {
                    if ti <= bi {
                        let e = loop_span_end.entry(ti).or_insert(bi);
                        if bi > *e {
                            *e = bi;
                        }
                    }
                }
            }
        }
    }

    for &cs in contract.abi.callee_saved() {
        gprs.insert(cs, InvariantReg::Initial { reg: cs });
    }
    let arg_regs = contract.abi.arg_regs();
    for (i, p) in contract.params.iter().enumerate() {
        if i >= arg_regs.len() {
            break;
        }
        let r = arg_regs[i];
        match &p.kind {
            ParamKind::Ptr { region } => {
                gprs.insert(r, InvariantReg::PtrConst { region: region.clone(), offset_bytes: 0 });
            }
            ParamKind::Scalar { bits: 64, .. } => {
                gprs.insert(r, InvariantReg::EqParam { param: p.name.clone() });
            }
            ParamKind::Scalar { .. } => {
                gprs.insert(r, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
            }
            ParamKind::ContextStruct { .. } => {
                gprs.insert(r, InvariantReg::CtxPtr { param: p.name.clone() });
            }
        }
    }

    // Precompute registers modified inside each loop `[ti..=end_bi]` so we never inherit stale facts on mutated regs.
    let mut loop_modified_gprs: BTreeMap<usize, BTreeSet<Gpr>> = BTreeMap::new();
    for (&ti, &end_bi) in &loop_span_end {
        let mut mods = BTreeSet::new();
        for blk in &blocks[ti..=end_bi] {
            for insn in &blk.insns {
                if let Some(d) = insn_written_gpr(insn) {
                    mods.insert(d);
                }
            }
        }
        loop_modified_gprs.insert(ti, mods);
    }

    type AutoSnap = (
        usize,
        usize,
        BTreeMap<Gpr, InvariantReg>,
        BTreeSet<u8>,
        BTreeSet<u8>,
        Vec<SymFact>,
    );
    let mut loop_snapshots: Vec<AutoSnap> = Vec::new();

    for (bi, blk) in blocks.iter_mut().enumerate() {
        if auto_blocks.contains(&bi) {
            let my_mods = loop_modified_gprs.get(&bi);
            if let Some(inv) = blk.invariant.as_mut() {
                for (r, ir) in &gprs {
                    if matches!(ir, InvariantReg::Initial { reg } if reg == r && contract.abi.callee_saved().contains(r)) {
                        continue;
                    }
                    let inferred = if my_mods.is_some_and(|m| m.contains(r))
                        && !matches!(ir, InvariantReg::Scalar { .. })
                    {
                        InvariantReg::Scalar {
                            min_u64: 0,
                            max_u64: u64::MAX,
                            mod_align: 1,
                        }
                    } else {
                        ir.clone()
                    };
                    inv.regs.entry(*r).or_insert(inferred);
                }
                for &v in &vecs {
                    if !inv.vec_regs.contains(&v) {
                        inv.vec_regs.push(v);
                    }
                }
                for &k in &masks {
                    if !inv.mask_regs.contains(&k) {
                        inv.mask_regs.push(k);
                    }
                }
                if inv.saved_stack.is_empty() && !saved_stack.is_empty() {
                    inv.saved_stack = saved_stack.clone();
                }
                if inv.saved_xmm.is_empty() && !saved_xmm.is_empty() {
                    inv.saved_xmm = saved_xmm.clone();
                }
                // Propagate outer-loop guard facts (e.g. `idx + 16 <= len`) into nested inner loops
                // whenever the fact's register is NOT modified by the inner loop!
                for fact in &active_facts {
                    let fact_reg_modified = match fact {
                        SymFact::RegLeParam { reg, .. }
                        | SymFact::RegLtParam { reg, .. }
                        | SymFact::RegPlusLeParam { reg, .. } => {
                            my_mods.is_some_and(|m| m.contains(reg))
                        }
                        SymFact::RegLeReg { lhs, rhs } | SymFact::RegLtReg { lhs, rhs } => {
                            my_mods.is_some_and(|m| m.contains(lhs) || m.contains(rhs))
                        }
                    };
                    if !fact_reg_modified
                        && inv.facts.len() < kproof_spec::MAX_INVARIANT_FACTS
                        && !inv.facts.contains(fact)
                    {
                        inv.facts.push(fact.clone());
                    }
                }
            }
        }

        // Sync explicit `@inv` overrides from this block into running state for nested inner loops.
        if let Some(inv) = &blk.invariant {
            for (&r, ir) in &inv.regs {
                gprs.insert(r, ir.clone());
            }
            for &v in &inv.vec_regs {
                vecs.insert(v);
            }
            for &k in &inv.mask_regs {
                masks.insert(k);
            }
            if !inv.saved_stack.is_empty() {
                saved_stack = inv.saved_stack.clone();
            }
            if !inv.saved_xmm.is_empty() {
                saved_xmm = inv.saved_xmm.clone();
                saved_xmm_slots = saved_xmm.iter().copied().enumerate().collect();
            }
            for f in &inv.facts {
                if active_facts.len() < kproof_spec::MAX_INVARIANT_FACTS && !active_facts.contains(f) {
                    active_facts.push(f.clone());
                }
            }
        }

        // Snapshot pre-body state when entering a loop header so temps initialized ONLY inside
        // the loop body never falsely leak into sibling loops reached via early-exit guards (e.g. `ja tail`).
        if let Some(&end_bi) = loop_span_end.get(&bi) {
            if loop_snapshots.len() < MAX_AUTO_INV_SNAPSHOTS {
                loop_snapshots.push((
                    bi,
                    end_bi,
                    gprs.clone(),
                    vecs.clone(),
                    masks.clone(),
                    active_facts.clone(),
                ));
            }
        }

        // Do not let epilogue `ret` blocks clobber saved_stack/saved_xmm/gprs for subsequent blocks.
        if blk.insns.iter().any(|i| matches!(i, KasmInsn::Ret)) {
            continue;
        }

        for insn in &blk.insns {
            match insn {
                KasmInsn::Push64 { reg } => {
                    saved_stack.push(*reg);
                }
                KasmInsn::Pop64 { reg } => {
                    if let Some(orig) = saved_stack.pop() {
                        gprs.insert(*reg, InvariantReg::Initial { reg: orig });
                    }
                }
                KasmInsn::SubImm64 { dst: Gpr::Rsp, imm } if *imm > 0 && *imm % 16 == 0 => {
                    last_cmp = None;
                    saved_xmm_slots.clear();
                    saved_xmm.clear();
                }
                KasmInsn::VmovupsStore { width: KasmVecWidth::W128, mem, src }
                    if mem.base == Gpr::Rsp && mem.index.is_none() && mem.disp >= 0 && mem.disp % 16 == 0 =>
                {
                    if contract.abi.callee_saved_vec().contains(src) {
                        let slot = (mem.disp / 16) as usize;
                        saved_xmm_slots.insert(slot, *src);
                        saved_xmm = (0..)
                            .map_while(|s| saved_xmm_slots.get(&s).copied())
                            .collect();
                    }
                }
                KasmInsn::AddImm64 { dst: Gpr::Rsp, .. } => {
                    last_cmp = None;
                    saved_xmm_slots.clear();
                    saved_xmm.clear();
                }
                KasmInsn::LoadU64 { dst, mem } => {
                    lea_plus.remove(dst);
                    lea_plus.retain(|_, (b, _)| b != dst);
                    let resolved = if mem.index.is_none() && mem.disp >= 0 {
                        match gprs.get(&mem.base) {
                            Some(InvariantReg::CtxPtr { param }) => {
                                contract.params.iter().find(|p| &p.name == param).and_then(|p| {
                                    if let ParamKind::ContextStruct { fields } = &p.kind {
                                        fields.iter().find(|f| f.offset == mem.disp as u64).map(|f| match &f.kind {
                                            CtxFieldKind::Ptr { region } => InvariantReg::PtrConst {
                                                region: region.clone(),
                                                offset_bytes: 0,
                                            },
                                            CtxFieldKind::Scalar64 { .. } => InvariantReg::EqParam {
                                                param: f.name.clone(),
                                            },
                                            CtxFieldKind::F32 => InvariantReg::Scalar {
                                                min_u64: 0,
                                                max_u64: u64::MAX,
                                                mod_align: 1,
                                            },
                                        })
                                    } else {
                                        None
                                    }
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if *dst != Gpr::Rsp {
                        gprs.insert(
                            *dst,
                            resolved.unwrap_or(InvariantReg::Scalar {
                                min_u64: 0,
                                max_u64: u64::MAX,
                                mod_align: 1,
                            }),
                        );
                    }
                }
                KasmInsn::Mov64 { dst, src } => {
                    lea_plus.remove(dst);
                    lea_plus.retain(|_, (b, _)| b != dst);
                    if let Some(v) = gprs.get(src).cloned() {
                        gprs.insert(*dst, v);
                    } else {
                        gprs.remove(dst);
                    }
                }
                KasmInsn::XorZero { reg } => {
                    lea_plus.remove(reg);
                    lea_plus.retain(|_, (b, _)| b != reg);
                    last_cmp = None;
                    gprs.insert(*reg, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
                }
                KasmInsn::Lea64 { dst, mem } => {
                    if *dst != Gpr::Rsp {
                        lea_plus.remove(dst);
                        lea_plus.retain(|_, (b, _)| b != dst);
                        if mem.index.is_none() && mem.disp > 0 && mem.base != *dst {
                            lea_plus.insert(*dst, (mem.base, mem.disp as u64));
                        }
                        if mem.index.is_none() && mem.disp < 0 {
                            if let Some(InvariantReg::EqParam { param }) = gprs.get(&mem.base).cloned() {
                                gprs.insert(
                                    *dst,
                                    InvariantReg::EqParamSub {
                                        param,
                                        delta: mem.disp.unsigned_abs() as u64,
                                    },
                                );
                                continue;
                            }
                        }
                        gprs.insert(*dst, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
                    }
                }
                KasmInsn::SubImm64 { dst, imm } => {
                    last_cmp = None;
                    if *dst != Gpr::Rsp {
                        lea_plus.remove(dst);
                        lea_plus.retain(|_, (b, _)| b != dst);
                        if *imm > 0 {
                            if let Some(InvariantReg::EqParam { param }) = gprs.get(dst).cloned() {
                                gprs.insert(
                                    *dst,
                                    InvariantReg::EqParamSub {
                                        param,
                                        delta: *imm as u64,
                                    },
                                );
                                continue;
                            }
                        }
                        gprs.insert(*dst, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
                    }
                }
                KasmInsn::Cmp64 { lhs, rhs } => {
                    last_cmp = Some((*lhs, *rhs));
                }
                KasmInsn::CmpImm64 { .. } | KasmInsn::Test64 { .. } => {
                    last_cmp = None;
                }
                KasmInsn::Jcc { cond, .. } => {
                    if let Some((lhs, rhs)) = last_cmp {
                        if let Some(InvariantReg::EqParam { param }) = gprs.get(&rhs) {
                            match cond {
                                KasmCond::A => {
                                    if let Some(&(base, off)) = lea_plus.get(&lhs) {
                                        let f = SymFact::RegPlusLeParam { reg: base, offset: off, param: param.clone() };
                                        if active_facts.len() < kproof_spec::MAX_INVARIANT_FACTS && !active_facts.contains(&f) {
                                            active_facts.push(f);
                                        }
                                    } else {
                                        let f = SymFact::RegLeParam { reg: lhs, param: param.clone() };
                                        if active_facts.len() < kproof_spec::MAX_INVARIANT_FACTS && !active_facts.contains(&f) {
                                            active_facts.push(f);
                                        }
                                    }
                                }
                                KasmCond::Ae => {
                                    let f = SymFact::RegLtParam { reg: lhs, param: param.clone() };
                                    if active_facts.len() < kproof_spec::MAX_INVARIANT_FACTS && !active_facts.contains(&f) {
                                        active_facts.push(f);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    last_cmp = None;
                }
                KasmInsn::MovImm64 { dst, .. }
                | KasmInsn::MovImm32 { dst, .. }
                | KasmInsn::Mov32 { dst, .. }
                | KasmInsn::Add64 { dst, .. }
                | KasmInsn::AddImm64 { dst, .. }
                | KasmInsn::Add32 { dst, .. }
                | KasmInsn::AddImm32 { dst, .. }
                | KasmInsn::Sub64 { dst, .. }
                | KasmInsn::Sub32 { dst, .. }
                | KasmInsn::SubImm32 { dst, .. }
                | KasmInsn::Adc64 { dst, .. }
                | KasmInsn::AdcImm64 { dst, .. }
                | KasmInsn::Sbb64 { dst, .. }
                | KasmInsn::SbbImm64 { dst, .. }
                | KasmInsn::And64 { dst, .. }
                | KasmInsn::AndImm64 { dst, .. }
                | KasmInsn::Or64 { dst, .. }
                | KasmInsn::Xor64 { dst, .. }
                | KasmInsn::Imul64 { dst, .. }
                | KasmInsn::ImulImm64 { dst, .. }
                | KasmInsn::ShlImm64 { dst, .. }
                | KasmInsn::ShrImm64 { dst, .. }
                | KasmInsn::SarImm64 { dst, .. }
                | KasmInsn::RolImm64 { dst, .. }
                | KasmInsn::RorImm64 { dst, .. }
                | KasmInsn::Inc64 { dst }
                | KasmInsn::Dec64 { dst }
                | KasmInsn::Neg64 { dst }
                | KasmInsn::Not64 { dst }
                | KasmInsn::Popcnt32 { dst, .. }
                | KasmInsn::Popcnt64 { dst, .. }
                | KasmInsn::Tzcnt32 { dst, .. }
                | KasmInsn::Tzcnt64 { dst, .. }
                | KasmInsn::Lzcnt32 { dst, .. }
                | KasmInsn::Lzcnt64 { dst, .. }
                | KasmInsn::Blsr32 { dst, .. }
                | KasmInsn::Blsr64 { dst, .. }
                | KasmInsn::Bswap32 { dst }
                | KasmInsn::Bswap64 { dst }
                | KasmInsn::LoadU8 { dst, .. }
                | KasmInsn::LoadU16 { dst, .. }
                | KasmInsn::LoadU32 { dst, .. }
                | KasmInsn::LoadI8 { dst, .. }
                | KasmInsn::LoadI16 { dst, .. }
                | KasmInsn::LoadI32 { dst, .. }
                | KasmInsn::Movsx8Reg { dst, .. }
                | KasmInsn::Movsx16Reg { dst, .. }
                | KasmInsn::MovsxdReg { dst, .. }
                | KasmInsn::Cmov64 { dst, .. }
                | KasmInsn::VmovqToGpr { dst, .. }
                | KasmInsn::Vmovmskps { dst, .. }
                | KasmInsn::Vmovmskpd { dst, .. }
                | KasmInsn::Vpmovmskb { dst, .. }
                | KasmInsn::KmovwToGpr { dst, .. }
                | KasmInsn::KmovqToGpr { dst, .. } => {
                    if !matches!(
                        insn,
                        KasmInsn::MovImm64 { .. }
                            | KasmInsn::MovImm32 { .. }
                            | KasmInsn::Mov32 { .. }
                            | KasmInsn::Not64 { .. }
                            | KasmInsn::Bswap32 { .. }
                            | KasmInsn::Bswap64 { .. }
                            | KasmInsn::LoadU8 { .. }
                            | KasmInsn::LoadU16 { .. }
                            | KasmInsn::LoadU32 { .. }
                            | KasmInsn::LoadI8 { .. }
                            | KasmInsn::LoadI16 { .. }
                            | KasmInsn::LoadI32 { .. }
                            | KasmInsn::Movsx8Reg { .. }
                            | KasmInsn::Movsx16Reg { .. }
                            | KasmInsn::MovsxdReg { .. }
                            | KasmInsn::Cmov64 { .. }
                            | KasmInsn::VmovqToGpr { .. }
                            | KasmInsn::Vmovmskps { .. }
                            | KasmInsn::Vmovmskpd { .. }
                            | KasmInsn::Vpmovmskb { .. }
                            | KasmInsn::KmovwToGpr { .. }
                            | KasmInsn::KmovqToGpr { .. }
                    ) {
                        last_cmp = None;
                    }
                    if *dst != Gpr::Rsp {
                        lea_plus.remove(dst);
                        lea_plus.retain(|_, (b, _)| b != dst);
                        gprs.insert(*dst, InvariantReg::Scalar { min_u64: 0, max_u64: u64::MAX, mod_align: 1 });
                    }
                }
                KasmInsn::VecZero { dst, .. }
                | KasmInsn::VconstF32 { dst, .. }
                | KasmInsn::VconstF64 { dst, .. }
                | KasmInsn::VmovupsLoad { dst, .. }
                | KasmInsn::VmovupsReg { dst, .. }
                | KasmInsn::VmovdquLoad { dst, .. }
                | KasmInsn::VmovdquReg { dst, .. }
                | KasmInsn::Vmovdqu8Load { dst, .. }
                | KasmInsn::Vmovdqu8Reg { dst, .. }
                | KasmInsn::VmovssLoad { dst, .. }
                | KasmInsn::VbroadcastssMem { dst, .. }
                | KasmInsn::VbroadcastssReg { dst, .. }
                | KasmInsn::VpbroadcastbReg { dst, .. }
                | KasmInsn::VpbroadcastwReg { dst, .. }
                | KasmInsn::VpbroadcastwGpr { dst, .. }
                | KasmInsn::VpbroadcastwMem { dst, .. }
                | KasmInsn::VpbroadcastdReg { dst, .. }
                | KasmInsn::VpbroadcastdGpr { dst, .. }
                | KasmInsn::VpbroadcastdMem { dst, .. }
                | KasmInsn::VpbroadcastqReg { dst, .. }
                | KasmInsn::VpbroadcastqGpr { dst, .. }
                | KasmInsn::VpbroadcastqMem { dst, .. }
                | KasmInsn::VpmovzxdqLoad { dst, .. }
                | KasmInsn::VpmovzxdqReg { dst, .. }
                | KasmInsn::VpmovsxbwLoad { dst, .. }
                | KasmInsn::VpmovsxbwReg { dst, .. }
                | KasmInsn::VpmovzxbwLoad { dst, .. }
                | KasmInsn::VpmovzxbwReg { dst, .. }
                | KasmInsn::VpmovsxwdLoad { dst, .. }
                | KasmInsn::VpmovsxwdReg { dst, .. }
                | KasmInsn::VpmovzxwdLoad { dst, .. }
                | KasmInsn::VpmovzxwdReg { dst, .. }
                | KasmInsn::VpmovsxbdLoad { dst, .. }
                | KasmInsn::VpmovsxbdReg { dst, .. }
                | KasmInsn::VpmovsxwqLoad { dst, .. }
                | KasmInsn::VpmovsxwqReg { dst, .. }
                | KasmInsn::VmovdFromGpr { dst, .. }
                | KasmInsn::VmovqFromGpr { dst, .. }
                | KasmInsn::Vaddps { dst, .. }
                | KasmInsn::Vsubps { dst, .. }
                | KasmInsn::Vmulps { dst, .. }
                | KasmInsn::Vdivps { dst, .. }
                | KasmInsn::Vminps { dst, .. }
                | KasmInsn::Vmaxps { dst, .. }
                | KasmInsn::Vsqrtps { dst, .. }
                | KasmInsn::Vaddss { dst, .. }
                | KasmInsn::Vsubss { dst, .. }
                | KasmInsn::Vmulss { dst, .. }
                | KasmInsn::Vdivss { dst, .. }
                | KasmInsn::Vminss { dst, .. }
                | KasmInsn::Vmaxss { dst, .. }
                | KasmInsn::Vsqrtss { dst, .. }
                | KasmInsn::Vfmadd231ssReg { dst, .. }
                | KasmInsn::Vfmadd231ssMem { dst, .. }
                | KasmInsn::Vextracti128 { dst, .. }
                | KasmInsn::Vextracti64x4 { dst, .. }
                | KasmInsn::Vextractf128 { dst, .. }
                | KasmInsn::Vextractf32x8 { dst, .. }
                | KasmInsn::Vpsrldq { dst, .. }
                | KasmInsn::Vmovshdup { dst, .. }
                | KasmInsn::Vmovhlps { dst, .. }
                | KasmInsn::Vrsqrt14ps { dst, .. }
                | KasmInsn::Vrcp14ps { dst, .. }
                | KasmInsn::Vrsqrtps { dst, .. }
                | KasmInsn::Vrcpps { dst, .. }
                | KasmInsn::Vfmadd231psReg { dst, .. }
                | KasmInsn::Vfmadd231psMem { dst, .. }
                | KasmInsn::Vfmsub231psReg { dst, .. }
                | KasmInsn::Vfnmadd231psReg { dst, .. }
                | KasmInsn::Vfnmsub231psReg { dst, .. }
                | KasmInsn::Vfmadd213psReg { dst, .. }
                | KasmInsn::Vfmsub213psReg { dst, .. }
                | KasmInsn::Vfnmadd213psReg { dst, .. }
                | KasmInsn::Vfnmsub213psReg { dst, .. }
                | KasmInsn::Vblendmps { dst, .. }
                | KasmInsn::Vblendmpd { dst, .. }
                | KasmInsn::Vblendvps { dst, .. }
                | KasmInsn::Vblendvpd { dst, .. }
                | KasmInsn::Vpaddd { dst, .. }
                | KasmInsn::Vpsubd { dst, .. }
                | KasmInsn::Vpaddq { dst, .. }
                | KasmInsn::Vpsubq { dst, .. }
                | KasmInsn::Vpmulld { dst, .. }
                | KasmInsn::Vpmuludq { dst, .. }
                | KasmInsn::Vpminsd { dst, .. }
                | KasmInsn::Vpmaxsd { dst, .. }
                | KasmInsn::Vpminud { dst, .. }
                | KasmInsn::Vpmaxud { dst, .. }
                | KasmInsn::Vpminsq { dst, .. }
                | KasmInsn::Vpmaxsq { dst, .. }
                | KasmInsn::Vpminuq { dst, .. }
                | KasmInsn::Vpmaxuq { dst, .. }
                | KasmInsn::Vpaddw { dst, .. }
                | KasmInsn::Vpsubw { dst, .. }
                | KasmInsn::Vpmullw { dst, .. }
                | KasmInsn::Vpabsb { dst, .. }
                | KasmInsn::Vpsignb { dst, .. }
                | KasmInsn::Vpackuswb { dst, .. }
                | KasmInsn::Vpunpcklbw { dst, .. }
                | KasmInsn::Vpunpckhbw { dst, .. }
                | KasmInsn::Vpermd { dst, .. }
                | KasmInsn::VpermqReg { dst, .. }
                | KasmInsn::VpermqImm { dst, .. }
                | KasmInsn::Vpshufb { dst, .. }
                | KasmInsn::VpshufdImm { dst, .. }
                | KasmInsn::VpslldImm { dst, .. }
                | KasmInsn::VpsrldImm { dst, .. }
                | KasmInsn::VpsllqImm { dst, .. }
                | KasmInsn::VpsrlqImm { dst, .. }
                | KasmInsn::VpsraqImm { dst, .. }
                | KasmInsn::VpsllwImm { dst, .. }
                | KasmInsn::VpsrlwImm { dst, .. }
                | KasmInsn::VpsrawImm { dst, .. }
                | KasmInsn::Vpand { dst, .. }
                | KasmInsn::Vpandn { dst, .. }
                | KasmInsn::Vpandq { dst, .. }
                | KasmInsn::Vpandnq { dst, .. }
                | KasmInsn::Vpor { dst, .. }
                | KasmInsn::Vporq { dst, .. }
                | KasmInsn::Vpxor { dst, .. }
                | KasmInsn::Vpxorq { dst, .. }
                | KasmInsn::Vandps { dst, .. }
                | KasmInsn::Vandnps { dst, .. }
                | KasmInsn::Vorps { dst, .. }
                | KasmInsn::Vxorps { dst, .. }
                | KasmInsn::Vandpd { dst, .. }
                | KasmInsn::Vandnpd { dst, .. }
                | KasmInsn::Vorpd { dst, .. }
                | KasmInsn::Vxorpd { dst, .. }
                | KasmInsn::VpmovzxbdLoad { dst, .. }
                | KasmInsn::VpmovzxbdReg { dst, .. }
                | KasmInsn::VpmovzxbqLoad { dst, .. }
                | KasmInsn::VpmovzxbqReg { dst, .. }
                | KasmInsn::Vpmaxub { dst, .. }
                | KasmInsn::Vpminub { dst, .. }
                | KasmInsn::Vpsubusb { dst, .. }
                | KasmInsn::Vpaddusb { dst, .. }
                | KasmInsn::VpcmpeqbReg { dst, .. }
                | KasmInsn::VpcmpeqdReg { dst, .. }
                | KasmInsn::VpcmpgtdReg { dst, .. }
                | KasmInsn::Valignd { dst, .. }
                | KasmInsn::Vpalignr { dst, .. }
                | KasmInsn::VpcmpeqqReg { dst, .. }
                | KasmInsn::VpcmpgtqReg { dst, .. }
                | KasmInsn::Vinserti128 { dst, .. }
                | KasmInsn::Vinserti64x4 { dst, .. }
                | KasmInsn::VmovupdLoad { dst, .. }
                | KasmInsn::VmovupdReg { dst, .. }
                | KasmInsn::VmovsdLoad { dst, .. }
                | KasmInsn::VbroadcastsdMem { dst, .. }
                | KasmInsn::VbroadcastsdReg { dst, .. }
                | KasmInsn::Vaddpd { dst, .. }
                | KasmInsn::Vsubpd { dst, .. }
                | KasmInsn::Vmulpd { dst, .. }
                | KasmInsn::Vdivpd { dst, .. }
                | KasmInsn::Vminpd { dst, .. }
                | KasmInsn::Vmaxpd { dst, .. }
                | KasmInsn::Vsqrtpd { dst, .. }
                | KasmInsn::Vaddsd { dst, .. }
                | KasmInsn::Vsubsd { dst, .. }
                | KasmInsn::Vmulsd { dst, .. }
                | KasmInsn::Vdivsd { dst, .. }
                | KasmInsn::Vminsd { dst, .. }
                | KasmInsn::Vmaxsd { dst, .. }
                | KasmInsn::Vsqrtsd { dst, .. }
                | KasmInsn::Vfmadd231pdReg { dst, .. }
                | KasmInsn::Vfmsub231pdReg { dst, .. }
                | KasmInsn::Vfnmadd231pdReg { dst, .. }
                | KasmInsn::Vfnmsub231pdReg { dst, .. }
                | KasmInsn::Vfmadd213pdReg { dst, .. }
                | KasmInsn::Vfmsub213pdReg { dst, .. }
                | KasmInsn::Vfnmadd213pdReg { dst, .. }
                | KasmInsn::Vfnmsub213pdReg { dst, .. }
                | KasmInsn::Vfmadd231sdReg { dst, .. }
                | KasmInsn::Vfmsub231sdReg { dst, .. }
                | KasmInsn::Vfnmadd231sdReg { dst, .. }
                | KasmInsn::Vcvttps2dq { dst, .. }
                | KasmInsn::Vcvtdq2ps { dst, .. }
                | KasmInsn::Vcvtudq2ps { dst, .. }
                | KasmInsn::Vcvtps2pdReg { dst, .. }
                | KasmInsn::Vcvtps2pdMem { dst, .. }
                | KasmInsn::Vcvtdq2pdReg { dst, .. }
                | KasmInsn::Vcvtdq2pdMem { dst, .. }
                | KasmInsn::Vcvtudq2pdReg { dst, .. }
                | KasmInsn::Vcvtudq2pdMem { dst, .. }
                | KasmInsn::Vcvtpd2ps { dst, .. }
                | KasmInsn::Vcvttpd2dq { dst, .. }
                | KasmInsn::Vcvtsd2ss { dst, .. }
                | KasmInsn::Vcvtss2sd { dst, .. }
                | KasmInsn::Vcvtph2psReg { dst, .. }
                | KasmInsn::Vcvtph2psMem { dst, .. }
                | KasmInsn::Vcvtps2phReg { dst, .. }
                | KasmInsn::VpmovqdReg { dst, .. }
                | KasmInsn::Vroundps { dst, .. }
                | KasmInsn::Vroundpd { dst, .. }
                | KasmInsn::Vroundss { dst, .. }
                | KasmInsn::Vroundsd { dst, .. }
                | KasmInsn::Vrndscaleps { dst, .. }
                | KasmInsn::Vrndscalepd { dst, .. }
                | KasmInsn::Vrndscaless { dst, .. }
                | KasmInsn::Vrndscalesd { dst, .. }
                | KasmInsn::VcmppsReg { dst, .. }
                | KasmInsn::VcmppsMem { dst, .. }
                | KasmInsn::VcmppdReg { dst, .. }
                | KasmInsn::VcmppdMem { dst, .. }
                | KasmInsn::VpcompressdReg { dst, .. }
                | KasmInsn::VpcompressqReg { dst, .. } => {
                    vecs.insert(*dst);
                }
                KasmInsn::Vpmovm2b { dst_vec, .. }
                | KasmInsn::Vpmovm2d { dst_vec, .. }
                | KasmInsn::Vpmovm2q { dst_vec, .. } => {
                    vecs.insert(*dst_vec);
                }
                KasmInsn::VcmppsMaskReg { dst_k, .. }
                | KasmInsn::VcmppsMaskMem { dst_k, .. }
                | KasmInsn::VcmppdMaskReg { dst_k, .. }
                | KasmInsn::VcmppdMaskMem { dst_k, .. }
                | KasmInsn::VpcmpeqbMaskReg { dst_k, .. }
                | KasmInsn::VpcmpeqdMaskReg { dst_k, .. }
                | KasmInsn::VpcmpgtdMaskReg { dst_k, .. }
                | KasmInsn::VpcmpdMaskReg { dst_k, .. }
                | KasmInsn::VpcmpudMaskReg { dst_k, .. }
                | KasmInsn::VpcmpeqqMaskReg { dst_k, .. }
                | KasmInsn::VpcmpgtqMaskReg { dst_k, .. }
                | KasmInsn::VpcmpqMaskReg { dst_k, .. }
                | KasmInsn::VpcmpuqMaskReg { dst_k, .. }
                | KasmInsn::Kandw { dst_k, .. }
                | KasmInsn::Kandnw { dst_k, .. }
                | KasmInsn::Korw { dst_k, .. }
                | KasmInsn::Knotw { dst_k, .. }
                | KasmInsn::Kandq { dst_k, .. }
                | KasmInsn::Kandnq { dst_k, .. }
                | KasmInsn::Korq { dst_k, .. }
                | KasmInsn::Kxorq { dst_k, .. }
                | KasmInsn::Knotq { dst_k, .. } => {
                    masks.insert(*dst_k);
                }
                _ => {}
            }
        }

        // When leaving a loop span, restore to the pre-loop snapshot so registers only initialized
        // after an early-exit branch inside the loop do not leak into subsequent sibling loops.
        while loop_snapshots.last().is_some_and(|s| s.1 == bi) {
            if let Some((hdr_bi, _end, mut prev_gprs, prev_vecs, prev_masks, prev_facts)) =
                loop_snapshots.pop()
            {
                if let Some(mods) = loop_modified_gprs.get(&hdr_bi) {
                    for r in mods {
                        if let Some(ir) = prev_gprs.get_mut(r) {
                            if !matches!(ir, InvariantReg::Scalar { .. }) {
                                *ir = InvariantReg::Scalar {
                                    min_u64: 0,
                                    max_u64: u64::MAX,
                                    mod_align: 1,
                                };
                            }
                        }
                    }
                }
                gprs = prev_gprs;
                vecs = prev_vecs;
                masks = prev_masks;
                active_facts = prev_facts;
                lea_plus.clear();
                last_cmp = None;
            }
        }
    }
}

fn insn_written_gpr(insn: &KasmInsn) -> Option<Gpr> {
    match insn {
        KasmInsn::Mov64 { dst, .. }
        | KasmInsn::Mov32 { dst, .. }
        | KasmInsn::MovImm64 { dst, .. }
        | KasmInsn::MovImm32 { dst, .. }
        | KasmInsn::XorZero { reg: dst }
        | KasmInsn::LoadU8 { dst, .. }
        | KasmInsn::LoadU16 { dst, .. }
        | KasmInsn::LoadU32 { dst, .. }
        | KasmInsn::LoadU64 { dst, .. }
        | KasmInsn::LoadI8 { dst, .. }
        | KasmInsn::LoadI16 { dst, .. }
        | KasmInsn::LoadI32 { dst, .. }
        | KasmInsn::Movsx8Reg { dst, .. }
        | KasmInsn::Movsx16Reg { dst, .. }
        | KasmInsn::MovsxdReg { dst, .. }
        | KasmInsn::Add64 { dst, .. }
        | KasmInsn::AddImm64 { dst, .. }
        | KasmInsn::Add32 { dst, .. }
        | KasmInsn::AddImm32 { dst, .. }
        | KasmInsn::Sub64 { dst, .. }
        | KasmInsn::SubImm64 { dst, .. }
        | KasmInsn::Sub32 { dst, .. }
        | KasmInsn::SubImm32 { dst, .. }
        | KasmInsn::Adc64 { dst, .. }
        | KasmInsn::AdcImm64 { dst, .. }
        | KasmInsn::Sbb64 { dst, .. }
        | KasmInsn::SbbImm64 { dst, .. }
        | KasmInsn::And64 { dst, .. }
        | KasmInsn::AndImm64 { dst, .. }
        | KasmInsn::Or64 { dst, .. }
        | KasmInsn::Xor64 { dst, .. }
        | KasmInsn::Imul64 { dst, .. }
        | KasmInsn::ImulImm64 { dst, .. }
        | KasmInsn::ShlImm64 { dst, .. }
        | KasmInsn::ShrImm64 { dst, .. }
        | KasmInsn::SarImm64 { dst, .. }
        | KasmInsn::RolImm64 { dst, .. }
        | KasmInsn::RorImm64 { dst, .. }
        | KasmInsn::Inc64 { dst }
        | KasmInsn::Dec64 { dst }
        | KasmInsn::Neg64 { dst }
        | KasmInsn::Not64 { dst }
        | KasmInsn::Popcnt32 { dst, .. }
        | KasmInsn::Popcnt64 { dst, .. }
        | KasmInsn::Tzcnt32 { dst, .. }
        | KasmInsn::Tzcnt64 { dst, .. }
        | KasmInsn::Lzcnt32 { dst, .. }
        | KasmInsn::Lzcnt64 { dst, .. }
        | KasmInsn::Blsr32 { dst, .. }
        | KasmInsn::Blsr64 { dst, .. }
        | KasmInsn::Bswap32 { dst }
        | KasmInsn::Bswap64 { dst }
        | KasmInsn::Lea64 { dst, .. }
        | KasmInsn::Cmov64 { dst, .. }
        | KasmInsn::Pop64 { reg: dst }
        | KasmInsn::VmovqToGpr { dst, .. }
        | KasmInsn::Vmovmskps { dst, .. }
        | KasmInsn::Vmovmskpd { dst, .. }
        | KasmInsn::Vpmovmskb { dst, .. }
        | KasmInsn::KmovwToGpr { dst, .. }
        | KasmInsn::KmovqToGpr { dst, .. } => Some(*dst),
        _ => None,
    }
}

/// Parse a compact `.kasm` text module into a concrete `KasmModule` for `target_abi`
/// (resolving `abi portable` aliases, `let` register aliases, and `const`/`vconst` float sugar).
pub fn parse_kasm_text(src: &str, target_abi: Abi) -> Result<KasmModule, String> {
    parse_kasm_text_with_lines(src, target_abi).map(|(m, _)| m)
}

/// Like `parse_kasm_text`, also returning a parallel `Vec<SourceLoc>` with 1 entry per `KasmInsn`.
pub fn parse_kasm_text_with_lines(
    src: &str,
    target_abi: Abi,
) -> Result<(KasmModule, Vec<SourceLoc>), String> {
    if src.len() > MAX_TEXT_BYTES {
        return Err(format!(
            "KASM text source ({} bytes) exceeds limit of {MAX_TEXT_BYTES} bytes",
            src.len()
        ));
    }

    let mut name = String::new();
    let mut abi = target_abi;
    let mut abi_is_portable = false;
    let mut required_features: Vec<CpuFeature> = Vec::new();
    let mut fp_policy = FpPolicy::ExactBits;
    let mut params: Vec<ParamDecl> = Vec::new();
    let mut regions: Vec<RegionDecl> = Vec::new();
    let mut returns = ReturnDecl::Void;
    let mut max_bytes = 4096usize;
    let mut blocks: Vec<KasmBlock> = Vec::new();
    let mut insn_locs: Vec<SourceLoc> = Vec::new();
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut consts: BTreeMap<String, u32> = BTreeMap::new();
    let mut ctx_offsets: BTreeMap<String, u64> = BTreeMap::new();
    let mut scalar_params: BTreeSet<String> = BTreeSet::new();
    let mut auto_inv_blocks: BTreeSet<usize> = BTreeSet::new();

    let mut cur_ctx_param: Option<(String, Vec<CtxField>)> = None;
    let mut cur_block: Option<KasmBlock> = None;
    let mut cur_src_tag: Option<String> = None;

    for (line_idx, raw_line) in src.lines().enumerate() {
        let lineno = line_idx + 1;
        let trimmed_raw = raw_line.trim();
        if let Some(tag) = trimmed_raw
            .strip_prefix("# @src ")
            .or_else(|| trimmed_raw.strip_prefix("; @src "))
        {
            // Cap debug source tag length to prevent per-instruction memory amplification DoS.
            let t = tag.trim();
            let capped: String = t.chars().take(256).collect();
            cur_src_tag = Some(capped);
            continue;
        }
        let line = strip_comment(raw_line);
        if line.is_empty() {
            continue;
        }

        // Inside `param ctx ctx { ... }` block
        if let Some((pname, mut fields)) = cur_ctx_param.take() {
            if line == "}" {
                params.push(ParamDecl {
                    name: pname,
                    kind: ParamKind::ContextStruct { fields },
                });
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < 3 {
                return Err(format!("line {lineno}: invalid ctx field `{line}`"));
            }
            let off_str = toks[0]
                .strip_prefix('+')
                .ok_or_else(|| format!("line {lineno}: ctx field offset must start with `+`, got `{}`", toks[0]))?;
            let offset = parse_u64(off_str).map_err(|e| format!("line {lineno}: {e}"))?;
            let fname = require_ident(toks[1], "ContextStruct field name")
                .map_err(|e| format!("line {lineno}: {e}"))?;
            let ftype = toks[2..].join(" ");
            let kind = if let Some(inner) = ftype.strip_prefix("ptr(").and_then(|s| s.strip_suffix(')')) {
                CtxFieldKind::Ptr {
                    region: require_ident(inner, "ContextStruct Ptr field region")
                        .map_err(|e| format!("line {lineno}: {e}"))?,
                }
            } else if ftype == "f32" {
                CtxFieldKind::F32
            } else if ftype == "u64" {
                scalar_params.insert(fname.clone());
                CtxFieldKind::Scalar64 {
                    min_u64: 0,
                    max_u64: u64::MAX,
                }
            } else if let Some(rest) = ftype.strip_prefix("u64") {
                scalar_params.insert(fname.clone());
                let (min_u64, max_u64) = parse_range_parens(rest).map_err(|e| format!("line {lineno}: {e}"))?;
                CtxFieldKind::Scalar64 { min_u64, max_u64 }
            } else {
                return Err(format!("line {lineno}: unsupported ctx field type `{ftype}`"));
            };
            ctx_offsets.entry(fname.clone()).or_insert(offset);
            ctx_offsets.insert(format!("{pname}.{fname}"), offset);
            fields.push(CtxField {
                offset,
                name: fname,
                kind,
            });
            cur_ctx_param = Some((pname, fields));
            continue;
        }

        // `let <alias> = <reg>` and `const <NAME> = <f32>` allowed in header or inside blocks
        if let Some(rest) = line.strip_prefix("let ") {
            parse_let_directive(rest, &mut aliases).map_err(|e| format!("line {lineno}: {e}"))?;
            continue;
        }
        if let Some(rest) = line.strip_prefix("const ") {
            parse_const_directive(rest, &mut consts).map_err(|e| format!("line {lineno}: {e}"))?;
            continue;
        }

        // Block label `<label>:` (must be non-empty ASCII identifier, no spaces or tabs, `M3`)
        if line.ends_with(':') && !line.chars().any(char::is_whitespace) {
            let label = &line[..line.len() - 1];
            if label.is_empty() || !label.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
                return Err(format!("line {lineno}: invalid block label '{line}'"));
            }
            if let Some(blk) = cur_block.take() {
                blocks.push(blk);
            }
            cur_block = Some(KasmBlock {
                label: label.to_string(),
                invariant: None,
                insns: Vec::new(),
            });
            continue;
        }

        if let Some(ref mut blk) = cur_block {
            if let Some(rest) = line.strip_prefix("@inv ") {
                let inv = blk.invariant.get_or_insert_with(|| LoopInvariant {
                    regs: BTreeMap::new(),
                    vec_regs: Vec::new(),
                    mask_regs: Vec::new(),
                    saved_stack: Vec::new(),
                    saved_xmm: Vec::new(),
                    facts: Vec::new(),
                    variant: None,
                });
                if rest.trim().eq_ignore_ascii_case("auto") {
                    auto_inv_blocks.insert(blocks.len());
                } else {
                    parse_inv_line(
                        rest,
                        inv,
                        abi,
                        abi_is_portable,
                        params.len(),
                        &aliases,
                        &scalar_params,
                    )
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                }
            } else {
                const MAX_KASM_INSNS: usize = 65_536;
                if insn_locs.len() >= MAX_KASM_INSNS {
                    return Err(format!(
                        "line {lineno}: `.kasm` instruction count exceeds safety limit of {MAX_KASM_INSNS}"
                    ));
                }
                let mut sp = line.splitn(2, char::is_whitespace);
                let mnem = sp.next().unwrap_or("").trim().to_ascii_lowercase();
                let ops_raw = sp.next().unwrap_or("").trim();
                let ops_resolved = substitute_ctx_offsets(ops_raw, &ctx_offsets)
                    .map_err(|e| format!("line {lineno}: {e}"))?;
                let ops_raw = ops_resolved.as_str();
                let loc = SourceLoc {
                    line: lineno,
                    text: {
                        let base: String = line.chars().take(256).collect();
                        match &cur_src_tag {
                            Some(tag) => format!("{base}  [{tag}]"),
                            None => base,
                        }
                    },
                };
                if mnem == "vconst" {
                    let ops = split_operands(ops_raw);
                    if ops.len() != 2 && ops.len() != 3 {
                        return Err(format!(
                            "line {lineno}: `vconst <vec_dst>, <f32|0xHEX|const>[, <scratch_gpr>]` expects 2 or 3 operands"
                        ));
                    }
                    let dst_tok = substitute_aliases(&ops[0], &aliases);
                    let (width, dst) =
                        parse_vec(&dst_tok).map_err(|e| format!("line {lineno}: {e}"))?;
                    if ops.len() == 3 {
                        let scratch_tok = substitute_aliases(&ops[2], &aliases);
                        let _ = parse_gpr_checked(&scratch_tok, abi, params.len())
                            .map_err(|e| format!("line {lineno}: {e}"))?;
                    }
                    let bits: u32 = if let Some(&c) = consts.get(ops[1].trim()) {
                        c
                    } else {
                        parse_const_bits(&ops[1])
                            .map_err(|e| format!("line {lineno}: invalid vconst value '{}': {e}", ops[1]))?
                    };
                    blk.insns.push(KasmInsn::VconstF32 {
                        width,
                        dst,
                        bits,
                    });
                    insn_locs.push(loc);
                } else if mnem == "vconst64" {
                    let ops = split_operands(ops_raw);
                    if ops.len() != 2 {
                        return Err(format!(
                            "line {lineno}: `vconst64 <vec_dst>, <f64|0xHEX>` expects 2 operands"
                        ));
                    }
                    let dst_tok = substitute_aliases(&ops[0], &aliases);
                    let (width, dst) =
                        parse_vec(&dst_tok).map_err(|e| format!("line {lineno}: {e}"))?;
                    let raw_val = ops[1].trim();
                    let bits: u64 = if let Some(hex) = raw_val.strip_prefix("0x").or_else(|| raw_val.strip_prefix("0X")) {
                        u64::from_str_radix(&hex.replace('_', ""), 16)
                            .map_err(|e| format!("line {lineno}: invalid hex vconst64 '{}': {e}", raw_val))?
                    } else {
                        let f: f64 = raw_val
                            .parse()
                            .map_err(|e| format!("line {lineno}: invalid f64 vconst64 '{}': {e}", raw_val))?;
                        f.to_bits()
                    };
                    blk.insns.push(KasmInsn::VconstF64 { width, dst, bits });
                    insn_locs.push(loc);
                } else if let Some(macro_insns) =
                    expand_kasm_macro(&mnem, ops_raw, abi, &aliases)
                        .map_err(|e| format!("line {lineno}: {e}"))?
                {
                    for insn in macro_insns {
                        blk.insns.push(insn);
                        insn_locs.push(loc.clone());
                    }
                } else {
                    let is_jump = mnem == "jmp" || (mnem.starts_with('j') && mnem.len() >= 2);
                    let expanded = if is_jump || ops_raw.is_empty() {
                        line.to_string()
                    } else {
                        format!("{mnem} {}", substitute_aliases(ops_raw, &aliases))
                    };
                    let insn =
                        parse_insn_line(&expanded, abi, params.len()).map_err(|e| format!("line {lineno}: {e}"))?;
                    blk.insns.push(insn);
                    insn_locs.push(loc);
                }
            }
            continue;
        }

        // Header directives
        if let Some(v) = line.strip_prefix("kernel ") {
            name = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("abi ") {
            abi = match v.trim().to_ascii_lowercase().as_str() {
                "win64" => {
                    abi_is_portable = false;
                    Abi::Win64
                }
                "sysv64" => {
                    abi_is_portable = false;
                    Abi::SysV64
                }
                "portable" => {
                    abi_is_portable = true;
                    target_abi
                }
                other => return Err(format!("line {lineno}: unknown abi '{other}'")),
            };
        } else if let Some(v) = line.strip_prefix("features ") {
            let t = v.trim();
            if !t.is_empty() && t != "none" {
                for tok in split_operands(t) {
                    required_features.push(parse_feature(&tok).map_err(|e| format!("line {lineno}: {e}"))?);
                }
            }
        } else if let Some(v) = line.strip_prefix("fp ") {
            let t = v.trim();
            if t == "exact" {
                fp_policy = FpPolicy::ExactBits;
            } else if let Some(inner) = t.strip_prefix("rel(").and_then(|s| s.strip_suffix(')')) {
                let ops = split_operands(inner);
                if ops.len() != 2 {
                    return Err(format!("line {lineno}: `fp rel(rel, abs)` expects 2 floats"));
                }
                let rel: f64 = ops[0].parse().map_err(|e| format!("line {lineno}: {e}"))?;
                let abs: f64 = ops[1].parse().map_err(|e| format!("line {lineno}: {e}"))?;
                if !rel.is_finite()
                    || !abs.is_finite()
                    || rel < 0.0
                    || abs < 0.0
                    || rel.is_sign_negative()
                    || abs.is_sign_negative()
                {
                    return Err(format!(
                        "line {lineno}: `fp rel(rel, abs)` requires finite non-negative tolerances"
                    ));
                }
                fp_policy = FpPolicy::MaxRelErr { rel, abs };
            } else {
                return Err(format!("line {lineno}: invalid fp policy '{t}'"));
            }
        } else if let Some(v) = line.strip_prefix("returns ") {
            returns = match v.trim().to_ascii_lowercase().as_str() {
                "void" => ReturnDecl::Void,
                "f32" => ReturnDecl::Float32,
                "u64" | "i64" => ReturnDecl::Scalar { bits: 64 },
                "u32" | "i32" => ReturnDecl::Scalar { bits: 32 },
                "u16" | "i16" => ReturnDecl::Scalar { bits: 16 },
                "u8" | "i8" => ReturnDecl::Scalar { bits: 8 },
                other => return Err(format!("line {lineno}: unknown return type '{other}'")),
            };
        } else if let Some(v) = line.strip_prefix("max_bytes ") {
            max_bytes = parse_u64(v).map_err(|e| format!("line {lineno}: {e}"))? as usize;
        } else if let Some(v) = line.strip_prefix("region ") {
            let toks: Vec<&str> = v.split_whitespace().collect();
            if toks.len() < 4 {
                return Err(format!("line {lineno}: `region <id> ro|rw elem=<n> len=<p> [align=<n>] [disjoint=<a,b>]`"));
            }
            let id = require_ident(toks[0], "region id").map_err(|e| format!("line {lineno}: {e}"))?;
            let perm = match toks[1] {
                "ro" => RegionPerm::ReadOnly,
                "rw" => RegionPerm::ReadWrite,
                other => return Err(format!("line {lineno}: region perm must be `ro` or `rw`, got '{other}'")),
            };
            let mut elem_size = 0u64;
            let mut len_param = String::new();
            let mut align_bytes = 1u64;
            let mut disjoint_from = Vec::new();
            for kv in &toks[2..] {
                if let Some(val) = kv.strip_prefix("elem=") {
                    elem_size = parse_u64(val).map_err(|e| format!("line {lineno}: {e}"))?;
                } else if let Some(val) = kv.strip_prefix("len=") {
                    len_param = require_ident(val, "region len= length parameter")
                        .map_err(|e| format!("line {lineno}: {e}"))?;
                } else if let Some(val) = kv.strip_prefix("align=") {
                    align_bytes = parse_u64(val).map_err(|e| format!("line {lineno}: {e}"))?;
                } else if let Some(val) = kv.strip_prefix("disjoint=") {
                    disjoint_from = val
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| require_ident(s, "region disjoint= target"))
                        .collect::<Result<Vec<_>, String>>()
                        .map_err(|e| format!("line {lineno}: {e}"))?;
                } else {
                    return Err(format!("line {lineno}: unknown region attribute '{kv}'"));
                }
            }
            regions.push(RegionDecl {
                id,
                perm,
                elem_size,
                len_param,
                disjoint_from,
                align_bytes,
            });
        } else if let Some(v) = line.strip_prefix("param ") {
            let mut sp = v.trim().splitn(2, char::is_whitespace);
            let pname = require_ident(sp.next().unwrap_or(""), "parameter name")
                .map_err(|e| format!("line {lineno}: {e}"))?;
            let spec = sp.next().unwrap_or("").trim();
            if spec == "ctx {" {
                cur_ctx_param = Some((pname, Vec::new()));
            } else if let Some(inner) = spec.strip_prefix("ptr(").and_then(|s| s.strip_suffix(')')) {
                params.push(ParamDecl {
                    name: pname,
                    kind: ParamKind::Ptr {
                        region: require_ident(inner, "pointer parameter region")
                            .map_err(|e| format!("line {lineno}: {e}"))?,
                    },
                });
            } else {
                let (bits, rest) = if let Some(r) = spec.strip_prefix("u64").or_else(|| spec.strip_prefix("i64")) {
                    (64u8, r.trim())
                } else if let Some(r) = spec.strip_prefix("u32").or_else(|| spec.strip_prefix("i32")) {
                    (32u8, r.trim())
                } else if let Some(r) = spec.strip_prefix("u16").or_else(|| spec.strip_prefix("i16")) {
                    (16u8, r.trim())
                } else if let Some(r) = spec.strip_prefix("u8").or_else(|| spec.strip_prefix("i8")) {
                    (8u8, r.trim())
                } else {
                    return Err(format!("line {lineno}: unknown param spec '{spec}'"));
                };
                let (min_u64, max_u64) = if rest.is_empty() {
                    let max_for_bits = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                    (0, max_for_bits)
                } else {
                    parse_range_parens(rest).map_err(|e| format!("line {lineno}: {e}"))?
                };
                scalar_params.insert(pname.clone());
                params.push(ParamDecl {
                    name: pname,
                    kind: ParamKind::Scalar {
                        bits,
                        min_u64,
                        max_u64,
                    },
                });
            }
        } else {
            return Err(format!("line {lineno}: unrecognized header directive `{line}`"));
        }
    }

    if let Some(blk) = cur_block {
        blocks.push(blk);
    }
    if cur_ctx_param.is_some() {
        return Err("unclosed `param ... ctx {` block".into());
    }

    let contract = Contract {
        name,
        abi,
        required_features,
        fp_policy,
        params,
        regions,
        returns,
        max_bytes,
    };

    if !auto_inv_blocks.is_empty() {
        infer_auto_invariants(&contract, &mut blocks, &auto_inv_blocks);
    }

    // Never leave a phantom all-empty `Some(LoopInvariant)` on a block (e.g. when `abi portable`
    // filters Win64-only `@inv xmm_stack xmm6..=15` on SysV64), ensuring `format_kasm -> parse_kasm_text`
    // round-trips losslessly with identical proof maps and verifier verdicts (`F-008`).
    for blk in &mut blocks {
        if let Some(inv) = &blk.invariant {
            if inv.regs.is_empty()
                && inv.vec_regs.is_empty()
                && inv.mask_regs.is_empty()
                && inv.saved_stack.is_empty()
                && inv.saved_xmm.is_empty()
                && inv.facts.is_empty()
                && inv.variant.is_none()
            {
                blk.invariant = None;
            }
        }
    }

    Ok((
        KasmModule {
            contract,
            blocks,
        },
        insn_locs,
    ))
}

/// Convenience: parse compact `.kasm` text for `target_abi` and assemble into bytes + `ProofMap`.
pub fn encode_kasm_text(
    src: &str,
    target_abi: Abi,
) -> Result<(KasmModule, Vec<u8>, ProofMap), String> {
    let module = parse_kasm_text(src, target_abi)?;
    let (bytes, proof) = encode_kasm(&module).map_err(|e: EncodeError| e.to_string())?;
    Ok((module, bytes, proof))
}

/// Parse compact `.kasm` text and assemble into bytes, `ProofMap`, and `.kasm` line-number `SourceMap`.
pub fn encode_kasm_text_with_map(
    src: &str,
    target_abi: Abi,
) -> Result<(KasmModule, Vec<u8>, ProofMap, SourceMap), String> {
    let (module, locs) = parse_kasm_text_with_lines(src, target_abi)?;
    let (bytes, proof, offsets) =
        encode_kasm_with_offsets(&module).map_err(|e: EncodeError| e.to_string())?;
    let mut map = SourceMap::default();
    for (off, loc) in offsets.into_iter().zip(locs) {
        map.offsets.insert(off, loc);
    }
    Ok((module, bytes, proof, map))
}

fn fmt_vec(w: KasmVecWidth, idx: u8) -> String {
    match w {
        KasmVecWidth::W128 => format!("xmm{idx}"),
        KasmVecWidth::W256 => format!("ymm{idx}"),
        KasmVecWidth::W512 => format!("zmm{idx}"),
    }
}

fn fmt_mem(m: KasmMem) -> String {
    let mut s = format!("[{}", m.base.name());
    if let Some((idx, sc)) = m.index {
        if sc == 1 {
            let _ = write!(s, " + {}", idx.name());
        } else {
            let _ = write!(s, " + {}*{sc}", idx.name());
        }
    }
    if m.disp > 0 {
        let _ = write!(s, " + {}", m.disp);
    } else if m.disp < 0 {
        let _ = write!(s, " - {}", m.disp.unsigned_abs());
    }
    s.push(']');
    s
}

fn fmt_cond(c: KasmCond) -> &'static str {
    match c {
        KasmCond::E => "e",
        KasmCond::Ne => "ne",
        KasmCond::B => "b",
        KasmCond::Be => "be",
        KasmCond::A => "a",
        KasmCond::Ae => "ae",
        KasmCond::L => "l",
        KasmCond::Le => "le",
        KasmCond::G => "g",
        KasmCond::Ge => "ge",
        KasmCond::O => "o",
        KasmCond::No => "no",
        KasmCond::S => "s",
        KasmCond::Ns => "ns",
    }
}

fn fmt_feature(f: CpuFeature) -> &'static str {
    match f {
        CpuFeature::Sse2 => "sse2",
        CpuFeature::Popcnt => "popcnt",
        CpuFeature::Bmi1 => "bmi1",
        CpuFeature::Lzcnt => "lzcnt",
        CpuFeature::F16c => "f16c",
        CpuFeature::Avx2 => "avx2",
        CpuFeature::Fma => "fma",
        CpuFeature::Avx512F => "avx512f",
        CpuFeature::Avx512Bw => "avx512bw",
        CpuFeature::Avx512Dq => "avx512dq",
        CpuFeature::Avx512Vl => "avx512vl",
        CpuFeature::Neon => "neon",
        CpuFeature::ArmFp16 => "arm_fp16",
        CpuFeature::ArmSve => "arm_sve",
        CpuFeature::ArmSve2 => "arm_sve2",
    }
}

/// Lossless pretty-printer converting any `KasmModule` into compact `.kasm` text syntax.
pub fn format_kasm(module: &KasmModule) -> String {
    let mut out = String::new();
    let c = &module.contract;
    let _ = writeln!(out, "kernel {}", c.name);
    let _ = writeln!(
        out,
        "abi {}",
        match c.abi {
            Abi::Win64 => "win64",
            Abi::SysV64 => "sysv64",
            Abi::Aapcs64 => "aapcs64",
        }
    );
    if !c.required_features.is_empty() {
        let fs: Vec<&str> = c.required_features.iter().copied().map(fmt_feature).collect();
        let _ = writeln!(out, "features {}", fs.join(", "));
    }
    match c.fp_policy {
        FpPolicy::ExactBits => {
            let _ = writeln!(out, "fp exact");
        }
        FpPolicy::MaxRelErr { rel, abs } => {
            let _ = writeln!(out, "fp rel({rel}, {abs})");
        }
    }
    let ret_s = match c.returns {
        ReturnDecl::Void => "void",
        ReturnDecl::Float32 => "f32",
        ReturnDecl::Scalar { bits: 64 } => "u64",
        ReturnDecl::Scalar { bits: 32 } => "u32",
        ReturnDecl::Scalar { bits: 16 } => "u16",
        ReturnDecl::Scalar { bits: 8 } => "u8",
        ReturnDecl::Scalar { .. } => "u64",
    };
    let _ = writeln!(out, "returns {ret_s}");
    if c.max_bytes != 4096 {
        let _ = writeln!(out, "max_bytes {}", c.max_bytes);
    }

    for r in &c.regions {
        let perm = match r.perm {
            RegionPerm::ReadOnly => "ro",
            RegionPerm::ReadWrite => "rw",
        };
        let _ = write!(
            out,
            "region {} {perm} elem={} len={}",
            r.id, r.elem_size, r.len_param
        );
        if r.align_bytes != 1 {
            let _ = write!(out, " align={}", r.align_bytes);
        }
        if !r.disjoint_from.is_empty() {
            let _ = write!(out, " disjoint={}", r.disjoint_from.join(","));
        }
        out.push('\n');
    }

    for p in &c.params {
        match &p.kind {
            ParamKind::Ptr { region } => {
                let _ = writeln!(out, "param {} ptr({region})", p.name);
            }
            ParamKind::Scalar {
                bits,
                min_u64,
                max_u64,
            } => {
                let _ = writeln!(out, "param {} u{bits}({min_u64}..={max_u64})", p.name);
            }
            ParamKind::ContextStruct { fields } => {
                let _ = writeln!(out, "param {} ctx {{", p.name);
                for f in fields {
                    match &f.kind {
                        CtxFieldKind::Ptr { region } => {
                            let _ = writeln!(out, "  +{} {} ptr({region})", f.offset, f.name);
                        }
                        CtxFieldKind::Scalar64 { min_u64, max_u64 } => {
                            let _ = writeln!(
                                out,
                                "  +{} {} u64({min_u64}..={max_u64})",
                                f.offset, f.name
                            );
                        }
                        CtxFieldKind::F32 => {
                            let _ = writeln!(out, "  +{} {} f32", f.offset, f.name);
                        }
                    }
                }
                let _ = writeln!(out, "}}");
            }
        }
    }

    for blk in &module.blocks {
        let _ = writeln!(out, "\n{}:", blk.label);
        if let Some(inv) = &blk.invariant {
            for (&g, ir) in &inv.regs {
                match ir {
                    InvariantReg::Scalar {
                        min_u64,
                        max_u64,
                        mod_align,
                    } => {
                        let _ = write!(out, "  @inv reg {} = scalar", g.name());
                        if *min_u64 != 0 || *max_u64 != u64::MAX {
                            let _ = write!(out, "({min_u64}..={max_u64})");
                        }
                        if *mod_align != 1 {
                            let _ = write!(out, " mod={mod_align}");
                        }
                        out.push('\n');
                    }
                    InvariantReg::EqParam { param } => {
                        let _ = writeln!(out, "  @inv reg {} = eq({param})", g.name());
                    }
                    InvariantReg::EqParamSub { param, delta } => {
                        let _ = writeln!(out, "  @inv reg {} = eqsub({param}, {delta})", g.name());
                    }
                    InvariantReg::PtrConst {
                        region,
                        offset_bytes,
                    } => {
                        let _ = writeln!(
                            out,
                            "  @inv reg {} = ptr({region}, {offset_bytes})",
                            g.name()
                        );
                    }
                    InvariantReg::CtxPtr { param } => {
                        let _ = writeln!(out, "  @inv reg {} = ctx({param})", g.name());
                    }
                    InvariantReg::Initial { reg } => {
                        let _ = writeln!(out, "  @inv reg {} = initial({})", g.name(), reg.name());
                    }
                }
            }
            if !inv.vec_regs.is_empty() {
                let vs: Vec<String> = inv.vec_regs.iter().map(|v| v.to_string()).collect();
                let _ = writeln!(out, "  @inv vec {}", vs.join(", "));
            }
            if !inv.mask_regs.is_empty() {
                let ms: Vec<String> = inv.mask_regs.iter().map(|k| format!("k{k}")).collect();
                let _ = writeln!(out, "  @inv mask {}", ms.join(", "));
            }
            if !inv.saved_stack.is_empty() {
                let ss: Vec<&str> = inv.saved_stack.iter().map(|g| g.name()).collect();
                let _ = writeln!(out, "  @inv stack {}", ss.join(", "));
            }
            if !inv.saved_xmm.is_empty() {
                let xs: Vec<String> = inv.saved_xmm.iter().map(|v| format!("xmm{v}")).collect();
                let _ = writeln!(out, "  @inv xmm_stack {}", xs.join(", "));
            }
            for f in &inv.facts {
                match f {
                    SymFact::RegLeParam { reg, param } => {
                        let _ = writeln!(out, "  @inv fact {} <= {param}", reg.name());
                    }
                    SymFact::RegLtParam { reg, param } => {
                        let _ = writeln!(out, "  @inv fact {} < {param}", reg.name());
                    }
                    SymFact::RegPlusLeParam { reg, offset, param } => {
                        let _ = writeln!(out, "  @inv fact {} + {offset} <= {param}", reg.name());
                    }
                    SymFact::RegLeReg { lhs, rhs } => {
                        let _ = writeln!(out, "  @inv fact {} <= {}", lhs.name(), rhs.name());
                    }
                    SymFact::RegLtReg { lhs, rhs } => {
                        let _ = writeln!(out, "  @inv fact {} < {}", lhs.name(), rhs.name());
                    }
                }
            }
            if let Some(v) = &inv.variant {
                match v {
                    LoopVariant::ParamMinusReg { param, reg } => {
                        let _ = writeln!(out, "  @inv var {param} - {}", reg.name());
                    }
                    LoopVariant::RegDecreasing { reg } => {
                        let _ = writeln!(out, "  @inv var dec({})", reg.name());
                    }
                }
            }
        }

        for insn in &blk.insns {
            let line = fmt_insn(insn);
            let _ = writeln!(out, "  {line}");
        }
    }

    out
}

fn fmt_insn(insn: &KasmInsn) -> String {
    match insn {
        KasmInsn::Nop => "nop".into(),
        KasmInsn::Mov64 { dst, src } => format!("mov {}, {}", dst.name(), src.name()),
        KasmInsn::Mov32 { dst, src } => format!("mov32 {}, {}", dst.name(), src.name()),
        KasmInsn::MovImm64 { dst, imm } => format!("mov {}, {imm}", dst.name()),
        KasmInsn::MovImm32 { dst, imm } => format!("mov32 {}, {imm}", dst.name()),
        KasmInsn::XorZero { reg } => format!("xor0 {}", reg.name()),
        KasmInsn::LoadU8 { dst, mem } => format!("ld8 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadU16 { dst, mem } => format!("ld16 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadU32 { dst, mem } => format!("ld32 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadU64 { dst, mem } => format!("ld64 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadI8 { dst, mem } => format!("ldsx8 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadI16 { dst, mem } => format!("ldsx16 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::LoadI32 { dst, mem } => format!("ldsx32 {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::Movsx8Reg { dst, src } => format!("movsx8 {}, {}", dst.name(), src.name()),
        KasmInsn::Movsx16Reg { dst, src } => format!("movsx16 {}, {}", dst.name(), src.name()),
        KasmInsn::MovsxdReg { dst, src } => format!("movsxd {}, {}", dst.name(), src.name()),
        KasmInsn::StoreU8 { mem, src } => format!("st8 {}, {}", fmt_mem(*mem), src.name()),
        KasmInsn::StoreU16 { mem, src } => format!("st16 {}, {}", fmt_mem(*mem), src.name()),
        KasmInsn::StoreU32 { mem, src } => format!("st32 {}, {}", fmt_mem(*mem), src.name()),
        KasmInsn::StoreU64 { mem, src } => format!("st64 {}, {}", fmt_mem(*mem), src.name()),
        KasmInsn::Add64 { dst, src } => format!("add {}, {}", dst.name(), src.name()),
        KasmInsn::AddImm64 { dst, imm } => format!("add {}, {imm}", dst.name()),
        KasmInsn::Add32 { dst, src } => format!("add32 {}, {}", dst.name(), src.name()),
        KasmInsn::AddImm32 { dst, imm } => format!("add32 {}, {imm}", dst.name()),
        KasmInsn::Sub64 { dst, src } => format!("sub {}, {}", dst.name(), src.name()),
        KasmInsn::SubImm64 { dst, imm } => format!("sub {}, {imm}", dst.name()),
        KasmInsn::Sub32 { dst, src } => format!("sub32 {}, {}", dst.name(), src.name()),
        KasmInsn::SubImm32 { dst, imm } => format!("sub32 {}, {imm}", dst.name()),
        KasmInsn::Adc64 { dst, src } => format!("adc {}, {}", dst.name(), src.name()),
        KasmInsn::AdcImm64 { dst, imm } => format!("adc {}, {imm}", dst.name()),
        KasmInsn::Sbb64 { dst, src } => format!("sbb {}, {}", dst.name(), src.name()),
        KasmInsn::SbbImm64 { dst, imm } => format!("sbb {}, {imm}", dst.name()),
        KasmInsn::And64 { dst, src } => format!("and {}, {}", dst.name(), src.name()),
        KasmInsn::AndImm64 { dst, imm } => format!("and {}, {imm}", dst.name()),
        KasmInsn::Or64 { dst, src } => format!("or {}, {}", dst.name(), src.name()),
        KasmInsn::Xor64 { dst, src } => format!("xor {}, {}", dst.name(), src.name()),
        KasmInsn::Imul64 { dst, src } => format!("imul {}, {}", dst.name(), src.name()),
        KasmInsn::ImulImm64 { dst, src, imm } => format!("imul {}, {}, {imm}", dst.name(), src.name()),
        KasmInsn::ShlImm64 { dst, count } => format!("shl {}, {count}", dst.name()),
        KasmInsn::ShrImm64 { dst, count } => format!("shr {}, {count}", dst.name()),
        KasmInsn::SarImm64 { dst, count } => format!("sar {}, {count}", dst.name()),
        KasmInsn::RolImm64 { dst, count } => format!("rol {}, {count}", dst.name()),
        KasmInsn::RorImm64 { dst, count } => format!("ror {}, {count}", dst.name()),
        KasmInsn::Inc64 { dst } => format!("inc {}", dst.name()),
        KasmInsn::Dec64 { dst } => format!("dec {}", dst.name()),
        KasmInsn::Neg64 { dst } => format!("neg {}", dst.name()),
        KasmInsn::Not64 { dst } => format!("not {}", dst.name()),
        KasmInsn::Popcnt32 { dst, src } => format!("popcnt32 {}, {}", dst.name(), src.name()),
        KasmInsn::Popcnt64 { dst, src } => format!("popcnt {}, {}", dst.name(), src.name()),
        KasmInsn::Tzcnt32 { dst, src } => format!("tzcnt32 {}, {}", dst.name(), src.name()),
        KasmInsn::Tzcnt64 { dst, src } => format!("tzcnt {}, {}", dst.name(), src.name()),
        KasmInsn::Lzcnt32 { dst, src } => format!("lzcnt32 {}, {}", dst.name(), src.name()),
        KasmInsn::Lzcnt64 { dst, src } => format!("lzcnt {}, {}", dst.name(), src.name()),
        KasmInsn::Blsr32 { dst, src } => format!("blsr32 {}, {}", dst.name(), src.name()),
        KasmInsn::Blsr64 { dst, src } => format!("blsr {}, {}", dst.name(), src.name()),
        KasmInsn::Bswap32 { dst } => format!("bswap32 {}", dst.name()),
        KasmInsn::Bswap64 { dst } => format!("bswap {}", dst.name()),
        KasmInsn::Lea64 { dst, mem } => format!("lea {}, {}", dst.name(), fmt_mem(*mem)),
        KasmInsn::Cmp64 { lhs, rhs } => format!("cmp {}, {}", lhs.name(), rhs.name()),
        KasmInsn::CmpImm64 { lhs, imm } => format!("cmp {}, {imm}", lhs.name()),
        KasmInsn::Test64 { lhs, rhs } => format!("test {}, {}", lhs.name(), rhs.name()),
        KasmInsn::Cmov64 { cond, dst, src } => {
            format!("cmov{} {}, {}", fmt_cond(*cond), dst.name(), src.name())
        }
        KasmInsn::Push64 { reg } => format!("push {}", reg.name()),
        KasmInsn::Pop64 { reg } => format!("pop {}", reg.name()),
        KasmInsn::Vzeroupper => "vzeroupper".into(),
        KasmInsn::Sfence => "sfence".into(),
        KasmInsn::PrefetchT0 { mem } => format!("prefetcht0 {}", fmt_mem(*mem)),
        KasmInsn::PrefetchNta { mem } => format!("prefetchnta {}", fmt_mem(*mem)),
        KasmInsn::VecZero { width, dst } => format!("vzero {}", fmt_vec(*width, *dst)),
        KasmInsn::VmovupsLoad { width, dst, mem } => {
            format!("vmovups {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VmovupsStore { width, mem, src } => {
            format!("vmovups {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovupsReg { width, dst, src } => {
            format!("vmovups {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::VmovdquLoad { width, dst, mem } => {
            format!("vmovdqu {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VmovdquStore { width, mem, src } => {
            format!("vmovdqu {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovdquReg { width, dst, src } => {
            format!("vmovdqu {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vmovdqu8Load { width, dst, mem } => {
            format!("vmovdqu8 {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::Vmovdqu8Store { width, mem, src } => {
            format!("vmovdqu8 {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::Vmovdqu8Reg { width, dst, src } => {
            format!("vmovdqu8 {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::VmovntdqStore { width, mem, src } => {
            format!("vmovntdq {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovntpsStore { width, mem, src } => {
            format!("vmovntps {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovntpdStore { width, mem, src } => {
            format!("vmovntpd {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovssLoad { dst, mem } => format!("vmovss xmm{dst}, {}", fmt_mem(*mem)),
        KasmInsn::VmovssStore { mem, src } => format!("vmovss {}, xmm{src}", fmt_mem(*mem)),
        KasmInsn::VbroadcastssMem { width, dst, mem } => {
            format!("vbroadcastss {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VbroadcastssReg { width, dst, src } => {
            format!("vbroadcastss {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VconstF32 { width, dst, bits } => {
            let f = f32::from_bits(*bits);
            let s = f.to_string();
            if f.is_finite() && s.parse::<f32>().map(f32::to_bits) == Ok(*bits) {
                format!("vconst {}, {s}", fmt_vec(*width, *dst))
            } else {
                format!("vconst {}, 0x{bits:08x}", fmt_vec(*width, *dst))
            }
        }
        KasmInsn::VpbroadcastbReg { width, dst, src } => {
            format!("vpbroadcastb {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpbroadcastwReg { width, dst, src } => {
            format!("vpbroadcastw {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpbroadcastwGpr { width, dst, src } => {
            format!("vpbroadcastw {}, {}", fmt_vec(*width, *dst), src.name())
        }
        KasmInsn::VpbroadcastwMem { width, dst, mem } => {
            format!("vpbroadcastw {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpbroadcastdReg { width, dst, src } => {
            format!("vpbroadcastd {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpbroadcastdGpr { width, dst, src } => {
            format!("vpbroadcastd {}, {}", fmt_vec(*width, *dst), src.name())
        }
        KasmInsn::VpbroadcastdMem { width, dst, mem } => {
            format!("vpbroadcastd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpbroadcastqReg { width, dst, src } => {
            format!("vpbroadcastq {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpbroadcastqGpr { width, dst, src } => {
            format!("vpbroadcastq {}, {}", fmt_vec(*width, *dst), src.name())
        }
        KasmInsn::VpbroadcastqMem { width, dst, mem } => {
            format!("vpbroadcastq {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxdqLoad { width, dst, mem } => {
            format!("vpmovzxdq {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxdqReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovzxdq {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::VpmovsxbwLoad { width, dst, mem } => {
            format!("vpmovsxbw {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovsxbwReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovsxbw {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::VpmovzxbwLoad { width, dst, mem } => {
            format!("vpmovzxbw {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxbwReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovzxbw {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::VpmovsxwdLoad { width, dst, mem } => {
            format!("vpmovsxwd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovsxwdReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovsxwd {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::VpmovzxwdLoad { width, dst, mem } => {
            format!("vpmovzxwd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxwdReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovzxwd {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::VpmovsxbdLoad { width, dst, mem } => {
            format!("vpmovsxbd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovsxbdReg { width, dst, src } => {
            format!("vpmovsxbd {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpmovsxwqLoad { width, dst, mem } => {
            format!("vpmovsxwq {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovsxwqReg { width, dst, src } => {
            format!("vpmovsxwq {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::Vpaddd { width, dst, src1, src2 } => format!(
            "vpaddd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpsubd { width, dst, src1, src2 } => format!(
            "vpsubd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpaddq { width, dst, src1, src2 } => format!(
            "vpaddq {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpsubq { width, dst, src1, src2 } => format!(
            "vpsubq {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmulld { width, dst, src1, src2 } => format!(
            "vpmulld {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmuludq { width, dst, src1, src2 } => format!(
            "vpmuludq {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpminsd { width, dst, src1, src2 } => format!(
            "vpminsd {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmaxsd { width, dst, src1, src2 } => format!(
            "vpmaxsd {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpminud { width, dst, src1, src2 } => format!(
            "vpminud {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmaxud { width, dst, src1, src2 } => format!(
            "vpmaxud {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpminsq { width, dst, src1, src2 } => format!(
            "vpminsq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmaxsq { width, dst, src1, src2 } => format!(
            "vpmaxsq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpminuq { width, dst, src1, src2 } => format!(
            "vpminuq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmaxuq { width, dst, src1, src2 } => format!(
            "vpmaxuq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpaddw { width, dst, src1, src2 } => format!(
            "vpaddw {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpsubw { width, dst, src1, src2 } => format!(
            "vpsubw {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpmullw { width, dst, src1, src2 } => format!(
            "vpmullw {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpabsb { width, dst, src } => format!(
            "vpabsb {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::Vpsignb { width, dst, src1, src2 } => format!(
            "vpsignb {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpackuswb { width, dst, src1, src2 } => format!(
            "vpackuswb {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpunpcklbw { width, dst, src1, src2 } => format!(
            "vpunpcklbw {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpunpckhbw { width, dst, src1, src2 } => format!(
            "vpunpckhbw {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpermd { width, dst, src1, src2 } => format!(
            "vpermd {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::VpermqReg { width, dst, src1, src2 } => format!(
            "vpermq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::VpermqImm { width, dst, src, imm } => format!(
            "vpermq {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::Vpshufb { width, dst, src1, src2 } => format!(
            "vpshufb {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::VpshufdImm { width, dst, src, imm } => format!(
            "vpshufd {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpslldImm { width, dst, src, imm } => format!(
            "vpslld {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsrldImm { width, dst, src, imm } => format!(
            "vpsrld {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsllqImm { width, dst, src, imm } => format!(
            "vpsllq {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsrlqImm { width, dst, src, imm } => format!(
            "vpsrlq {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsraqImm { width, dst, src, imm } => format!(
            "vpsraq {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsllwImm { width, dst, src, imm } => format!(
            "vpsllw {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsrlwImm { width, dst, src, imm } => format!(
            "vpsrlw {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::VpsrawImm { width, dst, src, imm } => format!(
            "vpsraw {}, {}, {imm}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src)
        ),
        KasmInsn::Vpand { width, dst, src1, src2 } => format!(
            "vpand {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpandn { width, dst, src1, src2 } => format!(
            "vpandn {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpandq { width, dst, src1, src2 } => format!(
            "vpandq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpandnq { width, dst, src1, src2 } => format!(
            "vpandnq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpor { width, dst, src1, src2 } => format!(
            "vpor {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vporq { width, dst, src1, src2 } => format!(
            "vporq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpxor { width, dst, src1, src2 } => format!(
            "vpxor {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpxorq { width, dst, src1, src2 } => format!(
            "vpxorq {}, {}, {}",
            fmt_vec(*width, *dst), fmt_vec(*width, *src1), fmt_vec(*width, *src2)
        ),
        KasmInsn::Vaddps { width, dst, src1, src2 } => format!(
            "vaddps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vsubps { width, dst, src1, src2 } => format!(
            "vsubps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vaddss { dst, src1, src2 } => format!("vaddss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vsubss { dst, src1, src2 } => format!("vsubss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vmulps { width, dst, src1, src2 } => format!(
            "vmulps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vmulss { dst, src1, src2 } => format!("vmulss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vdivps { width, dst, src1, src2 } => format!(
            "vdivps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vdivss { dst, src1, src2 } => format!("vdivss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vminps { width, dst, src1, src2 } => format!(
            "vminps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vmaxps { width, dst, src1, src2 } => format!(
            "vmaxps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vminss { dst, src1, src2 } => format!("vminss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vmaxss { dst, src1, src2 } => format!("vmaxss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vsqrtps { width, dst, src } => {
            format!("vsqrtps {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vsqrtss { dst, src1, src2 } => format!("vsqrtss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vrsqrt14ps { width, dst, src } => format!(
            "vrsqrt14ps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vrcp14ps { width, dst, src } => format!(
            "vrcp14ps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vrsqrtps { width, dst, src } => format!(
            "vrsqrtps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vrcpps { width, dst, src } => format!(
            "vrcpps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vcvttps2dq { width, dst, src } => format!(
            "vcvttps2dq {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vcvtdq2ps { width, dst, src } => format!(
            "vcvtdq2ps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vcvtudq2ps { width, dst, src } => format!(
            "vcvtudq2ps {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Vcvtps2pdReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtps2pd {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::Vcvtps2pdMem { width, dst, mem } => {
            format!("vcvtps2pd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::Vcvtdq2pdReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtdq2pd {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::Vcvtdq2pdMem { width, dst, mem } => {
            format!("vcvtdq2pd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::Vcvtudq2pdReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtudq2pd {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::Vcvtudq2pdMem { width, dst, mem } => {
            format!("vcvtudq2pd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::Vcvtpd2ps { src_width, dst, src } => {
            let dw = if *src_width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtpd2ps {}, {}", fmt_vec(dw, *dst), fmt_vec(*src_width, *src))
        }
        KasmInsn::Vcvttpd2dq { src_width, dst, src } => {
            let dw = if *src_width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvttpd2dq {}, {}", fmt_vec(dw, *dst), fmt_vec(*src_width, *src))
        }
        KasmInsn::Vcvtsd2ss { dst, src1, src2 } => format!("vcvtsd2ss xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vcvtss2sd { dst, src1, src2 } => format!("vcvtss2sd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vcvtph2psReg { width, dst, src } => {
            let sw = if *width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtph2ps {}, {}", fmt_vec(*width, *dst), fmt_vec(sw, *src))
        }
        KasmInsn::Vcvtph2psMem { width, dst, mem } => {
            format!("vcvtph2ps {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::Vcvtps2phReg { src_width, dst, src, imm } => {
            let dw = if *src_width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vcvtps2ph {}, {}, {imm}", fmt_vec(dw, *dst), fmt_vec(*src_width, *src))
        }
        KasmInsn::Vcvtps2phMem { src_width, mem, src, imm } => {
            format!("vcvtps2ph {}, {}, {imm}", fmt_mem(*mem), fmt_vec(*src_width, *src))
        }
        KasmInsn::VpmovqdReg { src_width, dst, src } => {
            let dw = if *src_width == KasmVecWidth::W512 { KasmVecWidth::W256 } else { KasmVecWidth::W128 };
            format!("vpmovqd {}, {}", fmt_vec(dw, *dst), fmt_vec(*src_width, *src))
        }
        KasmInsn::VpmovqdMem { src_width, mem, src } => {
            format!("vpmovqd {}, {}", fmt_mem(*mem), fmt_vec(*src_width, *src))
        }
        KasmInsn::Vroundps { width, dst, src, imm } => {
            format!("vroundps {}, {}, {imm}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vroundpd { width, dst, src, imm } => {
            format!("vroundpd {}, {}, {imm}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vroundss { dst, src1, src2, imm } => {
            format!("vroundss xmm{dst}, xmm{src1}, xmm{src2}, {imm}")
        }
        KasmInsn::Vroundsd { dst, src1, src2, imm } => {
            format!("vroundsd xmm{dst}, xmm{src1}, xmm{src2}, {imm}")
        }
        KasmInsn::Vrndscaleps { width, dst, src, imm } => {
            format!("vrndscaleps {}, {}, {imm}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vrndscalepd { width, dst, src, imm } => {
            format!("vrndscalepd {}, {}, {imm}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vrndscaless { dst, src1, src2, imm } => {
            format!("vrndscaless xmm{dst}, xmm{src1}, xmm{src2}, {imm}")
        }
        KasmInsn::Vrndscalesd { dst, src1, src2, imm } => {
            format!("vrndscalesd xmm{dst}, xmm{src1}, xmm{src2}, {imm}")
        }
        KasmInsn::Vandps { width, dst, src1, src2 } => format!(
            "vandps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vandnps { width, dst, src1, src2 } => format!(
            "vandnps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vorps { width, dst, src1, src2 } => format!(
            "vorps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vxorps { width, dst, src1, src2 } => format!(
            "vxorps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vandpd { width, dst, src1, src2 } => format!(
            "vandpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vandnpd { width, dst, src1, src2 } => format!(
            "vandnpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vorpd { width, dst, src1, src2 } => format!(
            "vorpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vxorpd { width, dst, src1, src2 } => format!(
            "vxorpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpmovzxbdLoad { width, dst, mem } => {
            format!("vpmovzxbd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxbdReg { width, dst, src } => {
            format!("vpmovzxbd {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpmovzxbqLoad { width, dst, mem } => {
            format!("vpmovzxbq {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VpmovzxbqReg { width, dst, src } => {
            format!("vpmovzxbq {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VpmovusdbStore { width, mem, src } => {
            format!("vpmovusdb {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::Vpmaxub { width, dst, src1, src2 } => format!(
            "vpmaxub {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpminub { width, dst, src1, src2 } => format!(
            "vpminub {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpsubusb { width, dst, src1, src2 } => format!(
            "vpsubusb {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpaddusb { width, dst, src1, src2 } => format!(
            "vpaddusb {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VmovupdLoad { width, dst, mem } => {
            format!("vmovupd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VmovupdStore { width, mem, src } => {
            format!("vmovupd {}, {}", fmt_mem(*mem), fmt_vec(*width, *src))
        }
        KasmInsn::VmovupdReg { width, dst, src } => {
            format!("vmovupd {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::VmovsdLoad { dst, mem } => format!("vmovsd xmm{dst}, {}", fmt_mem(*mem)),
        KasmInsn::VmovsdStore { mem, src } => format!("vmovsd {}, xmm{src}", fmt_mem(*mem)),
        KasmInsn::VbroadcastsdMem { width, dst, mem } => {
            format!("vbroadcastsd {}, {}", fmt_vec(*width, *dst), fmt_mem(*mem))
        }
        KasmInsn::VbroadcastsdReg { width, dst, src } => {
            format!("vbroadcastsd {}, xmm{src}", fmt_vec(*width, *dst))
        }
        KasmInsn::VconstF64 { width, dst, bits } => {
            format!("vconst64 {}, 0x{bits:016x}", fmt_vec(*width, *dst))
        }
        KasmInsn::Vaddpd { width, dst, src1, src2 } => format!(
            "vaddpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vsubpd { width, dst, src1, src2 } => format!(
            "vsubpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vmulpd { width, dst, src1, src2 } => format!(
            "vmulpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vdivpd { width, dst, src1, src2 } => format!(
            "vdivpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vminpd { width, dst, src1, src2 } => format!(
            "vminpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vmaxpd { width, dst, src1, src2 } => format!(
            "vmaxpd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vsqrtpd { width, dst, src } => {
            format!("vsqrtpd {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vaddsd { dst, src1, src2 } => format!("vaddsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vsubsd { dst, src1, src2 } => format!("vsubsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vmulsd { dst, src1, src2 } => format!("vmulsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vdivsd { dst, src1, src2 } => format!("vdivsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vminsd { dst, src1, src2 } => format!("vminsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vmaxsd { dst, src1, src2 } => format!("vmaxsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vsqrtsd { dst, src1, src2 } => format!("vsqrtsd xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::Vfmadd231pdReg { width, dst, src1, src2 } => format!(
            "vfmadd231pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmsub231pdReg { width, dst, src1, src2 } => format!(
            "vfmsub231pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmadd231pdReg { width, dst, src1, src2 } => format!(
            "vfnmadd231pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmadd213pdReg { width, dst, src1, src2 } => format!(
            "vfmadd213pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmsub213pdReg { width, dst, src1, src2 } => format!(
            "vfmsub213pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmadd213pdReg { width, dst, src1, src2 } => format!(
            "vfnmadd213pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmsub231pdReg { width, dst, src1, src2 } => format!(
            "vfnmsub231pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmsub213pdReg { width, dst, src1, src2 } => format!(
            "vfnmsub213pd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmadd231sdReg { dst, src1, src2 } => {
            format!("vfmadd231sd xmm{dst}, xmm{src1}, xmm{src2}")
        }
        KasmInsn::Vfmsub231sdReg { dst, src1, src2 } => {
            format!("vfmsub231sd xmm{dst}, xmm{src1}, xmm{src2}")
        }
        KasmInsn::Vfnmadd231sdReg { dst, src1, src2 } => {
            format!("vfnmadd231sd xmm{dst}, xmm{src1}, xmm{src2}")
        }
        KasmInsn::Vfmadd231psReg { width, dst, src1, src2 } => format!(
            "vfmadd231ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmadd231psMem { width, dst, src1, mem } => format!(
            "vfmadd231ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_mem(*mem)
        ),
        KasmInsn::Vfmsub231psReg { width, dst, src1, src2 } => format!(
            "vfmsub231ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmadd231psReg { width, dst, src1, src2 } => format!(
            "vfnmadd231ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmsub231psReg { width, dst, src1, src2 } => format!(
            "vfnmsub231ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmadd213psReg { width, dst, src1, src2 } => format!(
            "vfmadd213ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfmsub213psReg { width, dst, src1, src2 } => format!(
            "vfmsub213ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmadd213psReg { width, dst, src1, src2 } => format!(
            "vfnmadd213ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vfnmsub213psReg { width, dst, src1, src2 } => format!(
            "vfnmsub213ps {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vblendmps { width, dst, mask_k, src1, src2 } => format!(
            "vblendmps {}{{k{mask_k}}}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vblendmpd { width, dst, mask_k, src1, src2 } => format!(
            "vblendmpd {}{{k{mask_k}}}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vblendvps { width, dst, src1, src2, mask } => format!(
            "vblendvps {}, {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2),
            fmt_vec(*width, *mask)
        ),
        KasmInsn::Vblendvpd { width, dst, src1, src2, mask } => format!(
            "vblendvpd {}, {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2),
            fmt_vec(*width, *mask)
        ),
        KasmInsn::Vfmadd231ssReg { dst, src1, src2 } => {
            format!("vfmadd231ss xmm{dst}, xmm{src1}, xmm{src2}")
        }
        KasmInsn::Vfmadd231ssMem { dst, src1, mem } => {
            format!("vfmadd231ss xmm{dst}, xmm{src1}, {}", fmt_mem(*mem))
        }
        KasmInsn::Vextracti128 { dst, src, imm } => format!("vextracti128 xmm{dst}, ymm{src}, {imm}"),
        KasmInsn::Vextracti64x4 { dst, src, imm } => format!("vextracti64x4 ymm{dst}, zmm{src}, {imm}"),
        KasmInsn::Vextractf128 { dst, src, imm } => format!("vextractf128 xmm{dst}, ymm{src}, {imm}"),
        KasmInsn::Vextractf32x8 { dst, src, imm } => format!("vextractf32x8 ymm{dst}, zmm{src}, {imm}"),
        KasmInsn::Vinserti128 { dst, src1, src2, imm } => {
            format!("vinserti128 ymm{dst}, ymm{src1}, xmm{src2}, {imm}")
        }
        KasmInsn::Vinserti64x4 { dst, src1, src2, imm } => {
            format!("vinserti64x4 zmm{dst}, zmm{src1}, ymm{src2}, {imm}")
        }
        KasmInsn::Vpsrldq { width, dst, src, imm } => format!(
            "vpsrldq {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Valignd { width, dst, src1, src2, imm } => format!(
            "valignd {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vpalignr { width, dst, src1, src2, imm } => format!(
            "vpalignr {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::Vmovshdup { width, dst, src } => {
            format!("vmovshdup {}, {}", fmt_vec(*width, *dst), fmt_vec(*width, *src))
        }
        KasmInsn::Vmovhlps { dst, src1, src2 } => format!("vmovhlps xmm{dst}, xmm{src1}, xmm{src2}"),
        KasmInsn::VmovqToGpr { dst, src } => format!("vmovq {}, xmm{src}", dst.name()),
        KasmInsn::VmovqFromGpr { dst, src } => format!("vmovq xmm{dst}, {}", src.name()),
        KasmInsn::VmovdFromGpr { dst, src } => format!("vmovd xmm{dst}, {}", src.name()),
        KasmInsn::Vmovmskps { width, dst, src } => {
            format!("vmovmskps {}, {}", dst.name(), fmt_vec(*width, *src))
        }
        KasmInsn::Vmovmskpd { width, dst, src } => {
            format!("vmovmskpd {}, {}", dst.name(), fmt_vec(*width, *src))
        }
        KasmInsn::Vpmovmskb { width, dst, src } => {
            format!("vpmovmskb {}, {}", dst.name(), fmt_vec(*width, *src))
        }
        KasmInsn::VpcmpeqbReg { width, dst, src1, src2 } => format!(
            "vpcmpeqb {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpcmpeqbMaskReg { width, dst_k, merge_k, src1, src2 } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!(
                "vpcmpeqb {dk}, {}, {}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VpcmpeqdReg { width, dst, src1, src2 } => format!(
            "vpcmpeqd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpcmpeqdMaskReg { width, dst_k, merge_k, src1, src2 } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!(
                "vpcmpeqd {dk}, {}, {}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VpcmpgtdReg { width, dst, src1, src2 } => format!(
            "vpcmpgtd {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpcmpgtdMaskReg { width, dst_k, merge_k, src1, src2 } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!(
                "vpcmpgtd {dk}, {}, {}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VpcmpdMaskReg { width, dst_k, merge_k, src1, src2, imm } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!(
                "vpcmpd {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VpcmpudMaskReg { width, dst_k, merge_k, src1, src2, imm } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!(
                "vpcmpud {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VpcmpeqqReg { width, dst, src1, src2 } => format!(
            "vpcmpeqq {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpcmpeqqMaskReg { width, dst_k, merge_k, src1, src2 } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!("vpcmpeqq {dk}, {}, {}", fmt_vec(*width, *src1), fmt_vec(*width, *src2))
        }
        KasmInsn::VpcmpgtqReg { width, dst, src1, src2 } => format!(
            "vpcmpgtq {}, {}, {}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VpcmpgtqMaskReg { width, dst_k, merge_k, src1, src2 } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!("vpcmpgtq {dk}, {}, {}", fmt_vec(*width, *src1), fmt_vec(*width, *src2))
        }
        KasmInsn::VpcmpqMaskReg { width, dst_k, merge_k, src1, src2, imm } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!("vpcmpq {dk}, {}, {}, {imm}", fmt_vec(*width, *src1), fmt_vec(*width, *src2))
        }
        KasmInsn::VpcmpuqMaskReg { width, dst_k, merge_k, src1, src2, imm } => {
            let dk = match merge_k {
                Some(mk) => format!("k{dst_k}{{k{mk}}}"),
                None => format!("k{dst_k}"),
            };
            format!("vpcmpuq {dk}, {}, {}, {imm}", fmt_vec(*width, *src1), fmt_vec(*width, *src2))
        }
        KasmInsn::VcmppsReg { width, dst, src1, src2, imm } => format!(
            "vcmpps {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VcmppsMem { width, dst, src1, mem, imm } => format!(
            "vcmpps {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_mem(*mem)
        ),
        KasmInsn::VcmppsMaskReg {
            width,
            dst_k,
            merge_k,
            src1,
            src2,
            imm,
        } => {
            let dk = match merge_k {
                Some(mk) if *mk != 0 => format!("k{dst_k}{{k{mk}}}"),
                _ => format!("k{dst_k}"),
            };
            format!(
                "vcmpps {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VcmppsMaskMem {
            width,
            dst_k,
            merge_k,
            src1,
            mem,
            imm,
        } => {
            let dk = match merge_k {
                Some(mk) if *mk != 0 => format!("k{dst_k}{{k{mk}}}"),
                _ => format!("k{dst_k}"),
            };
            format!(
                "vcmpps {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_mem(*mem)
            )
        }
        KasmInsn::VcmppdReg { width, dst, src1, src2, imm } => format!(
            "vcmppd {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_vec(*width, *src2)
        ),
        KasmInsn::VcmppdMem { width, dst, src1, mem, imm } => format!(
            "vcmppd {}, {}, {}, {imm}",
            fmt_vec(*width, *dst),
            fmt_vec(*width, *src1),
            fmt_mem(*mem)
        ),
        KasmInsn::VcmppdMaskReg {
            width,
            dst_k,
            merge_k,
            src1,
            src2,
            imm,
        } => {
            let dk = match merge_k {
                Some(mk) if *mk != 0 => format!("k{dst_k}{{k{mk}}}"),
                _ => format!("k{dst_k}"),
            };
            format!(
                "vcmppd {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_vec(*width, *src2)
            )
        }
        KasmInsn::VcmppdMaskMem {
            width,
            dst_k,
            merge_k,
            src1,
            mem,
            imm,
        } => {
            let dk = match merge_k {
                Some(mk) if *mk != 0 => format!("k{dst_k}{{k{mk}}}"),
                _ => format!("k{dst_k}"),
            };
            format!(
                "vcmppd {dk}, {}, {}, {imm}",
                fmt_vec(*width, *src1),
                fmt_mem(*mem)
            )
        }
        KasmInsn::Kandw { dst_k, src1_k, src2_k } => format!("kandw k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Kandnw { dst_k, src1_k, src2_k } => format!("kandnw k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Korw { dst_k, src1_k, src2_k } => format!("korw k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Knotw { dst_k, src_k } => format!("knotw k{dst_k}, k{src_k}"),
        KasmInsn::KmovwToGpr { dst, src_k } => format!("kmovw {}, k{src_k}", dst.name()),
        KasmInsn::Kandq { dst_k, src1_k, src2_k } => format!("kandq k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Kandnq { dst_k, src1_k, src2_k } => format!("kandnq k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Korq { dst_k, src1_k, src2_k } => format!("korq k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Kxorq { dst_k, src1_k, src2_k } => format!("kxorq k{dst_k}, k{src1_k}, k{src2_k}"),
        KasmInsn::Knotq { dst_k, src_k } => format!("knotq k{dst_k}, k{src_k}"),
        KasmInsn::KmovqToGpr { dst, src_k } => format!("kmovq {}, k{src_k}", dst.name()),
        KasmInsn::Vpmovm2b { width, dst_vec, src_k } => {
            format!("vpmovm2b {}, k{src_k}", fmt_vec(*width, *dst_vec))
        }
        KasmInsn::Vpmovm2d { width, dst_vec, src_k } => {
            format!("vpmovm2d {}, k{src_k}", fmt_vec(*width, *dst_vec))
        }
        KasmInsn::Vpmovm2q { width, dst_vec, src_k } => {
            format!("vpmovm2q {}, k{src_k}", fmt_vec(*width, *dst_vec))
        }
        KasmInsn::VpcompressdReg {
            width,
            dst,
            src,
            mask_k,
            zeroing,
        } => {
            let z = if *zeroing { "{z}" } else { "" };
            format!(
                "vpcompressd {}{{k{mask_k}}}{z}, {}",
                fmt_vec(*width, *dst),
                fmt_vec(*width, *src)
            )
        }
        KasmInsn::VpcompressdMem {
            width,
            mem,
            src,
            mask_k,
        } => format!(
            "vpcompressd {}{{k{mask_k}}}, {}",
            fmt_mem(*mem),
            fmt_vec(*width, *src)
        ),
        KasmInsn::VpcompressqReg {
            width,
            dst,
            src,
            mask_k,
            zeroing,
        } => {
            let z = if *zeroing { "{z}" } else { "" };
            format!(
                "vpcompressq {}{{k{mask_k}}}{z}, {}",
                fmt_vec(*width, *dst),
                fmt_vec(*width, *src)
            )
        }
        KasmInsn::VpcompressqMem {
            width,
            mem,
            src,
            mask_k,
        } => format!(
            "vpcompressq {}{{k{mask_k}}}, {}",
            fmt_mem(*mem),
            fmt_vec(*width, *src)
        ),
        KasmInsn::Jmp { target } => format!("jmp {target}"),
        KasmInsn::Jcc { cond, target } => format!("j{} {target}", fmt_cond(*cond)),
        KasmInsn::Ret => "ret".into(),
    }
}

#[cfg(test)]
mod final_sweep_text_tests {
    use super::*;

    #[test]
    fn macro_alias_width_hex_label_fp_and_rss_cap_m3() {
        let wrap = |body: &str| {
            format!("kernel m3_t\nabi portable\nfeatures avx2, fma, avx512f\nreturns void\nentry:\n{body}\n  ret\n")
        };
        // Destructive alias & mismatched widths rejected
        assert!(parse_kasm_text(&wrap("  vrcp_nr zmm0, zmm1, zmm0, zmm2"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vrcp_nr zmm0, xmm1, ymm2, xmm3"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vrsqrt_nr zmm0, zmm1, zmm2, zmm3, zmm1, zmm4"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vrsqrt_nr zmm0, zmm1, zmm0, zmm3, zmm4, zmm5"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vband zmm0, xmm1, ymm2"), Abi::SysV64).is_err());
        // Reserved portable reg alias `tmp2`, malformed `-0x-5`, empty `:`, `fp rel(NaN, -1.0)` rejected
        assert!(parse_kasm_text("kernel k\nabi portable\nreturns void\nlet tmp2 = rax\nentry:\n  ret\n", Abi::SysV64).is_err());
        assert!(parse_int_i64("-0x-5").is_err());
        assert!(parse_kasm_text("kernel k\nabi portable\nreturns void\n:\n  ret\n", Abi::SysV64).is_err());
        assert!(parse_kasm_text("kernel k\nabi portable\nfp rel(NaN, -1.0)\nreturns void\nentry:\n  ret\n", Abi::SysV64).is_err());
        // Instruction count cap prevents 4 MiB `@src` RSS blowup
        let mut big = String::from("kernel k\nabi portable\nreturns void\n# @src ");
        big.push_str(&"A".repeat(256));
        big.push_str("\nentry:\n");
        for _ in 0..70_000 {
            big.push_str("  nop\n");
        }
        big.push_str("  ret\n");
        assert!(parse_kasm_text(&big, Abi::SysV64).is_err());

        // v0.19 hardening regressions:
        // 1. VconstF32 NaN/bitmask round-trips bit-exact via hex formatting
        let nan_mod = parse_kasm_text(&wrap("  vconst ymm0, 0x7fffffff\n  vconst ymm1, 0xffffffff\n  vconst ymm2, -0.0"), Abi::SysV64).unwrap();
        let formatted = format_kasm(&nan_mod);
        let reparsed = parse_kasm_text(&formatted, Abi::SysV64).unwrap();
        assert_eq!(nan_mod.blocks[0].insns, reparsed.blocks[0].insns);
        // 2. Shift/imm8 overflow > 255 rejected (no silent `as u8` truncation)
        assert!(parse_kasm_text(&wrap("  shl rax, 257"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vpshufd xmm0, xmm1, 300"), Abi::SysV64).is_err());
        // 3. vclamp dst == hi rejected even when dst == src or dst == lo
        assert!(parse_kasm_text(&wrap("  vclamp zmm0, zmm0, zmm1, zmm0"), Abi::SysV64).is_err());
        // 4. -0x8000000000000000 accepted as i64::MIN
        assert_eq!(parse_int_i64("-0x8000000000000000").unwrap(), i64::MIN);
        // 5. fp rel(-0.0, 0.0) rejected
        assert!(parse_kasm_text("kernel k\nabi portable\nfp rel(-0.0, 0.0)\nreturns void\nentry:\n  ret\n", Abi::SysV64).is_err());
        // 6. Unranged u32 param defaults max_u64 to u32::MAX (not u64::MAX)
        let u32_mod = parse_kasm_text("kernel k\nabi portable\nreturns void\nparam x u32\nentry:\n  ret\n", Abi::SysV64).unwrap();
        assert!(matches!(u32_mod.contract.params[0].kind, ParamKind::Scalar { bits: 32, min_u64: 0, max_u64: 0xffff_ffff }));
        // 7. vpmovzxbq xmm0 & vmovupd width mismatch & AVX2 high regs in vrcp_nr rejected
        assert!(parse_kasm_text(&wrap("  vpmovzxbq xmm0, [rax]"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vmovupd ymm0, xmm1"), Abi::SysV64).is_err());
        assert!(parse_kasm_text(&wrap("  vrcp_nr ymm16, ymm1, ymm2, ymm3"), Abi::SysV64).is_err());
    }

    #[test]
    fn wave2_encoder_widths_vconst64_vmovdqu8_aliases_macros_and_roundtrip() {
        use iced_x86::{Decoder, DecoderOptions, Mnemonic};

        let wrap = |feats: &str, body: &str| {
            format!(
                "kernel w2_t\nabi portable\nfeatures {feats}\nreturns void\nentry:\n{body}\n  ret\n"
            )
        };

        // 1. VconstF64(W128) encodes vpbroadcastq (populates BOTH f64 lanes, not vmovsd)
        //    and aligns the f64 .rodata pool to 8 bytes even after odd-length code + f32 const.
        let m_c64 = parse_kasm_text(
            &wrap(
                "avx2",
                "  nop\n  vconst xmm0, 1.5\n  vconst64 xmm1, 0x3ff0000000000000",
            ),
            Abi::SysV64,
        )
        .expect("parse vconst64 W128");
        let (bytes, proof) = crate::encode_kasm(&m_c64).expect("encode vconst64 W128");
        let ro_off = proof.rodata_offset.expect("rodata_offset set");
        let mut dec = Decoder::with_ip(64, &bytes[..ro_off], 0, DecoderOptions::NONE);
        let mut saw_vpbroadcastq = false;
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.mnemonic() == Mnemonic::Vpbroadcastq {
                saw_vpbroadcastq = true;
                let target = insn.ip_rel_memory_address() as usize;
                assert_eq!(target % 8, 0, "f64 .rodata slot 0x{target:x} must be 8B aligned");
                let bits = u64::from_le_bytes(bytes[target..target + 8].try_into().unwrap());
                assert_eq!(bits, 0x3ff0000000000000);
            }
            assert_ne!(
                insn.mnemonic(),
                Mnemonic::Vmovsd,
                "VconstF64(W128) must not emit vmovsd (zeroes lane 1)"
            );
        }
        assert!(saw_vpbroadcastq, "expected vpbroadcastq for VconstF64(W128)");

        // 2. vmovdqu8 encodes true Mnemonic::Vmovdqu8 (not vmovdqu32/vmovdqu64) and round-trips.
        let m_dq8 = parse_kasm_text(
            &wrap("avx2, avx512f, avx512bw, avx512vl", "  vzero zmm0\n  vmovdqu8 zmm1, zmm0"),
            Abi::SysV64,
        )
        .expect("parse vmovdqu8");
        let fmt_dq8 = format_kasm(&m_dq8);
        assert!(fmt_dq8.contains("vmovdqu8 zmm1, zmm0"), "format_kasm must preserve vmovdqu8");
        assert_eq!(parse_kasm_text(&fmt_dq8, Abi::SysV64).unwrap(), m_dq8);
        let (dq8_bytes, _) = crate::encode_kasm(&m_dq8).expect("encode vmovdqu8");
        let mut dec8 = Decoder::with_ip(64, &dq8_bytes, 0, DecoderOptions::NONE);
        let mut saw_dq8 = false;
        while dec8.can_decode() {
            if dec8.decode().mnemonic() == Mnemonic::Vmovdqu8 {
                saw_dq8 = true;
            }
        }
        assert!(saw_dq8, "vmovdqu8 must emit hardware Vmovdqu8 opcode");

        // 3. vselect_ne uses unordered predicate 4 (NEQ_UQ) so NaN != x is true on both AVX2 & AVX-512.
        let m_sel2 = parse_kasm_text(
            &wrap("avx2", "  vselect_ne ymm0, ymm1, ymm2, ymm3, ymm4, ymm5"),
            Abi::SysV64,
        )
        .unwrap();
        assert!(matches!(
            m_sel2.blocks[0].insns[0],
            KasmInsn::VcmppsReg { imm: 4, .. }
        ));
        let m_sel512 = parse_kasm_text(
            &wrap("avx2, avx512f", "  vselect_ne zmm0, zmm1, zmm2, zmm3, zmm4, k1"),
            Abi::SysV64,
        )
        .unwrap();
        assert!(matches!(
            m_sel512.blocks[0].insns[0],
            KasmInsn::VcmppsMaskReg { imm: 4, .. }
        ));
        assert!(parse_kasm_text(
            &wrap("avx2, avx512f", "  vselect_ne zmm0, zmm1, zmm2, zmm3, zmm4, k0"),
            Abi::SysV64,
        )
        .is_err());

        // 4. Vector width mismatches, scalar non-xmm, widening/narrowing mismatches rejected.
        for bad in [
            "  vaddps zmm0, xmm1, ymm2",
            "  vpaddd ymm0, zmm1, ymm2",
            "  vfmadd231ps zmm0, zmm1, ymm2",
            "  vaddss ymm0, xmm1, xmm2",
            "  vmovsd xmm0, ymm1",
            "  vpbroadcastq zmm0, ymm1",
            "  vbroadcastsd xmm0, [rax]",
            "  vpmovzxdq zmm0, xmm1",
            "  vcvtpd2ps zmm0, zmm1",
            "  vextractf128 ymm0, ymm1, 1",
            "  vinserti128 ymm0, ymm1, ymm2, 1",
            "  vblendmps zmm0{k0}, zmm1, zmm2",
            "  vpcompressd zmm0{k0}{z}, zmm1",
            "  vpcompressd [rax]{k0}, zmm1",
            "  vpcmpeqd k1{k0}, zmm0, zmm1",
            "  js entry",
            "  jns entry",
            "  ld64 rax, [rbx - -8]",
            "  ld64 rax, [rbx + +8]",
            "  ld64 rax, [rbx +]",
            "  ld64 rax, [rbx + rsp]",
            "  ld64 rax, [rbx + rsp*4]",
            "  vrcp_nr zmm0, zmm1, zmm2, zmm2",
            "  vrsqrt_nr zmm0, zmm1, zmm2, zmm3, zmm4, zmm2",
        ] {
            assert!(
                parse_kasm_text(&wrap("avx2, fma, avx512f, avx512bw, avx512vl", bad), Abi::SysV64).is_err(),
                "expected parse error for `{bad}`"
            );
        }

        // 5. `let z = ...` rejected (would clobber `{z}` zeroing-mask token).
        assert!(parse_kasm_text(
            "kernel k\nabi portable\nreturns void\nlet z = rax\nentry:\n  ret\n",
            Abi::SysV64
        )
        .is_err());

        // 6. Portable alias conflicts enforced in text.rs for BOTH Win64 (>=3/4 params) and SysV64 (>=5/6 params).
        let five_param = "kernel k\nabi portable\nreturns void\nparam a u64\nparam b u64\nparam c u64\nparam d u64\nparam e u64\nentry:\n  mov tmp2, 1\n  ret\n";
        assert!(parse_kasm_text(five_param, Abi::Win64).is_err());
        assert!(parse_kasm_text(five_param, Abi::SysV64).is_err());
        let six_param = "kernel k\nabi portable\nreturns void\nparam a u64\nparam b u64\nparam c u64\nparam d u64\nparam e u64\nparam f u64\nentry:\n  mov tmp3, 1\n  ret\n";
        assert!(parse_kasm_text(six_param, Abi::SysV64).is_err());
        let four_param = "kernel k\nabi portable\nreturns void\nparam a u64\nparam b u64\nparam c u64\nparam d u64\nentry:\n  mov tmp2, 1\n  ret\n";
        assert!(parse_kasm_text(four_param, Abi::Win64).is_err());
        assert!(parse_kasm_text(four_param, Abi::SysV64).is_ok());

        // 7. VEX-only instructions reject reg >= 16 and encode_kasm rejects Jcc(S/Ns), k0, RSP index.
        let mut vex_bad = parse_kasm_text(&wrap("avx2, avx512f, avx512vl", "  nop"), Abi::SysV64).unwrap();
        vex_bad.blocks[0].insns.insert(0, KasmInsn::Vrcpps { width: KasmVecWidth::W256, dst: 16, src: 0 });
        assert!(matches!(crate::encode_kasm(&vex_bad), Err(crate::EncodeError::VexVecRegOutOfRange(16))));

        let mut jcc_bad = parse_kasm_text(&wrap("none", "  nop"), Abi::SysV64).unwrap();
        jcc_bad.blocks[0].insns.insert(0, KasmInsn::Jcc { cond: KasmCond::S, target: "entry".into() });
        assert!(matches!(crate::encode_kasm(&jcc_bad), Err(crate::EncodeError::UnsupportedJumpCond(KasmCond::S))));

        let mut k0_bad = parse_kasm_text(&wrap("avx2, avx512f", "  nop"), Abi::SysV64).unwrap();
        k0_bad.blocks[0].insns.insert(0, KasmInsn::Vblendmps { width: KasmVecWidth::W512, dst: 0, mask_k: 0, src1: 1, src2: 2 });
        assert!(matches!(crate::encode_kasm(&k0_bad), Err(crate::EncodeError::ZeroMaskForbidden)));

        let mut rsp_idx_bad = parse_kasm_text(&wrap("none", "  nop"), Abi::SysV64).unwrap();
        rsp_idx_bad.blocks[0].insns.insert(0, KasmInsn::LoadU64 {
            dst: Gpr::Rax,
            mem: KasmMem { base: Gpr::Rdi, index: Some((Gpr::Rsp, 1)), disp: 0 },
        });
        assert!(matches!(crate::encode_kasm(&rsp_idx_bad), Err(crate::EncodeError::InvalidIndexReg)));

        // 8. infer_auto_invariants clears last_cmp on Test64/CmpImm64 and removes stale dst on Mov64 from unknown src.
        let auto_src = r#"
kernel auto_test
abi portable
features avx2
returns void
region a ro elem=4 len=n
param a ptr(a)
param n u64(0..=1024)
entry:
  xor0 tmp0
  cmp tmp0, arg1
  test tmp0, tmp0
  ja done
loop:
  @inv auto
  @inv var n - tmp0
  cmp tmp0, arg1
  jae done
  inc tmp0
  jmp loop
done:
  ret
"#;
        let auto_m = parse_kasm_text(auto_src, Abi::SysV64).expect("parse auto_test");
        let loop_inv = auto_m.blocks[1].invariant.as_ref().expect("loop inv");
        assert!(
            loop_inv.facts.is_empty(),
            "test between cmp and ja must clear last_cmp, got {:?}",
            loop_inv.facts
        );
    }
}
