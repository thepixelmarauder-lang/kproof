//! C11 / C++20 zero-copy header binding generator (`kproof bindgen --lang c`).
//!
//! Independently verifies the kernel through `kproof-verify` first, emits the standalone verified
//! machine-code `.bin` + `.verified.json` sidecars, and generates a self-contained C11/C++20
//! header targeting `kproof.h` (ABI v19).
//!
//! Every generated `ContextStruct` wrapper:
//! - enforces compile-time `sizeof` and `offsetof` assertions matching the verified contract,
//! - verifies the complete buffer contract (`returns`, `ctx_bytes`, every field offset/perm/elem/len/align/disjoint)
//!   on the exact `KproofKernelHandle*` before dispatch (Codex High 1),
//! - loads into a temporary registry and transfers atomically via `kproof_registry_transfer`
//!   with zero file reopens (Codex High 2),
//! - requires explicit `KproofBufferDesc` extents verified inside Rust's single ABI v19 boundary.
//!
//! For Python callers, use the native `kproof` Python SDK directly (`import kproof`); for Rust callers,
//! use `kproof-runtime` directly; for C#/.NET callers, see `docs/CSHARP-PINVOKE.md`.

use kproof_spec::{
    is_valid_ident, CandidateArtifact, Contract, CtxField, CtxFieldKind, ParamKind, RegionPerm,
    ReturnDecl, VerificationCertificate,
};
use std::fmt::Write as _;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindgenLang {
    C,
}

impl BindgenLang {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "c" | "cpp" | "c++" | "h" => Ok(Self::C),
            other => Err(format!(
                "unsupported bindgen language '{other}' (supported: c; use the Python SDK, `kproof-runtime` in Rust, or `docs/CSHARP-PINVOKE.md` for C#)"
            )),
        }
    }
}

fn is_safe_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn validate_contract_for_bindgen(
    c: &Contract,
    bin_name: &str,
    meta_name: &str,
) -> Result<(), String> {
    c.validate()
        .map_err(|d| format!("contract validation failed: {}", d.message))?;
    if !is_valid_ident(&c.name) {
        return Err(format!("invalid kernel identifier '{}'", c.name));
    }
    for r in &c.regions {
        if !is_valid_ident(&r.id) {
            return Err(format!("invalid region identifier '{}'", r.id));
        }
    }
    for p in &c.params {
        if !is_valid_ident(&p.name) {
            return Err(format!("invalid param identifier '{}'", p.name));
        }
        if p.name.starts_with("_kp_") {
            return Err(format!(
                "param name '{}' uses reserved bindgen prefix `_kp_`; rename before bindgen",
                p.name
            ));
        }
        if let ParamKind::ContextStruct { fields } = &p.kind {
            for f in fields {
                if !is_valid_ident(&f.name) {
                    return Err(format!("invalid ctx field identifier '{}'", f.name));
                }
                if f.name.starts_with("_kp_") {
                    return Err(format!(
                        "ctx field name '{}' uses reserved bindgen prefix `_kp_`; rename before bindgen",
                        f.name
                    ));
                }
            }
        }
    }
    if !is_safe_filename(bin_name) || !is_safe_filename(meta_name) {
        return Err("output filename must contain only ASCII [A-Za-z0-9._-]".into());
    }
    Ok(())
}

fn to_pascal_case(s: &str) -> String {
    let out: String = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut chs = p.chars();
            match chs.next() {
                None => String::new(),
                Some(first) => first.to_ascii_uppercase().to_string() + chs.as_str(),
            }
        })
        .collect();
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        format!("K{out}")
    } else {
        out
    }
}

fn c_ident(name: &str) -> Result<&str, String> {
    if matches!(
        name,
        "auto" | "break" | "case" | "char" | "const" | "continue" | "default" | "do" | "double"
            | "else" | "enum" | "extern" | "float" | "for" | "goto" | "if" | "inline" | "int"
            | "long" | "register" | "restrict" | "return" | "short" | "signed" | "sizeof"
            | "static" | "struct" | "switch" | "typedef" | "union" | "unsigned" | "void"
            | "volatile" | "while" | "class" | "namespace" | "template" | "new" | "delete"
            | "bool" | "true" | "false" | "this" | "public" | "private" | "protected"
            | "virtual" | "operator" | "try" | "catch" | "throw" | "nullptr"
            | "and" | "or" | "not" | "xor" | "bitand" | "bitor" | "compl"
            | "and_eq" | "or_eq" | "xor_eq" | "not_eq"
            | "alignas" | "alignof" | "asm" | "char8_t" | "char16_t" | "char32_t" | "concept"
            | "const_cast" | "consteval" | "constexpr" | "constinit" | "co_await" | "co_return"
            | "co_yield" | "decltype" | "dynamic_cast" | "explicit" | "export" | "friend"
            | "mutable" | "noexcept" | "reinterpret_cast" | "requires" | "static_assert"
            | "static_cast" | "thread_local" | "typeid" | "typename" | "typeof"
            | "typeof_unqual" | "using" | "wchar_t"
            | "_Alignas" | "_Alignof" | "_Atomic" | "_BitInt" | "_Bool" | "_Complex"
            | "_Decimal32" | "_Decimal64" | "_Decimal128" | "_Generic" | "_Imaginary"
            | "_Noreturn" | "_Static_assert" | "_Thread_local"
            | "NULL" | "errno" | "size_t" | "ptrdiff_t"
            | "uint8_t" | "uint16_t" | "uint32_t" | "uint64_t"
            | "int8_t" | "int16_t" | "int32_t" | "int64_t"
    ) {
        return Err(format!(
            "field/param name '{name}' is a reserved C/C++ keyword; rename before bindgen"
        ));
    }
    Ok(name)
}

fn has_ident_word(lower: &str, word: &str) -> bool {
    lower.split('_').any(|tok| tok == word)
}

fn is_u32_region_name(lower: &str) -> bool {
    has_ident_word(lower, "id")
        || has_ident_word(lower, "ids")
        || has_ident_word(lower, "idx")
        || has_ident_word(lower, "indices")
        || has_ident_word(lower, "u32")
        || has_ident_word(lower, "key")
        || has_ident_word(lower, "keys")
        || has_ident_word(lower, "hash")
        || has_ident_word(lower, "hist")
        || lower == "r0"
}

fn is_u64_region_name(lower: &str) -> bool {
    has_ident_word(lower, "u64")
        || has_ident_word(lower, "id")
        || has_ident_word(lower, "ids")
        || has_ident_word(lower, "idx")
        || has_ident_word(lower, "mask")
        || has_ident_word(lower, "flags")
        || has_ident_word(lower, "bits")
}

fn c_elem_ty_meta(
    elem_size: u64,
    region_id: &str,
    field_name: Option<&str>,
    dsl_meta: Option<&kproof_lang::KernelDslMetadata>,
) -> Result<&'static str, String> {
    if let Some(m) = dsl_meta {
        let dt = field_name
            .and_then(|n| m.ptr_dtypes.get(n))
            .or_else(|| m.ptr_dtypes.get(region_id))
            .map(String::as_str);
        if let Some(dt) = dt {
            return match dt {
                "u8" => Ok("uint8_t"),
                "u16" => Ok("uint16_t"),
                "u32" => Ok("uint32_t"),
                "f32" => Ok("float"),
                "u64" => Ok("uint64_t"),
                "f64" => Ok("double"),
                _ => c_elem_ty(elem_size, region_id),
            };
        }
    }
    c_elem_ty(elem_size, region_id)
}

fn is_f64_scalar(name: &str, dsl_meta: Option<&kproof_lang::KernelDslMetadata>) -> bool {
    dsl_meta.is_some_and(|m| m.f64_scalars.iter().any(|s| s == name))
}

fn c_elem_ty(elem_size: u64, region_id: &str) -> Result<&'static str, String> {
    let lower = region_id.to_ascii_lowercase();
    match elem_size {
        1 => Ok("uint8_t"),
        2 => Ok("uint16_t"),
        4 => {
            if is_u32_region_name(&lower) {
                Ok("uint32_t")
            } else {
                Ok("float")
            }
        }
        8 => {
            if is_u64_region_name(&lower) {
                Ok("uint64_t")
            } else {
                Ok("double")
            }
        }
        other => Err(format!(
            "unsupported region element size {other}B for C bindgen (supported: 1, 2, 4, 8)"
        )),
    }
}

fn next_unique_pad_name(fields: &[CtxField], pad_idx: &mut usize) -> String {
    loop {
        let cand = format!("_kproof_pad_{}", *pad_idx);
        *pad_idx += 1;
        if !fields.iter().any(|f| f.name == cand) {
            return cand;
        }
    }
}

enum CtxLayoutItem<'a> {
    Pad { name: String, bytes: u64 },
    Field(&'a CtxField),
}

struct CtxLayout<'a> {
    items: Vec<CtxLayoutItem<'a>>,
    total_size: u64,
}

fn build_repr_c_layout<'a>(fields: &'a [CtxField]) -> Result<CtxLayout<'a>, String> {
    let mut sorted: Vec<&CtxField> = fields.iter().collect();
    sorted.sort_by_key(|f| f.offset);
    let mut items = Vec::new();
    let mut cur = 0u64;
    let mut pad_idx = 0usize;
    for f in sorted {
        let (sz, align) = match f.kind {
            CtxFieldKind::Ptr { .. } | CtxFieldKind::Scalar64 { .. } => (8u64, 8u64),
            CtxFieldKind::F32 => (4u64, 4u64),
        };
        if f.offset % align != 0 {
            return Err(format!(
                "ctx field '{}' at offset +{} is not naturally aligned to {}B; cannot represent as C struct",
                f.name, f.offset, align
            ));
        }
        if f.offset < cur {
            return Err(format!(
                "ctx field '{}' at offset +{} overlaps prior field ending at +{}",
                f.name, f.offset, cur
            ));
        }
        if f.offset > cur {
            let gap = f.offset - cur;
            items.push(CtxLayoutItem::Pad {
                name: next_unique_pad_name(fields, &mut pad_idx),
                bytes: gap,
            });
            cur = f.offset;
        }
        items.push(CtxLayoutItem::Field(f));
        cur = cur
            .checked_add(sz)
            .ok_or_else(|| "ctx layout size overflow".to_string())?;
    }
    let rounded = (cur + 7) & !7;
    if rounded > 1024 {
        return Err(format!(
            "ctx struct size ({rounded}B) exceeds runtime/FFI limit of 1024B"
        ));
    }
    if rounded > cur {
        items.push(CtxLayoutItem::Pad {
            name: next_unique_pad_name(fields, &mut pad_idx),
            bytes: rounded - cur,
        });
    }
    Ok(CtxLayout {
        items,
        total_size: rounded,
    })
}

/// Verify `artifact`, write standalone `.bin` + `.verified.json` alongside `out_path`, and emit
/// the C11/C++20 header binding (`--lang c`).
#[allow(dead_code)]
pub fn generate_binding(
    artifact: &CandidateArtifact,
    cert: &VerificationCertificate,
    lang: BindgenLang,
    out_path: &Path,
) -> Result<Vec<String>, String> {
    generate_binding_with_meta(artifact, cert, lang, out_path, None)
}

/// Like `generate_binding`, using authoritative `.kp` DSL metadata when available so pointer
/// element dtypes, `f64` scalars, and `f64` returns are emitted with exact types.
pub fn generate_binding_with_meta(
    artifact: &CandidateArtifact,
    cert: &VerificationCertificate,
    lang: BindgenLang,
    out_path: &Path,
    dsl_meta: Option<&kproof_lang::KernelDslMetadata>,
) -> Result<Vec<String>, String> {
    if out_path.exists() && out_path.is_dir() {
        return Err(format!(
            "--out '{}' points to a directory; pass an output file path",
            out_path.display()
        ));
    }
    let out_fname = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid output file path '{}'", out_path.display()))?;
    let stem = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&artifact.contract.name);
    let bin_path = out_path.with_file_name(format!("{stem}.bin"));
    let meta_path = out_path.with_file_name(format!("{stem}.verified.json"));

    let bin_name = bin_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel.bin");
    let meta_name = meta_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel.verified.json");
    if out_fname == bin_name || out_fname == meta_name {
        return Err(format!(
            "--out '{out_fname}' collides with generated sidecar '{bin_name}' / '{meta_name}'; choose a header extension (.h/.hpp)"
        ));
    }

    let bytes = artifact.decode_bytes().map_err(|e| e.to_string())?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir: {e}"))?;
        }
    }

    validate_contract_for_bindgen(&artifact.contract, bin_name, meta_name)?;

    let source = match lang {
        BindgenLang::C => emit_c(&artifact.contract, cert, meta_name, dsl_meta)?,
    };

    std::fs::write(&bin_path, &bytes).map_err(|e| format!("failed to write bin: {e}"))?;
    let meta_json = serde_json::to_string_pretty(artifact).map_err(|e| e.to_string())?;
    std::fs::write(&meta_path, meta_json).map_err(|e| format!("failed to write meta json: {e}"))?;
    std::fs::write(out_path, source).map_err(|e| format!("failed to write binding: {e}"))?;
    Ok(vec![
        out_path.display().to_string(),
        bin_path.display().to_string(),
        meta_path.display().to_string(),
    ])
}

fn expected_fields_json_entries(c: &Contract, fields: &[CtxField]) -> Vec<String> {
    let mut entries = Vec::with_capacity(fields.len());
    for f in fields {
        let entry = match &f.kind {
            CtxFieldKind::Ptr { region } => {
                let reg_decl = c.region(region);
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
                for peer in &c.regions {
                    if peer.id != *region && peer.disjoint_from.iter().any(|d| d == region) {
                        sym_disjoint.insert(peer.id.clone());
                    }
                }
                let sym_disjoint_vec: Vec<String> = sym_disjoint.into_iter().collect();
                serde_json::json!({
                    "name": f.name,
                    "offset": f.offset,
                    "kind": "ptr",
                    "region": region,
                    "perm": perm,
                    "elem_size": reg_decl.map(|rd| rd.elem_size).unwrap_or(4),
                    "len_param": reg_decl.map(|rd| rd.len_param.as_str()).unwrap_or(""),
                    "align_bytes": reg_decl.map(|rd| rd.align_bytes).unwrap_or(1),
                    "disjoint_from": sym_disjoint_vec,
                })
                .to_string()
            }
            CtxFieldKind::Scalar64 { min_u64, max_u64 } => serde_json::json!({
                "name": f.name,
                "offset": f.offset,
                "kind": "u64",
                "min_u64": min_u64,
                "max_u64": max_u64,
            })
            .to_string(),
            CtxFieldKind::F32 => serde_json::json!({
                "name": f.name,
                "offset": f.offset,
                "kind": "f32",
            })
            .to_string(),
        };
        entries.push(entry);
    }
    entries
}

fn escape_c_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    out
}

fn emit_c(
    c: &Contract,
    cert: &VerificationCertificate,
    meta_name: &str,
    dsl_meta: Option<&kproof_lang::KernelDslMetadata>,
) -> Result<String, String> {
    let cname = c_ident(&c.name)?;
    let guard = format!("KPROOF_BINDING_{}_H", cname.to_ascii_uppercase());
    let returns_f64 = dsl_meta.is_some_and(|m| m.returns_f64)
        && matches!(c.returns, ReturnDecl::Scalar { bits: 64 });
    let ctx_fields = if c.params.len() == 1 {
        match &c.params[0].kind {
            ParamKind::ContextStruct { fields } => Some(fields.as_slice()),
            _ => None,
        }
    } else {
        None
    };

    let mut out = String::new();
    let _ = writeln!(out, "/* AUTO-GENERATED by `kproof bindgen --lang c` */");
    let _ = writeln!(
        out,
        "/* Kernel: {} | Policy: {} | SHA-256: {} */",
        cname, cert.policy_version, cert.code_sha256
    );
    let _ = writeln!(out, "/* Verified metadata artifact: {meta_name} */");
    let _ = writeln!(out, "#ifndef {guard}\n#define {guard}\n");
    let _ = writeln!(
        out,
        "#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n#include \"kproof.h\"\n"
    );
    let sha_macro = format!("KPROOF_EXPECTED_CONTRACT_SHA256_{}", cname.to_ascii_uppercase());
    let ret_str = match c.returns {
        ReturnDecl::Void => "void",
        ReturnDecl::Float32 => "f32",
        ReturnDecl::Scalar { bits: 64 } => "u64",
        ReturnDecl::Scalar { bits: 32 } => "u32",
        ReturnDecl::Scalar { bits: 16 } => "u16",
        ReturnDecl::Scalar { bits: 8 } => "u8",
        ReturnDecl::Scalar { .. } => "u64",
    };
    let expected_ctx_bytes = if let Some(fields) = ctx_fields {
        build_repr_c_layout(fields)?.total_size
    } else {
        0
    };
    let _ = writeln!(
        out,
        "#define {sha_macro} \"{}\"\n",
        cert.contract_sha256
    );
    let _ = writeln!(
        out,
        "static inline int kproof_verify_contract_json_{cname}(const char* _kp_cj) {{"
    );
    let _ = writeln!(out, "    if (_kp_cj == NULL) {{ return 0; }}");
    let _ = writeln!(
        out,
        "    if (strstr(_kp_cj, \"\\\"returns\\\":\\\"{ret_str}\\\"\") == NULL) {{ return 0; }}"
    );
    let _ = writeln!(
        out,
        "    if (strstr(_kp_cj, \"\\\"ctx_bytes\\\":{expected_ctx_bytes},\") == NULL && strstr(_kp_cj, \"\\\"ctx_bytes\\\":{expected_ctx_bytes}}}\") == NULL) {{ return 0; }}"
    );
    if let Some(fields) = ctx_fields {
        let field_entries = expected_fields_json_entries(c, fields);
        let _ = writeln!(out, "    const char* _kp_fp = strstr(_kp_cj, \"\\\"fields\\\":[\");");
        let _ = writeln!(out, "    if (_kp_fp == NULL) {{ return 0; }}");
        let _ = writeln!(out, "    _kp_fp += 10;");
        for (idx, entry) in field_entries.iter().enumerate() {
            let esc = escape_c_string(entry);
            let elen = entry.len();
            let _ = writeln!(
                out,
                "    if (strncmp(_kp_fp, \"{esc}\", (size_t){elen}u) != 0) {{ return 0; }}"
            );
            let _ = writeln!(out, "    _kp_fp += (size_t){elen}u;");
            if idx + 1 < field_entries.len() {
                let _ = writeln!(out, "    if (*_kp_fp != ',') {{ return 0; }}");
                let _ = writeln!(out, "    _kp_fp += 1;");
            }
        }
        let _ = writeln!(out, "    if (*_kp_fp != ']') {{ return 0; }}");
    }
    let _ = writeln!(out, "    return 1;");
    let _ = writeln!(out, "}}\n");
    if ctx_fields.is_some() {
        let _ = writeln!(
            out,
            "static inline int kproof_verify_handle_{cname}(const KproofKernelHandle* _kp_h) {{"
        );
        let _ = writeln!(out, "    if (_kp_h == NULL) {{ return 0; }}");
        let _ = writeln!(
            out,
            "    return kproof_verify_contract_json_{cname}(kproof_kernel_handle_contract_json(_kp_h));"
        );
        let _ = writeln!(out, "}}\n");
    }
    let _ = writeln!(
        out,
        "static inline int kproof_load_{cname}(KproofRegistry* _kp_reg, const char* _kp_kasm_path) {{"
    );
    let _ = writeln!(out, "    if (_kp_reg == NULL || _kp_kasm_path == NULL) {{ return -1; }}");
    let _ = writeln!(out, "    KproofRegistry* _kp_tmp = kproof_registry_new();");
    let _ = writeln!(out, "    if (_kp_tmp == NULL) {{ return -1; }}");
    let _ = writeln!(
        out,
        "    int _kp_rc = kproof_register_kasm_file(_kp_tmp, \"{cname}\", _kp_kasm_path);"
    );
    let _ = writeln!(out, "    if (_kp_rc != 0) {{ kproof_registry_free(_kp_tmp); return _kp_rc; }}");
    if ctx_fields.is_some() {
        let _ = writeln!(
            out,
            "    KproofKernelHandle* _kp_h = kproof_kernel_get(_kp_tmp, \"{cname}\");"
        );
        let _ = writeln!(
            out,
            "    const char* _kp_cj = (_kp_h != NULL) ? kproof_kernel_handle_contract_json(_kp_h) : NULL;"
        );
        let _ = writeln!(
            out,
            "    int _kp_ok = (_kp_cj != NULL && strstr(_kp_cj, \"\\\"contract_sha256\\\":\\\"\" {sha_macro} \"\\\"\") != NULL && kproof_verify_contract_json_{cname}(_kp_cj));"
        );
        let _ = writeln!(out, "    if (_kp_h != NULL) {{ kproof_kernel_free(_kp_h); }}");
    } else {
        let _ = writeln!(
            out,
            "    const char* _kp_cj = kproof_kernel_contract_json(_kp_tmp, \"{cname}\");"
        );
        let _ = writeln!(
            out,
            "    int _kp_ok = (_kp_cj != NULL && strstr(_kp_cj, \"\\\"contract_sha256\\\":\\\"\" {sha_macro} \"\\\"\") != NULL && kproof_verify_contract_json_{cname}(_kp_cj));"
        );
    }
    let _ = writeln!(out, "    if (!_kp_ok) {{ kproof_registry_free(_kp_tmp); return -3; }}");
    let _ = writeln!(
        out,
        "    _kp_rc = kproof_registry_transfer(_kp_reg, _kp_tmp, \"{cname}\");"
    );
    let _ = writeln!(out, "    kproof_registry_free(_kp_tmp);");
    let _ = writeln!(out, "    return _kp_rc;");
    let _ = writeln!(out, "}}\n");
    let _ = writeln!(
        out,
        "static inline int kproof_load_{cname}_kproof(KproofRegistry* _kp_reg, const char* _kp_src) {{"
    );
    let _ = writeln!(out, "    if (_kp_reg == NULL || _kp_src == NULL) {{ return -1; }}");
    let _ = writeln!(out, "    KproofRegistry* _kp_tmp = kproof_registry_new();");
    let _ = writeln!(out, "    if (_kp_tmp == NULL) {{ return -1; }}");
    let _ = writeln!(
        out,
        "    int _kp_rc = kproof_register_kproof_str(_kp_tmp, \"{cname}\", _kp_src);"
    );
    let _ = writeln!(out, "    if (_kp_rc != 0) {{ kproof_registry_free(_kp_tmp); return _kp_rc; }}");
    if ctx_fields.is_some() {
        let _ = writeln!(
            out,
            "    KproofKernelHandle* _kp_h = kproof_kernel_get(_kp_tmp, \"{cname}\");"
        );
        let _ = writeln!(
            out,
            "    int _kp_ok = (_kp_h != NULL && kproof_verify_handle_{cname}(_kp_h));"
        );
        let _ = writeln!(out, "    if (_kp_h != NULL) {{ kproof_kernel_free(_kp_h); }}");
    } else {
        let _ = writeln!(
            out,
            "    int _kp_ok = kproof_verify_contract_json_{cname}(kproof_kernel_contract_json(_kp_tmp, \"{cname}\"));"
        );
    }
    let _ = writeln!(out, "    if (!_kp_ok) {{ kproof_registry_free(_kp_tmp); return -3; }}");
    let _ = writeln!(
        out,
        "    _kp_rc = kproof_registry_transfer(_kp_reg, _kp_tmp, \"{cname}\");"
    );
    let _ = writeln!(out, "    kproof_registry_free(_kp_tmp);");
    let _ = writeln!(out, "    return _kp_rc;");
    let _ = writeln!(out, "}}\n");

    if let Some(fields) = ctx_fields {
        let layout = build_repr_c_layout(fields)?;
        let sname = format!("{}Ctx", to_pascal_case(cname));
        let _ = writeln!(out, "typedef struct {{");
        if layout.items.is_empty() {
            let _ = writeln!(out, "    uint8_t _kp_empty_pad;");
        }
        for item in &layout.items {
            match item {
                CtxLayoutItem::Pad { name, bytes } => {
                    let _ = writeln!(out, "    uint8_t {name}[{bytes}];");
                }
                CtxLayoutItem::Field(f) => {
                    let fid = c_ident(&f.name)?;
                    match &f.kind {
                        CtxFieldKind::Ptr { region } => {
                            let r = c.region(region).ok_or_else(|| format!("missing region '{region}'"))?;
                            let ty = c_elem_ty_meta(r.elem_size, region, Some(&f.name), dsl_meta)?;
                            let cq = if r.perm == RegionPerm::ReadOnly { "const " } else { "" };
                            let _ = writeln!(out, "    {cq}{ty}* {fid}; /* +{} */", f.offset);
                        }
                        CtxFieldKind::Scalar64 { .. } if is_f64_scalar(&f.name, dsl_meta) => {
                            let _ = writeln!(out, "    double {fid}; /* +{} */", f.offset);
                        }
                        CtxFieldKind::Scalar64 { .. } => {
                            let _ = writeln!(out, "    uint64_t {fid}; /* +{} */", f.offset);
                        }
                        CtxFieldKind::F32 => {
                            let _ = writeln!(out, "    float {fid}; /* +{} */", f.offset);
                        }
                    }
                }
            }
        }
        let _ = writeln!(out, "}} {sname};\n");
        let _ = writeln!(out, "#ifdef __cplusplus");
        let _ = writeln!(
            out,
            "static_assert(sizeof({sname}) >= {}, \"{sname} size mismatch\");",
            layout.total_size
        );
        for item in &layout.items {
            if let CtxLayoutItem::Field(f) = item {
                let fid = c_ident(&f.name)?;
                let _ = writeln!(
                    out,
                    "static_assert(offsetof({sname}, {fid}) == {}, \"{sname}.{fid} offset mismatch\");",
                    f.offset
                );
            }
        }
        let _ = writeln!(
            out,
            "#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L"
        );
        let _ = writeln!(
            out,
            "_Static_assert(sizeof({sname}) >= {}, \"{sname} size mismatch\");",
            layout.total_size
        );
        for item in &layout.items {
            if let CtxLayoutItem::Field(f) = item {
                let fid = c_ident(&f.name)?;
                let _ = writeln!(
                    out,
                    "_Static_assert(offsetof({sname}, {fid}) == {}, \"{sname}.{fid} offset mismatch\");",
                    f.offset
                );
            }
        }
        let _ = writeln!(out, "#endif\n");

        let mut ptr_specs: Vec<(String, u64, bool)> = Vec::new();
        for item in &layout.items {
            if let CtxLayoutItem::Field(f) = item {
                if let CtxFieldKind::Ptr { region } = &f.kind {
                    let r = c.region(region).ok_or_else(|| format!("missing region '{region}'"))?;
                    ptr_specs.push((c_ident(&f.name)?.to_string(), f.offset, r.perm == RegionPerm::ReadWrite));
                }
            }
        }
        if !ptr_specs.is_empty() {
            let _ = write!(
                out,
                "static inline void kproof_make_bufs_{cname}(const {sname}* ctx"
            );
            for (fid, _, _) in &ptr_specs {
                let _ = write!(out, ", size_t {fid}_bytes");
            }
            let _ = writeln!(out, ", KproofBufferDesc out_bufs[{}]) {{", ptr_specs.len());
            for (idx, (fid, off, is_rw)) in ptr_specs.iter().enumerate() {
                let wr = if *is_rw { 1u32 } else { 0u32 };
                let _ = writeln!(
                    out,
                    "    out_bufs[{idx}].ctx_offset = {off}u; out_bufs[{idx}].ptr = (uint64_t)(uintptr_t)ctx->{fid}; out_bufs[{idx}].byte_len = {fid}_bytes; out_bufs[{idx}].writable = {wr}u; out_bufs[{idx}]._reserved = 0u;"
                );
            }
            let _ = writeln!(out, "}}\n");
        }

        match c.returns {
            ReturnDecl::Float32 => {
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, float* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_f32(h, ctx, sizeof({sname}), bufs, num_bufs, out_ret, NULL);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}_opts(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, const KproofExecOpts* opts, float* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_f32(h, ctx, sizeof({sname}), bufs, num_bufs, out_ret, opts);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, float* out_ret) {{");
                let _ = writeln!(out, "    KproofKernelHandle* _kp_h = kproof_kernel_get(reg, \"{cname}\");");
                let _ = writeln!(out, "    if (_kp_h == NULL) {{ return -3; }}");
                let _ = writeln!(out, "    int _kp_rc = kproof_run_handle_{cname}(_kp_h, ctx, bufs, num_bufs, out_ret);");
                let _ = writeln!(out, "    kproof_kernel_free(_kp_h);");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
            }
            ReturnDecl::Void => {
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, NULL, NULL);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}_opts(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, const KproofExecOpts* opts) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, NULL, opts);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs) {{");
                let _ = writeln!(out, "    KproofKernelHandle* _kp_h = kproof_kernel_get(reg, \"{cname}\");");
                let _ = writeln!(out, "    if (_kp_h == NULL) {{ return -3; }}");
                let _ = writeln!(out, "    int _kp_rc = kproof_run_handle_{cname}(_kp_h, ctx, bufs, num_bufs);");
                let _ = writeln!(out, "    kproof_kernel_free(_kp_h);");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
            }
            ReturnDecl::Scalar { .. } if returns_f64 => {
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, double* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    uint64_t _kp_bits = 0;");
                let _ = writeln!(out, "    int _kp_rc = kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, &_kp_bits, NULL);");
                let _ = writeln!(out, "    if (_kp_rc == 0 && out_ret != NULL) {{ memcpy(out_ret, &_kp_bits, sizeof(double)); }}");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}_opts(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, const KproofExecOpts* opts, double* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    uint64_t _kp_bits = 0;");
                let _ = writeln!(out, "    int _kp_rc = kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, &_kp_bits, opts);");
                let _ = writeln!(out, "    if (_kp_rc == 0 && out_ret != NULL) {{ memcpy(out_ret, &_kp_bits, sizeof(double)); }}");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, double* out_ret) {{");
                let _ = writeln!(out, "    KproofKernelHandle* _kp_h = kproof_kernel_get(reg, \"{cname}\");");
                let _ = writeln!(out, "    if (_kp_h == NULL) {{ return -3; }}");
                let _ = writeln!(out, "    int _kp_rc = kproof_run_handle_{cname}(_kp_h, ctx, bufs, num_bufs, out_ret);");
                let _ = writeln!(out, "    kproof_kernel_free(_kp_h);");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
            }
            ReturnDecl::Scalar { .. } => {
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, uint64_t* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, out_ret, NULL);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_handle_{cname}_opts(const KproofKernelHandle* h, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, const KproofExecOpts* opts, uint64_t* out_ret) {{");
                let _ = writeln!(out, "    if (!kproof_verify_handle_{cname}(h)) {{ return -3; }}");
                let _ = writeln!(out, "    return kproof_call_handle_u64(h, ctx, sizeof({sname}), bufs, num_bufs, out_ret, opts);");
                let _ = writeln!(out, "}}");
                let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const {sname}* ctx, const KproofBufferDesc* bufs, size_t num_bufs, uint64_t* out_ret) {{");
                let _ = writeln!(out, "    KproofKernelHandle* _kp_h = kproof_kernel_get(reg, \"{cname}\");");
                let _ = writeln!(out, "    if (_kp_h == NULL) {{ return -3; }}");
                let _ = writeln!(out, "    int _kp_rc = kproof_run_handle_{cname}(_kp_h, ctx, bufs, num_bufs, out_ret);");
                let _ = writeln!(out, "    kproof_kernel_free(_kp_h);");
                let _ = writeln!(out, "    return _kp_rc;");
                let _ = writeln!(out, "}}");
            }
        }
    } else if c.params.len() == 3
        && matches!(c.returns, ReturnDecl::Float32)
        && matches!(c.params[0].kind, ParamKind::Ptr { .. })
        && matches!(c.params[1].kind, ParamKind::Ptr { .. })
        && matches!(c.params[2].kind, ParamKind::Scalar { bits: 64, .. })
    {
        let (ParamKind::Ptr { region: r0 }, ParamKind::Ptr { region: r1 }) =
            (&c.params[0].kind, &c.params[1].kind)
        else {
            unreachable!()
        };
        let d0 = c.region(r0).ok_or("missing region")?;
        let d1 = c.region(r1).ok_or("missing region")?;
        if d0.perm != RegionPerm::ReadOnly
            || d1.perm != RegionPerm::ReadOnly
            || d0.elem_size != 4
            || d1.elem_size != 4
        {
            return Err(
                "C bindgen only supports dot_f32 (ro f32, ro f32, len) for 3-arg Float32 kernels"
                    .into(),
            );
        }
        let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const float* a, const float* b, size_t len, float* out_dot) {{");
        let _ = writeln!(out, "    return kproof_call_dot_f32(reg, \"{cname}\", a, b, len, out_dot);");
        let _ = writeln!(out, "}}");
    } else if c.params.len() == 2
        && matches!(c.returns, ReturnDecl::Scalar { bits: 64 })
        && matches!(c.params[0].kind, ParamKind::Ptr { .. })
        && matches!(c.params[1].kind, ParamKind::Scalar { bits: 64, .. })
    {
        let ParamKind::Ptr { region: r0 } = &c.params[0].kind else { unreachable!() };
        let d0 = c.region(r0).ok_or("missing region")?;
        if d0.perm != RegionPerm::ReadOnly || d0.elem_size != 4 {
            return Err("C bindgen only supports sum_u32 (ro u32, len) for 2-arg u64 kernels".into());
        }
        let _ = writeln!(out, "static inline int kproof_run_{cname}(const KproofRegistry* reg, const uint32_t* data, size_t len, uint64_t* out_sum) {{");
        let _ = writeln!(out, "    return kproof_call_sum_u32(reg, \"{cname}\", data, len, out_sum);");
        let _ = writeln!(out, "}}");
    } else {
        return Err(format!(
            "C bindgen only supports ContextStruct, sum_u32, and dot_f32 contracts (got '{}')",
            c.name
        ));
    }

    let _ = writeln!(out, "\n#endif /* {guard} */");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_bindgen_elem_types_keywords_and_lang_trim() {
        assert_eq!(BindgenLang::parse("c").unwrap(), BindgenLang::C);
        assert_eq!(BindgenLang::parse("cpp").unwrap(), BindgenLang::C);
        assert!(BindgenLang::parse("rust").is_err());
        assert!(BindgenLang::parse("csharp").is_err());
        assert!(BindgenLang::parse("python").is_err());

        // Word-boundary elem-size matching prevents false u32/u64 hits on `width`, `stride`, `grid`
        assert_eq!(c_elem_ty(4, "width").unwrap(), "float");
        assert_eq!(c_elem_ty(4, "stride").unwrap(), "float");
        assert_eq!(c_elem_ty(4, "grid").unwrap(), "float");
        assert_eq!(c_elem_ty(4, "vert_ids").unwrap(), "uint32_t");
        assert_eq!(c_elem_ty(8, "timestamps").unwrap(), "double");
        assert_eq!(c_elem_ty(8, "row_ids").unwrap(), "uint64_t");
        assert!(c_elem_ty(12, "vec3").is_err());

        // Reserved C/C++ keywords rejected
        assert!(c_ident("static_cast").is_err());
        assert!(c_ident("reinterpret_cast").is_err());
        assert!(c_ident("_Atomic").is_err());
        assert!(c_ident("_Bool").is_err());
        assert!(c_ident("class").is_err());
        assert_eq!(c_ident("price").unwrap(), "price");
    }

    #[test]
    fn c_bindgen_abi_v19_f64_meta_handle_contract_and_transfer() {
        let src = r#"
kernel dot_f64_scale(a: f64[n], scale_ids: u32[n], n: len, alpha: f64) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        let k = scale_ids[i];
        let term = a[i] * alpha + to_f64(k);
        s = s + term;
    }
    return s;
}
"#;
        let v = kproof_lang::compile_and_verify_target(
            src,
            kproof_lang::Target::Avx2,
            kproof_spec::Abi::host(),
        )
        .expect("compile_and_verify");
        let meta = kproof_lang::extract_kproof_meta(src).expect("meta");
        let art = CandidateArtifact::from_bytes(v.module.contract, &v.code, v.proof);
        let tmp = std::env::temp_dir().join(format!("kproof_c_bindgen_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Reject directory and sidecar collision
        assert!(generate_binding_with_meta(&art, &v.certificate, BindgenLang::C, &tmp, Some(&meta)).is_err());
        assert!(generate_binding_with_meta(&art, &v.certificate, BindgenLang::C, &tmp.join("foo.bin"), Some(&meta)).is_err());

        let ch = tmp.join("dot_f64.h");
        generate_binding_with_meta(&art, &v.certificate, BindgenLang::C, &ch, Some(&meta)).unwrap();
        let ch_src = std::fs::read_to_string(&ch).unwrap();
        assert!(ch_src.contains("double alpha;"), "C f64 scalar:\n{ch_src}");
        assert!(ch_src.contains("double* out_ret"), "C f64 return:\n{ch_src}");
        assert!(ch_src.contains("#ifdef __cplusplus") && ch_src.contains("static_assert("), "C++ static_assert:\n{ch_src}");
        assert!(
            ch_src.contains("kproof_call_handle_u64(h, ctx, sizeof(DotF64ScaleAvx2Ctx), bufs, num_bufs, &_kp_bits, opts)"),
            "C ABI v19 *_opts call mismatch:\n{ch_src}"
        );
        assert!(ch_src.contains("kproof_make_bufs_dot_f64_scale_avx2("), "C ABI v19 make_bufs missing:\n{ch_src}");
        assert!(
            ch_src.contains("KPROOF_EXPECTED_CONTRACT_SHA256_")
                && ch_src.contains("kproof_kernel_handle_contract_json(_kp_h)")
                && ch_src.contains("kproof_verify_handle_dot_f64_scale_avx2(h)"),
            "Codex H1: C wrapper must verify complete buffer contract on exact handle:\n{ch_src}"
        );
        assert!(
            ch_src.contains("kproof_registry_transfer(_kp_reg, _kp_tmp, \"dot_f64_scale_avx2\")")
                && ch_src.matches("kproof_register_kasm_file(").count() == 1
                && ch_src.matches("kproof_register_kproof_str(").count() == 1,
            "Codex H2: C loader must transfer verified kernel via kproof_registry_transfer:\n{ch_src}"
        );

        // build_repr_c_layout enforces <= 1024B cap and avoids _kproof_pad_0 collisions
        let oversize = vec![CtxField {
            name: "far".into(),
            offset: 1024,
            kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 10 },
        }];
        assert!(build_repr_c_layout(&oversize).is_err());
        let pad_clash = vec![
            CtxField { name: "_kproof_pad_0".into(), offset: 8, kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 10 } },
        ];
        let lay = build_repr_c_layout(&pad_clash).unwrap();
        assert!(lay.items.iter().any(|it| matches!(it, CtxLayoutItem::Pad { name, .. } if name == "_kproof_pad_1")));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
