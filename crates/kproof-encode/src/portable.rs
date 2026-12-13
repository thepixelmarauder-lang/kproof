#![forbid(unsafe_code)]

use crate::encode::{encode_kasm, EncodeError};
use crate::ir::KasmModule;
use kproof_spec::{Abi, ProofMap};
use serde_json::{Map, Value};

/// Map ABI-neutral logical register aliases to concrete x86-64 GPRs for `target_abi`.
///
/// Alias table (safe across BOTH Win64 and SysV64):
/// - `arg0..arg3`  -> Win64 `[rcx, rdx, r8, r9]` | SysV64 `[rdi, rsi, rdx, rcx]`
/// - `ret0`        -> `rax`
/// - `tmp0, tmp1`  -> `r10, r11` (always volatile non-arg on both ABIs)
/// - `tmp2, tmp3`  -> `r8, r9`   (volatile scratch for <=2-arg Win64 or <=4-arg SysV64 kernels)
/// - `saved0..5`   -> `rbx, rbp, r12, r13, r14, r15` (callee-saved on BOTH Win64 and SysV64)
pub fn resolve_alias(name: &str, target_abi: Abi) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "arg0" => Some(target_abi.arg_regs()[0].name()),
        "arg1" => Some(target_abi.arg_regs()[1].name()),
        "arg2" => Some(target_abi.arg_regs()[2].name()),
        "arg3" => Some(target_abi.arg_regs()[3].name()),
        "ret0" => Some("rax"),
        "tmp0" => Some("r10"),
        "tmp1" => Some("r11"),
        "tmp2" => Some("r8"),
        "tmp3" => Some("r9"),
        "saved0" => Some("rbx"),
        "saved1" => Some("rbp"),
        "saved2" => Some("r12"),
        "saved3" => Some("r13"),
        "saved4" => Some("r14"),
        "saved5" => Some("r15"),
        _ => None,
    }
}

pub(crate) fn check_alias_conflict(
    name: &str,
    target_abi: Abi,
    param_count: usize,
) -> Result<(), String> {
    let lower = name.to_ascii_lowercase();
    match target_abi {
        Abi::Win64 => {
            if lower == "tmp2" && param_count >= 3 {
                return Err(
                    "portable alias `tmp2` (r8) conflicts with Win64 3rd argument `arg2` in >=3-param kernel".into(),
                );
            }
            if lower == "tmp3" && param_count >= 4 {
                return Err(
                    "portable alias `tmp3` (r9) conflicts with Win64 4th argument `arg3` in >=4-param kernel".into(),
                );
            }
        }
        Abi::SysV64 => {
            if lower == "tmp2" && param_count >= 5 {
                return Err(
                    "portable alias `tmp2` (r8) conflicts with SysV64 5th argument in >=5-param kernel".into(),
                );
            }
            if lower == "tmp3" && param_count >= 6 {
                return Err(
                    "portable alias `tmp3` (r9) conflicts with SysV64 6th argument in >=6-param kernel".into(),
                );
            }
        }
        Abi::Aapcs64 => {
            return Err("portable x86-64 KASM lowering does not support Aapcs64".into());
        }
    }
    Ok(())
}

fn rewrite_reg_str(v: &mut Value, target_abi: Abi, param_count: usize) -> Result<(), String> {
    if let Value::String(s) = v {
        check_alias_conflict(s.as_str(), target_abi, param_count)?;
        if let Some(phys) = resolve_alias(s.as_str(), target_abi) {
            *s = phys.to_string();
        }
    }
    Ok(())
}

fn rewrite_mem(v: &mut Value, target_abi: Abi, param_count: usize) -> Result<(), String> {
    if let Value::Object(obj) = v {
        if let Some(base) = obj.get_mut("base") {
            rewrite_reg_str(base, target_abi, param_count)?;
        }
        if let Some(Value::Array(idx_pair)) = obj.get_mut("index") {
            if let Some(first) = idx_pair.first_mut() {
                rewrite_reg_str(first, target_abi, param_count)?;
            }
        }
    }
    Ok(())
}

fn rewrite_invariant(v: &mut Value, target_abi: Abi, param_count: usize) -> Result<(), String> {
    let Value::Object(inv) = v else { return Ok(()) };
    if let Some(Value::Object(regs_map)) = inv.get_mut("regs") {
        let mut new_map = Map::new();
        for (k, mut val) in std::mem::take(regs_map) {
            check_alias_conflict(&k, target_abi, param_count)?;
            let new_key = resolve_alias(&k, target_abi)
                .map(|s| s.to_string())
                .unwrap_or(k);
            if let Value::Object(ref mut ireg) = val {
                if let Some(r) = ireg.get_mut("reg") {
                    rewrite_reg_str(r, target_abi, param_count)?;
                }
            }
            if new_map.insert(new_key.clone(), val).is_some() {
                return Err(format!(
                    "duplicate register invariant for physical register '{new_key}' after alias lowering"
                ));
            }
        }
        *regs_map = new_map;
    }
    if let Some(Value::Array(stack)) = inv.get_mut("saved_stack") {
        let mut seen = std::collections::BTreeSet::new();
        for item in stack.iter_mut() {
            rewrite_reg_str(item, target_abi, param_count)?;
            if let Value::String(ref s) = item {
                if !seen.insert(s.to_ascii_lowercase()) {
                    return Err(format!(
                        "duplicate saved_stack register '{s}' after alias lowering"
                    ));
                }
            }
        }
    }
    if let Some(Value::Array(facts)) = inv.get_mut("facts") {
        for f in facts.iter_mut() {
            if let Value::Object(fo) = f {
                for key in ["reg", "lhs", "rhs"] {
                    if let Some(r) = fo.get_mut(key) {
                        rewrite_reg_str(r, target_abi, param_count)?;
                    }
                }
            }
        }
    }
    if let Some(Value::Object(var)) = inv.get_mut("variant") {
        if let Some(r) = var.get_mut("reg") {
            rewrite_reg_str(r, target_abi, param_count)?;
        }
    }
    Ok(())
}

fn rewrite_insn(v: &mut Value, target_abi: Abi, param_count: usize) -> Result<(), String> {
    let Value::Object(obj) = v else { return Ok(()) };
    for key in ["dst", "src", "lhs", "rhs", "reg"] {
        if let Some(r) = obj.get_mut(key) {
            rewrite_reg_str(r, target_abi, param_count)?;
        }
    }
    if let Some(mem) = obj.get_mut("mem") {
        rewrite_mem(mem, target_abi, param_count)?;
    }
    Ok(())
}

/// Maximum accepted portable KASM JSON document size (512 KiB) to prevent pre-verifier JSON OOM.
pub const MAX_PORTABLE_KASM_JSON_BYTES: usize = 512 * 1024;

/// Lower an ABI-neutral portable KASM JSON string into a concrete `KasmModule` for `target_abi`
/// (`Abi::Win64` or `Abi::SysV64`). Untrusted transformation: `kproof-verify` still checks final raw bytes!
pub fn lower_portable_kasm(raw_json: &str, target_abi: Abi) -> Result<KasmModule, String> {
    if raw_json.len() > MAX_PORTABLE_KASM_JSON_BYTES {
        return Err(format!(
            "portable KASM JSON ({} bytes) exceeds limit ({MAX_PORTABLE_KASM_JSON_BYTES} bytes)",
            raw_json.len()
        ));
    }
    let mut root: Value =
        serde_json::from_str(raw_json).map_err(|e| format!("invalid portable KASM JSON: {e}"))?;
    let Some(obj) = root.as_object_mut() else {
        return Err("portable KASM root must be a JSON object".into());
    };
    let mut param_count = 0usize;
    if let Some(Value::Object(contract)) = obj.get_mut("contract") {
        if let Some(Value::Array(params)) = contract.get("params") {
            param_count = params.len();
        }
        contract.insert(
            "abi".into(),
            Value::String(match target_abi {
                Abi::Win64 => "Win64".into(),
                Abi::SysV64 => "SysV64".into(),
                Abi::Aapcs64 => {
                    return Err("portable x86-64 KASM lowering does not support Aapcs64".into());
                }
            }),
        );
    }
    if let Some(Value::Array(blocks)) = obj.get_mut("blocks") {
        for blk in blocks.iter_mut() {
            if let Value::Object(bobj) = blk {
                if let Some(inv) = bobj.get_mut("invariant") {
                    rewrite_invariant(inv, target_abi, param_count)?;
                }
                if let Some(Value::Array(insns)) = bobj.get_mut("insns") {
                    for insn in insns.iter_mut() {
                        rewrite_insn(insn, target_abi, param_count)?;
                    }
                }
            }
        }
    }
    serde_json::from_value::<KasmModule>(root)
        .map_err(|e| format!("failed to deserialize lowered KasmModule: {e}"))
}

/// Convenience: lower a portable KASM JSON document for `target_abi` and encode directly to bytes + ProofMap.
pub fn encode_portable_kasm(
    raw_json: &str,
    target_abi: Abi,
) -> Result<(KasmModule, Vec<u8>, ProofMap), String> {
    let module = lower_portable_kasm(raw_json, target_abi)?;
    let (bytes, proof) = encode_kasm(&module).map_err(|e: EncodeError| e.to_string())?;
    Ok((module, bytes, proof))
}
