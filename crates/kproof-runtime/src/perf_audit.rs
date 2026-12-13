#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! Static x86-64 micro-architecture performance-opportunity analyzer (`perf_lint` v2).
//!
//! Runs 100% outside the verification TCB over decoded machine instructions to pinpoint
//! unhoisted `.rodata` constant reloads, redundant register moves, float<->int domain crossings,
//! high-latency divides/sqrts, register headroom for loop unrolling, and static arithmetic intensity.

use kproof_encode::SourceMap;
use kproof_spec::{Contract, CpuFeature, ProofMap};
use kproof_verify::decode::{decode_and_check_cfi, SafeOp};
use serde::Serialize;
use std::collections::BTreeSet;

/// Structured static micro-architecture audit report for a verified x86-64 kernel.
#[derive(Debug, Clone, Serialize)]
pub struct PerfAuditReport {
    /// Kernel name from its contract.
    pub kernel: String,
    /// Total decoded instructions in the executable code section.
    pub total_insns: usize,
    /// Total instructions inside detected loops (back-edge spans).
    pub loop_insns: usize,
    /// Number of detected loop back-edge ranges.
    pub loop_count: usize,
    /// Exact maximum natural-loop nesting depth in the verified CFG (`0` = no loops, `1` = flat, `>=2` = nested).
    pub max_loop_depth: usize,
    /// Vector ALU / FMA / compare instructions inside loops.
    pub loop_vec_alu: usize,
    /// Memory load / store instructions inside loops.
    pub loop_mem_ops: usize,
    /// RIP-relative `.rodata` constant broadcasts inside loops.
    pub loop_rodata_loads: usize,
    /// Register-to-register `vmovups`/`vmovdqu` copies inside loops.
    pub loop_reg_copies: usize,
    /// Float<->integer bitwise vector ops (`vpandd`/`vpxord`/`vpand`) inside float-heavy loops.
    pub loop_domain_crossings: usize,
    /// High-latency `vdivps` / `vsqrtps` / `vdivpd` / `vsqrtpd` instructions inside loops.
    pub loop_div_sqrt: usize,
    /// Estimated static critical-path dependency depth (in cycles) inside the hot vector loop.
    pub loop_crit_path_cycles: usize,
    /// Distinct vector registers touched across the kernel.
    pub vec_regs_used: usize,
    /// Available volatile vector registers on this ABI + ISA tier (`22` AVX-512, `6` Win64 AVX2, `16` SysV64 AVX2).
    pub volatile_vec_budget: usize,
    /// Free volatile vector registers available for constant hoisting or loop unrolling.
    pub free_volatile_vecs: usize,
    /// Static ratio `loop_vec_alu / max(loop_mem_ops, 1)`.
    pub alu_to_mem_ratio: f64,
    /// Coarse static bottleneck classification (`Compute-Bound`, `Balanced`, `Memory-Bound`, or `No-Loop`).
    pub static_profile: &'static str,
    /// Actionable parallelism recommendation based on static profile & loop structure.
    pub parallel_advice: &'static str,
    /// Root-cause blame samples for register-to-register vector copies inside hot loops.
    pub copy_blame: Vec<String>,
    /// Prioritized, actionable micro-architecture optimization hints.
    pub hints: Vec<String>,
}

/// Detect RIP-relative `.rodata` constant broadcasts in `iced-x86` Intel disassembly
/// (formatted as e.g. `vbroadcastss zmm0,dword ptr [00000000000001a0h]` or `[rel ...]`, with no GPR inside `[...]`).
fn is_rodata_broadcast(text: &str) -> bool {
    let mnem = text.split_whitespace().next().unwrap_or("");
    if !matches!(
        mnem,
        "vbroadcastss" | "vbroadcastsd" | "vpbroadcastd" | "vpbroadcastq" | "vmovss" | "vmovsd" | "vmovddup"
    ) {
        return false;
    }
    let Some(lbr) = text.find('[') else {
        return false;
    };
    let Some(rbr) = text[lbr + 1..].find(']') else {
        return false;
    };
    let inner = text[lbr + 1..lbr + 1 + rbr].trim();
    if inner.starts_with("rel ") {
        return true;
    }
    let hex_part = inner
        .strip_suffix('h')
        .or_else(|| inner.strip_prefix("0x"))
        .unwrap_or(inner);
    !hex_part.is_empty() && hex_part.chars().all(|c| c.is_ascii_hexdigit())
}

/// Analyze a verified kernel's machine bytes for concrete micro-architecture optimization opportunities.
pub fn analyze_kernel(
    code: &[u8],
    contract: &Contract,
    proof: &ProofMap,
    source_map: Option<&SourceMap>,
) -> PerfAuditReport {
    let uses_avx512 = contract.has_feature(CpuFeature::Avx512F);
    let uses_wide_avx = uses_avx512 || contract.has_feature(CpuFeature::Avx2);
    let volatile_vec_budget = if uses_avx512 {
        if contract.abi.callee_saved_vec().is_empty() {
            32usize // zmm0..31 all volatile on SysV64
        } else {
            22usize // zmm0..5 + zmm16..31 volatile on Win64
        }
    } else if contract.abi.callee_saved_vec().is_empty() {
        16usize
    } else {
        6usize
    };

    let Ok(prog) = decode_and_check_cfi(code, contract, proof) else {
        return PerfAuditReport {
            kernel: contract.name.clone(),
            total_insns: 0,
            loop_insns: 0,
            loop_count: 0,
            max_loop_depth: 0,
            loop_vec_alu: 0,
            loop_mem_ops: 0,
            loop_rodata_loads: 0,
            loop_reg_copies: 0,
            loop_domain_crossings: 0,
            loop_div_sqrt: 0,
            loop_crit_path_cycles: 0,
            vec_regs_used: 0,
            volatile_vec_budget,
            free_volatile_vecs: volatile_vec_budget,
            alu_to_mem_ratio: 0.0,
            static_profile: "Unverified",
            parallel_advice: "N/A",
            copy_blame: Vec::new(),
            hints: Vec::new(),
        };
    };

    let mut loop_ranges: Vec<(usize, usize)> = Vec::new();
    for di in &prog.insns {
        let target = match di.op {
            SafeOp::Jmp { target } | SafeOp::Jcc { target, .. } => Some(target),
            _ => None,
        };
        if let Some(t) = target {
            if t <= di.offset {
                loop_ranges.push((t, di.offset));
            }
        }
    }

    // Exact CFG natural-loop nesting depth (resilient to non-contiguous basic block layouts).
    let max_loop_depth = {
        let mut off_to_idx: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::with_capacity(prog.insns.len());
        for (idx, di) in prog.insns.iter().enumerate() {
            off_to_idx.insert(di.offset, idx);
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); prog.insns.len()];
        let mut header_backedges: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, di) in prog.insns.iter().enumerate() {
            match di.op {
                SafeOp::Ret => {}
                SafeOp::Jmp { target } => {
                    if let Some(&tidx) = off_to_idx.get(&target) {
                        preds[tidx].push(idx);
                        if target <= di.offset {
                            header_backedges.entry(tidx).or_default().push(idx);
                        }
                    }
                }
                SafeOp::Jcc { target, .. } => {
                    if idx + 1 < prog.insns.len() {
                        preds[idx + 1].push(idx);
                    }
                    if let Some(&tidx) = off_to_idx.get(&target) {
                        preds[tidx].push(idx);
                        if target <= di.offset {
                            header_backedges.entry(tidx).or_default().push(idx);
                        }
                    }
                }
                _ => {
                    if idx + 1 < prog.insns.len() {
                        preds[idx + 1].push(idx);
                    }
                }
            }
        }
        let mut loop_bodies: Vec<(usize, BTreeSet<usize>)> =
            Vec::with_capacity(header_backedges.len());
        for (&hdr, backs) in &header_backedges {
            let mut body = BTreeSet::new();
            body.insert(hdr);
            let mut stack: Vec<usize> = Vec::new();
            for &b in backs {
                if body.insert(b) {
                    stack.push(b);
                }
            }
            while let Some(cur) = stack.pop() {
                for &p in &preds[cur] {
                    if body.insert(p) {
                        stack.push(p);
                    }
                }
            }
            loop_bodies.push((hdr, body));
        }
        loop_bodies
            .iter()
            .map(|&(hdr, _)| loop_bodies.iter().filter(|(_, body)| body.contains(&hdr)).count())
            .max()
            .unwrap_or(0)
    };

    // Ignore narrow scalar tail loops (`xmm` only) and outer wrapper loops that strictly enclose
    // an inner wide vector loop (e.g. 2D `row_loop` wrapping `slab_v2`/`slab_v1` + narrow tails).
    let mut wide_loop_ranges: Vec<(usize, usize)> = Vec::new();
    for &(lo, hi) in &loop_ranges {
        let has_wide = prog
            .insns
            .iter()
            .any(|di| di.offset >= lo && di.offset <= hi && (di.text.contains("zmm") || di.text.contains("ymm")));
        if has_wide {
            wide_loop_ranges.push((lo, hi));
        }
    }
    let innermost_wide: Vec<(usize, usize)> = wide_loop_ranges
        .iter()
        .copied()
        .filter(|&(lo, hi)| {
            !wide_loop_ranges
                .iter()
                .any(|&(lo2, hi2)| (lo2 > lo && hi2 <= hi) || (lo2 >= lo && hi2 < hi))
        })
        .collect();
    let hot_ranges = if !innermost_wide.is_empty() {
        &innermost_wide
    } else if !wide_loop_ranges.is_empty() {
        &wide_loop_ranges
    } else {
        &loop_ranges
    };

    let in_hot_loop = |off: usize| hot_ranges.iter().any(|&(lo, hi)| off >= lo && off <= hi);
    let in_any_loop = |off: usize| loop_ranges.iter().any(|&(lo, hi)| off >= lo && off <= hi);
    let loc_tag = |off: usize| -> String {
        if let Some(loc) = source_map.and_then(|m| m.lookup(off)) {
            format!("line {} (`{}`)", loc.line, loc.text)
        } else {
            format!("0x{off:x}")
        }
    };

    let mut used_vecs: BTreeSet<u8> = BTreeSet::new();
    let mut loop_insns = 0usize;
    let mut loop_vec_alu = 0usize;
    let mut loop_mem_ops = 0usize;
    let mut loop_rodata_loads = 0usize;
    let mut loop_reg_copies = 0usize;
    let mut loop_domain_crossings = 0usize;
    let mut loop_div_sqrt = 0usize;
    let mut loop_float_ops = 0usize;
    let mut saw_ymm_zmm = false;
    let mut saw_vzeroupper = false;

    let mut hints = Vec::new();
    let mut copy_blame: Vec<String> = Vec::new();
    let mut warned_div_sqrt = false;
    let mut warned_gpr_vec = false;
    let mut warned_narrow_xmm = false;

    // Static vector critical-path cycle estimator across the hottest vector loop
    let mut vec_ready = [0usize; 32];
    let mut loop_crit_path_cycles = 0usize;
    let mut hot_vec_written = [false; 32];
    let mut hot_vec_read_before_write = [false; 32];

    for (idx_i, di) in prog.insns.iter().enumerate() {
        let t = di.text.as_str();
        if t.contains("ymm") || t.contains("zmm") {
            saw_ymm_zmm = true;
        }
        if matches!(di.op, SafeOp::Vzeroupper) {
            saw_vzeroupper = true;
        }
        // Track distinct vector registers used
        match di.op {
            SafeOp::VecZero { dst }
            | SafeOp::VecLoad { dst, .. }
            | SafeOp::GprToVec { dst, .. } => {
                used_vecs.insert(dst);
            }
            SafeOp::VecStore { src, .. } | SafeOp::VecToGpr { src, .. } => {
                used_vecs.insert(src);
            }
            SafeOp::VecAlu2 { dst, src } | SafeOp::VecCompressReg { dst, src, .. } => {
                used_vecs.insert(dst);
                used_vecs.insert(src);
            }
            SafeOp::VecAlu3 { dst, src1, src2 }
            | SafeOp::VecFmaRR { dst, src1, src2 }
            | SafeOp::VecBlendMask { dst, src1, src2, .. } => {
                used_vecs.insert(dst);
                used_vecs.insert(src1);
                used_vecs.insert(src2);
            }
            SafeOp::VecAlu4 { dst, src1, src2, src3 } => {
                used_vecs.insert(dst);
                used_vecs.insert(src1);
                used_vecs.insert(src2);
                used_vecs.insert(src3);
            }
            SafeOp::VecAlu3Mem { dst, src1, .. } | SafeOp::VecFmaRM { dst, src1, .. } => {
                used_vecs.insert(dst);
                used_vecs.insert(src1);
            }
            SafeOp::VecCmpMask { src1, src2, .. } => {
                used_vecs.insert(src1);
                if let Some(s2) = src2 {
                    used_vecs.insert(s2);
                }
            }
            SafeOp::MaskToVec { dst_vec, .. } => {
                used_vecs.insert(dst_vec);
            }
            SafeOp::VecCompressMem { src, .. } => {
                used_vecs.insert(src);
            }
            _ => {}
        }

        if in_hot_loop(di.offset) {
            loop_insns += 1;
            let mnem = t.split_whitespace().next().unwrap_or("");
            let est_lat: usize = if matches!(mnem, "vdivps" | "vsqrtps" | "vdivpd" | "vsqrtpd") {
                12
            } else if mnem.starts_with("vfmadd")
                || mnem.starts_with("vfmsub")
                || mnem.starts_with("vfnmadd")
                || mnem.starts_with("vfnmsub")
            {
                4
            } else if matches!(mnem, "vaddps" | "vsubps" | "vmulps" | "vaddpd" | "vsubpd" | "vmulpd" | "vpmulld") {
                3
            } else if matches!(di.op, SafeOp::VecLoad { .. }) {
                4
            } else if matches!(mnem, "vmovups" | "vmovupd" | "vmovdqu" | "vmovdqu8" | "vmovdqu32" | "vmovdqu64") {
                0
            } else {
                1
            };

            let mark_read = |r: u8, written: &[bool; 32], rbw: &mut [bool; 32]| {
                if !written[r as usize] {
                    rbw[r as usize] = true;
                }
            };
            match di.op {
                SafeOp::VecZero { dst } | SafeOp::VecLoad { dst, .. } | SafeOp::GprToVec { dst, .. } => {
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecAlu2 { dst, src } => {
                    mark_read(src, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[src as usize] + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecAlu3 { dst, src1, src2 } | SafeOp::VecBlendMask { dst, src1, src2, .. } => {
                    mark_read(src1, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src2, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[src1 as usize].max(vec_ready[src2 as usize]) + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecAlu4 { dst, src1, src2, src3 } => {
                    mark_read(src1, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src2, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src3, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[src1 as usize]
                        .max(vec_ready[src2 as usize])
                        .max(vec_ready[src3 as usize])
                        + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecFmaRR { dst, src1, src2 } => {
                    mark_read(dst, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src1, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src2, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[dst as usize]
                        .max(vec_ready[src1 as usize])
                        .max(vec_ready[src2 as usize])
                        + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecAlu3Mem { dst, src1, .. } => {
                    mark_read(src1, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[src1 as usize].max(4) + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecFmaRM { dst, src1, .. } => {
                    mark_read(dst, &hot_vec_written, &mut hot_vec_read_before_write);
                    mark_read(src1, &hot_vec_written, &mut hot_vec_read_before_write);
                    hot_vec_written[dst as usize] = true;
                    vec_ready[dst as usize] = vec_ready[dst as usize].max(vec_ready[src1 as usize]).max(4) + est_lat;
                    loop_crit_path_cycles = loop_crit_path_cycles.max(vec_ready[dst as usize]);
                }
                SafeOp::VecStore { src, .. } => {
                    mark_read(src, &hot_vec_written, &mut hot_vec_read_before_write);
                }
                _ => {}
            }

            if mnem.ends_with("ps") || mnem.ends_with("ss") || mnem.ends_with("pd") || mnem.ends_with("sd") {
                loop_float_ops += 1;
            }
            if is_rodata_broadcast(t) {
                loop_rodata_loads += 1;
            }
            if (mnem == "vmovups"
                || mnem == "vmovupd"
                || mnem == "vmovdqu"
                || mnem == "vmovdqu8"
                || mnem == "vmovdqu32"
                || mnem == "vmovdqu64")
                && matches!(di.op, SafeOp::VecAlu2 { .. })
                && !t.contains('{')
            {
                loop_reg_copies += 1;
                if copy_blame.len() < 6 {
                    let next_txt = prog
                        .insns
                        .get(idx_i + 1)
                        .map(|n| n.text.as_str())
                        .unwrap_or("<end>");
                    copy_blame.push(format!("{}: `{t}` before `{next_txt}`", loc_tag(di.offset)));
                }
            }
            if matches!(mnem, "vpand" | "vpandd" | "vpxor" | "vpxord" | "vpor" | "vpord") {
                loop_domain_crossings += 1;
            }
            if matches!(
                di.op,
                SafeOp::VecAlu2 { .. }
                    | SafeOp::VecAlu3 { .. }
                    | SafeOp::VecAlu4 { .. }
                    | SafeOp::VecAlu3Mem { .. }
                    | SafeOp::VecFmaRR { .. }
                    | SafeOp::VecFmaRM { .. }
                    | SafeOp::VecBlendMask { .. }
                    | SafeOp::VecCmpMask { .. }
            ) {
                loop_vec_alu += 1;
            }
            if matches!(
                di.op,
                SafeOp::Load { .. }
                    | SafeOp::Store { .. }
                    | SafeOp::VecLoad { .. }
                    | SafeOp::VecStore { .. }
                    | SafeOp::VecAlu3Mem { .. }
                    | SafeOp::VecFmaRM { .. }
                    | SafeOp::VecCompressMem { .. }
            ) {
                loop_mem_ops += 1;
            }
            if matches!(mnem, "vdivps" | "vsqrtps" | "vdivpd" | "vsqrtpd") {
                loop_div_sqrt += 1;
                if !warned_div_sqrt && uses_avx512 && matches!(mnem, "vdivps" | "vsqrtps") {
                    hints.push(format!(
                        "{}: high-latency `{mnem}` inside hot loop; consider `vrcp14ps`/`vrsqrt14ps` + 1 NR FMA",
                        loc_tag(di.offset)
                    ));
                    warned_div_sqrt = true;
                }
            }
        }

        if in_any_loop(di.offset) {
            if !warned_gpr_vec && matches!(di.op, SafeOp::GprToVec { .. }) {
                hints.push(format!(
                    "{}: cross-domain GPR->vector move (`{t}`) inside loop; use `vconst` (.rodata) or hoist before loop",
                    loc_tag(di.offset)
                ));
                warned_gpr_vec = true;
            }
            if !warned_narrow_xmm
                && uses_avx512
                && in_hot_loop(di.offset)
                && t.contains("xmm")
                && !t.contains("ymm")
                && !t.contains("zmm")
                && !t.starts_with("vmovd ")
                && !t.starts_with("vmovq ")
                && !t.starts_with("vextract")
                && !t.contains("ss ")
                && !t.contains("sd ")
                && matches!(
                    di.op,
                    SafeOp::VecAlu2 { .. } | SafeOp::VecAlu3 { .. } | SafeOp::VecFmaRR { .. }
                )
            {
                hints.push(format!(
                    "{}: narrow 128-bit `xmm` vector op (`{t}`) inside wide loop on Avx512F contract",
                    loc_tag(di.offset)
                ));
                warned_narrow_xmm = true;
            }
        }
    }

    if loop_float_ops == 0 {
        loop_domain_crossings = 0;
    }

    let volatile_used = used_vecs
        .iter()
        .filter(|&&r| {
            if !contract.abi.callee_saved_vec().is_empty() {
                if uses_avx512 {
                    r <= 5 || r >= 16
                } else {
                    r <= 5
                }
            } else if uses_avx512 {
                r < 32
            } else {
                r < 16
            }
        })
        .count();
    let free_volatile_vecs = volatile_vec_budget.saturating_sub(volatile_used);

    // Emit structural optimization opportunities
    if loop_rodata_loads >= 4 && free_volatile_vecs >= 2 {
        hints.push(format!(
            "{loop_rodata_loads} `.rodata` constant broadcasts inside hot loop with {free_volatile_vecs} free volatile vector regs; hoist hot constants before loop"
        ));
    }
    if loop_reg_copies >= 3 && loop_reg_copies * 100 >= loop_insns * 3 {
        hints.push(format!(
            "{loop_reg_copies} register-to-register vector copies (`vmovups`) inside hot loop; prefer in-place destination ops"
        ));
    }
    if loop_float_ops >= 4 && loop_domain_crossings >= 2 {
        hints.push(format!(
            "{loop_domain_crossings} integer-domain bitwise vector ops (`vpandd`/`vpxord`) mixed into float loop (1-2 cycle domain-crossing latency on Zen/Intel)"
        ));
    }
    let loop_carried_accumulators = (0..32)
        .filter(|&r| hot_vec_written[r] && hot_vec_read_before_write[r])
        .count();
    if loop_carried_accumulators == 1 && loop_insns <= 20 && free_volatile_vecs >= 2 {
        hints.push(format!(
            "single loop-carried vector accumulator in compact hot loop ({loop_insns} insns, crit-path ~{loop_crit_path_cycles}c); 2x accumulator unrolling breaks the FMA/add latency chain"
        ));
    }
    if loop_insns > 0 && loop_insns <= 14 && free_volatile_vecs >= 8 && loop_mem_ops >= 2 {
        hints.push(format!(
            "compact hot loop ({loop_insns} insns, {free_volatile_vecs} free volatile vector regs) — 2x loop unrolling could improve ILP and hide load/FMA latency"
        ));
    }
    if uses_wide_avx && saw_ymm_zmm && !saw_vzeroupper {
        hints.push(
            "missing `vzeroupper` before `ret` in AVX2/AVX-512 kernel (triggers 50-70 cycle AVX/SSE transition stall)"
                .into(),
        );
    }

    let alu_to_mem_ratio = loop_vec_alu as f64 / (loop_mem_ops.max(1) as f64);
    let static_profile = if loop_insns == 0 {
        "No-Loop"
    } else if alu_to_mem_ratio >= 4.0 {
        "Compute-Bound"
    } else if alu_to_mem_ratio >= 1.5 {
        "Balanced"
    } else {
        "Memory-Bound"
    };

    let parallel_advice = if contract.returns != kproof_spec::ReturnDecl::Void {
        "Scalar/count return kernel — single-core verified pass (reduction/compaction)"
    } else if static_profile == "Compute-Bound" {
        "Strong multi-core scaling candidate — use `run_parallel()` (`kproof_call_ctx_parallel`) for N >= 64k"
    } else if static_profile == "Balanced" {
        "Good multi-core candidate — use `run_parallel()` for N >= 256k"
    } else if static_profile == "Memory-Bound" {
        "Memory-bound — single-core saturates L3/DRAM quickly; use `run_parallel()` on large buffers (>= 1M)"
    } else {
        "Single-core recommended"
    };

    PerfAuditReport {
        kernel: contract.name.clone(),
        total_insns: prog.insns.len(),
        loop_insns,
        loop_count: loop_ranges.len(),
        max_loop_depth,
        loop_vec_alu,
        loop_mem_ops,
        loop_rodata_loads,
        loop_reg_copies,
        loop_domain_crossings,
        loop_div_sqrt,
        loop_crit_path_cycles,
        vec_regs_used: used_vecs.len(),
        volatile_vec_budget,
        free_volatile_vecs,
        alu_to_mem_ratio,
        static_profile,
        parallel_advice,
        copy_blame,
        hints,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kproof_spec::Abi;

    #[test]
    fn perf_audit_sysv64_vs_win64_avx512_budget_and_rodata() {
        let src = r#"
kernel perf_audit_avx512_loop
abi portable
features avx512f
returns void
region src ro elem=4 len=n disjoint=dst
region dst rw elem=4 len=n disjoint=src
param ctx ctx {
  +0  src ptr(src)
  +8  dst ptr(dst)
  +16 n   u64(0..=65536)
}
let p_src = arg1
let p_dst = arg2
let i     = arg3
let n     = ret0
entry:
  ld64 p_src, [arg0 + @off(src)]
  ld64 p_dst, [arg0 + @off(dst)]
  ld64 n,     [arg0 + @off(n)]
  xor0 i
loop:
  @inv reg arg0 = ctx(ctx)
  @inv reg p_src = ptr(src)
  @inv reg p_dst = ptr(dst)
  @inv reg i = scalar
  @inv reg n = eq(n)
  @inv fact i <= n
  @inv var n - i
  lea tmp0, [i + 16]
  cmp tmp0, n
  ja done
  vmovups zmm16, [p_src + i*4]
  vaddps  zmm16, zmm16, zmm16
  vmovups [p_dst + i*4], zmm16
  add i, 16
  jmp loop
done:
  vzeroupper
  ret
"#;
        let (m_win, b_win, p_win, _) = kproof_encode::encode_kasm_text_with_map(src, Abi::Win64).unwrap();
        let (m_sysv, b_sysv, p_sysv, _) = kproof_encode::encode_kasm_text_with_map(src, Abi::SysV64).unwrap();
        let r_win = analyze_kernel(&b_win, &m_win.contract, &p_win, None);
        let r_sysv = analyze_kernel(&b_sysv, &m_sysv.contract, &p_sysv, None);
        assert_eq!(r_win.volatile_vec_budget, 22);
        assert_eq!(r_sysv.volatile_vec_budget, 32);
        assert!(r_win.loop_vec_alu > 0 && r_win.loop_mem_ops > 0);
        assert!(is_rodata_broadcast("vpbroadcastq zmm0,qword ptr [0000000000000180h]"));
        assert!(is_rodata_broadcast("vmovsd xmm0,qword ptr [rel 0x40]"));
    }

    #[test]
    fn sysv64_avx512_counts_zmm6_to_zmm15_as_volatile_used() {
        let src = r#"
kernel sysv_zmm6_15
abi sysv64
features avx512f
returns void
entry:
  vzero zmm6
  vzero zmm7
  vzero zmm8
  vzero zmm9
  vzero zmm10
  vzero zmm11
  vzero zmm12
  vzero zmm13
  vzero zmm14
  vzero zmm15
  vzeroupper
  ret
"#;
        let (m, bytes, proof, _) = kproof_encode::encode_kasm_text_with_map(src, Abi::SysV64).expect("encode");
        let rep = analyze_kernel(&bytes, &m.contract, &proof, None);
        assert_eq!(rep.volatile_vec_budget, 32);
        assert_eq!(rep.vec_regs_used, 10);
        assert_eq!(
            rep.free_volatile_vecs, 22,
            "SysV64 AVX-512 must count zmm6..zmm15 against the 32-reg volatile budget"
        );
    }
}
