#![forbid(unsafe_code)]

mod arith;
mod step;

use crate::decode::{DecodedInsn, DecodedProgram, SafeOp};
use crate::domain::{AbsVal, AbstractState, SymAtom};
use kproof_spec::{
    composite_cache_key, sha256_bytes, sha256_json, Contract, DiagCode, Diagnostic,
    EquivalenceStatus, Gpr, ProofMap, ReturnDecl, SafetyStatus, TerminationStatus,
    VerificationCertificate, MAX_LOOP_INVARIANTS, POLICY_VERSION,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_EXPLORED_STEPS: usize = 20_000;
const MAX_TOTAL_EXPLORED_STEPS: usize = 100_000;
const MAX_TOTAL_FACT_WORK: usize = 250_000;
const MAX_WORKLIST_STATES: usize = 512;
const MAX_COLLECTED_RET_STATES: usize = 1_024;

fn check_ret(
    state: &AbstractState,
    contract: &Contract,
    offset: usize,
    text: &str,
) -> Result<(), Diagnostic> {
    if !state.saved_stack.is_empty() {
        return Err(Diagnostic::at_insn(
            DiagCode::UnbalancedStack,
            offset,
            text,
            format!(
                "function returns with {} unpopped register(s) still on saved_stack: {:?}",
                state.saved_stack.len(),
                state.saved_stack
            ),
            Some("empty saved_stack at `ret`".into()),
            Some(format!("{:?}", state.saved_stack)),
            Some("pop every prologue-pushed callee-saved register in reverse order before `ret`"),
        ));
    }

    if !state.saved_xmm_slots.is_empty() {
        return Err(Diagnostic::at_insn(
            DiagCode::UnbalancedStack,
            offset,
            text,
            format!(
                "function returns with unreleased XMM stack frame ({} bytes)",
                state.saved_xmm_slots.len() * 16
            ),
            Some("empty saved_xmm_slots at `ret`".into()),
            Some(format!("{:?}", state.saved_xmm_slots)),
            Some("restore all saved xmm6..=xmm15 and release the frame with `add rsp` before `ret`"),
        ));
    }

    for &kv in contract.abi.callee_saved_vec() {
        if !state.xmm_pristine[kv as usize] {
            return Err(Diagnostic::at_insn(
                DiagCode::CalleeSavedClobber,
                offset,
                text,
                format!(
                    "callee-saved xmm{kv} (under {} ABI) was clobbered without restoration",
                    contract.abi
                ),
                Some(format!("restored xmm{kv}")),
                Some(format!("clobbered xmm{kv}")),
                Some("restore every saved xmm6..=xmm15 from the stack frame before `ret`"),
            ));
        }
    }

    let sp_reg = contract.abi.stack_reg();
    if *state.get(sp_reg) != AbsVal::Initial(sp_reg) {
        return Err(Diagnostic::at_insn(
            DiagCode::StackMutationForbidden,
            offset,
            text,
            format!("{sp_reg} is not restored at `ret`"),
            Some(format!("Initial({sp_reg})")),
            Some(format!("{:?}", state.get(sp_reg))),
            None,
        ));
    }

    for &cs in contract.abi.callee_saved() {
        if *state.get(cs) != AbsVal::Initial(cs) {
            return Err(Diagnostic::at_insn(
                DiagCode::CalleeSavedClobber,
                offset,
                text,
                format!(
                    "callee-saved register {cs} (under {} ABI) was clobbered without restoration",
                    contract.abi
                ),
                Some(format!("Initial({cs})")),
                Some(format!("{:?}", state.get(cs))),
                Some("use volatile scratch registers (rax, r10, r11, or ABI arg regs) instead of callee-saved registers"),
            ));
        }
    }

    match contract.returns {
        ReturnDecl::Void => Ok(()),
        ReturnDecl::Scalar { .. } => {
            let ret_reg = contract.abi.return_reg();
            match state.get(ret_reg) {
                AbsVal::Scalar(_) => Ok(()),
                other => Err(Diagnostic::at_insn(
                    DiagCode::InvalidReturnValue,
                    offset,
                    text,
                    format!(
                        "return register {ret_reg} must hold an initialized Scalar at `ret`, found {other:?}"
                    ),
                    Some(format!("initialized Scalar in {ret_reg}")),
                    Some(format!("{other:?}")),
                    Some("write the return value into the ABI return register before `ret`"),
                )),
            }
        }
        ReturnDecl::Float32 => {
            if state.vec_init[0] {
                Ok(())
            } else {
                Err(Diagnostic::at_insn(
                    DiagCode::InvalidReturnValue,
                    offset,
                    text,
                    "Float32 return register xmm0/s0 is uninitialized at `ret`",
                    Some("initialized Float32 in xmm0/s0".into()),
                    Some("Uninit".into()),
                    Some("compute/reduce the f32 return value into xmm0/s0 before `ret`"),
                ))
            }
        }
    }
}

struct LoopContext {
    header_offset: usize,
    loop_vars: BTreeMap<Gpr, SymAtom>,
}

/// Recorded inter-header transition used to prove lexicographic termination across nested loops.
struct HeaderEdge {
    src_hdr: usize,
    dst_hdr: usize,
    is_back_edge: bool,
    offset: usize,
    text: String,
    /// Outer headers `h <= src_hdr` whose variant was proven non-increasing along this edge.
    non_inc_for: BTreeSet<usize>,
}

fn record_header_edge(
    edges: &mut BTreeMap<(usize, usize, bool), HeaderEdge>,
    state: &AbstractState,
    ctx: &LoopContext,
    dst_hdr: usize,
    is_back_edge: bool,
    offset: usize,
    text: &str,
    contract: &Contract,
    proof_map: &ProofMap,
) {
    let mut non_inc_for = BTreeSet::new();
    for (&h_out, inv_out) in &proof_map.loop_invariants {
        if h_out <= ctx.header_offset {
            if let Some(v_out) = &inv_out.variant {
                if state
                    .check_variant_non_increasing(v_out, &ctx.loop_vars, contract, offset, text)
                    .is_ok()
                {
                    non_inc_for.insert(h_out);
                }
            }
        }
    }
    let key = (ctx.header_offset, dst_hdr, is_back_edge);
    if let Some(existing) = edges.get_mut(&key) {
        // Sound meet: an edge preserves `h_out` non-increasing iff ALL paths along this edge do!
        existing.non_inc_for.retain(|h| non_inc_for.contains(h));
    } else {
        edges.insert(
            key,
            HeaderEdge {
                src_hdr: ctx.header_offset,
                dst_hdr,
                is_back_edge,
                offset,
                text: text.to_string(),
                non_inc_for,
            },
        );
    }
}

fn explore_from(
    program: &DecodedProgram,
    contract: &Contract,
    sym_count: usize,
    proof_map: &ProofMap,
    start_offset: usize,
    start_state: AbstractState,
    loop_ctx: Option<&LoopContext>,
    header_edges: &mut BTreeMap<(usize, usize, bool), HeaderEdge>,
    total_steps: &mut usize,
    total_fact_work: &mut usize,
    collect_ret_states: &mut Option<Vec<AbstractState>>,
) -> Result<(), Diagnostic> {
    let mut worklist: Vec<(usize, AbstractState, bool)> = vec![(start_offset, start_state, true)];
    let mut steps = 0usize;

    while let Some((cur_off, mut state, is_start)) = worklist.pop() {
        steps += 1;
        *total_steps += 1;
        if steps > MAX_EXPLORED_STEPS
            || *total_steps > MAX_TOTAL_EXPLORED_STEPS
            || *total_fact_work > MAX_TOTAL_FACT_WORK
            || worklist.len() > MAX_WORKLIST_STATES
        {
            return Err(Diagnostic::simple(
                DiagCode::PathBudgetExceeded,
                format!(
                    "verifier path exploration exceeded budget (header={steps}/{MAX_EXPLORED_STEPS}, total={total_steps}/{MAX_TOTAL_EXPLORED_STEPS}, fact_work={total_fact_work}/{MAX_TOTAL_FACT_WORK}, worklist={}/{MAX_WORKLIST_STATES})",
                    worklist.len()
                ),
                Some("simplify branching or add intermediate cutpoint invariants"),
            ));
        }

        if !is_start {
            if let Some(target_inv) = proof_map.loop_invariants.get(&cur_off) {
                let target_text = program
                    .offset_to_idx
                    .get(&cur_off)
                    .map(|&i| program.insns[i].text.as_str())
                    .unwrap_or("<header>");
                state.check_subsumes(
                    target_inv,
                    contract,
                    DiagCode::InvariantEntryNotSatisfied,
                    cur_off,
                    target_text,
                )?;
                if let Some(ctx) = loop_ctx {
                    record_header_edge(
                        header_edges,
                        &state,
                        ctx,
                        cur_off,
                        false,
                        cur_off,
                        target_text,
                        contract,
                        proof_map,
                    );
                }
                continue;
            }
        }

        let Some(&idx) = program.offset_to_idx.get(&cur_off) else {
            return Err(Diagnostic::simple(
                DiagCode::MissingTerminator,
                format!("control flow fell off end of function at offset 0x{cur_off:x}"),
                Some("ensure every execution path ends with `ret` or a valid jump"),
            ));
        };
        let di = &program.insns[idx];

        match di.op {
            SafeOp::Ret => {
                check_ret(&state, contract, di.offset, &di.text)?;
                if let Some(ref mut out) = collect_ret_states {
                    if out.len() < MAX_COLLECTED_RET_STATES {
                        out.push(state);
                    }
                }
            }
            SafeOp::Jmp { target } => {
                handle_branch_edge(
                    &state,
                    di,
                    target,
                    contract,
                    proof_map,
                    loop_ctx,
                    header_edges,
                    &mut worklist,
                )?;
            }
            SafeOp::Jcc { cond, target } => {
                let clone_cost = state.facts.bounds_len().saturating_add(1);
                let pre_steps = state.facts.closure_steps();
                let mut taken_state = state.clone();
                let taken_ok = arith::refine_cmp_branch(&mut taken_state, cond);
                *total_fact_work = total_fact_work
                    .saturating_add(clone_cost)
                    .saturating_add(taken_state.facts.closure_steps().saturating_sub(pre_steps));
                if taken_ok {
                    handle_branch_edge(
                        &taken_state,
                        di,
                        target,
                        contract,
                        proof_map,
                        loop_ctx,
                        header_edges,
                        &mut worklist,
                    )?;
                }
                let mut fall_state = state;
                let fall_ok = arith::refine_cmp_branch(&mut fall_state, arith::invert_cond(cond));
                *total_fact_work = total_fact_work
                    .saturating_add(fall_state.facts.closure_steps().saturating_sub(pre_steps));
                if fall_ok {
                    if di.next_offset >= program.code_len {
                        return Err(Diagnostic::at_insn(
                            DiagCode::MissingTerminator,
                            di.offset,
                            &di.text,
                            "conditional branch fallthrough exits the end of the function without `ret`",
                            Some("instruction following jcc".into()),
                            Some("end of buffer".into()),
                            Some("add `ret` or an unconditional jump after the conditional branch"),
                        ));
                    }
                    worklist.push((di.next_offset, fall_state, false));
                }
            }
            SafeOp::Cbz {
                reg,
                is_nz,
                width,
                target,
            } => {
                let _ = arith::require_scalar(&state, reg, di.offset, &di.text)?;
                let clone_cost = state.facts.bounds_len().saturating_add(1);
                let pre_steps = state.facts.closure_steps();
                let mut taken_state = state.clone();
                let taken_ok = arith::refine_reg_zero(&mut taken_state, reg, !is_nz, width);
                *total_fact_work = total_fact_work
                    .saturating_add(clone_cost)
                    .saturating_add(taken_state.facts.closure_steps().saturating_sub(pre_steps));
                if taken_ok {
                    handle_branch_edge(
                        &taken_state,
                        di,
                        target,
                        contract,
                        proof_map,
                        loop_ctx,
                        header_edges,
                        &mut worklist,
                    )?;
                }
                let mut fall_state = state;
                let fall_ok = arith::refine_reg_zero(&mut fall_state, reg, is_nz, width);
                *total_fact_work = total_fact_work
                    .saturating_add(fall_state.facts.closure_steps().saturating_sub(pre_steps));
                if fall_ok {
                    if di.next_offset >= program.code_len {
                        return Err(Diagnostic::at_insn(
                            DiagCode::MissingTerminator,
                            di.offset,
                            &di.text,
                            "cbz/cbnz fallthrough exits the end of the function without `ret`",
                            Some("instruction following cbz/cbnz".into()),
                            Some("end of buffer".into()),
                            Some("add `ret` or an unconditional branch after cbz/cbnz"),
                        ));
                    }
                    worklist.push((di.next_offset, fall_state, false));
                }
            }
            _ => {
                let pre_steps = state.facts.closure_steps();
                step::step_non_branch(&mut state, di, contract, sym_count)?;
                *total_fact_work = total_fact_work
                    .saturating_add(state.facts.closure_steps().saturating_sub(pre_steps));
                if di.next_offset >= program.code_len {
                    return Err(Diagnostic::at_insn(
                        DiagCode::MissingTerminator,
                        di.offset,
                        &di.text,
                        "execution falls off end of function without `ret`",
                        Some("`ret` or `jmp`".into()),
                        Some(di.text.clone()),
                        Some("terminate every control-flow path with `ret`"),
                    ));
                }
                worklist.push((di.next_offset, state, false));
            }
        }
    }

    Ok(())
}

fn handle_branch_edge(
    state: &AbstractState,
    di: &DecodedInsn,
    target: usize,
    contract: &Contract,
    proof_map: &ProofMap,
    loop_ctx: Option<&LoopContext>,
    header_edges: &mut BTreeMap<(usize, usize, bool), HeaderEdge>,
    worklist: &mut Vec<(usize, AbstractState, bool)>,
) -> Result<(), Diagnostic> {
    if target <= di.offset {
        let target_inv = proof_map
            .loop_invariants
            .get(&target)
            .expect("decode_and_check_cfi verified LoopInvariant exists");
        state.check_subsumes(
            target_inv,
            contract,
            DiagCode::InvariantNotPreserved,
            di.offset,
            &di.text,
        )?;
        if let Some(ctx) = loop_ctx {
            if let Some(variant) = &target_inv.variant {
                if ctx.header_offset == target || target < ctx.header_offset {
                    state.check_variant_decreases(
                        variant,
                        &ctx.loop_vars,
                        contract,
                        di.offset,
                        &di.text,
                    )?;
                } else {
                    return Err(Diagnostic::at_insn(
                        DiagCode::VariantNotDecreasing,
                        di.offset,
                        &di.text,
                        "irreducible back-edge jumping to a later loop header is not supported",
                        None,
                        None,
                        Some("structure nested loops so outer headers precede inner headers"),
                    ));
                }
            }
            record_header_edge(
                header_edges,
                state,
                ctx,
                target,
                true,
                di.offset,
                &di.text,
                contract,
                proof_map,
            );
        } else {
            return Err(Diagnostic::at_insn(
                DiagCode::InvariantNotPreserved,
                di.offset,
                &di.text,
                "unexpected back-edge outside loop inductive context",
                None,
                None,
                None,
            ));
        }
        Ok(())
    } else if let Some(target_inv) = proof_map.loop_invariants.get(&target) {
        state.check_subsumes(
            target_inv,
            contract,
            DiagCode::InvariantEntryNotSatisfied,
            di.offset,
            &di.text,
        )?;
        if let Some(ctx) = loop_ctx {
            record_header_edge(
                header_edges,
                state,
                ctx,
                target,
                false,
                di.offset,
                &di.text,
                contract,
                proof_map,
            );
        }
        Ok(())
    } else {
        worklist.push((target, state.clone(), false));
        Ok(())
    }
}

/// Fail-closed CFG reachability proof: every non-temporal streaming store (`vmovntdq`/`vmovntps`)
/// must execute an `sfence` along every static path before returning (`ret`), guaranteeing weakly-ordered
/// write-combining stores are globally visible before the host resumes reading/publishing the output buffer.
fn check_nt_store_fencing(program: &DecodedProgram) -> Result<(), Diagnostic> {
    let mut nt_starts = Vec::new();
    for (idx, di) in program.insns.iter().enumerate() {
        if matches!(di.op, SafeOp::VecStore { is_non_temporal: true, .. }) {
            nt_starts.push(idx);
        }
    }
    if nt_starts.is_empty() {
        return Ok(());
    }
    let mut visited = vec![false; program.insns.len()];
    let mut stack = Vec::new();
    for start in nt_starts {
        let next_off = program.insns[start].next_offset;
        if let Some(&ni) = program.offset_to_idx.get(&next_off) {
            if !visited[ni] {
                visited[ni] = true;
                stack.push(ni);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        let di = &program.insns[idx];
        match di.op {
            SafeOp::Sfence => continue,
            SafeOp::Ret => {
                return Err(Diagnostic::at_insn(
                    DiagCode::ForbiddenInsn,
                    di.offset,
                    &di.text,
                    "non-temporal streaming store (`vmovntdq`/`vmovntps`) can reach `ret` without an intervening `sfence`",
                    Some("`sfence` executed on every path between `vmovnt*` and `ret`".into()),
                    Some("`ret` reached with pending weakly-ordered streaming stores".into()),
                    Some("emit `sfence` before `vzeroupper`/`ret` whenever using `vmovntdq` or `vmovntps`"),
                ));
            }
            SafeOp::Jmp { target } => {
                if let Some(&ti) = program.offset_to_idx.get(&target) {
                    if !visited[ti] {
                        visited[ti] = true;
                        stack.push(ti);
                    }
                }
            }
            SafeOp::Jcc { target, .. } | SafeOp::Cbz { target, .. } => {
                if let Some(&ti) = program.offset_to_idx.get(&target) {
                    if !visited[ti] {
                        visited[ti] = true;
                        stack.push(ti);
                    }
                }
                if let Some(&ni) = program.offset_to_idx.get(&di.next_offset) {
                    if !visited[ni] {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
            _ => {
                if let Some(&ni) = program.offset_to_idx.get(&di.next_offset) {
                    if !visited[ni] {
                        visited[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compute instruction byte offsets statically reachable along CFG edges from entry offset `0`.
/// Prevents untrusted bundles from amplifying verifier work by declaring unreachable loop headers.
fn static_reachable_offsets(program: &DecodedProgram) -> BTreeSet<usize> {
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    if program.offset_to_idx.contains_key(&0) {
        visited.insert(0usize);
        stack.push(0usize);
    }
    while let Some(off) = stack.pop() {
        let Some(&idx) = program.offset_to_idx.get(&off) else {
            continue;
        };
        let di = &program.insns[idx];
        match di.op {
            SafeOp::Ret => {}
            SafeOp::Jmp { target } => {
                if program.offset_to_idx.contains_key(&target) && visited.insert(target) {
                    stack.push(target);
                }
            }
            SafeOp::Jcc { target, .. } | SafeOp::Cbz { target, .. } => {
                if program.offset_to_idx.contains_key(&target) && visited.insert(target) {
                    stack.push(target);
                }
                if program.offset_to_idx.contains_key(&di.next_offset) && visited.insert(di.next_offset) {
                    stack.push(di.next_offset);
                }
            }
            _ => {
                if program.offset_to_idx.contains_key(&di.next_offset) && visited.insert(di.next_offset) {
                    stack.push(di.next_offset);
                }
            }
        }
    }
    visited
}

pub fn verify_program(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
    collect_ret_states: &mut Option<Vec<AbstractState>>,
) -> Result<VerificationCertificate, Diagnostic> {
    contract.validate()?;
    if proof_map.loop_invariants.len() > MAX_LOOP_INVARIANTS {
        return Err(Diagnostic::simple(
            DiagCode::InvalidLoopInvariant,
            format!(
                "proof_map declares {} loop invariants, exceeding limit of {MAX_LOOP_INVARIANTS}",
                proof_map.loop_invariants.len()
            ),
            Some("reduce the number of loop headers in the kernel"),
        ));
    }
    let program = crate::decode::decode_and_check_cfi(code, contract, proof_map)?;
    let reachable_offsets = static_reachable_offsets(&program);
    let sym_count = contract.scalar_sym_table().len();

    let mut next_var_id = 1u32;
    let mut total_fact_work = 0usize;
    let mut seeded_headers = Vec::with_capacity(proof_map.loop_invariants.len());
    for (&hdr_off, inv) in &proof_map.loop_invariants {
        // Pre-validate every LoopInvariant's structural & DoS caps BEFORE entry exploration runs `check_subsumes`.
        let (seed_state, loop_vars) =
            AbstractState::from_loop_invariant(inv, contract, &mut next_var_id)?;
        total_fact_work = total_fact_work.saturating_add(seed_state.facts.closure_steps());
        if total_fact_work > MAX_TOTAL_FACT_WORK {
            return Err(Diagnostic::simple(
                DiagCode::PathBudgetExceeded,
                format!(
                    "loop invariant fact-closure work ({total_fact_work}) exceeded budget ({MAX_TOTAL_FACT_WORK})"
                ),
                Some("reduce the number or density of loop invariant relational facts"),
            ));
        }
        seeded_headers.push((hdr_off, inv, seed_state, loop_vars));
    }

    let entry_state = AbstractState::from_contract(contract);
    let mut header_edges: BTreeMap<(usize, usize, bool), HeaderEdge> = BTreeMap::new();
    let mut total_steps = 0usize;

    if let Some(inv0) = proof_map.loop_invariants.get(&0) {
        let txt0 = &program.insns[0].text;
        entry_state.check_subsumes(
            inv0,
            contract,
            DiagCode::InvariantEntryNotSatisfied,
            0,
            txt0,
        )?;
    } else {
        explore_from(
            &program,
            contract,
            sym_count,
            proof_map,
            0,
            entry_state,
            None,
            &mut header_edges,
            &mut total_steps,
            &mut total_fact_work,
            collect_ret_states,
        )?;
    }

    let mut all_loops_have_variants = true;
    let mut verified_headers = BTreeSet::new();

    for (hdr_off, inv, seed_state, loop_vars) in seeded_headers {
        verified_headers.insert(hdr_off);
        if inv.variant.is_none() && program.back_edge_targets.contains(&hdr_off) {
            all_loops_have_variants = false;
        }
        if !reachable_offsets.contains(&hdr_off) {
            // Statically unreachable loop headers cannot execute at runtime; skip exploring their
            // body so crafted dead headers cannot multiply verifier CPU time.
            continue;
        }
        let ctx = LoopContext {
            header_offset: hdr_off,
            loop_vars,
        };
        explore_from(
            &program,
            contract,
            sym_count,
            proof_map,
            hdr_off,
            seed_state,
            Some(&ctx),
            &mut header_edges,
            &mut total_steps,
            &mut total_fact_work,
            collect_ret_states,
        )?;
    }

    // Build deduplicated forward/backward adjacency lists once to prevent cubic SCC BFS (AUD-11).
    let mut fwd_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut bwd_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for e in header_edges.values() {
        fwd_adj.entry(e.src_hdr).or_default().push(e.dst_hdr);
        bwd_adj.entry(e.dst_hdr).or_default().push(e.src_hdr);
    }

    // Prove lexicographic termination across nested loops: for every outer header `h_out`
    // targeted by a back-edge from an inner header `src > h_out`, every header strictly inside
    // `h_out`'s cycle SCC must preserve `h_out`'s variant non-increasing along all internal edges.
    for (&h_out, inv_out) in &proof_map.loop_invariants {
        let has_nested_back = header_edges
            .values()
            .any(|e| e.is_back_edge && e.dst_hdr == h_out && e.src_hdr > h_out);
        if !has_nested_back {
            continue;
        }
        if inv_out.variant.is_none() {
            all_loops_have_variants = false;
            continue;
        }
        // Forward reachable from h_out staying strictly > h_out
        let mut fwd = BTreeSet::new();
        let mut q = vec![h_out];
        while let Some(u) = q.pop() {
            if let Some(nbrs) = fwd_adj.get(&u) {
                for &dst in nbrs {
                    if dst > h_out && fwd.insert(dst) {
                        q.push(dst);
                    }
                }
            }
        }
        // Backward reachable to h_out staying strictly > h_out
        let mut bwd = BTreeSet::new();
        let mut rq = vec![h_out];
        while let Some(v) = rq.pop() {
            if let Some(preds) = bwd_adj.get(&v) {
                for &src in preds {
                    if src > h_out && bwd.insert(src) {
                        rq.push(src);
                    }
                }
            }
        }
        let inner_scc: BTreeSet<usize> = fwd.intersection(&bwd).copied().collect();
        for e in header_edges.values() {
            let src_in_cycle = e.src_hdr == h_out || inner_scc.contains(&e.src_hdr);
            if src_in_cycle && inner_scc.contains(&e.dst_hdr) && !e.non_inc_for.contains(&h_out) {
                return Err(Diagnostic::at_insn(
                    DiagCode::VariantNotDecreasing,
                    e.offset,
                    &e.text,
                    format!(
                        "nested loop edge 0x{:x} -> 0x{:x} did not preserve outer loop 0x{:x} variant non-increasing",
                        e.src_hdr, e.dst_hdr, h_out
                    ),
                    Some("outer loop counter preserved unchanged (or advancing) across inner loop".into()),
                    None,
                    Some("keep the outer loop counter unmodified in the inner loop `@inv reg` and body"),
                ));
            }
        }
    }

    // Prove every non-temporal store (`vmovnt*`) is fenced by `sfence` before any `ret`.
    check_nt_store_fencing(&program)?;

    let termination = if program.back_edge_targets.is_empty() || all_loops_have_variants {
        TerminationStatus::Proven
    } else {
        TerminationStatus::Unproven
    };

    Ok(VerificationCertificate {
        cache_key: composite_cache_key(code, contract, proof_map),
        code_sha256: sha256_bytes(code),
        contract_sha256: sha256_json(contract),
        proof_sha256: sha256_json(proof_map),
        policy_version: POLICY_VERSION.to_string(),
        arch: contract.arch(),
        abi: contract.abi,
        required_features: contract.required_features.clone(),
        instruction_count: program.insns.len(),
        code_bytes: code.len(),
        loop_count: program.back_edge_targets.len(),
        safety: SafetyStatus::Proven,
        termination,
        equivalence: EquivalenceStatus::Unchecked,
    })
}
