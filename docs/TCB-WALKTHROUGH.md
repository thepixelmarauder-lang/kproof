# Guided Walkthrough of the `kproof` Verification TCB (`kproof-policy-v0.15.0`)

This walkthrough lets an engineer or independent auditor inspect the entire locked Static Verification TCB (`#![forbid(unsafe_code)]`, **13 files, 13,575 LOC**, zero C FFI, zero SMT solvers) in one sitting.

**Frozen TCB SHA-256** (LF-normalized over `crates/kproof-spec/src/lib.rs` + `crates/kproof-verify/src/**/*.rs`):
`8484e67cda7709780ad317a99485cbc7d8cd4df527f70fd541b76eb4ae02ccc7`

---

## 1. File Map (Start Here)

| Order | File | LOC | Role in the Proof |
| :---: | :--- | ---: | :--- |
| 1 | `crates/kproof-spec/src/lib.rs` | 1,877 | Contract schema, `Arch`/`Abi`/`CpuFeature`, strict map-only JSON `Deserialize`, `Contract::validate()`, structural DoS caps, `DiagCode::owner()`, SHA-256 certificate hashing. |
| 2 | `crates/kproof-verify/src/lib.rs` | 587 | Top-level `verify(code, contract, proof_map)` entry point, `.rodata` boundary split, CFG orchestration, and `VerificationCertificate` assembly. |
| 3 | `crates/kproof-verify/src/decode/mod.rs` | 237 | Arch-agnostic `SafeOp` micro-IR and `DecodedProgram` (`code_end`, instruction offset table). |
| 4 | `crates/kproof-verify/src/decode/x86_64/mod.rs` | 849 | Dual Intel + AMD `iced-x86 = "=1.22.0"` linear decoder, global prefix/encoding bans (`0x66`, `0x67`, LOCK/REP/segment, EVEX `{er}`/`{sae}`), canonical `ret`/`jmp`/`jcc`/`vzeroupper`, and `HARD-01` automatic `CpuidFeature` cross-check. |
| 5 | `crates/kproof-verify/src/decode/x86_64/scalar.rs` | 703 | Allowlisted x86-64 GPR, stack frame (`push`/`pop`, Win64 `sub/add rsp, 16*N`), branch, `cmov`, and `prefetch` lowering to `SafeOp`. |
| 6 | `crates/kproof-verify/src/decode/x86_64/simd.rs` | 1,996 | Allowlisted x86-64 SSE2/AVX2/FMA/F16C/AVX-512F/BW/DQ/VL/opmask/NT-store/`sfence` lowering to `SafeOp`. |
| 7 | `crates/kproof-verify/src/decode/aarch64/mod.rs` | 2,028 | Pure-Rust zero-dependency fixed-32-bit AArch64 decoder (gated behind Cargo feature `aarch64`): scalar, NEON/FP/FP16, PC-relative `.rodata`, AAPCS64 `x18`/`x30`/`x19..28`/`d8..15` enforcement. |
| 8 | `crates/kproof-verify/src/domain/mod.rs` | 7 | Abstract-domain module exports (`facts`, `state`). |
| 9 | `crates/kproof-verify/src/domain/facts.rs` | 432 | Transactional relational `FactStore` (`atom_min`, `atom_max`, `a + c <= b` difference constraints, closure work budget, rollback on empty pre-image). |
| 10 | `crates/kproof-verify/src/domain/state.rs` | 1,949 | `AbstractState` (`AbsVal`, `SymScalar`, `SymPtr`, `vec_init`, `mask_init`, `xmm_pristine`, `saved_stack`, `saved_xmm_slots`, `pending_nt_store`), `from_contract`, `from_loop_invariant`, and `check_subsumes`. |
| 11 | `crates/kproof-verify/src/check/arith.rs` | 736 | Bitvector-sound 64-bit / 32-bit abstract transfer arithmetic (`scalar_add_imm`, `scalar_sub_imm`, `scalar_binop`, `scalar_shl`, `scalar_shr`, `align_mult` propagation) — **formally checked by 6 Kani CBMC harnesses**. |
| 12 | `crates/kproof-verify/src/check/step.rs` | 1,369 | Per-`SafeOp` abstract transition, flag generation/killing, `refine_cmp_branch`, memory provenance/bounds/alignment/NT-store checks, and `ret` ABI/stack/`sfence` checks. |
| 13 | `crates/kproof-verify/src/check/mod.rs` | 805 | Bounded worklist CFG explorer (`MAX_TOTAL_EXPLORED_STEPS = 100_000`, `MAX_TOTAL_FACT_WORK = 250_000`), unreachable loop-header pre-validation, and depth-2 lexicographic termination checker. |

---

## 2. How Verification Flows End-to-End

```text
verify(code, contract, proof_map)
  1. contract.validate()          [kproof-spec/src/lib.rs]
       └─ ASCII IDs, non-overlapping ContextStruct fields, 64-bit len_params,
          no orphan regions, arch-matching features, DoS caps (<=128 regions/fields)
  2. decode_program(code, ...)    [decode/x86_64/ or decode/aarch64/]
       └─ Linearly decodes [0..code_end) into Vec<DecodedInsn { offset, len, op }>
       └─ Rejects ANY invalid byte, forbidden prefix, indirect branch, or undeclared CPUID bit
       └─ Verifies every branch target == a valid instruction start < code_end (CFI)
  3. explore_and_verify(...)      [check/mod.rs]
       ├─ Build entry AbstractState from contract ABI + param bounds
       ├─ Pre-validate every declared LoopInvariant (even unreachable headers!)
       ├─ Worklist forward execution (bounded by MAX_TOTAL_EXPLORED_STEPS & MAX_TOTAL_FACT_WORK):
       │    ├─ Normal insn: step_op(state, op)  [check/step.rs + check/arith.rs]
       │    ├─ Branch insn: refine_cmp_branch() splits FactStore into taken/fallthrough edges
       │    ├─ Back-edge (dst <= src):
       │    │    ├─ Must target a declared LoopInvariant in proof_map
       │    │    ├─ check_subsumes(state, inv_state) proves inductive preservation
       │    │    └─ Record header edge for termination check
       │    └─ Ret insn:
       │         ├─ All ABI callee-saved GPRs & XMM/FP regs hold Initial(r)
       │         ├─ saved_stack empty, saved_xmm_slots == 0
       │         ├─ !pending_nt_store (mandatory sfence reached on every NT path)
       │         └─ Return register initialized (if non-void)
       └─ Lexicographic termination check on every loop SCC back-edge:
            └─ Declared nonnegative LoopVariant strictly decreases on every back-edge
  4. Mint VerificationCertificate (code/contract/proof/policy SHA-256 + TerminationStatus)
```

---

## 3. Critical Soundness Surfaces to Focus On During Audit

If you have 30 minutes to try to break `kproof-verify`, hit these five places first:

### A. `FactStore` Transactional Integrity (`domain/facts.rs`)
- **What it proves:** Relational inequalities `a + c <= b` and per-atom unsigned intervals `[min, max]` without calling an SMT solver.
- **What to audit:**
  - `set_atom_bounds` and `add_le` MUST roll back atomically (never leaving partial/contradictory facts in a live state) whenever an empty interval `min > max` or negative cycle is detected.
  - Derived transitive edges obey `MAX_FACT_CLOSURE_WORK` per call and `MAX_TOTAL_FACT_WORK = 250_000` globally so crafted `cmp` chains fail closed with `PathBudgetExceeded` instead of OOM/CPU DoS.
  - `try_tightened_scalar` propagates bottom cleanly without wrapping `i128`/`u64` bounds.

### B. Bitvector Transfer Functions (`check/arith.rs`)
- **What it proves:** Sound over-approximation of `add`, `sub`, `shl`, `shr`, `and`, `or`, `xor`, `imul`, 32-bit zero-extension, and alignment divisors (`align_mult`) over exact 64-bit wraparound arithmetic.
- **What to audit:**
  - Any wraparound across `u64::MAX` or `u32::MAX` MUST widen intervals safely (or drop symbolic `atom + delta` affinity when overflow is possible).
  - Checked formally by 6 in-crate Kani CBMC proofs in `crates/kproof-verify/src/check/arith.rs` (`cargo kani -p kproof-verify --lib`), 5 real-TCB `-Z stubbing` variant/domain proofs in `crates/kproof-verify/tests/kani_v2_domain_proofs.rs`, 75 Z3 SMT obligations in `tools/z3_domain_smt.py`, `v2_path_probe_arith`, and `wave8_tcb_stress_and_oracle`.

### C. Subsumption & Loop Invariant Checking (`domain/state.rs: check_subsumes`)
- **What it proves:** Every live state reaching a loop header is implied by the declared `LoopInvariant`, so exploring the loop body starting from `from_loop_invariant` soundly covers all iterations.
- **What to audit:**
  - Pointer provenance (`region_idx`, `offset_bytes`), scalar intervals & symbolic relations, `vec_init` / `mask_init` / `xmm_pristine`, `saved_stack` exact order, `saved_xmm_slots`, AND `pending_nt_store` (if a loop body executes a non-temporal store without fencing before looping back, `pending_nt_store` must not be silently dropped!).
  - `flags` are cleared at loop headers so stale `RFLAGS` can never cross a loop join.

### D. Lexicographic Nested-Loop Termination (`check/mod.rs`)
- **What it proves:** Every back-edge strictly decreases a nonnegative well-founded measure `(v_outer, v_inner)`.
- **What to audit:**
  - Nested loops: an inner loop's back-edge may leave `v_outer` unchanged ONLY while `v_inner` strictly decreases; an outer back-edge MUST strictly decrease `v_outer` (even if `v_inner` resets!).
  - Irreducible multi-header SCCs: any cycle without a valid variant strictly decreasing across all cycle edges must be rejected (covered by `wave8_cfg_nested_3header_scc_multipath_and_irreducible_redteam`).

### E. Dual-Mode x86-64 & Pure-Rust AArch64 Decoders (`decode/x86_64/`, `decode/aarch64/`)
- **What it proves:** Real silicon decodes the exact same instruction boundaries, operands, and hardware feature requirements that `SafeOp` models.
- **What to audit:**
  - Every x86-64 instruction is checked under both Intel (`DecoderOptions::NONE`) and AMD (`DecoderOptions::AMD`) decoders for exact code and byte-length equality, AND independently cross-checked against `iced-x86`'s `insn.cpuid_features()`.
  - Every EVEX instruction requires `AVX-512F` (plus `VL` for 128/256-bit and `BW`/`DQ` per Intel SDM).
  - On AArch64, `x18` (platform register) and `x30` (LR) are never writable, `ret` accepts only canonical `0xD65F_03C0`, and `ldr q` PC-relative `.rodata` requires 16-byte alignment.

---

## 4. Verification Harnesses Covering the TCB

- `cargo test -p kproof-verify --test iced_crosscheck --release` — 381,000+ instruction form, read/write register, and EVEX gating checks against `iced-x86`.
- `cargo test -p kproof-verify --test wave8_tcb_stress_and_oracle --release` — prefix mutation matrix, 3-header SCC red-team, Win64 XMM/NT-store red-team, bitvector oracle, DoS probes.
- `cargo test -p kproof-exec --test domain_fuzz --release` — live hardware guard-page differential fuzzer.
- `cargo kani -p kproof-verify --lib` — 6 in-crate CBMC formal proofs over `check/arith.rs` (Linux/WSL2).
- `cargo kani -Z stubbing -Z unstable-options -p kproof-verify --tests --harness kani_v2_proves --cbmc-args --slice-formula --no-malloc-may-fail` — 5 real-TCB CBMC proofs covering `check_variant_decreases`, `check_variant_non_increasing`, and unstubbed `try_tightened_scalar`/`tightened_scalar` (Linux/WSL2).
- `python3 tools/z3_domain_smt.py` — 75/75 Z3 BV64/SMT formal obligations (`apply_range_update` × `set_atom_bounds`, V1–V6 variants, BitScan/sign-extension).
- `cargo test -p kproof-verify --test v2_path_probe_arith` & `cargo run --release -p kproof-verify --example v2_verdict_diff` + `tools/v2_verdict_diff.py` — unstubbed `check/arith.rs` → `FactStore` → `check_variant_*` end-to-end probe and Rust-vs-Z3 verdict differential.
- `kproof-qa negative-suite` & `kproof-qa check-soundness --iterations 5000` — 104 negative security tests (all 31 `DiagCode`s) + raw-byte chaos fuzzer.
- `bash scripts/test-arm64-qemu.sh` — cross-compiled AArch64 TCB + live `qemu-aarch64` W^X execution.
