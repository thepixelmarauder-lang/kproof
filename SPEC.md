# `kproof` Static Machine-Code Verification Specification (`kproof-policy-v0.15.0`)

This document specifies the exact contract model, x86-64 and AArch64 instruction policies, abstract domain, memory/CFI/ABI/termination proof rules, portable `.kbin` artifact verification rules, and W^X execution boundary enforced by **`kproof-verify`** (`kproof-policy-v0.15.0`).

---

## 1. Architecture: Static Verification TCB vs. Runtime Invocation Boundary

`kproof` separates its **Static Verification TCB** (proving machine-code safety against a contract) from its **Runtime Invocation Boundary** (enforcing caller preconditions before invoking verified code):

| Layer | Crates / Files | Responsibility & Safety Boundary |
| :--- | :--- | :--- |
| **Static Verification TCB** (`#![forbid(unsafe_code)]`, zero C FFI, zero SMT/LLVM solvers; pinned `iced-x86 = "=1.22.0"` + pure-Rust AArch64 decoder gated behind Cargo feature `aarch64`) | `crates/kproof-spec`, `crates/kproof-verify` (`decode/`, `domain/`, `check/`) | Contract schema (`POLICY_VERSION = "kproof-policy-v0.15.0"`, `Arch::X86_64` & `Arch::Aarch64`, strict map-only `Deserialize` rejecting unknown/duplicate/array JSON forms, `ErrorOwner` classification), strict `Contract::validate()` & `CandidateArtifact::validate()`, SHA-256 certificate hashing, arch-agnostic `SafeOp` micro-IR, fail-closed dual-mode (Intel + AMD, byte-length + exact-equality checked) `iced-x86` decoder quarantined in `decode/x86_64/`, pure-Rust fixed-32-bit AArch64 decoder in `decode/aarch64/` (feature `aarch64`), automatic `iced-x86::CpuidFeature` cross-check, CFI/ABI/stack/bounds/provenance/NT-store `sfence` abstract interpreter (backed by 13 Kani CBMC harnesses across `check/arith.rs` + `tests/`, 75 Z3 SMT obligations, and Rust-vs-Z3 verdict differential), global verifier fact-work DoS cap (`MAX_TOTAL_FACT_WORK = 250_000`), and depth-2 lexicographic termination checker. CI-frozen LF-normalized SHA-256 over `crates/kproof-spec/src/lib.rs` + `crates/kproof-verify/src/**/*.rs` (13 files, 13,575 LOC): `8484e67cda7709780ad317a99485cbc7d8cd4df527f70fd541b76eb4ae02ccc7`. |
| **Runtime Invocation Boundary** (trusted for caller precondition enforcement & W^X lifecycle) | `crates/kproof-exec`, `crates/kproof-runtime`, `crates/kproof-ffi` (ABI v19), `python/kproof/_kproof_ext.c`, `python/kproof/` | W^X `RW -> RX` page transitions, single canonical Rust `KproofBufferDesc` + `KproofExecOpts` (`max_work_iters`, `KPROOF_EXEC_FLAG_STRICT_UNTRUSTED`) validation, `KPROOF_BUILD_ID` handshake, multi-core chunking & `FastPool`, and exact NumPy dtype/contiguity/writeability marshalling. A bug here can pass invalid arguments to verified code; it cannot weaken static machine-code verification. |
| **Untrusted Code Generators** (`#![forbid(unsafe_code)]` in `kproof-encode` and `kproof-lang`; `#![deny(unsafe_code)]` with localized `baselines` allow in `kproof-cli`) | `crates/kproof-encode`, `crates/kproof-lang`, `crates/kproof-cli`, `crates/kproof-qa`, `python/kproof/_lower.py`, external compilers/LLMs | Produce raw machine bytes & proof maps that are always independently checked from scratch by `kproof-verify` before any byte enters executable memory. |

---

## 2. Contract Validation & Structural DoS Caps (`kproof-spec`)

Before decoding begins, `Contract::validate()` and `kproof-verify` enforce fail-closed structural invariants:

1. **Identifier & Bounds Hygiene:** Valid ASCII identifier names (`[A-Za-z_][A-Za-z0-9_]*`, max 128 chars) on kernel, parameter, region, and `ContextStruct` field names; non-zero `max_bytes`; finite non-negative `FpPolicy::MaxRelErr`.
2. **DoS Capacity Limits (`kproof-policy-v0.15.0`):**
   - `MAX_CONTRACT_REGIONS = 128`
   - `MAX_CTX_FIELDS = 128`
   - `MAX_CTX_OFFSET_BYTES = 65_536` (64 KiB cap on `ContextStruct` field offsets)
   - `MAX_LOOP_INVARIANTS = 256`
   - `MAX_INVARIANT_FACTS = 128`
   - `MAX_REQUIRED_FEATURES = 24`
   - `MAX_SAFE_REGION_BYTES = 1 << 56` (64 PiB) bounds every provable memory region span to prevent 64-bit address wraparound.
   - Transitive `FactStore` closure steps are budgeted (`2,048` per call / `16,384` per state), `SymAtom::Temp` bounds are capped at `MAX_FACT_ATOMS = 512`, cumulative verifier fact-work is capped at `MAX_TOTAL_FACT_WORK = 250,000` (failing closed with `DiagCode::PathBudgetExceeded`), and statically unreachable loop headers are pre-validated without exploring dead bodies.
3. **Parameters & Regions:**
   - Every declared `RegionDecl` must be bound by at least one `ParamKind::Ptr` parameter or `CtxFieldKind::Ptr` field (orphan regions are rejected).
   - Every `RegionDecl::len_param` must refer to a declared 64-bit scalar parameter (`bits == 64`).
   - All `required_features` and `LoopInvariant` registers must match `contract.arch()`.
   - Sub-64-bit scalar parameters must have `max_u64 <= (1 << bits) - 1`.
   - `ContextStruct` fields must have non-overlapping `[offset, offset + size)` spans within the struct's total byte size (`<= MAX_SAFE_REGION_BYTES` / safe offset ceiling).
   - `disjoint_from` pairs must refer to declared regions and are normalized symmetrically at runtime.
4. **Trailing `.rodata` Pool (`ProofMap::rodata_offset`):**
   - When `ProofMap::rodata_offset = Some(off)`, `1 <= off <= code.len()`, and `code_end = off` (otherwise `code_end = code.len()`). Bytes `[0..code_end)` are executable instructions; `[code_end..code.len())` are read-only constant data reachable solely through verified RIP-relative loads (`vbroadcastss`, `vbroadcastsd`, `vpbroadcastq`, `vmovsd`).
   - No control-flow target may fall at or past `code_end`.

---

## 3. Fail-Closed x86-64 Decoder & ISA Whitelist (`decode/x86_64/`)

`kproof-verify` decodes `[0..code_end)` strictly linearly via `iced-x86` (`bitness = 64`, `ip = 0`):

1. **Global Rejection Rules:**
   - Invalid instructions, `has_lock_prefix()`, `has_rep_prefix()`, `has_repne_prefix()`, segment overrides (`FS`, `GS`, `ES`, `CS`, `SS`, `DS`), any leading `0x67` address-size override prefix (globally rejected even on non-memory VEX/EVEX/scalar ops), EVEX embedded rounding (`{er}` / `{sae}`), rounding `imm8` without precision-exception suppression (`bit 3 = 0x08`, and `imm8 <= 0x0F` on `vround*`), zeroing-mask on comparison outputs, and any indirect branch/call (`call`, `jmp reg/mem`, `syscall`, `int`, `ud2`, `hlt`, `rdtsc`, etc.) are unconditionally rejected.
   - **Canonical Prefix & Control-Flow Encodings:**
     - `0x66` operand-size override prefix is allowed **only** on canonical 2-byte `66 90` NOP (without REX) and 16-bit memory stores (`MemSize::U16`).
     - VEX3 opmask instructions (`kandw/q`, `knotw/q`, `kmovw/q`, etc.) require canonical `VEX.B = 1` and `VEX.X = 1`; VEX scalar `*ss`/`*sd` XMM ops require `VEX.L = 0`.
     - `ret` must be exact 1-byte `Code::Retnq` (`0xC3`, rejecting `66 C3` 16-bit `Retnw`).
     - `jmp` must be canonical `Jmp_rel8_64` (2B) or `Jmp_rel32_64` (5B) with `OpKind::NearBranch64`.
     - `jcc` must be canonical 2B or 6B `NearBranch64`.
     - `vzeroupper` must be exact 3-byte `[0xC5, 0xF8, 0x77]`.
2. **Instruction Classes Whitelisted:**
   - **Scalar GPR & Hints:** `nop`, `prefetcht0`/`prefetchnta` (requiring a verified `AbsVal::Ptr` region base with bounded lookahead displacement `-64 <= disp <= 4096`; `CtxPtr` and scalars rejected), `mov`, `movzx`, `movsx`, `movsxd`, `lea` (pure arithmetic), `add`, `sub`, `adc`, `sbb`, `imul`, `inc`, `dec`, `and`, `or`, `xor`, `shl`, `shr`, `sar`, `rol`, `ror`, `neg`, `not`, `bswap`, `cmp`, `test`, `cmovcc` (incl. `o`/`no`/`s`/`ns` + sound unsigned `cmp`+`cmov` upper-bound clamp), `jcc` (incl. canonical `jo`/`jno`), `popcnt`, `tzcnt` (`BMI1`), `lzcnt` (`LZCNT`), `blsr` (`BMI1`), bounded `push`/`pop` of pristine callee-saved GPRs, fixed-frame `sub rsp, 16*N` / `add rsp, 16*N` (Win64 XMM save frames).
   - **Scalar & Packed Float (`f32` / `f64` / `f16`):** `vmovss`, `vmovsd` (including RIP-relative `.rodata`), `vmovups`, `vmovupd`, `vbroadcastss`, `vbroadcastsd`, `vadd/vsub/vmul/vdiv/vmin/vmax/vsqrt{ps,pd,ss,sd}`, `vfmadd/vfmsub/vfnmadd/vfnmsub{231,213}{ps,pd}`, `vfmadd231ss`, `vfmadd231sd`, `vfmsub231sd`, `vfnmadd231sd`, `vcmp{ps,pd}`, `vblendvps`, `vblendvpd`, `vblendm{ps,pd}`, `vand/vandn/vor/vxor{ps,pd}`, `vcvtdq2ps`, `vcvtudq2ps`, `vcvttps2dq`, `vcvtps2pd`, `vcvtpd2ps`, `vcvtdq2pd`, `vcvtudq2pd`, `vcvttpd2dq`, `vcvtss2sd`, `vcvtsd2ss`, `vcvtph2ps`/`vcvtps2ph` (`F16C` / `AVX-512F+VL`), `vround{ps,pd,ss,sd}` (`AVX2`), `vrndscale{ps,pd,ss,sd}` (`AVX-512F+VL`), `vmovhlps`, `vmovshdup`, `vextractf128`, `vextractf32x8`, `vmovmskps`, `vmovmskpd`, `vrcp14ps`, `vrsqrt14ps` (EVEX AVX-512F), and VEX register-to-register `vrcpps` / `vrsqrtps` (`W128`/`W256`, AVX2).
   - **Integer & Byte SIMD (`u32` / `i32` / `u64` / `i64` / `u16` / `u8`) & Memory Fencing:** `vmovd`, `vmovq`, `vmovdqu`, `vmovdqu8`, `vmovdqu32`, `vmovdqu64`, `vpbroadcastb`, `vpbroadcastw`, `vpbroadcastd`, `vpbroadcastq`, `vpaddd/q/w`, `vpsubd/q/w`, `vpmulld`, `vpmuludq`, `vpmullw`, `vpabsb`, `vpsignb` (`AVX2`), `vpmin/max{sd,ud,sq,uq,ub}`, `vpsubusb`, `vpaddusb`, `vpand/vpandn/vpandd/q/vpandnd/q`, `vpor/vpord/vporq`, `vpxor/vpxord/vpxorq`, `vpslld/q/w`, `vpsrld/q/w`, `vpsraq/w`, `vpsrldq`, `vpshufb`, `vpshufd`, `vpermd`, `vpermq`, `vpackuswb`, `vpunpcklbw`/`hbw`, `valignd` (`AVX-512F+VL`), `vpalignr`, `vpmovzx{bw,bd,bq,wd,dq}`, `vpmovsx{bw,bd,wd,wq}`, `vpmovusdb`, `vpmovqd`, `vpcmpeqb/d/q`, `vpcmpgtd/q`, `vpcmp{d,ud,q,uq}`, `vpmovmskb`, `vextracti128`, `vextracti64x4`, `vinserti128`, `vinserti64x4`, `vpcompressd` / `vpcompressq` (`AVX-512F+VL` masked stream compaction), `vmovntdq` / `vmovntps` / `vmovntpd` (alignment-proven non-temporal streaming stores), and `sfence` (`Code::Sfence`, mandatory along every CFG path from any non-temporal store to `ret`).
   - **Opmasks (AVX-512):** `kmovw`, `kmovq`, `kandw/q`, `kandnw/q`, `korw/q`, `kxorw/q`, `knotw/q`, `vpmovm2b` (`AVX-512BW+VL`), `vpmovm2d`/`vpmovm2q` (`AVX-512DQ+VL`).
3. **Second-Layer Automatic Hardware CPUID Cross-Check (`HARD-01`):**
   - Every accepted instruction is independently checked against `iced-x86`'s official `insn.cpuid_features()` database. If the instruction requires any hardware feature not declared in `contract.required_features` (`SSE2`, `POPCNT`, `BMI1`, `LZCNT`, `F16C`, `AVX2`, `FMA`, `AVX-512F`, `AVX-512BW`, `AVX-512DQ`, `AVX-512VL`), verification fails closed with `MissingCpuFeature`.
   - **Every** EVEX-encoded instruction (`EncodingKind::EVEX`) unconditionally requires `AVX-512F` (zero exceptions in `v0.15.0`, verified by `iced_evex_avx512f_gating_matrix`) and `AVX-512VL` for 128/256-bit widths (ensuring forward compatibility with Intel AVX10-256), plus `AVX-512DQ`/`AVX-512BW` where specified by the Intel SDM.
   - Cross-vendor Intel vs. AMD64 decode check rejects ambiguous `0x66`-prefixed near-branch encodings (checking `insn.is_invalid()` first so invalid bytes always report `DecodeError`).
   - **Pure-Rust AArch64 Decoder & AAPCS64 Policy (`decode/aarch64/`, `Abi::Aapcs64`, Cargo feature `aarch64`):**
     - Zero external decoder crates; linearly decodes fixed 32-bit little-endian words over `[0..code_end)` (`code_end % 4 == 0`) into arch-agnostic `SafeOp`. Can be excluded at compile time via `--no-default-features` for minimal x86-64-only TCB builds.
     - Allows canonical leaf `ret` (`0xD65F_03C0` only; rejects `ret xN` for `N != 30`, `br`, `blr`, `bl`, `svc`, `brk`, `mrs`/`msr`, atomics), PC-relative `b`/`b.<cond>`/`cbz`/`cbnz`, 3-op scalar ALU/shifts (`lslv`/`lsrv`/`asrv`)/bitmask/`movz`/`movn`/`movk`/`mul`/`csel`/`clz`/`rev`, unsigned/unscaled/UXTX-indexed GPR & SIMD/FP loads/stores, PC-relative `.rodata` literal loads (`ldr s/d/q`, 16-byte aligned for `ldr q`), bounded `prfm`, `dmb`/`dsb`, NEON/FP baseline (`CpuFeature::Neon`), and feature-gated ARMv8.2+ `ArmFp16`.
     - Enforces AAPCS64 ABI preservation (`x18` platform reg & `x30` LR strictly non-writable; `x19..=x28` via balanced `str xK, [sp, #-16]!` / `ldr xK, [sp], #16`; `d8..=d15` via balanced 16-byte stack frame `sub/add sp, sp, #16*N`, max 8 slots).

---

## 4. Abstract Domain, Memory Safety & CFI (`domain/`, `check/`)

`kproof-verify` runs a deterministic forward abstract interpretation over the decoded CFG:

1. **Abstract State & Register Values (`AbstractState`, `AbsVal`):**
   - `AbsVal::Uninit` — uninitialized GPR (reading is rejected).
   - `AbsVal::Initial(Gpr)` — pristine callee-saved GPR value (also tracked on `AbstractState::saved_stack` when pushed).
   - `AbsVal::Scalar(SymScalar)` — tracks linear combinations `atom + delta` (with `atom` = contract parameter or fresh `Temp` atom) plus unsigned interval `[min, max]`, bit-width, and alignment divisor (`align_mult`).
   - `AbsVal::Ptr(SymPtr { region_idx, offset_bytes })` — strict pointer provenance tied to a single declared `RegionDecl`. Pointer arithmetic never forges provenance or crosses between regions.
   - `AbsVal::CtxPtr { param_idx }` — read-only pointer to a `ParamKind::ContextStruct` parameter.
   - `AbstractState` separately tracks `vec_init: [bool; 32]`, `mask_init: [bool; 8]`, `xmm_pristine: [bool; 32]`, `saved_stack`, and `saved_xmm_slots` (forbidding uninitialized vector/opmask reads and Win64 XMM clobbers).
2. **Relational Fact Store (`FactStore`):**
   - Maintains lower/upper bounds on atoms and relational `a + c <= b` / `a < b` inequalities refined on conditional branches (`cmp`/`test` + `jcc`).
   - Empty pre-images (`atom_min > atom_max` or overflowed subtraction) mark branches unreachable without mutating the store; derived transitive edges are capped at `512` to prevent CPU DoS.
   - Every flag-clobbering instruction (including `SubRspFrame`/`AddRspFrame`) calls `state.kill_flags()`.
3. **Memory Bounds & Alignment Proof:**
   - Every memory access of width `W` bytes (`1..=64`) at `Ptr { region, index, offset_bytes }` must prove:
     - Region permission (`ReadWrite` for stores; `.rodata` and `ReadOnly` regions are immutable).
     - `0 <= offset_bytes + index * scale` and `offset_bytes + index * scale + W <= region.len_param * region.elem_size` using the current `FactStore`.
     - For `vmovntdq`/`vmovntps`/`vmovntpd`: region `align_bytes >= W`, static divisibility of the byte offset by `W`, AND every CFG path from a non-temporal store to `ret` must execute `sfence`.
     - For indirect RO lookups: bitmask narrowing (`and idx, (pow2 - 1)`) or verified unsigned `cmp`+`cmov` clamping proving `idx < region.len_param` (hardware `vpgather*` is intentionally excluded from the TCB).
     - For `vpcompressd`/`vpcompressq`: monotonic write pointer `widx <= idx` preserved across iterations.
4. **Control-Flow Integrity (CFI):**
   - Every branch target must equal a decoded instruction offset strictly `< code_end`.
   - No path may fall off `code_end`; every reachable exit must be canonical `ret` (`0xC3`).

---

## 5. ABI Preservation & Loop Termination

1. **Dual-ABI Discipline (Win64 & SysV64):**
   - **Win64:** Preserves `rbx, rbp, rdi, rsi, r12..r15` and `xmm6..xmm15` across every `ret`. `xmm6..15` may only be clobbered after saving to a verified fixed `sub rsp, 16*N` frame and must be restored before `add rsp, 16*N` + `ret`.
   - **SysV64:** Preserves `rbx, rbp, r12..r15` across every `ret`.
   - Stack `push`/`pop` is capped at 8 distinct pristine callee-saved GPRs and must balance to depth `0` at every `ret`.
2. **Lexicographic Nested-Loop Termination (Depth 1 & Depth 2):**
   - Every back-edge `dst <= src` must target a declared `LoopInvariant` in `ProofMap`.
   - At the back-edge, the abstract state must subsume the declared `LoopInvariant` (register types, provenance, relational facts, saved stack/XMM state, initialized vector/mask registers).
   - Every loop declares a nonnegative `LoopVariant` expression (or pair `(outer, inner)` for nested loops) that is proven to **strictly decrease lexicographically** along every back-edge, guaranteeing finite termination (`TerminationStatus::Proven`). If a back-edge invariant omits `variant: None`, `kproof_verify::verify()` returns `Ok(cert)` with `TerminationStatus::Unproven`; executable loaders (`kproof_exec::VerifiedKernel::verify_and_load`, `kproof-ffi`, and `kproof-cli bindgen`) strictly refuse `Unproven` certificates before mapping W^X memory or generating wrappers.

---

## 6. Runtime Lifecycle, W^X & Portable `.kbin` Bundles

1. **W^X Memory (`crates/kproof-exec`):**
   - Machine bytes are copied into freshly allocated RW pages (`VirtualAlloc` / `mmap`) via `WxCodePage::load_split(code, rodata_offset)`, placing `.text` in `PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC` pages and `.rodata` (when present) on an exact OS page boundary in strictly non-executable `PAGE_READONLY` / `PROT_READ` pages, bracketed by leading and trailing `PAGE_NOACCESS` / `PROT_NONE` guard pages. Pages are **never** `RWX`.
   - Guarded test buffers place `PAGE_NOACCESS` / `PROT_NONE` guard pages before and after payload memory.
2. **Single Rust C FFI Boundary & ABI v19 Handshake (`crates/kproof-ffi`):**
   - `kproof_abi_version()` returns `KPROOF_ABI_VERSION` (`19` in `v0.19.0`) and `kproof_build_id()` returns the deterministic 64-hex SHA-256 fingerprint over `include/kproof.h` + `POLICY_VERSION` + crate version (`KPROOF_BUILD_ID`). Native extensions (`_kproof_ext.c`) verify exact ABI and Build-ID equality on bind.
   - Every `ContextStruct` entry point (`kproof_call_handle_*`, `kproof_call_ctx_*`, `kproof_call_handle_parallel*`, `kproof_call_handle_batch`) accepts explicit `KproofBufferDesc[]` buffer extents (`ctx_offset`, `ptr`, `byte_len`, `writable`) and optional `KproofExecOpts` (`struct_size`, `flags`, `max_work_iters`), snapshots both `ctx` and `bufs` into private stack memory, and enforces scalar `[min_u64, max_u64]`, exact buffer extent (`byte_len >= len * elem_size`), writeability, non-null pointers, alignment, return kind, pairwise `disjoint_from` spans, and work budgets inside Rust (`PreparedCtxKernel::validate_with_buffers`).
   - Multi-core dispatchers (`Linear1D`, `Reduce1D`, `Compact1D`, `BatchJobs`) enforce full bounding-span `ReadWrite` non-aliasing, checked arithmetic, all-`ReadWrite` partitioning, cumulative `max_work_iters`, `KPROOF_EXEC_FLAG_FLUSH_DENORMALS` propagation, and `min_u64`/alignment preservation.
3. **Portable `.kbin` Bundles (`kproof_export_bundle_json` / `kproof_register_bundle_str`):**
   - A `.kbin` file packages raw machine bytes, `Contract`, `ProofMap`, ABI, `POLICY_VERSION`, SHA-256 certificate, and optional strictly validated `sdk_meta` marshalling hints (`#[serde(deny_unknown_fields)]`, contract-checked via `validate_sdk_meta`, never trusted for memory safety).
   - Loading a `.kbin` bundle **never trusts the certificate**: `kproof_register_bundle_str` checks ABI & `POLICY_VERSION`, checks SHA-256 hashes, validates `sdk_meta` against the contract, and runs **`kproof-verify` from scratch on the raw bytes** before mapping W^X memory.

---

## 7. Threat Model Summary

- **Guaranteed:** Stops untrusted compilers, AI-synthesized kernels, or hand-written assembly from causing OOB memory accesses, RO writes, stack corruption, ABI clobbers, illegal CPU instructions, unaligned streaming faults, infinite loops, or parallel buffer races.
- **Not Guaranteed Alone:** Micro-architectural transient execution side channels (e.g. Spectre v1) across shared-process secrets, or mathematical equivalence to a user's intended formula. Termination is proven, not bounded in time: a verified loop can still run many iterations, so hosts running untrusted kernels should enforce `max_work_iters` (`KPROOF_EXEC_FLAG_STRICT_UNTRUSTED`) and a wall-clock timeout. Note that `kproof-exec`'s `_worker` is a crash-isolation test harness (not a privilege-dropped OS sandbox); pair hostile third-party multi-tenant code with full OS process/container/seccomp isolation and validate functional accuracy with differential tests (`check_parity` / `fuzz_against` / `verify_against`).
