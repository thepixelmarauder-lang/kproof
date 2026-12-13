#![forbid(unsafe_code)]

#[cfg(feature = "aarch64")]
pub mod aarch64;
pub mod x86_64;
pub use x86_64::disassemble;

use kproof_spec::{Arch, Contract, Diagnostic, Gpr, ProofMap};
use std::collections::{BTreeMap, BTreeSet};

/// Decode machine code for `contract.arch()` and verify static CFI + loop cutpoint coverage.
pub fn decode_and_check_cfi(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
) -> Result<DecodedProgram, Diagnostic> {
    match contract.arch() {
        Arch::X86_64 => x86_64::decode_and_check_cfi(code, contract, proof_map),
        #[cfg(feature = "aarch64")]
        Arch::Aarch64 => aarch64::decode_and_check_cfi(code, contract, proof_map),
        #[cfg(not(feature = "aarch64"))]
        Arch::Aarch64 => Err(Diagnostic::simple(
            kproof_spec::DiagCode::InvalidContract,
            "AArch64 verification is disabled in this build of `kproof-verify`",
            Some("rebuild `kproof-verify` with Cargo feature `aarch64` enabled"),
        )),
    }
}

/// Disassemble raw machine code bytes for a given target architecture.
pub fn disassemble_for_arch(code: &[u8], arch: Arch) -> Vec<(usize, String)> {
    match arch {
        Arch::X86_64 => x86_64::disassemble(code),
        #[cfg(feature = "aarch64")]
        Arch::Aarch64 => aarch64::disassemble(code),
        #[cfg(not(feature = "aarch64"))]
        Arch::Aarch64 => Vec::new(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegWidth {
    W32,
    W64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecWidth {
    W128,
    W256,
    W512,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemSize {
    U8,
    U16,
    U32,
    U64,
    U128,
    U256,
    U512,
}

impl MemSize {
    pub const fn bytes(self) -> u64 {
        match self {
            MemSize::U8 => 1,
            MemSize::U16 => 2,
            MemSize::U32 => 4,
            MemSize::U64 => 8,
            MemSize::U128 => 16,
            MemSize::U256 => 32,
            MemSize::U512 => 64,
        }
    }

    pub const fn max_val(self) -> u64 {
        match self {
            MemSize::U8 => u8::MAX as u64,
            MemSize::U16 => u16::MAX as u64,
            MemSize::U32 => u32::MAX as u64,
            MemSize::U64 => u64::MAX,
            MemSize::U128 | MemSize::U256 | MemSize::U512 => u64::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemAddr {
    pub base: Gpr,
    pub index: Option<(Gpr, u64)>,
    pub disp: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Imul,
    Shl,
    Shr,
    Sar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    E,
    Ne,
    B,
    Be,
    A,
    Ae,
    L,
    Le,
    G,
    Ge,
    O,
    No,
    S,
    Ns,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeOp {
    Nop,
    MovRR { dst: Gpr, src: Gpr, width: RegWidth },
    MovImm { dst: Gpr, imm: u64, width: RegWidth },
    Load { dst: Gpr, mem: MemAddr, size: MemSize },
    Store { mem: MemAddr, src: Gpr, size: MemSize },
    BinOpRR { op: AluOp, dst: Gpr, src: Gpr, width: RegWidth },
    BinOpRI { op: AluOp, dst: Gpr, imm: u64, width: RegWidth },
    /// 3-operand register ALU (AArch64 `add`/`adds`/`sub`/`subs`/`and`/`ands`/`orr`/`eor`/`mul`/shifts).
    BinOp3RR { op: AluOp, dst: Gpr, src1: Gpr, src2: Gpr, width: RegWidth, sets_flags: bool },
    /// 3-operand immediate ALU (AArch64 `add`/`adds`/`sub`/`subs`/bitmask/shift immediates).
    BinOp3RI { op: AluOp, dst: Gpr, src: Gpr, imm: u64, width: RegWidth, sets_flags: bool },
    /// AArch64 `movk dst, #imm16, lsl #shift` (in-place 16-bit lane insert preserving flags).
    Movk { dst: Gpr, imm16: u16, shift: u8, width: RegWidth },
    /// AArch64 `csel dst, src_true, src_false, cond` (`None` = XZR/0, preserves flags).
    Csel { cond: Cond, dst: Gpr, src_true: Option<Gpr>, src_false: Option<Gpr>, width: RegWidth },
    ImulRRI { dst: Gpr, src: Gpr, imm: i64, width: RegWidth },
    Inc { dst: Gpr, width: RegWidth },
    Dec { dst: Gpr, width: RegWidth },
    Neg { dst: Gpr, width: RegWidth },
    Not { dst: Gpr, width: RegWidth },
    Popcnt { dst: Gpr, src: Gpr, width: RegWidth },
    /// `adc`/`sbb` reg-reg (drops pointer provenance, clobbers flags to Unknown).
    CarryAluRR { dst: Gpr, src: Gpr, width: RegWidth },
    /// `adc`/`sbb` reg-imm (e.g. `adc hi, 0` for 128-bit sums; drops provenance, clobbers flags).
    CarryAluRI { dst: Gpr, width: RegWidth },
    /// `movsx`/`movsxd` reg-reg sign-extension (preserves flags).
    SignExtReg { dst: Gpr, src: Gpr, width: RegWidth },
    /// `movsx`/`movsxd` signed memory load (`1B`/`2B`/`4B` -> `r32`/`r64`, preserves flags).
    LoadSignExt { dst: Gpr, mem: MemAddr, size: MemSize, width: RegWidth },
    /// Total bit-scan (`tzcnt`/`lzcnt`): output bounded to `0..=32` or `0..=64`, clobbers flags.
    BitScan { dst: Gpr, src: Gpr, width: RegWidth },
    /// `blsr dst, src` (`src & (src - 1)`): output bounded to `0..=(src.max & mask)`, clobbers flags.
    Blsr { dst: Gpr, src: Gpr, width: RegWidth },
    /// `bswap dst`: byte-order swap (preserves flags).
    Bswap { dst: Gpr, width: RegWidth },
    /// `rol`/`ror dst, imm8`: bit rotation (clobbers flags).
    RotateImm { dst: Gpr, width: RegWidth },
    Lea { dst: Gpr, mem: MemAddr, width: RegWidth },
    CmpRR { lhs: Gpr, rhs: Gpr, width: RegWidth },
    CmpRI { lhs: Gpr, imm: u64, width: RegWidth },
    TestRR { lhs: Gpr, rhs: Gpr, width: RegWidth },
    Cmov { cond: Cond, dst: Gpr, src: Gpr, width: RegWidth },
    PushReg { reg: Gpr },
    PopReg { reg: Gpr },
    /// Fixed prologue stack frame allocation for Win64 callee-saved XMM slots (`sub rsp, 16*slots`).
    SubRspFrame { slots: u8 },
    /// Fixed epilogue stack frame release (`add rsp, 16*slots`).
    AddRspFrame { slots: u8 },
    /// Save pristine callee-saved vector reg into fixed stack frame slot (`vmovups [rsp+16*slot]` / `str d/q`).
    SaveXmmSlot { slot: u8, src: u8, bytes: u8 },
    /// Restore callee-saved vector reg from fixed stack frame slot (`vmovups xmmK, [rsp+16*slot]` / `ldr d/q`).
    RestoreXmmSlot { slot: u8, dst: u8, bytes: u8 },

    // Verified SIMD / Vector / Opmask operations (AVX2, FMA, AVX-512)
    Vzeroupper,
    Sfence,
    Prefetch { mem: MemAddr },
    VecZero { dst: u8 },
    VecLoad { dst: u8, mem: MemAddr, size: MemSize, allow_ctx_f32: bool },
    VecStore { mem: MemAddr, src: u8, size: MemSize, require_aligned: bool, is_non_temporal: bool },
    VecAlu2 { dst: u8, src: u8 },
    VecAlu3 { dst: u8, src1: u8, src2: u8 },
    VecAlu4 { dst: u8, src1: u8, src2: u8, src3: u8 },
    VecAlu3Mem { dst: u8, src1: u8, mem: MemAddr, size: MemSize },
    VecFmaRR { dst: u8, src1: u8, src2: u8 },
    VecFmaRM { dst: u8, src1: u8, mem: MemAddr, size: MemSize },
    VecToGpr { dst: Gpr, src: u8, max_u64: u64 },
    GprToVec { dst: u8, src: Gpr },
    VecCmpMask {
        dst_k: u8,
        merge_k: Option<u8>,
        src1: u8,
        src2: Option<u8>,
        mem: Option<(MemAddr, MemSize)>,
    },
    MaskAlu { dst_k: u8, src1_k: u8, src2_k: u8 },
    MaskNot { dst_k: u8, src_k: u8 },
    MaskToVec { dst_vec: u8, src_k: u8 },
    MaskToGpr { dst: Gpr, src_k: u8, max_u64: u64 },
    VecCompressReg { dst: u8, src: u8, mask_k: Option<u8>, zeroing: bool },
    VecCompressMem { mem: MemAddr, src: u8, mask_k: Option<u8>, size: MemSize },
    VecBlendMask { dst: u8, mask_k: Option<u8>, src1: u8, src2: u8 },

    Jmp { target: usize },
    Jcc { cond: Cond, target: usize },
    /// AArch64 `cbz`/`cbnz reg, target` (does not read or modify NZCV flags).
    Cbz { reg: Gpr, is_nz: bool, width: RegWidth, target: usize },
    Ret,
}

#[derive(Debug, Clone)]
pub struct DecodedInsn {
    pub offset: usize,
    pub len: usize,
    pub next_offset: usize,
    pub text: String,
    pub op: SafeOp,
}

#[derive(Debug, Clone)]
pub struct DecodedProgram {
    pub insns: Vec<DecodedInsn>,
    /// Byte offset -> index into `insns`.
    pub offset_to_idx: BTreeMap<usize, usize>,
    /// Byte offsets that are targets of at least one back-edge (`target <= insn.offset`).
    pub back_edge_targets: BTreeSet<usize>,
    pub code_len: usize,
}

