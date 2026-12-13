#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Policy version baked into every cache key and verification certificate.
/// Bumping this automatically invalidates previously cached artifacts.
pub const POLICY_VERSION: &str = "kproof-policy-v0.15.0";

/// Maximum identifier length allowed in contract/region/parameter/field names.
pub const MAX_IDENT_LEN: usize = 128;

/// Strict ASCII identifier check (`[A-Za-z_][A-Za-z0-9_]*`, length `1..=MAX_IDENT_LEN`).
/// Prevents code/comment/macro injection when emitting Rust, C, C#, or Python bindings.
pub fn is_valid_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > MAX_IDENT_LEN {
        return false;
    }
    (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

/// Maximum bounded prologue callee-saved register pushes (8 slots = 64 bytes max stack depth).
pub const MAX_PROLOGUE_SAVES: usize = 8;

/// Maximum bounded prologue callee-saved XMM saves (`xmm6..=xmm15` on Win64: 10 slots = 160 bytes).
pub const MAX_XMM_SAVES: usize = 10;

/// Maximum number of memory regions allowed in a single contract (DoS bound).
pub const MAX_CONTRACT_REGIONS: usize = 128;

/// Maximum number of fields allowed in a `ContextStruct` parameter (DoS bound).
pub const MAX_CTX_FIELDS: usize = 128;

/// Maximum number of loop invariant headers allowed in a `ProofMap` (DoS bound).
pub const MAX_LOOP_INVARIANTS: usize = 256;

/// Maximum number of symbolic facts allowed in a single `LoopInvariant` (DoS bound).
pub const MAX_INVARIANT_FACTS: usize = 128;

/// Maximum number of `required_features` allowed in a single `Contract` (DoS bound).
pub const MAX_REQUIRED_FEATURES: usize = 24;

/// Maximum safe byte span of a single memory region (2^56 bytes = 64 PiB),
/// ensuring element-index scaling plus small constant displacements cannot wrap u64 or i64.
pub const MAX_SAFE_REGION_BYTES: u64 = 1u64 << 56;

/// Maximum byte span of a `ContextStruct` parameter (`64 KiB`), preventing gigabyte
/// sparse-offset DoS allocations in host marshallers and FFI snapshot buffers.
pub const MAX_CTX_OFFSET_BYTES: u64 = 65_536;

fn default_max_bytes() -> usize {
    4096
}

fn default_max_u64() -> u64 {
    u64::MAX
}

fn default_align_one() -> u64 {
    1
}

/// Optional host CPU tier cap for testing fallback dispatch (`AVX2`, `Scalar`) on AVX-512 hosts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuTierOverride {
    #[default]
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

/// Target CPU architecture family (forward-compatible wire tag; unknown future architectures fail closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arch {
    #[default]
    X86_64,
    Aarch64,
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arch::X86_64 => write!(f, "x86_64"),
            Arch::Aarch64 => write!(f, "aarch64"),
        }
    }
}

/// CPU ISA feature flags required by a kernel.
/// `kproof-verify` rejects any instruction whose required feature is not declared in `Contract::required_features`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CpuFeature {
    // x86-64 ISA features
    Sse2,
    Popcnt,
    Bmi1,
    Lzcnt,
    F16c,
    Avx2,
    Fma,
    Avx512F,
    Avx512Bw,
    Avx512Dq,
    Avx512Vl,
    // AArch64 ISA features (v0.14.0+)
    Neon,
    ArmFp16,
    ArmSve,
    ArmSve2,
}

impl CpuFeature {
    /// Architecture family that owns this CPU feature flag.
    pub const fn arch(self) -> Arch {
        match self {
            CpuFeature::Sse2
            | CpuFeature::Popcnt
            | CpuFeature::Bmi1
            | CpuFeature::Lzcnt
            | CpuFeature::F16c
            | CpuFeature::Avx2
            | CpuFeature::Fma
            | CpuFeature::Avx512F
            | CpuFeature::Avx512Bw
            | CpuFeature::Avx512Dq
            | CpuFeature::Avx512Vl => Arch::X86_64,
            CpuFeature::Neon
            | CpuFeature::ArmFp16
            | CpuFeature::ArmSve
            | CpuFeature::ArmSve2 => Arch::Aarch64,
        }
    }
}

impl fmt::Display for CpuFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CpuFeature::Sse2 => write!(f, "SSE2"),
            CpuFeature::Popcnt => write!(f, "POPCNT"),
            CpuFeature::Bmi1 => write!(f, "BMI1"),
            CpuFeature::Lzcnt => write!(f, "LZCNT"),
            CpuFeature::F16c => write!(f, "F16C"),
            CpuFeature::Avx2 => write!(f, "AVX2"),
            CpuFeature::Fma => write!(f, "FMA"),
            CpuFeature::Avx512F => write!(f, "AVX-512F"),
            CpuFeature::Avx512Bw => write!(f, "AVX-512BW"),
            CpuFeature::Avx512Dq => write!(f, "AVX-512DQ"),
            CpuFeature::Avx512Vl => write!(f, "AVX-512VL"),
            CpuFeature::Neon => write!(f, "NEON"),
            CpuFeature::ArmFp16 => write!(f, "ARM-FP16"),
            CpuFeature::ArmSve => write!(f, "ARM-SVE"),
            CpuFeature::ArmSve2 => write!(f, "ARM-SVE2"),
        }
    }
}

/// Numerical accuracy contract for floating-point kernels (controls differential equivalence checks).
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(tag = "mode")]
pub enum FpPolicy {
    /// Bit-exact equality (default for integer kernels or deterministic lockstep floats).
    #[default]
    ExactBits,
    /// Relative + absolute tolerance: `|a - b| <= abs + rel * max(|a|, |b|)`.
    MaxRelErr { rel: f64, abs: f64 },
}

impl<'de> Deserialize<'de> for FpPolicy {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FpPolicyVisitor;
        impl<'de> serde::de::Visitor<'de> for FpPolicyVisitor {
            type Value = FpPolicy;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object representing FpPolicy ({\"mode\":\"ExactBits\"} or {\"mode\":\"MaxRelErr\",\"rel\":...,\"abs\":...})")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut mode: Option<String> = None;
                let mut rel: Option<f64> = None;
                let mut abs: Option<f64> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "mode" => {
                            if mode.is_some() {
                                return Err(serde::de::Error::duplicate_field("mode"));
                            }
                            mode = Some(map.next_value()?);
                        }
                        "rel" => {
                            if rel.is_some() {
                                return Err(serde::de::Error::duplicate_field("rel"));
                            }
                            rel = Some(map.next_value()?);
                        }
                        "abs" => {
                            if abs.is_some() {
                                return Err(serde::de::Error::duplicate_field("abs"));
                            }
                            abs = Some(map.next_value()?);
                        }
                        other => {
                            return Err(serde::de::Error::unknown_field(other, &["mode", "rel", "abs"]));
                        }
                    }
                }
                match mode.as_deref() {
                    Some("ExactBits") => {
                        if rel.is_some() {
                            return Err(serde::de::Error::unknown_field("rel", &["mode"]));
                        }
                        if abs.is_some() {
                            return Err(serde::de::Error::unknown_field("abs", &["mode"]));
                        }
                        Ok(FpPolicy::ExactBits)
                    }
                    Some("MaxRelErr") => Ok(FpPolicy::MaxRelErr {
                        rel: rel.ok_or_else(|| serde::de::Error::missing_field("rel"))?,
                        abs: abs.ok_or_else(|| serde::de::Error::missing_field("abs"))?,
                    }),
                    Some(other) => Err(serde::de::Error::unknown_variant(other, &["ExactBits", "MaxRelErr"])),
                    None => Err(serde::de::Error::missing_field("mode")),
                }
            }
        }
        deserializer.deserialize_map(FpPolicyVisitor)
    }
}

impl PartialEq for FpPolicy {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (FpPolicy::ExactBits, FpPolicy::ExactBits) => true,
            (
                FpPolicy::MaxRelErr { rel: r1, abs: a1 },
                FpPolicy::MaxRelErr { rel: r2, abs: a2 },
            ) => r1.to_bits() == r2.to_bits() && a1.to_bits() == a2.to_bits(),
            _ => false,
        }
    }
}

impl Eq for FpPolicy {}

/// Supported calling conventions (`Win64` & `SysV64` on x86-64; `Aapcs64` on AArch64).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Abi {
    Win64,
    SysV64,
    Aapcs64,
}

impl Abi {
    /// Architecture family implied by this calling convention.
    pub const fn arch(self) -> Arch {
        match self {
            Abi::Win64 | Abi::SysV64 => Arch::X86_64,
            Abi::Aapcs64 => Arch::Aarch64,
        }
    }

    /// Host platform's default x86-64 ABI (`Win64` on Windows, `SysV64` on Unix).
    pub const fn host() -> Self {
        #[cfg(windows)]
        {
            Abi::Win64
        }
        #[cfg(not(windows))]
        {
            Abi::SysV64
        }
    }

    /// Host CPU's true native calling convention (`Aapcs64` on AArch64, `Win64`/`SysV64` on x86-64).
    pub const fn host_native() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Abi::Aapcs64
        }
        #[cfg(all(not(target_arch = "aarch64"), windows))]
        {
            Abi::Win64
        }
        #[cfg(all(not(target_arch = "aarch64"), not(windows)))]
        {
            Abi::SysV64
        }
    }

    /// Integer / pointer argument registers in parameter order.
    pub const fn arg_regs(self) -> &'static [Gpr] {
        match self {
            Abi::Win64 => &[Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9],
            Abi::SysV64 => &[Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, Gpr::Rcx, Gpr::R8, Gpr::R9],
            Abi::Aapcs64 => &[
                Gpr::X0,
                Gpr::X1,
                Gpr::X2,
                Gpr::X3,
                Gpr::X4,
                Gpr::X5,
                Gpr::X6,
                Gpr::X7,
            ],
        }
    }

    /// Callee-saved GPRs that MUST retain their exact entry value on `ret`.
    /// On AAPCS64, `x18` (platform register reserved on Apple Silicon/Win64 ARM), `x19..=x28`,
    /// `x29` (FP), and `x30` (LR) must all be preserved across verified leaf kernels.
    pub const fn callee_saved(self) -> &'static [Gpr] {
        match self {
            Abi::Win64 => &[
                Gpr::Rbx,
                Gpr::Rbp,
                Gpr::Rdi,
                Gpr::Rsi,
                Gpr::R12,
                Gpr::R13,
                Gpr::R14,
                Gpr::R15,
            ],
            Abi::SysV64 => &[Gpr::Rbx, Gpr::Rbp, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15],
            Abi::Aapcs64 => &[
                Gpr::X18,
                Gpr::X19,
                Gpr::X20,
                Gpr::X21,
                Gpr::X22,
                Gpr::X23,
                Gpr::X24,
                Gpr::X25,
                Gpr::X26,
                Gpr::X27,
                Gpr::X28,
                Gpr::X29,
                Gpr::X30,
            ],
        }
    }

    /// Callee-saved vector register indices (`xmm6..xmm15` on Win64; `v8..v15` on AAPCS64; none on SysV64).
    pub const fn callee_saved_vec(self) -> &'static [u8] {
        match self {
            Abi::Win64 => &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            Abi::SysV64 => &[],
            Abi::Aapcs64 => &[8, 9, 10, 11, 12, 13, 14, 15],
        }
    }

    /// Stack pointer register for this ABI (`rsp` on x86-64, `sp` on AArch64).
    pub const fn stack_reg(self) -> Gpr {
        match self {
            Abi::Win64 | Abi::SysV64 => Gpr::Rsp,
            Abi::Aapcs64 => Gpr::Sp,
        }
    }

    pub const fn return_reg(self) -> Gpr {
        match self {
            Abi::Win64 | Abi::SysV64 => Gpr::Rax,
            Abi::Aapcs64 => Gpr::X0,
        }
    }
}

impl fmt::Display for Abi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Abi::Win64 => write!(f, "Win64"),
            Abi::SysV64 => write!(f, "SysV64"),
            Abi::Aapcs64 => write!(f, "Aapcs64"),
        }
    }
}

/// 64-bit general-purpose registers across x86-64 (`rax..r15`) and AArch64 (`x0..x30`, `sp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gpr {
    // x86-64 GPRs (0..16)
    Rax,
    Rcx,
    Rdx,
    Rbx,
    Rsp,
    Rbp,
    Rsi,
    Rdi,
    R8,
    R9,
    R10,
    R11,
    R12,
    R13,
    R14,
    R15,
    // AArch64 GPRs (16..48)
    X0,
    X1,
    X2,
    X3,
    X4,
    X5,
    X6,
    X7,
    X8,
    X9,
    X10,
    X11,
    X12,
    X13,
    X14,
    X15,
    X16,
    X17,
    X18,
    X19,
    X20,
    X21,
    X22,
    X23,
    X24,
    X25,
    X26,
    X27,
    X28,
    X29,
    X30,
    Sp,
}

impl Gpr {
    pub const COUNT: usize = 48;

    pub const ALL_X86_64: [Gpr; 16] = [
        Gpr::Rax,
        Gpr::Rcx,
        Gpr::Rdx,
        Gpr::Rbx,
        Gpr::Rsp,
        Gpr::Rbp,
        Gpr::Rsi,
        Gpr::Rdi,
        Gpr::R8,
        Gpr::R9,
        Gpr::R10,
        Gpr::R11,
        Gpr::R12,
        Gpr::R13,
        Gpr::R14,
        Gpr::R15,
    ];

    pub const ALL_AARCH64: [Gpr; 32] = [
        Gpr::X0,
        Gpr::X1,
        Gpr::X2,
        Gpr::X3,
        Gpr::X4,
        Gpr::X5,
        Gpr::X6,
        Gpr::X7,
        Gpr::X8,
        Gpr::X9,
        Gpr::X10,
        Gpr::X11,
        Gpr::X12,
        Gpr::X13,
        Gpr::X14,
        Gpr::X15,
        Gpr::X16,
        Gpr::X17,
        Gpr::X18,
        Gpr::X19,
        Gpr::X20,
        Gpr::X21,
        Gpr::X22,
        Gpr::X23,
        Gpr::X24,
        Gpr::X25,
        Gpr::X26,
        Gpr::X27,
        Gpr::X28,
        Gpr::X29,
        Gpr::X30,
        Gpr::Sp,
    ];

    pub const ALL: [Gpr; 48] = [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx, Gpr::Rsp, Gpr::Rbp, Gpr::Rsi, Gpr::Rdi,
        Gpr::R8,  Gpr::R9,  Gpr::R10, Gpr::R11, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
        Gpr::X0,  Gpr::X1,  Gpr::X2,  Gpr::X3,  Gpr::X4,  Gpr::X5,  Gpr::X6,  Gpr::X7,
        Gpr::X8,  Gpr::X9,  Gpr::X10, Gpr::X11, Gpr::X12, Gpr::X13, Gpr::X14, Gpr::X15,
        Gpr::X16, Gpr::X17, Gpr::X18, Gpr::X19, Gpr::X20, Gpr::X21, Gpr::X22, Gpr::X23,
        Gpr::X24, Gpr::X25, Gpr::X26, Gpr::X27, Gpr::X28, Gpr::X29, Gpr::X30, Gpr::Sp,
    ];

    pub const fn for_arch(arch: Arch) -> &'static [Gpr] {
        match arch {
            Arch::X86_64 => &Self::ALL_X86_64,
            Arch::Aarch64 => &Self::ALL_AARCH64,
        }
    }

    pub const fn arch(self) -> Arch {
        if (self as usize) < 16 {
            Arch::X86_64
        } else {
            Arch::Aarch64
        }
    }

    pub const fn from_aarch64_reg(n: u8, sp_on_31: bool) -> Option<Gpr> {
        if n < 31 {
            Some(Self::ALL_AARCH64[n as usize])
        } else if n == 31 && sp_on_31 {
            Some(Gpr::Sp)
        } else {
            None
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Gpr::Rax => "rax",
            Gpr::Rcx => "rcx",
            Gpr::Rdx => "rdx",
            Gpr::Rbx => "rbx",
            Gpr::Rsp => "rsp",
            Gpr::Rbp => "rbp",
            Gpr::Rsi => "rsi",
            Gpr::Rdi => "rdi",
            Gpr::R8 => "r8",
            Gpr::R9 => "r9",
            Gpr::R10 => "r10",
            Gpr::R11 => "r11",
            Gpr::R12 => "r12",
            Gpr::R13 => "r13",
            Gpr::R14 => "r14",
            Gpr::R15 => "r15",
            Gpr::X0 => "x0",
            Gpr::X1 => "x1",
            Gpr::X2 => "x2",
            Gpr::X3 => "x3",
            Gpr::X4 => "x4",
            Gpr::X5 => "x5",
            Gpr::X6 => "x6",
            Gpr::X7 => "x7",
            Gpr::X8 => "x8",
            Gpr::X9 => "x9",
            Gpr::X10 => "x10",
            Gpr::X11 => "x11",
            Gpr::X12 => "x12",
            Gpr::X13 => "x13",
            Gpr::X14 => "x14",
            Gpr::X15 => "x15",
            Gpr::X16 => "x16",
            Gpr::X17 => "x17",
            Gpr::X18 => "x18",
            Gpr::X19 => "x19",
            Gpr::X20 => "x20",
            Gpr::X21 => "x21",
            Gpr::X22 => "x22",
            Gpr::X23 => "x23",
            Gpr::X24 => "x24",
            Gpr::X25 => "x25",
            Gpr::X26 => "x26",
            Gpr::X27 => "x27",
            Gpr::X28 => "x28",
            Gpr::X29 => "x29",
            Gpr::X30 => "x30",
            Gpr::Sp => "sp",
        }
    }
}

impl fmt::Display for Gpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Vector register index `0..=31` (`xmm0..xmm31` / `ymm0..ymm31` / `zmm0..zmm31`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct VecReg(pub u8);

impl VecReg {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// AVX-512 opmask register index `0..=7` (`k0..k7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MaskReg(pub u8);

impl MaskReg {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Function ABI, CPU features, parameter, memory-region, and return contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Contract {
    pub name: String,
    pub abi: Abi,
    #[serde(default)]
    pub required_features: Vec<CpuFeature>,
    #[serde(default)]
    pub fp_policy: FpPolicy,
    #[serde(default)]
    pub params: Vec<ParamDecl>,
    #[serde(default)]
    pub regions: Vec<RegionDecl>,
    pub returns: ReturnDecl,
    #[serde(default = "default_max_bytes")]
    pub max_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamDecl {
    pub name: String,
    pub kind: ParamKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum ParamKind {
    Scalar {
        bits: u8,
        #[serde(default)]
        min_u64: u64,
        #[serde(default = "default_max_u64")]
        max_u64: u64,
    },
    Ptr {
        region: String,
    },
    /// Pointer to a read-only `#[repr(C)]` context struct holding multiple pointers, lengths, and scalars.
    ContextStruct {
        fields: Vec<CtxField>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CtxField {
    pub offset: u64,
    pub name: String,
    pub kind: CtxFieldKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type")]
pub enum CtxFieldKind {
    Ptr {
        region: String,
    },
    Scalar64 {
        #[serde(default)]
        min_u64: u64,
        #[serde(default = "default_max_u64")]
        max_u64: u64,
    },
    F32,
}

impl<'de> Deserialize<'de> for CtxFieldKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CtxFieldKindVisitor;
        impl<'de> serde::de::Visitor<'de> for CtxFieldKindVisitor {
            type Value = CtxFieldKind;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object representing CtxFieldKind")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut ty: Option<String> = None;
                let mut region: Option<String> = None;
                let mut min_u64: Option<u64> = None;
                let mut max_u64: Option<u64> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => {
                            if ty.is_some() {
                                return Err(serde::de::Error::duplicate_field("type"));
                            }
                            ty = Some(map.next_value()?);
                        }
                        "region" => {
                            if region.is_some() {
                                return Err(serde::de::Error::duplicate_field("region"));
                            }
                            region = Some(map.next_value()?);
                        }
                        "min_u64" => {
                            if min_u64.is_some() {
                                return Err(serde::de::Error::duplicate_field("min_u64"));
                            }
                            min_u64 = Some(map.next_value()?);
                        }
                        "max_u64" => {
                            if max_u64.is_some() {
                                return Err(serde::de::Error::duplicate_field("max_u64"));
                            }
                            max_u64 = Some(map.next_value()?);
                        }
                        other => {
                            return Err(serde::de::Error::unknown_field(
                                other,
                                &["type", "region", "min_u64", "max_u64"],
                            ));
                        }
                    }
                }
                match ty.as_deref() {
                    Some("Ptr") => {
                        if min_u64.is_some() {
                            return Err(serde::de::Error::unknown_field("min_u64", &["type", "region"]));
                        }
                        if max_u64.is_some() {
                            return Err(serde::de::Error::unknown_field("max_u64", &["type", "region"]));
                        }
                        Ok(CtxFieldKind::Ptr {
                            region: region.ok_or_else(|| serde::de::Error::missing_field("region"))?,
                        })
                    }
                    Some("Scalar64") => {
                        if region.is_some() {
                            return Err(serde::de::Error::unknown_field(
                                "region",
                                &["type", "min_u64", "max_u64"],
                            ));
                        }
                        Ok(CtxFieldKind::Scalar64 {
                            min_u64: min_u64.unwrap_or(0),
                            max_u64: max_u64.unwrap_or_else(default_max_u64),
                        })
                    }
                    Some("F32") => {
                        if region.is_some() {
                            return Err(serde::de::Error::unknown_field("region", &["type"]));
                        }
                        if min_u64.is_some() {
                            return Err(serde::de::Error::unknown_field("min_u64", &["type"]));
                        }
                        if max_u64.is_some() {
                            return Err(serde::de::Error::unknown_field("max_u64", &["type"]));
                        }
                        Ok(CtxFieldKind::F32)
                    }
                    Some(other) => Err(serde::de::Error::unknown_variant(other, &["Ptr", "Scalar64", "F32"])),
                    None => Err(serde::de::Error::missing_field("type")),
                }
            }
        }
        deserializer.deserialize_map(CtxFieldKindVisitor)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegionPerm {
    ReadOnly,
    ReadWrite,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegionDecl {
    pub id: String,
    pub perm: RegionPerm,
    pub elem_size: u64,
    pub len_param: String,
    /// Declared disjoint peer region IDs (treated symmetrically by runtime/FFI/schema aliasing validators).
    #[serde(default)]
    pub disjoint_from: Vec<String>,
    /// Guaranteed minimum base pointer alignment in bytes (`1, 2, 4, 8, 16, 32, or 64`).
    /// Required >= 32/64 by `kproof-verify` before allowing aligned non-temporal stores (`vmovnt*`).
    #[serde(default = "default_align_one")]
    pub align_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type")]
pub enum ReturnDecl {
    Scalar { bits: u8 },
    Float32,
    Void,
}

impl<'de> Deserialize<'de> for ReturnDecl {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ReturnDeclVisitor;
        impl<'de> serde::de::Visitor<'de> for ReturnDeclVisitor {
            type Value = ReturnDecl;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object representing ReturnDecl")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut ty: Option<String> = None;
                let mut bits: Option<u8> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "type" => {
                            if ty.is_some() {
                                return Err(serde::de::Error::duplicate_field("type"));
                            }
                            ty = Some(map.next_value()?);
                        }
                        "bits" => {
                            if bits.is_some() {
                                return Err(serde::de::Error::duplicate_field("bits"));
                            }
                            bits = Some(map.next_value()?);
                        }
                        other => {
                            return Err(serde::de::Error::unknown_field(other, &["type", "bits"]));
                        }
                    }
                }
                match ty.as_deref() {
                    Some("Scalar") => Ok(ReturnDecl::Scalar {
                        bits: bits.ok_or_else(|| serde::de::Error::missing_field("bits"))?,
                    }),
                    Some("Float32") => {
                        if bits.is_some() {
                            return Err(serde::de::Error::unknown_field("bits", &["type"]));
                        }
                        Ok(ReturnDecl::Float32)
                    }
                    Some("Void") => {
                        if bits.is_some() {
                            return Err(serde::de::Error::unknown_field("bits", &["type"]));
                        }
                        Ok(ReturnDecl::Void)
                    }
                    Some(other) => Err(serde::de::Error::unknown_variant(other, &["Scalar", "Float32", "Void"])),
                    None => Err(serde::de::Error::missing_field("type")),
                }
            }
        }
        deserializer.deserialize_map(ReturnDeclVisitor)
    }
}

/// Resolved symbolic scalar parameter metadata (from either a top-level Scalar param or a ContextStruct Scalar64 field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarSymInfo {
    pub sym_id: usize,
    pub bits: u8,
    pub min_u64: u64,
    pub max_u64: u64,
}

impl Contract {
    /// Collect all named 64-bit/scalar symbolic parameters (both top-level params and ContextStruct Scalar64 fields)
    /// in deterministic order so `SymAtom::Param(id)` indexes both seamlessly.
    pub fn scalar_sym_table(&self) -> Vec<(String, ScalarSymInfo)> {
        let mut out = Vec::new();
        for p in &self.params {
            match &p.kind {
                ParamKind::Scalar {
                    bits,
                    min_u64,
                    max_u64,
                } => {
                    let id = out.len();
                    out.push((
                        p.name.clone(),
                        ScalarSymInfo {
                            sym_id: id,
                            bits: *bits,
                            min_u64: *min_u64,
                            max_u64: *max_u64,
                        },
                    ));
                }
                ParamKind::ContextStruct { fields } => {
                    for f in fields {
                        if let CtxFieldKind::Scalar64 { min_u64, max_u64 } = f.kind {
                            let id = out.len();
                            out.push((
                                f.name.clone(),
                                ScalarSymInfo {
                                    sym_id: id,
                                    bits: 64,
                                    min_u64,
                                    max_u64,
                                },
                            ));
                        }
                    }
                }
                ParamKind::Ptr { .. } => {}
            }
        }
        out
    }

    pub fn scalar_sym_by_name(&self, name: &str) -> Option<ScalarSymInfo> {
        let mut id = 0usize;
        for p in &self.params {
            match &p.kind {
                ParamKind::Scalar {
                    bits,
                    min_u64,
                    max_u64,
                } => {
                    if p.name == name {
                        return Some(ScalarSymInfo {
                            sym_id: id,
                            bits: *bits,
                            min_u64: *min_u64,
                            max_u64: *max_u64,
                        });
                    }
                    id += 1;
                }
                ParamKind::ContextStruct { fields } => {
                    for f in fields {
                        if let CtxFieldKind::Scalar64 { min_u64, max_u64 } = f.kind {
                            if f.name == name {
                                return Some(ScalarSymInfo {
                                    sym_id: id,
                                    bits: 64,
                                    min_u64,
                                    max_u64,
                                });
                            }
                            id += 1;
                        }
                    }
                }
                ParamKind::Ptr { .. } => {}
            }
        }
        None
    }

    pub fn arch(&self) -> Arch {
        self.abi.arch()
    }

    pub fn has_feature(&self, feat: CpuFeature) -> bool {
        if feat == CpuFeature::Sse2 && self.arch() == Arch::X86_64 {
            // Baseline x86-64 always includes SSE2
            return true;
        }
        if feat == CpuFeature::Neon && self.arch() == Arch::Aarch64 {
            // Baseline AArch64 always includes NEON (AdvSIMD)
            return true;
        }
        self.required_features.contains(&feat)
    }

    /// Validate internal contract consistency before checking any machine bytes.
    pub fn validate(&self) -> Result<(), Diagnostic> {
        if !is_valid_ident(&self.name) {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "contract name '{}' must be a valid ASCII identifier ([A-Za-z_][A-Za-z0-9_]*, max {MAX_IDENT_LEN} chars)",
                    self.name
                ),
                Some("use only ASCII letters, digits, and underscores starting with a letter or underscore"),
            ));
        }
        if self.max_bytes == 0 || self.max_bytes > 65536 {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!("max_bytes {} out of allowed range 1..=65536", self.max_bytes),
                Some("set max_bytes between 1 and 65536"),
            ));
        }
        if let FpPolicy::MaxRelErr { rel, abs } = self.fp_policy {
            if !rel.is_finite()
                || !abs.is_finite()
                || rel < 0.0
                || abs < 0.0
                || rel.is_sign_negative()
                || abs.is_sign_negative()
            {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!("fp_policy MaxRelErr({rel}, {abs}) must use finite non-negative (+0.0) tolerances"),
                    Some("use finite non-negative rel and abs tolerances (avoid -0.0)"),
                ));
            }
        }
        if self.required_features.len() > MAX_REQUIRED_FEATURES {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "contract declares {} required_features, exceeding limit of {MAX_REQUIRED_FEATURES}",
                    self.required_features.len()
                ),
                Some("deduplicate required_features"),
            ));
        }
        {
            let mut seen_feats = BTreeSet::new();
            let arch = self.arch();
            for &feat in &self.required_features {
                if feat.arch() != arch {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidContract,
                        format!(
                            "required_feature '{feat}' belongs to {:?}, incompatible with contract arch {arch} ({})",
                            feat.arch(),
                            self.abi
                        ),
                        Some("declare only CPU features belonging to the contract's target architecture"),
                    ));
                }
                if !seen_feats.insert(feat) {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidContract,
                        format!("duplicate required_feature '{feat}' in contract"),
                        Some("list each required CPU feature at most once"),
                    ));
                }
            }
        }

        let max_args = self.abi.arg_regs().len();
        if self.params.len() > max_args {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "contract has {} parameters, exceeding {} integer argument registers for {}",
                    self.params.len(),
                    max_args,
                    self.abi
                ),
                Some("use a ContextStruct parameter when passing more than 4/6 inputs"),
            ));
        }

        if self.regions.len() > MAX_CONTRACT_REGIONS {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "contract declares {} regions, exceeding limit of {MAX_CONTRACT_REGIONS}",
                    self.regions.len()
                ),
                Some("reduce the number of distinct regions in the contract"),
            ));
        }

        let mut region_map: BTreeMap<&str, &RegionDecl> = BTreeMap::new();
        for reg in &self.regions {
            if !is_valid_ident(&reg.id) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region id '{}' must be a valid ASCII identifier ([A-Za-z_][A-Za-z0-9_]*, max {MAX_IDENT_LEN} chars)",
                        reg.id
                    ),
                    Some("use only ASCII letters, digits, and underscores for region ids"),
                ));
            }
            if !matches!(reg.elem_size, 1 | 2 | 4 | 8) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region '{}' has unsupported elem_size {} (allowed: 1, 2, 4, 8)",
                        reg.id, reg.elem_size
                    ),
                    Some("set elem_size to 1, 2, 4, or 8"),
                ));
            }
            if !matches!(reg.align_bytes, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region '{}' has unsupported align_bytes {} (allowed powers of 2: 1..=64)",
                        reg.id, reg.align_bytes
                    ),
                    Some("set align_bytes to 1, 2, 4, 8, 16, 32, or 64"),
                ));
            }
            if region_map.insert(reg.id.as_str(), reg).is_some() {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!("duplicate region id '{}'", reg.id),
                    Some("ensure every region id is unique"),
                ));
            }
        }

        let mut seen_names: BTreeSet<&str> = BTreeSet::new();
        let mut bound_regions: BTreeSet<&str> = BTreeSet::new();
        let mut scalar_len_bounds: BTreeMap<&str, (u64, u64)> = BTreeMap::new();

        for p in &self.params {
            if !is_valid_ident(&p.name) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "parameter name '{}' must be a valid ASCII identifier ([A-Za-z_][A-Za-z0-9_]*, max {MAX_IDENT_LEN} chars)",
                        p.name
                    ),
                    Some("use only ASCII letters, digits, and underscores for parameter names"),
                ));
            }
            if !seen_names.insert(p.name.as_str()) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!("duplicate parameter name '{}'", p.name),
                    Some("ensure every parameter and context field name is unique"),
                ));
            }
            match &p.kind {
                ParamKind::Scalar {
                    bits,
                    min_u64,
                    max_u64,
                } => {
                    if !matches!(bits, 8 | 16 | 32 | 64) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!("parameter '{}' has invalid bit width {}", p.name, bits),
                            Some("use bits 8, 16, 32, or 64"),
                        ));
                    }
                    let bit_max = if *bits == 64 {
                        u64::MAX
                    } else {
                        (1u64 << *bits) - 1
                    };
                    if *max_u64 > bit_max {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "parameter '{}' ({bits}-bit) has max_u64 ({max_u64}) > {bit_max}",
                                p.name
                            ),
                            Some("ensure max_u64 fits in the declared scalar bit width"),
                        ));
                    }
                    if min_u64 > max_u64 {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "parameter '{}' has min_u64 ({}) > max_u64 ({})",
                                p.name, min_u64, max_u64
                            ),
                            Some("ensure min_u64 <= max_u64"),
                        ));
                    }
                    if *bits == 64 {
                        scalar_len_bounds.insert(p.name.as_str(), (*min_u64, *max_u64));
                    }
                }
                ParamKind::Ptr { region } => {
                    if !region_map.contains_key(region.as_str()) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "pointer parameter '{}' references undeclared region '{}'",
                                p.name, region
                            ),
                            Some("declare the region in contract.regions"),
                        ));
                    }
                    if !bound_regions.insert(region.as_str()) {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "region '{}' is bound by multiple pointer parameters/fields (would drop disjointness checks)",
                                region
                            ),
                            Some("declare a distinct RegionDecl for each pointer parameter/field"),
                        ));
                    }
                }
                ParamKind::ContextStruct { fields } => {
                    if !self
                        .params
                        .iter()
                        .all(|q| matches!(q.kind, ParamKind::ContextStruct { .. }))
                    {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "ContextStruct parameter '{}' cannot be mixed with Scalar/Ptr top-level parameters",
                                p.name
                            ),
                            Some("pass all pointers and scalars as fields inside ContextStruct parameter(s)"),
                        ));
                    }
                    if fields.is_empty() {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!("ContextStruct parameter '{}' must declare at least one field", p.name),
                            Some("declare at least one Ptr/Scalar64/F32 field or omit ContextStruct"),
                        ));
                    }
                    if fields.len() > MAX_CTX_FIELDS {
                        return Err(Diagnostic::simple(
                            DiagCode::InvalidContract,
                            format!(
                                "ContextStruct parameter '{}' declares {} fields, exceeding limit of {MAX_CTX_FIELDS}",
                                p.name,
                                fields.len()
                            ),
                            Some("reduce the number of fields in ContextStruct"),
                        ));
                    }
                    let mut occupied: Vec<(u64, u64, &str)> = Vec::with_capacity(fields.len());
                    for f in fields {
                        if !is_valid_ident(&f.name) {
                            return Err(Diagnostic::simple(
                                DiagCode::InvalidContract,
                                format!(
                                    "ContextStruct field name '{}' must be a valid ASCII identifier ([A-Za-z_][A-Za-z0-9_]*, max {MAX_IDENT_LEN} chars)",
                                    f.name
                                ),
                                Some("use only ASCII letters, digits, and underscores for context field names"),
                            ));
                        }
                        if !seen_names.insert(f.name.as_str()) {
                            return Err(Diagnostic::simple(
                                DiagCode::InvalidContract,
                                format!("duplicate context field name '{}'", f.name),
                                Some("ensure every context field name is unique"),
                            ));
                        }
                        let fsize: u64 = match &f.kind {
                            CtxFieldKind::Ptr { .. } | CtxFieldKind::Scalar64 { .. } => 8,
                            CtxFieldKind::F32 => 4,
                        };
                        if f.offset.checked_add(fsize).is_none_or(|end| end > MAX_CTX_OFFSET_BYTES) {
                            return Err(Diagnostic::simple(
                                DiagCode::InvalidContract,
                                format!(
                                    "ContextStruct field '{}' [{}..{}) exceeds maximum ContextStruct span ({MAX_CTX_OFFSET_BYTES} bytes)",
                                    f.name,
                                    f.offset,
                                    f.offset.saturating_add(fsize)
                                ),
                                Some("keep ContextStruct field offsets within 64 KiB"),
                            ));
                        }
                        let fend = f.offset + fsize;
                        for &(os, oe, oname) in &occupied {
                            if f.offset < oe && os < fend {
                                return Err(Diagnostic::simple(
                                    DiagCode::InvalidContract,
                                    format!(
                                        "ContextStruct field '{}' [{}..{}) overlaps field '{}' [{}..{})",
                                        f.name, f.offset, fend, oname, os, oe
                                    ),
                                    Some("assign non-overlapping byte offsets to all ContextStruct fields"),
                                ));
                            }
                        }
                        occupied.push((f.offset, fend, f.name.as_str()));
                        match &f.kind {
                            CtxFieldKind::Ptr { region } => {
                                if f.offset % 8 != 0 {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!("ContextStruct Ptr field '{}' must be 8-byte aligned", f.name),
                                        None,
                                    ));
                                }
                                if !region_map.contains_key(region.as_str()) {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!(
                                            "ContextStruct field '{}' references undeclared region '{}'",
                                            f.name, region
                                        ),
                                        Some("declare the region in contract.regions"),
                                    ));
                                }
                                if !bound_regions.insert(region.as_str()) {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!(
                                            "region '{}' is bound by multiple pointer parameters/fields (would drop disjointness checks)",
                                            region
                                        ),
                                        Some("declare a distinct RegionDecl for each pointer parameter/field"),
                                    ));
                                }
                            }
                            CtxFieldKind::Scalar64 { min_u64, max_u64 } => {
                                if f.offset % 8 != 0 {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!("ContextStruct Scalar64 field '{}' must be 8-byte aligned", f.name),
                                        None,
                                    ));
                                }
                                if min_u64 > max_u64 {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!("ContextStruct field '{}' has min_u64 > max_u64", f.name),
                                        None,
                                    ));
                                }
                                scalar_len_bounds.insert(f.name.as_str(), (*min_u64, *max_u64));
                            }
                            CtxFieldKind::F32 => {
                                if f.offset % 4 != 0 {
                                    return Err(Diagnostic::simple(
                                        DiagCode::InvalidContract,
                                        format!("ContextStruct F32 field '{}' must be 4-byte aligned", f.name),
                                        None,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        for reg in &self.regions {
            if !bound_regions.contains(reg.id.as_str()) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region '{}' is declared in contract.regions but not bound by any pointer parameter or ContextStruct field",
                        reg.id
                    ),
                    Some("bind every declared region to a pointer parameter/field or remove unused RegionDecl"),
                ));
            }
            let Some(&(_min_u64, max_u64)) = scalar_len_bounds.get(reg.len_param.as_str()) else {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region '{}' references undeclared scalar len_param '{}'",
                        reg.id, reg.len_param
                    ),
                    Some("declare a Scalar parameter or ContextStruct Scalar64 field matching len_param"),
                ));
            };
            let byte_span = max_u64.checked_mul(reg.elem_size);
            if byte_span.is_none() || byte_span.unwrap() > MAX_SAFE_REGION_BYTES {
                return Err(Diagnostic::simple(
                    DiagCode::IndexScalingOverflow,
                    format!(
                        "region '{}' len_param '{}' max_u64 ({}) * elem_size ({}) exceeds safe byte bound ({})",
                        reg.id, reg.len_param, max_u64, reg.elem_size, MAX_SAFE_REGION_BYTES
                    ),
                    Some("bound len_param.max_u64 so max_u64 * elem_size <= 2^56"),
                ));
            }

            if reg.disjoint_from.len() >= MAX_CONTRACT_REGIONS {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!(
                        "region '{}' declares {} disjoint_from entries, exceeding limit",
                        reg.id,
                        reg.disjoint_from.len()
                    ),
                    Some("deduplicate disjoint_from entries"),
                ));
            }
            let mut seen_disjoint = BTreeSet::new();
            for other in &reg.disjoint_from {
                if other == &reg.id || !region_map.contains_key(other.as_str()) {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidContract,
                        format!(
                            "region '{}' declares invalid disjoint_from target '{}'",
                            reg.id, other
                        ),
                        Some("reference another declared region id"),
                    ));
                }
                if !seen_disjoint.insert(other.as_str()) {
                    return Err(Diagnostic::simple(
                        DiagCode::InvalidContract,
                        format!(
                            "region '{}' lists duplicate disjoint_from target '{}'",
                            reg.id, other
                        ),
                        Some("list each disjoint region id at most once"),
                    ));
                }
            }
        }

        if let ReturnDecl::Scalar { bits } = self.returns {
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return Err(Diagnostic::simple(
                    DiagCode::InvalidContract,
                    format!("return scalar has invalid bit width {}", bits),
                    Some("use bits 8, 16, 32, or 64"),
                ));
            }
        }

        Ok(())
    }

    pub fn param_index(&self, name: &str) -> Option<usize> {
        self.params.iter().position(|p| p.name == name)
    }

    pub fn region(&self, id: &str) -> Option<&RegionDecl> {
        self.regions.iter().find(|r| r.id == id)
    }
}

/// Offset-keyed proof hints attached to compiled raw machine bytes.
/// Untrusted input: the verifier checks every claim independently against decoded bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProofMap {
    /// Byte offset of loop header -> required loop invariant & optional termination variant.
    #[serde(default)]
    pub loop_invariants: BTreeMap<usize, LoopInvariant>,
    /// Optional byte offset where the immutable read-only `.rodata` constant pool begins after the
    /// executable instruction stream. `kproof-verify` decodes only `code[..rodata_offset]` and permits
    /// RIP-relative `vbroadcastss` loads strictly inside `[rodata_offset, code.len())`.
    #[serde(default)]
    pub rodata_offset: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoopInvariant {
    pub regs: BTreeMap<Gpr, InvariantReg>,
    /// Vector registers (`0..=31`) required to be initialized upon entering/looping at this header.
    #[serde(default)]
    pub vec_regs: Vec<u8>,
    /// Opmask registers (`0..=7`) required to be initialized at this header.
    #[serde(default)]
    pub mask_regs: Vec<u8>,
    /// Exact ordered stack of prologue-pushed callee-saved GPRs active at this loop header.
    #[serde(default)]
    pub saved_stack: Vec<Gpr>,
    /// Exact ordered fixed-frame slots (`[rsp + 16*i]`) of prologue-saved callee-saved XMM registers (`xmm6..=xmm15` on Win64).
    #[serde(default)]
    pub saved_xmm: Vec<u8>,
    #[serde(default)]
    pub facts: Vec<SymFact>,
    #[serde(default)]
    pub variant: Option<LoopVariant>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum InvariantReg {
    Scalar {
        #[serde(default)]
        min_u64: u64,
        #[serde(default = "default_max_u64")]
        max_u64: u64,
        /// Optional guaranteed power-of-two divisibility (`1..=64`) preserved across loop iterations,
        /// used by `kproof-verify` to prove alignment for non-temporal streaming stores (`vmovnt*`).
        #[serde(default = "default_align_one")]
        mod_align: u64,
    },
    EqParam {
        param: String,
    },
    EqParamSub {
        param: String,
        delta: u64,
    },
    PtrConst {
        region: String,
        #[serde(default)]
        offset_bytes: u64,
    },
    CtxPtr {
        param: String,
    },
    Initial {
        reg: Gpr,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "rel", deny_unknown_fields)]
pub enum SymFact {
    /// `reg <= param` (unsigned)
    RegLeParam { reg: Gpr, param: String },
    /// `reg < param` (unsigned)
    RegLtParam { reg: Gpr, param: String },
    /// `reg + offset <= param` (unsigned, non-wrapping)
    RegPlusLeParam { reg: Gpr, offset: u64, param: String },
    /// `lhs <= rhs` (unsigned)
    RegLeReg { lhs: Gpr, rhs: Gpr },
    /// `lhs < rhs` (unsigned)
    RegLtReg { lhs: Gpr, rhs: Gpr },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum LoopVariant {
    /// Nonnegative measure `param - reg`; strictly decreases when `reg` increases (with `reg <= param`).
    ParamMinusReg { param: String, reg: Gpr },
    /// Nonnegative measure `reg`; strictly decreases when `reg` decreases.
    RegDecreasing { reg: Gpr },
}

/// Stable machine-readable diagnostic codes for automated AI repair loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagCode {
    InvalidContract,
    EmptyCode,
    CodeTooLarge,
    DecodeError,
    ForbiddenInsn,
    MissingCpuFeature,
    StackMutationForbidden,
    StackUnderflow,
    StackDepthExceeded,
    UnbalancedStack,
    MidInsnJump,
    JumpOutOfBounds,
    MissingTerminator,
    MissingLoopInvariant,
    InvalidLoopInvariant,
    InvariantEntryNotSatisfied,
    InvariantNotPreserved,
    VariantNotDecreasing,
    UninitRegRead,
    UninitVecRead,
    InvalidPointerBase,
    InvalidContextField,
    PointerArithmeticInvalid,
    WriteToReadOnly,
    OutOfBoundsAccess,
    AlignmentNotProven,
    IndexScalingOverflow,
    CalleeSavedClobber,
    InvalidReturnValue,
    PathBudgetExceeded,
    CacheIntegrityError,
}

/// Identifies who must act on a diagnostic rejection so humans and AI agents do not
/// silently rewrite valid formula semantics when the blocker is a host policy or proof gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ErrorOwner {
    /// Mistake in user formula, contract, or authored assembly/machine code.
    Author,
    /// Valid expression or loop shape the compiler/lowerer cannot currently emit.
    Compiler,
    /// Verifier could not prove a bounds, alignment, invariant, or termination obligation.
    Verifier,
    /// Host/operator policy or resource budget limit (`max_bytes`, CPU features, verifier work cap, cache integrity).
    HostPolicy,
}

impl ErrorOwner {
    pub const fn as_str(self) -> &'static str {
        match self {
            ErrorOwner::Author => "author",
            ErrorOwner::Compiler => "compiler",
            ErrorOwner::Verifier => "verifier",
            ErrorOwner::HostPolicy => "host_policy",
        }
    }
}

impl DiagCode {
    /// Classify which layer owns remediation for this diagnostic code.
    pub const fn owner(self) -> ErrorOwner {
        match self {
            DiagCode::CodeTooLarge
            | DiagCode::MissingCpuFeature
            | DiagCode::PathBudgetExceeded
            | DiagCode::CacheIntegrityError => ErrorOwner::HostPolicy,

            DiagCode::MissingLoopInvariant
            | DiagCode::InvalidLoopInvariant
            | DiagCode::InvariantEntryNotSatisfied
            | DiagCode::InvariantNotPreserved
            | DiagCode::VariantNotDecreasing
            | DiagCode::OutOfBoundsAccess
            | DiagCode::AlignmentNotProven
            | DiagCode::IndexScalingOverflow => ErrorOwner::Verifier,

            DiagCode::InvalidContract
            | DiagCode::EmptyCode
            | DiagCode::DecodeError
            | DiagCode::ForbiddenInsn
            | DiagCode::StackMutationForbidden
            | DiagCode::StackUnderflow
            | DiagCode::StackDepthExceeded
            | DiagCode::UnbalancedStack
            | DiagCode::MidInsnJump
            | DiagCode::JumpOutOfBounds
            | DiagCode::MissingTerminator
            | DiagCode::UninitRegRead
            | DiagCode::UninitVecRead
            | DiagCode::InvalidPointerBase
            | DiagCode::InvalidContextField
            | DiagCode::PointerArithmeticInvalid
            | DiagCode::WriteToReadOnly
            | DiagCode::CalleeSavedClobber
            | DiagCode::InvalidReturnValue => ErrorOwner::Author,
        }
    }
}

/// Structured verification error designed to feed straight back into an AI synthesis agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(deny_unknown_fields)]
#[error("[{code:?}] {message}")]
pub struct Diagnostic {
    pub code: DiagCode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instruction: Option<String>,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repair_hint: Option<String>,
}

impl Diagnostic {
    pub fn simple(
        code: DiagCode,
        message: impl Into<String>,
        repair_hint: Option<&str>,
    ) -> Self {
        Self {
            code,
            byte_offset: None,
            instruction: None,
            message: message.into(),
            expected: None,
            actual: None,
            repair_hint: repair_hint.map(|s| s.to_string()),
        }
    }

    pub fn at_insn(
        code: DiagCode,
        byte_offset: usize,
        instruction: impl Into<String>,
        message: impl Into<String>,
        expected: Option<String>,
        actual: Option<String>,
        repair_hint: Option<&str>,
    ) -> Self {
        Self {
            code,
            byte_offset: Some(byte_offset),
            instruction: Some(instruction.into()),
            message: message.into(),
            expected,
            actual,
            repair_hint: repair_hint.map(|s| s.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SafetyStatus {
    Proven,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminationStatus {
    /// Function has no loops, or every loop carries a strictly decreasing nonnegative variant.
    Proven,
    /// At least one loop lacked a declared termination variant (requires timeout sandbox).
    Unproven,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status")]
pub enum EquivalenceStatus {
    Unchecked,
    DiffTested { cases: usize, seed: u64 },
}

impl<'de> Deserialize<'de> for EquivalenceStatus {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EquivalenceStatusVisitor;
        impl<'de> serde::de::Visitor<'de> for EquivalenceStatusVisitor {
            type Value = EquivalenceStatus;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object representing EquivalenceStatus")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut status: Option<String> = None;
                let mut cases: Option<usize> = None;
                let mut seed: Option<u64> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "status" => {
                            if status.is_some() {
                                return Err(serde::de::Error::duplicate_field("status"));
                            }
                            status = Some(map.next_value()?);
                        }
                        "cases" => {
                            if cases.is_some() {
                                return Err(serde::de::Error::duplicate_field("cases"));
                            }
                            cases = Some(map.next_value()?);
                        }
                        "seed" => {
                            if seed.is_some() {
                                return Err(serde::de::Error::duplicate_field("seed"));
                            }
                            seed = Some(map.next_value()?);
                        }
                        other => {
                            return Err(serde::de::Error::unknown_field(other, &["status", "cases", "seed"]));
                        }
                    }
                }
                match status.as_deref() {
                    Some("Unchecked") => {
                        if cases.is_some() {
                            return Err(serde::de::Error::unknown_field("cases", &["status"]));
                        }
                        if seed.is_some() {
                            return Err(serde::de::Error::unknown_field("seed", &["status"]));
                        }
                        Ok(EquivalenceStatus::Unchecked)
                    }
                    Some("DiffTested") => Ok(EquivalenceStatus::DiffTested {
                        cases: cases.ok_or_else(|| serde::de::Error::missing_field("cases"))?,
                        seed: seed.ok_or_else(|| serde::de::Error::missing_field("seed"))?,
                    }),
                    Some(other) => Err(serde::de::Error::unknown_variant(other, &["Unchecked", "DiffTested"])),
                    None => Err(serde::de::Error::missing_field("status")),
                }
            }
        }
        deserializer.deserialize_map(EquivalenceStatusVisitor)
    }
}

/// Immutable proof-of-admission certificate emitted by `kproof-verify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationCertificate {
    pub cache_key: String,
    pub code_sha256: String,
    pub contract_sha256: String,
    pub proof_sha256: String,
    pub policy_version: String,
    #[serde(default)]
    pub arch: Arch,
    pub abi: Abi,
    pub required_features: Vec<CpuFeature>,
    pub instruction_count: usize,
    pub code_bytes: usize,
    pub loop_count: usize,
    pub safety: SafetyStatus,
    pub termination: TerminationStatus,
    pub equivalence: EquivalenceStatus,
}

/// Serialized binary module combining raw machine bytes, contract, and untrusted proof hints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateArtifact {
    #[serde(default)]
    pub arch: Arch,
    pub contract: Contract,
    pub code_hex: String,
    #[serde(default)]
    pub proof_map: ProofMap,
}

impl CandidateArtifact {
    pub fn from_bytes(contract: Contract, bytes: &[u8], proof_map: ProofMap) -> Self {
        let arch = contract.arch();
        Self {
            arch,
            contract,
            code_hex: hex::encode(bytes),
            proof_map,
        }
    }

    pub fn validate(&self) -> Result<(), Diagnostic> {
        if self.arch != self.contract.arch() {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "candidate artifact arch '{}' does not match contract ABI '{}' (expected arch '{}')",
                    self.arch,
                    self.contract.abi,
                    self.contract.arch()
                ),
                Some("set candidate artifact arch to match contract.abi"),
            ));
        }
        self.contract.validate()
    }

    pub fn decode_bytes(&self) -> Result<Vec<u8>, Diagnostic> {
        if self.arch != self.contract.arch() {
            return Err(Diagnostic::simple(
                DiagCode::InvalidContract,
                format!(
                    "candidate artifact arch '{}' does not match contract ABI '{}' (expected arch '{}')",
                    self.arch,
                    self.contract.abi,
                    self.contract.arch()
                ),
                Some("set candidate artifact arch to match contract.abi"),
            ));
        }
        const MAX_CODE_HEX_LEN: usize = 65_536 * 2;
        if self.code_hex.len() > MAX_CODE_HEX_LEN {
            return Err(Diagnostic::simple(
                DiagCode::CodeTooLarge,
                format!(
                    "candidate artifact code_hex length {} exceeds maximum allowed ({MAX_CODE_HEX_LEN})",
                    self.code_hex.len()
                ),
                Some("keep raw machine code <= 65536 bytes"),
            ));
        }
        hex::decode(&self.code_hex).map_err(|e| {
            Diagnostic::simple(
                DiagCode::DecodeError,
                format!("invalid hex in candidate artifact: {e}"),
                Some("encode raw bytes as lowercase hex"),
            )
        })
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn sha256_json<T: Serialize>(value: &T) -> String {
    let serialized = serde_json::to_vec(value).expect("spec types must always serialize");
    sha256_bytes(&serialized)
}

/// Composite content-addressed key covering exact bytes, contract, proof map, ABI, and policy version.
pub fn composite_cache_key(code: &[u8], contract: &Contract, proof_map: &ProofMap) -> String {
    let mut hasher = Sha256::new();
    hasher.update(POLICY_VERSION.as_bytes());
    hasher.update(b"\0");
    hasher.update(contract.abi.to_string().as_bytes());
    hasher.update(b"\0");
    hasher.update(sha256_bytes(code).as_bytes());
    hasher.update(b"\0");
    hasher.update(sha256_json(contract).as_bytes());
    hasher.update(b"\0");
    hasher.update(sha256_json(proof_map).as_bytes());
    hex::encode(hasher.finalize())
}
