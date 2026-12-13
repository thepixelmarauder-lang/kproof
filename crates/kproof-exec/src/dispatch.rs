use crate::wx_mem::{MemError, WxCodePage};
use kproof_spec::{
    Abi, Arch, Contract, CpuFeature, CpuTierOverride, Diagnostic, ErrorOwner, ProofMap,
    TerminationStatus, VerificationCertificate,
};

/// Returns true iff the compiled host CPU architecture matches `arch`.
pub fn host_matches_arch(arch: Arch) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(arch, Arch::X86_64)
    }
    #[cfg(target_arch = "aarch64")]
    {
        matches!(arch, Arch::Aarch64)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = arch;
        false
    }
}

/// Query live host CPU ISA support for a declared `CpuFeature`.
pub fn host_supports(feat: CpuFeature) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match feat {
            CpuFeature::Sse2 => std::is_x86_feature_detected!("sse2"),
            CpuFeature::Popcnt => std::is_x86_feature_detected!("popcnt"),
            CpuFeature::Bmi1 => std::is_x86_feature_detected!("bmi1"),
            CpuFeature::Lzcnt => std::is_x86_feature_detected!("lzcnt"),
            CpuFeature::F16c => std::is_x86_feature_detected!("f16c"),
            CpuFeature::Avx2 => std::is_x86_feature_detected!("avx2"),
            CpuFeature::Fma => std::is_x86_feature_detected!("fma"),
            CpuFeature::Avx512F => std::is_x86_feature_detected!("avx512f"),
            CpuFeature::Avx512Bw => std::is_x86_feature_detected!("avx512bw"),
            CpuFeature::Avx512Dq => std::is_x86_feature_detected!("avx512dq"),
            CpuFeature::Avx512Vl => std::is_x86_feature_detected!("avx512vl"),
            CpuFeature::Neon
            | CpuFeature::ArmFp16
            | CpuFeature::ArmSve
            | CpuFeature::ArmSve2 => false,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match feat {
            CpuFeature::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            CpuFeature::ArmFp16 => std::arch::is_aarch64_feature_detected!("fp16"),
            CpuFeature::ArmSve => std::arch::is_aarch64_feature_detected!("sve"),
            CpuFeature::ArmSve2 => std::arch::is_aarch64_feature_detected!("sve2"),
            _ => false,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = feat;
        false
    }
}

/// Query host CPU ISA support capped by a `CpuTierOverride` (for testing AVX2/Scalar fallbacks).
pub fn host_supports_with_override(feat: CpuFeature, tier: CpuTierOverride) -> bool {
    let allowed = match tier {
        CpuTierOverride::Auto | CpuTierOverride::Avx512 => true,
        CpuTierOverride::Avx2 => !matches!(
            feat,
            CpuFeature::Avx512F
                | CpuFeature::Avx512Bw
                | CpuFeature::Avx512Dq
                | CpuFeature::Avx512Vl
                | CpuFeature::ArmSve
                | CpuFeature::ArmSve2
        ),
        CpuTierOverride::Scalar => matches!(
            feat,
            CpuFeature::Sse2
                | CpuFeature::Popcnt
                | CpuFeature::Bmi1
                | CpuFeature::Lzcnt
                | CpuFeature::Neon
        ),
    };
    allowed && host_supports(feat)
}

pub fn host_supports_all(features: &[CpuFeature]) -> bool {
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = features;
        false
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        features.iter().all(|&f| host_supports(f))
    }
}

pub fn host_supports_all_with_override(features: &[CpuFeature], tier: CpuTierOverride) -> bool {
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (features, tier);
        false
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        features
            .iter()
            .all(|&f| host_supports_with_override(f, tier))
    }
}

/// Rank a feature set from highest SIMD tier (AVX-512 / SVE2) down to portable scalar (deduplicated).
fn feature_tier_score(features: &[CpuFeature]) -> u32 {
    let mut seen_mask = 0u32;
    let mut score = 0u32;
    for &f in features {
        let (bit, pts) = match f {
            CpuFeature::Sse2 => (1u32 << 0, 1u32),
            CpuFeature::Popcnt => (1u32 << 1, 2u32),
            CpuFeature::Bmi1 => (1u32 << 8, 2u32),
            CpuFeature::Lzcnt => (1u32 << 9, 2u32),
            CpuFeature::F16c => (1u32 << 10, 5u32),
            CpuFeature::Avx2 => (1u32 << 2, 10u32),
            CpuFeature::Fma => (1u32 << 3, 15u32),
            CpuFeature::Avx512F => (1u32 << 4, 100u32),
            CpuFeature::Avx512Bw => (1u32 << 5, 20u32),
            CpuFeature::Avx512Dq => (1u32 << 6, 20u32),
            CpuFeature::Avx512Vl => (1u32 << 7, 20u32),
            CpuFeature::Neon => (1u32 << 14, 1u32),
            CpuFeature::ArmFp16 => (1u32 << 15, 10u32),
            CpuFeature::ArmSve => (1u32 << 19, 80u32),
            CpuFeature::ArmSve2 => (1u32 << 20, 100u32),
        };
        if (seen_mask & bit) == 0 {
            seen_mask |= bit;
            score += pts;
        }
    }
    score
}

#[derive(Debug, thiserror::Error)]
pub enum DispatchError {
    #[error("verification failed: {0}")]
    Verify(#[from] Diagnostic),
    #[error("W^X load failed: {0}")]
    Mem(#[from] MemError),
    #[error("no candidate variant is supported by the host CPU")]
    NoSupportedVariant,
    #[error("kernel termination was not statically proven (TerminationStatus::Unproven); direct in-process execution refused")]
    UnprovenTermination,
}

impl DispatchError {
    /// Classify which layer owns remediation for this verification/load failure.
    pub fn owner(&self) -> ErrorOwner {
        match self {
            DispatchError::Verify(d) => d.code.owner(),
            DispatchError::Mem(_) | DispatchError::NoSupportedVariant => ErrorOwner::HostPolicy,
            DispatchError::UnprovenTermination => ErrorOwner::Verifier,
        }
    }
}

/// A verified, immutable, W^X executable kernel held in memory ready for zero-overhead calls.
/// All metadata fields are private and read-only to prevent contract/ABI/certificate tampering.
pub struct VerifiedKernel {
    name: String,
    abi: Abi,
    certificate: VerificationCertificate,
    contract: Contract,
    page: WxCodePage,
}

impl VerifiedKernel {
    /// Verify bytes through the TCB, confirm host CPU supports the target architecture & all
    /// declared features, and load W^X. Callers MUST dispatch using [`VerifiedKernel::abi()`]
    /// (e.g. `call_*(page.code_ptr(), vk.abi(), ...)`); for strict host-C-ABI callers, use
    /// [`VerifiedKernel::verify_and_load_native`].
    pub fn verify_and_load(
        code: &[u8],
        contract: &Contract,
        proof_map: &ProofMap,
    ) -> Result<Self, DispatchError> {
        let cert = kproof_verify::verify(code, contract, proof_map)?;
        if cert.termination != TerminationStatus::Proven {
            return Err(DispatchError::UnprovenTermination);
        }
        if !host_matches_arch(contract.arch()) || !host_supports_all(&contract.required_features) {
            return Err(DispatchError::NoSupportedVariant);
        }
        // SAFETY: `kproof_verify::verify` accepted `code` under `contract` and `host_supports_all`
        // confirmed the live CPU supports every required ISA extension. `.rodata` is mapped RO (NX).
        let page = unsafe { WxCodePage::load_split(code, proof_map.rodata_offset)? };
        crate::wx_mem::register_perf_map_symbol(&contract.name, page.code_ptr(), page.code_len());
        Ok(Self {
            name: contract.name.clone(),
            abi: contract.abi,
            certificate: cert,
            contract: contract.clone(),
            page,
        })
    }

    /// Strict native-ABI loader: identical to [`VerifiedKernel::verify_and_load`], plus enforces
    /// `contract.abi == Abi::host_native()` so foreign calling conventions (`SysV64` on Windows or
    /// `Win64` on Unix) are rejected before mapping W^X memory.
    pub fn verify_and_load_native(
        code: &[u8],
        contract: &Contract,
        proof_map: &ProofMap,
    ) -> Result<Self, DispatchError> {
        let cert = kproof_verify::verify(code, contract, proof_map)?;
        if cert.termination != TerminationStatus::Proven {
            return Err(DispatchError::UnprovenTermination);
        }
        if contract.abi != Abi::host_native()
            || !host_matches_arch(contract.arch())
            || !host_supports_all(&contract.required_features)
        {
            return Err(DispatchError::NoSupportedVariant);
        }
        // SAFETY: `kproof_verify::verify` accepted `code` under `contract`, `contract.abi` matches
        // the host's native calling convention, and `host_supports_all` confirmed ISA support.
        let page = unsafe { WxCodePage::load_split(code, proof_map.rodata_offset)? };
        crate::wx_mem::register_perf_map_symbol(&contract.name, page.code_ptr(), page.code_len());
        Ok(Self {
            name: contract.name.clone(),
            abi: contract.abi,
            certificate: cert,
            contract: contract.clone(),
            page,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn abi(&self) -> Abi {
        self.abi
    }

    pub fn certificate(&self) -> &VerificationCertificate {
        &self.certificate
    }

    pub fn contract(&self) -> &Contract {
        &self.contract
    }

    pub fn code_page(&self) -> &WxCodePage {
        &self.page
    }
}

/// Multi-variant CPU-feature auto-dispatcher: verifies every candidate variant through `kproof-verify`
/// and selects the highest-tier variant supported by the current bare-metal host CPU.
pub struct KernelDispatcher;

impl KernelDispatcher {
    pub fn select_best<'a>(
        variants: &[(&'a [u8], &'a Contract, &'a ProofMap)],
    ) -> Result<VerifiedKernel, DispatchError> {
        Self::select_best_with_override(variants, CpuTierOverride::Auto)
    }

    pub fn select_best_with_override<'a>(
        variants: &[(&'a [u8], &'a Contract, &'a ProofMap)],
        tier: CpuTierOverride,
    ) -> Result<VerifiedKernel, DispatchError> {
        // Verify ALL candidates first (fail-closed even on fallback variants!), then pick highest
        // supported tier — strictly preferring native host ABI over foreign cross-ABI variants.
        let mut best: Option<(
            (bool, u32),
            &'a [u8],
            &'a Contract,
            Option<usize>,
            VerificationCertificate,
        )> = None;
        for &(code, contract, proof) in variants {
            let cert = kproof_verify::verify(code, contract, proof)?;
            if cert.termination != TerminationStatus::Proven {
                return Err(DispatchError::UnprovenTermination);
            }
            if host_matches_arch(contract.arch())
                && host_supports_all_with_override(&contract.required_features, tier)
            {
                let rank = (
                    contract.abi == Abi::host_native(),
                    feature_tier_score(&contract.required_features),
                );
                if best.as_ref().map_or(true, |(r, _, _, _, _)| rank > *r) {
                    best = Some((rank, code, contract, proof.rodata_offset, cert));
                }
            }
        }
        let Some((_, code, contract, rodata_offset, cert)) = best else {
            return Err(DispatchError::NoSupportedVariant);
        };
        // SAFETY: `code` passed `kproof_verify::verify` under `contract` and matched host CPU tier.
        let page = unsafe { WxCodePage::load_split(code, rodata_offset)? };
        crate::wx_mem::register_perf_map_symbol(&contract.name, page.code_ptr(), page.code_len());
        Ok(VerifiedKernel {
            name: contract.name.clone(),
            abi: contract.abi,
            certificate: cert,
            contract: contract.clone(),
            page,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kproof_spec::{FpPolicy, Gpr, InvariantReg, LoopInvariant, ReturnDecl};
    use std::collections::BTreeMap;

    #[test]
    fn unproven_termination_loop_is_refused_by_direct_loaders() {
        // 0x00: xor eax, eax (31 C0)
        // 0x02: test rax, rax (48 85 C0)  <-- loop header WITHOUT @inv var
        // 0x05: je +2 -> 0x09 (74 02)
        // 0x07: jmp -7 -> 0x02 (EB F9)
        // 0x09: ret (C3)
        let code: &[u8] = &[0x31, 0xC0, 0x48, 0x85, 0xC0, 0x74, 0x02, 0xEB, 0xF9, 0xC3];
        let contract = Contract {
            name: "unproven_loop".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 64,
        };
        let mut regs = BTreeMap::new();
        regs.insert(
            Gpr::Rax,
            InvariantReg::Scalar {
                min_u64: 0,
                max_u64: u64::MAX,
                mod_align: 1,
            },
        );
        let mut loop_invariants = BTreeMap::new();
        loop_invariants.insert(
            2usize,
            LoopInvariant {
                regs,
                vec_regs: vec![],
                mask_regs: vec![],
                saved_stack: vec![],
                saved_xmm: vec![],
                facts: vec![],
                variant: None,
            },
        );
        let proof = ProofMap {
            loop_invariants,
            rodata_offset: None,
        };

        // TCB memory-safety verifies cleanly with `TerminationStatus::Unproven`
        let cert = kproof_verify::verify(code, &contract, &proof)
            .expect("memory-safe loop without variant verifies as Unproven");
        assert_eq!(cert.termination, TerminationStatus::Unproven);

        // Direct in-process W^X loaders MUST refuse `TerminationStatus::Unproven`!
        let err1 = VerifiedKernel::verify_and_load(code, &contract, &proof)
            .err()
            .expect("verify_and_load must reject Unproven termination");
        assert!(matches!(err1, DispatchError::UnprovenTermination), "got {err1:?}");

        let err2 = KernelDispatcher::select_best(&[(code, &contract, &proof)])
            .err()
            .expect("KernelDispatcher must reject Unproven termination");
        assert!(matches!(err2, DispatchError::UnprovenTermination), "got {err2:?}");
    }

    #[test]
    fn v013_live_silicon_execution_bmi1_lzcnt() {
        use crate::call_0;

        // 1. Live BMI1 + LZCNT execution: rax = 0x18 -> blsr -> 0x10 -> tzcnt (=4) + lzcnt (=59) = 63
        if host_supports_all(&[CpuFeature::Bmi1, CpuFeature::Lzcnt]) {
            let code: &[u8] = &[
                0xB8, 0x18, 0x00, 0x00, 0x00,             // mov eax, 0x18
                0xC4, 0xE2, 0xF8, 0xF3, 0xC8,             // blsr rax, rax  (= 0x10)
                0xF3, 0x48, 0x0F, 0xBC, 0xC8,             // tzcnt rcx, rax (= 4)
                0xF3, 0x48, 0x0F, 0xBD, 0xC0,             // lzcnt rax, rax (= 59)
                0x48, 0x01, 0xC8,                         // add rax, rcx   (= 63)
                0xC3,                                     // ret
            ];
            let c = Contract {
                name: "live_bmi1_lzcnt".into(),
                abi: Abi::host(),
                required_features: vec![CpuFeature::Bmi1, CpuFeature::Lzcnt],
                fp_policy: FpPolicy::ExactBits,
                params: vec![],
                regions: vec![],
                returns: ReturnDecl::Scalar { bits: 64 },
                max_bytes: 64,
            };
            let k = VerifiedKernel::verify_and_load(code, &c, &ProofMap::default()).expect("load bmi1");
            assert_eq!(unsafe { call_0(k.page.code_ptr(), Abi::host()) }, 63);
        }
    }

    #[test]
    fn dispatcher_tier_overrides_empty_and_fail_closed_unselected_variant() {
        // 1. Empty variant slice -> NoSupportedVariant
        assert!(matches!(
            KernelDispatcher::select_best(&[]),
            Err(DispatchError::NoSupportedVariant)
        ));
        // 2. CpuTierOverride::Avx2 masks all AVX-512 features; Scalar masks AVX2/FMA/F16C
        assert!(!host_supports_with_override(CpuFeature::Avx512F, CpuTierOverride::Avx2));
        assert!(!host_supports_with_override(CpuFeature::Avx512Bw, CpuTierOverride::Avx2));
        assert!(!host_supports_with_override(CpuFeature::Avx512Dq, CpuTierOverride::Avx2));
        assert!(!host_supports_with_override(CpuFeature::Avx2, CpuTierOverride::Scalar));
        assert!(!host_supports_with_override(CpuFeature::Fma, CpuTierOverride::Scalar));
        assert!(!host_supports_with_override(CpuFeature::F16c, CpuTierOverride::Scalar));

        // 3. Fail-closed: an invalid unselected AVX-512 variant MUST fail select_best_with_override(Scalar)!
        let valid_ret: &[u8] = &[0xC3]; // ret
        let bad_code: &[u8] = &[0x0F, 0x05, 0xC3]; // syscall; ret -> forbidden!
        let c_scalar = Contract {
            name: "valid_scalar".into(),
            abi: Abi::host(),
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        let c_avx512_bad = Contract {
            name: "bad_avx512".into(),
            abi: Abi::host(),
            required_features: vec![CpuFeature::Avx512F],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        let p = ProofMap::default();
        let err = KernelDispatcher::select_best_with_override(
            &[(valid_ret, &c_scalar, &p), (bad_code, &c_avx512_bad, &p)],
            CpuTierOverride::Scalar,
        )
        .err()
        .expect("unselected invalid variant MUST fail closed!");
        assert!(matches!(err, DispatchError::Verify(_)), "got {err:?}");

        // 4. H2: `verify_and_load_native` MUST reject foreign OS ABI, and `select_best` MUST
        //    strictly prefer native host ABI even when a foreign variant has a higher SIMD tier!
        #[cfg(target_arch = "x86_64")]
        {
            let foreign_abi = if cfg!(windows) { Abi::SysV64 } else { Abi::Win64 };
            let c_foreign = Contract {
                name: "foreign_abi_hi".into(),
                abi: foreign_abi,
                required_features: vec![CpuFeature::Avx2],
                fp_policy: FpPolicy::ExactBits,
                params: vec![],
                regions: vec![],
                returns: ReturnDecl::Void,
                max_bytes: 64,
            };
            let err_f = VerifiedKernel::verify_and_load_native(valid_ret, &c_foreign, &p)
                .err()
                .expect("verify_and_load_native MUST reject foreign calling convention");
            assert!(matches!(err_f, DispatchError::NoSupportedVariant), "got {err_f:?}");
            let sel = KernelDispatcher::select_best(&[
                (valid_ret, &c_scalar, &p),
                (valid_ret, &c_foreign, &p),
            ])
            .expect("select_best must prefer native ABI over higher-tier foreign ABI");
            assert_eq!(sel.abi(), Abi::host_native());
        }
    }
}
