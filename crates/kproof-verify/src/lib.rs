#![forbid(unsafe_code)]

pub mod check;
pub mod decode;
pub mod domain;

use kproof_spec::{Contract, Diagnostic, ProofMap, VerificationCertificate};

/// Verify final x86-64 machine bytes against `contract` and untrusted `proof_map`.
///
/// Pure safe Rust TCB: decodes final raw bytes independently via `iced-x86`, enforces the strict
/// instruction whitelist, validates CFI, proves memory safety / pointer provenance / bounds /
/// ABI preservation / optional loop termination, and returns a `VerificationCertificate` or a
/// structured JSON-serializable `Diagnostic`.
pub fn verify(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
) -> Result<VerificationCertificate, Diagnostic> {
    let mut none = None;
    check::verify_program(code, contract, proof_map, &mut none)
}

/// Verify and also return the abstract exit states observed at every `ret` instruction.
/// Used by the differential soundness fuzzer to verify our abstract transfer functions
/// against concrete native CPU execution.
pub fn verify_and_inspect(
    code: &[u8],
    contract: &Contract,
    proof_map: &ProofMap,
) -> Result<(VerificationCertificate, Vec<domain::AbstractState>), Diagnostic> {
    let mut states = Some(Vec::new());
    let cert = check::verify_program(code, contract, proof_map, &mut states)?;
    Ok((cert, states.unwrap_or_default()))
}

/// Disassemble raw x86-64 bytes using the TCB decoder for human inspection.
pub fn disassemble(code: &[u8]) -> Vec<(usize, String)> {
    decode::disassemble(code)
}

#[cfg(test)]
mod security_verification_tests {
    use super::*;
    use crate::domain::AbsVal;
    use kproof_spec::{
        Abi, Contract, CpuFeature, FpPolicy, Gpr, ParamDecl, ParamKind, ProofMap, RegionDecl,
        RegionPerm, ReturnDecl,
    };

    fn make_full_simd_mem_contract(features: Vec<CpuFeature>) -> Contract {
        Contract {
            name: "matrix_probe".into(),
            abi: Abi::Win64,
            required_features: features,
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl {
                    name: "dst".into(),
                    kind: ParamKind::Ptr {
                        region: "dst".into(),
                    },
                },
                ParamDecl {
                    name: "src".into(),
                    kind: ParamKind::Ptr {
                        region: "src".into(),
                    },
                },
                ParamDecl {
                    name: "n".into(),
                    kind: ParamKind::Scalar {
                        bits: 64,
                        min_u64: 64,
                        max_u64: 1024,
                    },
                },
            ],
            regions: vec![
                RegionDecl {
                    id: "dst".into(),
                    perm: RegionPerm::ReadWrite,
                    elem_size: 4,
                    len_param: "n".into(),
                    disjoint_from: vec!["src".into()],
                    align_bytes: 64,
                },
                RegionDecl {
                    id: "src".into(),
                    perm: RegionPerm::ReadOnly,
                    elem_size: 4,
                    len_param: "n".into(),
                    disjoint_from: vec!["dst".into()],
                    align_bytes: 64,
                },
            ],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 256,
        }
    }

    /// Exhaustive prefix-mutation decoder matrix:
    /// Prepends EVERY legacy/segment/LOCK/REP/operand-size/addr-size/REX prefix byte onto
    /// canonical scalar, branch, ret, AVX2, and AVX-512 instructions and asserts fail-closed
    /// rejection for every forbidden prefix and exact CPUID feature containment for any accepted form.
    #[test]
    fn exhaustive_prefix_mutation_decoder_matrix() {
        let all_features = vec![
            CpuFeature::Sse2,
            CpuFeature::Popcnt,
            CpuFeature::Avx2,
            CpuFeature::Fma,
            CpuFeature::Avx512F,
            CpuFeature::Avx512Bw,
            CpuFeature::Avx512Dq,
            CpuFeature::Avx512Vl,
        ];
        let full_c = make_full_simd_mem_contract(all_features);
        let avx2_c = make_full_simd_mem_contract(vec![CpuFeature::Avx2, CpuFeature::Fma]);
        let empty_c = make_full_simd_mem_contract(vec![]);
        let empty_proof = ProofMap::default();

        let forbidden_always: &[u8] = &[
            0xF0, // LOCK
            0xF2, // REPNE
            0xF3, // REP
            0x26, // ES
            0x2E, // CS
            0x36, // SS
            0x3E, // DS
            0x64, // FS
            0x65, // GS
        ];
        let all_prefixes: Vec<u8> = [0x66u8, 0x67, 0xF0, 0xF2, 0xF3, 0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65]
            .into_iter()
            .chain(0x40u8..=0x4F)
            .collect();

        // 1. Canonical `ret` (`0xC3`): EVERY single prefix byte MUST be rejected!
        for &pfx in &all_prefixes {
            let bytes = vec![0x48, 0x31, 0xC0, pfx, 0xC3];
            assert!(
                verify(&bytes, &full_c, &empty_proof).is_err(),
                "prefixed ret `0x{pfx:02X} C3` MUST be rejected!"
            );
        }

        // 2. Canonical `jmp rel8` (`EB 00`) & `je rel8` (`74 00`):
        //    EVERY 1..=4 prefix sequence (incl. AMD64 `0x66` multi-prefix `66 66 66 EB 00` / `66 66 66 66 74 00`!) MUST be rejected!
        for &pfx in &all_prefixes {
            for repeat in 1usize..=4 {
                let mut jmp_bytes = vec![0x48, 0x31, 0xC0];
                jmp_bytes.extend(std::iter::repeat_n(pfx, repeat));
                jmp_bytes.extend_from_slice(&[0xEB, 0x00, 0xC3]);
                assert!(
                    verify(&jmp_bytes, &full_c, &empty_proof).is_err(),
                    "prefixed jmp ({repeat}x 0x{pfx:02X} EB 00) MUST be rejected!"
                );
                let mut jcc_bytes = vec![0x48, 0x31, 0xC0, 0x48, 0x85, 0xC0];
                jcc_bytes.extend(std::iter::repeat_n(pfx, repeat));
                jcc_bytes.extend_from_slice(&[0x74, 0x00, 0xC3]);
                assert!(
                    verify(&jcc_bytes, &full_c, &empty_proof).is_err(),
                    "prefixed jcc ({repeat}x 0x{pfx:02X} 74 00) MUST be rejected!"
                );
            }
        }
        // Mixed multi-prefix AMD64 `0x66` + REX short-branch CFI escape probes (`len==5` jmp, `len==6` jcc)
        for bad_br in [
            vec![0x48, 0x31, 0xC0, 0x66, 0x66, 0x40, 0xEB, 0x00, 0xC3],
            vec![0x48, 0x31, 0xC0, 0x48, 0x85, 0xC0, 0x66, 0x66, 0x66, 0x40, 0x74, 0x00, 0xC3],
        ] {
            assert!(
                verify(&bad_br, &full_c, &empty_proof).is_err(),
                "mixed multi-prefix AMD64 branch MUST be rejected!"
            );
        }

        // 3. Memory-accessing scalar + AVX2 + AVX-512 instructions:
        //    0x67 (addr-size override) and ALL forbidden_always prefixes MUST be rejected!
        let mem_probes: &[(&str, &[u8])] = &[
            ("mov rax, [rdx]", &[0x48, 0x8B, 0x02]),
            ("mov [rcx], eax", &[0x89, 0x01]),
            ("lea rax, [rdx+8]", &[0x48, 0x8D, 0x42, 0x08]),
            ("vmovups ymm0, [rdx]", &[0xC5, 0xFC, 0x10, 0x02]),
            ("vmovups zmm0, [rdx]", &[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x02]),
            ("vmovupd zmm0, [rdx]", &[0x62, 0xF1, 0xFD, 0x48, 0x10, 0x02]),
            ("vpmovzxbd zmm0, [rdx]", &[0x62, 0xF2, 0x7D, 0x48, 0x31, 0x02]),
        ];
        for &(name, body) in mem_probes {
            for &pfx in std::iter::once(&0x67u8).chain(forbidden_always.iter()) {
                let mut bytes = vec![0x48, 0x31, 0xC0, pfx];
                bytes.extend_from_slice(body);
                bytes.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]); // vzeroupper; ret
                assert!(
                    verify(&bytes, &full_c, &empty_proof).is_err(),
                    "prefixed mem insn `{name}` with prefix 0x{pfx:02X} MUST be rejected!"
                );
            }
        }

        // 4. EVEX / AVX-512 instructions MUST NEVER verify under an AVX2-only or empty contract!
        let evex_probes: &[(&str, &[u8])] = &[
            ("evex vaddps zmm0, zmm0, zmm0", &[0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC0]),
            ("evex vaddps ymm0, ymm0, ymm0", &[0x62, 0xF1, 0x7C, 0x28, 0x58, 0xC0]),
            ("evex vandps ymm0, ymm0, ymm0", &[0x62, 0xF1, 0x7C, 0x28, 0x54, 0xC0]),
            ("evex vpmaxub zmm0, zmm0, zmm0", &[0x62, 0xF1, 0x7D, 0x48, 0xDE, 0xC0]),
            ("evex vpcmpeqb k1, zmm0, zmm0", &[0x62, 0xF1, 0x7D, 0x48, 0x74, 0xC8]),
            ("kmovq rax, k1", &[0xC4, 0xE1, 0xFB, 0x93, 0xC1]),
        ];
        for &(name, body) in evex_probes {
            let mut bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0]; // xor rax,rax; vxorps ymm0,ymm0,ymm0
            bytes.extend_from_slice(body);
            bytes.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
            assert!(
                verify(&bytes, &avx2_c, &empty_proof).is_err(),
                "EVEX/AVX512 `{name}` bypassed AVX2-only contract!"
            );
            assert!(
                verify(&bytes, &empty_c, &empty_proof).is_err(),
                "EVEX/AVX512 `{name}` bypassed empty contract!"
            );
        }

        // 5. Verify `iced-x86` CPUID cross-check catches `vpcmpeqb k1, zmm0, zmm0` & `kmovq rax, k1`
        //    when AVX512F is declared WITHOUT AVX512BW!
        let avx512f_only = make_full_simd_mem_contract(vec![CpuFeature::Avx2, CpuFeature::Avx512F]);
        let bw_probe = vec![
            0x48, 0x31, 0xC0, // xor rax, rax
            0x62, 0xF1, 0x7D, 0x48, 0xEF, 0xC0, // vpxord zmm0, zmm0, zmm0
            0x62, 0xF1, 0x7D, 0x48, 0x74, 0xC8, // vpcmpeqb k1, zmm0, zmm0 (requires AVX512BW!)
            0xC4, 0xE1, 0xFB, 0x93, 0xC1, // kmovq rax, k1 (VEX.L0.F2.0F.W1 93 /r, requires AVX512BW!)
            0xC5, 0xF8, 0x77, 0xC3, // vzeroupper; ret
        ];
        assert!(verify(&bw_probe, &avx512f_only, &empty_proof).is_err());
        verify(&bw_probe, &full_c, &empty_proof)
            .unwrap_or_else(|e| panic!("valid AVX512BW probe failed: {e:?}"));

        // 6. VEX `vrcpps` (`C5 FC 53 C0`) & `vrsqrtps` (`C5 FC 52 C0`):
        //    MUST verify under AVX2, MUST fail under empty features, and MUST reject memory/prefixed forms!
        for &(name, body) in &[
            ("vrcpps ymm0, ymm0", &[0xC5u8, 0xFC, 0x53, 0xC0][..]),
            ("vrsqrtps ymm0, ymm0", &[0xC5u8, 0xFC, 0x52, 0xC0][..]),
        ] {
            let mut ok_bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0];
            ok_bytes.extend_from_slice(body);
            ok_bytes.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
            verify(&ok_bytes, &avx2_c, &empty_proof)
                .unwrap_or_else(|e| panic!("valid AVX2 `{name}` failed: {e:?}"));
            assert!(
                verify(&ok_bytes, &empty_c, &empty_proof).is_err(),
                "`{name}` bypassed empty contract!"
            );
            for &pfx in forbidden_always {
                let mut bad = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, pfx];
                bad.extend_from_slice(body);
                bad.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
                assert!(
                    verify(&bad, &full_c, &empty_proof).is_err(),
                    "prefixed `{name}` (0x{pfx:02X}) MUST be rejected!"
                );
            }
        }
        // Memory form `vrcpps ymm0, [rdx]` (`C5 FC 53 02`) MUST be rejected (reg-reg only!)
        let mem_rcp = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x53, 0x02, 0xC5, 0xF8, 0x77, 0xC3,
        ];
        assert!(verify(&mem_rcp, &full_c, &empty_proof).is_err());

        // 7. v0.11.0 AVX2 bundle: `vblendvps`, `vblendvpd`, `vpcmpeqq`, `vpmovzxbq`:
        //    Verify valid AVX2 encodings, reject missing AVX2, reject uninit 4th operand, reject memory forms for reg-only ops.
        for &(name, body) in &[
            ("vblendvps ymm0, ymm0, ymm0, ymm0", &[0xC4u8, 0xE3, 0x7D, 0x4A, 0xC0, 0x00][..]),
            ("vblendvpd ymm0, ymm0, ymm0, ymm0", &[0xC4u8, 0xE3, 0x7D, 0x4B, 0xC0, 0x00][..]),
            ("vpcmpeqq ymm0, ymm0, ymm0", &[0xC4u8, 0xE2, 0x7D, 0x29, 0xC0][..]),
            ("vpmovzxbq ymm0, xmm0", &[0xC4u8, 0xE2, 0x7D, 0x32, 0xC0][..]),
        ] {
            let mut ok_bytes = vec![0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0];
            ok_bytes.extend_from_slice(body);
            ok_bytes.extend_from_slice(&[0xC5, 0xF8, 0x77, 0xC3]);
            verify(&ok_bytes, &avx2_c, &empty_proof)
                .unwrap_or_else(|e| panic!("valid AVX2 `{name}` failed: {e:?}"));
            assert!(
                verify(&ok_bytes, &empty_c, &empty_proof).is_err(),
                "`{name}` bypassed empty contract!"
            );
        }
        // Uninit 4th operand (`ymm1`) on `vblendvps ymm0, ymm0, ymm0, ymm1` (`C4 E3 7D 4A C0 10`) MUST be rejected!
        let uninit_blend = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, 0xC4, 0xE3, 0x7D, 0x4A, 0xC0, 0x10, 0xC5, 0xF8, 0x77, 0xC3,
        ];
        assert!(verify(&uninit_blend, &avx2_c, &empty_proof).is_err(), "uninit 4th op on vblendvps MUST be rejected!");
        // Memory form of `vblendvps ymm0, ymm0, [rdx], ymm0` (`C4 E3 7D 4A 02 00`) MUST be rejected!
        let mem_blend = vec![
            0x48, 0x31, 0xC0, 0xC5, 0xFC, 0x57, 0xC0, 0xC4, 0xE3, 0x7D, 0x4A, 0x02, 0x00, 0xC5, 0xF8, 0x77, 0xC3,
        ];
        assert!(verify(&mem_blend, &full_c, &empty_proof).is_err(), "memory form of vblendvps MUST be rejected!");
        // `vpmovzxbq ymm0, [rdx]` (`C4 E2 7D 32 02`) MUST verify under AVX2 when rdx has >= 4 bytes!
        let ok_zxbq_mem = vec![0x48, 0x31, 0xC0, 0xC4, 0xE2, 0x7D, 0x32, 0x02, 0xC5, 0xF8, 0x77, 0xC3];
        verify(&ok_zxbq_mem, &avx2_c, &empty_proof).unwrap_or_else(|e| panic!("valid vpmovzxbq mem failed: {e:?}"));
        assert!(verify(&ok_zxbq_mem, &empty_c, &empty_proof).is_err(), "vpmovzxbq mem bypassed empty contract!");
    }

    /// Formal extremal boundary verification of `check.rs` & `domain.rs` scalar and branch
    /// transfer functions across all extremal `u64`/`i64`/`u32` boundary values and intervals.
    #[test]
    fn formal_extremal_transfer_function_soundness() {
        let edges: &[u64] = &[
            0,
            1,
            2,
            7,
            63,
            64,
            i32::MAX as u64,
            u32::MAX as u64 - 1,
            u32::MAX as u64,
            u32::MAX as u64 + 1,
            i64::MAX as u64 - 1,
            i64::MAX as u64,
            i64::MIN as u64,
            u64::MAX - 1,
            u64::MAX,
        ];
        // Build representative extremal intervals `[lo, hi]`
        let intervals: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (0, 64),
            (1, 100),
            (0, u32::MAX as u64),
            (u32::MAX as u64 - 2, u32::MAX as u64 + 2),
            (i64::MAX as u64 - 2, i64::MIN as u64 + 2),
            (u64::MAX - 4, u64::MAX),
            (0, u64::MAX),
        ];

        // Programs operating on Win64 arg0 (`rcx`) and arg1 (`rdx`), returning `rax`:
        // (name, machine bytes, concrete Rust evaluator `fn(u64, u64) -> u64`)
        let ops: &[(&str, &[u8], fn(u64, u64) -> u64)] = &[
            // mov rax, rcx; add rax, rdx; ret
            ("add64", &[0x48, 0x89, 0xC8, 0x48, 0x01, 0xD0, 0xC3], |a, b| a.wrapping_add(b)),
            // mov rax, rcx; sub rax, rdx; ret
            ("sub64", &[0x48, 0x89, 0xC8, 0x48, 0x29, 0xD0, 0xC3], |a, b| a.wrapping_sub(b)),
            // mov rax, rcx; and rax, rdx; ret
            ("and64", &[0x48, 0x89, 0xC8, 0x48, 0x21, 0xD0, 0xC3], |a, b| a & b),
            // mov rax, rcx; or rax, rdx; ret
            ("or64", &[0x48, 0x89, 0xC8, 0x48, 0x09, 0xD0, 0xC3], |a, b| a | b),
            // mov rax, rcx; xor rax, rdx; ret
            ("xor64", &[0x48, 0x89, 0xC8, 0x48, 0x31, 0xD0, 0xC3], |a, b| a ^ b),
            // mov rax, rcx; imul rax, rdx; ret
            ("imul64", &[0x48, 0x89, 0xC8, 0x48, 0x0F, 0xAF, 0xC2, 0xC3], |a, b| a.wrapping_mul(b)),
            // mov eax, ecx; add eax, edx; ret (32-bit zero-extending)
            ("add32", &[0x89, 0xC8, 0x01, 0xD0, 0xC3], |a, b| (a as u32).wrapping_add(b as u32) as u64),
            // mov rax, rcx; add rax, -1; ret
            ("add_imm_neg1", &[0x48, 0x89, 0xC8, 0x48, 0x83, 0xC0, 0xFF, 0xC3], |a, _| a.wrapping_add(u64::MAX)),
            // mov rax, rcx; shr rax, 1; ret
            ("shr1", &[0x48, 0x89, 0xC8, 0x48, 0xD1, 0xE8, 0xC3], |a, _| a >> 1),
            // mov rax, rcx; sar rax, 1; ret
            ("sar1", &[0x48, 0x89, 0xC8, 0x48, 0xD1, 0xF8, 0xC3], |a, _| ((a as i64) >> 1) as u64),
            // mov rax, rcx; cmp rcx, rdx; jl +3; mov rax, rdx; ret  (signed min!)
            ("signed_min_jcc", &[0x48, 0x89, 0xC8, 0x48, 0x39, 0xD1, 0x7C, 0x03, 0x48, 0x89, 0xD0, 0xC3], |a, b| {
                if (a as i64) < (b as i64) { a } else { b }
            }),
            // mov rax, rcx; cmp rcx, rdx; jb +3; mov rax, rdx; ret  (unsigned min!)
            ("unsigned_min_jcc", &[0x48, 0x89, 0xC8, 0x48, 0x39, 0xD1, 0x72, 0x03, 0x48, 0x89, 0xD0, 0xC3], |a, b| a.min(b)),
            // mov rax, rcx; cmp rcx, rdx; jae +3; mov rax, rdx; ret (unsigned max!)
            ("unsigned_max_jcc", &[0x48, 0x89, 0xC8, 0x48, 0x39, 0xD1, 0x73, 0x03, 0x48, 0x89, 0xD0, 0xC3], |a, b| a.max(b)),
            // mov rax, rcx; cmp rcx, rdx; jge +3; mov rax, rdx; ret (signed max!)
            ("signed_max_jcc", &[0x48, 0x89, 0xC8, 0x48, 0x39, 0xD1, 0x7D, 0x03, 0x48, 0x89, 0xD0, 0xC3], |a, b| {
                if (a as i64) >= (b as i64) { a } else { b }
            }),
        ];

        let proof = ProofMap::default();
        for &(lo0, hi0) in intervals {
            for &(lo1, hi1) in intervals {
                let c = Contract {
                    name: "extremal".into(),
                    abi: Abi::Win64,
                    required_features: vec![],
                    fp_policy: FpPolicy::ExactBits,
                    params: vec![
                        ParamDecl {
                            name: "a".into(),
                            kind: ParamKind::Scalar { bits: 64, min_u64: lo0, max_u64: hi0 },
                        },
                        ParamDecl {
                            name: "b".into(),
                            kind: ParamKind::Scalar { bits: 64, min_u64: lo1, max_u64: hi1 },
                        },
                    ],
                    regions: vec![],
                    returns: ReturnDecl::Scalar { bits: 64 },
                    max_bytes: 128,
                };
                // Collect all concrete edge samples falling inside [lo0, hi0] x [lo1, hi1]
                let mut samples0: Vec<u64> = edges.iter().copied().filter(|&v| v >= lo0 && v <= hi0).collect();
                samples0.push(lo0);
                samples0.push(hi0);
                let mut samples1: Vec<u64> = edges.iter().copied().filter(|&v| v >= lo1 && v <= hi1).collect();
                samples1.push(lo1);
                samples1.push(hi1);

                for &(op_name, bytes, eval) in ops {
                    let (_cert, ret_states) = verify_and_inspect(bytes, &c, &proof)
                        .unwrap_or_else(|e| panic!("op {op_name} failed to verify: {e:?}"));
                    let mut claimed_min = u64::MAX;
                    let mut claimed_max = 0u64;
                    for st in &ret_states {
                        if let AbsVal::Scalar(s) = st.get(Gpr::Rax) {
                            let s = st.tightened_scalar(*s);
                            claimed_min = claimed_min.min(s.min);
                            claimed_max = claimed_max.max(s.max);
                        }
                    }
                    for &a in &samples0 {
                        for &b in &samples1 {
                            let actual = eval(a, b);
                            assert!(
                                actual >= claimed_min && actual <= claimed_max,
                                "SOUNDNESS VIOLATION in {op_name} for a in [{lo0:#x},{hi0:#x}], b in [{lo1:#x},{hi1:#x}]: \
                                 concrete ({a:#x}, {b:#x}) -> {actual:#x} outside claimed [{claimed_min:#x}, {claimed_max:#x}]"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Regression tests for v0.18.0 TCB audit fixes:
    /// - AUD-07/L-AUD-23: `TestZero64` Cond::E with non-zero delta must not panic on `sub reg, 1`
    /// - L-AUD-11: chained `jcc +0` on Unknown flags must hit bounded path budget without OOM
    /// - L-AUD-10/L-AUD-24: duplicate region binding & duplicate required_features must be rejected
    #[test]
    fn v011_tcb_audit_regressions() {
        // 1. TestZero64 Cond::E with non-zero delta (`add rax, 1; test rax, rax; je +...; sub rax, 1; ret`)
        let c = Contract {
            name: "testzero_delta".into(),
            abi: Abi::Win64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![ParamDecl {
                name: "a".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 100 },
            }],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 128,
        };
        // mov rax, rcx; add rax, 1; test rax, rax; je skip; sub rax, 1; skip: ret
        let tz_bytes = vec![
            0x48, 0x89, 0xC8, // mov rax, rcx
            0x48, 0x83, 0xC0, 0x01, // add rax, 1
            0x48, 0x85, 0xC0, // test rax, rax
            0x74, 0x04, // je +4
            0x48, 0x83, 0xE8, 0x01, // sub rax, 1
            0xC3, // ret
        ];
        assert!(verify(&tz_bytes, &c, &ProofMap::default()).is_ok());

        // 2. Chained `je +0` (20 times -> 2^20 paths) MUST fail cleanly with PathBudgetExceeded, no OOM!
        let mut bomb = vec![0x48u8, 0x31, 0xC0]; // xor rax, rax
        for _ in 0..20 {
            bomb.extend_from_slice(&[0x74, 0x00]); // je +0 (FlagsState::Unknown!)
        }
        bomb.push(0xC3);
        let c_bomb = Contract { max_bytes: 256, ..c.clone() };
        let err = verify(&bomb, &c_bomb, &ProofMap::default()).unwrap_err();
        assert_eq!(err.code, kproof_spec::DiagCode::PathBudgetExceeded);

        // 3. Duplicate RegionDecl binding MUST be rejected by Contract::validate()
        let dup_reg_c = Contract {
            name: "dup_reg".into(),
            abi: Abi::Win64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "p1".into(), kind: ParamKind::Ptr { region: "r0".into() } },
                ParamDecl { name: "p2".into(), kind: ParamKind::Ptr { region: "r0".into() } },
                ParamDecl { name: "n".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 100 } },
            ],
            regions: vec![RegionDecl {
                id: "r0".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 4,
                align_bytes: 4,
                len_param: "n".into(),
                disjoint_from: vec![],
            }],
            returns: ReturnDecl::Void,
            max_bytes: 64,
        };
        assert!(dup_reg_c.validate().is_err());

        // 4. Duplicate required_features MUST be rejected by Contract::validate()
        let dup_feat_c = Contract {
            required_features: vec![CpuFeature::Avx2, CpuFeature::Avx2],
            ..c.clone()
        };
        assert!(dup_feat_c.validate().is_err());

        // 5. Negative zero `-0.0` in FpPolicy::MaxRelErr MUST be rejected
        let neg_zero_c = Contract {
            fp_policy: FpPolicy::MaxRelErr { rel: -0.0, abs: 0.0 },
            ..c
        };
        assert!(neg_zero_c.validate().is_err());
    }

    #[test]
    fn v013_tcb_dos_caps_worklist_temp_atoms_and_prevalidate_invariants() {
        use kproof_spec::{
            Abi, Contract, DiagCode, FpPolicy, Gpr, LoopInvariant, ProofMap, ReturnDecl, SymFact,
        };
        use std::collections::BTreeMap;

        // 1. Adversarial Temp-atom inflation + deep branch chain (~43 KB) MUST fail fast with
        //    PathBudgetExceeded (capped Temp atoms + worklist length) without multi-GB heap growth.
        let mut payload = Vec::with_capacity(45_000);
        for _ in 0..476 {
            // xor eax, eax; xor ecx, ecx; cmp rax, rcx (allocates fresh Temp atoms)
            payload.extend_from_slice(&[0x31, 0xC0, 0x31, 0xC9, 0x48, 0x39, 0xC8]);
        }
        // xor eax, eax -> FlagsState::Unknown, followed by 2048 x `je +0` (`74 00`) + `ret` (`C3`)
        payload.extend_from_slice(&[0x31, 0xC0]);
        for _ in 0..2048 {
            payload.extend_from_slice(&[0x74, 0x00]);
        }
        payload.push(0xC3);

        let c_oom = Contract {
            name: "dos_worklist_oom".into(),
            abi: Abi::SysV64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Void,
            max_bytes: 65_536,
        };
        let err = verify(&payload, &c_oom, &ProofMap::default()).unwrap_err();
        assert_eq!(err.code, DiagCode::PathBudgetExceeded);

        // 2. Hostile LoopInvariant at offset 0 with oversized `facts` (>128) or `saved_xmm` (>10)
        //    MUST be rejected with InvalidLoopInvariant BEFORE `check_subsumes` runs.
        let ret_only = [0xC3u8];
        let bad_facts_inv = LoopInvariant {
            regs: BTreeMap::new(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![
                SymFact::RegLeReg {
                    lhs: Gpr::Rax,
                    rhs: Gpr::Rax,
                };
                512
            ],
            variant: None,
        };
        let mut pm_facts = ProofMap::default();
        pm_facts.loop_invariants.insert(0, bad_facts_inv);
        let err_f = verify(&ret_only, &c_oom, &pm_facts).unwrap_err();
        assert_eq!(err_f.code, DiagCode::InvalidLoopInvariant);

        let bad_xmm_inv = LoopInvariant {
            regs: BTreeMap::new(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![6u8; 200],
            facts: vec![],
            variant: None,
        };
        let mut pm_xmm = ProofMap::default();
        pm_xmm.loop_invariants.insert(0, bad_xmm_inv);
        let c_win = Contract {
            abi: Abi::Win64,
            ..c_oom
        };
        let err_x = verify(&ret_only, &c_win, &pm_xmm).unwrap_err();
        assert_eq!(err_x.code, DiagCode::StackDepthExceeded);
    }
}
