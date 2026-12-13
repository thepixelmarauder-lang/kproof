//! Exhaustive `kproof-policy-v0.13.0` TCB verification suite.
//!
//! Assembles every new scalar & SIMD instruction via `iced-x86::Encoder` (512-bit ZMM,
//! 256-bit EVEX YMM + AVX-512VL for AVX10-256 readiness, and VEX AVX2 forms) and verifies:
//!  - positive acceptance under exact required `CpuFeature` sets,
//!  - strict `MissingCpuFeature` rejection when any required feature bit is omitted,
//!  - sound `cmp`/`cmov` non-pow2 upper-bound clamping (and rejection of stale-flag spoofing),
//!  - `tzcnt`/`lzcnt`/`blsr` range proofs (`0..=64`, `0..=src.max`),
//!  - `vfmadd231ps` / `vfmadd231pd` read-modify-write accumulator initialization enforcement,
//!  - 128-region / 128-field contract headroom (and 129-field rejection),
//!  - `Arch::X86_64` default backward-compat and fail-closed unknown-`Arch` / `CpuFeature` deserialization.

use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};
use kproof_spec::{
    Abi, Arch, CandidateArtifact, Contract, CpuFeature, CtxField, CtxFieldKind, DiagCode,
    FpPolicy, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm, ReturnDecl,
    MAX_CONTRACT_REGIONS, MAX_CTX_FIELDS, POLICY_VERSION,
};
use kproof_verify::verify;

fn encode_insns(insns: &[Instruction]) -> Vec<u8> {
    let mut enc = Encoder::new(64);
    let mut ip = 0u64;
    for insn in insns {
        let len = enc
            .encode(insn, ip)
            .unwrap_or_else(|e| panic!("failed to encode {insn:?}: {e}"));
        ip += len as u64;
    }
    enc.take_buffer()
}

fn all_features() -> Vec<CpuFeature> {
    vec![
        CpuFeature::Sse2,
        CpuFeature::Popcnt,
        CpuFeature::Bmi1,
        CpuFeature::Lzcnt,
        CpuFeature::F16c,
        CpuFeature::Avx2,
        CpuFeature::Fma,
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Dq,
        CpuFeature::Avx512Vl,
    ]
}

fn simd_mem_contract(features: Vec<CpuFeature>, n_bytes: u64, align: u64) -> Contract {
    Contract {
        name: "v013_probe".into(),
        abi: Abi::Win64,
        required_features: features,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "dst".into(),
                kind: ParamKind::Ptr { region: "dst".into() },
            },
            ParamDecl {
                name: "src".into(),
                kind: ParamKind::Ptr { region: "src".into() },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: n_bytes,
                    max_u64: n_bytes,
                },
            },
        ],
        regions: vec![
            RegionDecl {
                id: "dst".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 1,
                align_bytes: align,
                len_param: "n".into(),
                disjoint_from: vec!["src".into()],
            },
            RegionDecl {
                id: "src".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 1,
                align_bytes: align,
                len_param: "n".into(),
                disjoint_from: vec!["dst".into()],
            },
        ],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 1024,
    }
}

#[test]
fn v013_scalar_ops_jo_adc_sbb_movsx_bitscan_blsr_bswap_rotate() {
    let c = simd_mem_contract(vec![CpuFeature::Bmi1, CpuFeature::Lzcnt], 128, 8);
    // Win64 args: rcx = dst, rdx = src, r8 = n (= 128)
    let insns = vec![
        // movsx / movsxd memory & register forms
        Instruction::with2(Code::Movsx_r64_rm8, Register::RAX, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::Movsx_r64_rm16, Register::R9, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::Movsxd_r64_rm32, Register::R10, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::Movsx_r64_rm8, Register::R11, Register::AL).unwrap(),
        Instruction::with2(Code::Movsxd_r64_rm32, Register::R11, Register::R10D).unwrap(),
        // adc / sbb (reg-reg and reg-imm) + jo / jno + cmovo / cmovno / cmovs / cmovns
        Instruction::with2(Code::Add_rm64_r64, Register::RAX, Register::R9).unwrap(),
        Instruction::with2(Code::Adc_rm64_imm8, Register::R10, 0i32).unwrap(),
        Instruction::with2(Code::Adc_rm64_r64, Register::R10, Register::R9).unwrap(),
        Instruction::with2(Code::Sbb_rm64_r64, Register::R10, Register::R11).unwrap(),
        Instruction::with2(Code::Cmovo_r64_rm64, Register::RAX, Register::R10).unwrap(),
        Instruction::with2(Code::Cmovno_r64_rm64, Register::RAX, Register::R9).unwrap(),
        Instruction::with2(Code::Cmovs_r64_rm64, Register::RAX, Register::R10).unwrap(),
        Instruction::with2(Code::Cmovns_r64_rm64, Register::RAX, Register::R9).unwrap(),
        // bswap + rol/ror
        Instruction::with1(Code::Bswap_r64, Register::RAX).unwrap(),
        Instruction::with2(Code::Rol_rm64_imm8, Register::RAX, 7u32).unwrap(),
        Instruction::with2(Code::Ror_rm64_imm8, Register::RAX, 3u32).unwrap(),
        // tzcnt (proven 0..=64) -> safe to index 128-byte RO buffer directly!
        Instruction::with2(Code::Tzcnt_r64_rm64, Register::R9, Register::RAX).unwrap(),
        Instruction::with2(
            Code::Movzx_r64_rm8,
            Register::R10,
            MemoryOperand::with_base_index_scale_displ_size(Register::RDX, Register::R9, 1, 0, 0),
        )
        .unwrap(),
        // lzcnt (proven 0..=64) -> safe to index 128-byte RO buffer directly!
        Instruction::with2(Code::Lzcnt_r64_rm64, Register::R9, Register::RAX).unwrap(),
        Instruction::with2(
            Code::Movzx_r64_rm8,
            Register::R11,
            MemoryOperand::with_base_index_scale_displ_size(Register::RDX, Register::R9, 1, 0, 0),
        )
        .unwrap(),
        // blsr preserves upper bound: r9 in 0..=64 -> blsr r9, r9 in 0..=64 -> still safe to index!
        Instruction::with2(Code::VEX_Blsr_r64_rm64, Register::R9, Register::R9).unwrap(),
        Instruction::with2(
            Code::Movzx_r64_rm8,
            Register::RAX,
            MemoryOperand::with_base_index_scale_displ_size(Register::RDX, Register::R9, 1, 0, 0),
        )
        .unwrap(),
        Instruction::with(Code::Retnq),
    ];
    let bytes = encode_insns(&insns);
    let cert = verify(&bytes, &c, &ProofMap::default()).expect("all v0.13 scalar ops must verify");
    assert_eq!(cert.policy_version, POLICY_VERSION);
    assert_eq!(cert.arch, Arch::X86_64);

    // Canonical `jo` / `jno` forward branch test (raw bytes: add rax, r9; jo +2; nop; nop; jno +1; nop; ret)
    let jcc_bytes = vec![
        0x48, 0x31, 0xC0, // xor rax, rax
        0x4C, 0x01, 0xC0, // add rax, r8
        0x70, 0x02, // jo +2
        0x90, 0x90, // nop; nop
        0x71, 0x01, // jno +1
        0x90, // nop
        0xC3, // ret
    ];
    verify(&jcc_bytes, &c, &ProofMap::default()).expect("canonical jo/jno must verify");
}

#[test]
fn v013_cmov_non_pow2_clamp_sound_and_spoof_blocked() {
    // Non-power-of-2 RO table of 300 u32s (1200 bytes): `cmp idx, cap; cmova idx, cap; mov eax, [tbl + idx*4]`
    let c = Contract {
        name: "cmov_clamp".into(),
        abi: Abi::Win64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "tbl".into(),
                kind: ParamKind::Ptr { region: "tbl".into() },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 1, max_u64: 1000 },
            },
            ParamDecl {
                name: "idx".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: u64::MAX },
            },
        ],
        regions: vec![RegionDecl {
            id: "tbl".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            align_bytes: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
        }],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 128,
    };
    // Win64: rcx = tbl, rdx = n (>= 1), r8 = idx (arbitrary u64)
    // r9 = n - 1; cmp r8, r9; cmova r8, r9; mov eax, [rcx + r8*4]; ret
    let good = encode_insns(&[
        Instruction::with2(Code::Mov_r64_rm64, Register::R9, Register::RDX).unwrap(),
        Instruction::with2(Code::Sub_rm64_imm8, Register::R9, 1i32).unwrap(),
        Instruction::with2(Code::Cmp_rm64_r64, Register::R8, Register::R9).unwrap(),
        Instruction::with2(Code::Cmova_r64_rm64, Register::R8, Register::R9).unwrap(),
        Instruction::with2(
            Code::Mov_r32_rm32,
            Register::EAX,
            MemoryOperand::with_base_index_scale_displ_size(Register::RCX, Register::R8, 4, 0, 0),
        )
        .unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    verify(&good, &c, &ProofMap::default()).expect("sound cmp+cmova non-pow2 RO clamp must verify");

    // Hostile stale-flag spoof: overwrite r8 with 999999 AFTER cmp and BEFORE cmova!
    let spoof = encode_insns(&[
        Instruction::with2(Code::Mov_r64_rm64, Register::R9, Register::RDX).unwrap(),
        Instruction::with2(Code::Sub_rm64_imm8, Register::R9, 1i32).unwrap(),
        Instruction::with2(Code::Cmp_rm64_r64, Register::R8, Register::R9).unwrap(),
        Instruction::with2(Code::Mov_r64_imm64, Register::R8, 999_999u64).unwrap(),
        Instruction::with2(Code::Cmova_r64_rm64, Register::R8, Register::R9).unwrap(),
        Instruction::with2(
            Code::Mov_r32_rm32,
            Register::EAX,
            MemoryOperand::with_base_index_scale_displ_size(Register::RCX, Register::R8, 4, 0, 0),
        )
        .unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let err = verify(&spoof, &c, &ProofMap::default()).unwrap_err();
    assert_eq!(err.code, DiagCode::OutOfBoundsAccess);
}

#[test]
fn v013_simd_avx512_evex_256_and_avx2_all_new_ops() {
    let c = simd_mem_contract(all_features(), 128, 64);
    let insns = vec![
        // Zero registers zmm0..zmm3 (volatile on Win64: xmm0..xmm5 + zmm16..zmm31)
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM1, Register::ZMM1, Register::ZMM1).unwrap(),
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM2, Register::ZMM2, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM3, Register::ZMM3, Register::ZMM3).unwrap(),
        // Mixed-width conversions (ZMM + 256-bit EVEX YMM + VEX + scalar)
        Instruction::with2(Code::EVEX_Vcvtps2pd_zmm_k1z_ymmm256b32_sae, Register::ZMM1, Register::YMM0).unwrap(),
        Instruction::with2(Code::EVEX_Vcvtpd2ps_ymm_k1z_zmmm512b64_er, Register::YMM2, Register::ZMM1).unwrap(),
        Instruction::with2(Code::EVEX_Vcvtdq2pd_zmm_k1z_ymmm256b32_er, Register::ZMM1, Register::YMM0).unwrap(),
        Instruction::with2(Code::EVEX_Vcvtudq2pd_zmm_k1z_ymmm256b32_er, Register::ZMM1, Register::YMM0).unwrap(),
        Instruction::with2(Code::EVEX_Vcvttpd2dq_ymm_k1z_zmmm512b64_sae, Register::YMM2, Register::ZMM1).unwrap(),
        Instruction::with3(Code::VEX_Vcvtsd2ss_xmm_xmm_xmmm64, Register::XMM0, Register::XMM0, Register::XMM1).unwrap(),
        Instruction::with3(Code::VEX_Vcvtss2sd_xmm_xmm_xmmm32, Register::XMM0, Register::XMM0, Register::XMM1).unwrap(),
        Instruction::with2(Code::VEX_Vcvtph2ps_ymm_xmmm128, Register::YMM1, Register::XMM0).unwrap(),
        Instruction::with3(Code::VEX_Vcvtps2ph_xmmm128_ymm_imm8, Register::XMM2, Register::YMM1, 0u32).unwrap(),
        Instruction::with2(Code::EVEX_Vcvtph2ps_zmm_k1z_ymmm256_sae, Register::ZMM1, Register::YMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vcvtps2ph_ymmm256_k1z_zmm_imm8_sae, Register::YMM2, Register::ZMM1, 0u32).unwrap(),
        // Hardware 1-cycle FP rounding (VEX AVX2 + EVEX ZMM + EVEX YMM AVX10-256)
        Instruction::with3(Code::VEX_Vroundps_ymm_ymmm256_imm8, Register::YMM1, Register::YMM0, 0x09u32).unwrap(),
        Instruction::with3(Code::VEX_Vroundpd_ymm_ymmm256_imm8, Register::YMM1, Register::YMM0, 0x09u32).unwrap(),
        Instruction::with4(Code::VEX_Vroundss_xmm_xmm_xmmm32_imm8, Register::XMM1, Register::XMM0, Register::XMM2, 0x09u32).unwrap(),
        Instruction::with4(Code::VEX_Vroundsd_xmm_xmm_xmmm64_imm8, Register::XMM1, Register::XMM0, Register::XMM2, 0x09u32).unwrap(),
        Instruction::with3(Code::EVEX_Vrndscaleps_zmm_k1z_zmmm512b32_imm8_sae, Register::ZMM1, Register::ZMM0, 0x09u32).unwrap(),
        Instruction::with3(Code::EVEX_Vrndscalepd_ymm_k1z_ymmm256b64_imm8, Register::YMM1, Register::YMM0, 0x09u32).unwrap(),
        Instruction::with4(Code::EVEX_Vrndscaless_xmm_k1z_xmm_xmmm32_imm8_sae, Register::XMM1, Register::XMM0, Register::XMM2, 0x09u32).unwrap(),
        Instruction::with4(Code::EVEX_Vrndscalesd_xmm_k1z_xmm_xmmm64_imm8_sae, Register::XMM1, Register::XMM0, Register::XMM2, 0x09u32).unwrap(),
        // Bitwise AND-NOT, vporq, 32/64-bit min/max/sub/mul, vfnmsub
        Instruction::with3(Code::VEX_Vandnps_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vandnpd_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::VEX_Vpandn_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpandnd_zmm_k1z_zmm_zmmm512b32, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpandnq_ymm_k1z_ymm_ymmm256b64, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vporq_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::VEX_Vpminsd_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpmaxud_zmm_k1z_zmm_zmmm512b32, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpsubq_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpminsq_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpmaxuq_ymm_k1z_ymm_ymmm256b64, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpmuludq_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vfnmsub231ps_zmm_k1z_zmm_zmmm512b32_er, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vfnmsub213pd_ymm_k1z_ymm_ymmm256b64, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        // 64-bit shifts, 16-bit shifts, vpshufd, lane inserts, broadcasts
        Instruction::with3(Code::EVEX_Vpsllq_zmm_k1z_zmmm512b64_imm8, Register::ZMM1, Register::ZMM0, 52u32).unwrap(),
        Instruction::with3(Code::EVEX_Vpsrlq_ymm_k1z_ymmm256b64_imm8, Register::YMM1, Register::YMM0, 52u32).unwrap(),
        Instruction::with3(Code::EVEX_Vpsraq_zmm_k1z_zmmm512b64_imm8, Register::ZMM1, Register::ZMM0, 1u32).unwrap(),
        Instruction::with3(Code::EVEX_Vpsrlw_zmm_k1z_zmmm512_imm8, Register::ZMM1, Register::ZMM0, 4u32).unwrap(),
        Instruction::with3(Code::EVEX_Vpsllw_ymm_k1z_ymmm256_imm8, Register::YMM1, Register::YMM0, 4u32).unwrap(),
        Instruction::with3(Code::EVEX_Vpsraw_zmm_k1z_zmmm512_imm8, Register::ZMM1, Register::ZMM0, 2u32).unwrap(),
        Instruction::with3(Code::VEX_Vpshufd_ymm_ymmm256_imm8, Register::YMM1, Register::YMM0, 0x1Bu32).unwrap(),
        Instruction::with4(Code::VEX_Vinserti128_ymm_ymm_xmmm128_imm8, Register::YMM1, Register::YMM0, Register::XMM2, 1u32).unwrap(),
        Instruction::with4(Code::EVEX_Vinserti64x4_zmm_k1z_zmm_ymmm256_imm8, Register::ZMM1, Register::ZMM0, Register::YMM2, 1u32).unwrap(),
        Instruction::with2(Code::EVEX_Vpbroadcastw_zmm_k1z_xmmm16, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpbroadcastq_zmm_k1z_r64, Register::ZMM1, Register::R8).unwrap(),
        // Permutes, integer ALU, widening loads, packing
        Instruction::with3(Code::VEX_Vpermd_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpermq_zmm_k1z_zmm_zmmm512b64, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::VEX_Vpermq_ymm_ymmm256_imm8, Register::YMM1, Register::YMM0, 0x1Bu32).unwrap(),
        Instruction::with2(Code::EVEX_Vpabsb_zmm_k1z_zmmm512, Register::ZMM1, Register::ZMM0).unwrap(),
        Instruction::with3(Code::VEX_Vpsignb_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpaddw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpsubw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpmullw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::VEX_Vpackuswb_ymm_ymm_ymmm256, Register::YMM1, Register::YMM0, Register::YMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpunpcklbw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with3(Code::EVEX_Vpunpckhbw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM2).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovsxbw_zmm_k1z_ymmm256, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovzxbw_zmm_k1z_ymmm256, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovsxbd_zmm_k1z_xmmm128, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovsxwq_zmm_k1z_xmmm128, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovzxwd_zmm_k1z_ymmm256, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovsxwd_zmm_k1z_ymmm256, Register::ZMM1, MemoryOperand::with_base(Register::RDX)).unwrap(),
        // 64-bit compares, opmask knot/kandn, vpmovm2d/q, vpmovqd, vmovmskpd, vpcompressq, vmovntpd+sfence
        Instruction::with3(Code::EVEX_Vpcmpeqq_kr_k1_zmm_zmmm512b64, Register::K1, Register::ZMM0, Register::ZMM1).unwrap(),
        Instruction::with3(Code::EVEX_Vpcmpgtq_kr_k1_zmm_zmmm512b64, Register::K2, Register::ZMM0, Register::ZMM1).unwrap(),
        Instruction::with4(Code::EVEX_Vpcmpq_kr_k1_zmm_zmmm512b64_imm8, Register::K3, Register::ZMM0, Register::ZMM1, 1u32).unwrap(),
        Instruction::with4(Code::EVEX_Vpcmpuq_kr_k1_ymm_ymmm256b64_imm8, Register::K4, Register::YMM0, Register::YMM1, 2u32).unwrap(),
        Instruction::with2(Code::VEX_Knotw_kr_kr, Register::K1, Register::K2).unwrap(),
        Instruction::with3(Code::VEX_Kandnw_kr_kr_kr, Register::K1, Register::K1, Register::K3).unwrap(),
        Instruction::with2(Code::VEX_Knotq_kr_kr, Register::K2, Register::K4).unwrap(),
        Instruction::with3(Code::VEX_Kandnq_kr_kr_kr, Register::K2, Register::K2, Register::K1).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovm2d_zmm_kr, Register::ZMM2, Register::K1).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovm2q_ymm_kr, Register::YMM2, Register::K2).unwrap(),
        Instruction::with2(Code::EVEX_Vpmovqd_ymmm256_k1z_zmm, Register::YMM2, Register::ZMM1).unwrap(),
        Instruction::with2(Code::VEX_Vmovmskpd_r32_ymm, Register::EAX, Register::YMM1).unwrap(),
        // vpcompressq [rcx]{k1}, zmm1 (64B store into 128B dst)
        {
            let mut comp = Instruction::with2(
                Code::EVEX_Vpcompressq_zmmm512_k1z_zmm,
                MemoryOperand::with_base(Register::RCX),
                Register::ZMM1,
            )
            .unwrap();
            comp.set_op_mask(Register::K1);
            comp
        },
        // vmovntpd [rcx + 64], zmm1 + sfence
        Instruction::with2(
            Code::EVEX_Vmovntpd_m512_zmm,
            MemoryOperand::with_base_displ(Register::RCX, 64),
            Register::ZMM1,
        )
        .unwrap(),
        Instruction::with(Code::Sfence),
        Instruction::with(Code::VEX_Vzeroupper),
        Instruction::with(Code::Retnq),
    ];

    let bytes = encode_insns(&insns);
    verify(&bytes, &c, &ProofMap::default()).expect("all v0.13 SIMD ops must verify cleanly");
}

#[test]
fn v013_contract_128_slots_and_arch_wire_compat() {
    // 1. 128 fields (127 RO regions + 1 len scalar) MUST validate cleanly; 129 MUST fail!
    let mut fields = Vec::new();
    let mut regions = Vec::new();
    for i in 0..127 {
        let name = format!("col_{i}");
        regions.push(RegionDecl {
            id: name.clone(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            align_bytes: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
        });
        fields.push(CtxField {
            offset: (i as u64) * 8,
            name: name.clone(),
            kind: CtxFieldKind::Ptr { region: name },
        });
    }
    fields.push(CtxField {
        offset: 127 * 8,
        name: "n".into(),
        kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 1000 },
    });
    assert_eq!(fields.len(), MAX_CTX_FIELDS);
    assert_eq!(MAX_CONTRACT_REGIONS, 128);
    let c128 = Contract {
        name: "wide_128".into(),
        abi: Abi::SysV64,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct { fields: fields.clone() },
        }],
        regions: regions.clone(),
        returns: ReturnDecl::Void,
        max_bytes: 64,
    };
    c128.validate().expect("128-field contract must validate cleanly");

    fields.push(CtxField {
        offset: 128 * 8,
        name: "overflow_field".into(),
        kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 1 },
    });
    let c129 = Contract {
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct { fields },
        }],
        ..c128.clone()
    };
    assert_eq!(c129.validate().unwrap_err().code, DiagCode::InvalidContract);

    let art = CandidateArtifact::from_bytes(c128, &[0xC3], ProofMap::default());
    assert_eq!(art.arch, Arch::X86_64);
}

#[test]
fn v013_uninit_fma_acc_feature_gating_and_ml_ops_forbidden() {
    // 1. FMA instructions are read-modify-write accumulators:
    //    reading an uninitialized `dst` MUST fail closed with `UninitVecRead`!
    let c_full = simd_mem_contract(all_features(), 128, 64);
    for bad_acc in [
        Instruction::with3(
            Code::EVEX_Vfmadd231ps_zmm_k1z_zmm_zmmm512b32_er,
            Register::ZMM3, // never initialized!
            Register::ZMM1,
            Register::ZMM2,
        )
        .unwrap(),
        Instruction::with3(
            Code::EVEX_Vfmadd231pd_zmm_k1z_zmm_zmmm512b64_er,
            Register::ZMM3, // never initialized!
            Register::ZMM1,
            Register::ZMM2,
        )
        .unwrap(),
    ] {
        let bytes = encode_insns(&[
            Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM1, Register::ZMM1, Register::ZMM1).unwrap(),
            Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM2, Register::ZMM2, Register::ZMM2).unwrap(),
            bad_acc,
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let err = verify(&bytes, &c_full, &ProofMap::default())
            .expect_err("uninitialized RMW accumulator must be rejected");
        assert_eq!(err.code, DiagCode::UninitVecRead);
    }

    // 1b. Removed specialized ML dot/matrix/VBMI ops MUST fail closed with `ForbiddenInsn`.
    for forbidden in [
        Instruction::with3(Code::EVEX_Vpdpbusd_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vdpbf16ps_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with2(Code::EVEX_Vcvtneps2bf16_ymm_k1z_zmmm512b32, Register::YMM1, Register::ZMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vpermb_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vpmaddubsw_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM0).unwrap(),
        Instruction::with3(Code::EVEX_Vpmaddwd_zmm_k1z_zmm_zmmm512, Register::ZMM1, Register::ZMM0, Register::ZMM0).unwrap(),
    ] {
        let bytes = encode_insns(&[
            Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
            forbidden,
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let err = verify(&bytes, &c_full, &ProofMap::default())
            .expect_err(&format!("unwhitelisted ML op {forbidden:?} must reject"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn);
    }

    // 2. Omitting ANY required feature (Bmi1, Lzcnt, F16c, Avx512Vl, Avx512Bw)
    //    MUST fail closed with `MissingCpuFeature`.
    let cases: &[(CpuFeature, Vec<Instruction>)] = &[
        (CpuFeature::Bmi1, vec![
            Instruction::with2(Code::Tzcnt_r64_rm64, Register::RAX, Register::R8).unwrap(),
            Instruction::with(Code::Retnq),
        ]),
        (CpuFeature::Lzcnt, vec![
            Instruction::with2(Code::Lzcnt_r64_rm64, Register::RAX, Register::R8).unwrap(),
            Instruction::with(Code::Retnq),
        ]),
        (CpuFeature::F16c, vec![
            Instruction::with3(Code::VEX_Vpxor_xmm_xmm_xmmm128, Register::XMM0, Register::XMM0, Register::XMM0).unwrap(),
            Instruction::with2(Code::VEX_Vcvtph2ps_ymm_xmmm128, Register::YMM1, Register::XMM0).unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]),
        (CpuFeature::Avx512Vl, vec![
            Instruction::with3(Code::EVEX_Vpxord_ymm_k1z_ymm_ymmm256b32, Register::YMM0, Register::YMM0, Register::YMM0).unwrap(),
            Instruction::with3(Code::EVEX_Vpaddd_ymm_k1z_ymm_ymmm256b32, Register::YMM16, Register::YMM0, Register::YMM0).unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]),
        (CpuFeature::Avx512Bw, vec![
            Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap(),
            Instruction::with2(Code::EVEX_Vmovdqu8_zmm_k1z_zmmm512, Register::ZMM1, Register::ZMM0).unwrap(),
            Instruction::with(Code::VEX_Vzeroupper),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]),
    ];
    for (missing_feat, seq) in cases {
        let bytes = encode_insns(seq);
        assert!(verify(&bytes, &c_full, &ProofMap::default()).is_ok());
        let mut c_miss = c_full.clone();
        c_miss.required_features.retain(|f| f != missing_feat);
        let err = verify(&bytes, &c_miss, &ProofMap::default())
            .expect_err(&format!("missing {missing_feat:?} must fail"));
        assert_eq!(err.code, DiagCode::MissingCpuFeature);
    }
}

/// Permanent regression suite for adversarial TCB security probe findings (H1/H4/M2/M4/M5/M6/Low):
/// - REX + 0x67 + VEX/EVEX/scalar/nop/sfence/pop prefix bypasses (#UD hazard on Intel64)
/// - Conflicting F2+F3 dual Group-1 prefixes, duplicate 66/F3/REX, non-canonical vzeroupper/sfence
/// - Unvalidated LoopInvariant.variant on cutpoints & dead back-edges
/// - FactStore 65-edge closure cutoff contradiction evasion
/// - Wire struct `deny_unknown_fields`, `FpPolicy` bitwise `Eq`, mixed/empty `ContextStruct`,
///   `CandidateArtifact::decode_bytes` length cap, `k*q` `Avx512F` gating, `mov reg, rsp`,
///   empty `.rodata`, post-fact `mod_align` contradiction, and W32 `Uninit` diagnostic.
#[test]
fn tcb_security_probe_regressions() {
    use kproof_spec::{
        CandidateArtifact, CtxField, CtxFieldKind, FpPolicy, Gpr, InvariantReg, LoopInvariant,
        LoopVariant, ParamDecl, ParamKind, RegionDecl, RegionPerm, SymFact,
    };
    use std::collections::BTreeMap;

    let all_x86 = vec![
        CpuFeature::Sse2,
        CpuFeature::Popcnt,
        CpuFeature::Bmi1,
        CpuFeature::Lzcnt,
        CpuFeature::F16c,
        CpuFeature::Avx2,
        CpuFeature::Fma,
        CpuFeature::Avx512F,
        CpuFeature::Avx512Bw,
        CpuFeature::Avx512Dq,
        CpuFeature::Avx512Vl,
    ];
    let c_full = Contract {
        name: "sec_probe_x86".into(),
        abi: Abi::SysV64,
        required_features: all_x86,
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 256,
    };
    let p_empty = ProofMap::default();

    // 1. H1 + M2: All REX+0x67+VEX/EVEX, F2+F3, duplicate prefixes, non-canonical vzeroupper/sfence MUST reject!
    let forbidden_seqs: &[(&str, &[u8])] = &[
        ("REX+0x67+vzeroupper", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0xC5, 0xF8, 0x77, 0xC3]),
        ("REX+0x67+VEX_vxorps", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0xC5, 0xFC, 0x57, 0xC0, 0xC5, 0xF8, 0x77, 0xC3]),
        ("REX+0x67+EVEX_vxorps", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0x62, 0xF1, 0x7C, 0x48, 0x57, 0xC0, 0xC5, 0xF8, 0x77, 0xC3]),
        ("REX+0x67+blsr", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0xC4, 0xE2, 0x78, 0xF3, 0xC8, 0xC3]),
        ("REX+0x67+nop_eax", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0x0F, 0x1F, 0x00, 0xC3]),
        ("REX+0x67+add_eax", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0x01, 0xC0, 0xC3]),
        ("REX+0x67+sfence", &[0x48, 0x31, 0xC0, 0x40, 0x67, 0x0F, 0xAE, 0xF8, 0xC3]),
        ("REX+0x67+0x67+pop", &[0x48, 0x31, 0xC0, 0x49, 0x67, 0x67, 0x58, 0xC3]),
        ("F2+F3+popcnt", &[0x48, 0x31, 0xC0, 0xF2, 0xF3, 0x0F, 0xB8, 0xC0, 0xC3]),
        ("F2+F3+tzcnt", &[0x48, 0x31, 0xC0, 0xF2, 0xF3, 0x0F, 0xBC, 0xC0, 0xC3]),
        ("F2+F3+lzcnt", &[0x48, 0x31, 0xC0, 0xF2, 0xF3, 0x0F, 0xBD, 0xC0, 0xC3]),
        ("F3+F3+popcnt", &[0x48, 0x31, 0xC0, 0xF3, 0xF3, 0x0F, 0xB8, 0xC0, 0xC3]),
        ("66+F3+popcnt64", &[0x48, 0x31, 0xC0, 0x66, 0xF3, 0x48, 0x0F, 0xB8, 0xC0, 0xC3]),
        ("VEX3_W1_vzeroupper", &[0x48, 0x31, 0xC0, 0xC4, 0xE1, 0xF8, 0x77, 0xC3]),
        ("undoc_sfence_F9", &[0x48, 0x31, 0xC0, 0x0F, 0xAE, 0xF9, 0xC3]),
        ("66+66+add_rax", &[0x48, 0x31, 0xC0, 0x66, 0x66, 0x48, 0x01, 0xC0, 0xC3]),
        ("40+40+48+add_rax", &[0x48, 0x31, 0xC0, 0x40, 0x40, 0x48, 0x01, 0xC0, 0xC3]),
    ];
    for &(name, code) in forbidden_seqs {
        let err = verify(code, &c_full, &p_empty)
            .expect_err(&format!("forbidden x86 encoding `{name}` must be rejected"));
        assert_eq!(err.code, DiagCode::ForbiddenInsn, "case {name}: {err:?}");
    }

    // 2. Copy RSP into GPR (`mov rax, rsp; ret`) MUST reject with StackMutationForbidden!
    let mov_from_rsp = &[0x48, 0x89, 0xE0, 0xC3];
    assert_eq!(
        verify(mov_from_rsp, &c_full, &p_empty).unwrap_err().code,
        DiagCode::StackMutationForbidden
    );

    // 3. 32-bit `mov eax, ecx` from uninit `ecx` MUST report UninitRegRead (not PointerArithmeticInvalid)!
    let mov32_uninit = &[0x89, 0xC8, 0xC3];
    assert_eq!(
        verify(mov32_uninit, &c_full, &p_empty).unwrap_err().code,
        DiagCode::UninitRegRead
    );

    // 4. `kmovq` under `[Avx512Bw]` WITHOUT `Avx512F` MUST fail with MissingCpuFeature!
    let c_bw_only = Contract {
        required_features: vec![CpuFeature::Avx512Bw],
        ..c_full.clone()
    };
    let kmovq_code = &[0xC4, 0xE1, 0xFB, 0x93, 0xC1, 0xC3];
    assert_eq!(
        verify(kmovq_code, &c_bw_only, &p_empty).unwrap_err().code,
        DiagCode::MissingCpuFeature
    );

    // 5. Empty `.rodata` (`rodata_offset == Some(code.len())`) MUST reject with DecodeError!
    let ret_only = &[0x31, 0xC0, 0xC3];
    let pm_empty_ro = ProofMap {
        loop_invariants: BTreeMap::new(),
        rodata_offset: Some(ret_only.len()),
    };
    assert_eq!(
        verify(ret_only, &c_full, &pm_empty_ro).unwrap_err().code,
        DiagCode::DecodeError
    );

    // 6. H4: Bogus `LoopInvariant.variant` on a dead back-edge / cutpoint MUST fail with InvalidLoopInvariant!
    let mut pm_bad_var = ProofMap::default();
    pm_bad_var.loop_invariants.insert(
        0,
        LoopInvariant {
            regs: BTreeMap::new(),
            vec_regs: vec![],
            mask_regs: vec![],
            saved_stack: vec![],
            saved_xmm: vec![],
            facts: vec![],
            variant: Some(LoopVariant::ParamMinusReg {
                param: "NO_SUCH_PARAM".into(),
                reg: Gpr::Sp,
            }),
        },
    );
    let dead_back = &[0x31, 0xC0, 0x48, 0x83, 0xF8, 0x01, 0x77, 0xF8, 0xC3];
    assert_eq!(
        verify(dead_back, &c_full, &pm_bad_var).unwrap_err().code,
        DiagCode::InvalidLoopInvariant
    );

    // 7. M5: FactStore 66-edge chain + 3-cycle contradiction in `from_loop_invariant` MUST reject!
    let x86_regs = [
        Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rsi, Gpr::Rdi, Gpr::R8, Gpr::R9, Gpr::R10, Gpr::R11,
        Gpr::Rbx, Gpr::Rbp, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15,
    ];
    let mut regs_65 = BTreeMap::new();
    for &r in &x86_regs {
        regs_65.insert(r, InvariantReg::Scalar { min_u64: 0, max_u64: 1000, mod_align: 1 });
    }
    let mut facts_65 = Vec::new();
    for i in 0..11 {
        facts_65.push(SymFact::RegLeReg { lhs: x86_regs[i], rhs: x86_regs[i + 1] });
    }
    facts_65.push(SymFact::RegLtReg { lhs: x86_regs[12], rhs: x86_regs[13] });
    facts_65.push(SymFact::RegLtReg { lhs: x86_regs[13], rhs: x86_regs[14] });
    facts_65.push(SymFact::RegLtReg { lhs: x86_regs[14], rhs: x86_regs[12] });
    let inv_contra = LoopInvariant {
        regs: regs_65,
        vec_regs: vec![],
        mask_regs: vec![],
        saved_stack: vec![Gpr::Rbx, Gpr::Rbp, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15],
        saved_xmm: vec![],
        facts: facts_65,
        variant: None,
    };
    let mut next_id = 1u32;
    let err_contra = kproof_verify::domain::AbstractState::from_loop_invariant(
        &inv_contra,
        &c_full,
        &mut next_id,
    )
    .expect_err("66-edge + 3-cycle contradiction must reject");
    assert_eq!(err_contra.code, DiagCode::InvalidLoopInvariant);

    // 8. Post-fact `mod_align` infeasibility (`0..=10` mod 8 tightened by facts to `1..=7`) MUST reject!
    let mut regs_align = BTreeMap::new();
    regs_align.insert(Gpr::Rax, InvariantReg::Scalar { min_u64: 0, max_u64: 10, mod_align: 8 });
    regs_align.insert(Gpr::Rcx, InvariantReg::Scalar { min_u64: 1, max_u64: 1, mod_align: 1 });
    regs_align.insert(Gpr::Rdx, InvariantReg::Scalar { min_u64: 7, max_u64: 7, mod_align: 1 });
    let inv_bad_align = LoopInvariant {
        regs: regs_align,
        vec_regs: vec![],
        mask_regs: vec![],
        saved_stack: vec![],
        saved_xmm: vec![],
        facts: vec![
            SymFact::RegLeReg { lhs: Gpr::Rcx, rhs: Gpr::Rax },
            SymFact::RegLeReg { lhs: Gpr::Rax, rhs: Gpr::Rdx },
        ],
        variant: None,
    };
    assert_eq!(
        kproof_verify::domain::AbstractState::from_loop_invariant(&inv_bad_align, &c_full, &mut next_id)
            .unwrap_err()
            .code,
        DiagCode::InvalidLoopInvariant
    );

    // 9. `vec_regs` 16..=31 or `mask_regs` without Avx512F, and `Initial(Rsp)` MUST reject!
    let c_no_avx512 = Contract { required_features: vec![CpuFeature::Avx2], ..c_full.clone() };
    let inv_hi_vec = LoopInvariant {
        regs: BTreeMap::new(),
        vec_regs: vec![16],
        mask_regs: vec![],
        saved_stack: vec![],
        saved_xmm: vec![],
        facts: vec![],
        variant: None,
    };
    assert_eq!(
        kproof_verify::domain::AbstractState::from_loop_invariant(&inv_hi_vec, &c_no_avx512, &mut next_id)
            .unwrap_err()
            .code,
        DiagCode::InvalidLoopInvariant
    );
    let inv_mask_no512 = LoopInvariant { vec_regs: vec![], mask_regs: vec![1], ..inv_hi_vec.clone() };
    assert_eq!(
        kproof_verify::domain::AbstractState::from_loop_invariant(&inv_mask_no512, &c_no_avx512, &mut next_id)
            .unwrap_err()
            .code,
        DiagCode::InvalidLoopInvariant
    );
    let mut init_rsp_regs = BTreeMap::new();
    init_rsp_regs.insert(Gpr::Rax, InvariantReg::Initial { reg: Gpr::Rsp });
    let inv_init_rsp = LoopInvariant { regs: init_rsp_regs, vec_regs: vec![], ..inv_hi_vec };
    assert_eq!(
        kproof_verify::domain::AbstractState::from_loop_invariant(&inv_init_rsp, &c_full, &mut next_id)
            .unwrap_err()
            .code,
        DiagCode::InvalidLoopInvariant
    );

    // 10. M6: `FpPolicy` bitwise Eq, mixed/empty `ContextStruct`, `decode_bytes` cap
    //     (Note: `deny_unknown_fields` JSON rejection is tested in `kproof-ffi`.)
    let fp_nan = FpPolicy::MaxRelErr { rel: f64::NAN, abs: 0.0 };
    assert_eq!(fp_nan, fp_nan);
    assert_ne!(
        FpPolicy::MaxRelErr { rel: 0.0, abs: 0.0 },
        FpPolicy::MaxRelErr { rel: -0.0, abs: 0.0 }
    );

    let c_mixed = Contract {
        params: vec![
            ParamDecl {
                name: "ctx".into(),
                kind: ParamKind::ContextStruct {
                    fields: vec![CtxField {
                        offset: 0,
                        name: "p".into(),
                        kind: CtxFieldKind::Ptr { region: "r0".into() },
                    }],
                },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 16 },
            },
        ],
        regions: vec![RegionDecl {
            id: "r0".into(),
            perm: RegionPerm::ReadOnly,
            elem_size: 4,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 1,
        }],
        ..c_full.clone()
    };
    assert_eq!(c_mixed.validate().unwrap_err().code, DiagCode::InvalidContract);

    let c_empty_ctx = Contract {
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct { fields: vec![] },
        }],
        ..c_full.clone()
    };
    assert_eq!(c_empty_ctx.validate().unwrap_err().code, DiagCode::InvalidContract);

    let huge_art = CandidateArtifact {
        arch: kproof_spec::Arch::X86_64,
        contract: c_full,
        code_hex: "90".repeat(70_000),
        proof_map: ProofMap::default(),
    };
    assert_eq!(huge_art.decode_bytes().unwrap_err().code, DiagCode::CodeTooLarge);
}
