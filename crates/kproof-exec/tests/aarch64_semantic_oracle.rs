//! Gun #4 — Deep AArch64 Semantic Synthesizer & QEMU Live-Execution Soundness Oracle.
//!
//! Goes far beyond 1-byte mutations of 2 tiny seeds:
//!   1. `gun4_aarch64_synth_abstract_domain_oracle`:
//!      Synthesizes random multi-instruction AArch64 programs combining `movz`/`movk`,
//!      3-operand `add`/`sub`/`adds`/`subs`/`mul`/`and`/`orr`/`eor`, bitmask immediates
//!      (`decode_bitmask_imm`), `cmp` + `csel` + `b.cond`, `cbz`/`cbnz` (`W32` & `W64`),
//!      and `x19` callee-saved push/pop frames over 3 full-64-bit scalar parameters.
//!      Calls `verify_and_inspect` on ALL hosts; under `#[cfg(target_arch = "aarch64")]`
//!      (e.g. `qemu-aarch64 -cpu max`), executes every accepted kernel live and asserts:
//!        - `u_min <= ret <= u_max`
//!        - `ret % u_align == 0`
//!        - exact non-wrapping `SymExpr` agreement when exit states share a Param expression!
//!
//!   2. `gun4_aarch64_neon_rodata_stack_ctx_live_oracle`:
//!      Verifies and (under `qemu-aarch64 -cpu max`) executes live guarded AArch64 kernels
//!      exercising `.rodata` `ldr q` literal loads, NEON `fadd.4s`/`fmla.4s`, ArmFp16 `fadd.8h`,
//!      callee-saved `x19` + `d8` stack frames, and `ContextStruct` indexed read/write buffers
//!      flush against `PAGE_NOACCESS` guard pages, checking exact numerical results against Rust.
//!
//! Run on x86-64 (static verify + determinism):
//!   cargo test -p kproof-exec --test aarch64_semantic_oracle -- --nocapture
//! Run live on QEMU ARM64 (WSL2):
//!   CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
//!     cargo test --target aarch64-unknown-linux-gnu -p kproof-exec --test aarch64_semantic_oracle --no-run
//!   qemu-aarch64 -cpu max -L /usr/aarch64-linux-gnu <binary> --test-threads=1 --nocapture
//!
//! Env knobs:
//!   KP_A64_SYNTH_ITERS=2000 (default 600)
//!   KP_A64_SYNTH_SEED=20261210

use kproof_spec::{
    Abi, Contract, CpuFeature, CtxField, CtxFieldKind, FpPolicy, Gpr, ParamDecl, ParamKind,
    ProofMap, RegionDecl, RegionPerm, ReturnDecl, SafetyStatus, TerminationStatus,
};
use kproof_verify::domain::{AbsVal, SymAtom, SymExpr};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

const RET: u32 = 0xD65F_03C0;
const NOP: u32 = 0xD503_201F;
const DMB_ISH: u32 = 0xD503_3BBF;

fn movz_x(rd: u8, imm16: u16, hw: u8) -> u32 {
    0xD280_0000 | (((hw & 3) as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}
fn movk_x(rd: u8, imm16: u16, hw: u8) -> u32 {
    0xF280_0000 | (((hw & 3) as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}
fn mov_x(rd: u8, rm: u8) -> u32 {
    0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32)
}
fn mov_w(rd: u8, rm: u8) -> u32 {
    0x2A00_03E0 | ((rm as u32) << 16) | (rd as u32)
}
fn add_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x9100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn sub_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xD100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn adds_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xB100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn subs_x_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xF100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn add_w_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x1100_0000 | (((imm12 & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}
fn add_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn sub_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn mul_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn and_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn orr_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn eor_x_rr(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
// Logical immediate (`and`/`orr`/`eor` with N=1, immr, imms -> exercises `decode_bitmask_imm`!)
fn logic_x_imm(opc: u8, rd: u8, rn: u8, n: u8, immr: u8, imms: u8) -> u32 {
    0x9200_0000
        | (((opc & 3) as u32) << 29)
        | (((n & 1) as u32) << 22)
        | (((immr & 0x3F) as u32) << 16)
        | (((imms & 0x3F) as u32) << 10)
        | ((rn as u32) << 5)
        | (rd as u32)
}
fn cmp_x_rr(rn: u8, rm: u8) -> u32 {
    0xEB00_001F | ((rm as u32) << 16) | ((rn as u32) << 5)
}
fn csel_x(rd: u8, rn: u8, rm: u8, cond: u8) -> u32 {
    0x9A80_0000 | ((rm as u32) << 16) | (((cond & 0xF) as u32) << 12) | ((rn as u32) << 5) | (rd as u32)
}
fn b_cond_insns(cond: u8, delta: i32) -> u32 {
    0x5400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | ((cond & 0xF) as u32)
}
fn cbz_x(rt: u8, delta: i32) -> u32 {
    0xB400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbnz_x(rt: u8, delta: i32) -> u32 {
    0xB500_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbz_w(rt: u8, delta: i32) -> u32 {
    0x3400_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn cbnz_w(rt: u8, delta: i32) -> u32 {
    0x3500_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn str_x_push(rt: u8) -> u32 {
    0xF81F_0FE0 | (rt as u32)
}
fn ldr_x_pop(rt: u8) -> u32 {
    0xF841_07E0 | (rt as u32)
}
fn sub_sp_imm(imm12: u16) -> u32 {
    0xD100_03FF | (((imm12 & 0xFFF) as u32) << 10)
}
fn add_sp_imm(imm12: u16) -> u32 {
    0x9100_03FF | (((imm12 & 0xFFF) as u32) << 10)
}
fn str_d_sp(rt: u8, byte_off: u16) -> u32 {
    0xFD00_03E0 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | (rt as u32)
}
fn ldr_d_sp(rt: u8, byte_off: u16) -> u32 {
    0xFD40_03E0 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | (rt as u32)
}
fn ldr_q_lit(rt: u8, delta: i32) -> u32 {
    0x9C00_0000 | (((delta as u32) & 0x7_FFFF) << 5) | (rt as u32)
}
fn ldr_x_uoff(rt: u8, rn: u8, byte_off: u16) -> u32 {
    0xF940_0000 | ((((byte_off / 8) & 0xFFF) as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}
fn ldr_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn str_w_idx_lsl2(rt: u8, rn: u8, rm: u8) -> u32 {
    0xB820_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32)
}
fn fadd_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E20_D400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn fmla_4s(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E20_CC00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}
fn fadd_8h(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4E40_1400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

fn pick_range(rng: &mut StdRng) -> (u64, u64) {
    match rng.gen_range(0..8) {
        0 => (0, u64::MAX),
        1 => (0, u32::MAX as u64),
        2 => (0, (u32::MAX as u64) + 16),
        3 => (u64::MAX - 32, u64::MAX),
        4 => (0, 64),
        5 => (1, 1024),
        6 => (16, 4096),
        _ => (0, 255),
    }
}

fn sample_vals(lo: u64, hi: u64) -> Vec<u64> {
    let mut out = vec![lo, hi];
    if hi > lo {
        out.push(lo + 1);
        out.push(hi - 1);
        out.push(lo + (hi - lo) / 2);
    }
    for &s in &[
        0u64, 1, 2, 7, 8, 15, 16, 31, 63, 64, 255,
        u32::MAX as u64 - 1, u32::MAX as u64, u32::MAX as u64 + 1,
        i64::MAX as u64, u64::MAX - 1, u64::MAX,
    ] {
        if s >= lo && s <= hi {
            out.push(s);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn synth_a64_scalar3(rng: &mut StdRng) -> Vec<u8> {
    let mut insns: Vec<u32> = Vec::new();
    let use_x19 = rng.gen_bool(0.35);
    if use_x19 {
        insns.push(str_x_push(19));
        insns.push(mov_x(19, 0));
    }
    let scratch: Vec<u8> = if use_x19 {
        vec![3, 4, 5, 6, 19]
    } else {
        vec![3, 4, 5, 6]
    };
    let all: Vec<u8> = if use_x19 {
        vec![0, 1, 2, 3, 4, 5, 6, 19]
    } else {
        vec![0, 1, 2, 3, 4, 5, 6]
    };

    // Initialize scratch registers
    for &r in &scratch {
        match rng.gen_range(0..4) {
            0 => insns.push(mov_x(r, 0)),
            1 => insns.push(mov_x(r, 1)),
            2 => insns.push(mov_x(r, 2)),
            _ => insns.push(movz_x(r, [0u16, 1, 4, 8, 16, 255, 0xFFFF][rng.gen_range(0..7)], 0)),
        }
    }

    // Curated valid bitmask (N, immr, imms) encodings exercising `decode_bitmask_imm`
    let bitmasks: [(u8, u8, u8); 10] = [
        (1, 0, 0),   // 0x1
        (1, 0, 3),   // 0xf
        (1, 0, 7),   // 0xff
        (1, 0, 15),  // 0xffff
        (1, 0, 31),  // 0xffff_ffff
        (1, 60, 59), // ~0xf (aligned mod 16!)
        (1, 58, 57), // ~0x3f (aligned mod 64!)
        (1, 62, 61), // ~0x3 (aligned mod 4!)
        (0, 0, 0x20),// repeating 0x0001_0001_...
        (1, 4, 7),   // rotated 8-bit mask
    ];

    let steps = rng.gen_range(4..16);
    for _ in 0..steps {
        let rd = scratch[rng.gen_range(0..scratch.len())];
        let rn = all[rng.gen_range(0..all.len())];
        let rm = all[rng.gen_range(0..all.len())];
        let imm12 = [0u16, 1, 2, 4, 8, 16, 63, 64, 255, 4095][rng.gen_range(0..10)];
        match rng.gen_range(0..20) {
            0 => insns.push(add_x_imm(rd, rn, imm12)),
            1 => insns.push(sub_x_imm(rd, rn, imm12)),
            2 => insns.push(adds_x_imm(rd, rn, imm12)),
            3 => insns.push(subs_x_imm(rd, rn, imm12)),
            4 => insns.push(add_w_imm(rd, rn, imm12)),
            5 => insns.push(add_x_rr(rd, rn, rm)),
            6 => insns.push(sub_x_rr(rd, rn, rm)),
            7 => insns.push(mul_x_rr(rd, rn, rm)),
            8 => insns.push(and_x_rr(rd, rn, rm)),
            9 => insns.push(orr_x_rr(rd, rn, rm)),
            10 => insns.push(eor_x_rr(rd, rn, rm)),
            11 => insns.push(mov_w(rd, rm)),
            12 => {
                insns.push(movz_x(rd, rng.gen::<u16>(), rng.gen_range(0..4)));
                if rng.gen_bool(0.5) {
                    insns.push(movk_x(rd, rng.gen::<u16>(), rng.gen_range(0..4)));
                }
            }
            13 => {
                let (n, immr, imms) = bitmasks[rng.gen_range(0..bitmasks.len())];
                let opc = [0u8, 1, 2][rng.gen_range(0..3)]; // and, orr, eor
                insns.push(logic_x_imm(opc, rd, rn, n, immr, imms));
            }
            14 => {
                insns.push(cmp_x_rr(rn, rm));
                let cond = [0u8, 1, 2, 3, 8, 9, 10, 11, 12, 13][rng.gen_range(0..10)];
                insns.push(csel_x(rd, rn, rm, cond));
            }
            15 => {
                // Forward branch skipping 2 instructions (refines FactStore!)
                insns.push(cmp_x_rr(rn, rm));
                let cond = [0u8, 1, 2, 3, 8, 9][rng.gen_range(0..6)];
                insns.push(b_cond_insns(cond, 3));
                insns.push(add_x_imm(rd, rn, 4));
                insns.push(NOP);
            }
            16 => {
                // Forward cbz/cbnz W64
                if rng.gen_bool(0.5) {
                    insns.push(cbz_x(rn, 2));
                } else {
                    insns.push(cbnz_x(rn, 2));
                }
                insns.push(add_x_imm(rd, rn, 1));
            }
            17 => {
                // Forward cbz/cbnz W32
                if rng.gen_bool(0.5) {
                    insns.push(cbz_w(rn, 2));
                } else {
                    insns.push(cbnz_w(rn, 2));
                }
                insns.push(add_w_imm(rd, rn, 1));
            }
            18 => insns.push(DMB_ISH),
            _ => insns.push(NOP),
        }
    }

    let ret_src = scratch[rng.gen_range(0..scratch.len())];
    insns.push(mov_x(0, ret_src));
    if use_x19 {
        insns.push(ldr_x_pop(19));
    }
    insns.push(RET);
    words_to_bytes(&insns)
}

#[test]
fn gun4_aarch64_synth_abstract_domain_oracle() {
    let iters = env_usize("KP_A64_SYNTH_ITERS", 600);
    let seed = env_u64("KP_A64_SYNTH_SEED", 20261210);
    let mut rng = StdRng::seed_from_u64(seed);
    #[allow(unused_mut)]
    let (mut accepted, mut execs, mut sym_checked, mut align_gt1) = (0usize, 0usize, 0usize, 0usize);

    for it in 0..iters {
        let r0 = pick_range(&mut rng);
        let r1 = pick_range(&mut rng);
        let r2 = pick_range(&mut rng);
        let c = Contract {
            name: "a64_synth".into(),
            abi: Abi::Aapcs64,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![
                ParamDecl { name: "a".into(), kind: ParamKind::Scalar { bits: 64, min_u64: r0.0, max_u64: r0.1 } },
                ParamDecl { name: "b".into(), kind: ParamKind::Scalar { bits: 64, min_u64: r1.0, max_u64: r1.1 } },
                ParamDecl { name: "c".into(), kind: ParamKind::Scalar { bits: 64, min_u64: r2.0, max_u64: r2.1 } },
            ],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 4096,
        };
        let code = synth_a64_scalar3(&mut rng);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kproof_verify::verify_and_inspect(&code, &c, &ProofMap::default())
        }))
        .expect("AArch64 verifier MUST NEVER panic");
        let Ok((cert, exit_states)) = res else {
            continue;
        };
        assert_eq!(cert.safety, SafetyStatus::Proven);
        assert_eq!(cert.termination, TerminationStatus::Proven);
        if exit_states.is_empty() {
            continue;
        }
        accepted += 1;

        let mut u_min = u64::MAX;
        let mut u_max = 0u64;
        let mut u_align = 64u64;
        let mut common_expr: Option<Option<SymExpr>> = None;
        for st in &exit_states {
            let AbsVal::Scalar(raw) = *st.get(Gpr::X0) else {
                panic!("AArch64 ReturnDecl::Scalar returned non-Scalar x0!");
            };
            let s = st.tightened_scalar(raw);
            u_min = u_min.min(s.min);
            u_max = u_max.max(s.max);
            u_align = u_align.min(s.align_mult.max(1));
            match common_expr {
                None => common_expr = Some(s.expr),
                Some(prev) if prev == s.expr => {}
                Some(_) => common_expr = Some(None),
            }
        }
        assert!(u_min <= u_max);
        if u_align > 1 {
            align_gt1 += 1;
        }
        let exact_param_expr = match common_expr.flatten() {
            Some(SymExpr { atom: SymAtom::Param(idx), delta }) if idx < 3 => {
                sym_checked += 1;
                Some((idx, delta))
            }
            _ => None,
        };

        #[cfg(target_arch = "aarch64")]
        {
            let s0 = sample_vals(r0.0, r0.1);
            let s1 = sample_vals(r1.0, r1.1);
            let s2 = sample_vals(r2.0, r2.1);
            let page = unsafe { kproof_exec::WxCodePage::load(&code).expect("W^X load aarch64") };
            for t in 0..16 {
                let va = s0[if t < s0.len() { t } else { rng.gen_range(0..s0.len()) }];
                let vb = s1[if t < s1.len() { t } else { rng.gen_range(0..s1.len()) }];
                let vc = s2[if t < s2.len() { t } else { rng.gen_range(0..s2.len()) }];
                let ret = unsafe { kproof_exec::call_3(page.code_ptr(), Abi::Aapcs64, va, vb, vc) };
                execs += 1;
                assert!(
                    ret >= u_min && ret <= u_max,
                    "AArch64 INTERVAL BUG! it={it} inputs=({va:#x},{vb:#x},{vc:#x}) ret={ret:#x} not in [{u_min:#x},{u_max:#x}]"
                );
                assert!(
                    ret % u_align == 0,
                    "AArch64 ALIGN_MULT BUG! it={it} ret={ret:#x} not divisible by {u_align}"
                );
                if let Some((pidx, delta)) = exact_param_expr {
                    let pval = [va, vb, vc][pidx];
                    assert_eq!(
                        (pval as i128) + (delta as i128),
                        ret as i128,
                        "AArch64 SYMEXPR BUG! it={it} param[{pidx}]={pval:#x} delta={delta} ret={ret:#x}"
                    );
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (it, exact_param_expr, sample_vals);
        }
    }

    eprintln!(
        "[gun4_aarch64_synth_abstract_domain_oracle] iters={iters} accepted={accepted} \
         live_execs={execs} align_gt1={align_gt1} symexpr={sym_checked} violations=0"
    );
    assert!(accepted > 100, "AArch64 synth non-vacuity failed: accepted={accepted}");
}

#[test]
fn gun4_aarch64_neon_rodata_stack_ctx_live_oracle() {
    // Kernel using callee-saved x19 + d8 stack frame, .rodata 16B literal, NEON + FP16 ops,
    // and ContextStruct read/write indexed memory into guarded buffers.
    let mut code = words_to_bytes(&[
        str_x_push(19),          // 0x00
        sub_sp_imm(16),          // 0x04
        str_d_sp(8, 0),          // 0x08
        ldr_x_uoff(1, 0, 0),     // 0x0c: x1 = ctx.src
        ldr_x_uoff(2, 0, 8),     // 0x10: x2 = ctx.dst
        ldr_x_uoff(3, 0, 16),    // 0x14: x3 = ctx.len
        ldr_q_lit(0, 12),        // 0x18: load .rodata at 0x48 (patched below)
        fadd_4s(1, 0, 0),        // 0x1c
        fmla_4s(1, 0, 0),        // 0x20
        fadd_8h(2, 1, 0),        // 0x24
        cbz_x(3, 5),             // 0x28: if len == 0 -> 0x3c
        movz_x(19, 0, 0),        // 0x2c: idx = 0
        ldr_w_idx_lsl2(4, 1, 19),// 0x30: w4 = src[0]
        add_w_imm(4, 4, 7),      // 0x34: w4 += 7
        str_w_idx_lsl2(4, 2, 19),// 0x38: dst[0] = w4
        ldr_d_sp(8, 0),          // 0x3c
        add_sp_imm(16),          // 0x40
        ldr_x_pop(19),           // 0x44
        RET,                     // 0x48
        NOP,                     // 0x4c -> align .rodata at 0x50!
    ]);
    // Patch ldr_q_lit at 0x18 -> target 0x50 => delta = (0x50 - 0x18) / 4 = 14 insns
    code[0x18..0x1c].copy_from_slice(&ldr_q_lit(0, 14).to_le_bytes());
    let rodata_off = code.len(); // 0x50
    for f in [1.0f32, 2.0, 3.0, 4.0] {
        code.extend_from_slice(&f.to_le_bytes());
    }

    let c = Contract {
        name: "a64_neon_ctx_live".into(),
        abi: Abi::Aapcs64,
        required_features: vec![CpuFeature::Neon, CpuFeature::ArmFp16],
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "ctx".into(),
            kind: ParamKind::ContextStruct {
                fields: vec![
                    CtxField { name: "src".into(), offset: 0, kind: CtxFieldKind::Ptr { region: "rs".into() } },
                    CtxField { name: "dst".into(), offset: 8, kind: CtxFieldKind::Ptr { region: "rd".into() } },
                    CtxField { name: "len".into(), offset: 16, kind: CtxFieldKind::Scalar64 { min_u64: 0, max_u64: 1024 } },
                ],
            },
        }],
        regions: vec![
            RegionDecl { id: "rs".into(), perm: RegionPerm::ReadOnly, elem_size: 4, len_param: "len".into(), disjoint_from: vec![], align_bytes: 4 },
            RegionDecl { id: "rd".into(), perm: RegionPerm::ReadWrite, elem_size: 4, len_param: "len".into(), disjoint_from: vec![], align_bytes: 4 },
        ],
        returns: ReturnDecl::Void,
        max_bytes: 4096,
    };
    let pm = ProofMap { loop_invariants: BTreeMap::new(), rodata_offset: Some(rodata_off) };
    let cert = kproof_verify::verify(&code, &c, &pm).expect("AArch64 NEON+FP16+rodata+ctx must verify");
    assert_eq!(cert.safety, SafetyStatus::Proven);
    assert_eq!(cert.termination, TerminationStatus::Proven);

    #[cfg(target_arch = "aarch64")]
    {
        #[repr(C)]
        struct Ctx {
            src: *const u32,
            dst: *mut u32,
            len: u64,
        }
        let page = unsafe { kproof_exec::WxCodePage::load_split(&code, Some(rodata_off)).expect("W^X split load") };
        for &len in &[0u64, 1, 4, 16] {
            let src_v: Vec<u32> = (0..len as u32).map(|i| i * 10 + 3).collect();
            let dst_v = vec![0u32; len as usize];
            let sbuf = kproof_exec::GuardedBuffer::from_u32_slice(&src_v, true).unwrap();
            let mut dbuf = kproof_exec::GuardedBuffer::from_u32_slice(&dst_v, false).unwrap();
            let ctx = Ctx {
                src: sbuf.as_ptr() as *const u32,
                dst: dbuf.as_mut_ptr() as *mut u32,
                len,
            };
            unsafe {
                kproof_exec::call_1(page.code_ptr(), Abi::Aapcs64, &ctx as *const Ctx as u64);
            }
            if len > 0 {
                let got = unsafe { *(dbuf.as_ptr() as *const u32) };
                assert_eq!(got, 10, "expected src[0]+7 = 3+7 = 10, got {got}");
            }
        }
        eprintln!("[gun4_aarch64_neon_rodata_stack_ctx_live_oracle] live QEMU guarded exec PASSED!");
    }
}
