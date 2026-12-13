#![cfg(target_arch = "x86_64")]
//! Gun #6 — Hardware ABI-Canary Fuzzer (`push`/`pop`, Win64 `xmm6..15` frames, SIMD, branches).
//!
//! Synthesizes random x86-64 kernels using callee-saved GPRs (`rbx`, `rbp`, `r12`..`r15`, plus
//! Win64 `rdi`/`rsi`), Win64 `sub rsp, N; vmovups [rsp+k], xmm6..15; ...; vmovups xmm6..15, [rsp+k];
//! add rsp, N` save frames, AVX2/AVX-512 vector ops, `vzeroupper`, conditional early exits, AND
//! deliberate prologue/epilogue corruptions (wrong pop order, skipped restore on an exit path,
//! missing XMM save, wrong stack offset).
//!
//! Every kernel that `kproof_verify::verify` ACCEPTS is executed live through an inline-asm
//! hardware ABI-canary trampoline that poisons EVERY callee-saved GPR, EVERY Win64 `xmm6..15`,
//! `RFLAGS.DF`, `MXCSR`, caller stack guard, and `rsp`, asserting bit-for-bit preservation!
//!
//! Env knobs:
//!   KP_CANARY_ITERS=2000  (default 500 for smoke; set 10000+ for deep campaign)
//!   KP_CANARY_SEED=20261210

use iced_x86::code_asm::*;
use kproof_exec::WxCodePage;
use kproof_spec::{Abi, Contract, CpuFeature, FpPolicy, ParamDecl, ParamKind, ProofMap, ReturnDecl};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::arch::asm;

const POISON_RBX: u64 = 0x1111_2222_3333_4444;
const POISON_RBP: u64 = 0x2222_3333_4444_5555;
const POISON_R12: u64 = 0x3333_4444_5555_6666;
const POISON_R13: u64 = 0x4444_5555_6666_7777;
const POISON_R14: u64 = 0x5555_6666_7777_8888;
const POISON_R15: u64 = 0x6666_7777_8888_9999;
#[cfg(windows)]
const POISON_RDI: u64 = 0x7777_8888_9999_AAAA;
#[cfg(windows)]
const POISON_RSI: u64 = 0x8888_9999_AAAA_BBBB;
const STACK_GUARD: u64 = 0xCAFE_BABE_DEAD_10CC;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[repr(C, align(16))]
struct AbiCanaryState {
    fn_ptr: usize,           // +0
    arg0: u64,               // +8
    arg1: u64,               // +16
    arg2: u64,               // +24
    arg3: u64,               // +32
    ret_rax: u64,            // +40
    out_rbx: u64,            // +48
    out_rbp: u64,            // +56
    out_r12: u64,            // +64
    out_r13: u64,            // +72
    out_r14: u64,            // +80
    out_r15: u64,            // +88
    out_rdi: u64,            // +96
    out_rsi: u64,            // +104
    rsp_delta: i64,          // +112
    rflags: u64,             // +120
    mxcsr_before: u32,       // +128
    mxcsr_after: u32,        // +132
    guard_ok: u64,           // +136
    out_xmm: [[u64; 2]; 10], // +144..304
    in_xmm: [[u64; 2]; 10],  // +304..464
}

impl AbiCanaryState {
    fn new(fn_ptr: *const u8, args: [u64; 4]) -> Self {
        let mut in_xmm = [[0u64; 2]; 10];
        for (i, pair) in in_xmm.iter_mut().enumerate() {
            let tag = (i as u64) + 6;
            pair[0] = 0xDEAD_BEEF_0000_0000u64 | (tag << 16) | 0x1111;
            pair[1] = 0xBEEF_CAFE_0000_0000u64 | (tag << 16) | 0x2222;
        }
        Self {
            fn_ptr: fn_ptr as usize,
            arg0: args[0],
            arg1: args[1],
            arg2: args[2],
            arg3: args[3],
            ret_rax: 0,
            out_rbx: 0,
            out_rbp: 0,
            out_r12: 0,
            out_r13: 0,
            out_r14: 0,
            out_r15: 0,
            out_rdi: 0,
            out_rsi: 0,
            rsp_delta: 0,
            rflags: 0,
            mxcsr_before: 0,
            mxcsr_after: 0,
            guard_ok: 0,
            out_xmm: [[0u64; 2]; 10],
            in_xmm,
        }
    }

    fn violations(&self) -> Vec<String> {
        let mut errs = Vec::new();
        if self.out_rbx != POISON_RBX { errs.push(format!("rbx clobbered: {:016x}", self.out_rbx)); }
        if self.out_rbp != POISON_RBP { errs.push(format!("rbp clobbered: {:016x}", self.out_rbp)); }
        if self.out_r12 != POISON_R12 { errs.push(format!("r12 clobbered: {:016x}", self.out_r12)); }
        if self.out_r13 != POISON_R13 { errs.push(format!("r13 clobbered: {:016x}", self.out_r13)); }
        if self.out_r14 != POISON_R14 { errs.push(format!("r14 clobbered: {:016x}", self.out_r14)); }
        if self.out_r15 != POISON_R15 { errs.push(format!("r15 clobbered: {:016x}", self.out_r15)); }
        #[cfg(windows)]
        {
            if self.out_rdi != POISON_RDI { errs.push(format!("Win64 rdi clobbered: {:016x}", self.out_rdi)); }
            if self.out_rsi != POISON_RSI { errs.push(format!("Win64 rsi clobbered: {:016x}", self.out_rsi)); }
            for i in 0..10 {
                if self.out_xmm[i] != self.in_xmm[i] {
                    errs.push(format!(
                        "Win64 xmm{} clobbered: want {:016x}:{:016x} got {:016x}:{:016x}",
                        i + 6, self.in_xmm[i][1], self.in_xmm[i][0], self.out_xmm[i][1], self.out_xmm[i][0]
                    ));
                }
            }
        }
        if self.rsp_delta != 0 { errs.push(format!("rsp_delta={}", self.rsp_delta)); }
        if (self.rflags & (1 << 10)) != 0 { errs.push(format!("RFLAGS.DF set: {:x}", self.rflags)); }
        if (self.mxcsr_after & !0x3Fu32) != (self.mxcsr_before & !0x3Fu32) {
            errs.push(format!("MXCSR control modified: {:08x} -> {:08x}", self.mxcsr_before, self.mxcsr_after));
        }
        if self.guard_ok != 1 { errs.push("caller stack guard overwritten".into()); }
        errs
    }
}

#[cfg(windows)]
unsafe fn invoke_with_abi_canaries(state: &mut AbiCanaryState) {
    asm!(
        "push rbx", "push rbp", "push r12", "push r13", "push r14", "push r15", "push rdi", "push rsi",
        "mov r11, rsp", "and rsp, -16", "sub rsp, 256",
        "mov [rsp + 40], r11", "mov [rsp + 48], r10", "mov [rsp + 56], rsp",
        "movdqu [rsp + 64], xmm6", "movdqu [rsp + 80], xmm7", "movdqu [rsp + 96], xmm8",
        "movdqu [rsp + 112], xmm9", "movdqu [rsp + 128], xmm10", "movdqu [rsp + 144], xmm11",
        "movdqu [rsp + 160], xmm12", "movdqu [rsp + 176], xmm13", "movdqu [rsp + 192], xmm14",
        "movdqu [rsp + 208], xmm15",
        "mov rax, {guard}", "mov [rsp + 32], rax",
        "stmxcsr dword ptr [r10 + 128]",
        "movdqu xmm6, [r10 + 304]", "movdqu xmm7, [r10 + 320]", "movdqu xmm8, [r10 + 336]",
        "movdqu xmm9, [r10 + 352]", "movdqu xmm10, [r10 + 368]", "movdqu xmm11, [r10 + 384]",
        "movdqu xmm12, [r10 + 400]", "movdqu xmm13, [r10 + 416]", "movdqu xmm14, [r10 + 432]",
        "movdqu xmm15, [r10 + 448]",
        "mov rcx, [r10 + 8]", "mov rdx, [r10 + 16]", "mov r8, [r10 + 24]", "mov r9, [r10 + 32]",
        "mov r11, [r10 + 0]",
        "mov rbx, {p_rbx}", "mov rbp, {p_rbp}", "mov r12, {p_r12}", "mov r13, {p_r13}",
        "mov r14, {p_r14}", "mov r15, {p_r15}", "mov rdi, {p_rdi}", "mov rsi, {p_rsi}",
        "mov rax, 0xFEEDFACECAFEBABE", "cld", "call r11",
        "mov r10, [rsp + 48]",
        "mov [r10 + 40], rax", "mov [r10 + 48], rbx", "mov [r10 + 56], rbp",
        "mov [r10 + 64], r12", "mov [r10 + 72], r13", "mov [r10 + 80], r14",
        "mov [r10 + 88], r15", "mov [r10 + 96], rdi", "mov [r10 + 104], rsi",
        "mov r11, rsp", "sub r11, [rsp + 56]", "mov [r10 + 112], r11",
        "pushfq", "pop r11", "mov [r10 + 120], r11",
        "stmxcsr dword ptr [r10 + 132]",
        "mov r11, {guard}", "xor rax, rax", "cmp [rsp + 32], r11", "sete al", "mov [r10 + 136], rax",
        "movdqu [r10 + 144], xmm6", "movdqu [r10 + 160], xmm7", "movdqu [r10 + 176], xmm8",
        "movdqu [r10 + 192], xmm9", "movdqu [r10 + 208], xmm10", "movdqu [r10 + 224], xmm11",
        "movdqu [r10 + 240], xmm12", "movdqu [r10 + 256], xmm13", "movdqu [r10 + 272], xmm14",
        "movdqu [r10 + 288], xmm15",
        "movdqu xmm6, [rsp + 64]", "movdqu xmm7, [rsp + 80]", "movdqu xmm8, [rsp + 96]",
        "movdqu xmm9, [rsp + 112]", "movdqu xmm10, [rsp + 128]", "movdqu xmm11, [rsp + 144]",
        "movdqu xmm12, [rsp + 160]", "movdqu xmm13, [rsp + 176]", "movdqu xmm14, [rsp + 192]",
        "movdqu xmm15, [rsp + 208]",
        "mov rsp, [rsp + 40]",
        "pop rsi", "pop rdi", "pop r15", "pop r14", "pop r13", "pop r12", "pop rbp", "pop rbx",
        inout("r10") state => _,
        p_rbx = const POISON_RBX, p_rbp = const POISON_RBP, p_r12 = const POISON_R12,
        p_r13 = const POISON_R13, p_r14 = const POISON_R14, p_r15 = const POISON_R15,
        p_rdi = const POISON_RDI, p_rsi = const POISON_RSI, guard = const STACK_GUARD,
        clobber_abi("win64"),
    );
}

#[cfg(unix)]
unsafe fn invoke_with_abi_canaries(state: &mut AbiCanaryState) {
    asm!(
        "push rbx", "push rbp", "push r12", "push r13", "push r14", "push r15",
        "mov r11, rsp", "and rsp, -16", "sub rsp, 96",
        "mov [rsp + 40], r11", "mov [rsp + 48], r10", "mov [rsp + 56], rsp",
        "mov rax, {guard}", "mov [rsp + 32], rax",
        "stmxcsr dword ptr [r10 + 128]",
        "mov rdi, [r10 + 8]", "mov rsi, [r10 + 16]", "mov rdx, [r10 + 24]", "mov rcx, [r10 + 32]",
        "mov r11, [r10 + 0]",
        "mov rbx, {p_rbx}", "mov rbp, {p_rbp}", "mov r12, {p_r12}",
        "mov r13, {p_r13}", "mov r14, {p_r14}", "mov r15, {p_r15}",
        "mov rax, 0xFEEDFACECAFEBABE", "cld", "call r11",
        "mov r10, [rsp + 48]",
        "mov [r10 + 40], rax", "mov [r10 + 48], rbx", "mov [r10 + 56], rbp",
        "mov [r10 + 64], r12", "mov [r10 + 72], r13", "mov [r10 + 80], r14", "mov [r10 + 88], r15",
        "mov r11, rsp", "sub r11, [rsp + 56]", "mov [r10 + 112], r11",
        "pushfq", "pop r11", "mov [r10 + 120], r11",
        "stmxcsr dword ptr [r10 + 132]",
        "mov r11, {guard}", "xor rax, rax", "cmp [rsp + 32], r11", "sete al", "mov [r10 + 136], rax",
        "mov rsp, [rsp + 40]",
        "pop r15", "pop r14", "pop r13", "pop r12", "pop rbp", "pop rbx",
        inout("r10") state => _,
        p_rbx = const POISON_RBX, p_rbp = const POISON_RBP, p_r12 = const POISON_R12,
        p_r13 = const POISON_R13, p_r14 = const POISON_R14, p_r15 = const POISON_R15,
        guard = const STACK_GUARD,
        clobber_abi("sysv64"),
    );
}

#[test]
fn gun6_hardware_abi_canary_prologue_epilogue_simd_fuzzer() {
    let iters = env_usize("KP_CANARY_ITERS", 500);
    let seed = env_u64("KP_CANARY_SEED", 20261210);
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl");
    if !has_avx2 {
        return;
    }

    let abi = Abi::host();
    let cs_gprs: Vec<AsmRegister64> = match abi {
        Abi::Win64 => vec![rbx, rbp, r12, r13, r14, r15, rdi, rsi],
        Abi::SysV64 => vec![rbx, rbp, r12, r13, r14, r15],
        Abi::Aapcs64 => unreachable!(),
    };
    let xmms = [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15];
    let ymms = [ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14, ymm15];
    let zmms = [zmm6, zmm7, zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15];

    let mut feats = vec![CpuFeature::Avx2];
    if has_avx512 {
        feats.extend([CpuFeature::Avx512F, CpuFeature::Avx512Dq, CpuFeature::Avx512Vl]);
    }
    let c = Contract {
        name: "abi_canary_fuzz".into(),
        abi,
        required_features: feats,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl { name: "a".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 } },
            ParamDecl { name: "b".into(), kind: ParamKind::Scalar { bits: 64, min_u64: 0, max_u64: 1000 } },
        ],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    };
    let (p0, p1) = match abi {
        Abi::Win64 => (rcx, rdx),
        Abi::SysV64 => (rdi, rsi),
        Abi::Aapcs64 => unreachable!(),
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let (mut accepted, mut rejected, mut canary_execs) = (0usize, 0usize, 0usize);

    for it in 0..iters {
        let mut a = CodeAssembler::new(64).unwrap();
        let n_gpr = rng.gen_range(0..=cs_gprs.len().min(5));
        let mut chosen_gprs: Vec<AsmRegister64> = Vec::new();
        for _ in 0..n_gpr {
            let g = cs_gprs[rng.gen_range(0..cs_gprs.len())];
            if !chosen_gprs.contains(&g) {
                chosen_gprs.push(g);
            }
        }
        let n_xmm = if abi == Abi::Win64 { rng.gen_range(0..=4) } else { 0 };
        let mut chosen_xmms: Vec<usize> = Vec::new();
        for _ in 0..n_xmm {
            let x = rng.gen_range(0..10);
            if !chosen_xmms.contains(&x) {
                chosen_xmms.push(x);
            }
        }
        // Fault injection: 0..=2 clean, 3 wrong pop order, 4 skip one restore, 5 clobber unsaved cs, 6 skip vzeroupper/restore on branch
        let fault_mode = rng.gen_range(0..7);

        // Prologue: push callee-saved GPRs, then optional Win64 XMM save frame
        for &g in &chosen_gprs {
            a.push(g).unwrap();
        }
        if !chosen_xmms.is_empty() {
            let frame_sz = (chosen_xmms.len() * 16) as i32;
            a.sub(rsp, frame_sz).unwrap();
            for (slot, &xi) in chosen_xmms.iter().enumerate() {
                a.vmovups(xmmword_ptr(rsp + (slot * 16) as i32), xmms[xi]).unwrap();
            }
        }

        // Body: clobber all saved GPRs & XMMs (plus optional AVX2/AVX-512 upper lanes!)
        a.mov(rax, p0).unwrap();
        for &g in &chosen_gprs {
            a.mov(g, p1).unwrap();
            a.add(g, 13).unwrap();
            a.add(rax, g).unwrap();
        }
        for &xi in &chosen_xmms {
            if has_avx512 && rng.gen_bool(0.5) {
                a.vpxord(zmms[xi], zmms[xi], zmms[xi]).unwrap();
            } else {
                a.vpxor(ymms[xi], ymms[xi], ymms[xi]).unwrap();
            }
        }
        if fault_mode == 5 {
            // Adversarial: clobber an UNSAVED callee-saved register!
            if let Some(&unsaved) = cs_gprs.iter().find(|g| !chosen_gprs.contains(g)) {
                a.xor(unsaved, unsaved).unwrap();
            } else if abi == Abi::Win64 {
                if let Some(ux) = (0..10).find(|x| !chosen_xmms.contains(x)) {
                    a.vpxor(xmms[ux], xmms[ux], xmms[ux]).unwrap();
                }
            }
        }

        // Optional conditional early exit branch (tests epilogue discipline on ALL exit paths!)
        let mut lbl_epilogue = a.create_label();
        if rng.gen_bool(0.5) {
            a.cmp(p0, p1).unwrap();
            if fault_mode == 6 {
                // Adversarial: branch directly past epilogue restore to a raw `ret`!
                let mut lbl_bad_ret = a.create_label();
                a.jb(lbl_bad_ret).unwrap();
                a.jmp(lbl_epilogue).unwrap();
                a.set_label(&mut lbl_bad_ret).unwrap();
                a.ret().unwrap();
            } else {
                a.jb(lbl_epilogue).unwrap();
                a.add(rax, 7).unwrap();
            }
        }

        a.set_label(&mut lbl_epilogue).unwrap();
        // Epilogue
        if !chosen_xmms.is_empty() {
            let restore_count = if fault_mode == 4 { chosen_xmms.len() - 1 } else { chosen_xmms.len() };
            for slot in 0..restore_count {
                let xi = if fault_mode == 3 && chosen_xmms.len() >= 2 {
                    chosen_xmms[(slot + 1) % chosen_xmms.len()]
                } else {
                    chosen_xmms[slot]
                };
                a.vmovups(xmms[xi], xmmword_ptr(rsp + (slot * 16) as i32)).unwrap();
            }
            let frame_sz = (chosen_xmms.len() * 16) as i32;
            a.add(rsp, frame_sz).unwrap();
        }
        if !chosen_xmms.is_empty() || has_avx2 {
            a.vzeroupper().unwrap();
        }
        let mut pops = chosen_gprs.clone();
        pops.reverse();
        if fault_mode == 3 && pops.len() >= 2 {
            pops.swap(0, 1);
        }
        if fault_mode == 4 && !pops.is_empty() {
            pops.pop();
        }
        for g in pops {
            a.pop(g).unwrap();
        }
        a.ret().unwrap();

        let Ok(code) = a.assemble(0) else { continue };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kproof_verify::verify(&code, &c, &ProofMap::default())
        }))
        .expect("verifier MUST NEVER panic during ABI canary fuzz");
        if res.is_err() {
            rejected += 1;
            continue;
        }
        accepted += 1;

        let page = unsafe { WxCodePage::load(&code).expect("W^X load") };
        for &(a0, a1) in &[(0u64, 5u64), (10, 3), (42, 42)] {
            let mut st = AbiCanaryState::new(page.code_ptr(), [a0, a1, 0, 0]);
            unsafe { invoke_with_abi_canaries(&mut st) };
            canary_execs += 1;
            let errs = st.violations();
            if !errs.is_empty() {
                let dis = kproof_verify::disassemble(&code);
                panic!(
                    "HARDWARE ABI CANARY VIOLATION on ACCEPTED kernel! it={it} fault_mode={fault_mode} \
                     errs={errs:?}\ndisasm={dis:#?}"
                );
            }
        }
    }

    eprintln!(
        "[gun6_hardware_abi_canary_prologue_epilogue_simd_fuzzer] iters={iters} accepted={accepted} \
         rejected={rejected} canary_execs={canary_execs} abi_violations=0"
    );
    assert!(
        accepted > 50 && rejected > 50 && canary_execs > 150,
        "ABI canary non-vacuity failed: accepted={accepted} rejected={rejected}"
    );
}
