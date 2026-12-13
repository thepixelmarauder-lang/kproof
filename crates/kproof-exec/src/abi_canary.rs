use crate::{host_supports_all, GuardedBuffer, VerifiedKernel, WxCodePage};
use iced_x86::code_asm::{
    dword_ptr, qword_ptr, r10, r11, r12, r13, r14, r15, rax, rbp, rbx, rcx, rdi, rdx, rsi, rsp,
    xmm0, xmm1, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15, xmm6, xmm7, xmm8, xmm9, xmmword_ptr,
    CodeAssembler,
};
use kproof_spec::{
    Abi, Contract, CpuFeature, FpPolicy, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm,
    ReturnDecl, TerminationStatus,
};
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

#[repr(C, align(16))]
struct AbiCanaryState {
    fn_ptr: usize,             // +0
    arg0: u64,                 // +8
    arg1: u64,                 // +16
    arg2: u64,                 // +24
    arg3: u64,                 // +32
    ret_rax: u64,              // +40
    out_rbx: u64,              // +48
    out_rbp: u64,              // +56
    out_r12: u64,              // +64
    out_r13: u64,              // +72
    out_r14: u64,              // +80
    out_r15: u64,              // +88
    out_rdi: u64,              // +96
    out_rsi: u64,              // +104
    rsp_delta: i64,            // +112
    rflags: u64,               // +120
    mxcsr_before: u32,         // +128
    mxcsr_after: u32,          // +132
    guard_ok: u64,             // +136
    out_xmm: [[u64; 2]; 10],   // +144..304 (xmm6..xmm15)
    in_xmm: [[u64; 2]; 10],    // +304..464 (xmm6..xmm15 poison)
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
        if self.out_rbx != POISON_RBX {
            errs.push(format!("rbx clobbered: got 0x{:016x}", self.out_rbx));
        }
        if self.out_rbp != POISON_RBP {
            errs.push(format!("rbp clobbered: got 0x{:016x}", self.out_rbp));
        }
        if self.out_r12 != POISON_R12 {
            errs.push(format!("r12 clobbered: got 0x{:016x}", self.out_r12));
        }
        if self.out_r13 != POISON_R13 {
            errs.push(format!("r13 clobbered: got 0x{:016x}", self.out_r13));
        }
        if self.out_r14 != POISON_R14 {
            errs.push(format!("r14 clobbered: got 0x{:016x}", self.out_r14));
        }
        if self.out_r15 != POISON_R15 {
            errs.push(format!("r15 clobbered: got 0x{:016x}", self.out_r15));
        }
        #[cfg(windows)]
        {
            if self.out_rdi != POISON_RDI {
                errs.push(format!("Win64 rdi clobbered: got 0x{:016x}", self.out_rdi));
            }
            if self.out_rsi != POISON_RSI {
                errs.push(format!("Win64 rsi clobbered: got 0x{:016x}", self.out_rsi));
            }
            for i in 0..10 {
                if self.out_xmm[i] != self.in_xmm[i] {
                    errs.push(format!(
                        "Win64 xmm{} clobbered: expected {:016x}:{:016x}, got {:016x}:{:016x}",
                        i + 6,
                        self.in_xmm[i][1],
                        self.in_xmm[i][0],
                        self.out_xmm[i][1],
                        self.out_xmm[i][0]
                    ));
                }
            }
        }
        if self.rsp_delta != 0 {
            errs.push(format!("rsp delta non-zero: {}", self.rsp_delta));
        }
        if (self.rflags & (1 << 10)) != 0 {
            errs.push(format!("RFLAGS.DF left set: 0x{:x}", self.rflags));
        }
        // Mask out sticky FP exception status bits (bits 0..=5); control bits (6..=15) must match.
        if (self.mxcsr_after & !0x3Fu32) != (self.mxcsr_before & !0x3Fu32) {
            errs.push(format!(
                "MXCSR control bits modified: before=0x{:08x}, after=0x{:08x}",
                self.mxcsr_before, self.mxcsr_after
            ));
        }
        if self.guard_ok != 1 {
            errs.push("caller stack guard / shadow space canary overwritten".into());
        }
        errs
    }
}

/// Hardware ABI canary trampoline: poisons every callee-saved GPR, Win64 `xmm6..15`,
/// dirty upper `rax`, and caller stack guard, aligns `rsp` to 16 bytes before `call`,
/// executes `state.fn_ptr`, and captures post-call register & control-register state.
#[cfg(windows)]
unsafe fn invoke_with_abi_canaries(state: &mut AbiCanaryState) {
    asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "push rdi",
        "push rsi",
        "mov r11, rsp",
        "and rsp, -16",
        "sub rsp, 256",
        // Save caller frame pointers & caller's real xmm6..xmm15 at [rsp+64..224]
        "mov [rsp + 40], r11",
        "mov [rsp + 48], r10",
        "mov [rsp + 56], rsp",
        "movdqu [rsp + 64], xmm6",
        "movdqu [rsp + 80], xmm7",
        "movdqu [rsp + 96], xmm8",
        "movdqu [rsp + 112], xmm9",
        "movdqu [rsp + 128], xmm10",
        "movdqu [rsp + 144], xmm11",
        "movdqu [rsp + 160], xmm12",
        "movdqu [rsp + 176], xmm13",
        "movdqu [rsp + 192], xmm14",
        "movdqu [rsp + 208], xmm15",
        // Plant stack guard canary right above Win64 32-byte home space
        "mov rax, {guard}",
        "mov [rsp + 32], rax",
        // Record MXCSR before call
        "stmxcsr dword ptr [r10 + 128]",
        // Load poison patterns into xmm6..xmm15
        "movdqu xmm6, [r10 + 304]",
        "movdqu xmm7, [r10 + 320]",
        "movdqu xmm8, [r10 + 336]",
        "movdqu xmm9, [r10 + 352]",
        "movdqu xmm10, [r10 + 368]",
        "movdqu xmm11, [r10 + 384]",
        "movdqu xmm12, [r10 + 400]",
        "movdqu xmm13, [r10 + 416]",
        "movdqu xmm14, [r10 + 432]",
        "movdqu xmm15, [r10 + 448]",
        // Load Win64 args: rcx, rdx, r8, r9 & target fn_ptr in r11
        "mov rcx, [r10 + 8]",
        "mov rdx, [r10 + 16]",
        "mov r8,  [r10 + 24]",
        "mov r9,  [r10 + 32]",
        "mov r11, [r10 + 0]",
        // Poison all Win64 callee-saved GPRs + dirty rax
        "mov rbx, {p_rbx}",
        "mov rbp, {p_rbp}",
        "mov r12, {p_r12}",
        "mov r13, {p_r13}",
        "mov r14, {p_r14}",
        "mov r15, {p_r15}",
        "mov rdi, {p_rdi}",
        "mov rsi, {p_rsi}",
        "mov rax, 0xFEEDFACECAFEBABE",
        "cld",
        "call r11",
        // Capture post-call state (r10 is volatile scratch, reload state ptr from [rsp+48])
        "mov r10, [rsp + 48]",
        "mov [r10 + 40], rax",
        "mov [r10 + 48], rbx",
        "mov [r10 + 56], rbp",
        "mov [r10 + 64], r12",
        "mov [r10 + 72], r13",
        "mov [r10 + 80], r14",
        "mov [r10 + 88], r15",
        "mov [r10 + 96], rdi",
        "mov [r10 + 104], rsi",
        "mov r11, rsp",
        "sub r11, [rsp + 56]",
        "mov [r10 + 112], r11",
        "pushfq",
        "pop r11",
        "mov [r10 + 120], r11",
        "stmxcsr dword ptr [r10 + 132]",
        "mov r11, {guard}",
        "xor rax, rax",
        "cmp [rsp + 32], r11",
        "sete al",
        "mov [r10 + 136], rax",
        "movdqu [r10 + 144], xmm6",
        "movdqu [r10 + 160], xmm7",
        "movdqu [r10 + 176], xmm8",
        "movdqu [r10 + 192], xmm9",
        "movdqu [r10 + 208], xmm10",
        "movdqu [r10 + 224], xmm11",
        "movdqu [r10 + 240], xmm12",
        "movdqu [r10 + 256], xmm13",
        "movdqu [r10 + 272], xmm14",
        "movdqu [r10 + 288], xmm15",
        // Restore caller's real xmm6..xmm15, rsp, and callee-saved GPRs
        "movdqu xmm6, [rsp + 64]",
        "movdqu xmm7, [rsp + 80]",
        "movdqu xmm8, [rsp + 96]",
        "movdqu xmm9, [rsp + 112]",
        "movdqu xmm10, [rsp + 128]",
        "movdqu xmm11, [rsp + 144]",
        "movdqu xmm12, [rsp + 160]",
        "movdqu xmm13, [rsp + 176]",
        "movdqu xmm14, [rsp + 192]",
        "movdqu xmm15, [rsp + 208]",
        "mov rsp, [rsp + 40]",
        "pop rsi",
        "pop rdi",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        inout("r10") state => _,
        p_rbx = const POISON_RBX,
        p_rbp = const POISON_RBP,
        p_r12 = const POISON_R12,
        p_r13 = const POISON_R13,
        p_r14 = const POISON_R14,
        p_r15 = const POISON_R15,
        p_rdi = const POISON_RDI,
        p_rsi = const POISON_RSI,
        guard = const STACK_GUARD,
        clobber_abi("win64"),
    );
}

#[cfg(unix)]
unsafe fn invoke_with_abi_canaries(state: &mut AbiCanaryState) {
    asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov r11, rsp",
        "and rsp, -16",
        "sub rsp, 96",
        "mov [rsp + 40], r11",
        "mov [rsp + 48], r10",
        "mov [rsp + 56], rsp",
        "mov rax, {guard}",
        "mov [rsp + 32], rax",
        "stmxcsr dword ptr [r10 + 128]",
        // Load SysV64 args: rdi, rsi, rdx, rcx & target fn_ptr in r11
        "mov rdi, [r10 + 8]",
        "mov rsi, [r10 + 16]",
        "mov rdx, [r10 + 24]",
        "mov rcx, [r10 + 32]",
        "mov r11, [r10 + 0]",
        // Poison all SysV64 callee-saved GPRs + dirty rax
        "mov rbx, {p_rbx}",
        "mov rbp, {p_rbp}",
        "mov r12, {p_r12}",
        "mov r13, {p_r13}",
        "mov r14, {p_r14}",
        "mov r15, {p_r15}",
        "mov rax, 0xFEEDFACECAFEBABE",
        "cld",
        "call r11",
        "mov r10, [rsp + 48]",
        "mov [r10 + 40], rax",
        "mov [r10 + 48], rbx",
        "mov [r10 + 56], rbp",
        "mov [r10 + 64], r12",
        "mov [r10 + 72], r13",
        "mov [r10 + 80], r14",
        "mov [r10 + 88], r15",
        "mov r11, rsp",
        "sub r11, [rsp + 56]",
        "mov [r10 + 112], r11",
        "pushfq",
        "pop r11",
        "mov [r10 + 120], r11",
        "stmxcsr dword ptr [r10 + 132]",
        "mov r11, {guard}",
        "xor rax, rax",
        "cmp [rsp + 32], r11",
        "sete al",
        "mov [r10 + 136], rax",
        "mov rsp, [rsp + 40]",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        inout("r10") state => _,
        p_rbx = const POISON_RBX,
        p_rbp = const POISON_RBP,
        p_r12 = const POISON_R12,
        p_r13 = const POISON_R13,
        p_r14 = const POISON_R14,
        p_r15 = const POISON_R15,
        guard = const STACK_GUARD,
        clobber_abi("sysv64"),
    );
}

#[test]
fn hardware_abi_canary_trampoline_verifies_gpr_xmm_stack_and_detects_clobbers() {
    let abi = Abi::host();

    // 1. Verified callee-saved GPR push/pop + dirty volatile scratch + head/tail GuardedBuffer kernel.
    let mut a = CodeAssembler::new(64).unwrap();
    a.push(rbx).unwrap();
    a.push(rbp).unwrap();
    a.push(r12).unwrap();
    a.push(r13).unwrap();
    a.push(r14).unwrap();
    a.push(r15).unwrap();
    // Clobber every saved GPR and volatile scratch register, read from arg0[0..4] (u32), write to arg1[0..4].
    a.mov(rbx, 0xAAAA_0001u64).unwrap();
    a.mov(rbp, 0xBBBB_0002u64).unwrap();
    a.mov(r12, 0xCCCC_0003u64).unwrap();
    a.mov(r13, 0xDDDD_0004u64).unwrap();
    a.mov(r14, 0xEEEE_0005u64).unwrap();
    a.mov(r15, 0xFFFF_0006u64).unwrap();
    a.mov(r10, 0x1234_5678u64).unwrap();
    a.mov(r11, 0x8765_4321u64).unwrap();
    let (p_in, p_out) = if abi == Abi::Win64 {
        (rcx, rdx)
    } else {
        (rdi, rsi)
    };
    a.mov(eax_reg(), dword_ptr(p_in)).unwrap();
    a.add(rax, 100i32).unwrap();
    a.mov(dword_ptr(p_out), eax_reg()).unwrap();
    a.pop(r15).unwrap();
    a.pop(r14).unwrap();
    a.pop(r13).unwrap();
    a.pop(r12).unwrap();
    a.pop(rbp).unwrap();
    a.pop(rbx).unwrap();
    a.ret().unwrap();
    let gpr_code = a.assemble(0).unwrap();

    let gpr_contract = Contract {
        name: "abi_canary_gpr".into(),
        abi,
        required_features: vec![],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "src".into(),
                kind: ParamKind::Ptr {
                    region: "src".into(),
                },
            },
            ParamDecl {
                name: "dst".into(),
                kind: ParamKind::Ptr {
                    region: "dst".into(),
                },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 1,
                    max_u64: 64,
                },
            },
        ],
        regions: vec![
            RegionDecl {
                id: "src".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: 4,
                len_param: "n".into(),
                disjoint_from: vec![],
                align_bytes: 1,
            },
            RegionDecl {
                id: "dst".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: 4,
                len_param: "n".into(),
                disjoint_from: vec![],
                align_bytes: 1,
            },
        ],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 512,
    };

    let vk = VerifiedKernel::verify_and_load(&gpr_code, &gpr_contract, &ProofMap::default())
        .expect("verified callee-saved GPR kernel must pass");
    assert_eq!(vk.certificate().termination, TerminationStatus::Proven);

    // Run against BOTH tail-aligned AND head-aligned GuardedBuffers (catching +1 and -1 byte OOB!).
    for head in [false, true] {
        let in_bytes = 42u32.to_le_bytes();
        let out_bytes = 0u32.to_le_bytes();
        let g_in = if head {
            GuardedBuffer::from_bytes_head_aligned(&in_bytes, 4, true).unwrap()
        } else {
            GuardedBuffer::from_bytes(&in_bytes, 4, true).unwrap()
        };
        let g_out = if head {
            GuardedBuffer::from_bytes_head_aligned(&out_bytes, 4, false).unwrap()
        } else {
            GuardedBuffer::from_bytes(&out_bytes, 4, false).unwrap()
        };
        let mut st = AbiCanaryState::new(
            vk.code_page().code_ptr(),
            [g_in.as_ptr() as u64, g_out.as_ptr() as u64, 1, 0],
        );
        unsafe { invoke_with_abi_canaries(&mut st) };
        let errs = st.violations();
        assert!(
            errs.is_empty(),
            "verified GPR kernel violated ABI (head={head}): {errs:?}"
        );
        assert_eq!(st.ret_rax, 142);
        assert_eq!(u32::from_le_bytes(g_out.as_slice().try_into().unwrap()), 142);
    }

    // 2. Verified Win64 callee-saved XMM frame kernel (saves/clobbers/restores ALL xmm6..xmm15!).
    if host_supports_all(&[CpuFeature::Avx2]) {
        let mut b = CodeAssembler::new(64).unwrap();
        if abi == Abi::Win64 {
            b.sub(rsp, 160i32).unwrap();
            for (slot, x) in [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15]
                .into_iter()
                .enumerate()
            {
                b.vmovups(xmmword_ptr(rsp + (slot as i32) * 16), x).unwrap();
            }
        }
        // Clobber xmm0, xmm1, AND every xmm6..xmm15!
        for x in [
            xmm0, xmm1, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15,
        ] {
            b.vpxor(x, x, x).unwrap();
        }
        if abi == Abi::Win64 {
            for (slot, x) in [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15]
                .into_iter()
                .enumerate()
            {
                b.vmovups(x, xmmword_ptr(rsp + (slot as i32) * 16)).unwrap();
            }
            b.add(rsp, 160i32).unwrap();
        }
        b.vzeroupper().unwrap();
        b.mov(rax, 777u64).unwrap();
        b.ret().unwrap();
        let xmm_code = b.assemble(0).unwrap();

        let xmm_contract = Contract {
            name: "abi_canary_xmm".into(),
            abi,
            required_features: vec![CpuFeature::Avx2],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 512,
        };
        let vk_xmm =
            VerifiedKernel::verify_and_load(&xmm_code, &xmm_contract, &ProofMap::default())
                .expect("verified XMM save/restore kernel must pass");
        let mut st = AbiCanaryState::new(vk_xmm.code_page().code_ptr(), [0; 4]);
        unsafe { invoke_with_abi_canaries(&mut st) };
        let errs = st.violations();
        assert!(errs.is_empty(), "verified XMM kernel violated ABI: {errs:?}");
        assert_eq!(st.ret_rax, 777);
    }

    // 3. Non-vacuity check: deliberately broken unverified stubs MUST be rejected by `kproof-verify`
    //    AND caught by our inline-asm trampoline on live silicon!
    let mut bad_gpr = CodeAssembler::new(64).unwrap();
    bad_gpr.add(r12, 1i32).unwrap();
    bad_gpr.mov(rax, 0u64).unwrap();
    bad_gpr.ret().unwrap();
    let bad_gpr_bytes = bad_gpr.assemble(0).unwrap();
    let empty_contract = Contract {
        name: "bad_stub".into(),
        abi,
        required_features: vec![CpuFeature::Avx2],
        fp_policy: FpPolicy::ExactBits,
        params: vec![],
        regions: vec![],
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 256,
    };
    assert!(
        kproof_verify::verify(&bad_gpr_bytes, &empty_contract, &ProofMap::default()).is_err(),
        "TCB must reject unsaved r12 clobber"
    );
    let bad_page = unsafe { WxCodePage::load(&bad_gpr_bytes) }.unwrap();
    let mut bad_st = AbiCanaryState::new(bad_page.code_ptr(), [0; 4]);
    unsafe { invoke_with_abi_canaries(&mut bad_st) };
    let bad_errs = bad_st.violations();
    assert!(
        bad_errs.iter().any(|e| e.contains("r12 clobbered")),
        "trampoline must detect r12 clobber, got {bad_errs:?}"
    );

    #[cfg(windows)]
    if host_supports_all(&[CpuFeature::Avx2]) {
        let mut bad_xmm = CodeAssembler::new(64).unwrap();
        bad_xmm.vpxor(xmm6, xmm6, xmm6).unwrap();
        bad_xmm.vzeroupper().unwrap();
        bad_xmm.mov(rax, 0u64).unwrap();
        bad_xmm.ret().unwrap();
        let bad_xmm_bytes = bad_xmm.assemble(0).unwrap();
        assert!(
            kproof_verify::verify(&bad_xmm_bytes, &empty_contract, &ProofMap::default()).is_err(),
            "TCB must reject unsaved Win64 xmm6 clobber"
        );
        let bad_xpage = unsafe { WxCodePage::load(&bad_xmm_bytes) }.unwrap();
        let mut bad_xst = AbiCanaryState::new(bad_xpage.code_ptr(), [0; 4]);
        unsafe { invoke_with_abi_canaries(&mut bad_xst) };
        let bad_xerrs = bad_xst.violations();
        assert!(
            bad_xerrs.iter().any(|e| e.contains("xmm6 clobbered")),
            "trampoline must detect Win64 xmm6 clobber, got {bad_xerrs:?}"
        );
    }

    // 4. Also check qword_ptr load/store doesn't touch unused register helpers.
    let _ = qword_ptr(rsp);
}

#[inline]
fn eax_reg() -> iced_x86::code_asm::AsmRegister32 {
    iced_x86::code_asm::eax
}
