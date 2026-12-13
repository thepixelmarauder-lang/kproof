#![cfg(target_arch = "x86_64")]
//! Differential fuzzer for `kproof-verify`'s abstract domain against real tail-guard-paged CPU execution.
//!
//! Generates straight-line + forward-branch x86-64 programs deriving indices from `len` and loaded data
//! through masks, `cmp`/`jcc`, `test`/`je`, `cmov`, `lea`, 32-bit ops, shifts, `imul`, `popcnt`, `inc`/`dec`,
//! then performs 1..64-byte loads/stores at random scale/displacement. Every verifier-ACCEPTED program is
//! executed on exact-size tail-guard-paged `GuardedBuffer`s (`src` read-only) across boundary lengths.
use iced_x86::code_asm::*;
use kproof_exec::{call_3, GuardedBuffer, WxCodePage};
use kproof_spec::{
    Abi, Contract, CpuFeature, FpPolicy, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm,
    ReturnDecl,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

struct Gen {
    rng: StdRng,
    abi: Abi,
    avx512: bool,
    bmi_lzcnt: bool,
}

fn contract(
    abi: Abi,
    es_dst: u64,
    es_src: u64,
    nmin: u64,
    nmax: u64,
    avx512: bool,
    bmi_lzcnt: bool,
) -> Contract {
    let mut feats = vec![CpuFeature::Popcnt, CpuFeature::Avx2, CpuFeature::Fma];
    if bmi_lzcnt {
        feats.extend([CpuFeature::Bmi1, CpuFeature::Lzcnt]);
    }
    if avx512 {
        feats.extend([
            CpuFeature::Avx512F,
            CpuFeature::Avx512Bw,
            CpuFeature::Avx512Dq,
            CpuFeature::Avx512Vl,
        ]);
    }
    Contract {
        name: "dfz".into(),
        abi,
        required_features: feats,
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "d".into(),
                kind: ParamKind::Ptr { region: "rd".into() },
            },
            ParamDecl {
                name: "s".into(),
                kind: ParamKind::Ptr { region: "rs".into() },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: nmin,
                    max_u64: nmax,
                },
            },
        ],
        regions: vec![
            RegionDecl {
                id: "rd".into(),
                perm: RegionPerm::ReadWrite,
                elem_size: es_dst,
                len_param: "n".into(),
                disjoint_from: vec![],
                align_bytes: 1,
            },
            RegionDecl {
                id: "rs".into(),
                perm: RegionPerm::ReadOnly,
                elem_size: es_src,
                len_param: "n".into(),
                disjoint_from: vec![],
                align_bytes: 1,
            },
        ],
        returns: ReturnDecl::Void,
        max_bytes: 4096,
    }
}

impl Gen {
    fn regs(&self) -> (AsmRegister64, AsmRegister64, AsmRegister64) {
        match self.abi {
            Abi::Win64 => (rcx, rdx, r8),
            Abi::SysV64 => (rdi, rsi, rdx),
            Abi::Aapcs64 => unreachable!("x86-64 domain fuzzer"),
        }
    }
    fn scratch(&mut self) -> AsmRegister64 {
        [rax, r9, r10, r11][self.rng.gen_range(0..4)]
    }
    fn r32(r: AsmRegister64) -> AsmRegister32 {
        if r == rax {
            eax
        } else if r == r9 {
            r9d
        } else if r == r10 {
            r10d
        } else if r == r11 {
            r11d
        } else if r == r8 {
            r8d
        } else if r == rdx {
            edx
        } else if r == rcx {
            ecx
        } else if r == rsi {
            esi
        } else {
            edi
        }
    }
    fn idx_src(&mut self, nreg: AsmRegister64) -> AsmRegister64 {
        if self.rng.gen_bool(0.2) {
            nreg
        } else {
            self.scratch()
        }
    }
    fn imm(&mut self) -> i32 {
        let c = [
            0i32,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            31,
            32,
            63,
            64,
            255,
            256,
            4095,
            -1,
            -2,
            -4,
            -8,
            -16,
            -64,
            i32::MAX,
            i32::MIN,
            0x7fff_fff0,
        ];
        c[self.rng.gen_range(0..c.len())]
    }
    fn mem(&mut self, base: AsmRegister64, idx: AsmRegister64) -> AsmMemoryOperand {
        let disps = [-64i32, -8, -4, -1, 0, 0, 0, 1, 3, 4, 8, 16, 32, 63, 64];
        let d = disps[self.rng.gen_range(0..disps.len())];
        let m = match self.rng.gen_range(0..5) {
            0 => base + idx,
            1 => base + idx * 2,
            2 => base + idx * 4,
            3 => base + idx * 8,
            _ => base + 0,
        };
        m + d
    }

    fn op(&mut self, a: &mut CodeAssembler, nreg: AsmRegister64) -> Result<(), IcedError> {
        let r = self.scratch();
        let s = self.idx_src(nreg);
        match self.rng.gen_range(0..31) {
            0 => a.mov(r, s)?,
            1 => {
                let i = self.imm();
                a.mov(r, i as i64)?
            }
            2 => a.xor(r, r)?,
            3 => {
                let i = self.imm();
                a.add(r, i)?
            }
            4 => {
                let i = self.imm();
                a.sub(r, i)?
            }
            5 => {
                let m = [1i32, 3, 7, 15, 31, 63, 255, 1023, -16, 0x7ff0]
                    [self.rng.gen_range(0..10)];
                a.and(r, m)?
            }
            6 => a.and(r, s)?,
            7 => a.add(r, s)?,
            8 => a.sub(r, s)?,
            9 => {
                let k = self.rng.gen_range(0..64u32);
                a.shr(r, k)?
            }
            10 => {
                let k = self.rng.gen_range(0..64u32);
                a.shl(r, k)?
            }
            11 => {
                let k = self.rng.gen_range(0..64u32);
                a.sar(r, k)?
            }
            12 => {
                let i = [1i32, 2, 3, 4, 8, 16, -1][self.rng.gen_range(0..7)];
                a.imul_3(r, s, i)?
            }
            13 => a.inc(r)?,
            14 => a.dec(r)?,
            15 => {
                let m = self.mem(s, r);
                let d = self.scratch();
                a.lea(d, m)?
            }
            16 => a.mov(Self::r32(r), Self::r32(s))?,
            17 => {
                let i = self.imm();
                a.add(Self::r32(r), i)?
            }
            18 => a.popcnt(r, s)?,
            19 => a.or(r, s)?,
            20 => a.neg(r)?,
            21 if self.bmi_lzcnt => a.tzcnt(r, s)?,
            22 if self.bmi_lzcnt => a.lzcnt(r, s)?,
            23 if self.bmi_lzcnt => a.blsr(r, s)?,
            24 => a.bswap(r)?,
            25 => a.bswap(Self::r32(r))?,
            26 => {
                let k = self.rng.gen_range(0..64u32);
                a.rol(r, k)?
            }
            27 => {
                let k = self.rng.gen_range(0..64u32);
                a.ror(r, k)?
            }
            28 => a.adc(r, s)?,
            29 => a.movsxd(r, Self::r32(s))?,
            _ => {
                let m = self.mem(s, r);
                let d = self.scratch();
                a.lea(Self::r32(d), m)?
            }
        }
        Ok(())
    }

    fn cmov(&mut self, a: &mut CodeAssembler, nreg: AsmRegister64) -> Result<(), IcedError> {
        let r = self.scratch();
        let s = self.idx_src(nreg);
        match self.rng.gen_range(0..8) {
            0 => a.cmovb(r, s)?,
            1 => a.cmovae(r, s)?,
            2 => a.cmova(r, s)?,
            3 => a.cmovbe(r, s)?,
            4 => a.cmove(r, s)?,
            5 => a.cmovne(r, s)?,
            6 => a.cmovg(r, s)?,
            _ => a.cmovl(r, s)?,
        }
        Ok(())
    }

    fn access(&mut self, a: &mut CodeAssembler, nreg: AsmRegister64) -> Result<(), IcedError> {
        let (d, sptr, _) = self.regs();
        let idx = self.idx_src(nreg);
        let write = self.rng.gen_bool(0.5);
        let base = if write { d } else { sptr };
        let m = self.mem(base, idx);
        let width = self.rng.gen_range(0..if self.avx512 { 7 } else { 6 });
        if write {
            let v = self.scratch();
            match width {
                0 => a.mov(
                    byte_ptr(m),
                    if v == rax {
                        al
                    } else if v == r9 {
                        r9b
                    } else if v == r10 {
                        r10b
                    } else {
                        r11b
                    },
                )?,
                1 => a.mov(
                    word_ptr(m),
                    if v == rax {
                        ax
                    } else if v == r9 {
                        r9w
                    } else if v == r10 {
                        r10w
                    } else {
                        r11w
                    },
                )?,
                2 => a.mov(dword_ptr(m), Self::r32(v))?,
                3 => a.mov(qword_ptr(m), v)?,
                4 => a.vmovdqu(xmmword_ptr(m), xmm0)?,
                5 => a.vmovdqu(ymmword_ptr(m), ymm0)?,
                _ => a.vmovdqu32(zmmword_ptr(m), zmm0)?,
            }
        } else {
            let dst = self.scratch();
            match width {
                0 => a.movzx(Self::r32(dst), byte_ptr(m))?,
                1 => a.movzx(Self::r32(dst), word_ptr(m))?,
                2 => a.mov(Self::r32(dst), dword_ptr(m))?,
                3 => a.mov(dst, qword_ptr(m))?,
                4 => a.vmovdqu(xmm1, xmmword_ptr(m))?,
                5 => a.vmovdqu(ymm1, ymmword_ptr(m))?,
                _ => a.vmovdqu32(zmm1, zmmword_ptr(m))?,
            }
        }
        Ok(())
    }

    fn guard(
        &mut self,
        a: &mut CodeAssembler,
        nreg: AsmRegister64,
        lbl: CodeLabel,
    ) -> Result<(), IcedError> {
        let r = self.scratch();
        let s = self.idx_src(nreg);
        match self.rng.gen_range(0..4) {
            0 => a.cmp(r, s)?,
            1 => a.cmp(s, r)?,
            2 => {
                let i = self.imm();
                a.cmp(r, i)?
            }
            _ => a.test(r, r)?,
        }
        match self.rng.gen_range(0..10) {
            0 => a.jb(lbl)?,
            1 => a.jae(lbl)?,
            2 => a.ja(lbl)?,
            3 => a.jbe(lbl)?,
            4 => a.je(lbl)?,
            5 => a.jne(lbl)?,
            6 => a.jl(lbl)?,
            7 => a.jge(lbl)?,
            8 => a.jg(lbl)?,
            _ => a.jle(lbl)?,
        }
        Ok(())
    }

    fn program(&mut self) -> Result<Vec<u8>, IcedError> {
        let mut a = CodeAssembler::new(64)?;
        let (_, sptr, nreg) = self.regs();
        a.vpxor(xmm0, xmm0, xmm0)?;
        if self.avx512 {
            a.vpxord(zmm0, zmm0, zmm0)?;
        }
        for r in [rax, r9, r10, r11] {
            match self.rng.gen_range(0..4) {
                0 => a.mov(r, nreg)?,
                1 => a.xor(r, r)?,
                2 => {
                    let i = self.imm();
                    a.mov(r, i as i64)?
                }
                _ => {
                    let _ = self.mem(sptr, r10);
                    a.mov(r, nreg)?;
                    a.shr(r, 1)?;
                }
            }
        }
        let mut open: Vec<(CodeLabel, usize)> = Vec::new();
        let len = self.rng.gen_range(4..28);
        for step in 0..len {
            match self.rng.gen_range(0..10) {
                0..=3 => self.op(&mut a, nreg)?,
                4 => self.cmov(&mut a, nreg)?,
                5 | 6 => {
                    let lbl = a.create_label();
                    self.guard(&mut a, nreg, lbl)?;
                    open.push((lbl, step + self.rng.gen_range(1..6)));
                }
                _ => self.access(&mut a, nreg)?,
            }
            let mut i = 0;
            while i < open.len() {
                if open[i].1 <= step {
                    let (mut l, _) = open.remove(i);
                    a.set_label(&mut l)?;
                    a.nop()?;
                } else {
                    i += 1;
                }
            }
        }
        for (mut l, _) in open.drain(..) {
            a.set_label(&mut l)?;
            a.nop()?;
        }
        a.vzeroupper()?;
        a.ret()?;
        a.assemble(0)
    }
}

#[test]
fn domain_differential_fuzz() {
    let iters: usize = std::env::var("DFZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2000);
    let seed: u64 = std::env::var("DFZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let verbose = std::env::var("DFZ_VERBOSE").is_ok_and(|v| v == "1");
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("popcnt");
    if !has_avx2 {
        return;
    }
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512dq");
    let bmi_lzcnt =
        std::arch::is_x86_feature_detected!("bmi1") && std::arch::is_x86_feature_detected!("lzcnt");
    let mut g = Gen {
        rng: StdRng::seed_from_u64(seed),
        abi: Abi::Win64,
        avx512,
        bmi_lzcnt,
    };
    let (mut accepted, mut execs, mut rejected) = (0usize, 0usize, 0usize);
    for it in 0..iters {
        g.abi = if it % 2 == 0 {
            Abi::Win64
        } else {
            Abi::SysV64
        };
        let es_d = [1u64, 2, 4, 8][g.rng.gen_range(0..4)];
        let es_s = [1u64, 2, 4, 8][g.rng.gen_range(0..4)];
        let nmin = [0u64, 1, 2, 4, 8, 16, 64][g.rng.gen_range(0..7)];
        let nmax = nmin + [0u64, 1, 3, 15, 64, 300][g.rng.gen_range(0..6)];
        let c = contract(g.abi, es_d, es_s, nmin, nmax, avx512, bmi_lzcnt);
        let Ok(code) = g.program() else { continue };
        if kproof_verify::verify(&code, &c, &ProofMap::default()).is_err() {
            rejected += 1;
            continue;
        }
        accepted += 1;
        let mut lens = vec![nmin, nmax, (nmin + nmax) / 2];
        if nmax > nmin {
            lens.push(nmin + 1);
            lens.push(nmax - 1);
        }
        if verbose {
            let dis = kproof_verify::disassemble(&code);
            eprintln!(
                "--- it={it} seed={seed} abi={:?} es_d={es_d} es_s={es_s} range=[{nmin},{nmax}]",
                g.abi
            );
            for (o, t) in &dis {
                eprintln!("  {o:04x}: {t}");
            }
        }
        for n in lens {
            let src: Vec<u8> = (0..(n * es_s)).map(|_| g.rng.gen()).collect();
            let dstv = vec![0u8; (n * es_d) as usize];
            let sbuf = GuardedBuffer::from_bytes(&src, 1, true).unwrap();
            let mut dbuf = GuardedBuffer::from_bytes(&dstv, 1, false).unwrap();
            unsafe {
                let page = WxCodePage::load(&code).unwrap();
                call_3(
                    page.code_ptr(),
                    g.abi,
                    dbuf.as_mut_ptr() as u64,
                    sbuf.as_ptr() as u64,
                    n,
                );
            }
            execs += 1;
        }
    }
    assert!(
        accepted > 0 && execs > 0 && rejected > 0,
        "DFZ sanity check failed: accepted={accepted} rejected={rejected} execs={execs}"
    );
}
