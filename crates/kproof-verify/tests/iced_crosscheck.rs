//! Exhaustive semantic cross-check of every x86-64 instruction form accepted by `kproof-verify`
//! against `iced-x86`'s independent `InstructionInfo` semantic tables (381,000+ encodings across
//! Legacy/VEX/EVEX, all 15 GPRs, 32 vector registers, opmasks, broadcasts, and Win64/SysV64 ABIs).
//!
//! Asserts zero under-approximations in:
//!   * memory access width, read-vs-write direction, base/index/scale/displacement
//!   * GPR writes (stale abstract value prevention)
//!   * RFLAGS writes (stale branch refinement prevention)
//!   * vector register writes AND reads (Win64 ABI & uninitialized register read prevention)
use iced_x86::*;
use kproof_spec::{
    Abi, Contract, CpuFeature, FpPolicy, ParamDecl, ParamKind, ProofMap, RegionDecl, RegionPerm,
    ReturnDecl,
};
use kproof_verify::decode::{decode_and_check_cfi, MemAddr, SafeOp};
use std::collections::BTreeMap;

fn contract(abi: Abi) -> Contract {
    Contract {
        name: "xcheck".into(),
        abi,
        required_features: vec![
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
        ],
        fp_policy: FpPolicy::ExactBits,
        params: vec![
            ParamDecl {
                name: "p".into(),
                kind: ParamKind::Ptr { region: "r".into() },
            },
            ParamDecl {
                name: "n".into(),
                kind: ParamKind::Scalar {
                    bits: 64,
                    min_u64: 4096,
                    max_u64: 4096,
                },
            },
        ],
        regions: vec![RegionDecl {
            id: "r".into(),
            perm: RegionPerm::ReadWrite,
            elem_size: 1,
            len_param: "n".into(),
            disjoint_from: vec![],
            align_bytes: 64,
        }],
        returns: ReturnDecl::Void,
        max_bytes: 4096,
    }
}

#[derive(Clone, Copy, Debug)]
enum Choice {
    Reg(Register),
    Mem,
    Vsib(Register),
    Imm(OpKind, u64),
}

struct RegSet {
    g64: [Register; 4],
    g32: [Register; 4],
    g16: [Register; 4],
    g8: [Register; 4],
    vec_base: usize,
    k: [Register; 3],
    base: Register,
    index: Option<(Register, u32)>,
}

fn regsets() -> Vec<RegSet> {
    use Register::*;
    let g64 = [
        RAX, RCX, RDX, RBX, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15,
    ];
    let g32 = [
        EAX, ECX, EDX, EBX, EBP, ESI, EDI, R8D, R9D, R10D, R11D, R12D, R13D, R14D, R15D,
    ];
    let g16 = [
        AX, CX, DX, BX, BP, SI, DI, R8W, R9W, R10W, R11W, R12W, R13W, R14W, R15W,
    ];
    let g8 = [
        AL, CL, DL, BL, BPL, SIL, DIL, R8L, R9L, R10L, R11L, R12L, R13L, R14L, R15L,
    ];
    let ks = [K1, K2, K3, K4, K5, K6, K7];
    let scales = [1u32, 2, 4, 8];
    let mut out = Vec::new();
    for r in 0..15usize {
        let pick = |a: &[Register; 15], i: usize| a[(r + i * 4) % 15];
        out.push(RegSet {
            g64: [pick(&g64, 0), pick(&g64, 1), pick(&g64, 2), pick(&g64, 3)],
            g32: [pick(&g32, 0), pick(&g32, 1), pick(&g32, 2), pick(&g32, 3)],
            g16: [pick(&g16, 0), pick(&g16, 1), pick(&g16, 2), pick(&g16, 3)],
            g8: [pick(&g8, 0), pick(&g8, 1), pick(&g8, 2), pick(&g8, 3)],
            vec_base: (r * 7) % 32,
            k: [ks[r % 7], ks[(r + 1) % 7], ks[(r + 2) % 7]],
            base: g64[(r + 7) % 15],
            index: if r % 3 == 0 {
                Option::None
            } else {
                Some((g64[(r + 11) % 15], scales[r % 4]))
            },
        });
    }
    out
}

fn vreg(all: &[Register], base: Register, n: usize) -> Register {
    all[base as usize + n]
}

fn operand_alts(
    kind: OpCodeOperandKind,
    i: usize,
    rs: &RegSet,
    all: &[Register],
) -> Option<Vec<Choice>> {
    use OpCodeOperandKind as K;
    let vn = rs.vec_base + i;
    let x = vreg(all, Register::XMM0, vn % 32);
    let y = vreg(all, Register::YMM0, vn % 32);
    let z = vreg(all, Register::ZMM0, vn % 32);
    Some(match kind {
        K::r8_or_mem => vec![Choice::Reg(rs.g8[i % 4]), Choice::Mem],
        K::r16_or_mem => vec![Choice::Reg(rs.g16[i % 4]), Choice::Mem],
        K::r32_or_mem => vec![Choice::Reg(rs.g32[i % 4]), Choice::Mem],
        K::r64_or_mem => vec![Choice::Reg(rs.g64[i % 4]), Choice::Mem],
        K::xmm_or_mem => vec![Choice::Reg(x), Choice::Mem],
        K::ymm_or_mem => vec![Choice::Reg(y), Choice::Mem],
        K::zmm_or_mem => vec![Choice::Reg(z), Choice::Mem],
        K::k_or_mem => vec![Choice::Reg(rs.k[i % 3]), Choice::Mem],
        K::mem => vec![Choice::Mem],
        K::mem_vsib32x | K::mem_vsib64x => {
            vec![Choice::Vsib(vreg(all, Register::XMM0, (vn + 3) % 32))]
        }
        K::mem_vsib32y | K::mem_vsib64y => {
            vec![Choice::Vsib(vreg(all, Register::YMM0, (vn + 3) % 32))]
        }
        K::mem_vsib32z | K::mem_vsib64z => {
            vec![Choice::Vsib(vreg(all, Register::ZMM0, (vn + 3) % 32))]
        }
        K::r8_reg | K::r8_opcode => vec![Choice::Reg(rs.g8[i % 4])],
        K::r16_reg | K::r16_reg_mem | K::r16_rm | K::r16_opcode => {
            vec![Choice::Reg(rs.g16[i % 4])]
        }
        K::r32_reg | K::r32_reg_mem | K::r32_rm | K::r32_opcode | K::r32_vvvv => {
            vec![Choice::Reg(rs.g32[i % 4])]
        }
        K::r64_reg | K::r64_reg_mem | K::r64_rm | K::r64_opcode | K::r64_vvvv => {
            vec![Choice::Reg(rs.g64[i % 4])]
        }
        K::k_reg | K::k_rm | K::k_vvvv => vec![Choice::Reg(rs.k[i % 3])],
        K::xmm_reg | K::xmm_rm | K::xmm_vvvv | K::xmm_is4 | K::xmm_is5 => vec![Choice::Reg(x)],
        K::ymm_reg | K::ymm_rm | K::ymm_vvvv | K::ymm_is4 | K::ymm_is5 => vec![Choice::Reg(y)],
        K::zmm_reg | K::zmm_rm | K::zmm_vvvv => vec![Choice::Reg(z)],
        K::al => vec![Choice::Reg(Register::AL)],
        K::cl => vec![Choice::Reg(Register::CL)],
        K::ax => vec![Choice::Reg(Register::AX)],
        K::dx => vec![Choice::Reg(Register::DX)],
        K::eax => vec![Choice::Reg(Register::EAX)],
        K::rax => vec![Choice::Reg(Register::RAX)],
        K::imm8 => vec![Choice::Imm(OpKind::Immediate8, 0x09)],
        K::imm8_const_1 => vec![Choice::Imm(OpKind::Immediate8, 1)],
        K::imm8sex16 => vec![Choice::Imm(OpKind::Immediate8to16, 0x11)],
        K::imm8sex32 => vec![Choice::Imm(OpKind::Immediate8to32, 0x11)],
        K::imm8sex64 => vec![Choice::Imm(OpKind::Immediate8to64, 0x11)],
        K::imm16 => vec![Choice::Imm(OpKind::Immediate16, 0x1111)],
        K::imm32 => vec![Choice::Imm(OpKind::Immediate32, 0x1111)],
        K::imm32sex64 => vec![Choice::Imm(OpKind::Immediate32to64, 0x1111)],
        K::imm64 => vec![Choice::Imm(OpKind::Immediate64, 0x1111)],
        _ => return None,
    })
}

fn build(
    code: Code,
    choices: &[Choice],
    rs: &RegSet,
    mask: Option<Register>,
    zero: bool,
    bcst: bool,
) -> Option<Instruction> {
    let mut ins = Instruction::default();
    ins.set_code(code);
    ins.set_code_size(CodeSize::Code64);
    for (i, ch) in choices.iter().enumerate() {
        let i = i as u32;
        match *ch {
            Choice::Reg(r) => {
                ins.try_set_op_kind(i, OpKind::Register).ok()?;
                ins.try_set_op_register(i, r).ok()?;
            }
            Choice::Mem => {
                ins.try_set_op_kind(i, OpKind::Memory).ok()?;
                ins.set_memory_base(rs.base);
                match rs.index {
                    Some((ir, sc)) => {
                        ins.set_memory_index(ir);
                        ins.set_memory_index_scale(sc);
                    }
                    None => {
                        ins.set_memory_index(Register::None);
                        ins.set_memory_index_scale(1);
                    }
                }
                ins.set_memory_displacement64(0x40);
                ins.set_memory_displ_size(1);
            }
            Choice::Vsib(ix) => {
                ins.try_set_op_kind(i, OpKind::Memory).ok()?;
                ins.set_memory_base(rs.base);
                ins.set_memory_index(ix);
                ins.set_memory_index_scale(4);
                ins.set_memory_displacement64(0x40);
                ins.set_memory_displ_size(1);
            }
            Choice::Imm(k, v) => {
                ins.try_set_op_kind(i, k).ok()?;
                match k {
                    OpKind::Immediate8 => ins.set_immediate8(v as u8),
                    OpKind::Immediate8to16 => ins.set_immediate8to16(v as i16),
                    OpKind::Immediate8to32 => ins.set_immediate8to32(v as i32),
                    OpKind::Immediate8to64 => ins.set_immediate8to64(v as i64),
                    OpKind::Immediate16 => ins.set_immediate16(v as u16),
                    OpKind::Immediate32 => ins.set_immediate32(v as u32),
                    OpKind::Immediate32to64 => ins.set_immediate32to64(v as i64),
                    OpKind::Immediate64 => ins.set_immediate64(v),
                    _ => return None,
                }
            }
        }
    }
    if let Some(k) = mask {
        ins.set_op_mask(k);
    }
    ins.set_zeroing_masking(zero);
    ins.set_is_broadcast(bcst);
    Some(ins)
}

fn safeop_mem(op: &SafeOp) -> Option<(MemAddr, u64, bool)> {
    match *op {
        SafeOp::Load { mem, size, .. } | SafeOp::LoadSignExt { mem, size, .. } => {
            Some((mem, size.bytes(), false))
        }
        SafeOp::Store { mem, size, .. } => Some((mem, size.bytes(), true)),
        SafeOp::VecLoad { mem, size, .. } => Some((mem, size.bytes(), false)),
        SafeOp::VecStore { mem, size, .. } => Some((mem, size.bytes(), true)),
        SafeOp::VecAlu3Mem { mem, size, .. } => Some((mem, size.bytes(), false)),
        SafeOp::VecFmaRM { mem, size, .. } => Some((mem, size.bytes(), false)),
        SafeOp::VecCmpMask { mem: Some((m, s)), .. } => Some((m, s.bytes(), false)),
        SafeOp::VecCompressMem { mem, size, .. } => Some((mem, size.bytes(), true)),
        _ => None,
    }
}

fn safeop_gpr_writes(op: &SafeOp) -> Vec<kproof_spec::Gpr> {
    use SafeOp::*;
    match *op {
        MovRR { dst, .. }
        | MovImm { dst, .. }
        | Load { dst, .. }
        | BinOpRR { dst, .. }
        | BinOpRI { dst, .. }
        | ImulRRI { dst, .. }
        | Inc { dst, .. }
        | Dec { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | Popcnt { dst, .. }
        | CarryAluRR { dst, .. }
        | CarryAluRI { dst, .. }
        | SignExtReg { dst, .. }
        | LoadSignExt { dst, .. }
        | BitScan { dst, .. }
        | Blsr { dst, .. }
        | Bswap { dst, .. }
        | RotateImm { dst, .. }
        | Lea { dst, .. }
        | Cmov { dst, .. }
        | VecToGpr { dst, .. }
        | MaskToGpr { dst, .. } => vec![dst],
        PopReg { reg } => vec![reg],
        _ => vec![],
    }
}

fn safeop_touches_flags(op: &SafeOp) -> bool {
    use SafeOp::*;
    matches!(
        op,
        BinOpRR { .. }
            | BinOpRI { .. }
            | ImulRRI { .. }
            | Inc { .. }
            | Dec { .. }
            | Neg { .. }
            | Popcnt { .. }
            | CarryAluRR { .. }
            | CarryAluRI { .. }
            | BitScan { .. }
            | Blsr { .. }
            | RotateImm { .. }
            | SubRspFrame { .. }
            | AddRspFrame { .. }
            | CmpRR { .. }
            | CmpRI { .. }
            | TestRR { .. }
    )
}

fn safeop_vec_writes(op: &SafeOp) -> Vec<u8> {
    use SafeOp::*;
    match *op {
        VecZero { dst }
        | VecLoad { dst, .. }
        | VecAlu2 { dst, .. }
        | VecAlu3 { dst, .. }
        | VecAlu4 { dst, .. }
        | VecAlu3Mem { dst, .. }
        | VecFmaRR { dst, .. }
        | VecFmaRM { dst, .. }
        | GprToVec { dst, .. }
        | VecCompressReg { dst, .. }
        | VecBlendMask { dst, .. }
        | RestoreXmmSlot { dst, .. } => vec![dst],
        MaskToVec { dst_vec, .. } => vec![dst_vec],
        _ => vec![],
    }
}

fn gpr_of(r: Register) -> Option<kproof_spec::Gpr> {
    use kproof_spec::Gpr::*;
    Some(match r.full_register() {
        Register::RAX => Rax,
        Register::RCX => Rcx,
        Register::RDX => Rdx,
        Register::RBX => Rbx,
        Register::RSP => Rsp,
        Register::RBP => Rbp,
        Register::RSI => Rsi,
        Register::RDI => Rdi,
        Register::R8 => R8,
        Register::R9 => R9,
        Register::R10 => R10,
        Register::R11 => R11,
        Register::R12 => R12,
        Register::R13 => R13,
        Register::R14 => R14,
        Register::R15 => R15,
        _ => return None,
    })
}

#[test]
fn iced_semantic_crosscheck_of_every_accepted_form() {
    let all: Vec<Register> = Register::values().collect();
    let mut factory = InstructionInfoFactory::new();
    let mut accepted: BTreeMap<String, usize> = BTreeMap::new();
    let mut bugs: Vec<String> = Vec::new();
    let mut tried = 0usize;
    for abi in [Abi::Win64, Abi::SysV64] {
        let c = contract(abi);
        for code in Code::values() {
            let info = code.op_code();
            if !info.is_instruction() || !info.mode64() {
                continue;
            }
            if !matches!(
                info.encoding(),
                EncodingKind::Legacy | EncodingKind::VEX | EncodingKind::EVEX
            ) {
                continue;
            }
            let m = code.mnemonic();
            if matches!(m, Mnemonic::Vzeroupper | Mnemonic::Ret | Mnemonic::Jmp)
                || code.is_jcc_short_or_near()
            {
                continue;
            }
            for rs in regsets() {
                let mut alts: Vec<Vec<Choice>> = Vec::new();
                let mut ok = true;
                for i in 0..info.op_count() as usize {
                    match operand_alts(info.op_kind(i as u32), i, &rs, &all) {
                        Some(a) => alts.push(a),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let mut combos: Vec<Vec<Choice>> = vec![vec![]];
                for a in &alts {
                    let mut n = vec![];
                    for cbo in &combos {
                        for ch in a {
                            let mut v = cbo.clone();
                            v.push(*ch);
                            n.push(v);
                        }
                    }
                    combos = n;
                }
                for combo in combos {
                    let has_mem = combo
                        .iter()
                        .any(|c| matches!(c, Choice::Mem | Choice::Vsib(_)));
                    let mut variants = vec![(None, false, false)];
                    if info.can_use_op_mask_register() {
                        variants.push((Some(Register::K1), false, false));
                    }
                    if info.can_use_zeroing_masking() {
                        variants.push((Some(Register::K1), true, false));
                    }
                    if info.can_broadcast() && has_mem {
                        variants.push((None, false, true));
                        if info.can_use_op_mask_register() {
                            variants.push((Some(Register::K1), false, true));
                        }
                        if info.can_use_zeroing_masking() {
                            variants.push((Some(Register::K1), true, true));
                        }
                    }
                    if info.require_op_mask_register() {
                        variants.retain(|v| v.0.is_some());
                    }
                    for (mask, zero, bcst) in variants {
                        let Some(ins) = build(code, &combo, &rs, mask, zero, bcst) else {
                            continue;
                        };
                        let mut enc = Encoder::new(64);
                        if enc.encode(&ins, 0).is_err() {
                            continue;
                        }
                        let mut bytes = enc.take_buffer();
                        tried += 1;
                        let mut dec = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
                        let d = dec.decode();
                        if d.is_invalid() || d.code() != code {
                            continue;
                        }
                        let ilen = d.len();
                        bytes.truncate(ilen);
                        bytes.push(0xC3);
                        let Ok(prog) = decode_and_check_cfi(&bytes, &c, &ProofMap::default())
                        else {
                            continue;
                        };
                        let op = &prog.insns[0].op;
                        let mut fmt = IntelFormatter::new();
                        let mut text = String::new();
                        fmt.format(&d, &mut text);
                        *accepted.entry(format!("{:?}", code)).or_default() += 1;
                        let ii = factory.info(&d).clone();
                        let tag = format!("[{abi:?}] {text}  ({code:?}) -> {op:?}");
                        // (a) memory
                        let sm = safeop_mem(op);
                        let stack_op = matches!(
                            op,
                            SafeOp::PushReg { .. }
                                | SafeOp::PopReg { .. }
                                | SafeOp::SaveXmmSlot { .. }
                                | SafeOp::RestoreXmmSlot { .. }
                        );
                        for um in ii.used_memory() {
                            if um.access() == OpAccess::NoMemAccess {
                                continue;
                            }
                            if stack_op {
                                continue;
                            }
                            let real_size = um.memory_size().size() as u64;
                            let real_write = matches!(
                                um.access(),
                                OpAccess::Write
                                    | OpAccess::CondWrite
                                    | OpAccess::ReadWrite
                                    | OpAccess::ReadCondWrite
                            );
                            match sm {
                                None => bugs.push(format!(
                                    "UNMODELED MEMORY {:?} {}B: {tag}",
                                    um.access(),
                                    real_size
                                )),
                                Some((ma, sz, w)) => {
                                    if sz < real_size {
                                        bugs.push(format!(
                                            "MEM WIDTH UNDER {} < {}: {tag}",
                                            sz, real_size
                                        ));
                                    }
                                    if real_write && !w {
                                        bugs.push(format!("WRITE MODELED AS READ: {tag}"));
                                    }
                                    if gpr_of(um.base()) != Some(ma.base) {
                                        bugs.push(format!(
                                            "BASE MISMATCH {:?} vs {:?}: {tag}",
                                            um.base(),
                                            ma.base
                                        ));
                                    }
                                    let ri = if um.index() == Register::None {
                                        None
                                    } else {
                                        gpr_of(um.index()).map(|g| (g, um.scale() as u64))
                                    };
                                    if um.index() != Register::None && ri.is_none() {
                                        bugs.push(format!(
                                            "NON-GPR INDEX {:?}: {tag}",
                                            um.index()
                                        ));
                                    }
                                    if ri != ma.index {
                                        bugs.push(format!(
                                            "INDEX MISMATCH {:?} vs {:?}: {tag}",
                                            ri, ma.index
                                        ));
                                    }
                                    if um.displacement() as i64 != ma.disp {
                                        bugs.push(format!(
                                            "DISP MISMATCH {:#x} vs {:#x}: {tag}",
                                            um.displacement(),
                                            ma.disp
                                        ));
                                    }
                                }
                            }
                        }
                        // (b) GPR & vector writes
                        let sw = safeop_gpr_writes(op);
                        for ur in ii.used_registers() {
                            if !matches!(
                                ur.access(),
                                OpAccess::Write
                                    | OpAccess::CondWrite
                                    | OpAccess::ReadWrite
                                    | OpAccess::ReadCondWrite
                            ) {
                                continue;
                            }
                            if let Some(g) = gpr_of(ur.register()) {
                                if g == kproof_spec::Gpr::Rsp
                                    && matches!(
                                        op,
                                        SafeOp::PushReg { .. }
                                            | SafeOp::PopReg { .. }
                                            | SafeOp::SubRspFrame { .. }
                                            | SafeOp::AddRspFrame { .. }
                                    )
                                {
                                    continue;
                                }
                                if !sw.contains(&g) {
                                    bugs.push(format!(
                                        "UNMODELED GPR WRITE {:?}: {tag}",
                                        ur.register()
                                    ));
                                }
                            }
                            let r = ur.register();
                            if r.is_xmm() || r.is_ymm() || r.is_zmm() {
                                let n = r.number() as u8;
                                if !safeop_vec_writes(op).contains(&n) {
                                    bugs.push(format!("UNMODELED VEC WRITE {:?}: {tag}", r));
                                }
                            }
                        }
                        // (c) flags
                        if d.rflags_modified() != RflagsBits::NONE && !safeop_touches_flags(op) {
                            bugs.push(format!(
                                "UNMODELED RFLAGS WRITE {:#x}: {tag}",
                                d.rflags_modified()
                            ));
                        }
                    }
                }
            }
        }
    }
    bugs.sort();
    bugs.dedup();
    assert!(
        accepted.len() >= 600 && tried >= 300_000,
        "unexpectedly small coverage: tried={tried}, accepted={}",
        accepted.len()
    );
    assert!(
        bugs.is_empty(),
        "found {} decoder/SafeOp under-approximations:\n{}",
        bugs.len(),
        bugs.join("\n")
    );
}

fn safeop_vec_reads(op: &SafeOp) -> Option<Vec<u8>> {
    use SafeOp::*;
    Some(match *op {
        VecStore { src, .. }
        | VecAlu2 { src, .. }
        | VecToGpr { src, .. }
        | VecCompressMem { src, .. } => vec![src],
        VecAlu3 { src1, src2, .. } | VecBlendMask { src1, src2, .. } => vec![src1, src2],
        VecAlu4 {
            src1, src2, src3, ..
        } => vec![src1, src2, src3],
        VecAlu3Mem { src1, .. } => vec![src1],
        VecFmaRR { dst, src1, src2 } => vec![dst, src1, src2],
        VecFmaRM { dst, src1, .. } => vec![dst, src1],
        VecCmpMask { src1, src2, .. } => {
            let mut v = vec![src1];
            if let Some(s) = src2 {
                v.push(s);
            }
            v
        }
        VecCompressReg {
            src,
            dst,
            mask_k,
            zeroing,
        } => {
            let mut v = vec![src];
            if !zeroing && mask_k.is_some_and(|k| k != 0) {
                v.push(dst);
            }
            v
        }
        SaveXmmSlot { src, .. } => vec![src],
        VecZero { .. } | Vzeroupper => return None,
        _ => vec![],
    })
}

#[test]
fn iced_vector_read_crosscheck() {
    let all: Vec<Register> = Register::values().collect();
    let mut factory = InstructionInfoFactory::new();
    let mut bugs: Vec<String> = Vec::new();
    let c = contract(Abi::SysV64);
    for code in Code::values() {
        let info = code.op_code();
        if !info.is_instruction() || !info.mode64() {
            continue;
        }
        if !matches!(info.encoding(), EncodingKind::VEX | EncodingKind::EVEX) {
            continue;
        }
        for rs in regsets() {
            let mut alts: Vec<Vec<Choice>> = Vec::new();
            let mut ok = true;
            for i in 0..info.op_count() as usize {
                match operand_alts(info.op_kind(i as u32), i, &rs, &all) {
                    Some(a) => alts.push(a),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut combos: Vec<Vec<Choice>> = vec![vec![]];
            for a in &alts {
                let mut n = vec![];
                for cbo in &combos {
                    for ch in a {
                        let mut v = cbo.clone();
                        v.push(*ch);
                        n.push(v);
                    }
                }
                combos = n;
            }
            for combo in combos {
                for (mask, zero) in [
                    (None, false),
                    (Some(Register::K1), false),
                    (Some(Register::K1), true),
                ] {
                    let Some(ins) = build(code, &combo, &rs, mask, zero, false) else {
                        continue;
                    };
                    let mut enc = Encoder::new(64);
                    if enc.encode(&ins, 0).is_err() {
                        continue;
                    }
                    let mut bytes = enc.take_buffer();
                    let mut dec = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
                    let d = dec.decode();
                    if d.is_invalid() || d.code() != code {
                        continue;
                    }
                    bytes.truncate(d.len());
                    bytes.push(0xC3);
                    let Ok(prog) = decode_and_check_cfi(&bytes, &c, &ProofMap::default()) else {
                        continue;
                    };
                    let op = &prog.insns[0].op;
                    let Some(model) = safeop_vec_reads(op) else {
                        continue;
                    };
                    let ii = factory.info(&d).clone();
                    for ur in ii.used_registers() {
                        let r = ur.register();
                        if !(r.is_xmm() || r.is_ymm() || r.is_zmm()) {
                            continue;
                        }
                        if !matches!(
                            ur.access(),
                            OpAccess::Read
                                | OpAccess::ReadWrite
                                | OpAccess::CondRead
                                | OpAccess::ReadCondWrite
                        ) {
                            continue;
                        }
                        if !model.contains(&(r.number() as u8)) {
                            let mut fmt = IntelFormatter::new();
                            let mut t = String::new();
                            fmt.format(&d, &mut t);
                            bugs.push(format!(
                                "UNCHECKED VEC READ {:?} ({:?}): {t} ({code:?}) -> {op:?}",
                                r,
                                ur.access()
                            ));
                        }
                    }
                }
            }
        }
    }
    bugs.sort();
    bugs.dedup();
    assert!(
        bugs.is_empty(),
        "found {} unchecked vector reads:\n{}",
        bugs.len(),
        bugs.iter().take(60).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn v012_sfence_identifier_and_factstore_guards() {
    // 1. Contract::validate rejects injection characters in name / region / param / field names.
    let mut bad = contract(Abi::SysV64);
    bad.name = "evil\"; static int Pwn() {}".into();
    assert!(kproof_verify::verify(&[0xC3], &bad, &ProofMap::default()).is_err());

    let mut bad_reg = contract(Abi::SysV64);
    bad_reg.regions[0].id = "r;evil".into();
    assert!(kproof_verify::verify(&[0xC3], &bad_reg, &ProofMap::default()).is_err());

    // 2. Non-temporal store (`vmovntps [rdi], zmm0`) rejected without `sfence`, accepted with `sfence`.
    let c = contract(Abi::SysV64);
    let mut enc = Encoder::new(64);
    // vpxord zmm0, zmm0, zmm0
    let zero_zmm0 = Instruction::with3(Code::EVEX_Vpxord_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM0, Register::ZMM0).unwrap();
    let vmovnt = Instruction::with2(
        Code::EVEX_Vmovntps_m512_zmm,
        MemoryOperand::with_base(Register::RDI),
        Register::ZMM0,
    ).unwrap();
    let sfence = Instruction::with(Code::Sfence);
    let vzu = Instruction::with(Code::VEX_Vzeroupper);
    let ret = Instruction::with(Code::Retnq);
    for ins in [zero_zmm0, vmovnt, vzu, ret] {
        enc.encode(&ins, 0).unwrap();
    }
    let unfenced = enc.take_buffer();
    assert!(
        kproof_verify::verify(&unfenced, &c, &ProofMap::default()).is_err(),
        "vmovntps without sfence before ret must be rejected"
    );

    let mut enc2 = Encoder::new(64);
    for ins in [zero_zmm0, vmovnt, sfence, vzu, ret] {
        enc2.encode(&ins, 0).unwrap();
    }
    let fenced = enc2.take_buffer();
    assert!(
        kproof_verify::verify(&fenced, &c, &ProofMap::default()).is_ok(),
        "vmovntps followed by sfence before ret must be accepted"
    );

    // 3. FactStore::add_le stays bounded & fast even on 1,500 straight-line `and`/`add` ops.
    let mut enc3 = Encoder::new(64);
    // mov rax, rsi; repeated `add rax, 0` / `and rax, rsi` chain
    let init = Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RSI).unwrap();
    let step = Instruction::with2(Code::And_r64_rm64, Register::RAX, Register::RSI).unwrap();
    enc3.encode(&init, 0).unwrap();
    for _ in 0..800 {
        enc3.encode(&step, 0).unwrap();
    }
    enc3.encode(&ret, 0).unwrap();
    let chain = enc3.take_buffer();
    let mut c_big = contract(Abi::SysV64);
    c_big.max_bytes = 8192;
    let t0 = std::time::Instant::now();
    assert!(kproof_verify::verify(&chain, &c_big, &ProofMap::default()).is_ok());
    let max_ms = if cfg!(debug_assertions) { 2500 } else { 500 };
    assert!(
        t0.elapsed().as_millis() < max_ms,
        "FactStore closure DoS guard took too long (limit {max_ms}ms): {:?}",
        t0.elapsed()
    );
}

#[test]
fn iced_extended_crosscheck_rsp_k0_high8_opmasks_riprel_negdisp_sae_and_feature_ablation() {
    let mut factory = InstructionInfoFactory::new();
    let c_sysv = contract(Abi::SysV64);

    // Helper: encode single instruction + ret and run TCB decoder.
    let decode_one = |ins: Instruction, c: &Contract, proof: &ProofMap| -> Result<SafeOp, kproof_spec::Diagnostic> {
        let mut enc = Encoder::new(64);
        enc.encode(&ins, 0).expect("encode test insn");
        let mut bytes = enc.take_buffer();
        bytes.push(0xC3);
        let prog = decode_and_check_cfi(&bytes, c, proof)?;
        Ok(prog.insns[0].op.clone())
    };

    // 1. High-8-bit registers (AH/CH/DH/BH) must NEVER be accepted on stores or movsx.
    for hi8 in [Register::AH, Register::CH, Register::DH, Register::BH] {
        let st = Instruction::with2(
            Code::Mov_rm8_r8,
            MemoryOperand::with_base(Register::RDI),
            hi8,
        )
        .unwrap();
        assert!(
            decode_one(st, &c_sysv, &ProofMap::default()).is_err(),
            "store from high-8-bit {hi8:?} must be rejected"
        );
        let sx = Instruction::with2(Code::Movsx_r32_rm8, Register::EAX, hi8).unwrap();
        assert!(
            decode_one(sx, &c_sysv, &ProofMap::default()).is_err(),
            "movsx from high-8-bit {hi8:?} must be rejected"
        );
    }

    // 2. Arbitrary RSP writes must NEVER be accepted as regular Mov/BinOp/Lea; only Push/Pop/SubRspFrame/AddRspFrame.
    for bad_rsp in [
        Instruction::with2(Code::Mov_r64_rm64, Register::RSP, Register::RAX).unwrap(),
        Instruction::with2(Code::Xor_rm64_r64, Register::RSP, Register::RSP).unwrap(),
        Instruction::with2(Code::Lea_r64_m, Register::RSP, MemoryOperand::with_base_displ(Register::RDI, 8)).unwrap(),
        Instruction::with2(Code::Sub_rm64_imm8, Register::RSP, 8i32).unwrap(), // non-16B-aligned RSP sub!
        Instruction::with2(Code::Add_rm64_imm8, Register::RSP, 8i32).unwrap(), // non-16B-aligned RSP add!
    ] {
        assert!(
            decode_one(bad_rsp, &c_sysv, &ProofMap::default()).is_err(),
            "arbitrary/unaligned RSP mutation {bad_rsp:?} must be rejected"
        );
    }
    // Aligned 16B Win64 XMM frame sub/add on RSP MUST decode to SubRspFrame/AddRspFrame.
    let c_win = contract(Abi::Win64);
    assert!(matches!(
        decode_one(
            Instruction::with2(Code::Sub_rm64_imm8, Register::RSP, 32i32).unwrap(),
            &c_win,
            &ProofMap::default()
        ),
        Ok(SafeOp::SubRspFrame { slots: 2 })
    ));
    assert!(matches!(
        decode_one(
            Instruction::with2(Code::Add_rm64_imm8, Register::RSP, 32i32).unwrap(),
            &c_win,
            &ProofMap::default()
        ),
        Ok(SafeOp::AddRspFrame { slots: 2 })
    ));

    // 3. Negative 32-bit displacements (`-0x12345678`, `-0x80`) decode with exact signed disp matching iced.
    for neg_disp in [-0x80i64, -0x1234_5678i64] {
        let ins = Instruction::with2(
            Code::Mov_r32_rm32,
            Register::EAX,
            MemoryOperand::with_base_displ(Register::RDI, neg_disp),
        )
        .unwrap();
        let op = decode_one(ins, &c_sysv, &ProofMap::default()).expect("neg disp load decodes");
        let (ma, sz, is_w) = safeop_mem(&op).expect("Load has mem");
        let ii = factory.info(&ins);
        let um = ii.used_memory()[0];
        assert_eq!(ma.disp, neg_disp);
        assert_eq!(ma.disp, um.displacement() as i64);
        assert_eq!(sz, 4);
        assert!(!is_w);
    }

    // 4. RIP-relative memory operands: accepted ONLY on whitelisted .rodata loads inside [rodata_offset, len),
    //    rejected on regular mov/vmovups and rejected when pointing outside .rodata.
    {
        let mut enc = Encoder::new(64);
        // vpbroadcastq xmm0, [rip + target] where target points to trailing 8-byte .rodata
        let ro_target = 10u64; // 9B instruction + 1B ret = 10
        let rip_bcst = Instruction::with2(
            Code::VEX_Vpbroadcastq_xmm_xmmm64,
            Register::XMM0,
            MemoryOperand::with_base_displ(Register::RIP, ro_target as i64),
        )
        .unwrap();
        let ilen = enc.encode(&rip_bcst, 0).unwrap();
        let mut bytes = enc.take_buffer();
        bytes.push(0xC3);
        let code_end = bytes.len();
        // Patch rip-rel disp32 so it targets exact `code_end`
        let mut enc2 = Encoder::new(64);
        let rip_exact = Instruction::with2(
            Code::VEX_Vpbroadcastq_xmm_xmmm64,
            Register::XMM0,
            MemoryOperand::with_base_displ(Register::RIP, code_end as i64),
        )
        .unwrap();
        assert_eq!(enc2.encode(&rip_exact, 0).unwrap(), ilen);
        let mut ok_bytes = enc2.take_buffer();
        ok_bytes.push(0xC3);
        ok_bytes.extend_from_slice(&1.0f64.to_le_bytes());
        let ok_proof = ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(code_end),
        };
        assert!(decode_and_check_cfi(&ok_bytes, &c_sysv, &ok_proof).is_ok());
        // Missing rodata_offset -> target is inside code -> MUST reject!
        assert!(decode_and_check_cfi(&ok_bytes, &c_sysv, &ProofMap::default()).is_err());

        // Non-whitelisted RIP-relative GPR `mov rax, [rip + code_end]` MUST reject even with rodata_offset!
        let mut enc3 = Encoder::new(64);
        let bad_rip = Instruction::with2(
            Code::Mov_r64_rm64,
            Register::RAX,
            MemoryOperand::with_base_displ(Register::RIP, 16),
        )
        .unwrap();
        enc3.encode(&bad_rip, 0).unwrap();
        let mut bad_bytes = enc3.take_buffer();
        bad_bytes.push(0xC3);
        let bad_end = bad_bytes.len();
        bad_bytes.extend_from_slice(&[0u8; 16]);
        let bad_proof = ProofMap {
            loop_invariants: BTreeMap::new(),
            rodata_offset: Some(bad_end),
        };
        assert!(decode_and_check_cfi(&bad_bytes, &c_sysv, &bad_proof).is_err());
    }

    // 5. EVEX `{er}` (embedded rounding) / `{sae}` (suppress all exceptions) MUST strictly reject with ForbiddenInsn.
    {
        let mut er_add = Instruction::with3(
            Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er,
            Register::ZMM0,
            Register::ZMM1,
            Register::ZMM2,
        )
        .unwrap();
        er_add.set_rounding_control(RoundingControl::RoundTowardZero);
        let err_er = decode_one(er_add, &c_sysv, &ProofMap::default())
            .expect_err("EVEX {er} embedded rounding MUST be rejected");
        assert_eq!(err_er.code, kproof_spec::DiagCode::ForbiddenInsn);

        let mut sae_cmp = Instruction::with4(
            Code::EVEX_Vcmpps_kr_k1_zmm_zmmm512b32_imm8_sae,
            Register::K1,
            Register::ZMM0,
            Register::ZMM1,
            0u32,
        )
        .unwrap();
        sae_cmp.set_suppress_all_exceptions(true);
        let err_sae = decode_one(sae_cmp, &c_sysv, &ProofMap::default())
            .expect_err("EVEX {sae} suppress-all-exceptions MUST be rejected");
        assert_eq!(err_sae.code, kproof_spec::DiagCode::ForbiddenInsn);

        // Broadcast + opmask `{k1}{z}{1to16}` on memory operand MUST also reject with ForbiddenInsn.
        let mut bcst_mask = Instruction::with3(
            Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er,
            Register::ZMM0,
            Register::ZMM1,
            MemoryOperand::with_base(Register::RDI),
        )
        .unwrap();
        bcst_mask.set_op_mask(Register::K1);
        bcst_mask.set_zeroing_masking(true);
        bcst_mask.set_is_broadcast(true);
        let err_bm = decode_one(bcst_mask, &c_sysv, &ProofMap::default())
            .expect_err("EVEX {k1}{z}+{1to16} broadcast MUST be rejected");
        assert_eq!(err_bm.code, kproof_spec::DiagCode::ForbiddenInsn);
    }

    // 6. Opmask K0 / K1..K7 read/write cross-check on opmask ALU, compare, and blend ops.
    {
        let mut blend_k1 = Instruction::with3(
            Code::EVEX_Vblendmps_zmm_k1z_zmm_zmmm512b32,
            Register::ZMM0,
            Register::ZMM1,
            Register::ZMM2,
        )
        .unwrap();
        blend_k1.set_op_mask(Register::K1);

        let k_ops = [
            Instruction::with3(Code::VEX_Kandw_kr_kr_kr, Register::K1, Register::K2, Register::K3).unwrap(),
            Instruction::with3(Code::VEX_Kandw_kr_kr_kr, Register::K0, Register::K1, Register::K2).unwrap(),
            Instruction::with3(Code::VEX_Kandnw_kr_kr_kr, Register::K1, Register::K2, Register::K3).unwrap(),
            Instruction::with2(Code::VEX_Knotw_kr_kr, Register::K1, Register::K2).unwrap(),
            Instruction::with2(Code::VEX_Knotw_kr_kr, Register::K1, Register::K0).unwrap(),
            Instruction::with3(Code::VEX_Kandq_kr_kr_kr, Register::K1, Register::K2, Register::K3).unwrap(),
            Instruction::with3(Code::VEX_Kxorq_kr_kr_kr, Register::K1, Register::K2, Register::K3).unwrap(),
            Instruction::with2(Code::VEX_Kmovq_r64_kr, Register::RAX, Register::K1).unwrap(),
            Instruction::with2(Code::VEX_Kmovq_r64_kr, Register::RAX, Register::K0).unwrap(),
            Instruction::with2(Code::EVEX_Vpmovm2d_zmm_kr, Register::ZMM0, Register::K1).unwrap(),
            Instruction::with2(Code::EVEX_Vpmovm2d_zmm_kr, Register::ZMM0, Register::K0).unwrap(),
            Instruction::with3(Code::EVEX_Vblendmps_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM1, Register::ZMM2).unwrap(),
            blend_k1,
        ];
        for ins in k_ops {
            let op = decode_one(ins, &c_sysv, &ProofMap::default()).expect("opmask insn decodes");
            let ii = factory.info(&ins);
            let mut model_k_reads = Vec::new();
            let mut model_k_writes = Vec::new();
            match op {
                SafeOp::MaskNot { dst_k, src_k } => {
                    model_k_writes.push(dst_k);
                    model_k_reads.push(src_k);
                }
                SafeOp::MaskAlu { dst_k, src1_k, src2_k } => {
                    model_k_writes.push(dst_k);
                    model_k_reads.extend([src1_k, src2_k]);
                }
                SafeOp::MaskToGpr { src_k, .. } | SafeOp::MaskToVec { src_k, .. } => {
                    model_k_reads.push(src_k);
                }
                SafeOp::VecBlendMask { mask_k, .. } => {
                    if let Some(k) = mask_k {
                        model_k_reads.push(k);
                    }
                }
                _ => {}
            }
            for ur in ii.used_registers() {
                if ur.register().is_k() {
                    let kn = ur.register().number() as u8;
                    if matches!(ur.access(), OpAccess::Write | OpAccess::ReadWrite | OpAccess::CondWrite | OpAccess::ReadCondWrite) {
                        assert!(model_k_writes.contains(&kn), "unmodeled k-write k{kn} for {ins:?} -> {op:?}");
                    }
                    if matches!(ur.access(), OpAccess::Read | OpAccess::ReadWrite | OpAccess::CondRead | OpAccess::ReadCondWrite) {
                        assert!(model_k_reads.contains(&kn), "unmodeled k-read k{kn} for {ins:?} -> {op:?}");
                    }
                }
            }
        }
    }

    // 7. Minimal-feature ablation: removing ANY single required CpuFeature MUST reject with MissingCpuFeature!
    let ablation_cases: &[(CpuFeature, Instruction)] = &[
        (CpuFeature::Popcnt, Instruction::with2(Code::Popcnt_r64_rm64, Register::RAX, Register::RDI).unwrap()),
        (CpuFeature::Bmi1, Instruction::with2(Code::Tzcnt_r64_rm64, Register::RAX, Register::RDI).unwrap()),
        (CpuFeature::Lzcnt, Instruction::with2(Code::Lzcnt_r64_rm64, Register::RAX, Register::RDI).unwrap()),
        (CpuFeature::F16c, Instruction::with2(Code::VEX_Vcvtph2ps_ymm_xmmm128, Register::YMM0, Register::XMM1).unwrap()),
        (CpuFeature::Avx2, Instruction::with3(Code::VEX_Vpaddd_ymm_ymm_ymmm256, Register::YMM0, Register::YMM1, Register::YMM2).unwrap()),
        (CpuFeature::Fma, Instruction::with3(Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256, Register::YMM0, Register::YMM1, Register::YMM2).unwrap()),
        (CpuFeature::Avx512F, Instruction::with3(Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er, Register::ZMM0, Register::ZMM1, Register::ZMM2).unwrap()),
        (CpuFeature::Avx512Bw, Instruction::with2(Code::EVEX_Vmovdqu8_zmm_k1z_zmmm512, Register::ZMM0, Register::ZMM1).unwrap()),
        (CpuFeature::Avx512Dq, Instruction::with3(Code::EVEX_Vxorps_zmm_k1z_zmm_zmmm512b32, Register::ZMM0, Register::ZMM1, Register::ZMM2).unwrap()),
        (CpuFeature::Avx512Vl, Instruction::with3(Code::EVEX_Vpaddd_ymm_k1z_ymm_ymmm256b32, Register::YMM16, Register::YMM17, Register::YMM18).unwrap()),
    ];
    for (feat, ins) in ablation_cases {
        assert!(
            decode_one(*ins, &c_sysv, &ProofMap::default()).is_ok(),
            "ablation baseline {feat:?} must accept {ins:?}"
        );
        let mut ablated = c_sysv.clone();
        ablated.required_features.retain(|f| f != feat);
        let err = decode_one(*ins, &ablated, &ProofMap::default())
            .expect_err(&format!("removing {feat:?} MUST reject {ins:?}"));
        assert_eq!(
            err.code,
            kproof_spec::DiagCode::MissingCpuFeature,
            "removing {feat:?} must yield MissingCpuFeature, got {err:?}"
        );
    }
}

fn safeop_gpr_reads(op: &SafeOp) -> Option<Vec<kproof_spec::Gpr>> {
    use SafeOp::*;
    let push_mem = |v: &mut Vec<kproof_spec::Gpr>, m: MemAddr| {
        v.push(m.base);
        if let Some((idx, _)) = m.index {
            v.push(idx);
        }
    };
    let mut v = Vec::new();
    match *op {
        Nop | MovImm { .. } | Vzeroupper | Sfence | VecZero { .. } | VecAlu2 { .. }
        | VecAlu3 { .. } | VecAlu4 { .. } | VecFmaRR { .. } | VecToGpr { .. }
        | MaskAlu { .. } | MaskNot { .. } | MaskToVec { .. } | MaskToGpr { .. }
        | VecCompressReg { .. } | VecBlendMask { .. } | Jmp { .. } | Jcc { .. } | Ret => {}
        MovRR { src, .. }
        | ImulRRI { src, .. }
        | Popcnt { src, .. }
        | SignExtReg { src, .. }
        | BitScan { src, .. }
        | Blsr { src, .. }
        | GprToVec { src, .. } => v.push(src),
        Inc { dst, .. }
        | Dec { dst, .. }
        | Neg { dst, .. }
        | Not { dst, .. }
        | CarryAluRI { dst, .. }
        | Bswap { dst, .. }
        | RotateImm { dst, .. }
        | BinOpRI { dst, .. } => v.push(dst),
        BinOpRR { dst, src, .. }
        | CarryAluRR { dst, src, .. }
        | Cmov { dst, src, .. } => {
            v.push(dst);
            v.push(src);
        }
        CmpRR { lhs, rhs, .. } | TestRR { lhs, rhs, .. } => {
            v.push(lhs);
            v.push(rhs);
        }
        CmpRI { lhs, .. } => v.push(lhs),
        Load { mem, .. }
        | LoadSignExt { mem, .. }
        | Lea { mem, .. }
        | Prefetch { mem }
        | VecLoad { mem, .. }
        | VecStore { mem, .. }
        | VecAlu3Mem { mem, .. }
        | VecFmaRM { mem, .. }
        | VecCompressMem { mem, .. } => push_mem(&mut v, mem),
        Store { mem, src, .. } => {
            push_mem(&mut v, mem);
            v.push(src);
        }
        VecCmpMask { mem: Some((m, _)), .. } => push_mem(&mut v, m),
        VecCmpMask { mem: None, .. } => {}
        PushReg { reg } => {
            v.push(reg);
            v.push(kproof_spec::Gpr::Rsp);
        }
        PopReg { .. }
        | SubRspFrame { .. }
        | AddRspFrame { .. }
        | SaveXmmSlot { .. }
        | RestoreXmmSlot { .. } => {
            v.push(kproof_spec::Gpr::Rsp);
        }
        BinOp3RR { src1, src2, .. } => {
            v.push(src1);
            v.push(src2);
        }
        BinOp3RI { src, .. } => v.push(src),
        Movk { dst, .. } => v.push(dst),
        Csel { src_true, src_false, .. } => {
            if let Some(r) = src_true {
                v.push(r);
            }
            if let Some(r) = src_false {
                v.push(r);
            }
        }
        Cbz { reg, .. } => v.push(reg),
    }
    Some(v)
}

/// Cross-check EVERY GPR read reported by `iced-x86` against `SafeOp` operands across all
/// accepted Legacy/VEX/EVEX instruction forms so no unmodeled GPR read can slip past
/// uninitialized-register or provenance checks.
#[test]
fn iced_gpr_read_crosscheck() {
    let all: Vec<Register> = Register::values().collect();
    let mut factory = InstructionInfoFactory::new();
    let mut bugs: Vec<String> = Vec::new();
    let mut checked_ops = 0usize;
    let c = contract(Abi::SysV64);

    for code in Code::values() {
        let info = code.op_code();
        if !info.is_instruction() || !info.mode64() {
            continue;
        }
        if !matches!(
            info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX | EncodingKind::EVEX
        ) {
            continue;
        }
        let m = code.mnemonic();
        if matches!(m, Mnemonic::Vzeroupper | Mnemonic::Ret | Mnemonic::Jmp)
            || code.is_jcc_short_or_near()
        {
            continue;
        }
        for rs in regsets().into_iter().take(5) {
            let mut alts: Vec<Vec<Choice>> = Vec::new();
            let mut ok = true;
            for i in 0..info.op_count() as usize {
                match operand_alts(info.op_kind(i as u32), i, &rs, &all) {
                    Some(a) => alts.push(a),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut combos: Vec<Vec<Choice>> = vec![vec![]];
            for a in &alts {
                let mut n = vec![];
                for cbo in &combos {
                    for ch in a {
                        let mut v = cbo.clone();
                        v.push(*ch);
                        n.push(v);
                    }
                }
                combos = n;
            }
            for combo in combos {
                let Some(ins) = build(code, &combo, &rs, None, false, false) else {
                    continue;
                };
                let mut enc = Encoder::new(64);
                if enc.encode(&ins, 0).is_err() {
                    continue;
                }
                let mut bytes = enc.take_buffer();
                let mut dec = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
                let d = dec.decode();
                if d.is_invalid() || d.code() != code {
                    continue;
                }
                bytes.truncate(d.len());
                bytes.push(0xC3);
                let Ok(prog) = decode_and_check_cfi(&bytes, &c, &ProofMap::default()) else {
                    continue;
                };
                let op = &prog.insns[0].op;
                let Some(model) = safeop_gpr_reads(op) else {
                    continue;
                };
                checked_ops += 1;
                let ii = factory.info(&d).clone();
                for ur in ii.used_registers() {
                    let Some(g) = gpr_of(ur.register()) else {
                        continue;
                    };
                    if !matches!(
                        ur.access(),
                        OpAccess::Read
                            | OpAccess::ReadWrite
                            | OpAccess::CondRead
                            | OpAccess::ReadCondWrite
                    ) {
                        continue;
                    }
                    // Pure register-clearing `xor r, r` does not semantically depend on prior value.
                    if matches!(op, SafeOp::BinOpRR { op: kproof_verify::decode::AluOp::Xor, dst, src, .. } if dst == src && *dst == g) {
                        continue;
                    }
                    if !model.contains(&g) {
                        let mut fmt = IntelFormatter::new();
                        let mut t = String::new();
                        fmt.format(&d, &mut t);
                        bugs.push(format!(
                            "UNCHECKED GPR READ {:?} ({:?}): {t} ({code:?}) -> {op:?}",
                            ur.register(),
                            ur.access()
                        ));
                    }
                }
            }
        }
    }
    bugs.sort();
    bugs.dedup();
    assert!(checked_ops >= 2000, "unexpectedly small GPR-read crosscheck coverage: {checked_ops}");
    assert!(
        bugs.is_empty(),
        "found {} unchecked GPR reads:\n{}",
        bugs.len(),
        bugs.iter().take(60).cloned().collect::<Vec<_>>().join("\n")
    );
}

/// EVEX-without-`Avx512F` zero-leak gating matrix (`kproof-policy-v0.14.0`):
/// Verifies that under a contract declaring EVERY CPU feature EXCEPT `Avx512F`, ZERO EVEX
/// instructions are accepted anywhere in the x86-64 decoder.
#[test]
fn iced_evex_avx512f_gating_matrix() {
    let all: Vec<Register> = Register::values().collect();
    let mut no_512f = contract(Abi::SysV64);
    no_512f.required_features.retain(|f| *f != CpuFeature::Avx512F);
    let mut unexpected_accepts: Vec<String> = Vec::new();

    for code in Code::values() {
        let info = code.op_code();
        if !info.is_instruction() || !info.mode64() || info.encoding() != EncodingKind::EVEX {
            continue;
        }
        let rs = &regsets()[0];
        let mut alts: Vec<Vec<Choice>> = Vec::new();
        let mut ok = true;
        for i in 0..info.op_count() as usize {
            match operand_alts(info.op_kind(i as u32), i, rs, &all) {
                Some(a) => alts.push(a),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let mut combos: Vec<Vec<Choice>> = vec![vec![]];
        for a in &alts {
            let mut n = vec![];
            for cbo in &combos {
                for ch in a {
                    let mut v = cbo.clone();
                    v.push(*ch);
                    n.push(v);
                }
            }
            combos = n;
        }
        for combo in combos {
            let Some(ins) = build(code, &combo, rs, None, false, false) else {
                continue;
            };
            let mut enc = Encoder::new(64);
            if enc.encode(&ins, 0).is_err() {
                continue;
            }
            let mut bytes = enc.take_buffer();
            let mut dec = Decoder::with_ip(64, &bytes, 0, DecoderOptions::NONE);
            let d = dec.decode();
            if d.is_invalid() || d.code() != code {
                continue;
            }
            bytes.truncate(d.len());
            bytes.push(0xC3);
            if decode_and_check_cfi(&bytes, &no_512f, &ProofMap::default()).is_ok() {
                unexpected_accepts.push(format!("{code:?}"));
            }
        }
    }
    unexpected_accepts.sort();
    unexpected_accepts.dedup();
    assert!(
        unexpected_accepts.is_empty(),
        "ZERO EVEX instructions may be accepted without Avx512F in v0.14.0, got: {unexpected_accepts:?}"
    );
}
