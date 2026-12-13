#![no_main]

use kproof_exec::{host_supports_all, GuardedBuffer, VerifiedKernel};
use kproof_lang::{compile_kproof_to_kasm, Target};
use kproof_runtime::GenericCtxHandle;
use kproof_spec::{
    Abi, Contract, CtxFieldKind, ParamKind, ProofMap, RegionPerm, ReturnDecl, TerminationStatus,
};
use libfuzzer_sys::fuzz_target;
use std::sync::{Arc, OnceLock};

struct SeedKernel {
    bytes: Vec<u8>,
    contract: Contract,
    proof: ProofMap,
}

fn seed_kernels() -> &'static [SeedKernel] {
    static SEEDS: OnceLock<Vec<SeedKernel>> = OnceLock::new();
    SEEDS.get_or_init(|| {
        let sources = [
            // 1. ReadOnly + ReadWrite f32 `if/else` (exercises AVX2 `vblendvps` / AVX-512 masked blend)
            "kernel seed_branch_f32(x: f32[n], out: mut f32[n], n: len(0..=128), thr: f32) {\n\
               for i in 0..n {\n\
                 let v = x[i];\n\
                 if v > thr { out[i] = v * 2.0 + 1.0; } else { out[i] = v * 0.5; }\n\
               }\n\
             }\n",
            // 2. Arrow f64 + u8 validity mask (exercises AVX2 `vpmovzxbq`, `vpcmpeqq`, `vblendvpd`)
            "kernel seed_arrow_f64(valid: u8[n], x: f64[n], out: mut f64[n], n: len(0..=128)) {\n\
               for i in 0..n {\n\
                 let v = select(valid[i] != 0, x[i] * 1.5, 0.0);\n\
                 out[i] = v;\n\
               }\n\
             }\n",
            // 3. Stream compaction (`emit_if`, exercises `vpcompressd` / AVX2 LUT compaction + monotonicity)
            "kernel seed_compact(x: f32[n], out: mut f32[n], n: len(0..=128), thr: f32) -> u64 {\n\
               for i in 0..n {\n\
                 emit_if(x[i] > thr, out, x[i]);\n\
               }\n\
             }\n",
            // 4. ReadOnly reduction with loop invariant & variant
            "kernel seed_reduce(x: f32[n], n: len(0..=128)) -> f32 {\n\
               let mut s = 0.0;\n\
               for i in 0..n { s = s + x[i]; }\n\
               return s;\n\
             }\n",
            // 5. Streaming non-temporal store (v0.13 `vmovntps` + `align=64`)
            "streaming\n\
             kernel seed_stream(x: f32[n], out: mut f32[n], n: len(0..=128)) {\n\
               for i in 0..n { out[i] = x[i] * 0.5 + 1.0; }\n\
             }\n",
            // 6. Nested 2D loop (`for_rows`, exercises depth-2 lexicographic termination & outer-fact propagation)
            "kernel seed_2d(src: f32[total], dst: mut f32[total], total: len(0..=1024), stride: len(1..=32), w: len(0..=32)) {\n\
               for_rows i in 0..total step stride width w {\n\
                 dst[i] = src[i] + 1.0;\n\
               }\n\
             }\n",
        ];
        let mut out = Vec::new();
        for src in sources {
            for target in [Target::Avx2, Target::Avx512] {
                let kasm = compile_kproof_to_kasm(src, target)
                    .expect("verify_structured .kp seed must compile cleanly");
                let (m, bytes, proof) = kproof_encode::encode_kasm_text(&kasm, Abi::host())
                    .expect("verify_structured .kp seed must encode cleanly");
                out.push(SeedKernel {
                    bytes,
                    contract: m.contract,
                    proof,
                });
            }
        }
        // 7-8. Hand-authored BMI1/LZCNT/F16C kernel & AVX-512 Win64 XMM-save frame
        let bmi_lzcnt_f16c_kasm = r#"
kernel seed_bmi_f16c
abi portable
features avx2, bmi1, lzcnt, f16c
returns u64
region x ro elem=4 len=n
param ctx ctx {
  +0 x ptr(x)
  +8 n u64(0..=128)
}
let p_x = tmp0
let end = arg1
let idx = arg2
entry:
  ld64 p_x, [arg0 + @off(x)]
  ld64 end, [arg0 + @off(n)]
  xor0 ret0
  xor0 idx
vloop:
  @inv auto
  @inv var n - idx
  cmp idx, end
  jae done
  ld32 r10, [p_x + idx*4]
  tzcnt64 r11, r10
  lzcnt64 r10, r10
  add ret0, r11
  add ret0, r10
  blsr64 r11, ret0
  add idx, 1
  jmp vloop
done:
  ret
"#;
        let xmm_save_kasm = r#"
kernel seed_xmm_frame
abi portable
features avx2, avx512f, avx512vl
returns void
region x ro elem=4 len=n disjoint=out
region out rw elem=4 len=n disjoint=x
param ctx ctx {
  +0  x   ptr(x)
  +8  out ptr(out)
  +16 n   u64(0..=128)
}
let p_x = tmp0
let p_out = tmp1
let end = arg1
let idx = arg2
entry:
  save_xmm xmm6, xmm7
  ld64 p_x, [arg0 + @off(x)]
  ld64 p_out, [arg0 + @off(out)]
  ld64 end, [arg0 + @off(n)]
  xor0 idx
  vconst ymm6, 2.0
  vconst ymm7, 1.0
vloop:
  @inv auto
  @inv var n - idx
  lea rax, [idx + 8]
  cmp rax, end
  ja done
  vmovups ymm0, [p_x + idx*4]
  vfmadd231ps ymm0, ymm6, ymm7
  vmovups [p_out + idx*4], ymm0
  add idx, 8
  jmp vloop
done:
  restore_xmm xmm6, xmm7
  vzeroupper
  ret
"#;
        for raw_kasm in [bmi_lzcnt_f16c_kasm, xmm_save_kasm] {
            if let Ok((m, bytes, proof)) = kproof_encode::encode_kasm_text(raw_kasm, Abi::host()) {
                out.push(SeedKernel {
                    bytes,
                    contract: m.contract,
                    proof,
                });
            }
        }
        out
    })
}

// Structure-aware TCB fuzzer: mutates valid compiled loops (incl. BMI1/LZCNT/F16C, nested loops,
// Win64 XMM-save frames, and streaming stores), 1..=4 prefix byte sequences, ProofMap invariants/variants,
// and ContextStruct contracts. Any payload accepted by `kproof-verify` with `TerminationStatus::Proven`
// is loaded into W^X memory and executed against exact-size `GuardedBuffer`s (both head- and tail-aligned)
// across boundary lengths `[0, 1, 15, 16, 17, 32, 128]` — any +1/-1 OOB read/write traps immediately!
fuzz_target!(|data: &[u8]| {
    if data.len() < 5 || data.len() > 256 {
        return;
    }
    let seeds = seed_kernels();
    if seeds.is_empty() {
        return;
    }
    let seed = &seeds[(data[0] as usize) % seeds.len()];
    let mut bytes = seed.bytes.clone();
    let mut contract = seed.contract.clone();
    let mut proof = seed.proof.clone();

    let op = data[1] % 6;
    let pos_raw = u16::from_le_bytes([data[2], data[3]]) as usize;
    let code_limit = proof.rodata_offset.unwrap_or(bytes.len()).max(1);
    let pos = pos_raw % code_limit;

    match op {
        0 => {
            // Mutate 1..=4 bytes in-place inside code or .rodata
            for (k, &b) in data[4..].iter().take(4).enumerate() {
                if pos + k < bytes.len() {
                    bytes[pos + k] ^= b;
                }
            }
        }
        1 => {
            // Inject 1..=4 adversarial x86-64 prefix bytes at `pos`
            const PREFIXES: [u8; 8] = [0x66, 0x67, 0x2E, 0x3E, 0xF0, 0xF2, 0xF3, 0x48];
            let count = ((data.get(4).copied().unwrap_or(1) as usize) % 4) + 1;
            let mut ins = Vec::with_capacity(count);
            for k in 0..count {
                let p = PREFIXES[(data.get(4 + k).copied().unwrap_or(0) as usize) % PREFIXES.len()];
                ins.push(p);
            }
            bytes.splice(pos..pos, ins);
            if let Some(ref mut ro) = proof.rodata_offset {
                *ro = (*ro).saturating_add(count);
            }
        }
        2 => {
            // Perturb ProofMap invariants/facts/variants
            if let Some((&k, inv)) = proof.loop_invariants.iter().next() {
                let mut inv_clone = inv.clone();
                if data.get(4).copied().unwrap_or(0) % 2 == 0 {
                    inv_clone.facts.pop();
                } else {
                    inv_clone.variant = None;
                }
                proof.loop_invariants.insert(k, inv_clone);
            }
        }
        3 => {
            // Perturb Contract regions / required_features / max_bytes
            if data.get(4).copied().unwrap_or(0) % 2 == 0 {
                contract.required_features.pop();
            } else if let Some(r) = contract.regions.first_mut() {
                r.perm = match r.perm {
                    RegionPerm::ReadOnly => RegionPerm::ReadWrite,
                    RegionPerm::ReadWrite => RegionPerm::ReadOnly,
                };
            }
        }
        4 => {
            // Perturb rodata_offset
            let new_ro = (pos_raw % (bytes.len().saturating_add(2))).max(1);
            proof.rodata_offset = Some(new_ro);
        }
        _ => {
            // Truncate or append raw bytes
            if data.get(4).copied().unwrap_or(0) % 2 == 0 && bytes.len() > 2 {
                bytes.truncate(pos.max(1));
            } else {
                bytes.extend_from_slice(&data[4..data.len().min(20)]);
            }
        }
    }

    let Ok(cert) = kproof_verify::verify(&bytes, &contract, &proof) else {
        return;
    };
    // Gate live execution on `TerminationStatus::Proven` so Unproven mutated loops never hang libFuzzer.
    if cert.termination != TerminationStatus::Proven {
        return;
    }
    if !host_supports_all(&contract.required_features) {
        return;
    }
    let Ok(vk) = VerifiedKernel::verify_and_load(&bytes, &contract, &proof) else {
        return;
    };
    let Ok(handle) = GenericCtxHandle::new(Arc::new(vk), &contract) else {
        return;
    };
    let Some(ParamKind::ContextStruct { fields }) = contract.params.first().map(|p| &p.kind) else {
        return;
    };

    // Sweep boundary lengths using EXACT-size hardware GuardedBuffers (head- or tail-aligned)!
    const LENS: [u64; 7] = [0, 1, 15, 16, 17, 32, 128];
    let n_elems = LENS[(data[4] as usize) % LENS.len()];
    let head_align = (data[4] & 0x80) != 0;

    // Collect scalar lengths first so every region gets the EXACT byte size declared by `len_param`.
    let mut scalar_vals = std::collections::BTreeMap::<String, u64>::new();
    for f in fields {
        if let CtxFieldKind::Scalar64 { min_u64, max_u64 } = &f.kind {
            let v = n_elems.clamp(*min_u64, *max_u64).min(4096);
            scalar_vals.insert(f.name.clone(), v);
        }
    }

    let mut guards: Vec<(String, RegionPerm, u64, GuardedBuffer)> = Vec::new();
    for f in fields {
        if let CtxFieldKind::Ptr { region } = &f.kind {
            let Some(rd) = contract.region(region) else {
                return;
            };
            let Some(&cnt) = scalar_vals.get(&rd.len_param) else {
                return;
            };
            let Some(byte_len_u64) = cnt.checked_mul(rd.elem_size) else {
                return;
            };
            if byte_len_u64 > 256 * 1024 {
                return;
            }
            let byte_len = byte_len_u64 as usize;
            let align = (rd.align_bytes as usize)
                .max(rd.elem_size as usize)
                .next_power_of_two()
                .min(kproof_exec::host_page_size());
            let ro = rd.perm == RegionPerm::ReadOnly;
            let init = vec![if ro { 0x3Fu8 } else { 0u8 }; byte_len];
            let gb = if head_align {
                GuardedBuffer::from_bytes_head_aligned(&init, align, ro)
            } else {
                GuardedBuffer::from_bytes(&init, align, ro)
            };
            let Ok(gb) = gb else {
                return;
            };
            guards.push((f.name.clone(), rd.perm, rd.elem_size, gb));
        }
    }

    let mut call = handle.call();
    for f in fields {
        match &f.kind {
            CtxFieldKind::Scalar64 { .. } => {
                if let Some(&v) = scalar_vals.get(&f.name) {
                    let _ = call.u64(&f.name, v);
                }
            }
            CtxFieldKind::F32 => {
                let _ = call.f32(&f.name, 0.5);
            }
            CtxFieldKind::Ptr { .. } => {}
        }
    }
    for (fname, perm, esz, gb) in &mut guards {
        let len_bytes = gb.as_slice().len();
        let res = match (*perm, *esz) {
            (RegionPerm::ReadOnly, 1) => call.ro_slice(fname, gb.as_slice()),
            (RegionPerm::ReadOnly, 4) => {
                let s = unsafe { std::slice::from_raw_parts(gb.as_ptr() as *const f32, len_bytes / 4) };
                call.ro_slice(fname, s)
            }
            (RegionPerm::ReadOnly, 8) => {
                let s = unsafe { std::slice::from_raw_parts(gb.as_ptr() as *const f64, len_bytes / 8) };
                call.ro_slice(fname, s)
            }
            (RegionPerm::ReadWrite, 1) => {
                let s = unsafe { std::slice::from_raw_parts_mut(gb.as_mut_ptr(), len_bytes) };
                call.rw_slice(fname, s)
            }
            (RegionPerm::ReadWrite, 4) => {
                let s = unsafe { std::slice::from_raw_parts_mut(gb.as_mut_ptr() as *mut f32, len_bytes / 4) };
                call.rw_slice(fname, s)
            }
            (RegionPerm::ReadWrite, 8) => {
                let s = unsafe { std::slice::from_raw_parts_mut(gb.as_mut_ptr() as *mut f64, len_bytes / 8) };
                call.rw_slice(fname, s)
            }
            _ => return,
        };
        if res.is_err() {
            return;
        }
    }
    match contract.returns {
        ReturnDecl::Void => {
            let _ = call.run_void();
        }
        ReturnDecl::Float32 => {
            let _ = call.run_f32();
        }
        ReturnDecl::Scalar { .. } => {
            let _ = call.run_u64();
        }
    }
});
