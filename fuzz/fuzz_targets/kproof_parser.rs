#![no_main]

use libfuzzer_sys::fuzz_target;
use kproof_lang::{compile_kproof_to_kasm, Target};
use kproof_spec::{Abi, DiagCode};

// Coverage-guided panic-freedom, OOM-freedom & compiler-soundness fuzzer for `.kp` and `.kasm`.
// Every kernel emitted by `compile_kproof_to_kasm` that encodes cleanly MUST pass `kproof-verify`
// (except an explicit `CodeTooLarge` when the fuzz input sets a tiny `max_bytes` header).
fuzz_target!(|data: &[u8]| {
    if data.len() > 8192 {
        return;
    }
    let Ok(src) = std::str::from_utf8(data) else {
        return;
    };
    for target in [Target::Avx2, Target::Avx512] {
        if let Ok(kasm) = compile_kproof_to_kasm(src, target) {
            for abi in [Abi::Win64, Abi::SysV64] {
                if let Ok((m, bytes, proof)) = kproof_encode::encode_kasm_text(&kasm, abi) {
                    if let Err(diag) = kproof_verify::verify(&bytes, &m.contract, &proof) {
                        assert_eq!(
                            diag.code,
                            DiagCode::CodeTooLarge,
                            "compiler emitted invalid/unverifiable code for target={target:?} abi={abi:?}: {diag}"
                        );
                    }
                }
            }
        }
    }
    if let Ok((m, bytes, proof)) = kproof_encode::encode_kasm_text(src, Abi::host()) {
        let _ = kproof_verify::verify(&bytes, &m.contract, &proof);
    }
});
