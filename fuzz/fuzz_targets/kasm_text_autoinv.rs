#![no_main]

use kproof_spec::Abi;
use libfuzzer_sys::fuzz_target;

// Coverage-guided DoS, panic-freedom, and format/reparse round-trip fuzzer for `.kasm` text
// parsing, macro expansion, memory-operand parsing, and auto-invariant generation.
fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 16384 {
        return;
    }
    let Ok(src) = std::str::from_utf8(data) else {
        return;
    };
    for abi in [Abi::Win64, Abi::SysV64] {
        if let Ok(m1) = kproof_encode::parse_kasm_text(src, abi) {
            let formatted = kproof_encode::format_kasm(&m1);
            if let Ok(m2) = kproof_encode::parse_kasm_text(&formatted, abi) {
                assert_eq!(
                    m1.blocks, m2.blocks,
                    "format_kasm -> parse_kasm_text block round-trip drift on {abi:?}"
                );
            }
            if let Ok((bytes, proof)) = kproof_encode::encode_kasm(&m1) {
                let _ = kproof_verify::verify(&bytes, &m1.contract, &proof);
            }
        }
    }
});
