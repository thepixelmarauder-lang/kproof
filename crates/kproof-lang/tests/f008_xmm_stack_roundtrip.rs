#![forbid(unsafe_code)]

//! Regression suite for F-008: `@inv xmm_stack` non-callee-saved rejection, portable ABI
//! filtering without phantom all-empty `LoopInvariant` headers, and lossless round-trip parity.

use kproof_encode::{encode_kasm, format_kasm, parse_kasm_text};
use kproof_spec::{Abi, DiagCode};

#[test]
fn f008_explicit_abi_rejects_non_callee_saved_xmm_stack_and_prevents_verdict_flip() {
    // 1. Explicit SysV64: callee_saved_vec is empty -> any `@inv xmm_stack` token is rejected.
    let sysv_num = "kernel f\nabi sysv64\nloop:\n  @inv xmm_stack 3\n  jmp loop\n";
    assert!(
        parse_kasm_text(sysv_num, Abi::SysV64).is_err(),
        "abi sysv64 with @inv xmm_stack 3 must fail parse"
    );
    let sysv_named = "kernel f\nabi sysv64\nloop:\n  @inv xmm_stack xmm6\n  jmp loop\n";
    assert!(
        parse_kasm_text(sysv_named, Abi::SysV64).is_err(),
        "abi sysv64 with @inv xmm_stack xmm6 must fail parse"
    );

    // 2. Explicit Win64: xmm3 is outside 6..=15 -> rejected cleanly.
    let win_bad = "kernel f\nabi win64\nloop:\n  @inv xmm_stack 3\n  jmp loop\n";
    assert!(
        parse_kasm_text(win_bad, Abi::Win64).is_err(),
        "abi win64 with @inv xmm_stack 3 must fail parse"
    );

    // 3. `abi portable` with bogus xmm3 (not callee-saved on ANY ABI) -> rejected cleanly.
    let port_bad = "kernel f\nabi portable\nloop:\n  @inv xmm_stack 3\n  jmp loop\n";
    assert!(
        parse_kasm_text(port_bad, Abi::SysV64).is_err(),
        "abi portable with @inv xmm_stack 3 must fail parse"
    );

    // 4. `abi portable` with Win64-callee-saved xmm6 on SysV64 (sole @inv line):
    //    xmm6 is filtered cleanly AND no phantom all-empty `LoopInvariant` header is left behind,
    //    so `format_kasm -> parse_kasm_text` is lossless and verifier verdict NEVER flips!
    let port_only_xmm = "kernel f\nabi portable\nloop:\n  @inv xmm_stack xmm6\n  jmp loop\n";
    let m1 = parse_kasm_text(port_only_xmm, Abi::SysV64).expect("portable xmm6 on SysV64 parses");
    assert!(
        m1.blocks[0].invariant.is_none(),
        "portable xmm6-only block on SysV64 must not leave a phantom empty invariant"
    );
    let text2 = format_kasm(&m1);
    let m2 = parse_kasm_text(&text2, Abi::SysV64).expect("reparse portable");
    assert_eq!(m1.blocks, m2.blocks, "blocks must round-trip losslessly");
    let (b1, p1) = encode_kasm(&m1).unwrap();
    let (b2, p2) = encode_kasm(&m2).unwrap();
    assert_eq!(b1, b2);
    assert_eq!(p1, p2);
    let e1 = kproof_verify::verify(&b1, &m1.contract, &p1).unwrap_err();
    let e2 = kproof_verify::verify(&b2, &m2.contract, &p2).unwrap_err();
    assert_eq!(e1.code, DiagCode::MissingLoopInvariant);
    assert_eq!(e2.code, DiagCode::MissingLoopInvariant);

    // 5. `abi portable` with both real register invariant AND Win64 xmm6 on SysV64:
    //    `xmm6` is omitted cleanly while the real invariant survives round-trip with p1 == p2.
    let port_mixed = "kernel f\nabi portable\nfeatures avx2\nparam a u64\nentry:\n  nop\n  save_xmm xmm6\nloop:\n  @inv reg arg0 = scalar\n  @inv xmm_stack xmm6\n  restore_xmm xmm6\n  ret\n";
    let mm1 = parse_kasm_text(port_mixed, Abi::SysV64).expect("portable mixed on SysV64 parses");
    assert!(mm1.blocks[1].invariant.as_ref().unwrap().saved_xmm.is_empty());
    let mm2 = parse_kasm_text(&format_kasm(&mm1), Abi::SysV64).expect("reparse mixed");
    assert_eq!(mm1.blocks, mm2.blocks);
    let (mb1, mp1) = encode_kasm(&mm1).unwrap();
    let (mb2, mp2) = encode_kasm(&mm2).unwrap();
    assert_eq!(mb1, mb2);
    assert_eq!(mp1, mp2);
    kproof_verify::verify(&mb1, &mm1.contract, &mp1).expect("mixed portable verifies on SysV64");

    // 6. Control: callee-saved Win64 `@inv xmm_stack 6` with real prologue frame survives round-trip.
    let win_ok = "kernel f\nabi win64\nfeatures avx2\nentry:\n  save_xmm xmm6\nloop:\n  @inv xmm_stack 6\n  jmp loop\n";
    let w1 = parse_kasm_text(win_ok, Abi::Win64).expect("win64 control parses");
    assert_eq!(w1.blocks[1].invariant.as_ref().unwrap().saved_xmm, vec![6u8]);
    let (wb1, wp1) = encode_kasm(&w1).unwrap();
    kproof_verify::verify(&wb1, &w1.contract, &wp1).expect("win64 control verifies");
    let w2 = parse_kasm_text(&format_kasm(&w1), Abi::Win64).expect("reparse win64 control");
    assert_eq!(w1.blocks, w2.blocks);
    let (wb2, wp2) = encode_kasm(&w2).unwrap();
    assert_eq!(wb1, wb2);
    assert_eq!(wp1, wp2);
    kproof_verify::verify(&wb2, &w2.contract, &wp2).expect("win64 control verifies after round-trip");
}
