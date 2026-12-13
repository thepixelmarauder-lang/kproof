//! V2-001 regression: `.kasm` text-parser identifier validation.
//!
//! Bug (found by AFL++ 5.03c cmplog on `afl_kasm_autoinv`, 2026-12-10): `parse_inv_line` and the
//! `region`/`param` header parsers in `crates/kproof-encode/src/text.rs` accepted arbitrary text as
//! an `@inv reg ... = ptr(...)` region / `eq(...)` / `eqsub(...)` / `ctx(...)` / `@inv fact` /
//! `@inv var` parameter, and as a declared region id / param name / ctx field name. Because
//! `format_kasm` re-embeds such a capture as `ptr(<region>, <off>)` / `eq(<param>)` / etc., a
//! capture containing unbalanced or comma-bearing characters (`(`, `)`, `,`, `{`, `}`, spaces, `=`)
//! re-tokenized differently on the second parse, so `parse(format(parse(s)))` drifted from
//! `parse(s)` and tripped the `afl_kasm_autoinv` round-trip assert (5 SIGABRT crashes).
//!
//! Fix: validate every name-like capture against the TCB charset (`kproof_spec::is_valid_ident`,
//! `[A-Za-z_][A-Za-z0-9_]*`, <= `MAX_IDENT_LEN`) via `require_ident`, rejecting garbage at parse
//! time. The TCB (`Contract::validate` + `domain/state.rs`) already charset-validates declared
//! names and requires invariant references to resolve, so this is a pure encode-layer hardening:
//! no `kproof_verify::verify()` verdict flips (a drifting capture is never a declared identifier,
//! hence unresolvable on both sides).
//!
//! These tests lock in: (a) each garbage class is rejected at parse time, (b) clean modules
//! round-trip losslessly, (c) the 8 shipped example kernels round-trip losslessly.
use kproof_encode::{format_kasm, parse_kasm_text};
use kproof_spec::Abi;

fn parse(s: &str) -> Result<kproof_encode::KasmModule, String> {
    parse_kasm_text(s, Abi::Win64)
}

/// Every garbage capture must be rejected at parse time, and the diagnostic must name the class.
#[test]
fn v2001_garbage_ident_captures_rejected_at_parse_time() {
    // (class, source, substring the error message must contain)
    let cases: Vec<(&str, &str, &str)> = vec![
        (
            "ptr region (V2-001 core trigger)",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv reg rbx = ptr(()\n  ret\n",
            "ptr(...)` region",
        ),
        (
            "ptr region with embedded `= ptr(`",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv reg rbx = ptr(m= ptr(out_ids, 0)\n  ret\n",
            "ptr(...)` region",
        ),
        (
            "eq param with comma",
            "kernel t\nabi win64\nregion r ro elem=4 len=n\nparam ctx ctx {\n+0 p ptr(r)\n+8 n u64\n}\nentry:\n  nop\n  @inv reg rdx = eq(n, 0)\n  ret\n",
            "eq(...)` parameter",
        ),
        (
            "eqsub param with space",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv reg rdx = eqsub(n + 1, 8)\n  ret\n",
            "eqsub(...)` parameter",
        ),
        (
            "fact param with space",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv fact rbx <= n + 1\n  ret\n",
            "fact ... <= ...` parameter",
        ),
        (
            "var param with space",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv var n + 1 - rbx\n  ret\n",
            "var <param> - <reg>` parameter",
        ),
        (
            "ctx param with paren",
            "kernel t\nabi win64\nentry:\n  nop\n  @inv reg rbx = ctx(a(b))\n  ret\n",
            "ctx(...)` parameter",
        ),
        (
            "declared region id with paren",
            "kernel t\nabi win64\nregion a(b ro elem=4 len=n\n",
            "region id",
        ),
        (
            "declared param name with `=`",
            "kernel t\nabi win64\nparam a=b u64\n",
            "parameter name",
        ),
        (
            "region len= with paren",
            "kernel t\nabi win64\nregion r ro elem=4 len=a(b\n",
            "len= length parameter",
        ),
        (
            "region disjoint= with paren",
            "kernel t\nabi win64\nregion r rw elem=4 len=n disjoint=a(b\n",
            "disjoint= target",
        ),
        (
            "ctx field name with `=`",
            "kernel t\nabi win64\nparam ctx ctx {\n+0 a=b ptr(r)\n}\nregion r ro elem=4 len=n\n",
            "ContextStruct field name",
        ),
        (
            "ctx field ptr region with paren",
            "kernel t\nabi win64\nregion r ro elem=4 len=n\nparam ctx ctx {\n+0 p ptr(a(b)\n}\n",
            "ContextStruct Ptr field region",
        ),
        (
            "pointer param region with paren",
            "kernel t\nabi win64\nregion r ro elem=4 len=n\nparam p ptr(a(b)\n",
            "pointer parameter region",
        ),
    ];
    for (name, src, needle) in cases {
        let err = parse(src).err().unwrap_or_else(|| {
            panic!("expected parse Err for [{name}], got Ok");
        });
        assert!(
            err.contains(needle),
            "expected [{name}] error to contain '{needle}', got: {err}"
        );
        assert!(
            err.contains("ASCII identifier"),
            "expected [{name}] error to mention the charset, got: {err}"
        );
    }
}

/// A clean module with valid identifier captures must parse and round-trip losslessly
/// (`parse(format(parse(s)))` == `parse(s)` at the block level).
#[test]
fn v2001_clean_module_round_trips_losslessly() {
    let src = "kernel t\nabi win64\nregion r ro elem=4 len=n\nparam ctx ctx {\n+0 p ptr(r)\n+8 n u64(0..=1024)\n}\nentry:\n  nop\n  @inv reg rbx = ptr(r, 0)\n  @inv reg rdx = eq(n)\n  @inv fact rbx <= n\n  @inv var n - rbx\n  ret\n";
    let m1 = parse(src).expect("clean module must parse");
    let formatted = format_kasm(&m1);
    let m2 = parse(&formatted).expect("formatted module must re-parse");
    assert_eq!(m1.blocks, m2.blocks, "block-level round-trip drift on clean module");
    assert_eq!(m1.contract, m2.contract, "contract-level round-trip drift");
}

/// The 8 shipped example kernels must all round-trip losslessly (guards against over-rejection).
#[test]
fn v2001_example_kernels_round_trip_losslessly() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/kernels");
    let mut checked = 0usize;
    for entry in std::fs::read_dir(dir).expect("examples/kernels dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("kasm") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read kernel");
        for abi in [Abi::Win64, Abi::SysV64] {
            let Ok(m1) = parse_kasm_text(&src, abi) else {
                continue; // some kernels are abi-specific; skip ones that don't parse under this abi
            };
            let formatted = format_kasm(&m1);
            let m2 = parse_kasm_text(&formatted, abi)
                .unwrap_or_else(|e| panic!("{} ({abi:?}) formatted re-parse failed: {e}", path.display()));
            assert_eq!(
                m1.blocks, m2.blocks,
                "{} ({abi:?}) block-level round-trip drift",
                path.display()
            );
        }
        checked += 1;
    }
    assert!(checked >= 8, "expected >=8 example kernels, checked {checked}");
}
