#![forbid(unsafe_code)]

//! Follow-up #5 (`V2-FOLLOWUP-QUEUE.md`) — Rust side of the verdict-level
//! differential: random `FactStore` mutation sequences evaluated through the
//! REAL unstubbed `FactStore` + `AbstractState::check_variant_*`, dumped as
//! JSONL for `tools/v2_verdict_diff.py` (Z3 semantic model + comparison).
//!
//! Run (workspace root):
//!   cargo run --release -p kproof-verify --example v2_verdict_diff -- \
//!     --instances 10000 --seed 20261211 --class both --out v2_verdict_diff.jsonl
//!
//! Instance generation is mirrored EXACTLY in the Python tool (same xorshift64
//! PRNG, same pools, same order), so both sides see identical sequences.
//!
//! Op encoding (JSON array `[kind, p, q, r]`, all i64/u64 as written):
//!   kind 0: set_atom_bounds(Param(p), lo=q, hi=r)
//!   kind 1: add_le(Param(p), delta=r, Param(q))
//!   kind 2: add_le_strict(Param(p), delta=r, Param(q))
//! `q`/`r` for kind 0 are u64 values emitted as i64 bit patterns (mask in Python).
//!
//! Per instance the driver records: per-op verdicts, transactional-replay
//! verdicts (failed ops must leave the store unmodified), final `atom_min`/
//! `atom_max` for all pool atoms, all direct `proven_offset` edges (a != b),
//! and — for class A instances — a variant tail: `proves_scalar_plus_le_param`
//! on a random symbolic scalar + `check_variant_decreases` on a fixed
//! wave8-2a-shaped back-edge (header atom `Temp(100)`, untouched by ops).

use kproof_spec::{
    Abi, Contract, FpPolicy, Gpr, LoopVariant, ParamDecl, ParamKind, ReturnDecl,
};
use kproof_verify::domain::{AbstractState, AbsVal, FactStore, SymAtom, SymExpr, SymScalar};
use std::collections::BTreeMap;
use std::io::Write;

/// Number of atoms in the random pool: `Param(0..K)`.
const K: usize = 6;
/// Variant-tail header atom (never touched by generated ops).
const HEADER_ATOM: u32 = 100;

const POOL: [u64; 12] = [
    0,
    1,
    2,
    3,
    (1u64 << 31) - 1,
    1u64 << 31,
    (1u64 << 32) - 1,
    1u64 << 32,
    (1u64 << 63) - 1,
    1u64 << 63,
    u64::MAX - 1,
    u64::MAX,
];

const DELTA_A: [i64; 9] = [0, 1, -1, 2, -2, 65536, -65536, 1 << 20, -(1i64 << 20)];
const DELTA_B: [i64; 9] = [
    i64::MIN,
    i64::MIN + 1,
    -(1i64 << 62),
    1i64 << 62,
    i64::MAX,
    i64::MAX - 1,
    1,
    -1,
    0,
];

/// xorshift64 — mirrored bit-for-bit in `tools/v2_verdict_diff.py`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn pick_u64(rng: &mut Rng) -> u64 {
    if rng.below(4) == 0 {
        rng.next()
    } else {
        POOL[rng.below(POOL.len() as u64) as usize]
    }
}

fn pick_delta(rng: &mut Rng, class_b: bool) -> i64 {
    if class_b {
        DELTA_B[rng.below(DELTA_B.len() as u64) as usize]
    } else if rng.below(2) == 0 {
        DELTA_A[rng.below(DELTA_A.len() as u64) as usize]
    } else {
        (rng.next() % (1u64 << 21)) as i64 - (1i64 << 20)
    }
}

/// `(kind, p, q, r)` — see module docs. Generated identically on both sides.
fn generate_ops(rng: &mut Rng, class_b: bool) -> Vec<(u8, u64, u64, i64)> {
    let num_ops = 4 + rng.below(5);
    let mut ops = Vec::with_capacity(num_ops as usize);
    for _ in 0..num_ops {
        let kind = rng.below(3);
        let p = rng.below(K as u64);
        match kind {
            0 => {
                let lo = pick_u64(rng);
                let hi = pick_u64(rng);
                ops.push((0, p, lo, hi as i64));
            }
            k => {
                let q = rng.below(K as u64);
                let c = pick_delta(rng, class_b);
                ops.push((k as u8, p, q, c));
            }
        }
    }
    ops
}

fn apply(fs: &mut FactStore, op: &(u8, u64, u64, i64)) -> bool {
    match op.0 {
        0 => fs.set_atom_bounds(
            SymAtom::Param(op.1 as usize),
            op.2,
            op.3 as u64,
        ),
        1 => fs.add_le(
            SymAtom::Param(op.1 as usize),
            op.3,
            SymAtom::Param(op.2 as usize),
        ),
        _ => fs.add_le_strict(
            SymAtom::Param(op.1 as usize),
            op.3,
            SymAtom::Param(op.2 as usize),
        ),
    }
}

fn probe_contract() -> Contract {
    Contract {
        name: "verdict_diff_probe".into(),
        abi: Abi::SysV64,
        required_features: Vec::new(),
        fp_policy: FpPolicy::ExactBits,
        params: vec![ParamDecl {
            name: "n".into(),
            kind: ParamKind::Scalar {
                bits: 64,
                min_u64: 0,
                max_u64: u64::MAX,
            },
        }],
        regions: Vec::new(),
        returns: ReturnDecl::Scalar { bits: 64 },
        max_bytes: 4096,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut instances: u64 = 10_000;
    let mut seed: u64 = 20261211;
    let mut class = "both".to_string();
    let mut out = "v2_verdict_diff.jsonl".to_string();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--instances" => instances = args.next().unwrap().parse().unwrap(),
            "--seed" => seed = args.next().unwrap().parse().unwrap(),
            "--class" => class = args.next().unwrap(),
            "--out" => out = args.next().unwrap(),
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }
    let class_b_all = class == "B";

    // The variant tail needs the real symbol table id of param "n".
    let contract = probe_contract();
    let n_sym = contract
        .scalar_sym_by_name("n")
        .expect("probe contract has param n")
        .sym_id;

    let mut rng = Rng(seed | 1);
    let mut file = std::io::BufWriter::new(
        std::fs::File::create(&out).unwrap_or_else(|e| panic!("cannot create {out}: {e}")),
    );
    let mut replay_mismatches = 0usize;
    let mut tail_accepts = 0usize;
    let mut tail_runs = 0usize;

    // Header line carries shared metadata.
    writeln!(
        file,
        "{{\"header\":true,\"instances\":{},\"seed\":{},\"class\":\"{}\",\"k\":{},\"n_sym\":{},\"header_atom\":{}}}",
        instances, seed, class, K, n_sym, HEADER_ATOM
    )
    .unwrap();

    for idx in 0..instances {
        let class_b = if class == "both" { idx % 2 == 1 } else { class_b_all };
        let ops = generate_ops(&mut rng, class_b);

        // Live store: per-op verdicts.
        let mut live = FactStore::default();
        let mut verdicts: Vec<bool> = Vec::with_capacity(ops.len());
        for op in &ops {
            verdicts.push(apply(&mut live, op));
        }

        // Transactional replay: for every FAILED op, a fresh store replaying the
        // preceding prefix must produce the same verdict (failed ops leave the
        // store unmodified; verdicts are deterministic in the store state).
        for (k, &v) in verdicts.iter().enumerate() {
            if !v {
                let mut fresh = FactStore::default();
                for op in &ops[..k] {
                    apply(&mut fresh, op);
                }
                if apply(&mut fresh, &ops[k]) != v {
                    replay_mismatches += 1;
                }
            }
        }

        // Final observable state: atom bounds + direct edges.
        let mut amin = Vec::with_capacity(K);
        let mut amax = Vec::with_capacity(K);
        for i in 0..K {
            let a = SymAtom::Param(i);
            amin.push(live.atom_min(a));
            amax.push(live.atom_max(a));
        }
        let mut edges: Vec<(usize, usize, i64)> = Vec::new();
        for i in 0..K {
            for j in 0..K {
                if i != j {
                    if let Some(c) = live.proven_offset(SymAtom::Param(i), SymAtom::Param(j)) {
                        edges.push((i, j, c));
                    }
                }
            }
        }

        // Variant tail (class A only).
        let mut tail = String::new();
        if !class_b {
            let mut state = AbstractState::from_contract(&contract);
            for op in &ops {
                apply(&mut state.facts, op);
            }
            // Random symbolic scalar over Param(k) + delta.
            let kk = (rng.below(K as u64)) as usize;
            let d = pick_delta(&mut rng, false);
            let m1 = pick_u64(&mut rng);
            let m2 = pick_u64(&mut rng);
            let (lo, hi) = if m1 <= m2 { (m1, m2) } else { (m2, m1) };
            let s = SymScalar {
                min: lo,
                max: hi,
                expr: Some(SymExpr {
                    atom: SymAtom::Param(kk),
                    delta: d,
                }),
                align_mult: 1,
            };
            let psplp = state.facts.proves_scalar_plus_le_param(s, 0, n_sym);

            // Fixed wave8-2a-shaped back-edge: header R8 = Temp(100)+0 in [0,99],
            // back-edge value = scalar_add_imm(header, 1) = Temp(100)+1 in [1,100]
            // (the `pub(super)` helper itself is pinned by the follow-up #4 probe;
            // the shape is reconstructed here because examples see public API only).
            let header_atom = SymAtom::Temp(HEADER_ATOM);
            let back = SymScalar {
                min: 1,
                max: 100,
                expr: Some(SymExpr {
                    atom: header_atom,
                    delta: 1,
                }),
                align_mult: 1,
            };
            state.set(Gpr::R8, AbsVal::Scalar(back));
            let mut header_map: BTreeMap<Gpr, SymAtom> = BTreeMap::new();
            header_map.insert(Gpr::R8, header_atom);
            let variant = LoopVariant::ParamMinusReg {
                param: "n".into(),
                reg: Gpr::R8,
            };
            let cvd = match state.check_variant_decreases(&variant, &header_map, &contract, 0, "")
            {
                Ok(()) => "ACCEPT".to_string(),
                Err(d) => format!("REJECT:{:?}", d.code),
            };
            if cvd.starts_with("ACCEPT") {
                tail_accepts += 1;
            }
            tail_runs += 1;
            tail = format!(
                ",\"tail\":{{\"k\":{},\"d\":{},\"lo\":{},\"hi\":{},\"psplp\":{},\"cvd\":\"{}\"}}",
                kk, d, lo, hi, psplp, cvd
            );
        }

        writeln!(
            file,
            "{{\"i\":{},\"cls\":\"{}\",\"ops\":[{}],\"verdicts\":[{}],\"amin\":[{}],\"amax\":[{}],\"edges\":[{}]{}}}",
            idx,
            if class_b { "B" } else { "A" },
            ops.iter()
                .map(|o| format!("[{},{},{},{}]", o.0, o.1, o.2, o.3))
                .collect::<Vec<_>>()
                .join(","),
            verdicts
                .iter()
                .map(|v| if *v { "true" } else { "false" })
                .collect::<Vec<_>>()
                .join(","),
            amin.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
            amax.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","),
            edges
                .iter()
                .map(|e| format!("[{},{},{}]", e.0, e.1, e.2))
                .collect::<Vec<_>>()
                .join(","),
            tail
        )
        .unwrap();
    }

    println!(
        "v2_verdict_diff: instances={} seed={} class={} n_sym={} replay_mismatches={} tail_runs={} tail_accepts={} out={}",
        instances, seed, class, n_sym, replay_mismatches, tail_runs, tail_accepts, out
    );
    if replay_mismatches > 0 {
        println!("WARNING: {replay_mismatches} transactional-replay mismatches");
    }
}
