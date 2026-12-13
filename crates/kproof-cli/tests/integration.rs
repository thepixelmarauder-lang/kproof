#![forbid(unsafe_code)]

use kproof_encode::{encode_kasm, KasmBlock, KasmInsn, KasmMem, KasmModule};
use kproof_exec::{execute_in_worker, ExecError, WorkerCall, WorkerRequest};
use kproof_spec::{Abi, Contract, FpPolicy, Gpr, ReturnDecl};
use std::path::Path;
use std::time::Duration;

#[test]
fn guard_page_hardware_fault_traps_1_element_oob_in_worker() {
    // Proves our trailing PAGE_NOACCESS guard page actually traps a 1-element OOB read!
    // Intentionally bypasses `kproof-verify` strictly inside an isolated `_worker` subprocess.
    let abi = Abi::host();
    let ptr_reg = abi.arg_regs()[0];
    let len_reg = abi.arg_regs()[1];

    let oob_mod = KasmModule {
        contract: Contract {
            name: "intentional_oob_probe".into(),
            abi,
            required_features: vec![],
            fp_policy: FpPolicy::ExactBits,
            params: vec![],
            regions: vec![],
            returns: ReturnDecl::Scalar { bits: 64 },
            max_bytes: 256,
        },
        blocks: vec![KasmBlock {
            label: "entry".into(),
            invariant: None,
            insns: vec![
                // Reads 4 bytes right at `[ptr + len*4]` -> lands on the trailing PAGE_NOACCESS page!
                KasmInsn::LoadU32 {
                    dst: Gpr::Rax,
                    mem: KasmMem {
                        base: ptr_reg,
                        index: Some((len_reg, 4)),
                        disp: 0,
                    },
                },
                KasmInsn::Ret,
            ],
        }],
    };

    let (bytes, _) = encode_kasm(&oob_mod).expect("encode OOB probe");
    let kproof_bin = Path::new(env!("CARGO_BIN_EXE_kproof"));
    let req = WorkerRequest {
        abi,
        code_hex: hex::encode(&bytes),
        call: WorkerCall::SumU32 {
            data: vec![1, 2, 3, 4],
        },
        min_align: None,
        rodata_offset: None,
    };
    let outcome = execute_in_worker(kproof_bin, &req, Duration::from_secs(5));
    assert!(
        matches!(outcome, Err(ExecError::WorkerCrashed(_))),
        "expected hardware PAGE_NOACCESS crash on 1-element OOB read, got: {outcome:?}"
    );
}
