#[cfg(all(test, target_arch = "x86_64"))]
mod abi_canary;
pub mod dispatch;
pub mod mxcsr;
pub mod worker;
pub mod wx_mem;

pub use dispatch::{
    host_supports, host_supports_all, host_supports_all_with_override, host_supports_with_override,
    DispatchError, KernelDispatcher, VerifiedKernel,
};
pub use mxcsr::{
    ScopedFlushDenormals, ScopedMxcsrMode, MXCSR_DAZ_BIT, MXCSR_FTZ_BIT, MXCSR_FTZ_DAZ_MASK,
    MXCSR_MODE_MASK, MXCSR_RC_MASK,
};
pub use worker::{
    bench_aabb_batch, bench_aabb_compact, bench_cloth_water, bench_const0, bench_dot_f32,
    bench_fused_step_aabb, bench_gather_mask, bench_memcpy_raw, bench_memcpy_u8, bench_scalar2,
    bench_sum_u32, call_0, call_1, call_1_f32, call_2, call_3, call_3_f32, call_4, execute_direct,
    execute_direct_aligned, execute_in_worker, run_aabb_compact_once, run_cloth_water_once, run_fused_step_aabb_once,
    run_gather_mask_once, AabbBatchCtx, AabbCompactCtx, ClothHingeCtx, ClothWaterCtx, ExecError,
    FusedStepAabbCtx, GatherMaskCtx, WorkerCall, WorkerRequest, WorkerResponse,
    MAX_WORKER_INPUT_BYTES, MAX_WORKER_OUTPUT_BYTES, WORKER_INTERNAL_ENV, WORKER_IPC_SENTINEL,
};
pub use wx_mem::{
    disable_crash_dialogs, harden_worker_process, host_page_size, GuardedBuffer, MemError,
    WxCodePage,
};
