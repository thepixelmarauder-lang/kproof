use crate::wx_mem::{GuardedBuffer, MemError, WxCodePage};
use kproof_spec::Abi;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Maximum stdout/stderr bytes captured from an isolated worker subprocess (prevents OOM).
pub const MAX_WORKER_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum stdin JSON payload accepted by `_worker`.
pub const MAX_WORKER_INPUT_BYTES: usize = 16 * 1024 * 1024;
/// Framed stdout sentinel prefix written by `_worker` to prevent stdout spoofing.
pub const WORKER_IPC_SENTINEL: &str = "__KPROOF_WORKER_JSON_V1__:";
/// Internal environment gate passed by `execute_in_worker` after `env_clear()`.
pub const WORKER_INTERNAL_ENV: &str = "KPROOF_WORKER_INTERNAL";

/// `#[repr(C)]` ContextStruct for 3D Structure-of-Arrays AABB overlap queries.
/// Matches the exact byte offsets declared in `aabb_overlap_*.kasm.json`:
///   +0: min_x, +8: min_y, +16: min_z, +24: max_x, +32: max_y, +40: max_z,
///   +48: out_hits, +56: len,
///   +64: q_min_x, +68: q_min_y, +72: q_min_z, +76: q_max_x, +80: q_max_y, +84: q_max_z
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AabbBatchCtx {
    pub min_x: *const f32,
    pub min_y: *const f32,
    pub min_z: *const f32,
    pub max_x: *const f32,
    pub max_y: *const f32,
    pub max_z: *const f32,
    pub out_hits: *mut u8,
    pub len: u64,
    pub q_min_x: f32,
    pub q_min_y: f32,
    pub q_min_z: f32,
    pub q_max_x: f32,
    pub q_max_y: f32,
    pub q_max_z: f32,
}

/// `#[repr(C)]` ContextStruct for fused single-pass AABB position integration + overlap test.
/// Field offsets:
///   +0..+40: ReadWrite min_x..max_z, +48..+64: ReadOnly vx..vz,
///   +72: ReadWrite out_hits, +80: Scalar64 len,
///   +88: F32 dt, +92..+112: F32 q_min_x..q_max_z
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FusedStepAabbCtx {
    pub min_x: *mut f32,
    pub min_y: *mut f32,
    pub min_z: *mut f32,
    pub max_x: *mut f32,
    pub max_y: *mut f32,
    pub max_z: *mut f32,
    pub vx: *const f32,
    pub vy: *const f32,
    pub vz: *const f32,
    pub out_hits: *mut u8,
    pub len: u64,
    pub dt: f32,
    pub q_min_x: f32,
    pub q_min_y: f32,
    pub q_min_z: f32,
    pub q_max_x: f32,
    pub q_max_y: f32,
    pub q_max_z: f32,
}

/// `#[repr(C)]` ContextStruct for AVX-512 `vpcompressd` 3D AABB stream compaction (dense hit IDs).
/// Field offsets:
///   +0..+40: ReadOnly min_x..max_z, +48: ReadOnly entity_ids (u32),
///   +56: ReadWrite out_ids (u32), +64: Scalar64 len,
///   +72..+92: F32 q_min_x..q_max_z
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AabbCompactCtx {
    pub min_x: *const f32,
    pub min_y: *const f32,
    pub min_z: *const f32,
    pub max_x: *const f32,
    pub max_y: *const f32,
    pub max_z: *const f32,
    pub entity_ids: *const u32,
    pub out_ids: *mut u32,
    pub len: u64,
    pub q_min_x: f32,
    pub q_min_y: f32,
    pub q_min_z: f32,
    pub q_max_x: f32,
    pub q_max_y: f32,
    pub q_max_z: f32,
}

/// `#[repr(C)]` ContextStruct for dynamic bounds-narrowed indirect gather (`table[indices[i] & (table_len - 1)]`).
/// Field offsets: +0: indices (*const u32), +8: table (*const f32), +16: idx_len, +24: table_len
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatherMaskCtx {
    pub indices: *const u32,
    pub table: *const f32,
    pub idx_len: u64,
    pub table_len: u64,
}

/// `#[repr(C)]` ContextStruct for fused single-pass cloth/surface + water interaction + splash compaction.
/// Field offsets:
///   +0: pos_y (rw f32), +8: vel_y (rw f32), +16: water_h (ro f32), +24: terrain_h (ro f32),
///   +32: vert_ids (ro u32), +40: out_splash_ids (rw u32), +48: len (u64),
///   +56: gravity_dt (f32), +60: dt (f32), +64: buoyancy_dt (f32), +68: drag_k (f32),
///   +72: zero_f (f32), +76: one_f (f32), +80: splash_thresh (f32)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ClothWaterCtx {
    pub pos_y: *mut f32,
    pub vel_y: *mut f32,
    pub water_h: *const f32,
    pub terrain_h: *const f32,
    pub vert_ids: *const u32,
    pub out_splash_ids: *mut u32,
    pub len: u64,
    pub gravity_dt: f32,
    pub dt: f32,
    pub buoyancy_dt: f32,
    pub drag_k: f32,
    pub zero_f: f32,
    pub one_f: f32,
    pub splash_thresh: f32,
}

/// `#[repr(C)]` ContextStruct for 16-wide AoSoA-16 XPBD dihedral cloth hinge solver.
/// Each 16-hinge tile occupies 192 `f32` (768 B) in `pos` (`x0..x3` xyz) and 96 `f32` (384 B) in `par`
/// (`w0..w3, rest, soft`). All FP32 math constants are embedded directly in `.kasm` via `vconst`.
/// Field offsets: +0: pos (rw f32), +8: pos_len (u64), +16: par (ro f32), +24: par_len (u64), +32: bend_over (f32).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ClothHingeCtx {
    pub pos: *mut f32,
    pub pos_len: u64,
    pub par: *const f32,
    pub par_len: u64,
    pub bend_over: f32,
    pub _pad: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    #[error("memory error: {0}")]
    Mem(#[from] MemError),
    #[error("worker spawn/IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("worker serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("worker timed out after {0:?}")]
    Timeout(Duration),
    #[error("worker crashed or exited abnormally: {0}")]
    WorkerCrashed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub abi: Abi,
    pub code_hex: String,
    pub call: WorkerCall,
    #[serde(default)]
    pub min_align: Option<usize>,
    #[serde(default)]
    pub rodata_offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum WorkerCall {
    Const0,
    Scalar2 { a: u64, b: u64 },
    Scalar4 { a: u64, b: u64, c: u64, d: u64 },
    SumU32 { data: Vec<u32> },
    MemcpyU8 { src: Vec<u8> },
    DotF32 { a: Vec<f32>, b: Vec<f32> },
    AabbBatch {
        min_x: Vec<f32>,
        min_y: Vec<f32>,
        min_z: Vec<f32>,
        max_x: Vec<f32>,
        max_y: Vec<f32>,
        max_z: Vec<f32>,
        query: [f32; 6],
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub return_value: u64,
    #[serde(default)]
    pub return_f32: Option<f32>,
    #[serde(default)]
    pub return_f32_bits: Option<u32>,
    #[serde(default)]
    pub output_bytes_hex: Option<String>,
    pub load_ns: u64,
    pub exec_ns: u64,
}

/// Load raw bytes into a W^X page and execute `call` directly in the current process.
///
/// # Safety
/// Caller must ensure `code` has been verified against a matching contract for `abi` and `call`,
/// or that this function is executing inside an isolated disposable worker subprocess.
pub unsafe fn execute_direct(
    code: &[u8],
    abi: Abi,
    call: &WorkerCall,
) -> Result<WorkerResponse, ExecError> {
    unsafe { execute_direct_aligned(code, abi, call, 1, None) }
}

/// Load raw bytes into W^X pages (with optional non-executable `.rodata` split) and execute `call`
/// using guarded buffers aligned to at least `min_align` (enforcing `RegionDecl::align_bytes` so
/// aligned streaming SIMD instructions such as `vmovntdq`/`vmovntps` never `#GP`).
///
/// # Safety
/// Same safety requirements as [`execute_direct`].
pub unsafe fn execute_direct_aligned(
    code: &[u8],
    abi: Abi,
    call: &WorkerCall,
    min_align: usize,
    rodata_offset: Option<usize>,
) -> Result<WorkerResponse, ExecError> {
    let t_load = Instant::now();
    let page = unsafe { WxCodePage::load_split(code, rodata_offset)? };
    let load_ns = t_load.elapsed().as_nanos() as u64;
    let eff_align = if min_align.is_power_of_two() && min_align <= crate::wx_mem::host_page_size() {
        min_align
    } else {
        1
    };

    match call {
        WorkerCall::Const0 => {
            let t0 = Instant::now();
            let ret = unsafe { call_0(page.code_ptr(), abi) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: None,
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::Scalar2 { a, b } => {
            let t0 = Instant::now();
            let ret = unsafe { call_2(page.code_ptr(), abi, *a, *b) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: None,
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::Scalar4 { a, b, c, d } => {
            let t0 = Instant::now();
            let ret = unsafe { call_4(page.code_ptr(), abi, *a, *b, *c, *d) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: None,
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::SumU32 { data } => {
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
            let guarded = GuardedBuffer::from_bytes(raw, eff_align.max(4), true)?;
            let ptr_arg = guarded.as_ptr() as u64;
            let len_arg = data.len() as u64;
            let t0 = Instant::now();
            let ret = unsafe { call_2(page.code_ptr(), abi, ptr_arg, len_arg) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: None,
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::MemcpyU8 { src } => {
            let src_buf = GuardedBuffer::from_bytes(src, eff_align, true)?;
            let zeros = vec![0u8; src.len()];
            let mut dst_buf = GuardedBuffer::from_bytes(&zeros, eff_align, false)?;
            let dst_arg = dst_buf.as_mut_ptr() as u64;
            let src_arg = src_buf.as_ptr() as u64;
            let len_arg = src.len() as u64;
            let t0 = Instant::now();
            let ret = unsafe { call_3(page.code_ptr(), abi, dst_arg, src_arg, len_arg) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            let out_hex = bytes_to_hex(dst_buf.as_slice());
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: Some(out_hex),
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::DotF32 { a, b } => {
            let len = a.len().min(b.len());
            let a_raw = unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, len * 4) };
            let b_raw = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, len * 4) };
            let a_buf = GuardedBuffer::from_bytes(a_raw, eff_align.max(4), true)?;
            let b_buf = GuardedBuffer::from_bytes(b_raw, eff_align.max(4), true)?;
            let t0 = Instant::now();
            let ret_f = unsafe {
                call_3_f32(
                    page.code_ptr(),
                    abi,
                    a_buf.as_ptr() as u64,
                    b_buf.as_ptr() as u64,
                    len as u64,
                )
            };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret_f.to_bits() as u64,
                return_f32: if ret_f.is_finite() { Some(ret_f) } else { None },
                return_f32_bits: Some(ret_f.to_bits()),
                output_bytes_hex: None,
                load_ns,
                exec_ns,
            })
        }
        WorkerCall::AabbBatch {
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
            query,
        } => {
            let len = min_x
                .len()
                .min(min_y.len())
                .min(min_z.len())
                .min(max_x.len())
                .min(max_y.len())
                .min(max_z.len());
            let f32_align = eff_align.max(4);
            let mk_f32 = |s: &[f32]| -> Result<GuardedBuffer, MemError> {
                let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, len * 4) };
                GuardedBuffer::from_bytes(raw, f32_align, true)
            };
            let g_min_x = mk_f32(&min_x[..len])?;
            let g_min_y = mk_f32(&min_y[..len])?;
            let g_min_z = mk_f32(&min_z[..len])?;
            let g_max_x = mk_f32(&max_x[..len])?;
            let g_max_y = mk_f32(&max_y[..len])?;
            let g_max_z = mk_f32(&max_z[..len])?;
            let mut g_hits = GuardedBuffer::from_bytes(&vec![0u8; len], eff_align, false)?;
            let ctx = AabbBatchCtx {
                min_x: g_min_x.as_ptr() as *const f32,
                min_y: g_min_y.as_ptr() as *const f32,
                min_z: g_min_z.as_ptr() as *const f32,
                max_x: g_max_x.as_ptr() as *const f32,
                max_y: g_max_y.as_ptr() as *const f32,
                max_z: g_max_z.as_ptr() as *const f32,
                out_hits: g_hits.as_mut_ptr(),
                len: len as u64,
                q_min_x: query[0],
                q_min_y: query[1],
                q_min_z: query[2],
                q_max_x: query[3],
                q_max_y: query[4],
                q_max_z: query[5],
            };
            let ctx_ptr = &ctx as *const AabbBatchCtx as u64;
            let t0 = Instant::now();
            let ret = unsafe { call_1(page.code_ptr(), abi, ctx_ptr) };
            let exec_ns = t0.elapsed().as_nanos() as u64;
            Ok(WorkerResponse {
                return_value: ret,
                return_f32: None,
                return_f32_bits: None,
                output_bytes_hex: Some(bytes_to_hex(g_hits.as_slice())),
                load_ns,
                exec_ns,
            })
        }
    }
}

pub unsafe fn call_0(code: *const u8, abi: Abi) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn() -> u64 = std::mem::transmute(code);
            f()
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn() -> u64 = std::mem::transmute(code);
            f()
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn() -> u64 = std::mem::transmute(code);
            f()
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi);
        panic!("call_0 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_1(code: *const u8, abi: Abi, a: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64) -> u64 = std::mem::transmute(code);
            f(a)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64) -> u64 = std::mem::transmute(code);
            f(a)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64) -> u64 = std::mem::transmute(code);
            f(a)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a);
        panic!("call_1 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_1_f32(code: *const u8, abi: Abi, a: u64) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64) -> f32 = std::mem::transmute(code);
            f(a)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64) -> f32 = std::mem::transmute(code);
            f(a)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64) -> f32 = std::mem::transmute(code);
            f(a)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a);
        panic!("call_1_f32 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_2(code: *const u8, abi: Abi, a: u64, b: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a, b);
        panic!("call_2 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_3(code: *const u8, abi: Abi, a: u64, b: u64, c: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a, b, c);
        panic!("call_3 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_3_f32(code: *const u8, abi: Abi, a: u64, b: u64, c: u64) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64, u64, u64) -> f32 = std::mem::transmute(code);
            f(a, b, c)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64, u64, u64) -> f32 = std::mem::transmute(code);
            f(a, b, c)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64, u64, u64) -> f32 = std::mem::transmute(code);
            f(a, b, c)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a, b, c);
        panic!("call_3_f32 is not supported on this CPU architecture")
    }
}

pub unsafe fn call_4(code: *const u8, abi: Abi, a: u64, b: u64, c: u64, d: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    match abi {
        Abi::Win64 => {
            let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c, d)
        }
        Abi::SysV64 => {
            let f: extern "sysv64" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c, d)
        }
        Abi::Aapcs64 => panic!("Aapcs64 kernel cannot be invoked on x86-64 host"),
    }
    #[cfg(target_arch = "aarch64")]
    match abi {
        Abi::Aapcs64 => {
            let f: extern "C" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(code);
            f(a, b, c, d)
        }
        other => panic!("{other:?} kernel cannot be invoked on aarch64 host"),
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (code, abi, a, b, c, d);
        panic!("call_4 is not supported on this CPU architecture")
    }
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const WORKER_MEMORY_LIMIT_BYTES: usize = 512 * 1024 * 1024;

    extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            class: u32,
            info: *const c_void,
            len: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub struct JobHandle(*mut c_void);

    impl JobHandle {
        pub fn attach_child(child: &Child) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if job.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
                    | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
                info.basic_limit_information.active_process_limit = 1;
                info.process_memory_limit = WORKER_MEMORY_LIMIT_BYTES;
                if SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                    &info as *const _ as *const c_void,
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                ) == 0
                {
                    CloseHandle(job);
                    return None;
                }
                if AssignProcessToJobObject(job, child.as_raw_handle()) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }

        pub fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.0, 1);
            }
        }
    }

    impl Drop for JobHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = TerminateJobObject(self.0, 1);
                let _ = CloseHandle(self.0);
            }
        }
    }
}

fn kill_child_tree(child: &mut Child, #[cfg(windows)] job: &Option<win_job::JobHandle>) {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        if pid > 0 {
            // SAFETY: Worker was spawned into its own process group (`process_group(0)`),
            // so signaling `-pid` terminates the worker and any grandchildren it spawned.
            unsafe {
                let _ = libc::kill(-pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    {
        if let Some(j) = job {
            j.terminate();
        }
    }
    let _ = child.kill();
}

struct ChildGuard {
    child: Child,
    #[cfg(windows)]
    job: Option<win_job::JobHandle>,
    reaped: bool,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if !self.reaped {
            #[cfg(windows)]
            kill_child_tree(&mut self.child, &self.job);
            #[cfg(not(windows))]
            kill_child_tree(&mut self.child);
            let _ = self.child.wait();
            self.reaped = true;
        } else {
            #[cfg(windows)]
            if let Some(ref j) = self.job {
                j.terminate();
            }
        }
    }
}

fn spawn_bounded_reader<R: Read + Send + 'static>(
    reader: R,
    max_bytes: usize,
) -> std::sync::mpsc::Receiver<(Vec<u8>, bool)> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut capped = reader.take(max_bytes as u64 + 1);
        let _ = capped.read_to_end(&mut buf);
        let overflowed = buf.len() > max_bytes;
        if overflowed {
            buf.truncate(max_bytes);
        }
        let _ = tx.send((buf, overflowed));
    });
    rx
}

pub fn execute_in_worker(
    worker_exe: &Path,
    req: &WorkerRequest,
    timeout: Duration,
) -> Result<WorkerResponse, ExecError> {
    // Serialize and enforce payload size limit BEFORE spawning a child process.
    let payload = serde_json::to_vec(req)?;
    if payload.len() > MAX_WORKER_INPUT_BYTES {
        return Err(ExecError::WorkerCrashed(format!(
            "worker request payload ({}B) exceeds MAX_WORKER_INPUT_BYTES ({MAX_WORKER_INPUT_BYTES}B)",
            payload.len()
        )));
    }

    let mut cmd = Command::new(worker_exe);
    cmd.arg("_worker")
        .env_clear()
        .env(WORKER_INTERNAL_ENV, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        if let Ok(sr) = std::env::var("SYSTEMROOT") {
            cmd.env("SYSTEMROOT", sr);
        }
    }

    let start = Instant::now();
    let child = cmd.spawn()?;
    #[cfg(windows)]
    let job = win_job::JobHandle::attach_child(&child);
    let mut guard = ChildGuard {
        child,
        #[cfg(windows)]
        job,
        reaped: false,
    };
    #[cfg(windows)]
    if guard.job.is_none() {
        return Err(ExecError::WorkerCrashed(
            "failed to attach Windows Job Object sandbox limits to worker subprocess".into(),
        ));
    }

    // Drain stdout/stderr and feed stdin concurrently so the timeout covers stdin writes
    // and OS pipe buffers cannot deadlock.
    let stdout_pipe = guard
        .child
        .stdout
        .take()
        .ok_or_else(|| std::io::Error::other("missing worker stdout pipe"))?;
    let stderr_pipe = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| std::io::Error::other("missing worker stderr pipe"))?;
    let mut stdin_pipe = guard
        .child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("missing worker stdin pipe"))?;

    let stdout_rx = spawn_bounded_reader(stdout_pipe, MAX_WORKER_OUTPUT_BYTES);
    let stderr_rx = spawn_bounded_reader(stderr_pipe, 1024 * 1024);
    let _stdin_thread = std::thread::spawn(move || -> std::io::Result<()> {
        if let Err(e) = stdin_pipe.write_all(&payload) {
            if e.kind() != std::io::ErrorKind::BrokenPipe {
                return Err(e);
            }
        }
        Ok(())
    });

    let status = loop {
        if let Some(st) = guard.child.try_wait()? {
            guard.reaped = true;
            break st;
        }
        if start.elapsed() > timeout {
            #[cfg(windows)]
            kill_child_tree(&mut guard.child, &guard.job);
            #[cfg(not(windows))]
            kill_child_tree(&mut guard.child);
            let _ = guard.child.wait();
            guard.reaped = true;
            return Err(ExecError::Timeout(timeout));
        }
        std::thread::sleep(Duration::from_millis(2));
    };

    // Terminate any surviving grandchildren in the worker's dedicated Job Object (Windows) or
    // process group (Unix) before draining pipes, even after a normal leader exit.
    #[cfg(windows)]
    if let Some(ref j) = guard.job {
        j.terminate();
    }
    #[cfg(unix)]
    {
        let pgid = guard.child.id() as libc::pid_t;
        if pgid > 0 {
            unsafe {
                let _ = libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }

    // Enforce bounded wall-clock wait on pipe readers so a grandchild inheriting stdout/stderr
    // cannot hang the parent forever after the direct child exits!
    let drain_budget = timeout
        .saturating_sub(start.elapsed())
        .max(Duration::from_millis(250))
        .min(Duration::from_secs(2));
    let (stdout_bytes, stdout_overflow) = match stdout_rx.recv_timeout(drain_budget) {
        Ok(pair) => pair,
        Err(_) => return Err(ExecError::Timeout(timeout)),
    };
    let (stderr_bytes, _) = stderr_rx
        .recv_timeout(Duration::from_millis(250))
        .unwrap_or_else(|_| (Vec::new(), false));

    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        #[cfg(unix)]
        let detail = {
            use std::os::unix::process::ExitStatusExt;
            if let Some(sig) = status.signal() {
                format!("signal {sig}")
            } else {
                format!("exit status {:?}", status.code())
            }
        };
        #[cfg(not(unix))]
        let detail = format!("exit status {:?}", status.code());
        return Err(ExecError::WorkerCrashed(format!(
            "{detail}: {}",
            stderr.trim()
        )));
    }
    if stdout_overflow {
        return Err(ExecError::WorkerCrashed(format!(
            "worker stdout exceeded MAX_WORKER_OUTPUT_BYTES ({MAX_WORKER_OUTPUT_BYTES}B)"
        )));
    }
    let stdout_str = std::str::from_utf8(&stdout_bytes).map_err(|e| {
        ExecError::WorkerCrashed(format!("worker stdout was not valid UTF-8: {e}"))
    })?;
    let json_slice = stdout_str
        .lines()
        .rev()
        .find_map(|line| line.strip_prefix(WORKER_IPC_SENTINEL))
        .ok_or_else(|| {
            ExecError::WorkerCrashed(
                "worker stdout missing framed WORKER_IPC_SENTINEL response line".into(),
            )
        })?;
    let mut resp: WorkerResponse = serde_json::from_str(json_slice)?;
    if resp.return_f32.is_none() {
        if let Some(bits) = resp.return_f32_bits {
            resp.return_f32 = Some(f32::from_bits(bits));
        }
    }
    Ok(resp)
}

/// # Safety
/// `page` must contain verified native machine code matching `abi` and a 0-arg `() -> u64` signature.
pub unsafe fn bench_const0(page: &WxCodePage, abi: Abi, reps: usize) -> f64 {
    let reps = reps.max(1);
    let ptr = page.code_ptr();
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe { call_0(ptr, abi) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    t0.elapsed().as_nanos() as f64 / reps as f64
}

/// # Safety
/// `page` must contain verified native machine code matching `abi` and a `(u64, u64) -> u64` signature.
pub unsafe fn bench_scalar2(page: &WxCodePage, abi: Abi, reps: usize) -> f64 {
    let reps = reps.max(1);
    let ptr = page.code_ptr();
    let t0 = Instant::now();
    let mut sink = 0u64;
    for i in 0..reps as u64 {
        let r = unsafe { call_2(ptr, abi, std::hint::black_box(i), std::hint::black_box(42)) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    t0.elapsed().as_nanos() as f64 / reps as f64
}

/// # Safety
/// `page` must be verified for `(const u32*, u64) -> u64`, and `guarded` must hold >= `len` `u32`s.
pub unsafe fn bench_sum_u32(
    page: &WxCodePage,
    abi: Abi,
    guarded: &GuardedBuffer,
    len: usize,
    reps: usize,
) -> (u64, f64) {
    let reps = reps.max(1);
    let code_ptr = page.code_ptr();
    let ptr_arg = guarded.as_ptr() as u64;
    let len_arg = len as u64;
    let warm = unsafe { call_2(code_ptr, abi, ptr_arg, len_arg) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe {
            call_2(
                code_ptr,
                abi,
                std::hint::black_box(ptr_arg),
                std::hint::black_box(len_arg),
            )
        };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps as f64)
}

/// # Safety
/// `page` must be verified for `(u8*, const u8*, u64) -> u64`, and buffers must hold >= `len` bytes.
pub unsafe fn bench_memcpy_u8(
    page: &WxCodePage,
    abi: Abi,
    dst: &mut GuardedBuffer,
    src: &GuardedBuffer,
    len: usize,
    reps: usize,
) -> (u64, f64) {
    let reps = reps.max(1);
    let code_ptr = page.code_ptr();
    let dst_arg = dst.as_mut_ptr() as u64;
    let src_arg = src.as_ptr() as u64;
    let len_arg = len as u64;
    let warm = unsafe { call_3(code_ptr, abi, dst_arg, src_arg, len_arg) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe {
            call_3(
                code_ptr,
                abi,
                std::hint::black_box(dst_arg),
                std::hint::black_box(src_arg),
                std::hint::black_box(len_arg),
            )
        };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps as f64)
}

/// # Safety
/// `page` must be verified for `(const f32*, const f32*, u64) -> f32`, and `a`/`b` must hold >= `len` `f32`s.
pub unsafe fn bench_dot_f32(
    page: &WxCodePage,
    abi: Abi,
    a: &GuardedBuffer,
    b: &GuardedBuffer,
    len: usize,
    reps: usize,
) -> (f32, f64) {
    let code_ptr = page.code_ptr();
    let a_arg = a.as_ptr() as u64;
    let b_arg = b.as_ptr() as u64;
    let len_arg = len as u64;
    let warm = unsafe { call_3_f32(code_ptr, abi, a_arg, b_arg, len_arg) };
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..reps {
        let r = unsafe {
            call_3_f32(
                code_ptr,
                abi,
                std::hint::black_box(a_arg),
                std::hint::black_box(b_arg),
                std::hint::black_box(len_arg),
            )
        };
        sink += r;
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `AabbBatchCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn bench_aabb_batch(
    page: &WxCodePage,
    abi: Abi,
    ctx: &AabbBatchCtx,
    reps: usize,
) -> (u64, f64) {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const AabbBatchCtx as u64;
    let warm = unsafe { call_1(code_ptr, abi, ctx_ptr) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe { call_1(code_ptr, abi, std::hint::black_box(ctx_ptr)) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `FusedStepAabbCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn run_fused_step_aabb_once(page: &WxCodePage, abi: Abi, ctx: &FusedStepAabbCtx) -> u64 {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const FusedStepAabbCtx as u64;
    unsafe { call_1(code_ptr, abi, ctx_ptr) }
}

/// # Safety
/// `page` must be verified for `FusedStepAabbCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn bench_fused_step_aabb(
    page: &WxCodePage,
    abi: Abi,
    ctx: &FusedStepAabbCtx,
    reps: usize,
) -> (u64, f64) {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const FusedStepAabbCtx as u64;
    let warm = unsafe { call_1(code_ptr, abi, ctx_ptr) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe { call_1(code_ptr, abi, std::hint::black_box(ctx_ptr)) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `AabbCompactCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn run_aabb_compact_once(page: &WxCodePage, abi: Abi, ctx: &AabbCompactCtx) -> u64 {
    unsafe { call_1(page.code_ptr(), abi, ctx as *const AabbCompactCtx as u64) }
}

/// # Safety
/// `page` must be verified for `AabbCompactCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn bench_aabb_compact(
    page: &WxCodePage,
    abi: Abi,
    ctx: &AabbCompactCtx,
    reps: usize,
) -> (u64, f64) {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const AabbCompactCtx as u64;
    let warm = unsafe { call_1(code_ptr, abi, ctx_ptr) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe { call_1(code_ptr, abi, std::hint::black_box(ctx_ptr)) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `GatherMaskCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn run_gather_mask_once(page: &WxCodePage, abi: Abi, ctx: &GatherMaskCtx) -> f32 {
    unsafe { call_1_f32(page.code_ptr(), abi, ctx as *const GatherMaskCtx as u64) }
}

/// # Safety
/// `page` must be verified for `GatherMaskCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn bench_gather_mask(
    page: &WxCodePage,
    abi: Abi,
    ctx: &GatherMaskCtx,
    reps: usize,
) -> (f32, f64) {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const GatherMaskCtx as u64;
    let warm = unsafe { call_1_f32(code_ptr, abi, ctx_ptr) };
    let t0 = Instant::now();
    let mut sink = 0.0f32;
    for _ in 0..reps {
        let r = unsafe { call_1_f32(code_ptr, abi, std::hint::black_box(ctx_ptr)) };
        sink += r;
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `ClothWaterCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn run_cloth_water_once(page: &WxCodePage, abi: Abi, ctx: &ClothWaterCtx) -> u64 {
    unsafe { call_1(page.code_ptr(), abi, ctx as *const ClothWaterCtx as u64) }
}

/// # Safety
/// `page` must be verified for `ClothWaterCtx` under `abi`, and all raw pointers in `ctx` must satisfy its contract.
pub unsafe fn bench_cloth_water(
    page: &WxCodePage,
    abi: Abi,
    ctx: &ClothWaterCtx,
    reps: usize,
) -> (u64, f64) {
    let code_ptr = page.code_ptr();
    let ctx_ptr = ctx as *const ClothWaterCtx as u64;
    let warm = unsafe { call_1(code_ptr, abi, ctx_ptr) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe { call_1(code_ptr, abi, std::hint::black_box(ctx_ptr)) };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

/// # Safety
/// `page` must be verified for `(u8*, const u8*, u64) -> u64`, and `dst`/`src` must be valid,
/// non-overlapping, appropriately aligned regions of at least `len` bytes.
pub unsafe fn bench_memcpy_raw(
    page: &WxCodePage,
    abi: Abi,
    dst: *mut u8,
    src: *const u8,
    len: usize,
    reps: usize,
) -> (u64, f64) {
    let code_ptr = page.code_ptr();
    let dst_arg = dst as u64;
    let src_arg = src as u64;
    let len_arg = len as u64;
    let warm = unsafe { call_3(code_ptr, abi, dst_arg, src_arg, len_arg) };
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..reps {
        let r = unsafe {
            call_3(
                code_ptr,
                abi,
                std::hint::black_box(dst_arg),
                std::hint::black_box(src_arg),
                std::hint::black_box(len_arg),
            )
        };
        sink = sink.wrapping_add(r);
    }
    std::hint::black_box(sink);
    (warm, t0.elapsed().as_nanos() as f64 / reps.max(1) as f64)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn b10_and_b20_execute_direct_aligned_64b_and_zero_reps_bench() {
        // B10: kernel returns (ptr & 63) for arg0 (rcx on Win64, rdi on SysV64) so we can assert
        // `execute_direct_aligned(..., min_align=64)` delivers a strictly 64-byte aligned buffer!
        #[cfg(windows)]
        let (abi, code): (Abi, &[u8]) = (
            Abi::Win64,
            &[
                0x48, 0x89, 0xC8, // mov rax, rcx
                0x48, 0x83, 0xE0, 0x3F, // and rax, 63
                0xC3, // ret
            ],
        );
        #[cfg(not(windows))]
        let (abi, code): (Abi, &[u8]) = (
            Abi::SysV64,
            &[
                0x48, 0x89, 0xF8, // mov rax, rdi
                0x48, 0x83, 0xE0, 0x3F, // and rax, 63
                0xC3, // ret
            ],
        );

        // Even with odd-length payload (e.g. 17 u32s = 68 bytes), min_align=64 MUST align pointer!
        let call = WorkerCall::SumU32 {
            data: vec![1u32; 17],
        };
        let resp = unsafe { execute_direct_aligned(code, abi, &call, 64, None) }.expect("execute_direct_aligned");
        assert_eq!(resp.return_value, 0, "B10: buffer pointer was NOT 64-byte aligned!");

        // B20: reps == 0 MUST NOT divide by zero / return NaN or Inf!
        let ret0 = [0x31u8, 0xC0, 0xC3]; // xor eax, eax; ret
        let page = unsafe { WxCodePage::load(&ret0) }.unwrap();
        let ns = unsafe { bench_const0(&page, abi, 0) };
        assert!(ns.is_finite() && ns >= 0.0, "B20: bench_const0(reps=0) returned {ns}");
    }
}
