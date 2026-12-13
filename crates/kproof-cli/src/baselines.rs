use std::hint::black_box;

// Fair 3-tier Rust baselines compiled under the exact same release build:
//  - Portable (default x86-64 SSE2 — what standard distributed binaries ship)
//  - LLVM AVX2+FMA (`#[target_feature(enable = "avx2,fma,popcnt")]`)
//  - LLVM AVX-512  (`#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,fma,popcnt")]`)

#[inline(never)]
pub fn ref_const_42() -> u64 {
    black_box(42)
}

#[inline(never)]
pub fn ref_add_i64(a: u64, b: u64) -> u64 {
    black_box(a).wrapping_add(black_box(b))
}

#[inline(never)]
pub fn ref_memcpy_u8(dst: &mut [u8], src: &[u8]) -> u64 {
    dst.copy_from_slice(src);
    black_box(src.len() as u64)
}

// --- sum_u32 (3 tiers) ---

#[inline(never)]
pub fn ref_sum_u32(slice: &[u32]) -> u64 {
    let mut acc = 0u64;
    for &x in slice {
        acc = acc.wrapping_add(x as u64);
    }
    black_box(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
pub unsafe fn ref_sum_u32_avx2(slice: &[u32]) -> u64 {
    let mut acc = 0u64;
    for &x in slice {
        acc = acc.wrapping_add(x as u64);
    }
    black_box(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
pub unsafe fn ref_sum_u32_avx512(slice: &[u32]) -> u64 {
    let mut acc = 0u64;
    for &x in slice {
        acc = acc.wrapping_add(x as u64);
    }
    black_box(acc)
}

// --- dot_f32 (3 tiers — standard idiomatic Rust) ---

#[inline(never)]
pub fn ref_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    black_box(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
pub unsafe fn ref_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    // 8-way manually chunked safe Rust so LLVM CAN emit AVX2 FMA for a fair compiler ceiling check!
    let mut acc = [0.0f32; 8];
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        for lane in 0..8 {
            acc[lane] = ca[lane].mul_add(cb[lane], acc[lane]);
        }
    }
    let mut total = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total = x.mul_add(y, total);
    }
    black_box(total)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline(never)]
pub unsafe fn ref_dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    // 16-way manually chunked safe Rust so LLVM CAN emit AVX-512 FMA!
    let mut acc = [0.0f32; 16];
    let chunks_a = a.chunks_exact(16);
    let chunks_b = b.chunks_exact(16);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        for lane in 0..16 {
            acc[lane] = ca[lane].mul_add(cb[lane], acc[lane]);
        }
    }
    let mut total = 0.0f32;
    for v in acc {
        total += v;
    }
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        total = x.mul_add(y, total);
    }
    black_box(total)
}

// --- 3D SoA AABB Overlap Batch (3 tiers) ---

#[inline(always)]
fn aabb_overlap_body(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    let n = min_x
        .len()
        .min(min_y.len())
        .min(min_z.len())
        .min(max_x.len())
        .min(max_y.len())
        .min(max_z.len())
        .min(out_hits.len());
    let [q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z] = q;
    let mut hits = 0u64;
    for i in 0..n {
        let hit = (min_x[i] <= q_max_x)
            & (q_min_x <= max_x[i])
            & (min_y[i] <= q_max_y)
            & (q_min_y <= max_y[i])
            & (min_z[i] <= q_max_z)
            & (q_min_z <= max_z[i]);
        let b = hit as u8;
        out_hits[i] = b;
        hits += b as u64;
    }
    black_box(hits)
}

#[inline(never)]
pub fn ref_aabb_overlap(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    aabb_overlap_body(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
#[inline(never)]
pub unsafe fn ref_aabb_overlap_avx2(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    aabb_overlap_body(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,fma,popcnt")]
#[inline(never)]
pub unsafe fn ref_aabb_overlap_avx512(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    aabb_overlap_body(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

// --- Runtime-checked safe wrappers for `#[forbid(unsafe_code)]` callers ---

pub fn safe_ref_sum_u32_avx2(slice: &[u32]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { ref_sum_u32_avx2(slice) };
    }
    ref_sum_u32(slice)
}

pub fn safe_ref_sum_u32_avx512(slice: &[u32]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        return unsafe { ref_sum_u32_avx512(slice) };
    }
    ref_sum_u32(slice)
}

pub fn safe_ref_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { ref_dot_f32_avx2(a, b) };
    }
    ref_dot_f32(a, b)
}

pub fn safe_ref_dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
        return unsafe { ref_dot_f32_avx512(a, b) };
    }
    ref_dot_f32(a, b)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_aabb_overlap_avx2(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_aabb_overlap_avx2(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
        };
    }
    ref_aabb_overlap(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_aabb_overlap_avx512(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    out_hits: &mut [u8],
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_aabb_overlap_avx512(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
        };
    }
    ref_aabb_overlap(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

// --- 2-Pass Modular Rust Baseline for Kernel Fusion Benchmark (Step Positions + AABB Overlap) ---

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_aabb_body(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    dt: f32,
) {
    let n = min_x
        .len()
        .min(min_y.len())
        .min(min_z.len())
        .min(max_x.len())
        .min(max_y.len())
        .min(max_z.len())
        .min(vx.len())
        .min(vy.len())
        .min(vz.len());
    for i in 0..n {
        let dx = vx[i] * dt;
        let dy = vy[i] * dt;
        let dz = vz[i] * dt;
        min_x[i] += dx;
        max_x[i] += dx;
        min_y[i] += dy;
        max_y[i] += dy;
        min_z[i] += dz;
        max_z[i] += dz;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn ref_step_aabb_portable(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    dt: f32,
) {
    step_aabb_body(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_step_aabb_avx2(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    dt: f32,
) {
    step_aabb_body(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_step_aabb_avx512(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    dt: f32,
) {
    step_aabb_body(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
}

/// Idiomatic modular 2-pass Rust tick (Pass 1: integrate positions, Pass 2: AABB overlap check).
#[allow(clippy::too_many_arguments)]
pub fn ref_two_pass_step_and_aabb_portable(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    out_hits: &mut [u8],
    dt: f32,
    q: [f32; 6],
) -> u64 {
    ref_step_aabb_portable(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
    ref_aabb_overlap(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_two_pass_step_and_aabb_avx2(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    out_hits: &mut [u8],
    dt: f32,
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        unsafe {
            ref_step_aabb_avx2(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
            return ref_aabb_overlap_avx2(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q);
        }
    }
    ref_two_pass_step_and_aabb_portable(
        min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, out_hits, dt, q,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_two_pass_step_and_aabb_avx512(
    min_x: &mut [f32],
    min_y: &mut [f32],
    min_z: &mut [f32],
    max_x: &mut [f32],
    max_y: &mut [f32],
    max_z: &mut [f32],
    vx: &[f32],
    vy: &[f32],
    vz: &[f32],
    out_hits: &mut [u8],
    dt: f32,
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        unsafe {
            ref_step_aabb_avx512(min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, dt);
            return ref_aabb_overlap_avx512(min_x, min_y, min_z, max_x, max_y, max_z, out_hits, q);
        }
    }
    ref_two_pass_step_and_aabb_portable(
        min_x, min_y, min_z, max_x, max_y, max_z, vx, vy, vz, out_hits, dt, q,
    )
}

// --- Phase 4 Baselines: 3D AABB Stream Compaction (dense matching entity IDs) ---

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn aabb_compact_body(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    let n = min_x
        .len()
        .min(min_y.len())
        .min(min_z.len())
        .min(max_x.len())
        .min(max_y.len())
        .min(max_z.len())
        .min(entity_ids.len())
        .min(out_ids.len());
    let [q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z] = q;
    let mut count = 0usize;
    for i in 0..n {
        if (min_x[i] <= q_max_x)
            & (q_min_x <= max_x[i])
            & (min_y[i] <= q_max_y)
            & (q_min_y <= max_y[i])
            & (min_z[i] <= q_max_z)
            & (q_min_z <= max_z[i])
        {
            out_ids[count] = entity_ids[i];
            count += 1;
        }
    }
    black_box(count as u64)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn ref_aabb_compact(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    aabb_compact_body(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_aabb_compact_avx2(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    aabb_compact_body(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,fma,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_aabb_compact_avx512(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    aabb_compact_body(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_aabb_compact_avx2(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_aabb_compact_avx2(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
        };
    }
    ref_aabb_compact(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_aabb_compact_avx512(
    min_x: &[f32],
    min_y: &[f32],
    min_z: &[f32],
    max_x: &[f32],
    max_y: &[f32],
    max_z: &[f32],
    entity_ids: &[u32],
    out_ids: &mut [u32],
    q: [f32; 6],
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_aabb_compact_avx512(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
        };
    }
    ref_aabb_compact(min_x, min_y, min_z, max_x, max_y, max_z, entity_ids, out_ids, q)
}

// --- Phase 4 Baselines: Masked Indirect Gather Sum (Spatial Hash / Sparse-Set Lookup) ---

#[inline(always)]
fn gather_mask_body(indices: &[u32], table: &[f32]) -> f32 {
    if table.is_empty() {
        return 0.0;
    }
    let mask = table.len() - 1;
    let mut acc = 0.0f32;
    for &raw_idx in indices {
        let idx = (raw_idx as usize) & mask;
        acc += table[idx];
    }
    black_box(acc)
}

#[inline(never)]
pub fn ref_gather_mask(indices: &[u32], table: &[f32]) -> f32 {
    gather_mask_body(indices, table)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
pub unsafe fn ref_gather_mask_avx2(indices: &[u32], table: &[f32]) -> f32 {
    gather_mask_body(indices, table)
}

pub fn safe_ref_gather_mask_avx2(indices: &[u32], table: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { ref_gather_mask_avx2(indices, table) };
    }
    ref_gather_mask(indices, table)
}

// --- Phase 4 Baselines: 3-Pass Modular Cloth + Water Surface Interaction + Splash Compaction ---

#[inline(always)]
fn cloth_step_gravity_body(pos_y: &mut [f32], vel_y: &mut [f32], gravity_dt: f32, dt: f32) {
    let n = pos_y.len().min(vel_y.len());
    for i in 0..n {
        let v = vel_y[i] + gravity_dt;
        vel_y[i] = v;
        pos_y[i] += v * dt;
    }
}

#[inline(always)]
fn cloth_water_buoyancy_clamp_body(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    buoyancy_dt: f32,
    drag_k: f32,
) {
    let n = pos_y
        .len()
        .min(vel_y.len())
        .min(water_h.len())
        .min(terrain_h.len());
    for i in 0..n {
        let sub = (water_h[i] - pos_y[i]).max(0.0).min(1.0);
        let v = vel_y[i];
        vel_y[i] = v + sub * buoyancy_dt - (sub * drag_k) * v;
        pos_y[i] = pos_y[i].max(terrain_h[i]);
    }
}

#[inline(always)]
fn cloth_splash_collect_body(
    pos_y: &[f32],
    water_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    splash_thresh: f32,
) -> u64 {
    let n = pos_y
        .len()
        .min(water_h.len())
        .min(vert_ids.len())
        .min(out_splash_ids.len());
    let mut cnt = 0usize;
    for i in 0..n {
        let sub = (water_h[i] - pos_y[i]).max(0.0).min(1.0);
        if sub > splash_thresh {
            out_splash_ids[cnt] = vert_ids[i];
            cnt += 1;
        }
    }
    black_box(cnt as u64)
}

/// Exact single-pass functional reference (matches bit-level evaluation order of fused physics kernel:
/// splash mask evaluated from pre-clamp submersion `sub = clamp(water_h - pos_y_stepped, 0, 1)`).
#[allow(clippy::too_many_arguments)]
pub fn ref_cloth_water_exact(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    let n = pos_y
        .len()
        .min(vel_y.len())
        .min(water_h.len())
        .min(terrain_h.len())
        .min(vert_ids.len())
        .min(out_splash_ids.len());
    let mut cnt = 0usize;
    for i in 0..n {
        let v0 = vel_y[i] + gravity_dt;
        let p0 = v0.mul_add(dt, pos_y[i]);
        let sub = (water_h[i] - p0).max(0.0).min(1.0);
        let one_minus_drag = 1.0 - sub * drag_k;
        let v1 = sub.mul_add(buoyancy_dt, v0 * one_minus_drag);
        vel_y[i] = v1;
        pos_y[i] = p0.max(terrain_h[i]);
        if sub > splash_thresh {
            out_splash_ids[cnt] = vert_ids[i];
            cnt += 1;
        }
    }
    black_box(cnt as u64)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn ref_three_pass_cloth_water_portable(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    cloth_step_gravity_body(pos_y, vel_y, gravity_dt, dt);
    cloth_water_buoyancy_clamp_body(pos_y, vel_y, water_h, terrain_h, buoyancy_dt, drag_k);
    cloth_splash_collect_body(pos_y, water_h, vert_ids, out_splash_ids, splash_thresh)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_three_pass_cloth_water_avx2(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    cloth_step_gravity_body(pos_y, vel_y, gravity_dt, dt);
    cloth_water_buoyancy_clamp_body(pos_y, vel_y, water_h, terrain_h, buoyancy_dt, drag_k);
    cloth_splash_collect_body(pos_y, water_h, vert_ids, out_splash_ids, splash_thresh)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,fma,popcnt")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ref_three_pass_cloth_water_avx512(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    cloth_step_gravity_body(pos_y, vel_y, gravity_dt, dt);
    cloth_water_buoyancy_clamp_body(pos_y, vel_y, water_h, terrain_h, buoyancy_dt, drag_k);
    cloth_splash_collect_body(pos_y, water_h, vert_ids, out_splash_ids, splash_thresh)
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_three_pass_cloth_water_avx2(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_three_pass_cloth_water_avx2(
                pos_y,
                vel_y,
                water_h,
                terrain_h,
                vert_ids,
                out_splash_ids,
                gravity_dt,
                dt,
                buoyancy_dt,
                drag_k,
                splash_thresh,
            )
        };
    }
    ref_three_pass_cloth_water_portable(
        pos_y,
        vel_y,
        water_h,
        terrain_h,
        vert_ids,
        out_splash_ids,
        gravity_dt,
        dt,
        buoyancy_dt,
        drag_k,
        splash_thresh,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn safe_ref_three_pass_cloth_water_avx512(
    pos_y: &mut [f32],
    vel_y: &mut [f32],
    water_h: &[f32],
    terrain_h: &[f32],
    vert_ids: &[u32],
    out_splash_ids: &mut [u32],
    gravity_dt: f32,
    dt: f32,
    buoyancy_dt: f32,
    drag_k: f32,
    splash_thresh: f32,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
    {
        return unsafe {
            ref_three_pass_cloth_water_avx512(
                pos_y,
                vel_y,
                water_h,
                terrain_h,
                vert_ids,
                out_splash_ids,
                gravity_dt,
                dt,
                buoyancy_dt,
                drag_k,
                splash_thresh,
            )
        };
    }
    ref_three_pass_cloth_water_portable(
        pos_y,
        vel_y,
        water_h,
        terrain_h,
        vert_ids,
        out_splash_ids,
        gravity_dt,
        dt,
        buoyancy_dt,
        drag_k,
        splash_thresh,
    )
}
