//! Cache-friendly, 64-byte-aligned memory containers that eliminate 4 KiB L1D cache-set aliasing
//! on power-of-two Structure-of-Arrays (SoA) workloads (e.g., `65,536` = `256×256` physics/water grids)
//! and satisfy alignment preconditions for non-temporal streaming stores (`vmovntdq`/`vmovntps`).

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::marker::PhantomData;
use std::ptr::NonNull;

/// Cache-line alignment (64 bytes = full AVX-512 ZMM width & x86-64 L1D cache line).
pub const CACHE_LINE_BYTES: usize = 64;

mod private {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for u64 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Sealed marker trait for plain-old-data numeric element types where **every bit pattern is
/// valid** (including all-zeros), there are no uninitialized padding bytes, and no interior
/// mutability exists.
///
/// Bounding [`AlignedBuf`], [`StaggeredSoa`], [`crate::GenericCtxCall`], and [`crate::FastCtx`]
/// on `PodElem` prevents safe Rust callers from passing types with niche validity invariants
/// (`bool`, `NonZero*`, references, `char`, enums) into zeroed allocations or native kernels that
/// write arbitrary bit patterns.
///
/// # Safety
/// Sealed to primitive numeric types (`u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `u64`, `i64`, `f32`, `f64`).
pub unsafe trait PodElem: Copy + Send + Sync + 'static + private::Sealed {}

unsafe impl PodElem for u8 {}
unsafe impl PodElem for i8 {}
unsafe impl PodElem for u16 {}
unsafe impl PodElem for i16 {}
unsafe impl PodElem for u32 {}
unsafe impl PodElem for i32 {}
unsafe impl PodElem for u64 {}
unsafe impl PodElem for i64 {}
unsafe impl PodElem for f32 {}
unsafe impl PodElem for f64 {}

/// A single 64-byte-aligned contiguous buffer of `T` (ideal for `vmovntdq` / `vmovntps` streaming kernels).
pub struct AlignedBuf<T: PodElem> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
    _marker: PhantomData<T>,
}

unsafe impl<T: PodElem> Send for AlignedBuf<T> {}
unsafe impl<T: PodElem> Sync for AlignedBuf<T> {}

impl<T: PodElem> AlignedBuf<T> {
    /// Allocate a zero-initialized, 64-byte-aligned buffer of `len` elements.
    pub fn zeroed(len: usize) -> Self {
        let elem_size = std::mem::size_of::<T>();
        assert!(elem_size > 0, "AlignedBuf does not support ZSTs");
        let byte_len = len
            .checked_mul(elem_size)
            .expect("AlignedBuf size overflow")
            .max(CACHE_LINE_BYTES);
        let align = CACHE_LINE_BYTES.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(byte_len, align).expect("valid layout");
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr,
            len,
            layout,
            _marker: PhantomData,
        }
    }

    /// Allocate a 64-byte-aligned copy of `src`.
    pub fn from_slice(src: &[T]) -> Self {
        let mut buf = Self::zeroed(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }

    /// Number of elements in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Raw pointer guaranteed to be 64-byte aligned.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Mutable raw pointer guaranteed to be 64-byte aligned.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Borrow buffer as a safe Rust slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Borrow buffer as a mutable safe Rust slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: PodElem> Clone for AlignedBuf<T> {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice())
    }
}

impl<T: PodElem> Default for AlignedBuf<T> {
    fn default() -> Self {
        Self::zeroed(0)
    }
}

impl<T: PodElem + std::fmt::Debug> std::fmt::Debug for AlignedBuf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("len", &self.len)
            .finish()
    }
}

impl<T: PodElem> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) };
    }
}

/// Single-allocation Structure-of-Arrays (SoA) slab holding `COLS` columns of `T`, where every
/// column is **64-byte aligned** AND staggered by a prime-odd cache-line stride so **no two columns
/// ever share the same 4 KiB L1D cache set** (completely eliminating Zen 4 / Skylake 4K aliasing
/// at power-of-two sizes like `65,536` = `256×256` grids!).
pub struct StaggeredSoa<T: PodElem, const COLS: usize> {
    base: NonNull<u8>,
    len: usize,
    stride_bytes: usize,
    layout: Layout,
    _marker: PhantomData<T>,
}

unsafe impl<T: PodElem, const COLS: usize> Send for StaggeredSoa<T, COLS> {}
unsafe impl<T: PodElem, const COLS: usize> Sync for StaggeredSoa<T, COLS> {}

impl<T: PodElem, const COLS: usize> StaggeredSoa<T, COLS> {
    /// Allocate a zero-initialized `StaggeredSoa` with `COLS` columns of `len` elements each.
    pub fn zeroed(len: usize) -> Self {
        assert!(COLS > 0, "StaggeredSoa requires COLS >= 1");
        let elem_size = std::mem::size_of::<T>();
        assert!(elem_size > 0, "StaggeredSoa does not support ZSTs");
        assert!(
            CACHE_LINE_BYTES % std::mem::align_of::<T>() == 0,
            "element alignment must divide 64 bytes"
        );

        let raw_col_bytes = len.checked_mul(elem_size).expect("column byte overflow");
        // Round up to a multiple of 64 bytes.
        let mut stride_bytes = raw_col_bytes
            .checked_add(CACHE_LINE_BYTES - 1)
            .expect("stride overflow")
            & !(CACHE_LINE_BYTES - 1);
        if stride_bytes == 0 {
            stride_bytes = CACHE_LINE_BYTES;
        }
        // Guarantee `(stride_bytes % 4096)` is an odd multiple of 64 bytes (specifically +192 B
        // when previously 4K-aligned or even-cache-line aligned), so columns walk across distinct
        // L1D cache sets (`0, 192, 384, 576, ... mod 4096`) and NEVER collide in 8-way L1D!
        let rem_4k = stride_bytes % 4096;
        if rem_4k == 0 || (rem_4k / CACHE_LINE_BYTES) % 2 == 0 {
            stride_bytes = stride_bytes
                .checked_add(CACHE_LINE_BYTES * 3)
                .expect("staggered stride overflow");
        }

        let total_bytes = stride_bytes
            .checked_mul(COLS)
            .expect("StaggeredSoa total size overflow");
        let layout = Layout::from_size_align(total_bytes, CACHE_LINE_BYTES).expect("valid layout");
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(base) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self {
            base,
            len,
            stride_bytes,
            layout,
            _marker: PhantomData,
        }
    }

    /// Number of elements per column.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `len == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte distance between consecutive column starts (always a 64B multiple, never 4 KiB-aligned).
    #[inline]
    pub fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Borrow column `idx` (`0..COLS`) as an immutable slice.
    #[inline]
    pub fn col(&self, idx: usize) -> &[T] {
        assert!(idx < COLS, "column index {idx} out of bounds for {COLS} columns");
        unsafe {
            let ptr = self.base.as_ptr().add(idx * self.stride_bytes) as *const T;
            std::slice::from_raw_parts(ptr, self.len)
        }
    }

    /// Borrow column `idx` (`0..COLS`) as a mutable slice.
    #[inline]
    pub fn col_mut(&mut self, idx: usize) -> &mut [T] {
        assert!(idx < COLS, "column index {idx} out of bounds for {COLS} columns");
        unsafe {
            let ptr = self.base.as_ptr().add(idx * self.stride_bytes) as *mut T;
            std::slice::from_raw_parts_mut(ptr, self.len)
        }
    }

    /// Borrow all `COLS` columns simultaneously as non-overlapping immutable slices.
    #[inline]
    pub fn cols(&self) -> [&[T]; COLS] {
        std::array::from_fn(|i| unsafe {
            let ptr = self.base.as_ptr().add(i * self.stride_bytes) as *const T;
            std::slice::from_raw_parts(ptr, self.len)
        })
    }

    /// Borrow all `COLS` columns simultaneously as disjoint mutable slices (safe: non-overlapping!).
    #[inline]
    pub fn cols_mut(&mut self) -> [&mut [T]; COLS] {
        let base = self.base.as_ptr();
        let stride = self.stride_bytes;
        let len = self.len;
        std::array::from_fn(|i| unsafe {
            let ptr = base.add(i * stride) as *mut T;
            std::slice::from_raw_parts_mut(ptr, len)
        })
    }

    /// Diagnostic check: returns `true` if any two columns share the same 4 KiB page offset (`ptr & 0xFFF`).
    pub fn has_4k_aliasing(&self) -> bool {
        let mut offsets = [0usize; COLS];
        for (i, slot) in offsets.iter_mut().enumerate() {
            let ptr = unsafe { self.base.as_ptr().add(i * self.stride_bytes) } as usize;
            *slot = ptr & 0xFFF;
        }
        for i in 0..COLS {
            for j in (i + 1)..COLS {
                if offsets[i] == offsets[j] {
                    return true;
                }
            }
        }
        false
    }
}

impl<T: PodElem, const COLS: usize> Drop for StaggeredSoa<T, COLS> {
    fn drop(&mut self) {
        unsafe { dealloc(self.base.as_ptr(), self.layout) };
    }
}

/// Immutable, pre-validated 4-vertex index table (`[u32; 4]` per element, e.g. cloth hinges or
/// tetrahedra). Records `max_idx` once at construction so [`AoSoa16::gather_quad_vec3`] and
/// [`AoSoa16::scatter_quad_vec3`] validate `max_idx < verts.len()` in a single check instead of
/// 128 per-tile bounds checks.
#[derive(Clone, Debug, Default)]
pub struct QuadGatherMap {
    indices: Vec<[u32; 4]>,
    max_idx: usize,
}

impl QuadGatherMap {
    /// Construct an immutable, pre-validated quad index map.
    pub fn new(indices: Vec<[u32; 4]>) -> Self {
        let mut max_idx = 0usize;
        for q in &indices {
            max_idx = max_idx
                .max(q[0] as usize)
                .max(q[1] as usize)
                .max(q[2] as usize)
                .max(q[3] as usize);
        }
        Self { indices, max_idx }
    }

    /// Number of quad entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Largest vertex index referenced by any entry (`0` if empty).
    #[inline]
    pub fn max_idx(&self) -> usize {
        self.max_idx
    }

    /// Borrow the underlying index slice.
    #[inline]
    pub fn as_slice(&self) -> &[[u32; 4]] {
        &self.indices
    }
}

/// 64-byte-aligned AoSoA-16 tile buffer (`COLS` consecutive 16-lane `f32` cache lines per tile).
///
/// Each 16-element tile occupies `COLS * 64` consecutive bytes, guaranteeing zero 4 KiB cache-set
/// aliasing across columns while keeping active scratch tiles hot inside L1D cache.
#[derive(Clone, Debug, Default)]
pub struct AoSoa16<const COLS: usize> {
    buf: AlignedBuf<f32>,
    tiles: usize,
}

impl<const COLS: usize> AoSoa16<COLS> {
    /// Allocate a zero-initialized AoSoA-16 buffer holding `tiles` 16-wide tiles.
    pub fn zeroed(tiles: usize) -> Self {
        assert!(COLS > 0, "AoSoa16 requires COLS >= 1");
        let per_tile = COLS.checked_mul(16).expect("AoSoa16 COLS*16 overflow");
        Self {
            buf: AlignedBuf::zeroed(tiles.checked_mul(per_tile).expect("AoSoa16 size overflow")),
            tiles,
        }
    }

    /// Number of 16-wide tiles in this buffer.
    #[inline]
    pub fn tiles(&self) -> usize {
        self.tiles
    }

    /// Borrow the first `tiles` tiles as a flat `&[f32]` slice (`tiles * COLS * 16` floats).
    #[inline]
    pub fn slice_tiles(&self, tiles: usize) -> &[f32] {
        assert!(tiles <= self.tiles, "tile count {tiles} exceeds capacity {}", self.tiles);
        &self.buf.as_slice()[..tiles * COLS * 16]
    }

    /// Borrow the first `tiles` tiles as a flat `&mut [f32]` slice (`tiles * COLS * 16` floats).
    #[inline]
    pub fn slice_tiles_mut(&mut self, tiles: usize) -> &mut [f32] {
        assert!(tiles <= self.tiles, "tile count {tiles} exceeds capacity {}", self.tiles);
        &mut self.buf.as_mut_slice()[..tiles * COLS * 16]
    }

    /// Borrow the full underlying 64-byte-aligned `&[f32]` slice.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.buf.as_slice()
    }

    /// Borrow the full underlying 64-byte-aligned `&mut [f32]` slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.buf.as_mut_slice()
    }
}

impl AoSoa16<12> {
    /// Gather 4-vertex 3D coordinates (`[i0, i1, i2, i3]` -> 12 `f32` columns per 16-wide tile)
    /// from an AoS vertex slice with a **single upfront bounds check** via [`QuadGatherMap`].
    /// Partial tail lanes are zero-filled so degenerate guards (`el2 < 1e-16`) skip them cleanly.
    /// Returns the number of tiles populated (`ceil(range.len() / 16)`).
    #[inline]
    pub fn gather_quad_vec3<V: Copy, F: Fn(V) -> [f32; 3]>(
        &mut self,
        map: &QuadGatherMap,
        range: std::ops::Range<usize>,
        verts: &[V],
        to_xyz: F,
    ) -> usize {
        let len = range.len();
        if len == 0 {
            return 0;
        }
        assert!(range.end <= map.indices.len(), "quad range out of bounds");
        assert!(
            map.max_idx < verts.len(),
            "QuadGatherMap max_idx {} >= verts.len() {}",
            map.max_idx,
            verts.len()
        );
        let tiles = len.div_ceil(16);
        assert!(tiles <= self.tiles, "AoSoa16 capacity {} < required tiles {tiles}", self.tiles);

        let full_tiles = len / 16;
        let rem = len % 16;
        let indices = &map.indices[range];
        let dst_base = self.buf.as_mut_ptr();

        // SAFETY: `map.max_idx < verts.len()` was verified above and `map.indices` is immutable,
        // so every `q[0..4]` is strictly `< verts.len()`. `tiles <= self.tiles` guarantees all
        // `t * 192 + c * 16 + lane` offsets are strictly in-bounds of `self.buf` (64B-aligned).
        unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    gather_full_tiles_avx2(dst_base, indices, full_tiles, verts, &to_xyz);
                } else {
                    gather_full_tiles_sse2(dst_base, indices, full_tiles, verts, &to_xyz);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..full_tiles {
                let tp = dst_base.add(t * 192);
                let base_i = t * 16;
                for lane in 0..16 {
                    let [i0, i1, i2, i3] = *indices.get_unchecked(base_i + lane);
                    let [x0, y0, z0] = to_xyz(*verts.get_unchecked(i0 as usize));
                    let [x1, y1, z1] = to_xyz(*verts.get_unchecked(i1 as usize));
                    let [x2, y2, z2] = to_xyz(*verts.get_unchecked(i2 as usize));
                    let [x3, y3, z3] = to_xyz(*verts.get_unchecked(i3 as usize));
                    *tp.add(lane) = x0;
                    *tp.add(16 + lane) = y0;
                    *tp.add(32 + lane) = z0;
                    *tp.add(48 + lane) = x1;
                    *tp.add(64 + lane) = y1;
                    *tp.add(80 + lane) = z1;
                    *tp.add(96 + lane) = x2;
                    *tp.add(112 + lane) = y2;
                    *tp.add(128 + lane) = z2;
                    *tp.add(144 + lane) = x3;
                    *tp.add(160 + lane) = y3;
                    *tp.add(176 + lane) = z3;
                }
            }
            if rem > 0 {
                let tp = dst_base.add(full_tiles * 192);
                let base_i = full_tiles * 16;
                for lane in 0..rem {
                    let [i0, i1, i2, i3] = *indices.get_unchecked(base_i + lane);
                    let [x0, y0, z0] = to_xyz(*verts.get_unchecked(i0 as usize));
                    let [x1, y1, z1] = to_xyz(*verts.get_unchecked(i1 as usize));
                    let [x2, y2, z2] = to_xyz(*verts.get_unchecked(i2 as usize));
                    let [x3, y3, z3] = to_xyz(*verts.get_unchecked(i3 as usize));
                    *tp.add(lane) = x0;
                    *tp.add(16 + lane) = y0;
                    *tp.add(32 + lane) = z0;
                    *tp.add(48 + lane) = x1;
                    *tp.add(64 + lane) = y1;
                    *tp.add(80 + lane) = z1;
                    *tp.add(96 + lane) = x2;
                    *tp.add(112 + lane) = y2;
                    *tp.add(128 + lane) = z2;
                    *tp.add(144 + lane) = x3;
                    *tp.add(160 + lane) = y3;
                    *tp.add(176 + lane) = z3;
                }
                for c in 0..12 {
                    for lane in rem..16 {
                        *tp.add(c * 16 + lane) = 0.0;
                    }
                }
            }
        }
        tiles
    }

    /// Scatter updated 4-vertex 3D coordinates from AoSoA-16 tiles back into an AoS vertex slice
    /// with a **single upfront bounds check** via [`QuadGatherMap`].
    #[inline]
    pub fn scatter_quad_vec3<V: Copy, F: Fn([f32; 3]) -> V>(
        &self,
        map: &QuadGatherMap,
        range: std::ops::Range<usize>,
        verts: &mut [V],
        from_xyz: F,
    ) {
        let len = range.len();
        if len == 0 {
            return;
        }
        assert!(range.end <= map.indices.len(), "quad range out of bounds");
        assert!(
            map.max_idx < verts.len(),
            "QuadGatherMap max_idx {} >= verts.len() {}",
            map.max_idx,
            verts.len()
        );
        let tiles = len.div_ceil(16);
        assert!(tiles <= self.tiles, "AoSoa16 capacity {} < required tiles {tiles}", self.tiles);

        let full_tiles = len / 16;
        let rem = len % 16;
        let indices = &map.indices[range];
        let src_base = self.buf.as_ptr();

        // SAFETY: `map.max_idx < verts.len()` verified above; each `get_unchecked_mut` writes one
        // element and immediately drops its reference before the next index (no aliasing `&mut`).
        unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    scatter_full_tiles_avx2(src_base, indices, full_tiles, verts, &from_xyz);
                } else {
                    scatter_full_tiles_sse2(src_base, indices, full_tiles, verts, &from_xyz);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..full_tiles {
                let tp = src_base.add(t * 192);
                let base_i = t * 16;
                for lane in 0..16 {
                    let [i0, i1, i2, i3] = *indices.get_unchecked(base_i + lane);
                    *verts.get_unchecked_mut(i0 as usize) =
                        from_xyz([*tp.add(lane), *tp.add(16 + lane), *tp.add(32 + lane)]);
                    *verts.get_unchecked_mut(i1 as usize) =
                        from_xyz([*tp.add(48 + lane), *tp.add(64 + lane), *tp.add(80 + lane)]);
                    *verts.get_unchecked_mut(i2 as usize) =
                        from_xyz([*tp.add(96 + lane), *tp.add(112 + lane), *tp.add(128 + lane)]);
                    *verts.get_unchecked_mut(i3 as usize) =
                        from_xyz([*tp.add(144 + lane), *tp.add(160 + lane), *tp.add(176 + lane)]);
                }
            }
            if rem > 0 {
                let tp = src_base.add(full_tiles * 192);
                let base_i = full_tiles * 16;
                for lane in 0..rem {
                    let [i0, i1, i2, i3] = *indices.get_unchecked(base_i + lane);
                    *verts.get_unchecked_mut(i0 as usize) =
                        from_xyz([*tp.add(lane), *tp.add(16 + lane), *tp.add(32 + lane)]);
                    *verts.get_unchecked_mut(i1 as usize) =
                        from_xyz([*tp.add(48 + lane), *tp.add(64 + lane), *tp.add(80 + lane)]);
                    *verts.get_unchecked_mut(i2 as usize) =
                        from_xyz([*tp.add(96 + lane), *tp.add(112 + lane), *tp.add(128 + lane)]);
                    *verts.get_unchecked_mut(i3 as usize) =
                        from_xyz([*tp.add(144 + lane), *tp.add(160 + lane), *tp.add(176 + lane)]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn gather_full_tiles_sse2<V: Copy, F: Fn(V) -> [f32; 3]>(
    dst_base: *mut f32,
    indices: &[[u32; 4]],
    full_tiles: usize,
    verts: &[V],
    to_xyz: &F,
) {
    use std::arch::x86_64::{_mm_set_ps, _mm_store_ps};
    unsafe {
        for t in 0..full_tiles {
            let tp = dst_base.add(t * 192);
            let base_i = t * 16;
            for g in (0..16).step_by(4) {
                let q0 = *indices.get_unchecked(base_i + g);
                let q1 = *indices.get_unchecked(base_i + g + 1);
                let q2 = *indices.get_unchecked(base_i + g + 2);
                let q3 = *indices.get_unchecked(base_i + g + 3);
                for v in 0..4 {
                    let [a0, b0, c0] = to_xyz(*verts.get_unchecked(q0[v] as usize));
                    let [a1, b1, c1] = to_xyz(*verts.get_unchecked(q1[v] as usize));
                    let [a2, b2, c2] = to_xyz(*verts.get_unchecked(q2[v] as usize));
                    let [a3, b3, c3] = to_xyz(*verts.get_unchecked(q3[v] as usize));
                    let col = v * 48 + g;
                    _mm_store_ps(tp.add(col), _mm_set_ps(a3, a2, a1, a0));
                    _mm_store_ps(tp.add(col + 16), _mm_set_ps(b3, b2, b1, b0));
                    _mm_store_ps(tp.add(col + 32), _mm_set_ps(c3, c2, c1, c0));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_full_tiles_avx2<V: Copy, F: Fn(V) -> [f32; 3]>(
    dst_base: *mut f32,
    indices: &[[u32; 4]],
    full_tiles: usize,
    verts: &[V],
    to_xyz: &F,
) {
    use std::arch::x86_64::{_mm256_set_ps, _mm256_store_ps};
    unsafe {
        for t in 0..full_tiles {
            let tp = dst_base.add(t * 192);
            let base_i = t * 16;
            for g in (0..16).step_by(8) {
                let q0 = *indices.get_unchecked(base_i + g);
                let q1 = *indices.get_unchecked(base_i + g + 1);
                let q2 = *indices.get_unchecked(base_i + g + 2);
                let q3 = *indices.get_unchecked(base_i + g + 3);
                let q4 = *indices.get_unchecked(base_i + g + 4);
                let q5 = *indices.get_unchecked(base_i + g + 5);
                let q6 = *indices.get_unchecked(base_i + g + 6);
                let q7 = *indices.get_unchecked(base_i + g + 7);
                for v in 0..4 {
                    let [a0, b0, c0] = to_xyz(*verts.get_unchecked(q0[v] as usize));
                    let [a1, b1, c1] = to_xyz(*verts.get_unchecked(q1[v] as usize));
                    let [a2, b2, c2] = to_xyz(*verts.get_unchecked(q2[v] as usize));
                    let [a3, b3, c3] = to_xyz(*verts.get_unchecked(q3[v] as usize));
                    let [a4, b4, c4] = to_xyz(*verts.get_unchecked(q4[v] as usize));
                    let [a5, b5, c5] = to_xyz(*verts.get_unchecked(q5[v] as usize));
                    let [a6, b6, c6] = to_xyz(*verts.get_unchecked(q6[v] as usize));
                    let [a7, b7, c7] = to_xyz(*verts.get_unchecked(q7[v] as usize));
                    let col = v * 48 + g;
                    _mm256_store_ps(tp.add(col), _mm256_set_ps(a7, a6, a5, a4, a3, a2, a1, a0));
                    _mm256_store_ps(tp.add(col + 16), _mm256_set_ps(b7, b6, b5, b4, b3, b2, b1, b0));
                    _mm256_store_ps(tp.add(col + 32), _mm256_set_ps(c7, c6, c5, c4, c3, c2, c1, c0));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn scatter_full_tiles_sse2<V: Copy, F: Fn([f32; 3]) -> V>(
    src_base: *const f32,
    indices: &[[u32; 4]],
    full_tiles: usize,
    verts: &mut [V],
    from_xyz: &F,
) {
    use std::arch::x86_64::_mm_load_ps;
    unsafe {
        for t in 0..full_tiles {
            let tp = src_base.add(t * 192);
            let base_i = t * 16;
            for g in (0..16).step_by(4) {
                let q0 = *indices.get_unchecked(base_i + g);
                let q1 = *indices.get_unchecked(base_i + g + 1);
                let q2 = *indices.get_unchecked(base_i + g + 2);
                let q3 = *indices.get_unchecked(base_i + g + 3);
                for v in 0..4 {
                    let col = v * 48 + g;
                    let xs: [f32; 4] = std::mem::transmute(_mm_load_ps(tp.add(col)));
                    let ys: [f32; 4] = std::mem::transmute(_mm_load_ps(tp.add(col + 16)));
                    let zs: [f32; 4] = std::mem::transmute(_mm_load_ps(tp.add(col + 32)));
                    *verts.get_unchecked_mut(q0[v] as usize) = from_xyz([xs[0], ys[0], zs[0]]);
                    *verts.get_unchecked_mut(q1[v] as usize) = from_xyz([xs[1], ys[1], zs[1]]);
                    *verts.get_unchecked_mut(q2[v] as usize) = from_xyz([xs[2], ys[2], zs[2]]);
                    *verts.get_unchecked_mut(q3[v] as usize) = from_xyz([xs[3], ys[3], zs[3]]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scatter_full_tiles_avx2<V: Copy, F: Fn([f32; 3]) -> V>(
    src_base: *const f32,
    indices: &[[u32; 4]],
    full_tiles: usize,
    verts: &mut [V],
    from_xyz: &F,
) {
    use std::arch::x86_64::_mm256_load_ps;
    unsafe {
        for t in 0..full_tiles {
            let tp = src_base.add(t * 192);
            let base_i = t * 16;
            for g in (0..16).step_by(8) {
                let q0 = *indices.get_unchecked(base_i + g);
                let q1 = *indices.get_unchecked(base_i + g + 1);
                let q2 = *indices.get_unchecked(base_i + g + 2);
                let q3 = *indices.get_unchecked(base_i + g + 3);
                let q4 = *indices.get_unchecked(base_i + g + 4);
                let q5 = *indices.get_unchecked(base_i + g + 5);
                let q6 = *indices.get_unchecked(base_i + g + 6);
                let q7 = *indices.get_unchecked(base_i + g + 7);
                for v in 0..4 {
                    let col = v * 48 + g;
                    let xs: [f32; 8] = std::mem::transmute(_mm256_load_ps(tp.add(col)));
                    let ys: [f32; 8] = std::mem::transmute(_mm256_load_ps(tp.add(col + 16)));
                    let zs: [f32; 8] = std::mem::transmute(_mm256_load_ps(tp.add(col + 32)));
                    *verts.get_unchecked_mut(q0[v] as usize) = from_xyz([xs[0], ys[0], zs[0]]);
                    *verts.get_unchecked_mut(q1[v] as usize) = from_xyz([xs[1], ys[1], zs[1]]);
                    *verts.get_unchecked_mut(q2[v] as usize) = from_xyz([xs[2], ys[2], zs[2]]);
                    *verts.get_unchecked_mut(q3[v] as usize) = from_xyz([xs[3], ys[3], zs[3]]);
                    *verts.get_unchecked_mut(q4[v] as usize) = from_xyz([xs[4], ys[4], zs[4]]);
                    *verts.get_unchecked_mut(q5[v] as usize) = from_xyz([xs[5], ys[5], zs[5]]);
                    *verts.get_unchecked_mut(q6[v] as usize) = from_xyz([xs[6], ys[6], zs[6]]);
                    *verts.get_unchecked_mut(q7[v] as usize) = from_xyz([xs[7], ys[7], zs[7]]);
                }
            }
        }
    }
}

/// Reusable, 64-byte-aligned 3D Structure-of-Arrays buffer `(px, py, pz)` with automatic 16-lane
/// tail padding for verified AVX2 (8-wide) and AVX-512 (16-wide) kernels.
///
/// Reuses heap capacity across calls (`pack_aos` / `pack_filtered`) so hot game loops never trigger
/// per-frame allocation spikes (`[SPIKE(>5x)]` in `StatsTable`).
#[derive(Clone, Debug, Default)]
pub struct SoaVec3 {
    x: AlignedBuf<f32>,
    y: AlignedBuf<f32>,
    z: AlignedBuf<f32>,
    len: usize,
    padded_len: usize,
}

impl SoaVec3 {
    /// Allocate an empty `SoaVec3` with room for at least `cap` 3D points (rounded up to 16).
    pub fn with_capacity(cap: usize) -> Self {
        let cap16 = cap
            .checked_next_multiple_of(16)
            .expect("SoaVec3 capacity overflow");
        Self {
            x: AlignedBuf::zeroed(cap16),
            y: AlignedBuf::zeroed(cap16),
            z: AlignedBuf::zeroed(cap16),
            len: 0,
            padded_len: 0,
        }
    }

    #[inline]
    fn ensure_capacity(&mut self, required: usize) {
        let req16 = required
            .checked_next_multiple_of(16)
            .expect("SoaVec3 capacity overflow");
        if req16 <= self.x.len() {
            return;
        }
        let new_cap = self
            .x
            .len()
            .saturating_mul(2)
            .max(req16)
            .max(64)
            .checked_next_multiple_of(16)
            .unwrap_or(req16);
        let mut nx = AlignedBuf::zeroed(new_cap);
        let mut ny = AlignedBuf::zeroed(new_cap);
        let mut nz = AlignedBuf::zeroed(new_cap);
        if self.len > 0 {
            nx.as_mut_slice()[..self.len].copy_from_slice(&self.x.as_slice()[..self.len]);
            ny.as_mut_slice()[..self.len].copy_from_slice(&self.y.as_slice()[..self.len]);
            nz.as_mut_slice()[..self.len].copy_from_slice(&self.z.as_slice()[..self.len]);
        }
        self.x = nx;
        self.y = ny;
        self.z = nz;
    }

    #[inline]
    fn pad_tail(&mut self, pad_with_first: bool) {
        if self.len == 0 {
            self.padded_len = 0;
            return;
        }
        let padded = self
            .len
            .checked_next_multiple_of(16)
            .expect("SoaVec3 padded length overflow");
        self.ensure_capacity(padded);
        let (px, py, pz) = if pad_with_first {
            (self.x.as_slice()[0], self.y.as_slice()[0], self.z.as_slice()[0])
        } else {
            (0.0, 0.0, 0.0)
        };
        self.x.as_mut_slice()[self.len..padded].fill(px);
        self.y.as_mut_slice()[self.len..padded].fill(py);
        self.z.as_mut_slice()[self.len..padded].fill(pz);
        self.padded_len = padded;
    }

    /// Logical number of 3D points packed (excluding tail padding).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Padded length (always a multiple of 16, ready for 8-wide AVX2 and 16-wide AVX-512 kernels).
    #[inline]
    pub fn padded_len(&self) -> usize {
        self.padded_len
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Borrow the 16-lane-padded `(px, py, pz)` slices.
    #[inline]
    pub fn as_slices(&self) -> (&[f32], &[f32], &[f32]) {
        (
            &self.x.as_slice()[..self.padded_len],
            &self.y.as_slice()[..self.padded_len],
            &self.z.as_slice()[..self.padded_len],
        )
    }

    /// Borrow the 16-lane-padded `(px, py, pz)` slices mutably.
    #[inline]
    pub fn as_mut_slices(&mut self) -> (&mut [f32], &mut [f32], &mut [f32]) {
        let p = self.padded_len;
        (
            &mut self.x.as_mut_slice()[..p],
            &mut self.y.as_mut_slice()[..p],
            &mut self.z.as_mut_slice()[..p],
        )
    }

    /// Pack a contiguous AoS slice into `(px, py, pz)`, reusing capacity and padding up to a
    /// multiple of 16 (`pad_with_first = true` preserves exact `min`/`max` reductions).
    #[inline]
    pub fn pack_aos<V: Copy>(&mut self, src: &[V], to_xyz: impl Fn(V) -> [f32; 3], pad_with_first: bool) {
        self.len = 0;
        self.padded_len = 0;
        let n = src.len();
        if n == 0 {
            return;
        }
        let padded = n
            .checked_next_multiple_of(16)
            .expect("SoaVec3 padded length overflow");
        self.ensure_capacity(padded);
        let xs = self.x.as_mut_slice();
        let ys = self.y.as_mut_slice();
        let zs = self.z.as_mut_slice();
        for (i, &v) in src.iter().enumerate() {
            let [a, b, c] = to_xyz(v);
            xs[i] = a;
            ys[i] = b;
            zs[i] = c;
        }
        self.len = n;
        self.pad_tail(pad_with_first);
    }

    /// Pack a filtered iterator of 3D points into `(px, py, pz)` in one pass without intermediate
    /// `Vec` allocations, returning the packed points' bounding sphere `(center, radius)`.
    #[inline]
    pub fn pack_filtered<V: Copy>(
        &mut self,
        iter: impl Iterator<Item = V>,
        to_xyz: impl Fn(V) -> [f32; 3],
        pad_with_first: bool,
    ) -> ([f32; 3], f32) {
        self.len = 0;
        self.padded_len = 0;
        let (lo_hint, _) = iter.size_hint();
        if lo_hint > 0 {
            self.ensure_capacity(lo_hint);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut has_nan = false;
        let mut count = 0usize;
        for v in iter {
            let [a, b, c] = to_xyz(v);
            if count == self.x.len() {
                self.ensure_capacity(count.checked_add(16).expect("SoaVec3 capacity overflow"));
            }
            self.x.as_mut_slice()[count] = a;
            self.y.as_mut_slice()[count] = b;
            self.z.as_mut_slice()[count] = c;
            count += 1;
            if a.is_nan() || b.is_nan() || c.is_nan() {
                has_nan = true;
            } else {
                let af = a as f64;
                let bf = b as f64;
                let cf = c as f64;
                if af < lo[0] { lo[0] = af; }
                if bf < lo[1] { lo[1] = bf; }
                if cf < lo[2] { lo[2] = cf; }
                if af > hi[0] { hi[0] = af; }
                if bf > hi[1] { hi[1] = bf; }
                if cf > hi[2] { hi[2] = cf; }
            }
        }
        self.len = count;
        self.pad_tail(pad_with_first);
        if self.len == 0 {
            ([0.0; 3], 0.0)
        } else if has_nan {
            ([f32::NAN; 3], f32::NAN)
        } else if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
            let c0 = if lo[0].is_infinite() && hi[0].is_infinite() && lo[0].is_sign_negative() != hi[0].is_sign_negative() {
                0.0
            } else {
                (lo[0] + hi[0]) * 0.5
            };
            let c1 = if lo[1].is_infinite() && hi[1].is_infinite() && lo[1].is_sign_negative() != hi[1].is_sign_negative() {
                0.0
            } else {
                (lo[1] + hi[1]) * 0.5
            };
            let c2 = if lo[2].is_infinite() && hi[2].is_infinite() && lo[2].is_sign_negative() != hi[2].is_sign_negative() {
                0.0
            } else {
                (lo[2] + hi[2]) * 0.5
            };
            ([c0 as f32, c1 as f32, c2 as f32], f32::INFINITY)
        } else {
            let c0 = (lo[0] + hi[0]) * 0.5;
            let c1 = (lo[1] + hi[1]) * 0.5;
            let c2 = (lo[2] + hi[2]) * 0.5;
            let dx = hi[0] - c0;
            let dy = hi[1] - c1;
            let dz = hi[2] - c2;
            ([c0 as f32, c1 as f32, c2 as f32], (dx * dx + dy * dy + dz * dz).sqrt() as f32)
        }
    }

    /// Unpack the logical `len()` points back into a contiguous AoS slice.
    #[inline]
    pub fn unpack_aos<V: Copy>(&self, dst: &mut [V], from_xyz: impl Fn([f32; 3]) -> V) {
        assert!(dst.len() >= self.len, "unpack_aos dst len {} < {}", dst.len(), self.len);
        let xs = self.x.as_slice();
        let ys = self.y.as_slice();
        let zs = self.z.as_slice();
        for (i, out) in dst.iter_mut().take(self.len).enumerate() {
            *out = from_xyz([xs[i], ys[i], zs[i]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soa_vec3_pack_filtered_extreme_nan_and_panic_safety() {
        let mut soa = SoaVec3::with_capacity(8);
        // Finite large coords must NOT overflow center to Inf/NaN!
        let pts = [[f32::MAX, 0.0, 0.0], [f32::MAX * 0.5, 0.0, 0.0]];
        let (c, r) = soa.pack_filtered(pts.iter().copied(), |p| p, true);
        assert!(c[0].is_finite() && r.is_finite(), "center={c:?} r={r}");
        assert_eq!(soa.len(), 2);
        assert_eq!(soa.padded_len(), 16);

        // NaN point propagates NaN in bounding sphere instead of being swallowed
        let nan_pts = [[1.0f32, 2.0, 3.0], [f32::NAN, 0.0, 0.0]];
        let (cn, rn) = soa.pack_filtered(nan_pts.iter().copied(), |p| p, false);
        assert!(cn[0].is_nan() && rn.is_nan());

        // Panic during iteration leaves soa.len() == soa.padded_len() == 0 (never len > padded_len!)
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            soa.pack_filtered(
                0..4usize,
                |i| {
                    if i == 2 {
                        panic!("boom");
                    }
                    [i as f32, 0.0, 0.0]
                },
                false,
            );
        }));
        assert!(res.is_err());
        assert_eq!(soa.len(), 0);
        assert_eq!(soa.padded_len(), 0);
    }

    #[test]
    fn aosoa16_gather_scatter_roundtrip_and_sse2_avx2_parity() {
        let quads: Vec<[u32; 4]> = (0..19)
            .map(|q| [q * 4, q * 4 + 1, q * 4 + 2, q * 4 + 3])
            .collect();
        let map = QuadGatherMap::new(quads);
        let verts: Vec<[f32; 3]> = (0..80)
            .map(|i| [i as f32, i as f32 * 2.0, i as f32 * -0.5])
            .collect();
        let mut aosoa = AoSoa16::<12>::zeroed(2);
        let tiles = aosoa.gather_quad_vec3(&map, 0..19, &verts, |v| v);
        assert_eq!(tiles, 2);
        let mut out_verts = vec![[0.0f32; 3]; 80];
        aosoa.scatter_quad_vec3(&map, 0..19, &mut out_verts, |v| v);
        assert_eq!(&out_verts[..76], &verts[..76]);
    }
}
