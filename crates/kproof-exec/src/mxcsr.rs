//! Opt-in scoped RAII hardware FP Flush-To-Zero / Denormals-Are-Zero & rounding-mode guard
//! (`MXCSR` on `x86_64`, `FPCR` on `aarch64`).
//!
//! Strictly outside the static verification TCB (`kproof-verify` forbids `ldmxcsr`/`stmxcsr` and
//! `msr fpcr` inside verified machine code). Host runtimes wrap verified kernel invocations with
//! [`ScopedFlushDenormals`] / [`ScopedMxcsrMode`] when subnormal-heavy `f32`/`f64` workloads opt
//! into FTZ/DAZ semantics, guaranteeing the caller's exact prior FP control bits are restored on
//! drop (including across stack unwinds, TLS teardown, and out-of-order drops).

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::cell::Cell;
use std::marker::PhantomData;

/// x86-64 MXCSR Flush-To-Zero bit (bit 15).
pub const MXCSR_FTZ_BIT: u32 = 1 << 15;

/// x86-64 MXCSR Denormals-Are-Zero bit (bit 6).
pub const MXCSR_DAZ_BIT: u32 = 1 << 6;

/// x86-64 MXCSR Rounding Control mask (bits 13..=14: RN=0, RD=1, RU=2, RZ=3).
pub const MXCSR_RC_MASK: u32 = 3 << 13;

/// x86-64 MXCSR sticky exception status flags mask (bits 0..=5: IE/DE/ZE/OE/UE/PE).
#[cfg(all(test, target_arch = "x86_64"))]
const MXCSR_STICKY_FLAGS_MASK: u32 = 0x3F;

/// Standard IEEE-754 masked default x86-64 MXCSR (`0x1F80`: all 6 FP exceptions masked, RN, no FTZ/DAZ).
#[cfg(target_arch = "x86_64")]
const MXCSR_DEFAULT_MASKED: u32 = 0x1F80;

/// Combined FTZ | DAZ mask (`0x8040`).
pub const MXCSR_FTZ_DAZ_MASK: u32 = MXCSR_FTZ_BIT | MXCSR_DAZ_BIT;

/// Propagated FP execution mode bits: FTZ | DAZ | Rounding Control (`0xE040`).
pub const MXCSR_MODE_MASK: u32 = MXCSR_FTZ_DAZ_MASK | MXCSR_RC_MASK;

/// AArch64 FPCR Flush-to-Zero bit (bit 24).
#[cfg(target_arch = "aarch64")]
const FPCR_FZ_BIT: u32 = 1 << 24;
/// AArch64 FPCR Half-precision Flush-to-Zero bit (bit 19).
#[cfg(target_arch = "aarch64")]
const FPCR_FZ16_BIT: u32 = 1 << 19;
/// AArch64 FPCR Rounding Mode mask (bits 23:22).
#[cfg(target_arch = "aarch64")]
const FPCR_RMODE_MASK: u32 = 3 << 22;
/// AArch64 FPCR FP exception trap-enable bits (bits 15:8).
#[cfg(target_arch = "aarch64")]
const FPCR_TRAP_MASK: u32 = 0xFF << 8;
/// AArch64 propagated FP mode mask (`FZ | RMode`).
#[cfg(target_arch = "aarch64")]
const FPCR_MODE_MASK: u32 = FPCR_FZ_BIT | FPCR_RMODE_MASK;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    /// Per-thread nesting state `(active_depth, saved_ftz_bits_before_outermost)`.
    /// Ensures nested `ScopedFlushDenormals` (and interleaved `ScopedMxcsrMode`) guards restore
    /// the original FTZ/DAZ bits cleanly even when dropped out-of-order.
    static TLS_FTZ_STATE: Cell<(usize, u32)> = const { Cell::new((0, 0)) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr_raw() -> u32 {
    let mut val = 0u32;
    // SAFETY: SSE2 (and therefore `stmxcsr`) is baseline on all x86-64 targets.
    // Omitting `nomem`/`readonly`/`pure` acts as a compiler barrier against FP hoisting.
    unsafe {
        core::arch::asm!(
            "stmxcsr dword ptr [{ptr}]",
            ptr = in(reg) &mut val,
            options(nostack, preserves_flags),
        );
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn write_mxcsr_raw(val: u32) {
    // SAFETY: Caller supplies a valid MXCSR control/status word on the current x86-64 thread.
    // Omitting `nomem`/`readonly`/`pure` prevents LLVM from hoisting FP ops across MXCSR changes.
    core::arch::asm!(
        "ldmxcsr dword ptr [{ptr}]",
        ptr = in(reg) &val,
        options(nostack, preserves_flags),
    );
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn read_fpcr_raw() -> u64 {
    let val: u64;
    // SAFETY: `mrs ..., fpcr` is an unprivileged EL0 baseline ARMv8.0-A instruction.
    unsafe {
        core::arch::asm!(
            "mrs {val}, fpcr",
            val = out(reg) val,
            options(nostack, preserves_flags),
        );
    }
    val
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn write_fpcr_raw(val: u64) {
    // SAFETY: `msr fpcr, ...` is an unprivileged EL0 baseline ARMv8.0-A instruction.
    core::arch::asm!(
        "msr fpcr, {val}",
        val = in(reg) val,
        options(nostack, preserves_flags),
    );
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_fp_ctrl() -> u32 {
    read_mxcsr_raw()
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn write_fp_ctrl_masked(mask: u32, bits: u32) {
    let cur = read_mxcsr_raw();
    let next = (cur & !mask) | (bits & mask);
    if next != cur {
        write_mxcsr_raw(next);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn read_fp_ctrl() -> u32 {
    read_fpcr_raw() as u32
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn write_fp_ctrl_masked(mask: u32, bits: u32) {
    let cur = read_fpcr_raw();
    let mask64 = mask as u64;
    let next = (cur & !mask64) | ((bits & mask) as u64);
    if next != cur {
        write_fpcr_raw(next);
    }
}

#[cfg(target_arch = "x86_64")]
const ARCH_FTZ_MASK: u32 = MXCSR_FTZ_DAZ_MASK;
#[cfg(target_arch = "aarch64")]
const ARCH_FTZ_MASK: u32 = FPCR_FZ_BIT;

#[cfg(target_arch = "x86_64")]
const ARCH_MODE_MASK: u32 = MXCSR_MODE_MASK;
#[cfg(target_arch = "aarch64")]
const ARCH_MODE_MASK: u32 = FPCR_MODE_MASK;

/// Scoped RAII guard enabling hardware Flush-To-Zero / Denormals-Are-Zero (`MXCSR.FTZ|DAZ` on
/// `x86_64`, `FPCR.FZ` on `aarch64`) on the current thread and restoring only the FTZ/DAZ bits on
/// drop (preserving rounding mode, exception masks, and sticky exception flags).
///
/// Nested guards are reference-counted per OS thread so even out-of-order drops and TLS teardown
/// restore the original FTZ/DAZ bits cleanly without leaking denormal-flush mode.
///
/// This type is `!Send` and `!Sync` because FP control state is per-OS-thread hardware state.
/// Callers invoking foreign/verified machine code should keep the guarded region tightly scoped
/// around the FFI call boundary so Rust-compiled float expressions are not interleaved across mode changes.
pub struct ScopedFlushDenormals {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    saved_ftz: u32,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    tracked_in_tls: bool,
    _not_send_sync: PhantomData<*mut ()>,
}

impl ScopedFlushDenormals {
    /// Read the current thread's hardware FP control register (`MXCSR` on `x86_64`, `FPCR` on `aarch64`).
    #[inline]
    pub fn current_mxcsr() -> u32 {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            read_fp_ctrl()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            0
        }
    }

    /// Return `true` if FTZ (+ DAZ on x86-64) is currently enabled on this thread.
    #[inline]
    pub fn is_active() -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            (read_fp_ctrl() & ARCH_FTZ_MASK) == ARCH_FTZ_MASK
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Return `true` if EITHER FTZ or DAZ is currently enabled on this thread.
    #[inline]
    pub fn is_ftz_or_daz_active() -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            (read_fp_ctrl() & ARCH_FTZ_MASK) != 0
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Capture the current thread's FP mode control bits (`FTZ | DAZ | Rounding Control` on x86-64;
    /// `FZ | RMode` on AArch64) so parallel workers mirror the caller's exact settings.
    #[inline]
    pub fn capture_fp_mode() -> u32 {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            read_fp_ctrl() & ARCH_MODE_MASK
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            0
        }
    }

    /// Reset FP control state on a freshly spawned background worker thread to the standard
    /// IEEE-754 masked default (clearing inherited FTZ/DAZ, rounding overrides, sticky flags, AND
    /// any unmasked FP exception trap bits inherited across Unix `clone()`/`pthread_create()`).
    #[inline]
    pub fn clear_on_current_thread() {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: 0x1F80 is the standard x86-64 IEEE-754 masked default MXCSR.
            unsafe { write_mxcsr_raw(MXCSR_DEFAULT_MASKED) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            let cur = read_fpcr_raw();
            let clear = (FPCR_FZ_BIT | FPCR_FZ16_BIT | FPCR_RMODE_MASK | FPCR_TRAP_MASK) as u64;
            let next = cur & !clear;
            if next != cur {
                unsafe { write_fpcr_raw(next) };
            }
        }
    }

    /// Enable FTZ (+ DAZ on x86-64) on the current thread and return an RAII guard restoring the
    /// prior FTZ/DAZ bits when the outermost live guard drops.
    #[inline]
    pub fn enter() -> Self {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let cur = read_fp_ctrl();
            let local_saved = cur & ARCH_FTZ_MASK;
            let tracked = TLS_FTZ_STATE
                .try_with(|cell| {
                    let (depth, orig_ftz) = cell.get();
                    if depth == 0 {
                        cell.set((1, local_saved));
                    } else {
                        cell.set((depth + 1, orig_ftz));
                    }
                })
                .is_ok();
            // Always enforce FTZ/DAZ even when nested (recovers if an inner scope cleared them).
            if local_saved != ARCH_FTZ_MASK {
                unsafe { write_fp_ctrl_masked(ARCH_FTZ_MASK, ARCH_FTZ_MASK) };
            }
            Self {
                saved_ftz: local_saved,
                tracked_in_tls: tracked,
                _not_send_sync: PhantomData,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                _not_send_sync: PhantomData,
            }
        }
    }

    /// Conditionally enter FTZ/DAZ mode when `enabled` is `true`; zero overhead when `false`.
    #[inline]
    pub fn enter_if(enabled: bool) -> Option<Self> {
        if enabled {
            Some(Self::enter())
        } else {
            None
        }
    }
}

impl Drop for ScopedFlushDenormals {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut restored_via_tls = false;
            if self.tracked_in_tls {
                let res = TLS_FTZ_STATE.try_with(|cell| {
                    let (depth, orig_ftz) = cell.get();
                    if depth <= 1 {
                        cell.set((0, 0));
                        // Restore ONLY the FTZ/DAZ bits, preserving rounding mode, exception
                        // masks, and sticky exception status flags (including cleared flags).
                        unsafe { write_fp_ctrl_masked(ARCH_FTZ_MASK, orig_ftz) };
                    } else {
                        cell.set((depth - 1, orig_ftz));
                    }
                });
                restored_via_tls = res.is_ok();
            }
            if !restored_via_tls {
                // Fallback when TLS was unavailable at enter OR already destroyed during thread exit.
                unsafe { write_fp_ctrl_masked(ARCH_FTZ_MASK, self.saved_ftz) };
            }
        }
    }
}

/// Scoped RAII guard applying an exact FP execution mode (`FTZ | DAZ | Rounding Control` on x86-64;
/// `FZ | RMode` on AArch64) on the current OS thread, restoring prior mode bits on drop while
/// preserving sticky FP exception status flags and coordinating with active [`ScopedFlushDenormals`].
pub struct ScopedMxcsrMode {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    saved_mode: u32,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    changed: bool,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    entered_under_ftz_orig: Option<u32>,
    _not_send_sync: PhantomData<*mut ()>,
}

impl ScopedMxcsrMode {
    /// Apply `desired_mode & ARCH_MODE_MASK` on the current thread if it differs from the
    /// thread's current mode (zero register-write overhead when already matching).
    #[inline]
    pub fn enter(desired_mode: u32) -> Self {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let cur = read_fp_ctrl();
            let saved_mode = cur & ARCH_MODE_MASK;
            let want = desired_mode & ARCH_MODE_MASK;
            let entered_under_ftz_orig = TLS_FTZ_STATE
                .try_with(|cell| {
                    let (depth, orig_ftz) = cell.get();
                    if depth > 0 { Some(orig_ftz) } else { None }
                })
                .ok()
                .flatten();
            let changed = saved_mode != want;
            if changed {
                unsafe { write_fp_ctrl_masked(ARCH_MODE_MASK, want) };
            }
            Self {
                saved_mode,
                changed,
                entered_under_ftz_orig,
                _not_send_sync: PhantomData,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = desired_mode;
            Self {
                _not_send_sync: PhantomData,
            }
        }
    }
}

impl Drop for ScopedMxcsrMode {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.changed {
            let mut restore_mode = self.saved_mode;
            if let Ok((depth, _)) = TLS_FTZ_STATE.try_with(|c| c.get()) {
                if depth > 0 {
                    restore_mode |= ARCH_FTZ_MASK;
                } else if let Some(orig_ftz) = self.entered_under_ftz_orig {
                    // An enclosing ScopedFlushDenormals was dropped out-of-order before us;
                    // restore its original pre-FTZ bits instead of leaking FTZ/DAZ!
                    restore_mode = (restore_mode & !ARCH_FTZ_MASK) | orig_ftz;
                }
            }
            unsafe { write_fp_ctrl_masked(ARCH_MODE_MASK, restore_mode) };
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn scoped_flush_denormals_flushes_subnormals_and_restores_mxcsr_including_unwind() {
        let orig = read_mxcsr_raw();
        let clean = orig & !MXCSR_FTZ_DAZ_MASK;
        unsafe { write_mxcsr_raw(clean) };

        let sub = std::hint::black_box(f32::from_bits(1)); // 1.4012985e-45 (smallest f32 subnormal)
        let zero = std::hint::black_box(0.0f32);
        assert_eq!((sub + zero).to_bits(), 1, "subnormal should survive before guard");

        // Read exact MXCSR immediately before entering the guard (the subnormal add above sets sticky DE bit 1).
        let before_guard = read_mxcsr_raw();
        assert_eq!(before_guard & MXCSR_FTZ_DAZ_MASK, 0);

        {
            let _guard = ScopedFlushDenormals::enter();
            let cur = read_mxcsr_raw();
            assert_eq!(cur & MXCSR_FTZ_DAZ_MASK, MXCSR_FTZ_DAZ_MASK);
            let flushed = std::hint::black_box(sub) + std::hint::black_box(zero);
            assert_eq!(flushed.to_bits(), 0, "subnormal should flush to +0.0 inside guard");
        }

        let after_drop = read_mxcsr_raw();
        assert_eq!(after_drop, before_guard, "MXCSR must be restored bit-for-bit on drop");
        assert_eq!(
            (std::hint::black_box(sub) + std::hint::black_box(zero)).to_bits(),
            1,
            "subnormal must survive again after guard drops"
        );

        // Unwind safety check
        let before_panic = read_mxcsr_raw();
        let res = std::panic::catch_unwind(|| {
            let _guard = ScopedFlushDenormals::enter();
            assert_eq!(read_mxcsr_raw() & MXCSR_FTZ_DAZ_MASK, MXCSR_FTZ_DAZ_MASK);
            panic!("intentional unwind test");
        });
        assert!(res.is_err());
        let after_panic = read_mxcsr_raw();
        assert_eq!(after_panic, before_panic, "MXCSR must be restored bit-for-bit across stack unwind");

        // FTZ (output underflow) for f32 & f64 + DAZ for f64
        let tiny_f32 = std::hint::black_box(f32::MIN_POSITIVE);
        let half_f32 = std::hint::black_box(0.5f32);
        let tiny_f64 = std::hint::black_box(f64::MIN_POSITIVE);
        let half_f64 = std::hint::black_box(0.5f64);
        assert!((tiny_f32 * half_f32).to_bits() != 0, "f32 subnormal output should survive before FTZ");
        assert!((tiny_f64 * half_f64).to_bits() != 0, "f64 subnormal output should survive before FTZ");
        {
            let _g = ScopedFlushDenormals::enter();
            assert_eq!((tiny_f32 * half_f32).to_bits(), 0, "FTZ must flush f32 underflow to +0.0");
            assert_eq!((tiny_f64 * half_f64).to_bits(), 0, "FTZ must flush f64 underflow to +0.0");
            let sub64 = std::hint::black_box(f64::from_bits(1));
            assert_eq!((sub64 + std::hint::black_box(0.0f64)).to_bits(), 0, "DAZ must treat f64 subnormal input as 0.0");
        }

        // Nested out-of-order drop MUST keep FTZ/DAZ active until BOTH guards drop!
        let before_nest = read_mxcsr_raw();
        let g_outer = ScopedFlushDenormals::enter();
        let g_inner = ScopedFlushDenormals::enter();
        drop(g_outer); // drop outer FIRST!
        assert!(ScopedFlushDenormals::is_active(), "FTZ/DAZ must stay active while inner guard is still alive!");
        assert_eq!((tiny_f32 * half_f32).to_bits(), 0);
        drop(g_inner);
        assert_eq!(read_mxcsr_raw() & MXCSR_FTZ_DAZ_MASK, before_nest & MXCSR_FTZ_DAZ_MASK);

        // Partial pre-existing FTZ-only state is detected by is_ftz_or_daz_active() and restored cleanly
        let ftz_only = clean | MXCSR_FTZ_BIT;
        unsafe { write_mxcsr_raw(ftz_only) };
        assert!(!ScopedFlushDenormals::is_active());
        assert!(ScopedFlushDenormals::is_ftz_or_daz_active());
        {
            let _g = ScopedFlushDenormals::enter();
            assert!(ScopedFlushDenormals::is_active());
        }
        assert_eq!(read_mxcsr_raw() & MXCSR_FTZ_DAZ_MASK, MXCSR_FTZ_BIT);

        // Cross-thread isolation: an already-running sibling thread must NOT observe FTZ/DAZ
        // when the main thread enters ScopedFlushDenormals (and clear_on_current_thread clears
        // any FTZ/DAZ inherited across Linux clone() for freshly spawned worker threads).
        unsafe { write_mxcsr_raw(clean) };
        {
            let enter_bar = std::sync::Arc::new(std::sync::Barrier::new(2));
            let done_bar = std::sync::Arc::new(std::sync::Barrier::new(2));
            let eb = std::sync::Arc::clone(&enter_bar);
            let db = std::sync::Arc::clone(&done_bar);
            let sibling = std::thread::spawn(move || {
                eb.wait();
                let active = ScopedFlushDenormals::is_ftz_or_daz_active();
                db.wait();
                active
            });
            let _g = ScopedFlushDenormals::enter();
            enter_bar.wait();
            done_bar.wait();
            let sibling_active = sibling.join().unwrap();
            assert!(!sibling_active, "MXCSR FTZ/DAZ must be isolated per running OS thread");

            let child_after_clear = std::thread::spawn(|| {
                ScopedFlushDenormals::clear_on_current_thread();
                ScopedFlushDenormals::is_ftz_or_daz_active()
            })
            .join()
            .unwrap();
            assert!(
                !child_after_clear,
                "clear_on_current_thread must scrub any clone()-inherited FTZ/DAZ"
            );
        }

        // Sticky FP exception flags raised inside guard must survive drop, and ScopedMxcsrMode
        // must propagate exact FTZ-only + rounding mode without upgrading to FTZ+DAZ.
        unsafe { write_mxcsr_raw(clean & !MXCSR_STICKY_FLAGS_MASK) };
        {
            let _g = ScopedFlushDenormals::enter();
            let _inexact = std::hint::black_box(1.0f32) / std::hint::black_box(3.0f32);
            let _ = std::hint::black_box(_inexact);
        }
        assert!(
            (read_mxcsr_raw() & (1 << 5)) != 0,
            "sticky PE (inexact) flag raised inside ScopedFlushDenormals must survive drop"
        );
        unsafe { write_mxcsr_raw(clean) };
        {
            let ftz_ru = MXCSR_FTZ_BIT | (2 << 13); // FTZ-only + round-toward-+Inf
            let _m = ScopedMxcsrMode::enter(ftz_ru);
            assert_eq!(ScopedFlushDenormals::capture_fp_mode(), ftz_ru);
            assert!(!ScopedFlushDenormals::is_active(), "FTZ-only mode must not force DAZ");
        }
        assert_eq!(ScopedFlushDenormals::capture_fp_mode(), clean & MXCSR_MODE_MASK);

        // B16: clear_on_current_thread resets worker MXCSR to exact ABI default 0x1F80 (masking all traps!)
        let trapped = std::thread::spawn(|| {
            // Unmask divide-by-zero (clear bit 9) and set FTZ+DAZ + rounding mode, then clear!
            unsafe { write_mxcsr_raw((0x1F80 & !(1 << 9)) | MXCSR_FTZ_DAZ_MASK | (2 << 13)) };
            ScopedFlushDenormals::clear_on_current_thread();
            read_mxcsr_raw()
        })
        .join()
        .unwrap();
        assert_eq!(trapped, 0x1F80, "B16: worker clear_on_current_thread must reset MXCSR to 0x1F80");

        // Claude L4: out-of-order drop of ScopedFlushDenormals before ScopedMxcsrMode must NOT leak FTZ/DAZ!
        unsafe { write_mxcsr_raw(clean) };
        {
            let g_ftz = ScopedFlushDenormals::enter();
            let g_mode = ScopedMxcsrMode::enter(MXCSR_FTZ_BIT | (1 << 13));
            drop(g_ftz); // dropped out-of-order while g_mode is still live!
            drop(g_mode);
        }
        assert_eq!(
            read_mxcsr_raw() & MXCSR_FTZ_DAZ_MASK,
            0,
            "L4: out-of-order drop leaked FTZ/DAZ bits!"
        );

        unsafe { write_mxcsr_raw(orig) };
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod aarch64_tests {
    use super::*;

    #[test]
    fn b12_aarch64_fpcr_ftz_and_clear_on_current_thread() {
        let orig = read_fp_ctrl();
        unsafe { write_fp_ctrl_masked(ARCH_MODE_MASK, 0) };
        assert!(!ScopedFlushDenormals::is_active());
        assert!(!ScopedFlushDenormals::is_ftz_or_daz_active());
        {
            let _g = ScopedFlushDenormals::enter();
            assert!(ScopedFlushDenormals::is_active());
            assert_eq!(read_fp_ctrl() & ARCH_FTZ_MASK, ARCH_FTZ_MASK);
            let sub = std::hint::black_box(f32::from_bits(1));
            let zero = std::hint::black_box(0.0f32);
            assert_eq!((sub + zero).to_bits(), 0, "AArch64 FPCR.FZ must flush subnormals to 0");
        }
        assert!(!ScopedFlushDenormals::is_active());
        assert_eq!(read_fp_ctrl() & ARCH_FTZ_MASK, 0);

        // Out-of-order ScopedFlushDenormals + ScopedMxcsrMode restore cleanly on AArch64 too
        {
            let g_ftz = ScopedFlushDenormals::enter();
            let g_mode = ScopedMxcsrMode::enter(ARCH_FTZ_MASK | (1 << 22));
            drop(g_ftz);
            drop(g_mode);
        }
        assert_eq!(read_fp_ctrl() & ARCH_MODE_MASK, 0);

        // clear_on_current_thread scrubs FZ + RMode on worker thread
        let cleared = std::thread::spawn(|| {
            unsafe { write_fp_ctrl_masked(ARCH_MODE_MASK, ARCH_FTZ_MASK | (2 << 22)) };
            ScopedFlushDenormals::clear_on_current_thread();
            read_fp_ctrl() & ARCH_MODE_MASK
        })
        .join()
        .unwrap();
        assert_eq!(cleared, 0);

        unsafe { write_fp_ctrl_masked(ARCH_MODE_MASK, orig & ARCH_MODE_MASK) };
    }
}
