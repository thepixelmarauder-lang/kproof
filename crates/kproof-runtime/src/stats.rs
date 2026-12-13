//! Lightweight, zero-dependency, opt-in per-kernel profiler (`KernelStats`) for identifying
//! real-world bottlenecks (kernel compute vs AoS/SoA pack overhead, tiny batches, scalar fallbacks).
//!
//! All counters are lock-free `AtomicU64` (`Ordering::Relaxed`). Callers only pay timing cost
//! when they explicitly opt in (`record_call` / `record_pack`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Lock-free, thread-safe performance counters for one verified kernel.
#[derive(Debug)]
pub struct KernelStats {
    name: String,
    calls: AtomicU64,
    total_elems: AtomicU64,
    kernel_ns: AtomicU64,
    pack_ns: AtomicU64,
    max_call_ns: AtomicU64,
    fallback_calls: AtomicU64,
    fallback_ns: AtomicU64,
}

/// Point-in-time snapshot of [`KernelStats`] for reporting or automated diagnostics.
#[derive(Debug, Clone)]
pub struct StatsSnapshot {
    /// Kernel name.
    pub name: String,
    /// Total verified SIMD calls recorded.
    pub calls: u64,
    /// Total logical elements processed across verified calls.
    pub total_elems: u64,
    /// Total nanoseconds spent inside verified native kernel code.
    pub kernel_ns: u64,
    /// Total nanoseconds spent in caller pack/gather/scatter work.
    pub pack_ns: u64,
    /// Worst single-call latency in nanoseconds.
    pub max_call_ns: u64,
    /// Number of calls that hit a scalar fallback path.
    pub fallback_calls: u64,
    /// Total nanoseconds spent in scalar fallback paths.
    pub fallback_ns: u64,
}

impl StatsSnapshot {
    /// Average nanoseconds per element spent inside the verified kernel.
    pub fn kernel_ns_per_elem(&self) -> f64 {
        if self.total_elems == 0 {
            0.0
        } else {
            self.kernel_ns as f64 / self.total_elems as f64
        }
    }

    /// Average nanoseconds per element spent in caller pack/unpack.
    pub fn pack_ns_per_elem(&self) -> f64 {
        if self.total_elems == 0 {
            0.0
        } else {
            self.pack_ns as f64 / self.total_elems as f64
        }
    }

    /// Percentage of total time (`kernel + pack`) spent in pack/unpack (`0.0..=100.0`).
    pub fn pack_share_pct(&self) -> f64 {
        let tot = self.kernel_ns.saturating_add(self.pack_ns);
        if tot == 0 {
            0.0
        } else {
            (self.pack_ns as f64 / tot as f64) * 100.0
        }
    }

    /// Average elements processed per call.
    pub fn avg_batch_elems(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.total_elems as f64 / self.calls as f64
        }
    }

    /// Total wall time across verified kernel, pack/unpack, and fallback paths (`ns`).
    pub fn total_ns(&self) -> u64 {
        self.kernel_ns
            .saturating_add(self.pack_ns)
            .saturating_add(self.fallback_ns)
    }

    /// Average nanoseconds per call (`kernel + fallback`).
    pub fn avg_call_ns(&self) -> f64 {
        let total_calls = self.calls.saturating_add(self.fallback_calls);
        if total_calls == 0 {
            0.0
        } else {
            self.kernel_ns.saturating_add(self.fallback_ns) as f64 / total_calls as f64
        }
    }

    /// Ratio of worst single-call latency (`max_call_ns`) to average call latency.
    /// Ratios `> 5.0` (with at least 8 calls) indicate sudden frame-stutter spikes.
    pub fn spike_ratio(&self) -> f64 {
        let avg = self.avg_call_ns();
        if avg <= 0.0 {
            0.0
        } else {
            self.max_call_ns as f64 / avg
        }
    }

    /// Automated 1-line weak-spot diagnosis.
    pub fn diagnosis(&self) -> &'static str {
        if self.fallback_calls > 0 && self.calls == 0 {
            "WARN: 100% scalar fallback (CPU lacks required SIMD features or variant missing)"
        } else if self.calls == 0 {
            "IDLE: no calls recorded"
        } else if self.fallback_calls > self.calls / 4 {
            "WARN: frequent scalar fallback (>25% of calls)"
        } else if self.pack_share_pct() > 55.0 {
            "BOTTLENECK: pack/unpack >55% of time (use AoSoa16 or keep host arrays SoA)"
        } else if self.calls >= 8 && self.spike_ratio() > 5.0 {
            "SPIKE: worst call >5x average (check allocations, cache misses, or tail wakeups)"
        } else if self.total_elems > 0 && self.avg_batch_elems() < 16.0 {
            "WARN: tiny average batch (<16 elems/call; consider batching or scalar)"
        } else {
            "HEALTHY: kernel-bound SIMD execution"
        }
    }

    /// Format a crisp single-line summary report.
    pub fn format_line(&self) -> String {
        let tot_ns_per_elem = self.kernel_ns_per_elem() + self.pack_ns_per_elem();
        format!(
            "{}: calls={} elems={} avg_batch={:.1} | total={:.2} ns/el (kernel={:.2} ns [{:.0}%], pack={:.2} ns [{:.0}%]) | max={:.1} us | fallbacks={} | {}",
            self.name,
            self.calls,
            self.total_elems,
            self.avg_batch_elems(),
            tot_ns_per_elem,
            self.kernel_ns_per_elem(),
            100.0 - self.pack_share_pct(),
            self.pack_ns_per_elem(),
            self.pack_share_pct(),
            self.max_call_ns as f64 / 1000.0,
            self.fallback_calls,
            self.diagnosis(),
        )
    }
}

impl KernelStats {
    /// Create a fresh zeroed stats collector for `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            calls: AtomicU64::new(0),
            total_elems: AtomicU64::new(0),
            kernel_ns: AtomicU64::new(0),
            pack_ns: AtomicU64::new(0),
            max_call_ns: AtomicU64::new(0),
            fallback_calls: AtomicU64::new(0),
            fallback_ns: AtomicU64::new(0),
        }
    }

    /// Record one verified kernel invocation (`elems` processed in `elapsed_ns`).
    #[inline]
    pub fn record_call(&self, elems: u64, elapsed_ns: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.total_elems.fetch_add(elems, Ordering::Relaxed);
        self.kernel_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        self.max_call_ns.fetch_max(elapsed_ns, Ordering::Relaxed);
    }

    /// Record caller-side gather/scatter or AoS↔SoA packing time in nanoseconds.
    #[inline]
    pub fn record_pack(&self, elapsed_ns: u64) {
        self.pack_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    /// Record a plain non-SIMD Rust phase (e.g. `solve_edges`, `collide`) for ranked frame profiling.
    #[inline]
    pub fn record_phase(&self, elapsed_ns: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.kernel_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        self.max_call_ns.fetch_max(elapsed_ns, Ordering::Relaxed);
    }

    /// Record a scalar fallback execution (helps detect unexpected CPU/contract fallbacks).
    #[inline]
    pub fn record_fallback(&self, elapsed_ns: u64) {
        self.fallback_calls.fetch_add(1, Ordering::Relaxed);
        self.fallback_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    /// Reset all counters to zero.
    pub fn reset(&self) {
        self.calls.store(0, Ordering::Relaxed);
        self.total_elems.store(0, Ordering::Relaxed);
        self.kernel_ns.store(0, Ordering::Relaxed);
        self.pack_ns.store(0, Ordering::Relaxed);
        self.max_call_ns.store(0, Ordering::Relaxed);
        self.fallback_calls.store(0, Ordering::Relaxed);
        self.fallback_ns.store(0, Ordering::Relaxed);
    }

    /// Capture an immutable [`StatsSnapshot`].
    pub fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            name: self.name.clone(),
            calls: self.calls.load(Ordering::Relaxed),
            total_elems: self.total_elems.load(Ordering::Relaxed),
            kernel_ns: self.kernel_ns.load(Ordering::Relaxed),
            pack_ns: self.pack_ns.load(Ordering::Relaxed),
            max_call_ns: self.max_call_ns.load(Ordering::Relaxed),
            fallback_calls: self.fallback_calls.load(Ordering::Relaxed),
            fallback_ns: self.fallback_ns.load(Ordering::Relaxed),
        }
    }

    /// Format a crisp single-line report with automated weak-spot diagnosis.
    pub fn report(&self) -> String {
        self.snapshot().format_line()
    }
}

/// Multi-kernel + plain-Rust-phase profiler table.
///
/// Register each kernel or frame phase once (`register` / `phase`), record timings lock-free via
/// the returned `Arc<KernelStats>`, and call [`StatsTable::report`] to print every phase ranked
/// from biggest frame-time hog to smallest, with automated hole flags (`DOMINANT`, `SPIKE`,
/// `PACK-BOUND`, `FALLBACK`).
#[derive(Debug, Default)]
pub struct StatsTable {
    entries: Mutex<Vec<Arc<KernelStats>>>,
}

impl StatsTable {
    /// Create an empty profiler table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register (or return an existing) named kernel/phase counter.
    pub fn register(&self, name: &str) -> Arc<KernelStats> {
        let mut guard = self.entries.lock().unwrap();
        if let Some(existing) = guard.iter().find(|e| e.name == name) {
            return Arc::clone(existing);
        }
        let stats = Arc::new(KernelStats::new(name));
        guard.push(Arc::clone(&stats));
        stats
    }

    /// Alias for [`Self::register`] when tracking a non-SIMD Rust phase.
    pub fn phase(&self, name: &str) -> Arc<KernelStats> {
        self.register(name)
    }

    /// Reset all counters in this table.
    pub fn reset_all(&self) {
        for entry in self.entries.lock().unwrap().iter() {
            entry.reset();
        }
    }

    /// Capture snapshots of all entries sorted descending by total wall time (`ns`).
    pub fn ranked_snapshots(&self) -> Vec<StatsSnapshot> {
        let mut snaps: Vec<StatsSnapshot> = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .map(|e| e.snapshot())
            .collect();
        snaps.sort_by(|a, b| b.total_ns().cmp(&a.total_ns()));
        snaps
    }

    /// Format a ranked multi-line hotspot report flagging dominant phases, tail spikes, and pack overhead.
    pub fn report(&self) -> String {
        let snaps = self.ranked_snapshots();
        let grand_total: u64 = snaps
            .iter()
            .map(StatsSnapshot::total_ns)
            .fold(0u64, u64::saturating_add);
        let mut out = format!(
            "=== kproof StatsTable ({} entries, total {:.3} ms) ===\n",
            snaps.len(),
            grand_total as f64 / 1e6
        );
        for s in &snaps {
            let tot = s.total_ns();
            let share = if grand_total == 0 {
                0.0
            } else {
                (tot as f64 / grand_total as f64) * 100.0
            };
            let flag = if s.fallback_calls > 0 && s.calls == 0 {
                "FALLBACK(100%)"
            } else if s.pack_share_pct() > 55.0 {
                "PACK-BOUND"
            } else if s.calls >= 8 && s.spike_ratio() > 5.0 {
                "SPIKE(>5x)"
            } else if share > 40.0 && snaps.len() > 1 {
                "DOMINANT(>40%)"
            } else if s.total_elems > 0 && s.avg_batch_elems() < 16.0 {
                "TINY-BATCH"
            } else {
                "OK"
            };
            let detail = if s.total_elems > 0 {
                format!(
                    "{:.2} ns/el (k={:.0}%, p={:.0}%)",
                    s.kernel_ns_per_elem() + s.pack_ns_per_elem(),
                    100.0 - s.pack_share_pct(),
                    s.pack_share_pct()
                )
            } else {
                format!(
                    "avg={:.1}us max={:.1}us ({:.1}x)",
                    s.avg_call_ns() / 1e3,
                    s.max_call_ns as f64 / 1e3,
                    s.spike_ratio()
                )
            };
            out.push_str(&format!(
                "  {:5.1}%  {:>8.3} ms  {:<26} calls={:<6} {}  [{}]\n",
                share,
                tot as f64 / 1e6,
                s.name,
                s.calls.saturating_add(s.fallback_calls),
                detail,
                flag
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_table_report_saturates_huge_ns_and_flags() {
        let tbl = StatsTable::new();
        let a = tbl.register("huge_a");
        let b = tbl.register("huge_b");
        a.record_call(100, u64::MAX - 10);
        b.record_call(100, 100);
        let rpt = tbl.report();
        assert!(rpt.contains("huge_a") && rpt.contains("huge_b"));
        let fb = tbl.register("fb_only");
        fb.record_fallback(50);
        let rpt2 = tbl.report();
        assert!(rpt2.contains("FALLBACK(100%)"));
        tbl.reset_all();
        assert_eq!(a.snapshot().calls, 0);
    }
}
