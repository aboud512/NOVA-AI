//! C7 — diagnostic counters for residual application and tile selection.
//! Always-on relaxed atomics; no behaviour change, no allocations.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Profiling is opt-in: the default inference path pays no `Instant` cost.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| nova_core::env::var("NOVA_DART_PERF").is_some())
}

static APPLY_NS: AtomicU64 = AtomicU64::new(0);
static CONVERT_NS: AtomicU64 = AtomicU64::new(0);
static SELECT_NS: AtomicU64 = AtomicU64::new(0);
static APPLY_CALLS: AtomicU64 = AtomicU64::new(0);
// C17 — additional opt-in phase counters (no cost when profiling is off).
static BASE_NS: AtomicU64 = AtomicU64::new(0);
static TRAVERSE_NS: AtomicU64 = AtomicU64::new(0);
static CACHE_NS: AtomicU64 = AtomicU64::new(0);
static READ_NS: AtomicU64 = AtomicU64::new(0);
static RESIDUAL_NS: AtomicU64 = AtomicU64::new(0);
static SELECT_FAST_CALLS: AtomicU64 = AtomicU64::new(0);
static SELECT_FULL_CALLS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default)]
pub struct ResidualProfile {
    pub apply_ns: u64,
    pub convert_ns: u64,
    pub select_ns: u64,
    pub apply_calls: u64,
    pub base_ns: u64,
    pub traverse_ns: u64,
    pub cache_ns: u64,
    pub read_ns: u64,
    pub residual_ns: u64,
    pub select_fast_calls: u64,
    pub select_full_calls: u64,
}

pub fn snapshot() -> ResidualProfile {
    ResidualProfile {
        apply_ns: APPLY_NS.load(Ordering::Relaxed),
        convert_ns: CONVERT_NS.load(Ordering::Relaxed),
        select_ns: SELECT_NS.load(Ordering::Relaxed),
        apply_calls: APPLY_CALLS.load(Ordering::Relaxed),
        base_ns: BASE_NS.load(Ordering::Relaxed),
        traverse_ns: TRAVERSE_NS.load(Ordering::Relaxed),
        cache_ns: CACHE_NS.load(Ordering::Relaxed),
        read_ns: READ_NS.load(Ordering::Relaxed),
        residual_ns: RESIDUAL_NS.load(Ordering::Relaxed),
        select_fast_calls: SELECT_FAST_CALLS.load(Ordering::Relaxed),
        select_full_calls: SELECT_FULL_CALLS.load(Ordering::Relaxed),
    }
}

pub fn reset() {
    APPLY_NS.store(0, Ordering::Relaxed);
    CONVERT_NS.store(0, Ordering::Relaxed);
    SELECT_NS.store(0, Ordering::Relaxed);
    APPLY_CALLS.store(0, Ordering::Relaxed);
    BASE_NS.store(0, Ordering::Relaxed);
    TRAVERSE_NS.store(0, Ordering::Relaxed);
    CACHE_NS.store(0, Ordering::Relaxed);
    READ_NS.store(0, Ordering::Relaxed);
    RESIDUAL_NS.store(0, Ordering::Relaxed);
    SELECT_FAST_CALLS.store(0, Ordering::Relaxed);
    SELECT_FULL_CALLS.store(0, Ordering::Relaxed);
}

#[inline]
pub fn add_apply(ns: u64) {
    APPLY_NS.fetch_add(ns, Ordering::Relaxed);
    APPLY_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn add_convert(ns: u64) {
    CONVERT_NS.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub fn add_select(ns: u64) {
    SELECT_NS.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub fn add_base(ns: u64) { BASE_NS.fetch_add(ns, Ordering::Relaxed); }
#[inline]
pub fn add_traverse(ns: u64) { TRAVERSE_NS.fetch_add(ns, Ordering::Relaxed); }
#[inline]
pub fn add_cache(ns: u64) { CACHE_NS.fetch_add(ns, Ordering::Relaxed); }
#[inline]
pub fn add_read(ns: u64) { READ_NS.fetch_add(ns, Ordering::Relaxed); }
#[inline]
pub fn add_residual(ns: u64) { RESIDUAL_NS.fetch_add(ns, Ordering::Relaxed); }
#[inline]
pub fn add_select_fast() { SELECT_FAST_CALLS.fetch_add(1, Ordering::Relaxed); }
#[inline]
pub fn add_select_full() { SELECT_FULL_CALLS.fetch_add(1, Ordering::Relaxed); }
