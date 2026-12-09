//! The allocator counters (`MEMORY_ENGINE_SPEC.md` §9).
//!
//! The counters are **observations of the runtime's own bookkeeping** —
//! bytes allocated, bytes released, allocation count, the peak and the
//! outstanding reservations. They are **not measurements**: no time is
//! taken, no throughput is computed, and nothing here is a performance
//! claim.
//!
//! A hook is provided so that the benchmark harness can observe the
//! counters when it eventually runs (Phase 3's harness, `nova-bench`). The
//! hook is an **API only**: no measurement is performed in Phase 4.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

pub use crate::allocator::AllocatorKind;

/// The runtime's allocator counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Metrics {
    allocations: u64,
    bytes_allocated: u64,
    bytes_released: u64,
    outstanding_bytes: u64,
    peak_outstanding_bytes: u64,
    refusals: u64,
    by_kind: BTreeMap<AllocatorKind, u64>,
}

impl Metrics {
    /// Empty counters.
    pub fn new() -> Metrics {
        Metrics::default()
    }

    /// The number of allocations that were granted.
    pub fn allocations(&self) -> u64 {
        self.allocations
    }

    /// The bytes handed out.
    pub fn bytes_allocated(&self) -> u64 {
        self.bytes_allocated
    }

    /// The bytes returned to the budget.
    pub fn bytes_released(&self) -> u64 {
        self.bytes_released
    }

    /// The bytes currently outstanding.
    pub fn outstanding_bytes(&self) -> u64 {
        self.outstanding_bytes
    }

    /// The highest number of bytes outstanding at once.
    pub fn peak_outstanding_bytes(&self) -> u64 {
        self.peak_outstanding_bytes
    }

    /// The number of reservations that were refused.
    pub fn refusals(&self) -> u64 {
        self.refusals
    }

    /// The bytes handed out per allocator family.
    pub fn bytes_by_kind(&self) -> &BTreeMap<AllocatorKind, u64> {
        &self.by_kind
    }

    /// The bytes handed out by one family.
    pub fn bytes_for(&self, kind: AllocatorKind) -> u64 {
        self.by_kind.get(&kind).copied().unwrap_or(0)
    }

    /// Records a granted allocation.
    pub fn record_allocation(&mut self, kind: AllocatorKind, bytes: u64) {
        self.allocations += 1;
        self.bytes_allocated += bytes;
        self.outstanding_bytes += bytes;
        if self.outstanding_bytes > self.peak_outstanding_bytes {
            self.peak_outstanding_bytes = self.outstanding_bytes;
        }
        *self.by_kind.entry(kind).or_insert(0) += bytes;
    }

    /// Records a release.
    pub fn record_release(&mut self, bytes: u64) {
        self.bytes_released += bytes;
        self.outstanding_bytes = self.outstanding_bytes.saturating_sub(bytes);
    }

    /// Records a refusal — a reservation that was not granted.
    pub fn record_refusal(&mut self) {
        self.refusals += 1;
    }
}
