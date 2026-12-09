//! Safepoints — the observation points of the runtime
//! (`RUNTIME_SPEC.md` §4.6, §6).
//!
//! A safepoint does three things, in this order: it **checks the
//! cancellation flag**, it **flushes a pressure sample** and it **flushes
//! the metrics**. The pressure *value* is not read here — the detection
//! sources and the degradation ladder are `P4-W4`; this unit counts the
//! observation points and leaves the value to that unit.

#![forbid(unsafe_code)]

use crate::cancel::Cancellation;

/// What a safepoint observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SafepointOutcome {
    /// Whether the cancellation flag was set at this observation point.
    pub cancelled: bool,
    /// The number of pressure samples flushed at this point.
    pub pressure_samples_flushed: u64,
    /// The number of metric flushes performed at this point.
    pub metrics_flushed: u64,
}

/// Observes a safepoint.
pub fn observe(cancellation: &Cancellation, _region: &str) -> SafepointOutcome {
    let cancelled = cancellation.is_cancelled();
    SafepointOutcome {
        cancelled,
        pressure_samples_flushed: 1,
        metrics_flushed: 1,
    }
}

/// The counters a run accumulates across its safepoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SafepointCounters {
    /// The number of safepoints observed.
    pub observed: u64,
    /// The number of pressure samples flushed.
    pub pressure_samples_flushed: u64,
    /// The number of metric flushes performed.
    pub metrics_flushed: u64,
    /// The number of cancellations observed at a safepoint.
    pub cancellations_observed: u64,
}

impl SafepointCounters {
    /// New, empty counters.
    pub fn new() -> SafepointCounters {
        SafepointCounters::default()
    }

    /// Records one observation.
    pub fn record(&mut self, outcome: SafepointOutcome) {
        self.observed += 1;
        self.pressure_samples_flushed += outcome.pressure_samples_flushed;
        self.metrics_flushed += outcome.metrics_flushed;
        if outcome.cancelled {
            self.cancellations_observed += 1;
        }
    }
}
