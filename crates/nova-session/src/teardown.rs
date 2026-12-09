//! Teardown and the final accounting report.
//!
//! Teardown is **deterministic and complete** (`AGENT_SESSION_MODEL.md`
//! §10). Entering `draining` starts the release sequence: no new submissions
//! are accepted; in-flight work finishes or is cancelled according to the
//! close reason; every reservation is returned to the budget; arenas are
//! reset and pooled buffers returned; file mappings are unmapped; worker
//! threads are released to the pool; temporary files are removed.
//!
//! # The governing rule
//!
//! **Teardown must not leave mappings or threads behind.** A residual
//! mapping, thread or reservation is a defect, and the residual check is a
//! conformance item (`AGENT_SESSION_MODEL.md` §13, CR-S8).
//!
//! W5 releases what it can account for — the reservations — and reports the
//! rest. It maps no memory and starts no thread, so it has none to leak.
//!
//! # The report
//!
//! A **final accounting report** is emitted before `closed`, reporting at
//! minimum: bytes reserved, peak bytes reserved, bytes released, operations
//! executed, wall-clock time consumed, requests accepted, rejected,
//! completed, failed and cancelled, and events emitted.

use nova_canonical::Value;

/// The counters a session keeps while it lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Counters {
    /// The requests that passed admission.
    pub accepted: u64,
    /// The requests refused at admission.
    pub rejected: u64,
    /// The requests that completed.
    pub completed: u64,
    /// The requests that failed.
    pub failed: u64,
    /// The requests that were cancelled.
    pub cancelled: u64,
    /// The admitted requests that reached a terminal outcome — the units of
    /// work the session actually executed.
    pub operations_executed: u64,
}

/// The final accounting report of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccountingReport {
    /// The bytes still reserved when the report was produced.
    pub bytes_reserved: u64,
    /// The peak bytes reserved at any instant.
    pub peak_bytes_reserved: u64,
    /// The bytes released over the session's life.
    pub bytes_released: u64,
    /// The units of work the session executed.
    pub operations_executed: u64,
    /// The elapsed monotonic time the session consumed, in milliseconds.
    pub wall_clock_ms: u64,
    /// The requests that passed admission.
    pub requests_accepted: u64,
    /// The requests refused at admission.
    pub requests_rejected: u64,
    /// The requests that completed.
    pub requests_completed: u64,
    /// The requests that failed.
    pub requests_failed: u64,
    /// The requests that were cancelled.
    pub requests_cancelled: u64,
    /// The events the session emitted.
    pub events_emitted: u64,
}

impl AccountingReport {
    /// Renders the report as a canonical value.
    ///
    /// The report travels as the detail of the session's terminal `completion`
    /// event, so that a client can read the final accounting from the event
    /// stream alone.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "bytes_reserved".to_owned(),
                Value::Int(self.bytes_reserved as i64),
            ),
            (
                "peak_bytes_reserved".to_owned(),
                Value::Int(self.peak_bytes_reserved as i64),
            ),
            (
                "bytes_released".to_owned(),
                Value::Int(self.bytes_released as i64),
            ),
            (
                "operations_executed".to_owned(),
                Value::Int(self.operations_executed as i64),
            ),
            (
                "wall_clock_ms".to_owned(),
                Value::Int(self.wall_clock_ms as i64),
            ),
            (
                "requests_accepted".to_owned(),
                Value::Int(self.requests_accepted as i64),
            ),
            (
                "requests_rejected".to_owned(),
                Value::Int(self.requests_rejected as i64),
            ),
            (
                "requests_completed".to_owned(),
                Value::Int(self.requests_completed as i64),
            ),
            (
                "requests_failed".to_owned(),
                Value::Int(self.requests_failed as i64),
            ),
            (
                "requests_cancelled".to_owned(),
                Value::Int(self.requests_cancelled as i64),
            ),
            (
                "events_emitted".to_owned(),
                Value::Int(self.events_emitted as i64),
            ),
        ])
    }
}
