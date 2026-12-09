//! Teardown and the final accounting report (`RUNTIME_SPEC.md` §10).
//!
//! Teardown is **deterministic and complete**. The runtime releases
//! every reservation it holds, checks that the ledger is **empty**, and
//! reports what the run cost.
//!
//! # The governing rule
//!
//! **Teardown must not leave a reservation behind.** A residual
//! reservation is a defect, and the residual check is part of the
//! report: `ledger_empty` says whether the accountant holds anything
//! when the report was produced, and `residuals` names what it held.
//!
//! # The report
//!
//! The report **reuses `nova-session`'s `AccountingReport`** — the
//! session model already publishes this shape — and adds the two
//! runtime-specific facts the session model does not carry: the number
//! of allocations the runtime made, and the residual check.
//!
//! `wall_clock_ms` is **zero**: Phase 4 takes no measurement, and the
//! report must not imply one.

#![forbid(unsafe_code)]

use nova_budget::BudgetLevel;
use nova_session::AccountingReport;

use crate::allocator::Allocator;

/// What the teardown reports about the run it closes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RunSummary {
    /// The units of work the run executed.
    pub operations_executed: u64,
    /// The events the run emitted.
    pub events_emitted: u64,
    /// The requests that completed.
    pub requests_completed: u64,
    /// The requests that failed.
    pub requests_failed: u64,
    /// The requests that were cancelled.
    pub requests_cancelled: u64,
}

/// The runtime's final accounting report.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TeardownReport {
    /// The session model's accounting report.
    pub accounting: AccountingReport,
    /// The number of allocations the runtime made.
    pub allocation_count: u64,
    /// Whether the accountant held nothing when the report was
    /// produced.
    pub ledger_empty: bool,
    /// What the accountant still held, if anything.
    pub residuals: Vec<String>,
}

impl TeardownReport {
    /// The bytes still reserved when the report was produced.
    pub fn bytes_reserved(&self) -> u64 {
        self.accounting.bytes_reserved
    }

    /// The peak bytes reserved at any instant.
    pub fn peak_bytes_reserved(&self) -> u64 {
        self.accounting.peak_bytes_reserved
    }

    /// The bytes released over the run's life.
    pub fn bytes_released(&self) -> u64 {
        self.accounting.bytes_released
    }

    /// The number of allocations the runtime made.
    pub fn allocation_count(&self) -> u64 {
        self.allocation_count
    }

    /// The units of work the run executed.
    pub fn operations_executed(&self) -> u64 {
        self.accounting.operations_executed
    }

    /// The events the run emitted.
    pub fn events_emitted(&self) -> u64 {
        self.accounting.events_emitted
    }

    /// The elapsed time the report accounts for — always zero: Phase 4
    /// takes no measurement.
    pub fn wall_clock_ms(&self) -> u64 {
        self.accounting.wall_clock_ms
    }

    /// Whether the accountant held nothing when the report was
    /// produced.
    pub fn ledger_empty(&self) -> bool {
        self.ledger_empty
    }
}

/// Releases every reservation the runtime holds and reports the
/// accounting.
///
/// The release is **total**: every reservation the allocator still
/// holds is returned to the budget, whatever family it belongs to. The
/// report is then produced from the accountant's own snapshot, so the
/// numbers are the accountant's numbers and not a second accounting.
pub fn teardown(allocator: &mut Allocator, summary: RunSummary) -> TeardownReport {
    // Every reservation the allocator still holds is released.
    allocator.release_all();

    let snapshot = allocator.ledger().snapshot();
    let residuals: Vec<String> = snapshot
        .reserved_by_level
        .iter()
        .filter(|(_, bytes)| **bytes != 0)
        .map(|(level, bytes)| format!("{level}: {bytes} bytes are still reserved"))
        .collect();
    let ledger_empty = snapshot.outstanding_reservations == 0 && residuals.is_empty();

    let accounting = AccountingReport {
        // The bytes still reserved. The accountant charges a
        // reservation at **every** level of its path, so the widest
        // level carries the whole: the outstanding bytes are the
        // highest charge, not the sum of the levels.
        bytes_reserved: snapshot
            .reserved_by_level
            .values()
            .copied()
            .max()
            .unwrap_or(0),
        peak_bytes_reserved: snapshot
            .peak_by_level
            .values()
            .copied()
            .max()
            .unwrap_or(0),
        bytes_released: snapshot.bytes_released,
        operations_executed: summary.operations_executed,
        // Phase 4 takes no measurement: the report accounts for no
        // elapsed time.
        wall_clock_ms: 0,
        requests_accepted: summary.requests_completed
            + summary.requests_failed
            + summary.requests_cancelled,
        requests_rejected: 0,
        requests_completed: summary.requests_completed,
        requests_failed: summary.requests_failed,
        requests_cancelled: summary.requests_cancelled,
        events_emitted: summary.events_emitted,
    };

    TeardownReport {
        accounting,
        allocation_count: allocator.metrics().allocations(),
        ledger_empty,
        residuals,
    }
}

/// The bytes the accountant holds at a level.
pub fn reserved_at(allocator: &Allocator, level: BudgetLevel) -> u64 {
    allocator.ledger().reserved_at(level)
}
