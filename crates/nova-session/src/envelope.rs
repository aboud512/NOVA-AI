//! The resource envelope of a session.
//!
//! Each session carries an envelope declared by the client when the session
//! becomes `ready` (`AGENT_SESSION_MODEL.md` §5):
//!
//! | Component | Unit | Meaning |
//! |---|---|---|
//! | memory budget | bytes | the maximum the session may hold reserved at any instant |
//! | thread allowance | count | the maximum worker threads the session may hold concurrently |
//! | wall-clock budget | milliseconds | the maximum elapsed execution time the session may consume |
//! | temporary-file quota | bytes | the maximum size of temporary files the session may create |
//!
//! # The envelope is the agent-facing view of the budget
//!
//! The memory component is the **session level** of the hierarchical budget
//! (`MEMORY_ENGINE_SPEC.md` §4.1): it sits between the process level and the
//! per-request and per-operation levels beneath it. The accounting itself
//! lives in [`nova_budget`]; this crate owns the *logical contract* — which
//! component refused, with which code, and when.
//!
//! # No bytes are touched
//!
//! The envelope is a set of ceilings. Nothing here allocates, maps memory,
//! starts a thread or measures a resident set. `reserved_bytes` is an
//! accounting figure.

use nova_budget::{BudgetLevel, Ledger, ResourceEnvelope as BudgetLimits};

/// The resource envelope of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResourceEnvelope {
    /// The memory the session may hold reserved at any instant, in bytes.
    pub mem_bytes: u64,
    /// The worker threads the session may hold concurrently.
    pub threads: u32,
    /// The elapsed execution time the session may consume, in milliseconds.
    pub wall_ms: u64,
    /// The temporary files the session may create, in bytes.
    pub temp_file_bytes: u64,
}

impl ResourceEnvelope {
    /// An envelope with every component at zero.
    pub fn new() -> ResourceEnvelope {
        ResourceEnvelope::default()
    }

    /// Sets the memory budget.
    pub fn with_memory(mut self, bytes: u64) -> ResourceEnvelope {
        self.mem_bytes = bytes;
        self
    }

    /// Sets the thread allowance.
    pub fn with_threads(mut self, threads: u32) -> ResourceEnvelope {
        self.threads = threads;
        self
    }

    /// Sets the wall-clock budget.
    pub fn with_wall_clock(mut self, milliseconds: u64) -> ResourceEnvelope {
        self.wall_ms = milliseconds;
        self
    }

    /// Sets the temporary-file quota.
    pub fn with_temporary_files(mut self, bytes: u64) -> ResourceEnvelope {
        self.temp_file_bytes = bytes;
        self
    }

    /// The budget ledger this envelope implies.
    ///
    /// The ledger's session level carries the memory budget as its ceiling.
    /// The process level is left unbounded: it belongs to the runtime
    /// instance, not to the session.
    pub fn ledger(&self) -> Ledger {
        let limits = BudgetLimits::new().with_limit(BudgetLevel::Session, self.mem_bytes);
        Ledger::with_envelope(&limits)
    }
}

/// What a session currently holds against its envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EnvelopeUsage {
    /// The bytes reserved across the session's in-flight requests.
    pub mem_bytes: u64,
    /// The threads held across the session's in-flight requests.
    pub threads: u32,
    /// The wall-clock time reserved across the session's in-flight requests.
    pub wall_ms: u64,
    /// The temporary-file bytes reserved across the session's in-flight requests.
    pub temp_file_bytes: u64,
}

impl EnvelopeUsage {
    /// Whether the usage stays within the envelope.
    pub fn fits_within(&self, envelope: &ResourceEnvelope) -> bool {
        self.mem_bytes <= envelope.mem_bytes
            && self.threads <= envelope.threads
            && self.wall_ms <= envelope.wall_ms
            && self.temp_file_bytes <= envelope.temp_file_bytes
    }
}
