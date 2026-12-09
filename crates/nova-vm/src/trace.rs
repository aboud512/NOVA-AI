//! Trace events of the reference interpreter.
//!
//! Two kinds of events carry the audit of an execution — the granularity
//! the brief for this unit asks for: a **region** event (a region was
//! entered, exited, or a bounded iteration happened inside it) and an
//! **op** event (one operation was invoked). Safepoint markers are
//! emitted by both the loop-iteration check and by explicit
//! `safepoint` regions, so a cancel path can always observe them.
//!
//! The trace is deterministic: events are appended in execution order,
//! nothing in them depends on a clock, a random source or an address, and
//! the same module produces the same trace on every run.

use std::fmt;

/// One trace event. `path` is a dotted trail of region indices
/// (`"0"`, `"0.1"`), so the position of every event in the region tree is
/// unambiguous.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceEvent {
    /// A region began executing.
    RegionEntered {
        /// The dotted path of the region.
        path: String,
        /// The region kind (`NOVA_IR_SPEC.md` §5).
        kind: String,
    },
    /// A region finished executing.
    RegionExited {
        /// The dotted path of the region.
        path: String,
        /// The region kind (`NOVA_IR_SPEC.md` §5).
        kind: String,
    },
    /// One operation was invoked inside a region.
    Operation {
        /// The dotted path of the containing region.
        path: String,
        /// The operation id, exactly as published.
        op_id: String,
        /// The index of the operation within its region.
        index: u64,
        /// The provenance records for the op, present only when the
        /// execution was run with provenance attached (`ExecutionOptions::
        /// trace_with_provenance`). Never carries execution semantics; the
        /// list is empty otherwise.
        provenance: Vec<nova_ir::module::OpProvenance>,
    },
    /// A bounded region began an iteration.
    Iteration {
        /// The dotted path of the bounded region.
        path: String,
        /// The zero-based iteration index.
        iteration: u64,
    },
    /// An explicit `safepoint` marker executed, or a bounded iteration
    /// passed a checkpoint.
    Safepoint {
        /// The dotted path of the region carrying the marker.
        path: String,
        /// The iteration during which the marker was observed (`u64::MAX`
        /// for a marker outside a loop).
        iteration: u64,
    },
}

impl TraceEvent {
    /// The event's discriminant as it appears in the canonical report.
    pub fn kind(&self) -> &'static str {
        match self {
            TraceEvent::RegionEntered { .. } => "region_entered",
            TraceEvent::RegionExited { .. } => "region_exited",
            TraceEvent::Operation { .. } => "operation",
            TraceEvent::Iteration { .. } => "iteration",
            TraceEvent::Safepoint { .. } => "safepoint",
        }
    }

    /// The dotted path the event refers to.
    pub fn path(&self) -> &str {
        match self {
            TraceEvent::RegionEntered { path, .. }
            | TraceEvent::RegionExited { path, .. }
            | TraceEvent::Operation { path, .. }
            | TraceEvent::Iteration { path, .. }
            | TraceEvent::Safepoint { path, .. } => path,
        }
    }
}

impl fmt::Display for TraceEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TraceEvent::RegionEntered { path, kind } => write!(f, "region entered {kind} at {path}"),
            TraceEvent::RegionExited { path, kind } => write!(f, "region exited {kind} at {path}"),
            TraceEvent::Operation { path, op_id, index, provenance } => {
                if provenance.is_empty() {
                    write!(f, "operation {op_id} at {path}#{index}")
                } else {
                    write!(f, "operation {op_id} at {path}#{index} ({} provenance)", provenance.len())
                }
            }
            TraceEvent::Iteration { path, iteration } => {
                write!(f, "iteration {iteration} at {path}")
            }
            TraceEvent::Safepoint { path, iteration } => {
                write!(f, "safepoint at {path} (iteration {iteration})")
            }
        }
    }
}

/// An append-only list of trace events.
///
/// There is no removal and no reordering; a trace is written once, in
/// execution order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Trace {
    events: Vec<TraceEvent>,
}

impl Trace {
    /// An empty trace.
    pub fn new() -> Trace {
        Trace { events: Vec::new() }
    }

    /// Appends `event`.
    pub fn push(&mut self, event: TraceEvent) {
        self.events.push(event);
    }

    /// The events, in execution order.
    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    /// The number of events.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}
