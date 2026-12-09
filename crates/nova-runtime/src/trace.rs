//! The runtime's event trace (`RUNTIME_SPEC.md` §9).
//!
//! The kinds are the ones the event model publishes: `phase_start`,
//! `phase_end`, `progress`, `warning`, `error` and the cancellation
//! notice. Every event names the region or operation it belongs to, and
//! the sequence number gives a total order within the run.
//!
//! **No timing**: the trace records *what happened*, never how long it
//! took — the measurement discipline is `P4-W5` and the benchmark
//! harness's.

#![forbid(unsafe_code)]

/// The kind of an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// A region or phase began.
    PhaseStart,
    /// A region or phase ended.
    PhaseEnd,
    /// A unit of work completed.
    Progress,
    /// A condition that did not stop the run.
    Warning,
    /// A failure.
    Error,
    /// The cancellation notice.
    Cancelled,
}

impl EventKind {
    /// The kind's name, as the event model names it.
    pub const fn as_str(self) -> &'static str {
        match self {
            EventKind::PhaseStart => "phase_start",
            EventKind::PhaseEnd => "phase_end",
            EventKind::Progress => "progress",
            EventKind::Warning => "warning",
            EventKind::Error => "error",
            EventKind::Cancelled => "cancelled",
        }
    }
}

/// One event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// The strictly increasing sequence number of the event.
    pub seq: u64,
    /// The event's kind.
    pub kind: EventKind,
    /// The region or operation the event belongs to.
    pub region: String,
    /// A human-readable detail.
    pub detail: String,
}

/// The run's event trace.
#[derive(Debug, Default)]
pub struct Trace {
    events: Vec<Event>,
    next_seq: u64,
}

impl Trace {
    /// An empty trace.
    pub fn new() -> Trace {
        Trace::default()
    }

    /// Appends an event and returns its sequence number.
    pub fn push(&mut self, kind: EventKind, region: impl Into<String>, detail: impl Into<String>) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(Event {
            seq,
            kind,
            region: region.into(),
            detail: detail.into(),
        });
        seq
    }

    /// The events, in order.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// The number of events emitted.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// The events of one kind.
    pub fn of_kind(&self, kind: EventKind) -> Vec<&Event> {
        self.events.iter().filter(|event| event.kind == kind).collect()
    }
}
