//! The ordering guarantees of an event stream.
//!
//! `AGENT_SESSION_MODEL.md` §9 states five rules, and this module is their
//! executable form:
//!
//! 1. events in one session stream carry a **monotonically increasing**
//!    sequence number;
//! 2. the events of a single request are **totally ordered** within that
//!    request;
//! 3. the lifecycle events are **totally ordered** within the session;
//! 4. the events of **different sessions have no ordering relationship**;
//! 5. the stream is **append-only**, and a closed session's stream is
//!    retained read-only.
//!
//! # How the rules hold together
//!
//! Rule 1 is the load-bearing one: a single total order per session makes
//! rules 2 and 3 consequences rather than separate mechanisms. Every event
//! of a session — whatever its scope — is appended to that session's
//! sequence, so any subset of the stream is totally ordered.
//!
//! Rule 4 holds because the sequence counter is **owned by the session**.
//! Two sessions count independently, each starting at one, and nothing in
//! this crate compares the two streams. There is no global clock of events
//! and no global counter to imply an order that does not exist.
//!
//! # Checking a stream
//!
//! [`check`] verifies the rules that can be verified from the events
//! themselves. Rule 4 is not verifiable from the events — it is a property
//! of the *absence* of a comparison — and is asserted by the absence of any
//! cross-session ordering operation in this crate.

use crate::event::{Event, EventKind};

/// A session's monotonic sequence counter.
///
/// The counter belongs to the session, not to the process: two sessions
/// count independently, which is why their events have no ordering
/// relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sequence {
    next: u64,
}

impl Sequence {
    /// A counter whose first issued number is one.
    pub fn new() -> Sequence {
        Sequence { next: 1 }
    }

    /// Issues the next sequence number.
    pub fn issue(&mut self) -> u64 {
        let issued = self.next;
        self.next += 1;
        issued
    }

    /// The number the next call will issue, without issuing it.
    pub fn peek(&self) -> u64 {
        self.next
    }
}

/// A way in which a stream violates an ordering guarantee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderingViolation {
    /// The sequence numbers did not strictly increase.
    NonMonotonic {
        /// The sequence number of the preceding event.
        previous: u64,
        /// The sequence number of the offending event.
        current: u64,
    },
    /// Two events carry the same sequence number.
    Duplicate {
        /// The repeated sequence number.
        sequence: u64,
    },
    /// An event that names a request carries no request id.
    MissingRequestScope {
        /// The sequence number of the offending event.
        sequence: u64,
    },
}

impl std::fmt::Display for OrderingViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrderingViolation::NonMonotonic { previous, current } => write!(
                f,
                "the sequence did not increase: {previous} was followed by {current}"
            ),
            OrderingViolation::Duplicate { sequence } => {
                write!(f, "the sequence number {sequence} appears twice")
            }
            OrderingViolation::MissingRequestScope { sequence } => {
                write!(f, "the event at sequence {sequence} names no request")
            }
        }
    }
}

impl std::error::Error for OrderingViolation {}

/// The sequence numbers of the events, in stream order.
pub fn event_sequences(events: &[Event]) -> Vec<u64> {
    events.iter().map(|event| event.sequence).collect()
}

/// Whether the sequence numbers strictly increase.
pub fn sequences_increase(sequences: &[u64]) -> bool {
    sequences.windows(2).all(|pair| pair[0] < pair[1])
}

/// The events of one request, in stream order.
pub fn request_events<'a>(events: &'a [Event], request_id: &str) -> Vec<&'a Event> {
    events
        .iter()
        .filter(|event| {
            event
                .request_id
                .as_deref()
                .is_some_and(|owned| owned == request_id)
        })
        .collect()
}

/// The lifecycle events, in stream order.
pub fn lifecycle_events(events: &[Event]) -> Vec<&Event> {
    events
        .iter()
        .filter(|event| event.kind == EventKind::SessionLifecycle)
        .collect()
}

/// Checks the ordering rules that the events themselves can show.
///
/// Verifies that the sequence numbers strictly increase across the stream,
/// that no sequence number is repeated, and that every request-scoped event
/// names the request it belongs to.
pub fn check(events: &[Event]) -> Result<(), Vec<OrderingViolation>> {
    let mut violations: Vec<OrderingViolation> = Vec::new();

    for pair in events.windows(2) {
        let previous = pair[0].sequence;
        let current = pair[1].sequence;
        if current == previous {
            violations.push(OrderingViolation::Duplicate { sequence: current });
        } else if current < previous {
            violations.push(OrderingViolation::NonMonotonic { previous, current });
        }
    }

    for event in events {
        if event.kind.is_request_scoped() && event.request_id.is_none() {
            violations.push(OrderingViolation::MissingRequestScope {
                sequence: event.sequence,
            });
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}
