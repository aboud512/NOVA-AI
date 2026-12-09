//! The `nova.events/1` event stream.
//!
//! Every session has an event stream (`AGENT_SESSION_MODEL.md` §9). It is
//! the observable record of what happened to the session: its lifecycle
//! transitions, the admission of its requests, the phases they went through,
//! the progress they made, the budget conditions they hit, their
//! cancellations, their errors and their completions.
//!
//! # The ordering guarantees
//!
//! | # | Rule | Where it lives |
//! |---|---|---|
//! | 1 | the sequence numbers of one session's stream increase monotonically | [`order::Sequence`], [`order::check`] |
//! | 2 | the events of one request are totally ordered within that request | [`order::request_events`] |
//! | 3 | the lifecycle events are totally ordered within the session | [`order::lifecycle_events`] |
//! | 4 | the events of different sessions have **no** ordering relationship | the counter belongs to the session |
//! | 5 | the stream is append-only | [`EventStream::emit`] never rewrites an event |
//!
//! # The buffer is bounded
//!
//! The stream is a bounded ring of [`MAX_EVENTS_BUFFERED`] events — the
//! capacity the discovery specification publishes — and an overflow is
//! **reported** as a `warning` event carrying `NOVA7008`, never dropped
//! silently (`NOVA_AGENT_INTERFACE_SPEC.md` §7).
//!
//! # No wall clock, no randomness
//!
//! `at_ms` is a **monotonic offset**: from the request's start for a
//! request-scoped event, from the session's start for a session-scoped one.
//! The production clock reads `std::time::Instant`, which is monotonic and
//! is not affected by a change of the system clock. Nothing in this crate
//! reads a wall clock, and nothing in it is random.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own `nova-types`, `nova-canonical`,
//! `nova-errors` and `nova-capabilities` crates. No external crate, and no
//! `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod event;
pub mod order;
pub mod stream;

pub use event::{Event, EventKind};
pub use order::{
    check, event_sequences, lifecycle_events, request_events, sequences_increase,
    OrderingViolation, Sequence,
};
pub use stream::{
    parse_document, Clock, EventSpec, EventStream, LogicalClock, SystemClock,
    EVENT_BUFFER_OVERFLOW, MAX_EVENTS_BUFFERED, SCHEMA_ID,
};
