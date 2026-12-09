//! The documents the interface hands out, besides the result.
//!
//! * [`SessionDocument`] — `nova.session/1`, the read-back view of a
//!   session (identity, state, grants, envelope, counters);
//! * [`SessionReport`] — the final accounting report of
//!   `AGENT_SESSION_MODEL.md` §10, as returned by `close_session`;
//! * [`EventStream`] — `nova.events/1`, an owned, read-only snapshot of a
//!   request's events (never a mutable reference to the session's stream);
//! * [`IrInspection`] — `nova.ir/1`, the read-only rendering of the
//!   validated plan (never IR, never `.nir`).

use std::fmt;

use nova_canonical::Value;
use nova_events::Event;
use nova_session::{AccountingReport, Session, SessionState};

/// The schema identifier of the session document.
pub const SESSION_SCHEMA_ID: &str = "nova.session/1";

/// The schema identifier of the event stream document.
pub const EVENTS_SCHEMA_ID: &str = "nova.events/1";

/// The schema identifier of the IR inspection document.
pub const IR_SCHEMA_ID: &str = "nova.ir/1";

/// A read-only view of a session (`nova.session/1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionDocument {
    /// The session's stable identifier, as the interface issued it.
    pub session_id: String,
    /// The session's lifecycle state, exactly as published.
    pub state: SessionState,
    /// The granted effects, as names, sorted.
    pub effects: Vec<String>,
    /// The envelope, once declared: (mem_bytes, threads, wall_ms, temp_file_bytes).
    pub envelope: (u64, u32, u64, u64),
    /// The counters of the session: (accepted, rejected, completed, failed, cancelled, operations_executed).
    pub counters: (u64, u64, u64, u64, u64, u64),
}

impl SessionDocument {
    pub(crate) fn from_session(session: &Session, session_id: &str) -> SessionDocument {
        let grants = session.grants();
        let mut effects: Vec<String> = grants
            .effects()
            .iter()
            .map(|effect| effect.as_str().to_owned())
            .collect();
        effects.sort_unstable();

        let envelope = session
            .envelope()
            .copied()
            .unwrap_or(nova_session::ResourceEnvelope {
                mem_bytes: 0,
                threads: 0,
                wall_ms: 0,
                temp_file_bytes: 0,
            });
        let counters = session.counters();

        SessionDocument {
            session_id: session_id.to_owned(),
            state: session.state(),
            effects,
            envelope: (
                envelope.mem_bytes,
                envelope.threads,
                envelope.wall_ms,
                envelope.temp_file_bytes,
            ),
            counters: (
                counters.accepted,
                counters.rejected,
                counters.completed,
                counters.failed,
                counters.cancelled,
                counters.operations_executed,
            ),
        }
    }

    /// The document as a canonical value.
    pub fn to_value(&self) -> Value {
        let (mem_bytes, threads, wall_ms, temp_file_bytes) = self.envelope;
        Value::object([
            (
                "schema".to_owned(),
                Value::string(SESSION_SCHEMA_ID),
            ),
            ("session_id".to_owned(), Value::string(self.session_id.clone())),
            (
                "state".to_owned(),
                Value::string(self.state.as_str()),
            ),
            (
                "effects".to_owned(),
                Value::Array(self.effects.iter().map(|effect| Value::string(effect.clone())).collect()),
            ),
            (
                "envelope".to_owned(),
                Value::object([
                    ("mem_bytes".to_owned(), Value::Int(mem_bytes as i64)),
                    ("threads".to_owned(), Value::Int(i64::from(threads))),
                    ("wall_ms".to_owned(), Value::Int(wall_ms as i64)),
                    (
                        "temp_file_bytes".to_owned(),
                        Value::Int(temp_file_bytes as i64),
                    ),
                ]),
            ),
            (
                "counters".to_owned(),
                Value::object([
                    ("accepted".to_owned(), Value::Int(self.counters.0 as i64)),
                    ("rejected".to_owned(), Value::Int(self.counters.1 as i64)),
                    ("completed".to_owned(), Value::Int(self.counters.2 as i64)),
                    ("failed".to_owned(), Value::Int(self.counters.3 as i64)),
                    ("cancelled".to_owned(), Value::Int(self.counters.4 as i64)),
                    (
                        "operations_executed".to_owned(),
                        Value::Int(self.counters.5 as i64),
                    ),
                ]),
            ),
        ])
    }
}

/// The final accounting report of a session, as `close_session` returns it.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionReport {
    /// The session's id, as the interface issued it.
    pub session_id: String,
    /// The accounting the session produced while it lived.
    pub accounting: AccountingReport,
}

impl SessionReport {
    /// The report as a canonical value, carrying `nova.session/1`.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "schema".to_owned(),
                Value::string(SESSION_SCHEMA_ID),
            ),
            (
                "session_id".to_owned(),
                Value::string(self.session_id.clone()),
            ),
            ("report".to_owned(), self.accounting.to_value()),
        ])
    }
}

/// An owned, read-only snapshot of a request's event stream
/// (`nova.events/1`).
///
/// The caller receives the events as values, in the stream's single total
/// order; the session's live stream is never exposed, so a consumer cannot
/// mutate it, drop events, or interfere with the producer.
#[derive(Debug, Clone, PartialEq)]
pub struct EventStream {
    /// The request the stream belongs to.
    pub request_id: String,
    /// The events, in sequence order.
    pub events: Vec<Event>,
}

impl EventStream {
    /// The document as a canonical value.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "schema".to_owned(),
                Value::string(EVENTS_SCHEMA_ID),
            ),
            (
                "request_id".to_owned(),
                Value::string(self.request_id.clone()),
            ),
            (
                "events".to_owned(),
                Value::Array(self.events.iter().map(Event::to_value).collect()),
            ),
        ])
    }

    /// The monotonicity of the snapshot, as the stream guarantees it.
    pub fn sequences_increase(&self) -> bool {
        nova_events::sequences_increase(&nova_events::event_sequences(&self.events))
    }
}

/// The `nova.ir/1` read-only inspection of a validated plan.
#[derive(Debug, Clone, PartialEq)]
pub struct IrInspection {
    /// The canonical value of the inspection document.
    pub value: Value,
}

impl IrInspection {
    /// The inspection as a canonical value.
    pub fn to_value(&self) -> Value {
        self.value.clone()
    }

    /// The inspection as canonical JSON text.
    pub fn to_canonical_string(&self) -> String {
        nova_canonical::to_canonical_string(&self.value)
    }
}

impl fmt::Display for IrInspection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_canonical_string())
    }
}
