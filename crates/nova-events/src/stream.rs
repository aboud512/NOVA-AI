//! The event stream: a bounded, append-only ring with a monotonic sequence.
//!
//! # The buffer is bounded
//!
//! `NOVA_AGENT_INTERFACE_SPEC.md` §7 requires that a slow consumer of the
//! event stream must not block execution, and that overflow be *reported*
//! rather than dropped silently. The buffer is therefore a **bounded ring** of
//! [`MAX_EVENTS_BUFFERED`] events — the capacity the discovery
//! specification publishes — and an overflow evicts the oldest events and
//! appends a `warning` event carrying `NOVA7008`
//! (`event_buffer_overflow`).
//!
//! The eviction count is exact and exposed: [`EventStream::dropped_events`]
//! counts the evicted events and [`EventStream::overflow_events`] counts the
//! overflow reports. An overflow costs **two** evictions: the oldest event,
//! and the one the warning itself displaces — so that the warning is always
//! observable in the stream. The ring never exceeds its capacity.
//!
//! # The sequence is the session's
//!
//! The stream owns the session's [`Sequence`](crate::order::Sequence). Every
//! event the stream holds — whatever its scope — carries the next number, so
//! the stream is a single total order and every subset of it is totally
//! ordered (`AGENT_SESSION_MODEL.md` §9).
//!
//! # The clock is monotonic
//!
//! The stream measures elapsed time with a [`Clock`]. The production clock
//! is [`SystemClock`], which reads `std::time::Instant` — a **monotonic**
//! source. Nothing here reads a wall clock, and nothing here is random.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use nova_canonical::{to_canonical_string, Value};
use nova_errors::Diagnostic;

use crate::event::{Event, EventKind};
use crate::order::Sequence;

/// The schema identifier of the event document.
pub const SCHEMA_ID: &str = "nova.events/1";

/// The capacity of the event buffer.
///
/// The value is the one the discovery specification publishes as
/// `max_events_buffered` (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5), taken
/// from the constraint catalogue itself so that the two cannot drift.
pub const MAX_EVENTS_BUFFERED: usize = nova_capabilities::constraints::MAX_EVENTS_BUFFERED;

/// The registered code reported when the buffer overflows.
pub const EVENT_BUFFER_OVERFLOW: &str = "NOVA7008";

/// A monotonic source of elapsed milliseconds.
///
/// A clock never reports the time of day. It reports how much time has
/// elapsed since its origin, which is what an event's `at_ms` is.
pub trait Clock: fmt::Debug {
    /// The milliseconds elapsed since the clock's origin.
    fn now_ms(&self) -> u64;
}

/// The production clock: `std::time::Instant`.
///
/// `Instant` is monotonic — it cannot jump backwards and it is not affected
/// by a change of the system clock. It is **not** a wall clock, and no
/// wall clock is read anywhere in this crate.
#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// Starts a clock at the current instant.
    pub fn new() -> SystemClock {
        SystemClock {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> SystemClock {
        SystemClock::new()
    }
}

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }
}

/// A deterministic clock, advanced explicitly.
///
/// The logical clock makes the elapsed-time behaviour of the stream
/// testable without depending on how fast the machine is. Several clones
/// share one counter, so a holder can advance the time its peers observe.
#[derive(Debug, Clone, Default)]
pub struct LogicalClock {
    milliseconds: Arc<AtomicU64>,
}

impl LogicalClock {
    /// A clock at zero.
    pub fn new() -> LogicalClock {
        LogicalClock::default()
    }

    /// Advances the clock by a number of milliseconds.
    pub fn advance(&self, milliseconds: u64) {
        self.milliseconds
            .fetch_add(milliseconds, Ordering::SeqCst);
    }

    /// Sets the clock to an absolute value.
    pub fn set(&self, milliseconds: u64) {
        self.milliseconds.store(milliseconds, Ordering::SeqCst);
    }
}

impl Clock for LogicalClock {
    fn now_ms(&self) -> u64 {
        self.milliseconds.load(Ordering::SeqCst)
    }
}

/// A specification of an event to emit.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventSpec {
    /// The kind of the event.
    pub kind: Option<EventKind>,
    /// The request the event belongs to, absent for a session-scoped event.
    pub request_id: Option<String>,
    /// The pipeline phase, when the event is about one.
    pub phase: Option<String>,
    /// Structured extra facts.
    pub detail: Option<Value>,
    /// A registered error code.
    pub code: Option<&'static str>,
    /// A human-readable message.
    pub message: Option<String>,
    /// The outcome flag, used by a phase end.
    pub ok: Option<bool>,
}

impl EventSpec {
    /// A specification for a kind.
    pub fn kind(kind: EventKind) -> EventSpec {
        EventSpec {
            kind: Some(kind),
            ..EventSpec::default()
        }
    }

    /// Sets the request the event belongs to.
    pub fn request(mut self, request_id: impl Into<String>) -> EventSpec {
        self.request_id = Some(request_id.into());
        self
    }

    /// Sets the pipeline phase.
    pub fn phase(mut self, phase: impl Into<String>) -> EventSpec {
        self.phase = Some(phase.into());
        self
    }

    /// Sets the structured detail.
    pub fn detail(mut self, detail: Value) -> EventSpec {
        self.detail = Some(detail);
        self
    }

    /// Sets the registered error code.
    pub fn code(mut self, code: &'static str) -> EventSpec {
        self.code = Some(code);
        self
    }

    /// Sets the human-readable message.
    pub fn message(mut self, message: impl Into<String>) -> EventSpec {
        self.message = Some(message.into());
        self
    }

    /// Sets the outcome flag.
    pub fn ok(mut self, ok: bool) -> EventSpec {
        self.ok = Some(ok);
        self
    }
}

/// A session's event stream.
#[derive(Debug)]
pub struct EventStream {
    session_id: String,
    clock: Box<dyn Clock>,
    sequence: Sequence,
    session_origin_ms: u64,
    request_origins: BTreeMap<String, u64>,
    buffer: VecDeque<Event>,
    capacity: usize,
    dropped_events: u64,
    overflow_events: u64,
    emitted: u64,
}

impl EventStream {
    /// A stream with the published capacity and the production clock.
    pub fn new(session_id: impl Into<String>) -> EventStream {
        EventStream::with_clock(session_id, Box::new(SystemClock::new()))
    }

    /// A stream with an explicit clock.
    pub fn with_clock(session_id: impl Into<String>, clock: Box<dyn Clock>) -> EventStream {
        let session_id = session_id.into();
        let session_origin_ms = clock.now_ms();
        EventStream {
            session_id,
            clock,
            sequence: Sequence::new(),
            session_origin_ms,
            request_origins: BTreeMap::new(),
            buffer: VecDeque::new(),
            capacity: MAX_EVENTS_BUFFERED,
            dropped_events: 0,
            overflow_events: 0,
            emitted: 0,
        }
    }

    /// The session the stream belongs to.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The buffer's capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The number of events the buffer holds.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether the buffer holds no event.
    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    /// The number of events evicted by overflows.
    pub fn dropped_events(&self) -> u64 {
        self.dropped_events
    }

    /// The number of overflows reported.
    pub fn overflow_events(&self) -> u64 {
        self.overflow_events
    }

    /// The number of events the stream has emitted, including the warnings
    /// the stream generated itself.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The milliseconds elapsed since the stream's origin.
    pub fn now_ms(&self) -> u64 {
        self.clock.now_ms().saturating_sub(self.session_origin_ms)
    }

    /// Records the start of a request.
    ///
    /// The request's events carry an offset **from the request's start**,
    /// which is what `NOVA_AGENT_INTERFACE_SPEC.md` §4.3 specifies. A request
    /// that was never begun falls back to the session's origin.
    pub fn begin_request(&mut self, request_id: &str) {
        let now = self.clock.now_ms();
        self.request_origins
            .insert(request_id.to_owned(), now.saturating_sub(self.session_origin_ms));
    }

    /// The events the buffer holds, oldest first.
    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.buffer.iter()
    }

    /// The events of one request, in stream order.
    pub fn request_events(&self, request_id: &str) -> Vec<&Event> {
        self.buffer
            .iter()
            .filter(|event| {
                event
                    .request_id
                    .as_deref()
                    .is_some_and(|owned| owned == request_id)
            })
            .collect()
    }

    /// Emits an event and returns it.
    pub fn emit(&mut self, spec: EventSpec) -> Event {
        let sequence = self.sequence.issue();
        let now = self.clock.now_ms().saturating_sub(self.session_origin_ms);
        let at_ms = match spec.request_id.as_deref() {
            Some(request_id) => self
                .request_origins
                .get(request_id)
                .copied()
                .map(|origin| now.saturating_sub(origin))
                .unwrap_or(now),
            None => now,
        };

        let mut event = Event::new(
            spec.kind.unwrap_or(EventKind::Progress),
            sequence,
            at_ms,
        );
        event.request_id = spec.request_id;
        event.phase = spec.phase;
        event.detail = spec.detail;
        event.code = spec.code;
        event.message = spec.message;
        event.ok = spec.ok;

        self.push(event.clone());
        event
    }

    /// Appends an event to the ring, reporting an overflow if it happens.
    ///
    /// On overflow the triggering event is appended **before** the warning
    /// the overflow generates, so the retained stream stays monotonic in
    /// the sequence numbers (`AGENT_SESSION_MODEL.md` §9, rule 1). The
    /// warning displaces one more event, so that it is always observable in
    /// the stream, and the ring never exceeds its capacity.
    fn push(&mut self, event: Event) {
        if self.buffer.len() >= self.capacity {
            // The ring is full. The oldest event is evicted and the overflow
            // is reported as a warning event, never dropped silently.
            self.buffer.pop_front();
            self.dropped_events += 1;
            self.overflow_events += 1;

            let dropped = self.dropped_events;
            let capacity = self.capacity;
            let warning = Event::new(EventKind::Warning, self.sequence.issue(), self.now_ms())
                .with_code(EVENT_BUFFER_OVERFLOW)
                .with_message(format!(
                    "the event buffer overflowed: {dropped} events were dropped, \
                     the capacity is {capacity}"
                ))
                .with_detail(Value::object([
                    ("dropped_events".to_owned(), Value::Int(dropped as i64)),
                    ("capacity".to_owned(), Value::Int(capacity as i64)),
                ]));

            self.buffer.pop_front();
            self.dropped_events += 1;
            self.buffer.push_back(event);
            self.emitted += 1;
            self.buffer.push_back(warning);
            self.emitted += 1;
        } else {
            self.buffer.push_back(event);
            self.emitted += 1;
        }
    }

    /// Renders the stream as a `nova.events/1` document.
    ///
    /// The document carries the schema id and the events. The session's
    /// identity is **not** a field of the published document
    /// (`NOVA_AGENT_INTERFACE_SPEC.md` §4.3), so it is not written.
    pub fn to_document(&self) -> Value {
        Value::object([
            ("schema".to_owned(), Value::string(SCHEMA_ID)),
            (
                "events".to_owned(),
                Value::Array(self.buffer.iter().map(Event::to_value).collect()),
            ),
        ])
    }

    /// Renders the events of one request as a `nova.events/1` document.
    ///
    /// This is the published per-request shape: the schema id, the request
    /// id, and that request's events.
    pub fn to_request_document(&self, request_id: &str) -> Value {
        Value::object([
            ("schema".to_owned(), Value::string(SCHEMA_ID)),
            ("request_id".to_owned(), Value::string(request_id)),
            (
                "events".to_owned(),
                Value::Array(
                    self.request_events(request_id)
                        .into_iter()
                        .map(Event::to_value)
                        .collect(),
                ),
            ),
        ])
    }

    /// Renders the stream as canonical JSON text.
    pub fn to_canonical_string(&self) -> String {
        to_canonical_string(&self.to_document())
    }
}

/// Reads a `nova.events/1` document.
///
/// Rejections carry registered codes: `NOVA1010` for a schema id this
/// reader does not implement, `NOVA1006` for a missing field, `NOVA2001`
/// for a field of the wrong type.
pub fn parse_document(document: &Value) -> Result<Vec<Event>, Vec<Diagnostic>> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let object = match document {
        Value::Object(object) => object,
        _ => {
            return Err(vec![
                Diagnostic::new("NOVA2001", "an event document must be a JSON object")
                    .with_path("events"),
            ]);
        }
    };

    match object.get("schema") {
        Some(Value::Str(schema)) if schema == SCHEMA_ID => {}
        Some(Value::Str(schema)) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1010",
                    format!("the schema `{schema}` is not `{SCHEMA_ID}`"),
                )
                .with_path("schema"),
            );
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `schema` field must be a string")
                    .with_path("schema"),
            );
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the event document is missing the `schema` field")
                    .with_path("schema"),
            );
        }
    }

    let events = match object.get("events") {
        Some(Value::Array(entries)) => entries.clone(),
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `events` field must be an array")
                    .with_path("events"),
            );
            Vec::new()
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the event document is missing the `events` field")
                    .with_path("events"),
            );
            Vec::new()
        }
    };

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    let mut parsed: Vec<Event> = Vec::with_capacity(events.len());
    for (index, entry) in events.iter().enumerate() {
        match Event::from_value(entry) {
            Ok(event) => parsed.push(event),
            Err(mut event_diagnostics) => {
                for diagnostic in event_diagnostics.drain(..) {
                    diagnostics.push(diagnostic.with_path(format!("events[{index}]")));
                }
            }
        }
    }

    if diagnostics.is_empty() {
        Ok(parsed)
    } else {
        Err(diagnostics)
    }
}
