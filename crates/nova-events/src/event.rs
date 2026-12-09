//! The event model.
//!
//! An event is an observation about a session: a lifecycle transition, an
//! admission outcome, a phase boundary, a progress report, a budget
//! condition, a cancellation, an error or a completion
//! (`AGENT_SESSION_MODEL.md` §9).
//!
//! # The fields
//!
//! | Field | Meaning |
//! |---|---|
//! | `request_id` | the request the event belongs to, absent for a session-scoped event |
//! | `sequence` | the session's monotonic sequence number |
//! | `at_ms` | a **monotonic offset** in milliseconds, never a wall clock |
//! | `kind` | one of the published kinds |
//! | `phase` | the pipeline phase, when the event is about one |
//! | `detail` | structured extra facts |
//! | `code` | a registered error code, when the event reports a condition |
//! | `message` | a human-readable description |
//! | `ok` | the outcome flag of a phase end |
//!
//! # The kinds
//!
//! The eleven kinds of `AGENT_SESSION_MODEL.md` §9 — session lifecycle,
//! request admission (accepted and rejected), phase start and phase end,
//! progress, budget warning, budget exhaustion, cancellation, error and
//! completion — plus the generic **`warning`** kind that
//! `NOVA_AGENT_INTERFACE_SPEC.md` §7 requires for a buffer overflow and
//! that §4.3 shows in its example. The generic warning is how an overflow is
//! reported "rather than dropped silently"; the budget warning is the
//! specific kind for a memory-pressure or degradation advisory
//! (`NOVA4014`, `NOVA4015`).
//!
//! # What an event does not carry
//!
//! An event carries **no wall-clock time**. `at_ms` is an offset measured
//! from the start of the scope that owns the event: the request's start for a
//! request-scoped event, the session's start for a session-scoped one. It is
//! never the time of day, and never a value read from a wall clock.

use nova_canonical::Value;
use nova_errors::Diagnostic;

/// The kind of an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EventKind {
    /// A session lifecycle transition, including a grant change.
    SessionLifecycle,
    /// A request passed admission.
    RequestAccepted,
    /// A request was refused at admission.
    RequestRejected,
    /// A pipeline phase began.
    PhaseStart,
    /// A pipeline phase ended.
    PhaseEnd,
    /// Progress within a phase.
    Progress,
    /// A generic warning, such as a buffer overflow.
    Warning,
    /// A memory-pressure or degradation advisory.
    BudgetWarning,
    /// A budget could not accommodate a request.
    BudgetExhaustion,
    /// The work was cancelled.
    Cancellation,
    /// An error occurred.
    Error,
    /// The work completed.
    Completion,
}

impl EventKind {
    /// Every kind, in the order the session model lists them.
    pub const ALL: [EventKind; 12] = [
        EventKind::SessionLifecycle,
        EventKind::RequestAccepted,
        EventKind::RequestRejected,
        EventKind::PhaseStart,
        EventKind::PhaseEnd,
        EventKind::Progress,
        EventKind::Warning,
        EventKind::BudgetWarning,
        EventKind::BudgetExhaustion,
        EventKind::Cancellation,
        EventKind::Error,
        EventKind::Completion,
    ];

    /// The kind's name exactly as it appears in the `kind` field.
    pub const fn as_str(self) -> &'static str {
        match self {
            EventKind::SessionLifecycle => "session_lifecycle",
            EventKind::RequestAccepted => "request_accepted",
            EventKind::RequestRejected => "request_rejected",
            EventKind::PhaseStart => "phase_start",
            EventKind::PhaseEnd => "phase_end",
            EventKind::Progress => "progress",
            EventKind::Warning => "warning",
            EventKind::BudgetWarning => "budget_warning",
            EventKind::BudgetExhaustion => "budget_exhaustion",
            EventKind::Cancellation => "cancellation",
            EventKind::Error => "error",
            EventKind::Completion => "completion",
        }
    }

    /// Parses a kind name.
    ///
    /// Returns `None` for a name the project does not publish.
    pub fn parse(name: &str) -> Option<EventKind> {
        EventKind::ALL
            .iter()
            .copied()
            .find(|kind| kind.as_str() == name)
    }

    /// Whether the kind belongs to a request rather than to the session.
    pub const fn is_request_scoped(self) -> bool {
        matches!(
            self,
            EventKind::RequestAccepted
                | EventKind::RequestRejected
                | EventKind::PhaseStart
                | EventKind::PhaseEnd
                | EventKind::Progress
                | EventKind::Cancellation
                | EventKind::Completion
        )
    }
}

impl std::fmt::Display for EventKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One event.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    /// The request the event belongs to, absent for a session-scoped event.
    pub request_id: Option<String>,
    /// The session's monotonic sequence number.
    pub sequence: u64,
    /// A monotonic offset in milliseconds — never a wall clock.
    pub at_ms: u64,
    /// The kind of the event.
    pub kind: EventKind,
    /// The pipeline phase the event is about, when it is about one.
    pub phase: Option<String>,
    /// Structured extra facts about the event.
    pub detail: Option<Value>,
    /// A registered error code, when the event reports a condition.
    pub code: Option<&'static str>,
    /// A human-readable description.
    pub message: Option<String>,
    /// The outcome flag, used by a phase end.
    pub ok: Option<bool>,
}

impl Event {
    /// Builds an event with only its mandatory fields.
    pub fn new(kind: EventKind, sequence: u64, at_ms: u64) -> Event {
        Event {
            request_id: None,
            sequence,
            at_ms,
            kind,
            phase: None,
            detail: None,
            code: None,
            message: None,
            ok: None,
        }
    }

    /// Sets the request the event belongs to.
    pub fn with_request(mut self, request_id: impl Into<String>) -> Event {
        self.request_id = Some(request_id.into());
        self
    }

    /// Sets the pipeline phase.
    pub fn with_phase(mut self, phase: impl Into<String>) -> Event {
        self.phase = Some(phase.into());
        self
    }

    /// Sets the structured detail.
    pub fn with_detail(mut self, detail: Value) -> Event {
        self.detail = Some(detail);
        self
    }

    /// Sets the registered error code.
    pub fn with_code(mut self, code: &'static str) -> Event {
        self.code = Some(code);
        self
    }

    /// Sets the human-readable message.
    pub fn with_message(mut self, message: impl Into<String>) -> Event {
        self.message = Some(message.into());
        self
    }

    /// Sets the outcome flag.
    pub fn with_ok(mut self, ok: bool) -> Event {
        self.ok = Some(ok);
        self
    }

    /// Renders the event as a canonical value.
    ///
    /// The field names are the ones `NOVA_AGENT_INTERFACE_SPEC.md` §4.3
    /// publishes. An absent optional field is **omitted**, not written as
    /// `null`, so the rendering matches the published example exactly.
    pub fn to_value(&self) -> Value {
        let mut entries: Vec<(String, Value)> = Vec::with_capacity(9);
        entries.push(("kind".to_owned(), Value::string(self.kind.as_str())));
        entries.push(("sequence".to_owned(), Value::Int(self.sequence as i64)));
        entries.push(("at_ms".to_owned(), Value::Int(self.at_ms as i64)));
        if let Some(request_id) = &self.request_id {
            entries.push(("request_id".to_owned(), Value::string(request_id)));
        }
        if let Some(phase) = &self.phase {
            entries.push(("phase".to_owned(), Value::string(phase)));
        }
        if let Some(detail) = &self.detail {
            entries.push(("detail".to_owned(), detail.clone()));
        }
        if let Some(code) = self.code {
            entries.push(("code".to_owned(), Value::string(code)));
        }
        if let Some(message) = &self.message {
            entries.push(("message".to_owned(), Value::string(message)));
        }
        if let Some(ok) = self.ok {
            entries.push(("ok".to_owned(), Value::Bool(ok)));
        }
        Value::object(entries)
    }

    /// Reads an event from a canonical value.
    ///
    /// Every rejection carries a registered code:
    ///
    /// * `NOVA1006` — a required field is absent;
    /// * `NOVA1003` — the `kind` names a value the project does not publish;
    /// * `NOVA2001` — a field has the wrong type.
    pub fn from_value(document: &Value) -> Result<Event, Vec<Diagnostic>> {
        let mut diagnostics: Vec<Diagnostic> = Vec::new();

        let object = match document {
            Value::Object(object) => object,
            _ => {
                return Err(vec![Diagnostic::new(
                    "NOVA2001",
                    "an event must be a JSON object",
                )
                .with_path("event")]);
            }
        };

        let kind = match object.get("kind") {
            Some(Value::Str(name)) => match EventKind::parse(name) {
                Some(kind) => Some(kind),
                None => {
                    diagnostics.push(
                        Diagnostic::new(
                            "NOVA1003",
                            format!("`{name}` is not a published event kind"),
                        )
                        .with_path("event.kind"),
                    );
                    None
                }
            },
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `kind` field must be a string")
                        .with_path("event.kind"),
                );
                None
            }
            None => {
                diagnostics.push(
                    Diagnostic::new("NOVA1006", "the event is missing the `kind` field")
                        .with_path("event.kind"),
                );
                None
            }
        };

        let sequence = match object.get("sequence") {
            Some(Value::Int(value)) => Some(*value as u64),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `sequence` field must be an integer")
                        .with_path("event.sequence"),
                );
                None
            }
            None => {
                diagnostics.push(
                    Diagnostic::new("NOVA1006", "the event is missing the `sequence` field")
                        .with_path("event.sequence"),
                );
                None
            }
        };

        let at_ms = match object.get("at_ms") {
            Some(Value::Int(value)) => Some(*value as u64),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `at_ms` field must be an integer")
                        .with_path("event.at_ms"),
                );
                None
            }
            None => {
                diagnostics.push(
                    Diagnostic::new("NOVA1006", "the event is missing the `at_ms` field")
                        .with_path("event.at_ms"),
                );
                None
            }
        };

        let request_id = match object.get("request_id") {
            Some(Value::Str(value)) => Some(value.clone()),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `request_id` field must be a string")
                        .with_path("event.request_id"),
                );
                None
            }
            None => None,
        };

        let phase = match object.get("phase") {
            Some(Value::Str(value)) => Some(value.clone()),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `phase` field must be a string")
                        .with_path("event.phase"),
                );
                None
            }
            None => None,
        };

        let detail = object.get("detail").cloned();

        let code = match object.get("code") {
            Some(Value::Str(value)) => {
                // The code is taken from the registry, so the event always
                // carries a published code — and a `&'static str` that does
                // not borrow from the document.
                match nova_errors::lookup(value) {
                    Some(entry) => Some(entry.code),
                    None => {
                        diagnostics.push(
                            Diagnostic::new(
                                "NOVA1003",
                                format!("`{value}` is not a registered error code"),
                            )
                            .with_path("event.code"),
                        );
                        None
                    }
                }
            }
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `code` field must be a string")
                        .with_path("event.code"),
                );
                None
            }
            None => None,
        };

        let message = match object.get("message") {
            Some(Value::Str(value)) => Some(value.clone()),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `message` field must be a string")
                        .with_path("event.message"),
                );
                None
            }
            None => None,
        };

        let ok = match object.get("ok") {
            Some(Value::Bool(value)) => Some(*value),
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new("NOVA2001", "the `ok` field must be a boolean")
                        .with_path("event.ok"),
                );
                None
            }
            None => None,
        };

        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }

        Ok(Event {
            request_id,
            sequence: sequence.unwrap_or(0),
            at_ms: at_ms.unwrap_or(0),
            kind: kind.unwrap_or(EventKind::Progress),
            phase,
            detail,
            code,
            message,
            ok,
        })
    }
}
