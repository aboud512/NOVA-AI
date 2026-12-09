//! The session: a logical lifetime bound to grants, an envelope and events.
//!
//! A session is the container in which an agent's interactions happen. It
//! owns an identity, a capability manifest, a resource envelope, a
//! cancellation scope and an event stream (`AGENT_SESSION_MODEL.md` §1).
//!
//! # What a session is, and is not
//!
//! A session is **not** a process, a container or a thread. It spans an
//! arbitrary number of requests, and its lifetime is independent of any
//! individual request's lifetime. Nothing in this crate starts a thread,
//! maps memory, allocates a buffer or executes work: the session is the
//! **logical** lifetime, and the accounting that goes with it.
//!
//! # The lifecycle
//!
//! ```text
//! created → capabilities granted → ready ⇄ busy → draining → closed
//! ```
//!
//! A closed session **cannot be reopened**; resumption is a property of
//! checkpoints (`.nvc`).
//!
//! # Isolation
//!
//! Every session owns its grants, its envelope, its budget ledger, its
//! cancellation token and its event stream. There is **no shared mutable
//! state between sessions**, and NOVA provides no cross-session
//! shared-memory channel (`AGENT_SESSION_MODEL.md` §6).
//!
//! # Role separation
//!
//! The **Agent Host** (outside NOVA) creates sessions, issues grants and
//! manages their lifetime; **NOVA** enforces the capability manifest that
//! travels with a submission, enforces budgets, and emits the events
//! (ADR-0026). A client cannot promote itself to issuer.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own `nova-types`, `nova-errors`,
//! `nova-canonical`, `nova-request`, `nova-budget` and `nova-events` crates.
//! No external crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod admission;
pub mod cancel;
pub mod envelope;
pub mod grants;
pub mod lifecycle;
pub mod teardown;

use std::collections::{BTreeMap, BTreeSet};

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ReservationId};
use nova_canonical::Value;
use nova_events::{Clock, EventKind, EventSpec, EventStream};
use nova_request::Intent;
use nova_types::Effect;

pub use admission::{
    AdmissionRejection, AdmissionRequest, BUDGET_CHARGE_EXCEEDED, CAPABILITY_NOT_GRANTED,
    FILESYSTEM_SCOPE_VIOLATION, MANIFEST_EXCEEDS_GRANTS, MEMORY_BUDGET_EXCEEDED,
    NETWORK_NOT_PERMITTED, SESSION_CLOSED, THREAD_LIMIT_EXCEEDED, UNSAFE_NOT_PERMITTED,
    WALL_CLOCK_EXCEEDED,
};
pub use cancel::{CancellationScope, CancellationToken, CANCELLED};
pub use envelope::{EnvelopeUsage, ResourceEnvelope};
pub use grants::{GrantError, GrantManifest, Grants};
pub use lifecycle::{is_allowed, refusal_reason, SessionId, SessionState, TransitionError};
pub use teardown::{AccountingReport, Counters};

/// A refusal to perform a session operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionError {
    /// The registered code.
    pub code: &'static str,
    /// A human-readable description.
    pub message: String,
}

impl SessionError {
    /// Builds a refusal.
    pub fn new(code: &'static str, message: impl Into<String>) -> SessionError {
        SessionError {
            code,
            message: message.into(),
        }
    }

    /// The registry entry this refusal names.
    pub fn entry(&self) -> Option<&'static nova_errors::ErrorEntry> {
        nova_errors::lookup(self.code)
    }
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for SessionError {}

/// One in-flight request of a session.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RequestRecord {
    reservation: Option<ReservationId>,
    mem_bytes: u64,
    threads: u32,
    wall_ms: u64,
    temp_file_bytes: u64,
}

/// A session.
#[derive(Debug)]
pub struct Session {
    id: SessionId,
    state: SessionState,
    grants: Grants,
    envelope: Option<ResourceEnvelope>,
    ledger: Ledger,
    requests: BTreeMap<String, RequestRecord>,
    cancellation: CancellationToken,
    stream: EventStream,
    counters: Counters,
    bytes_released: u64,
    report: Option<AccountingReport>,
}

impl Session {
    /// A session with the production clock.
    pub fn new(id: SessionId) -> Session {
        Session::with_clock(id, Box::new(nova_events::SystemClock::new()))
    }

    /// A session with an explicit clock.
    pub fn with_clock(id: SessionId, clock: Box<dyn Clock>) -> Session {
        let session_id = id.as_str().to_owned();
        let stream = EventStream::with_clock(session_id, clock);
        let mut session = Session {
            id,
            state: SessionState::Created,
            grants: Grants::empty(),
            envelope: None,
            ledger: Ledger::new(),
            requests: BTreeMap::new(),
            cancellation: CancellationToken::new(),
            stream,
            counters: Counters::default(),
            bytes_released: 0,
            report: None,
        };
        session.emit_lifecycle("created");
        session
    }

    /// The session's identity.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The session's state.
    pub fn state(&self) -> SessionState {
        self.state
    }

    /// The capability manifest attached to the session.
    pub fn grants(&self) -> &Grants {
        &self.grants
    }

    /// The resource envelope, once one is declared.
    pub fn envelope(&self) -> Option<&ResourceEnvelope> {
        self.envelope.as_ref()
    }

    /// The session's event stream.
    pub fn stream(&self) -> &EventStream {
        &self.stream
    }

    /// The session's cancellation token.
    pub fn cancellation(&self) -> &CancellationToken {
        &self.cancellation
    }

    /// The session's counters.
    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// The final accounting report, once the session is closed.
    pub fn report(&self) -> Option<&AccountingReport> {
        self.report.as_ref()
    }

    /// Whether the session is closed.
    pub fn is_closed(&self) -> bool {
        self.state.is_terminal()
    }

    /// What the session currently holds against its envelope.
    pub fn usage(&self) -> EnvelopeUsage {
        let mut usage = EnvelopeUsage::default();
        for record in self.requests.values() {
            usage.mem_bytes += record.mem_bytes;
            usage.threads += record.threads;
            usage.wall_ms += record.wall_ms;
            usage.temp_file_bytes += record.temp_file_bytes;
        }
        usage
    }

    // ------------------------------------------------------------ grants

    /// Installs a capability manifest.
    ///
    /// The first manifest is the issuance; a later one may only narrow.
    /// Installing grants moves the session from `created` to
    /// `capabilities_granted`.
    pub fn install_grants(&mut self, manifest: &GrantManifest) -> Result<(), SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        if self.state == SessionState::Draining {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is draining and accepts no new grants",
            ));
        }
        self.grants
            .install(manifest)
            .map_err(|error| SessionError::new(error.code, error.message))?;
        if self.state == SessionState::Created {
            self.transition(SessionState::CapabilitiesGranted);
        }
        self.emit_lifecycle("grants_installed");
        Ok(())
    }

    /// Narrows the granted effects.
    pub fn narrow_grants(&mut self, effects: &BTreeSet<Effect>) {
        self.grants.narrow(effects);
        self.emit_lifecycle("grants_narrowed");
    }

    /// Revokes granted effects.
    ///
    /// Revocation is immediate for admission.
    pub fn revoke_grants(&mut self, effects: &BTreeSet<Effect>) {
        self.grants.revoke(effects);
        self.emit_lifecycle("grants_revoked");
    }

    // ---------------------------------------------------------- envelope

    /// Declares the resource envelope.
    ///
    /// The envelope is accepted only once a capability manifest is attached;
    /// the session then moves from `capabilities_granted` to `ready`.
    pub fn declare_envelope(&mut self, envelope: ResourceEnvelope) -> Result<(), SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        match self.state {
            SessionState::CapabilitiesGranted => {}
            SessionState::Ready => {
                // A new envelope replaces the old one; the state is unchanged.
                self.envelope = Some(envelope);
                self.ledger = envelope.ledger();
                self.emit_lifecycle("envelope_declared");
                return Ok(());
            }
            SessionState::Draining => {
                return Err(SessionError::new(
                    SESSION_CLOSED,
                    "the session is draining and accepts no new envelope",
                ));
            }
            SessionState::Created => {
                return Err(SessionError::new(
                    CAPABILITY_NOT_GRANTED,
                    "the session holds no capability manifest yet, so it cannot become ready",
                ));
            }
            SessionState::Busy => {
                return Err(SessionError::new(
                    SESSION_CLOSED,
                    "the envelope cannot be replaced while the session is busy",
                ));
            }
            SessionState::Closed => {
                return Err(SessionError::new(
                    SESSION_CLOSED,
                    "the session is closed and cannot be reopened",
                ));
            }
        }
        self.envelope = Some(envelope);
        self.ledger = envelope.ledger();
        self.transition(SessionState::Ready);
        self.emit_lifecycle("envelope_declared");
        Ok(())
    }

    // ---------------------------------------------------------- admission

    /// Admits a request.
    ///
    /// On success the request is in flight, its memory is reserved against
    /// the session budget, and the session is `busy`. On refusal nothing is
    /// charged and nothing is changed.
    pub fn admit(&mut self, request: &AdmissionRequest) -> Result<(), AdmissionRejection> {
        // 1. The session must accept submissions at all.
        if !self.state.accepts_submission() {
            let message = match self.state {
                SessionState::Closed => "the session is closed",
                SessionState::Draining => {
                    "the session is draining and accepts no new submissions"
                }
                _ => "the session holds no envelope and accepts no submissions",
            };
            return Err(self.reject(request, SESSION_CLOSED, message, None));
        }

        // 2. The requested effects must be a subset of the granted set.
        if let Some(effect) = self.grants.missing(&request.effects).first().copied() {
            let code = match effect {
                Effect::Unsafe => UNSAFE_NOT_PERMITTED,
                Effect::Net => NETWORK_NOT_PERMITTED,
                _ => CAPABILITY_NOT_GRANTED,
            };
            let message = format!(
                "the request needs the effect `{}`, which the session does not hold",
                effect.as_str()
            );
            return Err(self.reject(request, code, message, Some(effect)));
        }

        // 3. The intent must be one the session allows.
        if let Some(intent) = request.intent {
            if !self.grants.permits_intent(intent) {
                let message = format!(
                    "the request declares the intent `{}`, which the session does not allow",
                    intent.as_str()
                );
                return Err(self.reject(request, MANIFEST_EXCEEDS_GRANTS, message, None));
            }
        }

        // 4. Every path must lie under an allowed root.
        for path in &request.paths {
            if !self.grants.permits_path(path) {
                let message = format!(
                    "the path `{path}` lies outside the session's allowed roots"
                );
                return Err(self.reject(request, FILESYSTEM_SCOPE_VIOLATION, message, None));
            }
        }

        // 5. The declared resources must fit the envelope.
        let envelope = match self.envelope.as_ref() {
            Some(envelope) => *envelope,
            None => {
                let message = "the session holds no envelope and accepts no submissions";
                return Err(self.reject(request, SESSION_CLOSED, message, None));
            }
        };
        let usage = self.usage();
        if request.mem_bytes > envelope.mem_bytes {
            let message = format!(
                "the request declares {} bytes, which exceeds the session envelope of {} bytes",
                request.mem_bytes, envelope.mem_bytes
            );
            return Err(self.reject(request, MEMORY_BUDGET_EXCEEDED, message, None));
        }
        if usage.threads + request.threads > envelope.threads {
            let message = format!(
                "the request needs {} threads on top of the {} already held, which exceeds \
                 the allowance of {}",
                request.threads, usage.threads, envelope.threads
            );
            return Err(self.reject(request, THREAD_LIMIT_EXCEEDED, message, None));
        }
        if usage.wall_ms + request.wall_ms > envelope.wall_ms {
            let message = format!(
                "the request needs {} ms of wall clock on top of the {} ms already reserved, \
                 which exceeds the budget of {} ms",
                request.wall_ms, usage.wall_ms, envelope.wall_ms
            );
            return Err(self.reject(request, WALL_CLOCK_EXCEEDED, message, None));
        }
        if usage.temp_file_bytes + request.temp_file_bytes > envelope.temp_file_bytes {
            let message = format!(
                "the request needs {} bytes of temporary files on top of the {} already reserved, \
                 which exceeds the quota of {} bytes",
                request.temp_file_bytes, usage.temp_file_bytes, envelope.temp_file_bytes
            );
            return Err(self.reject(request, BUDGET_CHARGE_EXCEEDED, message, None));
        }

        // 6. The reservation is taken before the work would start.
        let reservation = match self
            .ledger
            .try_reserve(&BudgetPath::session(), request.mem_bytes)
        {
            Ok(reservation) => reservation,
            Err(error) => {
                let message = format!(
                    "the session cannot accommodate {} bytes: {} bytes are available",
                    request.mem_bytes, error.available_bytes
                );
                self.emit_budget_exhaustion(request, MEMORY_BUDGET_EXCEEDED, &message);
                self.counters.rejected += 1;
                self.stream.emit(
                    EventSpec::kind(EventKind::RequestRejected)
                        .request(&request.request_id)
                        .code(MEMORY_BUDGET_EXCEEDED)
                        .message(&message),
                );
                return Err(AdmissionRejection::new(MEMORY_BUDGET_EXCEEDED, message));
            }
        };

        self.requests.insert(
            request.request_id.clone(),
            RequestRecord {
                reservation: Some(reservation),
                mem_bytes: request.mem_bytes,
                threads: request.threads,
                wall_ms: request.wall_ms,
                temp_file_bytes: request.temp_file_bytes,
            },
        );
        self.counters.accepted += 1;
        self.stream.begin_request(&request.request_id);
        self.stream.emit(
            EventSpec::kind(EventKind::RequestAccepted)
                .request(&request.request_id)
                .message("the request was admitted"),
        );
        if self.state == SessionState::Ready {
            self.transition(SessionState::Busy);
        }
        Ok(())
    }

    // ---------------------------------------------------------- outcomes

    /// Records the completion of an in-flight request.
    pub fn complete(&mut self, request_id: &str) -> Result<(), SessionError> {
        self.finish_request(request_id, Outcome::Completed)
    }

    /// Records the failure of an in-flight request.
    ///
    /// A failed request does **not** fail the session: the failure is
    /// reported structurally and the session returns to `ready`.
    pub fn fail(&mut self, request_id: &str, code: &'static str) -> Result<(), SessionError> {
        self.finish_request(request_id, Outcome::Failed { code })
    }

    /// The outcome of an in-flight request.
    fn finish_request(&mut self, request_id: &str, outcome: Outcome) -> Result<(), SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        if !self.requests.contains_key(request_id) {
            return Err(SessionError::new(
                SESSION_CLOSED,
                format!("the request `{request_id}` is not in flight"),
            ));
        }
        self.release_request(request_id);
        match outcome {
            Outcome::Completed => {
                self.counters.completed += 1;
                self.counters.operations_executed += 1;
                self.stream.emit(
                    EventSpec::kind(EventKind::Completion)
                        .request(request_id)
                        .message("the request completed"),
                );
            }
            Outcome::Failed { code } => {
                self.counters.failed += 1;
                self.counters.operations_executed += 1;
                self.stream.emit(
                    EventSpec::kind(EventKind::Error)
                        .request(request_id)
                        .code(code)
                        .message("the request failed"),
                );
            }
        }
        self.return_to_ready();
        Ok(())
    }

    /// Cancels work.
    ///
    /// A request-scope cancellation leaves the session `ready`; a
    /// session-scope cancellation moves it to `draining`. Either way the
    /// cancelled work releases its reservations.
    pub fn cancel(&mut self, scope: CancellationScope) -> Result<Vec<String>, SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        let cancelled: Vec<String> = match &scope {
            CancellationScope::Request(request_id) => {
                self.cancellation.cancel_request(request_id);
                if self.requests.contains_key(request_id) {
                    vec![request_id.clone()]
                } else {
                    Vec::new()
                }
            }
            CancellationScope::Session => {
                self.cancellation.cancel_session();
                self.requests.keys().cloned().collect()
            }
        };

        for request_id in &cancelled {
            self.release_request(request_id);
            self.counters.cancelled += 1;
            self.counters.operations_executed += 1;
            self.stream.emit(
                EventSpec::kind(EventKind::Cancellation)
                    .request(request_id)
                    .code(CANCELLED)
                    .message("the request was cancelled"),
            );
        }

        if scope.is_session_scope() && !self.state.is_terminal() {
            self.transition(SessionState::Draining);
            self.emit_lifecycle("draining");
        } else {
            self.return_to_ready();
        }
        Ok(cancelled)
    }

    /// Begins draining.
    ///
    /// Draining is entered from any non-closed state. No new submission is
    /// accepted afterwards.
    pub fn begin_drain(&mut self) -> Result<(), SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        if self.state != SessionState::Draining {
            self.transition(SessionState::Draining);
            self.emit_lifecycle("draining");
        }
        Ok(())
    }

    // ----------------------------------------------------------- teardown

    /// Tears the session down and produces its accounting report.
    ///
    /// Every reservation is returned, the report is emitted as the detail of
    /// a terminal `completion` event, and the session becomes `closed`. A
    /// closed session cannot be reopened.
    pub fn teardown(&mut self) -> Result<AccountingReport, SessionError> {
        if self.state.is_terminal() {
            return Err(SessionError::new(
                SESSION_CLOSED,
                "the session is closed and cannot be reopened",
            ));
        }
        if self.state != SessionState::Draining {
            self.transition(SessionState::Draining);
            self.emit_lifecycle("draining");
        }

        // Release every outstanding reservation: teardown must leave nothing
        // behind.
        let outstanding: Vec<String> = self.requests.keys().cloned().collect();
        for request_id in outstanding {
            self.release_request(&request_id);
            self.counters.cancelled += 1;
            self.counters.operations_executed += 1;
            self.stream.emit(
                EventSpec::kind(EventKind::Cancellation)
                    .request(&request_id)
                    .code(CANCELLED)
                    .message("the request was cancelled at teardown"),
            );
        }

        let report = AccountingReport {
            bytes_reserved: self.ledger.reserved_at(BudgetLevel::Session),
            peak_bytes_reserved: self.ledger.peak_at(BudgetLevel::Session),
            bytes_released: self.bytes_released,
            operations_executed: self.counters.operations_executed,
            wall_clock_ms: self.stream.now_ms(),
            requests_accepted: self.counters.accepted,
            requests_rejected: self.counters.rejected,
            requests_completed: self.counters.completed,
            requests_failed: self.counters.failed,
            requests_cancelled: self.counters.cancelled,
            events_emitted: self.stream.emitted(),
        };

        self.stream.emit(
            EventSpec::kind(EventKind::Completion)
                .message("the session closed")
                .detail(report.to_value()),
        );
        self.transition(SessionState::Closed);
        self.report = Some(report);
        Ok(report)
    }

    // ----------------------------------------------------------- internals

    /// Releases a request's reservation and forgets it.
    fn release_request(&mut self, request_id: &str) {
        if let Some(record) = self.requests.remove(request_id) {
            if let Some(reservation) = record.reservation {
                if let Some(released) = self.ledger.release(reservation) {
                    self.bytes_released += released;
                }
            }
        }
    }

    /// Returns the session to `ready` when nothing is in flight.
    fn return_to_ready(&mut self) {
        if self.requests.is_empty() && self.state == SessionState::Busy {
            self.transition(SessionState::Ready);
            self.emit_lifecycle("ready");
        }
    }

    /// Moves the session to a state the lifecycle permits.
    fn transition(&mut self, to: SessionState) {
        debug_assert!(
            is_allowed(self.state, to),
            "the transition from `{}` to `{}` is not permitted",
            self.state,
            to
        );
        self.state = to;
    }

    /// Emits a lifecycle event.
    fn emit_lifecycle(&mut self, what: &str) {
        let from = self.state.as_str();
        let detail = Value::object([
            ("state".to_owned(), Value::string(from)),
            ("change".to_owned(), Value::string(what)),
        ]);
        self.stream.emit(
            EventSpec::kind(EventKind::SessionLifecycle)
                .message(what)
                .detail(detail),
        );
    }

    /// Records a refusal and returns it.
    ///
    /// `missing_effect` names the effect that was not granted, when the
    /// refusal is about one (`AGENT_SESSION_MODEL.md` §4).
    fn reject(
        &mut self,
        request: &AdmissionRequest,
        code: &'static str,
        message: impl Into<String>,
        missing_effect: Option<Effect>,
    ) -> AdmissionRejection {
        let message = message.into();
        self.counters.rejected += 1;
        self.stream.emit(
            EventSpec::kind(EventKind::RequestRejected)
                .request(&request.request_id)
                .code(code)
                .message(&message),
        );
        AdmissionRejection {
            code,
            message,
            missing_effect,
        }
    }

    /// Emits a budget-exhaustion event.
    fn emit_budget_exhaustion(
        &mut self,
        request: &AdmissionRequest,
        code: &'static str,
        message: &str,
    ) {
        let detail = Value::object([
            ("requested_bytes".to_owned(), Value::Int(request.mem_bytes as i64)),
            (
                "available_bytes".to_owned(),
                Value::Int(
                    self.ledger
                        .available_at(BudgetLevel::Session)
                        .unwrap_or(0) as i64,
                ),
            ),
        ]);
        self.stream.emit(
            EventSpec::kind(EventKind::BudgetExhaustion)
                .request(&request.request_id)
                .code(code)
                .message(message)
                .detail(detail),
        );
    }
}

/// The outcome of an in-flight request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Completed,
    Failed { code: &'static str },
}

/// The intents a session may allow, for convenience.
pub fn all_intents() -> BTreeSet<Intent> {
    Intent::ALL.into_iter().collect()
}
