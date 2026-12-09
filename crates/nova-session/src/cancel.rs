//! Cancellation.
//!
//! Cancellation is **cooperative** and **scoped**
//! (`AGENT_SESSION_MODEL.md` §7):
//!
//! * a **request scope** cancels one accepted request;
//! * a **session scope** cancels all in-flight work and begins draining.
//!
//! # Cancellation is an outcome, not a failure
//!
//! The client observes a cancellation as a distinct outcome: a result
//! document with a cancelled status carrying a runtime code, plus a terminal
//! event on the session stream. It is not a failure, and it does not fail the
//! session.
//!
//! # Cancellation leaves no resources reserved
//!
//! The reservations taken by the cancelled unit are released, partially
//! executed operations unwind through their own cleanup paths, and the
//! budget accounting returns to its pre-request state. A cancelled request
//! leaves the session `ready`; a session-scope cancellation moves it to
//! `draining`.
//!
//! # Where the token is observed
//!
//! | Observation point | Response granularity |
//! |---|---|
//! | region boundaries | the current region completes or unwinds, then the token is checked |
//! | loop iterations | every iteration of a bounded control region checks the token |
//! | engine operation boundaries | checked between kernel invocations |
//! | budget checkpoints | checked before every reservation |
//!
//! W5 implements the **token and its scope**; the observation points belong
//! to the runtime, which lands later.

use std::collections::BTreeSet;

/// The registered code reported for a cancelled request.
pub const CANCELLED: &str = "NOVA7009";

/// The scope of a cancellation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancellationScope {
    /// One accepted request.
    Request(String),
    /// Every in-flight request of the session.
    Session,
}

impl CancellationScope {
    /// The request the scope names, when it names one.
    pub fn request_id(&self) -> Option<&str> {
        match self {
            CancellationScope::Request(request_id) => Some(request_id),
            CancellationScope::Session => None,
        }
    }

    /// Whether the scope covers the whole session.
    pub fn is_session_scope(&self) -> bool {
        matches!(self, CancellationScope::Session)
    }
}

/// A session's cancellation token.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CancellationToken {
    session_cancelled: bool,
    requests: BTreeSet<String>,
}

impl CancellationToken {
    /// A token that cancels nothing.
    pub fn new() -> CancellationToken {
        CancellationToken::default()
    }

    /// Cancels one request.
    pub fn cancel_request(&mut self, request_id: &str) {
        self.requests.insert(request_id.to_owned());
    }

    /// Cancels the whole session.
    pub fn cancel_session(&mut self) {
        self.session_cancelled = true;
    }

    /// Whether the whole session is cancelled.
    pub fn is_session_cancelled(&self) -> bool {
        self.session_cancelled
    }

    /// Whether a request is cancelled.
    ///
    /// A session-scope cancellation covers every request, including the ones
    /// that start afterwards — the session is draining and accepts nothing.
    pub fn is_cancelled(&self, request_id: &str) -> bool {
        self.session_cancelled || self.requests.contains(request_id)
    }

    /// The requests cancelled individually.
    pub fn cancelled_requests(&self) -> &BTreeSet<String> {
        &self.requests
    }
}
