//! The session lifecycle.
//!
//! `AGENT_SESSION_MODEL.md` §2 defines the states and the transitions:
//!
//! ```text
//! created → capabilities granted → ready ⇄ busy → draining → closed
//! ```
//!
//! A session may return from `busy` to `ready` when its last in-flight
//! request finishes, fails or is cancelled; `draining` may be entered from
//! **any** non-closed state; and `closed` is **terminal** — a closed session
//! cannot be reopened. Resumption is a property of checkpoints (`.nvc`),
//! not of the session.
//!
//! # The identity
//!
//! A session carries an opaque, stable identity
//! (`AGENT_SESSION_MODEL.md` §3). The identity carries **no authority by
//! itself**: authority comes from the capability manifest attached to the
//! session. The identity is not a process, a container or a thread.

use std::fmt;

/// The identity of a session.
///
/// The identity is opaque: it names the session and nothing else.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(String);

impl SessionId {
    /// Wraps an opaque identifier.
    pub fn new(identity: impl Into<String>) -> SessionId {
        SessionId(identity.into())
    }

    /// The identity as a string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The state of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SessionState {
    /// Identity issued; no manifest, no budget consumed.
    Created,
    /// A capability manifest is attached.
    CapabilitiesGranted,
    /// Submissions are accepted.
    Ready,
    /// At least one accepted request is executing.
    Busy,
    /// No new submissions; in-flight work is finishing or being cancelled.
    Draining,
    /// Terminal: resources released, accounting report emitted.
    Closed,
}

impl SessionState {
    /// Every state, in lifecycle order.
    pub const ALL: [SessionState; 6] = [
        SessionState::Created,
        SessionState::CapabilitiesGranted,
        SessionState::Ready,
        SessionState::Busy,
        SessionState::Draining,
        SessionState::Closed,
    ];

    /// The state's name, as the session record carries it.
    pub const fn as_str(self) -> &'static str {
        match self {
            SessionState::Created => "created",
            SessionState::CapabilitiesGranted => "capabilities_granted",
            SessionState::Ready => "ready",
            SessionState::Busy => "busy",
            SessionState::Draining => "draining",
            SessionState::Closed => "closed",
        }
    }

    /// Whether the state accepts a new submission.
    pub const fn accepts_submission(self) -> bool {
        matches!(self, SessionState::Ready | SessionState::Busy)
    }

    /// Whether the state is terminal.
    pub const fn is_terminal(self) -> bool {
        matches!(self, SessionState::Closed)
    }
}

impl fmt::Display for SessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A transition the lifecycle does not permit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionError {
    /// The state the session was in.
    pub from: SessionState,
    /// The state the session was asked to enter.
    pub to: SessionState,
    /// Why the transition is not permitted.
    pub reason: &'static str,
}

impl fmt::Display for TransitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the session cannot move from `{}` to `{}`: {}",
            self.from, self.to, self.reason
        )
    }
}

impl std::error::Error for TransitionError {}

/// Whether the lifecycle permits the transition.
pub fn is_allowed(from: SessionState, to: SessionState) -> bool {
    use SessionState::*;
    match (from, to) {
        // The forward path.
        (Created, CapabilitiesGranted) => true,
        (CapabilitiesGranted, Ready) => true,
        (Ready, Busy) => true,
        // A session returns to `ready` when its last in-flight request ends.
        (Busy, Ready) => true,
        // Draining is entered from any non-closed state.
        (Created, Draining)
        | (CapabilitiesGranted, Draining)
        | (Ready, Draining)
        | (Busy, Draining) => true,
        // Closure is the last step.
        (Draining, Closed) => true,
        // A closed session cannot be reopened, and no other transition exists.
        _ => false,
    }
}

/// The reason a transition is refused.
pub fn refusal_reason(from: SessionState, to: SessionState) -> &'static str {
    if from.is_terminal() {
        "a closed session cannot be reopened"
    } else if to == SessionState::Closed {
        "a session closes only through `draining`"
    } else if from == SessionState::Draining {
        "a draining session waits for closure"
    } else {
        "the lifecycle does not permit this transition"
    }
}
