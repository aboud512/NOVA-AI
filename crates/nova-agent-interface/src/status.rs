//! The status of a request.
//!
//! The set of statuses is the one `NOVA_AGENT_INTERFACE_SPEC.md` §2.1 and
//! `AGENT_SESSION_MODEL.md` §2 imply for an in-process, single-threaded
//! Phase 1 interface:
//!
//! * `accepted` — admitted by the session and the validator, waiting for
//!   an executor;
//! * `queued` — an accepted request waiting for capacity; in Phase 1 the
//!   in-process executor runs inline at [`result`](crate::NovaAgentInterface::result),
//!   so `queued` is observable only before the first
//!   [`result`](crate::NovaAgentInterface::result) call, and `accepted` and
//!   `queued` are used interchangeably by this crate;
//! * `executing` — entered only while an executor invocation is on the
//!   call stack; no other thread exists in Phase 1, so this status is
//!   never observed by a concurrent caller;
//! * `completed`, `failed` — the terminal outcomes of an executed request;
//! * `cancelled` — the request reached a cancelled outcome (client or
//!   teardown);
//! * `rejected` — the request was refused before execution; no handle is
//!   issued for a refused submission, so this variant is reserved for the
//!   (future) case where a handle outlives a rejection.
//!
//! Names are the published ones, lower-case.

/// The lifecycle status of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RequestStatus {
    /// Admitted by the session and the validator; not yet executed.
    Accepted,
    /// Admitted and waiting for capacity (Phase 1 in-process: synonymous
    /// with `Accepted`).
    Queued,
    /// The executor is running on the call stack.
    Executing,
    /// The executor completed the request.
    Completed,
    /// The executor failed the request.
    Failed,
    /// The request reached a cancelled outcome.
    Cancelled,
    /// The request was refused before execution.
    Rejected,
}

impl RequestStatus {
    /// The status's published name.
    pub const fn as_str(self) -> &'static str {
        match self {
            RequestStatus::Accepted => "accepted",
            RequestStatus::Queued => "queued",
            RequestStatus::Executing => "executing",
            RequestStatus::Completed => "completed",
            RequestStatus::Failed => "failed",
            RequestStatus::Cancelled => "cancelled",
            RequestStatus::Rejected => "rejected",
        }
    }

    /// Whether the request has reached a terminal outcome.
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            RequestStatus::Completed
                | RequestStatus::Failed
                | RequestStatus::Cancelled
                | RequestStatus::Rejected
        )
    }
}

impl std::fmt::Display for RequestStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
