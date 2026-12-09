//! Opaque handles.
//!
//! A handle names a session or a request of this interface and nothing
//! else. The handles are opaque — there is no constructor outside this
//! crate, no guessable content and no authority by itself (authority comes
//! from the capability manifest the session holds); they are deterministic,
//! monotonically increasing `u64`s allocated per interface instance, which
//! is what the session model means by a stable, non-guessable identity
//! carried by the client (`AGENT_SESSION_MODEL.md` §3). No `l_tid`, no
//! UUID, no timestamp is embedded in a handle.

/// A handle to a session, issued by [`open_session`](crate::NovaAgentInterface::open_session).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionHandle {
    pub(crate) id: u64,
}

impl SessionHandle {
    pub(crate) fn new(id: u64) -> SessionHandle {
        SessionHandle { id }
    }
}

impl std::fmt::Display for SessionHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "session-{}", self.id)
    }
}

/// A handle to a request of one session, issued by [`submit`](crate::NovaAgentInterface::submit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestHandle {
    pub(crate) id: u64,
}

impl RequestHandle {
    pub(crate) fn new(id: u64) -> RequestHandle {
        RequestHandle { id }
    }
}

impl std::fmt::Display for RequestHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "request-{}", self.id)
    }
}
