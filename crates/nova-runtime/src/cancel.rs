//! Cancellation — cooperative observation only (`RUNTIME_SPEC.md` §6).
//!
//! Nothing is killed here. A cancellation is **observed** at the
//! observation points — region boundaries, loop iteration boundaries and
//! `safepoint` regions — and the observation produces a structured value
//! carrying the registered `NOVA7xxx` code (`NOVA7009`), the reason,
//! and the region it was observed in.
//!
//! Two sources feed the view: the **session's token** (owned by
//! `nova-session`, cancelled by the client or by the session) and the
//! runtime's own **request** flag, which a running operation may raise
//! through its [`crate::runner::ExecControl`]. Neither kills anything:
//! the flag is observed at the next observation point, and the run stops
//! there, cleanly.

#![forbid(unsafe_code)]

use nova_errors::Diagnostic;
use nova_session::CancellationToken;

/// The registered code of a cancellation (`NOVA7009` `cancelled`).
pub const CANCELLED: &str = "NOVA7009";

/// The runtime's view of a request's cancellation.
#[derive(Debug, Clone)]
pub struct Cancellation {
    token: CancellationToken,
    request_id: String,
    /// The runtime's own cancellation request.
    ///
    /// The runner raises it through the executor's control handle; the
    /// session's token is observed beside it.
    pub(crate) requested: bool,
}

impl Cancellation {
    /// Binds the runtime to a request's token.
    pub fn new(token: CancellationToken, request_id: impl Into<String>) -> Cancellation {
        Cancellation {
            token,
            request_id: request_id.into(),
            requested: false,
        }
    }

    /// The token behind the view.
    pub fn token(&self) -> &CancellationToken {
        &self.token
    }

    /// The request the view is bound to.
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Requests the cancellation of the bound request.
    ///
    /// The request is **not** killed: the flag is observed at the next
    /// observation point — a region boundary, a loop iteration boundary
    /// or a safepoint — and the run stops there.
    pub fn request(&mut self) {
        self.requested = true;
    }

    /// Whether the request is cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.requested || self.token.is_cancelled(&self.request_id)
    }

    /// Observes the token at an observation point.
    ///
    /// Returns the structured cancellation value when the request is
    /// cancelled, and `None` when it is not. The value names the region
    /// in which the cancellation was observed.
    pub fn observe(&self, region: &str) -> Option<Diagnostic> {
        if !self.is_cancelled() {
            return None;
        }
        Some(
            Diagnostic::new(
                CANCELLED,
                format!(
                    "the request was cancelled; the cancellation was observed at `{region}`"
                ),
            )
            .with_path(region.to_owned())
            .with_hint(
                "The cancellation is cooperative; it took effect at this observation point."
                    .to_owned(),
            ),
        )
    }
}
