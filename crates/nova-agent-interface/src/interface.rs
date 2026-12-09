//! The public in-process interface and its error type.
//!
//! The semantics are those of `NOVA_AGENT_INTERFACE_SPEC.md` §2.1, exposed
//! through two transports in the future; this crate implements the
//! normative in-process one. Adaptations from the spec's Rust sketch, each
//! deliberate and documented here:
//!
//! * the fallible methods return [`InterfaceFailure`], which carries a set
//!   of diagnostics, each with a registered code — the spec's
//!   `Result<…>` without a named error type is not Rust-expressible with
//!   the precision this crate wants, and a client always deserves the full
//!   diagnostic set;
//! * `session_info` returns `Result<SessionDocument, _>` (the spec's sketch
//!   omits the failure channel): an unknown session handle is a failure,
//!   and silently returning a fabricated document would be worse than
//!   refusing;
//! * `operations` returns `Vec<OperationDescriptor>` (as sketched): an
//!   unknown id in the filter filters to an **empty list**, which is a
//!   query answer, not a failure. An agent submitting a request that names
//!   an unpublished operation id is refused with the registered
//!   `NOVA1001` — the capability-first rule — and that path is exercised
//!   by the test suite.
//!
//! The interface is the trust boundary (`NOVA_AGENT_INTERFACE_SPEC.md`
//! §9): nothing beyond it is reachable, and nothing inside it accepts
//! IR, binary artefacts, or anything bypassing validation.

use std::fmt;

use nova_capabilities::OPERATIONS;
use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_session::ResourceEnvelope;
use nova_types::Effect;

use crate::documents::{IrInspection, SessionDocument, SessionReport};
use crate::handle::{RequestHandle, SessionHandle};
use crate::result::ResultDocument;
use crate::status::RequestStatus;

/// A rejected call, with the full diagnostic set.
///
/// Every code in [`InterfaceFailure::diagnostics`] is published in
/// `AGENT_ERROR_CODES.md`; severity and registry stage come from the
/// registry, never from the call site.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceFailure {
    /// Every diagnostic that produced the rejection, in fixed order.
    pub diagnostics: Vec<Diagnostic>,
}

impl InterfaceFailure {
    /// Builds a failure from one code and message.
    pub fn one(code: &str, message: impl Into<String>) -> InterfaceFailure {
        InterfaceFailure {
            diagnostics: vec![Diagnostic::new(code, message)],
        }
    }

    /// The codes of the diagnostics, in order.
    pub fn codes(&self) -> Vec<&str> {
        self.diagnostics
            .iter()
            .map(|error| error.code.as_str())
            .collect()
    }

    /// Builds the `nova.error/1` document for the failure
    /// (`NOVA_AGENT_INTERFACE_SPEC.md` §4.2).
    ///
    /// Each diagnostic maps onto the published error shape; `partial` is
    /// empty because a validation-stage rejection produces no artifacts.
    pub fn error_document(&self, request_id: &str) -> Value {
        Value::object([
            (
                "schema".to_owned(),
                Value::string("nova.error/1"),
            ),
            (
                "request_id".to_owned(),
                Value::string(request_id),
            ),
            ("ok".to_owned(), Value::Bool(false)),
            (
                "errors".to_owned(),
                Value::Array(
                    self.diagnostics
                        .iter()
                        .map(|error| {
                            let mut object = vec![
                                ("code".to_owned(), Value::string(error.code.clone())),
                                (
                                    "severity".to_owned(),
                                    Value::string(error.severity.as_str()),
                                ),
                                (
                                    "stage".to_owned(),
                                    Value::string(error.stage.as_str()),
                                ),
                                (
                                    "message".to_owned(),
                                    Value::string(error.message.clone()),
                                ),
                            ];
                            if let Some(path) = &error.path {
                                object.push(("path".to_owned(), Value::string(path.clone())));
                            }
                            if let Some(hint) = &error.hint {
                                object.push(("hint".to_owned(), Value::string(hint.clone())));
                            }
                            if !error.context.is_empty() {
                                object.push((
                                    "context".to_owned(),
                                    Value::Object(
                                        error
                                            .context
                                            .iter()
                                            .map(|(key, value)| (key.clone(), value.clone()))
                                            .collect(),
                                    ),
                                ));
                            }
                            Value::object(object)
                        })
                        .collect(),
                ),
            ),
            ("partial".to_owned(), Value::Array(Vec::new())),
        ])
    }
}

impl From<Diagnostic> for InterfaceFailure {
    fn from(diagnostic: Diagnostic) -> Self {
        InterfaceFailure {
            diagnostics: vec![diagnostic],
        }
    }
}

impl fmt::Display for InterfaceFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}",
            self.diagnostics
                .iter()
                .map(|error| error.code.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl std::error::Error for InterfaceFailure {}

/// A handle to a caller-provided error document conversion.
pub type Result<T> = std::result::Result<T, InterfaceFailure>;

/// The grants an agent host issues when it opens a session.
///
/// NOVA enforces the manifest; the Agent Host issues it
/// (`ADR-0026`, `AGENT_SESSION_MODEL.md` §4). The first manifest installed
/// on the session is the issuance; later manifests may only narrow, and
/// are outside this call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityGrants {
    /// The effects the session may use; `pure` needs no grant and is
    /// always usable.
    pub effects: Vec<Effect>,
    /// The artefact roots the session may open; empty means no paths are
    /// permitted. Component-wise comparison: `/data/models` does not
    /// admit `/data/models-archive`.
    pub paths: Vec<String>,
    /// The intents the session may declare; `None` permits all intents.
    pub intents: Option<Vec<Intent>>,
    /// The resource envelope of the session.
    pub envelope: ResourceEnvelope,
}

impl CapabilityGrants {
    /// Grants all five grantable effects and the given envelope, with no
    /// path restriction and no intent restriction.
    pub fn all(envelope: ResourceEnvelope) -> CapabilityGrants {
        CapabilityGrants {
            effects: vec![
                Effect::Mem,
                Effect::Io,
                Effect::Fs,
                Effect::Net,
                Effect::Unsafe,
            ],
            paths: Vec::new(),
            intents: None,
            envelope,
        }
    }

    /// Grants exactly the given effects and the given envelope.
    pub fn with_effects(
        effects: impl IntoIterator<Item = Effect>,
        envelope: ResourceEnvelope,
    ) -> CapabilityGrants {
        CapabilityGrants {
            effects: effects.into_iter().collect(),
            paths: Vec::new(),
            intents: None,
            envelope,
        }
    }
}

/// A filter for [`operations`](NovaAgentInterface::operations).
///
/// `ids` are catalogue ids; a filter naming an id the catalogue does not
/// publish matches **nothing** — the call's answer is the empty list, not
/// an error (see the module docs for the decision).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OperationFilter {
    /// The catalogue ids to include; empty means everything.
    pub ids: Vec<String>,
}

impl OperationFilter {
    /// Every operation.
    pub fn all() -> OperationFilter {
        OperationFilter { ids: Vec::new() }
    }

    /// Only operations whose id is in `ids`.
    pub fn by_ids<'a>(ids: impl IntoIterator<Item = &'a str>) -> OperationFilter {
        OperationFilter {
            ids: ids.into_iter().map(str::to_owned).collect(),
        }
    }
}

/// One entry of the operation catalogue, as the interface renders it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationDescriptor {
    /// The catalogue id.
    pub id: &'static str,
    /// The catalogue tier (`high` or `low`).
    pub tier: &'static str,
    /// A short title.
    pub title: &'static str,
    /// One sentence on what the operation does.
    pub summary: &'static str,
    /// The effects the operation requires.
    pub effects: Vec<&'static str>,
    /// The lowest execution tier the operation needs.
    pub min_tier: &'static str,
    /// The codes the operation can produce.
    pub errors: Vec<&'static str>,
    /// Whether the operation is deprecated.
    pub deprecated: bool,
}

impl OperationDescriptor {
    /// Whether the descriptor corresponds to a published catalogue id.
    pub fn is_published(&self) -> bool {
        OPERATIONS.iter().any(|operation| operation.id == self.id)
    }
}

/// Builds the descriptors for the given filter, in catalogue order.
pub(crate) fn descriptors(filter: &OperationFilter) -> Vec<OperationDescriptor> {
    OPERATIONS
        .iter()
        .filter(|operation| {
            filter.ids.is_empty() || filter.ids.iter().any(|id| id == operation.id)
        })
        .map(|operation| OperationDescriptor {
            id: operation.id,
            tier: operation.tier.as_str(),
            title: operation.title,
            summary: operation.summary,
            effects: operation.effect_names(),
            min_tier: operation.min_tier.as_str(),
            errors: operation.errors.to_vec(),
            deprecated: operation.deprecated,
        })
        .collect()
}

/// The public in-process agent interface
/// (`NOVA_AGENT_INTERFACE_SPEC.md` §2.1).
pub trait NovaAgentInterface {
    /// The `nova.capabilities/1` document of this instance.
    fn capabilities(&self) -> nova_capabilities::CapabilityDocument;

    /// A filtered view of the operation catalogue.
    ///
    /// An unknown id in the filter matches nothing and is not an error; a
    /// request that *names* an unpublished operation id is refused with
    /// `NOVA1001` at submit time (see the module docs).
    fn operations(&self, filter: OperationFilter) -> Vec<OperationDescriptor>;

    /// Opens a session holding the granted manifest and envelope.
    fn open_session(&self, grants: CapabilityGrants) -> Result<SessionHandle>;

    /// A read-back view of a session (`nova.session/1`).
    fn session_info(&self, session: &SessionHandle) -> Result<SessionDocument>;

    /// Tears a session down and returns its final accounting report.
    fn close_session(&self, session: &SessionHandle) -> Result<SessionReport>;

    /// Submits a request to a session.
    ///
    /// The session admits or rejects first (cheap checks before budget
    /// charge); the validator then runs the eight-stage pipeline; an
    /// accepted request is queued against that session's grants and
    /// envelope. Execution happens in [`result`](NovaAgentInterface::result),
    /// synchronously, in-process.
    fn submit(&self, session: &SessionHandle, request: StructuredRequest) -> Result<RequestHandle>;

    /// The status of a request.
    fn status(&self, request: &RequestHandle) -> Result<RequestStatus>;

    /// The result of a request (`nova.request.result/1`).
    ///
    /// The first call executes the queued plan inline, in-process, and
    /// returns the document; later calls return the cached document.
    fn result(&self, request: &RequestHandle) -> Result<ResultDocument>;

    /// Cancels a request.
    ///
    /// Cancellation is a distinct outcome, not a failure; a cancelled
    /// request releases its reservations and leaves the session `ready`.
    fn cancel(&self, request: &RequestHandle) -> Result<()>;

    /// The request's event stream (`nova.events/1`).
    ///
    /// The returned value is an owned snapshot; the live stream is never
    /// exposed to the caller.
    fn events(&self, request: &RequestHandle) -> Result<crate::documents::EventStream>;

    /// A read-only rendering of the validated plan (`nova.ir/1`).
    ///
    /// This returns the **plan** the validator produced, with provenance;
    /// it never creates, reads or writes `.nir`, and it never renders
    /// implementation details of an engine.
    fn inspect_ir(&self, request: &RequestHandle) -> Result<IrInspection>;

    /// The `nova.capabilities/1` document of this instance.
    fn inspect_capabilities(&self) -> nova_capabilities::CapabilityDocument;
}

/// A Structured Request (`nova.request/1`), as the interface consumes it.
pub type StructuredRequest = Request;
