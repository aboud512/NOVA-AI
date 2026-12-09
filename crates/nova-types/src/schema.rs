//! Schema identifiers of the published NOVA documents.
//!
//! Every document that crosses the public surface carries the identifier of
//! the schema it conforms to. The set is closed and versioned independently of
//! the toolchain (ADR-0009), and the identifiers are the literal strings the
//! specifications publish — a client compares them byte for byte.
//!
//! The identifiers are `nova.<family>/<major>`:
//!
//! | Identifier | Document | Defined in |
//! |---|---|---|
//! | [`SchemaId::Capabilities`] | the discovery document | `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3 |
//! | [`SchemaId::Request`] | the Structured Request | `STRUCTURED_REQUEST_SCHEMA.md` §2 |
//! | [`SchemaId::RequestResult`] | the result document | `NOVA_AGENT_INTERFACE_SPEC.md` §4.1 |
//! | [`SchemaId::Error`] | the error document | `NOVA_AGENT_INTERFACE_SPEC.md` §4.2 |
//! | [`SchemaId::Events`] | the event stream | `NOVA_AGENT_INTERFACE_SPEC.md` §4.3 |
//! | [`SchemaId::Session`] | the session document | `AGENT_SESSION_MODEL.md` §2 |
//! | [`SchemaId::Ir`] | the IR inspection document | `NOVA_AGENT_INTERFACE_SPEC.md` §6 |
//! | [`SchemaId::Fmt`] | the container format description | `spec/ir/nir-format.md` |

/// The schema identifier of a published NOVA document.
///
/// The identifier is a *name*, not a version to be compared numerically: the
/// major component is part of the string, and a document whose identifier is
/// not in [`SCHEMA_IDS`] is rejected explicitly rather than interpreted
/// (`NOVA1010`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SchemaId {
    /// `nova.capabilities/1` — the discovery document.
    Capabilities,
    /// `nova.request/1` — the Structured Request contract.
    Request,
    /// `nova.request.result/1` — the result document.
    RequestResult,
    /// `nova.error/1` — the structured error document.
    Error,
    /// `nova.events/1` — the event stream.
    Events,
    /// `nova.session/1` — the session document.
    Session,
    /// `nova.ir/1` — the read-only IR inspection document.
    Ir,
    /// `nova.fmt/1` — the container format description.
    Fmt,
}

impl SchemaId {
    /// Every published schema identifier, in declaration order.
    pub const ALL: [SchemaId; 8] = [
        SchemaId::Capabilities,
        SchemaId::Request,
        SchemaId::RequestResult,
        SchemaId::Error,
        SchemaId::Events,
        SchemaId::Session,
        SchemaId::Ir,
        SchemaId::Fmt,
    ];

    /// The identifier exactly as it appears on the wire.
    ///
    /// The returned string is the literal published identifier; no part of it
    /// is assembled at run time.
    pub const fn as_str(self) -> &'static str {
        match self {
            SchemaId::Capabilities => "nova.capabilities/1",
            SchemaId::Request => "nova.request/1",
            SchemaId::RequestResult => "nova.request.result/1",
            SchemaId::Error => "nova.error/1",
            SchemaId::Events => "nova.events/1",
            SchemaId::Session => "nova.session/1",
            SchemaId::Ir => "nova.ir/1",
            SchemaId::Fmt => "nova.fmt/1",
        }
    }
}

impl std::fmt::Display for SchemaId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every published schema identifier, as the literal wire strings.
///
/// The order matches [`SchemaId::ALL`].
pub const SCHEMA_IDS: [&str; 8] = [
    "nova.capabilities/1",
    "nova.request/1",
    "nova.request.result/1",
    "nova.error/1",
    "nova.events/1",
    "nova.session/1",
    "nova.ir/1",
    "nova.fmt/1",
];
