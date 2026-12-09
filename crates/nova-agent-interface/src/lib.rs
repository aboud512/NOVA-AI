//! The in-process NOVA Agent Interface (W7).
//!
//! The public surface an AI agent (or its host) uses to talk to NOVA:
//! discovery, sessions, submission, status, result, cancellation, events,
//! and read-only introspection — the contract of
//! `NOVA_AGENT_INTERFACE_SPEC.md` §2.1, plus the semantics of §4 (result
//! and error documents), §5 (discovery), §6 (IR inspection), §7 (a session
//! may have many in-flight requests; backpressure never blocks execution).
//!
//! # What this crate is, and is not
//!
//! * It **is** the trust boundary: capability grants are enforced, the
//!   resource envelope is enforced, validation runs stage by stage, and
//!   every rejection carries a registered code.
//! * It is **not** the IR, an engine, an interpreter, an IPC transport or
//!   a stub executor — those are later phases (`nova-ipc`,
//!   `nova-stub-executor`, W8, and the engines, Phases 3–10).
//! * It builds no IR. [`inspect_ir`] returns the **plan** — the validated
//!   audit trail with provenance — never a lowering, never `.nir`.
//!
//! # Determinism and honesty
//!
//! The discovery document is built once at construction, byte-reproducible
//! between two calls; handles are per-instance counters; metrics are
//! `null` unless measured; the one digest this crate emits is an
//! FNV-1a-64 non-cryptographic hash, recorded as such.
//!
//! # The executor
//!
//! Execution is synchronous and in-process. Phase 1 ships no execution
//! engine: the tests install a local stub via
//! [`LocalNovaAgentInterface::set_executor`]; the production stub executor
//! is W8's scope. Without an executor, `submit` and `status` work and
//! `result` fails with the registered `NOVA7003`.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own crates. No external
//! crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod documents;
mod executor;
mod handle;
mod interface;
mod local;
mod result;
mod status;

pub use documents::{
    EventStream, IrInspection, SessionDocument, SessionReport, EVENTS_SCHEMA_ID,
    IR_SCHEMA_ID, SESSION_SCHEMA_ID,
};
pub use executor::Executor;
pub use handle::{RequestHandle, SessionHandle};
pub use interface::{
    CapabilityGrants, InterfaceFailure, NovaAgentInterface, OperationDescriptor, OperationFilter,
    Result, StructuredRequest,
};
pub use local::LocalNovaAgentInterface;
pub use result::{fnv1a_64, kind_for_intent, Artifact, MetricSet, ResultDocument, RESULT_SCHEMA_ID};
pub use status::RequestStatus;

pub use nova_session::{AccountingReport, SessionState};

/// The re-exported canonical form, so hosts can render documents without
/// depending on `nova-canonical` directly.
pub use nova_canonical::to_canonical_string;
