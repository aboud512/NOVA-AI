//! The validator: `nova-validate` (W6).
//!
//! A request passes through eight stages, in the fixed order of
//! `STRUCTURED_REQUEST_SCHEMA.md` §5:
//!
//! 1. **Envelope** — the schema id, the required fields, the identifiers;
//! 2. **Deserialisation** — types, ranges, enumerations, canonical form;
//! 3. **Schema** — the payload against the intent's schema;
//! 4. **Capability** — `requires.effects` and the catalogue operations
//!    against the session's grants;
//! 5. **Resource** — `resources` against the session envelope, plus a
//!    shape-driven memory estimate;
//! 6. **Type / shape** — the lattice and the graph semantics;
//! 7. **IR construction** — the provenance-bearing [`IrPlan`];
//! 8. **Emission** — the canonical serialisation of the plan.
//!
//! # Determinism
//!
//! Validation is a pure function of the document, the grant set and the
//! session envelope: the same request against the same catalogue produces
//! the same diagnostics in the same order, and the same plan bytes. There
//! is no clock, no random source, no environment and no address in any of
//! it.
//!
//! # Every rejection carries a registered code
//!
//! Every diagnostic names a code published in `AGENT_ERROR_CODES.md`; the
//! severity and the registry stage come from the registry, and no code is
//! invented. The earliest failing stage is returned with its full
//! diagnostic set (§5).
//!
//! # What the validator is not
//!
//! The validator decides; it never executes, and it never claims what it
//! does not do:
//!
//! * It builds the [`IrPlan`] — the audit trail of the request and its
//!   provenance — **not** an IR module. The IR is Phase 2.
//! * It checks constraints; it never maps memory, never allocates a tensor,
//!   never seeds an RNG and never opens a file, a socket or a dataset.
//! * It runs no benchmark and produces no measurement.
//! * `run_benchmark` is a catalogue check only: the benchmark id must be a
//!   published one. No measurement is performed or claimed.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own crates
//! (`nova-types`, `nova-canonical`, `nova-errors`, `nova-request`,
//! `nova-capabilities`, `nova-session`). No external crate, and no `libc`
//! (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod graph;

pub mod diagnostic;
pub mod ir_plan;
pub mod pipeline;
pub mod stage;
pub mod stage1_envelope;
pub mod stage2_deserialisation;
pub mod stage3_schema;
pub mod stage4_capability;
pub mod stage5_resource;
pub mod stage6_type_shape;
pub mod stage7_ir_plan;
pub mod stage8_emission;

pub use diagnostic::ValidationFailure;
pub use ir_plan::{IrPlan, PlannedOp, ProvenanceRecord, RegionKind};
pub use pipeline::{validate, validate_bytes};
pub use stage::Stage;
pub use stage4_capability::EffectSummary;
