//! The capability document of this machine.
//!
//! Capability discovery is the cornerstone of the agent interface: without
//! it, an agent guesses operation names and device limits. The rule is
//! **nothing is used that has not been declared** — every operation, type
//! and constraint an agent relies on is published here
//! (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §2).
//!
//! # What this crate is
//!
//! * [`document`] — assembles `nova.capabilities/1` from the catalogues.
//! * [`hardware`] — detects this machine's CPU, memory, caches and kernel.
//! * [`operations`] — the operation catalogue, with tiers, effects, error
//!   codes and resource hints.
//! * [`types`] — the type lattice, as `nova-types` publishes it.
//! * [`constraints`] — the limits the validator enforces.
//! * [`formats`] — the container formats, with `.nir` marked read-only.
//! * [`quantisation`] — the three quantisation schemes.
//! * [`benchmarks`] — the benchmark catalogue.
//!
//! # What this crate is not
//!
//! It is a **description**, not an implementation. Nothing here executes a
//! kernel, runs a benchmark, writes an IR module or measures a speed. The
//! resource figures in the catalogue are *hints* for early budget
//! estimation, not guarantees and not measurements.
//!
//! # Determinism
//!
//! The document contains no wall-clock time and no random value. Two builds
//! produce byte-identical canonical bytes, and the `generated_at_ms` field
//! carries a monotonic offset — zero by default.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own `nova-types`,
//! `nova-canonical` and `nova-errors` crates. No external crate, and no
//! `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod benchmarks;
pub mod constraints;
pub mod document;
pub mod formats;
pub mod hardware;
pub mod operations;
pub mod quantisation;
pub mod types;

pub use benchmarks::{BenchmarkGroup, GROUPS};
pub use document::CapabilityDocument;
pub use formats::{Format, FORMATS};
pub use hardware::{Cpu, CpuFeatures, HardwareProfile};
pub use operations::{Operation, OperationTier, OPERATIONS};
pub use quantisation::{QuantisationScheme, SCHEMES};

/// The schema identifier of the capability document.
pub const CAPABILITIES_SCHEMA_ID: &str = "nova.capabilities/1";

/// Detects the hardware of this machine and builds the capability document.
///
/// This is the entry point the agent interface's `capabilities()` operation
/// calls.
pub fn detect() -> CapabilityDocument {
    CapabilityDocument::detect()
}
