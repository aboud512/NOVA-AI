//! The Phase 1 stub executor.
//!
//! The production stub executor of Phase 1: **deliberate, deterministic,
//! engine-free**. It exists so the executor slot of `nova-agent-interface`
//! is occupied by something honest — a document that says a validated plan
//! was accepted and that nothing ran — and so the conformance suites can
//! run end to end without an engine, an IR, a tensor, a kernel or a
//! benchmark.
//!
//! * It implements the `Executor` trait of `nova-agent-interface`.
//! * It executes no operation, reads no artefact, allocates nothing.
//! * The same `IrPlan` always produces byte-identical output.
//! * Every metric in the produced document is `null`.
//! * Every document names this executor as a stub that must be replaced.
//!
//! It is not an interpreter, not a kernel, not a benchmark, and not IR.
//!
//! # Dependencies
//!
//! The standard library and the workspace's own crates. No external
//! crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod executor;
pub mod result;

pub use executor::StubExecutor;
pub use result::{STUB_NOTE, stub_document};
