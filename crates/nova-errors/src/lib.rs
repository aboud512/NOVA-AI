//! The diagnostic registry — a faithful Rust transcription of
//! `AGENT_ERROR_CODES.md`.
//!
//! This crate is the Rust binding of the project's stable diagnostic
//! registry. The **document is the authority**: `AGENT_ERROR_CODES.md` defines
//! every code, its name, its severity and what it means. This crate mirrors
//! it, and a test in `tests/registry_coverage.rs` parses the document and
//! asserts that the two agree exactly — in both directions.
//!
//! That test is the point of this crate. If the document changes, the test
//! fails; the registry is never allowed to drift away from the contract that
//! clients branch on.
//!
//! # What the registry guarantees
//!
//! * **Every published code is present**, and every Rust entry corresponds to
//!   a published code. There are no invented codes.
//! * **Severity is the documented severity.** A code's severity may change
//!   only in a major schema version, because clients may branch on it
//!   (`AGENT_ERROR_CODES.md` §3).
//! * **Stage is the documented stage.** The same stability rule applies.
//! * **A meaning is never changed.** A changed meaning requires a new code.
//! * **The reserved ranges are not exposed.** Each family reserves
//!   `NOVA<x>990`–`NOVA<x>999` for internal diagnostics that must never
//!   reach a client (`AGENT_ERROR_CODES.md` §1.2). [`ErrorCode`] in
//!   `nova-types` marks them; this crate refuses to build an entry for one.
//!
//! # Dependencies
//!
//! None beyond the standard library and the workspace's own `nova-types`
//! crate. No external crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod diagnostic;
mod registry;
mod severity;
mod stage;

pub use diagnostic::Diagnostic;
pub use registry::{
    count_by_code, count_by_name, entries, lookup, lookup_by_name, ErrorEntry, ENTRIES,
};
pub use severity::Severity;
pub use stage::Stage;
