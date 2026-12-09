//! The executor trait.
//!
//! An executor receives the validated plan of a request and returns the
//! result document the interface will hand to the caller. This is the only
//! extension point Phase 1 defines; the production stub executor and the
//! conformance suites are W8's scope, not this crate's.
//!
//! # Synchronous by design
//!
//! The trait is synchronous: `execute` runs on the caller's stack, returns
//! the document, and never blocks on an I/O channel. An async state machine
//! is a possible later shape; it is deliberately **not** built here, so
//! that Phase 1 ships an interface whose semantics are readable end to end.
//!
//! # What an executor may not do
//!
//! * map memory, call a kernel, run a model, or claim a measurement it did
//!   not make — an honest executor writes `ok: false` or returns
//!   `NOVA7003`-shaped failures;
//! * hold or forge handles, mutate session state, or bypass validation —
//!   it receives the plan, nothing else;
//! * add a metric that was not measured. A missing metric is `null`.

use crate::result::ResultDocument;
use nova_canonical::Value;
use nova_validate::IrPlan;

/// An in-process executor of validated plans.
pub trait Executor: Send + Sync + std::fmt::Debug {
    /// Executes the plan against the document that validated into it and
    /// returns the result document.
    ///
    /// The returned document's `request_id`, `kind` and `schema` are
    /// re-asserted by the interface after the call: an executor may fill
    /// in artifacts, metrics and notes, but may not rename the request or
    /// the schema id.
    ///
    /// `plan` is the validated plan; `document` is the *same document that
    /// passed validation*, so an executor never has to guess what the
    /// request was. Neither argument confers the ability to skip
    /// validation: it has already run.
    fn execute(&self, plan: &IrPlan, document: &Value) -> ResultDocument;
}
