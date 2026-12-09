//! Hierarchical budget accounting.
//!
//! This crate implements the **accounting half** of the memory budget: the
//! hierarchy, the pre-flight reservation discipline and the structured
//! refusal. It is the part of `MEMORY_ENGINE_SPEC.md` §4 that can be decided
//! before any bytes are touched.
//!
//! # What it does
//!
//! * A [`ResourceEnvelope`] declares a ceiling per level of the hierarchy
//!   `process → session → model → layer → operation`.
//! * A [`Ledger`] tracks the bytes reserved at each level, the peak, the
//!   outstanding reservations, and the release counters.
//! * A reservation is granted only if **every** level on the path can
//!   accommodate it; otherwise the request is **refused** with a structured
//!   [`OutOfBudgetError`].
//!
//! # What it does not do
//!
//! It does not allocate, does not call an allocator, does not map memory,
//! does not run a runtime and does not measure a resident set. `reserved_bytes`
//! is an accounting figure.
//!
//! # The promise it makes, and the one it does not
//!
//! The discipline guarantees **safe, structured failure on budget refusal**:
//! a refusal is a value carrying the requested bytes, the available bytes and
//! the path that refused, and the process continues.
//!
//! It makes **no claim** that memory exhaustion can be prevented. Exhaustion
//! cannot be prevented in general; it can only be budgeted, detected,
//! degraded and failed safely (`MEMORY_ENGINE_SPEC.md` §4.5).
//!
//! # Dependencies
//!
//! The standard library, plus the workspace's own `nova-errors` crate for the
//! registry lookup. No external crate, and no `libc` (ADR-0010 §2.2).

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

mod envelope;
mod ledger;
mod memory_budget;
mod out_of_budget;

pub use envelope::{BudgetLevel, BudgetLimit, BudgetPath, ResourceEnvelope};
pub use ledger::{Ledger, LedgerSnapshot, ReservationId};
pub use memory_budget::{
    MemoryBudget, MemoryBudgetConfig, MemoryBudgetError, MemoryBudgetSnapshot, MemoryCategory,
    MemoryReservation,
};
pub use out_of_budget::{OutOfBudgetError, BUDGET_CHARGE_EXCEEDED, MEMORY_BUDGET_EXCEEDED};
