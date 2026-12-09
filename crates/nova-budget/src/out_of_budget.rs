//! The structured budget refusal.
//!
//! A budget refusal is a **value, not an abort** (`MEMORY_ENGINE_SPEC.md`
//! §4.4). It names the requested bytes, the available bytes, the level that
//! refused, and the path it was charged against, so a consumer can decide
//! whether to retry smaller, ask for a larger envelope, or refuse.
//!
//! # The codes
//!
//! Only codes published in `AGENT_ERROR_CODES.md` are used:
//!
//! | Code | Name | Used for |
//! |---|---|---|
//! | `NOVA4001` | `memory_budget_exceeded` | the request's declared memory exceeds the **session** envelope |
//! | `NOVA4021` | `budget_charge_exceeded` | an **operation's** charge exceeds the budget it was charged against |
//!
//! The distinction is the level that refused: a ceiling on a session or
//! above it is a session-envelope overrun (`NOVA4001`), while a ceiling on
//! the operation level itself is an operation charge overrun (`NOVA4021`).
//! Nothing here invents a code.

use crate::envelope::{BudgetLevel, BudgetPath};
use std::fmt;

/// The registry code for a session-level envelope overrun.
pub const MEMORY_BUDGET_EXCEEDED: &str = "NOVA4001";

/// The registry code for an operation-level charge overrun.
pub const BUDGET_CHARGE_EXCEEDED: &str = "NOVA4021";

/// A structured refusal to grant a reservation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutOfBudgetError {
    /// The registered code, from `AGENT_ERROR_CODES.md`.
    pub code: &'static str,
    /// The level whose ceiling refused the reservation.
    pub failed_level: BudgetLevel,
    /// The path the reservation was charged against.
    pub path: BudgetPath,
    /// The bytes the reservation asked for.
    pub requested_bytes: u64,
    /// The bytes still available at the failing level.
    pub available_bytes: u64,
    /// The bytes already reserved at the failing level.
    pub reserved_bytes: u64,
    /// A human-readable description.
    pub message: String,
}

impl OutOfBudgetError {
    /// Builds a refusal for a level that could not accommodate a request.
    ///
    /// The code is chosen by the level that refused, so the caller cannot
    /// attach the wrong one.
    pub fn new(
        failed_level: BudgetLevel,
        path: BudgetPath,
        requested_bytes: u64,
        available_bytes: u64,
        reserved_bytes: u64,
    ) -> OutOfBudgetError {
        let code = if failed_level.is_operation() {
            BUDGET_CHARGE_EXCEEDED
        } else {
            MEMORY_BUDGET_EXCEEDED
        };
        let message = format!(
            "reservation of {} bytes refused at the {} level: {} bytes available of {} reserved (path {})",
            requested_bytes,
            failed_level,
            available_bytes,
            reserved_bytes,
            path
        );
        OutOfBudgetError {
            code,
            failed_level,
            path,
            requested_bytes,
            available_bytes,
            reserved_bytes,
            message,
        }
    }

    /// The registry entry for this refusal's code.
    ///
    /// The code is looked up in the registry at construction, so a refusal
    /// always names a published code.
    pub fn registry_entry(&self) -> Option<&'static nova_errors::ErrorEntry> {
        nova_errors::lookup(self.code)
    }
}

impl fmt::Display for OutOfBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for OutOfBudgetError {}
