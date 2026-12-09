//! The failure a validation run produces.
//!
//! Every diagnostic a client receives carries a code published in
//! `AGENT_ERROR_CODES.md`; the severity and the registry stage of that code
//! come from the registry in `nova-errors`, never from the call site. What
//! the validator adds is the **pipeline stage** that rejected the request,
//! so a client can react at the right level
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, §6).

use std::fmt;

use nova_errors::Diagnostic;

use crate::stage::Stage;

/// A rejected validation run.
///
/// The failure names the **earliest** stage that found a problem and
/// carries that stage's full diagnostic set, in the stage's fixed
/// diagnostic order. Later stages do not run: a request that fails stage 3
/// is never lowered to an IR plan, never admitted and never charged.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationFailure {
    /// The stage of the pipeline that rejected the request.
    pub stage: Stage,
    /// Every diagnostic that stage produced, in the stage's fixed order.
    pub errors: Vec<Diagnostic>,
}

impl ValidationFailure {
    /// Builds a failure for a stage.
    pub fn new(stage: Stage, errors: Vec<Diagnostic>) -> ValidationFailure {
        ValidationFailure { stage, errors }
    }

    /// The codes of the diagnostics, in diagnostic order.
    pub fn codes(&self) -> Vec<&str> {
        self.errors.iter().map(|error| error.code.as_str()).collect()
    }

    /// Consumes the failure and yields its diagnostics.
    pub fn into_errors(self) -> Vec<Diagnostic> {
        self.errors
    }
}

impl fmt::Display for ValidationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "validation failed at stage {}: {}",
            self.stage,
            self.errors
                .iter()
                .map(|error| error.code.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl std::error::Error for ValidationFailure {}
