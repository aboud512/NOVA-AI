//! The stub executor itself.

use nova_agent_interface::{Executor, ResultDocument};
use nova_canonical::Value;
use nova_validate::IrPlan;

use crate::result::stub_document;

/// The Phase 1 production stub executor.
///
/// It computes nothing and claims nothing. It exists so the executor
/// slot of the in-process interface has an honest, deterministic
/// occupant for Phase 1 — the interface's conformance suite runs against
/// it, and Phase 2 replaces it with real engines.
#[derive(Debug, Clone, Copy, Default)]
pub struct StubExecutor;

impl StubExecutor {
    /// A new stub executor.
    pub const fn new() -> StubExecutor {
        StubExecutor
    }
}

impl Executor for StubExecutor {
    fn execute(&self, plan: &IrPlan, _document: &Value) -> ResultDocument {
        stub_document(&plan.request_id, &plan.intent, plan)
    }
}
