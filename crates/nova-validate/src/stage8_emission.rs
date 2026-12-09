//! Stage 8 — Emission.
//!
//! The plan is serialised through the canonical writer
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 8). This stage does not write
//! a file, does not produce `.nir`, does not serialise to disk and never
//! emits anything a client could execute: the bytes are the audit trail of
//! what the validator decided, for the pipeline's caller to keep or to
//! discard.
//!
//! Emission cannot fail for a plan that reached this stage: the plan is a
//! value the canonical writer always encodes. `NOVA5022` is the code for a
//! module entering validation in non-canonical form — it is never
//! fabricated here, because the writer is the canonical writer.
//!
//! This stage exists so the pipeline always has the same shape — eight
//! stages, the last one delegating to the canonical form of the IR module —
//! and so that emitting the plan is part of validation, not an accident of
//! the caller's choice.

use crate::ir_plan::IrPlan;

/// Emits the canonical bytes of the plan.
pub fn emit(plan: &IrPlan) -> Vec<u8> {
    plan.to_canonical_bytes()
}

/// The canonical JSON text of the plan.
pub fn render(plan: &IrPlan) -> String {
    plan.to_canonical_string()
}
