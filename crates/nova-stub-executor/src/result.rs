//! The document the stub executor produces.
//!
//! The stub executor does the R1 thing of Phase 1's exit criteria: it
//! takes a validated plan and hands back a well-formed, deterministic
//! document that claims nothing about compute. It **is** the production
//! stub for Phase 1 — it will be replaced by a real engine in Phase 2's
//! build-out, and every document it emits says so.
//!
//! The document is:
//!
//! * deterministic — the same plan yields the same bytes, always;
//! * honest — `metrics` are all `null`, and `notes` name it a stub;
//! * self-identifying — the artifact names the FNV-1a-64 digest of the
//!   canonical plan bytes, labelled as non-cryptographic;
//! * never a claim — nothing here is a measurement, a capability, or a
//!   benchmark.

use nova_agent_interface::{Artifact, MetricSet, ResultDocument};
use nova_canonical::Value;

/// The note every stub document carries.
pub const STUB_NOTE: &str =
    "stub executor: no engine was run and no measurement was taken; this is the Phase 1 production stub and must be replaced by a real engine before any capability claim";

/// Builds the stub result document for a plan.
///
/// `plan_hash` is the FNV-1a-64 digest of the canonical plan bytes,
/// provided by the caller (the crate recomputes deterministically).
pub fn stub_document(request_id: &str, intent: &str, plan: &nova_validate::IrPlan) -> ResultDocument {
    let plan_bytes = plan.to_canonical_bytes();
    let plan_hash = nova_agent_interface::fnv1a_64(&plan_bytes);

    let mut document = ResultDocument::new(
        request_id.to_owned(),
        nova_agent_interface::kind_for_intent(
            nova_request::Intent::parse(intent).expect("the plan carries a published intent"),
        ),
    );
    document.notes.push(STUB_NOTE.to_owned());
    document.artifacts.push(Artifact {
        id: "stub".to_owned(),
        kind: "stub".to_owned(),
        value: Value::object([
            (
                "plan_hash".to_owned(),
                Value::Int(plan_hash as i64),
            ),
            (
                "ops".to_owned(),
                Value::Array(
                    plan.ops
                        .iter()
                        .map(|op| Value::string(op.op_id.clone()))
                        .collect(),
                ),
            ),
            (
                "statement".to_owned(),
                Value::string(STUB_NOTE),
            ),
        ]),
    });
    // No metric is ever declared: nothing ran, so nothing was measured.
    document.metrics = MetricSet::default();
    document
}
