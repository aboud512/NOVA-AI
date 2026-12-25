//! Unit and contract tests for the NOVA reference executor (`nova-vm-executor`).
//!
//! Zero external dependencies; exercises only the public `Executor` contract
//! and verifies honest refusal codes and deterministic diagnostics output.

use std::collections::BTreeSet;

use nova_agent_interface::Executor;
use nova_canonical::Value;
use nova_validate::IrPlan;
use nova_vm_executor::{NovaVmExecutor, BUILD_GRAPH_KIND};

fn empty_plan(request_id: &str, intent: &str) -> IrPlan {
    IrPlan {
        request_id: request_id.to_owned(),
        intent: intent.to_owned(),
        seed: None,
        region_kinds: Vec::new(),
        loop_bound: None,
        declared_effects: BTreeSet::new(),
        required_effects: BTreeSet::new(),
        ops: Vec::new(),
        provenance: Vec::new(),
    }
}

#[test]
fn build_graph_kind_matches_graph_contract() {
    assert_eq!(BUILD_GRAPH_KIND, "graph");
}

#[test]
fn non_build_graph_intent_is_refused_with_nova7003() {
    let executor = NovaVmExecutor::new();
    let plan = empty_plan("r-0001", "train");
    let result = executor.execute(&plan, &Value::Null);

    assert!(!result.ok, "unsupported intents must return ok: false");
    assert_eq!(result.request_id, "r-0001");
    assert_eq!(result.kind, BUILD_GRAPH_KIND);
    assert_eq!(result.artifacts.len(), 1);
    assert_eq!(result.artifacts[0].id, "diagnostics");
    assert_eq!(result.artifacts[0].kind, "diagnostics");

    let encoded = result.to_canonical_string();
    assert!(
        encoded.contains("NOVA7003"),
        "expected NOVA7003 refusal code in diagnostics, got: {encoded}"
    );
}

#[test]
fn invalid_build_graph_document_returns_diagnostics_honestly() {
    let executor = NovaVmExecutor::new();
    let plan = empty_plan("r-0002", "build_graph");
    let result = executor.execute(&plan, &Value::Null);

    assert!(!result.ok, "a null request document must not succeed");
    assert_eq!(result.request_id, "r-0002");
    assert_eq!(result.kind, BUILD_GRAPH_KIND);
    assert_eq!(result.artifacts.len(), 1);
    assert_eq!(result.artifacts[0].id, "diagnostics");
    assert_eq!(result.artifacts[0].kind, "diagnostics");
}

#[test]
fn refusals_are_deterministic_for_identical_inputs() {
    let executor = NovaVmExecutor::new();
    let plan = empty_plan("r-0003", "infer");
    let first = executor.execute(&plan, &Value::Null);
    let second = executor.execute(&plan, &Value::Null);

    assert_eq!(first, second);
    assert_eq!(first.to_canonical_string(), second.to_canonical_string());
}
