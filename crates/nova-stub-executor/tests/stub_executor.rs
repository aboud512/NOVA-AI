//! The stub executor conformance suite.
//!
//! The production stub must be exactly what Phase 1 needs: deterministic,
//! engine-free, and loud about being a stub.

use nova_agent_interface::{kind_for_intent, NovaAgentInterface, LocalNovaAgentInterface};
use nova_canonical::{parse, Value};
use nova_stub_executor::StubExecutor;
use nova_validate::IrPlan;

const GRAPH_REQUEST: &str = r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [
                { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] } }
            ],
            "nodes": [
                { "id": "a", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;

fn graph_plan() -> IrPlan {
    let source = parse(GRAPH_REQUEST).expect("the fixture parses");
    let grants = {
        let mut grants = nova_session::Grants::empty();
        grants
            .install(&nova_session::GrantManifest::with_effects([
                nova_types::Effect::Mem,
            ]))
            .expect("the first manifest is the issuance");
        grants
    };
    let envelope = nova_session::ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000);
    nova_validate::validate(&source, &grants, &envelope).expect("the request validates")
}

#[test]
fn the_same_plan_produces_the_same_bytes() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    let first = executor.execute(&plan, &nova_canonical::Value::Null);
    let second = executor.execute(&plan, &nova_canonical::Value::Null);
    assert_eq!(first, second);
    assert_eq!(
        first.to_canonical_string(),
        second.to_canonical_string(),
        "two calls produce identical canonical bytes"
    );
}

#[test]
fn two_identical_plans_flow_to_identical_documents() {
    let interface_a = LocalNovaAgentInterface::new();
    interface_a.set_executor(StubExecutor::new());
    let interface_b = LocalNovaAgentInterface::new();
    interface_b.set_executor(StubExecutor::new());

    let grants = |memory: u64| {
        nova_agent_interface::CapabilityGrants::all(
            nova_session::ResourceEnvelope::new()
                .with_memory(memory)
                .with_threads(4)
                .with_wall_clock(1_000_000),
        )
    };
    let document_of = |interface: &LocalNovaAgentInterface| {
        let session = interface.open_session(grants(1 << 30)).expect("open");
        let request = nova_request::parse_str(GRAPH_REQUEST).expect("fixture parses");
        let handle = interface.submit(&session, request).expect("admitted");
        interface.result(&handle).expect("executed").to_canonical_string()
    };
    assert_eq!(document_of(&interface_a), document_of(&interface_b));
}

#[test]
fn the_result_document_parses_through_the_canonical_reader() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    let document = executor.execute(&plan, &nova_canonical::Value::Null);
    let text = document.to_canonical_string();
    let reparsed = parse(&text).expect("the document parses");
    assert_eq!(
        nova_canonical::to_canonical_string(&reparsed),
        text,
        "the document survives a parse → re-canonicalise round-trip"
    );
    assert_eq!(
        reparsed.get("schema").and_then(Value::as_str),
        Some("nova.request.result/1")
    );
    assert_eq!(reparsed.get("ok").and_then(Value::as_bool), Some(true));
}

#[test]
fn no_metric_value_is_ever_declared() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    let document = executor.execute(&plan, &nova_canonical::Value::Null);
    let metrics = document.metrics.to_value();
    for key in [
        "ttft_ms",
        "decode_tokens_per_s",
        "peak_rss_bytes",
        "model_load_ms",
        "allocation_count",
        "reserved_bytes",
    ] {
        assert_eq!(
            metrics.get(key).expect("the metric field exists"),
            &Value::Null,
            "{key} must be null — nothing ran"
        );
    }
}

#[test]
fn the_document_names_itself_as_a_stub_and_carries_the_plan_hash() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    let document = executor.execute(&plan, &nova_canonical::Value::Null);
    assert!(document
        .notes
        .iter()
        .any(|note| note.contains("stub executor")));
    let stub_artifact = document
        .artifacts
        .iter()
        .find(|artifact| artifact.kind == "stub")
        .expect("the stub artifact is present");
    assert!(stub_artifact
        .value
        .get("plan_hash")
        .and_then(Value::as_int)
        .is_some());
    // The interface appends its own ir_plan artifact on top of this one;
    // the stub does not duplicate it.
    assert!(!document
        .artifacts
        .iter()
        .any(|artifact| artifact.kind == "ir_plan"));
}

#[test]
fn repeated_calls_are_identical() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    for _ in 0..8 {
        let document = executor.execute(&plan, &nova_canonical::Value::Null);
        assert_eq!(document.to_canonical_string(), executor.execute(&plan, &nova_canonical::Value::Null).to_canonical_string());
    }
}

#[test]
fn the_intent_of_the_plan_sets_the_kind() {
    use nova_agent_interface::Executor;
    let executor = StubExecutor::new();
    let plan = graph_plan();
    let document = executor.execute(&plan, &nova_canonical::Value::Null);
    assert_eq!(document.kind, kind_for_intent(nova_request::Intent::BuildGraph));
}
