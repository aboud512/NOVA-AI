//! Canonical-form stability.
//!
//! The canonical bytes are a pure function of the value (ADR-0024): same
//! input, same bytes, always — and the whole pipeline inherits that
//! property. This test proves it three ways: the discovery document, the
//! request→plan round trip through the interface, and a 100-round
//! byte-identical replay.

use nova_agent_interface::NovaAgentInterface;
use nova_canonical::{parse, to_canonical_string, Value};
use nova_conformance::support::*;

#[test]
fn the_capability_document_is_byte_stable_across_100_runs() {
    let interface = configured();
    let first = to_canonical_string(&interface.capabilities().to_value());
    for _ in 0..100 {
        assert_eq!(to_canonical_string(&interface.capabilities().to_value()), first);
    }
}

#[test]
fn the_plan_and_result_are_byte_stable_across_100_runs() {
    // Two fresh interfaces executing the same request produce the same
    // result document bytes — the whole pipeline is deterministic.
    let (first, second) = two_configured();
    let result = |interface: &nova_agent_interface::LocalNovaAgentInterface| {
        submit_graph(interface, "r-0001")
    };
    let first_document = result(&first).to_canonical_string();
    let second_document = result(&second).to_canonical_string();
    assert_eq!(first_document, second_document);
    for _ in 0..100 {
        assert_eq!(result(&first).to_canonical_string(), first_document);
    }
}

#[test]
fn the_plan_hash_is_identical_across_instances() {
    let (first, second) = two_configured();
    let plan_hash = |interface: &nova_agent_interface::LocalNovaAgentInterface| {
        submit_graph(interface, "r-0001")
            .artifacts
            .into_iter()
            .find(|artifact| artifact.kind == "ir_plan")
            .expect("the plan artifact")
            .value
            .get("plan_hash")
            .and_then(Value::as_int)
            .expect("the plan hash")
    };
    assert_eq!(plan_hash(&first), plan_hash(&second));
}

#[test]
fn the_result_document_survives_a_canonical_round_trip() {
    let interface = configured();
    let document = submit_graph(&interface, "r-0001").to_value();
    let text = to_canonical_string(&document);
    let reparsed = parse(&text).expect("the document parses");
    assert_eq!(to_canonical_string(&reparsed), text);
    assert_eq!(
        reparsed.get("schema").and_then(Value::as_str),
        Some("nova.request.result/1")
    );
}

#[test]
fn two_identical_requests_to_different_sessions_are_identical_documents() {
    let interface = configured();
    let first_document = submit_graph(&interface, "r-0001").to_value();
    let second_document = submit_graph(&interface, "r-0001").to_value();
    assert_eq!(first_document, second_document);
}
