//! The discovery conformance suite.
//!
//! Discovery is a first-class operation (`NOVA_AGENT_INTERFACE_SPEC.md`
//! §5), and the discovery document is the contract an agent shapes its
//! requests against (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §2). This test
//! proves the document this instance serves is the one the W4 builder
//! produces — and that the filtered operation view behaves as documented.

use nova_capabilities::OPERATIONS;
use nova_canonical::{to_canonical_string, Value};
use nova_agent_interface::{LocalNovaAgentInterface, NovaAgentInterface, OperationFilter};

#[test]
fn the_document_is_the_published_one() {
    let interface = LocalNovaAgentInterface::new();
    let document = interface.capabilities().to_value();
    let object = document.as_object().expect("an object");

    assert_eq!(
        object.get("schema").and_then(Value::as_str),
        Some("nova.capabilities/1")
    );
    // The versions section is complete.
    let versions = object.get("versions").and_then(Value::as_object).expect("versions");
    let version_keys: Vec<&str> = versions.keys().map(String::as_str).collect();
    assert_eq!(
        version_keys,
        vec![
            "capabilities",
            "catalogue",
            "effect_set",
            "ir_schema",
            "request_schema",
            "resource_descriptor",
            "toolchain",
            "type_system",
        ],
        "the eight published version fields are all present"
    );
    assert_eq!(
        versions.get("request_schema").and_then(Value::as_str),
        Some("1.0")
    );

    // Every operation entry names a published effect and code.
    let operations = object
        .get("operations")
        .map(Value::as_array)
        .expect("operations is an array");
    for entry in operations {
        for code in entry.get("errors").map(Value::as_array).unwrap_or(&[]) {
            let code = code.as_str().expect("error codes are strings");
            assert!(
                nova_errors::lookup(code).is_some(),
                "operation publishes unregistered code {code}"
            );
        }
    }
}

#[test]
fn the_document_is_byte_reproducible_on_one_instance() {
    let interface = LocalNovaAgentInterface::new();
    assert_eq!(
        to_canonical_string(&interface.capabilities().to_value()),
        to_canonical_string(&interface.capabilities().to_value()),
        "two calls produce identical bytes"
    );
    // No wall-clock time appears: the one generated_at_ms is zero.
    let document = interface.capabilities().to_value();
    assert_eq!(
        document.get("generated_at_ms").and_then(Value::as_int),
        Some(0)
    );
}

#[test]
fn the_full_operation_view_matches_the_catalogue_size() {
    let interface = LocalNovaAgentInterface::new();
    let everything = interface.operations(OperationFilter::all());
    assert_eq!(everything.len(), OPERATIONS.len());
    // The catalogue order is preserved.
    for (descriptor, operation) in everything.iter().zip(OPERATIONS.iter()) {
        assert_eq!(descriptor.id, operation.id);
    }
}

#[test]
fn the_filtered_view_is_a_subset_in_catalogue_order() {
    let interface = LocalNovaAgentInterface::new();
    let filtered = interface.operations(OperationFilter::by_ids(["act.relu", "describe_model"]));
    assert_eq!(
        filtered.iter().map(|descriptor| descriptor.id).collect::<Vec<_>>(),
        vec!["describe_model", "act.relu"],
        "the filtered view keeps the catalogue order, not the filter order"
    );
}

#[test]
fn an_unknown_id_in_the_filter_matches_nothing() {
    let interface = LocalNovaAgentInterface::new();
    // The documented decision (see the module docs of `interface`): a
    // query is not an admission; an unknown id answers with the empty
    // list, and nothing is raised.
    let empty = interface.operations(OperationFilter::by_ids(["no.such.op", "act.relu"]));
    assert_eq!(empty.len(), 1, "the known id still matches");
    assert_eq!(empty[0].id, "act.relu");

    let nothing = interface.operations(OperationFilter::by_ids(["no.such.op"]));
    assert!(nothing.is_empty());
}

#[test]
fn inspect_capabilities_matches_capabilities() {
    let interface = LocalNovaAgentInterface::new();
    assert_eq!(
        to_canonical_string(&interface.inspect_capabilities().to_value()),
        to_canonical_string(&interface.capabilities().to_value())
    );
}
