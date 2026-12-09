//! The IR builder conformance suite (Phase 3, unit P3-W1).
//!
//! The builder lowers a *validated* `build_graph` request into a validated
//! `Module`. Nothing here executes anything, and the VM is not involved.

use nova_canonical::{parse, Value};
use nova_ir::builder::build_graph;
use nova_ir::nir::{read, write};
use nova_ir::{validate, Module, OpProvenance};
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::validate as validate_request;

const TENSOR_2X2_F32: &str = r#"{ "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] }"#;

fn grants_all() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

fn graph_request(request_id: &str, client: &str, graph: &str) -> Value {
    let text = format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "{client}", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ "pure" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 }},
    "payload": {{
        "graph": {graph}
    }}
}}"#
    );
    parse(&text).expect("the sample document parses")
}

fn sample_graph() -> String {
    format!(
        r#"{{
    "inputs": [ {{ "id": "x", "type": {TENSOR_2X2_F32} }} ],
    "nodes": [
        {{ "id": "n1", "op": "arith.add", "inputs": ["x", "x"],
           "out": {{ "id": "y", "type": {TENSOR_2X2_F32} }} }}
    ],
    "outputs": ["y"]
}}"#
    )
}

fn build(value: &Value) -> Result<Module, Vec<nova_errors::Diagnostic>> {
    // The builder receives the Request (stage 2's output) and the validated
    // plan (stage 7's output). Neither is fabricated here.
    let request = nova_validate::stage2_deserialisation::check(value)
        .expect("the request parses");
    let plan = validate_request(
        value,
        &grants_all(),
        &envelope(),
    )
    .expect("the sample request validates");
    build_graph(&request, &plan)
}

#[test]
fn the_sample_builds_a_valid_module() {
    let document = graph_request("r-graph-0001", "agent-host", &sample_graph());
    let module = build(&document).expect("the graph builds");
    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].name, "entry");
    assert_eq!(module.functions[0].regions.len(), 1);
    assert_eq!(module.functions[0].regions[0].ops.len(), 1);
    assert_eq!(module.functions[0].regions[0].ops[0].op_id, "arith.add");
    assert!(validate(&module).is_ok(), "the built module validates");
}

#[test]
fn the_round_trip_matches_partial_fields() {
    let document = graph_request("r-graph-0002", "agent-host", &sample_graph());
    let module = build(&document).expect("the graph builds");

    let bytes = write(&module).expect("the module writes");
    let decoded = read(&bytes).expect("the container decodes");

    // The fields the builder owns, verbatim from the request.
    assert_eq!(decoded.meta.request_id.as_deref(), Some("r-graph-0002"));
    assert_eq!(decoded.meta.name, module.meta.name);
    assert_eq!(decoded.meta.producer, module.meta.producer);
    assert_eq!(decoded.meta.toolchain_version, module.meta.toolchain_version);
    assert_eq!(decoded.schema_versions, module.schema_versions);

    // The type table and the function, verbatim.
    assert_eq!(decoded.types, module.types);
    assert_eq!(decoded.functions, module.functions);
    assert_eq!(decoded.capabilities, module.capabilities);

    // Provenance: the same records, byte for byte.
    assert_eq!(decoded.debug, module.debug);

    // Resources: the id strings are not representable in the container;
    // compare the rest of each record.
    assert_eq!(decoded.resources.len(), module.resources.len());
    for (a, b) in decoded.resources.iter().zip(module.resources.iter()) {
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.ownership, b.ownership);
        assert_eq!(a.lifetime, b.lifetime);
        assert_eq!(a.mem_bytes, b.mem_bytes);
        assert_eq!(a.seed, b.seed);
        assert_eq!(a.hardware, b.hardware);
        assert_eq!(a.reuse, b.reuse);
    }
}

#[test]
fn every_op_carries_provenance_matching_its_request_path() {
    let document = graph_request("r-graph-0003", "agent-host", &sample_graph());
    let module = build(&document).expect("the graph builds");

    let provenance = &module.debug.expect("debug present").provenance;
    assert_eq!(provenance.len(), 1);
    assert_eq!(
        provenance[0],
        OpProvenance {
            func_id: 0,
            op_index: 0,
            request_id: "r-graph-0003".to_owned(),
            request_path: "payload.graph.nodes[0].op".to_owned(),
            intent: "build_graph".to_owned(),
        },
    );
}

#[test]
fn an_unknown_op_is_rejected_by_the_pipeline_with_nova1001() {
    let graph = sample_graph().replace("arith.add", "arith.frobnicate");
    let document = graph_request("r-graph-0004", "agent-host", &graph);
    let result = validate_request(&document, &grants_all(), &envelope());
    let failure = result.expect_err("unknown ops are rejected");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA1001".to_owned()), "got {codes:?}");
}

#[test]
fn modules_from_distinct_clients_build_independent_tables() {
    let a = build(&graph_request("r-graph-a", "client-a", &sample_graph()))
        .expect("client a builds");
    let b = build(&graph_request("r-graph-b", "client-b", &sample_graph()))
        .expect("client b builds");

    // The tables are equal as values; nothing is shared between the two
    // calls, and the validation evidence is per-module.
    assert_eq!(a.types, b.types);
    assert!(validate(&a).is_ok());
    assert!(validate(&b).is_ok());
    assert_eq!(a.meta.request_id.as_deref(), Some("r-graph-a"));
    assert_eq!(b.meta.request_id.as_deref(), Some("r-graph-b"));
    assert_ne!(a.meta.name, b.meta.name);
    assert_ne!(a.debug, b.debug);
}

#[test]
fn the_same_request_produces_byte_identical_nir() {
    let first = build(&graph_request("r-graph-0005", "agent-host", &sample_graph()))
        .expect("first build");
    let second = build(&graph_request("r-graph-0005", "agent-host", &sample_graph()))
        .expect("second build");
    assert_eq!(write(&first).expect("write"), write(&second).expect("write"));
}

#[test]
fn a_duplicate_node_id_is_rejected_with_nova5025() {
    let graph = r#"{
        "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } ],
        "nodes": [
            { "id": "n1", "op": "arith.add", "inputs": ["x", "x"],
              "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } },
            { "id": "n1", "op": "act.relu", "inputs": ["y"],
              "out": { "id": "z", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } }
        ],
        "outputs": ["y", "z"]
    }"#;
    // The graph now carries two nodes with the same id `n1`; the pipeline
    // refuses at the duplicate-identifier stage.
    let document = graph_request("r-graph-0006", "agent-host", &graph);
    let result = validate_request(&document, &grants_all(), &envelope());
    let failure = result.expect_err("duplicate node ids are rejected");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA5025".to_owned()), "got {codes:?}");
}

#[test]
fn a_graph_without_inputs_is_rejected_with_nova1006() {
    let graph = r#"{
        "nodes": [
            { "id": "n1", "op": "arith.add", "inputs": ["x", "x"],
              "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } }
        ],
        "outputs": ["y"]
    }"#;
    let document = graph_request("r-graph-0007", "agent-host", graph);
    let result = validate_request(&document, &grants_all(), &envelope());
    let failure = result.expect_err("a graph without inputs is rejected");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA1006".to_owned()), "got {codes:?}");
}

#[test]
fn a_request_with_externs_is_refused_by_the_builder_with_nova5024() {
    // The pipeline accepts externs (no stage rejects them); the builder does
    // not materialise external artefacts, so it refuses instead of
    // fabricating a record.
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-graph-0008",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "pure" ], "externs": [ "m://models/tiny" ] },
    "resources": { "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } ],
            "nodes": [
                { "id": "n1", "op": "arith.add", "inputs": ["x", "x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;
    let document = parse(text).expect("the document parses");
    let request: nova_request::Request = nova_validate::stage2_deserialisation::check(&document)
        .expect("the request parses");
    let plan = validate_request(&document, &grants_all(), &envelope())
        .expect("the pipeline accepts the externs");
    let diagnostics = build_graph(&request, &plan).err().expect("the builder refuses");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5024"), "got {diagnostics:?}");
}
