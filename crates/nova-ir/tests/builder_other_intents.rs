//! Conformance suite for the three remaining intents (Phase 3, unit
//! P3-W4): `describe_model`, `run_benchmark` and `inspect`.
//!
//! Every builder lowers a *validated* request to a validated `Module`;
//! none of them runs anything.

use nova_canonical::parse;
use nova_ir::builder_benchmark::build_run_benchmark;
use nova_ir::builder_describe::build_describe_model;
use nova_ir::builder_inspect::build_inspect;
use nova_ir::nir::write;
use nova_ir::validate;
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::validate as validate_request;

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

/// The §4.1 architecture example (no weights — the optional path).
fn describe_document(request_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "describe_model",
    "requires": {{ "effects": [ "pure" ] }},
    "resources": {{ "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 }},
    "payload": {{
        "architecture": {{
            "family": "decoder_transformer",
            "params": {{ "vocab_size": 32000, "d_model": 512, "n_layers": 6, "n_heads": 8,
                        "n_kv_heads": 8, "d_ff": 1376, "max_context": 2048, "tie_embeddings": true }},
            "norm": "rms", "activation": "swiglu", "position": "rope"
        }}
    }}
}}"#
    )
}

/// The same document, but with the (incomplete) weights artefact added.
fn describe_document_91(request_id: &str) -> String {
    describe_document(request_id).replace(
        r#"            "norm": "rms", "activation": "swiglu", "position": "rope"
"#,
        r#"            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": { "id": "m://models/alpha-1b", "version": "1.0.0",
                         "hash_alg": "sha256", "hash": "9f2c…c41a" }
"#,
    )
}

fn benchmark_document(request_id: &str, benchmark_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "run_benchmark",
    "requires": {{ "effects": [ "mem", "fs" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 2, "wall_ms": 60000 }},
    "payload": {{
        "benchmark": {{ "id": "{benchmark_id}", "profile": "HP-SKY" }}
    }}
}}"#
    )
}

fn inspect_document(request_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "inspect",
    "requires": {{ "effects": [ "pure" ] }},
    "resources": {{ "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 }},
    "payload": {{
        "target": {{ "kind": "ir_module", "id": "m://mod/one" }}
    }}
}}"#
    )
}

fn build<F>(document: &str, build: F) -> Result<nova_ir::Module, Vec<nova_errors::Diagnostic>>
where
    F: Fn(&nova_request::Request, &nova_validate::IrPlan) -> Result<nova_ir::Module, Vec<nova_errors::Diagnostic>>,
{
    let value = parse(document).expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value)
        .expect("the request parses");
    let plan = validate_request(&value, &grants_all(), &envelope())
        .expect("the sample request validates");
    build(&request, &plan)
}

// ---------------------------------------------------------- describe_model

#[test]
fn the_architecture_example_without_weights_builds_a_valid_module() {
    let module = build(&describe_document("r-describe-0001"), build_describe_model)
        .expect("the descriptor builds");
    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].name, "entry");
    assert_eq!(module.functions[0].regions[0].ops.len(), 0);
    assert_eq!(module.functions[0].regions[0].kind, nova_ir::regions::RegionKind::TensorGraph);
    assert!(validate(&module).is_ok(), "the built module validates");
    assert_eq!(module.capabilities.effects, [Effect::Pure].into_iter().collect());
    assert_eq!(module.debug.as_ref().expect("debug is present").provenance.len(), 0);
    assert_eq!(
        module.debug.as_ref().expect("debug is present").notes,
        vec!["payload.architecture".to_owned()],
    );
}

#[test]
fn the_example_with_the_incomplete_weights_artefact_is_refused_with_nova5024() {
    let diagnostics = build(&describe_document_91("r-describe-0002"), build_describe_model)
        .err()
        .expect("the artefact is incomplete");
    assert!(
        diagnostics.iter().any(|d| d.code == "NOVA5024"),
        "got {diagnostics:?}",
    );
}

#[test]
fn any_intent_but_describe_model_is_refused_with_nova5010() {
    // A schema-valid build_graph document: the pipeline rules, the builder
    // refuses the other intent.
    let value = parse(r#"{
    "schema": "nova.request/1",
    "request_id": "r-describe-0003",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 },
    "payload": {
        "graph": {
            "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 1, "shape": [8] } } ],
            "nodes": [
                { "id": "n1", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 1, "shape": [8] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#)
    .expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value)
        .expect("the request parses");
    let plan = validate_request(&value, &grants_all(), &envelope())
        .expect("a build_graph request validates");
    let diagnostics = build_describe_model(&request, &plan)
        .err()
        .expect("the builder refuses other intents");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5010"));
}

#[test]
fn two_builds_of_the_same_request_produce_byte_identical_nir() {
    let first = write(&build(&describe_document("r-describe-0004"), build_describe_model)
        .expect("first build"))
        .expect("first write");
    let second = write(&build(&describe_document("r-describe-0004"), build_describe_model)
        .expect("second build"))
        .expect("second write");
    assert_eq!(first, second);
}

// ------------------------------------------------------------- run_benchmark

#[test]
fn a_known_benchmarks_dispatch_module_builds() {
    let module = build(&benchmark_document("r-bench-0001", "BM-TENSOR-GEMM-AVX2"), build_run_benchmark)
        .expect("a published benchmark builds");
    assert_eq!(module.functions.len(), 1);
    let region = &module.functions[0].regions[0];
    assert_eq!(region.kind, nova_ir::regions::RegionKind::ControlRegion);
    assert_eq!(region.bound, Some(1));
    assert_eq!(region.ops.len(), 1);
    assert_eq!(region.ops[0].op_id, "const.tensor");
    assert_eq!(region.ops[0].results, vec![0]);
    assert_eq!(module.consts[0].bytes, b"BM-TENSOR-GEMM-AVX2".to_vec());
    assert_eq!(module.functions[0].results, vec![0]);
    assert_eq!(
        module.capabilities.effects,
        [Effect::Pure, Effect::Fs, Effect::Mem].into_iter().collect(),
    );
    assert!(validate(&module).is_ok(), "the built module re-validates");
    let provenance = &module.debug.as_ref().expect("debug is present").provenance;
    assert_eq!(provenance.len(), 1);
    assert_eq!(provenance[0].request_path, "payload.benchmark.id");
}

#[test]
fn an_unknown_benchmark_id_is_refused_at_stage_3_with_nova1001() {
    let document = benchmark_document("r-bench-0002", "BM-NOT-A-THING");
    let value = parse(&document).expect("the document parses");
    let outcome = validate_request(&value, &grants_all(), &envelope());
    let failure = outcome.expect_err("an unknown benchmark id is refused");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA1001".to_owned()), "got {codes:?}");
}

#[test]
fn run_benchmark_refuses_another_intent_with_nova5010() {
    let value = parse(r#"{
    "schema": "nova.request/1",
    "request_id": "r-bench-0003",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "inspect",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 },
    "payload": {
        "target": { "kind": "ir_module", "id": "m://mod/one" }
    }
}"#)
    .expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value)
        .expect("the request parses");
    let plan = validate_request(&value, &grants_all(), &envelope())
        .expect("an inspect request validates");
    let diagnostics = build_run_benchmark(&request, &plan)
        .err()
        .expect("the builder refuses other intents");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5010"));
}

#[test]
fn the_benchmark_request_produces_byte_identical_nir_twice() {
    let first = write(&build(&benchmark_document("r-bench-0004", "BM-TENSOR-GEMM-AVX2"), build_run_benchmark)
        .expect("first build"))
        .expect("first write");
    let second = write(&build(&benchmark_document("r-bench-0004", "BM-TENSOR-GEMM-AVX2"), build_run_benchmark)
        .expect("second build"))
        .expect("second write");
    assert_eq!(first, second);
}

// --------------------------------------------------------------- inspect

#[test]
fn the_inspect_stub_builds_a_valid_module() {
    let module = build(&inspect_document("r-inspect-0001"), build_inspect)
        .expect("the target builds");
    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].name, "entry");
    assert_eq!(module.functions[0].regions[0].ops.len(), 0);
    assert_eq!(module.functions[0].regions[0].kind, nova_ir::regions::RegionKind::TensorGraph);
    assert_eq!(module.functions[0].effects, [Effect::Pure].into_iter().collect());
    assert!(validate(&module).is_ok(), "the built module validates");
    assert_eq!(
        module.debug.as_ref().expect("debug is present").notes,
        vec!["payload.target".to_owned()],
    );
    assert_eq!(module.debug.as_ref().expect("debug is present").provenance.len(), 0);
}

#[test]
fn inspect_refuses_another_intent_with_nova5010() {
    let value = parse(r#"{
    "schema": "nova.request/1",
    "request_id": "r-inspect-0002",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 },
    "payload": {
        "graph": {
            "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 1, "shape": [8] } } ],
            "nodes": [
                { "id": "n1", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 1, "shape": [8] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#)
    .expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value)
        .expect("the request parses");
    let plan = validate_request(&value, &grants_all(), &envelope())
        .expect("a build_graph request validates");
    let diagnostics = build_inspect(&request, &plan)
        .err()
        .expect("the builder refuses other intents");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5010"));
}

#[test]
fn the_inspect_request_produces_byte_identical_nir_twice() {
    let first = write(&build(&inspect_document("r-inspect-0003"), build_inspect)
        .expect("first build"))
        .expect("first write");
    let second = write(&build(&inspect_document("r-inspect-0003"), build_inspect)
        .expect("second build"))
        .expect("second write");
    assert_eq!(first, second);
}

#[test]
fn every_built_module_revalidates_cleanly() {
    for module in [
        build(&describe_document("r-other-0001"), build_describe_model).expect("describe builds"),
        build(&benchmark_document("r-other-0002", "BM-MEM-BUDGET-LIMIT"), build_run_benchmark).expect("benchmark builds"),
        build(&inspect_document("r-other-0003"), build_inspect).expect("inspect builds"),
    ] {
        assert!(validate(&module).is_ok());
    }
}
