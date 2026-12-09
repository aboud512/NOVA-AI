//! The inference builder conformance suite (Phase 3, unit P3-W2).
//!
//! The builder lowers a *validated* `configure_inference` request into a
//! validated `Module` — the inference plan of `NOVA_IR_SPEC.md` §5.3 —
//! with provenance attached per op. Nothing here executes anything.

use nova_canonical::parse;
use nova_ir::builder_inference::build_configure_inference;
use nova_ir::nir::write;
use nova_ir::regions::RegionKind;
use nova_ir::{validate, OpProvenance};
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

/// The maximal §9.1-shaped request this schema can express: the `text`
/// prompt, greedy sampling, no `requires.externs` and no `weights`
/// artefact (the schema's weights record carries no `size_bytes`, which
/// `.nir` §8 requires — `O-phase3-01`).
fn inference_document(request_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "configure_inference",
    "requires": {{ "effects": [ "mem" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 7,
    "payload": {{
        "architecture": {{
            "family": "decoder_transformer",
            "params": {{ "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true }},
            "norm": "rms", "activation": "swiglu", "position": "rope"
        }},
        "inference": {{
            "prompt": {{ "kind": "text", "value": "hello" }},
            "sampling": {{ "strategy": "greedy", "max_tokens": 32 }}
        }}
    }}
}}"#
    )
}

/// The §9.1 example exactly as printed in
/// `STRUCTURED_REQUEST_SCHEMA.md` — including `requires.externs` and
/// `architecture.weights`.
fn inference_document_91_verbatim(request_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "configure_inference",
    "requires": {{ "effects": [ "mem" ], "externs": [ "m://models/tiny" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 7,
    "payload": {{
        "architecture": {{
            "family": "decoder_transformer",
            "params": {{ "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true }},
            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": {{ "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }}
        }},
        "inference": {{
            "prompt": {{ "kind": "text", "value": "hello" }},
            "sampling": {{ "strategy": "greedy", "max_tokens": 32 }}
        }}
    }}
}}"#
    )
}

fn build(document: &str) -> Result<nova_ir::Module, Vec<nova_errors::Diagnostic>> {
    let value = parse(document).expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value)
        .expect("the request parses");
    let plan = validate_request(&value, &grants_all(), &envelope())
        .expect("the sample request validates");
    build_configure_inference(&request, &plan)
}

#[test]
fn the_valid_inference_example_produces_a_valid_module() {
    let module = build(&inference_document("r-inf-0001")).expect("the example builds");

    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].name, "entry");

    let orchestration = &module.functions[0].regions[0];
    assert_eq!(orchestration.kind, RegionKind::Orchestration);

    let ids: Vec<&str> = orchestration
        .ops
        .iter()
        .map(|op| op.op_id.as_str())
        .collect();
    assert_eq!(
        ids,
        ["resource.acquire_model", "resource.acquire_tokenizer", "model.forward"],
    );

    // The nested regions execute in order: the decode loop, then the
    // releases.
    let kinds: Vec<RegionKind> = orchestration
        .regions
        .iter()
        .map(|region| region.kind)
        .collect();
    assert_eq!(kinds, [RegionKind::ControlRegion, RegionKind::TensorGraph]);

    validate(&module).expect("the built module re-validates");
}

#[test]
fn each_op_carries_provenance_from_its_payload_source() {
    let module = build(&inference_document("r-inf-0002")).expect("the example builds");
    let debug = module.debug.expect("debug is present");

    let paths: Vec<&str> = debug
        .provenance
        .iter()
        .map(|record| record.request_path.as_str())
        .collect();
    assert_eq!(
        paths,
        [
            "payload.architecture", // resource.acquire_model
            "payload.architecture", // resource.acquire_tokenizer
            "payload.inference",    // model.forward (prefill)
            "payload.inference",    // model.forward (decode step)
            "payload.architecture", // resource.release_model
            "payload.architecture", // resource.release_tokenizer
        ],
    );

    for (index, record) in debug.provenance.iter().enumerate() {
        assert_eq!(record, &OpProvenance {
            func_id: 0,
            op_index: index as u32,
            request_id: "r-inf-0002".to_owned(),
            request_path: record.request_path.clone(),
            intent: "configure_inference".to_owned(),
        });
    }
}

#[test]
fn the_decode_loop_is_a_control_region_with_the_declared_max_tokens() {
    let module = build(&inference_document("r-inf-0003")).expect("the example builds");
    let orchestration = &module.functions[0].regions[0];
    let decode = orchestration
        .regions
        .iter()
        .find(|region| region.kind == RegionKind::ControlRegion)
        .expect("a decode control region exists");
    assert_eq!(decode.bound, Some(32), "bound == sampling.max_tokens");
    assert_eq!(decode.ops.len(), 1);
    assert_eq!(decode.ops[0].op_id, "model.forward");
}

#[test]
fn an_intent_other_than_configure_inference_is_rejected_with_nova5010() {
    // Each intent gets a schema-valid document so the pipeline accepts it
    // and the builder's own refusal is what is under test.
    let fixtures = [
        // build_graph: a minimal valid graph.
        (
            "build_graph",
            r#"{
    "schema": "nova.request/1",
    "request_id": "r-inf-0004",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } ],
            "nodes": [
                { "id": "n1", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#,
        ),
        // describe_model: a valid architecture descriptor.
        (
            "describe_model",
            r#"{
    "schema": "nova.request/1",
    "request_id": "r-inf-0004",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "describe_model",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 },
    "payload": {
        "architecture": {
            "family": "decoder_transformer",
            "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
            "norm": "rms", "activation": "swiglu", "position": "rope"
        }
    }
}"#,
        ),
    ];
    for (intent, document) in fixtures {
        let value = parse(document).expect("the document parses");
        let request = nova_validate::stage2_deserialisation::check(&value)
            .expect("the request parses");
        let plan = validate_request(&value, &grants_all(), &envelope())
            .expect("the pipeline validates other intents");
        let diagnostics = build_configure_inference(&request, &plan)
            .err()
            .expect("the builder refuses other intents");
        assert!(
            diagnostics.iter().any(|d| d.code == "NOVA5010"),
            "intent {intent}: got {diagnostics:?}",
        );
    }
}

#[test]
fn the_verbatim_91_example_is_refused_with_nova5024() {
    // The §9.1 example carries `requires.externs` and
    // `architecture.weights`; the `.nir` §8 reference record this builder
    // would emit requires `size_bytes > 0`, which this schema cannot
    // carry. The builder refuses rather than fabricate one.
    let diagnostics = build(&inference_document_91_verbatim("r-inf-0005"))
        .err()
        .expect("the artefact cannot be referenced completely");
    assert!(
        diagnostics.iter().any(|d| d.code == "NOVA5024"),
        "got {diagnostics:?}",
    );
}

#[test]
fn a_request_with_a_blank_extern_id_is_refused_before_the_builder() {
    // A blank id is refused at the earliest failing stage of the
    // pipeline (stage 3, `NOVA1007`); the builder never sees it.
    let document = inference_document_91_verbatim("r-inf-0006")
        .replace(r#""id": "m://models/tiny""#, r#""id": """#);
    let value = parse(&document).expect("the document parses");
    let outcome = validate_request(&value, &grants_all(), &envelope());
    let failure = outcome.expect_err("blank ids are rejected");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA1007".to_owned()), "got {codes:?}");
}

#[test]
fn a_prompt_kind_other_than_text_is_refused_with_nova1004() {
    let document = inference_document("r-inf-0007")
        .replace(r#""kind": "text""#, r#""kind": "image""#);
    let diagnostics = build(&document).err().expect("the prompt kind is refused");
    assert!(
        diagnostics.iter().any(|d| d.code == "NOVA1004"),
        "got {diagnostics:?}",
    );
}

#[test]
fn the_same_request_builds_byte_identical_nir_twice() {
    let first = write(&build(&inference_document("r-inf-0008")).expect("first build"))
        .expect("first write");
    let second = write(&build(&inference_document("r-inf-0008")).expect("second build"))
        .expect("second write");
    assert_eq!(first, second);
}

#[test]
fn the_built_module_carries_no_io_write_or_network_effects() {
    let module = build(&inference_document("r-inf-0009")).expect("the example builds");
    let op_ids: Vec<&str> = module
        .functions
        .iter()
        .flat_map(|function| function.regions.iter().flat_map(|region| region.ops.iter().map(|op| op.op_id.as_str())))
        .collect();
    for op in &op_ids {
        assert!(!op.starts_with("io."), "no io op in the inference plan");
        assert!(!op.starts_with("net."), "no net op in the inference plan");
    }
    let effects: Vec<String> = module.capabilities.effects.iter().map(|e| e.as_str().to_owned()).collect();
    assert_eq!(effects, ["mem", "fs"]);
}

#[test]
fn a_request_without_sampling_max_tokens_is_refused_before_the_builder_returns() {
    let document = inference_document("r-inf-0010")
        .replace(r#", "max_tokens": 32"#, "");
    let diagnostics = build(&document).err().expect("a decode bound must exist");
    assert!(
        diagnostics.iter().any(|d| d.code == "NOVA5012"),
        "got {diagnostics:?}",
    );
}
