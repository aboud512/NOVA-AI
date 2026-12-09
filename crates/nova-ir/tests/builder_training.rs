//! The training builder conformance suite (Phase 3, unit P3-W3).
//!
//! The builder lowers a *validated* `configure_training` request into a
//! validated `train_loop` module. Nothing here executes anything.

use nova_canonical::parse;
use nova_ir::builder_training::build_configure_training;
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

/// The §4.4-shaped training request from `STRUCTURED_REQUEST_SCHEMA.md`
/// (with the §4.4 checkpoint block, hence the `fs` effect).
fn training_document(request_id: &str) -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "configure_training",
    "requires": {{ "effects": [ "mem", "fs" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 12345,
    "payload": {{
        "architecture": {{
            "family": "decoder_transformer",
            "params": {{ "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true }},
            "norm": "rms", "activation": "swiglu", "position": "rope"
        }},
        "training": {{
            "steps": 1000,
            "batch": {{ "strategy": "token_budget", "tokens": 4096, "accumulation": 4 }},
            "optimizer": {{ "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95],
                           "weight_decay": 0.1, "warmup": 100, "schedule": "cosine" }},
            "loss": {{ "kind": "cross_entropy" }},
            "clip": {{ "kind": "global_norm", "max_norm": 1.0 }},
            "checkpoint": {{ "every_steps": 500, "keep_last": 3, "path": "ckpt/" }}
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
        .expect("the sample training request validates");
    build_configure_training(&request, &plan)
}

#[test]
fn the_training_example_builds_a_train_loop_module_with_bound_steps() {
    let module = build(&training_document("r-train-0001")).expect("the example builds");

    assert_eq!(module.functions.len(), 1);
    assert_eq!(module.functions[0].name, "entry");

    let train_loop = module.functions[0]
        .regions
        .iter()
        .find(|region| region.kind == RegionKind::TrainLoop)
        .expect("one train_loop region");
    assert_eq!(train_loop.bound, Some(1000));
    assert_eq!(train_loop.ops.len(), 1);
    assert_eq!(train_loop.ops[0].op_id, "model.forward");
    assert_eq!(train_loop.budget.ops, Some(1000));

    // The function declares exactly the catalogue effects present plus
    // the fs the checkpoint path requires.
    assert!(module.functions[0].effects.contains(&Effect::Mem));
    assert!(module.functions[0].effects.contains(&Effect::Fs));
    assert_eq!(module.functions[0].effects.len(), 2);

    // A seed resource must be present — training from scratch requires
    // random initial weights from the declared seed.
    let seeds: Vec<_> = module
        .resources
        .iter()
        .filter(|resource| resource.kind == nova_ir::value::ResourceKind::Seed)
        .collect();
    assert_eq!(seeds.len(), 1);
    assert_eq!(seeds[0].seed, Some(12345));

    validate(&module).expect("the built module re-validates");
}

#[test]
fn every_op_carries_provenance_from_the_request_fields() {
    let module = build(&training_document("r-train-0002")).expect("the example builds");
    let debug = module.debug.expect("debug is present");
    assert_eq!(
        debug.provenance,
        vec![OpProvenance {
            func_id: 0,
            op_index: 0,
            request_id: "r-train-0002".to_owned(),
            request_path: "payload.architecture".to_owned(),
            intent: "configure_training".to_owned(),
        }],
    );
}

#[test]
fn a_missing_steps_field_is_refused_with_nova1006() {
    let document = training_document("r-train-0003")
        .replace(r#""steps": 1000,"#, r#""#);
    let value = parse(&document).expect("the document parses");
    let outcome = validate_request(&value, &grants_all(), &envelope());
    let failure = outcome.expect_err("missing steps are refused");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA1006".to_owned()), "got {codes:?}");
}

#[test]
fn a_checkpoint_path_without_the_fs_effect_is_refused_with_nova3003() {
    let document = training_document("r-train-0004")
        .replace(r#""requires": { "effects": [ "mem", "fs" ] },"#, r#""requires": { "effects": [ "mem" ] },"#);
    let value = parse(&document).expect("the document parses");
    let outcome = validate_request(&value, &grants_all(), &envelope());
    let failure = outcome.expect_err("checkpoint without fs is refused");
    let codes: Vec<String> = failure.errors.iter().map(|d| d.code.clone()).collect();
    assert!(codes.contains(&"NOVA3003".to_owned()), "got {codes:?}");
}

#[test]
fn a_training_request_with_an_artefact_is_refused_with_nova5024() {
    let with_weights = r#"{
    "schema": "nova.request/1",
    "request_id": "r-train-0005",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "configure_training",
    "requires": { "effects": [ "mem", "fs" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "seed": 12345,
    "payload": {
        "architecture": {
            "family": "decoder_transformer",
            "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": { "id": "m://models/alpha-1b", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
        },
        "training": {
            "steps": 100,
            "batch": { "strategy": "token_budget", "tokens": 4096, "accumulation": 4 },
            "optimizer": { "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95],
                           "weight_decay": 0.1, "warmup": 100, "schedule": "cosine" },
            "loss": { "kind": "cross_entropy" },
            "clip": { "kind": "global_norm", "max_norm": 1.0 },
            "checkpoint": { "every_steps": 100, "keep_last": 3, "path": "ckpt/" }
        }
    }
}"#;
    build(with_weights).err().expect("the weights artefact is incomplete");
    let diagnostics = build(&with_weights).err().expect("the artefact is incomplete");
    assert!(
        diagnostics.iter().any(|d| d.code == "NOVA5024"),
        "got {diagnostics:?}",
    );
}

#[test]
fn an_intent_other_than_configure_training_is_rejected_with_nova5010() {
    for intent in ["build_graph", "configure_inference"] {
        let document = training_document("r-train-0006")
            .replace(r#""intent": "configure_training""#, &format!(r#""intent": "{intent}""#));
        // The payload still shapes as `training`, so the substitution
        // fails validation at the payload stage — use schema-valid fixtures.
        let text = if intent == "build_graph" {
            r#"{
    "schema": "nova.request/1",
    "request_id": "r-train-0006",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 },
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
}"#
        } else {
            r#"{
    "schema": "nova.request/1",
    "request_id": "r-train-0006",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "configure_inference",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "payload": {
        "architecture": {
            "family": "decoder_transformer",
            "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
            "norm": "rms", "activation": "swiglu", "position": "rope"
        },
        "inference": {
            "prompt": { "kind": "text", "value": "hello" },
            "sampling": { "strategy": "greedy", "max_tokens": 32 }
        }
    }
}"#
        };
        let _ = document;
        let value = parse(text).expect("the fixture parses");
        let request = nova_validate::stage2_deserialisation::check(&value)
            .expect("the fixture parses");
        let plan = validate_request(&value, &grants_all(), &envelope())
            .expect("the pipeline validates other intents");
        let diagnostics = build_configure_training(&request, &plan)
            .err()
            .expect("the builder refuses other intents");
        assert!(
            diagnostics.iter().any(|d| d.code == "NOVA5010"),
            "intent {intent}: got {diagnostics:?}",
        );
    }
}

#[test]
fn the_same_request_builds_byte_identical_nir_twice() {
    let first = write(&build(&training_document("r-train-0007")).expect("first build"))
        .expect("first write");
    let second = write(&build(&training_document("r-train-0007")).expect("second build"))
        .expect("second write");
    assert_eq!(first, second);
}
