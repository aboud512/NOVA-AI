//! The pipeline order conformance test.
//!
//! `STRUCTURED_REQUEST_SCHEMA.md` §5 fixes the eight stages; §5 also fixes
//! that the **first** rejection is returned. This test injects an error
//! into each stage and proves that the earliest failing stage wins, that
//! its diagnostics — and only its diagnostics — are reported, and that the
//! order of stages 1 through 7 matches the pipeline order.
//!
//! Stage 8 cannot be injected: emission of the plan is by construction
//! infallible, because the plan is a value the canonical writer always
//! encodes. There is no injection for it here by design.

use nova_canonical::{parse, Value};
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::{validate, Stage};

/// The grant set, everything granted, for the stages that must not fail.
fn grants_all() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

/// A session envelope comfortably larger than the base documents need.
fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

/// The schema-valid architecture descriptor, shared by several documents.
const ARCHITECTURE: &str = r#"{
    "family": "decoder_transformer",
    "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
    "norm": "rms", "activation": "swiglu", "position": "rope",
    "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
}"#;

/// A conforming `configure_training` document; the seed is present, so
/// training from scratch is fine.
fn training_document(effects: &str, steps: i64) -> Value {
    let text = format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "configure_training",
    "requires": {{ "effects": [ {effects} ] }},
    "resources": {{ "mem_bytes": 1073741824, "threads": 2, "wall_ms": 600000 }},
    "seed": 7,
    "payload": {{
        "architecture": {ARCHITECTURE},
        "training": {{
            "steps": {steps},
            "optimizer": {{ "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95],
                           "weight_decay": 0.1, "warmup": 100, "schedule": "cosine" }},
            "loss": {{ "kind": "cross_entropy" }}
        }}
    }}
}}"#
    );
    parse(&text).expect("the fixture must parse")
}

#[test]
fn a_stage_1_failure_stops_the_pipeline_even_with_stage_2_and_3_errors_latent() {
    // The schema id is wrong (stage 1), the seed is negative (stage 2),
    // the sampling strategy is unpublished (stage 3) and the declared
    // `unsafe` is ungranted (stage 4). Stage 1 must win.
    let text = r#"{
    "schema": "nova.request/1-WRONG",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "configure_inference",
    "requires": { "effects": [ "unsafe" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "seed": -1,
    "payload": {
        "architecture": ARCH
    }
}"#
    .replace("ARCH", ARCHITECTURE);
    let document = parse(&text).expect("the fixture must parse");
    let grants = nova_session::Grants::empty();
    let failure = validate(&document, &grants, &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Envelope);
    assert_eq!(failure.codes(), vec!["NOVA1010"]);
}

#[test]
fn a_stage_2_failure_stops_the_pipeline_before_stage_3() {
    // The seed is a negative integer (stage 2, a range error), and the
    // sampling strategy is latently unpublished (stage 3).
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "configure_inference",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "seed": -1,
    "payload": {
        "architecture": ARCH
    }
}"#
    .replace("ARCH", ARCHITECTURE);
    let document = parse(&text).expect("the fixture must parse");
    let failure = validate(&document, &grants_all(), &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Deserialisation);
    assert_eq!(failure.codes(), vec!["NOVA2002"]);
}

#[test]
fn a_stage_3_failure_stops_the_pipeline_before_stage_4() {
    // The sampling strategy is not published (stage 3), and the declared
    // `unsafe` is latently ungranted (stage 4).
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "configure_inference",
    "requires": { "effects": [ "unsafe" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "seed": 7,
    "payload": {
        "architecture": ARCH,
        "inference": {
            "prompt": { "kind": "text", "value": "hello" },
            "sampling": { "strategy": "quantum", "max_tokens": 32 }
        }
    }
}"#
    .replace("ARCH", ARCHITECTURE);
    let document = parse(&text).expect("the fixture must parse");
    let grants = grants_all_except(Effect::Unsafe);
    let failure = validate(&document, &grants, &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Schema);
    assert_eq!(
        failure.codes(),
        vec!["NOVA1003"],
        "stage 3 reports the unknown strategy, not the stage-4 grant"
    );
}

#[test]
fn a_stage_4_failure_stops_the_pipeline_before_stage_5() {
    // The declared `unsafe` is ungranted (stage 4); the declared memory is
    // latently over the envelope (stage 5).
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "unsafe" ] },
    "resources": { "mem_bytes": 34359738368, "threads": 1, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [
                { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] } }
            ],
            "nodes": [
                { "id": "a", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;
    let document = parse(text).expect("the fixture must parse");
    let grants = grants_all_except(Effect::Unsafe);
    let failure = validate(&document, &grants, &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Capability);
    assert_eq!(failure.codes(), vec!["NOVA3004"]);
}

#[test]
fn a_stage_5_failure_stops_the_pipeline_before_stage_6() {
    // The declared memory exceeds the envelope (stage 5); the graph is
    // latently cyclic (stage 6).
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 34359738368, "threads": 1, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [
                { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] } }
            ],
            "nodes": [
                { "id": "a", "op": "act.relu", "inputs": ["b-out"],
                  "out": { "id": "a-out", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } },
                { "id": "b", "op": "act.relu", "inputs": ["a-out"],
                  "out": { "id": "b-out", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["a-out"]
        }
    }
}"#;
    let document = parse(text).expect("the fixture must parse");
    let failure = validate(&document, &grants_all(), &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Resource);
    assert_eq!(failure.codes(), vec!["NOVA4001"]);
}

#[test]
fn a_stage_6_failure_stops_the_pipeline_before_stage_7() {
    // The graph is cyclic (stage 6); the random op is latently missing its
    // seed (stage 7).
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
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
                { "id": "a", "op": "act.relu", "inputs": ["b-out"],
                  "out": { "id": "a-out", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } },
                { "id": "b", "op": "rand.normal", "inputs": ["a-out"],
                  "out": { "id": "b-out", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["a-out"]
        }
    }
}"#;
    let document = parse(text).expect("the fixture must parse");
    let failure = validate(&document, &grants_all(), &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::TypeShape);
    assert_eq!(failure.codes(), vec!["NOVA5016"]);
}

#[test]
fn a_stage_7_failure_is_reported_after_stage_6_passes() {
    // The training bound exceeds the published maximum (stage 7). There is
    // no graph, so stage 6 passes trivially.
    let document = training_document("\"mem\", \"fs\"", 1_048_577);
    let failure = validate(&document, &grants_all(), &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::IrConstruction);
    assert_eq!(failure.codes(), vec!["NOVA5014"]);
}

#[test]
fn the_first_stage_error_comes_first_across_stages() {
    // One document whose stage 3 and stage 4 both fail: the stage-3 error
    // wins over the stage-4 error, which is decided before stage 4 runs.
    let text = r#"{
    "schema": "nova.request/1",
    "request_id": "r-1",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "unsafe" ] },
    "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [
                { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] } }
            ],
            "nodes": [
                { "id": "a", "op": "no.such.op", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;
    let document = parse(text).expect("the fixture must parse");
    let grants = grants_all_except(Effect::Unsafe);
    let failure = validate(&document, &grants, &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Schema);
    assert_eq!(failure.codes(), vec!["NOVA1001"]);
}

#[test]
fn a_stage_1_failure_returns_every_envelope_diagnostic_in_order() {
    let text = r#"{
    "schema": "nova.request/1-WRONG",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 }
}"#;
    let document = parse(text).expect("the fixture must parse");
    let failure = validate(&document, &grants_all(), &envelope()).expect_err("refused");
    assert_eq!(failure.stage, Stage::Envelope);
    assert_eq!(
        failure.codes(),
        vec!["NOVA1010", "NOVA1006", "NOVA1006"],
        "the schema error first, then the missing request_id, then the missing payload, in fixed order"
    );
}

/// The grants minus one effect.
fn grants_all_except(except: Effect) -> Grants {
    let mut grants = Grants::empty();
    let kept: Vec<Effect> = Effect::ALL
        .iter()
        .copied()
        .filter(|effect| *effect != Effect::Pure && *effect != except)
        .collect();
    grants
        .install(&GrantManifest::with_effects(kept))
        .expect("the first manifest is the issuance");
    grants
}
