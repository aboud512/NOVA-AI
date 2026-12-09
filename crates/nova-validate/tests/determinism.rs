//! The determinism test.
//!
//! Validation is a pure function of (document, grant set, session envelope,
//! catalogue): the same request against the same catalogue produces the
//! same diagnostics in the same order, and the same plan bytes. This test
//! checks all three claims, twice over — a success case and a failure
//! case.

use nova_canonical::{parse, to_canonical_bytes, Value};
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::{validate, RegionKind};

const ARCHITECTURE: &str = r#"{
    "family": "decoder_transformer",
    "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
    "norm": "rms", "activation": "swiglu", "position": "rope",
    "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
}"#;

fn graph_document() -> Value {
    let text = format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-determinism",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ "mem" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 }},
    "seed": 7,
    "payload": {{
        "graph": {{
            "inputs": [
                {{ "id": "x", "type": {{ "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": ["batch", 4] }} }}
            ],
            "nodes": [
                {{ "id": "a", "op": "act.relu", "inputs": ["x"],
                   "out": {{ "id": "y", "type": {{ "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": ["batch", 4] }} }} }},
                {{ "id": "b", "op": "arith.add", "inputs": ["y", "y"],
                   "out": {{ "id": "z", "type": {{ "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": ["batch", 4] }} }} }}
            ],
            "outputs": ["z"]
        }}
    }}
}}"#
    );
    parse(&text).expect("the fixture must parse")
}

fn failing_document() -> Value {
    // The declared `unsafe` is ungranted, so stage 4 refuses deterministically.
    let text = format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-determinism",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "describe_model",
    "requires": {{ "effects": [ "unsafe", "net" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 }},
    "seed": 7,
    "payload": {{ "architecture": {ARCHITECTURE} }}
}}"#
    );
    parse(&text).expect("the fixture must parse")
}

fn grants_all() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

fn grants_without_unsafe() -> Grants {
    let mut grants = Grants::empty();
    let kept: Vec<Effect> = Effect::ALL
        .iter()
        .copied()
        .filter(|effect| *effect != Effect::Pure && *effect != Effect::Unsafe)
        .collect();
    grants
        .install(&GrantManifest::with_effects(kept))
        .expect("the first manifest is the issuance");
    grants
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

#[test]
fn the_same_document_produces_the_same_plan_bytes() {
    let document = graph_document();
    let grants = grants_all();
    let envelope = envelope();
    let first = validate(&document, &grants, &envelope).expect("the request validates");
    let second = validate(&document, &grants, &envelope).expect("the request validates");
    assert_eq!(first, second, "two validation runs produce equal plans");
    assert_eq!(
        first.to_canonical_bytes(),
        second.to_canonical_bytes(),
        "two validation runs produce identical canonical bytes"
    );
}

#[test]
fn the_same_document_produces_the_same_failure() {
    let document = failing_document();
    let grants = grants_without_unsafe();
    let envelope = envelope();
    let first = validate(&document, &grants, &envelope).expect_err("refused");
    let second = validate(&document, &grants, &envelope).expect_err("refused");
    assert_eq!(first, second, "two validation runs produce equal failures");
    assert_eq!(
        first.codes(),
        second.codes(),
        "two validation runs produce the same codes in the same order"
    );
}

#[test]
fn the_plan_bytes_round_trip_through_the_canonical_reader() {
    let document = graph_document();
    let grants = grants_all();
    let plan = validate(&document, &grants, &envelope()).expect("the request validates");
    let bytes = plan.to_canonical_bytes();
    let text = std::str::from_utf8(&bytes).expect("the plan is UTF-8");
    let reparsed = parse(text).expect("the plan bytes parse as canonical JSON");
    assert_eq!(
        to_canonical_bytes(&reparsed),
        bytes,
        "re-canonicalising the plan bytes yields the same bytes"
    );
}

#[test]
fn the_plan_satisfies_its_own_invariants() {
    let document = graph_document();
    let grants = grants_all();
    let plan = validate(&document, &grants, &envelope()).expect("the request validates");

    assert_eq!(plan.request_id, "r-determinism");
    assert_eq!(plan.intent, "build_graph");
    assert!(plan.region_kinds.contains(&RegionKind::TensorGraph));
    assert_eq!(plan.ops.len(), plan.provenance.len());
    for (index, record) in plan.provenance.iter().enumerate() {
        assert_eq!(record.ordinal as usize, index, "ordinals are sequential");
        assert_eq!(record.request_id, plan.request_id);
        assert_eq!(record.intent, plan.intent);
    }
    // The effect summary is sorted.
    let declared: Vec<&str> = plan.declared_effects.iter().map(String::as_str).collect();
    let mut sorted = declared.clone();
    sorted.sort_unstable();
    assert_eq!(declared, sorted);
}

#[test]
fn a_request_and_its_provenance_point_at_the_same_nodes() {
    let document = graph_document();
    let grants = grants_all();
    let plan = validate(&document, &grants, &envelope()).expect("the request validates");
    let paths: Vec<&str> = plan
        .provenance
        .iter()
        .map(|record| record.request_path.as_str())
        .collect();
    assert_eq!(paths[0], "intent");
    assert_eq!(paths[1], "payload.graph.nodes[0].op");
    assert_eq!(paths[2], "payload.graph.nodes[1].op");
}
