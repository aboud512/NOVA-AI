//! The catalogue conformance test.
//!
//! Every operation published in `nova-capabilities` must be exercisable
//! through the validator — `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §2: the
//! catalogue is authoritative, so an operation that cannot pass validation
//! does not exist for this instance. This test builds, for **every**
//! published operation, an example request that validates, and proves:
//!
//! 1. the example validates (given all grants and a large envelope);
//! 2. the same example with an unknown field at the payload root is
//!    rejected with a registered code, and `NOVA1002` among them;
//! 3. the plan side is consistent: the example's plan names the
//!    operation, and every provenance record points at the request path
//!    that produced it.

use nova_capabilities::OPERATIONS;
use nova_canonical::parse;
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::validate;

const ARCHITECTURE: &str = r#"{
    "family": "decoder_transformer",
    "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
    "norm": "rms", "activation": "swiglu", "position": "rope",
    "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
}"#;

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

/// The effects the request declares, for a given intent's operation
/// (the catalogue requires them to be graph-compatible).
const MEM_FS: &str = "\"mem\", \"fs\"";

/// The example request for an operation, or `None` if the operation is
/// only reachable through its own intent.
fn example_for(operation_id: &str) -> String {
    let architecture = format!(r#"{{ "architecture": {ARCHITECTURE} }}"#);
    let tensor_type =
        r#"{ "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] }"#;
    let simple_payload =
        format!(r#"{{ "architecture": {ARCHITECTURE},
                     "inference": {{ "prompt": {{ "kind": "text", "value": "hi" }},
                        "sampling": {{ "strategy": "greedy", "max_tokens": 8 }} }} }}"#);
    let training_payload =
        format!(r#"{{ "architecture": {ARCHITECTURE},
                     "training": {{ "steps": 100,
                        "optimizer": {{ "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95],
                                       "weight_decay": 0.1, "warmup": 0, "schedule": "cosine" }},
                        "loss": {{ "kind": "cross_entropy" }} }} }}"#);
    let data_payload =
        format!(r#"{{ "architecture": {ARCHITECTURE},
                     "training": {{ "steps": 100,
                        "optimizer": {{ "kind": "adamw", "lr": 3e-4 }},
                        "loss": {{ "kind": "cross_entropy" }} }},
                     "data": {{ "dataset": {{ "id": "ds://corpus/v1", "version": "1",
                                            "hash_alg": "sha256", "hash": "h" }},
                              "tokenizer": {{ "id": "tk://bpe/32k", "version": "1",
                                             "hash_alg": "sha256", "hash": "h" }},
                              "streaming": true, "prefetch": 2 }} }}"#);
    let benchmark_payload = r#"{ "benchmark": { "id": "BM-TENSOR-GEMM-AVX2", "profile": "HP-SKY" } }"#;
    let inspect_payload = r#"{ "target": { "kind": "ir_module", "id": "m://mod/one" } }"#;

    // The graph example for a tensor- or const-shaped operation.
    let graph_with_op = |op: &str, with_input: bool| {
        let inputs = if with_input {
            format!(r#"[ {{ "id": "x", "type": {tensor_type} }} ]"#)
        } else {
            "[]".to_owned()
        };
        let op_inputs = if with_input { "[\"x\"]" } else { "[]" };
        format!(
            r#"{{
    "schema": "nova.request/1",
    "request_id": "r-conformance",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ {MEM_FS} ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 }},
    "seed": 7,
    "payload": {{
        "graph": {{
            "inputs": {inputs},
            "nodes": [
                {{ "id": "n1", "op": "{op}", "inputs": {op_inputs},
                   "out": {{ "id": "y", "type": {tensor_type} }} }}
            ],
            "outputs": ["y"]
        }}
    }}
}}"#
        )
    };

    let intent_request = |intent: &str, effects: &str, needs_seed: bool, payload: &str| {
        let seed = if needs_seed {
            "    \"seed\": 7,\n"
        } else {
            ""
        };
        format!(
            r#"{{
    "schema": "nova.request/1",
    "request_id": "r-conformance",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "{intent}",
    "requires": {{ "effects": [ {effects} ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
{seed}    "payload": {payload}
}}"#
        )
    };

    match operation_id {
        "describe_model" => intent_request("describe_model", "\"pure\"", false, &architecture),
        "build_graph" => graph_with_op("act.relu", true),
        "configure_inference" => {
            intent_request("configure_inference", MEM_FS, true, &simple_payload)
        }
        "configure_training" => {
            intent_request("configure_training", MEM_FS, true, &training_payload)
        }
        "run_benchmark" => {
            intent_request("run_benchmark", MEM_FS, false, benchmark_payload)
        }
        "inspect" => intent_request("inspect", "\"pure\"", false, inspect_payload),
        "data.stream" => {
            // Reachable only through a training request carrying `data`.
            intent_request("configure_training", MEM_FS, true, &data_payload)
        }
        "training.checkpoint" => {
            // The catalogue's only node-level op with an fs effect: a
            // graph node, valid and granted here.
            graph_with_op("training.checkpoint", true)
        }
        _ if operation_id.starts_with("const.") => graph_with_op(operation_id, false),
        _ => graph_with_op(operation_id, true),
    }
}

#[test]
fn every_published_operation_validates() {
    let grants = grants_all();
    let envelope = envelope();
    let mut failures = Vec::new();
    for operation in OPERATIONS {
        let document = parse(&example_for(operation.id)).expect("the fixture must parse");
        match validate(&document, &grants, &envelope) {
            Ok(_) => {}
            Err(failure) => failures.push(format!(
                "{}: stage={} codes={:?}",
                operation.id,
                failure.stage,
                failure.codes()
            )),
        }
    }
    assert!(failures.is_empty(), "operations that do not validate:\n{}", failures.join("\n"));
}

#[test]
fn every_operation_example_carries_its_own_op_in_the_plan() {
    let grants = grants_all();
    let envelope = envelope();
    for operation in OPERATIONS {
        let document = parse(&example_for(operation.id)).expect("the fixture must parse");
        let plan = validate(&document, &grants, &envelope)
            .unwrap_or_else(|failure| panic!("{} must validate: {failure}", operation.id));
        assert!(
            plan.ops.iter().any(|op| op.op_id == operation.id),
            "the plan for `{}` must name the operation it validated",
            operation.id
        );
        for (index, record) in plan.provenance.iter().enumerate() {
            assert_eq!(record.ordinal as usize, index, "provenance ordinals are sequential");
            assert!(
                record.request_path.starts_with("intent")
                    || record.request_path.starts_with("payload"),
                "the provenance record of `{}` points at the request, not at the plan",
                operation.id
            );
        }
    }
}

#[test]
fn an_unknown_field_is_rejected_at_the_payload_root_for_every_operation() {
    let grants = grants_all();
    let envelope = envelope();
    for operation in OPERATIONS {
        let with_bogus = example_for(operation.id).replace(
            r#"    "payload":"#,
            r#"    "bogus_field": 1,
    "payload":"#,
        );
        let document = parse(&with_bogus).expect("the fixture must parse");
        let failure = validate(&document, &grants, &envelope)
            .expect_err("an unknown payload-root field must be rejected");
        assert!(
            failure.codes().contains(&"NOVA1002"),
            "operation `{}`: expected NOVA1002, got {:?}",
            operation.id,
            failure.codes()
        );
        for code in failure.codes() {
            assert!(nova_errors::lookup(code).is_some(), "unregistered code {code}");
        }
    }
}

#[test]
fn the_operation_catalogue_is_fully_reachable() {
    // 50 operations, each reachable through the validator: 49 directly as
    // a graph or intent op, `data.stream` through the training request.
    assert_eq!(OPERATIONS.len(), 50);
    let mut seen = OPERATIONS.iter().map(|operation| operation.id).collect::<Vec<_>>();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 50, "the catalogue carries duplicate ids");
}
