//! The vertical spine (Phase 5, unit W3).
//!
//! One path, end to end, using only the published crates — **no stub
//! executor is involved anywhere in this file**:
//!
//! ```text
//! capabilities (discovery) → open_session (grants) → submit
//!   → status → result(ok:true) → artifacts { plan, results }
//! ```
//!
//! The executor under test is `nova-vm-executor::NovaVmExecutor`, which
//! lowers the validated `build_graph` request with the real IR builder and
//! runs it on the real `nova-vm` reference interpreter. The `results`
//! artifact carries the interpreter's own output values — nothing here is
//! fabricated, nothing is timed, and no performance claim is made.
//!
//! The fixture is a minimal `build_graph` request: two seeded
//! `rand.uniform` draws, an `arith.add`, and a `reduce.sum`. The
//! brief's literal fixture (`const.tensor` ×2) is **not submittable** —
//! `const.tensor` is not published in the capability catalogue
//! (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.3; `nova-capabilities/src/operations.rs`)
//! and stage 3 refuses it with `NOVA1001`. `rand.uniform` is published,
//! seeded, and deterministic: seed 7 yields the interpreter's output pinned
//! below (`3.388212203979492_f32`).

use nova_agent_interface::{LocalNovaAgentInterface, NovaAgentInterface};
use nova_canonical::Value;
use nova_conformance::support;
use nova_request::parse_str;
use nova_types::Effect;
use nova_vm_executor::NovaVmExecutor;

/// The spine fixture: two seeded uniform draws, added, then summed.
const SPINE_REQUEST: &str = r#"{
  "schema": "nova.request/1",
  "request_id": "r-0001",
  "client": { "name": "agent-host", "version": "0.1" },
  "intent": "build_graph",
  "requires": { "effects": [ "mem", "fs" ] },
  "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
  "seed": 7,
  "payload": {
    "graph": {
      "inputs": [],
      "nodes": [
        { "id": "a", "op": "rand.uniform", "inputs": [],
          "out": { "id": "t1", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "b", "op": "rand.uniform", "inputs": [],
          "out": { "id": "t2", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "c", "op": "arith.add", "inputs": ["t1", "t2"],
          "out": { "id": "t3", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "out", "op": "reduce.sum", "inputs": ["t3"],
          "out": { "id": "sum", "type": { "kind": "tensor", "element": "f32",
                     "rank": 0, "shape": [] } } }
      ],
      "outputs": ["sum"]
    }
  }
}"#;

/// A conforming `describe_model` request (used for the honest refusal).
const DESCRIBE_REQUEST: &str = r#"{
  "schema": "nova.request/1",
  "request_id": "r-0002",
  "client": { "name": "agent-host", "version": "0.1" },
  "intent": "describe_model",
  "requires": { "effects": [ "pure" ] },
  "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 1000 },
  "seed": 7,
  "payload": {
    "architecture": {
      "family": "decoder_transformer",
      "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                  "n_kv_heads": 4, "d_ff": 688, "max_context": 1024,
                  "tie_embeddings": true },
      "norm": "rms", "activation": "swiglu", "position": "rope"
    }
  }
}"#;

fn spine_request() -> nova_request::Request {
    parse_str(SPINE_REQUEST).expect("the fixture parses")
}

#[test]
fn the_agent_loop_runs_end_to_end_without_any_stub() {
    // Discovery: the capabilities document is there and carries the
    // catalogue and the profile.
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(NovaVmExecutor::new());
    let capabilities = interface.capabilities().to_value();
    let published_values = capabilities
        .get("operations")
        .map(|operations| operations.as_array().to_vec())
        .expect("operations is an array");
    let published: Vec<&str> = published_values
        .iter()
        .filter_map(|entry| entry.get("id").and_then(Value::as_str))
        .collect();
    assert!(published.contains(&"arith.add"));

    let profile_id = capabilities
        .get("hardware")
        .and_then(|hardware| hardware.get("profile_id"))
        .and_then(Value::as_str);
    assert_eq!(profile_id, Some("HP-SKY"));

    // Admission: mem + fs granted.
    let session = interface.open_session(support::grants_all()).expect("open");

    // Submit the graph fixture.
    let request = spine_request();
    let handle = interface.submit(&session, request).expect("admitted");
    assert_eq!(
        interface.status(&handle).expect("status").as_str(),
        "accepted"
    );

    // Execute.
    let document = interface.result(&handle).expect("the reference executor runs");

    // The execution happened, honestly reported, with values produced.
    assert_eq!(document.ok, true, "the reference interpreter executes the graph");
    assert_eq!(document.kind, "graph");
    assert_eq!(
        interface.status(&handle).expect("status").as_str(),
        "completed"
    );

    // Artifacts: the interface-curated plan artifact and the executor's
    // results artifact.
    let ids: Vec<&str> = document.artifacts.iter().map(|a| a.id.as_str()).collect();
    assert!(ids.contains(&"plan"));
    assert!(ids.contains(&"results"));

    // The ir_plan artifact: the real op list.
    let plan = document
        .artifacts
        .iter()
        .find(|a| a.id == "plan")
        .expect("the plan artifact");
    let op_ids: Vec<&str> = plan
        .value
        .get("ops")
        .expect("the plan artifact carries the op list")
        .as_array()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(op_ids, ["build_graph", "rand.uniform", "rand.uniform", "arith.add", "reduce.sum"]);

    // The results artifact: the reference interpreter's own output.
    let results = document
        .artifacts
        .iter()
        .find(|a| a.id == "results")
        .expect("the results artifact");
    let result_0 = results
        .value
        .get("values")
        .and_then(|values| values.get("result_0"))
        .expect("result_0 is present");
    assert_eq!(result_0.get("kind").and_then(Value::as_str), Some("tensor"));
    assert_eq!(result_0.get("element").and_then(Value::as_str), Some("f32"));
    assert_eq!(result_0.get("dims"), Some(&Value::Array(vec![])));
    assert_eq!(
        result_0.get("data"),
        // The reference interpreter's own output for seed 7; deterministic.
        Some(&Value::Array(vec![Value::Float(3.388212203979492)])),
        "the reference interpreter's output for seed 7 is pinned in this test"
    );
    assert_eq!(
        results
            .value
            .get("accounting")
            .and_then(|accounting| accounting.get("ops_executed"))
            .and_then(Value::as_int),
        Some(4)
    );

    // Every metric is null — nothing was measured, or claimed anywhere.
    let metrics = document.metrics.to_value();
    for key in [
        "ttft_ms",
        "decode_tokens_per_s",
        "peak_rss_bytes",
        "model_load_ms",
        "allocation_count",
        "reserved_bytes",
    ] {
        assert_eq!(metrics.get(key), Some(&Value::Null));
    }
}

#[test]
fn the_same_fixture_produces_the_same_result_twice() {
    // Determinism of the reference interpreter path: two fresh instances of
    // the same process, same request, same document.
    let build = || {
        let interface = LocalNovaAgentInterface::new();
        interface.set_executor(NovaVmExecutor::new());
        let session = interface.open_session(support::grants_all()).expect("open");
        let handle = interface.submit(&session, spine_request()).expect("admitted");
        interface.result(&handle).expect("the executor runs")
    };
    let first = build();
    let second = build();
    assert_eq!(first.to_canonical_string(), second.to_canonical_string());
}

#[test]
fn a_session_missing_fs_grant_is_refused_before_execution_with_nova3002() {
    // The same request, submitted to a session that lacks `fs`.
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(NovaVmExecutor::new());
    let session = interface
        .open_session(support::grants_with(&[Effect::Mem]))
        .expect("open");
    let failure = interface
        .submit(&session, spine_request())
        .expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3002"]);
}

#[test]
fn without_an_executor_installed_the_result_fails_with_nova7003() {
    let interface = LocalNovaAgentInterface::new();
    let session = interface.open_session(support::grants_all()).expect("open");
    let handle = interface.submit(&session, spine_request()).expect("admitted");
    let failure = interface.result(&handle).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA7003"]);
}

#[test]
fn an_unimplemented_intent_is_refused_honestly() {
    // describe_model is published, the executor does not implement it; the
    // answer is an honest refusal, never a fabricated execution.
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(NovaVmExecutor::new());
    let session = interface.open_session(support::grants_all()).expect("open");
    let request = parse_str(DESCRIBE_REQUEST).expect("the fixture parses");
    let handle = interface.submit(&session, request).expect("admitted");
    let document = interface.result(&handle).expect("the executor runs");
    assert_eq!(document.ok, false);
    assert_eq!(document.kind, "describe");
    let diagnostics = document
        .artifacts
        .iter()
        .find(|a| a.id == "diagnostics")
        .expect("the refusal carries a diagnostics artifact");
    let entries = diagnostics.value.as_array();
    assert!(entries
        .iter()
        .any(|entry| entry.get("code").and_then(Value::as_str) == Some("NOVA7003")));
    assert!(document.notes.iter().any(|note| note.contains("no engine")));
}
