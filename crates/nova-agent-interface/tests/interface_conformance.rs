//! The interface conformance suite.
//!
//! Proves the in-process interface exposes the contract of
//! `NOVA_AGENT_INTERFACE_SPEC.md` §2.1: discovery, sessions, submission,
//! status, result, cancellation, events and introspection — and that the
//! failure paths are structured, registered and deterministic.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use nova_canonical::{to_canonical_string, Value};
use nova_request::{parse_str, Request};
use nova_session::ResourceEnvelope;
use nova_types::Effect;
use nova_validate::IrPlan;
use nova_agent_interface::{
    Artifact, CapabilityGrants, Executor, LocalNovaAgentInterface,
    NovaAgentInterface, OperationFilter, ResultDocument,
};

/// An executor that succeeds and counts its calls.
#[derive(Debug)]
struct StubExecutor {
    calls: Arc<AtomicUsize>,
    ok: bool,
}

impl Executor for StubExecutor {
    fn execute(&self, plan: &IrPlan, _document: &nova_canonical::Value) -> ResultDocument {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut document = ResultDocument::new(
            plan.request_id.clone(),
            nova_agent_interface::kind_for_intent(
                nova_request::Intent::parse(&plan.intent).expect("a published intent"),
            ),
        );
        document.ok = self.ok;
        document.artifacts.push(Artifact {
            id: "text".to_owned(),
            kind: "text".to_owned(),
            value: Value::string("hello".to_owned()),
        });
        document
    }
}

fn inference_request() -> Request {
    inference_request_with_id("r-0001")
}

fn inference_request_with_id(request_id: &str) -> Request {
    let text = format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "configure_inference",
    "requires": {{ "effects": [ "mem", "fs" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 7,
    "payload": {{
        "architecture": {{
            "family": "decoder_transformer",
            "params": {{ "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024,
                        "tie_embeddings": true }},
            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": {{ "id": "m://models/tiny", "version": "1.0.0",
                         "hash_alg": "sha256", "hash": "abc123" }}
        }},
        "inference": {{
            "prompt": {{ "kind": "text", "value": "hello" }},
            "sampling": {{ "strategy": "greedy", "max_tokens": 8 }}
        }}
    }}
}}"#
    );
    parse_str(&text).expect("the fixture must parse")
}

fn graph_request(op: &str) -> Request {
    parse_str(&format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ "mem" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 }},
    "payload": {{
        "graph": {{
            "inputs": [
                {{ "id": "x", "type": {{ "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] }} }}
            ],
            "nodes": [
                {{ "id": "a", "op": "{op}", "inputs": ["x"],
                   "out": {{ "id": "y", "type": {{ "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": [4, 4] }} }} }}
            ],
            "outputs": ["y"]
        }}
    }}
}}"#
    ))
    .expect("the fixture must parse")
}

fn grants_all() -> CapabilityGrants {
    CapabilityGrants::all(
        ResourceEnvelope::new()
            .with_memory(1 << 30)
            .with_threads(4)
            .with_wall_clock(1_000_000),
    )
}

fn grants_without_net() -> CapabilityGrants {
    CapabilityGrants::with_effects(
        [Effect::Mem, Effect::Io, Effect::Fs],
        ResourceEnvelope::new()
            .with_memory(1 << 30)
            .with_threads(4)
            .with_wall_clock(1_000_000),
    )
}

fn configured() -> (LocalNovaAgentInterface, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(StubExecutor {
        calls: Arc::clone(&calls),
        ok: true,
    });
    (interface, calls)
}

#[test]
fn the_capabilities_document_matches_the_published_spec() {
    let interface = LocalNovaAgentInterface::new();
    let document = interface.capabilities().to_value();
    let object = document.as_object().expect("an object");
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "benchmarks",
            "constraints",
            "formats",
            "generated_at_ms",
            "hardware",
            "operations",
            "quantization_schemes",
            "schema",
            "types",
            "versions",
        ],
        "the document carries exactly the ten published sections"
    );
    assert_eq!(
        object.get("schema").and_then(Value::as_str),
        Some("nova.capabilities/1")
    );
    assert_eq!(
        object.get("generated_at_ms").and_then(Value::as_int),
        Some(0),
        "the document is byte-reproducible; no wall clock is read"
    );
    let operations = object
        .get("operations")
        .map(Value::as_array)
        .expect("operations is an array");
    assert!(!operations.is_empty(), "the catalogue is not empty");
    // Two calls on one instance produce identical bytes.
    assert_eq!(
        to_canonical_string(&interface.capabilities().to_value()),
        to_canonical_string(&interface.inspect_capabilities().to_value())
    );
}

#[test]
fn operations_filter_unknown_ids_yield_an_empty_list() {
    let interface = LocalNovaAgentInterface::new();
    assert!(!interface.operations(OperationFilter::all()).is_empty());
    let relu = interface.operations(OperationFilter::by_ids(["act.relu"]));
    assert_eq!(relu.len(), 1);
    assert_eq!(relu[0].id, "act.relu");
    assert!(relu[0].is_published());
    // The documented decision: an unknown id in the filter matches nothing.
    assert!(interface
        .operations(OperationFilter::by_ids(["no.such.op"]))
        .is_empty());
}

#[test]
fn open_close_cycle_returns_a_report() {
    let (interface, _) = configured();
    let session = interface
        .open_session(grants_all())
        .expect("the session opens");
    let info = interface.session_info(&session).expect("info readable");
    assert_eq!(info.state.as_str(), "ready");
    assert!(info.effects.contains(&"mem".to_owned()));

    let report = interface.close_session(&session).expect("the close succeeds");
    assert_eq!(
        report.to_value().get("schema").and_then(Value::as_str),
        Some("nova.session/1")
    );
    let closed = interface.session_info(&session).expect("info readable after close");
    assert_eq!(closed.state.as_str(), "closed");
    // A closed session accepts nothing.
    let failure = interface
        .submit(&session, inference_request())
        .expect_err("a closed session refuses submissions");
    assert_eq!(failure.codes(), vec!["NOVA7002"]);
    // A closed session cannot be closed again.
    let failure = interface
        .close_session(&session)
        .expect_err("a closed session cannot close twice");
    assert_eq!(failure.codes(), vec!["NOVA7002"]);
}

#[test]
fn submit_valid_request_flows_accepted_then_completed() {
    let (interface, calls) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, inference_request())
        .expect("the request is admitted");
    assert_eq!(
        interface.status(&handle).expect("status readable").as_str(),
        "accepted"
    );

    let document = interface.result(&handle).expect("the executor runs");
    assert_eq!(document.request_id, "r-0001");
    assert_eq!(document.kind, "inference");
    assert!(document.ok);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        interface.status(&handle).expect("status readable").as_str(),
        "completed"
    );

    // The result carries the plan artifact, produced by the interface.
    let plan_artifact = document
        .artifacts
        .iter()
        .find(|artifact| artifact.kind == "ir_plan")
        .expect("the plan artifact is always present");
    assert!(plan_artifact
        .value
        .get("plan_hash")
        .and_then(Value::as_int)
        .is_some());
    // Every metric the executor did not measure is null.
    assert_eq!(
        document
            .metrics
            .to_value()
            .get("ttft_ms")
            .expect("metric present"),
        &Value::Null
    );
}

#[test]
fn submit_graph_with_unknown_op_is_refused_with_a_registered_code() {
    let (interface, calls) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let failure = interface
        .submit(&session, graph_request("no.such.op"))
        .expect_err("an unknown operation is refused");
    assert!(failure.codes().contains(&"NOVA1001"));
    assert_eq!(calls.load(Ordering::SeqCst), 0, "the executor never runs");
    // The refused request left the session ready.
    assert_eq!(
        interface.session_info(&session).expect("info").state.as_str(),
        "ready"
    );
}

#[test]
fn an_ungranted_effect_is_refused_before_execution() {
    let (interface, calls) = configured();
    let session = interface.open_session(grants_without_net()).expect("open");
    let mut request = inference_request();
    request.requires.effects = vec![
        Effect::Mem,
        Effect::Fs,
        Effect::Net,
    ];
    let failure = interface
        .submit(&session, request)
        .expect_err("an ungranted net effect is refused");
    assert_eq!(failure.codes(), vec!["NOVA3005"]);
    assert_eq!(calls.load(Ordering::SeqCst), 0, "the executor never runs");
    assert_eq!(
        interface.session_info(&session).expect("info").state.as_str(),
        "ready"
    );
}

#[test]
fn cancellation_leaves_the_session_ready_and_the_executor_untouched() {
    let (interface, calls) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, inference_request())
        .expect("admitted");
    interface.cancel(&handle).expect("cancellation works");
    assert_eq!(interface.status(&handle).expect("status").as_str(), "cancelled");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        interface.session_info(&session).expect("info").state.as_str(),
        "ready"
    );
    let failure = interface
        .result(&handle)
        .expect_err("a cancelled request produces NOVA7009");
    assert_eq!(failure.codes(), vec!["NOVA7009"]);
}

#[test]
fn two_sessions_share_nothing() {
    let (interface, _) = configured();
    let first_session = interface.open_session(grants_all()).expect("open");
    let second_session = interface.open_session(grants_all()).expect("open");
    assert_ne!(first_session, second_session);

    let first_handle = interface
        .submit(&first_session, inference_request())
        .expect("admitted");
    let first_events = interface.events(&first_handle).expect("events");
    assert!(first_events
        .events
        .iter()
        .all(|event| event.request_id.as_deref() == Some("r-0001")));

    // The second session has no knowledge of the first session's request.
    let second_info = interface.session_info(&second_session).expect("info");
    assert_eq!(second_info.counters.0, 0);

    // Closing the first releases its reservations; the second is unaffected.
    interface.close_session(&first_session).expect("close");
    assert_eq!(
        interface.session_info(&second_session).expect("info").state.as_str(),
        "ready"
    );
}

#[test]
fn invalid_handles_are_never_a_panic() {
    let (interface, _) = configured();
    // A handle minted by one interface is unknown to another: cross-instance
    // handles are invalid, which is what makes handles unforgeable.
    let other = LocalNovaAgentInterface::new();
    let session = other.open_session(grants_all()).expect("open in the other instance");
    let request = other
        .submit(&session, inference_request())
        .expect("admitted in the other instance");

    assert_eq!(
        interface.session_info(&session).expect_err("unknown").codes(),
        vec!["NOVA7005"]
    );
    assert_eq!(
        interface.close_session(&session).expect_err("unknown").codes(),
        vec!["NOVA7005"]
    );
    assert_eq!(
        interface
            .submit(&session, inference_request())
            .expect_err("unknown")
            .codes(),
        vec!["NOVA7005"]
    );
    for outcome in [
        interface.status(&request).map(|_| ()),
        interface.result(&request).map(|_| ()),
        interface.cancel(&request).map(|_| ()),
        interface.events(&request).map(|_| ()),
        interface.inspect_ir(&request).map(|_| ()),
    ] {
        let failure = outcome.expect_err("an unknown request handle fails cleanly");
        assert_eq!(failure.codes(), vec!["NOVA7005"]);
    }
}

#[test]
fn close_with_pending_items_drains_and_reports() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let first = interface
        .submit(&session, inference_request_with_id("r-0001"))
        .expect("admitted");
    let second = interface
        .submit(&session, inference_request_with_id("r-0002"))
        .expect("admitted");

    let report = interface.close_session(&session).expect("close");
    assert_eq!(report.accounting.requests_cancelled, 2);
    assert_eq!(report.accounting.requests_accepted, 2);
    assert_eq!(interface.status(&first).expect("status").as_str(), "cancelled");
    assert_eq!(interface.status(&second).expect("status").as_str(), "cancelled");
}

#[test]
fn no_executor_configured_result_fails_with_a_registered_code() {
    let interface = LocalNovaAgentInterface::new();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, inference_request())
        .expect("admitted");
    assert_eq!(interface.status(&handle).expect("status").as_str(), "accepted");
    let failure = interface
        .result(&handle)
        .expect_err("no executor is installed");
    assert_eq!(failure.codes(), vec!["NOVA7003"]);
}

#[test]
fn inspect_ir_returns_a_provenance_covered_plan() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("act.relu"))
        .expect("admitted");
    let inspection = interface.inspect_ir(&handle).expect("inspection readable");
    let document = inspection.to_value();
    assert_eq!(document.get("schema").and_then(Value::as_str), Some("nova.ir/1"));
    assert_eq!(
        document.get("ir_schema_version").and_then(Value::as_str),
        Some("1.0")
    );
    let regions = document
        .get("regions")
        .map(Value::as_array)
        .expect("regions is an array");
    assert!(regions
        .iter()
        .any(|region| region.get("kind").and_then(Value::as_str) == Some("tensor_graph")));
    let text = to_canonical_string(&document);
    assert!(text.contains("payload.graph.nodes[0].op"));
    // The architecture artifact is not needed for a graph request, but the
    // document must still carry the externs array.
    assert!(document.get("externs").is_some());
}

#[test]
fn every_rejection_maps_to_a_nova_error_document() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_without_net()).expect("open");
    let mut request = inference_request();
    request.requires.effects = vec![Effect::Net];
    let failure = interface
        .submit(&session, request)
        .expect_err("an ungranted effect is refused");
    let document = failure.error_document("r-0001");
    assert_eq!(
        document.get("schema").and_then(Value::as_str),
        Some("nova.error/1")
    );
    assert_eq!(document.get("ok").and_then(Value::as_bool), Some(false));
    let errors = document
        .get("errors")
        .map(Value::as_array)
        .expect("errors is an array");
    assert_eq!(errors.len(), 1);
    let code = errors[0].get("code").and_then(Value::as_str).expect("code");
    assert_eq!(code, "NOVA3005");
    assert!(nova_errors::lookup(code).is_some());
}

#[test]
fn result_document_kind_matches_intent() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("act.relu"))
        .expect("admitted");
    let document = interface.result(&handle).expect("executed");
    assert_eq!(document.kind, "graph");
    assert_eq!(document.to_value().get("schema").and_then(Value::as_str), Some("nova.request.result/1"));
}
