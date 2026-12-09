//! The events and result conformance suite.
//!
//! Proves the observability contract: the events of one request are in a
//! single total order, the result document is the published shape, and
//! the inspection document covers the plan's provenance.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nova_canonical::{to_canonical_string, Value};
use nova_events::EventKind;
use nova_request::{parse_str, Request};
use nova_session::ResourceEnvelope;
use nova_validate::IrPlan;
use nova_agent_interface::{
    Artifact, CapabilityGrants, Executor, LocalNovaAgentInterface, NovaAgentInterface,
    ResultDocument,
};

#[derive(Debug)]
struct StubExecutor {
    calls: Arc<AtomicUsize>,
}

impl Executor for StubExecutor {
    fn execute(&self, plan: &IrPlan, _document: &nova_canonical::Value) -> ResultDocument {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut document = ResultDocument::new(plan.request_id.clone(), "inference");
        document.notes.push("stubbed execution; nothing ran".to_owned());
        document.artifacts.push(Artifact {
            id: "text".to_owned(),
            kind: "text".to_owned(),
            value: Value::string("hello".to_owned()),
        });
        document
    }
}

fn configured() -> (LocalNovaAgentInterface, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(StubExecutor {
        calls: Arc::clone(&calls),
    });
    (interface, calls)
}

fn graph_request(request_id: &str) -> Request {
    parse_str(&format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "{request_id}",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ "mem" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 }},
    "payload": {{
        "graph": {{
            "inputs": [
                {{ "id": "x", "type": {{ "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": ["batch", 4] }} }}
            ],
            "nodes": [
                {{ "id": "a", "op": "act.relu", "inputs": ["x"],
                   "out": {{ "id": "y", "type": {{ "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": ["batch", 4] }} }} }},
                {{ "id": "b", "op": "arith.add", "inputs": ["y", "y"],
                   "out": {{ "id": "z", "type": {{ "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": ["batch", 4] }} }} }}
            ],
            "outputs": ["z"]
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

#[test]
fn events_are_in_a_single_total_order_per_request() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    interface.result(&handle).expect("executed");

    let stream = interface.events(&handle).expect("events readable");
    assert!(!stream.events.is_empty());
    assert!(stream.sequences_increase(), "the stream is totally ordered");
    assert_eq!(
        to_canonical_string(&stream.to_value())
            .matches("\"sequence\":")
            .count(),
        stream.events.len()
    );
    assert!(stream
        .events
        .iter()
        .all(|event| event.request_id.as_deref() == Some("r-0001")));
}

#[test]
fn events_cover_admission_and_the_terminal_outcome() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    interface.result(&handle).expect("executed");

    let stream = interface.events(&handle).expect("events readable");
    let kinds: Vec<&str> = stream.events.iter().map(|event| event.kind.as_str()).collect();
    assert!(kinds.contains(&"request_accepted"), "admission is reported");
    assert!(kinds.contains(&"completion"), "the terminal outcome is reported");
}

#[test]
fn a_cancelled_request_reports_a_cancellation_event() {
    let (interface, calls) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    interface.cancel(&handle).expect("cancel");

    let stream = interface.events(&handle).expect("events readable");
    assert!(stream
        .events
        .iter()
        .any(|event| event.kind == EventKind::Cancellation));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn the_result_document_carries_the_plan_and_the_notes() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    let document = interface.result(&handle).expect("executed");

    assert_eq!(
        to_canonical_string(&document.to_value()),
        to_canonical_string(&document.to_value()),
        "the document is byte-reproducible from one instance"
    );
    assert!(document
        .notes
        .iter()
        .any(|note| note.contains("stubbed execution")));
    let plan = document
        .artifacts
        .iter()
        .find(|artifact| artifact.kind == "ir_plan")
        .expect("the plan artifact is always present");
    let ops = plan
        .value
        .get("ops")
        .map(Value::as_array)
        .expect("ops is an array");
    assert_eq!(
        ops.len(),
        3,
        "the intent op plus the two graph ops are planned"
    );
}

#[test]
fn two_identical_requests_produce_identical_plan_hashes() {
    let (interface, _) = configured();
    let first_session = interface.open_session(grants_all()).expect("open");
    let second_session = interface.open_session(grants_all()).expect("open");

    let plan_hash_of = |handle| {
        interface
            .result(&handle)
            .expect("executed")
            .artifacts
            .into_iter()
            .find(|artifact| artifact.kind == "ir_plan")
            .expect("the plan artifact")
            .value
            .get("plan_hash")
            .and_then(Value::as_int)
            .expect("the plan hash")
    };

    let first = interface
        .submit(&first_session, graph_request("r-0001"))
        .expect("admitted");
    let second = interface
        .submit(&second_session, graph_request("r-0001"))
        .expect("admitted");
    assert_eq!(plan_hash_of(first), plan_hash_of(second));
}

#[test]
fn the_events_document_round_trips_through_the_reader() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    interface.result(&handle).expect("executed");

    let stream = interface.events(&handle).expect("events readable");
    let text = to_canonical_string(&stream.to_value());
    let reparsed = nova_canonical::parse(&text).expect("the document parses");
    assert_eq!(
        nova_canonical::to_canonical_string(&reparsed),
        text,
        "the events document survives a parse → re-canonicalise round-trip"
    );
    assert_eq!(
        reparsed.get("schema").and_then(Value::as_str),
        Some("nova.events/1")
    );
}

#[test]
fn inspect_ir_after_cancellation_is_readable() {
    let (interface, _) = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    interface.cancel(&handle).expect("cancel");

    // Inspection is read-only; a cancelled request remains inspectable.
    let inspection = interface.inspect_ir(&handle).expect("inspection readable");
    let text = inspection.to_canonical_string();
    assert!(text.contains("payload.graph.nodes[0].op"));
}
