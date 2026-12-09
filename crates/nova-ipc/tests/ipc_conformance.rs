//! The IPC transport conformance suite.
//!
//! Every test runs the server against an in-memory pipe — no process,
//! no socket, no filesystem. The schema set on the wire is byte-identical
//! to the in-process path's, and the failure paths are the registered
//! codes, never invented ones.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nova_agent_interface::{
    Artifact, Executor, LocalNovaAgentInterface, NovaAgentInterface, ResultDocument,
};
use nova_canonical::{parse, to_canonical_string, Value};
use nova_ipc::{MemoryPipe, StdIo};
use nova_session::ResourceEnvelope;
use nova_validate::IrPlan;

/// A minimal in-test executor: always Ok, with one artifact, counting calls.
#[derive(Debug)]
struct TestExecutor {
    calls: Arc<AtomicUsize>,
}

impl Executor for TestExecutor {
    fn execute(&self, plan: &IrPlan, _document: &nova_canonical::Value) -> ResultDocument {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut document = ResultDocument::new(
            plan.request_id.clone(),
            nova_agent_interface::kind_for_intent(
                nova_request::Intent::parse(&plan.intent).expect("a published intent"),
            ),
        );
        document.notes.push("test-local executor; nothing ran".to_owned());
        document.artifacts.push(Artifact {
            id: "text".to_owned(),
            kind: "text".to_owned(),
            value: Value::string("hello".to_owned()),
        });
        document
    }
}

fn pipe_io(input: Vec<u8>) -> MemoryPipe {
    MemoryPipe::new(input)
}

/// Runs a script of lines through the server and returns the parsed
/// response values, in order.
fn script(input: &[u8]) -> Vec<Value> {
    let pipe = pipe_io(input.to_vec());
    let reader = pipe.clone();
    let writer = pipe.clone();
    let mut server = StdIo::new(reader, writer).with_executor(TestExecutor {
        calls: Arc::new(AtomicUsize::new(0)),
    });
    server.serve().expect("the pipe serves without I/O error");
    pipe.output()
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| parse(std::str::from_utf8(line).expect("responses are UTF-8")).expect("responses parse"))
        .collect()
}

const GRAPH_REQUEST: &str = r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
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
                { "id": "a", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;

#[test]
fn all_nine_methods_round_trip_over_the_duplex() {
    let graph: Value = parse(GRAPH_REQUEST).expect("fixture");
    let input = concat!(
        "{\"method\": \"nova.discover\", \"id\": 1}\n",
        "{\"method\": \"nova.session.open\", \"params\": { \"effects\": [ \"mem\", \"fs\" ], \"envelope\": { \"mem_bytes\": 1073741824, \"threads\": 4, \"wall_ms\": 1000000 } }, \"id\": 2}\n",
        "{\"method\": \"nova.submit\", \"params\": { \"session\": \"session-1\", \"request\": GRAPH }, \"id\": 3}\n",
        "{\"method\": \"nova.status\", \"params\": { \"handle\": \"request-1\" }, \"id\": 4}\n",
        "{\"method\": \"nova.result\", \"params\": { \"handle\": \"request-1\" }, \"id\": 5}\n",
        "{\"method\": \"nova.events.subscribe\", \"params\": { \"handle\": \"request-1\" }, \"id\": 6}\n",
        "{\"method\": \"nova.ir.inspect\", \"params\": { \"handle\": \"request-1\" }, \"id\": 7}\n",
        "{\"method\": \"nova.cancel\", \"params\": { \"handle\": \"request-1\" }, \"id\": 8}\n",
        "{\"method\": \"nova.session.close\", \"params\": { \"handle\": \"session-1\" }, \"id\": 9}\n",
    )
    .replace("GRAPH", &to_canonical_string(&graph));
    let responses = script(input.as_bytes());

    assert_eq!(responses.len(), 9);

    // 1. discover — the published document.
    let discover = &responses[0];
    assert_eq!(discover.get("id").and_then(Value::as_int), Some(1));
    assert_eq!(
        discover
            .get("result")
            .and_then(|result| result.get("schema"))
            .and_then(Value::as_str),
        Some("nova.capabilities/1")
    );

    // 2. session.open — the session document of `nova.session/1`.
    let open = &responses[1];
    assert_eq!(open.get("id").and_then(Value::as_int), Some(2));
    assert_eq!(
        open.get("result")
            .and_then(|result| result.get("schema"))
            .and_then(Value::as_str),
        Some("nova.session/1")
    );
    assert_eq!(
        open.get("result")
            .and_then(|result| result.get("state"))
            .and_then(Value::as_str),
        Some("ready")
    );

    // 3. submit — the handle and status of a queued request.
    let submit = &responses[2];
    assert_eq!(submit.get("id").and_then(Value::as_int), Some(3));
    assert_eq!(
        submit
            .get("result")
            .and_then(|result| result.get("handle"))
            .and_then(Value::as_str),
        Some("request-1")
    );
    assert_eq!(
        submit
            .get("result")
            .and_then(|result| result.get("status"))
            .and_then(Value::as_str),
        Some("accepted")
    );

    // 4. status — completed after result ran? Not yet: result has not run.
    let status = &responses[3];
    assert_eq!(status.get("id").and_then(Value::as_int), Some(4));
    assert_eq!(
        status
            .get("result")
            .and_then(|result| result.get("status"))
            .and_then(Value::as_str),
        Some("accepted")
    );

    // 5. result — the published result document.
    let result = &responses[4];
    assert_eq!(result.get("id").and_then(Value::as_int), Some(5));
    assert_eq!(
        result
            .get("result")
            .and_then(|document| document.get("schema"))
            .and_then(Value::as_str),
        Some("nova.request.result/1")
    );
    assert_eq!(
        result
            .get("result")
            .and_then(|document| document.get("ok"))
            .and_then(Value::as_bool),
        Some(true)
    );

    // 6. events.subscribe — the published events document, monotonic.
    let events = &responses[5];
    assert_eq!(events.get("id").and_then(Value::as_int), Some(6));
    let document = events.get("result").expect("a result");
    assert_eq!(
        document.get("schema").and_then(Value::as_str),
        Some("nova.events/1")
    );
    let sequences: Vec<u64> = document
        .get("events")
        .map(Value::as_array)
        .expect("events is an array")
        .iter()
        .map(|event| event.get("sequence").and_then(Value::as_int).expect("sequence int") as u64)
        .collect();
    assert!(sequences
        .windows(2)
        .all(|pair| pair[0] < pair[1]), "events increase monotonically");

    // 7. ir.inspect — the published inspection document.
    let inspect = &responses[6];
    assert_eq!(inspect.get("id").and_then(Value::as_int), Some(7));
    assert_eq!(
        inspect
            .get("result")
            .and_then(|document| document.get("schema"))
            .and_then(Value::as_str),
        Some("nova.ir/1")
    );

    // 8. cancel — a no-op on a completed request, Ok either way.
    let cancel = &responses[7];
    assert_eq!(cancel.get("id").and_then(Value::as_int), Some(8));
    assert_eq!(
        cancel
            .get("result")
            .and_then(|result| result.get("cancelled"))
            .and_then(Value::as_bool),
        Some(true)
    );

    // 9. session.close — the report, with schema.
    let close = &responses[8];
    assert_eq!(close.get("id").and_then(Value::as_int), Some(9));
    assert_eq!(
        close
            .get("result")
            .and_then(|result| result.get("schema"))
            .and_then(Value::as_str),
        Some("nova.session/1")
    );
    assert_eq!(
        close
            .get("result")
            .and_then(|result| result.get("report"))
            .and_then(|report| report.get("requests_completed"))
            .and_then(Value::as_int),
        Some(1)
    );
}

#[test]
fn an_invalid_frame_is_rejected_with_a_registered_code() {
    let responses = script(b"{\"method\": \"nova.discover\", \"id\": 1, \"extra\": 1}\n");
    assert_eq!(responses.len(), 1);
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors is an array")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("the code is a string");
    assert_eq!(code, "NOVA1002");
    assert!(nova_errors::lookup(code).is_some());
}

#[test]
fn a_missing_method_is_rejected_with_a_registered_code() {
    let responses = script(b"{\"id\": 1}\n");
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA1006");
}

#[test]
fn an_unknown_method_is_rejected_with_a_registered_code() {
    let responses = script(b"{\"method\": \"nova.nope\", \"id\": 1}\n");
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA1001");
}

#[test]
fn a_non_object_frame_is_rejected_with_a_registered_code() {
    let responses = script(b"[\"not\", \"an\", \"object\"]\n");
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA2001");
}

#[test]
fn an_oversized_frame_is_rejected_with_a_registered_code() {
    let big = "x".repeat(16 * 1024 * 1024 + 1);
    let line = format!("{{\"method\": \"nova.discover\", \"id\": 1, \"params\": \"{big}\"}}\n");
    let responses = script(line.as_bytes());
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA0109");
    assert!(nova_errors::lookup(code).is_some());
}

#[test]
fn a_duplicate_request_id_is_rejected_with_a_registered_code() {
    let input = b"{\"method\": \"nova.discover\", \"id\": 1}\n{\"method\": \"nova.discover\", \"id\": 1}\n";
    let responses = script(input);
    assert_eq!(responses.len(), 2);
    let code = responses[1]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA0106");
}

#[test]
fn a_non_increasing_numeric_id_is_rejected_with_a_registered_code() {
    let input = b"{\"method\": \"nova.discover\", \"id\": 7}\n{\"method\": \"nova.discover\", \"id\": 3}\n";
    let responses = script(input);
    assert_eq!(responses.len(), 2);
    let code = responses[1]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA2002");
}

#[test]
fn string_ids_are_accepted_and_do_not_need_to_increase() {
    let input = b"{\"method\": \"nova.discover\", \"id\": \"a\"}\n{\"method\": \"nova.discover\", \"id\": \"b\"}\n";
    let responses = script(input);
    for response in &responses {
        assert!(response.get("result").is_some(), "string ids are accepted");
    }
}

#[test]
fn too_deep_nesting_is_rejected_with_a_registered_code() {
    // 70 levels of nesting; the published parser cap is 64.
    let open = "{\"a\":".repeat(70);
    let close = "}".repeat(70);
    let line = format!("{{\"method\": \"nova.discover\", \"id\": 1, \"params\": {open}1{close}}}\n");
    let responses = script(line.as_bytes());
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    assert_eq!(code, "NOVA0108");
}

#[test]
fn an_idempotent_error_id_is_echoed_null_when_unparseable() {
    let responses = script(b"not json at all\n");
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].get("id"), Some(&Value::Null));
    let code = responses[0]
        .get("error")
        .and_then(|error| error.get("errors"))
        .map(Value::as_array)
        .expect("errors")[0]
        .get("code")
        .and_then(Value::as_str)
        .expect("code");
    // Leading garbage is a token where the grammar does not allow it; a
    // truncated document maps to NOVA0101. Both are registered.
    assert_eq!(code, "NOVA0102");
}

#[test]
fn a_request_produces_the_same_document_as_the_in_process_path() {
    // In-process through the typed interface.
    let interface = LocalNovaAgentInterface::new();
    let calls = Arc::new(AtomicUsize::new(0));
    interface.set_executor(TestExecutor {
        calls: Arc::clone(&calls),
    });
    let envelope = ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000);
    let session = interface
        .open_session(nova_agent_interface::CapabilityGrants::all(envelope))
        .expect("open");
    let request = nova_request::parse_str(GRAPH_REQUEST).expect("fixture parses");
    let handle = interface.submit(&session, request).expect("admitted");
    let in_process = to_canonical_string(
        &interface.result(&handle).expect("executed").to_value(),
    );

    // Through the in-memory IPC transport, byte-for-byte the same.
    let graph: Value = parse(GRAPH_REQUEST).expect("fixture");
    let input = concat!(
        "{\"method\": \"nova.session.open\", \"params\": { \"effects\": [ \"mem\" ], \"envelope\": { \"mem_bytes\": 1073741824, \"threads\": 4, \"wall_ms\": 1000000 } }, \"id\": 1}\n",
        "{\"method\": \"nova.submit\", \"params\": { \"session\": \"session-1\", \"request\": GRAPH }, \"id\": 2}\n",
        "{\"method\": \"nova.result\", \"params\": { \"handle\": \"request-1\" }, \"id\": 3}\n",
    )
    .replace("GRAPH", &to_canonical_string(&graph));
    let responses = script(input.as_bytes());
    let over_ipc = to_canonical_string(
        responses[2]
            .get("result")
            .expect("a result"),
    );

    assert_eq!(over_ipc, in_process, "the transport does not alter the documents");
}
