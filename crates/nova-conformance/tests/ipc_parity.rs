//! IPC parity: the same flow, twice, byte-for-byte.
//!
//! The same agent flow is driven through the in-process interface and
//! through the in-memory stdio transport, and the documents the two paths
//! produce are compared byte-for-byte. The transport alters nothing the
//! agent can observe.

use nova_agent_interface::NovaAgentInterface;
use nova_canonical::{parse, to_canonical_string, Value};
use nova_conformance::support::*;
use nova_ipc::{MemoryPipe, StdIo};
use nova_stub_executor::StubExecutor;

fn in_process_documents() -> (String, String) {
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    let document = interface.result(&handle).expect("executed").to_canonical_string();
    let inspection = interface.inspect_ir(&handle).expect("inspect").to_canonical_string();
    (document, inspection)
}

/// Drives the flow over the in-memory IPC transport and returns
/// (result document bytes, inspection document bytes).
fn ipc_documents() -> (String, String) {
    let input = concat!(
        "{\"method\": \"nova.session.open\", \"params\": { \"effects\": [ \"mem\" ], ",
        "\"envelope\": { \"mem_bytes\": 1073741824, \"threads\": 4, \"wall_ms\": 1000000 } }, \"id\": 1}\n",
        "{\"method\": \"nova.submit\", \"params\": { \"session\": \"session-1\", ",
        "\"request\": GRAPH }, \"id\": 2}\n",
        "{\"method\": \"nova.result\", \"params\": { \"handle\": \"request-1\" }, \"id\": 3}\n",
        "{\"method\": \"nova.ir.inspect\", \"params\": { \"handle\": \"request-1\" }, \"id\": 4}\n",
    )
    .replace("GRAPH", &to_canonical_string(&parse(GRAPH_REQUEST).expect("fixture")));

    let pipe = MemoryPipe::new(input.into_bytes());
    let reader = pipe.clone();
    let writer = pipe.clone();
    let mut server = StdIo::new(reader, writer).with_executor(StubExecutor::new());
    server.serve().expect("the pipe serves");

    let output = pipe.output();
    let lines: Vec<Value> = output
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| parse(std::str::from_utf8(line).expect("utf-8")).expect("responses parse"))
        .collect();
    assert_eq!(lines.len(), 4, "one response per request, nothing fabricated");

    let result = to_canonical_string(lines[2].get("result").expect("a result"));
    let inspection = to_canonical_string(lines[3].get("result").expect("a result"));
    (result, inspection)
}

#[test]
fn the_result_documents_are_byte_identical() {
    let (in_process_result, _) = in_process_documents();
    let (ipc_result, _) = ipc_documents();
    assert_eq!(in_process_result, ipc_result);
}

#[test]
fn the_inspection_documents_are_byte_identical() {
    let (_, in_process_inspection) = in_process_documents();
    let (_, ipc_inspection) = ipc_documents();
    assert_eq!(in_process_inspection, ipc_inspection);
}

#[test]
fn the_error_document_is_byte_identical_across_paths() {
    // An unknown operation is refused the same way on both paths.
    let graph = parse(GRAPH_REQUEST).expect("fixture");
    let text = to_canonical_string(&graph).replace("\"act.relu\"", "\"no.such.op\"");

    // In-process.
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let request = nova_request::parse_str(&text).expect("fixture");
    let in_process = interface
        .submit(&session, request)
        .expect_err("refused")
        .error_document("r-0001");

    // Over IPC.
    let input = concat!(
        "{\"method\": \"nova.session.open\", \"params\": { \"effects\": [ \"mem\" ], ",
        "\"envelope\": { \"mem_bytes\": 1073741824, \"threads\": 4, \"wall_ms\": 1000000 } }, \"id\": 1}\n",
        "{\"method\": \"nova.submit\", \"params\": { \"session\": \"session-1\", ",
        "\"request\": GRAPH }, \"id\": 2}\n",
    )
    .replace("GRAPH", &text);
    let pipe = MemoryPipe::new(input.into_bytes());
    let reader = pipe.clone();
    let writer = pipe.clone();
    let mut server = StdIo::new(reader, writer).with_executor(StubExecutor::new());
    server.serve().expect("the pipe serves");
    let lines: Vec<Value> = pipe
        .output()
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| parse(std::str::from_utf8(line).expect("utf-8")).expect("responses parse"))
        .collect();
    let ipc_error = lines[1].get("error").expect("an error document").clone();

    assert_eq!(to_canonical_string(&ipc_error), to_canonical_string(&in_process));
}
