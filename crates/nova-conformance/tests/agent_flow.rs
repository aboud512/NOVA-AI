//! The agent flow: discover → compose → submit → observe → error.
//!
//! The full loop, executed against the real in-process interface with the
//! production stub executor, using only the published catalogue — nothing
//! is invented, every id comes from the document.

use nova_agent_interface::NovaAgentInterface;
use nova_canonical::Value;
use nova_conformance::support::*;

/// Replaces the op of the single node of the graph payload.
fn increment_graph_op(payload: &Value, op: &str) -> Value {
    let text = nova_canonical::to_canonical_string(payload).replace("\"act.relu\"", &format!("\"{op}\""));
    parse(&text).expect("the fixture parses")
}

use nova_canonical::parse;

#[test]
fn an_agent_completes_the_loop_using_only_published_ids() {
    let interface = configured();

    // 1. Discover.
    let capabilities = interface.capabilities().to_value();
    let published = published_operation_ids(&capabilities);
    assert!(published.contains(&"build_graph".to_owned()));
    assert!(published.contains(&"act.relu".to_owned()));

    // 2. Compose (using only catalogue identifiers) and 3. Submit.
    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("the request is admitted");

    // 4. Observe — status, result, events.
    assert_eq!(
        interface.status(&handle).expect("status").as_str(),
        "accepted"
    );
    let document = interface.result(&handle).expect("the executor runs");
    assert!(document.ok);
    assert_eq!(document.kind, "graph");

    // The events are in a single total order and carry the request id.
    let events = interface.events(&handle).expect("events");
    assert!(events.sequences_increase());
    assert!(events
        .events
        .iter()
        .all(|event| event.request_id.as_deref() == Some("r-0001")));

    // 5. The loop closes: the session comes down with a report.
    let report = interface.close_session(&session).expect("close");
    assert_eq!(report.accounting.requests_completed, 1);
}

#[test]
fn an_error_at_the_end_of_the_loop_is_structured_and_registered() {
    let interface = configured();

    // A request naming an operation the catalogue does not publish is
    // refused at validation, with a registered code.
    let session = interface.open_session(grants_all()).expect("open");
    let bogus = nova_request::Request {
        payload: increment_graph_op(&graph_request("r-0001").payload, "no.such.op"),
        ..graph_request("r-0001")
    };
    let failure = interface
        .submit(&session, bogus)
        .expect_err("an unknown op is refused");
    assert!(failure.codes().contains(&"NOVA1001"));
    for code in failure.codes() {
        assert!(nova_errors::lookup(code).is_some());
    }

    // The refusal maps to the published error document shape.
    let error_document = failure.error_document("r-0001");
    assert_eq!(
        error_document.get("schema").and_then(Value::as_str),
        Some("nova.error/1")
    );
    assert_eq!(error_document.get("ok").and_then(Value::as_bool), Some(false));
}
