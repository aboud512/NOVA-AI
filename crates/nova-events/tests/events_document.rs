//! The `nova.events/1` document.
//!
//! The obligations come from `NOVA_AGENT_INTERFACE_SPEC.md` §4.3: the
//! document carries the schema id and the events, the events are canonical,
//! and a reader that meets a missing field rejects it with a registered
//! code.

use nova_canonical::{parse, to_canonical_string, Value};
use nova_events::{parse_document, EventKind, EventSpec, EventStream, LogicalClock, SCHEMA_ID};

/// A stream with a deterministic clock.
fn stream() -> (EventStream, LogicalClock) {
    let clock = LogicalClock::new();
    let stream = EventStream::with_clock("s-1", Box::new(clock.clone()));
    (stream, clock)
}

#[test]
fn the_document_carries_the_published_schema_id() {
    let (stream, _clock) = stream();
    let document = stream.to_document();
    assert_eq!(
        document.get("schema").and_then(Value::as_str),
        Some("nova.events/1")
    );
    assert_eq!(SCHEMA_ID, "nova.events/1");
}

#[test]
fn the_document_carries_the_published_fields() {
    let (mut stream, _clock) = stream();
    stream.begin_request("r-1");
    stream.emit(EventSpec::kind(EventKind::PhaseStart).request("r-1").phase("validate"));
    let document = stream.to_document();
    assert_eq!(
        document.as_object_keys(),
        ["events", "schema"]
            .iter()
            .map(|key| key.to_string())
            .collect::<Vec<_>>()
    );
    let events = document.get("events").expect("the events array");
    let first = &events.as_array()[0];
    // The published field names.
    for field in ["kind", "sequence", "at_ms", "request_id", "phase"] {
        assert!(first.get(field).is_some(), "the field `{field}` is missing");
    }
}

#[test]
fn the_per_request_document_carries_the_request_id() {
    let (mut stream, _clock) = stream();
    stream.begin_request("r-1");
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-1"));
    stream.begin_request("r-2");
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-2"));
    let document = stream.to_request_document("r-1");
    assert_eq!(
        document.get("request_id").and_then(Value::as_str),
        Some("r-1")
    );
    let events = document.get("events").expect("the events array");
    assert_eq!(events.as_array().len(), 1);
}

#[test]
fn the_events_are_canonical() {
    let (mut stream, _clock) = stream();
    stream.emit(EventSpec::kind(EventKind::Progress).message("a"));
    let text = stream.to_canonical_string();
    // The text parses, and writing the parsed value reproduces it byte for
    // byte.
    let parsed = parse(&text).expect("the document must parse");
    assert_eq!(to_canonical_string(&parsed), text);
    // The canonical form is compact and carries no line breaks.
    assert!(!text.contains('\n'));
}

#[test]
fn the_document_round_trips_through_the_reader() {
    let (mut stream, clock) = stream();
    stream.begin_request("r-1");
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-1"));
    clock.advance(5);
    stream.emit(EventSpec::kind(EventKind::PhaseStart).request("r-1").phase("validate"));
    stream.emit(
        EventSpec::kind(EventKind::Error)
            .request("r-1")
            .code("NOVA7009")
            .message("cancelled"),
    );

    let document = stream.to_document();
    let parsed = parse_document(&document).expect("the document must be readable");
    let original: Vec<_> = stream.events().cloned().collect();
    assert_eq!(parsed, original);
}

#[test]
fn a_missing_field_is_rejected() {
    // The `kind` is absent.
    let document = Value::object([
        ("schema".to_owned(), Value::string(SCHEMA_ID)),
        (
            "events".to_owned(),
            Value::Array(vec![Value::object([
                ("sequence".to_owned(), Value::Int(1)),
                ("at_ms".to_owned(), Value::Int(0)),
            ])]),
        ),
    ]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(!diagnostics.is_empty());
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1006"));

    // The `events` array is absent.
    let document = Value::object([("schema".to_owned(), Value::string(SCHEMA_ID))]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1006"));

    // The `schema` is absent.
    let document = Value::object([(
        "events".to_owned(),
        Value::Array(Vec::new()),
    )]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1006"));
}

#[test]
fn an_unknown_schema_is_rejected() {
    let document = Value::object([
        ("schema".to_owned(), Value::string("nova.events/2")),
        ("events".to_owned(), Value::Array(Vec::new())),
    ]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1010"));
}

#[test]
fn an_unknown_kind_is_rejected() {
    let document = Value::object([
        ("schema".to_owned(), Value::string(SCHEMA_ID)),
        (
            "events".to_owned(),
            Value::Array(vec![Value::object([
                ("kind".to_owned(), Value::string("not_a_kind")),
                ("sequence".to_owned(), Value::Int(1)),
                ("at_ms".to_owned(), Value::Int(0)),
            ])]),
        ),
    ]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1003"));
}

#[test]
fn an_unregistered_code_is_rejected() {
    let document = Value::object([
        ("schema".to_owned(), Value::string(SCHEMA_ID)),
        (
            "events".to_owned(),
            Value::Array(vec![Value::object([
                ("kind".to_owned(), Value::string("error")),
                ("sequence".to_owned(), Value::Int(1)),
                ("at_ms".to_owned(), Value::Int(0)),
                ("code".to_owned(), Value::string("NOVA9999")),
            ])]),
        ),
    ]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    assert!(diagnostics
        .iter()
        .any(|diagnostic| diagnostic.code == "NOVA1003"));
}

#[test]
fn every_rejection_carries_a_registered_code() {
    let document = Value::object([
        ("schema".to_owned(), Value::string(SCHEMA_ID)),
        (
            "events".to_owned(),
            Value::Array(vec![Value::object([
                ("kind".to_owned(), Value::string("error")),
                ("sequence".to_owned(), Value::string("not an integer")),
                ("at_ms".to_owned(), Value::Int(0)),
            ])]),
        ),
    ]);
    let diagnostics = parse_document(&document).expect_err("the document must be rejected");
    for diagnostic in &diagnostics {
        assert!(
            nova_errors::lookup(&diagnostic.code).is_some(),
            "the code `{}` is not registered",
            diagnostic.code
        );
    }
}

#[test]
fn the_event_kinds_are_the_published_ones() {
    let names: Vec<&str> = EventKind::ALL.iter().map(|kind| kind.as_str()).collect();
    assert_eq!(
        names,
        [
            "session_lifecycle",
            "request_accepted",
            "request_rejected",
            "phase_start",
            "phase_end",
            "progress",
            "warning",
            "budget_warning",
            "budget_exhaustion",
            "cancellation",
            "error",
            "completion",
        ]
    );
    // Every kind parses back from its own name.
    for kind in EventKind::ALL {
        assert_eq!(EventKind::parse(kind.as_str()), Some(kind));
    }
    assert_eq!(EventKind::parse("not_a_kind"), None);
}
