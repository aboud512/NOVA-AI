//! The ordering guarantees of an event stream.
//!
//! The obligations come from `AGENT_SESSION_MODEL.md` §9 and
//! `NOVA_AGENT_INTERFACE_SPEC.md` §7: a session's sequence numbers increase
//! monotonically, one request's events are totally ordered, the lifecycle
//! events are totally ordered, two sessions are not comparable, and an
//! overflow is reported rather than dropped silently.

use nova_events::{
    check, event_sequences, lifecycle_events, request_events, sequences_increase, Clock, EventKind,
    EventSpec, EventStream, LogicalClock, EVENT_BUFFER_OVERFLOW, MAX_EVENTS_BUFFERED,
};

/// A stream on a deterministic clock.
fn stream() -> (EventStream, LogicalClock) {
    stream_named("s-1")
}

/// A named stream on a deterministic clock.
fn stream_named(session_id: &str) -> (EventStream, LogicalClock) {
    let clock = LogicalClock::new();
    let stream = EventStream::with_clock(session_id, Box::new(clock.clone()));
    (stream, clock)
}

#[test]
fn the_schema_id_is_exact() {
    assert_eq!(nova_events::SCHEMA_ID, "nova.events/1");
}

#[test]
fn the_sequence_numbers_increase_monotonically() {
    let (mut stream, _clock) = stream();
    stream.begin_request("r-1");
    for index in 0..50 {
        let event = stream.emit(EventSpec::kind(EventKind::Progress).request("r-1"));
        assert_eq!(event.sequence, index + 1, "the sequence skipped a number");
    }
    let sequences: Vec<u64> = stream.events().map(|event| event.sequence).collect();
    assert!(sequences_increase(&sequences));
    let collected: Vec<_> = stream.events().cloned().collect();
    assert!(check(&collected).is_ok());
}

#[test]
fn the_events_of_one_request_are_totally_ordered() {
    let (mut stream, clock) = stream();
    stream.begin_request("r-1");
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-1"));
    clock.advance(3);
    stream.emit(EventSpec::kind(EventKind::PhaseStart).request("r-1").phase("validate"));
    clock.advance(4);
    stream.emit(EventSpec::kind(EventKind::PhaseEnd).request("r-1").phase("validate").ok(true));

    // Another request interleaves.
    stream.begin_request("r-2");
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-2"));

    let collected: Vec<_> = stream.events().cloned().collect();
    let first = request_events(&collected, "r-1");
    assert_eq!(first.len(), 3);
    let sequences: Vec<u64> = first.iter().map(|event| event.sequence).collect();
    assert!(sequences_increase(&sequences), "the request's events are not ordered");
    assert_eq!(event_sequences(&collected).len(), collected.len());

    // The offsets are relative to the request's own start.
    assert_eq!(first[0].at_ms, 0);
    assert_eq!(first[1].at_ms, 3);
    assert_eq!(first[2].at_ms, 7);
}

#[test]
fn the_lifecycle_events_are_totally_ordered() {
    let (mut stream, _clock) = stream();
    stream.emit(EventSpec::kind(EventKind::SessionLifecycle).message("created"));
    stream.emit(EventSpec::kind(EventKind::RequestAccepted).request("r-1"));
    stream.emit(EventSpec::kind(EventKind::SessionLifecycle).message("ready"));
    stream.emit(EventSpec::kind(EventKind::SessionLifecycle).message("draining"));

    let events: Vec<_> = stream.events().cloned().collect();
    let lifecycle = lifecycle_events(&events);
    assert_eq!(lifecycle.len(), 3);
    let sequences: Vec<u64> = lifecycle.iter().map(|event| event.sequence).collect();
    assert!(sequences_increase(&sequences));
    // The lifecycle events appear in the stream in that order.
    assert_eq!(
        lifecycle
            .iter()
            .map(|event| event.message.as_deref().unwrap_or(""))
            .collect::<Vec<_>>(),
        ["created", "ready", "draining"]
    );
}

#[test]
fn two_sessions_are_not_comparable() {
    // The sequence counter belongs to the session, so two sessions count
    // independently and there is no relationship between their events.
    let (mut first, _clock) = stream_named("s-1");
    let (mut second, _clock) = stream_named("s-2");
    first.emit(EventSpec::kind(EventKind::Progress).request("r-1"));
    first.emit(EventSpec::kind(EventKind::Progress).request("r-1"));
    second.emit(EventSpec::kind(EventKind::Progress).request("r-9"));

    let first_sequences: Vec<u64> = first.events().map(|event| event.sequence).collect();
    let second_sequences: Vec<u64> = second.events().map(|event| event.sequence).collect();
    assert_eq!(first_sequences, [1, 2]);
    assert_eq!(second_sequences, [1]);
    // Neither stream knows about the other, and the crate offers no
    // operation that compares them.
    assert_ne!(first.session_id(), second.session_id());
}

#[test]
fn the_buffer_is_bounded_and_reports_an_overflow() {
    let (mut stream, _clock) = stream();
    assert_eq!(stream.capacity(), MAX_EVENTS_BUFFERED);
    assert_eq!(MAX_EVENTS_BUFFERED, 4096);

    // One event more than the capacity.
    stream.begin_request("r-1");
    for index in 0..=MAX_EVENTS_BUFFERED {
        stream.emit(
            EventSpec::kind(EventKind::Progress)
                .request("r-1")
                .message(format!("e{index}")),
        );
    }

    // The ring never exceeds its capacity.
    assert!(stream.len() <= MAX_EVENTS_BUFFERED, "the ring grew past its capacity");
    assert_eq!(stream.len(), MAX_EVENTS_BUFFERED);
    assert_eq!(stream.overflow_events(), 1);
    assert_eq!(stream.dropped_events(), 2);
}

#[test]
fn an_overflow_produces_a_warning_event() {
    let (mut stream, _clock) = stream();
    stream.begin_request("r-1");
    for index in 0..=MAX_EVENTS_BUFFERED {
        stream.emit(
            EventSpec::kind(EventKind::Progress)
                .request("r-1")
                .message(format!("e{index}")),
        );
    }

    let events: Vec<_> = stream.events().cloned().collect();
    let warning = events
        .iter()
        .find(|event| event.kind == EventKind::Warning)
        .expect("the overflow must be reported as a warning event");
    assert_eq!(warning.code, Some(EVENT_BUFFER_OVERFLOW));
    assert_eq!(warning.code, Some("NOVA7008"));
    // The warning carries the facts of the overflow.
    let detail = warning.detail.as_ref().expect("the warning must carry detail");
    assert_eq!(detail.get("capacity").and_then(nova_canonical::Value::as_int), Some(4096));
    assert!(detail
        .get("dropped_events")
        .and_then(nova_canonical::Value::as_int)
        .unwrap_or(0)
        > 0);
    // The overflow is never silent: the oldest event is gone, and the
    // warning says so.
    assert!(warning.message.as_deref().unwrap_or("").contains("overflowed"));
}

#[test]
fn the_oldest_events_are_evicted_first() {
    let (mut stream, _clock) = stream();
    stream.begin_request("r-1");
    for index in 0..=MAX_EVENTS_BUFFERED {
        stream.emit(
            EventSpec::kind(EventKind::Progress)
                .request("r-1")
                .message(format!("e{index}")),
        );
    }
    let events: Vec<_> = stream.events().cloned().collect();
    // The first two events were evicted; the third is the oldest retained.
    let messages: Vec<&str> = events
        .iter()
        .filter_map(|event| event.message.as_deref())
        .collect();
    assert_eq!(messages[0], "e2");
    assert!(!messages.contains(&"e0"));
    assert!(!messages.contains(&"e1"));
}

#[test]
fn the_stream_carries_no_wall_clock_timestamp() {
    let (mut stream, clock) = stream();
    clock.set(0);
    stream.begin_request("r-1");
    stream.emit(EventSpec::kind(EventKind::Progress).request("r-1"));
    clock.advance(7);
    stream.emit(EventSpec::kind(EventKind::Progress).request("r-1"));
    let events: Vec<_> = stream.events().cloned().collect();
    assert_eq!(events[0].at_ms, 0);
    assert_eq!(events[1].at_ms, 7);

    // The rendered document carries no date and no time of day.
    let text = stream.to_canonical_string();
    assert!(!text.contains("20:"));
    assert!(!text.contains("T00:"));
    assert!(!text.contains("1970"));
    assert!(!text.contains("Z\""));
}

#[test]
fn the_production_clock_is_monotonic() {
    let clock = nova_events::SystemClock::new();
    let first = clock.now_ms();
    let second = clock.now_ms();
    assert!(second >= first, "the monotonic clock went backwards");
}

#[test]
fn a_violated_ordering_is_detected() {
    use nova_events::Event;
    let mut first = Event::new(EventKind::Progress, 5, 0);
    first.request_id = Some("r-1".to_owned());
    let mut second = Event::new(EventKind::Progress, 3, 0);
    second.request_id = Some("r-1".to_owned());
    let events = vec![first, second];
    let violations = check(&events).expect_err("the order must be rejected");
    assert!(!violations.is_empty());
}
