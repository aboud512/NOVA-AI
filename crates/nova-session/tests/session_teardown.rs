//! Teardown: the accounting report and the residue check.
//!
//! The obligations come from `AGENT_SESSION_MODEL.md` §10 and §13 (CR-S8):
//! teardown is deterministic and complete, it leaves no mapping, thread or
//! reservation behind, and it emits a final accounting report before the
//! session closes. A closed session cannot be reopened.

use nova_events::{EventKind, LogicalClock};
use nova_session::{
    AdmissionRequest, GrantManifest, ResourceEnvelope, Session, SessionId, SessionState,
    SESSION_CLOSED,
};
use nova_types::Effect;

/// A session with the `mem` effect granted, ready to admit.
fn ready_session(clock: &LogicalClock) -> Session {
    let mut session = Session::with_clock(SessionId::new("s-1"), Box::new(clock.clone()));
    session
        .install_grants(&GrantManifest::with_effects([Effect::Mem]))
        .expect("the grant must be installed");
    session
        .declare_envelope(
            ResourceEnvelope::new()
                .with_memory(1024 * 1024)
                .with_threads(2)
                .with_wall_clock(1000)
                .with_temporary_files(64 * 1024),
        )
        .expect("the envelope must be accepted");
    session
}

#[test]
fn teardown_releases_every_reservation() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");
    session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(8192),
        )
        .expect("the request must be admitted");
    assert_eq!(session.usage().mem_bytes, 4096 + 8192);

    let report = session.teardown().expect("the session must close");

    // Nothing is left behind.
    assert_eq!(report.bytes_reserved, 0);
    assert_eq!(session.usage().mem_bytes, 0);
    assert_eq!(session.usage().threads, 0);
    assert_eq!(session.usage().wall_ms, 0);
    assert_eq!(session.usage().temp_file_bytes, 0);
    assert_eq!(session.state(), SessionState::Closed);
}

#[test]
fn the_peak_and_the_release_figures_agree() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");
    session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(8192),
        )
        .expect("the request must be admitted");
    session.complete("r-1").expect("the request must complete");

    let report = session.teardown().expect("the session must close");
    // The peak is the high-water mark of the concurrent reservations.
    assert_eq!(report.peak_bytes_reserved, 4096 + 8192);
    // Everything that was reserved was released, and nothing is held.
    assert_eq!(report.bytes_reserved, 0);
    assert_eq!(report.bytes_released, 4096 + 8192);
}

#[test]
fn the_counters_of_the_report_are_coherent() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(1024),
        )
        .expect("the request must be admitted");
    session.complete("r-1").expect("the request must complete");
    session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(1024),
        )
        .expect("the request must be admitted");
    session.fail("r-2", "NOVA7003").expect("the failure must be recorded");
    // A refusal.
    session
        .admit(&AdmissionRequest::new("r-3").requiring([Effect::Net]))
        .expect_err("the request must be refused");

    let report = session.teardown().expect("the session must close");
    assert_eq!(report.requests_accepted, 2);
    assert_eq!(report.requests_rejected, 1);
    assert_eq!(report.requests_completed, 1);
    assert_eq!(report.requests_failed, 1);
    assert_eq!(report.requests_cancelled, 0);
    // The operations executed are the admitted requests that reached a
    // terminal outcome.
    assert_eq!(report.operations_executed, 2);
    assert_eq!(
        report.operations_executed,
        report.requests_completed + report.requests_failed + report.requests_cancelled
    );
    assert_eq!(
        report.requests_accepted,
        report.requests_completed + report.requests_failed + report.requests_cancelled
    );
    // The events emitted are counted.
    assert!(report.events_emitted > 0);
}

#[test]
fn the_report_carries_the_wall_clock_consumed() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    clock.advance(250);
    let report = session.teardown().expect("the session must close");
    assert_eq!(report.wall_clock_ms, 250);
}

#[test]
fn the_report_is_emitted_before_the_session_closes() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session.teardown().expect("the session must close");

    // The terminal event carries the report as its detail.
    let events: Vec<_> = session.stream().events().cloned().collect();
    let last = events.last().expect("the stream must hold the terminal event");
    assert_eq!(last.kind, EventKind::Completion);
    let detail = last.detail.as_ref().expect("the report must be the detail");
    assert_eq!(
        detail.get("bytes_reserved").and_then(nova_canonical::Value::as_int),
        Some(0)
    );
    assert!(detail.get("requests_accepted").is_some());
    assert!(detail.get("events_emitted").is_some());

    // The report is also readable from the session.
    let report = session.report().expect("the report must be retained");
    assert_eq!(report.bytes_reserved, 0);
}

#[test]
fn a_closed_session_cannot_be_reopened() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session.teardown().expect("the session must close");
    assert!(session.is_closed());

    // Every mutating operation is refused with a registered code.
    let error = session
        .install_grants(&GrantManifest::with_effects([Effect::Net]))
        .expect_err("the grant must be refused");
    assert_eq!(error.code, SESSION_CLOSED);
    let error = session
        .declare_envelope(ResourceEnvelope::new().with_memory(1))
        .expect_err("the envelope must be refused");
    assert_eq!(error.code, SESSION_CLOSED);
    let error = session
        .admit(&AdmissionRequest::new("r-1"))
        .expect_err("the request must be refused");
    assert_eq!(error.code, SESSION_CLOSED);
    let error = session
        .teardown()
        .expect_err("the session must not close twice");
    assert_eq!(error.code, SESSION_CLOSED);
}

#[test]
fn a_session_scope_cancellation_enters_draining() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");
    session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");

    let cancelled = session
        .cancel(nova_session::CancellationScope::Session)
        .expect("the cancellation must be accepted");
    assert_eq!(cancelled.len(), 2);
    assert_eq!(session.state(), SessionState::Draining);
    // The cancelled work released its reservations.
    assert_eq!(session.usage().mem_bytes, 0);
    // A draining session accepts no new submission.
    let rejection = session
        .admit(&AdmissionRequest::new("r-3"))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, SESSION_CLOSED);
}

#[test]
fn a_request_scope_cancellation_leaves_the_session_ready() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");
    session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");

    let cancelled = session
        .cancel(nova_session::CancellationScope::Request("r-1".to_owned()))
        .expect("the cancellation must be accepted");
    assert_eq!(cancelled, vec!["r-1".to_owned()]);
    // The other request is untouched, and the session is still usable.
    assert_eq!(session.state(), SessionState::Busy);
    assert_eq!(session.usage().mem_bytes, 4096);
    assert_eq!(session.counters().cancelled, 1);
    assert!(session.cancellation().is_cancelled("r-1"));
    assert!(!session.cancellation().is_cancelled("r-2"));
}

#[test]
fn the_cancellation_is_a_distinct_outcome() {
    let clock = LogicalClock::new();
    let mut session = ready_session(&clock);
    session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    session
        .cancel(nova_session::CancellationScope::Request("r-1".to_owned()))
        .expect("the cancellation must be accepted");

    let kinds: Vec<EventKind> = session.stream().events().map(|event| event.kind).collect();
    assert!(kinds.contains(&EventKind::Cancellation));
    // It is not a failure and not a completion.
    assert!(!kinds.contains(&EventKind::Error));
    assert_eq!(session.counters().failed, 0);
    assert_eq!(session.counters().cancelled, 1);
}
