//! Isolation between sessions.
//!
//! The obligations come from `AGENT_SESSION_MODEL.md` §6 and ADR-0018 §2.2:
//! every session owns its grants, its envelope and its reservations; a grant
//! given to one session is not inherited by another; and there is **no
//! shared mutable state between sessions**.
//!
//! W5 holds the isolation **logically**: each session owns its own grants,
//! its own budget ledger, its own cancellation token, its own counters and
//! its own event stream. No buffer is allocated and no thread is started, so
//! there is no arena to share either — the separation of the *accounting* is
//! what this crate can show.

use nova_events::LogicalClock;
use nova_session::{
    AdmissionRequest, GrantManifest, ResourceEnvelope, Session, SessionId, SessionState,
};
use nova_types::Effect;

/// A session with the `mem` effect granted, ready to admit.
fn ready_session(id: &str, clock: &LogicalClock) -> Session {
    let mut session = Session::with_clock(SessionId::new(id), Box::new(clock.clone()));
    session
        .install_grants(&GrantManifest::with_effects([Effect::Mem]))
        .expect("the grant must be installed");
    session
        .declare_envelope(
            ResourceEnvelope::new()
                .with_memory(1024 * 1024)
                .with_threads(2)
                .with_wall_clock(1000),
        )
        .expect("the envelope must be accepted");
    session
}

#[test]
fn a_grant_is_not_inherited_by_another_session() {
    let clock = LogicalClock::new();
    // The first session is built by hand, so that it holds the `net` grant
    // from the outset. A grant is issued once: the client may narrow or
    // revoke it, never widen it.
    let mut first = Session::with_clock(SessionId::new("s-1"), Box::new(clock.clone()));
    first
        .install_grants(&GrantManifest::with_effects([Effect::Mem, Effect::Net]))
        .expect("the grant must be installed");
    first
        .declare_envelope(
            ResourceEnvelope::new()
                .with_memory(1024 * 1024)
                .with_threads(2)
                .with_wall_clock(1000),
        )
        .expect("the envelope must be accepted");
    let second = Session::with_clock(SessionId::new("s-2"), Box::new(clock.clone()));

    assert!(first.grants().allows(Effect::Net));
    // The other session holds nothing beyond `pure`.
    assert!(!second.grants().allows(Effect::Net));
    assert!(second.grants().allows(Effect::Pure));

    // The second session does not inherit the first's envelope either.
    assert!(second.envelope().is_none());
    assert!(second.state() == SessionState::Created);
}

#[test]
fn the_reservations_of_one_session_are_not_visible_in_another() {
    let clock = LogicalClock::new();
    let mut first = ready_session("s-1", &clock);
    let mut second = ready_session("s-2", &clock);

    first
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(4096),
        )
        .expect("the request must be admitted");
    assert_eq!(first.usage().mem_bytes, 4096);
    assert_eq!(second.usage().mem_bytes, 0);

    // The second session's own budget is untouched by the first's charge.
    second
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_memory(8192),
        )
        .expect("the request must be admitted");
    assert_eq!(first.usage().mem_bytes, 4096);
    assert_eq!(second.usage().mem_bytes, 8192);
}

#[test]
fn the_counters_of_one_session_are_not_visible_in_another() {
    let clock = LogicalClock::new();
    let mut first = ready_session("s-1", &clock);
    let second = ready_session("s-2", &clock);

    first
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    first
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Net]))
        .expect_err("the request must be refused");

    assert_eq!(first.counters().accepted, 1);
    assert_eq!(first.counters().rejected, 1);
    assert_eq!(second.counters().accepted, 0);
    assert_eq!(second.counters().rejected, 0);
}

#[test]
fn the_event_streams_of_two_sessions_are_separate() {
    let clock = LogicalClock::new();
    let mut first = ready_session("s-1", &clock);
    let mut second = ready_session("s-2", &clock);

    first
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    second
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Mem]))
        .expect("the request must be admitted");

    // Each session counts its own sequence, from one. The two sequences are
    // independent, so two sessions that did the same steps carry the same
    // local numbers.
    let first_sequences: Vec<u64> = first.stream().events().map(|event| event.sequence).collect();
    let second_sequences: Vec<u64> = second.stream().events().map(|event| event.sequence).collect();
    assert_eq!(first_sequences, second_sequences);
    assert_eq!(first_sequences[0], 1);
    assert_eq!(second_sequences[0], 1);
    assert_eq!(first.stream().session_id(), "s-1");
    assert_eq!(second.stream().session_id(), "s-2");

    // Neither stream holds the other's events.
    assert!(first.stream().request_events("r-2").is_empty());
    assert!(second.stream().request_events("r-1").is_empty());
}

#[test]
fn closing_one_session_leaves_the_other_usable() {
    let clock = LogicalClock::new();
    let mut first = ready_session("s-1", &clock);
    let mut second = ready_session("s-2", &clock);

    first.teardown().expect("the session must close");
    assert!(first.is_closed());

    // The other session is untouched.
    assert!(!second.is_closed());
    second
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    assert_eq!(second.state(), SessionState::Busy);
}

#[test]
fn a_cancellation_in_one_session_does_not_reach_the_other() {
    let clock = LogicalClock::new();
    let mut first = ready_session("s-1", &clock);
    let mut second = ready_session("s-2", &clock);

    first
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    second
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Mem]))
        .expect("the request must be admitted");

    first
        .cancel(nova_session::CancellationScope::Session)
        .expect("the cancellation must be accepted");

    assert!(first.cancellation().is_session_cancelled());
    assert!(!second.cancellation().is_session_cancelled());
    assert!(!second.cancellation().is_cancelled("r-2"));
    assert_eq!(second.state(), SessionState::Busy);
}
