//! The session lifecycle, the grant discipline and admission.
//!
//! The obligations come from `AGENT_SESSION_MODEL.md` §2, §4 and §5: the
//! states and their transitions, the rule that a client may narrow or
//! revoke a grant but never widen it, and the rule that a request exceeding
//! the grant is refused **before** any validation, lowering or budget
//! charge.

use std::collections::BTreeSet;

use nova_events::{EventKind, LogicalClock};
use nova_request::Intent;
use nova_session::{
    AdmissionRequest, GrantManifest, ResourceEnvelope, Session, SessionId, SessionState,
    CAPABILITY_NOT_GRANTED, FILESYSTEM_SCOPE_VIOLATION, MANIFEST_EXCEEDS_GRANTS,
    MEMORY_BUDGET_EXCEEDED, NETWORK_NOT_PERMITTED, SESSION_CLOSED, THREAD_LIMIT_EXCEEDED,
    WALL_CLOCK_EXCEEDED,
};
use nova_types::Effect;

/// A session with the `mem` and `fs` effects granted, ready to admit.
fn ready_session() -> Session {
    let clock = LogicalClock::new();
    let mut session = Session::with_clock(SessionId::new("s-1"), Box::new(clock));
    session
        .install_grants(&GrantManifest::with_effects([Effect::Mem, Effect::Fs]))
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
fn a_created_session_holds_only_the_pure_effect() {
    let session = Session::new(SessionId::new("s-1"));
    assert_eq!(session.state(), SessionState::Created);
    assert!(session.grants().allows(Effect::Pure));
    assert!(!session.grants().allows(Effect::Mem));
    assert!(!session.grants().allows(Effect::Fs));
    assert!(!session.grants().allows(Effect::Net));
    assert!(!session.grants().allows(Effect::Unsafe));
    assert!(!session.grants().allows(Effect::Io));
    // The effect set is empty apart from `pure`, which needs no grant.
    assert!(session.grants().effects().is_empty());
}

#[test]
fn installing_the_grants_moves_the_session_to_capabilities_granted() {
    let mut session = Session::new(SessionId::new("s-1"));
    assert_eq!(session.state(), SessionState::Created);
    session
        .install_grants(&GrantManifest::with_effects([Effect::Mem]))
        .expect("the grant must be installed");
    assert_eq!(session.state(), SessionState::CapabilitiesGranted);
    assert!(session.grants().allows(Effect::Mem));
    assert!(!session.grants().allows(Effect::Net));
}

#[test]
fn accepting_the_envelope_moves_the_session_to_ready() {
    let mut session = Session::new(SessionId::new("s-1"));
    session
        .install_grants(&GrantManifest::with_effects([Effect::Mem]))
        .expect("the grant must be installed");
    assert_eq!(session.state(), SessionState::CapabilitiesGranted);
    session
        .declare_envelope(ResourceEnvelope::new().with_memory(4096))
        .expect("the envelope must be accepted");
    assert_eq!(session.state(), SessionState::Ready);
}

#[test]
fn an_envelope_cannot_be_accepted_before_the_grants() {
    let mut session = Session::new(SessionId::new("s-1"));
    let error = session
        .declare_envelope(ResourceEnvelope::new().with_memory(4096))
        .expect_err("the envelope must be refused");
    assert_eq!(error.code, CAPABILITY_NOT_GRANTED);
    assert_eq!(session.state(), SessionState::Created);
}

#[test]
fn a_request_within_the_grants_is_accepted() {
    let mut session = ready_session();
    let request = AdmissionRequest::new("r-1")
        .requiring([Effect::Mem])
        .with_memory(1024);
    session.admit(&request).expect("the request must be admitted");
    assert_eq!(session.state(), SessionState::Busy);
    assert_eq!(session.counters().accepted, 1);
    assert_eq!(session.counters().rejected, 0);
    // The memory is reserved against the session budget.
    assert_eq!(session.usage().mem_bytes, 1024);
}

#[test]
fn a_request_exceeding_the_effect_set_is_refused_with_a_capability_code() {
    let mut session = ready_session();
    let request = AdmissionRequest::new("r-1")
        .requiring([Effect::Mem, Effect::Net])
        .with_memory(1024);
    let rejection = session
        .admit(&request)
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, NETWORK_NOT_PERMITTED);
    assert_eq!(rejection.code, "NOVA3005");
    assert_eq!(rejection.missing_effect, Some(Effect::Net));
    // The refusal costs the session nothing.
    assert_eq!(session.counters().accepted, 0);
    assert_eq!(session.counters().rejected, 1);
    assert_eq!(session.usage().mem_bytes, 0);
    assert_eq!(session.state(), SessionState::Ready);
}

#[test]
fn the_unsafe_and_network_effects_carry_their_own_codes() {
    let mut session = ready_session();
    let rejection = session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Unsafe]))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, "NOVA3004");
    let rejection = session
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Net]))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, "NOVA3005");
}

#[test]
fn a_path_outside_the_allowed_roots_is_refused() {
    let mut session = Session::new(SessionId::new("s-1"));
    session
        .install_grants(
            &GrantManifest::with_effects([Effect::Fs]).allowing_path("/data/models"),
        )
        .expect("the grant must be installed");
    session
        .declare_envelope(ResourceEnvelope::new().with_memory(4096))
        .expect("the envelope must be accepted");

    // Inside the root.
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Fs])
                .opening("/data/models/alpha.nvm")
                .with_memory(0),
        )
        .expect("the request must be admitted");

    // Outside the root.
    let rejection = session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Fs])
                .opening("/data/secrets/alpha.nvm"),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, FILESYSTEM_SCOPE_VIOLATION);
    assert_eq!(rejection.code, "NOVA3006");

    // A root is not a prefix of a longer name.
    let rejection = session
        .admit(
            &AdmissionRequest::new("r-3")
                .requiring([Effect::Fs])
                .opening("/data/models-archive/alpha.nvm"),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, FILESYSTEM_SCOPE_VIOLATION);
}

#[test]
fn a_grant_may_be_narrowed() {
    let mut session = ready_session();
    assert!(session.grants().allows(Effect::Mem));
    let narrowed: BTreeSet<Effect> = [Effect::Mem].into_iter().collect();
    session.narrow_grants(&narrowed);
    assert!(session.grants().allows(Effect::Mem));
    assert!(!session.grants().allows(Effect::Fs));
    // The next admission sees the narrowed grant.
    let rejection = session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Fs]))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, CAPABILITY_NOT_GRANTED);
}

#[test]
fn a_grant_may_never_be_widened_by_the_client() {
    let mut session = ready_session();
    let wider = GrantManifest::with_effects([Effect::Mem, Effect::Fs, Effect::Net]);
    let error = session
        .install_grants(&wider)
        .expect_err("the widening must be refused");
    assert_eq!(error.code, MANIFEST_EXCEEDS_GRANTS);
    assert_eq!(error.code, "NOVA3001");
    // The grants are untouched.
    assert!(!session.grants().allows(Effect::Net));
    assert!(session.grants().allows(Effect::Mem));
}

#[test]
fn a_revocation_affects_the_next_admission() {
    let mut session = ready_session();
    session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    let revoked: BTreeSet<Effect> = [Effect::Mem].into_iter().collect();
    session.revoke_grants(&revoked);
    assert!(!session.grants().allows(Effect::Mem));
    let rejection = session
        .admit(&AdmissionRequest::new("r-2").requiring([Effect::Mem]))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, CAPABILITY_NOT_GRANTED);
}

#[test]
fn the_intent_must_be_one_the_session_allows() {
    let mut session = Session::new(SessionId::new("s-1"));
    session
        .install_grants(
            &GrantManifest::with_effects([Effect::Mem])
                .allowing_intents([Intent::DescribeModel, Intent::ConfigureInference]),
        )
        .expect("the grant must be installed");
    session
        .declare_envelope(ResourceEnvelope::new().with_memory(4096))
        .expect("the envelope must be accepted");

    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_intent(Intent::DescribeModel),
        )
        .expect("the request must be admitted");

    let rejection = session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_intent(Intent::RunBenchmark),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, MANIFEST_EXCEEDS_GRANTS);
}

#[test]
fn the_thread_allowance_cannot_be_exceeded() {
    let mut session = ready_session();
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_threads(2)
                .with_memory(0),
        )
        .expect("the request must be admitted");
    // The allowance is 2 threads and 2 are already held.
    let rejection = session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_threads(1)
                .with_memory(0),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, THREAD_LIMIT_EXCEEDED);
    assert_eq!(rejection.code, "NOVA4022");
    // The accounting shows that nothing was charged.
    assert_eq!(session.usage().threads, 2);
    assert_eq!(session.counters().rejected, 1);
}

#[test]
fn the_wall_clock_budget_cannot_be_exceeded() {
    let mut session = ready_session();
    session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_wall_clock(900)
                .with_memory(0),
        )
        .expect("the request must be admitted");
    let rejection = session
        .admit(
            &AdmissionRequest::new("r-2")
                .requiring([Effect::Mem])
                .with_wall_clock(200)
                .with_memory(0),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, WALL_CLOCK_EXCEEDED);
    assert_eq!(rejection.code, "NOVA4023");
}

#[test]
fn an_envelope_overrun_yields_a_budget_code() {
    let mut session = ready_session();
    // The envelope holds one mebibyte.
    let rejection = session
        .admit(
            &AdmissionRequest::new("r-1")
                .requiring([Effect::Mem])
                .with_memory(2 * 1024 * 1024),
        )
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, MEMORY_BUDGET_EXCEEDED);
    assert_eq!(rejection.code, "NOVA4001");
    assert!(rejection.code.starts_with("NOVA4"));
}

#[test]
fn the_session_returns_to_ready_when_the_last_request_ends() {
    let mut session = ready_session();
    session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]).with_memory(1024))
        .expect("the request must be admitted");
    assert_eq!(session.state(), SessionState::Busy);
    session.complete("r-1").expect("the request must complete");
    assert_eq!(session.state(), SessionState::Ready);
    assert_eq!(session.usage().mem_bytes, 0);
    assert_eq!(session.counters().completed, 1);
    assert_eq!(session.counters().operations_executed, 1);
}

#[test]
fn a_failed_request_leaves_the_session_ready() {
    let mut session = ready_session();
    session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]).with_memory(1024))
        .expect("the request must be admitted");
    session
        .fail("r-1", "NOVA7003")
        .expect("the failure must be recorded");
    assert_eq!(session.state(), SessionState::Ready);
    assert_eq!(session.counters().failed, 1);
    assert_eq!(session.usage().mem_bytes, 0);
}

#[test]
fn the_session_emits_events_with_an_increasing_sequence() {
    let mut session = ready_session();
    session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect("the request must be admitted");
    session.complete("r-1").expect("the request must complete");

    let sequences: Vec<u64> = session
        .stream()
        .events()
        .map(|event| event.sequence)
        .collect();
    assert!(!sequences.is_empty());
    assert!(sequences.windows(2).all(|pair| pair[0] < pair[1]));
    // The lifecycle and the admission are both observable.
    let kinds: Vec<EventKind> = session.stream().events().map(|event| event.kind).collect();
    assert!(kinds.contains(&EventKind::SessionLifecycle));
    assert!(kinds.contains(&EventKind::RequestAccepted));
    assert!(kinds.contains(&EventKind::Completion));
}

#[test]
fn a_draining_session_accepts_no_submission() {
    let mut session = ready_session();
    session.begin_drain().expect("the session must drain");
    assert_eq!(session.state(), SessionState::Draining);
    let rejection = session
        .admit(&AdmissionRequest::new("r-1").requiring([Effect::Mem]))
        .expect_err("the request must be refused");
    assert_eq!(rejection.code, SESSION_CLOSED);
    assert_eq!(rejection.code, "NOVA7002");
}
