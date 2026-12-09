//! Conformance tests for the hierarchical budget accounting.
//!
//! The obligations come from `MEMORY_ENGINE_SPEC.md` §4: a reservation is
//! granted only if every level on the path can accommodate it; a refusal is a
//! structured value and never an abort; the arithmetic never wraps.

use nova_budget::{
    BudgetLevel, BudgetPath, Ledger, OutOfBudgetError, ResourceEnvelope,
    BUDGET_CHARGE_EXCEEDED, MEMORY_BUDGET_EXCEEDED,
};

/// A ledger with a 1 MiB session ceiling and a 256 KiB operation ceiling.
fn ledger() -> Ledger {
    let envelope = ResourceEnvelope::new()
        .with_limit(BudgetLevel::Process, 8 * 1024 * 1024)
        .with_limit(BudgetLevel::Session, 1024 * 1024)
        .with_limit(BudgetLevel::Operation, 256 * 1024);
    Ledger::with_envelope(&envelope)
}

#[test]
fn reserving_exactly_the_budget_succeeds() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let id = ledger
        .try_reserve(&path, 1024 * 1024)
        .expect("a reservation of exactly the session budget must be granted");
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 1024 * 1024);
    assert_eq!(ledger.available_at(BudgetLevel::Session), Some(0));
    assert_eq!(ledger.reservation_bytes(id), Some(1024 * 1024));
}

#[test]
fn a_reservation_exceeding_the_session_envelope_is_refused() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let error = ledger
        .try_reserve(&path, 1024 * 1024 + 1)
        .expect_err("a reservation over the session envelope must be refused");
    // The session-level overrun is NOVA4001.
    assert_eq!(error.code, MEMORY_BUDGET_EXCEEDED);
    assert_eq!(error.code, "NOVA4001");
    assert_eq!(error.failed_level, BudgetLevel::Session);
    assert_eq!(error.requested_bytes, 1024 * 1024 + 1);
    assert_eq!(error.available_bytes, 1024 * 1024);
    assert_eq!(error.reserved_bytes, 0);
    // A refusal leaves the accounting untouched.
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn a_reservation_exceeding_the_operation_budget_takes_the_other_code() {
    let mut ledger = ledger();
    // The operation ceiling is 256 KiB; the session ceiling is 1 MiB, so the
    // operation level is the one that refuses.
    let path = BudgetPath::operation();
    let error = ledger
        .try_reserve(&path, 512 * 1024)
        .expect_err("a reservation over the operation budget must be refused");
    assert_eq!(error.code, BUDGET_CHARGE_EXCEEDED);
    assert_eq!(error.code, "NOVA4021");
    assert_eq!(error.failed_level, BudgetLevel::Operation);
    assert_eq!(error.requested_bytes, 512 * 1024);
    assert_eq!(error.available_bytes, 256 * 1024);
}

#[test]
fn a_refusal_carries_the_path_it_was_charged_against() {
    let mut ledger = ledger();
    let path = BudgetPath::operation();
    let error = ledger.try_reserve(&path, 512 * 1024).unwrap_err();
    assert_eq!(error.path.levels(), &[
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation
    ]);
    assert!(error.path.contains(BudgetLevel::Session));
    assert_eq!(error.path.deepest(), Some(BudgetLevel::Operation));
    // The path renders for a message.
    assert_eq!(error.path.to_string(), "process -> session -> operation");
}

#[test]
fn a_refusal_names_a_registered_code() {
    let mut ledger = ledger();
    let error = ledger
        .try_reserve(&BudgetPath::session(), u64::MAX / 2)
        .unwrap_err();
    // Every refusal names a code published in AGENT_ERROR_CODES.md.
    let entry = nova_errors::lookup(error.code).expect("the code must be registered");
    assert_eq!(entry.severity, nova_errors::Severity::Error);
    assert_eq!(entry.stage, nova_errors::Stage::Resource);
    assert!(error.registry_entry().is_some());
}

#[test]
fn releasing_restores_the_capacity() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let id = ledger
        .try_reserve(&path, 768 * 1024)
        .expect("the reservation must be granted");
    assert_eq!(ledger.available_at(BudgetLevel::Session), Some(256 * 1024));
    let released = ledger.release(id).expect("the reservation is outstanding");
    assert_eq!(released, 768 * 1024);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.available_at(BudgetLevel::Session), Some(1024 * 1024));
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn the_peak_is_tracked_across_reservations() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let first = ledger.try_reserve(&path, 512 * 1024).expect("granted");
    let second = ledger.try_reserve(&path, 256 * 1024).expect("granted");
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 768 * 1024);
    assert_eq!(ledger.peak_at(BudgetLevel::Session), 768 * 1024);
    assert_eq!(ledger.peak(), 768 * 1024);
    // Releasing lowers the current figure but never the peak.
    ledger.release(first).expect("outstanding");
    ledger.release(second).expect("outstanding");
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.peak_at(BudgetLevel::Session), 768 * 1024);
}

#[test]
fn repeated_reservations_accumulate() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    for _ in 0..4 {
        ledger
            .try_reserve(&path, 256 * 1024)
            .expect("each reservation fits on its own");
    }
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 1024 * 1024);
    assert_eq!(ledger.outstanding_reservations(), 4);
    // The fifth does not fit: the ceiling is the aggregate, not the single.
    let error = ledger.try_reserve(&path, 1).unwrap_err();
    assert_eq!(error.code, MEMORY_BUDGET_EXCEEDED);
    assert_eq!(error.reserved_bytes, 1024 * 1024);
    assert_eq!(error.available_bytes, 0);
}

#[test]
fn the_aggregate_reservation_never_exceeds_the_total() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let mut granted = 0u64;
    for _ in 0..100 {
        if ledger.try_reserve(&path, 64 * 1024).is_ok() {
            granted += 64 * 1024;
        }
    }
    assert!(granted <= 1024 * 1024, "the aggregate exceeded the ceiling");
    assert!(ledger.reserved_at(BudgetLevel::Session) <= 1024 * 1024);
    assert_eq!(
        ledger.reserved_at(BudgetLevel::Session),
        ledger.peak_at(BudgetLevel::Session)
    );
}

#[test]
fn no_reserved_bytes_can_go_negative() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    let id = ledger.try_reserve(&path, 4096).expect("granted");
    // Releasing more than was reserved cannot make the figure negative.
    let released = ledger.release_partial(id, u64::MAX).expect("outstanding");
    assert_eq!(released, 4096);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    // Releasing an unknown reservation is a no-op, not a panic.
    assert_eq!(
        ledger.release(nova_budget::ReservationId::from_value(9999)),
        None
    );
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
}

#[test]
fn arithmetic_overflow_is_detected_and_refused() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    // A reservation that would overflow the running total is refused, not
    // wrapped around into a small number.
    let error = ledger
        .try_reserve(&path, u64::MAX)
        .expect_err("an overflowing reservation must be refused");
    assert_eq!(error.requested_bytes, u64::MAX);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);

    // A total that overflows only after several reservations is refused too.
    let unbounded = ResourceEnvelope::new().with_limit(BudgetLevel::Session, u64::MAX);
    let mut unbounded_ledger = Ledger::with_envelope(&unbounded);
    unbounded_ledger
        .try_reserve(&BudgetPath::session(), u64::MAX)
        .expect("the first reservation fits exactly");
    let error = unbounded_ledger
        .try_reserve(&BudgetPath::session(), 1)
        .expect_err("the overflowing total must be refused");
    assert_eq!(error.requested_bytes, 1);
    assert_eq!(unbounded_ledger.reserved_at(BudgetLevel::Session), u64::MAX);
}

#[test]
fn a_level_without_a_ceiling_is_unbounded() {
    let envelope = ResourceEnvelope::new().with_limit(BudgetLevel::Session, 1024);
    let mut ledger = Ledger::with_envelope(&envelope);
    // The process level declares no ceiling, so a charge against it is
    // always accommodated; the session level still refuses.
    let path = BudgetPath::session();
    assert!(ledger.try_reserve(&path, 512).is_ok());
    let error = ledger.try_reserve(&path, 1024).unwrap_err();
    assert_eq!(error.failed_level, BudgetLevel::Session);
    assert_eq!(ledger.available_at(BudgetLevel::Process), None);
    assert_eq!(ledger.remaining(BudgetLevel::Session), Some(512));
}

#[test]
fn a_refusal_leaves_the_accounting_untouched() {
    let mut ledger = ledger();
    let path = BudgetPath::operation();
    ledger.try_reserve(&path, 1024).expect("granted");
    let before = ledger.snapshot();
    let error = ledger.try_reserve(&path, 1024 * 1024).unwrap_err();
    assert_eq!(error.failed_level, BudgetLevel::Operation);
    let after = ledger.snapshot();
    assert_eq!(before.reserved_by_level, after.reserved_by_level);
    assert_eq!(before.peak_by_level, after.peak_by_level);
    assert_eq!(
        before.outstanding_reservations,
        after.outstanding_reservations
    );
}

#[test]
fn the_reserve_if_available_form_reports_without_refusing() {
    let mut ledger = ledger();
    let path = BudgetPath::session();
    assert!(ledger.reserve_if_available(&path, 512 * 1024).is_some());
    assert!(ledger.reserve_if_available(&path, 1024 * 1024).is_none());
    // The failed attempt changed nothing.
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 512 * 1024);
}

#[test]
fn the_snapshot_reports_the_counters() {
    let mut ledger = ledger();
    let id = ledger
        .try_reserve(&BudgetPath::session(), 4096)
        .expect("granted");
    ledger.release(id).expect("outstanding");
    let snapshot = ledger.snapshot();
    assert_eq!(snapshot.reservations_granted, 1);
    assert_eq!(snapshot.releases_performed, 1);
    assert_eq!(snapshot.bytes_released, 4096);
    assert_eq!(snapshot.outstanding_reservations, 0);
    assert_eq!(snapshot.peak_by_level.get(&BudgetLevel::Session), Some(&4096));
}

#[test]
fn the_hierarchy_is_the_documented_one() {
    assert_eq!(
        BudgetLevel::ALL,
        [
            BudgetLevel::Process,
            BudgetLevel::Session,
            BudgetLevel::Model,
            BudgetLevel::Layer,
            BudgetLevel::Operation,
        ]
    );
    assert_eq!(BudgetLevel::Process.as_str(), "process");
    assert_eq!(BudgetLevel::Session.as_str(), "session");
    assert_eq!(BudgetLevel::Operation.as_str(), "operation");
    assert!(BudgetLevel::Operation.is_operation());
    assert!(!BudgetLevel::Session.is_operation());
}

#[test]
fn the_refusal_is_a_value_and_not_an_abort() {
    let error = OutOfBudgetError::new(
        BudgetLevel::Session,
        BudgetPath::session(),
        100,
        50,
        50,
    );
    // It is a value: it renders, it is an error, and it carries its facts.
    assert!(error.to_string().contains("NOVA4001"));
    assert!(std::error::Error::source(&error).is_none());
    assert_eq!(error.requested_bytes, 100);
    assert_eq!(error.available_bytes, 50);
    assert_eq!(error.reserved_bytes, 50);
}
