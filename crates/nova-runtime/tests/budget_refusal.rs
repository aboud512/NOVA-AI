//! The budget-refusal discipline (`MEMORY_ENGINE_SPEC.md` §4, ADR-0004).
//!
//! A workload that cannot fit its budget is **refused with a value** —
//! it is never served partially, never wrapped, and never turned into an
//! out-of-memory kill. The codes are the ones `nova-budget` publishes: a
//! session/model/layer ceiling refuses with `NOVA4001`, an operation
//! charge with `NOVA4021`.

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_runtime::allocator::{Allocator, AllocatorKind};

const MIB: u64 = 1024 * 1024;

fn envelope_with(limits: &[(BudgetLevel, u64)]) -> ResourceEnvelope {
    let mut envelope = ResourceEnvelope::new();
    for (level, bytes) in limits {
        envelope = envelope.with_limit(*level, *bytes);
    }
    envelope
}

fn path(levels: &[BudgetLevel]) -> BudgetPath {
    BudgetPath::of(levels.iter().copied())
}

#[test]
fn a_workload_larger_than_the_session_budget_is_refused_with_nova4001() {
    let envelope = envelope_with(&[(BudgetLevel::Session, MIB)]);
    let mut allocator = Allocator::new(&envelope);
    let session = path(&[BudgetLevel::Process, BudgetLevel::Session]);

    let refusal = allocator
        .alloc(AllocatorKind::Fallback, 4 * MIB, 64, &session)
        .err()
        .expect("the request cannot fit the session ceiling");

    assert_eq!(refusal.code, "NOVA4001");
    assert_eq!(refusal.failed_level, BudgetLevel::Session);
    assert_eq!(refusal.requested_bytes, 4 * MIB);
    assert_eq!(refusal.available_bytes, MIB);
    assert_eq!(refusal.reserved_bytes, 0);
    // The whole path is reported.
    assert_eq!(
        refusal.path.levels(),
        &[BudgetLevel::Process, BudgetLevel::Session],
    );
}

#[test]
fn a_workload_larger_than_the_operation_charge_is_refused_with_nova4021() {
    let envelope = envelope_with(&[
        (BudgetLevel::Session, 16 * MIB),
        (BudgetLevel::Operation, 4096),
    ]);
    let mut allocator = Allocator::new(&envelope);
    let operation = path(&[
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation,
    ]);

    let refusal = allocator
        .alloc(AllocatorKind::Fallback, 64 * 1024, 64, &operation)
        .err()
        .expect("the operation's own charge cannot fit");

    assert_eq!(refusal.code, "NOVA4021");
    assert_eq!(refusal.failed_level, BudgetLevel::Operation);
    assert_eq!(refusal.requested_bytes, 64 * 1024);
    assert_eq!(refusal.available_bytes, 4096);
}

#[test]
fn a_refusal_allocates_nothing_and_moves_no_counter() {
    let envelope = envelope_with(&[(BudgetLevel::Session, MIB)]);
    let mut allocator = Allocator::new(&envelope);
    let session = path(&[BudgetLevel::Process, BudgetLevel::Session]);

    let _ = allocator.alloc(AllocatorKind::Arena, 4 * MIB, 64, &session);

    assert_eq!(allocator.metrics().allocations(), 0);
    assert_eq!(allocator.metrics().bytes_allocated(), 0);
    assert_eq!(allocator.metrics().outstanding_bytes(), 0);
    assert_eq!(allocator.metrics().peak_outstanding_bytes(), 0);
    assert_eq!(allocator.outstanding_reservations(), 0);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
    assert_eq!(allocator.ledger().outstanding_reservations(), 0);
}

#[test]
fn a_refusal_names_the_narrowest_level_that_could_not_accommodate() {
    // The session ceiling is ample; the **layer** ceiling is not. The
    // refusal must name the layer — the most specific cause.
    let envelope = envelope_with(&[
        (BudgetLevel::Session, 64 * MIB),
        (BudgetLevel::Layer, 1024),
    ]);
    let mut allocator = Allocator::new(&envelope);
    let layered = path(&[
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Model,
        BudgetLevel::Layer,
    ]);

    let refusal = allocator
        .alloc(AllocatorKind::Fallback, 8192, 64, &layered)
        .err()
        .expect("the layer ceiling cannot accommodate the request");

    assert_eq!(refusal.failed_level, BudgetLevel::Layer);
    assert_eq!(refusal.code, "NOVA4001");
    // The whole path is reported, not only the failing level.
    assert_eq!(
        refusal.path.levels(),
        &[
            BudgetLevel::Process,
            BudgetLevel::Session,
            BudgetLevel::Model,
            BudgetLevel::Layer,
        ],
    );
}

#[test]
fn a_refusal_never_uses_the_reservation_failed_code() {
    let envelope = envelope_with(&[(BudgetLevel::Session, MIB)]);
    let mut allocator = Allocator::new(&envelope);
    let session = path(&[BudgetLevel::Process, BudgetLevel::Session]);
    let refusal = allocator
        .alloc(AllocatorKind::Arena, 8 * MIB, 64, &session)
        .err()
        .expect("the request cannot fit");
    assert_ne!(refusal.code, "NOVA4002");
}

#[test]
fn a_granted_reservation_is_authoritative_and_exceeding_it_refuses_nova4003() {
    let envelope = envelope_with(&[(BudgetLevel::Session, MIB)]);
    let mut allocator = Allocator::new(&envelope);
    let session = path(&[BudgetLevel::Process, BudgetLevel::Session]);

    let mut handle = allocator
        .alloc(AllocatorKind::Fallback, 1024, 64, &session)
        .expect("the request fits");
    assert_eq!(handle.granted_bytes(), 1024);

    // Within the grant.
    allocator
        .charge(&mut handle, 512)
        .expect("512 bytes are inside the grant");
    assert_eq!(handle.consumed_bytes(), 512);

    // Beyond the grant: refused, and the ledger is untouched.
    let refusal = allocator
        .charge(&mut handle, 1024)
        .err()
        .expect("the grant is authoritative");
    assert_eq!(refusal.code, "NOVA4003");
    assert_eq!(handle.consumed_bytes(), 512);
    assert_eq!(
        allocator.ledger().reserved_at(BudgetLevel::Session),
        1024,
        "the refused charge did not touch the ledger"
    );
}

#[test]
fn a_release_reconciles_against_the_consumption() {
    let envelope = envelope_with(&[(BudgetLevel::Session, MIB)]);
    let mut allocator = Allocator::new(&envelope);
    let session = path(&[BudgetLevel::Process, BudgetLevel::Session]);

    let mut handle = allocator
        .alloc(AllocatorKind::Fallback, 1024, 64, &session)
        .expect("the request fits");
    allocator.charge(&mut handle, 512).expect("inside the grant");

    let released = allocator.release(&mut handle);

    assert_eq!(released, 1024, "the whole grant returns to the budget");
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
    assert_eq!(allocator.outstanding_reservations(), 0);
    assert_eq!(allocator.metrics().outstanding_bytes(), 0);
    assert_eq!(allocator.metrics().bytes_released(), 1024);
    // The consumption is the record of what was actually used.
    assert_eq!(handle.consumed_bytes(), 512);
}

#[test]
fn the_whole_hierarchy_is_charged_and_returned() {
    let envelope = envelope_with(&[
        (BudgetLevel::Process, 64 * MIB),
        (BudgetLevel::Session, 32 * MIB),
        (BudgetLevel::Model, 16 * MIB),
        (BudgetLevel::Layer, 8 * MIB),
        (BudgetLevel::Operation, 4 * MIB),
    ]);
    let mut allocator = Allocator::new(&envelope);
    let full = path(&[
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Model,
        BudgetLevel::Layer,
        BudgetLevel::Operation,
    ]);

    let mut handle = allocator
        .alloc(AllocatorKind::Arena, 1024, 64, &full)
        .expect("the request fits every level");
    for level in BudgetLevel::ALL {
        assert_eq!(
            allocator.ledger().reserved_at(level),
            1024,
            "every level on the path carries the charge"
        );
    }
    allocator.release(&mut handle);
    for level in BudgetLevel::ALL {
        assert_eq!(allocator.ledger().reserved_at(level), 0);
    }
}
