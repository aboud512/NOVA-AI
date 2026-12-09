//! Integration tests for `nova-mem` residency ledger (Phase B, unit B-1).
//!
//! Every assertion exercises the public API only; no implementation detail is
//! assumed beyond what `ResidencyLedger` exposes.

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_mem::{ResidencyLedger, ResidencyPolicy, ResidencyTier};

fn session_envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 1_000_000)
        .with_limit(BudgetLevel::Model, 1_000_000)
        .with_limit(BudgetLevel::Operation, 1_000_000)
}

fn session_path() -> BudgetPath {
    BudgetPath::new().push(BudgetLevel::Session)
}

#[test]
fn hot_then_cold_roundtrip_reports_correct_bytes() {
    let mut ledger = ResidencyLedger::new(&session_envelope(), ResidencyPolicy::default());
    let path = session_path();
    let id = ledger.register(&path, ResidencyTier::Hot, 100_000).unwrap();
    assert_eq!(ledger.total_resident_bytes(), 100_000);
    assert_eq!(ledger.total_hot_bytes(), 100_000);

    let freed = ledger.evict(id).unwrap();
    assert_eq!(freed, 100_000);
    assert_eq!(ledger.total_resident_bytes(), 0);
    assert_eq!(ledger.total_hot_bytes(), 0);
    assert_eq!(ledger.evictions().len(), 1);
    assert_eq!(ledger.evictions()[0].tensor_id, id);
}

#[test]
fn cold_to_warm_pages_in_against_budget() {
    let mut ledger = ResidencyLedger::new(&session_envelope(), ResidencyPolicy::default());
    let path = session_path();
    let id = ledger.register(&path, ResidencyTier::Cold, 50_000).unwrap();
    assert_eq!(ledger.total_resident_bytes(), 0);
    assert_eq!(ledger.resident_bytes(id), 0);

    ledger.set_tier(&path, id, ResidencyTier::Warm).unwrap();
    assert_eq!(ledger.total_resident_bytes(), 50_000);
    assert_eq!(ledger.total_warm_bytes(), 50_000);
    assert_eq!(ledger.resident_bytes(id), 50_000);
}

#[test]
fn warm_pressure_triggers_eviction() {
    let mut policy = ResidencyPolicy::default();
    policy.warm_ceiling_bytes = Some(200_000);
    policy.warm_pressure_fraction = 0.5;
    let envelope = ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 1_000_000)
        .with_limit(BudgetLevel::Model, 1_000_000)
        .with_limit(BudgetLevel::Operation, 1_000_000);
    let mut ledger = ResidencyLedger::new(&envelope, policy);
    let path = session_path();

    let a = ledger.register(&path, ResidencyTier::Warm, 60_000).unwrap();
    let b = ledger.register(&path, ResidencyTier::Warm, 60_000).unwrap();
    assert!(ledger.warm_pressure()); // 120_000 / 200_000 = 0.6 >= 0.5

    let freed = ledger.evict_lowest_priority_warm().unwrap().unwrap();
    assert_eq!(freed, 60_000);
    // 60_000 / 200_000 = 0.3 < 0.5 -> no pressure
    assert!(!ledger.warm_pressure());
    let _ = (a, b);
}

#[test]
fn over_budget_registration_is_refused() {
    let mut ledger = ResidencyLedger::new(&session_envelope(), ResidencyPolicy::default());
    let path = session_path();
    // Session ceiling is 1_000_000; this single reservation exceeds it.
    assert!(ledger
        .register(&path, ResidencyTier::Hot, 2_000_000)
        .is_err());
    assert_eq!(ledger.total_resident_bytes(), 0);
}

#[test]
fn release_removes_tensor_and_frees_bytes() {
    let mut ledger = ResidencyLedger::new(&session_envelope(), ResidencyPolicy::default());
    let path = session_path();
    let id = ledger.register(&path, ResidencyTier::Hot, 77_000).unwrap();
    let bytes = ledger.release(id).unwrap();
    assert_eq!(bytes, 77_000);
    assert_eq!(ledger.total_resident_bytes(), 0);
    assert!(ledger.resident_bytes(id) == 0);
}
