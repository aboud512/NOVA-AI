//! Conformance tests for the central logical memory budget (`MemoryBudget`).
//!
//! These tests use small byte amounts only; no model is loaded and no
//! allocator is called by the budget itself.

use std::collections::BTreeSet;
use std::sync::{Arc, Barrier, Mutex};

use nova_budget::{MemoryBudget, MemoryBudgetConfig, MemoryBudgetError, MemoryCategory};

fn mib(n: u64) -> u64 {
    n * 1024 * 1024
}

#[test]
fn reservation_success() {
    let budget = MemoryBudget::new(mib(1));
    let reservation = budget
        .try_reserve(MemoryCategory::KvPrimaryPages, 4096)
        .expect("fits");
    assert_eq!(reservation.bytes(), 4096);
    assert_eq!(reservation.category(), MemoryCategory::KvPrimaryPages);
    assert_eq!(reservation.id(), 1);
    let snap = budget.snapshot();
    assert_eq!(snap.current_reserved_bytes, 4096);
    assert_eq!(snap.active_reservations, 1);
    assert_eq!(snap.reservations_granted, 1);
    assert_eq!(snap.rejected_reservations, 0);
}

#[test]
fn reservation_rejection() {
    let budget = MemoryBudget::new(1024);
    let _first = budget
        .try_reserve(MemoryCategory::Activation, 1000)
        .expect("fits");
    let error = budget
        .try_reserve(MemoryCategory::Activation, 100)
        .expect_err("must refuse");
    match error {
        MemoryBudgetError::OutOfBudget {
            category,
            requested_bytes,
            current_reserved,
            budget_limit,
        } => {
            assert_eq!(category, MemoryCategory::Activation);
            assert_eq!(requested_bytes, 100);
            assert_eq!(current_reserved, 1000);
            assert_eq!(budget_limit, 1024);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(budget.snapshot().rejected_reservations, 1);
    assert_eq!(budget.snapshot().current_reserved_bytes, 1000, "refusal must not change accounting");
}

#[test]
fn available_budget() {
    let budget = MemoryBudget::new(1000);
    assert_eq!(budget.available(), 1000);
    let _guard = budget
        .try_reserve(MemoryCategory::TensorStaging, 250)
        .unwrap();
    assert_eq!(budget.available(), 750);
}

#[test]
fn release_returns_bytes() {
    let budget = MemoryBudget::new(1000);
    {
        let _guard = budget
            .try_reserve(MemoryCategory::KvDuplicatePages, 400)
            .unwrap();
        assert_eq!(budget.available(), 600);
    }
    assert_eq!(budget.available(), 1000);
    let snap = budget.snapshot();
    assert_eq!(snap.bytes_released, 400);
    assert_eq!(snap.releases_performed, 1);
}

#[test]
fn automatic_release_on_drop() {
    let budget = MemoryBudget::new(1000);
    let guard = budget
        .try_reserve(MemoryCategory::LoaderInputBuffer, 300)
        .unwrap();
    assert_eq!(budget.snapshot().current_reserved_bytes, 300);
    drop(guard);
    assert_eq!(budget.snapshot().current_reserved_bytes, 0);
    assert_eq!(budget.snapshot().active_reservations, 0);
}

#[test]
fn double_release_is_unrepresentable() {
    // `MemoryReservation` is not `Clone`: releasing twice cannot be written.
    // The observable consequence is that one guard yields exactly one release.
    let budget = MemoryBudget::new(1000);
    let guard = budget
        .try_reserve(MemoryCategory::RuntimeMetadata, 100)
        .unwrap();
    drop(guard);
    let snap = budget.snapshot();
    assert_eq!(snap.releases_performed, 1);
    assert_eq!(snap.bytes_released, 100);
    assert_eq!(snap.current_reserved_bytes, 0);
    assert_eq!(snap.accounting_errors, 0);
}

#[test]
fn zero_byte_reservation() {
    let budget = MemoryBudget::new(1000);
    let guard = budget
        .try_reserve(MemoryCategory::OtherAccounted, 0)
        .expect("zero always fits");
    assert_eq!(guard.bytes(), 0);
    let snap = budget.snapshot();
    assert_eq!(snap.current_reserved_bytes, 0);
    assert_eq!(snap.active_reservations, 1);
    drop(guard);
    assert_eq!(budget.snapshot().active_reservations, 0);
}

#[test]
fn overflow_protection() {
    let budget = MemoryBudget::new(u64::MAX);
    let guard = budget
        .try_reserve(MemoryCategory::StandardResidentWeights, u64::MAX)
        .expect("exactly the budget fits");
    let error = budget
        .try_reserve(MemoryCategory::StandardResidentWeights, 1)
        .expect_err("must refuse rather than wrap");
    assert!(matches!(error, MemoryBudgetError::Overflow { .. }));
    drop(guard);
    assert_eq!(budget.snapshot().current_reserved_bytes, 0);
}

#[test]
fn underflow_protection_accounting_errors_stay_zero() {
    // The public API cannot produce a release larger than its charge; the
    // defensive checked_sub must therefore never fire.
    let budget = MemoryBudget::new(1000);
    for _ in 0..10 {
        let guard = budget.try_reserve(MemoryCategory::Activation, 100).unwrap();
        drop(guard);
    }
    let snap = budget.snapshot();
    assert_eq!(snap.accounting_errors, 0);
    assert_eq!(snap.current_reserved_bytes, 0);
    assert_eq!(snap.bytes_released, 1000);
}

#[test]
fn per_category_accounting() {
    let budget = MemoryBudget::new(mib(1));
    let _a = budget.try_reserve(MemoryCategory::DartResidualTiles, 100).unwrap();
    let _b = budget.try_reserve(MemoryCategory::KvPrimaryPages, 200).unwrap();
    let _c = budget.try_reserve(MemoryCategory::KvPrimaryPages, 50).unwrap();
    let snap = budget.snapshot();
    assert_eq!(snap.current_by_category.get(&MemoryCategory::DartResidualTiles), Some(&100));
    assert_eq!(snap.current_by_category.get(&MemoryCategory::KvPrimaryPages), Some(&250));
    assert_eq!(snap.current_reserved_bytes, 350);
}

#[test]
fn peak_accounting() {
    let budget = MemoryBudget::new(1000);
    let a = budget.try_reserve(MemoryCategory::Activation, 600).unwrap();
    let b = budget.try_reserve(MemoryCategory::Activation, 200).unwrap();
    drop(b);
    let c = budget.try_reserve(MemoryCategory::Activation, 100).unwrap();
    let snap = budget.snapshot();
    assert_eq!(snap.current_reserved_bytes, 700);
    assert_eq!(snap.peak_reserved_bytes, 800);
    assert_eq!(snap.peak_by_category.get(&MemoryCategory::Activation), Some(&800));
    drop(a);
    drop(c);
}

#[test]
fn concurrent_reservations() {
    let budget = MemoryBudget::new(mib(1));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let budget = budget.clone();
        handles.push(std::thread::spawn(move || {
            for _ in 0..100 {
                let guard = budget
                    .try_reserve(MemoryCategory::Activation, 1024)
                    .expect("within budget");
                drop(guard);
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    let snap = budget.snapshot();
    assert_eq!(snap.current_reserved_bytes, 0);
    assert_eq!(snap.reservations_granted, 800);
    assert_eq!(snap.releases_performed, 800);
    assert_eq!(snap.rejected_reservations, 0);
    assert_eq!(snap.accounting_errors, 0);
}

#[test]
fn concurrent_release() {
    // Eight threads each try to hold 16 KiB in a 64 KiB budget: exactly four
    // can succeed. The barrier keeps every guard alive until all attempts
    // finished, so the admission must be atomic and never overcommit.
    let budget = MemoryBudget::new(64 * 1024);
    let barrier = Arc::new(Barrier::new(8));
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let budget = budget.clone();
        let barrier = Arc::clone(&barrier);
        let outcomes = Arc::clone(&outcomes);
        handles.push(std::thread::spawn(move || {
            let guard = budget.try_reserve(MemoryCategory::KernelWorkspace, 16 * 1024);
            outcomes.lock().unwrap().push(guard.is_ok());
            barrier.wait();
            drop(guard);
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    let successes = outcomes.lock().unwrap().iter().filter(|ok| **ok).count();
    assert_eq!(successes, 4);
    let snap = budget.snapshot();
    assert_eq!(snap.rejected_reservations, 4);
    assert_eq!(snap.current_reserved_bytes, 0);
    assert_eq!(snap.active_reservations, 0);
    assert_eq!(snap.accounting_errors, 0);
}

#[test]
fn snapshot_consistency() {
    let budget = MemoryBudget::new(1000);
    let a = budget.try_reserve(MemoryCategory::Activation, 100).unwrap();
    let b = budget.try_reserve(MemoryCategory::KvPrimaryPages, 200).unwrap();
    let snap = budget.snapshot();
    let sum: u64 = snap.current_by_category.values().sum();
    assert_eq!(sum, snap.current_reserved_bytes);
    assert_eq!(snap.available_bytes, snap.effective_limit() - snap.current_reserved_bytes);
    assert_eq!(snap.active_reservations, 2);
    drop(a);
    drop(b);
    let end = budget.snapshot();
    assert_eq!(end.current_reserved_bytes, 0);
    assert_eq!(end.active_reservations, 0);
    assert_eq!(end.peak_reserved_bytes, 300);
}

#[test]
fn budget_exhaustion() {
    let budget = MemoryBudget::new(300);
    let a = budget.try_reserve(MemoryCategory::Activation, 300).unwrap();
    assert!(budget.try_reserve(MemoryCategory::Activation, 1).is_err());
    drop(a);
    assert!(budget.try_reserve(MemoryCategory::Activation, 300).is_ok());
}

#[test]
fn category_limit_and_headroom() {
    let config = MemoryBudgetConfig::new(1000)
        .with_headroom(200)
        .with_category_limit(MemoryCategory::DartResidualTiles, 300);
    let budget = MemoryBudget::with_config(config);
    assert_eq!(budget.available(), 800);
    let _a = budget.try_reserve(MemoryCategory::DartResidualTiles, 300).unwrap();
    let error = budget.try_reserve(MemoryCategory::DartResidualTiles, 1).expect_err("category full");
    assert!(matches!(error, MemoryBudgetError::CategoryLimit { .. }));
    // Other categories still have the remaining total budget.
    let _b = budget.try_reserve(MemoryCategory::Activation, 500).unwrap();
    assert!(budget.try_reserve(MemoryCategory::Activation, 1).is_err(), "headroom respected");
}

#[test]
fn categories_are_distinct() {
    // An invalid category cannot be constructed: the type is an enum and
    // every variant is listed exactly once in `ALL`.
    let unique: BTreeSet<MemoryCategory> = MemoryCategory::ALL.into_iter().collect();
    assert_eq!(unique.len(), MemoryCategory::ALL.len());
    assert_eq!(MemoryCategory::ALL.len(), 11);
}
