//! Tests for NOVA-DART cache adapter.
//!
//! These tests are in tests/ so they can use std::fs for test fixture
//! creation without violating the nova-core boundary rule.

use nova_dart::cache_adapter::ResidualCacheAdapter;
use nova_budget::{BudgetLevel, ResourceEnvelope};
use nova_mem::{ResidencyLedger, ResidencyPolicy};
use nova_events::EventStream;
use nova_mem::cache::TileKey;

fn make_adapter() -> ResidualCacheAdapter {
    let envelope = ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 1 << 30)
        .with_limit(BudgetLevel::Model, 1 << 30)
        .with_limit(BudgetLevel::Operation, 1 << 30);
    let ledger = ResidencyLedger::new(&envelope, ResidencyPolicy::default());
    ResidualCacheAdapter::new(0xCAFEBABE, ledger, EventStream::new("test"))
}

#[test]
fn cache_hit_then_load() {
    let mut adapter = make_adapter();
    let key = TileKey {
        model_fingerprint: 0,
        tensor_id: 0,
        tile_offset: 0,
    };

    // First access: cache miss, load from load_fn.
    let result = adapter.get_or_load(key, 1, || Ok(vec![0x42u8; 100])).unwrap();
    assert!(matches!(result, nova_dart::cache_adapter::CacheOpResult::Loaded { .. }));
    assert_eq!(adapter.pinned_count(), 1);

    // Second access: already pinned.
    let result = adapter.get_or_load(key, 1, || Ok(vec![0x42u8; 100])).unwrap();
    assert!(matches!(result, nova_dart::cache_adapter::CacheOpResult::AlreadyPinned { .. }));
    assert_eq!(adapter.pinned_count(), 1);

    adapter.unpin_all();
    assert_eq!(adapter.pinned_count(), 0);
}

#[test]
fn unpin_releases_bytes() {
    let mut adapter = make_adapter();
    let key = TileKey {
        model_fingerprint: 0,
        tensor_id: 0,
        tile_offset: 0,
    };

    let result = adapter.get_or_load(key, 1, || Ok(vec![0x42u8; 100])).unwrap();
    let bytes = match &result {
        nova_dart::cache_adapter::CacheOpResult::Loaded { bytes, .. } => *bytes,
        _ => 0,
    };
    assert_eq!(adapter.pinned_bytes(), bytes);

    let freed = adapter.unpin(key);
    assert_eq!(freed, bytes);
    assert_eq!(adapter.pinned_bytes(), 0);
    assert_eq!(adapter.pinned_count(), 0);
}

#[test]
fn evict_to_fit_works() {
    let mut adapter = make_adapter();
    for i in 0..5 {
        let key = TileKey {
            model_fingerprint: 0,
            tensor_id: 0,
            tile_offset: i,
        };
        adapter.get_or_load(key, 1, || Ok(vec![0x42u8; 1000])).unwrap();
    }

    let resident_before = adapter.resident_bytes();
    assert!(resident_before > 0);

    let freed = adapter.evict_to_fit(1000).unwrap();
    assert!(freed > 0);
    assert!(adapter.resident_bytes() <= 1000);
}