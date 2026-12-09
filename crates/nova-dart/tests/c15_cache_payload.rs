//! DART-C15 — typed INT8 cache payload contract, independent of BF16.

#![cfg(feature = "dart-int8-fused-experimental")]

use nova_dart::cache_adapter::{fused_outcomes, ResidualCacheAdapter};
use nova_events::EventStream;
use nova_mem::cache::TileKey;
use nova_budget::ResourceEnvelope;
use nova_mem::{ResidencyLedger, ResidencyPolicy};

fn adapter() -> ResidualCacheAdapter {
    ResidualCacheAdapter::new(
        0x55,
        ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
        EventStream::new("c15-cache"),
    )
}

#[test]
fn bf16_and_int8_payloads_are_independent() {
    let mut cache = adapter();
    cache.set_ceilings(8 * 1024 * 1024, 8 * 1024 * 1024).unwrap();
    cache.set_int8_ceiling(64 * 1024);
    let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: 100 };

    // BF16 payload path is unchanged.
    let (result, bytes) = cache
        .get_or_load_payload(key, 2, || Ok(vec![7u8; 8192]))
        .unwrap();
    assert!(matches!(result, nova_dart::cache_adapter::CacheOpResult::Loaded { .. }));
    assert_eq!(bytes.unwrap().len(), 8192);
    cache.unpin_all();

    // INT8 insert for the same key must not replace/mix with the BF16 entry.
    let inserted = cache
        .insert_int8(key, vec![1u8; 4096], vec![0.5f32; 16], 256)
        .unwrap();
    assert!(!inserted, "duplicate key across payload types must be refused");
    assert!(cache.get_int8(key).is_none());

    // A distinct key accepts a typed INT8 payload and accounts codes+scales.
    let key2 = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: 101 };
    let inserted = cache
        .insert_int8(key2, vec![2u8; 4096], vec![0.25f32; 16], 256)
        .unwrap();
    assert!(inserted);
    // 4096 codes + 16*4 scale bytes = 4160 bytes.
    assert_eq!(cache.int8_resident_bytes(), 4160);
    let payload = cache.get_int8(key2).unwrap();
    assert_eq!(payload.codes.len(), 4096);
    assert_eq!(payload.scales.len(), 16);
    assert_eq!(payload.block, 256);
    assert_eq!(payload.bytes(), 4160);
    cache.unpin_int8(key2);
    assert_eq!(cache.resident_bytes(), 8192, "BF16 payload untouched");
}

#[test]
fn int8_budget_eviction_is_safe() {
    let mut cache = adapter();
    cache.set_int8_ceiling(9000); // only two 4160-byte payloads fit
    for offset in 0..5u64 {
        let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: offset };
        cache.insert_int8(key, vec![3u8; 4096], vec![0.5f32; 16], 256).unwrap();
        cache.unpin_all();
    }
    assert!(cache.int8_resident_bytes() <= 9000);
    assert!(cache.int8_peak_bytes() <= 9000);
    assert_eq!(fused_outcomes().2 >= 5, true);
}

#[test]
fn invalid_int8_payload_is_refused() {
    let mut cache = adapter();
    let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: 1 };
    assert!(cache.insert_int8(key, vec![], vec![0.5], 256).is_err());
    assert!(cache.insert_int8(key, vec![1], vec![0.5], 0).is_err());
    assert!(cache.get_int8(key).is_none());
}
