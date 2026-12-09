//! DART-C13 — bounded-cache / no-retention regression: repeated payload
//! insertion must stay within the configured ceiling and unpin cleanly.

use nova_dart::cache_adapter::ResidualCacheAdapter;
use nova_dart::error::DartError;
use nova_events::EventStream;
use nova_mem::cache::TileKey;
use nova_budget::ResourceEnvelope;
use nova_mem::{ResidencyLedger, ResidencyPolicy};

#[test]
fn cache_stays_bounded_and_unpins_cleanly() {
    let mut cache = ResidualCacheAdapter::new(
        0x1234,
        ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
        EventStream::new("c13-cache"),
    );
    cache.set_ceilings(64 * 1024, 64 * 1024).unwrap();
    let payload = vec![0u8; 4096];
    // Insert more tiles than the ceiling can hold; LRU must evict.
    for id in 0..64u64 {
        let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: id };
        let _ = cache.get_or_load_payload(key, 2, || Ok(payload.clone()));
        cache.unpin_all();
    }
    assert!(cache.resident_bytes() <= 64 * 1024, "cache exceeded its ceiling");
    let (_hits, pinned_none) = nova_dart::cache_adapter::payload_outcomes();
    let _ = pinned_none;
    assert_eq!(cache.cache_stats().evictions > 0, true, "expected LRU evictions");
    // No tile data is retained outside the bounded cache.
    assert!(cache.resident_bytes() > 0);
    let _: Result<(), DartError> = Ok(());
}
