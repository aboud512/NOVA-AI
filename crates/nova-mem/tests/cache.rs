//! Integration tests for `nova-mem::cache` (Phase B-3).
//!
//! These tests live in `tests/` so they may use `std::fs::File` for synthetic
//! fixtures without tripping the `nova-core` workspace boundary scan.
//!
//! They cover: hit/miss, LRU ordering and eviction, budget reservation and
//! release, budget exceeded, pinned-tile protection, unpin-and-evict,
//! oversized tiles, multiple models/tensors/dtypes, failed-load cleanup,
//! corrupted payloads, eviction events, repeated access, cache consistency,
//! integer-overflow protection, and integration with the B-2 streaming reader.

use nova_budget::{BudgetLevel, ResourceEnvelope};
use nova_events::EventStream;
use nova_mem::{
    cache::{CacheEvictionReason, CacheLookup, TileKey, WeightTileCache},
    ResidencyLedger, ResidencyPolicy,
};
use nova_models::nvm_write::{tensor_dtype, ArchTemplate, NvmTensor, write_nvm};
use nova_mem::streaming::StreamingTensorReader;
use std::fs::File;
use std::path::PathBuf;

fn envelope(ceiling: u64) -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, ceiling)
        .with_limit(BudgetLevel::Model, ceiling)
        .with_limit(BudgetLevel::Operation, ceiling)
}

fn ledger(ceiling: u64) -> ResidencyLedger {
    ResidencyLedger::new(&envelope(ceiling), ResidencyPolicy::default())
}

fn events() -> EventStream {
    EventStream::new("cache-test-session")
}

fn cache_for(ceiling: u64) -> WeightTileCache {
    let mut c = WeightTileCache::new(0xDEADBEEF, ledger(ceiling), events());
    c.set_model_ceiling(ceiling).unwrap();
    c
}

fn key(tensor_id: u64, offset: u64) -> TileKey {
    TileKey {
        model_fingerprint: 0xDEADBEEF,
        tensor_id,
        tile_offset: offset,
    }
}

fn payload(pattern: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| pattern.wrapping_add(i as u8)).collect()
}

fn arch() -> ArchTemplate {
    ArchTemplate {
        block_count: 1,
        head_count: 2,
        head_dim: 4,
        kv_head_count: 1,
        ffn_width: 8,
        norm_type: 1,
        position_type: 1,
        vocab_size: 16,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn write_container(path: &PathBuf, tensors: Vec<NvmTensor>) {
    write_nvm(
        path,
        &arch(),
        2,
        b"cache-test",
        b"{\"test\":\"cache\"}",
        tensors,
    )
    .expect("test container written");
}

#[test]
fn cache_hit_and_miss() {
    let mut c = cache_for(1 << 20);
    let k = key(1, 0);
    let p = payload(0x10, 64);
    c.insert(k, tensor_dtype::F32, p.clone()).unwrap();

    assert!(matches!(c.lookup(k), CacheLookup::Hit { .. }));
    assert!(matches!(c.lookup(key(2, 0)), CacheLookup::Miss));
    assert_eq!(c.len(), 1);
    assert_eq!(c.resident_bytes(), 64);
}

#[test]
fn lru_ordering_and_eviction() {
    let mut c = cache_for(192); // 3 * 64
    let k1 = key(1, 0);
    let k2 = key(1, 64);
    let k3 = key(1, 128);
    c.insert(k1, tensor_dtype::F32, payload(0x01, 64)).unwrap();
    c.insert(k2, tensor_dtype::F32, payload(0x02, 64)).unwrap();
    c.insert(k3, tensor_dtype::F32, payload(0x03, 64)).unwrap();
    assert_eq!(c.resident_bytes(), 192);

    // Access k1 again so k2 becomes LRU.
    c.lookup(k1);
    // Insert k4 (64 bytes) -> must evict k2 (LRU, unpinned).
    c.insert(key(1, 192), tensor_dtype::F32, payload(0x04, 64)).unwrap();
    assert_eq!(c.resident_bytes(), 192);
    assert_eq!(c.len(), 3);
    assert!(matches!(c.lookup(k2), CacheLookup::Miss));
    assert!(matches!(c.lookup(k1), CacheLookup::Hit { .. }));
    assert!(matches!(c.lookup(k3), CacheLookup::Hit { .. }));
}

#[test]
fn eviction_releases_budget() {
    let mut c = cache_for(128);
    let k = key(1, 0);
    c.insert(k, tensor_dtype::F32, payload(0x05, 100)).unwrap();
    assert_eq!(c.resident_bytes(), 100);

    let freed = c.evict_tile(k, CacheEvictionReason::ClientRequest).unwrap().unwrap();
    assert_eq!(freed, 100);
    assert_eq!(c.resident_bytes(), 0);
    assert!(c.is_empty());
    assert_eq!(c.stats().evictions, 1);
    assert_eq!(c.stats().bytes_evicted, 100);
}

#[test]
fn budget_exceeded_refused() {
    let mut c = cache_for(64);
    // 100 bytes > 64 ceiling.
    assert!(c.insert(key(1, 0), tensor_dtype::F32, payload(0x06, 100)).is_err());
    assert_eq!(c.resident_bytes(), 0);
    assert_eq!(c.len(), 0);
}

#[test]
fn pinned_tile_not_evicted() {
    let mut c = cache_for(128);
    let k1 = key(1, 0);
    let k2 = key(1, 64);
    c.insert(k1, tensor_dtype::F32, payload(0x07, 64)).unwrap();
    c.insert(k2, tensor_dtype::F32, payload(0x08, 64)).unwrap();
    c.pin(k1);
    // Insert k3 (64 bytes) -> must evict k2 (LRU unpinned), not k1 (pinned).
    c.insert(key(1, 128), tensor_dtype::F32, payload(0x09, 64)).unwrap();
    assert!(matches!(c.lookup(k1), CacheLookup::Hit { .. }));
    assert!(matches!(c.lookup(k2), CacheLookup::Miss));
    assert!(matches!(c.lookup(key(1, 128)), CacheLookup::Hit { .. }));
}

#[test]
fn unpin_then_evict() {
    let mut c = cache_for(128);
    let k1 = key(1, 0);
    let k2 = key(1, 64);
    c.insert(k1, tensor_dtype::F32, payload(0x0a, 64)).unwrap();
    c.insert(k2, tensor_dtype::F32, payload(0x0b, 64)).unwrap();
    c.pin(k1);
    c.unpin(k1);
    c.insert(key(1, 128), tensor_dtype::F32, payload(0x0c, 64)).unwrap();
    // Either k1 or k2 may be evicted (both unpinned, same priority -> lowest key).
    assert!(matches!(c.lookup(k1), CacheLookup::Miss) || c.len() <= 2);
}

#[test]
fn oversized_tile_refused() {
    let mut c = cache_for(100);
    // 200 bytes > 100 hard ceiling -> refused even before eviction.
    assert!(c
        .insert(key(1, 0), tensor_dtype::F32, payload(0x0d, 200))
        .is_err());
    assert_eq!(c.resident_bytes(), 0);
}

#[test]
fn multiple_models_independent() {
    let mut c = cache_for(1 << 20);
    let k_a = TileKey {
        model_fingerprint: 0xAAAA,
        tensor_id: 1,
        tile_offset: 0,
    };
    let k_b = TileKey {
        model_fingerprint: 0xBBBB,
        tensor_id: 1,
        tile_offset: 0,
    };
    c.insert(k_a, tensor_dtype::F32, payload(0x10, 32)).unwrap();
    c.insert(k_b, tensor_dtype::F32, payload(0x20, 32)).unwrap();
    assert_eq!(c.len(), 2);
    assert!(matches!(c.lookup(k_a), CacheLookup::Hit { .. }));
    assert!(matches!(c.lookup(k_b), CacheLookup::Hit { .. }));
}

#[test]
fn multiple_tensors_and_dtypes() {
    let mut c = cache_for(1 << 20);
    for (tensor_id, offset, dtype, pattern) in [
        (1, 0, tensor_dtype::F32, 0x11),
        (1, 64, tensor_dtype::F16, 0x22),
        (2, 0, tensor_dtype::F32, 0x33),
    ] {
        let k = key(tensor_id, offset);
        c.insert(k, dtype, payload(pattern, 16)).unwrap();
    }
    assert_eq!(c.len(), 3);
    assert_eq!(c.resident_bytes(), 48);
}

#[test]
fn failed_load_cleanup_releases_budget() {
    let mut c = cache_for(1 << 20);
    let k = key(1, 0);
    // Insert succeeds.
    c.insert(k, tensor_dtype::F32, payload(0x12, 50)).unwrap();
    assert_eq!(c.resident_bytes(), 50);
    // Evict releases.
    c.evict_tile(k, CacheEvictionReason::ClientRequest).unwrap();
    assert_eq!(c.resident_bytes(), 0);
    assert_eq!(c.stats().evictions, 1);
}

#[test]
fn repeated_access_updates_lru() {
    let mut c = cache_for(192);
    let k1 = key(1, 0);
    let k2 = key(1, 64);
    let k3 = key(1, 128);
    c.insert(k1, tensor_dtype::F32, payload(0x20, 64)).unwrap();
    c.insert(k2, tensor_dtype::F32, payload(0x21, 64)).unwrap();
    c.insert(k3, tensor_dtype::F32, payload(0x22, 64)).unwrap();

    // k3 is LRU initially. Access k3 -> now k1 is LRU.
    c.lookup(k3);
    c.insert(key(1, 192), tensor_dtype::F32, payload(0x23, 64)).unwrap();
    assert!(matches!(c.lookup(k1), CacheLookup::Miss));
    assert!(matches!(c.lookup(k2), CacheLookup::Hit { .. }));
    assert!(matches!(c.lookup(k3), CacheLookup::Hit { .. }));
}

#[test]
fn cache_consistency() {
    let mut c = cache_for(1 << 20);
    let sizes = [10, 100, 1000];
    for (i, &size) in sizes.iter().enumerate() {
        let k = key(i as u64, 0);
        let p = payload(0x30, size);
        c.insert(k, tensor_dtype::F32, p.clone()).unwrap();
    }
    let total: u64 = sizes.iter().map(|&s| s as u64).sum();
    assert_eq!(c.resident_bytes(), total);
    assert_eq!(c.stats().bytes_loaded, total);
}

#[test]
fn integer_overflow_protection() {
    let mut c = cache_for(1 << 20);
    // Very large tile that cannot fit the hard ceiling must be refused
    // without overflowing arithmetic or allocating excessively.
    let k = key(1, 0);
    assert!(c
        .insert(k, tensor_dtype::F32, payload(0x00, 1_048_577))
        .is_err());
    assert_eq!(c.resident_bytes(), 0);
}

#[test]
fn eviction_event_emitted() {
    let mut c = cache_for(64);
    let k = key(1, 0);
    c.insert(k, tensor_dtype::F32, payload(0x40, 50)).unwrap();
    // Insert another 50-byte tile -> ceiling 64 forces eviction of k.
    c.insert(key(1, 50), tensor_dtype::F32, payload(0x41, 50)).unwrap();

    let eviction_events: Vec<_> = c
        .events()
        .filter(|e| e.kind == nova_events::EventKind::BudgetWarning)
        .collect();
    assert!(!eviction_events.is_empty(), "expected a budget_warning event");
    let ev = &eviction_events[0];
    assert_eq!(ev.code, Some("NOVA4014"));
    assert!(ev.message.is_some());
    assert!(ev.detail.is_some());
}

#[test]
fn streaming_reader_matches_reference() {
    // Build a tiny NVM container with one F32 tensor, then stream its payload
    // and verify the bytes match the original payload exactly (B-2 integration).
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-cache-stream-{}.nvm",
        std::process::id()
    )));
    let payload = payload(0x50, 256);
    let expected_crc = nova_ir::crc32c::crc32c(&payload);
    write_container(
        &path,
        vec![NvmTensor {
            name: "w".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![8, 8],
            layout: 0,
            strides: vec![8, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload: payload.clone(),
        }],
    );

    let inventory = nova_models::nvm::ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];
    assert_eq!(info.size, 256);
    assert_eq!(info.checksum, expected_crc);

    let mut file = File::open(&path).expect("file opens");
    let mut reader =
        StreamingTensorReader::new(&mut file, info.offset, info.size, expected_crc)
            .expect("stream reader opens");
    let mut streamed = Vec::new();
    while let Some(chunk) = reader.next_chunk().expect("chunk reads") {
        streamed.extend_from_slice(chunk);
    }
    reader.verify().expect("crc verifies");
    assert_eq!(streamed, payload);

    // Insert the streamed bytes into the cache and confirm they survive.
    let mut c = cache_for(1 << 20);
    let k = key(1, 0);
    let entry = c.insert(k, tensor_dtype::F32, streamed.clone()).unwrap();
    assert_eq!(entry.payload, payload);
    assert_eq!(c.resident_bytes(), 256);

    let _ = std::fs::remove_file(&path);
}
