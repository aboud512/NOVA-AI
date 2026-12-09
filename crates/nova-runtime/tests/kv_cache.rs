//! Tests for the paged KV cache (`MEMORY_ENGINE_SPEC.md` §6).

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ResourceEnvelope};
use nova_errors;
use nova_runtime::kv_cache::{
    EXCESSIVE_EVICTION, KvCache, KvCacheConfig, KVQuant, KVDtype, PageId,
};

const KIB: u64 = 1024;

fn session_usage() -> BudgetPath {
    BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
}

fn operation_usage() -> BudgetPath {
    BudgetPath::of([
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation,
    ])
}

fn ledger_with(session_limit: u64, op_limit: Option<u64>) -> (Ledger, BudgetPath) {
    let mut envelope = ResourceEnvelope::new();
    envelope = envelope.with_limit(BudgetLevel::Session, session_limit);
    if let Some(op) = op_limit {
        envelope = envelope.with_limit(BudgetLevel::Operation, op);
    }
    let usage = if op_limit.is_some() {
        operation_usage()
    } else {
        session_usage()
    };
    (Ledger::with_envelope(&envelope), usage)
}

fn small_config() -> KvCacheConfig {
    KvCacheConfig {
        page_tokens: 4,
        layers: 1,
        heads: 2,
        head_dim: 4,
        dtype: KVDtype::F16,
        kv_quant: KVQuant::None,
    }
}

#[test]
fn page_table_build_and_destroy_releases_all_bytes() {
    let config = small_config();
    let page_bytes = config.page_bytes();
    let (mut ledger, usage) = ledger_with(16 * KIB * KIB, None);
    let mut cache = KvCache::new(config.clone(), &usage, &mut ledger).unwrap();

    cache.attach_sequence(1, 4).unwrap();
    assert_eq!(cache.resident_bytes(), 4 * page_bytes);
    assert_eq!(cache.sequence_pages(1).unwrap().len(), 4);

    cache.release_sequence(1).unwrap();
    // Pages are unreferenced now but still resident until evicted.
    assert_eq!(cache.resident_bytes(), 4 * page_bytes);
    for _ in 0..4 {
        cache.evict_lru().unwrap();
    }
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(cache.evictions(), 4);
    drop(cache);
    assert_eq!(ledger.outstanding_reservations(), 0);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
}

#[test]
fn zero_page_tokens_config_is_rejected() {
    let mut config = small_config();
    config.page_tokens = 0;
    let (mut ledger, usage) = ledger_with(16 * KIB * KIB, None);
    let err = KvCache::new(config, &usage, &mut ledger).unwrap_err();
    assert_eq!(err.code, "NOVA4001");
}

#[test]
fn oversized_request_is_refused_before_allocation() {
    let config = small_config();
    let page_bytes = config.page_bytes();
    let (mut ledger, usage) = ledger_with(page_bytes * 2, None); // only 2 pages fit
    let mut cache = KvCache::new(config.clone(), &usage, &mut ledger).unwrap();

    // Asking for 4 pages when only 2 fit: refused, nothing allocated.
    let err = cache.attach_sequence(1, 4).unwrap_err();
    assert!(err.code == "NOVA4001" || err.code == "NOVA4021");
    assert_eq!(cache.resident_bytes(), 0);
    assert!(cache.sequence_pages(1).is_none());
}

#[test]
fn prefix_hit_shares_pages_miss_does_not() {
    let config = small_config();
    let page_bytes = config.page_bytes();
    let (mut ledger, usage) = ledger_with(16 * KIB * KIB, None);
    let mut cache = KvCache::new(config.clone(), &usage, &mut ledger).unwrap();

    let tokens: Vec<u64> = vec![1, 2, 3, 4];
    let key = KvCache::prefix_key("model-a", &tokens, KVQuant::None, 4);

    // Miss: seq1 allocates and establishes the prefix.
    cache.use_prefix(1, key, 2).unwrap();
    let bytes_after_miss = cache.resident_bytes();
    assert_eq!(bytes_after_miss, 2 * page_bytes);
    assert!(cache.prefix_pages(key).is_some());

    // Hit: seq2 shares the same physical pages, no new bytes charged.
    cache.use_prefix(2, key, 2).unwrap();
    assert_eq!(cache.resident_bytes(), bytes_after_miss);
    assert_eq!(cache.sequence_pages(2).unwrap().len(), 2);
}

#[test]
fn prefix_key_differs_by_model() {
    let tokens: Vec<u64> = vec![1, 2, 3];
    let key_a = KvCache::prefix_key("model-a", &tokens, KVQuant::None, 4);
    let key_b = KvCache::prefix_key("model-b", &tokens, KVQuant::None, 4);
    assert_ne!(key_a, key_b, "different models must not share a prefix hash");
}

#[test]
fn prefix_key_differs_by_quant() {
    let tokens: Vec<u64> = vec![1, 2, 3];
    let key_none = KvCache::prefix_key("model-a", &tokens, KVQuant::None, 4);
    let key_int8 = KvCache::prefix_key("model-a", &tokens, KVQuant::Int8Sym, 4);
    assert_ne!(key_none, key_int8);
}

#[test]
fn copy_on_write_duplicates_a_shared_page() {
    let config = small_config();
    let page_bytes = config.page_bytes();
    let (mut ledger, usage) = ledger_with(16 * KIB * KIB, None);
    let mut cache = KvCache::new(config.clone(), &usage, &mut ledger).unwrap();

    let tokens: Vec<u64> = vec![1, 2, 3, 4];
    let key = KvCache::prefix_key("model-a", &tokens, KVQuant::None, 4);
    // Establish a shared prefix page; both sequences reference it.
    cache.use_prefix(1, key, 1).unwrap();
    cache.use_prefix(2, key, 1).unwrap();
    let shared_bytes = cache.resident_bytes();
    assert_eq!(shared_bytes, 1 * page_bytes);

    // Seq2 copy-on-writes its page: a private copy is allocated.
    let new_page = cache.copy_on_write(2, 0).unwrap();
    assert_ne!(new_page, PageId(0));
    // The shared page is still resident (seq1 references it) plus the copy.
    assert_eq!(cache.resident_bytes(), shared_bytes + page_bytes);

    // Uniquely owned pages are not copied.
    cache.attach_sequence(3, 1).unwrap();
    let before = cache.resident_bytes();
    let seq3_page = cache.sequence_pages(3).unwrap()[0].page;
    let same = cache.copy_on_write(3, 0).unwrap();
    assert_eq!(same, seq3_page);
    assert_eq!(cache.resident_bytes(), before);
}

#[test]
fn lru_eviction_releases_bytes() {
    let config = small_config();
    let page_bytes = config.page_bytes();
    let (mut ledger, usage) = ledger_with(page_bytes * 3, None);
    let mut cache = KvCache::new(config.clone(), &usage, &mut ledger).unwrap();

    cache.attach_sequence(1, 2).unwrap();
    cache.attach_sequence(2, 1).unwrap();
    assert_eq!(cache.resident_bytes(), 3 * page_bytes);

    // Release seq1: its two pages become unreferenced but remain resident.
    cache.release_sequence(1).unwrap();
    assert_eq!(cache.resident_bytes(), 3 * page_bytes);

    // Evict one page: resident bytes drop by one page.
    cache.evict_lru().unwrap();
    assert_eq!(cache.evictions(), 1);
    assert_eq!(cache.resident_bytes(), 2 * page_bytes);

    drop(cache);
    assert_eq!(ledger.outstanding_reservations(), 0);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
}

#[test]
fn int8_sym_and_int4_change_bytes_charged() {
    let base = KvCacheConfig {
        page_tokens: 32,
        layers: 1,
        heads: 4,
        head_dim: 64,
        dtype: KVDtype::F16,
        kv_quant: KVQuant::None,
    };
    let int8 = KvCacheConfig {
        kv_quant: KVQuant::Int8Sym,
        ..base.clone()
    };
    let int4 = KvCacheConfig {
        kv_quant: KVQuant::Int4,
        ..base
    };

    // int8_sym stores 1 byte per element + per-head scales; int4 stores 4 bits.
    assert!(int8.page_bytes() < base.page_bytes());
    assert!(int4.page_bytes() < int8.page_bytes());
}

#[test]
fn nova4014_is_registered() {
    let entry = nova_errors::lookup(EXCESSIVE_EVICTION).expect("NOVA4014 is registered");
    assert_eq!(entry.code, EXCESSIVE_EVICTION);
}
