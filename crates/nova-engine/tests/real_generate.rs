//! P6-A4 test suite — real-path generation over the paged KV cache
//! (Addendum to Phase 6, 2026-11-14).
//!
//! Containers are built from the §4-shaped random fixture (architecture id
//! `2`, seed 20260813) in-memory; nothing is committed. The weights are
//! random — every assertion here is about the path, not about any capability.
//!
//! `kv_pages_allocated_and_charged` asserts `pages × 4096`: the mandated
//! `KvCacheConfig` (F32, `layers=4`, `heads=2`, `head_dim=16`,
//! `page_tokens=4`) computes `page_bytes() == 4096` in `nova-runtime`
//! (2 (K+V) × 4 layers × 2 kv heads × 16 dims × 4 B × 4 tokens). The
//! order text's «512 bytes per position / 2 KiB per page / × 2048» is
//! arithmetically inconsistent with that config; the config is
//! authoritative, and the correction is recorded in `PHASE6_REPORT.md` §18.

use nova_engine::{
    RealModel, generate_real, generate_real_with_budget, generate_real_with_trace, SamplingConfig,
};
use nova_models::fixture::build_real_model;
use nova_runtime::kv_cache::{KVDtype, KVQuant, KvCacheConfig};

// The §4-small vocabulary is 262 (id 2); the engine no longer exports dimension constants.
const REAL_VOCAB: usize = 262;

/// The reference seed of the §4-shaped fixture.
const REAL_SEED: u64 = 20260813;
/// Bytes per KV page under the mandated config (4 KiB).
const PAGE_BYTES: u64 = 4096;
/// Elements per token: 2 (K+V) × 4 layers × 2 kv heads × 16 dims.
const ELEMS_PER_TOKEN: usize = 2 * 4 * 2 * 16;

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

fn load_model() -> RealModel {
    RealModel::from_bytes(&build_real_model(REAL_SEED)).expect("the §4-shaped fixture loads")
}

fn kv_page_bytes() -> u64 {
    KvCacheConfig {
        page_tokens: 4,
        layers: 4,
        heads: 2,
        head_dim: 16,
        dtype: KVDtype::F32,
        kv_quant: KVQuant::None,
    }
    .page_bytes()
}

#[test]
fn real_generate_greedy_twice_identical() {
    let model = load_model();
    let a = generate_real(&model, &[7, 11, 3], &GREEDY, 20260813, 3, None).expect("greedy run 1");
    let b = generate_real(&model, &[7, 11, 3], &GREEDY, 20260813, 3, None).expect("greedy run 2");
    assert_eq!(a.tokens, b.tokens, "greedily sampled tokens must be identical across runs");
    // First call: private pages (nothing to restore). Second call: the same
    // prompt restores from the registry (pages shared), and the decode
    // writes copy-on-write the restored pages — so the page counts differ
    // by design; token identity is the claim.
    assert_eq!(a.pages_shared, 0);
    assert!(b.pages_shared > 0);
    assert_eq!(a.resident_bytes_final, 0);
    assert_eq!(b.resident_bytes_final, 0);
}

#[test]
fn prefill_logits_match_full_forward_bitwise() {
    let model = load_model();
    let prompt = [3, 1, 4, 1, 5];
    let (report, trace) = generate_real_with_trace(&model, &prompt, &GREEDY, 7, 1, None)
        .expect("the traced generation runs");
    assert_eq!(report.prefill_positions, prompt.len() as u64);
    let forward_logits = model.forward(&prompt).expect("the one-shot forward runs");
    let rows = prompt.len();
    assert_eq!(trace.len(), rows * REAL_VOCAB);
    for row in 0..rows {
        let start = row * REAL_VOCAB;
        let end = start + REAL_VOCAB;
        assert_eq!(
            &trace[start..end],
            &forward_logits[start..end],
            "bitwise mismatch at prefill position {row}"
        );
    }
}

#[test]
fn incremental_decode_matches_one_shot_bitwise() {
    let model = load_model();
    let prompt = [2, 7];
    let (report, trace) = generate_real_with_trace(&model, &prompt, &GREEDY, 9, 3, None)
        .expect("the traced generation runs");
    let tokens = &report.tokens;
    // trace covers positions 0..=(prompt + max_new - 2): the emitted prefix.
    let prefix_len = trace.len() / REAL_VOCAB;
    assert_eq!(prefix_len, prompt.len() + 3 - 1);
    let forward_logits = model.forward(&tokens[..prefix_len]).expect("the one-shot forward runs");
    for row in 0..prefix_len {
        let start = row * REAL_VOCAB;
        let end = start + REAL_VOCAB;
        assert_eq!(
            &trace[start..end],
            &forward_logits[start..end],
            "bitwise mismatch at position {row}"
        );
    }
}

#[test]
fn incremental_and_forward_agree_on_every_step() {
    let model = load_model();
    for len in 1..=4usize {
        let prefix = &[1, 5, 9, 13][..len];
        let forward_logits = model.forward(prefix).expect("the forward pass runs");
        let (_, trace) = generate_real_with_trace(&model, prefix, &GREEDY, 11, 1, None)
            .expect("the traced generation runs");
        assert_eq!(trace.len(), len * REAL_VOCAB);
        assert_eq!(
            trace, forward_logits,
            "incremental and one-shot must agree bitwise for the prefix {prefix:?}"
        );
    }
}

#[test]
fn kv_pages_allocated_and_charged() {
    let model = load_model();
    assert_eq!(kv_page_bytes(), PAGE_BYTES, "the mandated config must compute 4096 B per page");
    assert_eq!(ELEMS_PER_TOKEN, 256, "256 f32 per position = 1024 B");
    let report = generate_real(&model, &[5, 7, 9], &GREEDY, 1, 2, None).expect("the generation runs");
    // prompt 3 + (max_new - 1) 1 = 4 positions → exactly one 4-token page.
    let expected_pages = 1u64;
    assert_eq!((3u64 + 2 - 1).div_ceil(4), expected_pages);
    assert_eq!(report.pages_allocated, expected_pages);
    assert_eq!(report.resident_bytes_peak, expected_pages * PAGE_BYTES);
    assert_eq!(report.resident_bytes_final, 0);
}

#[test]
fn budget_exhaustion_refuses_before_allocation() {
    let model = load_model();
    match generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, 1, None) {
        Ok(_) => panic!("a 1-byte budget was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    match generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, PAGE_BYTES - 1, None) {
        Ok(_) => panic!("{} bytes was accepted", PAGE_BYTES - 1),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    let exact = generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, PAGE_BYTES, None)
        .expect("an exact budget must succeed after the refusals");
    assert_eq!(exact.pages_allocated, 1);
    assert_eq!(exact.resident_bytes_final, 0);
}

#[test]
fn shared_prefix_reuses_pages() {
    let model = load_model();
    let first = generate_real(&model, &[5, 7, 9], &GREEDY, 1, 2, None).expect("the first generation runs");
    assert_eq!(first.pages_shared, 0, "the first generation has no prefix to restore");
    assert_eq!(first.resident_bytes_final, 0);

    let second = generate_real(&model, &[5, 7, 9], &GREEDY, 1, 2, None).expect("the second generation runs");
    assert!(
        second.pages_shared > 0,
        "the second generation must restore at least one page from the registry"
    );
    assert_eq!(second.pages_shared, 1);
    // use_prefix allocates the plan (1 page); the decode position then
    // copy-on-writes the restored shared page (+1 private page).
    assert_eq!(second.pages_allocated, 2);
    assert_eq!(second.resident_bytes_final, 0);
}

#[test]
fn prompt_empty_refused_with_nova2002() {
    let model = load_model();
    let error = generate_real(&model, &[], &GREEDY, 1, 1, None).expect_err("empty prompt must be refused");
    assert_eq!(error.code, "NOVA2002");
}

#[test]
fn out_of_range_token_id_refused_with_nova2104() {
    let model = load_model();
    for ids in [&[262u32][..], &[263][..], &[u32::MAX][..], &[1, 262][..]] {
        let error = generate_real(&model, ids, &GREEDY, 1, 1, None)
            .expect_err("an out-of-range id must be refused");
        assert_eq!(error.code, "NOVA2104", "ids {ids:?} must be refused with NOVA2104");
    }
}

#[test]
fn max_new_tokens_zero_refused_with_nova2002() {
    let model = load_model();
    let error = generate_real(&model, &[7], &GREEDY, 1, 0, None).expect_err("max_new_tokens == 0 must be refused");
    assert_eq!(error.code, "NOVA2002");
}

#[test]
fn teardown_empties_the_ledger() {
    let model = load_model();
    match generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, 1, None) {
        Ok(_) => panic!("a 1-byte budget was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    // After the refusal nothing leaked: an exact-budget call succeeds,
    // which requires the ledger to start at zero.
    let exact = generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, PAGE_BYTES, None)
        .expect("the exact-budget call must succeed after the refusal");
    assert_eq!(exact.resident_bytes_final, 0, "the internal teardown must empty the ledger");
    assert_eq!(exact.pages_allocated, 1);
}

#[test]
fn generation_is_deterministic_across_fixture_rebuilds() {
    let a_bytes = build_real_model(REAL_SEED);
    let b_bytes = build_real_model(REAL_SEED);
    assert_eq!(a_bytes, b_bytes, "same seed must produce byte-identical containers");
    let a = RealModel::from_bytes(&a_bytes).expect("the rebuilt container loads");
    let b = RealModel::from_bytes(&b_bytes).expect("the rebuilt container loads");
    let ra = generate_real(&a, &[1, 5, 9, 13], &GREEDY, 2026, 3, None).expect("the first rebuilt model runs");
    let rb = generate_real(&b, &[1, 5, 9, 13], &GREEDY, 2026, 3, None).expect("the second rebuilt model runs");
    assert_eq!(ra.tokens, rb.tokens, "identical containers must produce identical token streams");
    assert_eq!(ra.pages_allocated, rb.pages_allocated);
    assert_eq!(ra.resident_bytes_final, 0);
    assert_eq!(rb.resident_bytes_final, 0);
}
