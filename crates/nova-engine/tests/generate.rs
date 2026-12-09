//! P6-W5.1 test suite — the prefill/decode path over the synthetic model
//! with the paged KV cache.
//!
//! P6-W5.1 (lead ruling 2026-11-14, «توحيد العقد»): V := q, and the unified
//! contract makes `generate()` the same function as `forward()` bit for
//! bit — Δmax is exactly 0.0 for every position and every length 1..=8
//! (`forward_and_generate_are_one_function_bitwise`). The P6-W5 causal
//! reference is deleted; nothing is compared against anything but the
//! shipped `forward()`.
//!
//! Containers are built by the synthetic fixture; nothing is committed.

use nova_engine::{generate, generate_with_budget, generate_with_trace, SamplingConfig, SyntheticModel};
use nova_models::fixture::{build_synthetic_model, TINY_SEED};

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

fn fixture_model() -> SyntheticModel {
    let bytes = build_synthetic_model(TINY_SEED);
    SyntheticModel::from_bytes(&bytes).expect("the synthetic fixture loads")
}

#[test]
fn generate_greedy_twice_identical() {
    let model = fixture_model();
    let prompt = [5u32, 7, 9, 11, 13, 7, 3, 1];
    let first = generate(&model, &prompt, &GREEDY, 20260813, 4).expect("first generation succeeds");
    let second = generate(&model, &prompt, &GREEDY, 20260813, 4).expect("second generation succeeds");
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.tokens.len(), prompt.len() + 4);
}

#[test]
fn prefill_logits_match_full_forward_bitwise() {
    // P6-W5.1 (lead ruling 2026-11-14): V := q — the unified contract makes
    // generate() and forward() the same function bit for bit. The former
    // ~4.19 delta was the contract difference (a = p · q vs V = h), measured
    // at 2026-11-14 before the ruling; it is gone by construction, not by
    // tolerance.
    let model = fixture_model();
    let (report, trace) = generate_with_trace(&model, &[5], &GREEDY, 1, 1).expect("trace succeeds");
    assert_eq!(report.tokens[0], 5);
    assert_eq!(trace.len(), 64, "one processed position");
    let full = model.forward(&[5]).expect("forward succeeds");
    assert_eq!(trace, full, "prefill must match forward() bitwise");
    // And the full prompt — every position, bitwise.
    let ids = [5u32, 7, 9];
    let (_report, trace) = generate_with_trace(&model, &ids, &GREEDY, 1, 1).expect("trace succeeds");
    let full = model.forward(&ids).expect("forward succeeds");
    assert_eq!(trace, full, "prefill of a full prompt must match forward() bitwise");
}

#[test]
fn incremental_decode_matches_one_shot_bitwise() {
    let model = fixture_model();
    let prompt = [5u32, 7, 9];
    let (report, trace) = generate_with_trace(&model, &prompt, &GREEDY, 20260813, 3).expect("trace succeeds");
    // Processed positions: 3 prompt + 2 decode steps = 5 rows of 64.
    assert_eq!(trace.len(), 5 * 64);
    // The full forward over the processed sequence must agree bitwise on
    // every one of those rows.
    let ids = &report.tokens[..5];
    let reference = model.forward(ids).expect("full forward succeeds");
    assert_eq!(trace, reference[..5 * 64], "incremental path must match forward() bitwise, row by row");
}

#[test]
fn kv_pages_are_allocated_and_charged() {
    let model = fixture_model();
    // Case 1: 3 prompt + 1 generated = 4 positions = exactly 1 page.
    let report = generate(&model, &[5, 7, 9], &GREEDY, 1, 2).expect("generation succeeds");
    assert_eq!(report.prefill_positions, 3);
    assert_eq!(report.decode_steps, 1);
    assert_eq!(report.pages_allocated, 1, "ceil(4/4) = 1 page");
    assert_eq!(report.resident_bytes_peak, 1024);
    assert_eq!(report.evictions, 0);
    assert_eq!(report.resident_bytes_final, 0);

    // Case 2: 5 prompt + 2 generated = 7 positions = 2 pages.
    let report = generate(&model, &[5, 7, 9, 11, 13], &GREEDY, 1, 3).expect("generation succeeds");
    assert_eq!(report.pages_allocated, 2, "ceil(7/4) = 2 pages");
    assert_eq!(report.resident_bytes_peak, 2048);
    assert_eq!(report.evictions, 0);
    assert_eq!(report.resident_bytes_final, 0);
}

#[test]
fn shared_prefix_reuses_pages() {
    let model = fixture_model();
    let prompt = [5u32, 7, 9, 11, 13, 7, 3, 1]; // 8 tokens = 2 full pages
    let first = generate(&model, &prompt, &GREEDY, 20260813, 2).expect("first generation succeeds");
    assert_eq!(first.pages_shared, 0, "the first generation has nothing to share");

    let second = generate(&model, &prompt, &GREEDY, 20260813, 2).expect("second generation succeeds");
    assert_eq!(second.pages_shared, 2, "both full pages must be restored from the prefix registry");
    assert!(second.pages_allocated >= 3, "two restored pages plus decode allocations");
    assert_eq!(first.tokens, second.tokens, "identical prompt + seed must produce identical tokens");
    assert_eq!(second.resident_bytes_final, 0);
}

#[test]
fn budget_exhaustion_refuses_before_allocation() {
    let model = fixture_model();
    // One byte of budget: the pre-flight refusal fires before any page exists.
    match generate_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, 1) {
        Ok(_) => panic!("a 1-byte budget was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    // After the refusal nothing leaked: a subsequent full call with an
    // exact budget succeeds.
    let exact = generate_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, 1024)
        .expect("an exact-budget generation succeeds after the refusal");
    assert_eq!(exact.tokens.len(), 5);
    assert_eq!(exact.pages_allocated, 1);
    // And one byte less is refused again.
    match generate_with_budget(&model, &[5, 7, 9], &GREEDY, 1, 2, 1023) {
        Ok(_) => panic!("1023 bytes was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    // The counters are all-or-nothing at refusal: no page was allocated.
    assert_eq!(exact.resident_bytes_final, 0);
}

#[test]
fn prompt_empty_refused() {
    let model = fixture_model();
    match generate(&model, &[], &GREEDY, 1, 1) {
        Ok(_) => panic!("empty prompt was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
    }
}

#[test]
fn prompt_out_of_vocab_refused() {
    let model = fixture_model();
    match generate(&model, &[5, 999], &GREEDY, 1, 1) {
        Ok(_) => panic!("out-of-vocab id was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
    }
}

#[test]
fn max_new_tokens_zero_refused() {
    let model = fixture_model();
    match generate(&model, &[5], &GREEDY, 1, 0) {
        Ok(_) => panic!("max_new_tokens == 0 was accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
    }
}

#[test]
fn teardown_empties_the_ledger() {
    // The registry persists K/V pages on the model instance. Call 1
    // populates it (private attach, no sharing); call 2 restores both
    // pages from it — and needs one copy-on-write page to extend the
    // restored tail page, so it asks for 3072 bytes, not 2048.
    let model = fixture_model();
    let first = generate_with_budget(&model, &[5, 7, 9, 11, 13], &GREEDY, 20260813, 3, 2048)
        .expect("the first generation succeeds (attach, private pages)");
    assert_eq!(first.pages_shared, 0);
    assert_eq!(first.pages_allocated, 2);
    assert_eq!(first.resident_bytes_final, 0);

    // Call 2 restores the two prompt pages from the registry. It needs one
    // more page (copy-on-write of the extended tail), so a 2048-byte budget
    // is correctly refused; 3072 bytes succeeds — and it only can, because
    // call 1 released every reservation in its ledger.
    match generate_with_budget(&model, &[5, 7, 9, 11, 13], &GREEDY, 20260813, 3, 2048) {
        Ok(_) => panic!("a 2048-byte budget was accepted for a COW-extending restore"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA4001"),
    }
    let second = generate_with_budget(&model, &[5, 7, 9, 11, 13], &GREEDY, 20260813, 3, 3072)
        .expect("the second (restore) generation succeeds — the ledger was fully released");
    assert_eq!(second.pages_shared, 2);
    assert_eq!(second.pages_allocated, 3, "2 restored prefix pages + 1 copy-on-write");
    assert_eq!(second.resident_bytes_final, 0);
    assert_eq!(first.tokens, second.tokens, "same seed, same fixture, same bytes → same tokens");
}

#[test]
fn incremental_and_one_shot_agree_on_every_step() {
    let model = fixture_model();
    let base = [5u32, 7, 9, 11, 13, 7, 3, 1];
    for length in 1..=8usize {
        let ids = &base[..length];
        let (_report, trace) = generate_with_trace(&model, ids, &GREEDY, 20260813, 1)
            .expect("trace succeeds");
        assert_eq!(trace.len(), length * 64, "length {length}: row count");
        let reference = model.forward(ids).expect("full forward succeeds");
        assert_eq!(
            trace, reference,
            "length {length}: every position's logits must match the full forward bitwise"
        );
    }
}

#[test]
fn forward_and_generate_are_one_function_bitwise() {
    // P6-W5.1: one projection, one span, one function. Every position,
    // every length 1..=8, exactly zero difference.
    let model = fixture_model();
    let base = [5u32, 7, 9, 11, 13, 7, 3, 1];
    for length in 1..=8usize {
        let ids = &base[..length];
        let (_report, trace) = generate_with_trace(&model, ids, &GREEDY, 20260813, 1)
            .expect("trace succeeds");
        let full = model.forward(ids).expect("forward succeeds");
        assert_eq!(trace.len(), full.len(), "length {length}: same shape");
        let mut max_delta = 0.0f32;
        for (a, b) in trace.iter().zip(full.iter()) {
            max_delta = max_delta.max((a - b).abs());
        }
        assert_eq!(max_delta, 0.0, "length {length}: Δmax must be exactly 0.0, got {max_delta}");
        assert_eq!(trace, full, "length {length}: bitwise equality required");
    }
}

#[test]
fn shared_pages_still_copy_on_write() {
    // The restore path still shares restored pages (refcount >= 2), so the
    // decode tail page is copy-on-written before its first divergence.
    // Prompt of 6 tokens (not page-aligned): page 1 covers positions
    // 4,5 + the first decode position and must diverge.
    let model = fixture_model();
    let prompt = [5u32, 7, 9, 11, 13, 7]; // 6 tokens, page 1 partial
    let first = generate(&model, &prompt, &GREEDY, 20260813, 2).expect("first generation succeeds");
    assert_eq!(first.pages_shared, 0);
    assert_eq!(first.pages_allocated, 2, "ceil(7/4) = 2 pages");

    let second = generate(&model, &prompt, &GREEDY, 20260813, 2).expect("second generation succeeds");
    assert_eq!(second.pages_shared, 2, "both prompt pages must be restored");
    assert_eq!(
        second.pages_allocated,
        3,
        "2 restored prompt pages + 1 copy-on-write of the diverging tail page"
    );
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(second.resident_bytes_final, 0);
}
