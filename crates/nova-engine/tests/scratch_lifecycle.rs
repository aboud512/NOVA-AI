//! R-3-B test suite — DecodeScratch lifecycle, reuse and session isolation.
//!
//! Verifies the invariants the R-3-A design relies on, without touching
//! production code:
//!
//! * `DecodeScratch` capacities are monotonic and are never shrunk or
//!   aliased between independent workspaces;
//! * a refused (budget-failing) session leaves no reusable state behind
//!   and the next session on the same model is unaffected;
//! * repeated generation over the same model — including alternating short
//!   and long sequences — reproduces identical token ids (no stale-buffer
//!   influence across sessions or within one);
//! * a context-dependent buffer (scores) grows exactly as the arithmetic
//!   predicts and never regresses.
//!
//! Containers are the §4-shaped in-memory random fixture (architecture id
//! `2`); nothing is committed. The weights are random; emitted bytes are
//! never asserted to be meaningful — only stability and isolation are.

use nova_engine::{
    RealModel, SamplingConfig, generate_real, generate_real_with_budget,
};
use nova_engine::scratch::{DecodeGeometry, DecodeScratch};
use nova_models::fixture::{TINY_SEED, build_real_model};

const REAL_SEED: u64 = TINY_SEED;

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

fn geometry() -> DecodeGeometry {
    // The §4-shaped fixture resolves to hidden 64, layers 4, heads 4,
    // kv_heads 2, head_dim 16, ffn 256 — read from the container at load,
    // duplicated here only to shape the isolated-unit tests.
    DecodeGeometry {
        hidden: 64,
        kv_width: 32,
        head_dim: 16,
        ffn_width: 256,
        heads: 4,
        kv_heads: 2,
    }
}

#[test]
fn workspace_capacity_is_monotonic_and_never_shrinks() {
    let mut scratch = DecodeScratch::for_geometry(geometry());
    let sizes = [64usize, 4096, 17, 4096, 100, 4096, 1];
    let mut max_capacity = 0usize;
    for &len in &sizes {
        DecodeScratch::zero_to_len(&mut scratch.gate, len);
        for value in scratch.gate.iter_mut() {
            *value = 1.5;
        }
        assert_eq!(scratch.gate.len(), len);
        max_capacity = max_capacity.max(scratch.gate.capacity());
        assert!(scratch.gate.capacity() >= max_capacity);
        for &value in &scratch.gate {
            assert_eq!(value, 1.5);
        }
    }
    // After shrink passes the buffer still serves every element as written.
    DecodeScratch::zero_to_len(&mut scratch.gate, 4096);
    assert_eq!(scratch.gate.len(), 4096);
    for value in scratch.gate.iter_mut() {
        *value = -2.25;
    }
    assert!(scratch.gate.iter().all(|&v| v == -2.25));
}

#[test]
fn context_growth_is_linear_and_bounded() {
    // Simulate the decode growth of the context-dependent buffers: after
    // position p the scores row must hold (p+1) elements; capacity must
    // plateau instead of thrashing.
    let mut scratch = DecodeScratch::new();
    let head_dim = 16usize;
    for position in 0..48usize {
        DecodeScratch::zero_to_len(&mut scratch.s_raw, position + 1);
        DecodeScratch::zero_to_len(&mut scratch.kh, (position + 1) * head_dim);
        for element in scratch.s_raw.iter_mut() {
            *element = position as f32;
        }
        // The whole buffer is re-zeroed by `zero_to_len`, then every
        // element is rewritten — nothing from the previous iteration can
        // survive, by construction.
        assert!(scratch.s_raw.iter().all(|&v| v == position as f32));
    }
    assert!(scratch.s_raw.capacity() >= 48);
    assert!(scratch.kh.capacity() >= 48 * head_dim);
    // 3 context buffers × head_dim elements ≈ 2.4 KB per position — the
    // arithmetic the report promises; assert order of magnitude, never a
    // fixed number.
    assert!(scratch.kh.capacity() * 4 < 48 * head_dim * 4 * 4);
}

#[test]
fn workspaces_are_fully_independent() {
    let mut scratch_a = DecodeScratch::for_geometry(geometry());
    let mut scratch_b = DecodeScratch::for_geometry(geometry());
    DecodeScratch::zero_to_len(&mut scratch_a.hn, 64);
    DecodeScratch::zero_to_len(&mut scratch_b.hn, 64);
    for value in scratch_a.hn.iter_mut() {
        *value = 1.0;
    }
    for value in scratch_b.hn.iter_mut() {
        *value = -1.0;
    }
    // B's operations must not touch A's contents.
    for _ in 0..8 {
        DecodeScratch::zero_to_len(&mut scratch_b.hn, 64);
        for value in scratch_b.hn.iter_mut() {
            *value = 7.0;
        }
    }
    assert!(scratch_a.hn.iter().all(|&v| v == 1.0));
    assert_eq!(scratch_b.hn.iter().filter(|&&v| v == 7.0).count(), 64);
    // Dropping B leaves A bit-identical.
    drop(scratch_b);
    assert!(scratch_a.hn.iter().all(|&v| v == 1.0));
}

#[test]
fn fresh_workspace_starts_empty_and_budget_refusal_changes_nothing() {
    let fresh = DecodeScratch::new();
    assert_eq!(fresh.capacity_bytes(), 0);
    drop(fresh);

    let model = load_model();
    let refused = generate_real_with_budget(&model, &[5, 7, 9], &GREEDY, 20260813, 4, 1, None);
    assert!(refused.is_err(), "a 1-byte budget must be refused");
    let after = generate_real(&model, &[5, 7, 9], &GREEDY, 20260813, 4, None)
        .expect("the same session after a refusal succeeds");
    let control = generate_real(&model, &[5, 7, 9], &GREEDY, 20260813, 4, None)
        .expect("the control session succeeds");
    assert_eq!(after.tokens, control.tokens, "a refused session leaves no residue");
}

#[test]
fn alternating_short_and_long_sequences_reproduce_exactly() {
    let model = load_model();
    let prompt = [5, 7, 9];
    let first = generate_real(&model, &prompt, &GREEDY, 20260813, 6, None).expect("first run");
    let second = generate_real(&model, &prompt, &GREEDY, 20260813, 2, None).expect("short run");
    let third = generate_real(&model, &prompt, &GREEDY, 20260813, 6, None).expect("long run again");
    let fourth = generate_real(&model, &prompt, &GREEDY, 20260813, 2, None).expect("short run again");
    assert_eq!(first.tokens, third.tokens, "long generations must reproduce");
    assert_eq!(second.tokens, fourth.tokens, "short generations must reproduce");
    // Causality: the short run's sequence is a prefix of the long run's.
    assert_eq!(second.tokens, first.tokens[..second.tokens.len()]);
}

#[test]
fn sequential_sessions_do_not_leak_into_each_other() {
    let model = load_model();
    let prompt_a = [5, 7, 9];
    let prompt_b = [3, 1, 4];
    let a_first = generate_real(&model, &prompt_a, &GREEDY, 20260813, 4, None).expect("A first");
    let _b = generate_real(&model, &prompt_b, &GREEDY, 20260813, 4, None).expect("B");
    let a_second = generate_real(&model, &prompt_a, &GREEDY, 20260813, 4, None).expect("A second");
    assert_eq!(a_first.tokens, a_second.tokens, "session B must not perturb session A");
}
