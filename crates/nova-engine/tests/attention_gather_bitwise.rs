//! Bitwise regression lock for the attention K/V gather (D-1 optimisation).
//! Expected values were captured from the pre-optimisation kernel on
//! 2026-11-23 using the §4-shaped fixture (seed 20260813), greedy, seed 20260813.

use nova_engine::{generate_real_with_trace, RealModel, SamplingConfig};
use nova_models::fixture::build_real_model;

const REAL_SEED: u64 = 20260813;
const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

fn model() -> RealModel {
    RealModel::from_bytes(&build_real_model(REAL_SEED)).expect("fixture loads")
}

fn logits_hash(trace: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in trace {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[test]
fn attention_kv_gather_is_bitwise_identical() {
    let m = model();
    let prompt = [7u32, 11, 3, 1, 4, 1, 5, 9, 2, 8];
    let (report, trace) = generate_real_with_trace(&m, &prompt, &GREEDY, REAL_SEED, 6, None)
        .expect("generation succeeds");

    eprintln!("TOKENS={:?}", report.tokens);
    eprintln!("TRACE_LEN={}", trace.len());
    eprintln!("HASH={:#018x}", logits_hash(&trace));

    // Captured from the pre-optimisation kernel (2026-11-23, §4 fixture 20260813).
    const EXPECTED_TOKENS: &[u32] = &[
        7, 11, 3, 1, 4, 1, 5, 9, 2, 8, 148, 148, 148, 148, 148, 148,
    ];
    const EXPECTED_HASH: u64 = 0x4680_15bc_ffed_7570;
    assert_eq!(report.tokens.as_slice(), EXPECTED_TOKENS);
    assert_eq!(logits_hash(&trace), EXPECTED_HASH);
}
