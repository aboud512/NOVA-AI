//! The fuzz corpus.
//!
//! A deterministic, seeded corpus of hostile inputs — every case derived
//! from a published example by a fixed mutation — runs through the whole
//! pipeline. The rule is `ADR-0025` pillar 1: no panic, ever, and every
//! rejection names a registered code.

use nova_conformance::support::*;
use nova_validate::validate_bytes;

/// The published seeds, mutated systematically.
const SEEDS: &[&str] = &[
    DESCRIBE_REQUEST,
    GRAPH_REQUEST,
    r#"{
    "schema": "nova.request/1",
    "request_id": "r-x",
    "client": { "name": "h", "version": "1" },
    "intent": "inspect",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1, "threads": 1, "wall_ms": 1 },
    "payload": { "target": { "kind": "ir_module" } }
}"#,
];

/// A small deterministic PRNG (xorshift*, constants fixed here).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn mutations_of(seed: &str) -> Vec<Vec<u8>> {
    let bytes = seed.as_bytes().to_vec();
    let mut corpus = Vec::new();

    // Byte flips at deterministic positions.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ bytes.len() as u64);
    for _ in 0..64 {
        let mut mutated = bytes.clone();
        if mutated.is_empty() {
            break;
        }
        let index = rng.below(mutated.len());
        mutated[index] ^= (rng.below(256) | 1) as u8;
        corpus.push(mutated);
    }

    // Byte deletions.
    for index in (0..bytes.len()).step_by(7.max(bytes.len() / 64)) {
        let mut mutated = bytes.clone();
        mutated.remove(index);
        corpus.push(mutated);
    }

    // Truncations at every 1/64 boundary.
    for cut in (1..bytes.len()).step_by(bytes.len() / 64 + 1) {
        corpus.push(bytes[..cut].to_vec());
    }

    corpus
}

#[test]
fn fuzzing_produces_no_panic_and_only_registered_codes() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut cases = 0usize;
    let mut rejected = 0usize;

    for seed in SEEDS {
        for mutated in mutations_of(seed) {
            let outcome = validate_bytes(&mutated, &grants_all_validate_grants(), &grants_all_validate_envelope());
            cases += 1;
            match outcome {
                Ok(_) => {}
                Err(failure) => {
                    rejected += 1;
                    for code in failure.codes() {
                        assert!(
                            nova_errors::lookup(code).is_some(),
                            "the pipeline surfaced unregistered code {code}"
                        );
                    }
                }
            }
        }
    }

    // The seeds themselves are well-formed and must validate.
    for seed in SEEDS {
        let outcome = validate_bytes(seed.as_bytes(), &grants_all_validate_grants(), &grants_all_validate_envelope());
        assert!(outcome.is_ok(), "the published seed must validate: {}", seed);
        cases += 1;
    }

    assert!(cases > 200, "the corpus exercised {cases} cases");
    assert!(rejected > 0, "the corpus rejected some inputs");
    let _ = rng.next();
}

fn grants_all_validate_grants() -> nova_session::Grants {
    let mut grants = nova_session::Grants::empty();
    grants
        .install(&nova_session::GrantManifest::with_effects(nova_types::Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

fn grants_all_validate_envelope() -> nova_session::ResourceEnvelope {
    nova_session::ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}
