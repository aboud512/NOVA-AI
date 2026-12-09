//! P6-W4 test suite — seeded sampling over the logits path.
//!
//! The canonical order of INFERENCE_ENGINE_SPEC.md §7 is implemented
//! literally. On what is *observable* from outside, honestly:
//!
//! * repetition_penalty vs temperature are both per-logit multiplicative
//!   factors and commute — their relative order is unobservable;
//! * the three cut filters — top-k, top-p, min-p — also commute in the
//!   semantics implemented here (no renormalisation between steps): each is
//!   a smallest-prefix cut of the probability-descending sequence and each
//!   keeps the global maximum (min-p's floor is `min_p × p_max = min_p × A₁`,
//!   invariant under the cuts, since the maximum always survives). Their
//!   relative order is therefore also unobservable from outside; the
//!   canonical test pins the *chain's observable behaviour* instead —
//!   penalty-then-greedy, and each filter's survivor set;
//! * what the order genuinely protects is equivalence with *other*
//!   conforming implementations (e.g. ones that renormalise between steps);
//!   the §7 order is implemented verbatim in `src/sample.rs` regardless.
//!
//! Nothing here is committed; every test builds its own logits in memory.

use nova_engine::{Sampler, SamplingConfig};

const UNIFORM: [f32; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

fn cfg(temperature: f32, top_k: u32, top_p: f32, min_p: f32, repetition_penalty: f32) -> SamplingConfig {
    SamplingConfig {
        repetition_penalty,
        temperature,
        top_k,
        top_p,
        min_p,
    }
}

#[test]
fn greedy_picks_argmax_and_ties_break_to_first() {
    let mut sampler = Sampler::from_seed(1);
    // Distinct values.
    assert_eq!(sampler.sample(&[1.0, 9.0, 3.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 1);
    // Ties break to the first occurrence — reduce.argmax semantics.
    assert_eq!(sampler.sample(&[1.0, 3.0, 3.0, 2.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 1);
    assert_eq!(sampler.sample(&[5.0, 5.0, 1.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 0);
    // Negative ties, same rule.
    assert_eq!(sampler.sample(&[-1.0, -1.0, -9.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 0);
    // Greedy never touches the RNG — the seed plays no role.
    let mut a = Sampler::from_seed(7);
    let mut b = Sampler::from_seed(8);
    assert_eq!(a.sample(&[4.0, 4.0, 1.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 0);
    assert_eq!(b.sample(&[4.0, 4.0, 1.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 0);
}

#[test]
fn temperature_zero_is_greedy() {
    let mut sampler = Sampler::from_seed(99);
    let logits = [2.0, 1.0, 3.0, 0.5];
    for _ in 0..16 {
        assert_eq!(sampler.sample(&logits, &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 2);
    }
}

#[test]
fn temperature_below_zero_refused_with_nova2002() {
    let mut sampler = Sampler::from_seed(1);
    for bad in [-0.001_f32, -1.0, f32::NEG_INFINITY, f32::NAN, f32::INFINITY] {
        match sampler.sample(&[1.0, 2.0], &[], &cfg(bad, 0, 1.0, 0.0, 1.0)) {
            Ok(_) => panic!("temperature {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
        }
    }
    // A finite non-negative temperature is fine.
    assert!(sampler.sample(&[1.0, 2.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).is_ok());
}

#[test]
fn repetition_penalty_below_one_refused_with_nova2002() {
    let mut sampler = Sampler::from_seed(1);
    for bad in [0.999_f32, 0.5, 0.0, f32::NEG_INFINITY, f32::NAN, f32::INFINITY] {
        match sampler.sample(&[1.0, 2.0], &[0], &cfg(1.0, 0, 1.0, 0.0, bad)) {
            Ok(_) => panic!("penalty {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
        }
    }
    // 1.0 is accepted and is a no-op even for seen ids.
    assert_eq!(sampler.sample(&[2.0, 1.0], &[0], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(), 0);
}

#[test]
fn repetition_penalty_suppresses_seen_token() {
    let mut sampler = Sampler::from_seed(1);
    // Positive logits: seen token is divided down below the runner-up.
    let logits = [2.0, 1.0];
    assert_eq!(sampler.sample(&logits, &[], &cfg(0.0, 0, 1.0, 0.0, 4.0)).unwrap(), 0);
    assert_eq!(sampler.sample(&logits, &[0], &cfg(0.0, 0, 1.0, 0.0, 4.0)).unwrap(), 1);
    // Negative logits: seen token's magnitude grows — also suppressed.
    let negative = [-0.5, -2.0];
    assert_eq!(sampler.sample(&negative, &[], &cfg(0.0, 0, 1.0, 0.0, 10.0)).unwrap(), 0);
    assert_eq!(sampler.sample(&negative, &[0], &cfg(0.0, 0, 1.0, 0.0, 10.0)).unwrap(), 1);
}

#[test]
fn top_k_one_equals_greedy() {
    let mut sampler = Sampler::from_seed(20260813);
    let logits = [0.1, 2.0, 0.3];
    for _ in 0..256 {
        assert_eq!(sampler.sample(&logits, &[], &cfg(1.0, 1, 1.0, 0.0, 1.0)).unwrap(), 1);
    }
}

#[test]
fn top_k_restricts_draws_to_the_best_k() {
    let mut sampler = Sampler::from_seed(4242);
    let logits = [3.0, 2.0, 1.0, 0.0, -1.0, -2.0];
    for _ in 0..256 {
        let drawn = sampler.sample(&logits, &[], &cfg(1.0, 2, 1.0, 0.0, 1.0)).unwrap();
        assert!(drawn < 2, "top-k=2 admitted id {drawn}");
    }
}

#[test]
fn top_p_tiny_is_effectively_greedy() {
    let mut sampler = Sampler::from_seed(777);
    let logits = [3.0, 2.0, 1.0];
    for _ in 0..128 {
        assert_eq!(sampler.sample(&logits, &[], &cfg(1.0, 0, 1e-6, 0.0, 1.0)).unwrap(), 0);
    }
}

#[test]
fn top_p_one_keeps_everything() {
    let mut sampler = Sampler::from_seed(31337);
    let mut seen = [false; 6];
    for _ in 0..512 {
        let drawn = sampler.sample(&UNIFORM, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).unwrap();
        seen[drawn as usize] = true;
    }
    let distinct = seen.iter().filter(|&&hit| hit).count();
    assert!(distinct >= 4, "top_p = 1.0 must not prune: only {distinct} distinct tokens drawn");
}

#[test]
fn top_p_out_of_range_refused() {
    let mut sampler = Sampler::from_seed(1);
    for bad in [0.0_f32, 1.5, 2.0, f32::NAN, f32::INFINITY] {
        match sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, bad, 0.0, 1.0)) {
            Ok(_) => panic!("top_p {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
        }
    }
    // 1.0 is accepted (disabled); so is a tiny positive nucleus.
    assert!(sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).is_ok());
    assert!(sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, 0.01, 0.0, 1.0)).is_ok());
}

#[test]
fn min_p_drops_everything_below_factor() {
    // p(0) ≈ 0.881, p(1) ≈ 0.119.
    let logits = [0.0, -2.0];
    let mut sampler = Sampler::from_seed(555);
    for _ in 0..64 {
        assert_eq!(sampler.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.5, 1.0)).unwrap(), 0);
    }
    // With a weaker floor both tokens survive.
    let mut sampler = Sampler::from_seed(555);
    let mut ones = 0;
    for _ in 0..256 {
        if sampler.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.05, 1.0)).unwrap() == 1 {
            ones += 1;
        }
    }
    assert!(ones >= 1, "min_p = 0.05 must leave the 0.119-probability token in reach");
}

#[test]
fn min_p_out_of_range_refused() {
    let mut sampler = Sampler::from_seed(1);
    for bad in [1.0_f32, 1.5, -0.1, f32::NAN, f32::INFINITY] {
        match sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, 1.0, bad, 1.0)) {
            Ok(_) => panic!("min_p {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2002"),
        }
    }
    // 0.999 and 0.0 are accepted.
    assert!(sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, 1.0, 0.999, 1.0)).is_ok());
    assert!(sampler.sample(&[1.0, 2.0], &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).is_ok());
}

#[test]
fn nan_logits_refused_with_nova7011() {
    let mut sampler = Sampler::from_seed(1);
    for position in [0usize, 2, 4] {
        let mut logits = [1.0, 2.0, 3.0, 4.0, 5.0];
        logits[position] = f32::NAN;
        match sampler.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)) {
            Ok(_) => panic!("NaN at position {position} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA7011"),
        }
    }
}

#[test]
fn inf_logits_refused_with_nova7011() {
    let mut sampler = Sampler::from_seed(1);
    for value in [f32::INFINITY, f32::NEG_INFINITY] {
        let logits = [1.0, value, 3.0];
        match sampler.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)) {
            Ok(_) => panic!("{value} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA7011"),
        }
    }
}

#[test]
fn empty_logits_refused_with_nova2104() {
    let mut sampler = Sampler::from_seed(1);
    match sampler.sample(&[], &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)) {
        Ok(_) => panic!("empty logits were accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
    }
}

#[test]
fn seen_id_out_of_range_refused_with_nova2104() {
    let mut sampler = Sampler::from_seed(1);
    for bad in [6u32, u32::MAX] {
        match sampler.sample(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[bad], &cfg(1.0, 0, 1.0, 0.0, 2.0)) {
            Ok(_) => panic!("seen id {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
        }
    }
}

#[test]
fn canonical_order_repetition_then_temperature_then_k_then_p_then_minp() {
    // Probabilities sorted descending are [0.5, 0.3, 0.09, 0.06, 0.05] (sum 1.0),
    // realised via natural-log logits. The §7 chain: penalty (no-op here) →
    // temperature → softmax → top-k → top-p → min-p → selection.
    let logits = [
        0.5f32.ln(),
        0.3f32.ln(),
        0.09f32.ln(),
        0.06f32.ln(),
        0.05f32.ln(),
    ];
    // top-k = 3 must cut the 0.06 and the 0.05 — never drawn.
    let mut sampler = Sampler::from_seed(424_242);
    for _ in 0..256 {
        let drawn = sampler
            .sample(&logits, &[], &cfg(1.0, 3, 1.0, 0.0, 1.0))
            .unwrap();
        assert!(drawn <= 2, "top-k = 3 must cut ids 3 and 4, got {drawn}");
    }
    // top-p = 0.35 keeps only {id 0} — the largest probability alone
    // (0.5 ≥ 0.35) closes the nucleus prefix.
    let mut sampler = Sampler::from_seed(424_242);
    for _ in 0..256 {
        let drawn = sampler
            .sample(&logits, &[], &cfg(1.0, 0, 0.35, 0.0, 1.0))
            .unwrap();
        assert_eq!(drawn, 0, "top-p = 0.35 keeps only the 0.5-probability token, got {drawn}");
    }
    // min-p = 0.25 (floor = 0.25 × 0.5 = 0.125) must drop both 0.09 and below.
    let mut sampler = Sampler::from_seed(424_242);
    for _ in 0..256 {
        let drawn = sampler
            .sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.25, 1.0))
            .unwrap();
        assert!(drawn <= 1, "min-p = 0.25 must keep only ids 0 and 1, got {drawn}");
    }
    // repetition_penalty is applied before the selection step (observed greedily).
    let mut sampler = Sampler::from_seed(1);
    assert_eq!(
        sampler.sample(&[4.0, 1.0], &[0], &cfg(0.0, 0, 1.0, 0.0, 100.0)).unwrap(),
        1
    );
    // temperature == 0.0 ⇒ argmax with first-max tie-break.
    let mut sampler = Sampler::from_seed(1);
    assert_eq!(
        sampler.sample(&[1.0, 2.0, 2.0], &[], &cfg(0.0, 0, 1.0, 0.0, 1.0)).unwrap(),
        1
    );
    // Documented and honestly noted: penalty/temperature and the three cut
    // filters all commute in this semantics — the §7 order is implemented
    // verbatim regardless, and exists to bind implementations that
    // renormalise between steps; its relative sub-order is not observable
    // from outside in this implementation.
}

#[test]
fn seeded_sampling_is_reproducible() {
    let logits = [2.0, 1.0, 0.5, 0.0, -0.5, -2.0];
    let mut first = Sampler::from_seed(1234);
    let mut second = Sampler::from_seed(1234);
    for _ in 0..64 {
        assert_eq!(
            first.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).unwrap(),
            second.sample(&logits, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).unwrap()
        );
    }
    // The seed is reported back.
    assert_eq!(Sampler::from_seed(1234).seed(), 1234);
    assert_eq!(Sampler::from_seed(0).seed(), 0);
}

#[test]
fn different_seeds_produce_different_sequences() {
    let mut first = Sampler::from_seed(1);
    let mut second = Sampler::from_seed(2);
    let a: Vec<u32> = (0..128)
        .map(|_| first.sample(&UNIFORM, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).unwrap())
        .collect();
    let b: Vec<u32> = (0..128)
        .map(|_| second.sample(&UNIFORM, &[], &cfg(1.0, 0, 1.0, 0.0, 1.0)).unwrap())
        .collect();
    assert_ne!(a, b, "different seeds must produce different sequences");
}

#[test]
fn sampling_is_deterministic_across_rebuilds() {
    // A "rebuild" of the sampler is a fresh instance from the same seed;
    // three independent rebuilds must produce byte-identical sequences.
    let logits = [3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -3.0];
    let reference: Vec<u32> = {
        let mut sampler = Sampler::from_seed(20260813);
        (0..256)
            .map(|_| sampler.sample(&logits, &[], &cfg(1.0, 0, 0.95, 0.0, 1.0)).unwrap())
            .collect()
    };
    for rebuild in 0..3 {
        let mut sampler = Sampler::from_seed(20260813);
        let rebuilt: Vec<u32> = (0..256)
            .map(|_| sampler.sample(&logits, &[], &cfg(1.0, 0, 0.95, 0.0, 1.0)).unwrap())
            .collect();
        assert_eq!(rebuilt, reference, "rebuild {rebuild} diverged");
    }
}
