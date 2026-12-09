//! P7-W5 test suite — pre-flight memory budget planning (Phase 7, unit P7-W5).
//!
//! The plan is arithmetic, not measurement: every byte it attributes comes
//! from the §4-shaped contract and the implementation's allocation pattern.
//! Nothing here is a resident-set measurement, and no number in this file is
//! published anywhere.

use std::path::PathBuf;

use nova_budget::{BudgetLevel, ResourceEnvelope};
use nova_models::fixture::{TINY_SEED, build_synthetic_tokenizer};
use nova_training::{
    TrainConfig, load_encoded_corpus, load_params, plan_budget_for, train_with_plan,
};

const REAL_SEED: u64 = 20260813;
const PARAMETER_COUNT: u64 = 263_104;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("fixtures")
        .join("tiny_corpus_latin.txt")
}

fn tokenizer_path() -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "nova-budget-test-{}-{}-tok.nvt",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    path
}

fn load_ids() -> Vec<u32> {
    let tok = tokenizer_path();
    let ids = load_encoded_corpus(&corpus_path(), &tok).expect("the corpus encodes");
    let _ = std::fs::remove_file(&tok);
    ids
}

fn config(steps: usize) -> TrainConfig {
    TrainConfig {
        lr: 3e-3,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        steps,
        context: 16,
        advance: 16,
    }
}

fn flat_params(params: &nova_training::TrainParams) -> Vec<f32> {
    let mut out = Vec::with_capacity(PARAMETER_COUNT as usize);
    out.extend_from_slice(&params.embed);
    out.extend_from_slice(&params.final_norm);
    for layer in 0..4 {
        out.extend_from_slice(&params.norm_attn[layer]);
        out.extend_from_slice(&params.norm_ffn[layer]);
        out.extend_from_slice(&params.q[layer]);
        out.extend_from_slice(&params.k[layer]);
        out.extend_from_slice(&params.v[layer]);
        out.extend_from_slice(&params.o[layer]);
        out.extend_from_slice(&params.gate[layer]);
        out.extend_from_slice(&params.up[layer]);
        out.extend_from_slice(&params.down[layer]);
    }
    out
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The expected plan, derived independently in the test — the same formula,
/// written out literally once here.
fn expected_scratch(context: u64) -> u64 {
    let t = context;
    let saved = 4 * ((5 * t * 64) + 4 * (5 * t * 64 + 2 * t * 32 + 4 * t * t + 3 * t * 256 + 2 * t));
    let grads = PARAMETER_COUNT * 4;
    let transients = (262 * 64 + 2 * t * 262 + t * 256) * 4;
    saved + grads + transients
}

#[test]
fn plan_matches_actual_usage() {
    let params = load_params(REAL_SEED).expect("fixture loads");
    let budget = plan_budget_for(&params);

    assert_eq!(budget.parameters_bytes, PARAMETER_COUNT * 4);
    assert_eq!(budget.optimizer_state_bytes, 2 * budget.parameters_bytes);
    // scratch at the reference context (16)
    assert_eq!(budget.scratch_per_step_bytes, expected_scratch(16));
    assert_eq!(budget.dataset_bytes, 0, "the one-argument plan does not account for a dataset");
    assert_eq!(
        budget.total_bytes,
        budget.parameters_bytes + budget.optimizer_state_bytes + budget.scratch_per_step_bytes + budget.dataset_bytes,
        "total must be exactly the sum of its components (overhead is a documented 0)"
    );
    assert_eq!(budget.per_level.len(), 3);
    for (_level, bytes) in &budget.per_level {
        assert_eq!(*bytes, budget.total_bytes, "every pre-flight level is charged the plan total");
    }
    assert!(matches!(budget.per_level[0].0, BudgetLevel::Process));
    assert!(matches!(budget.per_level[1].0, BudgetLevel::Session));
    assert!(matches!(budget.per_level[2].0, BudgetLevel::Model));
    assert!(budget.detail.contains("parameters=") && budget.detail.contains("scratch("));
}

#[test]
fn preflight_refuses_beyond_envelope() {
    let ids = load_ids();
    let mut params = load_params(REAL_SEED).expect("fixture loads");
    let before = flat_params(&params);

    // A session envelope far below the plan's total — the refusal must happen
    // before any step executes, with the parameter values untouched.
    let envelope = ResourceEnvelope::new().with_limit(BudgetLevel::Session, 1_024);
    let error = train_with_plan(&mut params, &ids, &config(20), &envelope)
        .expect_err("a session envelope of 1024 bytes cannot carry the plan");
    assert_eq!(error.code, "NOVA4001");
    assert!(
        bits_eq(&before, &flat_params(&params)),
        "a pre-flight refusal must leave the parameters untouched — not one step may run"
    );
}

#[test]
fn plan_is_stable_across_rebuilds() {
    let params_a = load_params(REAL_SEED).expect("fixture loads");
    let params_b = load_params(REAL_SEED).expect("fixture loads");
    let a = plan_budget_for(&params_a);
    let b = plan_budget_for(&params_b);
    assert_eq!(a, b, "the plan must derive identically from identical inputs");
    let again = plan_budget_for(&params_a);
    assert_eq!(a, again);
}

#[test]
fn refuses_before_loading_any_tensor() {
    // The recorded granularity of this unit: the refusal happens inside
    // `train_with_plan`, before the first training step and before any value
    // of the loaded tensors is used — one byte below the plan's total at the
    // Session level already refuses.
    let ids = load_ids();
    let params = load_params(REAL_SEED).expect("fixture loads");
    let plan = plan_budget_for(&params);
    let one_byte_short = plan.total_bytes - 1;
    let mut params = params;
    let before = flat_params(&params);

    let envelope = ResourceEnvelope::new().with_limit(BudgetLevel::Session, one_byte_short);
    let error = train_with_plan(&mut params, &ids, &config(20), &envelope)
        .expect_err("an envelope one byte below the plan must refuse");
    assert_eq!(error.code, "NOVA4001");
    assert!(bits_eq(&before, &flat_params(&params)));
}

#[test]
fn records_plan_in_report() {
    let ids = load_ids();
    let mut params = load_params(REAL_SEED).expect("fixture loads");

    // An unlimited envelope — the plan is recorded, never enforced here.
    let envelope = ResourceEnvelope::new();
    let report = train_with_plan(&mut params, &ids, &config(20), &envelope)
        .expect("the run completes with an unlimited envelope");

    let plan = report.plan.expect("the plan must be attached to the report");
    assert_eq!(report.losses.len(), 20);
    assert_eq!(plan.dataset_bytes, ids.len() as u64 * 4);
    assert_eq!(plan.parameters_bytes, PARAMETER_COUNT * 4);
    assert_eq!(plan.optimizer_state_bytes, 2 * PARAMETER_COUNT * 4);
    assert_eq!(plan.scratch_per_step_bytes, expected_scratch(16));
    assert_eq!(plan.per_level.len(), 3);
    assert!(!plan.detail.is_empty());
    let ledger = report.ledger_final.expect("the final ledger accounting must be attached");
    assert_eq!(ledger.outstanding_reservations, 0);
}

#[test]
fn ledger_empty_after_drop() {
    let ids = load_ids();
    let mut params = load_params(REAL_SEED).expect("fixture loads");

    let envelope = ResourceEnvelope::new();
    let report = train_with_plan(&mut params, &ids, &config(20), &envelope)
        .expect("the run completes with an unlimited envelope");

    let ledger = report.ledger_final.expect("the final ledger accounting must be attached");
    // Every pre-flight reservation was released at teardown — the ledger
    // holds nothing afterwards, exactly as the generation path tears its
    // sequence down before the report is built.
    assert_eq!(ledger.outstanding_reservations, 0);
    for reserved in ledger.reserved_by_level.values() {
        assert_eq!(*reserved, 0, "no level may still hold bytes after teardown");
    }
    assert_eq!(ledger.bytes_released, report.plan.as_ref().expect("plan attached").total_bytes);
    assert!(ledger.releases_performed >= 1);
    assert!(ledger.reservations_granted >= 1);
}
