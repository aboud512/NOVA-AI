//! Pre-flight memory budget planning for a training run (Phase 7, unit P7-W5).
//!
//! Implements the third Phase-7 exit criterion from `ROADMAP.md` —
//! «the memory budget of a run is planned before it starts» — by
//! **deriving** a complete plan from the §4-shaped architecture contract
//! and the implementation's allocation pattern, and by refusing the run
//! up front when the declared envelope cannot carry it.
//!
//! # What the plan covers — and what it does not
//!
//! The plan is **arithmetic, not measurement**. Every byte it attributes
//! comes from the architecture constants and the code's own storage
//! pattern:
//!
//! * `parameters_bytes` — the parameter tensors in f32 (`PARAMETER_COUNT × 4`);
//! * `optimizer_state_bytes` — Adam's first and second moments, one pair per
//!   parameter (`2 × parameters_bytes`);
//! * `scratch_per_step_bytes` — the per-step working set, derived in three
//!   parts: (i) the activations `loss_and_grads` saves for the backward pass
//!   (residual-branch copies, the pre/post-block norms and their RMSNorm
//!   denominators, the rotated Q/K projections, the V projections, the
//!   per-head attention probabilities, the FFN pre-norm state, the SwiGLU
//!   gate/up/z triple — all at the configured context), (ii) the per-step
//!   gradient accumulation (`ParamsGrad`, parameter-sized), (iii) the
//!   largest transients of one step (the tied-embedding transpose used for
//!   the output projection, the logits rows of the window, the FFN input
//!   staging of the down projection); all three are exact formulas, never
//!   guesses;
//! * `dataset_bytes` — the encoded corpus resident in memory
//!   (`ids.len() × 4`, the `Vec<u32>` the loop slices);
//! * `total_bytes` — the sum. **No fixed overhead is claimed**: a nonzero
//!   "overhead" would be a guess, so `overhead` is a documented `0` recorded
//!   in [`TrainingBudget::detail`].
//!
//! The plan is **not** a measurement of the process's resident set, not a
//! claim about any other architecture, and not a performance figure.
//! Nothing here touches `MEMORY_ENGINE_SPEC.md` §4's discipline — it uses
//! `nova-budget` exactly as the runtime does: one accountant, a hierarchical
//! envelope, reserve-before-use, refusal-before-start.
//!
//! # The refusal
//!
//! [`preflight_reserve`] charges the whole plan against the
//! `Process → Session → Model` path before the first training step. A
//! refusal names the level that could not accommodate it, carries the
//! requested/available/reserved bytes, and surfaces as `NOVA4001` — before
//! any step executes and before any byte is handed out. The caller builds
//! the envelope; nothing in this module hardcodes any hardware profile —
//! the documentation names HP-TINY as the *shape* of such an envelope, it
//! is not a value this code carries.
//!
//! The reservation covers the run's accounted working set; the actual
//! allocator of the process is **not** involved — `nova-budget` counts, it
//! does not allocate (`MEMORY_ENGINE_SPEC.md` §4.5).

use nova_budget::{BudgetLevel, BudgetPath, Ledger, OutOfBudgetError, ReservationId};

use crate::train::{
    FFN_WIDTH, HEADS, HIDDEN, KV_WIDTH, LAYERS, VOCAB, PARAMETER_COUNT,
};

/// The fixed width of an f32 in bytes.
pub const F32_BYTES: u64 = 4;
/// The fixed overhead claimed by the plan — deliberately `0`.
///
/// A nonzero "overhead" figure would be a guess, and this module does not
/// guess. Every byte in [`TrainingBudget::total_bytes`] is attributed to a
/// named component.
pub const PLAN_OVERHEAD_BYTES: u64 = 0;
/// The reference context length the one-argument plan uses — the training
/// path's fixed context in this phase (16).
pub const REFERENCE_CONTEXT: usize = 16;

fn elements_per_step(context: usize) -> u64 {
    let t = context as u64;
    let hidden = HIDDEN as u64;
    let kv = KV_WIDTH as u64;
    let heads = HEADS as u64;
    let ffn = FFN_WIDTH as u64;
    // (i) saved activations held across the backward pass, per the save list of `loss_and_grads`:
    // h_layers carries LAYERS+1 snapshots of h; every layer additionally saves the norm/rope/attn/ffn set.
    let h_snapshots = (LAYERS as u64 + 1) * t * hidden;
    let per_layer = 5 * t * hidden      // hn, hn2, q_rope, attn_out, h_res1
        + 2 * t * kv                   // k_rope, v_proj
        + heads * t * t                // per-head attention probabilities
        + 3 * t * ffn                  // gate, up, z
        + 2 * t;                       // RMSNorm denominators (attention + ffn)
    h_snapshots + LAYERS as u64 * per_layer
}

/// The pre-flight memory plan of a training run.
///
/// Derived arithmetically from the §4-shaped contract — see the module docs
/// for exactly what each figure means. Not a measurement, never a claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingBudget {
    /// The parameter tensors, in f32 — `PARAMETER_COUNT × 4`.
    pub parameters_bytes: u64,
    /// Adam's first and second moments — one f32 pair per parameter.
    pub optimizer_state_bytes: u64,
    /// The per-step working set at the plan's context (see module docs).
    pub scratch_per_step_bytes: u64,
    /// The encoded corpus resident in memory (`ids.len() × 4`).
    pub dataset_bytes: u64,
    /// The sum of the above plus the (zero) claimed overhead.
    pub total_bytes: u64,
    /// The reservation charged at each level of the pre-flight path.
    pub per_level: Vec<(BudgetLevel, u64)>,
    /// A human-readable component breakdown.
    pub detail: String,
}

/// Plan the memory budget of a run over the §4-shaped model, at the
/// training path's reference context (16) and with no dataset reservation.
///
/// Use [`plan_budget_for_with`] to plan at another context or with the
/// encoded corpus accounted for. The parameter figure is **derived from the
/// actual parameter blocks**, not from a constant — the plan sees the tensors
/// it is planning for.
pub fn plan_budget_for(params: &crate::train::TrainParams) -> TrainingBudget {
    plan_budget_for_with(params, REFERENCE_CONTEXT, 0)
}

/// Like [`plan_budget_for`], at an explicit context and with the encoded
/// corpus accounted for.
pub fn plan_budget_for_with(params: &crate::train::TrainParams, context: usize, dataset_bytes: u64) -> TrainingBudget {
    let actual_elements: u64 = crate::train::param_blocks_pub(params).iter().map(|block| block.len() as u64).sum();
    debug_assert_eq!(actual_elements, PARAMETER_COUNT, "load_params enforces the §4-shaped contract; a foreign params value must not reach the plan");
    let saved = elements_per_step(context) * F32_BYTES;
    let grads = actual_elements * F32_BYTES;
    let transients = (VOCAB as u64 * HIDDEN as u64 + 2 * context as u64 * VOCAB as u64 + context as u64 * FFN_WIDTH as u64) * F32_BYTES;
    let scratch = saved + grads + transients;
    let parameters = actual_elements * F32_BYTES;
    let optimizer = 2 * parameters;
    let total = parameters + optimizer + scratch + dataset_bytes + PLAN_OVERHEAD_BYTES;
    let per_level = vec![
        (BudgetLevel::Process, total),
        (BudgetLevel::Session, total),
        (BudgetLevel::Model, total),
    ];
    let detail = format!(
        "parameters={} optimizer={} scratch(saved={} grads={} transients={}) dataset={} overhead={}",
        parameters, optimizer, saved, grads, transients, dataset_bytes, PLAN_OVERHEAD_BYTES
    );
    TrainingBudget {
        parameters_bytes: parameters,
        optimizer_state_bytes: optimizer,
        scratch_per_step_bytes: scratch,
        dataset_bytes,
        total_bytes: total,
        per_level,
        detail,
    }
}

/// Charge the whole plan against the `Process → Session → Model` path of
/// `ledger` — the pre-flight reservation.
///
/// The reservation is granted only if **every** level on the path can
/// accommodate it; a refusal is the accountant's own
/// [`OutOfBudgetError`], carried unchanged.
pub fn preflight_reserve(ledger: &mut Ledger, plan: &TrainingBudget) -> Result<ReservationId, OutOfBudgetError> {
    ledger.try_reserve(&BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session, BudgetLevel::Model]), plan.total_bytes)
}
