//! The §4-shaped training path — params loading, Adam, the fixed-seed
//! training loop and corpus handling.
//!
//! The parameters are loaded from the fixture bytes (`build_real_model(seed)`),
//! not re-initialised: the training path exercises the same tensors the
//! §4 forward pass does. The corpus is encoded with the native byte-level
//! BPE tokenizer (`nova-models`); windows never overlap (`advance == context`)
//! and the order is the file's order — there is no randomness anywhere in
//! the loop itself.
//!
//! **There is no shuffle, no early stopping, no checkpointing, and no
//! publication of any loss figure.** The numbers are not reported anywhere;
//! the assertions live in the test suite only.

use std::fs;

use nova_errors::Diagnostic;
use nova_models::fixture::build_real_model;
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig, TensorDType};
use nova_models::{FormatError, Tokenizer};

use crate::backward;

/// Number of pre-norm blocks.
pub const LAYERS: usize = 4;
/// Hidden width.
pub const HIDDEN: usize = 64;
/// Query head count.
pub const HEADS: usize = 4;
/// Key/value head count.
pub const KV_HEADS: usize = 2;
/// Head dimension.
pub const HEAD_DIM: usize = 16;
/// SwiGLU FFN width.
pub const FFN_WIDTH: usize = 256;
/// Vocabulary size (tied embeddings).
pub const VOCAB: usize = 262;
/// Row width of the K/V projections.
pub const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
/// RMSNorm eps (provisional).
pub const RMSNORM_EPS: f32 = 1e-6;
/// RoPE base θ (provisional).
pub const ROPE_THETA: f32 = 10000.0;

/// The total parameter count of the §4-shaped architecture.
pub const PARAMETER_COUNT: u64 = 263_104;

/// Row-major, `[out, in]` parameters of one §4-shaped model.
#[derive(Debug, Clone)]
pub struct TrainParams {
    pub embed: Vec<f32>,               // [VOCAB, HIDDEN]
    pub final_norm: Vec<f32>,          // [HIDDEN]
    pub norm_attn: [Vec<f32>; LAYERS], // [HIDDEN] each
    pub norm_ffn: [Vec<f32>; LAYERS],  // [HIDDEN] each
    pub q: [Vec<f32>; LAYERS],         // [HIDDEN, HIDDEN]
    pub k: [Vec<f32>; LAYERS],         // [KV_WIDTH, HIDDEN]
    pub v: [Vec<f32>; LAYERS],         // [KV_WIDTH, HIDDEN]
    pub o: [Vec<f32>; LAYERS],         // [HIDDEN, HIDDEN]
    pub gate: [Vec<f32>; LAYERS],      // [FFN_WIDTH, HIDDEN]
    pub up: [Vec<f32>; LAYERS],        // [FFN_WIDTH, HIDDEN]
    pub down: [Vec<f32>; LAYERS],      // [HIDDEN, FFN_WIDTH]
}

fn tensor_f32(
    inventory: &ModelInventory,
    bytes: &[u8],
    name: &str,
    expected_shape: &[u64],
) -> Result<Vec<f32>, FormatError> {
    let tensor = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| FormatError {
            code: "NOVA8009",
            message: format!("mandatory tensor {name:?} is absent from the directory").to_string(),
        })?;
    if tensor.dtype != TensorDType::F32 {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares dtype {}; the training path requires f32", tensor.dtype.name()).to_string(),
        });
    }
    if tensor.shape != expected_shape {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares shape {:?}; this path supports only {expected_shape:?}", tensor.shape).to_string(),
        });
    }
    if tensor.layout != 0 {
        return Err(FormatError {
            code: "NOVA8007",
            message: format!("tensor {name:?} declares layout {}; this path requires layout 0 (row-major)", tensor.layout).to_string(),
        });
    }
    let start = tensor.offset as usize;
    let end = start
        .checked_add(tensor.size as usize)
        .ok_or_else(|| FormatError { code: "NOVA8006", message: format!("tensor {name:?} offset + size overflowed").to_string() })?;
    let payload = bytes.get(start..end).ok_or_else(|| FormatError {
        code: "NOVA8003",
        message: format!("tensor {name:?} payload falls outside the file").to_string(),
    })?;
    Ok(payload
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunks_exact(4) yields 4 bytes")))
        .collect())
}

/// Load the §4-shaped architecture from the fixture bytes (seed-prefixed).
pub fn load_params(seed: u64) -> Result<TrainParams, Diagnostic> {
    let bytes = build_real_model(seed);
    let inventory = ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default())
        .map_err(|e| Diagnostic::new(e.code, e.message))?;
    if inventory.architecture_id != 2 {
        return Err(Diagnostic::new(
            "NOVA8007",
            format!("architecture id {} is not supported; this path supports only id 2", inventory.architecture_id),
        ));
    }
    let hnd = HIDDEN as u64;
    let kv = KV_WIDTH as u64;
    let ffn = FFN_WIDTH as u64;
    let tensor = |name: &str, shape: &[u64]| -> Result<Vec<f32>, FormatError> { tensor_f32(&inventory, &bytes, name, shape) };
    let convert = |r: Result<Vec<f32>, FormatError>| r.map_err(|e| Diagnostic::new(e.code, e.message));
    let mut params = TrainParams {
        embed: convert(tensor("embed.weight", &[VOCAB as u64, hnd]))?,
        final_norm: convert(tensor("final_norm.weight", &[hnd]))?,
        norm_attn: std::array::from_fn(|_| Vec::new()),
        norm_ffn: std::array::from_fn(|_| Vec::new()),
        q: std::array::from_fn(|_| Vec::new()),
        k: std::array::from_fn(|_| Vec::new()),
        v: std::array::from_fn(|_| Vec::new()),
        o: std::array::from_fn(|_| Vec::new()),
        gate: std::array::from_fn(|_| Vec::new()),
        up: std::array::from_fn(|_| Vec::new()),
        down: std::array::from_fn(|_| Vec::new()),
    };
    let mut volume: u64 = params.embed.len() as u64 + params.final_norm.len() as u64;
    for layer in 0..LAYERS {
        params.norm_attn[layer] = convert(tensor(&format!("layers.{layer}.norm.attn.weight"), &[hnd]))?;
        params.norm_ffn[layer] = convert(tensor(&format!("layers.{layer}.norm.ffn.weight"), &[hnd]))?;
        params.q[layer] = convert(tensor(&format!("layers.{layer}.attn.q.weight"), &[hnd, hnd]))?;
        params.k[layer] = convert(tensor(&format!("layers.{layer}.attn.k.weight"), &[kv, hnd]))?;
        params.v[layer] = convert(tensor(&format!("layers.{layer}.attn.v.weight"), &[kv, hnd]))?;
        params.o[layer] = convert(tensor(&format!("layers.{layer}.attn.o.weight"), &[hnd, hnd]))?;
        params.gate[layer] = convert(tensor(&format!("layers.{layer}.ffn.gate.weight"), &[ffn, hnd]))?;
        params.up[layer] = convert(tensor(&format!("layers.{layer}.ffn.up.weight"), &[ffn, hnd]))?;
        params.down[layer] = convert(tensor(&format!("layers.{layer}.ffn.down.weight"), &[hnd, ffn]))?;
        for t in [
            &params.norm_attn[layer],
            &params.norm_ffn[layer],
            &params.q[layer],
            &params.k[layer],
            &params.v[layer],
            &params.o[layer],
            &params.gate[layer],
            &params.up[layer],
            &params.down[layer],
        ] {
            volume += t.len() as u64;
        }
    }
    debug_assert_eq!(volume, PARAMETER_COUNT);
    Ok(params)
}

/// The full logits matrix for `ids` — a forward pass only, for the W3 probe's greedy decoding.
///
/// Row-major `[T, 262]`; every row is the next-token distribution at that position.
/// `NOVA2104` is returned if `ids` is empty.
pub fn forward_logits(params: &TrainParams, ids: &[u32]) -> Result<Vec<f32>, Diagnostic> {
    if ids.is_empty() {
        return Err(Diagnostic::new("NOVA2104", "forward_logits requires at least one token id"));
    }
    let t = ids.len();
    let group = HEADS / KV_HEADS;

    let mut h = vec![0.0f32; t * HIDDEN];
    for (row, &id) in ids.iter().enumerate() {
        let start = id as usize * HIDDEN;
        h[row * HIDDEN..(row + 1) * HIDDEN].copy_from_slice(&params.embed[start..start + HIDDEN]);
    }

    for layer in 0..LAYERS {
        // pre-norm, attention
        let (hn, _) = nova_tensor::dispatch_rms_norm(&h, t, HIDDEN, &params.norm_attn[layer], RMSNORM_EPS, nova_tensor::Policy::Auto)?;
        let q = matmul_forward_with_ok(&hn, &crate::ops::transpose(&params.q[layer], HIDDEN, HIDDEN), t, HIDDEN, HIDDEN)?;
        let k = matmul_forward_with_ok(&hn, &crate::ops::transpose(&params.k[layer], KV_WIDTH, HIDDEN), t, HIDDEN, KV_WIDTH)?;
        let v = matmul_forward_with_ok(&hn, &crate::ops::transpose(&params.v[layer], KV_WIDTH, HIDDEN), t, HIDDEN, KV_WIDTH)?;

        let mut q_rope = vec![0.0f32; t * HIDDEN];
        let mut k_rope = vec![0.0f32; t * KV_WIDTH];
        for row in 0..t {
            let angles = crate::ops::rope_angles(row, HEAD_DIM, ROPE_THETA);
            for head in 0..HEADS {
                let s = row * HIDDEN + head * HEAD_DIM;
                let rotated = crate::ops::rope_apply(&q[s..s + HEAD_DIM], &angles);
                q_rope[s..s + HEAD_DIM].copy_from_slice(&rotated);
            }
            for kv in 0..KV_HEADS {
                let s = row * KV_WIDTH + kv * HEAD_DIM;
                let rotated = crate::ops::rope_apply(&k[s..s + HEAD_DIM], &angles);
                k_rope[s..s + HEAD_DIM].copy_from_slice(&rotated);
            }
        }

        let mut attn_out = vec![0.0f32; t * HIDDEN];
        for head in 0..HEADS {
            let kv = head / group;
            for row in 0..t {
                let mut scores = vec![0.0f32; row + 1];
                for j in 0..=row {
                    let mut dot = 0.0f32;
                    for d in 0..HEAD_DIM {
                        dot += q_rope[row * HIDDEN + head * HEAD_DIM + d]
                            * k_rope[j * KV_WIDTH + kv * HEAD_DIM + d];
                    }
                    scores[j] = dot * 0.25f32;
                }
                let (p, _) = nova_tensor::dispatch_act(&scores, nova_tensor::act_kernels::ActOp::Softmax, nova_tensor::Policy::Auto)?;
                for j in 0..=row {
                    let w = p[j];
                    for d in 0..HEAD_DIM {
                        attn_out[row * HIDDEN + head * HEAD_DIM + d] +=
                            w * v[j * KV_WIDTH + kv * HEAD_DIM + d];
                    }
                }
            }
        }

        let o = matmul_forward_with_ok(&attn_out, &crate::ops::transpose(&params.o[layer], HIDDEN, HIDDEN), t, HIDDEN, HIDDEN)?;
        h = crate::ops::add_rows(&h, &o);

        // pre-norm, SwiGLU
        let (hn2, _) = nova_tensor::dispatch_rms_norm(&h, t, HIDDEN, &params.norm_ffn[layer], RMSNORM_EPS, nova_tensor::Policy::Auto)?;
        let gate = matmul_forward_with_ok(&hn2, &crate::ops::transpose(&params.gate[layer], FFN_WIDTH, HIDDEN), t, HIDDEN, FFN_WIDTH)?;
        let up = matmul_forward_with_ok(&hn2, &crate::ops::transpose(&params.up[layer], FFN_WIDTH, HIDDEN), t, HIDDEN, FFN_WIDTH)?;
        let z = crate::ops::swiglu_forward(&gate, &up);
        let down = matmul_forward_with_ok(&z, &crate::ops::transpose(&params.down[layer], HIDDEN, FFN_WIDTH), t, FFN_WIDTH, HIDDEN)?;
        h = crate::ops::add_rows(&h, &down);
    }

    let (h_f, _) = nova_tensor::dispatch_rms_norm(&h, t, HIDDEN, &params.final_norm, RMSNORM_EPS, nova_tensor::Policy::Auto)?;
    matmul_forward_with_ok(&h_f, &crate::ops::transpose(&params.embed, VOCAB, HIDDEN), t, HIDDEN, VOCAB)
}

fn matmul_forward_with_ok(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f32>, Diagnostic> {
    let mut out = vec![0.0f32; m * n];
    nova_tensor::gemm_blocked(m, k, n, a, b, &mut out, nova_tensor::ReduceOrder::Deterministic)
        .map_err(|error| Diagnostic::new("NOVA2104", format!("the §4-small GEMM refused its operands: {error}")))?;
    Ok(out)
}

/// Hyper-parameters of the training loop.
#[derive(Debug, Clone)]
pub struct TrainConfig {


    /// Learning rate (Adam step size).
    pub lr: f32,
    /// Adam β₁.
    pub beta1: f32,
    /// Adam β₂.
    pub beta2: f32,
    /// Adam ε.
    pub eps: f32,
    /// Total steps (on this corpus: 200).
    pub steps: usize,
    /// Context length (16).
    pub context: usize,
    /// Window advance (16; no overlap).
    pub advance: usize,
}

/// The outcome of a training run — counters only, never published.
#[derive(Debug, Clone)]
pub struct TrainReport {
    /// Per-window losses, in the order the loop took them.
    pub losses: Vec<f32>,
    /// The pre-flight memory plan, when the run went through
    /// [`train_with_plan`]; `None` on the unchanged `train()` path.
    pub plan: Option<crate::budget_plan::TrainingBudget>,
    /// The final ledger accounting after the pre-flight reservation was
    /// released at teardown — `Some` only on the `train_with_plan` path.
    pub ledger_final: Option<nova_budget::LedgerSnapshot>,
}

/// Train `steps` windows of `context` tokens on `ids`, in file order.
/// `ids` must contain at least `context + 1` ids; otherwise `NOVA2104`.
pub fn train(params: &mut TrainParams, ids: &[u32], cfg: &TrainConfig) -> Result<TrainReport, Diagnostic> {
    let mut m = backward::ParamsGrad::zeros();
    let mut v = backward::ParamsGrad::zeros();
    train_resumed(params, ids, cfg, &mut m, &mut v, 0)
}

/// The same training loop as [`train`], entered at `start_step` — the
/// number of Adam updates already applied to `params` (used for bias
/// correction and to replay the deterministic window order).
///
/// This is how a checkpoint resumes **bit for bit**: the caller hands over
/// the saved `params`, the saved Adam `m`/`v` state and the absolute update
/// count; the loop is otherwise byte-identical to [`train`] (same ops, same
/// order, same bias-correction indexing). `cfg.steps` counts the updates to
/// perform in *this* call; `losses` carries this call's losses only.
pub fn train_resumed(
    params: &mut TrainParams,
    ids: &[u32],
    cfg: &TrainConfig,
    m: &mut backward::ParamsGrad,
    v: &mut backward::ParamsGrad,
    start_step: u64,
) -> Result<TrainReport, Diagnostic> {
    if ids.len() <= cfg.context {
        return Err(Diagnostic::new(
            "NOVA2104",
            format!("the corpus holds {} ids; at least {} are needed for one window", ids.len(), cfg.context + 1),
        ));
    }
    let n = ids.len();
    // `targets` needs one id past the window; the last valid start is `n - context - 1`.
    let max_start = n - cfg.context - 1;
    let start_step = usize::try_from(start_step).map_err(|_| {
        Diagnostic::new("NOVA8007", format!("the checkpoint step count {start_step} does not fit a usize"))
    })?;
    // Replay the deterministic (sequential, no-shuffle) window order to reach the
    // cursor at `start_step`. Pure integer arithmetic, identical to the loop's.
    let mut start = 0usize;
    for _ in 0..start_step {
        start += cfg.advance;
        if start > max_start {
            start = 0;
        }
    }
    let mut losses = Vec::with_capacity(cfg.steps);
    let mut step = start_step;
    while step < start_step + cfg.steps {
        let input = &ids[start..start + cfg.context];
        let targets = &ids[start + 1..start + cfg.context + 1];
        // All errors inside the step are refusals to continue, not recoverable states.
        let (loss, grads) = backward::loss_and_grads(params, input, targets)?;
        if !loss.is_finite() {
            return Err(Diagnostic::new(
                "NOVA8004",
                format!("the loss at step {step} is not finite ({loss}); the run is refused"),
            ));
        }
        adam_step(params, &grads, m, v, cfg, step + 1);
        losses.push(loss);
        step += 1;
        start += cfg.advance;
        if start > max_start {
            start = 0;
        }
    }
    Ok(TrainReport { losses, plan: None, ledger_final: None })
}

fn adam_step(
    params: &mut TrainParams,
    grads: &backward::ParamsGrad,
    m: &mut backward::ParamsGrad,
    v: &mut backward::ParamsGrad,
    cfg: &TrainConfig,
    step: usize,
) {
    let p_blocks = param_blocks_mut(params);
    let g_blocks = grads.blocks();
    let m_blocks = m.blocks_mut();
    let v_blocks = v.blocks_mut();
    for ((p, g), (m_block, v_block)) in p_blocks.into_iter().zip(g_blocks).zip(m_blocks.into_iter().zip(v_blocks.into_iter())) {
        for i in 0..p.len() {
            m_block[i] = cfg.beta1 * m_block[i] + (1.0 - cfg.beta1) * g[i];
            v_block[i] = cfg.beta2 * v_block[i] + (1.0 - cfg.beta2) * g[i] * g[i];
            let mhat = m_block[i] / (1.0 - cfg.beta1.powi(step as i32));
            let vhat = v_block[i] / (1.0 - cfg.beta2.powi(step as i32));
            p[i] -= cfg.lr * mhat / (vhat.sqrt() + cfg.eps);
        }
    }
}

fn param_blocks_mut(params: &mut TrainParams) -> Vec<&mut [f32]> {
    // Same block order as `backward::ParamsGrad::blocks` and `blocks_mut`.
    let mut blocks: Vec<&mut [f32]> = Vec::with_capacity(38);
    blocks.push(&mut params.embed);
    blocks.push(&mut params.final_norm);
    let mut norm_attn = params.norm_attn.iter_mut();
    let mut norm_ffn = params.norm_ffn.iter_mut();
    let mut q = params.q.iter_mut();
    let mut k = params.k.iter_mut();
    let mut v = params.v.iter_mut();
    let mut o = params.o.iter_mut();
    let mut gate = params.gate.iter_mut();
    let mut up = params.up.iter_mut();
    let mut down = params.down.iter_mut();
    for _ in 0..LAYERS {
        blocks.push(norm_attn.next().expect("layers match"));
        blocks.push(norm_ffn.next().expect("layers match"));
        blocks.push(q.next().expect("layers match"));
        blocks.push(k.next().expect("layers match"));
        blocks.push(v.next().expect("layers match"));
        blocks.push(o.next().expect("layers match"));
        blocks.push(gate.next().expect("layers match"));
        blocks.push(up.next().expect("layers match"));
        blocks.push(down.next().expect("layers match"));
    }
    blocks
}

/// Train `steps` windows exactly like [`train`], but **planned first**
/// (Phase 7, P7-W5 — the third exit criterion of `ROADMAP.md` Phase 7).
///
/// Before a single step runs, the memory budget of the run is derived
/// arithmetically ([`crate::budget_plan::plan_budget_for_with`]) and the
/// whole plan is reserved against `Process → Session → Model` on a fresh
/// ledger built from `envelope`. A refusal — narrowed to the level that
/// could not accommodate the request, with requested/available/reserved
/// bytes — is returned as `NOVA4001` **before any step executes and
/// before any parameter is touched**.
///
/// On success the reservation is released at teardown (as the generation
/// path tears its sequence down before the report is built) and the plan
/// and the final ledger snapshot are attached to the returned
/// [`TrainReport`]. The training mathematics is byte-identical to
/// [`train`]: the same loop, the same order, the same gradients — only
/// the pre-flight reservation and the teardown differ. The caller builds
/// the envelope; nothing here hardcodes any hardware profile.
pub fn train_with_plan(
    params: &mut TrainParams,
    ids: &[u32],
    cfg: &TrainConfig,
    envelope: &nova_budget::ResourceEnvelope,
) -> Result<TrainReport, Diagnostic> {
    // The plan comes first — the refusal leaves params untouched and stops the run before any step.
    let dataset_bytes = ids.len() as u64 * 4;
    let plan = crate::budget_plan::plan_budget_for_with(params, cfg.context, dataset_bytes);
    let mut ledger = nova_budget::Ledger::with_envelope(envelope);
    let reservation = crate::budget_plan::preflight_reserve(&mut ledger, &plan)
        .map_err(|error| Diagnostic::new("NOVA4001", error.message))?;

    let mut m = backward::ParamsGrad::zeros();
    let mut v = backward::ParamsGrad::zeros();
    let report = train_resumed(params, ids, cfg, &mut m, &mut v, 0);

    // Teardown — release the pre-flight reservation whatever the outcome.
    ledger.release(reservation);
    let ledger_final = Some(ledger.snapshot());
    match report {
        Ok(mut report) => {
            report.plan = Some(plan);
            report.ledger_final = ledger_final;
            Ok(report)
        }
        Err(error) => Err(error),
    }
}

/// The parameter blocks in checkpoint order — `embed`, `final_norm`, then
/// per layer `norm.attn`, `norm.ffn`, `q`, `k`, `v`, `o`, `gate`, `up`, `down`.
/// `pub(crate)` — used by `checkpoint` for the `.nvc` directory.
pub(crate) fn param_blocks_pub(params: &TrainParams) -> Vec<&[f32]> {
    let mut blocks: Vec<&[f32]> = Vec::with_capacity(38);
    blocks.push(&params.embed);
    blocks.push(&params.final_norm);
    for layer in 0..LAYERS {
        blocks.push(&params.norm_attn[layer]);
        blocks.push(&params.norm_ffn[layer]);
        blocks.push(&params.q[layer]);
        blocks.push(&params.k[layer]);
        blocks.push(&params.v[layer]);
        blocks.push(&params.o[layer]);
        blocks.push(&params.gate[layer]);
        blocks.push(&params.up[layer]);
        blocks.push(&params.down[layer]);
    }
    blocks
}

/// Resume a training run from a checkpoint — the §6 resume path.
///
/// Refuses **before any training step** with `NOVA8007` when the checkpoint's
/// optimiser kind or hyper-parameters differ from this run's `TrainConfig`
/// (the resuming run must match the producing run, or an explicit, recorded
/// migration path would be required — none exists here). Architecture
/// mismatches are refused inside [`crate::checkpoint::load_checkpoint`]
/// with `NOVA8007`/`NOVA8004`/`NOVA8009` before any parameter is touched.
pub fn resume_training(
    path: &std::path::Path,
    ids: &[u32],
    cfg: &TrainConfig,
) -> Result<(TrainReport, crate::checkpoint::Checkpoint), Diagnostic> {
    let checkpoint = crate::checkpoint::load_checkpoint(path)?;
    if checkpoint.optimiser_kind != crate::checkpoint::OPTIMISER_KIND_ADAM {
        return Err(Diagnostic::new(
            "NOVA8007",
            format!("the checkpoint's optimiser kind {} is not supported by this resume path (1 = bias-corrected Adam)", checkpoint.optimiser_kind),
        ));
    }
    if checkpoint.beta1 != cfg.beta1 || checkpoint.beta2 != cfg.beta2 || checkpoint.eps != cfg.eps {
        return Err(Diagnostic::new(
            "NOVA8007",
            format!(
                "the checkpoint's optimiser hyper-parameters (beta1 {} beta2 {} eps {}) differ from this run's TrainConfig (beta1 {} beta2 {} eps {}); refusing to resume",
                checkpoint.beta1, checkpoint.beta2, checkpoint.eps, cfg.beta1, cfg.beta2, cfg.eps
            ),
        ));
    }
    let mut params = checkpoint.params;
    let mut m = checkpoint.m;
    let mut v = checkpoint.v;
    let report = train_resumed(&mut params, ids, cfg, &mut m, &mut v, checkpoint.step)?;
    Ok((report, crate::checkpoint::Checkpoint { params, m, v, ..checkpoint }))
}

/// Encode the corpus at `path` with the tokenizer at `tokenizer_path` for the training loop.
pub fn load_encoded_corpus(
    path: &std::path::Path,
    tokenizer_path: &std::path::Path,
) -> Result<Vec<u32>, Diagnostic> {
    let tokenizer = Tokenizer::open(tokenizer_path).map_err(|e| Diagnostic::new(e.code, e.message))?;
    let bytes = fs::read(path)
        .map_err(|e| Diagnostic::new("NOVA8003", format!("corpus cannot be read: {e}")))?;
    Ok(tokenizer.encode(&bytes))
}
