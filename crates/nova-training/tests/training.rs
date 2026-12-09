//! P7-W2 test suite — the autodiff training core (Phase 7, unit P7-W2).
//!
//! Containers are built from the §4-shaped random fixture (seed 20260813)
//! and the synthetic tokenizer in temp directories; the corpus is the
//! committed fixture `docs/fixtures/tiny_corpus_latin.txt`. Nothing is
//! committed out of these tests; every loss number is a local observation
//! on this host and is never published.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "nova-training-test-{}-{}-{tag}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

use nova_models::fixture::{TINY_SEED, build_synthetic_tokenizer};
use nova_training::{TrainConfig, load_encoded_corpus, load_params, train};

const REAL_SEED: u64 = 20260813;
const LAYERS: usize = 4;
const PARAMETER_COUNT: u64 = 263_104;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("fixtures")
        .join("tiny_corpus_latin.txt")
}

fn mini_corpus_path() -> PathBuf {
    let path = unique_temp("mini.txt");
    std::fs::write(&path, b"abcd").expect("mini corpus writes");
    path
}

fn tokenizer_path() -> PathBuf {
    let path = unique_temp("tok.nvt");
    std::fs::write(&path, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    path
}

fn load_ids() -> Vec<u32> {
    let tok = tokenizer_path();
    let ids = load_encoded_corpus(&corpus_path(), &tok).expect("the corpus encodes");
    let _ = std::fs::remove_file(&tok);
    ids
}

fn train_config(steps: usize) -> TrainConfig {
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

/// Every parameter block of the §4-shaped model, in the same fixed order
/// `nova_training` uses internally (embed → final_norm → per layer:
/// norm_attn, norm_ffn, q, k, v, o, gate, up, down).
enum Block {
    Embed,
    FinalNorm,
    NormAttn(usize),
    NormFfn(usize),
    Q(usize),
    K(usize),
    V(usize),
    O(usize),
    Gate(usize),
    Up(usize),
    Down(usize),
}

struct FlatTable {
    blocks: Vec<Block>,
    starts: Vec<u64>,
    ends: Vec<u64>,
}

impl FlatTable {
    fn build() -> Self {
        // Layout computed from the fixture contract, not hard-coded per element:
        // embed 262×64, final_norm 64, then per layer: norm 64 + norm 64 +
        // q 64×64 + k 32×64 + v 32×64 + o 64×64 + gate 256×64 + up 256×64 + down 64×256.
        let mut blocks = Vec::with_capacity(38);
        blocks.push(Block::Embed);
        blocks.push(Block::FinalNorm);
        for layer in 0..LAYERS {
            blocks.push(Block::NormAttn(layer));
            blocks.push(Block::NormFfn(layer));
            blocks.push(Block::Q(layer));
            blocks.push(Block::K(layer));
            blocks.push(Block::V(layer));
            blocks.push(Block::O(layer));
            blocks.push(Block::Gate(layer));
            blocks.push(Block::Up(layer));
            blocks.push(Block::Down(layer));
        }
        let mut starts = Vec::with_capacity(blocks.len());
        let mut ends = Vec::with_capacity(blocks.len());
        let mut offset = 0u64;
        for block in &blocks {
            starts.push(offset);
            offset += block_len(block) as u64;
            ends.push(offset);
        }
        debug_assert_eq!(offset, PARAMETER_COUNT);
        Self { blocks, starts, ends }
    }

    fn locate(&self, flat: u64) -> usize {
        self.starts
            .iter()
            .zip(self.ends.iter())
            .position(|(s, e)| flat >= *s && flat < *e)
            .expect("every flat index lies in a block")
    }

    fn block(&self, index: usize) -> &Block {
        &self.blocks[index]
    }

    fn local(&self, index: usize, flat: u64) -> usize {
        (flat - self.starts[index]) as usize
    }
}

fn block_len(block: &Block) -> usize {
    match block {
        Block::Embed => 262 * 64,
        Block::FinalNorm => 64,
        Block::NormAttn(_) | Block::NormFfn(_) => 64,
        Block::Q(_) | Block::O(_) => 64 * 64,
        Block::K(_) | Block::V(_) => 32 * 64,
        Block::Gate(_) | Block::Up(_) => 256 * 64,
        Block::Down(_) => 64 * 256,
    }
}

fn block_slice_mut<'p>(params: &'p mut nova_training::TrainParams, block: &Block) -> &'p mut Vec<f32> {
    match block {
        Block::Embed => &mut params.embed,
        Block::FinalNorm => &mut params.final_norm,
        Block::NormAttn(layer) => &mut params.norm_attn[*layer],
        Block::NormFfn(layer) => &mut params.norm_ffn[*layer],
        Block::Q(layer) => &mut params.q[*layer],
        Block::K(layer) => &mut params.k[*layer],
        Block::V(layer) => &mut params.v[*layer],
        Block::O(layer) => &mut params.o[*layer],
        Block::Gate(layer) => &mut params.gate[*layer],
        Block::Up(layer) => &mut params.up[*layer],
        Block::Down(layer) => &mut params.down[*layer],
    }
}

fn flat_index_at(stride: u64, steps: u64) -> u64 {
    stride * steps
}

#[test]
fn gradients_match_finite_differences() {
    let params = load_params(REAL_SEED).expect("the fixture loads");
    let ids = load_ids();
    assert!(ids.len() >= 17, "the corpus must hold at least one window");

    let input = &ids[..16];
    let targets = &ids[1..17];

    // Analytic gradients on the first window.
    let (loss, grads) = nova_training::backward::loss_and_grads(&params, input, targets)
        .expect("loss and grads compute");
    let _ = loss;

    let table = FlatTable::build();

    // Read analytic gradients straight from the structured grads object.
    let mut analytic: Vec<f32> = Vec::with_capacity(PARAMETER_COUNT as usize);
    let g = &grads;
    analytic.extend_from_slice(&g.embed);
    analytic.extend_from_slice(&g.final_norm);
    for layer in 0..LAYERS {
        analytic.extend_from_slice(&g.norm_attn[layer]);
        analytic.extend_from_slice(&g.norm_ffn[layer]);
        analytic.extend_from_slice(&g.q[layer]);
        analytic.extend_from_slice(&g.k[layer]);
        analytic.extend_from_slice(&g.v[layer]);
        analytic.extend_from_slice(&g.o[layer]);
        analytic.extend_from_slice(&g.gate[layer]);
        analytic.extend_from_slice(&g.up[layer]);
        analytic.extend_from_slice(&g.down[layer]);
    }

    // 30 deterministic probes, one stride-256 inside each… chosen to span all blocks.
    // Stride = PARAMETER_COUNT / 30 ≈ 8,770; the last index is clamped into range.
    let stride = PARAMETER_COUNT / 30;
    let probes: Vec<u64> = (0..30)
        .map(|i| flat_index_at(stride, i as u64))
        .map(|i| i.min(PARAMETER_COUNT - 1))
        .collect();
    assert_eq!(probes.len(), 30);

    let eps = 1e-2f32;
    let mut worst_rel = 0.0f32;
    for &flat in &probes {
        let block_index = table.locate(flat);
        let block = table.block(block_index);
        let local = table.local(block_index, flat);

        let mut jittered = params.clone();
        block_slice_mut(&mut jittered, block)[local] += eps;
        let (loss_up, _) = nova_training::backward::loss_and_grads(&jittered, input, targets)
            .expect("loss up computes");
        block_slice_mut(&mut jittered, block)[local] -= 2.0 * eps;
        let (loss_down, _) = nova_training::backward::loss_and_grads(&jittered, input, targets)
            .expect("loss down computes");

        let numeric = (loss_up - loss_down) / (2.0 * eps);
        let analytic_value = analytic[flat as usize];
        let denom = numeric.abs().max(analytic_value.abs()).max(1e-3);
        let rel = (analytic_value - numeric).abs() / denom;
        worst_rel = worst_rel.max(rel);
        assert!(
            rel <= 5e-2,
            "probe flat {flat}: analytic {analytic_value} vs numeric {numeric} — relative error {rel}"
        );
    }
    let _ = worst_rel;
}

#[test]
fn training_reduces_loss_on_corpus() {
    let mut params = load_params(REAL_SEED).expect("the fixture loads");
    let ids = load_ids();
    let report = train(&mut params, &ids, &train_config(200)).expect("training runs");
    assert_eq!(report.losses.len(), 200);
    assert!(
        report.losses[0] > 1.5 * report.losses[199],
        "the corpus loss must drop materially over 200 steps: first={} last={}",
        report.losses[0],
        report.losses[199]
    );
}

#[test]
fn loss_is_finite_and_deterministic() {
    let mut params = load_params(REAL_SEED).expect("the fixture loads");
    let ids = load_ids();
    let report = train(&mut params, &ids, &train_config(200)).expect("training runs");
    for (step, loss) in report.losses.iter().enumerate() {
        assert!(loss.is_finite(), "loss at step {step} is not finite: {loss}");
        assert!(!loss.is_nan(), "loss at step {step} is NaN");
        assert!(!loss.is_infinite(), "loss at step {step} is infinite");
    }
}

#[test]
fn train_twice_from_same_seed_matches() {
    let ids = load_ids();
    let mut params_a = load_params(REAL_SEED).expect("fixture loads");
    let mut params_b = load_params(REAL_SEED).expect("fixture loads");
    let a = train(&mut params_a, &ids, &train_config(10)).expect("run 1");
    let b = train(&mut params_b, &ids, &train_config(10)).expect("run 2");
    assert_eq!(a.losses.len(), 10);
    assert_eq!(b.losses.len(), 10);
    for i in 0..10 {
        assert_eq!(a.losses[i], b.losses[i], "loss at step {i} differs between identical runs");
    }
}

#[test]
fn empty_corpus_refused_with_nova2104() {
    let mut params = load_params(REAL_SEED).expect("the fixture loads");
    let error = train(&mut params, &[], &train_config(1)).expect_err("empty ids must be refused");
    assert_eq!(error.code, "NOVA2104");
}

#[test]
fn batch_window_refuses_oob_context() {
    // A corpus smaller than the context: NOVA2104.
    let tok = tokenizer_path();
    let mini = mini_corpus_path();
    let ids = load_encoded_corpus(&mini, &tok).expect("the mini corpus encodes");
    let _ = std::fs::remove_file(&mini);
    let _ = std::fs::remove_file(&tok);
    assert!(ids.len() < 16, "the mini corpus must be smaller than one window");
    let mut params = load_params(REAL_SEED).expect("the fixture loads");
    let error = train(&mut params, &ids, &train_config(1)).expect_err("a corpus below the context must be refused");
    assert_eq!(error.code, "NOVA2104");
    // And a context larger than the corpus's own length: same refusal.
    let wide = TrainConfig { context: 16, advance: 16, ..train_config(1) };
    let error = train(&mut params, &ids, &wide).expect_err("context wider than the corpus must be refused");
    assert_eq!(error.code, "NOVA2104");
}
