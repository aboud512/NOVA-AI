//! P7-W7 test suite — the focused Q/A curriculum (Phase 7, unit P7-W7).
//!
//! The corpus under test is `docs/fixtures/tiny_corpus_qa.txt` — the
//! greetings/Q&A block copied verbatim from P7-W3. These tests train the
//! §4-shaped random fixture (seed 20260813) **only** on that curriculum.
//! No assertion below is about intelligence, understanding or any
//! capability; the completions the probe prints are corpus-recalled
//! fragments of this fixture model — nothing else.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use nova_models::fixture::{TINY_SEED, build_synthetic_tokenizer};
use nova_models::Tokenizer;
use nova_training::{TrainConfig, forward_logits, load_encoded_corpus, load_params, train};

const REAL_SEED: u64 = 20260813;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp(tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "nova-qa-test-{}-{}-{tag}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    path
}

fn tokenizer_path() -> PathBuf {
    unique_temp("tok.nvt")
}

fn qa_corpus_bytes() -> Vec<u8> {
    fs::read(qa_path()).expect("the qa fixture is committed")
}

fn qa_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("fixtures")
        .join("tiny_corpus_qa.txt")
}

fn load_qa_ids() -> Vec<u32> {
    let tok = tokenizer_path();
    fs::write(&tok, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    let ids = load_encoded_corpus(&qa_path(), &tok).expect("the qa corpus encodes");
    let _ = fs::remove_file(&tok);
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

#[test]
fn training_on_qa_corpus_reduces_loss() {
    let ids = load_qa_ids();
    let mut params = load_params(REAL_SEED).expect("fixture loads");
    let report = train(&mut params, &ids, &config(400)).expect("the qa corpus trains");
    let first = report.losses[0];
    let last = *report.losses.last().expect("the qa corpus produced losses");
    assert!(
        first > 1.5 * last,
        "loss must fall materially over the run (first {first:.4} > 1.5 × last {last:.4})"
    );
}

#[test]
fn qa_loss_is_finite_and_deterministic() {
    let ids = load_qa_ids();
    let mut params_a = load_params(REAL_SEED).expect("fixture loads");
    let mut params_b = load_params(REAL_SEED).expect("fixture loads");
    let a = train(&mut params_a, &ids, &config(200)).expect("run 1 completes");
    let b = train(&mut params_b, &ids, &config(200)).expect("run 2 completes");
    assert!(a.losses.iter().all(|l| l.is_finite()), "no NaN/Inf in the loss sequence");
    assert_eq!(a.losses.len(), b.losses.len());
    for (x, y) in a.losses.iter().zip(&b.losses) {
        assert_eq!(x.to_bits(), y.to_bits(), "same seed ⇒ identical losses bit for bit");
    }
}

#[test]
fn qa_probe_prints_completions_literally() {
    // The behaviour the example promises: after a fixed-seed short run the
    // greedy decoder emits *something* for the three mandated prompts. No
    // assertion on the content — the completions are not a capability, and
    // this test asserts none.
    let ids = load_qa_ids();
    let mut params = load_params(REAL_SEED).expect("fixture loads");
    let _ = train(&mut params, &ids, &config(50)).expect("the qa corpus trains");

    let tok = tokenizer_path();
    fs::write(&tok, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    let tokenizer = Tokenizer::open(&tok).expect("the temp tokenizer opens");

    for prompt in ["who are you ?\n", "ما اسمك؟\n", "hello\n"] {
        let mut ids = tokenizer.encode(prompt.as_bytes());
        let mut emitted = String::new();
        for _ in 0..32 {
            let logits = forward_logits(&params, &ids).expect("forward logits");
            let row = &logits[(ids.len() - 1) * 262..ids.len() * 262];
            let next = row
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as u32)
                .expect("at least one logit");
            if next == 261 {
                break;
            }
            ids.push(next);
            if next < 256 {
                emitted.push(char::from(next as u8));
                if next == 46 || next == 10 {
                    break;
                }
            } else {
                let decoded = tokenizer.decode(&[next]).expect("decode one id");
                emitted.push_str(&String::from_utf8_lossy(&decoded));
            }
        }
        assert!(!emitted.is_empty(), "the greedy decoder must emit at least one byte for {prompt:?}");
    }
    let _ = fs::remove_file(&tok);
}

#[test]
fn qa_corpus_builds_and_encodes() {
    // The QA fixture itself is internally consistent: it builds, it
    // encodes losslessly, and the latin and arabic Q/A blocks are both
    // present and both load.
    let bytes = qa_corpus_bytes();
    assert!(!bytes.is_empty(), "the qa fixture is committed and non-empty");

    let tok = tokenizer_path();
    fs::write(&tok, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    let tokenizer = Tokenizer::open(&tok).expect("the temp tokenizer opens");

    let ids = tokenizer.encode(&bytes);
    let decoded = tokenizer.decode(&ids).expect("the qa corpus decodes losslessly");
    assert_eq!(decoded, bytes, "byte-level BPE round-trips the qa corpus exactly");
    let _ = fs::remove_file(&tok);

    let text = String::from_utf8(bytes).expect("the qa fixture is utf-8");
    assert!(text.contains("who are you ?"), "the latin Q/A block is present, copied verbatim from P7-W3");
    assert!(text.contains("من أنت؟"), "the arabic Q/A block is present, copied verbatim from P7-W3");
    assert!(text.contains("i am nova-1 ."), "the latin nova-1 answer is present");
    assert!(text.contains("اسمي نوفا-1 ."), "the arabic nova-1 answer is present");
}
