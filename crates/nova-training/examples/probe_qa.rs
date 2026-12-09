//! **EXAMPLE — focused Q&A curriculum probe (P7-W7).** Displays three greedy
//! completions from the §4-shaped random-weight fixture (architecture id `2`,
//! seed 20260813) trained **only** on the focused Q/A curriculum in
//! `docs/fixtures/tiny_corpus_qa.txt` (the greetings/Q&A block copied
//! verbatim from P7-W3 — no added, no removed lines).
//!
//! Every completion printed below is a **corpus-recalled completion from a
//! random-weight model trained on this fixture** — this is **not**
//! intelligence, **not** understanding, **not** any capability of any kind.
//! The corpus is a path sample authored in-tree; the model carries no
//! knowledge and no ability to reason about any of these phrases.
//!
//! Run with:
//! `cargo run --offline -p nova-training --example probe_qa`

use std::fs;
use std::path::PathBuf;

use nova_models::fixture::{TINY_SEED, build_synthetic_tokenizer};
use nova_models::Tokenizer;
use nova_training::{TrainConfig, TrainParams, forward_logits, load_encoded_corpus, load_params, train};

const SEED: u64 = 20260813;
const STEPS: usize = 5000;

fn temp_tokenizer_path() -> PathBuf {
    let path = std::env::temp_dir().join(format!("nova-p7w7-probe-tok-{}.nvt", std::process::id()));
    fs::write(&path, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    path
}

fn greedy_completion(params: &TrainParams, tokenizer: &Tokenizer, prompt: &str, max_new: usize) -> Vec<u8> {
    let mut ids = tokenizer.encode(prompt.as_bytes());
    let mut emitted: Vec<u8> = Vec::with_capacity(64);
    for _ in 0..max_new {
        let logits = forward_logits(params, &ids).expect("forward logits");
        let row = &logits[(ids.len() - 1) * 262..ids.len() * 262];
        let next = row
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .expect("at least one logit");
        if next == 261 {
            break; // <eos>
        }
        ids.push(next);
        if next < 256 {
            emitted.push(next as u8);
            if next == 46 || next == 10 {
                // '.' or '\n'
                break;
            }
        } else {
            let decoded = tokenizer.decode(&[next]).expect("decode one id");
            emitted.extend_from_slice(&decoded);
        }
    }
    emitted
}

fn main() {
    let params = load_params(SEED).expect("fixture loads");
    let tok_path = temp_tokenizer_path();
    let qa_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("fixtures")
        .join("tiny_corpus_qa.txt");
    let qa_ids = load_encoded_corpus(&qa_path, &tok_path).expect("qa corpus encodes");
    let _ = fs::remove_file(&tok_path);

    let cfg = TrainConfig {
        lr: 3e-3,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        steps: STEPS,
        context: 16,
        advance: 16,
    };
    let mut params = params;
    let report = train(&mut params, &qa_ids, &cfg).expect("training runs");
    let first = report.losses.first().copied().unwrap_or(f32::NAN);
    let last = report.losses.last().copied().unwrap_or(f32::NAN);

    println!("P7-W7 — focused Q/A curriculum probe (random-weight §4-shaped model)");
    println!("seed                         : {SEED}");
    println!("corpus                       : tiny_corpus_qa.txt (Q/A block only, copied verbatim from P7-W3)");
    println!("corpus size                  : {} tokens", qa_ids.len());
    println!("train_steps                  : {STEPS}");
    println!("train_loss_first / last      : {first:.6} / {last:.6}   (local observation on this host — not published)");
    println!();
    println!("PROMPT COMPLETIONS — corpus-recalled sequence from this fixture model.");
    println!("These are NOT intelligence, NOT understanding, NOT any capability.");
    println!();

    let prompts = [
        ("who are you ?\n", "English greeting block"),
        ("ما اسمك؟\n", "Arabic greeting block"),
        ("hello\n", "English hello block"),
    ];
    for (prompt, label) in prompts {
        let tok_path = temp_tokenizer_path();
        let tok = Tokenizer::open(&tok_path).expect("fixture tokenizer opens");
        let completion = greedy_completion(&params, &tok, prompt, 32);
        let _ = fs::remove_file(&tok_path);
        let printed = String::from_utf8_lossy(&completion);
        println!("[{label}]");
        println!("prompt  : {prompt:?}");
        println!("completion: {printed:?}");
        println!();
    }

    println!("memorized corpus output — not intelligence, not capability — nothing published");
    println!("Phase 8 remains closed.");
}
