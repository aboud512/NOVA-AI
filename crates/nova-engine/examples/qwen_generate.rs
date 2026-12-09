//! **The end-to-end native chain on the real fine-tune.**
//!
//! `text → Qwen2Tokenizer → RealModel (Qwen2.5-1.5B, architecture id 3) →
//! generation → text`, entirely inside NOVA — no PyTorch, no llama.cpp, no
//! transformers, no external inference engine anywhere in the path.
//!
//! Local, one-shot probe on one host. **Nothing here is a capability claim,
//! nothing is published, nothing is a benchmark.** The model's output quality
//! is recorded as observed; no claim about it is made or implied.
//!
//! Usage: `qwen_generate [model.nvm] [tokenizer.json]`

use std::time::Instant;

use nova_engine::{RealModel, SamplingConfig};
use nova_models::qwen2_tokenizer::Qwen2Tokenizer;

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

const EOS_IM_END: u32 = 151_645;

fn rss_bytes() -> Option<u64> {
    nova_core::procfs::vmrss_bytes()
}

fn run(model: &RealModel, tokenizer: &Qwen2Tokenizer, label: &str, prompt_body: &str, max_new_tokens: u32) {
    let prompt = format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{prompt_body}<|im_end|>\n<|im_start|>assistant\n"
    );
    let ids = tokenizer.encode(&prompt);
    let started = Instant::now();
    let report = nova_engine::generate_real(model, &ids, &GREEDY, 20261116, max_new_tokens, Some(EOS_IM_END))
        .expect("generation succeeds");
    let elapsed = started.elapsed();
    let prompt_positions = ids.len();
    let new_tokens = &report.tokens[prompt_positions..];
    let text = tokenizer.decode(new_tokens).expect("generated ids decode");
    let eos_hit = new_tokens.last().copied() == Some(EOS_IM_END);
    println!("=== {label} ===");
    println!("prompt positions:        {prompt_positions}");
    println!("new tokens:              {} (eos hit: {eos_hit})", report.decode_steps + 1);
    println!("decode steps:            {}", report.decode_steps);
    println!("elapsed:                 {elapsed:.1?}");
    println!("tokens:                  {new_tokens:?}");
    println!("decoded text:            {}", String::from_utf8_lossy(&text));
    println!();

    // Determinism: a second identical call must produce identical ids.
    let second = nova_engine::generate_real(model, &ids, &GREEDY, 20261116, max_new_tokens, Some(EOS_IM_END))
        .expect("generation succeeds");
    println!("determinism (same seed, same ids): {}", second.tokens == report.tokens);
    println!();
}

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "NOVA-1/model.nvm".to_string());
    let tokenizer_path = std::env::args().nth(2).unwrap_or_else(|| "NOVA-1/tokenizer.json".to_string());
    let english_only = std::env::args().any(|a| a == "--english-only");
    let arabic_only = std::env::args().any(|a| a == "--arabic-only");

    let tokenizer_started = Instant::now();
    let tokenizer = Qwen2Tokenizer::load(&tokenizer_path).expect("the real tokenizer.json loads");
    let tokenizer_elapsed = tokenizer_started.elapsed();
    println!("tokenizer load:          {tokenizer_elapsed:.1?} ({})", tokenizer.load_report().vocab_entries);

    let model_started = Instant::now();
    let model = RealModel::load(&model_path).expect("NOVA-1/model.nvm loads");
    let model_elapsed = model_started.elapsed();
    println!("model load:              {model_elapsed:.1?}");
    println!("weights fingerprint:     {:#018x}", model.fingerprint());
    println!("architecture id:         {}", model.architecture_id());
    println!("rss after model load:    {} bytes", rss_bytes().unwrap_or(0));
    println!();

    if !arabic_only {
        run(&model, &tokenizer, "English — capital of France", "What is the capital of France?", 32);
    }
    if !english_only {
        run(&model, &tokenizer, "Arabic — capital of France", "ما هي عاصمة فرنسا؟", 32);
    }

    println!("done. Caveats: local observation on one host; nothing published; not a capability claim.");
}
