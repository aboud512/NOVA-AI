use nova_models::qwen2_tokenizer::Qwen2Tokenizer;

/// Build a raw user body whose real `nova run` ChatML tokenization has exactly
/// `target` IDs. Repetition uses only IDs emitted by the actual tokenizer.
pub fn oversized_body(tokenizer: &Qwen2Tokenizer, target: usize) -> (String, usize) {
    let base_chat = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n";
    let base_count = tokenizer.encode(base_chat).len();
    // Keep the CLI argument below Linux's per-argument byte limit while still
    // using only text whose IDs are emitted by the actual NOVA-1 tokenizer.
    let filler = tokenizer.encode(" a");
    assert_eq!(filler.len(), 1, "the test fixture requires one filler token");
    assert!(target > base_count, "the target must exceed the base ChatML count");
    let body = " a".repeat(target - base_count);
    let full_chat = format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(tokenizer.encode(&full_chat).len(), target, "the actual tokenizer must produce the exact total");
    (body, target)
}
