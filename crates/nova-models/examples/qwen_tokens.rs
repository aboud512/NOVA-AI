//! Print real `encode` outputs for a few sample strings (diagnostics for the
//! HUMAN reviewing the integration; never published).

use nova_models::qwen2_tokenizer::Qwen2Tokenizer;

fn main() {
    let tokenizer = Qwen2Tokenizer::load("NOVA-1/tokenizer.json").expect("the real tokenizer.json loads");
    let samples = [
        "Hello world",
        "The quick brown fox jumps over the lazy dog.",
        "مرحبا بالعالم",
        "النص العربي مكتوب بالكامل بدون تشكيل",
        "Multi\n\nnewlines",
        "digits 0123456789",
    ];
    for text in samples {
        let ids = tokenizer.encode(text);
        let decoded = tokenizer.decode(&ids).expect("decode works");
        println!("{text:?}\n  ids     : {ids:?}\n  decoded : {:?}\n", String::from_utf8_lossy(&decoded));
    }
}
