//! Actual `nova run` overflow integration using the real NOVA-1 assets.

#![cfg(feature = "dart-backend")]

use std::process::Command;
use nova_models::qwen2_tokenizer::Qwen2Tokenizer;

mod common;
use common::oversized_body;

/// Resolve a local NOVA-1 asset without a machine-specific absolute path.
/// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
fn nova_model_path_str(file: &str) -> String {
    let dir = std::env::var_os("NOVA_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
        });
    dir.join(file).to_string_lossy().into_owned()
}

#[test]
#[ignore = "actual NOVA-1 resource test; run explicitly in release mode with DART features"]
fn nova_run_rejects_actual_nova1_overflow_before_generation() {
    let tokenizer = Qwen2Tokenizer::load(nova_model_path_str("tokenizer.json"))
        .expect("the actual NOVA-1 tokenizer is required");
    let (body, total) = oversized_body(&tokenizer, 32_768);
    let model = nova_model_path_str("model.nvm");
    let dart = nova_model_path_str("model.dart");
    let tokenizer_path = nova_model_path_str("tokenizer.json");
    let output = Command::new(env!("CARGO_BIN_EXE_nova"))
        .args([
            "run",
            "--model",
            &model,
            "--dart",
            &dart,
            "--tokenizer",
            &tokenizer_path,
            "--prompt",
            &body,
            "--max-tokens",
            "1",
        ])
        .output()
        .expect("nova run must execute");
    assert!(!output.status.success(), "the oversized request must be refused");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("NOVA5014"), "{stderr}");
    assert!(stderr.contains("requested: 32769"), "{stderr}");
    assert!(stderr.contains("maximum: 32768"), "{stderr}");
    assert!(stderr.contains("prompt/session tokens: 32768"), "{stderr}");
    assert!(stderr.contains("requested new tokens: 1"), "{stderr}");
    assert!(stderr.contains("Conversation was preserved"), "{stderr}");
    eprintln!("S008_CLI_RUN error_code=NOVA5014 prompt_tokens={} requested_new_tokens=1 total={} conversation_preserved=true exit={:?}", total, total + 1, output.status.code());
}
