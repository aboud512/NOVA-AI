//! REPL continuation and history-preservation evidence after NOVA5014.

#![cfg(feature = "dart-backend")]

use std::io::Write;
use std::process::{Command, Stdio};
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
fn repl_continues_after_context_overflow() {
    let tokenizer = Qwen2Tokenizer::load(nova_model_path_str("tokenizer.json"))
        .expect("the actual NOVA-1 tokenizer is required");
    let (body, _) = oversized_body(&tokenizer, 32_768);
    let model = nova_model_path_str("model.nvm");
    let dart = nova_model_path_str("model.dart");
    let tokenizer_path = nova_model_path_str("tokenizer.json");
    let mut child = Command::new(env!("CARGO_BIN_EXE_nova"))
        .args([
            "chat",
            "--model",
            &model,
            "--dart",
            &dart,
            "--tokenizer",
            &tokenizer_path,
            "--max-tokens",
            "1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("nova chat must start");
    let mut input = child.stdin.take().expect("stdin must be available");
    input.write_all(b"hi\n").expect("write valid first turn");
    input.write_all(body.as_bytes()).expect("write oversized second turn");
    input.write_all(b"\nok\n").expect("write valid third turn");
    drop(input); // EOF after the valid follow-up request.
    let output = child.wait_with_output().expect("REPL must finish after EOF");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(output.status.success(), "REPL must continue to a clean EOF: {stderr}");
    assert!(stderr.contains("NOVA5014"), "{stderr}");
    assert!(stderr.contains("Conversation was preserved"), "{stderr}");
    assert!(!stderr.to_lowercase().contains("panic"), "{stderr}");
    let replies = stdout.matches("Nova:").count();
    assert!(replies >= 2, "a valid response must be possible before and after overflow: {stdout}");
    eprintln!("S008_REPL successful_replies={replies} overflow_seen=true status={:?}", output.status.code());
}
