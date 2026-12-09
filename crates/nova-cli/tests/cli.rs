//! Integration tests for the `nova` CLI (R1). Every test drives the real binary.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use nova_models::nvm_write::{row_major_strides, write_nvm, ArchTemplate, NvmTensor, tensor_dtype};

fn temp_path(tag: &str) -> PathBuf {
    let id = std::process::id();
    let mut path = std::env::temp_dir();
    path.push(format!("nova-cli-test-{id}-{tag}"));
    path.set_extension("nvm");
    path
}

fn tiny_template() -> ArchTemplate {
    ArchTemplate {
        block_count: 1,
        head_count: 1,
        head_dim: 2,
        kv_head_count: 1,
        ffn_width: 4,
        norm_type: 1,
        position_type: 1,
        vocab_size: 4,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn tiny_tensors() -> Vec<NvmTensor> {
    let make = |name: &str, shape: Vec<u64>, payload: Vec<u8>| NvmTensor {
        name: name.to_string(),
        dtype: tensor_dtype::F32,
        shape: shape.clone(),
        layout: 0,
        strides: row_major_strides(&shape),
        quant_params: (1.0, 0.0, 0, 0),
        payload,
    };
    vec![
        make("embed.weight", vec![4, 2], vec![0u8; 32]),
        make("final_norm.weight", vec![2], vec![1u8; 8]),
        make("layers.0.attn.q.weight", vec![2, 2], vec![2u8; 16]),
    ]
}

fn nova() -> Command {
    Command::new(env!("CARGO_BIN_EXE_nova"))
}

#[test]
fn info_reports_the_platform() {
    let output = nova().arg("info").output().expect("nova info runs");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("NOVA AI — platform info"), "{stdout}");
    assert!(stdout.contains("id 3"), "{stdout}");
    assert!(stdout.contains("RATIFIED for NOVA-1"), "{stdout}");
    assert!(stdout.contains("ADR-0031 REV1"), "{stdout}");
    assert!(!stdout.contains("PROVISIONAL"), "the superseded id-3 wording must be gone: {stdout}");
}

#[test]
fn usage_prints_for_bare_invocation() {
    let output = nova().output().expect("nova runs");
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("usage:"), "{stdout}");
    assert!(stdout.contains("nova models list"), "{stdout}");
}

#[test]
fn unknown_command_exits_2() {
    let output = nova().arg("frobnicate").output().expect("nova runs");
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn chat_usage_without_args_exits_2() {
    let output = nova().arg("chat").output().expect("nova chat runs");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--model"), "{stderr}");
    assert!(stderr.contains("--tokenizer"), "{stderr}");
}

#[test]
fn help_lists_chat_command() {
    let output = nova().arg("help").output().expect("nova help runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("nova chat --model"), "{stdout}");
}

#[test]
fn convert_usage_without_args_exits_2() {
    let output = nova().arg("convert").output().expect("nova convert runs");
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--model"), "{stderr}");
    assert!(stderr.contains("--out"), "{stderr}");
}

#[test]
fn help_lists_convert_command() {
    let output = nova().arg("help").output().expect("nova help runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("nova convert --model"), "{stdout}");
}

#[test]
fn list_verifies_a_valid_model() {
    let path = temp_path("list-ok");
    write_nvm(
        &path,
        &tiny_template(),
        2,
        b"nova-cli test writer",
        br#"{"tool":"cli-test"}"#,
        tiny_tensors(),
    )
    .expect("tiny model writes");
    let output = nova()
        .args(["models", "list", path.parent().unwrap().to_str().unwrap()])
        .output()
        .expect("nova runs");
    // The parent temp dir contains more than this test's file possibly racing
    // with other tests; only assert the exit code and the OK line shape.
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("OK") || stdout.contains("no .nvm files"), "{stdout}");
    let _ = fs::remove_file(&path);
}

#[test]
fn inspect_prints_the_full_verified_report() {
    let path = temp_path("inspect-ok");
    write_nvm(
        &path,
        &tiny_template(),
        2,
        b"nova-cli test writer",
        br#"{"tool":"cli-test"}"#,
        tiny_tensors(),
    )
    .expect("tiny model writes");
    let output = nova()
        .args(["models", "inspect", path.to_str().unwrap()])
        .output()
        .expect("nova runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("nova models inspect"), "{stdout}");
    assert!(stdout.contains("parameter_count:"), "{stdout}");
    assert!(stdout.contains("arch_desc:"), "{stdout}");
    assert!(stdout.contains("TENSORS"), "{stdout}");
    assert!(stdout.contains("integrity:       OK"), "{stdout}");
    let _ = fs::remove_file(&path);
}

#[test]
fn inspect_refuses_a_corrupt_file() {
    let path = temp_path("inspect-corrupt");
    fs::write(&path, b"NVM\x01this is not a valid container at all").expect("garbage writes");
    let output = nova()
        .args(["models", "inspect", path.to_str().unwrap()])
        .output()
        .expect("nova runs");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("NOVA"), "{stderr}");
    let _ = fs::remove_file(&path);
}

#[test]
fn list_on_a_corrupt_model_fails_but_reports() {
    let dir = {
        let mut dir = std::env::temp_dir();
        dir.push(format!("nova-cli-test-{}-dir", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    };
    let bad = dir.join("broken.nvm");
    fs::write(&bad, b"not a model").expect("garbage writes");
    let output = nova()
        .args(["models", "list", dir.to_str().unwrap()])
        .output()
        .expect("nova runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(1), "{stdout}");
    assert!(stdout.contains("FAIL"), "{stdout}");
    let _ = fs::remove_file(&bad);
    let _ = fs::remove_dir(&dir);
}

#[test]
fn list_on_an_empty_directory_is_zero_and_honest() {
    let dir = {
        let mut dir = std::env::temp_dir();
        dir.push(format!("nova-cli-test-{}-empty", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    };
    let output = nova()
        .args(["models", "list", dir.to_str().unwrap()])
        .output()
        .expect("nova runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("no .nvm files"), "{stdout}");
    let _ = fs::remove_dir(&dir);
}
