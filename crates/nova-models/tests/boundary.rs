//! Boundary pins for `nova-models`:
//!
//! * no OS surface beyond `std::fs` reads inside this crate — no process,
//!   network, environment or foreign-function interface anywhere in `src/`;
//! * no `unsafe` — and the crate carries `#![forbid(unsafe_code)]`;
//! * the only dependency is `nova-ir` (path dependency); no external crate,
//!   no `libc`;
//! * `std::fs` use is confined to this crate's readers — the only paths a
//!   reader may touch are the one container file the caller names.
//!
//! This test asserts properties of the source tree itself; it is not a
//! capability check and it is not a performance check.

use std::fs;
use std::path::{Path, PathBuf};

fn src_files() -> Vec<PathBuf> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    for entry in fs::read_dir(&src).expect("src directory is readable") {
        let path = entry.expect("readable entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            files.push(path);
        }
    }
    files
}

#[test]
fn sources_contain_no_process_network_or_ffi() {
    let forbidden = [
        "std::process",
        "std::net",
        "std::os",
        "std::ffi",
        "Command",
        "libc",
        "extern crate",
        "mmap",
        "std::env",
        "std::path::PathBuf",
    ];
    for file in src_files() {
        let content = fs::read_to_string(&file).expect("source file is valid UTF-8");
        for token in forbidden {
            assert!(!content.contains(token), "{file:?} contains forbidden token {token:?}");
        }
    }
}

#[test]
fn sources_contain_no_unsafe_tokens() {
    let forbidden = ["unsafe {", "unsafe fn", "unsafe extern", "unsafe impl"];
    for file in src_files() {
        let content = fs::read_to_string(&file).expect("source file is valid UTF-8");
        for token in forbidden {
            assert!(!content.contains(token), "{file:?} contains forbidden token {token:?}");
        }
    }
}

#[test]
fn lib_rs_carries_forbid_unsafe_code() {
    let lib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("lib.rs");
    let content = fs::read_to_string(&lib).expect("lib.rs is readable");
    assert!(content.contains("#![forbid(unsafe_code)]"));
}

#[test]
fn cargo_toml_declares_only_nova_ir() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let content = fs::read_to_string(&manifest).expect("Cargo.toml is readable");

    let mut in_dependencies = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_dependencies = trimmed == "[dependencies]";
            continue;
        }
        if !in_dependencies || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        assert!(
            trimmed.starts_with("nova-ir"),
            "unexpected dependency line in nova-models: {trimmed:?}"
        );
        assert!(trimmed.contains("path"), "nova-ir must be a path dependency: {trimmed:?}");
    }
    assert!(content.contains("[dependencies]"));
    assert!(!content.contains("[dev-dependencies]"), "nova-models has no dev-dependencies");
}
