//! The `unsafe` boundary of `nova-tensor` — a conformance scan.
//!
//! The only `unsafe` code in this crate lives in `src/sse2.rs`,
//! `src/avx2.rs`, `src/sse2_f16.rs` and `src/avx2_f16.rs`
//! (`#[target_feature]` intrinsic kernels behind safe wrappers that check CPU
//! availability first; `TENSOR_ENGINE_SPEC.md` §7 §Safety boundary,
//! `ADR-0032` §3.4). This test fails if the *code* of any other module
//! contains an `unsafe` block or `unsafe fn`.
//!
//! Doc comments are not scanned: they may legitimately discuss `unsafe`
//! (e.g. `#![forbid(unsafe_code)]`). Only `unsafe {` and `unsafe fn` tokens
//! are matched.

use std::path::Path;

// C16: `int8_fused_avx2.rs` is a new architecture-specific kernel module
// following the same pattern (`unsafe #[target_feature]` behind a safe
// detection wrapper), so it joins the established allowlist.
const KERNEL_MODULES: [&str; 5] = [
    "sse2.rs", "avx2.rs", "sse2_f16.rs", "avx2_f16.rs", "int8_fused_avx2.rs",
];

#[test]
fn no_unsafe_outside_the_two_kernel_modules() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut offenders = Vec::new();
    for entry in std::fs::read_dir(&src).expect("src/ is readable") {
        let entry = entry.expect("src entry readable");
        let path = entry.path();
        if path.is_dir() {
            // src/tests/** is unit-test code; scanned too.
            for sub in std::fs::read_dir(&path).expect("src/tests/ is readable") {
                let sub = sub.expect("src/tests entry readable").path();
                if sub.extension().and_then(|e| e.to_str()) == Some("rs") {
                    check_file(&sub, &mut offenders);
                }
            }
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            check_file(&path, &mut offenders);
        }
    }
    assert!(
        offenders.is_empty(),
        "unsafe code found outside the two kernel modules: {offenders:?}"
    );
}

fn check_file(path: &Path, offenders: &mut Vec<String>) {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if KERNEL_MODULES.contains(&name) {
        return;
    }
    let content = std::fs::read_to_string(path).expect("file readable");
    // Strip line comments and doc comments so prose never trips the scan.
    let mut body = String::with_capacity(content.len());
    for line in content.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        // Remove trailing line comments naively (sufficient for a scan).
        if let Some(index) = line.find("//") {
            body.push_str(&line[..index]);
        } else {
            body.push_str(line);
        }
        body.push('\n');
    }
    for token in ["unsafe {", "unsafe fn"] {
        if body.contains(token) {
            offenders.push(format!("{}: contains `{token}`", path.display()));
        }
    }
}
