//! Shared helpers for the ignored, evidence-producing DART tests.
//!
//! Evidence locations are resolved at run time instead of being hard-coded to
//! one user's home directory. Nothing here writes into `NOVA-1/` or into the
//! Cargo target directory.

// Shared by several integration-test binaries; each uses a different subset.
#![allow(dead_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Resolve the evidence root.
///
/// Precedence:
/// 1. `NOVA_EVIDENCE_DIR` when set and non-empty;
/// 2. `$HOME/.local/share/nova/evidence` when `HOME` is set and non-empty;
/// 3. `<system temp>/nova-evidence`.
///
/// The pure signature keeps the precedence testable without mutating the
/// process environment.
pub fn resolve_evidence_root(explicit: Option<OsString>, home: Option<OsString>) -> PathBuf {
    if let Some(dir) = explicit.filter(|dir| !dir.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(home) = home.filter(|home| !home.is_empty()) {
        return PathBuf::from(home).join(".local/share/nova/evidence");
    }
    std::env::temp_dir().join("nova-evidence")
}

/// The evidence root for this process.
pub fn evidence_root() -> PathBuf {
    resolve_evidence_root(std::env::var_os("NOVA_EVIDENCE_DIR"), std::env::var_os("HOME"))
}

/// One evidence file under `suite`, keeping the per-test/per-experiment layout.
pub fn resolve_evidence_file(root: &Path, suite: &str, file: &str) -> PathBuf {
    root.join(suite).join(file)
}

/// The path of one evidence file, creating its suite directory first.
pub fn evidence_file(suite: &str, file: &str) -> PathBuf {
    let path = resolve_evidence_file(&evidence_root(), suite, file);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("evidence directory creates");
    }
    path
}
