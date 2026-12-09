//! Resolver tests for the evidence location used by the ignored DART tests.

mod common;

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use common::{resolve_evidence_file, resolve_evidence_root};

#[test]
fn explicit_override_wins_over_home() {
    assert_eq!(
        resolve_evidence_root(
            Some(OsString::from("/custom/evidence")),
            Some(OsString::from("/home/someone")),
        ),
        PathBuf::from("/custom/evidence")
    );
}

#[test]
fn home_is_the_fallback_without_an_override() {
    assert_eq!(
        resolve_evidence_root(None, Some(OsString::from("/home/someone"))),
        PathBuf::from("/home/someone/.local/share/nova/evidence")
    );
}

#[test]
fn empty_values_are_ignored() {
    assert_eq!(
        resolve_evidence_root(Some(OsString::new()), Some(OsString::from("/home/someone"))),
        PathBuf::from("/home/someone/.local/share/nova/evidence")
    );
}

#[test]
fn temp_is_the_last_resort_and_is_never_the_cargo_target() {
    let root = resolve_evidence_root(None, None);
    assert!(root.ends_with("nova-evidence"), "{}", root.display());
    assert_eq!(root, std::env::temp_dir().join("nova-evidence"));
}

#[test]
fn evidence_is_organised_per_suite_and_file() {
    assert_eq!(
        resolve_evidence_file(Path::new("/evidence"), "C12", "accuracy_full.json"),
        PathBuf::from("/evidence/C12/accuracy_full.json")
    );
}
