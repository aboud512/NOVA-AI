//! Workspace-boundary conformance for `nova-core` (Phase 5, unit W2).
//!
//! Two jobs:
//!
//! 1. **This crate is clean.** No `unsafe`, no external dependency (only
//!    `std`), no `libc`, no business-logic vocabulary — verified by
//!    scanning the crate's own sources.
//! 2. **The boundary holds everywhere else.** Every other crate's `src/`
//!    tree is scanned for direct operating-system access: `/proc/*`,
//!    `/sys/*`, `std::process::Command`, `std::fs::`, `std::fs::File`,
//!    `std::env::var(`, `std::env::var_os(`. `nova-core` itself is the
//!    only permitted site for those tokens; its own sources are excluded
//!    from job 2. Test trees (`tests/`) are not scanned — tests may manage
//!    their own temporary fixtures.
//!
//! Deliberately allowed outside the boundary (not OS reads):
//! `std::env::temp_dir()`, `std::env::consts::ARCH`, and the
//! `env!` / `option_env!` macros (all compile-time).
//!
//! Doc comments are stripped before the scan: prose about `/proc/` is
//! not a syscall.

use std::path::{Path, PathBuf};

/// The only crate permitted to name these tokens.
const BOUNDARY_CRATE: &str = "nova-core";
/// Tokens that may appear only inside the boundary crate.
///
/// `std::env::var(` and `std::env::var_os(` are covered: an environment
/// read is an OS read. `std::env::temp_dir()` (a path query, not OS data),
/// `std::env::consts::ARCH` (a compile-time constant) and the `env!`/`option_env!`
/// macros (compile-time) are not OS reads and are allowed anywhere.
const FORBIDDEN: &[&str] = &[
    "std::fs::",
    "std::fs::File",
    "std::process::Command",
    "std::env::var(",
    "std::env::var_os(",
    "/proc/",
    "/sys/",
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

/// Strip line and doc comments so prose never trips the scan.
fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(index) = line.find("//") {
            out.push_str(&line[..index]);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

fn collect_src_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("directory is readable") {
        let entry = entry.expect("entry is readable");
        let path = entry.path();
        if path.is_dir() {
            // `src/tests/` is still src; scan it too.
            collect_src_files(&path, out);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_unsafe_in_nova_core() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    assert!(!src.to_string_lossy().contains("NOVA_AUDIT_DISABLED"));
    let mut files = Vec::new();
    collect_src_files(&src, &mut files);
    for path in files {
        let body = strip_comments(&std::fs::read_to_string(&path).expect("source readable"));
        for token in ["unsafe {", "unsafe fn"] {
            assert!(
                !body.contains(token),
                "unexpected `{token}` in {}",
                path.display()
            );
        }
    }
}

#[test]
fn no_external_dependency_in_nova_core() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let text = std::fs::read_to_string(manifest).expect("manifest readable");
    let dependencies = text
        .split("[dependencies]")
        .nth(1)
        .expect("a [dependencies] section");
    let body: String = dependencies
        .lines()
        .take_while(|line| !line.trim_start().starts_with('['))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !body.lines().any(|line| {
            let line = line.trim();
            !line.is_empty() && !line.starts_with('#')
        }),
        "nova-core must depend on nothing but std; found:\n{body}"
    );
}

#[test]
fn no_business_logic_vocabulary_in_nova_core() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_src_files(&src, &mut files);
    let vocabulary = [
        "HP-SKY",
        "HP-LEGACY",
        "HP-TINY",
        "HP-MODERN",
        "HP-ARM",
        "classify",
        "classification",
        "degradation",
        "ladder",
        "fallback",
        "bench",
        "autotune",
    ];
    for path in files {
        let body = strip_comments(&std::fs::read_to_string(&path).expect("source readable"));
        let lower = body.to_lowercase();
        for word in vocabulary {
            assert!(
                !lower.contains(word),
                "business-logic token `{word}` found in {}",
                path.display()
            );
        }
    }
}

#[test]
fn the_boundary_holds_across_the_workspace() {
    let root = workspace_root();
    let crates = root.join("crates");
    let mut violations = Vec::new();

    for crate_entry in std::fs::read_dir(&crates).expect("crates/ is readable") {
        let crate_path = crate_entry.expect("crate entry readable").path();
        if !crate_path.is_dir() {
            continue;
        }
        let crate_name = crate_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_owned();
        if crate_name == BOUNDARY_CRATE {
            continue;
        }
        let src = crate_path.join("src");
        if !src.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect_src_files(&src, &mut files);
        for path in files {
            let body = strip_comments(&std::fs::read_to_string(&path).expect("source readable"));
            for token in FORBIDDEN {
                if body.contains(token) {
                    violations.push(format!("{}: contains `{}`", path.display(), token));
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "direct OS access outside nova-core ({} violation(s)):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn procfs_read_cpuinfo_and_meminfo() {
    // This host publishes /proc/cpuinfo and /proc/meminfo.
    let cpuinfo = nova_core::procfs::cpuinfo().expect("/proc/cpuinfo is readable");
    assert!(cpuinfo.contains("processor") || cpuinfo.contains("model name"));
    let meminfo = nova_core::procfs::meminfo().expect("/proc/meminfo is readable");
    assert!(meminfo.contains("MemTotal"));
    let total = nova_core::procfs::meminfo_field_kb("MemTotal").expect("MemTotal field present");
    assert!(total > 0);
    assert_eq!(meminfo.matches("MemTotal").count(), 1);
}

#[test]
fn cgroup_and_vmrss_functions_do_not_panic_and_return_raw_data() {
    // All raw functions return raw data or None — none may panic.
    // Their exact Some/None outcome depends on the host; only the
    // absence of a panic or a fabricated guess is asserted here.
    let _ = nova_core::cgroup::memory_max();
    let _ = nova_core::cgroup::memory_current();
    let _ = nova_core::cgroup::memory_high();
    let _ = nova_core::cgroup::memory_events();
    let _ = nova_core::cgroup::v1_limit();
    let _ = nova_core::cgroup::v1_usage();
    let _ = nova_core::cgroup::v1_failcnt();
    let _ = nova_core::procfs::vmrss_bytes();
    // The parsers are pure: they answer correctly for documented inputs.
    assert_eq!(nova_core::cgroup::parse_memory_max("2147483648"), Some(2147483648));
    assert_eq!(nova_core::cgroup::parse_memory_max("max"), None);
    assert_eq!(nova_core::cgroup::parse_memory_max("garbage"), None);
    assert_eq!(nova_core::cgroup::parse_memory_current("12345"), Some(12345));
    assert_eq!(nova_core::cgroup::parse_memory_high("max"), None);
    assert_eq!(
        nova_core::cgroup::parse_memory_events("high 3\nmax 7\noom 2\noom_kill 1\n"),
        Some(nova_core::MemoryEvents { high: 3, max: 7, oom: 2, oom_kill: 1 })
    );
    assert_eq!(nova_core::cgroup::parse_vmrss_kb("VmRSS:\t  9372 kB\n"), Some(9372));
    assert_eq!(nova_core::cgroup::parse_v1_limit("2147483648"), Some(2147483648));
    assert_eq!(nova_core::cgroup::parse_v1_failcnt("0"), Some(0));
}

#[test]
fn procfs_version_and_nproc() {
    let version = nova_core::procfs::version().expect("/proc/version is readable");
    assert!(!version.trim().is_empty());
    let nproc = nova_core::procfs::nproc().expect("parallelism is reported");
    assert!(nproc >= 1);
}

#[test]
fn sysfs_cache_attributes() {
    // This host publishes the cpu0 cache descriptors.
    let level = nova_core::sysfs::cache_attribute(0, "level");
    assert!(level.is_some(), "cache index0/level is published on this host");
    assert!(level.unwrap().trim().chars().all(|c| c.is_ascii_digit()));
    let size = nova_core::sysfs::cache_attribute(0, "size");
    assert!(size.is_some(), "cache index0/size is published on this host");
}

#[test]
fn cmd_output_captures_and_refuses() {
    let ok = nova_core::cmd::output(&["echo", "nova-core-echo"]).expect("echo runs");
    assert_eq!(ok, "nova-core-echo");
    // A program that does not exist cannot be captured; None, never a panic.
    assert_eq!(nova_core::cmd::output(&["nova-core-definitely-not-a-program"]), None);
    // A program that exits non-zero cannot be captured; None, never a panic.
    assert_eq!(nova_core::cmd::output(&["false"]), None);
}

#[test]
fn fs_round_trip() {
    let dir = std::env::temp_dir().join(format!("nova-core-test-{}", std::process::id()));
    nova_core::fs::create_dir_all(&dir).expect("directory creates");
    let path = dir.join("roundtrip.bin");
    let payload: &[u8] = &[0xde, 0xad, 0xbe, 0xef, 0x00, 0xff];
    nova_core::fs::write(&path, payload).expect("write");
    let bytes = nova_core::fs::read(&path).expect("read");
    assert_eq!(bytes, payload);
    nova_core::fs::append(&path, &[0x01]).expect("append");
    let bytes = nova_core::fs::read(&path).expect("read after append");
    assert_eq!(bytes, [payload, &[0x01]].concat());
    let text = nova_core::fs::read_to_string(&path);
    assert!(text.is_err() || text.unwrap().len() == bytes.len());
    let _ = std::fs::remove_dir_all(&dir);
}
