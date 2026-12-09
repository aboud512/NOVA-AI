//! Raw readers of `/proc/*` (the proc file system).
//!
//! Every function returns raw data only: the file text verbatim, or one
//! kibibyte field as a `u64`. No parsing beyond a single `kB` suffix is
//! performed, and no interpretation is applied — callers decide what the
//! numbers mean (`nova-capabilities`, `nova-runtime`).
//!
//! A file that cannot be read or a field that is absent is `None` — never
//! guessed.

/// Reads `/proc/cpuinfo` verbatim, or `None` when it cannot be read.
pub fn cpuinfo() -> Option<String> {
    std::fs::read_to_string("/proc/cpuinfo").ok()
}

/// Reads `/proc/meminfo` verbatim, or `None` when it cannot be read.
pub fn meminfo() -> Option<String> {
    std::fs::read_to_string("/proc/meminfo").ok()
}

/// Reads `/proc/version` verbatim, or `None` when it cannot be read.
pub fn version() -> Option<String> {
    std::fs::read_to_string("/proc/version").ok()
}

/// Reads one kibibyte field of `/proc/meminfo`, in kibibytes, or `None`
/// when the field is absent or the file cannot be read.
///
/// `field` is the exact key as the kernel prints it, e.g. `"MemTotal"`,
/// `"MemAvailable"`. The value the kernel publishes in kibibytes
/// (`"<n> kB"`) is returned unchanged; this function performs no unit
/// conversion and no policy.
pub fn meminfo_field_kb(field: &str) -> Option<u64> {
    let text = meminfo()?;
    let prefix = format!("{field}:");
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(&prefix) else {
            continue;
        };
        let kibibytes: u64 = rest
            .trim()
            .trim_end_matches(" kB")
            .trim()
            .parse()
            .ok()?;
        return Some(kibibytes);
    }
    None
}

/// The number of logical CPUs available to this process, as the scheduler
/// reports it, or `None` when it cannot be determined.
///
/// Backed by `std::thread::available_parallelism`; no `/proc` is read.
pub fn nproc() -> Option<u64> {
    std::thread::available_parallelism().ok().map(|n| n.get() as u64)
}

/// Reads the process-level `VmRSS` (resident set size) of `/proc/self/status`,
/// in bytes, or `None` when the file cannot be read or the field is absent.
///
/// The kernel publishes `VmRSS:   <n> kB` (kibibytes); the returned value is
/// `<n> * 1024` bytes. This is the process-level counterpart of the cgroup
/// figures — published alongside, never conflated with, the engine's own
/// accounting (`MEMORY_ENGINE_SPEC.md` §5.1).
///
/// ```
/// use nova_core::procfs::vmrss_bytes;
/// let bytes = vmrss_bytes();
/// #[cfg(target_os = "linux")]
/// assert!(bytes.is_some());
/// ```
pub fn vmrss_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = crate::cgroup::parse_vmrss_kb(&text)?;
    kb.checked_mul(1024)
}
