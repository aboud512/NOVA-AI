//! Raw cgroup memory readers — the cgroup data surface of the audited
//! OS boundary.
//!
//! This module reads cgroup v2 (preferred) and cgroup v1 (fallback) memory
//! files and `/proc/self/status` for the process-level `VmRSS` figure.
//! Every function returns raw data or a parsed `u64` — never an
//! interpretation, never a guessed value. A missing file, an unparseable
//! value, or the literal `"max"` (cgroup v2's way of saying "no limit") is
//! `None` — never a fabricated zero.
//!
//! # Reading `cgroup v2`
//!
//! * `memory.max` — the group's memory limit in bytes, or `"max"` (no limit);
//! * `memory.current` — the group's current usage in bytes;
//! * `memory.high` — the group's high watermark in bytes, or `"max"`;
//! * `memory.events` — a `key value` map of counters (`high`, `max`,
//!   `oom`, `oom_kill`).
//!
//! # Reading `cgroup v1` (fallback)
//!
//! * `memory.limit_in_bytes` — `cgroup v1`'s limit, in bytes;
//! * `memory.usage_in_bytes` — `cgroup v1`'s current usage, in bytes;
//! * `memory.failcnt` — the failure counter.
//!
//! All three are read from `/sys/fs/cgroup/memory/*` (the unified-v1
//! layout); on a v2 host these functions return `None`, which is the
//! honest answer.

/// One counter set from `memory.events` (`high`, `max`, `oom`, `oom_kill`).
///
/// Every field is the counter's **lifetime** value as the kernel reports it;
/// this struct does not apply rate limiting or sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryEvents {
    /// `memory.events` `high` — times the high watermark was exceeded.
    pub high: u64,
    /// `memory.events` `max` — times the memory limit was exceeded.
    pub max: u64,
    /// `memory.events` `oom` — times the kernel considered the group OOM.
    pub oom: u64,
    /// `memory.events` `oom_kill` — times a task in the group was OOM-killed.
    pub oom_kill: u64,
}

const CGROUP_V2_ROOT: &str = "/sys/fs/cgroup";
const CGROUP_V1_ROOT: &str = "/sys/fs/cgroup/memory";

/// Parses a cgroup **limit** field: a decimal `u64` (bytes) or the literal
/// `"max"` (no limit) — any other content is `None`.
///
/// `"max"` is treated as *no limit* and returns `None`, because a caller
/// under an unlimited cgroup still wants to probe RAM pressure from
/// meminfo rather than from an ever-meaningless "limit".
///
/// ```
/// use nova_core::cgroup::parse_memory_max;
/// assert_eq!(parse_memory_max("2147483648"), Some(2147483648));
/// assert_eq!(parse_memory_max("max"), None);
/// assert_eq!(parse_memory_max("garbage"), None);
/// ```
pub fn parse_memory_max(text: &str) -> Option<u64> {
    parse_limit_field(text)
}

/// Parses a cgroup **usage** field: a decimal `u64` (bytes). The literal
/// `"max"` (never written by the kernel for these files) and anything else
/// unparseable returns `None`.
///
/// ```
/// use nova_core::cgroup::parse_memory_current;
/// assert_eq!(parse_memory_current("12345"), Some(12345));
/// assert_eq!(parse_memory_current("  12345\n"), Some(12345));
/// ```
pub fn parse_memory_current(text: &str) -> Option<u64> {
    parse_u64_strict(text)
}

/// Parses a cgroup **high watermark** field: a decimal `u64` (bytes) or the
/// literal `"max"` (no limit) — `None` in both unlimited and garbage cases.
///
/// ```
/// use nova_core::cgroup::parse_memory_high;
/// assert_eq!(parse_memory_high("max"), None);
/// assert_eq!(parse_memory_high("1073741824"), Some(1073741824));
/// ```
pub fn parse_memory_high(text: &str) -> Option<u64> {
    parse_limit_field(text)
}

/// Parses `memory.events` `<key> <counter>` lines into [`MemoryEvents`].
///
/// The kernel publishes one `key value` pair per line. Missing or
/// unparseable keys yield `None`; files whose format is not exactly what
/// the kernel publishes are refused rather than guessed.
///
/// ```
/// use nova_core::cgroup::parse_memory_events;
/// let text = "high 3\nmax 7\noom 2\noom_kill 1\n";
/// let events = parse_memory_events(text).unwrap();
/// assert_eq!(events.high, 3);
/// assert_eq!(events.max, 7);
/// assert_eq!(events.oom, 2);
/// assert_eq!(events.oom_kill, 1);
/// ```
pub fn parse_memory_events(text: &str) -> Option<MemoryEvents> {
    let mut high = None;
    let mut max = None;
    let mut oom = None;
    let mut oom_kill = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(value) = parts.next() else {
            return None;
        };
        let parsed: u64 = value.parse().ok()?;
        match key {
            "high" => high = Some(parsed),
            "max" => max = Some(parsed),
            "oom" => oom = Some(parsed),
            "oom_kill" => oom_kill = Some(parsed),
            _ => {}
        }
    }
    Some(MemoryEvents {
        high: high?,
        max: max?,
        oom: oom?,
        oom_kill: oom_kill?,
    })
}

/// Parses the `VmRSS` line (`VmRSS:   <n> kB`) of `/proc/self/status`.
///
/// The value the kernel publishes is in kibibytes (`<n> kB`) and is returned
/// unchanged in kibibytes; no unit conversion is performed here (callers
/// multiply by 1024 when they need bytes — see `vmrss_bytes`).
///
/// ```
/// use nova_core::cgroup::parse_vmrss_kb;
/// assert_eq!(parse_vmrss_kb("VmRSS:\t  9372 kB\n"), Some(9372));
/// assert_eq!(parse_vmrss_kb("VmHWM:\t  9372 kB\n"), None);
/// ```
pub fn parse_vmrss_kb(text: &str) -> Option<u64> {
    let prefix = "VmRSS:";
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(prefix) else {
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

/// Parses a `cgroup v1` limit/usage field: a decimal `u64`.
/// Unparseable content or the literal `"9223372036854771712"` (the kernel's
/// "unlimited" figure) is still a parsed number — `Some(…)`, never guessed.
/// An absent file is the `None` of the IO layer.
pub fn parse_v1_limit(text: &str) -> Option<u64> {
    parse_u64_strict(text)
}

/// Parses a `cgroup v1` usage field: a decimal `u64`. See `parse_v1_limit`.
pub fn parse_v1_usage(text: &str) -> Option<u64> {
    parse_u64_strict(text)
}

/// Parses a `cgroup v1` failure counter: a decimal `u64`. See `parse_v1_limit`.
pub fn parse_v1_failcnt(text: &str) -> Option<u64> {
    parse_u64_strict(text)
}

/// Reads `/sys/fs/cgroup/memory.max`, or `None` when it cannot be read, is
/// the literal `"max"`, or is unparseable.
pub fn memory_max() -> Option<u64> {
    parse_memory_max(&std::fs::read_to_string(format!(
        "{CGROUP_V2_ROOT}/memory.max"
    )).ok()?)
}

/// Reads `/sys/fs/cgroup/memory.current`, or `None` when it cannot be read.
pub fn memory_current() -> Option<u64> {
    parse_memory_current(&std::fs::read_to_string(format!(
        "{CGROUP_V2_ROOT}/memory.current"
    )).ok()?)
}

/// Reads `/sys/fs/cgroup/memory.high`, or `None` when it cannot be read, is
/// the literal `"max"`, or is unparseable.
pub fn memory_high() -> Option<u64> {
    parse_memory_high(&std::fs::read_to_string(format!(
        "{CGROUP_V2_ROOT}/memory.high"
    )).ok()?)
}

/// Reads `/sys/fs/cgroup/memory.events` into a [`MemoryEvents`], or `None`
/// when the file cannot be read or its format is not what the kernel
/// publishes.
pub fn memory_events() -> Option<MemoryEvents> {
    parse_memory_events(&std::fs::read_to_string(format!(
        "{CGROUP_V2_ROOT}/memory.events"
    )).ok()?)
}

/// Reads `cgroup v1`'s `memory.limit_in_bytes`, or `None` when the v1 layout
/// is absent or unreadable.
pub fn v1_limit() -> Option<u64> {
    parse_v1_limit(&std::fs::read_to_string(format!(
        "{CGROUP_V1_ROOT}/memory.limit_in_bytes"
    )).ok()?)
}

/// Reads `cgroup v1`'s `memory.usage_in_bytes`, or `None` when the v1 layout
/// is absent or unreadable.
pub fn v1_usage() -> Option<u64> {
    parse_v1_usage(&std::fs::read_to_string(format!(
        "{CGROUP_V1_ROOT}/memory.usage_in_bytes"
    )).ok()?)
}

/// Reads `cgroup v1`'s `memory.failcnt`, or `None` when the v1 layout is
/// absent or unreadable.
pub fn v1_failcnt() -> Option<u64> {
    parse_v1_failcnt(&std::fs::read_to_string(format!(
        "{CGROUP_V1_ROOT}/memory.failcnt"
    )).ok()?)
}

/// A `u64` strictly: no sign, no suffix, no extra glyphs.
fn parse_u64_strict(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// A **limit** field: decimal `u64` or the literal `"max"` (unlimited → `None`).
fn parse_limit_field(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed == "max" {
        return None;
    }
    parse_u64_strict(trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_memory_max_accepts_digits_and_rejects_max() {
        assert_eq!(parse_memory_max("2147483648"), Some(2147483648));
        assert_eq!(parse_memory_max("max"), None);
        assert_eq!(parse_memory_max(" garbage "), None);
        assert_eq!(parse_memory_max(""), None);
        assert_eq!(parse_memory_max("-1"), None);
        assert_eq!(parse_memory_max("1.5G"), None);
        // overflow of u64
        assert_eq!(parse_memory_max("18446744073709551616"), None);
    }

    #[test]
    fn parse_memory_current_accepts_current_values() {
        assert_eq!(parse_memory_current("0"), Some(0));
        assert_eq!(parse_memory_current("1695288320"), Some(1695288320));
        assert_eq!(parse_memory_current("1695288320\n"), Some(1695288320));
        assert_eq!(parse_memory_current("max"), None);
        assert_eq!(parse_memory_current(" 92378880 "), Some(92378880));
        assert_eq!(parse_memory_current("18446744073709551616"), None);
    }

    #[test]
    fn parse_memory_high_accepts_digits_and_max() {
        assert_eq!(parse_memory_high("1073741824"), Some(1073741824));
        assert_eq!(parse_memory_high("max"), None);
        assert_eq!(parse_memory_high("garbage"), None);
    }

    #[test]
    fn parse_memory_events_parses_the_full_map() {
        let text = "high 3\nmax 7\noom 2\noom_kill 1\n";
        let events = parse_memory_events(text).unwrap();
        assert_eq!(events, MemoryEvents { high: 3, max: 7, oom: 2, oom_kill: 1 });
        // Missing keys → None (refused, never guessed).
        assert_eq!(parse_memory_events("high 3\nmax 7\n"), None);
        assert_eq!(parse_memory_events("high\nmax 7\noom 2\noom_kill 1\n"), None);
        assert_eq!(parse_memory_events(""), None);
        assert_eq!(parse_memory_events("high 3\nmax notanumber\noom 2\noom_kill 1\n"), None);
        assert_eq!(parse_memory_events("high 99999999999999999999\nmax 1\noom 1\noom_kill 1\n"), None);
    }

    #[test]
    fn parse_vmrss_kb_accepts_the_kernel_layout() {
        let text = "Name:\tnova\nVmRSS:\t  9372 kB\nVmHWM:\t  9372 kB\n";
        assert_eq!(parse_vmrss_kb(text), Some(9372));
        assert_eq!(parse_vmrss_kb("VmHWM:\t  9372 kB\n"), None);
        assert_eq!(parse_vmrss_kb(""), None);
        assert_eq!(parse_vmrss_kb("VmRSS:\t  notanumber kB\n"), None);
    }

    #[test]
    fn parse_v1_layout_parses_numbers_only() {
        assert_eq!(parse_v1_limit("2147483648"), Some(2147483648));
        assert_eq!(parse_v1_usage("51200"), Some(51200));
        assert_eq!(parse_v1_failcnt("0"), Some(0));
        assert_eq!(parse_v1_limit(""), None);
        assert_eq!(parse_v1_usage("max"), None);
        assert_eq!(parse_v1_failcnt("garbage"), None);
    }

    #[test]
    fn unlimited_cgroup_max_returns_none_for_limit_fields() {
        assert_eq!(parse_memory_max("max"), None);
        assert_eq!(parse_memory_high("max"), None);
    }
}
