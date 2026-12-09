//! Raw readers of `/sys/devices/system/cpu/*` (the sysfs file system).
//!
//! Returns attribute text verbatim. The one caller in the tree
//! (`nova-capabilities`) reads cache descriptors from
//! `/sys/devices/system/cpu/cpu0/cache/index{index}/{attribute}`; this
//! module performs no parsing, no classification and no policy.

/// Reads one attribute of one CPU cache descriptor, verbatim, or `None`
/// when it cannot be read.
///
/// `index` is the cache descriptor index (e.g. `0..8`), `attribute` is
/// the attribute name as the kernel publishes it (e.g. `"level"`,
/// `"type"`, `"size"`).
pub fn cache_attribute(index: usize, attribute: &str) -> Option<String> {
    let path = format!("/sys/devices/system/cpu/cpu0/cache/index{index}/{attribute}");
    std::fs::read_to_string(path).ok()
}
