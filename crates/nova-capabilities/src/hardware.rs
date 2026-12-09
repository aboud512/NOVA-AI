//! Hardware detection.
//!
//! The hardware section of the capability document describes **this** machine:
//! its architecture, its CPU, the features it actually offers, the execution
//! tiers usable here, and its memory. Every figure is **detected** — from
//! `std::arch`, from `/proc` and from `/sys` — never assumed and never
//! copied from the example in the specification.
//!
//! # The sources of truth
//!
//! | Fact | Source |
//! |---|---|
//! | CPU features | `std::arch::is_x86_feature_detected!` |
//! | vendor, model, cores, siblings | `/proc/cpuinfo` |
//! | cache sizes | `/sys/devices/system/cpu/cpu0/cache/index*/` |
//! | total and available RAM | `/proc/meminfo` |
//! | kernel | `/proc/version` |
//! | architecture | `std::env::consts::ARCH` |
//!
//! # What is not claimed
//!
//! A figure that cannot be detected is **absent**, not guessed: the cache
//! fields are `null` when the kernel does not publish them, and the profile
//! is `UNKNOWN` when the machine does not match a published profile. Nothing
//! here asserts a performance figure, a throughput, or a capability that was
//! not measured here.
//! # The OS boundary
//!
//! Reads of `/proc` and `/sys` go through `nova-core` (the audited OS
//! boundary, `ADR-0002` §2.2, `ADR-0007` §2.4, `ADR-0010` §2.2); this
//! crate contains no direct `/proc`, `/sys`, `std::fs` or subprocess
//! access.
//!
//! # No `libc`
//!
//! Detection uses the standard library only: `std::arch` for the features,
//! `nova-core` for the `/proc` and `/sys` files, and `std::env` for the
//! architecture. Nothing links a system library (ADR-0010 §2.2).

use std::fmt;

/// The identifier of a hardware profile.
///
/// `HP-SKY` is the profile of the project's reference machine
/// (`BENCHMARK_PLAN.md` §3). `UNKNOWN` is used when a machine does not
/// match any published profile; it is the honest answer, and it is better
/// than attributing another machine's specification to this one.
pub const PROFILE_HP_SKY: &str = "HP-SKY";
/// The identifier used when the machine matches no published profile.
pub const PROFILE_UNKNOWN: &str = "UNKNOWN";

/// The CPU features this crate detects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuFeatures {
    /// SSE2 — guaranteed on x86-64.
    pub sse2: bool,
    /// SSE4.1.
    pub sse41: bool,
    /// AVX.
    pub avx: bool,
    /// AVX2.
    pub avx2: bool,
    /// FMA.
    pub fma: bool,
    /// F16C.
    pub f16c: bool,
    /// AVX-512F.
    pub avx512f: bool,
}

/// The CPU of the machine.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cpu {
    /// The vendor, e.g. `GenuineIntel`.
    pub vendor: String,
    /// The model name, as the kernel publishes it.
    pub model: String,
    /// The number of physical cores.
    pub cores_physical: u32,
    /// The number of logical threads.
    pub threads_logical: u32,
}

/// The cache sizes of the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Caches {
    /// The level-1 data cache size, in bytes.
    pub l1d_bytes: Option<u64>,
    /// The level-2 cache size, in bytes.
    pub l2_bytes: Option<u64>,
    /// The level-3 cache size, in bytes.
    pub l3_bytes: Option<u64>,
}

/// The operating system of the machine.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OperatingSystem {
    /// The kernel name and version, as `/proc/version` publishes it.
    pub kernel: String,
    /// The architecture the kernel runs on.
    pub arch: String,
}

/// The detected hardware of the machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    /// The profile identifier.
    pub profile_id: String,
    /// The architecture, e.g. `x86_64`.
    pub arch: String,
    /// The CPU.
    pub cpu: Cpu,
    /// The detected CPU features.
    pub features: CpuFeatures,
    /// The execution tiers usable here, in ascending order.
    pub tiers: Vec<&'static str>,
    /// The fastest tier usable for a whole workload on this machine.
    pub max_tier: &'static str,
    /// The total physical memory, in bytes.
    pub ram_total_bytes: Option<u64>,
    /// The memory currently available, in bytes.
    pub ram_available_bytes: Option<u64>,
    /// The cache sizes.
    pub cache: Caches,
    /// The operating system.
    pub os: OperatingSystem,
}

impl HardwareProfile {
    /// Detects the hardware of the machine this process runs on.
    ///
    /// Detection never fails: a fact that cannot be read is absent, and the
    /// profile is `UNKNOWN` when the machine matches no published profile.
    pub fn detect() -> HardwareProfile {
        let arch = std::env::consts::ARCH.to_owned();
        let features = detect_features();
        let cpu = detect_cpu();
        let tiers = detect_tiers(&features);
        let max_tier = tiers.last().copied().unwrap_or("scalar");
        let cache = detect_caches();
        let (ram_total_bytes, ram_available_bytes) = detect_memory();
        let os = detect_os(&arch);

        let profile_id = classify_profile(&cpu, &features, ram_total_bytes);

        HardwareProfile {
            profile_id,
            arch,
            cpu,
            features,
            tiers,
            max_tier,
            ram_total_bytes,
            ram_available_bytes,
            cache,
            os,
        }
    }

    /// Whether the machine carries a given CPU feature.
    pub fn has_feature(&self, feature: &str) -> bool {
        match feature {
            "sse2" => self.features.sse2,
            "sse41" => self.features.sse41,
            "avx" => self.features.avx,
            "avx2" => self.features.avx2,
            "fma" => self.features.fma,
            "f16c" => self.features.f16c,
            "avx512f" => self.features.avx512f,
            _ => false,
        }
    }
}

impl fmt::Display for HardwareProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.profile_id, self.arch)
    }
}

/// Detects the CPU features with `std::arch`.
///
/// The x86 feature macros exist only on x86 targets; on other architectures
/// every feature is reported as absent, which is correct — an ARM machine has
/// no AVX2.
fn detect_features() -> CpuFeatures {
    #[cfg(target_arch = "x86_64")]
    {
        CpuFeatures {
            sse2: std::arch::is_x86_feature_detected!("sse2"),
            sse41: std::arch::is_x86_feature_detected!("sse4.1"),
            avx: std::arch::is_x86_feature_detected!("avx"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            f16c: std::arch::is_x86_feature_detected!("f16c"),
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuFeatures::default()
    }
}

/// Detects the CPU description from `/proc/cpuinfo`.
fn detect_cpu() -> Cpu {
    let mut cpu = Cpu::default();
    let Some(text) = nova_core::procfs::cpuinfo() else {
        return cpu;
    };
    let mut processors = 0u32;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "vendor_id" if cpu.vendor.is_empty() => cpu.vendor = value.to_owned(),
            "model name" if cpu.model.is_empty() => cpu.model = value.to_owned(),
            "cpu cores" if cpu.cores_physical == 0 => {
                cpu.cores_physical = value.parse().unwrap_or(0)
            }
            "processor" => processors += 1,
            _ => {}
        }
    }
    if cpu.threads_logical == 0 {
        cpu.threads_logical = processors;
    }
    cpu
}

/// The execution tiers usable on a machine with the given features.
///
/// Scalar is always present; SSE2 is guaranteed on x86-64; AVX2 appears only
/// when detected; AVX-512 appears only on a device that supports it
/// (ADR-0027). NEON is a later platform target and is not claimed here.
fn detect_tiers(features: &CpuFeatures) -> Vec<&'static str> {
    let mut tiers = vec!["scalar"];
    if features.sse2 {
        tiers.push("sse2");
    }
    if features.avx2 {
        tiers.push("avx2");
    }
    if features.avx512f {
        tiers.push("avx512f");
    }
    tiers
}

/// Detects the cache sizes from `/sys/devices/system/cpu/cpu0/cache/index*/`.
///
/// A cache the kernel does not publish is absent rather than guessed.
fn detect_caches() -> Caches {
    let mut caches = Caches::default();
    for index in 0..8 {
        let Some(level) = nova_core::sysfs::cache_attribute(index, "level") else {
            continue;
        };
        let Some(kind) = nova_core::sysfs::cache_attribute(index, "type") else {
            continue;
        };
        let Some(size) = nova_core::sysfs::cache_attribute(index, "size") else {
            continue;
        };
        let Some(bytes) = parse_cache_size(size.trim()) else {
            continue;
        };
        match (level.trim(), kind.trim()) {
            ("1", "Data") => caches.l1d_bytes = Some(bytes),
            ("2", _) => caches.l2_bytes = Some(bytes),
            ("3", _) => caches.l3_bytes = Some(bytes),
            _ => {}
        }
    }
    caches
}

/// Parses a cache size as the kernel publishes it, e.g. `32K`, `256K`, `3072K`.
fn parse_cache_size(text: &str) -> Option<u64> {
    let (number, multiplier) = match text.chars().last()? {
        'K' | 'k' => (&text[..text.len() - 1], 1024u64),
        'M' | 'm' => (&text[..text.len() - 1], 1024 * 1024),
        'G' | 'g' => (&text[..text.len() - 1], 1024 * 1024 * 1024),
        _ => (text, 1),
    };
    number.trim().parse::<u64>().ok().map(|value| value * multiplier)
}

/// Detects the total and available memory from `/proc/meminfo`.
fn detect_memory() -> (Option<u64>, Option<u64>) {
    let Some(text) = nova_core::procfs::meminfo() else {
        return (None, None);
    };
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        // The kernel reports memory in kibibytes.
        let kibibytes: Option<u64> = value
            .trim()
            .trim_end_matches(" kB")
            .trim()
            .parse()
            .ok();
        match key {
            "MemTotal" => total = kibibytes.map(|kib| kib * 1024),
            "MemAvailable" => available = kibibytes.map(|kib| kib * 1024),
            _ => {}
        }
    }
    (total, available)
}

/// Detects the kernel from `/proc/version`.
///
/// The file begins with the kernel name and its version, followed by the
/// build metadata in parentheses — e.g. `Linux version 6.18.55-200.lts...`.
/// Only the leading name-and-version part is kept; the compiler and build
/// identity that follow are not the kernel.
fn detect_os(arch: &str) -> OperatingSystem {
    let kernel = nova_core::procfs::version()
        .map(|text| match text.find('(') {
            Some(index) => text[..index].trim().to_owned(),
            None => text.trim().to_owned(),
        })
        .unwrap_or_default();
    OperatingSystem {
        kernel,
        arch: arch.to_owned(),
    }
}

/// Classifies the machine against the published profiles.
///
/// `HP-SKY` is the reference machine of `BENCHMARK_PLAN.md` §3: a
/// GenuineIntel Core i5-7200U with AVX2 and FMA and **without** AVX-512,
/// and 16 GB of memory. A machine that matches those published
/// characteristics is `HP-SKY`; any other machine is `UNKNOWN`.
///
/// The memory figure is compared with a tolerance, because the kernel
/// reports the installed memory and a machine sold as "16 GB" reports
/// slightly less once the firmware reserves some of it.
fn classify_profile(cpu: &Cpu, features: &CpuFeatures, ram_total_bytes: Option<u64>) -> String {
    let vendor_matches = cpu.vendor == "GenuineIntel";
    let model_matches = cpu.model.contains("i5-7200U");
    let avx2_matches = features.avx2 && features.fma;
    let no_avx512 = !features.avx512f;
    let memory_matches = match ram_total_bytes {
        Some(bytes) => {
            // 16 GB, with a tolerance for what the firmware reserves and
            // for the difference between the decimal and the binary unit.
            let sixteen_gib = 16 * 1024 * 1024 * 1024u64;
            let tolerance = 4 * 1024 * 1024 * 1024u64;
            let lower = sixteen_gib.saturating_sub(tolerance);
            let upper = sixteen_gib + tolerance;
            (lower..=upper).contains(&bytes)
        }
        None => false,
    };

    if vendor_matches && model_matches && avx2_matches && no_avx512 && memory_matches {
        PROFILE_HP_SKY.to_owned()
    } else {
        PROFILE_UNKNOWN.to_owned()
    }
}
