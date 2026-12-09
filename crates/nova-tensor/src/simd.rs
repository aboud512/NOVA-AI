//! SIMD capability detection.
//!
//! Detects SSE2 and AVX2 availability via `std::arch::is_x86_feature_detected`.
//! Detection is a pure query: no `unsafe` is used anywhere in this module.
//! The kernel modules (`sse2.rs`, `avx2.rs`) hold the only `unsafe` code in
//! this crate — `#[target_feature]` kernels called through safe wrappers
//! that check availability first (`TENSOR_ENGINE_SPEC.md` §7,
//! `crate::dispatch`).
//!
//! # The `legacy-mode` feature
//!
//! When the crate is built with `--features legacy-mode`, AVX2 is reported
//! as unavailable regardless of the host, simulating an `HP-LEGACY`
//! (Core 2-class, SSE2-only) machine per `BENCHMARK_PLAN.md` §3 / ADR-0025
//! pillar 4. This is a build-time restriction used by the
//! `legacy_simulation` conformance suite; it is never implied by the host
//! at runtime and never enabled by the default build.

#![forbid(unsafe_code)]

/// Whether SSE2 is available on the current host.
pub fn sse2_available() -> bool {
    std::arch::is_x86_feature_detected!("sse2")
}

/// Whether AVX2 is available on the current host.
///
/// Always `false` under the `legacy-mode` feature (HP-LEGACY simulation).
#[cfg(not(feature = "legacy-mode"))]
pub fn avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Whether AVX-512F is available on the current host.
///
/// Always `true` under the `modern-mode` feature (HP-MODERN simulation);
/// `std::arch::is_x86_feature_detected!("avx512f")` otherwise.
///
/// **No AVX-512 kernel exists anywhere in this crate.** This function is a
/// *detection slot* (`ADR-0027`, "AVX-512 — an optional future target"): it
/// exists so the tier architecture can reserve the slot and the tier-selection
/// logic can be exercised — `modern-mode` is a simulation for test and tier
/// machinery only. It never makes an AVX-512 instruction execute.
#[cfg(feature = "modern-mode")]
pub fn avx512f_available() -> bool {
    true
}

/// Whether AVX-512F is available on the current host.
///
/// Always `true` under the `modern-mode` feature (HP-MODERN simulation);
/// `std::arch::is_x86_feature_detected!("avx512f")` otherwise.
#[cfg(not(feature = "modern-mode"))]
pub fn avx512f_available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

/// Whether AVX2 is available on the current host.
///
/// Always `false` under the `legacy-mode` feature (HP-LEGACY simulation).
#[cfg(feature = "legacy-mode")]
pub fn avx2_available() -> bool {
    false
}

/// Whether F16C (half-precision ↔ single-precision conversion) is available.
///
/// F16C is the instruction set the F-6 kernels use to decode eight binary16
/// weights into eight `f32` lanes in one step (`ADR-0032` §3.3, level (i)).
/// Always `false` under the `legacy-mode` feature (HP-LEGACY simulation), so
/// the legacy build never selects an F16C kernel.
#[cfg(not(feature = "legacy-mode"))]
pub fn f16c_available() -> bool {
    std::arch::is_x86_feature_detected!("f16c")
}

/// Whether F16C is available on the current host (HP-LEGACY simulation).
///
/// Always `false` under the `legacy-mode` feature.
#[cfg(feature = "legacy-mode")]
pub fn f16c_available() -> bool {
    false
}

/// Whether FMA is available on the current host (C16 fused INT8 kernel).
/// Always `false` under `legacy-mode` (HP-LEGACY simulation).
#[cfg(not(feature = "legacy-mode"))]
pub fn fma_available() -> bool {
    std::arch::is_x86_feature_detected!("fma")
}

/// Whether FMA is available on the current host (C16 fused INT8 kernel).
#[cfg(feature = "legacy-mode")]
pub fn fma_available() -> bool {
    false
}

/// The SIMD tier selected for execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    /// Scalar reference (always available).
    Scalar,
    /// SSE2 tier (used when detected by the host).
    Sse2,
    /// AVX2 tier (used when detected by the host).
    Avx2,
    /// AVX-512F tier — a **simulation slot** (`modern-mode`).
    ///
    /// Reported by `host_tier()` when `avx512f_available()` holds (always
    /// under the `modern-mode` feature; real detection otherwise). **No
    /// AVX-512 kernel exists in this crate**; the dispatch serves this tier
    /// with the AVX2 kernels. It exists to exercise and document the tier
    /// architecture on an HP-MODERN host — it is not an AVX-512
    /// implementation and carries no performance meaning.
    Avx512f,
}

/// The tier the host supports right now, preferring the widest available
/// SIMD tier: AVX-512F → AVX2 → SSE2 → Scalar.
///
/// Under `legacy-mode` AVX2 is never selected (HP-LEGACY simulation); under
/// `modern-mode` AVX-512F is selected (HP-MODERN simulation). **Nothing in
/// this crate executes an AVX-512 instruction** — the `Avx512f` tier exists
/// for the tier architecture and is served by the AVX2 kernels.
pub fn host_tier() -> SimdTier {
    if avx512f_available() {
        SimdTier::Avx512f
    } else if avx2_available() {
        SimdTier::Avx2
    } else if sse2_available() {
        SimdTier::Sse2
    } else {
        SimdTier::Scalar
    }
}
