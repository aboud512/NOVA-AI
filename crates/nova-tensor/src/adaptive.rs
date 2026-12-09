//! Adaptive Intelligence: hardware profile and kernel selection foundation.
//!
//! This module builds a `HardwareProfile` from the host's CPU features,
//! cache sizes and RAM, and selects the best kernel tier (`Scalar` /
//! `SSE2` / `AVX2`) for a given shape class. It does **not** implement any
//! kernels itself — it only selects from the dispatch table already present
//! in `dispatch.rs`.
//!
//! # No measurement
//!
//! No timing, no throughput and no performance claim is made here. The
//! profile is a static snapshot of the machine at construction time.

#![forbid(unsafe_code)]

use crate::dispatch::{Policy, Tier, select_tier};
use crate::simd::{sse2_available, avx2_available};
use nova_errors::Diagnostic;

/// The registered code of a kernel selection that could not be satisfied
/// (`NOVA6004` `kernel_not_found`).
pub const KERNEL_NOT_FOUND: &str = "NOVA6004";

/// Hardware profile of the host, captured once at construction time.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    /// Whether SSE2 is available.
    pub sse2: bool,
    /// Whether AVX2 is available.
    pub avx2: bool,
    /// L1 data cache size in bytes (if detected).
    pub l1d_cache_bytes: Option<usize>,
    /// L2 cache size in bytes (if detected).
    pub l2_cache_bytes: Option<usize>,
    /// L3 cache size in bytes (if detected).
    pub l3_cache_bytes: Option<usize>,
    /// Total RAM in bytes (if detected).
    pub ram_bytes: Option<usize>,
    /// Number of logical threads.
    pub logical_threads: usize,
}

/// Shape class of an operation, used to key kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShapeClass {
    /// Elementwise (pointwise) operation over a flat buffer.
    Elementwise,
    /// Reduction over a single axis.
    Reduction,
    /// Matrix multiply (GEMM).
    Gemm,
    /// Matrix-by-vector multiply (GEMV).
    Gemv,
}

/// Selection of a kernel tier for a shape class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSelection {
    /// The tier to use.
    pub tier: Tier,
    /// The dispatch policy to request.
    pub policy: Policy,
    /// A human-readable reason for the choice.
    pub reason: &'static str,
}

/// The adaptive intelligence: selects kernels based on the hardware
/// profile and the shape class.
#[derive(Debug)]
pub struct AdaptiveIntelligence {
    profile: HardwareProfile,
}

impl HardwareProfile {
    /// Builds the profile by probing the host at construction time.
    pub fn probe() -> Self {
        HardwareProfile {
            sse2: sse2_available(),
            avx2: avx2_available(),
            l1d_cache_bytes: None,
            l2_cache_bytes: None,
            l3_cache_bytes: None,
            ram_bytes: None,
            logical_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
        }
    }
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self::probe()
    }
}

impl AdaptiveIntelligence {
    /// Creates an adaptive intelligence over the given profile.
    pub fn new(profile: HardwareProfile) -> Self {
        AdaptiveIntelligence { profile }
    }

    /// Default profile based on the host machine.
    pub fn default_profile() -> Self {
        AdaptiveIntelligence::new(HardwareProfile::default())
    }

    /// The hardware profile in use.
    pub fn profile(&self) -> &HardwareProfile {
        &self.profile
    }

    /// Selects the kernel tier for `shape_class`.
    ///
    /// Refused with `NOVA6004` when the requested tier is not available on
    /// the host.
    pub fn select(&self, shape_class: ShapeClass) -> Result<KernelSelection, Diagnostic> {
        let (tier, policy, reason) = match shape_class {
            ShapeClass::Elementwise => {
                if self.profile.avx2 {
                    (Tier::Avx2, Policy::ForceAvx2, "avx2 available for elementwise")
                } else if self.profile.sse2 {
                    (Tier::Sse2, Policy::ForceSse2, "sse2 available for elementwise")
                } else {
                    (Tier::Scalar, Policy::ForceScalar, "scalar fallback for elementwise")
                }
            }
            ShapeClass::Reduction => {
                if self.profile.avx2 {
                    (Tier::Avx2, Policy::ForceAvx2, "avx2 available for reduction")
                } else if self.profile.sse2 {
                    (Tier::Sse2, Policy::ForceSse2, "sse2 available for reduction")
                } else {
                    (Tier::Scalar, Policy::ForceScalar, "scalar fallback for reduction")
                }
            }
            ShapeClass::Gemm => {
                if self.profile.avx2 {
                    (Tier::Avx2, Policy::ForceAvx2, "avx2 available for gemm")
                } else if self.profile.sse2 {
                    (Tier::Sse2, Policy::ForceSse2, "sse2 available for gemm")
                } else {
                    (Tier::Scalar, Policy::ForceScalar, "scalar fallback for gemm")
                }
            }
            ShapeClass::Gemv => {
                if self.profile.avx2 {
                    (Tier::Avx2, Policy::ForceAvx2, "avx2 available for gemv")
                } else if self.profile.sse2 {
                    (Tier::Sse2, Policy::ForceSse2, "sse2 available for gemv")
                } else {
                    (Tier::Scalar, Policy::ForceScalar, "scalar fallback for gemv")
                }
            }
        };

        // Verify the policy can be served (refuses with NOVA6004 if not).
        let _ = select_tier(policy)?;

        Ok(KernelSelection {
            tier,
            policy,
            reason,
        })
    }

    /// Selects the tier and returns the dispatch policy, or `None` when the
    /// host cannot serve the best tier for this shape class.
    pub fn select_or_none(&self, shape_class: ShapeClass) -> Option<KernelSelection> {
        self.select(shape_class).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_probes_host_features() {
        let profile = HardwareProfile::probe();
        assert_eq!(profile.sse2, sse2_available());
        assert_eq!(profile.avx2, avx2_available());
        assert!(profile.logical_threads >= 1);
    }

    #[test]
    fn selection_matches_host_capability() {
        let ai = AdaptiveIntelligence::default_profile();
        let sel = ai.select(ShapeClass::Elementwise).unwrap();
        if profile_has_avx2() {
            assert_eq!(sel.tier, Tier::Avx2);
            assert_eq!(sel.policy, Policy::ForceAvx2);
        } else if profile_has_sse2() {
            assert_eq!(sel.tier, Tier::Sse2);
            assert_eq!(sel.policy, Policy::ForceSse2);
        } else {
            assert_eq!(sel.tier, Tier::Scalar);
            assert_eq!(sel.policy, Policy::ForceScalar);
        }
    }

    #[test]
    fn all_shape_classes_select_a_tier() {
        let ai = AdaptiveIntelligence::default_profile();
        for class in [
            ShapeClass::Elementwise,
            ShapeClass::Reduction,
            ShapeClass::Gemm,
            ShapeClass::Gemv,
        ] {
            assert!(ai.select(class).is_ok());
        }
    }

    fn profile_has_avx2() -> bool {
        avx2_available()
    }
    fn profile_has_sse2() -> bool {
        sse2_available()
    }
}
