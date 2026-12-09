//! Execution tiers and their semantic order (ADR-0027).
//!
//! A tier is a level of numerical implementation. The set is fixed:
//! Scalar, SSE2, AVX2, AVX-512 and NEON. Their **semantic order** is
//!
//! ```text
//! Scalar  →  SSE2  →  AVX2  →  AVX-512  →  NEON
//! ```
//!
//! Scalar is the reference implementation for every operation; SSE2 is the
//! guaranteed x86-64 baseline; AVX2 is the detected optimised path;
//! AVX-512 is an **optional future** target and is out of scope for phases
//! 1–9; NEON is the ARM64 target of Phase 10.
//!
//! The order is a property of the *vocabulary*, not of a machine. Which tiers
//! a given machine actually offers is detected at run time and published in
//! the capability document's `hardware.tiers` (`AGENT_CAPABILITY_DISCOVERY_SPEC.md`
//! §3.2). AVX-512 and NEON are separate architectures, so their relative
//! position in this ordering is a naming convention for "later target", not a
//! claim that one runs on the other's hardware.
//!
//! The mandatory fallback chain is AVX2 → SSE2 → Scalar: an unknown or
//! mis-detected CPU degrades and never crashes.

/// An execution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// The Scalar reference implementation for every operation. Always
    /// available.
    Scalar,
    /// The SSE2 optimised baseline. Guaranteed on x86-64.
    Sse2,
    /// The AVX2 optimised path, with FMA. Present only when detected.
    Avx2,
    /// The AVX-512 optional future target. Out of scope for phases 1–9.
    Avx512f,
    /// The ARM64 NEON target. A Phase 10 item.
    Neon,
}

impl Tier {
    /// Every tier, in semantic order.
    pub const ALL: [Tier; 5] = [
        Tier::Scalar,
        Tier::Sse2,
        Tier::Avx2,
        Tier::Avx512f,
        Tier::Neon,
    ];

    /// The tier's name as it appears in a capability document's `tiers` list
    /// and in a request's `requires.hardware.min_tier`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Tier::Scalar => "scalar",
            Tier::Sse2 => "sse2",
            Tier::Avx2 => "avx2",
            Tier::Avx512f => "avx512f",
            Tier::Neon => "neon",
        }
    }

    /// The tier's position in the semantic order, counting from zero.
    ///
    /// Scalar is 0 and NEON is 4. The ordering is total and fixed.
    pub const fn rank(self) -> u8 {
        match self {
            Tier::Scalar => 0,
            Tier::Sse2 => 1,
            Tier::Avx2 => 2,
            Tier::Avx512f => 3,
            Tier::Neon => 4,
        }
    }

    /// Whether this tier is available on every supported platform.
    ///
    /// Only Scalar qualifies: SSE2 is guaranteed on x86-64 but not on ARM64,
    /// and the remaining tiers are detected or deferred.
    pub const fn is_always_available(self) -> bool {
        matches!(self, Tier::Scalar)
    }

    /// Whether this tier is out of scope for phases 1–9.
    ///
    /// AVX-512 is an optional future target and NEON is a Phase 10 item
    /// (ADR-0027, `ARCHITECTURE.md` §7).
    pub const fn is_future_target(self) -> bool {
        matches!(self, Tier::Avx512f | Tier::Neon)
    }

    /// Parses a tier name.
    ///
    /// Returns `None` for a name the tier set does not publish, so an
    /// unknown tier is never silently accepted.
    pub fn parse(name: &str) -> Option<Tier> {
        match name {
            "scalar" => Some(Tier::Scalar),
            "sse2" => Some(Tier::Sse2),
            "avx2" => Some(Tier::Avx2),
            "avx512f" => Some(Tier::Avx512f),
            "neon" => Some(Tier::Neon),
            _ => None,
        }
    }
}

impl std::fmt::Display for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every tier, as the literal wire strings.
///
/// The order matches [`Tier::ALL`].
pub const TIERS: [&str; 5] = ["scalar", "sse2", "avx2", "avx512f", "neon"];
