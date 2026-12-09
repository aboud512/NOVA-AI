//! The quantisation schemes the system understands.
//!
//! The three schemes are the ones `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.6
//! publishes and `MEMORY_ENGINE_SPEC.md` §5.2 names as the degradation
//! ladder's last quantisation step (D4):
//!
//! | Scheme | Bits | Group | Zero point |
//! |---|---|---|---|
//! | `int8_sym` | 8 | none | no |
//! | `int4_sym_g128` | 4 | 128 | no |
//! | `int4_affine_g64` | 4 | 64 | yes |
//!
//! # Accuracy is measured, not assumed
//!
//! A scheme's presence in this catalogue says the system can *represent* it.
//! It says nothing about the accuracy loss it produces on any particular
//! model. That is a measurement, and it belongs to the benchmark harness.

/// A quantisation scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantisationScheme {
    /// The scheme's identifier.
    pub id: &'static str,
    /// The number of bits per stored element.
    pub bits: u8,
    /// The group size, or `None` when the scheme is not grouped.
    pub group: Option<u32>,
    /// Whether the scheme stores a zero point.
    pub zero_point: bool,
}

/// Every published quantisation scheme, in catalogue order.
pub const SCHEMES: &[QuantisationScheme] = &[
    QuantisationScheme {
        id: "int8_sym",
        bits: 8,
        group: None,
        zero_point: false,
    },
    QuantisationScheme {
        id: "int4_sym_g128",
        bits: 4,
        group: Some(128),
        zero_point: false,
    },
    QuantisationScheme {
        id: "int4_affine_g64",
        bits: 4,
        group: Some(64),
        zero_point: true,
    },
];

/// The scheme with the given identifier, if it is published.
pub fn by_id(id: &str) -> Option<&'static QuantisationScheme> {
    SCHEMES.iter().find(|scheme| scheme.id == id)
}
