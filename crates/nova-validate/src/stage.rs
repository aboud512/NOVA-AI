//! The stages of the validation pipeline.
//!
//! `STRUCTURED_REQUEST_SCHEMA.md` §5 fixes the pipeline:
//!
//! | # | Stage | Checks | Error family |
//! |---|---|---|---|
//! | 1 | Envelope | schema id, required fields, id format | `NOVA1xxx` |
//! | 2 | Deserialisation | types, ranges, unknown enum values, canonicalisation | `NOVA0xxx`, `NOVA2xxx` |
//! | 3 | Schema | payload conformance against the intent's schema | `NOVA2xxx` |
//! | 4 | Capability | `requires.effects` vs session grants; op-level effect requirements | `NOVA3xxx` |
//! | 5 | Resource | `resources` vs session envelope; shape-driven memory estimate | `NOVA4xxx` |
//! | 6 | Type / shape | operand types, shape inference, broadcasting rules | `NOVA2xxx` |
//! | 7 | IR construction | region legality, loop bounds, provenance records | `NOVA5xxx` |
//! | 8 | Emission | canonical serialisation of the resulting IR module | `NOVA5xxx` |
//!
//! The stages run **in order** and the pipeline returns at the first
//! rejecting stage, with that stage's full diagnostic set (§5: "the first
//! rejection is returned with the full diagnostic set where possible").

/// One stage of the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// Stage 1 — the envelope.
    Envelope,
    /// Stage 2 — deserialisation.
    Deserialisation,
    /// Stage 3 — payload conformance against the intent's schema.
    Schema,
    /// Stage 4 — capability grants.
    Capability,
    /// Stage 5 — the resource envelope.
    Resource,
    /// Stage 6 — type and shape.
    TypeShape,
    /// Stage 7 — IR plan construction.
    IrConstruction,
    /// Stage 8 — emission.
    Emission,
}

impl Stage {
    /// Every stage, in pipeline order.
    pub const ALL: [Stage; 8] = [
        Stage::Envelope,
        Stage::Deserialisation,
        Stage::Schema,
        Stage::Capability,
        Stage::Resource,
        Stage::TypeShape,
        Stage::IrConstruction,
        Stage::Emission,
    ];

    /// The stage's number, one-based.
    pub const fn number(self) -> u8 {
        match self {
            Stage::Envelope => 1,
            Stage::Deserialisation => 2,
            Stage::Schema => 3,
            Stage::Capability => 4,
            Stage::Resource => 5,
            Stage::TypeShape => 6,
            Stage::IrConstruction => 7,
            Stage::Emission => 8,
        }
    }

    /// The stage's name, as the pipeline prints it.
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Envelope => "envelope",
            Stage::Deserialisation => "deserialisation",
            Stage::Schema => "schema",
            Stage::Capability => "capability",
            Stage::Resource => "resource",
            Stage::TypeShape => "type_shape",
            Stage::IrConstruction => "ir_construction",
            Stage::Emission => "emission",
        }
    }
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.number(), self.name())
    }
}
