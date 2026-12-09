//! The type catalogue.
//!
//! The catalogue names the type lattice of ADR-0021 as the request schema
//! expresses it (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.4). Every name
//! here comes from `nova-types`, so the catalogue and the shared vocabulary
//! cannot drift apart.
//!
//! The `Grad<T, D>` constructor is **not** here: it is reserved for type
//! system 1.1, per the 2026-11-13 ruling.

use nova_types::{Element, ScalarType, ShapeSymbol};

/// A composite type and its parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Composite {
    /// The constructor's name.
    pub name: &'static str,
    /// The constructor's parameters.
    pub params: &'static [&'static str],
}

/// A conversion between two scalar types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conversion {
    /// The source type.
    pub from: &'static str,
    /// The target type.
    pub to: &'static str,
    /// Whether the conversion must be requested explicitly.
    pub explicit: bool,
    /// The operation that performs an explicit conversion.
    pub op: Option<&'static str>,
}

/// The resource types the lattice exposes.
pub const RESOURCE_TYPES: [&str; 3] = ["model", "tokenizer", "dataset"];

/// The closed constructors of the lattice.
pub const CONSTRUCTORS: [&str; 2] = ["Option", "Result"];

/// The composite types and their parameters.
pub const COMPOSITES: [Composite; 2] = [
    Composite {
        name: "tensor",
        params: &["element", "rank"],
    },
    Composite {
        name: "buffer",
        params: &["element"],
    },
];

/// The broadcasting rule the lattice applies.
///
/// The rules are the ones `NOVA_IR_SPEC.md` §4.4 and the tensor-engine
/// specification state: operands are broadcast from the trailing dimension
/// outwards, an extent of one is repeated, and the result takes the larger
/// extent of each pair.
pub const BROADCAST_RULES: &str =
    "Operands are broadcast from the trailing dimension outwards; an extent of one is repeated \
     against any extent, other extents must be equal, and the result takes the larger extent of \
     each pair. Broadcasting is numpy-style and never changes a value's meaning.";

/// The conversions the lattice permits.
///
/// Implicit conversion is permitted only between integer types where the
/// target range contains the source range exactly
/// (`NOVA_IR_SPEC.md` §4.4). Every integer-to-float and float-to-integer
/// conversion is **explicit** and goes through a `cast.*` operation.
pub const CONVERSIONS: &[Conversion] = &[
    // The published widening chain, implicit.
    Conversion {
        from: "i8",
        to: "i16",
        explicit: false,
        op: None,
    },
    Conversion {
        from: "i16",
        to: "i32",
        explicit: false,
        op: None,
    },
    Conversion {
        from: "i32",
        to: "i64",
        explicit: false,
        op: None,
    },
    Conversion {
        from: "u8",
        to: "u16",
        explicit: false,
        op: None,
    },
    Conversion {
        from: "u16",
        to: "u32",
        explicit: false,
        op: None,
    },
    Conversion {
        from: "u32",
        to: "u64",
        explicit: false,
        op: None,
    },
    // Across the signed and unsigned families, explicitly.
    Conversion {
        from: "i32",
        to: "f32",
        explicit: true,
        op: Some("cast.to_f32"),
    },
    Conversion {
        from: "f32",
        to: "i32",
        explicit: true,
        op: Some("cast.to_i32"),
    },
];

/// The scalar type names, in the published order.
pub fn scalars() -> Vec<&'static str> {
    ScalarType::ALL.iter().map(|scalar| scalar.as_str()).collect()
}

/// The storage element type names, in the published order.
pub fn storage_elements() -> Vec<&'static str> {
    Element::ALL.iter().map(|element| element.as_str()).collect()
}

/// The symbolic dimension names, in the published order.
pub fn shape_symbols() -> Vec<&'static str> {
    ShapeSymbol::ALL
        .iter()
        .map(|symbol| symbol.as_str())
        .collect()
}
