//! The type-lattice vocabulary the request schema and the capability catalogue
//! both name.
//!
//! This module carries the *names* of the type lattice of ADR-0021 — scalar
//! types, storage elements, rank and shape symbols — so that the request
//! contract (W3) and the discovery catalogue (W4) speak about the same
//! vocabulary without either owning it.
//!
//! It performs **no type checking**. Whether a value's type is acceptable for
//! an operand, whether two shapes broadcast, and whether a rank matches are
//! all validator questions (`nova-validate`, W6).
//!
//! # `Grad<T, D>` is not in this lattice
//!
//! The type system in force is **1.0** ([`TYPE_SYSTEM_VERSION`]). The
//! constructor `Grad<T, D>` — a primal tensor paired with its cotangent — is
//! **reserved for type system 1.1** and is deliberately absent from this
//! lattice. It is a compile-time construct of the training path and never
//! crosses the Structured Request boundary as a value.
//!
//! The reservation is recorded in ADR-0021 §7, `NOVA_IR_SPEC.md` §4.3 and
//! `TRAINING_ENGINE_SPEC.md` §2.2. Introducing `Grad` requires a type-system
//! version bump and its own ratification; until then no part of the interface
//! may treat it as an available constructor.

/// The version of the type system these names belong to.
pub const TYPE_SYSTEM_VERSION: &str = "1.0";

/// The type-system version in which `Grad<T, D>` is expected to be introduced.
///
/// `Grad<T, D>` is reserved for this version and is **not** part of
/// [`TYPE_SYSTEM_VERSION`]. The bump requires a new ADR and its own
/// ratification (ADR-0021).
pub const TYPE_SYSTEM_VERSION_GRAD_RESERVED: &str = "1.1";

/// A scalar value type.
///
/// `f16` and `bf16` are **not** scalar types: they are storage-only and are
/// arithmetic is performed in `f32` with the result rounded back on store
/// (`NOVA_IR_SPEC.md` §4.2). They appear in [`Element`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarType {
    /// Boolean.
    Bool,
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// 32-bit floating point.
    F32,
    /// 64-bit floating point.
    F64,
}

impl ScalarType {
    /// Every scalar type, in the order the discovery document lists them.
    pub const ALL: [ScalarType; 11] = [
        ScalarType::Bool,
        ScalarType::I8,
        ScalarType::I16,
        ScalarType::I32,
        ScalarType::I64,
        ScalarType::U8,
        ScalarType::U16,
        ScalarType::U32,
        ScalarType::U64,
        ScalarType::F32,
        ScalarType::F64,
    ];

    /// The type's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            ScalarType::Bool => "bool",
            ScalarType::I8 => "i8",
            ScalarType::I16 => "i16",
            ScalarType::I32 => "i32",
            ScalarType::I64 => "i64",
            ScalarType::U8 => "u8",
            ScalarType::U16 => "u16",
            ScalarType::U32 => "u32",
            ScalarType::U64 => "u64",
            ScalarType::F32 => "f32",
            ScalarType::F64 => "f64",
        }
    }
}

/// A tensor storage element type.
///
/// `f16` and `bf16` are storage-only; `i4` is **not** an element type — 4-bit
/// packing is a quantisation scheme over `u8` storage
/// (`NOVA_IR_SPEC.md` §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Element {
    /// 32-bit floating point.
    F32,
    /// 16-bit floating point, storage-only.
    F16,
    /// Brain floating point, storage-only.
    Bf16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 32-bit integer.
    I32,
    /// 64-bit floating point.
    F64,
}

impl Element {
    /// Every storage element type, in the order the discovery document lists
    /// them.
    pub const ALL: [Element; 7] = [
        Element::F32,
        Element::F16,
        Element::Bf16,
        Element::I8,
        Element::U8,
        Element::I32,
        Element::F64,
    ];

    /// The element type's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Element::F32 => "f32",
            Element::F16 => "f16",
            Element::Bf16 => "bf16",
            Element::I8 => "i8",
            Element::U8 => "u8",
            Element::I32 => "i32",
            Element::F64 => "f64",
        }
    }
}

/// The rank of a tensor.
///
/// Rank is statically known: a dynamically shaped tensor is **not** a member
/// of this lattice, and is represented as a `buffer` plus an explicit shape
/// descriptor (ADR-0021 §2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rank(u8);

impl Rank {
    /// Builds a rank from its numeric value.
    pub const fn new(rank: u8) -> Self {
        Rank(rank)
    }

    /// The rank's numeric value.
    pub const fn value(self) -> u8 {
        self.0
    }
}

impl std::fmt::Display for Rank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A symbolic dimension name.
///
/// The set is closed: a symbolic dimension name that is not published is
/// rejected (`NOVA2009`). The names are those the discovery document
/// publishes (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShapeSymbol {
    /// The batch dimension.
    Batch,
    /// The sequence dimension.
    Seq,
    /// The model dimension.
    DModel,
    /// The feed-forward dimension.
    DFF,
    /// The vocabulary dimension.
    Vocab,
}

impl ShapeSymbol {
    /// Every shape symbol, in the order the discovery document lists them.
    pub const ALL: [ShapeSymbol; 5] = [
        ShapeSymbol::Batch,
        ShapeSymbol::Seq,
        ShapeSymbol::DModel,
        ShapeSymbol::DFF,
        ShapeSymbol::Vocab,
    ];

    /// The symbol's name as it appears in a shape.
    pub const fn as_str(self) -> &'static str {
        match self {
            ShapeSymbol::Batch => "batch",
            ShapeSymbol::Seq => "seq",
            ShapeSymbol::DModel => "d_model",
            ShapeSymbol::DFF => "d_ff",
            ShapeSymbol::Vocab => "vocab",
        }
    }
}

/// One dimension of a shape: either a concrete extent or a published symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dimension {
    /// A concrete extent.
    Concrete(u64),
    /// A symbolic extent, to be resolved against the declared runtime shapes.
    Symbolic(ShapeSymbol),
}

impl Dimension {
    /// The dimension's name as it appears in a shape.
    pub fn as_str(self) -> String {
        match self {
            Dimension::Concrete(n) => n.to_string(),
            Dimension::Symbolic(sym) => sym.as_str().to_owned(),
        }
    }
}

/// A tensor shape: an ordered list of dimensions.
///
/// A shape may be partially symbolic. Whether the symbols can be resolved
/// statically is a validator question (`NOVA5021`), not one answered here.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shape {
    dimensions: Vec<Dimension>,
}

impl Shape {
    /// Builds a shape from its dimensions.
    pub fn new(dimensions: Vec<Dimension>) -> Self {
        Shape { dimensions }
    }

    /// The shape's dimensions, in order.
    pub fn dimensions(&self) -> &[Dimension] {
        &self.dimensions
    }

    /// The shape's rank.
    pub fn rank(&self) -> Rank {
        Rank::new(self.dimensions.len() as u8)
    }
}
