//! The IR type lattice (`NOVA_IR_SPEC.md` §4).
//!
//! # Type system 1.0
//!
//! This is **type system 1.0**, not 1.1. The `Grad<T, D>` constructor is
//! **not** present: it is reserved for 1.1, whose introduction is a
//! type-system version change under ADR-0021 and requires its own
//! ratification. A table of types produced by this crate contains no
//! `Grad`. `TYPE_SYSTEM_VERSION` is the version this lattice implements;
//! `TYPE_SYSTEM_VERSION_GRAD_RESERVED` names the version that would carry
//! the reservation, and is recorded here only so the two cannot drift.
//!
//! # Decision: the IR lattice is its own lattice
//!
//! `nova-types` carries the *published vocabulary* of Phase 1 — schema
//! ids, effects, tiers, error families, the lattice names an agent sees in
//! a document. This module is the *internal* lattice of the IR: it is a
//! superset of that vocabulary, with the recursive composite structure the
//! IR needs (`fn`, `Option`, `Result`, dynamic and static-rank tensor
//! types). It does **not** import `nova-types`, so the internal
//! representation is not coupled to the published vocabulary's evolution;
//! where the two must agree (the published effect set, the shape-symbol
//! set), the agreement is checked by test, not by dependency.
//!
//! # Numeric typing rules (`NOVA_IR_SPEC.md` §4.4)
//!
//! * **No implicit narrowing.**
//! * Implicit widening is permitted only between integer types whose target
//!   range contains the source range exactly (`i8→i16→i32→i64`,
//!   `u8→u16→u32→u64`).
//! * **No** implicit integer↔float conversion in either direction — an
//!   explicit `cast` op is required.

/// The type-system version this lattice implements.
pub const TYPE_SYSTEM_VERSION: &str = "1.0";

/// The type-system version in which `Grad<T, D>` is reserved (never
/// introduced, never implemented here).
pub const TYPE_SYSTEM_VERSION_GRAD_RESERVED: &str = "1.1";

/// The published storage element types (`NOVA_IR_SPEC.md` §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Element {
    /// 32-bit IEEE-754 binary32.
    F32,
    /// 16-bit IEEE-754 binary16, storage-only.
    F16,
    /// Brain floating point, storage-only.
    Bf16,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 32-bit integer.
    I32,
    /// 64-bit IEEE-754 binary64.
    F64,
}

impl Element {
    /// Every element type, in the order the discovery document lists them.
    pub const ALL: [Element; 7] = [
        Element::F32,
        Element::F16,
        Element::Bf16,
        Element::I8,
        Element::U8,
        Element::I32,
        Element::F64,
    ];

    /// The name as it appears in a document.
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

    /// The storage width in bits.
    pub const fn size_bits(self) -> u8 {
        match self {
            Element::F32 | Element::I32 => 32,
            Element::F16 | Element::Bf16 => 16,
            Element::I8 | Element::U8 => 8,
            Element::F64 => 64,
        }
    }

    /// Whether arithmetic on this element is performed in `f32` and rounded
    /// back on store (`NOVA_IR_SPEC.md` §4.2 note).
    pub const fn is_storage_only(self) -> bool {
        matches!(self, Element::F16 | Element::Bf16)
    }
}

/// The scalar types (`NOVA_IR_SPEC.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Scalar {
    /// 1 byte; no implicit numeric conversion.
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
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
}

impl Scalar {
    /// Every scalar, in declaration order.
    pub const ALL: [Scalar; 11] = [
        Scalar::Bool,
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
        Scalar::U8,
        Scalar::U16,
        Scalar::U32,
        Scalar::U64,
        Scalar::F32,
        Scalar::F64,
    ];

    /// The name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Scalar::Bool => "bool",
            Scalar::I8 => "i8",
            Scalar::I16 => "i16",
            Scalar::I32 => "i32",
            Scalar::I64 => "i64",
            Scalar::U8 => "u8",
            Scalar::U16 => "u16",
            Scalar::U32 => "u32",
            Scalar::U64 => "u64",
            Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        }
    }

    /// The width in bytes.
    pub const fn size_bytes(self) -> u8 {
        match self {
            Scalar::Bool | Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::I64 | Scalar::U64 | Scalar::F64 => 8,
        }
    }

    /// Whether this scalar is an integer of either family.
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Scalar::I8
                | Scalar::I16
                | Scalar::I32
                | Scalar::I64
                | Scalar::U8
                | Scalar::U16
                | Scalar::U32
                | Scalar::U64
        )
    }

    /// Whether this scalar is a signed integer.
    pub const fn is_signed_integer(self) -> bool {
        matches!(self, Scalar::I8 | Scalar::I16 | Scalar::I32 | Scalar::I64)
    }

    /// Whether this scalar is an unsigned integer.
    pub const fn is_unsigned_integer(self) -> bool {
        matches!(self, Scalar::U8 | Scalar::U16 | Scalar::U32 | Scalar::U64)
    }

    /// The integer rank within its family (0 = smallest),
    /// or `None` for `bool` and floats.
    const fn integer_rank(self) -> Option<u8> {
        match self {
            Scalar::I8 => Some(0),
            Scalar::I16 => Some(1),
            Scalar::I32 => Some(2),
            Scalar::I64 => Some(3),
            Scalar::U8 => Some(0),
            Scalar::U16 => Some(1),
            Scalar::U32 => Some(2),
            Scalar::U64 => Some(3),
            _ => None,
        }
    }

}

/// One tensor dimension of a static-rank tensor: concrete extent,
/// or a published symbolic name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dimension {
    /// A concrete extent.
    Concrete(u64),
    /// One of the published shape symbols
    /// (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.4).
    Symbolic(ShapeSymbol),
}

impl Dimension {
    /// The dimension's name as it appears in a document.
    pub fn as_str(self) -> String {
        match self {
            Dimension::Concrete(n) => n.to_string(),
            Dimension::Symbolic(symbol) => symbol.as_str().to_owned(),
        }
    }
}

/// The published, closed set of symbolic dimension names
/// (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.4).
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
    /// Every published shape symbol, in the order the document lists them.
    pub const ALL: [ShapeSymbol; 5] = [
        ShapeSymbol::Batch,
        ShapeSymbol::Seq,
        ShapeSymbol::DModel,
        ShapeSymbol::DFF,
        ShapeSymbol::Vocab,
    ];

    /// The symbol's name as it appears in a document.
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

/// A tensor's shape: rank static, dimensions possibly symbolic
/// (`tensor<T, D>`), or fully dynamic rank (`tensor<T>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorShape {
    /// `Some(D)`: static rank `D` with `dims.len() == D`.
    /// `None`: a fully dynamic rank, carrying no dimensions.
    pub rank: Option<u8>,
    /// The dimensions; empty when the rank is dynamic.
    pub dims: Vec<Dimension>,
}

impl TensorShape {
    /// A static-rank tensor shape; the rank is `dims.len()`.
    pub fn static_rank(dims: Vec<Dimension>) -> TensorShape {
        let rank = u8::try_from(dims.len()).expect("a rank fits in a byte");
        TensorShape {
            rank: Some(rank),
            dims,
        }
    }

    /// A fully dynamic-rank tensor shape (`tensor<T>`).
    pub fn dynamic_rank() -> TensorShape {
        TensorShape {
            rank: None,
            dims: Vec::new(),
        }
    }

    /// The rank, when it is statically known.
    pub fn rank(&self) -> Option<u8> {
        self.rank
    }

}

/// The IR's internal type lattice (`NOVA_IR_SPEC.md` §4).
///
/// Every type the IR can carry is one of these. The set is closed; an
/// unknown type cannot be represented, let alone validated.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IrType {
    /// A scalar (`§4.1`).
    Scalar(Scalar),
    /// A tensor (`§4.3`). `tensor<T, D>` when `shape.rank` is `Some`;
    /// `tensor<T>` when it is `None`.
    Tensor {
        /// The storage element type.
        element: Element,
        /// The tensor's shape.
        shape: TensorShape,
    },
    /// A flat byte buffer with explicit length (`buffer<T>`).
    Buffer {
        /// The storage element type of the buffer's slots.
        element: Element,
    },
    /// UTF-8, immutable.
    Str,
    /// A handle to a loaded model.
    Model,
    /// A handle to a tokenizer.
    Tokenizer,
    /// A handle to a streaming dataset.
    Dataset,
    /// A function type (`fn(A1..An) -> R`).
    Fn {
        /// The parameter types.
        params: Vec<IrType>,
        /// The result type.
        result: Box<IrType>,
    },
    /// An optional value.
    Option(Box<IrType>),
    /// A fallible value.
    Result {
        /// The successful value's type.
        ok: Box<IrType>,
        /// The error's type.
        err: Box<IrType>,
    },
}

impl IrType {
    /// A static-rank tensor type.
    pub fn tensor(element: Element, dims: Vec<Dimension>) -> IrType {
        IrType::Tensor {
            element,
            shape: TensorShape::static_rank(dims),
        }
    }

    /// A dynamic-rank tensor type.
    pub fn dynamic_tensor(element: Element) -> IrType {
        IrType::Tensor {
            element,
            shape: TensorShape::dynamic_rank(),
        }
    }

    /// Whether this type is a scalar.
    pub fn is_scalar(&self) -> bool {
        matches!(self, IrType::Scalar(_))
    }

    /// Whether this type is a tensor.
    pub fn is_tensor(&self) -> bool {
        matches!(self, IrType::Tensor { .. })
    }

    /// Whether this type is one of the resource handles.
    pub fn is_resource(&self) -> bool {
        matches!(
            self,
            IrType::Model | IrType::Tokenizer | IrType::Dataset
        )
    }
}

/// Whether an implicit conversion from `from` to `to` is permitted.
///
/// The permitted cases are exactly (`NOVA_IR_SPEC.md` §4.4):
///
/// * identity (`f32` → `f32`);
/// * an integer widening within one family where the target range
///   contains the source range exactly (`i8→i16→i32→i64`, `u8→u16→u32→u64`);
/// * nothing else. There is **no** implicit integer↔float conversion,
///   and no implicit narrowing.
pub fn can_implicitly_widen(from: Scalar, to: Scalar) -> bool {
    if from == to {
        return true;
    }
    let Some(from_rank) = from.integer_rank() else {
        return false;
    };
    let Some(to_rank) = to.integer_rank() else {
        return false;
    };
    let (from_signed, from_unsigned) = (from.is_signed_integer(), from.is_unsigned_integer());
    let (to_signed, to_unsigned) = (to.is_signed_integer(), to.is_unsigned_integer());
    // Same family only.
    if !(from_signed && to_signed || from_unsigned && to_unsigned) {
        return false;
    }
    // The target range must contain the source range exactly:
    // strict widening within the family's size order.
    to_rank > from_rank
}

/// Whether `from` can be implicitly converted to `to` under §4.4.
pub fn is_implicitly_convertible(from: &IrType, to: &IrType) -> bool {
    match (from, to) {
        (IrType::Scalar(from), IrType::Scalar(to)) => can_implicitly_widen(*from, *to),
        // Everything else requires an exact match.
        (from, to) => from == to,
    }
}

/// Whether an explicit cast op is required to move from `from` to `to`.
pub fn requires_explicit_cast(from: &IrType, to: &IrType) -> bool {
    !is_implicitly_convertible(from, to)
}

/// The element arithmetic is performed in, per the storage-only rule
/// (`NOVA_IR_SPEC.md` §4.2): `f16`/`bf16` compute in `f32`.
pub fn arithmetic_element(element: Element) -> Element {
    if element.is_storage_only() {
        Element::F32
    } else {
        element
    }
}
