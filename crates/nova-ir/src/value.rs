//! The IR value model.
//!
//! Values are **typed descriptors**, never storage:
//!
//! * no fingerprint or hash of any value exists here;
//! * no address, pointer, byte size or arena of an underlying allocation is
//!   represented;
//! * no value allocates, maps or copies a buffer — the IR *describes*, it
//!   does not *hold*.
//!
//! The three families of value are:
//!
//! | Family | What it carries | What it does not |
//! |---|---|---|
//! | scalars (`IrScalar`) | a bool, an integer, or a float constant | no memory, no reference |
//! | tensor metadata (`TensorMeta`) | the element type and the shape of a *future* tensor | no bytes, no storage, no handle |
//! | resource metadata (`ResourceMeta`) | the declared kind, size and reuse policy of a resource | no handle, no file, no mapped memory |
//!
//! `TensorMeta.dims` uses `Vec<Dimension>` — the vector *is* the value's
//! shape descriptor, not a buffer. Nothing in this module maps, allocates
//! or measures memory.

use crate::types::{Dimension, Element, IrType, ShapeSymbol};

/// The kind of a declared resource (`NOVA_IR_SPEC.md` §8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceKind {
    /// A memory arena.
    Arena,
    /// A buffer pool.
    Pool,
    /// A paged KV cache.
    KvCache,
    /// The seed stream a randomness op draws from.
    Seed,
    /// A wall-clock budget.
    Time,
    /// The worker pool.
    ThreadPool,
    /// A scratch buffer.
    Scratch,
}

impl ResourceKind {
    /// Every resource kind, in the order the spec lists them.
    pub const ALL: [ResourceKind; 7] = [
        ResourceKind::Arena,
        ResourceKind::Pool,
        ResourceKind::KvCache,
        ResourceKind::Seed,
        ResourceKind::Time,
        ResourceKind::ThreadPool,
        ResourceKind::Scratch,
    ];

    /// The kind's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            ResourceKind::Arena => "arena",
            ResourceKind::Pool => "pool",
            ResourceKind::KvCache => "kv_cache",
            ResourceKind::Seed => "seed",
            ResourceKind::Time => "time",
            ResourceKind::ThreadPool => "thread_pool",
            ResourceKind::Scratch => "scratch",
        }
    }
}

/// A scalar's constant value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IrScalar {
    /// A boolean constant.
    Bool(bool),
    /// An integer constant (any width; the *type* lives in `IrType`).
    Int(i64),
    /// A float constant (the *type* lives in `IrType`).
    Float(f64),
}

impl IrScalar {
    /// The scalar's type, by constant family.
    pub fn type_of(&self) -> IrType {
        match self {
            IrScalar::Bool(_) => IrType::Scalar(crate::types::Scalar::Bool),
            IrScalar::Int(_) => IrType::Scalar(crate::types::Scalar::I64),
            IrScalar::Float(_) => IrType::Scalar(crate::types::Scalar::F64),
        }
    }
}

/// The shape of a tensor value, as declared in the IR — metadata, not data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// The storage element type.
    pub element: Element,
    /// The dimensions, concrete or symbolic, in order; empty when dynamic.
    pub dims: Vec<Dimension>,
}

impl TensorMeta {
    /// A static-rank tensor meta.
    pub fn new(element: Element, dims: Vec<Dimension>) -> TensorMeta {
        TensorMeta { element, dims }
    }

    /// A batch-dimension tensor in `f32` — the canonical example.
    pub fn batch_f32() -> TensorMeta {
        TensorMeta {
            element: Element::F32,
            dims: vec![Dimension::Symbolic(ShapeSymbol::Batch)],
        }
    }

    /// The rank, when the rank is static.
    pub fn rank(&self) -> Option<u8> {
        u8::try_from(self.dims.len()).ok()
    }

    /// Parts of the tensor are known (element, rank); bytes are not.
    pub fn type_of(&self) -> IrType {
        IrType::Tensor {
            element: self.element,
            shape: crate::types::TensorShape::static_rank(self.dims.clone()),
        }
    }
}

/// A declared resource, as metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceMeta {
    /// The declared kind.
    pub kind: ResourceKind,
    /// The declared byte footprint, where the kind has one; zero otherwise.
    pub bytes: u64,
    /// Whether the resource is reusable across iterations.
    pub reuse: bool,
}

impl ResourceMeta {
    /// A declared seed resource — always in scope in the module.
    pub fn seed(bytes: u64) -> ResourceMeta {
        ResourceMeta {
            kind: ResourceKind::Seed,
            bytes,
            reuse: true,
        }
    }
}

/// An IR value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A scalar constant.
    Scalar(IrScalar),
    /// Tensor metadata — no bytes are held.
    Tensor(TensorMeta),
    /// Resource metadata — no handle, file or arena is held.
    Resource(ResourceMeta),
}

impl Value {
    /// The value's type.
    pub fn type_of(&self) -> IrType {
        match self {
            Value::Scalar(scalar) => scalar.type_of(),
            Value::Tensor(meta) => meta.type_of(),
            // Type system 1.0 has no distinct resource constructor in the
            // lattice; a resource descriptor denotes the byte region it
            // owns, so its lattice type is `buffer<u8>`. The dedicated
            // handles (`model`, `tokenizer`, `dataset`) are lattice types
            // of their own (§4.3) and are not `ResourceMeta`.
            Value::Resource(_) => IrType::Buffer {
                element: Element::U8,
            },
        }
    }
}
