//! The operation registry — **metadata only**.
//!
//! The catalogue of operations a NOVA IR module may use
//! (`NOVA_IR_SPEC.md` §6, `ADR-0013`). The names are exactly the published
//! ones; an operation whose id is not listed here does not exist.
//!
//! # What a descriptor carries, and what it does not
//!
//! * **ids**, matched to the specification character for character;
//! * the **family** — one of the twenty published families (the spec's
//!   table lists `cmp` and `select` in one row, and this registry keeps
//!   them in one family, `CmpSelect`);
//! * the **kinds of the operands and results** at the granularity the
//!   specification itself uses (e.g. `tensor` in → `tensor` out). The
//!   specification does **not** publish full per-operation signatures;
//!   nothing here invents them; per-op signatures land with the IR
//!   builder, in a later unit;
//! * the **effect** the operation requires, drawn from the published
//!   effect set (`pure`, `mem`, `io`, `fs`, `net`, `unsafe`) — every
//!   registered id carries one, checked by test;
//! * the **quantisation affinity** — whether the op is defined on the
//!   quantised domain exactly, on the dequantised domain, or is not
//!   meaningful there (`NOVA_IR_SPEC.md` §9), an advisory classification;
//! * the **minimum tier** — `scalar` everywhere, because the Scalar tier
//!   is the published floor (`NOVA_AGENT_INTERFACE_SPEC.md` §3.5) and no
//!   operation in the catalogue carries a higher published floor.
//!
//! Budget charges, shape rules and re-order policies (`reduce_order`)
//! are not published in the spec; no default is invented here.
//!
//! **No semantics.** Nothing in this module computes, casts, broadcasts,
//! checks or lowers anything.

use nova_types::Tier;

/// The published operation families (`NOVA_IR_SPEC.md` §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpFamily {
    /// `const` — constants.
    Const,
    /// `shape` — shape manipulation.
    Shape,
    /// `arith` — elementwise arithmetic.
    Arith,
    /// `cmp` / `select` — comparison and selection (one family in the spec).
    CmpSelect,
    /// `reduce` — reductions.
    Reduce,
    /// `norm` — normalisation.
    Norm,
    /// `act` — activations.
    Act,
    /// `matmul` — matrix products.
    Matmul,
    /// `attn` — attention.
    Attn,
    /// `rope` — positional encoding.
    Rope,
    /// `embed` — embedding lookup.
    Embed,
    /// `gather` / `scatter` — indexed access (one family in the spec).
    GatherScatter,
    /// `cast` — explicit conversions.
    Cast,
    /// `quant` — quantisation.
    Quant,
    /// `rand` — seeded randomness.
    Rand,
    /// `mem` — explicit memory.
    Mem,
    /// `resource` — external resource handling.
    Resource,
    /// `model` — model-level operations.
    Model,
    /// `ctl` — control (only inside `control_region`).
    Ctl,
    /// `io` — I/O.
    Io,
}

impl OpFamily {
    /// The family's namespace as it appears in an operation id.
    pub const fn as_str(self) -> &'static str {
        match self {
            OpFamily::Const => "const",
            OpFamily::Shape => "shape",
            OpFamily::Arith => "arith",
            OpFamily::CmpSelect => "cmp",
            OpFamily::Reduce => "reduce",
            OpFamily::Norm => "norm",
            OpFamily::Act => "act",
            OpFamily::Matmul => "matmul",
            OpFamily::Attn => "attn",
            OpFamily::Rope => "rope",
            OpFamily::Embed => "embed",
            OpFamily::GatherScatter => "gather",
            OpFamily::Cast => "cast",
            OpFamily::Quant => "quant",
            OpFamily::Rand => "rand",
            OpFamily::Mem => "mem",
            OpFamily::Resource => "resource",
            OpFamily::Model => "model",
            OpFamily::Ctl => "ctl",
            OpFamily::Io => "io",
        }
    }

    /// Every family, in the order the spec lists them.
    pub const ALL: [OpFamily; 20] = [
        OpFamily::Const,
        OpFamily::Shape,
        OpFamily::Arith,
        OpFamily::CmpSelect,
        OpFamily::Reduce,
        OpFamily::Norm,
        OpFamily::Act,
        OpFamily::Matmul,
        OpFamily::Attn,
        OpFamily::Rope,
        OpFamily::Embed,
        OpFamily::GatherScatter,
        OpFamily::Cast,
        OpFamily::Quant,
        OpFamily::Rand,
        OpFamily::Mem,
        OpFamily::Resource,
        OpFamily::Model,
        OpFamily::Ctl,
        OpFamily::Io,
    ];
}

/// The coarse kind of an operand or result — the granularity the spec
/// uses (`NOVA_IR_SPEC.md` §6), not a signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpKind {
    /// A scalar value.
    Scalar,
    /// A tensor value.
    Tensor,
    /// A flat byte buffer.
    Buffer,
    /// A model handle.
    Model,
    /// A tokenizer handle.
    Tokenizer,
    /// A dataset handle.
    Dataset,
    /// Kind not yet published for this operand (documented, not invented).
    Unpublished,
}

impl OpKind {
    /// The kind's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            OpKind::Scalar => "scalar",
            OpKind::Tensor => "tensor",
            OpKind::Buffer => "buffer",
            OpKind::Model => "model",
            OpKind::Tokenizer => "tokenizer",
            OpKind::Dataset => "dataset",
            OpKind::Unpublished => "unpublished",
        }
    }
}

/// Whether an operation is exact in a quantised domain
/// (`NOVA_IR_SPEC.md` §9; advisory classification only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantAffinity {
    /// Defined exactly on the quantised domain (e.g. quant ops, casts).
    Exact,
    /// Defined in the dequantised domain, requantised on store.
    Dequantised,
    /// Not meaningful in a quantised domain (control, memory, I/O).
    NotQuantised,
}

/// One catalogued operation — metadata, never semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpDescriptor {
    /// The operation id, exactly as published.
    pub id: &'static str,
    /// The family the operation belongs to.
    pub family: OpFamily,
    /// The coarse kinds of the inputs, in order.
    pub inputs: &'static [OpKind],
    /// The coarse kind of the output.
    pub output: &'static [OpKind],
    /// The effect the operation requires, from the published set.
    pub effect: &'static str,
    /// The operation's quantisation affinity.
    pub quant_affinity: QuantAffinity,
    /// The lowest execution tier the operation needs — `scalar` for all.
    pub min_tier: Tier,
}

impl OpDescriptor {
    /// The operation's namespace prefix.
    pub fn family_prefix(&self) -> &'static str {
        self.family.as_str()
    }
}

/// The published catalogue of IR operations.
pub const OPERATIONS: &[OpDescriptor] = &[
    // ---------------------------------------------------------- const
    OpDescriptor { id: "const.scalar", family: OpFamily::Const, inputs: &[], output: &[OpKind::Scalar], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "const.shape", family: OpFamily::Const, inputs: &[], output: &[OpKind::Unpublished], effect: "pure", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "const.tensor", family: OpFamily::Const, inputs: &[], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- shape
    OpDescriptor { id: "shape.reshape", family: OpFamily::Shape, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "shape.slice", family: OpFamily::Shape, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "shape.concat", family: OpFamily::Shape, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "shape.transpose", family: OpFamily::Shape, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "shape.expand", family: OpFamily::Shape, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "shape.squeeze", family: OpFamily::Shape, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- arith
    OpDescriptor { id: "arith.add", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.sub", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.mul", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.div", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.neg", family: OpFamily::Arith, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.abs", family: OpFamily::Arith, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.min", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "arith.max", family: OpFamily::Arith, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------- cmp / select
    OpDescriptor { id: "cmp.eq", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cmp.ne", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cmp.lt", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cmp.le", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cmp.gt", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cmp.ge", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "select.cond", family: OpFamily::CmpSelect, inputs: &[OpKind::Tensor, OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- reduce
    OpDescriptor { id: "reduce.sum", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "reduce.mean", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "reduce.max", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "reduce.min", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "reduce.argmax", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Scalar], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "reduce.argmin", family: OpFamily::Reduce, inputs: &[OpKind::Tensor], output: &[OpKind::Scalar], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- norm
    OpDescriptor { id: "norm.rms", family: OpFamily::Norm, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "norm.layer", family: OpFamily::Norm, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "norm.batch", family: OpFamily::Norm, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- act
    OpDescriptor { id: "act.relu", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.gelu", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.silu", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.swiglu", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.sigmoid", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.tanh", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "act.softmax", family: OpFamily::Act, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- matmul
    OpDescriptor { id: "matmul.gemm", family: OpFamily::Matmul, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "matmul.gemv", family: OpFamily::Matmul, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "matmul.bmm", family: OpFamily::Matmul, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- attn
    OpDescriptor { id: "attn.scaled_dot_product", family: OpFamily::Attn, inputs: &[OpKind::Tensor, OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "attn.causal_mask", family: OpFamily::Attn, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "attn.grouped", family: OpFamily::Attn, inputs: &[OpKind::Tensor, OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- rope
    OpDescriptor { id: "rope.apply", family: OpFamily::Rope, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "rope.rotate_half", family: OpFamily::Rope, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- embed
    OpDescriptor { id: "embed.lookup", family: OpFamily::Embed, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    // ---------------------------------------------- gather / scatter
    OpDescriptor { id: "gather.rows", family: OpFamily::GatherScatter, inputs: &[OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "scatter.rows", family: OpFamily::GatherScatter, inputs: &[OpKind::Tensor, OpKind::Tensor, OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- cast
    OpDescriptor { id: "cast.to_f32", family: OpFamily::Cast, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cast.to_i32", family: OpFamily::Cast, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "cast.to_storage", family: OpFamily::Cast, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- quant
    OpDescriptor { id: "quant.quantize", family: OpFamily::Quant, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    OpDescriptor { id: "quant.dequantize", family: OpFamily::Quant, inputs: &[OpKind::Tensor], output: &[OpKind::Tensor], effect: "pure", quant_affinity: QuantAffinity::Exact, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- rand
    OpDescriptor { id: "rand.uniform", family: OpFamily::Rand, inputs: &[], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "rand.normal", family: OpFamily::Rand, inputs: &[], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- mem
    OpDescriptor { id: "mem.alloc", family: OpFamily::Mem, inputs: &[OpKind::Scalar], output: &[OpKind::Buffer], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "mem.free", family: OpFamily::Mem, inputs: &[OpKind::Buffer], output: &[], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "mem.copy", family: OpFamily::Mem, inputs: &[OpKind::Buffer, OpKind::Buffer], output: &[OpKind::Buffer], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "mem.fill", family: OpFamily::Mem, inputs: &[OpKind::Buffer, OpKind::Scalar], output: &[OpKind::Buffer], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "mem.view", family: OpFamily::Mem, inputs: &[OpKind::Buffer], output: &[OpKind::Buffer], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- resource
    OpDescriptor { id: "resource.acquire_model", family: OpFamily::Resource, inputs: &[], output: &[OpKind::Model], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "resource.acquire_tokenizer", family: OpFamily::Resource, inputs: &[], output: &[OpKind::Tokenizer], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "resource.acquire_dataset", family: OpFamily::Resource, inputs: &[], output: &[OpKind::Dataset], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // Added by P3-W3 per the project lead's instruction (2026-11-13).
    // Text is not a published operand kind (`OpKind::Unpublished`); the
    // tokenizer is bound through the resource pool as usual.
    OpDescriptor { id: "tokenizer.encode", family: OpFamily::Resource, inputs: &[OpKind::Unpublished, OpKind::Tokenizer], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "resource.release_model", family: OpFamily::Resource, inputs: &[OpKind::Model], output: &[], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "resource.release_tokenizer", family: OpFamily::Resource, inputs: &[OpKind::Tokenizer], output: &[], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "resource.release_dataset", family: OpFamily::Resource, inputs: &[OpKind::Dataset], output: &[], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- model
    OpDescriptor { id: "model.forward", family: OpFamily::Model, inputs: &[OpKind::Model, OpKind::Tensor], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::Dequantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "model.layer_stats", family: OpFamily::Model, inputs: &[OpKind::Model, OpKind::Tensor], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // Added by P3-W3 per the project lead's instruction (2026-11-13).
    // The sampling specification is not a published operand kind
    // (`OpKind::Unpublished`); logits drive a single token result.
    OpDescriptor { id: "sampling.apply", family: OpFamily::Model, inputs: &[OpKind::Tensor, OpKind::Unpublished], output: &[OpKind::Tensor], effect: "mem", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- ctl
    OpDescriptor { id: "ctl.br", family: OpFamily::Ctl, inputs: &[], output: &[], effect: "pure", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "ctl.cond_br", family: OpFamily::Ctl, inputs: &[], output: &[], effect: "pure", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "ctl.yield", family: OpFamily::Ctl, inputs: &[], output: &[], effect: "pure", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "ctl.break", family: OpFamily::Ctl, inputs: &[], output: &[], effect: "pure", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    // ---------------------------------------------------------- io
    OpDescriptor { id: "io.read", family: OpFamily::Io, inputs: &[], output: &[OpKind::Buffer], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
    OpDescriptor { id: "io.write", family: OpFamily::Io, inputs: &[OpKind::Buffer], output: &[], effect: "fs", quant_affinity: QuantAffinity::NotQuantised, min_tier: Tier::Scalar },
];

/// Looks up a catalogued operation by id.
pub fn lookup(id: &str) -> Option<&'static OpDescriptor> {
    OPERATIONS.iter().find(|op| op.id == id)
}

/// The operations of one family, in catalogue order.
pub fn family_of(family: OpFamily) -> impl Iterator<Item = &'static OpDescriptor> {
    OPERATIONS.iter().filter(move |op| op.family == family)
}
