//! The kernel-selection table (Phase 3, unit P3-W6).
//!
//! **No kernel exists here.** This module is a *table*: for each
//! catalogue operation it names the execution flavours a future engine
//! may implement, in the order they are preferred, and the fallback that
//! always exists. It generates no code, dispatches nothing and measures
//! nothing.
//!
//! # The rules the table obeys
//!
//! * **The Scalar path is the fallback of last resort** (ADR-0027 §1):
//!   every specification carries `ScalarReference` as its fallback, and
//!   the mandatory chain is `AVX2 → SSE2 → Scalar` (ADR-0027 §6).
//! * A selection is a *decision*, not a measurement: no timing, no
//!   throughput, no claim of any kind is produced or implied.
//! * An operation with **no** candidate for the requested shape class is
//!   an error (`NOVA8021` `kernel_not_found`) — never a silent default.
//! * An operation id that is not in the catalogue is `NOVA5010`.
//!
//! # Shape classes
//!
//! The IR carries static shapes, so the shape class is derived from the
//! rank and the element count of the operand type. It exists to let the
//! table say *where* a kernel is not eligible — a GEMM over a dynamic
//! shape has no candidate, and the reference says so instead of guessing.

use nova_errors::Diagnostic;
use crate::types::{Element, IrType};

/// The shape class of an operation's operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeClass {
    /// A rank-0 value.
    Scalar,
    /// Rank 1.
    Rank1,
    /// Rank 2.
    Rank2,
    /// Rank 3.
    Rank3,
    /// Rank 4 or more.
    RankHigh,
    /// A dynamic rank, or a shape that cannot be classified.
    Dynamic,
}

impl ShapeClass {
    /// Derives the shape class of a type.
    pub fn of(ty: &IrType) -> ShapeClass {
        match ty {
            IrType::Tensor { shape, .. } => match shape.rank {
                None => ShapeClass::Dynamic,
                Some(0) => ShapeClass::Scalar,
                Some(1) => ShapeClass::Rank1,
                Some(2) => ShapeClass::Rank2,
                Some(3) => ShapeClass::Rank3,
                Some(_) => ShapeClass::RankHigh,
            },
            IrType::Scalar(_) => ShapeClass::Scalar,
            _ => ShapeClass::Dynamic,
        }
    }
}

/// An execution flavour a future engine may implement for an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelFlavour {
    /// The numeric reference — always available (ADR-0027 §1).
    ScalarReference,
    /// The SSE2 baseline — available on every x86-64 machine (ADR-0027 §2).
    Sse2Baseline,
    /// The AVX2+FMA path (ADR-0027 §3).
    Avx2Fma,
    /// A tiled GEMM over AVX2.
    TiledAvx2Gemm,
    /// A reduction with the fixed deterministic tree.
    DeterministicReduction,
    /// An engine kernel, resolved by the engine at dispatch time.
    EngineKernelReference,
}

impl KernelFlavour {
    /// The flavour's name, as a table entry would print it.
    pub fn as_str(self) -> &'static str {
        match self {
            KernelFlavour::ScalarReference => "scalar_reference",
            KernelFlavour::Sse2Baseline => "sse2_baseline",
            KernelFlavour::Avx2Fma => "avx2_fma",
            KernelFlavour::TiledAvx2Gemm => "tiled_avx2_gemm",
            KernelFlavour::DeterministicReduction => "deterministic_reduction",
            KernelFlavour::EngineKernelReference => "engine_kernel_reference",
        }
    }

    /// Whether the flavour is available on the given tier.
    pub fn available_on(self, tier: Tier) -> bool {
        match self {
            KernelFlavour::ScalarReference | KernelFlavour::DeterministicReduction => true,
            KernelFlavour::EngineKernelReference => true,
            KernelFlavour::Sse2Baseline => tier != Tier::Scalar,
            KernelFlavour::Avx2Fma | KernelFlavour::TiledAvx2Gemm => {
                matches!(tier, Tier::Avx2 | Tier::Avx512)
            }
        }
    }
}

/// The execution tier a selection is made for (ADR-0027).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// The numeric reference tier.
    Scalar,
    /// The guaranteed x86-64 baseline.
    Sse2,
    /// AVX2 with FMA.
    Avx2,
    /// AVX-512 — an optional future target, out of scope here (ADR-0027 §4).
    Avx512,
    /// NEON — a later platform target, out of scope here (ADR-0027 §5).
    Neon,
}

impl Tier {
    /// The tier's published name.
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Scalar => "scalar",
            Tier::Sse2 => "sse2",
            Tier::Avx2 => "avx2",
            Tier::Avx512 => "avx512",
            Tier::Neon => "neon",
        }
    }
}

/// The kernel specification of one catalogue operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSpec {
    /// The catalogue operation id.
    pub op_id: String,
    /// The candidate flavours, most preferred first.
    pub candidates: Vec<KernelFlavour>,
    /// The shape classes the specification is eligible for.
    pub shape_classes: Vec<ShapeClass>,
    /// The engine that owns the operation, when one does.
    pub engine: Option<&'static str>,
    /// The fallback — always the Scalar reference (ADR-0027 §1).
    pub fallback: KernelFlavour,
    /// Why this specification reads as it does.
    pub rationale: &'static str,
}

impl KernelSpec {
    /// The candidates eligible for a shape class and a tier, in order.
    ///
    /// The Scalar reference is always the last candidate when the shape
    /// class is eligible at all: the Scalar path is the fallback of last
    /// resort and is available on every machine (ADR-0027 §1, §6).
    pub fn candidates_for(&self, shape_class: ShapeClass, tier: Tier) -> Vec<KernelFlavour> {
        if !self.shape_classes.contains(&shape_class) {
            return Vec::new();
        }
        let mut candidates: Vec<KernelFlavour> = self
            .candidates
            .iter()
            .copied()
            .filter(|flavour| flavour.available_on(tier))
            .collect();
        if !candidates.contains(&self.fallback) {
            candidates.push(self.fallback);
        }
        candidates
    }
}

/// The shape classes every elementwise or shape operation accepts.
const ANY_STATIC: &[ShapeClass] = &[
    ShapeClass::Scalar,
    ShapeClass::Rank1,
    ShapeClass::Rank2,
    ShapeClass::Rank3,
    ShapeClass::RankHigh,
];

/// The shape classes a matrix operation accepts.
const MATRIX: &[ShapeClass] = &[ShapeClass::Rank2, ShapeClass::Rank3];

/// The specifications of the operations whose flavour differs from the
/// family default.
fn specific_specs() -> Vec<KernelSpec> {
    vec![
        KernelSpec {
            op_id: "matmul.gemm".to_owned(),
            candidates: vec![KernelFlavour::TiledAvx2Gemm, KernelFlavour::Sse2Baseline],
            shape_classes: MATRIX.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "a fixed-shape GEMM is the only pattern with a published tiled path; unmatched shapes fall back to the Scalar reference (ADR-0023 allow-list)",
        },
        KernelSpec {
            op_id: "matmul.gemv".to_owned(),
            candidates: vec![KernelFlavour::Avx2Fma, KernelFlavour::Sse2Baseline],
            shape_classes: MATRIX.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "the decode path's matrix-vector product; memory-bound, so the Scalar reference remains the fallback",
        },
        KernelSpec {
            op_id: "matmul.bmm".to_owned(),
            candidates: vec![KernelFlavour::TiledAvx2Gemm, KernelFlavour::Sse2Baseline],
            shape_classes: MATRIX.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "batched GEMM; the tiled path is the candidate, the Scalar reference the fallback",
        },
        KernelSpec {
            op_id: "reduce.sum".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "reductions carry the deterministic tree; the tree is the specification and the Scalar reference implements it",
        },
        KernelSpec {
            op_id: "reduce.mean".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "as `reduce.sum`: the deterministic tree, then the division by the element count",
        },
        KernelSpec {
            op_id: "reduce.max".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "as `reduce.sum`: the deterministic tree",
        },
        KernelSpec {
            op_id: "reduce.min".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "as `reduce.sum`: the deterministic tree",
        },
        KernelSpec {
            op_id: "reduce.argmax".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "the index of the maximal element, first index on ties",
        },
        KernelSpec {
            op_id: "reduce.argmin".to_owned(),
            candidates: vec![KernelFlavour::DeterministicReduction],
            shape_classes: ANY_STATIC.to_vec(),
            engine: Some("tensor"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "the index of the minimal element, first index on ties",
        },
        KernelSpec {
            op_id: "resource.acquire_model".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact acquisition is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "resource.acquire_tokenizer".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact acquisition is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "resource.acquire_dataset".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("dataset"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact acquisition is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "resource.release_model".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact release is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "resource.release_tokenizer".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact release is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "resource.release_dataset".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("dataset"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "artefact release is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "model.forward".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "the forward pass is an engine call; no native path is published for it",
        },
        KernelSpec {
            op_id: "model.layer_stats".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "the layer statistics are an engine call; no native path is published for it",
        },
        KernelSpec {
            op_id: "io.read".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("runtime"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "file reads are an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "io.write".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("runtime"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "file writes are an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "tokenizer.encode".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "tokenisation is an engine service, not a kernel",
        },
        KernelSpec {
            op_id: "sampling.apply".to_owned(),
            candidates: vec![KernelFlavour::EngineKernelReference],
            shape_classes: vec![ShapeClass::Dynamic],
            engine: Some("inference"),
            fallback: KernelFlavour::ScalarReference,
            rationale: "sampling is an engine service, not a kernel",
        },
    ]
}

/// The specification of an operation, resolved through the family
/// defaults.
pub fn kernel_spec(op_id: &str) -> Option<KernelSpec> {
    if let Some(spec) = specific_specs().into_iter().find(|spec| spec.op_id == op_id) {
        return Some(spec);
    }
    let descriptor = crate::ops::lookup(op_id)?;
    let (engine, rationale) = match descriptor.family {
        crate::ops::OpFamily::Const => (Some("tensor"), "a constant is materialised, not dispatched"),
        crate::ops::OpFamily::Shape => (Some("tensor"), "shape manipulation is an engine kernel"),
        crate::ops::OpFamily::Arith => (Some("tensor"), "elementwise arithmetic is an engine kernel"),
        crate::ops::OpFamily::CmpSelect => (Some("tensor"), "comparison and selection are engine kernels"),
        crate::ops::OpFamily::Reduce => (Some("tensor"), "reductions are engine kernels"),
        crate::ops::OpFamily::Norm => (Some("tensor"), "normalisation is an engine kernel"),
        crate::ops::OpFamily::Act => (Some("tensor"), "activations are engine kernels"),
        crate::ops::OpFamily::Matmul => (Some("tensor"), "matrix products are engine kernels"),
        crate::ops::OpFamily::Attn => (Some("tensor"), "attention is an engine kernel"),
        crate::ops::OpFamily::Rope => (Some("tensor"), "positional encoding is an engine kernel"),
        crate::ops::OpFamily::Embed => (Some("tensor"), "embedding lookup is an engine kernel"),
        crate::ops::OpFamily::GatherScatter => (Some("tensor"), "indexed access is an engine kernel"),
        crate::ops::OpFamily::Cast => (Some("tensor"), "explicit conversion is an engine kernel"),
        crate::ops::OpFamily::Quant => (Some("quantisation"), "quantisation is an engine kernel"),
        crate::ops::OpFamily::Rand => (Some("runtime"), "the seeded stream is a runtime service"),
        crate::ops::OpFamily::Mem => (Some("memory"), "memory operations are memory-engine services"),
        crate::ops::OpFamily::Resource => (Some("runtime"), "artefact handling is a runtime service"),
        crate::ops::OpFamily::Model => (Some("inference"), "model operations are engine calls"),
        crate::ops::OpFamily::Ctl => (Some("runtime"), "control is a runtime service"),
        crate::ops::OpFamily::Io => (Some("runtime"), "I/O is a runtime service"),
    };
    Some(KernelSpec {
        op_id: op_id.to_owned(),
        candidates: vec![KernelFlavour::EngineKernelReference],
        shape_classes: ANY_STATIC.to_vec(),
        engine,
        fallback: KernelFlavour::ScalarReference,
        rationale,
    })
}

/// Selects the kernel specification of an operation for a shape class and
/// a tier.
///
/// Returns `NOVA5010` for an operation id outside the catalogue and
/// `NOVA8021` when the operation has no candidate for the shape class —
/// never a silent default.
pub fn select_kernel(
    op_id: &str,
    shape_class: ShapeClass,
    tier: Tier,
) -> Result<KernelSpec, Diagnostic> {
    let spec = kernel_spec(op_id).ok_or_else(|| {
        Diagnostic::new(
            "NOVA5010",
            format!("the operation `{op_id}` is not in the published catalogue"),
        )
        .with_path("kernel_select".to_owned())
    })?;
    if spec.candidates_for(shape_class, tier).is_empty() {
        return Err(Diagnostic::new(
            "NOVA8021",
            format!(
                "no kernel matches the operation `{op_id}` for the shape class {shape_class:?} on the {} tier",
                tier.as_str()
            ),
        )
        .with_path("kernel_select".to_owned()));
    }
    Ok(spec)
}

/// The element type an operation's operands carry, when the module's type
/// table names it.
pub fn operand_element(module: &crate::module::Module, type_id: u32) -> Option<Element> {
    match module.types.get(type_id as usize) {
        Some(IrType::Tensor { element, .. }) => Some(*element),
        Some(IrType::Scalar(_)) => Some(Element::F32),
        Some(IrType::Buffer { element }) => Some(*element),
        _ => None,
    }
}
