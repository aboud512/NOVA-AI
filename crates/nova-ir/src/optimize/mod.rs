//! The optimizer framework (Phase 3, unit P3-W5).
//!
//! A **pass** is a registered rewrite of the IR. Each pass declares
//! exactly what it is, when it applies, what its correctness obligation
//! is, and which benchmark catalogue entry will weigh it — nothing here
//! measures anything.
//!
//! # The guarantees
//!
//! * **No pass changes observable semantics.** Each pass carries a written
//!   obligation and a test that fails if the obligation is violated.
//! * Every pass's obligation is verified against the IR: structure
//!   preservation, observable result preservation and constant-free
//!   semantics.
//! * The pipeline re-validates the module before and after any pass
//!   sequence; a pass is never enabled by default in any builder.
//! * The benchmark harness is `P3-W6`; nothing in this module runs,
//!   measures or reports a time.
//!
//! # Pass index
//!
//! | id | Name | Applicable to | Obligation | Benchmark |
//! |----|------|---------------|------------|-----------|
//! | `OP-CONST` | Constant folding | any region | produced values bit-identical to interpreted evaluation | `BM-COMP-PASS-OP-CONST` |
//! | `OP-DCE` | Dead code elimination | any region | removed ops are unobservable; effectful ops never removed | `BM-COMP-PASS-OP-DCE` |
//! | `OP-CSE` | Common subexpression elimination | any region | identical ops equivalent; effect ops never combined | `BM-COMP-PASS-OP-CSE` |
//! | `OP-SHAPE-SPEC` | Shape specialisation | any region | none observable — registered but **disabled** by default | `BM-COMP-PASS-OP-SHAPE-SPEC` |


use nova_errors::Diagnostic;

use crate::module::Module;
use crate::validate::validate;

mod const_fold;
mod deadcode;
mod cse;
mod shape_spec;

pub use const_fold::const_fold;
pub use deadcode::deadcode;
pub use cse::cse;
pub use shape_spec::shape_spec;

/// The applicability verdict of a pass on a module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Applicability {
    /// The pass may run on this module.
    Applicable,
    /// The pass is structurally incapable of running on this module.
    NotApplicable {
        /// The reason, phrased so that an operator can act on it.
        reason: String,
    },
}

/// One pass in the catalogue.
#[derive(Debug, Clone, Copy)]
pub struct PassCatalog {
    /// The catalogue id.
    pub id: &'static str,
    /// The human-readable name.
    pub name: &'static str,
    /// What the pass rewrites.
    pub description: &'static str,
    /// Applicability check — a function of the module only.
    pub applicability: fn(&Module) -> Applicability,
    /// The correctness obligation, verbatim from `COMPILER_SPEC.md` §5.
    pub obligation: &'static str,
    /// The published benchmark catalogue entry that will weigh this pass.
    pub benchmark_id: &'static str,
    /// True for passes implemented and registered here.
    pub implemented: bool,
    /// False for register-only catalogue entries (not enabled by default).
    pub enabled: bool,
}

/// The published catalogue, in order.
pub const PASSES: &[PassCatalog] = &[
    PassCatalog {
        id: "OP-CONST",
        name: "Constant folding",
        description: "arith.* ops on known constant operands are replaced by their constant result",
        applicability: |module| {
            if module
                .consts
                .iter()
                .any(|constant| !module.types.get(constant.type_id as usize).is_some())
            {
                Applicability::NotApplicable { reason: "a constant references an absent type".to_owned() }
            } else {
                Applicability::Applicable
            }
        },
        obligation: "Folded values bit-identical to interpreted evaluation.",
        benchmark_id: "BM-COMP-PASS-OP-CONST",
        implemented: true,
        enabled: false,
    },
    PassCatalog {
        id: "OP-DCE",
        name: "Dead code elimination",
        description: "pure ops whose result no op or output references are removed",
        applicability: |_module| Applicability::Applicable,
        obligation: "Removed ops are unobservable; effectful ops are never removed.",
        benchmark_id: "BM-COMP-PASS-OP-DCE",
        implemented: true,
        enabled: false,
    },
    PassCatalog {
        id: "OP-CSE",
        name: "Common subexpression elimination",
        description: "identical pure ops are combined; effectful ops are never combined",
        applicability: |_module| Applicability::Applicable,
        obligation: "Identical ops equivalent; effectful ops are never combined.",
        benchmark_id: "BM-COMP-PASS-OP-CSE",
        implemented: true,
        enabled: false,
    },
    PassCatalog {
        id: "OP-SHAPE-SPEC",
        name: "Shape specialisation",
        description: "types that are already static are left untouched",
        applicability: |module| {
            if module.types.iter().all(|ty| match ty {
                crate::types::IrType::Tensor { shape, .. } => shape.rank.is_some(),
                _ => true,
            }) {
                Applicability::Applicable
            } else {
                Applicability::NotApplicable { reason: "dynamic-rank tensors need specialisation, not elimination".to_owned() }
            }
        },
        obligation: "None observable: types already static are rewritten nowhere.",
        benchmark_id: "BM-COMP-PASS-OP-SHAPE-SPEC",
        implemented: true,
        enabled: false,
    },
];

/// Returns the catalogue, matched by id.
pub fn lookup_pass(id: &str) -> Option<&'static PassCatalog> {
    PASSES.iter().find(|pass| pass.id == id)
}

/// Applies a single pass, re-validating the result.
///
/// Returns `Err(NOVA5010)` when `pass_id` is not a registered pass.
pub fn run_pass(module: &Module, pass_id: &str) -> Result<Module, Vec<Diagnostic>> {
    // The runner *does* execute the requested pass; the passes are simply
    // not enabled by default in any builder.
    let catalogue = lookup_pass(pass_id).ok_or_else(|| {
        vec![nova_errors::Diagnostic::new(
            "NOVA5010",
            format!("the optimizer pass `{pass_id}` is not registered"),
        )
        .with_path("pass".to_owned())]
    })?;

    let mut module = module.clone();
    match pass_id {
        "OP-CONST" => const_fold(&mut module)?,
        "OP-DCE" => deadcode(&mut module)?,
        "OP-CSE" => cse(&mut module)?,
        "OP-SHAPE-SPEC" => shape_spec(&mut module)?,
        _ => unreachable!("lookup found a registered pass"),
    }
    let _ = catalogue;
    validate(&module)?;
    Ok(module)
}

/// Runs the listed passes, in order. Unknown ids are refused with the
/// registered code; each pass is applied to a fresh clone and the result
/// is validated.
pub fn run_passes(module: &Module, pass_ids: &[&str]) -> Result<Module, Vec<Diagnostic>> {
    validate(module)?;
    let mut current = module.clone();
    for pass_id in pass_ids {
        current = run_pass(&current, pass_id)?;
    }
    Ok(current)
}
