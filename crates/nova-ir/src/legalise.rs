//! The legalisation plan (Phase 3, unit P3-W6).
//!
//! Legalisation turns region-structured IR into *units the scheduler can
//! place* (`COMPILER_SPEC.md` §6). This module produces that plan as
//! data. **It generates no code, dispatches nothing, schedules nothing
//! and measures nothing.** The plan is a description of what a later
//! phase would have to build; the module it describes is not modified.
//!
//! # What the plan says
//!
//! For every op of every region, the plan names:
//!
//! * the op id, unchanged;
//! * the **lowered kind** — what the op becomes as a unit;
//! * the **kernel specification** the op would dispatch through, when the
//!   op is a computation (`kernel_select::select_kernel`), or `None` when
//!   the op is a service, a control op or a constant;
//! * the **rationale** — why it lands there.
//!
//! Every tensor op lowers to an *engine kernel reference*. No op is yet
//! eligible for native synthesis: the native path is a later phase
//! (`COMPILER_SPEC.md` §7), and the allow-list of fusable patterns
//! (ADR-0023) names no synthesised pattern yet.
//!
//! # Region kinds
//!
//! The region-to-unit mapping is the table of `COMPILER_SPEC.md` §6:
//! `tensor_graph` → a kernel call group, `control_region` → a bounded loop
//! unit, `train_loop` → a step unit, `orchestration` → an ordered phase
//! unit sequence, `data_source` → a source descriptor, `safepoint` → a
//! checkpoint marker.

use nova_errors::Diagnostic;
use crate::kernel_select::{select_kernel, ShapeClass, Tier};
use crate::module::{Module, OpInstance, Region};
use crate::regions::RegionKind;

/// What a region becomes when it is legalised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoweredUnit {
    /// A group of kernel calls (`tensor_graph`).
    KernelCallGroup,
    /// A bounded loop unit with a materialised trip count
    /// (`control_region`).
    BoundedLoopUnit,
    /// A training-step unit (`train_loop`).
    TrainingStepUnit,
    /// An ordered sequence of phase units (`orchestration`).
    PhaseUnitSequence,
    /// A source descriptor bound to an artefact (`data_source`).
    SourceDescriptor,
    /// A checkpoint marker the runtime can poll (`safepoint`).
    CheckpointMarker,
}

impl LoweredUnit {
    /// The unit's name, as the plan prints it.
    pub fn as_str(self) -> &'static str {
        match self {
            LoweredUnit::KernelCallGroup => "kernel_call_group",
            LoweredUnit::BoundedLoopUnit => "bounded_loop_unit",
            LoweredUnit::TrainingStepUnit => "training_step_unit",
            LoweredUnit::PhaseUnitSequence => "phase_unit_sequence",
            LoweredUnit::SourceDescriptor => "source_descriptor",
            LoweredUnit::CheckpointMarker => "checkpoint_marker",
        }
    }
}

/// The lowered form of one op.
#[derive(Debug, Clone, PartialEq)]
pub struct LegalisedOp {
    /// The catalogue operation id, unchanged.
    pub op_id: String,
    /// What the op becomes.
    pub lowered_kind: LoweredUnit,
    /// The kernel specification the op would dispatch through, when it is
    /// a computation.
    pub kernel: Option<crate::kernel_select::KernelSpec>,
    /// Why the op lands there.
    pub rationale: String,
}

/// The lowered form of one region.
#[derive(Debug, Clone, PartialEq)]
pub struct LegalisedRegion {
    /// The region kind, unchanged.
    pub kind: RegionKind,
    /// What the region becomes.
    pub lowered_kind: LoweredUnit,
    /// The materialised trip count, for a bounded region.
    pub trip_count: Option<u64>,
    /// The lowered ops, in document order.
    pub ops: Vec<LegalisedOp>,
    /// The lowered child regions, in document order.
    pub regions: Vec<LegalisedRegion>,
}

/// The legalisation plan of a module.
#[derive(Debug, Clone, PartialEq)]
pub struct LegalisationPlan {
    /// The lowered regions of every function, in document order.
    pub regions: Vec<LegalisedRegion>,
    /// What the plan does not do.
    pub notes: Vec<String>,
}

/// The unit a region kind becomes.
fn unit_of(kind: RegionKind) -> LoweredUnit {
    match kind {
        RegionKind::TensorGraph => LoweredUnit::KernelCallGroup,
        RegionKind::ControlRegion => LoweredUnit::BoundedLoopUnit,
        RegionKind::TrainLoop => LoweredUnit::TrainingStepUnit,
        RegionKind::Orchestration => LoweredUnit::PhaseUnitSequence,
        RegionKind::DataSource => LoweredUnit::SourceDescriptor,
        RegionKind::Safepoint => LoweredUnit::CheckpointMarker,
    }
}

/// Whether an op is a computation that a kernel could serve.
fn is_kernel_op(op: &OpInstance) -> bool {
    !matches!(
        op.op_id.as_str(),
        "const.scalar" | "const.shape" | "const.tensor" | "mem.alloc" | "mem.free" | "mem.copy"
            | "mem.fill" | "mem.view" | "ctl.br" | "ctl.cond_br" | "ctl.yield" | "ctl.break"
    )
}

/// The rationale a lowered op carries.
fn rationale_for(op: &OpInstance, kind: LoweredUnit) -> String {
    if op.op_id.starts_with("const.") {
        return "a constant is materialised in place; it is not dispatched".to_owned();
    }
    if op.op_id.starts_with("mem.") {
        return "memory handling is a memory-engine service; it is not dispatched".to_owned();
    }
    if op.op_id.starts_with("ctl.") {
        return "control flow is resolved by the runtime's scheduler, not by a kernel".to_owned();
    }
    if op.op_id.starts_with("resource.") {
        return "artefact handling is a runtime service; it is not dispatched".to_owned();
    }
    if op.op_id.starts_with("io.") {
        return "I/O is a runtime service; it is not dispatched".to_owned();
    }
    format!(
        "the op becomes a {} element dispatched through the owning engine's kernel reference; no native synthesis is eligible yet",
        kind.as_str()
    )
}

/// The legalisation plan of a module.
///
/// The module is read, never written: the plan is a description, and the
/// module it describes is unchanged (`COMPILER_SPEC.md` §6 is a mapping,
/// not a rewrite, at this phase).
pub fn legalise(module: &Module) -> Result<LegalisationPlan, Vec<Diagnostic>> {
    let mut regions = Vec::new();
    let mut diagnostics = Vec::new();

    for function in &module.functions {
        for region in &function.regions {
            match legalise_region(module, region) {
                Ok(legalised) => regions.push(legalised),
                Err(found) => diagnostics.extend(found),
            }
        }
    }

    if diagnostics.is_empty() {
        Ok(LegalisationPlan {
            regions,
            notes: vec![
                "no native synthesis is eligible yet: every tensor op lowers to an engine kernel reference (COMPILER_SPEC.md §7 is a later phase)".to_owned(),
                "no kernel is dispatched and no code is generated by this plan; the Scalar reference remains the fallback of every specification (ADR-0027 §1)".to_owned(),
                "no measurement is taken and no performance claim is made or implied".to_owned(),
            ],
        })
    } else {
        Err(diagnostics)
    }
}

fn legalise_region(module: &Module, region: &Region) -> Result<LegalisedRegion, Vec<Diagnostic>> {
    let lowered_kind = unit_of(region.kind);
    let mut ops = Vec::with_capacity(region.ops.len());
    let mut diagnostics = Vec::new();

    for op in &region.ops {
        let kernel = if is_kernel_op(op) {
            let shape_class = op
                .operands
                .first()
                .and_then(|type_id| module.types.get(*type_id as usize))
                .map(ShapeClass::of)
                .unwrap_or(ShapeClass::Dynamic);
            match select_kernel(&op.op_id, shape_class, Tier::Scalar) {
                Ok(spec) => Some(spec),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    None
                }
            }
        } else {
            None
        };
        ops.push(LegalisedOp {
            op_id: op.op_id.clone(),
            lowered_kind,
            kernel,
            rationale: rationale_for(op, lowered_kind),
        });
    }

    let mut regions = Vec::with_capacity(region.regions.len());
    for child in &region.regions {
        match legalise_region(module, child) {
            Ok(legalised) => regions.push(legalised),
            Err(found) => diagnostics.extend(found),
        }
    }

    if diagnostics.is_empty() {
        Ok(LegalisedRegion {
            kind: region.kind,
            lowered_kind,
            trip_count: region.bound,
            ops,
            regions,
        })
    } else {
        Err(diagnostics)
    }
}
