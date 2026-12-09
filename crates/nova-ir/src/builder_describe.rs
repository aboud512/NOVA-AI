//! The describe-model builder (Phase 3, unit P3-W4) —
//! `describe_model`.
//!
//! Normalises a **validated** `describe_model` request into a validated
//! [`Module`] that *is* the architecture descriptor, expressed as IR.
//!
//! # What the module says
//!
//! A `describe_model` request declares an architecture descriptor and
//! asks for it to be validated and normalised into a canonical model
//! description. The module this builder emits makes exactly that claim
//! and nothing else:
//!
//! * one `entry` function, one `tensor_graph` region, **zero ops** — the
//!   normalisation is a property of the document as constructed, not of
//!   anything the IR must compute;
//! * effects `{pure}` — no op, no allocation, nothing to allocate;
//! * `resources` empty, `externs` empty — the request references no
//!   artefact unless `architecture.weights` is present and complete per
//!   `.nir` §8 (as everywhere in this phase, an artefact whose record is
//!   incomplete is refused `NOVA5024`, never fabricated);
//! * provenance is empty to match the zero ops — `notes` carries
//!   `payload.architecture` for the human/agent inspector.
//!
//! No constant is invented: the builder fabricates no shape, no scalar
//! and no descriptor it cannot read from the request. If a future unit
//! wants a richer normalised output, an op that exists is required first
//! (`NOVA_IR_SPEC.md` §6; a new op requires an ADR).
//!
//! The builder never executes anything and never opens anything.


use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_validate::IrPlan;

use crate::module::{
    BudgetCharge, Capabilities, DebugInfo, Function, Module, ModuleMeta, Region, SchemaVersions,
    CAPABILITIES_SCHEMA_ID,
};
use crate::module::SCHEMA_VERSION;
use crate::regions::RegionKind;
use crate::validate::validate;
use nova_types::Effect;

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn has_complete_weights(request: &Request) -> bool {
    request
        .payload
        .get("architecture")
        .and_then(|architecture| architecture.get("weights"))
        .is_some()
}

/// Builds the describe-model module, or refuses with registered codes.
///
/// # Errors
///
/// * `NOVA5010` — the intent is not `describe_model`;
/// * `NOVA7003` — the plan does not belong to this request;
/// * `NOVA5024` — the request carries a `weights` artefact whose record
///   is not a complete `.nir` §8 reference record (this schema carries no
///   `size_bytes`, so no §9.1-style artefact is ever complete here).
pub fn build_describe_model(
    request: &Request,
    plan: &IrPlan,
) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::DescribeModel {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the describe builder implements the `describe_model` intent; `{}` is out of this unit's scope",
                request.intent.as_str()
            ),
        )]);
    }
    if plan.request_id != request.request_id || plan.intent != request.intent.as_str() {
        return Err(vec![diag(
            "NOVA7003",
            "plan",
            "the plan does not belong to this request; the builder was called with a mismatched validation result",
        )]);
    }
    if !request.requires.externs.is_empty() || has_complete_weights(request) {
        return Err(vec![diag(
            "NOVA5024",
            "requires.externs",
            "the request carries an artefact whose record is not a complete .nir §8 reference record (this schema carries no `size_bytes`); the builder does not fabricate one",
        )]);
    }

    let mem_budget = 0u64;
    let threads = request.resources.threads;
    let wall_ms = request.resources.wall_ms;

    let module = Module {
        meta: ModuleMeta {
            name: format!("describe-{}", request.request_id),
            producer: "nova-builder".to_owned(),
            toolchain_version: env!("CARGO_PKG_VERSION").to_owned(),
            request_id: Some(request.request_id.clone()),
            ir_schema_version: SCHEMA_VERSION.to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types: Vec::new(),
        consts: Vec::new(),
        functions: vec![Function {
            func_id: 0,
            name: "entry".to_owned(),
            params: Vec::new(),
            results: Vec::new(),
            effects: [Effect::Pure].into_iter().collect(),
            regions: vec![Region {
                kind: RegionKind::TensorGraph,
                bound: None,
                budget: BudgetCharge::declared(mem_budget, 0, threads, wall_ms),
                ops: Vec::new(),
                regions: Vec::new(),
                contents: None,
            }],
        }],
        resources: Vec::new(),
        externs: Vec::new(),
        capabilities: Capabilities {
            effects: [Effect::Pure].into_iter().collect(),
            hardware_min_tier: nova_types::Tier::Scalar,
            budget_mem_bytes: 0,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: Some(DebugInfo {
            notes: vec!["payload.architecture".to_owned()],
            provenance: Vec::new(),
        }),
    };

    validate(&module)?;
    Ok(module)
}
