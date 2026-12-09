//! The inspection builder (Phase 3, unit P3-W4) — `inspect`.
//!
//! Lowers a **validated** `inspect` request into a validated [`Module`]
//! that is a **read-only stub**: the request wants to look at something
//! that exists (`NOVA_AGENT_INTERFACE_SPEC.md`, `AGENT_CAPABILITY_DISCOVERY_SPEC.md`),
//! and the module it gets carries exactly the claim that something is
//! being inspected — never that anything will be produced.
//!
//! # What the module says
//!
//! * one `entry` function, one `tensor_graph` region with **zero ops** —
//!   an inspection has no computation to emit;
//! * effects `{pure}` — the catalogue's `inspect` operation is `pure`;
//! * `resources` empty, `externs` empty, `consts` empty — an inspection
//!   target is not a resource, not an artefact, not a constant;
//! * provenance is empty to match the zero ops; `notes` carries the
//!   `payload.target.kind` path so the inspector reading the module knows
//!   *what kind* of target was inspected — the builder fabricates no
//!   kind, no id and no version;
//! * the module **does not and cannot** fabricate the inspection result:
//!   the result exists only when read, by the runtime, in a later phase.
//!
//! The builder never reads anything and never produces an inspection
//! result.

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

fn target_kind(request: &Request) -> Option<&str> {
    request
        .payload
        .get("target")
        .and_then(|target| target.get("kind"))
        .and_then(nova_canonical::Value::as_str)
}

/// Builds the inspect stub module, or refuses with registered codes.
///
/// # Errors
///
/// * `NOVA5010` — the intent is not `inspect`;
/// * `NOVA7003` — the plan does not belong to this request;
/// * `NOVA1006` — the request carries no `target.kind` (the pipeline
///   refuses this first; defensive here).
pub fn build_inspect(request: &Request, plan: &IrPlan) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::Inspect {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the inspect builder implements the `inspect` intent; `{}` is out of this unit's scope",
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

    let Some(kind) = target_kind(request) else {
        return Err(vec![diag(
            "NOVA1006",
            "payload.target.kind",
            "the inspect target carries no `kind`",
        )]);
    };
    if kind.is_empty() {
        return Err(vec![diag(
            "NOVA1006",
            "payload.target.kind",
            "the inspect target carries no `kind`",
        )]);
    }

    let mem_budget = 0u64;
    let threads = request.resources.threads;
    let wall_ms = request.resources.wall_ms;

    let module = Module {
        meta: ModuleMeta {
            name: format!("inspect-{}", request.request_id),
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
            notes: vec!["payload.target".to_owned()],
            provenance: Vec::new(),
        }),
    };

    validate(&module)?;
    Ok(module)
}
