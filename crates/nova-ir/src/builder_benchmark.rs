//! The benchmark-dispatch builder (Phase 3, unit P3-W4) —
//! `run_benchmark`.
//!
//! Lowers a **validated** `run_benchmark` request into a validated
//! [`Module`] that *names* the benchmark. It never runs it.
//!
//! # What the module says
//!
//! The catalogue's published benchmark identifiers are not IR operations;
//! the measurements they name belong to the harness, which does not exist
//! in this phase. The module this builder emits is the *dispatch
//! signature* of one benchmark run:
//!
//! * one `entry` function, one `control_region` region with `bound = 1` —
//!   one step, because a signature is not a measurement;
//! * op: `const.tensor` whose payload is the UTF-8 bytes of the
//!   `benchmark.id` — a faithful, unaltered encoding of the identifier,
//!   never a measurement of it;
//! * effects `{mem, fs}` — the catalogue operation `run_benchmark` carries
//!   both effects; a module whose manifest admitted less would not
//!   re-validate (`NOVA3003`). No `net`, no `unsafe`, no `io.*`;
//! * resources: none — the wall-clock budget is declared on the region's
//!   charge, not reserved anywhere;
//! * externs: none;
//! * provenance: one record naming `payload.benchmark.id`.
//!
//! The module is **not a benchmark run**. No timing is taken, no result is
//! produced, and no benchmark harness is implied by its existence.
//!
//! The builder never opens anything and never measures anything.

use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_validate::IrPlan;

use crate::module::{
    BudgetCharge, Capabilities, DebugInfo, Function, Module, ModuleMeta, OpInstance, OpProvenance,
    Region, SchemaVersions, CAPABILITIES_SCHEMA_ID,
};
use crate::module::SCHEMA_VERSION;
use crate::regions::RegionKind;
use crate::types::{Dimension, Element, IrType};
use crate::validate::validate;
use nova_types::Effect;

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn benchmark_id(request: &Request) -> Option<&str> {
    request
        .payload
        .get("benchmark")
        .and_then(|benchmark| benchmark.get("id"))
        .and_then(nova_canonical::Value::as_str)
}

/// Builds the benchmark-dispatch module, or refuses with registered codes.
///
/// # Errors
///
/// * `NOVA5010` — the intent is not `run_benchmark`;
/// * `NOVA7003` — the plan does not belong to this request;
/// * `NOVA1004` — the request carries no `benchmark.id` (the pipeline
///   refuses this first, `NOVA1006`; defensive here).
pub fn build_run_benchmark(
    request: &Request,
    plan: &IrPlan,
) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::RunBenchmark {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the benchmark builder implements the `run_benchmark` intent; `{}` is out of this unit's scope",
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

    let Some(id) = benchmark_id(request) else {
        return Err(vec![diag(
            "NOVA1004",
            "payload.benchmark.id",
            "the request carries no `benchmark.id`",
        )]);
    };
    if id.is_empty() {
        return Err(vec![diag(
            "NOVA1004",
            "payload.benchmark.id",
            "the request carries no `benchmark.id`",
        )]);
    }

    let mem_budget = 0u64;
    let threads = request.resources.threads;
    let wall_ms = request.resources.wall_ms;

    // Type table: one byte tensor holding the benchmark id, verbatim.
    let bytes = id.as_bytes().to_vec();
    let id_type = IrType::tensor(Element::U8, vec![Dimension::Concrete(bytes.len() as u64)]);
    let effects: std::collections::BTreeSet<Effect> =
        [Effect::Mem, Effect::Fs, Effect::Pure].into_iter().collect();

    let module = Module {
        meta: ModuleMeta {
            name: format!("benchmark-{}", request.request_id),
            producer: "nova-builder".to_owned(),
            toolchain_version: env!("CARGO_PKG_VERSION").to_owned(),
            request_id: Some(request.request_id.clone()),
            ir_schema_version: SCHEMA_VERSION.to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types: vec![id_type],
        consts: vec![crate::module::ConstantDecl {
            const_id: 0,
            type_id: 0,
            bytes,
        }],
        functions: vec![Function {
            func_id: 0,
            name: "entry".to_owned(),
            params: Vec::new(),
            results: vec![0],
            effects,
            regions: vec![Region {
                kind: RegionKind::ControlRegion,
                bound: Some(1),
                budget: BudgetCharge::declared(mem_budget, 1, threads, wall_ms),
                ops: vec![OpInstance {
                    op_id: "const.tensor".to_owned(),
                    operands: vec![],
                    results: vec![0],
                }],
                regions: Vec::new(),
                contents: None,
            }],
        }],
        resources: Vec::new(),
        externs: Vec::new(),
        capabilities: Capabilities {
            effects: [Effect::Pure, Effect::Fs, Effect::Mem].into_iter().collect(),
            hardware_min_tier: nova_types::Tier::Scalar,
            budget_mem_bytes: 0,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: Some(DebugInfo {
            notes: Vec::new(),
            provenance: vec![OpProvenance {
                func_id: 0,
                op_index: 0,
                request_id: request.request_id.clone(),
                request_path: "payload.benchmark.id".to_owned(),
                intent: "run_benchmark".to_owned(),
            }],
        }),
    };

    validate(&module)?;
    Ok(module)
}
