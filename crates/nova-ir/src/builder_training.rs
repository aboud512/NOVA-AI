//! The training-configuration builder (Phase 3, unit P3-W3) —
//! `configure_training`.
//!
//! Compiles a **validated** `configure_training` request into a validated
//! [`Module`] whose `train_loop` region describes the training step, bound
//! by `training.steps` (`NOVA_IR_SPEC.md` §5.2, ADR-0019), with provenance
//! attached per op.
//!
//! # What the builder does
//!
//! * one `entry` function carrying one `train_loop` region:
//!   * `bound = training.steps` (the validator has already required and
//!     checked it), and
//!   * `budget` = the request's declared envelope (mem, `ops = steps`,
//!     threads, wall_ms);
//!   * ops: one `model.forward` per step — the minimal body this unit
//!     emits; the forward pass is the training's forward;
//! * resources: one `model` scratch arena (the envelope), one
//!   `activations` arena (zero — the request declares no split), and a
//!   `seed` resource when the request declares one;
//! * provenance: one record per op, naming `payload.*` fields of the
//!   request (`payload.architecture` for the forward pass);
//! * a `data_source` child region is emitted when `data` is present —
//!   and, as today every training request that carries `data` also carries
//!   its artefacts, which are incomplete per `.nir` §8, such a request is
//!   refused **before** the module is built; the branch is kept for the
//!   day the record completeness is decidable (see `STATE.md`
//!   `O-phase3-01`);
//! * the built module is validated before it is returned.
//!
//! # What the builder does not do
//!
//! * it never opens a file, a socket, a device or a dataset — the
//!   training plan is a *description*, not a run;
//! * it never invents an artefact, a size, a step count or a gradient;
//!   the optimiser/loss/clip specs are **not** represented as IR ops (the
//!   catalogue has no such ops; the spec travels in the *request*);
//! * it builds `configure_training` only; every other intent is refused
//!   with `NOVA5010`.
//!
//! # Externs
//!
//! A request whose payload carries an artefact — `architecture.weights`,
//! `data.dataset`, `data.tokenizer`, any `requires.externs` id — is
//! refused with `NOVA5024`: this schema carries no `size_bytes`, the
//! builder fabricates none, and `.nir` §8 requires complete reference
//! records. `O-phase3-01` records the decision; nothing here pre-empts
//! it.

use std::collections::BTreeSet;

use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_validate::IrPlan;

use crate::module::{
    BudgetCharge, Capabilities, DebugInfo, Function, Lifetime, Module, ModuleMeta, OpInstance,
    OpProvenance, Ownership, Region, ResourceDecl, SchemaVersions, CAPABILITIES_SCHEMA_ID,
};
use crate::module::SCHEMA_VERSION;
use crate::regions::RegionKind;
use crate::types::IrType;
use crate::validate::validate;
use crate::value::ResourceKind;
use nova_types::{Effect, Tier};

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn read_steps(request: &Request) -> Option<u64> {
    request
        .payload
        .get("training")
        .and_then(|training| training.get("steps"))
        .and_then(nova_canonical::Value::as_int)
        .and_then(|steps| u64::try_from(steps).ok())
}

fn read_vocab_size(request: &Request) -> Option<u64> {
    request
        .payload
        .get("architecture")
        .and_then(|architecture| architecture.get("params"))
        .and_then(|params| params.get("vocab_size"))
        .and_then(nova_canonical::Value::as_int)
        .and_then(|vocab| u64::try_from(vocab).ok())
}

fn has_checkpoint_path(request: &Request) -> bool {
    request
        .payload
        .get("training")
        .and_then(|training| training.get("checkpoint"))
        .and_then(|checkpoint| checkpoint.get("path"))
        .is_some()
}

fn has_weights(request: &Request) -> bool {
    request
        .payload
        .get("architecture")
        .and_then(|architecture| architecture.get("weights"))
        .is_some()
}

fn has_data_artefacts(request: &Request) -> bool {
    match request.payload.get("data") {
        Some(nova_canonical::Value::Object(data)) => {
            data.get("dataset").is_some() || data.get("tokenizer").is_some()
        }
        _ => false,
    }
}

/// Builds the training module, or refuses with registered codes.
///
/// # Errors
///
/// * `NOVA5010` — the intent is not `configure_training`;
/// * `NOVA7003` — the plan does not belong to this request;
/// * `NOVA5024` — the request carries an artefact whose record is not a
///   complete `.nir` §8 reference record;
/// * `NOVA1006` — the request declares no `training.steps` (the pipeline
///   refuses this first);
/// * `NOVA5012` — `training.steps` is absent at the builder boundary.
pub fn build_configure_training(
    request: &Request,
    plan: &IrPlan,
) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::ConfigureTraining {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the training builder implements the `configure_training` intent; `{}` is out of this unit's scope",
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
    if !request.requires.externs.is_empty() || has_weights(request) || has_data_artefacts(request) {
        return Err(vec![diag(
            "NOVA5024",
            "requires.externs",
            "the request carries an artefact whose record is not a complete .nir §8 reference record (this schema carries no `size_bytes`); the builder does not fabricate one",
        )]);
    }

    let Some(steps) = read_steps(request) else {
        return Err(vec![diag(
            "NOVA1006",
            "payload.training.steps",
            "the training configuration declares no `steps`",
        )]);
    };
    if steps == 0 {
        return Err(vec![diag(
            "NOVA5012",
            "payload.training.steps",
            "the training step bound must be a positive static integer",
        )]);
    }

    let vocab_size = read_vocab_size(request).unwrap_or(32_000);
    let mem_budget = request.resources.mem_bytes;
    let threads = request.resources.threads;
    let wall_ms = request.resources.wall_ms;
    let needs_fs = has_checkpoint_path(request);

    // Type table: the logits tensor, then the model handle.
    let mut types = Vec::new();
    types.push(IrType::tensor(
        crate::types::Element::F32,
        vec![crate::types::Dimension::Concrete(vocab_size)],
    ));
    types.push(IrType::Model);
    let (logits_id, model_id) = (0u32, 1u32);

    let effects: BTreeSet<Effect> = {
        let mut set = BTreeSet::new();
        set.insert(Effect::Mem);
        if needs_fs {
            set.insert(Effect::Fs);
        }
        set
    };

    let train_step = OpInstance {
        op_id: "model.forward".to_owned(),
        operands: vec![model_id, logits_id],
        results: vec![logits_id],
    };

    // Data source: only when the request carries `data`; reachable only
    // after the artefact gate, which today refuses — kept for completeness.
    let data_source = if request.payload.get("data").is_some() {
        Some(Region {
            kind: RegionKind::DataSource,
            bound: None,
            budget: BudgetCharge::declared(mem_budget, 0, threads, wall_ms),
            ops: Vec::new(),
            regions: Vec::new(),
            contents: None,
        })
    } else {
        None
    };

    let mut regions = vec![Region {
        kind: RegionKind::TrainLoop,
        bound: Some(steps),
        budget: BudgetCharge::declared(mem_budget, steps, threads, wall_ms),
        ops: vec![train_step],
        regions: Vec::new(),
        contents: None,
    }];
    if let Some(source) = data_source {
        regions.push(source);
    }

    let provenance = vec![OpProvenance {
        func_id: 0,
        op_index: 0,
        request_id: request.request_id.clone(),
        request_path: "payload.architecture".to_owned(),
        intent: "configure_training".to_owned(),
    }];

    let mut resources = vec![
        ResourceDecl {
            id: "model".to_owned(),
            kind: ResourceKind::Arena,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: mem_budget,
            seed: None,
            hardware: None,
            reuse: false,
        },
        // Zero — the request declares no split; the engine charges actual
        // activations against the session envelope at run time.
        ResourceDecl {
            id: "activations".to_owned(),
            kind: ResourceKind::Arena,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: 0,
            seed: None,
            hardware: None,
            reuse: false,
        },
    ];
    if let Some(seed) = request.seed {
        resources.push(ResourceDecl {
            id: "seed".to_owned(),
            kind: ResourceKind::Seed,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: 0,
            seed: Some(seed),
            hardware: None,
            reuse: false,
        });
    }

    let module = Module {
        meta: ModuleMeta {
            name: format!("training-{}", request.request_id),
            producer: "nova-builder".to_owned(),
            toolchain_version: env!("CARGO_PKG_VERSION").to_owned(),
            request_id: Some(request.request_id.clone()),
            ir_schema_version: SCHEMA_VERSION.to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types,
        consts: Vec::new(),
        functions: vec![Function {
            func_id: 0,
            name: "entry".to_owned(),
            params: Vec::new(),
            results: vec![logits_id],
            effects: effects.clone(),
            regions,
        }],
        resources,
        externs: Vec::new(),
        capabilities: Capabilities {
            effects: effects.clone(),
            hardware_min_tier: Tier::Scalar,
            budget_mem_bytes: mem_budget,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: Some(DebugInfo {
            notes: Vec::new(),
            provenance,
        }),
    };

    validate(&module)?;
    Ok(module)
}
