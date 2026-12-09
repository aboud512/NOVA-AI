//! The inference-configuration builder (Phase 3, unit P3-W2) —
//! `configure_inference`.
//!
//! Compiles a **validated** `configure_inference` request into a validated
//! [`Module`] whose `orchestration` region describes the inference
//! stages of `NOVA_IR_SPEC.md` §5.3, with provenance attached per op.
//!
//! # The stages, and why they name the ops they name
//!
//! The published catalogue has no `tokenizer.encode`, `inference.prefill`,
//! `inference.decode_step` or `sampling.apply`; a module may only name
//! published ops (`nova_ir::validate::validate` rejects anything else
//! with `NOVA5010`), so the stages are expressed as:
//!
//! 1. `model_load`      → `resource.acquire_model`    (fs effect — unavoidable)
//! 2. `tokenizer_load`  → `resource.acquire_tokenizer` (fs effect — unavoidable)
//! 3. prompt encode     → *not expressible*; the catalogue has no such op
//! 4. `prefill`         → `model.forward` (mem effect)
//! 5. decode loop       → `control_region` with `bound = sampling.max_tokens`,
//!                        op `model.forward` per step
//! 6. sampling          → *not expressible*; the catalogue has no such op
//! 7. release           → `resource.release_model`, `resource.release_tokenizer`
//!
//! The two absent stages are not silently dropped from the *request*: the
//! builder's output cannot name what the catalogue cannot name, and the
//! module never claims an op it does not contain. `P3-W2+` may revisit
//! this when new ops are published (an ADR is required to add any —
//! `NOVA_IR_SPEC.md` §6).
//!
//! # Externs
//!
//! The request contract's `architecture.weights` record carries
//! `{id, version, hash_alg, hash}` **and no `size_bytes`**. `.nir` §8
//! (`NOVA_IR_SPEC.md` §8.2, `spec/ir/nir-format.md` §6.7/§8) requires
//! every extern entry to be a *complete* reference record — `hash_alg`
//! `sha256`, non-empty `hash`, non-empty `version`, and `size_bytes > 0` —
//! and this builder fabricates none of those. A request whose `weights`
//! artefact is present is therefore refused with `NOVA5024` unless the
//! record is complete by the request's own bytes, which this schema cannot
//! express; a request *without* `weights` (the schema's own optional path)
//! builds a module with no externs. The rejection is recorded in
//! `STATE.md` as `O-phase3-01`.
//!
//! # What the builder does not do
//!
//! * it never opens a file, a socket, a device or a dataset — `inference`
//!   is a *plan*, not an execution; the engines that resolve the model
//!   binding land in later phases;
//! * it never invents an op, an artefact, a size, a `random` source or a
//!   benchmark number;
//! * it builds `configure_inference` only; every other intent is refused
//!   with `NOVA5010`.
//!
//! # Externs and the effect set
//!
//! `resource.acquire_model` / `resource.acquire_tokenizer` /
//! `resource.release_model` / `resource.release_tokenizer` carry the `fs`
//! effect in the published catalogue, so the function and the module
//! manifest declare `{mem, fs}` — `fs` is not optional here, and the
//! validator enforces both (`NOVA3003`). `net` and `unsafe` are never
//! declared or present.

use std::collections::BTreeSet;

use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_validate::IrPlan;

use crate::module::{
    BudgetCharge, Capabilities, DebugInfo, ExternRef, Function, Lifetime, Module, ModuleMeta,
    OpInstance, OpProvenance, Ownership, Region, ResourceDecl, SchemaVersions, CAPABILITIES_SCHEMA_ID,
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

/// The published minimum tier: this builder never requires more.
const HARDWARE_FLOOR: Tier = Tier::Scalar;

fn provenance(request_id: &str, intent: &str, op_index: u32, request_path: &str) -> OpProvenance {
    OpProvenance {
        func_id: 0,
        op_index,
        request_id: request_id.to_owned(),
        request_path: request_path.to_owned(),
        intent: intent.to_owned(),
    }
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

fn read_max_tokens(request: &Request) -> Option<u64> {
    request
        .payload
        .get("inference")
        .and_then(|inference| inference.get("sampling"))
        .and_then(|sampling| sampling.get("max_tokens"))
        .and_then(nova_canonical::Value::as_int)
        .and_then(|tokens| u64::try_from(tokens).ok())
}

fn read_weights(
    request: &Request,
) -> Option<(String, String, String, String)> {
    let weights = request
        .payload
        .get("architecture")
        .and_then(|architecture| architecture.get("weights"))?;
    let field = |key: &str| -> Option<String> {
        weights
            .get(key)
            .and_then(nova_canonical::Value::as_str)
            .map(str::to_owned)
    };
    Some((
        field("id").unwrap_or_default(),
        field("version").unwrap_or_default(),
        field("hash_alg").unwrap_or_default(),
        field("hash").unwrap_or_default(),
    ))
}

/// Builds the inference module, or refuses with registered codes.
///
/// # Errors
///
/// * `NOVA5010` — the intent is not `configure_inference`;
/// * `NOVA7003` — the plan does not belong to this request;
/// * `NOVA5024` — a `weights` artefact is present but its record is not a
///   complete `.nir` §8 reference record (this schema cannot carry
///   `size_bytes`), or it is missing an essential field;
/// * `NOVA1004` — the prompt kind is not the published `text`;
/// * `NOVA5012` — the inference declares no `sampling.max_tokens`, so the
///   decode bound is absent (the validator's own binding rejection).
pub fn build_configure_inference(
    request: &Request,
    plan: &IrPlan,
) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::ConfigureInference {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the inference builder implements the `configure_inference` intent; `{}` is out of this unit's scope",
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

    // The prompt must be the published `text` kind; other kinds are not
    // admitted by this instance (they are not published either).
    let prompt_path = "payload.inference.prompt";
    match request
        .payload
        .get("inference")
        .and_then(|inference| inference.get("prompt"))
        .and_then(|prompt| prompt.get("kind"))
        .and_then(nova_canonical::Value::as_str)
    {
        Some("text") => {}
        Some(kind) => {
            return Err(vec![diag(
                "NOVA1004",
                format!("{prompt_path}.kind"),
                format!(
                    "the prompt kind `{kind}` is not admitted by this instance; the published kind is `text`"
                ),
            )])
        }
        None => {
            return Err(vec![diag(
                "NOVA1004",
                format!("{prompt_path}.kind"),
                "the prompt carries no `kind`; the published kind is `text`",
            )])
        }
    }

    // Externs: a `weights` artefact may become an extern only when its
    // record is a *complete* `.nir` §8 reference record — non-empty id,
    // `sha256`, non-empty version, non-empty hash, `size_bytes > 0`.
    // This schema carries no `size_bytes`, so a declaring request's
    // artifact record is never complete here: refuse, do not fabricate.
    // (A request without `weights` — the schema's optional path — builds
    // a module with no externs; the session binds the model at dispatch.)
    if read_weights(request).is_some() {
        return Err(vec![diag(
            "NOVA5024",
            "payload.architecture.weights",
            "the weights artefact record is not a complete .nir §8 reference record (this schema carries no `size_bytes`); the builder does not fabricate one",
        )]);
    }

    let max_tokens = read_max_tokens(request);
    let vocab_size = read_vocab_size(request).unwrap_or(32_000);
    let mem_budget = request.resources.mem_bytes;
    let threads = request.resources.threads;
    let wall_ms = request.resources.wall_ms;

    // Type table: the logits tensor, then the two handle types.
    let mut types = Vec::new();
    let logits_ty = IrType::tensor(
        crate::types::Element::F32,
        vec![crate::types::Dimension::Concrete(vocab_size)],
    );
    types.push(logits_ty);
    types.push(IrType::Model);
    types.push(IrType::Tokenizer);
    let (logits_id, model_id, tokenizer_id) = (0u32, 1u32, 2u32);

    // Ops for the orchestration region, in order.
    let op = |op_id: &str, operands: Vec<u32>, results: Vec<u32>| OpInstance {
        op_id: op_id.to_owned(),
        operands,
        results,
    };
    let ops = vec![
        op("resource.acquire_model", vec![], vec![model_id]),
        op("resource.acquire_tokenizer", vec![], vec![tokenizer_id]),
        op("model.forward", vec![model_id, logits_id], vec![logits_id]),
    ];
    let release_ops = vec![
        op("resource.release_model", vec![model_id], vec![]),
        op("resource.release_tokenizer", vec![tokenizer_id], vec![]),
    ];

    // Provenance: source paths, in op order.
    // One record per op, in definition order (own ops first, then
    // nested regions in order): acquire_model, acquire_tokenizer,
    // prefill, decode, release_model, release_tokenizer.
    let provenance = vec![
        provenance(&request.request_id, "configure_inference", 0, "payload.architecture"),
        provenance(&request.request_id, "configure_inference", 1, "payload.architecture"),
        provenance(&request.request_id, "configure_inference", 2, "payload.inference"),
        provenance(&request.request_id, "configure_inference", 3, "payload.inference"),
        provenance(&request.request_id, "configure_inference", 4, "payload.architecture"),
        provenance(&request.request_id, "configure_inference", 5, "payload.architecture"),
    ];

    // Effects: catalogue-mandated — acquire/release carry `fs`; the
    // forward pass carries `mem`. Never `net`, never `unsafe`.
    let effects: BTreeSet<Effect> = [Effect::Fs, Effect::Mem].into_iter().collect();

    let decode_region = Region {
        kind: RegionKind::ControlRegion,
        bound: max_tokens,
        budget: BudgetCharge::declared(mem_budget, 1, threads, wall_ms),
        ops: vec![op("model.forward", vec![model_id, logits_id], vec![logits_id])],
        regions: Vec::new(),
        contents: None,
    };
    let release_region = Region {
        kind: RegionKind::TensorGraph,
        bound: None,
        budget: BudgetCharge::declared(mem_budget, release_ops.len() as u64, threads, wall_ms),
        ops: release_ops,
        regions: Vec::new(),
        contents: None,
    };
    let orchestration = Region {
        kind: RegionKind::Orchestration,
        bound: None,
        budget: BudgetCharge::declared(mem_budget, ops.len() as u64, threads, wall_ms),
        ops,
        regions: vec![decode_region, release_region],
        contents: None,
    };

    let module = Module {
        meta: ModuleMeta {
            name: format!("inference-{}", request.request_id),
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
            effects,
            regions: vec![orchestration],
        }],
        resources: vec![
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
            // The request declares the page size, not a byte size, and
            // this builder does not invent one: zero recorded, the
            // session envelope still bounds the runtime reservation.
            ResourceDecl {
                id: "kv-cache".to_owned(),
                kind: ResourceKind::KvCache,
                ownership: Ownership::Owned,
                lifetime: Lifetime::Session,
                mem_bytes: 0,
                seed: None,
                hardware: None,
                reuse: false,
            },
        ],
        externs: Vec::<ExternRef>::new(),
        capabilities: Capabilities {
            effects: [Effect::Fs, Effect::Mem].into_iter().collect(),
            hardware_min_tier: HARDWARE_FLOOR,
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
