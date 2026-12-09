//! Stage 7 — IR plan construction.
//!
//! This stage builds the [`IrPlan`] — the audit trail of what the validator
//! decided — and checks the high-level legality of the regions it plans
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 7):
//!
//! * a region kind is one of the six published kinds
//!   (`NOVA_GRAPH_EXECUTION_MODEL.md` §3) — nothing else can be planned;
//! * nesting never exceeds the published ceiling (`MAX_REGION_NESTING`);
//! * a bounded region carries its declared bound, and the bound never
//!   exceeds the published maximum (`MAX_CONTROL_BOUND`) — an unbounded
//!   region is rejected, never emitted (ADR-0019);
//! * a randomness operation (a `rand.*` op, or a non-greedy sampling
//!   strategy, or training from randomly-initialised weights) requires the
//!   envelope seed;
//! * one provenance record per planned operation, naming the request field
//!   that produced it, in plan order.
//!
//! No region semantics beyond this is checked here: the plan is not the IR,
//! and Phase 2 owns IR legality. `data_source` is treated strictly as a
//! specification — no dataset is opened, streamed or materialised.
//!
//! The diagnostics are produced in a fixed order: the bound check, the
//! nesting check, the seed check, in that order.

use std::collections::BTreeSet;

use nova_capabilities::constraints::{MAX_CONTROL_BOUND, MAX_REGION_NESTING};
use nova_errors::Diagnostic;
use nova_request::{Intent, Request};

use crate::diagnostic::ValidationFailure;
use crate::ir_plan::{IrPlan, PlannedOp, ProvenanceRecord, RegionKind};
use crate::stage::Stage;

/// The region kinds a plan for the given intent would use, in plan order.
pub(crate) fn region_kinds(request: &Request) -> Vec<RegionKind> {
    match request.intent {
        Intent::DescribeModel => vec![RegionKind::Orchestration, RegionKind::Safepoint],
        Intent::BuildGraph => vec![RegionKind::TensorGraph, RegionKind::Safepoint],
        Intent::ConfigureInference => {
            vec![RegionKind::Orchestration, RegionKind::TensorGraph, RegionKind::Safepoint]
        }
        Intent::ConfigureTraining => {
            let mut kinds =
                vec![RegionKind::Orchestration, RegionKind::TrainLoop, RegionKind::DataSource];
            kinds.push(RegionKind::Safepoint);
            kinds
        }
        Intent::RunBenchmark => vec![RegionKind::Orchestration, RegionKind::Safepoint],
        Intent::Inspect => vec![RegionKind::Orchestration],
    }
}

/// The declared loop bound of a plan, where the plan contains a bounded
/// region.
fn loop_bound(request: &Request) -> Option<u64> {
    match request.intent {
        Intent::ConfigureTraining => request
            .payload
            .get("training")
            .and_then(|training| training.get("steps"))
            .and_then(nova_canonical::Value::as_int)
            .and_then(|steps| u64::try_from(steps).ok()),
        _ => None,
    }
}

/// Whether the plan contains a randomness operation that needs the seed.
fn needs_seed(request: &Request) -> bool {
    // A `rand.*` node in a graph.
    let has_rand_node = request.intent == Intent::BuildGraph
        && request
            .payload
            .get("graph")
            .and_then(|graph| graph.get("nodes"))
            .map(|nodes| {
                nodes.as_array().iter().any(|entry| {
                    entry
                        .get("op")
                        .and_then(nova_canonical::Value::as_str)
                        .is_some_and(|op| op.starts_with("rand."))
                })
            })
            .unwrap_or(false);

    // A non-greedy sampling strategy in an inference configuration.
    let non_greedy_sampling = request.intent == Intent::ConfigureInference
        && request
            .payload
            .get("inference")
            .and_then(|inference| inference.get("sampling"))
            .and_then(|sampling| sampling.get("strategy"))
            .and_then(nova_canonical::Value::as_str)
            .is_some_and(|strategy| strategy != "greedy");

    // Training from randomly-initialised weights: the architecture carries
    // no `weights`.
    let random_init = request.intent == Intent::ConfigureTraining
        && request
            .payload
            .get("architecture")
            .is_some_and(|architecture| architecture.get("weights").is_none());

    has_rand_node || non_greedy_sampling || random_init
}

/// Builds the plan for a request that passed stages 1–6.
pub fn build(request: &Request) -> Result<IrPlan, ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    // 1. The declared bound, where one exists, and the published maximum.
    let bound = loop_bound(request);
    if let Some(bound) = bound {
        if bound > MAX_CONTROL_BOUND {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA5014",
                    format!(
                        "the declared bound of {bound} exceeds the published maximum of {MAX_CONTROL_BOUND}"
                    ),
                )
                .with_path("payload.training.steps")
                .with_hint("Reduce the steps, or split the run.".to_owned()),
            );
        }
    }

    // 2. The nesting ceiling.
    let kinds = region_kinds(request);
    if kinds.len() as u32 > MAX_REGION_NESTING {
        diagnostics.push(
            Diagnostic::new(
                "NOVA5013",
                format!(
                    "the plan nests {} regions, which exceeds the published ceiling of {MAX_REGION_NESTING}",
                    kinds.len()
                ),
            )
            .with_path("payload")
            .with_hint("Flatten the plan, or split the request.".to_owned()),
        );
    }

    // 3. The envelope seed, where randomness is involved.
    if needs_seed(request) && request.seed.is_none() {
        let path = match request.intent {
            Intent::BuildGraph => "payload.graph.nodes",
            Intent::ConfigureInference => "payload.inference.sampling",
            Intent::ConfigureTraining => "payload.architecture",
            _ => "seed",
        };
        diagnostics.push(
            Diagnostic::new(
                "NOVA5017",
                "randomness is used, but the envelope declares no `seed`",
            )
            .with_path(path)
            .with_hint("Declare the envelope `seed`; the same seed and request must produce the same results.".to_owned()),
        );
    }

    if !diagnostics.is_empty() {
        return Err(ValidationFailure::new(Stage::IrConstruction, diagnostics));
    }

    // The plan: one operation per planned step, in plan order; one
    // provenance record per operation.
    let operations = super::stage3_schema::intent_operation_paths(request);
    let ops: Vec<PlannedOp> = operations
        .iter()
        .map(|(operation, _)| PlannedOp {
            op_id: operation.id.to_owned(),
        })
        .collect();

    let mut declared_effects: BTreeSet<String> = BTreeSet::new();
    for effect in &request.requires.effects {
        declared_effects.insert(effect.as_str().to_owned());
    }
    let mut required_effects: BTreeSet<String> = BTreeSet::new();
    for (operation, _) in &operations {
        for effect in operation.effects {
            required_effects.insert(effect.as_str().to_owned());
        }
    }

    let provenance = operations
        .iter()
        .enumerate()
        .map(|(ordinal, (_, path))| ProvenanceRecord {
            request_id: request.request_id.clone(),
            request_path: path.clone(),
            intent: request.intent.as_str().to_owned(),
            ordinal: ordinal as u32,
        })
        .collect();

    Ok(IrPlan {
        request_id: request.request_id.clone(),
        intent: request.intent.as_str().to_owned(),
        seed: request.seed,
        region_kinds: kinds,
        loop_bound: bound,
        declared_effects,
        required_effects,
        ops,
        provenance,
    })
}
