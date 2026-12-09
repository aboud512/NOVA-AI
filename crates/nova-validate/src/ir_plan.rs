//! The IR plan.
//!
//! The plan is the **compile-time audit trail** of a validated request —
//! what the validator decided, in the order it decided it. It is not an IR
//! module, not a lowering, and nothing here is executable: W6 builds the
//! plan so that the request and its provenance can be inspected and
//! re-verified, and hands the IR itself to Phase 2.
//!
//! # What the plan carries
//!
//! * the request's identity and intent;
//! * the **region kinds** the plan would use, from the published six
//!   (`tensor_graph`, `control_region`, `train_loop`, `orchestration`,
//!   `data_source`, `safepoint`) — never an invented kind;
//! * the loop **bound**, where the plan contains a bounded region
//!   (`configure_training` carries the declared `steps`); an unbounded
//!   region is rejected, never emitted (ADR-0019);
//! * one **provenance record** per planned operation, naming the request
//!   field that produced it, as `STRUCTURED_REQUEST_SCHEMA.md` §8 requires;
//! * the declared and the catalogue-required effect sets, as strings,
//!   sorted — the capability/effect summary;
//! * the seed, when the request declares one.
//!
//! # Emission
//!
//! [`IrPlan::to_value`] renders the plan as a canonical value and
//! [`IrPlan::to_canonical_bytes`] serialises it through the canonical
//! writer. The bytes are a pure function of the plan: same plan, same
//! bytes, always. No `.nir` document is produced, nothing is written to
//! disk, and the plan is never claimed to be executable IR.

use std::collections::BTreeSet;

use nova_canonical::{to_canonical_bytes, to_canonical_string, Value};

/// One of the six published region kinds
/// (`NOVA_GRAPH_EXECUTION_MODEL.md` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionKind {
    /// A straight-line dataflow graph; no control flow.
    TensorGraph,
    /// A bounded control region; requires a static `bound`.
    ControlRegion,
    /// The region organising one training iteration.
    TrainLoop,
    /// A region sequencing stages (model load, prefill, decode, checkpoint).
    Orchestration,
    /// A specification of a streamed data source; contents are never
    /// materialised.
    DataSource,
    /// A region at which cancellation is checked.
    Safepoint,
}

impl RegionKind {
    /// Every published region kind.
    pub const ALL: [RegionKind; 6] = [
        RegionKind::TensorGraph,
        RegionKind::ControlRegion,
        RegionKind::TrainLoop,
        RegionKind::Orchestration,
        RegionKind::DataSource,
        RegionKind::Safepoint,
    ];

    /// The kind's name, exactly as it appears in the execution model.
    pub const fn as_str(self) -> &'static str {
        match self {
            RegionKind::TensorGraph => "tensor_graph",
            RegionKind::ControlRegion => "control_region",
            RegionKind::TrainLoop => "train_loop",
            RegionKind::Orchestration => "orchestration",
            RegionKind::DataSource => "data_source",
            RegionKind::Safepoint => "safepoint",
        }
    }
}

/// One planned operation, in plan order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedOp {
    /// The catalogue id of the operation.
    pub op_id: String,
}

/// One provenance record: the binding between a planned op and the request
/// field that produced it (`STRUCTURED_REQUEST_SCHEMA.md` §8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceRecord {
    /// The request the op was lowered from.
    pub request_id: String,
    /// The locator of the request field that produced the op, e.g.
    /// `payload.graph.nodes[2]`.
    pub request_path: String,
    /// The intent of the request, exactly as written.
    pub intent: String,
    /// The record's ordinal within the plan.
    pub ordinal: u32,
}

/// The validated plan of a request.
#[derive(Debug, Clone, PartialEq)]
pub struct IrPlan {
    /// The request's identity.
    pub request_id: String,
    /// The intent, exactly as written.
    pub intent: String,
    /// The seed, when the request declares one.
    pub seed: Option<u64>,
    /// The region kinds the plan contains, in plan order.
    pub region_kinds: Vec<RegionKind>,
    /// The declared loop bound, where the plan contains a bounded region.
    pub loop_bound: Option<u64>,
    /// The effects the request declares, sorted; the `requires.effects`
    /// set as names.
    pub declared_effects: BTreeSet<String>,
    /// The effects the catalogue operations of the plan require, sorted;
    /// names from the published effect set.
    pub required_effects: BTreeSet<String>,
    /// The planned operations, in plan order.
    pub ops: Vec<PlannedOp>,
    /// One provenance record per planned operation, in plan order.
    pub provenance: Vec<ProvenanceRecord>,
}

impl IrPlan {
    /// The plan as a canonical value.
    ///
    /// Object keys come out in the canonical byte order; the plan is a pure
    /// function of the request and the catalogue. Nothing in the value is a
    /// wall-clock timestamp, and the plan carries no schema id: the plan is
    /// an internal artefact of validation, not a published document, and no
    /// `nova.*/1` id is invented for it.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "request_id".to_owned(),
                Value::string(self.request_id.clone()),
            ),
            ("intent".to_owned(), Value::string(self.intent.clone())),
            (
                "seed".to_owned(),
                match self.seed {
                    Some(seed) => Value::Int(seed as i64),
                    None => Value::Null,
                },
            ),
            (
                "region_kinds".to_owned(),
                Value::Array(
                    self.region_kinds
                        .iter()
                        .map(|kind| Value::string(kind.as_str()))
                        .collect(),
                ),
            ),
            (
                "loop_bound".to_owned(),
                match self.loop_bound {
                    Some(bound) => Value::Int(bound as i64),
                    None => Value::Null,
                },
            ),
            (
                "declared_effects".to_owned(),
                Value::Array(
                    self.declared_effects
                        .iter()
                        .map(|effect| Value::string(effect.clone()))
                        .collect(),
                ),
            ),
            (
                "required_effects".to_owned(),
                Value::Array(
                    self.required_effects
                        .iter()
                        .map(|effect| Value::string(effect.clone()))
                        .collect(),
                ),
            ),
            (
                "ops".to_owned(),
                Value::Array(
                    self.ops
                        .iter()
                        .map(|op| Value::string(op.op_id.clone()))
                        .collect(),
                ),
            ),
            (
                "provenance".to_owned(),
                Value::Array(
                    self.provenance
                        .iter()
                        .map(|record| {
                            Value::object([
                                (
                                    "request_id".to_owned(),
                                    Value::string(record.request_id.clone()),
                                ),
                                (
                                    "request_path".to_owned(),
                                    Value::string(record.request_path.clone()),
                                ),
                                (
                                    "intent".to_owned(),
                                    Value::string(record.intent.clone()),
                                ),
                                (
                                    "ordinal".to_owned(),
                                    Value::Int(record.ordinal as i64),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    /// The plan as canonical JSON text.
    pub fn to_canonical_string(&self) -> String {
        to_canonical_string(&self.to_value())
    }

    /// The plan as canonical bytes.
    ///
    /// This is all stage 8 emits: the canonical serialisation of the plan.
    /// It never produces `.nir`, never writes a file, and is a pure
    /// function of the plan.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        to_canonical_bytes(&self.to_value())
    }
}
