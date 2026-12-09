//! The `nova.request.result/1` document and its artifacts.
//!
//! The result contract of `NOVA_AGENT_INTERFACE_SPEC.md` §4.1:
//!
//! * every result carries the schema id, the request id and the outcome
//!   flag;
//! * `kind` names the family of the result, derived from the intent;
//! * `artifacts` is a typed list; `kind` selects the payload;
//! * `metrics` are **null** when the metric was not measured — a null is
//!   never replaced by an estimate;
//! * `notes` carries non-fatal advisories.
//!
//! The one artifact this crate produces itself is `ir_plan`: the canonical
//! value of the validated plan, plus its `plan_hash` — an **FNV-1a-64**
//! digest, recorded as such, **not** a cryptographic hash and never
//! confused with the `hash_alg` of the artefact model (`ADR-0029`, whose
//! artefacts declare their own `sha256`). No measurement, speed,
//! throughput or peak-RSS figure is claimed anywhere: every metric this
//! crate emits is `null` unless an executor provides it.

use nova_canonical::{to_canonical_string, Value};
use nova_request::Intent;

/// The schema identifier of the result document.
pub const RESULT_SCHEMA_ID: &str = "nova.request.result/1";

/// One artifact of a result.
#[derive(Debug, Clone, PartialEq)]
pub struct Artifact {
    /// The artifact's identifier, unique within the result.
    pub id: String,
    /// The payload's kind; selects the payload schema.
    pub kind: String,
    /// The payload's value.
    pub value: Value,
}

/// The result document of a request (`nova.request.result/1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResultDocument {
    /// The request the result belongs to.
    pub request_id: String,
    /// Whether the request succeeded.
    pub ok: bool,
    /// The kind of the result, derived from the intent.
    pub kind: String,
    /// The artifacts the request produced.
    pub artifacts: Vec<Artifact>,
    /// The metrics, by name; all `null` unless measured.
    pub metrics: MetricSet,
    /// Non-fatal advisories.
    pub notes: Vec<String>,
}

/// The metric fields of `nova.request.result/1` §4.1.
///
/// Every field is `Option<i64>`/`Option<f64>` and `null` unless an executor
/// measured it in this run.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MetricSet {
    /// Time to first token, in milliseconds.
    pub ttft_ms: Option<i64>,
    /// Decode throughput, in tokens per second.
    pub decode_tokens_per_s: Option<f64>,
    /// Peak resident set size, in bytes.
    pub peak_rss_bytes: Option<i64>,
    /// Model load time, in milliseconds.
    pub model_load_ms: Option<i64>,
    /// The number of allocations the run performed.
    pub allocation_count: Option<i64>,
    /// The bytes reserved across the session for the run.
    pub reserved_bytes: Option<i64>,
}

impl MetricSet {
    /// The canonical value of the metrics object; all values are `null`
    /// unless measured.
    pub fn to_value(&self) -> Value {
        let opt_i = |value: &Option<i64>| match value {
            Some(value) => Value::Int(*value),
            None => Value::Null,
        };
        let opt_f = |value: &Option<f64>| match value {
            Some(value) => Value::Float(*value),
            None => Value::Null,
        };
        Value::object([
            ("ttft_ms".to_owned(), opt_i(&self.ttft_ms)),
            (
                "decode_tokens_per_s".to_owned(),
                opt_f(&self.decode_tokens_per_s),
            ),
            ("peak_rss_bytes".to_owned(), opt_i(&self.peak_rss_bytes)),
            ("model_load_ms".to_owned(), opt_i(&self.model_load_ms)),
            ("allocation_count".to_owned(), opt_i(&self.allocation_count)),
            ("reserved_bytes".to_owned(), opt_i(&self.reserved_bytes)),
        ])
    }
}

/// The result kind of an intent.
pub fn kind_for_intent(intent: Intent) -> &'static str {
    match intent {
        Intent::DescribeModel => "describe",
        Intent::BuildGraph => "graph",
        Intent::ConfigureInference => "inference",
        Intent::ConfigureTraining => "training",
        Intent::RunBenchmark => "benchmark",
        Intent::Inspect => "inspect",
    }
}

impl ResultDocument {
    /// An empty successful document for the request, used as a base by the
    /// interface when no executor produced one.
    pub fn new(request_id: impl Into<String>, kind: impl Into<String>) -> ResultDocument {
        ResultDocument {
            request_id: request_id.into(),
            ok: true,
            kind: kind.into(),
            artifacts: Vec::new(),
            metrics: MetricSet::default(),
            notes: Vec::new(),
        }
    }

    /// The document as a canonical value.
    pub fn to_value(&self) -> Value {
        Value::object([
            (
                "schema".to_owned(),
                Value::string(RESULT_SCHEMA_ID),
            ),
            (
                "request_id".to_owned(),
                Value::string(self.request_id.clone()),
            ),
            ("ok".to_owned(), Value::Bool(self.ok)),
            ("kind".to_owned(), Value::string(self.kind.clone())),
            (
                "artifacts".to_owned(),
                Value::Array(
                    self.artifacts
                        .iter()
                        .map(|artifact| {
                            Value::object([
                                ("id".to_owned(), Value::string(artifact.id.clone())),
                                ("kind".to_owned(), Value::string(artifact.kind.clone())),
                                ("value".to_owned(), artifact.value.clone()),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("metrics".to_owned(), self.metrics.to_value()),
            (
                "notes".to_owned(),
                Value::Array(self.notes.iter().map(Value::string).collect()),
            ),
        ])
    }

    /// The document as canonical JSON text.
    pub fn to_canonical_string(&self) -> String {
        to_canonical_string(&self.to_value())
    }
}

/// An FNV-1a-64 digest of bytes.
///
/// Not a cryptographic hash: it identifies the canonical plan bytes so two
/// validation runs can be compared for equality by a human or a tool. It
/// never substitutes for the `hash_alg` of the artefact model.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}
