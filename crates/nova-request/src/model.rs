//! The `nova.request/1` document model.
//!
//! This is the **request contract** (`STRUCTURED_REQUEST_SCHEMA.md`), not the
//! NOVA IR. A client authors a request; NOVA validates it and only then
//! lowers it into IR (ADR-0013). Nothing here models IR, and nothing here
//! validates meaning.
//!
//! # What is typed and what is not
//!
//! The **envelope** is typed: the schema id, the request id, the client
//! identity, the intent, the required capabilities, the resource envelope and
//! the seed are all parsed into Rust types, because the envelope's shape is
//! fixed by §2 of the schema and a client must get it exactly right.
//!
//! The **payload** is kept as a [`Value`]. The payload body is per-intent
//! (§3) and its schemas are the subject of the *schema* validation stage
//! (stage 3 of the pipeline in §5), which belongs to `nova-validate` (W6),
//! not to this crate. Keeping the payload as a canonical value lets this
//! crate round-trip it byte-for-byte without deciding what a tensor graph or
//! a training configuration *means*.
//!
//! # What this crate does not do
//!
//! * It does not check whether a payload is valid for its intent.
//! * It does not check capability grants, budgets, shapes or types.
//! * It does not build IR.

use nova_canonical::Value;
use nova_types::{Effect, Tier};

/// The schema identifier of this request contract.
pub const SCHEMA_ID: &str = "nova.request/1";

/// The intents a request may declare (`STRUCTURED_REQUEST_SCHEMA.md` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Intent {
    /// Validate and normalise an architecture descriptor.
    DescribeModel,
    /// Submit a tensor graph for lowering.
    BuildGraph,
    /// Prepare an inference session.
    ConfigureInference,
    /// Prepare a training run.
    ConfigureTraining,
    /// Execute a measurement from the benchmark catalogue.
    RunBenchmark,
    /// Read back an existing IR module, capability set, or result.
    Inspect,
}

impl Intent {
    /// Every intent, in the order the schema lists them.
    pub const ALL: [Intent; 6] = [
        Intent::DescribeModel,
        Intent::BuildGraph,
        Intent::ConfigureInference,
        Intent::ConfigureTraining,
        Intent::RunBenchmark,
        Intent::Inspect,
    ];

    /// The intent's name exactly as it appears in the `intent` field.
    pub const fn as_str(self) -> &'static str {
        match self {
            Intent::DescribeModel => "describe_model",
            Intent::BuildGraph => "build_graph",
            Intent::ConfigureInference => "configure_inference",
            Intent::ConfigureTraining => "configure_training",
            Intent::RunBenchmark => "run_benchmark",
            Intent::Inspect => "inspect",
        }
    }

    /// Parses an intent name.
    ///
    /// Returns `None` for a name the schema does not publish.
    pub fn parse(name: &str) -> Option<Intent> {
        match name {
            "describe_model" => Some(Intent::DescribeModel),
            "build_graph" => Some(Intent::BuildGraph),
            "configure_inference" => Some(Intent::ConfigureInference),
            "configure_training" => Some(Intent::ConfigureTraining),
            "run_benchmark" => Some(Intent::RunBenchmark),
            "inspect" => Some(Intent::Inspect),
            _ => None,
        }
    }
}

impl std::fmt::Display for Intent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Who sent the request (`STRUCTURED_REQUEST_SCHEMA.md` §2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Client {
    /// The client's name.
    pub name: String,
    /// The client's version.
    pub version: String,
}

/// The hardware a request needs (`requires.hardware`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareRequirement {
    /// The lowest execution tier the request needs.
    ///
    /// This is a **lower bound**: a request may ask for more, never for less
    /// than the machine offers.
    pub min_tier: Tier,
}

/// What a request requires (`requires`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Requires {
    /// The effects the request needs.
    ///
    /// The validator intersects this set with the session's grants.
    pub effects: Vec<Effect>,
    /// The minimum hardware the request needs, if any.
    pub hardware: Option<HardwareRequirement>,
    /// The external artefacts the request depends on, if any.
    pub externs: Vec<String>,
}

/// The resource envelope a request declares (`resources`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resources {
    /// The memory the request declares it needs, in bytes.
    pub mem_bytes: u64,
    /// The threads the request declares it needs.
    pub threads: u32,
    /// The wall-clock time the request declares it needs, in milliseconds.
    pub wall_ms: u64,
}

/// A Structured Request (`nova.request/1`).
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// The request id. Opaque, unique per client; used in events, errors and
    /// provenance.
    pub request_id: String,
    /// Who sent the request.
    pub client: Client,
    /// What the request asks for.
    pub intent: Intent,
    /// What the request needs.
    pub requires: Requires,
    /// The resource envelope the request declares.
    pub resources: Resources,
    /// The seed, when the payload uses randomness.
    ///
    /// The seed governs every RNG stream used, including sampling: the same
    /// seed and the same request must produce the same tokens
    /// (`STRUCTURED_REQUEST_SCHEMA.md` §4.3).
    pub seed: Option<u64>,
    /// The intent-specific body.
    pub payload: Value,
}

impl Request {
    /// The schema identifier this request conforms to.
    pub const fn schema_id() -> &'static str {
        SCHEMA_ID
    }
}
