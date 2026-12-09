//! The `nova.bench-result/1` result schema (Phase 5, unit P5-W6).
//!
//! This module is the *shape* of `result.json` — the source of truth of a
//! benchmark run under the protocol of `BENCHMARK_PLAN.md` §8. The fields
//! here map one-to-one to the JSON object written by `crate::results`.
//!
//! # The schema id
//!
//! `STATE.md` `O-phase3-03` records that `BENCHMARK_PLAN.md` §8 was
//! ambiguous about the envelope id (`nova.request.result/1` or a
//! benchmark-specific id). The project lead's P5-W6 order settles it: the
//! result schema id is **`nova.bench-result/1`**. This module is the one
//! place that id is defined; nothing else spells it out.
//!
//! # Determinism
//!
//! A run id and the bytes of `raw_samples` are **deterministic**: same
//! inputs, same seeds, same toolchain ⇒ byte-identical artefact. The
//! wall-clock is never folded into either; the measurement interval comes
//! from an injected clock (`crate::runner::Clock`).

#![forbid(unsafe_code)]

/// The schema id of the result envelope.
pub const SCHEMA_ID: &str = "nova.bench-result/1";

/// The note every result artefact carries. A result is an observation of
/// one machine under one configuration; it is never a performance claim.
pub const NOTE_NO_PERFORMANCE_CLAIM: &str = "this artefact records the harness's own observations of its own work on one machine under one configuration; it is not a published result and no performance claim is made";

/// The note recording that no engine benchmark was run.
pub const NOTE_NO_ENGINE: &str = "no engine benchmark was run: no engine exists, and the engine benchmarks of the catalogue remain planned";

/// One measured sample of one repetition of one arm of the paired
/// comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct RawSample {
    /// Which arm of the paired comparison produced this sample
    /// (`false` = pass disabled, `true` = pass enabled).
    pub pass_enabled: bool,
    /// The measured interval, in nanoseconds. The interval comes from the
    /// injected clock (`MonotonicClock` in production, a deterministic
    /// `LogicalClock` in tests); it is never synthesised.
    pub nanos: u128,
    /// The number of operations the reference interpreter executed.
    pub ops_executed: u64,
    /// The number of values the reference interpreter produced (its
    /// arena's allocation count).
    pub allocation_count: u64,
    /// The byte length of the in-memory `.nir` image of the processed
    /// module. The image is computed in memory and never written to
    /// disk; `.nir` is compiler output, and no file is created.
    pub artefact_bytes: u64,
    /// Whether this sample is a warm-up run. Warm-up runs are recorded,
    /// never silently discarded, and are excluded from the statistics.
    pub warmup: bool,
}

impl RawSample {
    /// The sample as a canonical value.
    pub fn to_value(&self) -> nova_canonical::Value {
        use nova_canonical::{Object, Value};

        let mut object = Object::new();
        object.insert("pass_enabled", Value::Bool(self.pass_enabled));
        object.insert("nanos", Value::Int(i64::try_from(self.nanos).unwrap_or(i64::MAX)));
        object.insert("ops_executed", Value::Int(i64::try_from(self.ops_executed).unwrap_or(i64::MAX)));
        object.insert(
            "allocation_count",
            Value::Int(i64::try_from(self.allocation_count).unwrap_or(i64::MAX)),
        );
        object.insert(
            "artefact_bytes",
            Value::Int(i64::try_from(self.artefact_bytes).unwrap_or(i64::MAX)),
        );
        object.insert("warmup", Value::Bool(self.warmup));
        Value::Object(object)
    }
}

/// The summary statistics of one arm (nanoseconds).
///
/// The headline statistic is the **median**; the **p95** is always
/// reported alongside it (`BENCHMARK_PLAN.md` §7, P7). The standard
/// deviation is the *sample* standard deviation (n−1). The p95 is the
/// nearest-rank-style index `round((n−1)·p)` of the sorted samples; the
/// definition is recorded here and in the result document's notes so a
/// reader need not guess it (`BENCHMARK_PLAN.md` §12, Q3).
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// The number of samples the statistics cover (warm-ups excluded).
    pub sample_count: usize,
    /// The median.
    pub median: f64,
    /// The 95th percentile.
    pub p95: f64,
    /// The smallest sample.
    pub min: f64,
    /// The largest sample.
    pub max: f64,
    /// The arithmetic mean.
    pub mean: f64,
    /// The sample standard deviation (n−1).
    pub stdev: f64,
}

impl Summary {
    /// Summarises one arm's measured samples (warm-ups already excluded
    /// by the caller; samples of one arm only).
    pub fn of(samples: &[RawSample]) -> Summary {
        let mut values: Vec<f64> = samples.iter().map(|sample| sample.nanos as f64).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let count = values.len();
        if count == 0 {
            return Summary {
                sample_count: 0,
                median: 0.0,
                p95: 0.0,
                min: 0.0,
                max: 0.0,
                mean: 0.0,
                stdev: 0.0,
            };
        }
        let mean = values.iter().sum::<f64>() / count as f64;
        let variance = if count > 1 {
            values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (count - 1) as f64
        } else {
            0.0
        };
        let percentile = |p: f64| -> f64 {
            let index = ((count as f64 - 1.0) * p).round() as usize;
            values[index.min(count - 1)]
        };
        Summary {
            sample_count: count,
            median: percentile(0.5),
            p95: percentile(0.95),
            min: values[0],
            max: values[count - 1],
            mean,
            stdev: variance.sqrt(),
        }
    }

    /// The summary as a canonical value.
    pub fn to_value(&self) -> nova_canonical::Value {
        use nova_canonical::{Object, Value};

        let mut object = Object::new();
        object.insert("sample_count", Value::Int(i64::try_from(self.sample_count).unwrap_or(i64::MAX)));
        object.insert("median", Value::Float(self.median));
        object.insert("p95", Value::Float(self.p95));
        object.insert("min", Value::Float(self.min));
        object.insert("max", Value::Float(self.max));
        object.insert("mean", Value::Float(self.mean));
        object.insert("stdev", Value::Float(self.stdev));
        Value::Object(object)
    }
}

/// The outcome of the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The run completed and the two arms agreed within the published
    /// tolerance.
    Ok,
    /// The run completed, but the pass-enabled arm diverged from the
    /// pass-disabled arm beyond the published tolerance; the ADR-0025
    /// tolerance obligation was not met.
    Degraded,
    /// The run could not complete (a validation failure, an execution
    /// refusal, an unknown pass id). The failure is recorded here, not
    /// hidden, per `BENCHMARK_PLAN.md` §7 (P8).
    Failed,
}

impl Status {
    /// The status as the `status` field spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Degraded => "degraded",
            Status::Failed => "failed",
        }
    }

    /// Parses the status the document prints.
    pub fn from_str(value: &str) -> Option<Status> {
        match value {
            "ok" => Some(Status::Ok),
            "degraded" => Some(Status::Degraded),
            "failed" => Some(Status::Failed),
            _ => None,
        }
    }
}

/// The outcome of the tolerance check between the two arms.
///
/// The two arms are executed by the *same* reference interpreter on the
/// *same* module with the same inputs, so the published tolerance for
/// this comparison is **exact**: every value of every result must be
/// identical (ADR-0025 pillar 3 — integer and shape operations exact;
/// the passes re-order only compile-time work and must not move a single
/// lane). `max_deviation` is `Some` only when a deviation was observed.
#[derive(Debug, Clone, PartialEq)]
pub struct ToleranceCheck {
    /// Whether every observed value agreed within the published
    /// tolerance (exact, for this comparison).
    pub within_tolerance: bool,
    /// The largest relative deviation observed, if any; `None` when the
    /// arms are bit-identical.
    pub max_deviation: Option<f64>,
    /// What was compared, in one sentence.
    pub note: Option<String>,
}

impl ToleranceCheck {
    /// The check as a canonical value.
    pub fn to_value(&self) -> nova_canonical::Value {
        use nova_canonical::{Object, Value};

        let mut object = Object::new();
        object.insert("within_tolerance", Value::Bool(self.within_tolerance));
        object.insert(
            "max_deviation",
            match self.max_deviation {
                Some(deviation) => Value::Float(deviation),
                None => Value::Null,
            },
        );
        object.insert(
            "note",
            match &self.note {
                Some(note) => Value::Str(note.clone()),
                None => Value::Null,
            },
        );
        Value::Object(object)
    }
}
