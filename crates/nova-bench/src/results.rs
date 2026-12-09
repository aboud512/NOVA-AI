//! The result artefact writer (Phase 5, unit P5-W6).
//!
//! The artefacts follow `BENCHMARK_PLAN.md` §8:
//!
//! ```text
//! bench/results/<date>/<profile>/<benchmark-id>/
//! ├── result.json      # the source of truth (schema `nova.bench-result/1`)
//! ├── summary.md       # a human-readable projection of result.json
//! ├── env.json         # environment and machine-state capture
//! ├── stdout.log       # raw stdout and stderr of the run
//! └── command.txt      # the exact command line, as executed
//! ```
//!
//! **The JSON is the source of truth.** The Markdown projection is
//! generated here from the document and is never edited by hand; a
//! disagreement between the summary and the JSON is a defect in the
//! harness.
//!
//! No `.nir` file is ever written, no engine is benchmarked, and no
//! performance claim is made anywhere in these artefacts.

use std::path::{Path, PathBuf};

use nova_canonical::{to_canonical_bytes, Object, Value};
use nova_errors::Diagnostic;

use crate::registry::BenchmarkSpec;
use crate::runner::{command_line, Environment, RunOutcome};
use crate::schema::{
    RawSample, Status, Summary, ToleranceCheck, NOTE_NO_ENGINE, NOTE_NO_PERFORMANCE_CLAIM,
    SCHEMA_ID,
};

/// The result document of one benchmark run (`nova.bench-result/1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResultDocument {
    /// The schema id (`nova.bench-result/1`).
    pub schema: String,
    /// The namespaced benchmark identifier.
    pub benchmark_id: String,
    /// The run id — a deterministic FNV-1a-64 hash of the run descriptor.
    pub run_id: String,
    /// The hardware profile the run is attributed to.
    pub profile_id: String,
    /// Whether the profile was simulated on another host.
    pub simulated: bool,
    /// The host a simulated profile runs on, `null` for direct execution.
    pub simulation_host: Option<String>,
    /// The toolchain that produced the artefact, one line.
    pub toolchain: String,
    /// The git revision of the toolchain build, `null` when unreadable.
    pub git_revision: Option<String>,
    /// The seeds the run used, by role.
    pub seeds: Vec<(String, u64)>,
    /// The exact command line the run stands for.
    pub command_line: String,
    /// The configuration of the run.
    pub config: Vec<(String, String)>,
    /// Every measured sample of both arms, warm-ups included and flagged.
    pub raw_samples: Vec<RawSample>,
    /// The summary of the pass-disabled arm.
    pub summary_pass_disabled: Summary,
    /// The summary of the pass-enabled arm.
    pub summary_pass_enabled: Summary,
    /// `ok`, `degraded` or `failed`.
    pub status: Status,
    /// The reason, when the run failed or degraded.
    pub failure_reason: Option<String>,
    /// The outcome of the tolerance check between the two arms.
    pub tolerance_check: ToleranceCheck,
    /// The captured environment.
    pub environment: Environment,
    /// The notes that qualify the artefact.
    pub notes: Vec<String>,
}

impl ResultDocument {
    /// The document as a canonical value.
    pub fn to_value(&self) -> Value {
        let mut root = Object::new();
        root.insert("schema", Value::Str(self.schema.clone()));
        root.insert("benchmark_id", Value::Str(self.benchmark_id.clone()));
        root.insert("run_id", Value::Str(self.run_id.clone()));
        root.insert("profile_id", Value::Str(self.profile_id.clone()));
        root.insert("simulated", Value::Bool(self.simulated));
        root.insert(
            "simulation_host",
            match &self.simulation_host {
                Some(host) => Value::Str(host.clone()),
                None => Value::Null,
            },
        );
        root.insert("toolchain", Value::Str(self.toolchain.clone()));
        root.insert(
            "git_revision",
            match &self.git_revision {
                Some(revision) => Value::Str(revision.clone()),
                None => Value::Null,
            },
        );
        root.insert(
            "seeds",
            Value::Array(
                self.seeds
                    .iter()
                    .map(|(role, seed)| {
                        let mut entry = Object::new();
                        entry.insert("role", Value::Str(role.clone()));
                        entry.insert("seed", Value::Int(i64::try_from(*seed).unwrap_or(i64::MAX)));
                        Value::Object(entry)
                    })
                    .collect(),
            ),
        );
        root.insert("command_line", Value::Str(self.command_line.clone()));
        root.insert(
            "config",
            Value::Object(
                self.config
                    .iter()
                    .cloned()
                    .map(|(key, value)| (key, Value::Str(value)))
                    .collect(),
            ),
        );
        root.insert(
            "raw_samples",
            Value::Array(self.raw_samples.iter().map(RawSample::to_value).collect()),
        );
        let mut summary = Object::new();
        summary.insert("pass_disabled", self.summary_pass_disabled.to_value());
        summary.insert("pass_enabled", self.summary_pass_enabled.to_value());
        root.insert("summary", Value::Object(summary));
        root.insert("status", Value::Str(self.status.as_str().to_owned()));
        root.insert(
            "failure_reason",
            match &self.failure_reason {
                Some(reason) => Value::Str(reason.clone()),
                None => Value::Null,
            },
        );
        root.insert("tolerance_check", self.tolerance_check.to_value());
        root.insert("environment", environment_value(&self.environment));
        root.insert(
            "notes",
            Value::Array(self.notes.iter().cloned().map(Value::Str).collect()),
        );
        Value::Object(root)
    }

    /// The document's canonical bytes.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        to_canonical_bytes(&self.to_value())
    }
}

fn environment_value(environment: &Environment) -> Value {
    let mut object = Object::new();
    object.insert("profile_id", Value::Str(environment.profile_id.clone()));
    object.insert("simulated", Value::Bool(environment.simulated));
    object.insert(
        "simulation_host",
        match &environment.simulation_host {
            Some(host) => Value::Str(host.clone()),
            None => Value::Null,
        },
    );
    let mut cpu = Object::new();
    cpu.insert("vendor", Value::Str(environment.cpu_vendor.clone()));
    cpu.insert("model", Value::Str(environment.cpu_model.clone()));
    cpu.insert("cores_physical", Value::Int(i64::from(environment.cores_physical)));
    cpu.insert("threads_logical", Value::Int(i64::from(environment.threads_logical)));
    object.insert("cpu", Value::Object(cpu));
    object.insert(
        "features",
        Value::Object(
            environment
                .features
                .iter()
                .cloned()
                .map(|(name, present)| (name, Value::Bool(present)))
                .collect(),
        ),
    );
    object.insert("simd_host_tier", Value::Str(environment.simd_host_tier.clone()));
    object.insert(
        "ram_total_bytes",
        match environment.ram_total_bytes {
            Some(bytes) => Value::Int(i64::try_from(bytes).unwrap_or(i64::MAX)),
            None => Value::Null,
        },
    );
    object.insert(
        "ram_available_bytes",
        match environment.ram_available_bytes {
            Some(bytes) => Value::Int(i64::try_from(bytes).unwrap_or(i64::MAX)),
            None => Value::Null,
        },
    );
    let mut os = Object::new();
    os.insert("kernel", Value::Str(environment.os_kernel.clone()));
    os.insert("arch", Value::Str(environment.arch.clone()));
    object.insert("os", Value::Object(os));
    let mut toolchain = Object::new();
    toolchain.insert(
        "rustc",
        match &environment.rustc_version {
            Some(version) => Value::Str(version.clone()),
            None => Value::Null,
        },
    );
    toolchain.insert(
        "cargo",
        match &environment.cargo_version {
            Some(version) => Value::Str(version.clone()),
            None => Value::Null,
        },
    );
    toolchain.insert("nova_bench", Value::Str(environment.nova_bench_version.clone()));
    toolchain.insert("build_profile", Value::Str(environment.build_profile.clone()));
    object.insert("toolchain", Value::Object(toolchain));
    object.insert(
        "git_revision",
        match &environment.git_revision {
            Some(revision) => Value::Str(revision.clone()),
            None => Value::Null,
        },
    );
    Value::Object(object)
}

/// Builds the result document of a run.
pub fn build_document(
    spec: &BenchmarkSpec,
    outcome: &RunOutcome,
    environment: &Environment,
    _date: &str,
) -> ResultDocument {
    let disabled: Vec<RawSample> = outcome
        .samples
        .iter()
        .filter(|sample| !sample.warmup && !sample.pass_enabled)
        .cloned()
        .collect();
    let enabled: Vec<RawSample> = outcome
        .samples
        .iter()
        .filter(|sample| !sample.warmup && sample.pass_enabled)
        .cloned()
        .collect();

    let (status, failure_reason) = if outcome.tolerance_check.within_tolerance {
        (Status::Ok, None)
    } else {
        (
            Status::Degraded,
            Some(format!(
                "the pass `{}` changed the module's observable result beyond the published tolerance ({}); the degraded configuration is reported, not hidden",
                outcome.pass.as_deref().unwrap_or("unknown"),
                outcome
                    .tolerance_check
                    .note
                    .clone()
                    .unwrap_or_else(|| "no note recorded".to_owned()),
            )),
        )
    };

    ResultDocument {
        schema: SCHEMA_ID.to_owned(),
        benchmark_id: spec.id.to_owned(),
        run_id: outcome.run_id.clone(),
        profile_id: environment.profile_id.clone(),
        simulated: environment.simulated,
        simulation_host: environment.simulation_host.clone(),
        toolchain: environment.toolchain_string(),
        git_revision: environment.git_revision.clone(),
        seeds: vec![("benchmark".to_owned(), spec.seed)],
        command_line: command_line(spec, environment, spec.sample_count, spec.warmup),
        config: vec![
            ("benchmark_id".to_owned(), spec.id.to_owned()),
            ("group".to_owned(), spec.group.to_owned()),
            ("profile".to_owned(), spec.profile.to_owned()),
            ("pass".to_owned(), outcome.pass.clone().unwrap_or_default()),
            ("sample_count".to_owned(), spec.sample_count.to_string()),
            ("warmup".to_owned(), spec.warmup.to_string()),
            ("mode".to_owned(), "paired".to_owned()),
            ("ops_before".to_owned(), outcome.ops_before.to_string()),
            ("ops_after".to_owned(), outcome.ops_after.to_string()),
            ("kind".to_owned(), "compiler-pass".to_owned()),
        ],
        raw_samples: outcome.samples.clone(),
        summary_pass_disabled: Summary::of(&disabled),
        summary_pass_enabled: Summary::of(&enabled),
        status,
        failure_reason,
        tolerance_check: outcome.tolerance_check.clone(),
        environment: environment.clone(),
        notes: vec![
            NOTE_NO_PERFORMANCE_CLAIM.to_owned(),
            NOTE_NO_ENGINE.to_owned(),
            "the two arms were compared semantically under the reference interpreter; the tolerance for this comparison is exact".to_owned(),
            format!(
                "the statistics cover the measured samples only; the {} warm-up sample(s) are recorded with the `warmup` flag and are excluded from them",
                outcome.samples.iter().filter(|sample| sample.warmup).count(),
            ),
            "the p95 is the index round((n-1)*p) of the sorted samples; the standard deviation is the sample standard deviation (n-1)".to_owned(),
        ],
    }
}

/// The document of a run that could not complete (a validation failure,
/// an execution refusal, an unknown pass id).
///
/// The failure is recorded, never hidden (`BENCHMARK_PLAN.md` §7, P8);
/// the artefact carries the reason and the samples gathered before the
/// failure, if any.
pub fn failure_document(
    spec: &BenchmarkSpec,
    environment: &Environment,
    reason: &str,
) -> ResultDocument {
    ResultDocument {
        schema: SCHEMA_ID.to_owned(),
        benchmark_id: spec.id.to_owned(),
        run_id: format!("run-{:016x}", crate::runner::fnv1a_64(reason.as_bytes())),
        profile_id: environment.profile_id.clone(),
        simulated: environment.simulated,
        simulation_host: environment.simulation_host.clone(),
        toolchain: environment.toolchain_string(),
        git_revision: environment.git_revision.clone(),
        seeds: vec![("benchmark".to_owned(), spec.seed)],
        command_line: command_line(spec, environment, spec.sample_count, spec.warmup),
        config: vec![
            ("benchmark_id".to_owned(), spec.id.to_owned()),
            ("group".to_owned(), spec.group.to_owned()),
            ("pass".to_owned(), spec.pass.unwrap_or("none").to_owned()),
            ("kind".to_owned(), "compiler-pass".to_owned()),
        ],
        raw_samples: Vec::new(),
        summary_pass_disabled: Summary::of(&[]),
        summary_pass_enabled: Summary::of(&[]),
        status: Status::Failed,
        failure_reason: Some(reason.to_owned()),
        tolerance_check: ToleranceCheck {
            within_tolerance: false,
            max_deviation: None,
            note: Some("the run could not be completed; the tolerance check was not reached".to_owned()),
        },
        environment: environment.clone(),
        notes: vec![
            NOTE_NO_PERFORMANCE_CLAIM.to_owned(),
            NOTE_NO_ENGINE.to_owned(),
            "the run failed before any measurement could be taken; see failure_reason".to_owned(),
        ],
    }
}

/// Writes the §8 artefact set under
/// `<root>/<date>/<profile>/<benchmark-id>/` and returns the directory.
pub fn write_document(
    document: &ResultDocument,
    root: &Path,
    date: &str,
    profile: &str,
) -> Result<PathBuf, Diagnostic> {
    let directory = root.join(date).join(profile).join(&document.benchmark_id);
    nova_core::fs::create_dir_all(&directory).map_err(|error| {
        Diagnostic::new(
            "NOVA7003",
            format!("the result directory could not be created: {error}"),
        )
        .with_path(directory.display().to_string())
    })?;

    let write = |name: &str, bytes: Vec<u8>| -> Result<(), Diagnostic> {
        let path = directory.join(name);
        nova_core::fs::write(&path, &bytes).map_err(|error| {
            Diagnostic::new(
                "NOVA7003",
                format!("the artefact `{name}` could not be written: {error}"),
            )
            .with_path(path.display().to_string())
        })
    };

    write("result.json", document.to_canonical_bytes())?;
    write("summary.md", summary_markdown(document).into_bytes())?;
    write("env.json", environment_json(document))?;
    write(
        "command.txt",
        format!("{}\n", document.command_line).into_bytes(),
    )?;
    write(
        "stdout.log",
        format!(
            "# nova-bench stdout capture\n# the harness emits no stdout; this file records that fact and the run id\nrun_id={}\n",
            document.run_id
        )
        .into_bytes(),
    )?;
    Ok(directory)
}

/// The environment capture as its own canonical JSON object (`env.json`).
fn environment_json(document: &ResultDocument) -> Vec<u8> {
    to_canonical_bytes(&environment_value(&document.environment))
}

/// The human-readable projection of the document (`summary.md`).
fn summary_markdown(document: &ResultDocument) -> String {
    let mut md = String::new();
    md.push_str("# Benchmark Result — ");
    md.push_str(&document.benchmark_id);
    md.push_str("\n\n");
    md.push_str(&format!("- **schema**: {}\n", document.schema));
    md.push_str(&format!("- **run_id**: {}\n", document.run_id));
    md.push_str(&format!("- **profile_id**: {}\n", document.profile_id));
    md.push_str(&format!("- **simulated**: {}\n", document.simulated));
    md.push_str(&format!("- **toolchain**: {}\n", document.toolchain));
    md.push_str(&format!(
        "- **git_revision**: {}\n",
        document.git_revision.as_deref().unwrap_or("null")
    ));
    md.push_str(&format!("- **command_line**: {}\n", document.command_line));
    md.push_str(&format!("- **status**: {}\n", document.status.as_str()));
    if let Some(reason) = &document.failure_reason {
        md.push_str(&format!("- **failure_reason**: {}\n", reason));
    }
    md.push_str(&format!(
        "- **tolerance_check**: within_tolerance={} max_deviation={}\n",
        document.tolerance_check.within_tolerance,
        document
            .tolerance_check
            .max_deviation
            .map(|d| d.to_string())
            .unwrap_or_else(|| "null".to_owned())
    ));
    for (arm, summary) in [
        ("pass_disabled", &document.summary_pass_disabled),
        ("pass_enabled", &document.summary_pass_enabled),
    ] {
        md.push_str(&format!(
            "- **summary.{arm}**: count={} median={}ns p95={}ns min={}ns max={}ns mean={}ns stdev={}ns\n",
            summary.sample_count,
            summary.median,
            summary.p95,
            summary.min,
            summary.max,
            summary.mean,
            summary.stdev,
        ));
    }
    md.push_str("- **seeds**: ");
    md.push_str(
        &document
            .seeds
            .iter()
            .map(|(role, seed)| format!("{role}:{seed}"))
            .collect::<Vec<_>>()
            .join(", "),
    );
    md.push('\n');
    md.push_str("- **notes**:\n");
    for note in &document.notes {
        md.push_str(&format!("  - {note}\n"));
    }
    md
}
