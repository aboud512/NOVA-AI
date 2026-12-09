//! The benchmark harness and its result artefacts (Phase 5, unit P5-W6).
//!
//! The harness **runs the benchmark protocol of `BENCHMARK_PLAN.md`**
//! for the benchmarks that exist today — the four optimizer-pass
//! comparisons of `COMPILER_SPEC.md` §5 — and writes the §8 result
//! artefacts (`result.json`, `summary.md`, `env.json`, `command.txt`,
//! `stdout.log`) under `bench/results/<date>/<profile>/<benchmark-id>/`.
//!
//! # What this harness does
//!
//! * runs every **active** benchmark in **paired mode**: the same module
//!   is processed once with the pass disabled and once with it enabled,
//!   in the same process, back to back (the protocol's paired
//!   comparison);
//! * executes both arms through the **`nova-vm` reference interpreter**
//!   and records the **raw samples** of both arms, warm-up runs
//!   included and flagged, with the operation count and the allocation
//!   count of each execution;
//! * checks that the two arms are **semantically equal** — the
//!   pass-enabled module must produce the same result as the
//!   pass-disabled one under the reference interpreter, under the
//!   comparison's exact tolerance;
//! * captures the **environment** (hardware profile, CPU features, RAM,
//!   OS, toolchain versions, git revision) and writes the §8 artefacts.
//!
//! # What this harness does not do
//!
//! * it runs **no engine benchmark** — no engine exists, and the engine
//!   benchmarks of the catalogue stay planned;
//! * it **measures no model** and claims no inference or training
//!   figure;
//! * it makes **no performance claim**: the samples it records are the
//!   harness's own observations on one machine under one configuration,
//!   and they are written to a local artefact that is not committed;
//! * it creates no kernel, no engine and no `.nir` file;
//! * it writes nothing to the repository unless `NOVA_BENCH_WRITE=1` is
//!   set; by default the artefacts are not written at all.

pub mod registry;
pub mod results;
pub mod runner;
pub mod schema;

pub use registry::{BenchmarkSpec, BenchmarkStatus, BENCHMARKS};
pub use results::{failure_document, ResultDocument};
pub use runner::{
    command_line, compare_results, Clock, Environment, LogicalClock, MonotonicClock,
    RepetitionPlan, RunOutcome,
};
pub use schema::{RawSample, Status, Summary, ToleranceCheck, SCHEMA_ID};

/// The options one harness run carries.
#[derive(Debug, Clone)]
pub struct HarnessOptions {
    /// Where the result artefacts are written.
    pub output_root: std::path::PathBuf,
    /// Whether artefacts are written at all (the default is nowhere).
    pub write_artefacts: bool,
    /// The date component of the artefact path (`YYYY-MM-DD`).
    pub date: String,
    /// The hardware profile the run is attributed to.
    pub profile_id: String,
}

impl HarnessOptions {
    /// Options that write nothing outside a temporary directory.
    pub fn ephemeral() -> HarnessOptions {
        HarnessOptions {
            output_root: std::env::temp_dir().join("nova-bench"),
            write_artefacts: false,
            date: runner::today_utc(),
            profile_id: runner::Environment::capture().profile_id,
        }
    }

    /// Options that write the artefacts under `bench/results`.
    pub fn repository(root: impl Into<std::path::PathBuf>) -> HarnessOptions {
        HarnessOptions {
            output_root: root.into().join("results"),
            write_artefacts: true,
            date: runner::today_utc(),
            profile_id: runner::Environment::capture().profile_id,
        }
    }
}

/// The harness: the entry point of a benchmark session.
#[derive(Debug)]
pub struct Harness {
    options: HarnessOptions,
    environment: Environment,
}

impl Harness {
    /// Builds a harness with the given options.
    pub fn new(options: HarnessOptions) -> Harness {
        let environment = Environment::capture();
        Harness { options, environment }
    }

    /// The captured environment.
    pub fn environment(&self) -> &Environment {
        &self.environment
    }

    /// Runs every active benchmark and returns the result documents.
    ///
    /// A benchmark that cannot be run still produces a document —
    /// with `status: "failed"` and the reason — so a failure is recorded,
    /// never hidden (`BENCHMARK_PLAN.md` §7, P8).
    pub fn run_all(&self) -> Vec<ResultDocument> {
        registry::active_benchmarks()
            .iter()
            .map(|spec| self.run_one(spec))
            .collect()
    }

    /// Runs one benchmark and produces its result document.
    ///
    /// The document is produced whether or not the run completes; only
    /// writing the artefacts can fail, and that failure is returned as a
    /// diagnostic.
    pub fn run_one(&self, spec: &BenchmarkSpec) -> ResultDocument {
        let mut clock = MonotonicClock::new();
        self.run_one_with_clock(spec, &mut clock)
    }

    /// Runs one benchmark under an explicit clock.
    ///
    /// Tests inject a [`LogicalClock`] so the raw samples are
    /// byte-identical across executions; production uses
    /// [`MonotonicClock`].
    pub fn run_one_with_clock(
        &self,
        spec: &BenchmarkSpec,
        clock: &mut dyn Clock,
    ) -> ResultDocument {
        let plan = RepetitionPlan {
            repeat: spec.sample_count,
            warmup: spec.warmup,
        };
        match runner::run_benchmark(spec, &self.environment, clock, plan) {
            Ok(outcome) => {
                let mut document =
                    results::build_document(spec, &outcome, &self.environment, &self.options.date);
                self.write_if_configured(&mut document);
                document
            }
            Err(found) => {
                let reason = found
                    .iter()
                    .map(|diagnostic| format!("{}: {}", diagnostic.code, diagnostic.message))
                    .collect::<Vec<_>>()
                    .join("; ");
                let mut document = failure_document(spec, &self.environment, &reason);
                self.write_if_configured(&mut document);
                document
            }
        }
    }

    /// Writes the §8 artefacts when the options ask for them; the
    /// failure of the write is appended to the document's notes, never
    /// returned silently and never hidden.
    fn write_if_configured(&self, document: &mut ResultDocument) {
        if !self.options.write_artefacts {
            return;
        }
        match results::write_document(
            document,
            &self.options.output_root,
            &self.options.date,
            &self.environment.profile_id,
        ) {
            Ok(_) => {}
            Err(diagnostic) => document.notes.push(format!(
                "the §8 artefact for this run could not be written: {}: {}",
                diagnostic.code, diagnostic.message
            )),
        }
    }
}
