//! The benchmark harness conformance suite (Phase 5, unit P5-W6).
//!
//! These are **smoke tests of the harness itself**: they check that the
//! protocol is followed (paired arms, raw samples, a run id, a captured
//! environment, an artefact) — not that anything is fast.

use nova_bench::registry::{active_benchmarks, lookup, planned_benchmarks, BenchmarkStatus};
use nova_bench::results::ResultDocument;
use nova_bench::{
    command_line, compare_results, failure_document, Harness, HarnessOptions, LogicalClock, Status,
    SCHEMA_ID,
};

fn ephemeral() -> HarnessOptions {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut options = HarnessOptions::ephemeral();
    let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
    options.output_root = std::env::temp_dir().join(format!(
        "nova-bench-test-{}-{}",
        std::process::id(),
        unique
    ));
    options
}

#[test]
fn the_catalogue_names_the_four_pass_benchmarks_as_active() {
    let active = active_benchmarks();
    assert_eq!(active.len(), 4);
    let ids: Vec<&str> = active.iter().map(|spec| spec.id).collect();
    assert_eq!(
        ids,
        [
            "BM-COMP-PASS-OP-CONST",
            "BM-COMP-PASS-OP-DCE",
            "BM-COMP-PASS-OP-CSE",
            "BM-COMP-PASS-OP-SHAPE-SPEC",
        ],
    );
    for spec in &active {
        assert_eq!(spec.status, BenchmarkStatus::Active);
        assert_eq!(spec.profile, "HP-SKY");
        assert!(spec.pass.is_some(), "a pass benchmark names the pass it weighs");
        assert!(spec.sample_count >= 1);
        assert!(spec.metrics.len() >= 1);
    }
}

#[test]
fn the_engine_benchmarks_stay_planned() {
    let planned = planned_benchmarks();
    let ids: Vec<&str> = planned.iter().map(|spec| spec.id).collect();
    assert!(ids.contains(&"BM-TENSOR-GEMM-AVX2"));
    assert!(ids.contains(&"BM-MEM-BUDGET-LIMIT"));
    for spec in &planned {
        assert_eq!(spec.status, BenchmarkStatus::Planned);
        assert!(spec.pass.is_none(), "a planned engine benchmark weighs no pass");
    }
    assert!(lookup("BM-TENSOR-GEMM-AVX2").is_some());
}

#[test]
fn the_harness_mints_a_run_id_unique_per_benchmark() {
    let harness = Harness::new(ephemeral());
    let documents = harness.run_all();
    assert_eq!(documents.len(), 4);
    for document in &documents {
        assert!(document.run_id.starts_with("run-"), "got {}", document.run_id);
    }
    let mut ids: Vec<&str> = documents.iter().map(|d| d.run_id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 4, "every active benchmark yields its own run id");
}

#[test]
fn the_same_inputs_produce_the_same_run_id() {
    // Determinism: two executions of the same benchmark under a fresh
    // deterministic clock yield byte-identical run ids.
    let spec = active_benchmarks()[0];
    let harness = Harness::new(ephemeral());
    let first = harness.run_one_with_clock(spec, &mut LogicalClock::new());
    let second = harness.run_one_with_clock(spec, &mut LogicalClock::new());
    assert_eq!(first.run_id, second.run_id);
}

#[test]
fn the_same_inputs_produce_byte_identical_raw_samples() {
    // Determinism: the raw samples of two executions under a fresh
    // deterministic clock are byte-identical, warm-ups included.
    let spec = active_benchmarks()[0];
    let harness = Harness::new(ephemeral());
    let first = harness.run_one_with_clock(spec, &mut LogicalClock::new());
    let second = harness.run_one_with_clock(spec, &mut LogicalClock::new());
    let bytes_a = nova_canonical::to_canonical_bytes(
        &nova_canonical::Value::Array(first.raw_samples.iter().map(|s| s.to_value()).collect()),
    );
    let bytes_b = nova_canonical::to_canonical_bytes(
        &nova_canonical::Value::Array(second.raw_samples.iter().map(|s| s.to_value()).collect()),
    );
    assert_eq!(bytes_a, bytes_b);
    // And the whole document is byte-identical.
    assert_eq!(first.to_canonical_bytes(), second.to_canonical_bytes());
}

#[test]
fn the_result_document_carries_the_mandatory_fields() {
    let harness = Harness::new(ephemeral());
    let document = harness.run_one(active_benchmarks()[0]);
    assert_eq!(document.schema, SCHEMA_ID);
    assert_eq!(document.schema, "nova.bench-result/1");
    assert!(!document.run_id.is_empty());
    assert!(!document.profile_id.is_empty(), "profile_id must be non-empty");
    assert!(!document.toolchain.is_empty());
    assert!(document.git_revision.as_deref().unwrap_or("").len() >= 40 || document.git_revision.is_none());
    assert!(!document.seeds.is_empty());
    assert!(!document.command_line.is_empty());
    assert!(!document.raw_samples.is_empty());
    // Every raw sample carries nanos, allocation_count and the artefact bytes.
    for sample in &document.raw_samples {
        assert!(sample.nanos > 0, "a measured interval is never zero");
        assert!(sample.allocation_count > 0, "the reference interpreter produces values");
        assert!(sample.artefact_bytes > 0, "the in-memory .nir image has a length");
    }
    // The summary statistics are complete for both arms.
    for summary in [&document.summary_pass_disabled, &document.summary_pass_enabled] {
        assert_eq!(summary.sample_count, 5);
        for value in [summary.median, summary.p95, summary.min, summary.max, summary.mean, summary.stdev] {
            assert!(value.is_finite(), "statistics are finite numbers");
        }
        assert!(summary.min <= summary.median && summary.median <= summary.max);
        assert!(summary.min <= summary.p95 && summary.p95 <= summary.max);
    }
    assert!(document.tolerance_check.within_tolerance);
    assert_eq!(document.status, Status::Ok);
}

#[test]
fn the_paired_comparison_records_both_arms_and_their_statistics() {
    let harness = Harness::new(ephemeral());
    let document = harness.run_one(active_benchmarks()[0]);
    let disabled = document
        .raw_samples
        .iter()
        .filter(|s| !s.pass_enabled && !s.warmup)
        .count();
    let enabled = document
        .raw_samples
        .iter()
        .filter(|s| s.pass_enabled && !s.warmup)
        .count();
    assert_eq!(disabled, 5);
    assert_eq!(enabled, 5);
    assert_eq!(document.summary_pass_disabled.sample_count, 5);
    assert_eq!(document.summary_pass_enabled.sample_count, 5);
    // Warm-ups are recorded, flagged, and excluded from the statistics.
    let warmups = document.raw_samples.iter().filter(|s| s.warmup).count();
    assert_eq!(warmups, 4, "two warm-ups per arm, recorded");
}

#[test]
fn a_divergence_beyond_tolerance_marks_the_run_degraded() {
    use nova_vm::Value;

    // Two arms whose results diverge: the check reports the deviation.
    let mut baseline = std::collections::BTreeMap::new();
    baseline.insert("result_0".to_owned(), Value::Scalar(nova_vm::ScalarValue::Float(1.0)));
    let mut treated = std::collections::BTreeMap::new();
    treated.insert("result_0".to_owned(), Value::Scalar(nova_vm::ScalarValue::Float(1.5)));
    let check = compare_results(&baseline, &treated);
    assert!(!check.within_tolerance);
    assert_eq!(check.max_deviation, Some(1.0 / 3.0));

    // And the document the builder produces from a diverging outcome
    // carries status `degraded` with the reason recorded.
    let spec = active_benchmarks()[0];
    let environment = nova_bench::Environment::capture();
    let outcome = nova_bench::RunOutcome {
        benchmark_id: spec.id.to_owned(),
        run_id: "run-divergence-test".to_owned(),
        pass: spec.pass.map(str::to_owned),
        samples: vec![],
        semantics_equal: false,
        tolerance_check: check,
        ops_before: 4,
        ops_after: 4,
    };
    let document = nova_bench::results::build_document(spec, &outcome, &environment, "2026-11-13");
    assert_eq!(document.status, Status::Degraded);
    assert!(document.failure_reason.is_some());
    assert!(!document.tolerance_check.within_tolerance);
}

#[test]
fn an_unrunnable_benchmark_is_recorded_as_failed() {
    // A spec the pass pipeline refuses (an unknown pass id) produces a
    // `failed` document with the reason — never a panic, never a hidden
    // failure.
    let spec = nova_bench::registry::BenchmarkSpec {
        id: "BM-COMP-PASS-NO-SUCH-PASS",
        group: "compiler",
        measures: "an unknown pass",
        metrics: &["compile_time_total"],
        profile: "HP-SKY",
        seed: 1,
        sample_count: 1,
        warmup: 0,
        status: BenchmarkStatus::Active,
        pass: Some("OP-NO-SUCH-PASS"),
    };
    let harness = Harness::new(ephemeral());
    let document = harness.run_one_with_clock(&spec, &mut LogicalClock::new());
    assert_eq!(document.status, Status::Failed);
    assert!(document.failure_reason.is_some());
    assert_eq!(document.summary_pass_disabled.sample_count, 0);
    assert!(document
        .notes
        .iter()
        .any(|note| note.contains("no performance claim is made")));
}

#[test]
fn a_failure_document_is_constructed_with_the_reason() {
    let spec = active_benchmarks()[0];
    let environment = nova_bench::Environment::capture();
    let document = failure_document(spec, &environment, "NOVA5010: the pass `OP-X` is unknown");
    assert_eq!(document.status, Status::Failed);
    assert_eq!(
        document.failure_reason.as_deref(),
        Some("NOVA5010: the pass `OP-X` is unknown")
    );
    assert!(document
        .notes
        .iter()
        .any(|note| note.contains("no performance claim is made")));
}

#[test]
fn every_result_carries_the_no_performance_claim_note() {
    let harness = Harness::new(ephemeral());
    for document in harness.run_all() {
        assert!(document
            .notes
            .iter()
            .any(|note| note.contains("no performance claim is made")));
        assert!(document
            .notes
            .iter()
            .any(|note| note.contains("no engine benchmark was run")));
        assert!(!document.benchmark_id.starts_with("BM-TENSOR"));
        assert!(!document.benchmark_id.starts_with("BM-MEM"));
    }
}

#[test]
fn no_nir_file_is_written_anywhere() {
    // The harness never writes a `.nir` container — not by default, not
    // when the artefacts are written. The artefact set is walked and
    // checked.
    let options = ephemeral();
    let root = options.output_root.clone();
    let harness = Harness::new(options);
    let _ = harness.run_all();
    assert!(!root.exists(), "nothing is written by default");

    let document = harness.run_one(active_benchmarks()[0]);
    let path = nova_bench::results::write_document(
        &document,
        &root,
        "2026-11-13",
        &document.profile_id,
    )
    .expect("the document is written");
    assert!(!std::fs::read_dir(&path)
        .unwrap()
        .any(|entry| entry.unwrap().path().extension().and_then(|e| e.to_str()) == Some("nir")));
    // And nothing in the repository's bench/ directory is a `.nir`.
    let bench = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench");
    if bench.exists() {
        for entry in std::fs::read_dir(&bench).unwrap() {
            let entry = entry.unwrap().path();
            assert_ne!(entry.extension().and_then(|e| e.to_str()), Some("nir"));
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn no_engine_benchmark_is_run_by_the_harness() {
    let harness = Harness::new(ephemeral());
    let documents = harness.run_all();
    for document in &documents {
        assert!(document.benchmark_id.starts_with("BM-COMP-PASS-"));
        assert_eq!(document.config.iter().find(|(k, _)| k == "kind").map(|(_, v)| v.as_str()), Some("compiler-pass"));
    }
}

#[test]
fn a_document_written_to_a_directory_is_the_readable_truth() {
    let options = ephemeral();
    let root = options.output_root.clone();
    let harness = Harness::new(options);
    let document: ResultDocument = harness.run_one(active_benchmarks()[0]);
    let path = nova_bench::results::write_document(
        &document,
        &root,
        "2026-11-13",
        &document.profile_id,
    )
    .expect("the document is written");
    assert!(path.exists());
    // The full artefact set exists, per BENCHMARK_PLAN.md §8.
    for name in ["result.json", "summary.md", "env.json", "command.txt", "stdout.log"] {
        assert!(path.join(name).exists(), "the artefact `{name}` exists");
    }
    let bytes = std::fs::read(path.join("result.json")).expect("the document is readable");
    let value = nova_canonical::parse(&String::from_utf8(bytes).expect("utf-8")).expect("valid json");
    assert_eq!(
        value.get("schema").and_then(|v| v.as_str()),
        Some(SCHEMA_ID)
    );
    assert!(
        value.get("profile_id").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty()),
        "profile_id must be a non-empty string"
    );
    assert_eq!(
        value.get("benchmark_id").and_then(|v| v.as_str()),
        Some("BM-COMP-PASS-OP-CONST")
    );
    assert_eq!(
        value.get("status").and_then(|v| v.as_str()),
        Some("ok")
    );
    // Every mandatory field is present in the JSON itself.
    for field in [
        "schema",
        "benchmark_id",
        "run_id",
        "profile_id",
        "simulated",
        "toolchain",
        "git_revision",
        "seeds",
        "command_line",
        "config",
        "raw_samples",
        "summary",
        "status",
        "tolerance_check",
        "environment",
        "notes",
    ] {
        assert!(value.get(field).is_some(), "the result document carries `{field}`");
    }
    let env = nova_canonical::parse(
        &String::from_utf8(std::fs::read(path.join("env.json")).unwrap()).unwrap(),
    )
    .expect("env.json parses");
    assert!(env.get("features").is_some(), "the environment records the CPU features");
    assert!(env.get("ram_total_bytes").is_some(), "the environment records total RAM");
    assert!(env.get("toolchain").is_some(), "the environment records the toolchain");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_environment_capture_records_what_the_machine_publishes() {
    let harness = Harness::new(ephemeral());
    let environment = harness.environment().clone();
    // The profile id is the published one, never an invented label.
    assert!(!environment.profile_id.is_empty(), "profile_id must be non-empty");
    assert!(!environment.simulated);
    // The CPU facts come from the discovery surface.
    assert!(environment.cores_physical >= 1);
    assert!(environment.threads_logical >= 1);
    assert!(!environment.os_kernel.is_empty());
    // The feature set is recorded by name, including SSE2 and AVX2.
    let features: std::collections::BTreeMap<_, _> = environment.features.iter().cloned().collect();
    for name in ["sse2", "avx2", "fma"] {
        assert!(features.contains_key(name), "the environment records `{name}`");
    }
    // Total and available RAM are recorded; available is never larger
    // than total on this machine.
    if let (Some(total), Some(available)) = (environment.ram_total_bytes, environment.ram_available_bytes) {
        assert!(available <= total);
    }
    // The toolchain versions are recorded when they can be read.
    assert!(environment.rustc_version.is_some(), "rustc --version is readable on this machine");
    // The note: no performance claim is made.
    let document = harness.run_one(active_benchmarks()[0]);
    assert!(document
        .notes
        .iter()
        .any(|note| note.contains("no performance claim is made")));
}

#[test]
fn the_harness_does_not_write_into_the_repository_by_default() {
    let mut options = ephemeral();
    options.output_root = std::env::temp_dir().join(format!(
        "nova-bench-test-no-write-{}",
        std::process::id()
    ));
    let root = options.output_root.clone();
    let harness = Harness::new(options);
    let _ = harness.run_all();
    // The artefacts were not written (write_artefacts == false).
    assert!(
        !root.exists(),
        "the harness writes nothing by default: {}",
        root.display()
    );
    assert!(!std::path::Path::new("bench/results").exists() || !std::path::Path::new("bench/results/2026").exists());
}

#[test]
fn the_command_line_is_the_documented_shape() {
    let harness = Harness::new(ephemeral());
    let spec = active_benchmarks()[0];
    let line = command_line(spec, harness.environment(), 5, 2);
    assert!(line.starts_with("nova bench --profile "));
    assert!(line.contains(spec.id));
    assert!(line.contains("--repeat 5"));
    assert!(line.contains("--warmup 2"));
}
