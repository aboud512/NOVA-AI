//! The Phase 3 exit evidence (`ROADMAP.md` §2, Phase 3).
//!
//! Three criteria, each with the evidence that carries it:
//!
//! 1. a valid request produces an IR module with complete provenance;
//! 2. every optimiser pass has a correctness obligation and a measurement;
//! 3. the benchmark harness produces a result artefact with a run id.
//!
//! The suites are **evidence of the machinery**, not of a performance
//! figure: nothing here measures anything, no engine exists, and no
//! result artefact is committed.

use nova_bench::registry::{active_benchmarks, lookup, planned_benchmarks};
use nova_bench::Harness;
use nova_canonical::parse;
use nova_ir::module::*;
use nova_ir::nir::{read, write};
use nova_ir::optimize::PASSES;
use nova_ir::{builder, builder_benchmark, builder_describe, builder_inspect, builder_inference, builder_training};
use nova_ir::Module;
use nova_request::Request;
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::{validate, IrPlan};

fn grants_all() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

/// The request and the plan of a validated document.
fn validated(document: &str) -> (Request, IrPlan) {
    let value = parse(document).expect("the document parses");
    let request = nova_validate::stage2_deserialisation::check(&value).expect("the request parses");
    let plan = validate(&value, &grants_all(), &envelope()).expect("the request validates");
    (request, plan)
}

const ARCHITECTURE: &str = r#"{
        "family": "decoder_transformer",
        "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                    "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
        "norm": "rms", "activation": "swiglu", "position": "rope"
    }"#;

fn build_graph_document() -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-p3-build-graph",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "build_graph",
    "requires": {{ "effects": [ "pure" ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 2, "wall_ms": 10000 }},
    "payload": {{
        "graph": {{
            "inputs": [ {{ "id": "x", "type": {{ "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] }} }} ],
            "nodes": [
                {{ "id": "n1", "op": "arith.add", "inputs": ["x", "x"],
                   "out": {{ "id": "y", "type": {{ "kind": "tensor", "element": "f32", "rank": 2, "shape": [2, 2] }} }} }}
            ],
            "outputs": ["y"]
        }}
    }}
}}"#
    )
}

fn configure_inference_document() -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-p3-inference",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "configure_inference",
    "requires": {{ "effects": [ "mem", "fs" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 7,
    "payload": {{
        "architecture": {ARCHITECTURE},
        "inference": {{
            "prompt": {{ "kind": "text", "value": "hello" }},
            "sampling": {{ "strategy": "greedy", "max_tokens": 32 }}
        }}
    }}
}}"#
    )
}

fn configure_training_document() -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-p3-training",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "configure_training",
    "requires": {{ "effects": [ "mem", "fs" ] }},
    "resources": {{ "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 }},
    "seed": 12345,
    "payload": {{
        "architecture": {ARCHITECTURE},
        "training": {{
            "steps": 100,
            "batch": {{ "strategy": "token_budget", "tokens": 4096, "accumulation": 4 }},
            "optimizer": {{ "kind": "adamw", "lr": 3e-4, "betas": [0.9, 0.95],
                           "weight_decay": 0.1, "warmup": 100, "schedule": "cosine" }},
            "loss": {{ "kind": "cross_entropy" }},
            "clip": {{ "kind": "global_norm", "max_norm": 1.0 }},
            "checkpoint": {{ "every_steps": 100, "keep_last": 3, "path": "ckpt/" }}
        }}
    }}
}}"#
    )
}

fn describe_model_document() -> String {
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-p3-describe",
    "client": {{ "name": "example-host", "version": "0.1" }},
    "intent": "describe_model",
    "requires": {{ "effects": [ "pure" ] }},
    "resources": {{ "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 }},
    "payload": {{ "architecture": {ARCHITECTURE} }}
}}"#
    )
}

fn run_benchmark_document() -> String {
    r#"{
    "schema": "nova.request/1",
    "request_id": "r-p3-benchmark",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "run_benchmark",
    "requires": { "effects": [ "mem", "fs" ] },
    "resources": { "mem_bytes": 67108864, "threads": 2, "wall_ms": 60000 },
    "payload": { "benchmark": { "id": "BM-TENSOR-GEMM-AVX2", "profile": "HP-SKY" } }
}"#
    .to_owned()
}

fn inspect_document() -> String {
    r#"{
    "schema": "nova.request/1",
    "request_id": "r-p3-inspect",
    "client": { "name": "example-host", "version": "0.1" },
    "intent": "inspect",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 5000 },
    "payload": { "target": { "kind": "ir_module", "id": "m://mod/one" } }
}"#
    .to_owned()
}

/// Every op of a module, across its functions and regions.
fn op_count(module: &Module) -> usize {
    fn count(region: &Region) -> usize {
        region.ops.len() + region.regions.iter().map(count).sum::<usize>()
    }
    module
        .functions
        .iter()
        .flat_map(|function| function.regions.iter().map(count))
        .sum()
}

/// The six intents and the module each of them produces.
fn the_six_modules() -> Vec<(&'static str, Module)> {
    let (request, plan) = validated(&build_graph_document());
    let build_graph = builder::build_graph(&request, &plan).expect("build_graph builds");

    let (request, plan) = validated(&configure_inference_document());
    let inference =
        builder_inference::build_configure_inference(&request, &plan).expect("configure_inference builds");

    let (request, plan) = validated(&configure_training_document());
    let training =
        builder_training::build_configure_training(&request, &plan).expect("configure_training builds");

    let (request, plan) = validated(&describe_model_document());
    let describe = builder_describe::build_describe_model(&request, &plan).expect("describe_model builds");

    let (request, plan) = validated(&run_benchmark_document());
    let benchmark =
        builder_benchmark::build_run_benchmark(&request, &plan).expect("run_benchmark builds");

    let (request, plan) = validated(&inspect_document());
    let inspect = builder_inspect::build_inspect(&request, &plan).expect("inspect builds");

    vec![
        ("build_graph", build_graph),
        ("configure_inference", inference),
        ("configure_training", training),
        ("describe_model", describe),
        ("run_benchmark", benchmark),
        ("inspect", inspect),
    ]
}

#[test]
fn every_intent_produces_a_valid_module_with_complete_provenance() {
    let modules = the_six_modules();
    assert_eq!(modules.len(), 6);
    for (intent, module) in &modules {
        // The module validates.
        assert!(
            nova_ir::validate(module).is_ok(),
            "the `{intent}` module must validate"
        );
        // Every op has exactly one provenance record.
        let ops = op_count(module);
        let provenance = module
            .debug
            .as_ref()
            .map(|debug| debug.provenance.len())
            .unwrap_or(0);
        assert_eq!(
            provenance, ops,
            "the `{intent}` module carries one provenance record per op"
        );
        // Every record is complete.
        for record in module
            .debug
            .as_ref()
            .expect("the module carries a debug section")
            .provenance
            .iter()
        {
            assert_eq!(record.func_id, 0);
            assert!(record.op_index < ops as u32);
            assert!(!record.request_id.is_empty());
            assert!(record.request_path.starts_with("payload."));
            assert_eq!(record.intent, *intent);
        }
    }
}

#[test]
fn every_intent_survives_the_nir_round_trip() {
    for (intent, module) in the_six_modules() {
        let bytes = write(&module).expect("the module writes");
        let decoded = read(&bytes).expect("the container decodes");
        assert_eq!(
            decoded.functions.len(),
            module.functions.len(),
            "the `{intent}` module survives the round trip"
        );
        assert_eq!(decoded.debug, module.debug);
        assert!(nova_ir::validate(&decoded).is_ok());
    }
}

#[test]
fn every_optimiser_pass_carries_a_written_correctness_obligation() {
    assert_eq!(PASSES.len(), 4);
    for pass in PASSES {
        assert!(!pass.obligation.is_empty(), "`{}` has no obligation", pass.id);
        assert!(pass.obligation.len() > 20, "`{}`'s obligation is too thin", pass.id);
        assert!(pass.benchmark_id.starts_with("BM-COMP-PASS-"));
        assert!(pass.implemented);
        // No pass is enabled by default.
        assert!(!pass.enabled, "`{}` must not be enabled by default", pass.id);
    }
}

#[test]
fn every_optimiser_pass_has_a_measurement_entry_in_the_catalogue() {
    for pass in PASSES {
        let benchmark = lookup(pass.benchmark_id)
            .unwrap_or_else(|| panic!("`{}` has no benchmark entry", pass.id));
        assert_eq!(benchmark.status, nova_bench::registry::BenchmarkStatus::Active);
        assert_eq!(benchmark.pass, Some(pass.id));
        assert_eq!(benchmark.profile, "HP-SKY");
    }
    assert_eq!(active_benchmarks().len(), 4);
}

#[test]
fn no_measurement_has_been_recorded_yet() {
    // The catalogue names the benchmarks and the harness can run them, but
    // **no measurement artefact is committed**: the artefacts are local
    // observations, and ADR-0011's thresholds are unratified, so no figure
    // may be published.
    let artefacts = std::path::Path::new("bench/results");
    let recorded = artefacts
        .read_dir()
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.path().is_dir())
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        recorded, 0,
        "no benchmark artefact may be committed to the repository"
    );
}

#[test]
fn the_benchmark_harness_produces_a_result_artefact_with_a_run_id() {
    let options = nova_bench::HarnessOptions::ephemeral();
    let harness = Harness::new(options);
    let documents = harness.run_all();
    assert_eq!(documents.len(), 4);
    for document in &documents {
        assert!(!document.run_id.is_empty());
        assert!(document.run_id.starts_with("run-"));
        assert_eq!(document.profile_id, "HP-SKY");
        // P5-W6 settles the envelope id recorded as O-phase3-03: the
        // result schema id is `nova.bench-result/1`.
        assert_eq!(document.schema, "nova.bench-result/1");
        assert!(!document.raw_samples.is_empty());
        // The artefact says what it is — and what it is not.
        assert!(document
            .notes
            .iter()
            .any(|note| note.contains("no performance claim is made")));
        assert!(document
            .notes
            .iter()
            .any(|note| note.contains("no engine benchmark was run")));
    }
}

#[test]
fn no_engine_benchmark_has_been_run() {
    // The engine benchmarks of the catalogue stay planned: no engine exists,
    // and the harness produces no artefact for them.
    for spec in planned_benchmarks() {
        assert_eq!(spec.status, nova_bench::registry::BenchmarkStatus::Planned);
        assert!(spec.pass.is_none());
    }
    let options = nova_bench::HarnessOptions::ephemeral();
    let harness = Harness::new(options);
    let documents = harness.run_all();
    for document in &documents {
        assert!(document.benchmark_id.starts_with("BM-COMP-PASS-"));
    }
}

#[test]
fn the_legalisation_plan_describes_without_generating_anything() {
    let (_, module) = the_six_modules()
        .into_iter()
        .find(|(intent, _)| *intent == "build_graph")
        .expect("the build_graph module");
    let before = module.clone();
    let plan = nova_ir::legalise::legalise(&module).expect("the module legalises");
    assert!(!plan.regions.is_empty());
    assert_eq!(before, module, "legalisation is a description, not a rewrite");
    assert!(plan
        .notes
        .iter()
        .any(|note| note.contains("no native synthesis is eligible yet")));
    assert!(plan.notes.iter().any(|note| note.contains("no measurement is taken")));
}

#[test]
fn the_kernel_selection_table_falls_back_to_the_scalar_reference() {
    for descriptor in nova_ir::OPERATIONS {
        let spec = nova_ir::kernel_select::kernel_spec(descriptor.id)
            .unwrap_or_else(|| panic!("`{}` has no kernel specification", descriptor.id));
        assert_eq!(
            spec.fallback,
            nova_ir::kernel_select::KernelFlavour::ScalarReference,
            "`{}` must fall back to the Scalar reference",
            descriptor.id
        );
    }
}
