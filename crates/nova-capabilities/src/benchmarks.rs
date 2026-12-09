//! The benchmark catalogue.
//!
//! `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.7 publishes the benchmark
//! catalogue with "ids, required inputs and the profile they target — the
//! mechanism by which the `run_benchmark` intent is bounded". The catalogue
//! is drawn from `BENCHMARK_PLAN.md`.
//!
//! # Only published identifiers appear here
//!
//! `BENCHMARK_PLAN.md` §4 states that benchmark identifiers are namespaced by
//! group — `BM-COMP-*`, `BM-RUN-*`, `BM-MEM-*`, `BM-TENSOR-*`, `BM-INFER-*`,
//! `BM-TRAIN-*`, `BM-FMT-*` — and the plan names two concrete identifiers:
//! `BM-TENSOR-GEMM-AVX2` and `BM-MEM-BUDGET-LIMIT`.
//!
//! Every identifier this crate publishes therefore appears **verbatim** in
//! `BENCHMARK_PLAN.md`. No identifier is synthesised from a group name, and
//! no result, throughput or speed is claimed anywhere: the catalogue says
//! which measurements exist and what they measure, not what they produced.

/// A published benchmark group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkGroup {
    /// The group's name, as `BENCHMARK_PLAN.md` §4 names it.
    pub group: &'static str,
    /// The namespace every identifier of the group carries.
    pub id_prefix: &'static str,
    /// What the group measures.
    pub measures: &'static str,
    /// The metrics the group reports.
    pub metrics: &'static [&'static str],
    /// The profiles the group may be measured on.
    pub target_profiles: &'static [&'static str],
    /// The concrete identifiers `BENCHMARK_PLAN.md` publishes for the group.
    pub published_ids: &'static [&'static str],
}

/// The profile that is the default lab for every group
/// (`BENCHMARK_PLAN.md` §3).
pub const PRIMARY_PROFILE: &str = "HP-SKY";

/// Every published benchmark group, in catalogue order.
pub const GROUPS: &[BenchmarkGroup] = &[
    BenchmarkGroup {
        group: "compiler",
        id_prefix: "BM-COMP-",
        measures: "Validation, IR construction, optimisation, legalisation, emission, and the incremental cost of each optimiser pass.",
        metrics: &[
            "compile_time_per_stage",
            "compile_time_total",
            "artefact_size",
            "allocation_count",
            "allocated_bytes",
        ],
        target_profiles: &[PRIMARY_PROFILE],
        published_ids: &[],
    },
    BenchmarkGroup {
        group: "runtime",
        id_prefix: "BM-RUN-",
        measures: "Request admission, scheduling, safepoint handling, cancellation, event emission, error propagation.",
        metrics: &[
            "admission_latency",
            "safepoint_responsiveness",
            "event_count",
            "event_ordering",
            "cancellation_latency",
            "error_path_latency",
        ],
        target_profiles: &[PRIMARY_PROFILE],
        published_ids: &[],
    },
    BenchmarkGroup {
        group: "memory",
        id_prefix: "BM-MEM-",
        measures: "Allocation behaviour, arena and pool use, budget accounting, buffer reuse, memory pressure.",
        metrics: &[
            "allocation_count",
            "allocated_bytes",
            "allocation_overhead",
            "peak_rss",
            "budget_rejections",
            "reuse_ratio",
        ],
        target_profiles: &[PRIMARY_PROFILE, "HP-TINY", "HP-LEGACY"],
        published_ids: &["BM-MEM-BUDGET-LIMIT"],
    },
    BenchmarkGroup {
        group: "tensor",
        id_prefix: "BM-TENSOR-",
        measures: "Operation kernels across the execution tiers, layout effects, fusion effects.",
        metrics: &[
            "gemm_gflops",
            "elementwise_throughput",
            "numerical_deviation_vs_scalar",
            "tier_equivalence_margin",
        ],
        target_profiles: &[PRIMARY_PROFILE, "HP-LEGACY", "HP-MODERN"],
        published_ids: &["BM-TENSOR-GEMM-AVX2"],
    },
    BenchmarkGroup {
        group: "inference",
        id_prefix: "BM-INFER-",
        measures: "Model loading, prefill, decode, sampling, KV-cache behaviour.",
        metrics: &[
            "model_load_time",
            "ttft",
            "prefill_tokens_per_second",
            "decode_tokens_per_second",
            "peak_rss",
            "context_scaling_curve",
        ],
        target_profiles: &[PRIMARY_PROFILE, "HP-TINY"],
        published_ids: &[],
    },
    BenchmarkGroup {
        group: "training",
        id_prefix: "BM-TRAIN-",
        measures: "Training-step throughput, checkpointing, resume behaviour, optimiser state.",
        metrics: &[
            "training_steps_per_second",
            "checkpoint_time",
            "resume_equivalence",
            "peak_rss",
            "numerical_deviation_vs_scalar",
        ],
        target_profiles: &[PRIMARY_PROFILE, "HP-TINY"],
        published_ids: &[],
    },
    BenchmarkGroup {
        group: "format",
        id_prefix: "BM-FMT-",
        measures: "Reading and writing every container format, including hostile inputs.",
        metrics: &[
            "load_time",
            "validation_time",
            "malformed_rejection_rate",
            "rejection_latency",
        ],
        target_profiles: &[PRIMARY_PROFILE],
        published_ids: &[],
    },
];

/// Every concrete benchmark identifier the plan publishes.
pub fn published_ids() -> Vec<&'static str> {
    GROUPS
        .iter()
        .flat_map(|group| group.published_ids.iter().copied())
        .collect()
}

/// The group with the given name, if it is published.
pub fn by_group(name: &str) -> Option<&'static BenchmarkGroup> {
    GROUPS.iter().find(|group| group.group == name)
}
