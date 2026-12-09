//! The benchmark registry (Phase 3, unit P3-W6).
//!
//! The registry names the benchmarks that exist today, their metrics, the
//! profile they are measured on, their seed, their sample count and
//! their warm-up count — and, for every one of them, whether the harness
//! may run it.
//!
//! # Where the identifiers come from
//!
//! * The four **active** identifiers are the ones `COMPILER_SPEC.md` §5
//!   publishes in the benchmark column of its pass table:
//!   `BM-COMP-PASS-OP-CONST`, `BM-COMP-PASS-OP-DCE`, `BM-COMP-PASS-OP-CSE`
//!   and `BM-COMP-PASS-OP-SHAPE-SPEC`. The `BM-COMP-*` namespace is the
//!   compiler group's, as `BENCHMARK_PLAN.md` §4 names it.
//! * The **planned** identifiers are the two the plan publishes verbatim —
//!   `BM-TENSOR-GEMM-AVX2` and `BM-MEM-BUDGET-LIMIT`. They are *planned*
//!   here because they measure the tensor and memory engines, and **no
//!   engine exists**: the harness records them so that the catalogue is
//!   complete and so that no document can claim an engine measurement
//!   that was never taken.
//!
//! # Sample counts and warm-ups
//!
//! `BENCHMARK_PLAN.md` §7 states five measured runs and two warm-up runs
//! as **PROPOSED**, pending ratification under ADR-0011. The registry
//! uses those numbers and records them as proposed.

/// Whether the harness may run a benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkStatus {
    /// The harness runs it.
    Active,
    /// The catalogue names it; the harness does not run it.
    Planned,
}

impl BenchmarkStatus {
    /// The status' name, as the result artefact prints it.
    pub fn as_str(self) -> &'static str {
        match self {
            BenchmarkStatus::Active => "active",
            BenchmarkStatus::Planned => "planned",
        }
    }
}

/// One benchmark of the catalogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkSpec {
    /// The namespaced identifier.
    pub id: &'static str,
    /// The group the identifier belongs to.
    pub group: &'static str,
    /// What the benchmark measures.
    pub measures: &'static str,
    /// The metrics it reports.
    pub metrics: &'static [&'static str],
    /// The profile it is measured on.
    pub profile: &'static str,
    /// The seed the run uses.
    pub seed: u64,
    /// The number of measured runs (PROPOSED five — `BENCHMARK_PLAN.md` §7).
    pub sample_count: usize,
    /// The number of warm-up runs (PROPOSED two — `BENCHMARK_PLAN.md` §7).
    pub warmup: usize,
    /// Whether the harness may run it.
    pub status: BenchmarkStatus,
    /// The optimizer pass the benchmark weighs, when it weighs one.
    pub pass: Option<&'static str>,
}

/// The compiler group's metrics (`BENCHMARK_PLAN.md` §4).
const COMPILER_METRICS: &[&str] = &[
    "compile_time_per_stage",
    "compile_time_total",
    "artefact_size",
    "allocation_count",
    "allocated_bytes",
];

/// The reference profile every benchmark here is measured on.
const PRIMARY_PROFILE: &str = "HP-SKY";

/// The whole catalogue the harness knows.
pub const BENCHMARKS: &[BenchmarkSpec] = &[
    BenchmarkSpec {
        id: "BM-COMP-PASS-OP-CONST",
        group: "compiler",
        measures: "constant folding: the paired pass-off and pass-on comparison of one folding pass",
        metrics: COMPILER_METRICS,
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Active,
        pass: Some("OP-CONST"),
    },
    BenchmarkSpec {
        id: "BM-COMP-PASS-OP-DCE",
        group: "compiler",
        measures: "dead code elimination: the paired pass-off and pass-on comparison of one elimination pass",
        metrics: COMPILER_METRICS,
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Active,
        pass: Some("OP-DCE"),
    },
    BenchmarkSpec {
        id: "BM-COMP-PASS-OP-CSE",
        group: "compiler",
        measures: "common subexpression elimination: the paired pass-off and pass-on comparison of one combination pass",
        metrics: COMPILER_METRICS,
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Active,
        pass: Some("OP-CSE"),
    },
    BenchmarkSpec {
        id: "BM-COMP-PASS-OP-SHAPE-SPEC",
        group: "compiler",
        measures: "shape specialisation: the paired pass-off and pass-on comparison of the registered-but-disabled pass",
        metrics: COMPILER_METRICS,
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Active,
        pass: Some("OP-SHAPE-SPEC"),
    },
    BenchmarkSpec {
        id: "BM-TENSOR-GEMM-AVX2",
        group: "tensor",
        measures: "GEMM GFLOPS across the execution tiers (BENCHMARK_PLAN.md §4)",
        metrics: &["gemm_gflops", "numerical_deviation_vs_scalar", "tier_equivalence_margin"],
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Planned,
        pass: None,
    },
    BenchmarkSpec {
        id: "BM-MEM-BUDGET-LIMIT",
        group: "memory",
        measures: "allocation behaviour under a declared memory limit (BENCHMARK_PLAN.md §4)",
        metrics: &["allocation_count", "allocated_bytes", "peak_rss", "budget_rejections"],
        profile: PRIMARY_PROFILE,
        seed: 20260813,
        sample_count: 5,
        warmup: 2,
        status: BenchmarkStatus::Planned,
        pass: None,
    },
];

/// The benchmarks the harness may run.
pub fn active_benchmarks() -> Vec<&'static BenchmarkSpec> {
    BENCHMARKS
        .iter()
        .filter(|spec| spec.status == BenchmarkStatus::Active)
        .collect()
}

/// The benchmarks the catalogue names but the harness does not run.
pub fn planned_benchmarks() -> Vec<&'static BenchmarkSpec> {
    BENCHMARKS
        .iter()
        .filter(|spec| spec.status == BenchmarkStatus::Planned)
        .collect()
}

/// Looks a benchmark up by id.
pub fn lookup(id: &str) -> Option<&'static BenchmarkSpec> {
    BENCHMARKS.iter().find(|spec| spec.id == id)
}
