//! The environment capture and the paired runner (Phase 5, unit P5-W6).
//!
//! The runner executes the benchmark protocol of `BENCHMARK_PLAN.md` §7
//! for the active benchmarks — the four optimizer-pass comparisons of
//! `COMPILER_SPEC.md` §5 — in **paired** mode: the same workload is
//! processed once with the pass disabled and once with it enabled, in the
//! same process, back to back, and both arms are executed by the
//! `nova-vm` reference interpreter.
//!
//! # What the timings are
//!
//! They are the harness's own observations of its own work on one
//! machine under one configuration. They are recorded as raw samples and
//! nothing more: **no performance claim is made, implied or published**,
//! and the artefacts are not committed to the repository
//! (`bench/results/` is ignored; `NOVA_BENCH_WRITE=1` writes under
//! `bench/results/<date>/<profile>/<benchmark-id>/`).
//!
//! # Determinism
//!
//! The run id is a FNV-1a-64 hash of the run's canonical descriptor
//! (benchmark, profile, toolchain, revision, seeds, command line,
//! configuration); the wall-clock never enters it. The raw samples are
//! byte-identical across executions of the same inputs **when the clock
//! is deterministic** ([`LogicalClock`], used by the tests); with
//! [`MonotonicClock`] the nanos are real and are not deterministic.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nova_errors::Diagnostic;
use nova_ir::module::*;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::ModuleBuilder;
use nova_ir::Module;

use crate::registry::BenchmarkSpec;
use crate::schema::{RawSample, ToleranceCheck};

/// The captured environment of the run.
///
/// Hardware facts come from the discovery surface
/// (`nova-capabilities`), so the profile id is the published one, never
/// an invented label. The toolchain versions and the git revision are
/// read from the environment when it publishes them
/// (`NOVA_BENCH_RUSTC_VERSION`, `NOVA_BENCH_CARGO_VERSION`,
/// `NOVA_BENCH_GIT_REVISION`) or, failing that, from `rustc --version`,
/// `cargo --version` and `git rev-parse HEAD`; when a fact cannot be
/// read it is `null`, never guessed.
#[derive(Debug, Clone, PartialEq)]
pub struct Environment {
    /// The hardware profile id (`HP-SKY` on the reference machine), or
    /// `UNKNOWN` when the machine matches no published profile.
    pub profile_id: String,
    /// Whether the profile is simulated on another host.
    pub simulated: bool,
    /// The host a simulated profile runs on (`None` for direct execution).
    pub simulation_host: Option<String>,
    /// The CPU vendor.
    pub cpu_vendor: String,
    /// The CPU model, as the kernel publishes it.
    pub cpu_model: String,
    /// The physical core count.
    pub cores_physical: u32,
    /// The logical thread count.
    pub threads_logical: u32,
    /// The detected CPU features, by name. When a feature is absent the
    /// entry is `false`; it is never guessed either way.
    pub features: Vec<(String, bool)>,
    /// The fastest SIMD tier the host supports (as the tensor engine's
    /// dispatch sees it). The reference interpreter executes scalar
    /// code; the tier is recorded for attribution only.
    pub simd_host_tier: String,
    /// The total physical memory, in bytes, when the kernel publishes it.
    pub ram_total_bytes: Option<u64>,
    /// The memory available at capture time, in bytes, when the kernel
    /// publishes it.
    pub ram_available_bytes: Option<u64>,
    /// The kernel name and version, as `/proc/version` publishes it.
    pub os_kernel: String,
    /// The architecture.
    pub arch: String,
    /// The Rust compiler version, `null` when it could not be read.
    pub rustc_version: Option<String>,
    /// The Cargo version, `null` when it could not be read.
    pub cargo_version: Option<String>,
    /// The version of the harness crate itself.
    pub nova_bench_version: String,
    /// The build profile the artefact was produced with (`dev` / `release`).
    pub build_profile: String,
    /// The git revision of the toolchain build, `null` when it could not
    /// be read.
    pub git_revision: Option<String>,
}

impl Environment {
    /// Captures the environment.
    pub fn capture() -> Environment {
        let profile = nova_capabilities::hardware::HardwareProfile::detect();
        let features = vec![
            ("sse2".to_owned(), profile.features.sse2),
            ("sse41".to_owned(), profile.features.sse41),
            ("avx".to_owned(), profile.features.avx),
            ("avx2".to_owned(), profile.features.avx2),
            ("fma".to_owned(), profile.features.fma),
            ("f16c".to_owned(), profile.features.f16c),
            ("avx512f".to_owned(), profile.features.avx512f),
        ];
        let tier = match nova_tensor::simd::host_tier() {
            nova_tensor::simd::SimdTier::Scalar => "scalar",
            nova_tensor::simd::SimdTier::Sse2 => "sse2",
            nova_tensor::simd::SimdTier::Avx2 => "avx2",
            // The detection slot reports the `modern-mode` simulation on
            // hosts without AVX-512F; no artefact produced from a
            // `modern-mode` build is a hardware result.
            nova_tensor::simd::SimdTier::Avx512f => "avx512f (modern-mode simulation — served by the AVX2 kernels)",
        };
        Environment {
            profile_id: profile.profile_id.clone(),
            simulated: false,
            simulation_host: None,
            cpu_vendor: profile.cpu.vendor.clone(),
            cpu_model: profile.cpu.model.clone(),
            cores_physical: profile.cpu.cores_physical,
            threads_logical: profile.cpu.threads_logical,
            features,
            simd_host_tier: tier.to_owned(),
            ram_total_bytes: profile.ram_total_bytes,
            ram_available_bytes: profile.ram_available_bytes,
            os_kernel: profile.os.kernel.clone(),
            arch: profile.os.arch.clone(),
            rustc_version: capture_tool_version(
                "NOVA_BENCH_RUSTC_VERSION",
                &["rustc", "--version"],
            ),
            cargo_version: capture_tool_version(
                "NOVA_BENCH_CARGO_VERSION",
                &["cargo", "--version"],
            ),
            nova_bench_version: env!("CARGO_PKG_VERSION").to_owned(),
            build_profile: if cfg!(debug_assertions) { "dev" } else { "release" }.to_owned(),
            git_revision: capture_git_revision(),
        }
    }

    /// The toolchain string of the run — every version the artefact was
    /// produced with, in one line; unreadable facts are `unknown`,
    /// never guessed.
    pub fn toolchain_string(&self) -> String {
        let rustc = self.rustc_version.clone().unwrap_or_else(|| "unknown".to_owned());
        let cargo = self.cargo_version.clone().unwrap_or_else(|| "unknown".to_owned());
        format!(
            "{rustc}; {cargo}; nova-bench {}; build {}",
            self.nova_bench_version, self.build_profile
        )
    }
}

/// Reads a tool's `--version` output, when the tool and the environment
/// cooperate; `null` otherwise.
fn capture_tool_version(env_key: &str, command: &[&str]) -> Option<String> {
    if let Some(configured) = nova_core::env::var(env_key) {
        let trimmed = configured.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    nova_core::cmd::output(command)
}

/// The git revision of the toolchain build, `null` when it cannot be
/// read. Read from `NOVA_BENCH_GIT_REVISION` when set, else from
/// `git rev-parse HEAD`; never invented.
fn capture_git_revision() -> Option<String> {
    if let Some(configured) = nova_core::env::var("NOVA_BENCH_GIT_REVISION") {
        let trimmed = configured.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    nova_core::cmd::output(&["git", "rev-parse", "HEAD"])
}

/// The UTC date, `YYYY-MM-DD`.
pub fn today_utc() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = seconds.div_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The civil date of a day count since the Unix epoch.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// The clock a measurement interval is read from.
///
/// The clock is injected so the harness can be executed under a
/// deterministic clock in tests ([`LogicalClock`]) and under the real
/// monotonic clock in production ([`MonotonicClock`]).
pub trait Clock {
    /// The current reading, in nanoseconds, of a monotonic clock.
    fn nanos(&mut self) -> u128;
}

/// The production clock: `std::time::Instant`.
#[derive(Debug)]
pub struct MonotonicClock {
    start: Option<Instant>,
}

impl MonotonicClock {
    /// Creates a clock with no epoch; the first reading starts it.
    pub fn new() -> MonotonicClock {
        MonotonicClock { start: None }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        MonotonicClock::new()
    }
}

impl Clock for MonotonicClock {
    fn nanos(&mut self) -> u128 {
        let start = self.start.get_or_insert_with(Instant::now);
        start.elapsed().as_nanos()
    }
}

/// The deterministic clock: each reading advances by one fixed step.
///
/// Two runs executed under fresh `LogicalClock`s of the same step record
/// byte-identical raw samples; that is what the determinism tests use.
/// The readings are **not** measurements of anything — they are the
/// harness's own counter, and are recorded as such.
#[derive(Debug, Clone, PartialEq)]
pub struct LogicalClock {
    step_nanos: u128,
    now: u128,
}

impl LogicalClock {
    /// Creates a clock that advances one microsecond per reading.
    pub fn new() -> LogicalClock {
        LogicalClock {
            step_nanos: 1_000,
            now: 0,
        }
    }

    /// Creates a clock with a custom step.
    pub fn with_step(step_nanos: u128) -> LogicalClock {
        LogicalClock {
            step_nanos,
            now: 0,
        }
    }
}

impl Default for LogicalClock {
    fn default() -> Self {
        LogicalClock::new()
    }
}

impl Clock for LogicalClock {
    fn nanos(&mut self) -> u128 {
        self.now += self.step_nanos;
        self.now
    }
}

/// The outcome of one paired benchmark run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutcome {
    /// The benchmark id.
    pub benchmark_id: String,
    /// The run id — a deterministic FNV-1a-64 hash of the run descriptor.
    pub run_id: String,
    /// The optimizer pass the benchmark weighed.
    pub pass: Option<String>,
    /// The raw samples of both arms, warm-ups included and flagged.
    pub samples: Vec<RawSample>,
    /// Whether the two arms produced equal results under the reference
    /// interpreter — the *correctness* half of the protocol.
    pub semantics_equal: bool,
    /// The outcome of the tolerance check.
    pub tolerance_check: ToleranceCheck,
    /// The op count of the module before the pass.
    pub ops_before: usize,
    /// The op count of the module after the pass.
    pub ops_after: usize,
}

/// The workload the compiler benchmarks run on: a small synthetic module
/// with constants and elementwise arithmetic.
pub fn workload_module() -> Module {
    let mut builder = ModuleBuilder::new()
        .with_name("bench-workload")
        .with_producer("nova-bench");
    let tensor = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    ));
    for values in [[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]] {
        builder.push_const(tensor, values.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![tensor, tensor], results: vec![tensor] },
        OpInstance { op_id: "act.relu".to_owned(), operands: vec![tensor], results: vec![tensor] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![tensor],
        effects: [nova_types::Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects([nova_types::Effect::Pure])
        .with_budget(4096)
        .build()
}

/// The canonical descriptor a run id is hashed from. Same descriptor ⇒
/// same run id; a different benchmark, profile, toolchain, revision,
/// seed or command line ⇒ a different run id.
fn run_descriptor(spec: &BenchmarkSpec, environment: &Environment, repeat: usize, warmup: usize) -> String {
    let mut descriptor = String::new();
    descriptor.push_str("benchmark=");
    descriptor.push_str(spec.id);
    descriptor.push_str("\ngroup=");
    descriptor.push_str(spec.group);
    descriptor.push_str("\npass=");
    descriptor.push_str(spec.pass.unwrap_or("none"));
    descriptor.push_str("\nprofile=");
    descriptor.push_str(&environment.profile_id);
    descriptor.push_str("\ntoolchain=");
    descriptor.push_str(&environment.toolchain_string());
    descriptor.push_str("\ngit_revision=");
    descriptor.push_str(environment.git_revision.as_deref().unwrap_or("null"));
    descriptor.push_str("\nseed=benchmark:");
    descriptor.push_str(&spec.seed.to_string());
    descriptor.push_str("\ncommand_line=");
    descriptor.push_str(&command_line(spec, environment, repeat, warmup));
    descriptor.push_str("\nsample_count=");
    descriptor.push_str(&spec.sample_count.to_string());
    descriptor.push_str("\nrepeat=");
    descriptor.push_str(&repeat.to_string());
    descriptor.push_str("\nwarmup=");
    descriptor.push_str(&warmup.to_string());
    descriptor.push_str("\nmode=paired");
    descriptor
}

/// The exact command line the run stands for.
pub fn command_line(spec: &BenchmarkSpec, environment: &Environment, repeat: usize, warmup: usize) -> String {
    format!(
        "nova bench --profile {} --group {} --case {} --repeat {} --warmup {}",
        environment.profile_id, spec.group, spec.id, repeat, warmup
    )
}

/// FNV-1a-64 over the descriptor bytes.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The deterministic run id of a run.
pub fn stable_run_id(descriptor: &str) -> String {
    format!("run-{:016x}", fnv1a_64(descriptor.as_bytes()))
}

/// The byte length of the in-memory `.nir` image of the module, or
/// `null` when the image cannot be produced (never a guess).
fn artefact_bytes(module: &Module) -> Option<u64> {
    nova_ir::nir_write::write(module)
        .ok()
        .map(|bytes| bytes.len() as u64)
}

/// Compares two result maps under the published tolerance of this
/// comparison — **exact**: the two arms ran the same interpreter on the
/// same module, so every value must agree bit-for-bit.
pub fn compare_results(
    baseline: &std::collections::BTreeMap<String, nova_vm::Value>,
    treated: &std::collections::BTreeMap<String, nova_vm::Value>,
) -> ToleranceCheck {
    let mut max_deviation: Option<f64> = None;
    let mut note = String::from(
        "the two arms were executed by the reference interpreter on identical input; the published tolerance for this comparison is exact",
    );

    let mut observe = |deviation: f64| {
        max_deviation = Some(match max_deviation {
            Some(current) => current.max(deviation),
            None => deviation,
        });
    };

    for (key, base_value) in baseline {
        let Some(treated_value) = treated.get(key) else {
            return ToleranceCheck {
                within_tolerance: false,
                max_deviation: None,
                note: Some(format!(
                    "the pass-enabled arm does not produce the result `{key}` the pass-disabled arm produces"
                )),
            };
        };
        match (base_value, treated_value) {
            (nova_vm::Value::Scalar(a), nova_vm::Value::Scalar(b)) => {
                if let Some(deviation) = scalar_deviation(a, b) {
                    observe(deviation);
                } else {
                    return ToleranceCheck {
                        within_tolerance: false,
                        max_deviation: max_deviation,
                        note: Some(format!("the scalar result `{key}` diverged between the two arms")),
                    };
                }
            }
            (nova_vm::Value::Tensor(a), nova_vm::Value::Tensor(b)) => {
                if a.element != b.element || a.dims != b.dims {
                    return ToleranceCheck {
                        within_tolerance: false,
                        max_deviation: max_deviation,
                        note: Some(format!("the tensor result `{key}` changed element type or shape between the two arms")),
                    };
                }
                for (a_lane, b_lane) in a.data.iter().zip(b.data.iter()) {
                    let deviation = relative_deviation(f64::from(*a_lane), f64::from(*b_lane));
                    if deviation > 0.0 {
                        observe(deviation);
                    }
                }
            }
            (nova_vm::Value::Buffer(a), nova_vm::Value::Buffer(b)) => {
                if a.bytes != b.bytes {
                    return ToleranceCheck {
                        within_tolerance: false,
                        max_deviation: max_deviation,
                        note: Some(format!("the buffer result `{key}` diverged between the two arms")),
                    };
                }
            }
            (nova_vm::Value::Shape(a), nova_vm::Value::Shape(b)) => {
                if a != b {
                    return ToleranceCheck {
                        within_tolerance: false,
                        max_deviation: max_deviation,
                        note: Some(format!("the shape result `{key}` diverged between the two arms")),
                    };
                }
            }
            _ => {
                return ToleranceCheck {
                    within_tolerance: false,
                    max_deviation,
                    note: Some(format!("the result `{key}` changed kind between the two arms")),
                };
            }
        }
    }

    for key in treated.keys() {
        if !baseline.contains_key(key) {
            return ToleranceCheck {
                within_tolerance: false,
                max_deviation,
                note: Some(format!(
                    "the pass-enabled arm produces the extra result `{key}` the pass-disabled arm does not"
                )),
            };
        }
    }

    if let Some(deviation) = max_deviation {
        note = format!(
            "the two arms were executed by the reference interpreter on identical input; the largest relative deviation observed is {deviation}"
        );
        return ToleranceCheck {
            within_tolerance: false,
            max_deviation: Some(deviation),
            note: Some(note),
        };
    }
    ToleranceCheck {
        within_tolerance: true,
        max_deviation: None,
        note: Some(note),
    }
}

/// The relative deviation of two float lanes; `0.0` when identical.
fn relative_deviation(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    let denominator = a.abs().max(b.abs());
    if denominator == 0.0 {
        0.0
    } else {
        (a - b).abs() / denominator
    }
}

/// The deviation of two scalars, or `None` when an integer or boolean
/// lane differs (an exact comparison that fails is not a "small
/// deviation").
fn scalar_deviation(a: &nova_vm::ScalarValue, b: &nova_vm::ScalarValue) -> Option<f64> {
    use nova_vm::ScalarValue::{Bool, Float, Int, UInt};

    match (a, b) {
        (Float(a), Float(b)) => Some(relative_deviation(*a, *b)),
        (Int(a), Int(b)) if a == b => Some(0.0),
        (UInt(a), UInt(b)) if a == b => Some(0.0),
        (Bool(a), Bool(b)) if a == b => Some(0.0),
        _ => None,
    }
}

/// How long the workload runs, per arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepetitionPlan {
    /// The number of warm-up executions (recorded, never deleted).
    pub warmup: usize,
    /// The number of measured repetitions.
    pub repeat: usize,
}

/// Runs one benchmark in paired mode.
///
/// The two arms are the same workload processed without the pass and
/// with it. Each repetition executes both arms through the reference
/// interpreter and records one raw sample per arm, warm-ups included in
/// the record and flagged. The semantic half of the protocol compares
/// the two arms' result values under the exact tolerance of
/// [`compare_results`].
pub fn run_benchmark(
    spec: &BenchmarkSpec,
    environment: &Environment,
    clock: &mut dyn Clock,
    plan: RepetitionPlan,
) -> Result<RunOutcome, Vec<Diagnostic>> {
    let Some(pass) = spec.pass else {
        return Err(vec![Diagnostic::new(
            "NOVA1004",
            format!("the benchmark `{}` weighs no pass and cannot be run by this harness", spec.id),
        )
        .with_path("benchmark".to_owned())]);
    };

    let workload = workload_module();
    let ops_before = workload.functions[0].regions[0].ops.len();

    // The pass-disabled arm runs the workload unchanged; the
    // pass-enabled arm runs it through the pass.
    let treated = nova_ir::optimize::run_pass(&workload, pass)?;
    let artefact_baseline = artefact_bytes(&workload).unwrap_or(0);
    let artefact_treated = artefact_bytes(&treated).unwrap_or(0);
    let ops_after = treated.functions[0].regions[0].ops.len();

    let mut samples = Vec::with_capacity((plan.repeat + plan.warmup) * 2);

    // Warm-up runs — executed identically to the measured runs and
    // recorded with the `warmup` flag (PROPOSED two — §7), never
    // discarded (N5).
    for _ in 0..plan.warmup {
        for pass_enabled in [false, true] {
            let module = if pass_enabled { &treated } else { &workload };
            let start = clock.nanos();
            let report = nova_vm::execute_entry(module)?;
            let end = clock.nanos();
            samples.push(RawSample {
                pass_enabled,
                nanos: end.saturating_sub(start),
                ops_executed: report.ops_executed,
                allocation_count: report.allocation_count,
                artefact_bytes: if pass_enabled { artefact_treated } else { artefact_baseline },
                warmup: true,
            });
        }
    }
    for _ in 0..plan.repeat {
        // Arm A — the pass disabled.
        let start = clock.nanos();
        let baseline_report = nova_vm::execute_entry(&workload)?;
        let end = clock.nanos();
        samples.push(RawSample {
            pass_enabled: false,
            nanos: end.saturating_sub(start),
            ops_executed: baseline_report.ops_executed,
            allocation_count: baseline_report.allocation_count,
            artefact_bytes: artefact_baseline,
            warmup: false,
        });

        // Arm B — the pass enabled.
        let start = clock.nanos();
        let treated_report = nova_vm::execute_entry(&treated)?;
        let end = clock.nanos();
        samples.push(RawSample {
            pass_enabled: true,
            nanos: end.saturating_sub(start),
            ops_executed: treated_report.ops_executed,
            allocation_count: treated_report.allocation_count,
            artefact_bytes: artefact_treated,
            warmup: false,
        });
    }

    // The semantic half of the protocol: one fresh pair of arms, compared
    // under the exact tolerance.
    let baseline_report = nova_vm::execute_entry(&workload)?;
    let treated_report = nova_vm::execute_entry(&treated)?;
    let tolerance_check = compare_results(&baseline_report.results, &treated_report.results);
    let semantics_equal = tolerance_check.within_tolerance;

    let descriptor = run_descriptor(spec, environment, plan.repeat, plan.warmup);
    Ok(RunOutcome {
        benchmark_id: spec.id.to_owned(),
        run_id: stable_run_id(&descriptor),
        pass: Some(pass.to_owned()),
        samples,
        semantics_equal,
        tolerance_check,
        ops_before,
        ops_after,
    })
}
