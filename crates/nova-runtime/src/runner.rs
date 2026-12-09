//! The graph runner (`RUNTIME_SPEC.md` §4).
//!
//! The runtime executes NOVA IR modules, and the IR is region-structured:
//! **each region kind has its own execution discipline**, and each
//! discipline is an *execution zone*.
//!
//! | Zone | Discipline |
//! |---|---|
//! | `tensor_graph` | dataflow scheduling of ready nodes |
//! | `control_region` | a bounded loop, charged per iteration, cancellable at the iteration boundary |
//! | `train_loop` | the same, with steps and a checkpoint boundary |
//! | `orchestration` | ordered stages with an explicit acquire/release |
//! | `data_source` | a specification: a price list, never a read |
//! | `safepoint` | a designated observation point |
//!
//! # Readiness
//!
//! A node becomes **ready** when all of its operands have been produced
//! **and** its memory reservation has been granted (`RUNTIME_SPEC.md`
//! §4.1). The IR carries no SSA wiring — an operation's operands are
//! *type ids* — so production is tracked over type ids: the function's
//! parameters are produced by definition, and an operation's declared
//! results are produced when it has run. A node whose operands cannot
//! be produced is never dispatched; the runner reports the dead end
//! instead of running it.
//!
//! # The budget
//!
//! The reservation is **pre-flight**: before an operation runs, the
//! budget grants the bytes it may use, and a refusal stops the run
//! *before* the operation (`MEMORY_ENGINE_SPEC.md` §4). The region's
//! declared memory is reserved against the **session** level when the
//! region is entered and released when it is left. An operation's
//! charge — its share of the region's declared memory — is reserved
//! against the **operation** level before the operation runs and
//! released when the operation completes; a memory operation's
//! reservation *is* the allocation the facade makes.
//!
//! The region's declared **operation budget** bounds how many
//! operations the region (or, for a loop, one iteration) may run. When
//! it is exhausted the next operation is refused with `NOVA4021` —
//! `nova-budget`'s own code for an operation whose charge exceeds the
//! budget it was charged against — and the refusal happens **before**
//! the operation.
//!
//! Every refusal is `nova-budget`'s own `OutOfBudgetError`, carried
//! unchanged: its code is chosen by the level that refused, so an
//! operation-level refusal is `NOVA4021` and a session-level refusal is
//! `NOVA4001`.
//!
//! # No engine
//!
//! P4-W2 runs **no engine**. The dispatch is *structural*: `mem.*` goes
//! to the allocator facade of P4-W1, `ctl.*` to an in-memory scheduler
//! **list** that is maintained but never executed, `resource.*` to the
//! resource registry, and everything else to the [`OpExecutor`] seam —
//! whose default implementation records the operation and returns the
//! results it declares. No value is computed anywhere in this unit.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use nova_budget::{BudgetLevel, BudgetPath, OutOfBudgetError, ReservationId};
use nova_errors::Diagnostic;
use nova_ir::module::{Function, Module, OpInstance, Region};
use nova_ir::RegionKind;

use crate::allocator::{Allocator, AllocatorKind, ReservationHandle};
use crate::cancel::Cancellation;
use crate::prefetch::PrefetchSafepoint;
use crate::resources::{ResourceAction, ResourceKind, ResourceRegistry};
use crate::safepoint::{self, SafepointCounters};
use crate::trace::{EventKind, Trace};
use nova_mem::cache::WeightTileCache;
use std::io::{Read, Seek};

/// The registered code of a node whose operands can never be produced.
pub const UNSATISFIABLE_OPERANDS: &str = "NOVA5012";

/// An execution zone — the discipline a region kind runs in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Zone {
    /// Dataflow scheduling of ready nodes.
    TensorGraph,
    /// A bounded loop, charged per iteration.
    ControlRegion,
    /// A bounded loop with steps and a checkpoint boundary.
    TrainLoop,
    /// Ordered stages with an explicit acquire/release.
    Orchestration,
    /// A specification: a price list, never a read.
    DataSource,
    /// A designated observation point.
    Safepoint,
}

impl Zone {
    /// Every zone, in the taxonomy's order.
    pub const ALL: [Zone; 6] = [
        Zone::TensorGraph,
        Zone::ControlRegion,
        Zone::TrainLoop,
        Zone::Orchestration,
        Zone::DataSource,
        Zone::Safepoint,
    ];

    /// The zone a region kind runs in.
    pub const fn of(kind: RegionKind) -> Zone {
        match kind {
            RegionKind::TensorGraph => Zone::TensorGraph,
            RegionKind::ControlRegion => Zone::ControlRegion,
            RegionKind::TrainLoop => Zone::TrainLoop,
            RegionKind::Orchestration => Zone::Orchestration,
            RegionKind::DataSource => Zone::DataSource,
            RegionKind::Safepoint => Zone::Safepoint,
        }
    }

    /// The zone's name, as the region kinds are named.
    pub const fn as_str(self) -> &'static str {
        match self {
            Zone::TensorGraph => "tensor_graph",
            Zone::ControlRegion => "control_region",
            Zone::TrainLoop => "train_loop",
            Zone::Orchestration => "orchestration",
            Zone::DataSource => "data_source",
            Zone::Safepoint => "safepoint",
        }
    }
}

/// How an operation is dispatched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DispatchKind {
    /// `mem.*` — the allocator facade of P4-W1.
    Memory,
    /// `ctl.*` — the in-memory scheduler list.
    Scheduler,
    /// `resource.*` — the resource registry.
    Resource,
    /// Everything else — a structural dispatch through the executor.
    Structural,
}

impl DispatchKind {
    /// Every dispatch kind, in the taxonomy's order.
    pub const ALL: [DispatchKind; 4] = [
        DispatchKind::Memory,
        DispatchKind::Scheduler,
        DispatchKind::Resource,
        DispatchKind::Structural,
    ];

    /// The dispatch an operation id takes.
    pub fn of_op(op_id: &str) -> DispatchKind {
        if op_id.starts_with("mem.") {
            DispatchKind::Memory
        } else if op_id.starts_with("ctl.") {
            DispatchKind::Scheduler
        } else if op_id.starts_with("resource.") {
            DispatchKind::Resource
        } else {
            DispatchKind::Structural
        }
    }

    /// The kind's name.
    pub const fn as_str(self) -> &'static str {
        match self {
            DispatchKind::Memory => "memory",
            DispatchKind::Scheduler => "scheduler",
            DispatchKind::Resource => "resource",
            DispatchKind::Structural => "structural",
        }
    }
}

/// One entry of the in-memory scheduler list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerEntry {
    /// The operation's id.
    pub op_id: String,
    /// The region the operation belongs to.
    pub region: String,
    /// The entry's position in the list.
    pub sequence: u64,
}

/// The in-memory scheduler list.
///
/// The list is **maintained, not executed**: P4-W2 builds no scheduler
/// and runs no job. A `ctl.*` operation is recorded here, in order, with
/// the region it came from — the seam a later scheduler will consume.
#[derive(Debug, Default)]
pub struct SchedulerList {
    entries: Vec<SchedulerEntry>,
}

impl SchedulerList {
    /// An empty list.
    pub fn new() -> SchedulerList {
        SchedulerList::default()
    }

    /// Records an operation and returns its position in the list.
    pub fn enqueue(&mut self, op_id: &str, region: &str) -> u64 {
        let sequence = self.entries.len() as u64;
        self.entries.push(SchedulerEntry {
            op_id: op_id.to_owned(),
            region: region.to_owned(),
            sequence,
        });
        sequence
    }

    /// The entries, in order.
    pub fn entries(&self) -> &[SchedulerEntry] {
        &self.entries
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the list is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// What an executor may do with the run while it executes an operation.
#[derive(Debug)]
pub struct ExecControl<'a> {
    /// A flag the executor may raise to request the cancellation of the
    /// request.
    ///
    /// The request is **not** killed: the flag is observed at the next
    /// observation point — a region boundary, a loop iteration boundary
    /// or a safepoint — and the run stops there, cleanly.
    pub cancel_requested: &'a mut bool,
}

/// The runner's execution seam.
///
/// P4-W2 runs **no engine**. The default implementation records the
/// operation and returns the results it declares; a real engine will
/// plug in here later, and the runner's discipline — readiness, the
/// pre-flight reservation, cancellation, teardown — does not change.
pub trait OpExecutor {
    /// Executes one operation and returns the type ids it produced.
    fn execute(
        &mut self,
        op: &OpInstance,
        region: &str,
        control: &mut ExecControl<'_>,
    ) -> Result<Vec<u32>, Diagnostic>;
}

/// The default executor: it records the operation and returns the
/// results the operation declares. No value is computed.
#[derive(Debug, Default)]
pub struct RecordingExecutor {
    executed: Vec<String>,
}

impl RecordingExecutor {
    /// A recording executor with an empty record.
    pub fn new() -> RecordingExecutor {
        RecordingExecutor::default()
    }

    /// The operations that were executed, in order.
    pub fn executed(&self) -> &[String] {
        &self.executed
    }
}

impl OpExecutor for RecordingExecutor {
    fn execute(
        &mut self,
        op: &OpInstance,
        _region: &str,
        _control: &mut ExecControl<'_>,
    ) -> Result<Vec<u32>, Diagnostic> {
        self.executed.push(op.op_id.clone());
        Ok(op.results.clone())
    }
}

/// One step of the readiness ledger.
///
/// The ledger is the **record of the readiness rule**: an entry exists
/// only for an operation that was dispatched, and it carries the
/// reservation that was granted before the operation ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadinessStep {
    /// The region the operation belongs to.
    pub region: String,
    /// The operation's id.
    pub op_id: String,
    /// The reservation that was granted before the operation ran.
    pub reservation: ReservationId,
    /// The bytes the reservation granted.
    pub granted_bytes: u64,
    /// The operand type ids the operation ran with.
    pub operands: Vec<u32>,
    /// The type ids the operation produced.
    pub produced: Vec<u32>,
}

/// One entry of the data-source price list.
///
/// A `data_source` region is a **specification**: the runtime never
/// reads it and never reserves a byte for it. What it carries is the
/// *price* of the source — what a run would pay for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PriceEntry {
    /// The region's identifier.
    pub region: String,
    /// The declared memory price of the source, in bytes.
    pub mem_bytes: u64,
    /// The declared operation price of the source.
    pub ops: u64,
    /// The declared number of steps, when the source declares one.
    pub steps: Option<u64>,
}

/// Why a run stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum RunError {
    /// The budget refused a reservation.
    Budget(OutOfBudgetError),
    /// The request was cancelled at an observation point.
    Cancelled(Diagnostic),
    /// A structured fault.
    Fault(Diagnostic),
}

impl From<Diagnostic> for RunError {
    /// A structured fault is a run error.
    fn from(diagnostic: Diagnostic) -> RunError {
        RunError::Fault(diagnostic)
    }
}

impl RunError {
    /// The registered code the run stopped with.
    pub fn code(&self) -> &str {
        match self {
            RunError::Budget(refusal) => refusal.code,
            RunError::Cancelled(diagnostic) => diagnostic.code.as_str(),
            RunError::Fault(diagnostic) => diagnostic.code.as_str(),
        }
    }

    /// The structured diagnostic, when the run stopped with one.
    pub fn diagnostic(&self) -> Option<&Diagnostic> {
        match self {
            RunError::Budget(_) => None,
            RunError::Cancelled(diagnostic) | RunError::Fault(diagnostic) => Some(diagnostic),
        }
    }

    /// The budget refusal, when the run stopped with one.
    pub fn refusal(&self) -> Option<&OutOfBudgetError> {
        match self {
            RunError::Budget(refusal) => Some(refusal),
            _ => None,
        }
    }

    /// The reason the run stopped, as the trace records it.
    pub fn reason(&self) -> String {
        match self {
            RunError::Budget(refusal) => format!("refused: {}", refusal.message),
            RunError::Cancelled(_) => "cancelled".to_owned(),
            RunError::Fault(diagnostic) => format!("failed: {}", diagnostic.message),
        }
    }
}

/// What a run produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RunReport {
    /// The operations that were executed.
    pub operations_executed: u64,
    /// The events the run emitted.
    pub events_emitted: u64,
    /// The regions the run entered.
    pub regions_entered: u64,
    /// The reservations the run granted to its operations.
    pub reservations_granted: u64,
    /// The bytes the run released.
    pub bytes_released: u64,
    /// The peak bytes reserved at any level.
    pub peak_bytes_reserved: u64,
}

/// A charge scope: the operations of one region or of one iteration.
///
/// The scope carries the region's declared memory, the declared
/// operation budget, the budget that remains, the bytes the scope has
/// charged, and the allocations the scope holds.
#[derive(Debug, Default)]
struct ChargeScope {
    allocations: Vec<ReservationHandle>,
    op_budget: u64,
    op_budget_declared: u64,
    mem_bytes: u64,
    charged_bytes: u64,
}

/// The graph runner.
///
/// The runner owns the dispatch, the budget discipline, the
/// cancellation observation points and the event trace. It owns **no
/// thread** and starts **no scheduler**: the execution is sequential,
/// and the logical parallelism a loop's ring carries is a property of
/// the region, not of the runtime.
/// A reader that supports both reading and seeking, used for streaming
/// tensor payloads during prefetch.
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

pub struct Runner<'a, E: OpExecutor> {
    allocator: &'a mut Allocator,
    cancellation: Cancellation,
    executor: E,
    trace: Trace,
    resources: ResourceRegistry,
    scheduler: SchedulerList,
    safepoints: SafepointCounters,
    produced: BTreeSet<u32>,
    readiness: Vec<ReadinessStep>,
    dispatched: Vec<String>,
    scopes: Vec<ChargeScope>,
    operations_executed: u64,
    reservations_granted: u64,
    regions_entered: u64,
    price_list: Vec<PriceEntry>,
    steps: u64,
    /// Optional prefetch safepoint observer.
    prefetch: Option<PrefetchSafepoint>,
    /// Optional tile cache for prefetch targets.
    prefetch_cache: Option<WeightTileCache>,
    /// Optional reader for streaming tensor payloads during prefetch.
    prefetch_reader: Option<Box<dyn ReadSeek + 'a>>,
}

impl<E: OpExecutor> std::fmt::Debug for Runner<'_, E> {
    /// The runner's own state — the executor is not inspected.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runner")
            .field("events", &self.trace.len())
            .field("produced", &self.produced.len())
            .field("operations_executed", &self.operations_executed)
            .field("regions_entered", &self.regions_entered)
            .field("steps", &self.steps)
            .finish()
    }
}

impl<'a, E: OpExecutor> Runner<'a, E> {
    /// A runner over an allocator, a cancellation view and an executor.
    ///
    /// Optional prefetch components (`prefetch`, `prefetch_cache`,
    /// `prefetch_reader`) enable predictive weight prefetching at safepoint
    /// regions. When all three are `Some`, the runner will prefetch tiles
    /// for upcoming operations at each safepoint. When any is `None`,
    /// prefetch is disabled.
    pub fn new(
        allocator: &'a mut Allocator,
        cancellation: Cancellation,
        executor: E,
        prefetch: Option<PrefetchSafepoint>,
        prefetch_cache: Option<WeightTileCache>,
        prefetch_reader: Option<Box<dyn ReadSeek + 'a>>,
    ) -> Runner<'a, E> {
        Runner {
            allocator,
            cancellation,
            executor,
            trace: Trace::new(),
            resources: ResourceRegistry::new(),
            scheduler: SchedulerList::new(),
            safepoints: SafepointCounters::new(),
            produced: BTreeSet::new(),
            readiness: Vec::new(),
            dispatched: Vec::new(),
            scopes: Vec::new(),
            operations_executed: 0,
            reservations_granted: 0,
            regions_entered: 0,
            price_list: Vec::new(),
            steps: 0,
            prefetch,
            prefetch_cache,
            prefetch_reader,
        }
    }

    /// The run's event trace.
    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    /// The in-memory scheduler list.
    pub fn scheduler(&self) -> &SchedulerList {
        &self.scheduler
    }

    /// The resource registry.
    pub fn resources(&self) -> &ResourceRegistry {
        &self.resources
    }

    /// The safepoint counters.
    pub fn safepoints(&self) -> &SafepointCounters {
        &self.safepoints
    }

    /// The readiness ledger.
    pub fn readiness(&self) -> &[ReadinessStep] {
        &self.readiness
    }

    /// The operations that were dispatched, in order.
    pub fn dispatched(&self) -> &[String] {
        &self.dispatched
    }

    /// The type ids produced so far.
    pub fn produced(&self) -> &BTreeSet<u32> {
        &self.produced
    }

    /// The data-source price list.
    pub fn price_list(&self) -> &[PriceEntry] {
        &self.price_list
    }

    /// The units of work the run executed.
    pub fn operations_executed(&self) -> u64 {
        self.operations_executed
    }

    /// The training steps the run completed.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The cancellation view.
    pub fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }

    /// Runs the module's entry function.
    ///
    /// The module's externs seed the resource registry: the runtime
    /// resolves nothing that the module did not declare.
    pub fn run(&mut self, module: &Module) -> Result<RunReport, RunError> {
        for extern_ref in &module.externs {
            if let Some(kind) = ResourceKind::of_extern(extern_ref.kind) {
                self.resources.declare(kind, &extern_ref.artefact_id);
            }
        }
        let function = module
            .functions
            .iter()
            .find(|function| function.name == "entry")
            .or_else(|| module.functions.first())
            .ok_or_else(|| {
                RunError::Fault(
                    Diagnostic::new(
                        UNSATISFIABLE_OPERANDS,
                        "the module declares no function to run",
                    )
                    .with_path("module.functions".to_owned())
                    .with_hint("Build a module with an entry function.".to_owned()),
                )
            })?;
        self.run_function(function)?;
        Ok(self.report())
    }

    /// Runs one function's region tree.
    pub fn run_function(&mut self, function: &Function) -> Result<(), RunError> {
        for parameter in &function.params {
            self.produced.insert(*parameter);
        }
        let region_id = format!("fn[{}]", function.name);
        self.trace
            .push(EventKind::PhaseStart, region_id.clone(), "function entered");
        let outcome = self.run_regions(&function.regions, &region_id);
        match outcome {
            Ok(()) => {
                self.trace.push(EventKind::PhaseEnd, region_id, "completed");
                Ok(())
            }
            Err(error) => {
                self.trace.push(EventKind::PhaseEnd, region_id, error.reason());
                Err(error)
            }
        }
    }

    /// The report of the run so far.
    pub fn report(&self) -> RunReport {
        let snapshot = self.allocator.ledger().snapshot();
        RunReport {
            operations_executed: self.operations_executed,
            events_emitted: self.trace.len() as u64,
            regions_entered: self.regions_entered,
            reservations_granted: self.reservations_granted,
            bytes_released: snapshot.bytes_released,
            peak_bytes_reserved: snapshot.peak_by_level.values().copied().max().unwrap_or(0),
        }
    }

    /// Releases every allocation the runner still holds.
    ///
    /// The teardown calls it; it exists here so that an allocation can
    /// never outlive the scope that took it.
    pub fn release_outstanding(&mut self) -> u64 {
        let mut released = 0;
        while let Some(scope) = self.scopes.pop() {
            released += self.release_allocations(scope.allocations);
        }
        released
    }

    // ------------------------------------------------------------ zones

    /// Runs the region's top-level regions.
    fn run_regions(&mut self, regions: &[Region], parent: &str) -> Result<(), RunError> {
        for (index, region) in regions.iter().enumerate() {
            let region_id = format!("{parent}/{}[{index}]", region.kind.as_str());
            self.run_region(region, &region_id)?;
        }
        Ok(())
    }

    /// Runs one region in its zone.
    fn run_region(&mut self, region: &Region, region_id: &str) -> Result<(), RunError> {
        let zone = Zone::of(region.kind);
        self.regions_entered += 1;
        self.trace
            .push(EventKind::PhaseStart, region_id, format!("zone {}", zone.as_str()));

        let outcome = if zone == Zone::Safepoint {
            // A safepoint observes the cancellation itself: it is the
            // observation point.
            self.run_safepoint(region_id)
        } else {
            // The cancellation is observed at the region's boundary.
            match self.cancellation.observe(region_id) {
                Some(diagnostic) => Err(RunError::Cancelled(diagnostic)),
                None => {
                    // The region's working set is reserved before any
                    // operation of the region runs.
                    let reservation = self.reserve_region(region)?;
                    let outcome = self.run_region_body(region, region_id, zone);
                    self.release_reservation(reservation);
                    outcome
                }
            }
        };

        match outcome {
            Ok(()) => {
                self.trace.push(EventKind::PhaseEnd, region_id, "completed");
                Ok(())
            }
            Err(error) => {
                if let RunError::Cancelled(_) = error {
                    self.trace
                        .push(EventKind::Cancelled, region_id, error.reason());
                } else {
                    self.trace
                        .push(EventKind::Warning, region_id, error.reason());
                }
                self.trace.push(EventKind::PhaseEnd, region_id, error.reason());
                Err(error)
            }
        }
    }

    /// Runs a region's body in its zone.
    fn run_region_body(
        &mut self,
        region: &Region,
        region_id: &str,
        zone: Zone,
    ) -> Result<(), RunError> {
        match zone {
            Zone::TensorGraph => {
                self.run_scope(region, region_id)?;
                self.run_regions(&region.regions, region_id)?;
            }
            Zone::ControlRegion => self.run_loop(region, region_id, false)?,
            Zone::TrainLoop => self.run_loop(region, region_id, true)?,
            Zone::Orchestration => {
                // The region's own operations run in its own scope ...
                self.run_scope(region, region_id)?;
                // ... and its nested regions are its **stages**.
                self.run_stages(&region.regions, region_id)?;
            }
            Zone::DataSource => {
                self.run_data_source(region, region_id)?;
            }
            Zone::Safepoint => {
                self.run_safepoint(region_id)?;
            }
        }
        Ok(())
    }

    /// Runs the region's operations inside a charge scope.
    ///
    /// The scope carries the region's declared memory and its declared
    /// operation budget. It is closed on every path, success or
    /// failure, so a scope never outlives its region.
    fn run_scope(&mut self, region: &Region, region_id: &str) -> Result<(), RunError> {
        self.scopes.push(ChargeScope {
            allocations: Vec::new(),
            op_budget: region.budget.ops.unwrap_or(0),
            op_budget_declared: region.budget.ops.unwrap_or(0),
            mem_bytes: region.budget.mem_bytes.unwrap_or(0),
            charged_bytes: 0,
        });
        let outcome = self.run_ops(region, region_id);
        let scope = self.scopes.pop().expect("the scope was just pushed");
        self.release_allocations(scope.allocations);
        outcome
    }

    /// Runs a bounded loop.
    ///
    /// The loop is a **ring**: the body's operations are its slots and
    /// they repeat `bound` times. The bound is static and positive — the
    /// validator rejects anything else — so the loop is bounded by
    /// construction. Each iteration is charged against the region's
    /// declared operation budget, and the cancellation is observed at
    /// the iteration boundary.
    fn run_loop(
        &mut self,
        region: &Region,
        region_id: &str,
        train: bool,
    ) -> Result<(), RunError> {
        let bound = region.bound.unwrap_or(0);
        for _ in 0..bound {
            // The cancellation is observed at the iteration boundary.
            if let Some(diagnostic) = self.cancellation.observe(region_id) {
                return Err(RunError::Cancelled(diagnostic));
            }
            // The iteration is charged: its own scope, its own budget.
            self.scopes.push(ChargeScope {
                allocations: Vec::new(),
                op_budget: region.budget.ops.unwrap_or(0),
                op_budget_declared: region.budget.ops.unwrap_or(0),
                mem_bytes: region.budget.mem_bytes.unwrap_or(0),
                charged_bytes: 0,
            });
            let outcome = self
                .run_ops(region, region_id)
                .and_then(|()| self.run_regions(&region.regions, region_id));
            let scope = self.scopes.pop().expect("the scope was just pushed");
            self.release_allocations(scope.allocations);
            outcome?;
            if train {
                // The checkpoint boundary of a training step.
                self.steps += 1;
                self.trace.push(
                    EventKind::Progress,
                    region_id,
                    format!("checkpoint after step {}", self.steps),
                );
            }
        }
        Ok(())
    }

    /// Runs an orchestration region's stages.
    ///
    /// The stages are the region's operations, in order. A stage
    /// boundary is checked **before** the next stage begins: everything
    /// the previous stage acquired must have been released.
    fn run_stages(&mut self, stages: &[Region], region_id: &str) -> Result<(), RunError> {
        let mut previous: Option<String> = None;
        for (index, stage_region) in stages.iter().enumerate() {
            let stage = format!("{region_id}#stage[{index}]");
            if let Some(previous) = &previous {
                if let Err(diagnostic) = self.resources.check_stage_boundary(previous) {
                    return Err(RunError::Fault(diagnostic));
                }
            }
            self.run_region(stage_region, &stage)?;
            previous = Some(stage);
        }
        if let Some(previous) = &previous {
            if let Err(diagnostic) = self.resources.check_stage_boundary(previous) {
                return Err(RunError::Fault(diagnostic));
            }
        }
        // The orchestration region itself holds nothing when it ends.
        if let Err(diagnostic) = self.resources.check_stage_boundary(region_id) {
            return Err(RunError::Fault(diagnostic));
        }
        Ok(())
    }

    /// Records a data source's price.
    ///
    /// The source is a **specification**: nothing is read and no byte is
    /// reserved for it. The runner records what the source costs.
    fn run_data_source(&mut self, region: &Region, region_id: &str) -> Result<(), RunError> {
        let entry = PriceEntry {
            region: region_id.to_owned(),
            mem_bytes: region.budget.mem_bytes.unwrap_or(0),
            ops: region.budget.ops.unwrap_or(0),
            steps: region.bound,
        };
        self.price_list.push(entry);
        self.trace.push(
            EventKind::Progress,
            region_id,
            "data source priced; nothing was read",
        );
        Ok(())
    }

    /// Observes a safepoint.
    ///
    /// The safepoint checks the cancellation, flushes a pressure sample
    /// and flushes the metrics — in that order.
    fn run_safepoint(&mut self, region_id: &str) -> Result<(), RunError> {
        let outcome = safepoint::observe(&self.cancellation, region_id);
        self.safepoints.record(outcome);
        self.trace.push(
            EventKind::Progress,
            region_id,
            "safepoint: cancellation checked, pressure sample flushed, metrics flushed",
        );

        // Prefetch tiles for upcoming operations at the safepoint.
        // Prefetch is best-effort: failures never stop the run.
        if let (Some(prefetch), Some(cache), Some(reader)) = (
            self.prefetch.as_mut(),
            self.prefetch_cache.as_mut(),
            self.prefetch_reader.as_mut(),
        ) {
            let _ = prefetch.observe(&[], cache, reader);
        }

        if outcome.cancelled {
            let diagnostic = self
                .cancellation
                .observe(region_id)
                .expect("the safepoint observed the cancellation");
            return Err(RunError::Cancelled(diagnostic));
        }
        Ok(())
    }

    // ------------------------------------------------------- dispatching

    /// Runs the region's operations.
    ///
    /// The ready node is selected from the operations that remain: the
    /// first one whose operands have all been produced. A node whose
    /// operands can never be produced is a dead end, and the runner
    /// reports it instead of running the node.
    fn run_ops(&mut self, region: &Region, region_id: &str) -> Result<(), RunError> {
        let mut pending: Vec<usize> = (0..region.ops.len()).collect();
        while !pending.is_empty() {
            let ready = pending
                .iter()
                .copied()
                .find(|index| self.is_ready(&region.ops[*index]));
            let Some(index) = ready else {
                let stuck: Vec<&str> = pending
                    .iter()
                    .map(|index| region.ops[*index].op_id.as_str())
                    .collect();
                return Err(RunError::Fault(
                    Diagnostic::new(
                        UNSATISFIABLE_OPERANDS,
                        format!(
                            "no operation of the region `{region_id}` can become ready: {}",
                            stuck.join(", ")
                        ),
                    )
                    .with_path(region_id.to_owned())
                    .with_hint(
                        "Every operand must be produced by an operation of the region or be a parameter."
                            .to_owned(),
                    ),
                ));
            };
            pending.retain(|candidate| *candidate != index);
            let op = region.ops[index].clone();
            self.dispatch(&op, region_id)?;
        }
        Ok(())
    }

    /// Whether the operation's operands have all been produced.
    fn is_ready(&self, op: &OpInstance) -> bool {
        op.operands
            .iter()
            .all(|operand| self.produced.contains(operand))
    }

    /// Dispatches one operation.
    ///
    /// The order is fixed: the operation's **charge** is checked
    /// against the region's declared budget first, the **reservation**
    /// is taken before the operation runs, and only then is the
    /// operation dispatched. A refusal therefore always happens
    /// *before* the operation.
    fn dispatch(&mut self, op: &OpInstance, region_id: &str) -> Result<(), RunError> {
        let share = self.op_share();

        // The operation's charge is checked against the region's
        // declared budget before anything else happens.
        if self.op_budget() == 0 {
            let charged = self.scope_charged();
            return Err(RunError::Budget(OutOfBudgetError::new(
                BudgetLevel::Operation,
                BudgetPath::operation(),
                share,
                0,
                charged,
            )));
        }
        self.consume_op_budget();

        // The pre-flight reservation: the budget grants the bytes the
        // operation may use before the operation runs.
        //
        // An **allocation** operation's reservation *is* the
        // allocation: the facade charges the ledger before it hands out
        // a byte, and the scope holds the allocation until it is freed
        // or the scope ends. Every other operation's reservation is
        // released when the operation completes.
        let allocates = op.op_id == "mem.alloc";
        let (reservation, granted_bytes) = if allocates {
            let handle = self
                .allocator
                .alloc(AllocatorKind::Fallback, share, 64, &BudgetPath::operation())
                .map_err(RunError::Budget)?;
            let id = handle.id();
            let granted = handle.granted_bytes();
            if let Some(scope) = self.scopes.last_mut() {
                scope.allocations.push(handle);
            }
            (id, granted)
        } else {
            let reservation = self
                .allocator
                .ledger_mut()
                .try_reserve(&BudgetPath::operation(), share)
                .map_err(RunError::Budget)?;
            (reservation, share)
        };
        self.reservations_granted += 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.charged_bytes += granted_bytes;
        }

        // The dispatch itself.
        let produced = match DispatchKind::of_op(&op.op_id) {
            DispatchKind::Memory => self.dispatch_memory(op, region_id)?,
            DispatchKind::Scheduler => {
                self.scheduler.enqueue(&op.op_id, region_id);
                Vec::new()
            }
            DispatchKind::Resource => self.dispatch_resource(op, region_id)?,
            DispatchKind::Structural => {
                let cancel_requested = &mut self.cancellation.requested;
                let mut control = ExecControl { cancel_requested };
                self.executor.execute(op, region_id, &mut control)?
            }
        };

        // An operation's reservation is released when the operation
        // completes; an allocation's is the one the scope holds.
        if !allocates {
            self.allocator
                .ledger_mut()
                .release(reservation)
                .unwrap_or(0);
        }

        for type_id in &produced {
            self.produced.insert(*type_id);
        }
        self.operations_executed += 1;
        self.dispatched.push(op.op_id.clone());
        self.readiness.push(ReadinessStep {
            region: region_id.to_owned(),
            op_id: op.op_id.clone(),
            reservation,
            granted_bytes,
            operands: op.operands.clone(),
            produced: produced.clone(),
        });
        self.trace.push(
            EventKind::Progress,
            region_id,
            format!("dispatched {} ({} bytes reserved)", op.op_id, granted_bytes),
        );
        Ok(())
    }

    /// Dispatches a memory operation.
    ///
    /// `mem.alloc` takes the operation's share from the allocator
    /// facade; `mem.free` returns the most recent allocation of the
    /// enclosing scope. No byte is touched: the facade accounts, it
    /// does not compute.
    fn dispatch_memory(
        &mut self,
        op: &OpInstance,
        region_id: &str,
    ) -> Result<Vec<u32>, Diagnostic> {
        match op.op_id.as_str() {
            "mem.free" => {
                let released = self.release_last_allocation();
                self.trace.push(
                    EventKind::Progress,
                    region_id,
                    format!("released {released} bytes to the budget"),
                );
                Ok(Vec::new())
            }
            _ => Ok(op.results.clone()),
        }
    }

    /// Dispatches a resource operation.
    fn dispatch_resource(
        &mut self,
        op: &OpInstance,
        region_id: &str,
    ) -> Result<Vec<u32>, Diagnostic> {
        let Some(action) = ResourceAction::of_op(&op.op_id) else {
            return Ok(op.results.clone());
        };
        match action {
            ResourceAction::Acquire(kind) => {
                let handle = self.resources.acquire(kind, region_id)?;
                self.trace.push(
                    EventKind::Progress,
                    region_id,
                    format!("acquired the {} artefact `{}`", kind.as_str(), handle.id),
                );
            }
            ResourceAction::Release(kind) => {
                let handle = self.resources.release(kind, region_id)?;
                self.trace.push(
                    EventKind::Progress,
                    region_id,
                    format!("released the {} artefact `{}`", kind.as_str(), handle.id),
                );
            }
        }
        Ok(op.results.clone())
    }

    // ------------------------------------------------------------ budget

    /// Reserves the region's declared memory against the session level.
    ///
    /// A data source reserves nothing: it is a specification, not a
    /// buffer.
    fn reserve_region(&mut self, region: &Region) -> Result<Option<ReservationId>, RunError> {
        if region.kind == RegionKind::DataSource {
            return Ok(None);
        }
        let bytes = region.budget.mem_bytes.unwrap_or(0);
        let reservation = self
            .allocator
            .ledger_mut()
            .try_reserve(&BudgetPath::session(), bytes)
            .map_err(RunError::Budget)?;
        Ok(Some(reservation))
    }

    /// Releases the region's reservation.
    fn release_reservation(&mut self, reservation: Option<ReservationId>) {
        if let Some(reservation) = reservation {
            self.allocator
                .ledger_mut()
                .release(reservation)
                .unwrap_or(0);
        }
    }

    /// The operation's share of the region's declared memory.
    ///
    /// The region's declared operation budget splits the region's
    /// declared memory between its operations; the remainder stays with
    /// the region's own reservation.
    fn op_share(&self) -> u64 {
        let Some(scope) = self.scopes.last() else {
            return 0;
        };
        if scope.op_budget_declared == 0 {
            return 0;
        }
        scope.mem_bytes / scope.op_budget_declared
    }

    /// The operation budget remaining in the current scope.
    fn op_budget(&self) -> u64 {
        self.scopes
            .last()
            .map(|scope| scope.op_budget)
            .unwrap_or(0)
    }

    /// Consumes one unit of the current scope's operation budget.
    fn consume_op_budget(&mut self) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.op_budget = scope.op_budget.saturating_sub(1);
        }
    }

    /// The bytes the current scope has already charged.
    fn scope_charged(&self) -> u64 {
        self.scopes
            .last()
            .map(|scope| scope.charged_bytes)
            .unwrap_or(0)
    }

    /// Releases the allocations a scope holds.
    fn release_allocations(&mut self, allocations: Vec<ReservationHandle>) -> u64 {
        let mut released = 0;
        for mut handle in allocations {
            released += self.allocator.release(&mut handle);
        }
        released
    }

    /// Releases the most recent allocation of the current scope.
    fn release_last_allocation(&mut self) -> u64 {
        let Some(scope) = self.scopes.last_mut() else {
            return 0;
        };
        let Some(mut handle) = scope.allocations.pop() else {
            return 0;
        };
        self.allocator.release(&mut handle)
    }
}
