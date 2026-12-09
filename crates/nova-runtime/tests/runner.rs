//! The graph runner — the execution zones, the readiness rule, the
//! pre-flight reservation and the cooperative cancellation
//! (Phase 4, unit P4-W2).
//!
//! The tests verify the **structure** of the execution: which
//! operations ran, in which order, under which reservation, and what the
//! run refused. No value is computed anywhere — P4-W2 runs no engine,
//! and a test that expected a value would be testing a unit that does
//! not exist.

use nova_budget::{BudgetLevel, ResourceEnvelope};
use nova_errors::Diagnostic;
use nova_ir::module::{BudgetCharge, ExternKind, Function, OpInstance, Region};
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{ModuleBuilder, RegionKind};
use nova_runtime::allocator::Allocator;
use nova_runtime::cancel::Cancellation;
use nova_runtime::runner::{
    DispatchKind, ExecControl, OpExecutor, RecordingExecutor, Runner, Zone,
};
use nova_runtime::trace::EventKind;
use nova_session::CancellationToken;
use nova_types::Effect;

const MIB: u64 = 1024 * 1024;

fn envelope(limits: &[(BudgetLevel, u64)]) -> ResourceEnvelope {
    let mut envelope = ResourceEnvelope::new();
    for (level, bytes) in limits {
        envelope = envelope.with_limit(*level, *bytes);
    }
    envelope
}

fn cancellation() -> Cancellation {
    Cancellation::new(CancellationToken::new(), "request-1")
}

/// A region with a declared memory and operation budget.
fn region(kind: RegionKind, bound: Option<u64>, mem_bytes: u64, ops: u64) -> Region {
    let mut region = ModuleBuilder::region(kind, bound);
    region.budget = BudgetCharge::declared(mem_bytes, ops, 0, 0);
    region
}

fn op(op_id: &str, operands: &[u32], results: &[u32]) -> OpInstance {
    OpInstance {
        op_id: op_id.to_owned(),
        operands: operands.to_vec(),
        results: results.to_vec(),
    }
}

/// A `const → arith → reduce` graph: three distinct tensor types, so
/// every node's operand is produced by the node before it.
fn chain_module() -> (nova_ir::Module, [u32; 3]) {
    let mut builder = ModuleBuilder::new()
        .with_name("chain-test")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    ));
    let t1 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(4), Dimension::Concrete(4)],
    ));
    let t2 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut graph = region(RegionKind::TensorGraph, None, 3072, 3);
    graph.ops = vec![
        op("const.tensor", &[], &[t0]),
        op("arith.add", &[t0, t0], &[t1]),
        op("reduce.sum", &[t1], &[t2]),
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![graph],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();
    (module, [t0, t1, t2])
}

/// An executor that requests the cancellation once it has run
/// `cancel_after` operations.
struct CancellingExecutor {
    executed: Vec<String>,
    cancel_after: usize,
}

impl OpExecutor for CancellingExecutor {
    fn execute(
        &mut self,
        op: &OpInstance,
        _region: &str,
        control: &mut ExecControl<'_>,
    ) -> Result<Vec<u32>, Diagnostic> {
        self.executed.push(op.op_id.clone());
        if self.executed.len() >= self.cancel_after {
            *control.cancel_requested = true;
        }
        Ok(op.results.clone())
    }
}

#[test]
fn a_graph_of_const_arith_and_reduce_executes_in_order() {
    let (module, [t0, t1, t2]) = chain_module();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let report = runner.run(&module).expect("the graph runs");

    // The structure: const, then arith, then reduce — in that order.
    assert_eq!(
        runner.dispatched(),
        ["const.tensor", "arith.add", "reduce.sum"]
    );
    assert_eq!(report.operations_executed, 3);
    // Every node produced what it declares.
    assert!(runner.produced().contains(&t0));
    assert!(runner.produced().contains(&t1));
    assert!(runner.produced().contains(&t2));
    // The run is deterministic: the same module runs the same way.
    let mut second = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut again = Runner::new(&mut second, cancellation(), RecordingExecutor::new(), None, None, None);
    again.run(&module).expect("the graph runs again");
    assert_eq!(again.dispatched(), runner.dispatched());
}

#[test]
fn a_node_becomes_ready_only_when_its_operands_are_produced_and_its_reservation_is_granted() {
    let (module, _) = chain_module();
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    {
        let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
        runner.run(&module).expect("the graph runs");

        // Every dispatched node carries the reservation that was granted
        // before it ran.
        let readiness = runner.readiness();
        assert_eq!(readiness.len(), 3);
        for step in readiness {
            assert!(
                step.granted_bytes > 0,
                "a node runs only against a granted reservation"
            );
            assert!(step.produced.len() <= 1, "each node produced its result");
        }
        // Every node's operand was produced before the node ran: the
        // second node's operand is the first node's result.
        assert!(
            readiness[1].operands.contains(&readiness[0].produced[0]),
            "the second node's operand is the first node's result"
        );
        assert_eq!(readiness[2].operands, readiness[1].produced);
    }
    // The accountant granted one reservation per node, on top of the
    // region's own reservation.
    let snapshot = allocator.ledger().snapshot();
    assert_eq!(snapshot.reservations_granted, 4);
}

#[test]
fn a_node_whose_operands_can_never_be_produced_is_never_dispatched() {
    let mut builder = ModuleBuilder::new()
        .with_name("dead-end")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut graph = region(RegionKind::TensorGraph, None, 1024, 1);
    // The operand `t0` is produced by nothing.
    graph.ops = vec![op("reduce.sum", &[t0], &[t0])];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![graph],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the dead end is reported");

    assert_eq!(error.code(), "NOVA5012");
    assert!(runner.dispatched().is_empty(), "the node never ran");
    assert!(runner.readiness().is_empty(), "no reservation was granted");
}

#[test]
fn a_cancellation_at_a_loop_iteration_stops_the_run_cleanly() {
    let mut builder = ModuleBuilder::new()
        .with_name("loop-test")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut body = region(RegionKind::ControlRegion, Some(4), 4096, 1);
    body.ops = vec![op("const.tensor", &[], &[t0])];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![body],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let executor = CancellingExecutor {
        executed: Vec::new(),
        cancel_after: 1,
    };
    let mut runner = Runner::new(&mut allocator, cancellation(), executor, None, None, None);
    let error = runner.run(&module).err().expect("the run is cancelled");

    // The cancellation carries its own registered code.
    assert_eq!(error.code(), "NOVA7009");
    // It took effect at the iteration boundary: the first iteration's
    // operation ran, the second iteration never began.
    assert_eq!(runner.dispatched().len(), 1);
    // The phase ended with the reason.
    let ended = runner.trace().of_kind(EventKind::PhaseEnd);
    assert!(
        ended.iter()
            .any(|event| event.detail.contains("cancelled")),
        "the phase_end carries the reason"
    );
    // The cancellation is visible as an event, never silent.
    assert_eq!(runner.trace().of_kind(EventKind::Cancelled).len(), 1);
}

#[test]
fn a_budget_charge_beyond_the_regions_budget_refuses_before_the_operation() {
    let mut builder = ModuleBuilder::new()
        .with_name("overrun-test")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut graph = region(RegionKind::TensorGraph, None, 2048, 1);
    // Two operations, but the region declares an operation budget of
    // one.
    graph.ops = vec![op("const.tensor", &[], &[t0]), op("const.tensor", &[], &[t0])];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![graph],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the run is refused");

    // The refusal is the accountant's own, with the code of the level
    // that refused.
    let refusal = error.refusal().expect("a budget refusal");
    assert_eq!(refusal.code, "NOVA4021");
    assert_eq!(refusal.failed_level, BudgetLevel::Operation);
    // The refusal happened **before** the second operation: only one
    // operation ran.
    assert_eq!(runner.dispatched().len(), 1);
}

#[test]
fn a_region_that_does_not_fit_the_session_budget_is_refused_with_nova4001() {
    let (mut module, _) = chain_module();
    module.functions[0].regions[0].budget.mem_bytes = Some(8 * MIB);

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the run is refused");

    let refusal = error.refusal().expect("a budget refusal");
    assert_eq!(refusal.code, "NOVA4001");
    assert_eq!(refusal.failed_level, BudgetLevel::Session);
    assert!(runner.dispatched().is_empty(), "nothing ran");
}

#[test]
fn an_operation_whose_charge_does_not_fit_the_operation_budget_is_refused() {
    let (module, _) = chain_module();
    // The region's declared memory is 3072 over three operations; the
    // operation level allows only 512 bytes.
    let mut allocator = Allocator::new(&envelope(&[
        (BudgetLevel::Session, 16 * MIB),
        (BudgetLevel::Operation, 512),
    ]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the run is refused");

    let refusal = error.refusal().expect("a budget refusal");
    assert_eq!(refusal.code, "NOVA4021");
    assert_eq!(refusal.failed_level, BudgetLevel::Operation);
    assert!(runner.dispatched().is_empty(), "nothing ran");
}

#[test]
fn the_resources_of_an_orchestration_stage_are_released_at_the_stage_end() {
    let mut builder = ModuleBuilder::new()
        .with_name("orchestration-test")
        .with_producer("nova-runtime-tests");
    builder.push_extern(ModuleBuilder::artefact(
        "m://models/tiny",
        ExternKind::Model,
        "sha256:abc",
        "1.0.0",
        4096,
    ));
    let model = builder.push_type(IrType::Model);
    let mut stages = region(RegionKind::Orchestration, None, 4096, 0);
    // A stage is a nested region: it acquires, dispatches and releases.
    let mut stage = region(RegionKind::TensorGraph, None, 4096, 2);
    stage.ops = vec![
        op("resource.acquire_model", &[], &[model]),
        op("resource.release_model", &[model], &[]),
    ];
    stages.regions = vec![stage];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![model],
        effects: [Effect::Fs].into_iter().collect(),
        regions: vec![stages],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Fs])
        .with_budget(MIB)
        .build();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    runner.run(&module).expect("the stages run");

    // The stage acquired and released; nothing is held.
    assert_eq!(runner.resources().held(), 0);
    assert_eq!(runner.dispatched().len(), 2);
}

#[test]
fn a_stage_that_holds_a_resource_at_its_boundary_is_reported_as_a_leak() {
    let mut builder = ModuleBuilder::new()
        .with_name("leak-test")
        .with_producer("nova-runtime-tests");
    builder.push_extern(ModuleBuilder::artefact(
        "m://models/tiny",
        ExternKind::Model,
        "sha256:abc",
        "1.0.0",
        4096,
    ));
    let model = builder.push_type(IrType::Model);
    let mut stages = region(RegionKind::Orchestration, None, 4096, 0);
    // The stage acquires and never releases.
    let mut stage = region(RegionKind::TensorGraph, None, 4096, 1);
    stage.ops = vec![op("resource.acquire_model", &[], &[model])];
    stages.regions = vec![stage];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![model],
        effects: [Effect::Fs].into_iter().collect(),
        regions: vec![stages],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Fs])
        .with_budget(MIB)
        .build();

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the leak is reported");

    assert_eq!(error.code(), "NOVA4024");
    assert_eq!(runner.resources().held(), 1);
}

#[test]
fn a_failed_acquire_is_a_structured_refusal() {
    let mut builder = ModuleBuilder::new()
        .with_name("unresolved-test")
        .with_producer("nova-runtime-tests");
    let model = builder.push_type(IrType::Model);
    let mut stages = region(RegionKind::Orchestration, None, 4096, 0);
    // The module declares no model artefact: the acquire resolves
    // nothing.
    let mut stage = region(RegionKind::TensorGraph, None, 4096, 1);
    stage.ops = vec![op("resource.acquire_model", &[], &[model])];
    stages.regions = vec![stage];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![model],
        effects: [Effect::Fs].into_iter().collect(),
        regions: vec![stages],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Fs])
        .with_budget(MIB)
        .build();

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    let error = runner.run(&module).err().expect("the acquire is refused");

    assert_eq!(error.code(), "NOVA5024");
    assert_eq!(runner.resources().held(), 0);
}

#[test]
fn a_safepoint_region_is_observed() {
    let mut builder = ModuleBuilder::new()
        .with_name("safepoint-test")
        .with_producer("nova-runtime-tests");
    let marker = region(RegionKind::Safepoint, None, 0, 0);
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: Vec::new(),
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![marker],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    runner.run(&module).expect("the safepoint is observed");

    // The safepoint checked the cancellation, flushed a pressure sample
    // and flushed the metrics.
    assert_eq!(runner.safepoints().observed, 1);
    assert_eq!(runner.safepoints().pressure_samples_flushed, 1);
    assert_eq!(runner.safepoints().metrics_flushed, 1);
    assert_eq!(runner.safepoints().cancellations_observed, 0);
}

#[test]
fn a_data_source_is_priced_and_never_read() {
    let mut builder = ModuleBuilder::new()
        .with_name("data-source-test")
        .with_producer("nova-runtime-tests");
    let source = region(RegionKind::DataSource, None, 4096, 2);
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: Vec::new(),
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![source],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let (report, peak, ops, dispatched_empty) = {
        let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
        let report = runner.run(&module).expect("the source is priced");
        let peak = runner.price_list()[0].mem_bytes;
        let ops = runner.price_list()[0].ops;
        let dispatched_empty = runner.dispatched().is_empty();
        (report, peak, ops, dispatched_empty)
    };
    assert_eq!(peak, 4096);
    assert_eq!(ops, 2);
    assert!(dispatched_empty);
    assert_eq!(report.peak_bytes_reserved, 0);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
}

#[test]
fn the_dispatch_routes_each_operation_to_its_owner() {
    let mut builder = ModuleBuilder::new()
        .with_name("dispatch-test")
        .with_producer("nova-runtime-tests");
    let buffer = builder.push_type(IrType::Buffer {
        element: Element::U8,
    });
    let mut graph = region(RegionKind::TensorGraph, None, 2048, 3);
    graph.ops = vec![
        op("mem.alloc", &[], &[buffer]),
        op("ctl.yield", &[], &[]),
        op("mem.free", &[buffer], &[]),
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![buffer],
        effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
        regions: vec![graph],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure, Effect::Mem])
        .with_budget(MIB)
        .build();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let (scheduler_len, first_op_id) = {
        let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
        runner.run(&module).expect("the graph runs");
        (runner.scheduler().len(), runner.scheduler().entries()[0].op_id.clone())
    };
    assert_eq!(scheduler_len, 1);
    assert_eq!(first_op_id, "ctl.yield");
    // The structural operations went through the executor.
    assert_eq!(
        DispatchKind::of_op("mem.alloc"),
        DispatchKind::Memory
    );
    assert_eq!(
        DispatchKind::of_op("ctl.yield"),
        DispatchKind::Scheduler
    );
    assert_eq!(
        DispatchKind::of_op("resource.acquire_model"),
        DispatchKind::Resource
    );
    assert_eq!(
        DispatchKind::of_op("reduce.sum"),
        DispatchKind::Structural
    );
}

#[test]
fn a_training_loop_counts_its_steps_and_marks_its_checkpoints() {
    let mut builder = ModuleBuilder::new()
        .with_name("train-test")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut steps = region(RegionKind::TrainLoop, Some(3), 3072, 1);
    steps.ops = vec![op("const.tensor", &[], &[t0])];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![steps],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build();
    nova_ir::validate(&module).expect("the module is valid");

    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    runner.run(&module).expect("the loop runs");

    assert_eq!(runner.steps(), 3);
    // The ring ran three times: the body was dispatched three times.
    assert_eq!(runner.dispatched().len(), 3);
    let checkpoints = runner
        .trace()
        .of_kind(EventKind::Progress)
        .iter()
        .filter(|event| event.detail.contains("checkpoint"))
        .count();
    assert_eq!(checkpoints, 3);
}

#[test]
fn every_zone_has_a_discipline_and_the_dispatch_is_structural() {
    // Every region kind maps to a zone.
    assert_eq!(Zone::ALL.len(), 6);
    assert_eq!(
        Zone::of(RegionKind::TensorGraph),
        Zone::TensorGraph
    );
    assert_eq!(Zone::of(RegionKind::ControlRegion), Zone::ControlRegion);
    assert_eq!(Zone::of(RegionKind::TrainLoop), Zone::TrainLoop);
    assert_eq!(Zone::of(RegionKind::Orchestration), Zone::Orchestration);
    assert_eq!(Zone::of(RegionKind::DataSource), Zone::DataSource);
    assert_eq!(Zone::of(RegionKind::Safepoint), Zone::Safepoint);

    // The run needs no engine: the recording executor is enough.
    let (module, _) = chain_module();
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let mut runner = Runner::new(&mut allocator, cancellation(), RecordingExecutor::new(), None, None, None);
    assert!(runner.run(&module).is_ok());
}

#[test]
fn the_runner_starts_no_thread_and_spawns_no_scheduler() {
    // The crate's sources are scanned for the things this unit must not
    // do: no thread, no async runtime, no work-stealing pool.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut checked = 0usize;
    for entry in std::fs::read_dir(&root).expect("the sources are readable") {
        let path = entry.expect("the directory entry is readable").path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("the source is readable");
        checked += 1;
        for forbidden in [
            "thread::spawn",
            "std::thread",
            "tokio",
            "rayon",
            "crossbeam",
            "async fn",
            ".await",
            "unimplemented!",
            "todo!",
        ] {
            assert!(
                !text.contains(forbidden),
                "{} must not contain `{forbidden}`",
                path.display()
            );
        }
    }
    assert!(checked >= 14, "every source file is checked");
}
