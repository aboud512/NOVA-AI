//! Teardown and the final accounting (Phase 4, unit P4-W2).
//!
//! Teardown is **total**: every reservation the runtime holds is
//! released, the accountant ends empty, and the report says what the
//! run cost. The report reuses `nova-session`'s `AccountingReport` and
//! adds the runtime's own facts.

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_ir::module::{BudgetCharge, Function, OpInstance};
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{ModuleBuilder, RegionKind};
use nova_runtime::allocator::{Allocator, AllocatorKind};
use nova_runtime::cancel::Cancellation;
use nova_runtime::runner::{RecordingExecutor, Runner};
use nova_runtime::teardown::{self, RunSummary, TeardownReport};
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

fn session_path() -> BudgetPath {
    BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
}

/// A module with one tensor graph and one operation.
fn graph_module() -> nova_ir::Module {
    let mut builder = ModuleBuilder::new()
        .with_name("teardown-test")
        .with_producer("nova-runtime-tests");
    let t0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(2)]));
    let mut graph = ModuleBuilder::region(RegionKind::TensorGraph, None);
    graph.budget = BudgetCharge::declared(1024, 1, 0, 0);
    graph.ops = vec![OpInstance {
        op_id: "const.tensor".to_owned(),
        operands: Vec::new(),
        results: vec![t0],
    }];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: Vec::new(),
        results: vec![t0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![graph],
    };
    builder.push_function(function);
    builder
        .with_effects([Effect::Pure])
        .with_budget(MIB)
        .build()
}

/// Runs the module and returns the summary the teardown reports.
fn run_module(allocator: &mut Allocator) -> (RunSummary, u64) {
    let module = graph_module();
    let mut runner = Runner::new(
        allocator,
        Cancellation::new(CancellationToken::new(), "request-1"),
        RecordingExecutor::new(),
        None, None, None,
    );
    let report = runner.run(&module).expect("the module runs");
    let summary = RunSummary {
        operations_executed: report.operations_executed,
        events_emitted: report.events_emitted,
        requests_completed: 1,
        requests_failed: 0,
        requests_cancelled: 0,
    };
    (summary, report.operations_executed)
}

#[test]
fn the_teardown_leaves_the_ledger_empty() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let (summary, _) = run_module(&mut allocator);

    let report = teardown::teardown(&mut allocator, summary);

    assert!(report.ledger_empty(), "the accountant ends empty");
    assert!(report.residuals.is_empty());
    assert_eq!(report.bytes_reserved(), 0);
    assert_eq!(allocator.outstanding_reservations(), 0);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Operation), 0);
}

#[test]
fn the_report_carries_the_accounting_the_runtime_owes() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let (summary, executed) = run_module(&mut allocator);

    let report: TeardownReport = teardown::teardown(&mut allocator, summary);

    // The bytes: nothing reserved, the peak recorded, the releases
    // counted.
    assert_eq!(report.bytes_reserved(), 0);
    assert!(report.peak_bytes_reserved() > 0, "the peak is recorded");
    assert!(report.bytes_released() >= report.peak_bytes_reserved());
    // The units of work and the events.
    assert_eq!(report.operations_executed(), executed);
    assert_eq!(report.operations_executed(), 1);
    assert_eq!(report.events_emitted(), summary.events_emitted);
    assert!(report.events_emitted() > 0);
    // The allocations the runtime made.
    assert_eq!(report.allocation_count(), allocator.metrics().allocations());
    // No measurement: the report accounts for no elapsed time.
    assert_eq!(report.wall_clock_ms(), 0);
    // The session model's own report is the one that is reused.
    assert_eq!(report.accounting.operations_executed, executed);
    assert_eq!(report.accounting.requests_completed, 1);
}

#[test]
fn the_teardown_releases_every_reservation_the_runtime_holds() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    // A reservation the runtime still holds at the teardown.
    let handle = allocator
        .alloc(AllocatorKind::Fallback, 4096, 64, &session_path())
        .expect("the request fits");
    assert_eq!(allocator.outstanding_reservations(), 1);

    let report = teardown::teardown(&mut allocator, RunSummary::default());

    assert!(report.ledger_empty());
    assert_eq!(allocator.outstanding_reservations(), 0);
    assert_eq!(allocator.ledger().reserved_at(BudgetLevel::Session), 0);
    assert!(report.bytes_released() >= 4096);
    // The allocation was counted.
    assert_eq!(report.allocation_count(), 1);
    // The handle is spent: releasing it again releases nothing.
    let mut handle = handle;
    assert_eq!(allocator.release(&mut handle), 0);
}

#[test]
fn a_reservation_the_teardown_cannot_release_is_reported_as_a_residual() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    // A reservation taken directly on the accountant: the allocator does
    // not hold it, so the teardown cannot release it.
    allocator
        .ledger_mut()
        .try_reserve(&session_path(), 2048)
        .expect("the request fits");

    let report = teardown::teardown(&mut allocator, RunSummary::default());

    assert!(!report.ledger_empty(), "the residual is visible");
    assert!(
        report
            .residuals
            .iter()
            .any(|residual| residual.contains("session")),
        "the residual names the level that still holds bytes: {:?}",
        report.residuals
    );
    // The reservation is charged at every level of its path; the
    // outstanding bytes are the highest charge, not their sum.
    assert_eq!(report.bytes_reserved(), 2048);
}

#[test]
fn a_cancelled_run_also_tears_down_cleanly() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 16 * MIB)]));
    let module = graph_module();
    let mut token = CancellationToken::new();
    token.cancel_request("request-1");
    {
        let mut runner = Runner::new(
            &mut allocator,
            Cancellation::new(token, "request-1"),
            RecordingExecutor::new(),
            None, None, None,
        );
        let error = runner.run(&module).err().expect("the run is cancelled");
        assert_eq!(error.code(), "NOVA7009");
    }

    let report = teardown::teardown(
        &mut allocator,
        RunSummary {
            operations_executed: 0,
            events_emitted: 4,
            requests_completed: 0,
            requests_failed: 0,
            requests_cancelled: 1,
        },
    );

    assert!(report.ledger_empty());
    assert_eq!(report.bytes_reserved(), 0);
    assert_eq!(report.accounting.requests_cancelled, 1);
}

#[test]
fn a_refused_run_also_tears_down_cleanly() {
    let mut allocator = Allocator::new(&envelope(&[(BudgetLevel::Session, 1024)]));
    let module = graph_module();
    {
        let mut runner = Runner::new(
            &mut allocator,
            Cancellation::new(CancellationToken::new(), "request-1"),
            RecordingExecutor::new(),
            None, None, None,
        );
        let error = runner.run(&module).err().expect("the run is refused");
        assert_eq!(error.code(), "NOVA4001");
    }

    let report = teardown::teardown(
        &mut allocator,
        RunSummary {
            operations_executed: 0,
            events_emitted: 2,
            requests_completed: 0,
            requests_failed: 1,
            requests_cancelled: 0,
        },
    );

    assert!(report.ledger_empty());
    assert_eq!(report.bytes_reserved(), 0);
    assert_eq!(report.accounting.requests_failed, 1);
}
