//! Conformance suite of the trace: region entries/exits, operation order,
//! loop iteration markers and safepoints.

use nova_ir::module::*;
use nova_ir::module::BudgetCharge;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{Module, ModuleBuilder};
use nova_types::Effect;
use nova_vm::{execute_entry, TraceEvent};

fn tensor_2x2_f32() -> IrType {
    IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    )
}

fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn sample_module() -> Module {
    let mut builder = ModuleBuilder::new().with_name("trace-sample").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let type_scalar_out = builder.push_type(IrType::tensor(Element::F32, vec![]));
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2x2, type_2x2], results: vec![type_2x2] },
        OpInstance { op_id: "reduce.sum".to_owned(), operands: vec![type_2x2], results: vec![type_scalar_out] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_scalar_out],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder.with_effects([Effect::Pure]).with_budget(4096).build()
}

#[test]
fn the_tensor_graph_trace_lists_ops_in_dependency_order() {
    let module = sample_module();
    let report = execute_entry(&module).expect("executes");

    let operation_ids: Vec<&str> = report
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Operation { op_id, .. } => Some(op_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(operation_ids, ["const.tensor", "arith.add", "reduce.sum"]);
}

#[test]
fn region_entries_and_exits_pair_up_in_order() {
    let module = sample_module();
    let report = execute_entry(&module).expect("executes");

    let events = report.trace.events();
    let entered: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TraceEvent::RegionEntered { path, kind } => Some(format!("{path}:{kind}")),
            _ => None,
        })
        .collect();
    let exited: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TraceEvent::RegionExited { path, kind } => Some(format!("{path}:{kind}")),
            _ => None,
        })
        .collect();
    assert_eq!(entered, exited);
    assert_eq!(entered.len(), 1);
}

#[test]
fn a_control_region_emits_one_iteration_marker_per_step() {
    let mut builder = ModuleBuilder::new().with_name("iters").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let body = ModuleBuilder::region(RegionKind::TensorGraph, None);
    let mut loop_region = ModuleBuilder::region(RegionKind::ControlRegion, Some(3));
    loop_region.budget = BudgetCharge::declared(4096, 64, 1, 1000);
    loop_region.regions = vec![body];

    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![loop_region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("executes");
    let iterations: Vec<u64> = report
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Iteration { iteration, .. } => Some(*iteration),
            _ => None,
        })
        .collect();
    assert_eq!(iterations, [0, 1, 2]);
}

#[test]
fn a_safepoint_marker_inside_a_loop_is_observed_per_iteration() {
    let mut builder = ModuleBuilder::new().with_name("safepoints").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let safepoint = ModuleBuilder::region(RegionKind::Safepoint, None);
    let mut body = ModuleBuilder::region(RegionKind::TensorGraph, None);
    body.regions = vec![safepoint];
    let mut loop_region = ModuleBuilder::region(RegionKind::ControlRegion, Some(2));
    loop_region.budget = BudgetCharge::declared(4096, 64, 1, 1000);
    loop_region.regions = vec![body];

    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![loop_region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("executes");
    let safepoints: Vec<u64> = report
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Safepoint { iteration, .. } => Some(*iteration),
            _ => None,
        })
        .collect();
    assert_eq!(safepoints, [0, 1]);
}

#[test]
fn two_runs_produce_identical_traces() {
    let module = sample_module();
    let first = execute_entry(&module).expect("first run");
    let second = execute_entry(&module).expect("second run");
    assert_eq!(first.trace.events(), second.trace.events());
}

#[test]
fn the_trace_paths_reflect_the_region_tree_indices() {
    let mut builder = ModuleBuilder::new().with_name("paths").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let mut graph = ModuleBuilder::region(RegionKind::TensorGraph, None);
    graph.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
    ];
    let mut source = ModuleBuilder::region(RegionKind::DataSource, None);
    source.ops = vec![];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![graph, source],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("executes");
    let entered: Vec<(&str, &str)> = report
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::RegionEntered { path, kind } => Some((path.as_str(), kind.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        entered,
        vec![("0", "tensor_graph"), ("1", "data_source")],
    );
}
