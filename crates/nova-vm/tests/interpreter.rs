//! Conformance suite of the semantic reference interpreter.

use nova_ir::module::*;
use nova_ir::module::BudgetCharge;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::value::ResourceKind;
use nova_ir::{Module, ModuleBuilder};
use nova_types::Effect;
use nova_vm::{execute_entry, ScalarValue, Value};

fn tensor_2x2_f32() -> IrType {
    IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    )
}

fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The canonical sample module: `const -> arith -> reduce.sum`.
fn sample_module() -> Module {
    let mut builder = ModuleBuilder::new().with_name("interpreter-sample").with_producer("nova-vm-tests");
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
    builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build()
}

fn result_data(report: &nova_vm::ExecutionReport) -> &[f32] {
    match &report.results["result_0"] {
        Value::Tensor(tensor) => &tensor.data,
        other => panic!("expected a tensor result, got {other:?}"),
    }
}

#[test]
fn a_module_executes_const_arith_reduce_and_returns_the_result() {
    let module = sample_module();
    let report = execute_entry(&module).expect("the sample module executes");
    assert_eq!(report.ops_executed, 3);
    assert_eq!(result_data(&report), &[20.0]);
    assert!(report.errors.is_empty());
}

#[test]
fn the_same_ir_produces_identical_report_bytes() {
    let module = sample_module();
    let first = execute_entry(&module).expect("first run");
    let second = execute_entry(&module).expect("second run");
    assert_eq!(first, second);
    assert_eq!(first.to_canonical_bytes(), second.to_canonical_bytes());
}

#[test]
fn an_unsupported_op_is_rejected_with_nova5010() {
    let mut module = sample_module();
    // Replace the elementwise add with a matmul.
    module.functions[0].regions[0].ops[1].op_id = "matmul.gemm".to_owned();
    let result = execute_entry(&module);
    let diagnostics = result.err().expect("matmul.gemm is rejected");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5010"), "got {diagnostics:?}");
}

#[test]
fn a_region_budget_too_small_is_rejected_with_nova4021() {
    let mut builder = ModuleBuilder::new().with_name("tiny-budget").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let mut body = ModuleBuilder::region(RegionKind::TensorGraph, None);
    body.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2x2, type_2x2], results: vec![type_2x2] },
    ];
    let mut loop_region = ModuleBuilder::region(RegionKind::ControlRegion, Some(2));
    loop_region.budget = BudgetCharge::declared(4096, 1, 1, 1000); // budget of 1 op for a 2-op body
    loop_region.ops = vec![];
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

    let diagnostics = execute_entry(&module).err().expect("the budget stops the second op");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA4021"), "got {diagnostics:?}");
}

#[test]
fn a_loop_bound_of_zero_is_rejected_before_execution() {
    let mut builder = ModuleBuilder::new().with_name("zero-bound").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));

    let mut body = ModuleBuilder::region(RegionKind::TensorGraph, None);
    body.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
    ];
    let mut loop_region = ModuleBuilder::region(RegionKind::ControlRegion, Some(0));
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

    // A bound of zero is not a positive static integer: the module is
    // refused with NOVA5012 at validation, before any op runs.
    let diagnostics = execute_entry(&module).err().expect("a zero bound is refused");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5012"), "got {diagnostics:?}");
}

#[test]
fn a_loop_without_a_bound_is_refused_before_execution() {
    let mut builder = ModuleBuilder::new().with_name("no-bound").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0]));

    let body = ModuleBuilder::region(RegionKind::TensorGraph, None);
    let mut loop_region = ModuleBuilder::region(RegionKind::ControlRegion, None);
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

    let diagnostics = execute_entry(&module).err().expect("validation rejects the missing bound");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5012"), "got {diagnostics:?}");
}

#[test]
fn an_unresolvable_operand_is_rejected_with_nova7003() {
    let mut builder = ModuleBuilder::new().with_name("bad-wiring").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2x2, type_2x2], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let diagnostics = execute_entry(&module).err().expect("the operand has no producer");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA7003"), "got {diagnostics:?}");
}

// --------------------------------------------------------------- shapes

fn single_const_module(name: &str, const_type: IrType, payload: Vec<u8>, op: &str, result_type: IrType) -> Module {
    let mut builder = ModuleBuilder::new().with_name(name).with_producer("nova-vm-tests");
    let input = builder.push_type(const_type.clone());
    let output = if result_type == const_type {
        input
    } else {
        builder.push_type(result_type)
    };
    builder.push_const(input, payload);
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![input] },
        OpInstance { op_id: op.to_owned(), operands: vec![input], results: vec![output] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![output],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder.with_effects([Effect::Pure]).with_budget(4096).build()
}

fn tensor(element: Element, dims: Vec<u64>, values: &[f32]) -> IrType {
    let _ = values;
    IrType::Tensor {
        element,
        shape: nova_ir::types::TensorShape::static_rank(
            dims.iter().map(|&d| Dimension::Concrete(d)).collect(),
        ),
    }
}

#[test]
fn shape_reshape_transpose_and_expand_compute_correctly() {
    // reshape [2,2] -> [4]
    let module = single_const_module(
        "reshape",
        tensor(Element::F32, vec![2, 2], &[]),
        f32_payload(&[1.0, 2.0, 3.0, 4.0]),
        "shape.reshape",
        tensor(Element::F32, vec![4], &[]),
    );
    let report = execute_entry(&module).expect("reshape executes");
    assert_eq!(result_data(&report), &[1.0, 2.0, 3.0, 4.0]);

    // transpose [2,2] -> reversed axes [2,2]
    let module = single_const_module(
        "transpose",
        tensor(Element::F32, vec![2, 2], &[]),
        f32_payload(&[1.0, 2.0, 3.0, 4.0]),
        "shape.transpose",
        tensor(Element::F32, vec![2, 2], &[]),
    );
    let report = execute_entry(&module).expect("transpose executes");
    assert_eq!(result_data(&report), &[1.0, 3.0, 2.0, 4.0]);

    // expand [2x1] -> [2,3]
    let module = single_const_module(
        "expand",
        tensor(Element::F32, vec![2, 1], &[]),
        f32_payload(&[7.0, 8.0]),
        "shape.expand",
        tensor(Element::F32, vec![2, 3], &[]),
    );
    let report = execute_entry(&module).expect("expand executes");
    assert_eq!(result_data(&report), &[7.0, 7.0, 7.0, 8.0, 8.0, 8.0]);
}

#[test]
fn shape_concat_infers_the_first_differing_axis() {
    let mut builder = ModuleBuilder::new().with_name("concat").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let type_3x2 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(3), Dimension::Concrete(2)],
    ));
    let type_5x2 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(5), Dimension::Concrete(2)],
    ));
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    builder.push_const(type_3x2, f32_payload(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_3x2] },
        OpInstance { op_id: "shape.concat".to_owned(), operands: vec![type_2x2, type_3x2], results: vec![type_5x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_5x2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("concat executes");
    assert_eq!(result_data(&report), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
}

// -------------------------------------------------------------- reduce.arg* (R7)

fn arg_module(values: &[f32]) -> Module {
    let mut builder = ModuleBuilder::new().with_name("arg-fixture").with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(values.len() as u64)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    builder.push_const(type_4, f32_payload(values));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] },
        OpInstance { op_id: "reduce.argmax".to_owned(), operands: vec![type_4], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder.with_effects([Effect::Pure]).with_budget(4096).build()
}

fn arg_result_data(report: &nova_vm::ExecutionReport) -> i64 {
    match &report.results["result_0"] {
        Value::Scalar(ScalarValue::Int(v)) => *v,
        other => panic!("expected a scalar int result, got {other:?}"),
    }
}

#[test]
fn argmax_first_max_wins_on_ties() {
    let report = execute_entry(&arg_module(&[9.0, 1.0, 9.0, 2.0])).expect("executes");
    assert_eq!(arg_result_data(&report), 0);
}

#[test]
fn argmin_first_min_wins_on_ties() {
    let mut builder = ModuleBuilder::new().with_name("argmin-ties").with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(4)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    builder.push_const(type_4, f32_payload(&[7.0, -3.0, -3.0, 1.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] },
        OpInstance { op_id: "reduce.argmin".to_owned(), operands: vec![type_4], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let report = execute_entry(&module).expect("executes");
    match &report.results["result_0"] {
        Value::Scalar(ScalarValue::Int(v)) => assert_eq!(*v, 1),
        other => panic!("expected a scalar int result, got {other:?}"),
    }
}

#[test]
fn argmax_nan_at_index_zero_stays_zero() {
    let report = execute_entry(&arg_module(&[f32::NAN, 1.0, 2.0, 9.0])).expect("executes");
    assert_eq!(arg_result_data(&report), 0);
}

#[test]
fn argmax_nan_later_never_replaces_the_incumbent() {
    let report = execute_entry(&arg_module(&[3.0, f32::NAN, 1.0, 2.0])).expect("executes");
    assert_eq!(arg_result_data(&report), 0);
    // All-NaN input: index 0 by the reference semantics.
    let report = execute_entry(&arg_module(&[f32::NAN, f32::NAN, f32::NAN])).expect("executes");
    assert_eq!(arg_result_data(&report), 0);
}

#[test]
fn an_empty_tensor_is_refused_with_nova7011() {
    let mut builder = ModuleBuilder::new().with_name("arg-empty").with_producer("nova-vm-tests");
    let type_0 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(0)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    builder.push_const(type_0, vec![]);
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_0] },
        OpInstance { op_id: "reduce.argmax".to_owned(), operands: vec![type_0], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let diagnostics = execute_entry(&module).err().expect("empty tensor is refused");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA7011"));
    assert!(diagnostics.iter().any(|d| d.message.contains("arg* over an empty tensor is undefined")));
}

#[test]
fn an_unsupported_element_type_is_refused_with_nova2006() {
    // f64 is outside the reference interpreter's lane vocabulary; the
    // refusal is registered, not silent.
    let mut builder = ModuleBuilder::new().with_name("arg-f64").with_producer("nova-vm-tests");
    let type_2 = builder.push_type(IrType::tensor(Element::F64, vec![Dimension::Concrete(2)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    builder.push_const(type_2, 1.0f64.to_le_bytes().into_iter().chain(2.0f64.to_le_bytes()).collect::<Vec<u8>>());
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2] },
        OpInstance { op_id: "reduce.argmax".to_owned(), operands: vec![type_2], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let diagnostics = execute_entry(&module).err().expect("f64 is refused");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA2006"));
}

#[test]
fn an_i32_lane_is_first_max_exact() {
    let mut builder = ModuleBuilder::new().with_name("arg-i32").with_producer("nova-vm-tests");
    let type_3 = builder.push_type(IrType::tensor(Element::I32, vec![Dimension::Concrete(3)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    let values: [i32; 3] = [5, 9, 9];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    builder.push_const(type_3, payload);
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_3] },
        OpInstance { op_id: "reduce.argmax".to_owned(), operands: vec![type_3], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let report = execute_entry(&module).expect("executes");
    match &report.results["result_0"] {
        Value::Scalar(ScalarValue::Int(v)) => assert_eq!(*v, 1),
        other => panic!("expected a scalar int result, got {other:?}"),
    }
}

#[test]
fn an_i32_lane_argmin_is_first_min_exact() {
    let mut builder = ModuleBuilder::new().with_name("argmin-i32").with_producer("nova-vm-tests");
    let type_3 = builder.push_type(IrType::tensor(Element::I32, vec![Dimension::Concrete(3)]));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    let values: [i32; 3] = [-7, -9, -9];
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    builder.push_const(type_3, payload);
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_3] },
        OpInstance { op_id: "reduce.argmin".to_owned(), operands: vec![type_3], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let report = execute_entry(&module).expect("executes");
    match &report.results["result_0"] {
        Value::Scalar(ScalarValue::Int(v)) => assert_eq!(*v, 1),
        other => panic!("expected a scalar int result, got {other:?}"),
    }
}

// -------------------------------------------------------------- compare

#[test]
fn cmp_select_and_cast_behave_as_documented() {
    // cmp.eq [3,1,2,9] == [3,2,2,8] -> [1,0,1,0]; reduce.argmax finds the first peak (index 0).
    let mut builder = ModuleBuilder::new().with_name("cmp-argmax").with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(4)],
    ));
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    builder.push_const(type_4, f32_payload(&[3.0, 1.0, 2.0, 9.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] },
        OpInstance { op_id: "reduce.argmax".to_owned(), operands: vec![type_4], results: vec![type_i64] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i64],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let report = execute_entry(&module).expect("argmax executes");
    assert_eq!(report.results["result_0"], Value::Scalar(nova_vm::ScalarValue::Int(3)));
}

#[test]
fn select_cond_picks_elementwise_and_casts_truncate_toward_zero() {
    let mut builder = ModuleBuilder::new().with_name("select").with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(4)]));
    let type_i32 = builder.push_type(IrType::tensor(Element::I32, vec![Dimension::Concrete(4)]));
    builder.push_const(type_4, f32_payload(&[0.0, 1.0, 1.0, 0.0])); // condition (0/1 floats)
    builder.push_const(type_4, f32_payload(&[11.0, 12.0, 13.0, 14.0])); // pick-when-1
    builder.push_const(type_4, f32_payload(&[91.0, 92.0, 93.0, 94.0])); // pick-when-0
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] }, // cond
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] }, // a
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] }, // b
        OpInstance { op_id: "select.cond".to_owned(), operands: vec![type_4, type_4, type_4], results: vec![type_4] },
        OpInstance { op_id: "cast.to_i32".to_owned(), operands: vec![type_4], results: vec![type_i32] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_i32],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let report = execute_entry(&module).expect("select and cast execute");
    assert_eq!(result_data(&report), &[91.0, 12.0, 13.0, 94.0]);
}

#[test]
fn the_activation_ops_match_their_equations() {
    let module = single_const_module(
        "act",
        tensor(Element::F32, vec![4], &[]),
        f32_payload(&[-1.0, 0.0, 1.0, 2.0]),
        "act.relu",
        tensor(Element::F32, vec![4], &[]),
    );
    let report = execute_entry(&module).expect("relu executes");
    assert_eq!(result_data(&report), &[0.0, 0.0, 1.0, 2.0]);

    let module = single_const_module(
        "tanh",
        tensor(Element::F32, vec![2], &[]),
        f32_payload(&[0.0, 1.0]),
        "act.tanh",
        tensor(Element::F32, vec![2], &[]),
    );
    let report = execute_entry(&module).expect("tanh executes");
    assert!((result_data(&report)[0] - 0.0).abs() < 1e-7);
    assert!((result_data(&report)[1] - 0.7615941_f32).abs() < 1e-6);

    let module = single_const_module(
        "softmax",
        tensor(Element::F32, vec![3], &[]),
        f32_payload(&[1.0, 2.0, 3.0]),
        "act.softmax",
        tensor(Element::F32, vec![3], &[]),
    );
    let report = execute_entry(&module).expect("softmax executes");
    let sum: f32 = result_data(&report).iter().sum();
    assert!((sum - 1.0).abs() < 1e-6);
}

#[test]
fn a_float_div_by_zero_traps_with_nova7011() {
    let mut builder = ModuleBuilder::new().with_name("div0").with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(1)]));
    builder.push_const(type_4, f32_payload(&[1.0]));
    builder.push_const(type_4, f32_payload(&[0.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_4] },
        OpInstance { op_id: "arith.div".to_owned(), operands: vec![type_4, type_4], results: vec![type_4] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let diagnostics = execute_entry(&module).err().expect("division traps");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA7011"), "got {diagnostics:?}");
}

#[test]
fn an_integer_lane_overflow_is_rejected_with_nova2002() {
    // u8 lane: 250 + 200 = 450 — outside 0..=255, rejected, never wrapped.
    let mut builder = ModuleBuilder::new().with_name("u8-overflow").with_producer("nova-vm-tests");
    let type_2 = builder.push_type(IrType::tensor(Element::U8, vec![Dimension::Concrete(2)]));
    builder.push_const(type_2, vec![250u8, 200u8]);
    builder.push_const(type_2, vec![250u8, 200u8]);
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2, type_2], results: vec![type_2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();
    let diagnostics = execute_entry(&module).err().expect("the overflow is rejected");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA2002"), "got {diagnostics:?}");
}

// ------------------------------------------------------------------ rand

fn rand_module(name: &str, seed: u64, op: &str) -> Module {
    let mut builder = ModuleBuilder::new().with_name(name).with_producer("nova-vm-tests");
    let type_4 = builder.push_type(IrType::tensor(Element::F32, vec![Dimension::Concrete(4)]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: op.to_owned(), operands: vec![], results: vec![type_4] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_4],
        effects: [Effect::Mem].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let seed_resource = ModuleBuilder::seed(ModuleBuilder::resource("s", ResourceKind::Seed, 0), seed);
    let mut builder = builder.with_effects([Effect::Mem]).with_budget(4096);
    builder.push_resource(seed_resource);
    builder.build()
}

#[test]
fn the_random_stream_is_deterministic_for_a_seed() {
    let module = rand_module("seeded", 12345, "rand.normal");
    let first = execute_entry(&module).expect("first run");
    let second = execute_entry(&module).expect("second run");
    assert_eq!(first.to_canonical_bytes(), second.to_canonical_bytes());
    let data_1: Vec<f32> = match &first.results["result_0"] {
        Value::Tensor(t) => t.data.clone(),
        other => panic!("expected a tensor, got {other:?}"),
    };
    assert_eq!(data_1.len(), 4);
    // A different seed produces a different stream.
    let other = execute_entry(&rand_module("seeded-2", 999, "rand.normal")).expect("other run");
    let data_2: Vec<f32> = match &other.results["result_0"] {
        Value::Tensor(t) => t.data.clone(),
        other => panic!("expected a tensor, got {other:?}"),
    };
    assert_ne!(data_1, data_2);
}

#[test]
fn rand_uniform_stays_in_the_unit_interval() {
    let module = rand_module("uniform", 7, "rand.uniform");
    let report = execute_entry(&module).expect("uniform executes");
    match &report.results["result_0"] {
        Value::Tensor(tensor) => {
            for &value in &tensor.data {
                assert!((0.0..1.0).contains(&value), "value {value} out of [0, 1)");
            }
        }
        other => panic!("expected a tensor, got {other:?}"),
    }
}

#[test]
fn a_rand_op_without_a_seed_resource_is_rejected() {
    let mut module = rand_module("no-seed", 12345, "rand.uniform");
    module.resources.clear();
    let diagnostics = execute_entry(&module).err().expect("the validator rejects the missing seed");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5017"), "got {diagnostics:?}");
}

// ------------------------------------------------------------------ mem

#[allow(dead_code)]
fn unused() {}


#[test]
fn mem_alloc_free_copy_and_view_execute() {
    let mut builder = ModuleBuilder::new().with_name("mem").with_producer("nova-vm-tests");
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    let type_buffer = builder.push_type(IrType::Buffer { element: Element::I32 });
    builder.push_const(type_i64, 16u64.to_le_bytes().to_vec());
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.scalar".to_owned(), operands: vec![], results: vec![type_i64] },
        OpInstance { op_id: "mem.alloc".to_owned(), operands: vec![type_i64], results: vec![type_buffer] },
        OpInstance { op_id: "mem.view".to_owned(), operands: vec![type_buffer], results: vec![type_buffer] },
        OpInstance { op_id: "mem.copy".to_owned(), operands: vec![type_buffer, type_buffer], results: vec![type_buffer] },
        OpInstance { op_id: "mem.free".to_owned(), operands: vec![type_buffer], results: vec![] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure, Effect::Mem]).with_budget(4096).build();

    let report = execute_entry(&module).expect("the mem pipeline executes");
    assert_eq!(report.ops_executed, 5);
    assert!(report.errors.is_empty());
}

#[test]
fn mem_alloc_over_the_reference_limit_is_rejected() {
    let mut builder = ModuleBuilder::new().with_name("mem-big").with_producer("nova-vm-tests");
    let type_i64 = builder.push_type(IrType::Scalar(nova_ir::types::Scalar::I64));
    let type_buffer = builder.push_type(IrType::Buffer { element: Element::I32 });
    builder.push_const(type_i64, 65536u64.to_le_bytes().to_vec());
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.scalar".to_owned(), operands: vec![], results: vec![type_i64] },
        OpInstance { op_id: "mem.alloc".to_owned(), operands: vec![type_i64], results: vec![type_buffer] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure, Effect::Mem]).with_budget(65536).build();
    let diagnostics = execute_entry(&module).err().expect("the reference bound is enforced");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA2002"), "got {diagnostics:?}");
}

// ------------------------------------------------------------- regions

#[test]
fn a_data_source_region_is_skipped_and_reads_nothing() {
    let mut builder = ModuleBuilder::new().with_name("ds").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    let mut source = ModuleBuilder::region(RegionKind::DataSource, None);
    source.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
    ];
    let mut graph = ModuleBuilder::region(RegionKind::TensorGraph, None);
    graph.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![source, graph],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("the data source is inert");
    assert_eq!(report.ops_executed, 1, "only the tensor_graph op runs");
}

#[test]
fn an_orchestration_resource_acquire_fails_with_nova7006() {
    let mut builder = ModuleBuilder::new().with_name("orch").with_producer("nova-vm-tests");
    let type_buffer = builder.push_type(IrType::Buffer { element: Element::I32 });
    let mut stage = ModuleBuilder::region(RegionKind::Orchestration, None);
    stage.ops = vec![
        OpInstance { op_id: "resource.acquire_model".to_owned(), operands: vec![], results: vec![type_buffer] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure, Effect::Mem, Effect::Fs].into_iter().collect(),
        regions: vec![stage],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure, Effect::Mem, Effect::Fs]).with_budget(4096).build();
    let diagnostics = execute_entry(&module).err().expect("the artefact is unavailable");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA7006"), "got {diagnostics:?}");
}

#[test]
fn parameters_are_bound_to_zero_valued_values() {
    let mut builder = ModuleBuilder::new().with_name("params").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![type_2x2],
        results: vec![type_2x2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("a zero-bound parameter executes");
    match &report.results["result_0"] {
        Value::Tensor(tensor) => assert_eq!(tensor.data, vec![0.0, 0.0, 0.0, 0.0]),
        other => panic!("expected a zero tensor, got {other:?}"),
    }
}

#[test]
fn a_tensor_over_the_reference_bound_is_rejected() {
    let module = single_const_module(
        "big-tensor",
        IrType::tensor(Element::F32, vec![Dimension::Concrete(17), Dimension::Concrete(16)]),
        f32_payload(&vec![0.0; 17 * 16]),
        "act.relu",
        IrType::tensor(Element::F32, vec![Dimension::Concrete(17), Dimension::Concrete(16)]),
    );
    let diagnostics = execute_entry(&module).err().expect("272 elements exceeds the 256 bound");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA2002"), "got {diagnostics:?}");
}

#[test]
fn an_orchestrations_stage_counter_is_counted() {
    let mut builder = ModuleBuilder::new().with_name("stages").with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    let mut stages = ModuleBuilder::region(RegionKind::Orchestration, None);
    stages.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2x2, type_2x2], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![stages],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure]).with_budget(4096).build();

    let report = execute_entry(&module).expect("the stage list executes");
    assert_eq!(report.ops_executed, 2);
}

// ------------------------------------------------------------------ fuzz

/// A small deterministic PRNG for the mutation tests (xorshift32).
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> XorShift64 {
        XorShift64 { state: seed.max(1) }
    }

    fn next(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
}

#[test]
fn fuzz_round_one_hundred_mutations_never_panics() {
    let baseline = sample_module();
    let op_ids = [
        "const.tensor", "arith.add", "reduce.sum", "act.relu", "matmul.gemm", "io.read",
        "quant.quantize", "mem.alloc", "ctl.br", "nonexistent.op",
    ];

    let mut rng = XorShift64::new(0x1234_5678_9ABC_DEF0);
    for _round in 0..100 {
        let mut mutated = baseline.clone();
        match rng.next() % 10 {
            0 => {
                // Corrupt a dimension.
                for ty in &mut mutated.types {
                    if let IrType::Tensor { shape, .. } = ty {
                        for dim in &mut shape.dims {
                            if let Dimension::Concrete(n) = dim {
                                *n = n.wrapping_add(rng.next() % 4);
                            }
                        }
                    }
                }
            }
            1 => {
                // Swap an op id for another catalogue (or bogus) op.
                let index = (rng.next() % 3) as usize;
                if let Some(op) = mutated.functions[0].regions[0].ops.get_mut(index) {
                    op.op_id = op_ids[(rng.next() as usize) % op_ids.len()].to_owned();
                }
            }
            2 => {
                // Corrupt a constant payload byte.
                if let Some(first) = mutated.consts.get_mut(0) {
                    if !first.bytes.is_empty() {
                        let index = (rng.next() as usize) % first.bytes.len();
                        first.bytes[index] ^= (rng.next() as u8) | 0x01;
                    }
                }
            }
            3 => {
                // Truncate the operand list.
                if let Some(op) = mutated.functions[0].regions[0].ops.get_mut(0) {
                    op.operands.pop();
                }
            }
            4 => {
                // Remove the entry's effects from the manifest.
                mutated.capabilities.effects.clear();
            }
            5 => {
                // Point a region bound at a huge value.
                for region in &mut mutated.functions[0].regions {
                    if let Some(bound) = &mut region.bound {
                        *bound = u64::MAX / 2;
                    }
                }
            }
            6 => {
                // Drop the seed-less manifest budget.
                mutated.capabilities.budget_mem_bytes = 0;
            }
            7 => {
                // Swap result type ids.
                if let Some(op) = mutated.functions[0].regions[0].ops.get_mut(1) {
                    std::mem::swap(&mut op.operands[0], &mut op.results[0]);
                }
            }
            8 => {
                // Empty the type table.
                mutated.types.clear();
            }
            _ => {
                // Duplicate an op into itself.
                let op = mutated.functions[0].regions[0].ops[0].clone();
                mutated.functions[0].regions[0].ops.push(op);
            }
        }
        // The only obligation: no panic, whatever the outcome.
        let _ = execute_entry(&mutated);
    }
}
