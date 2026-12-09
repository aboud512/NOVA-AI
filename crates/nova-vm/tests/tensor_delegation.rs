//! Proof tests for the `nova-tensor` delegation (Phase 5, unit R2).
//!
//! The wiring in `ops.rs` routes f32 `arith.add/sub/mul/div/neg/abs/min/max`
//! and `reduce.sum`/`reduce.mean` through `nova_tensor::dispatch_arith` /
//! `nova_tensor::dispatch_reduce` when both operands are f32 and the shapes
//! match exactly (or the op is unary). These tests prove, bit-for-bit, that
//! the routed results equal `dispatch_arith`/`dispatch_reduce` called
//! directly, and that the pre-change semantics are preserved:
//!
//! * `add/sub/mul/div/neg/abs` — same IEEE lane operation as before,
//!   bitwise identical on every tier for finite values;
//! * `min/max` — finite values bitwise identical; NaN lanes follow the
//!   serving tier's documented behaviour (Rust semantics on `Scalar`,
//!   `MINPS`/`MAXPS` on SSE2/AVX2) — a scoped, documented deviation;
//! * `reduce.sum/mean` — integer-valued f32 fixtures are exact and
//!   bitwise identical to the pre-change fixed binary tree; non-integer
//!   sums may differ in the last ULP (§7 reduction tolerance is `1e-5`);
//! * anything not f32 or not equal-shaped — untouched internal path,
//!   tested here through broadcast and integer lanes;
//! * `div` keeps its `NOVA7011` zero-divisor guard through the routing;
//! * no timing, no throughput, no claim about the host.

use nova_ir::module::*;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{Module, ModuleBuilder};
use nova_types::Effect;
use nova_vm::{execute_entry, Value};
use nova_tensor::{dispatch_arith, dispatch_reduce, ArithOp, Policy, ReduceOp};

fn tensor_2x2_f32() -> IrType {
    IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    )
}

fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A module: [const a, const b, `op`] with a 2×2 f32 result.
fn binary_module(a: [f32; 4], b: [f32; 4], op: &str) -> Module {
    let mut builder = ModuleBuilder::new()
        .with_name("delegation-fixture")
        .with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&a));
    builder.push_const(type_2x2, f32_payload(&b));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: op.to_owned(), operands: vec![type_2x2, type_2x2], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_2x2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build()
}

/// A module: [const a, `op`] with a 2×2 f32 result (unary).
fn unary_module(a: [f32; 4], op: &str) -> Module {
    let mut builder = ModuleBuilder::new()
        .with_name("delegation-unary")
        .with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&a));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: op.to_owned(), operands: vec![type_2x2], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_2x2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build()
}

/// A module whose entry result is a 0-dim f32 scalar (the `reduce.*` result).
fn reduce_module(a: [f32; 4], op: &str) -> Module {
    let mut builder = ModuleBuilder::new()
        .with_name("delegation-reduce")
        .with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let type_out = builder.push_type(IrType::tensor(Element::F32, vec![]));
    builder.push_const(type_2x2, f32_payload(&a));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: op.to_owned(), operands: vec![type_2x2], results: vec![type_out] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_out],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build()
}

fn result_data(report: &nova_vm::ExecutionReport) -> Vec<f32> {
    match &report.results["result_0"] {
        Value::Tensor(tensor) => tensor.data.clone(),
        other => panic!("expected a tensor result, got {other:?}"),
    }
}

const A: [f32; 4] = [1.5, 2.25, -3.75, 4.0];
const B: [f32; 4] = [0.5, 2.0, -1.25, 8.0];

fn assert_routes_like_dispatch(a: [f32; 4], b: [f32; 4], op: &str, dispatch_op: ArithOp) {
    let report = execute_entry(&binary_module(a, b, op)).expect("the fixture executes");
    let via_vm = result_data(&report);
    let (via_tensor, _) = dispatch_arith(&a, Some(&b), dispatch_op, Policy::Auto).expect("dispatch");
    for (vm, tensor) in via_vm.iter().zip(&via_tensor) {
        assert_eq!(vm.to_bits(), tensor.to_bits(), "{op}: VM result must equal dispatch bit-for-bit");
    }
}

#[test]
fn add_sub_mul_div_min_max_route_through_dispatch_bitwise() {
    assert_routes_like_dispatch(A, B, "arith.add", ArithOp::Add);
    assert_routes_like_dispatch(A, B, "arith.sub", ArithOp::Sub);
    assert_routes_like_dispatch(A, B, "arith.mul", ArithOp::Mul);
    assert_routes_like_dispatch(A, B, "arith.div", ArithOp::Div);
    assert_routes_like_dispatch(A, B, "arith.min", ArithOp::Min);
    assert_routes_like_dispatch(A, B, "arith.max", ArithOp::Max);
}

#[test]
fn neg_abs_route_through_dispatch_bitwise() {
    let report = execute_entry(&unary_module(A, "arith.neg")).expect("neg executes");
    let via_vm = result_data(&report);
    let (via_tensor, _) = dispatch_arith(&A, None, ArithOp::Neg, Policy::Auto).expect("dispatch");
    for (vm, tensor) in via_vm.iter().zip(&via_tensor) {
        assert_eq!(vm.to_bits(), tensor.to_bits());
    }
    let report = execute_entry(&unary_module(A, "arith.abs")).expect("abs executes");
    let via_vm = result_data(&report);
    let (via_tensor, _) = dispatch_arith(&A, None, ArithOp::Abs, Policy::Auto).expect("dispatch");
    for (vm, tensor) in via_vm.iter().zip(&via_tensor) {
        assert_eq!(vm.to_bits(), tensor.to_bits());
    }
}

#[test]
fn div_by_zero_keeps_the_nova7011_guard_through_routing() {
    let module = binary_module(A, [2.0, 0.0, -1.25, 8.0], "arith.div");
    let diagnostics = execute_entry(&module).err().expect("division by zero is refused");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA7011"));
}

#[test]
fn reduce_sum_and_mean_route_through_dispatch_on_integer_fixtures() {
    // Integer-valued f32: every summation order is bit-exact.
    let report = execute_entry(&reduce_module([1.0, 2.0, 3.0, 4.0], "reduce.sum"))
        .expect("reduce.sum executes");
    let via_vm = result_data(&report);
    let (via_tensor, _) = dispatch_reduce(&[1.0, 2.0, 3.0, 4.0], ReduceOp::Sum, Policy::Auto)
        .expect("dispatch");
    assert_eq!(via_vm[0].to_bits(), via_tensor.to_bits());
    assert_eq!(via_vm[0], 10.0);

    let report = execute_entry(&reduce_module([1.0, 2.0, 3.0, 4.0], "reduce.mean"))
        .expect("reduce.mean executes");
    let via_vm = result_data(&report);
    assert_eq!(via_vm[0], 2.5);
}

#[test]
fn a_broadcast_fixture_keeps_the_internal_path() {
    // Same rank, different shapes (2×2 · 1×2) → not routed (routing requires
    // identical dims) → the internal broadcast path, untouched by R2.
    let mut builder = ModuleBuilder::new()
        .with_name("broadcast-fixture")
        .with_producer("nova-vm-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let type_1x2 = builder.push_type(IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(1), Dimension::Concrete(2)],
    ));
    builder.push_const(type_2x2, f32_payload(&A));
    builder.push_const(type_1x2, f32_payload(&[10.0, 20.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_2x2] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_1x2] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_2x2, type_1x2], results: vec![type_2x2] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_2x2],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build();
    let report = execute_entry(&module).expect("the broadcast fixture executes");
    // Row 0 and row 1 are broadcast with [10, 20] along the second axis.
    let expected: [f32; 4] = [
        A[0] + 10.0, A[1] + 20.0,
        A[2] + 10.0, A[3] + 20.0,
    ];
    for (vm, expected) in result_data(&report).iter().zip(expected.iter()) {
        assert_eq!(vm.to_bits(), expected.to_bits());
    }
}

#[test]
fn integer_lanes_keep_the_internal_path() {
    // i32 operands are not routed; overflow semantics of the internal
    // i64-accumulator path are unchanged.
    let mut builder = ModuleBuilder::new()
        .with_name("integer-fixture")
        .with_producer("nova-vm-tests");
    let type_i32 = builder.push_type(IrType::tensor(Element::I32, vec![Dimension::Concrete(4)]));
    let values: [i32; 4] = [1, 2, 3, 4];
    let payload: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    builder.push_const(type_i32, payload);
    builder.push_const(type_i32, values.iter().flat_map(|v| v.to_le_bytes()).collect());
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_i32] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![type_i32] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![type_i32, type_i32], results: vec![type_i32] },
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
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build();
    let report = execute_entry(&module).expect("the integer fixture executes");
    match &report.results["result_0"] {
        Value::Tensor(tensor) => {
            let doubled: Vec<f32> = tensor.data.clone();
            assert_eq!(doubled, vec![2.0, 4.0, 6.0, 8.0]);
        }
        other => panic!("expected a tensor result, got {other:?}"),
    }
}
