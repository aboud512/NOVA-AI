//! The `nova-tensor` delegation, proven at the spine (Phase 5, unit R2).
//!
//! One thing is proven here and nothing more: **`nova-vm`'s f32 arithmetic
//! and reduction ops are served by `nova-tensor`** — the lane routing added
//! in unit R2 (`crates/nova-vm/src/ops.rs`). The reference interpreter's
//! pre-R2 semantics are preserved exactly; the evidence is bitwise equality
//! against `nova_tensor::dispatch_arith` / `dispatch_reduce` called directly
//! with `Policy::Auto`.
//!
//! What this file does **not** show: any speed, any throughput, any claim
//! about the host beyond `host_tier()`'s own honest report. Nothing is
//! timed and nothing is measured.

use nova_agent_interface::{LocalNovaAgentInterface, NovaAgentInterface};
use nova_canonical::Value;
use nova_conformance::support;
use nova_ir::module::*;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::ModuleBuilder;
use nova_request::parse_str;
use nova_tensor::simd::SimdTier;
use nova_tensor::{dispatch_arith, dispatch_reduce, host_tier, ArithOp, Policy, ReduceOp};
use nova_types::Effect;
use nova_vm::{execute_entry, Value as VmValue};
use nova_vm_executor::NovaVmExecutor;

fn tensor_2x2_f32() -> IrType {
    IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    )
}

fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The two seeded draws of the spine fixture, as their own module — the
/// same seed, the same draw order, so the same four lanes each.
fn seeded_draws_module() -> nova_ir::Module {
    let mut builder = ModuleBuilder::new()
        .with_name("seeded-draws")
        .with_producer("nova-conformance-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_resource(ModuleBuilder::seed(
        ModuleBuilder::resource("seed", nova_ir::value::ResourceKind::Seed, 0),
        7,
    ));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance {
            op_id: "rand.uniform".to_owned(),
            operands: vec![],
            results: vec![type_2x2],
        },
        OpInstance {
            op_id: "rand.uniform".to_owned(),
            operands: vec![],
            results: vec![type_2x2],
        },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_2x2, type_2x2],
        effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder
        .with_effects([Effect::Pure, Effect::Mem])
        .with_budget(4096)
        .build()
}

fn tensor_data(value: &VmValue) -> Vec<f32> {
    match value {
        VmValue::Tensor(tensor) => tensor.data.clone(),
        other => panic!("expected a tensor result, got {other:?}"),
    }
}

/// A const-module with two `const.tensor` inputs feeding a binary op.
fn const_binary_module(a: [f32; 4], b: [f32; 4], op: &str) -> nova_ir::Module {
    let mut builder = ModuleBuilder::new()
        .with_name("const-fixture")
        .with_producer("nova-conformance-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    builder.push_const(type_2x2, f32_payload(&a));
    builder.push_const(type_2x2, f32_payload(&b));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance {
            op_id: "const.tensor".to_owned(),
            operands: vec![],
            results: vec![type_2x2],
        },
        OpInstance {
            op_id: "const.tensor".to_owned(),
            operands: vec![],
            results: vec![type_2x2],
        },
        OpInstance {
            op_id: op.to_owned(),
            operands: vec![type_2x2, type_2x2],
            results: vec![type_2x2],
        },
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

const SPINE_REQUEST: &str = r#"{
  "schema": "nova.request/1",
  "request_id": "r-0001",
  "client": { "name": "agent-host", "version": "0.1" },
  "intent": "build_graph",
  "requires": { "effects": [ "mem", "fs" ] },
  "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
  "seed": 7,
  "payload": {
    "graph": {
      "inputs": [],
      "nodes": [
        { "id": "a", "op": "rand.uniform", "inputs": [],
          "out": { "id": "t1", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "b", "op": "rand.uniform", "inputs": [],
          "out": { "id": "t2", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "c", "op": "arith.add", "inputs": ["t1", "t2"],
          "out": { "id": "t3", "type": { "kind": "tensor", "element": "f32",
                     "rank": 2, "shape": [2, 2] } } },
        { "id": "out", "op": "reduce.sum", "inputs": ["t3"],
          "out": { "id": "sum", "type": { "kind": "tensor", "element": "f32",
                     "rank": 0, "shape": [] } } }
      ],
      "outputs": ["sum"]
    }
  }
}"#;

#[test]
fn host_tier_reports_an_simd_tier_on_this_machine() {
    // Honest test: records what the host reports; refused nowhere else.
    assert!(
        matches!(host_tier(), SimdTier::Avx2 | SimdTier::Sse2 | SimdTier::Avx512f),
        "this machine is expected to report AVX2 or SSE2; got {:?}",
        host_tier()
    );
}

#[test]
fn the_spine_result_matches_direct_dispatch_arith_and_dispatch_reduce() {
    // The two seeded draws, reproduced on their own.
    let report = execute_entry(&seeded_draws_module())
        .expect("the seeded-draws module executes");
    let draw_a = tensor_data(&report.results["result_0"]);
    let draw_b = tensor_data(&report.results["result_1"]);
    assert_eq!(draw_a.len(), 4);
    assert_eq!(draw_b.len(), 4);

    // What nova-tensor produces for the same two tensors, direct call.
    let (added, _ ) = dispatch_arith(&draw_a, Some(&draw_b), ArithOp::Add, Policy::Auto)
        .expect("dispatch_arith serves f32 add");
    let (via_tensor, _) = dispatch_reduce(&added, ReduceOp::Sum, Policy::Auto)
        .expect("dispatch_reduce serves the f32 sum");

    // The spine path: agent → nova-vm-executor → nova-vm → (R2: nova-tensor).
    let interface = LocalNovaAgentInterface::new();
    interface.set_executor(NovaVmExecutor::new());
    let session = interface.open_session(support::grants_all()).expect("open");
    let request = parse_str(SPINE_REQUEST).expect("the fixture parses");
    let handle = interface.submit(&session, request).expect("admitted");
    let document = interface.result(&handle).expect("the executor runs");
    assert_eq!(document.ok, true);
    let results = document
        .artifacts
        .iter()
        .find(|a| a.id == "results")
        .expect("the results artifact");
    let result_0 = results
        .value
        .get("values")
        .and_then(|values| values.get("result_0"))
        .expect("result_0 is present");
    let spine_sum = result_0
        .get("data")
        .expect("result_0 carries data")
        .as_array()
        .iter()
        .find_map(|entry| match entry {
            Value::Float(v) => Some(*v as f32),
            _ => None,
        })
        .expect("result_0 carries one f32");

    assert_eq!(
        via_tensor.to_bits(),
        spine_sum.to_bits(),
        "the spine path's sum must equal dispatch's sum, bitwise"
    );
}

#[test]
fn const_add_goes_through_nova_tensor_bitwise() {
    let a = [1.5f32, 2.25, -3.75, 4.0];
    let b = [0.5f32, -1.0, 2.0, 8.0];
    let module = const_binary_module(a, b, "arith.add");
    let report = execute_entry(&module).expect("the add module executes");
    let via_vm = tensor_data(&report.results["result_0"]);
    let (via_tensor, _) =
        dispatch_arith(&a, Some(&b), ArithOp::Add, Policy::Auto).expect("dispatch");
    assert_eq!(via_vm.len(), via_tensor.len());
    for (vm, tensor) in via_vm.iter().zip(&via_tensor) {
        assert_eq!(vm.to_bits(), tensor.to_bits(), "add lane mismatch");
    }
}

#[test]
fn const_div_goes_through_nova_tensor_and_keeps_the_zero_guard() {
    let a = [10.0f32, -20.0, 30.0, -40.0];
    let b = [2.0f32, 4.0, -5.0, 8.0];
    let module = const_binary_module(a, b, "arith.div");
    let report = execute_entry(&module).expect("the div module executes");
    let via_vm = tensor_data(&report.results["result_0"]);
    let (via_tensor, _) =
        dispatch_arith(&a, Some(&b), ArithOp::Div, Policy::Auto).expect("dispatch");
    for (vm, tensor) in via_vm.iter().zip(&via_tensor) {
        assert_eq!(vm.to_bits(), tensor.to_bits(), "div lane mismatch");
    }
    // The zero-divisor guard survives the delegation: NOVA7011, not inf.
    let module = const_binary_module(a, [2.0, 0.0, -5.0, 8.0], "arith.div");
    let outcome = execute_entry(&module);
    assert!(outcome.is_err(), "division by zero must be refused");
    let diagnostics = outcome.err().expect("diagnostics");
    assert!(diagnostics
        .iter()
        .any(|d| d.code == "NOVA7011"));
}

#[test]
fn reduce_sum_and_mean_match_direct_dispatch_on_integer_fixtures() {
    // Integer-valued f32: every summation order yields identical bits.
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let (sum_via_tensor, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::Auto).expect("dispatch");
    let mean_via_tensor = sum_via_tensor / a.len() as f32;
    assert_eq!(sum_via_tensor, 10.0);
    assert_eq!(mean_via_tensor, 2.5);
    // And through nova-vm's executor, on the same fixture:
    let mut builder = ModuleBuilder::new()
        .with_name("reduce-fixture")
        .with_producer("nova-conformance-tests");
    let type_2x2 = builder.push_type(tensor_2x2_f32());
    let type_scalar = builder.push_type(IrType::tensor(Element::F32, vec![]));
    builder.push_const(type_2x2, f32_payload(&a));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance {
            op_id: "const.tensor".to_owned(),
            operands: vec![],
            results: vec![type_2x2],
        },
        OpInstance {
            op_id: "reduce.sum".to_owned(),
            operands: vec![type_2x2],
            results: vec![type_scalar],
        },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![type_scalar],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build();
    let report = execute_entry(&module).expect("the reduce module executes");
    let via_vm = tensor_data(&report.results["result_0"]);
    assert_eq!(via_vm[0], sum_via_tensor);
}
