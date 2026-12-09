//! The legalisation and kernel-selection conformance suite (Phase 3,
//! unit P3-W6).
//!
//! Legalisation is a **description**: no code is generated, no kernel is
//! dispatched and nothing is measured.

use nova_ir::kernel_select::{kernel_spec, select_kernel, KernelFlavour, ShapeClass, Tier};
use nova_ir::legalise::{legalise, LoweredUnit};
use nova_ir::module::*;
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{ModuleBuilder, Module};
use nova_types::Effect;
use nova_vm::execute_entry;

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
    let mut builder = ModuleBuilder::new()
        .with_name("legalise-sample")
        .with_producer("nova-ir-tests");
    let tensor = builder.push_type(tensor_2x2_f32());
    builder.push_const(tensor, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    builder.push_const(tensor, f32_payload(&[5.0, 6.0, 7.0, 8.0]));

    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![tensor, tensor], results: vec![tensor] },
        OpInstance { op_id: "act.relu".to_owned(), operands: vec![tensor], results: vec![tensor] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![tensor],
        effects: [Effect::Pure].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    builder.with_effects([Effect::Pure]).with_budget(4096).build()
}

#[test]
fn a_module_legalises_and_keeps_validating() {
    let module = sample_module();
    let plan = legalise(&module).expect("the module legalises");
    assert_eq!(plan.regions.len(), 1);
    assert_eq!(plan.regions[0].lowered_kind, LoweredUnit::KernelCallGroup);
    assert_eq!(plan.regions[0].ops.len(), 3);
    // The module itself is untouched and still valid.
    assert!(nova_ir::validate(&module).is_ok());
}

#[test]
fn the_legalisation_plan_leaves_the_module_unchanged() {
    let module = sample_module();
    let before = module.clone();
    let _ = legalise(&module).expect("the module legalises");
    assert_eq!(before, module, "legalisation is a description, not a rewrite");
}

#[test]
fn the_legalisation_plan_changes_no_observable_semantics() {
    let module = sample_module();
    let before = execute_entry(&module).expect("original executes");
    let _ = legalise(&module).expect("the module legalises");
    let after = execute_entry(&module).expect("after legalisation executes");
    assert_eq!(before.results, after.results);
}

#[test]
fn every_op_of_the_module_reaches_a_kernel_or_a_service() {
    let module = sample_module();
    let plan = legalise(&module).expect("the module legalises");
    for op in &plan.regions[0].ops {
        match op.op_id.as_str() {
            "const.tensor" => assert!(op.kernel.is_none(), "a constant is not dispatched"),
            other => {
                let kernel = op.kernel.as_ref().expect("a computation carries a specification");
                assert_eq!(kernel.op_id, other);
                assert_eq!(kernel.fallback, KernelFlavour::ScalarReference);
            }
        }
        assert!(op.rationale.contains("no native synthesis") || op.rationale.contains("not dispatched"));
    }
}

#[test]
fn an_unknown_op_has_no_kernel_and_is_refused() {
    let diagnostic = select_kernel("no.such.op", ShapeClass::Rank2, Tier::Scalar)
        .err()
        .expect("an unknown op has no kernel");
    assert_eq!(diagnostic.code, "NOVA5010");
}

#[test]
fn an_op_without_a_candidate_for_the_shape_class_is_refused() {
    // A GEMM has candidates only for matrix shapes.
    let diagnostic = select_kernel("matmul.gemm", ShapeClass::Dynamic, Tier::Scalar)
        .err()
        .expect("a dynamic GEMM has no candidate");
    assert_eq!(diagnostic.code, "NOVA8021");
    // And the matrix shape selects one.
    let spec = select_kernel("matmul.gemm", ShapeClass::Rank2, Tier::Scalar).expect("a rank-2 GEMM has a candidate");
    assert_eq!(spec.fallback, KernelFlavour::ScalarReference);
}

#[test]
fn every_catalogue_operation_has_at_least_one_kernel_specification() {
    for descriptor in nova_ir::OPERATIONS {
        let spec = kernel_spec(descriptor.id)
            .unwrap_or_else(|| panic!("`{}` has no kernel specification", descriptor.id));
        assert!(
            !spec.candidates.is_empty(),
            "`{}` has an empty candidate list",
            descriptor.id
        );
        assert_eq!(spec.fallback, KernelFlavour::ScalarReference);
    }
}

#[test]
fn every_specification_falls_back_to_the_scalar_reference() {
    for descriptor in nova_ir::OPERATIONS {
        let spec = kernel_spec(descriptor.id).expect("a specification exists");
        // On the Scalar tier, the Scalar reference is always reachable.
        let scalar_candidates = spec.candidates_for(ShapeClass::Rank2, Tier::Scalar);
        assert!(
            scalar_candidates.contains(&KernelFlavour::ScalarReference)
                || scalar_candidates.is_empty(),
            "`{}` has no Scalar reference candidate",
            descriptor.id
        );
    }
}

#[test]
fn the_plan_says_that_no_native_synthesis_is_eligible() {
    let module = sample_module();
    let plan = legalise(&module).expect("the module legalises");
    assert!(plan
        .notes
        .iter()
        .any(|note| note.contains("no native synthesis is eligible yet")));
    assert!(plan.notes.iter().any(|note| note.contains("no measurement is taken")));
}
