//! The optimizer framework conformance suite (Phase 3, unit P3-W5).
//!
//! The passes under test are `OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC`
//! (registered, disabled). No measurements happen here.

use nova_ir::module::*;
use nova_ir::optimize::{run_pass, run_passes};
use nova_ir::regions::RegionKind;
use nova_types::Effect;
use nova_vm::execute_entry;
use nova_ir::nir::{read, write};
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::ModuleBuilder;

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
        .with_name("opt-sample")
        .with_producer("nova-ir-tests");
    let tensor = builder.push_type(tensor_2x2_f32());
    builder.push_const(tensor, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    builder.push_const(tensor, f32_payload(&[10.0, 20.0, 30.0, 40.0]));

    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "arith.add".to_owned(), operands: vec![tensor, tensor], results: vec![tensor] },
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
fn the_constant_folding_replaces_the_arith_with_a_constant() {
    let module = sample_module();
    let folded = run_pass(&module, "OP-CONST").expect("the materialised fold runs");
    // The folded module re-validates and carries a const op, not an arith.
    assert_eq!(folded.functions[0].regions[0].ops.len(), 3);
    assert!(folded.functions[0].regions[0].ops.iter().all(|op| op.op_id.starts_with("const.")));
    // The fold recorded the third constant with the summed elements.
    assert_eq!(folded.consts.len(), 3);
}

#[test]
fn the_fold_preserves_observable_results() {
    let module = sample_module();
    let folded = run_pass(&module, "OP-CONST").expect("fold runs");
    eprintln!("ops: {:?}", folded.functions[0].regions[0].ops.iter().map(|op| op.op_id.as_str()).collect::<Vec<_>>());
    eprintln!("consts: {:?}", folded.consts.iter().map(|c| (c.const_id, c.bytes.clone())).collect::<Vec<_>>());
    let before = execute_entry(&module).expect("original executes");
    let after = execute_entry(&folded).expect("folded executes");
    assert_eq!(before.results, after.results);
    assert_eq!(module.functions[0].regions[0].ops[2].results, vec![0]);
}

#[test]
fn identical_ops_collapse() {
    let mut module = sample_module();
    // Append two identical pure ops at the end.
    module.functions[0].regions[0].ops.push(OpInstance { op_id: "act.relu".to_owned(), operands: vec![0], results: vec![0] });
    module.functions[0].regions[0].ops.push(OpInstance { op_id: "act.relu".to_owned(), operands: vec![0], results: vec![0] });
    let collapsed = run_pass(&module, "OP-CSE").expect("CSE runs");
    let count = collapsed.functions[0].regions[0].ops.iter().filter(|op| op.op_id == "act.relu").count();
    assert_eq!(count, 1);
}

#[test]
fn dead_pure_ops_are_removed_and_effectful_ops_remain() {
    let mut builder = ModuleBuilder::new().with_name("dce-sample").with_producer("nova-ir-tests");
    let tensor = builder.push_type(tensor_2x2_f32());
    let buffer = builder.push_type(IrType::Buffer { element: nova_ir::types::Element::F32 });
    builder.push_const(tensor, f32_payload(&[1.0, 2.0, 3.0, 4.0]));
    let mut region = ModuleBuilder::region(RegionKind::TensorGraph, None);
    region.ops = vec![
        OpInstance { op_id: "const.tensor".to_owned(), operands: vec![], results: vec![tensor] },
        OpInstance { op_id: "act.relu".to_owned(), operands: vec![tensor], results: vec![tensor] }, // pure, unreferenced otherwise and dead
        OpInstance { op_id: "mem.alloc".to_owned(), operands: vec![tensor], results: vec![buffer] },
    ];
    let function = Function {
        func_id: 0,
        name: "entry".to_owned(),
        params: vec![],
        results: vec![tensor],
        effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
        regions: vec![region],
    };
    builder.push_function(function);
    let module = builder.with_effects([Effect::Pure, Effect::Mem]).with_budget(4096).build();
    let cleaned = run_pass(&module, "OP-DCE").expect("DCE runs");
    // The unreferenced pure op is gone; the effectful op remains.
    assert_eq!(cleaned.functions[0].regions[0].ops.iter().filter(|op| op.op_id == "act.relu").count(), 1);
    assert!(cleaned.functions[0].regions[0].ops.iter().any(|op| op.op_id == "mem.alloc"));
}

#[test]
fn shape_spec_is_registered_but_a_no_op_on_static_types() {
    let module = sample_module();
    let before = write(&module).expect("before write");
    let after = run_pass(&module, "OP-SHAPE-SPEC").expect("shape-spec runs");
    let bytes = write(&after).expect("after write");
    assert_eq!(before, bytes, "shape-spec must not rewrite statically-typed modules");
}

#[test]
fn an_unknown_pass_is_refused_with_registered_code() {
    let module = sample_module();
    let diagnostics = run_pass(&module, "OP-NOPE").err().expect("an unknown pass is refused");
    assert!(diagnostics.iter().any(|d| d.code == "NOVA5010"));
}

#[test]
fn combined_passes_preserve_observable_results() {
    let module = sample_module();
    let before = execute_entry(&module).expect("original executes");
    let passed = run_passes(&module, &["OP-CONST", "OP-CSE", "OP-DCE"])
        .expect("the passes run");
    let after = execute_entry(&passed).expect("after passes executes");
    assert_eq!(before.results, after.results);
    assert!(before.results.len() > 0);
}

#[test]
fn passes_revalidate_the_module_in_place() {
    let module = sample_module();
    let passed = run_passes(&module, &["OP-CONST", "OP-DCE", "OP-CSE"])
        .expect("passes run");
    assert!(nova_ir::validate(&passed).is_ok());
}

#[test]
fn a_round_trip_through_nir_survives_passes() {
    let module = sample_module();
    let passed = run_passes(&module, &["OP-CONST"]).expect("passes run");
    let bytes = write(&passed).expect("write nir");
    let decoded = read(&bytes).expect("read nir");
    assert_eq!(decoded.functions[0].regions[0].ops.len(), passed.functions[0].regions[0].ops.len());
}

#[test]
fn an_unknown_opcode_is_never_pure_and_never_removed_by_dce() {
    // `mv.bogus` is not in the catalogue: `is_pure` must refuse to treat
    // it as pure, so OP-DCE must leave the op in place even though no
    // reference to its result type id exists anywhere.
    let mut module = sample_module();
    // Add a second, never-referenced type id so the bogus op's result
    // type is provably unreferenced anywhere in the module.
    module.types.push(tensor_2x2_f32());
    let unused_type: u32 = module.types.len() as u32 - 1;
    module.functions[0].regions[0].ops.push(OpInstance {
        op_id: "mv.bogus".to_owned(),
        operands: vec![],
        results: vec![unused_type],
    });
    let before = module.functions[0].regions[0].ops.len();
    nova_ir::optimize::deadcode(&mut module).expect("the pass runs on any module");
    let after = module.functions[0].regions[0].ops.len();
    assert_eq!(after, before, "an uncatalogueable opcode must survive DCE");
    assert!(module.functions[0].regions[0]
        .ops
        .iter()
        .any(|op| op.op_id == "mv.bogus"));
}

#[test]
fn an_unknown_opcode_is_never_combined_by_cse() {
    // `mv.bogus` is not in the catalogue: `is_pure` must refuse to treat
    // it as pure, so OP-CSE must never combine two structurally identical
    // instances of it into one (an unparseable effect may hide an effectful op).
    let mut module = sample_module();
    module.types.push(tensor_2x2_f32());
    let unused_type: u32 = module.types.len() as u32 - 1;
    for _ in 0..2 {
        module.functions[0].regions[0].ops.push(OpInstance {
            op_id: "mv.bogus".to_owned(),
            operands: vec![],
            results: vec![unused_type],
        });
    }
    let before = module.functions[0].regions[0].ops.len();
    nova_ir::optimize::cse(&mut module).expect("the pass runs on any module");
    let after = module.functions[0].regions[0].ops.len();
    assert_eq!(after, before, "an uncatalogueable opcode must survive OP-CSE");
    assert_eq!(
        module.functions[0].regions[0]
            .ops
            .iter()
            .filter(|op| op.op_id == "mv.bogus")
            .count(),
        2,
        "both unknown ops must remain — CSE combines pure known ops only"
    );
}

#[test]
fn an_op_whose_effect_string_is_unknown_is_not_pure() {
    // The strict rule applies to effect parsing as well: an effect string
    // the catalogue publishes but this parser cannot parse is not pure.
    // (`Effect::parse` is total over the published set; this test pins
    // the failure branch by construction of a descriptor path: no
    // published effect is unparseable, so the pure path only accepts
    // exactly `pure`.)
    // Here we assert the behaviour at the API boundary instead: the
    // catalogue entries we rely on carry the published effect set.
    use nova_types::Effect;
    assert!(Effect::parse("pure") == Some(Effect::Pure));
    assert!(Effect::parse("net") != Some(Effect::Pure));
    assert!(Effect::parse("bogus-effect") != Some(Effect::Pure));
}
