//! Phase 2 exit-criteria evidence, end to end (`ROADMAP.md` Phase 2).
//!
//! One synthetic module, built in memory, carries
//! `const -> arith -> reduce` plus complete provenance records; it is
//! written to `.nir` bytes, read back, validated, and executed —
//! twice — with identical, byte-stable results. Nothing here writes a
//! file, claims a performance figure or depends on anything but the
//! published contracts.

use nova_ir::module::*;
use nova_ir::nir::{check, read, write};
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{Module, ModuleBuilder};
use nova_ir::validate;
use nova_types::Effect;
use nova_vm::{execute_entry, Value};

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
        .with_name("phase2-roundtrip")
        .with_producer("nova-conformance-tests")
        .with_request_id("r-p2-0001");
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
    let mut module = builder
        .with_effects([Effect::Pure])
        .with_budget(4096)
        .build();
    module.debug = Some(DebugInfo {
        notes: vec!["phase 2 round-trip sample".to_owned()],
        provenance: vec![
            OpProvenance { func_id: 0, op_index: 0, request_id: "r-p2-0001".to_owned(), request_path: "tensor_graph.ops[0]".to_owned(), intent: "execute".to_owned() },
            OpProvenance { func_id: 0, op_index: 1, request_id: "r-p2-0001".to_owned(), request_path: "tensor_graph.ops[1]".to_owned(), intent: "execute".to_owned() },
            OpProvenance { func_id: 0, op_index: 2, request_id: "r-p2-0001".to_owned(), request_path: "tensor_graph.ops[2]".to_owned(), intent: "execute".to_owned() },
        ],
    });
    module
}

#[test]
fn build_write_read_validate_execute_is_byte_stable() {
    // 1. Build the module and write it to `.nir` bytes (an in-memory
    //    value; no file is created anywhere in this test).
    let module = sample_module();
    assert!(validate(&module).is_ok(), "the sample module validates before execution");
    let bytes = write(&module).expect("the module writes");

    // 2. Read it back and validate the decoded module.
    assert_eq!(check(&bytes), Ok(()));
    let decoded = read(&bytes).expect("the container decodes");
    assert!(validate(&decoded).is_ok(), "the decoded module validates");
    // Provenance and notes survive the round-trip exactly.
    assert_eq!(decoded.debug, module.debug);

    // 3. Execute the decoded module twice; the reports are byte-identical.
    let first = execute_entry(&decoded).expect("first execution");
    let second = execute_entry(&decoded).expect("second execution");
    assert_eq!(first, second);
    assert_eq!(first.to_canonical_bytes(), second.to_canonical_bytes());

    // 4. The result is the documented one: sum(1+1, 2+2, 3+3, 4+4) = 20.
    match &first.results["result_0"] {
        Value::Tensor(tensor) => assert_eq!(tensor.data, vec![20.0]),
        other => panic!("expected the reduced tensor, got {other:?}"),
    }

    // 5. The direct execution of the builder-produced module agrees
    //    byte-for-byte with the decoded one.
    let direct = execute_entry(&module).expect("direct execution");
    assert_eq!(direct.to_canonical_bytes(), first.to_canonical_bytes());
}
