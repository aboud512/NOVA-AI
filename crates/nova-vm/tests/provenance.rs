//! P-W5-A — the provenance surface in the module's DEBUG section.
//!
//! Provenance is advisory and never semantic: it may ride the container
//! round-trip byte-for-byte, it may be attached to the trace on demand,
//! and it may change nothing — not validation, not execution, not an
//! error code, not a canonical byte.

use nova_ir::module::*;
use nova_ir::nir::{check, read, write};
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::{Module, ModuleBuilder};
use nova_types::Effect;
use nova_vm::{execute_entry, execute_entry_with_options, ExecutionOptions, TraceEvent};

fn tensor_2x2_f32() -> IrType {
    IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    )
}

fn f32_payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn provenance_records() -> Vec<OpProvenance> {
    vec![
        OpProvenance {
            func_id: 0,
            op_index: 0,
            request_id: "r-0001".to_owned(),
            request_path: "tensor_graph.ops[0]".to_owned(),
            intent: "execute".to_owned(),
        },
        OpProvenance {
            func_id: 0,
            op_index: 1,
            request_id: "r-0001".to_owned(),
            request_path: "tensor_graph.ops[1]".to_owned(),
            intent: "execute".to_owned(),
        },
        OpProvenance {
            func_id: 0,
            op_index: 2,
            request_id: "r-0001".to_owned(),
            request_path: "tensor_graph.ops[2]".to_owned(),
            intent: "execute".to_owned(),
        },
    ]
}

/// The canonical sample module, optionally carrying provenance.
fn sample_module(with_provenance: bool) -> Module {
    let mut builder = ModuleBuilder::new()
        .with_name("provenance-sample")
        .with_producer("nova-vm-tests")
        .with_request_id("r-0001");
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
    if with_provenance {
        module.debug = Some(DebugInfo {
            notes: vec![],
            provenance: provenance_records(),
        });
    }
    module
}

#[test]
fn the_module_executes_identically_with_and_without_provenance() {
    let plain = execute_entry(&sample_module(false)).expect("plain execution");
    let attached = execute_entry_with_options(&sample_module(true), ExecutionOptions::WITH_PROVENANCE)
        .expect("provenance-attached execution");

    assert_eq!(plain.ops_executed, attached.ops_executed);
    assert_eq!(plain.regions_executed, attached.regions_executed);
    assert_eq!(plain.steps, attached.steps);
    assert_eq!(plain.errors, attached.errors);
    assert_eq!(plain.results, attached.results);

    let plain_order: Vec<&str> = plain
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Operation { op_id, .. } => Some(op_id.as_str()),
            _ => None,
        })
        .collect();
    let attached_order: Vec<&str> = attached
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Operation { op_id, .. } => Some(op_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(plain_order, attached_order);
    // The attached run carries the records; the plain run carries none.
    assert!(attached
        .trace
        .events()
        .iter()
        .any(|event| matches!(event, TraceEvent::Operation { provenance, .. } if !provenance.is_empty())));
    let operations_all_empty = plain
        .trace
        .events()
        .iter()
        .filter_map(|event| match event {
            TraceEvent::Operation { provenance, .. } => Some(provenance.is_empty()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(!operations_all_empty.is_empty());
    assert!(operations_all_empty.into_iter().all(|empty| empty));
}

#[test]
fn provenance_is_excluded_from_the_canonical_byte_comparison() {
    let with_provenance = sample_module(true);
    let stripped = Module { debug: None, ..sample_module(false) };

    // Provenance lives in DEBUG; the canonical comparison excludes DEBUG
    // (spec §9 rule 6) exactly as it excluded the notes in P-W3.
    let provenance_free = Module { debug: None, ..with_provenance.clone() };
    assert_eq!(write(&stripped).expect("canonical write"), write(&provenance_free).expect("canonical write"));

    // The semantic validation of both is identical, as DEBUG is never
    // read by the validator.
    assert_eq!(
        nova_ir::validate(&stripped).map(|_| ()),
        nova_ir::validate(&with_provenance).map(|_| ()),
    );
}

#[test]
fn provenance_survives_the_nir_round_trip() {
    let module = sample_module(true);
    let bytes = write(&module).expect("write");
    assert_eq!(check(&bytes), Ok(()));
    let decoded = read(&bytes).expect("read");
    let debug = decoded.debug.expect("the DEBUG section survives");
    assert_eq!(debug.provenance, provenance_records());
}

#[test]
fn the_trace_carries_provenance_in_exact_operation_order() {
    let module = sample_module(true);
    let report = execute_entry_with_options(&module, ExecutionOptions::WITH_PROVENANCE)
        .expect("attached execution");

    let mut attached = Vec::new();
    for event in report.trace.events() {
        if let TraceEvent::Operation { op_id, provenance, .. } = event {
            assert_eq!(provenance.len(), 1, "op {op_id} carries exactly one record");
            attached.push((op_id.clone(), provenance[0].op_index, provenance[0].request_path.clone()));
        }
    }
    assert_eq!(
        attached,
        vec![
            ("const.tensor".to_owned(), 0, "tensor_graph.ops[0]".to_owned()),
            ("arith.add".to_owned(), 1, "tensor_graph.ops[1]".to_owned()),
            ("reduce.sum".to_owned(), 2, "tensor_graph.ops[2]".to_owned()),
        ],
    );
}

#[test]
fn provenance_never_leaks_into_error_codes() {
    // The same module, with and without provenance, hits the same
    // unsupported-op rejection with the same registered code.
    let mut attached_module = sample_module(true);
    attached_module.functions[0].regions[0].ops[1].op_id = "matmul.gemm".to_owned();
    let plain_module = Module { debug: None, ..attached_module.clone() };

    let plain = execute_entry(&plain_module);
    let attached = execute_entry_with_options(&attached_module, ExecutionOptions::WITH_PROVENANCE);

    let codes = |result: &Result<nova_vm::ExecutionReport, Vec<nova_errors::Diagnostic>>| {
        result.as_ref().err().expect("both fail").iter().map(|d| d.code.clone()).collect::<Vec<_>>()
    };
    assert_eq!(codes(&plain), codes(&attached));
    assert_eq!(codes(&plain), vec!["NOVA5010".to_owned()]);
}
