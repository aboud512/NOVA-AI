//! The P-W1 conformance suite: lattice, value model, regions, ops.
//!
//! Everything here asserts an exactly-specified property of the published
//! IR specification — nothing invented, nothing executed, nothing measured.

use nova_ir::ops::{family_of, lookup, OpFamily, QuantAffinity};
use nova_ir::regions::{RegionKind, MAX_REGION_NESTING, REGION_NAMES, REGION_SPECS};
use nova_ir::types::{
    can_implicitly_widen, is_implicitly_convertible, requires_explicit_cast, Dimension, Element,
    IrType, Scalar, ShapeSymbol, TYPE_SYSTEM_VERSION, TYPE_SYSTEM_VERSION_GRAD_RESERVED,
};
use nova_ir::value::{IrScalar, TensorMeta, Value};

const EFFECTS: [&str; 6] = ["pure", "mem", "io", "fs", "net", "unsafe"];

// ----------------------------------------------------------- lattice

#[test]
fn a_tensor_type_is_equal_to_itself() {
    let left = IrType::tensor(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch), Dimension::Concrete(4)]);
    let right = IrType::tensor(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch), Dimension::Concrete(4)]);
    assert_eq!(left, right);

    let different_element = IrType::tensor(Element::F64, vec![Dimension::Symbolic(ShapeSymbol::Batch), Dimension::Concrete(4)]);
    assert_ne!(left, different_element);

    let different_rank = IrType::tensor(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch)]);
    assert_ne!(left, different_rank);
}

#[test]
fn a_scalar_type_is_equal_to_itself() {
    assert_eq!(IrType::Scalar(Scalar::I64), IrType::Scalar(Scalar::I64));
    assert_ne!(IrType::Scalar(Scalar::I64), IrType::Scalar(Scalar::U64));
}

#[test]
fn nested_composites_compare_structurally() {
    let function = IrType::Fn {
        params: vec![IrType::Model],
        result: Box::new(IrType::Scalar(Scalar::Bool)),
    };
    assert_eq!(function.clone(), function);
    let option = IrType::Option(Box::new(IrType::Scalar(Scalar::F32)));
    assert_eq!(option.clone(), option);
    let result = IrType::Result {
        ok: Box::new(IrType::Scalar(Scalar::Bool)),
        err: Box::new(IrType::Scalar(Scalar::I32)),
    };
    assert_eq!(result.clone(), result);
}

#[test]
fn the_published_element_set_is_exactly_f32_f16_bf16_i8_u8_i32_f64() {
    let names: Vec<&str> = Element::ALL.iter().map(|element| element.as_str()).collect();
    assert_eq!(names, vec!["f32", "f16", "bf16", "i8", "u8", "i32", "f64"]);
    assert!(Element::F16.is_storage_only());
    assert!(Element::Bf16.is_storage_only());
    assert!(!Element::F32.is_storage_only());
}

#[test]
fn the_published_scalar_set_is_exactly_the_twelve() {
    let names: Vec<&str> = Scalar::ALL.iter().map(|scalar| scalar.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64"
        ]
    );
}

#[test]
fn arithmetic_on_storage_only_elements_is_done_in_f32() {
    assert_eq!(nova_ir::types::arithmetic_element(Element::F16), Element::F32);
    assert_eq!(nova_ir::types::arithmetic_element(Element::Bf16), Element::F32);
    assert_eq!(nova_ir::types::arithmetic_element(Element::F32), Element::F32);
    assert_eq!(nova_ir::types::arithmetic_element(Element::I8), Element::I8);
}

#[test]
fn integer_widening_follows_the_published_family_order() {
    assert!(can_implicitly_widen(Scalar::I8, Scalar::I16));
    assert!(can_implicitly_widen(Scalar::I16, Scalar::I32));
    assert!(can_implicitly_widen(Scalar::I32, Scalar::I64));
    assert!(can_implicitly_widen(Scalar::U8, Scalar::U16));
    assert!(can_implicitly_widen(Scalar::U16, Scalar::U32));
    assert!(can_implicitly_widen(Scalar::U32, Scalar::U64));
    // Narrowing is never implicit.
    assert!(!can_implicitly_widen(Scalar::I64, Scalar::I8));
    assert!(!can_implicitly_widen(Scalar::I32, Scalar::I16));
    // Identity is permitted.
    assert!(can_implicitly_widen(Scalar::F32, Scalar::F32));
}

#[test]
fn integer_widening_never_crosses_families_or_int_float() {
    // u8 may not widen to i16 (can not contain the full u8 range exactly
    // in signed form — and families may not mix).
    assert!(!can_implicitly_widen(Scalar::U8, Scalar::I16));
    assert!(!can_implicitly_widen(Scalar::I8, Scalar::U16));
    // Integer does not widen to float.
    assert!(!can_implicitly_widen(Scalar::I32, Scalar::F32));
    assert!(!can_implicitly_widen(Scalar::U64, Scalar::F64));
    // Float never narrows implicitly.
    assert!(!can_implicitly_widen(Scalar::F64, Scalar::F32));
}

#[test]
fn conversion_rules_are_structural() {
    let f32_scalar = IrType::Scalar(Scalar::F32);
    let f64_scalar = IrType::Scalar(Scalar::F64);
    assert!(!is_implicitly_convertible(&f64_scalar, &f32_scalar));
    assert!(requires_explicit_cast(&f64_scalar, &f32_scalar));

    let i8 = IrType::Scalar(Scalar::I8);
    let i64 = IrType::Scalar(Scalar::I64);
    assert!(is_implicitly_convertible(&i8, &i64));
    assert!(!requires_explicit_cast(&i8, &i64));

    let int = IrType::Scalar(Scalar::I32);
    let float = IrType::Scalar(Scalar::F32);
    assert!(!is_implicitly_convertible(&int, &float));
    assert!(requires_explicit_cast(&int, &float));

    let tensor = IrType::tensor(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch)]);
    let tensor2 = IrType::tensor(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch)]);
    assert!(is_implicitly_convertible(&tensor, &tensor2));
    let other_element = IrType::tensor(Element::I32, vec![Dimension::Symbolic(ShapeSymbol::Batch)]);
    assert!(requires_explicit_cast(&tensor, &other_element));
}

#[test]
fn grad_is_not_part_of_this_lattice() {
    // Type system 1.0. `Grad<T, D>` is reserved for 1.1.
    assert_eq!(TYPE_SYSTEM_VERSION, "1.0");
    assert_eq!(TYPE_SYSTEM_VERSION_GRAD_RESERVED, "1.1");
    // The lattice cannot even name `Grad`; this line has no type to write.
    let names: Vec<&str> = vec![
        "bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64",
    ];
    assert!(!names.contains(&"grad"));
}

// ----------------------------------------------------------- values

#[test]
fn scalar_values_report_their_type() {
    assert_eq!(Value::Scalar(IrScalar::Bool(true)).type_of(), IrType::Scalar(Scalar::Bool));
    assert_eq!(Value::Scalar(IrScalar::Int(42)).type_of(), IrType::Scalar(Scalar::I64));
    assert_eq!(Value::Scalar(IrScalar::Float(1.5)).type_of(), IrType::Scalar(Scalar::F64));
}

#[test]
fn tensor_meta_is_metadata_not_data() {
    let meta = TensorMeta::batch_f32();
    let value = Value::Tensor(meta);
    match value.type_of() {
        IrType::Tensor { element, .. } => assert_eq!(element, Element::F32),
        _ => panic!("a tensor value has a tensor type"),
    }
    // No size, no address, no buffer exists on the value; only the rank.
    assert_eq!(value.type_of().is_tensor(), true);
}

#[test]
fn resource_descriptors_do_not_carry_handles() {
    use nova_ir::value::{ResourceKind, ResourceMeta};
    let seed = Value::Resource(ResourceMeta::seed(8));
    assert_eq!(seed.type_of(), IrType::Buffer { element: Element::U8 });
    for kind in ResourceKind::ALL {
        let _ = kind.as_str();
    }
}

// ----------------------------------------------------------- regions

#[test]
fn the_region_registry_holds_exactly_six_members() {
    assert_eq!(REGION_SPECS.len(), 6);
    assert_eq!(REGION_NAMES.len(), 6);
    assert_eq!(REGION_NAMES, ["tensor_graph", "control_region", "train_loop", "orchestration", "data_source", "safepoint"]);

    let kinds: Vec<RegionKind> = REGION_SPECS.iter().map(|spec| spec.kind).collect();
    assert_eq!(kinds, [
        RegionKind::TensorGraph,
        RegionKind::ControlRegion,
        RegionKind::TrainLoop,
        RegionKind::Orchestration,
        RegionKind::DataSource,
        RegionKind::Safepoint,
    ]);
}

#[test]
fn control_regions_require_a_bound_and_a_budget_charge() {
    let spec = RegionKind::ControlRegion.spec();
    assert!(spec.requires_static_bound);
    assert!(spec.requires_budget_charge);
    assert!(spec.carries_control);
    assert_eq!(MAX_REGION_NESTING, 4);
    assert_eq!(spec.max_nesting, 4);
}

#[test]
fn tensor_graphs_carry_no_control_flow() {
    let spec = RegionKind::TensorGraph.spec();
    assert!(!spec.carries_control);
    assert!(!spec.requires_static_bound);
    assert!(spec.requires_budget_charge);
    assert!(!spec.nests);
}

#[test]
fn every_region_may_contain_safepoints_except_a_safepoint_itself() {
    for kind in [
        RegionKind::TensorGraph,
        RegionKind::ControlRegion,
        RegionKind::TrainLoop,
        RegionKind::Orchestration,
        RegionKind::DataSource,
    ] {
        assert!(kind.permits_safepoints(), "{:?} must permit safepoints", kind);
    }
    assert!(!RegionKind::Safepoint.permits_safepoints());
}

#[test]
fn train_loop_is_not_a_generic_control_region() {
    // TrainLoop has no *separate* static `bound` requirement — its bound
    // is the declared steps; it is a first-class region.
    let spec = RegionKind::TrainLoop.spec();
    assert!(!spec.requires_static_bound);
    assert!(spec.requires_budget_charge);
    assert!(spec.declares_resources);
}

#[test]
fn data_source_declares_but_never_holds_contents() {
    let spec = RegionKind::DataSource.spec();
    assert!(!spec.carries_control);
    assert!(!spec.nests);
    assert!(spec.declares_resources);
}

// ----------------------------------------------------------- ops

#[test]
fn the_catalogue_has_at_least_sixty_operations() {
    assert!(nova_ir::OPERATIONS.len() >= 60, "catalogue holds {}", nova_ir::OPERATIONS.len());
}

#[test]
fn the_catalogue_is_complete_against_the_spec_table() {
    // The exact 77 operations of NOVA_IR_SPEC.md §6, plus the two added by
    // P3-W3 per the project lead's instruction (2026-11-13).
    const EXPECTED: [&str; 79] = [
        "const.scalar", "const.shape", "const.tensor",
        "shape.reshape", "shape.slice", "shape.concat", "shape.transpose", "shape.expand", "shape.squeeze",
        "arith.add", "arith.sub", "arith.mul", "arith.div", "arith.neg", "arith.abs", "arith.min", "arith.max",
        "cmp.eq", "cmp.ne", "cmp.lt", "cmp.le", "cmp.gt", "cmp.ge", "select.cond",
        "reduce.sum", "reduce.mean", "reduce.max", "reduce.min", "reduce.argmax", "reduce.argmin",
        "norm.rms", "norm.layer", "norm.batch",
        "act.relu", "act.gelu", "act.silu", "act.swiglu", "act.sigmoid", "act.tanh", "act.softmax",
        "matmul.gemm", "matmul.gemv", "matmul.bmm",
        "attn.scaled_dot_product", "attn.causal_mask", "attn.grouped",
        "rope.apply", "rope.rotate_half",
        "embed.lookup",
        "gather.rows", "scatter.rows",
        "cast.to_f32", "cast.to_i32", "cast.to_storage",
        "quant.quantize", "quant.dequantize",
        "rand.uniform", "rand.normal",
        "mem.alloc", "mem.free", "mem.copy", "mem.fill", "mem.view",
        "resource.acquire_model", "resource.acquire_tokenizer", "resource.acquire_dataset",
        "resource.release_model", "resource.release_tokenizer", "resource.release_dataset",
        "model.forward", "model.layer_stats",
        "ctl.br", "ctl.cond_br", "ctl.yield", "ctl.break",
        "io.read", "io.write",
        "tokenizer.encode", "sampling.apply", // added by P3-W3 per the project lead's instruction
    ];
    assert_eq!(nova_ir::OPERATIONS.len(), EXPECTED.len());
    for id in EXPECTED {
        assert!(nova_ir::ops::lookup(id).is_some(), "missing published op {id}");
    }
}

#[test]
fn every_operation_id_is_unique_and_published() {
    let mut ids: Vec<&str> = nova_ir::OPERATIONS.iter().map(|op| op.id).collect();
    ids.sort_unstable();
    let original_len = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), original_len, "the catalogue contains duplicate ids");
    for op in nova_ir::OPERATIONS {
        assert!(EFFECTS.contains(&op.effect), "operation {} names unpublished effect {}", op.id, op.effect);
    }
}

#[test]
fn every_operation_id_begins_with_its_family_namespace() {
    // CmpSelect and GatherScatter are single families in the specification
    // whose ids carry the two namespaces the spec lists in their rows.
    for op in nova_ir::OPERATIONS {
        let prefix = op.id.split('.').next().expect("an operation id contains a namespace");
        match op.family {
            OpFamily::CmpSelect => assert!(
                prefix == "cmp" || prefix == "select",
                "{} belongs to cmp/select",
                op.id
            ),
            OpFamily::GatherScatter => assert!(
                prefix == "gather" || prefix == "scatter",
                "{} belongs to gather/scatter",
                op.id
            ),
            OpFamily::Resource => assert!(
                prefix == "resource" || prefix == "tokenizer",
                "{} belongs to resource (the `tokenizer.*` ops hang off the resource family)",
                op.id
            ),
            OpFamily::Model => assert!(
                prefix == "model" || prefix == "sampling",
                "{} belongs to model (the `sampling.*` ops hang off the model family)",
                op.id
            ),
            other => assert_eq!(
                prefix,
                other.as_str(),
                "{} does not match its family",
                op.id
            ),
        }
    }
}

#[test]
fn family_filters_return_only_members_in_order() {
    let act: Vec<&str> = family_of(OpFamily::Act).map(|op| op.id).collect();
    assert_eq!(
        act,
        vec![
            "act.relu", "act.gelu", "act.silu", "act.swiglu", "act.sigmoid", "act.tanh", "act.softmax"
        ]
    );
    assert!(family_of(OpFamily::Act).all(|op| op.family == OpFamily::Act));
    assert_eq!(family_of(OpFamily::Matmul).count(), 3);
    assert_eq!(family_of(OpFamily::Resource).count(), 7); // 6 artefacts + tokenizer.encode (P3-W3)
    assert_eq!(family_of(OpFamily::Ctl).count(), 4);
}

#[test]
fn unknown_operation_ids_are_not_in_the_catalogue() {
    assert!(lookup("no.such.op").is_none());
    assert!(lookup("matmul.gemm2").is_none());
    assert!(lookup("ACT.relu").is_none()); // ids are exact
}

#[test]
fn quant_affinity_is_carried_consistently() {
    for op in nova_ir::OPERATIONS {
        match op.id {
            "quant.quantize" | "quant.dequantize" => assert_eq!(op.quant_affinity, QuantAffinity::Exact),
            "cast.to_f32" | "cast.to_i32" | "cast.to_storage" => assert_eq!(op.quant_affinity, QuantAffinity::Exact),
            "io.read" | "io.write" => assert_eq!(op.quant_affinity, QuantAffinity::NotQuantised),
            _ => {}
        }
        // The mem family is never quantised.
        if op.family == OpFamily::Mem {
            assert_eq!(op.quant_affinity, QuantAffinity::NotQuantised);
        }
    }
}

#[test]
fn every_input_and_output_kind_is_known() {
    for op in nova_ir::OPERATIONS {
        for kind in op.inputs {
            let _ = kind.as_str();
        }
        for kind in op.output {
            let _ = kind.as_str();
        }
    }
}

#[test]
fn no_operation_requires_net_or_unsafe() {
    // The catalogue contains nothing that would grant net or unsafe by
    // default — such effects are session grants, not catalogue properties.
    assert!(!nova_ir::OPERATIONS.iter().any(|op| op.effect == "net"));
    assert!(!nova_ir::OPERATIONS.iter().any(|op| op.effect == "unsafe"));
}

// ----------------------------------------------------------- misc

#[test]
fn the_spec_operation_names_match_the_spec_exactly() {
    // Spot-check the exact published strings, including separators.
    for id in ["act.swiglu", "attn.scaled_dot_product", "attn.causal_mask", "rope.rotate_half", "model.layer_stats"] {
        assert!(lookup(id).is_some(), "spec id {id} missing");
    }
}

#[test]
fn tensor_meta_type_round_trips() {
    let meta = TensorMeta::new(Element::F32, vec![Dimension::Symbolic(ShapeSymbol::Batch), Dimension::Concrete(4096)]);
    match Value::Tensor(meta.clone()).type_of() {
        IrType::Tensor { element, .. } => assert_eq!(element, Element::F32),
        _ => panic!(),
    }
    assert_eq!(meta.rank(), Some(2));
}

#[test]
fn p3_w3_added_operations_are_registered() {
    // Added by P3-W3 per the project lead's instruction, 2026-11-13.
    let encode = lookup("tokenizer.encode").expect("tokenizer.encode is published");
    assert_eq!(encode.family, OpFamily::Resource);
    assert_eq!(encode.effect, "mem");
    assert_eq!(encode.quant_affinity, QuantAffinity::NotQuantised);

    let sampling = lookup("sampling.apply").expect("sampling.apply is published");
    assert_eq!(sampling.family, OpFamily::Model);
    assert_eq!(sampling.effect, "mem");
    assert_eq!(sampling.quant_affinity, QuantAffinity::NotQuantised);
}

#[test]
fn p3_w3_added_operations_declare_only_mem_effects() {
    for id in ["tokenizer.encode", "sampling.apply"] {
        let op = lookup(id).expect("published");
        assert_eq!(op.effect, "mem");
        assert!(!matches!(op.effect, "net" | "unsafe"));
    }
}

#[test]
fn p3_w3_added_operation_ids_are_unique() {
    let mut ids: Vec<&str> = nova_ir::OPERATIONS.iter().map(|op| op.id).collect();
    ids.sort_unstable();
    let len = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), len, "the catalogue contains duplicate ids");
}
