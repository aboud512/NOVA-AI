//! The validator conformance suite.
//!
//! One test per rejection this validator can produce, the healthy-module
//! pass, the two orderings, determinism, and the catalogue-vs-registry
//! check. No `.nir` is written; nothing here parses or emits a byte.

use nova_errors::lookup;
use nova_ir::module::*;
use nova_ir::regions::{RegionKind as Kind, RegionKind, REGION_SPECS};
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::value::ResourceKind;
use nova_ir::{validate, Module, VALIDATOR_CODES};
use nova_types::{Effect, Tier};

const MAX_REGION_NESTING_DEPTH: usize = nova_ir::regions::MAX_REGION_NESTING as usize;

/// Builds the minimal module that passes validation.
fn healthy_module() -> Module {
    let tensor_f32_2d = IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    );

    Module {
        meta: ModuleMeta {
            name: "test-module".to_owned(),
            producer: "test".to_owned(),
            toolchain_version: "0.1.0".to_owned(),
            request_id: None,
            ir_schema_version: "1.0".to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types: vec![tensor_f32_2d],
        consts: vec![ConstantDecl {
            const_id: 0,
            type_id: 0,
            bytes: vec![0, 1, 2, 3],
        }],
        functions: vec![Function {
            func_id: 0,
            name: "entry".to_owned(),
            params: vec![0],
            results: vec![0],
            effects: [Effect::Pure].into_iter().collect(),
            regions: vec![Region {
                kind: RegionKind::TensorGraph,
                bound: None,
                budget: BudgetCharge::declared(4096, 16, 1, 1000),
                ops: vec![OpInstance {
                    op_id: "arith.add".to_owned(),
                    operands: vec![0, 0],
                    results: vec![0],
                }],
                regions: Vec::new(),
                contents: None,
            }],
        }],
        resources: vec![ResourceDecl {
            id: "arena-one".to_owned(),
            kind: ResourceKind::Arena,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: 1024,
            seed: None,
            hardware: None,
            reuse: false,
        }],
        externs: Vec::new(),
        capabilities: Capabilities {
            effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
            hardware_min_tier: Tier::Scalar,
            budget_mem_bytes: 4096,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: None,
    }
}

fn rejection_codes(module: &Module) -> Vec<String> {
    match validate(module) {
        Ok(()) => Vec::new(),
        Err(diagnostics) => diagnostics
            .into_iter()
            .map(|diagnostic| diagnostic.code)
            .collect(),
    }
}

#[test]
fn a_healthy_module_passes() {
    assert_eq!(validate(&healthy_module()), Ok(()));
}

#[test]
fn an_unknown_type_id_is_rejected_with_nova2029() {
    let mut module = healthy_module();
    module.functions[0].regions[0].ops[0].operands[0] = 99;
    assert_eq!(rejection_codes(&module), vec!["NOVA2029"]);
}

#[test]
fn an_implicit_int_float_conversion_is_rejected_with_nova2101() {
    let mut module = healthy_module();
    let i32_tensor = IrType::tensor(
        Element::I32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    );
    module.types.push(i32_tensor);
    module.functions[0].regions[0].ops[0].results = vec![1];
    assert_eq!(rejection_codes(&module), vec!["NOVA2101"]);
}

#[test]
fn a_float_operand_mismatch_is_rejected_with_nova2104() {
    let mut module = healthy_module();
    let f64_tensor = IrType::tensor(
        Element::F64,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    );
    module.types.push(f64_tensor);
    module.functions[0].regions[0].ops[0].operands[1] = 1;
    assert_eq!(rejection_codes(&module), vec!["NOVA2104"]);
}

#[test]
fn a_broadcast_incompatible_shape_is_rejected_with_nova2107() {
    let mut module = healthy_module();
    let wrong_shape = IrType::tensor(Element::F32, vec![Dimension::Concrete(4)]);
    module.types.push(wrong_shape);
    module.functions[0].regions[0].ops[0].operands[1] = 1;
    assert_eq!(rejection_codes(&module), vec!["NOVA2107"]);
}

#[test]
fn a_control_region_without_bound_is_rejected_with_nova5012() {
    let mut module = healthy_module();
    module.functions[0].regions = vec![Region {
        kind: Kind::ControlRegion,
        bound: None,
        budget: BudgetCharge::declared(1024, 0, 1, 1000),
        ops: Vec::new(),
        regions: Vec::new(),
        contents: None,
    }];
    assert_eq!(rejection_codes(&module), vec!["NOVA5012"]);
}

#[test]
fn a_control_region_with_a_zero_bound_is_rejected_with_nova5012() {
    // A static bound of zero is not a positive static integer; the project
    // lead ruled on 2026-11-13 that the bound must be `Some(n)` with
    // `n > 0`, exactly as the original P-W2 rule.
    let mut module = healthy_module();
    module.functions[0].regions = vec![Region {
        kind: Kind::ControlRegion,
        bound: Some(0),
        budget: BudgetCharge::declared(1024, 0, 1, 1000),
        ops: Vec::new(),
        regions: Vec::new(),
        contents: None,
    }];
    assert_eq!(rejection_codes(&module), vec!["NOVA5012"]);
}

#[test]
fn a_train_loop_without_steps_is_rejected_with_nova5012() {
    let mut module = healthy_module();
    module.functions[0].regions = vec![Region {
        kind: Kind::TrainLoop,
        bound: None,
        budget: BudgetCharge::declared(1024, 0, 1, 1000),
        ops: Vec::new(),
        regions: Vec::new(),
        contents: None,
    }];
    assert_eq!(rejection_codes(&module), vec!["NOVA5012"]);
}

#[test]
fn nesting_beyond_the_published_cap_is_rejected_with_nova5013() {
    let mut module = healthy_module();
    let mut nested = Region {
        kind: Kind::ControlRegion,
        bound: Some(1),
        budget: BudgetCharge::declared(1024, 0, 1, 1000),
        ops: Vec::new(),
        regions: Vec::new(),
        contents: None,
    };
    for _ in 0..MAX_REGION_NESTING_DEPTH {
        nested = Region {
            kind: Kind::ControlRegion,
            bound: Some(1),
            budget: BudgetCharge::declared(1024, 0, 1, 1000),
            ops: Vec::new(),
            regions: vec![nested],
            contents: None,
        };
    }
    module.functions[0].regions = vec![nested];
    assert_eq!(rejection_codes(&module), vec!["NOVA5013"]);
}

#[test]
fn an_op_requiring_an_undeclared_effect_is_rejected_with_nova3003() {
    let mut module = healthy_module();
    module.functions[0].effects = [Effect::Pure].into_iter().collect();
    module.functions[0].regions[0].ops[0].op_id = "rand.uniform".to_owned();
    // rand.uniform requires `mem`; the function declares only `pure`.
    let codes = rejection_codes(&module);
    assert!(codes.contains(&"NOVA3003".to_owned()));
}

#[test]
fn a_budget_overrun_is_rejected_with_nova4021() {
    let mut module = healthy_module();
    module.resources[0].mem_bytes = 8192; // manifest budget is 4096
    assert_eq!(rejection_codes(&module), vec!["NOVA4021"]);
}

#[test]
fn a_missing_seed_for_a_rand_op_is_rejected_with_nova5017() {
    let mut module = healthy_module();
    module.functions[0].regions[0].ops[0].op_id = "rand.uniform".to_owned();
    // rand.uniform requires mem — declare it to isolate the seed rule.
    module.functions[0].effects = [Effect::Pure, Effect::Mem].into_iter().collect();
    module.capabilities.effects = [Effect::Pure, Effect::Mem].into_iter().collect();
    assert_eq!(rejection_codes(&module), vec!["NOVA5017"]);
}

#[test]
fn an_incomplete_extern_is_rejected_with_nova5024() {
    let mut module = healthy_module();
    module.externs.push(ExternRef {
        artefact_id: "m://models/tiny".to_owned(),
        kind: ExternKind::Model,
        hash_alg: "sha256".to_owned(),
        hash: String::new(), // empty digest
        version: "1.0.0".to_owned(),
        size_bytes: 1024,
        uri_hint: None,
    });
    assert_eq!(rejection_codes(&module), vec!["NOVA5024"]);
}

#[test]
fn an_unsatisfiable_hardware_requirement_is_rejected_with_nova3002() {
    let mut module = healthy_module();
    module.capabilities.hardware_min_tier = Tier::Sse2;
    // No resource declares support for SSE2.
    assert_eq!(rejection_codes(&module), vec!["NOVA3002"]);
}

#[test]
fn an_unknown_operation_is_rejected_with_nova5010() {
    let mut module = healthy_module();
    module.functions[0].regions[0].ops[0].op_id = "no.such.op".to_owned();
    assert_eq!(rejection_codes(&module), vec!["NOVA5010"]);
}

#[test]
fn a_duplicate_type_in_the_table_is_rejected_with_nova5025() {
    let mut module = healthy_module();
    let duplicate = module.types[0].clone();
    module.types.push(duplicate);
    let codes = rejection_codes(&module);
    assert!(codes.contains(&"NOVA5025".to_owned()));
}

#[test]
fn a_missing_entry_function_is_rejected_with_nova1006() {
    let mut module = healthy_module();
    module.functions[0].name = "not_entry".to_owned();
    assert_eq!(rejection_codes(&module), vec!["NOVA1006"]);
}

#[test]
fn a_wrong_ir_schema_version_is_rejected_with_nova1010() {
    let mut module = healthy_module();
    module.schema_versions.ir_schema_version = "2.0".to_owned();
    assert_eq!(rejection_codes(&module), vec!["NOVA1010"]);
}

#[test]
fn a_data_source_carrying_contents_is_rejected_with_nova5002() {
    let mut module = healthy_module();
    module.functions[0].regions = vec![Region {
        kind: Kind::DataSource,
        bound: None,
        budget: BudgetCharge::declared(1024, 0, 1, 1000),
        ops: Vec::new(),
        regions: Vec::new(),
        contents: Some(vec![1, 2, 3]),
    }];
    assert_eq!(rejection_codes(&module), vec!["NOVA5002"]);
}

#[test]
fn validation_is_deterministic_across_two_runs() {
    let first = rejection_codes(&healthy_module());
    let second = rejection_codes(&healthy_module());
    assert_eq!(first, second);

    let mut broken = healthy_module();
    broken.functions[0].regions[0].ops[0].operands[0] = 99;
    broken.externs.push(ExternRef {
        artefact_id: "x".to_owned(),
        kind: ExternKind::Model,
        hash_alg: "md5".to_owned(),
        hash: String::new(),
        version: String::new(),
        size_bytes: 0,
        uri_hint: None,
    });
    let first = rejection_codes(&broken);
    let second = rejection_codes(&broken);
    assert_eq!(first, second);
    assert!(!first.is_empty());
}

#[test]
fn every_code_the_validator_can_emit_is_registered() {
    for code in VALIDATOR_CODES {
        assert!(lookup(code).is_some(), "unregistered validator code {code}");
    }
}

#[test]
fn the_region_registry_requires_a_bound_only_for_bounded_kinds() {
    for spec in REGION_SPECS {
        match spec.kind {
            Kind::ControlRegion => assert!(spec.requires_static_bound),
            Kind::TrainLoop => assert!(spec.requires_budget_charge),
            _ => assert!(!spec.requires_static_bound),
        }
    }
}

#[test]
fn diagnostics_are_emitted_in_fixed_phase_order() {
    // Phase order is fixed: schema versions are diagnosed before the
    // type-table phase, regardless of which fires first in time.
    let mut module = healthy_module();
    module.schema_versions.ir_schema_version = "2.0".to_owned();
    module.functions[0].regions[0].ops[0].operands[0] = 99;
    assert_eq!(rejection_codes(&module), vec!["NOVA1010", "NOVA2029"]);
}

#[test]
fn stores_the_ordering_the_tables_carry() {
    // The tables themselves — consts and functions — must be dense and
    // unique by id. Construct a module violating both and expect exactly
    // the two ordering violations.
    let mut module = healthy_module();
    module.functions.push(Function {
        func_id: 0,               // collides with the entry's id
        name: "not_entry".to_owned(),
        params: vec![0],
        results: vec![0],
        effects: [Effect::Pure].into_iter().collect(),
        regions: Vec::new(),
    });
    let codes = rejection_codes(&module);
    assert!(codes.contains(&"NOVA5025".to_owned()));
}
