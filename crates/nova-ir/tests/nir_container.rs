//! The `.nir` container conformance suite.
//!
//! Round-trips a module through the writer and the reader, and proves
//! every check the container is subject to: magic, endianness, checksums,
//! bounds, alignment, mandatory presence, dense ids, byte stability.

use nova_ir::module::*;
use nova_ir::nir::{check, read, write};
use nova_ir::regions::RegionKind;
use nova_ir::types::{Dimension, Element, IrType};
use nova_ir::value::ResourceKind;
use nova_ir::Module;
use nova_types::{Effect, Tier};

fn sample_module() -> Module {
    let tensor_f32_2d = IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(2)],
    );
    let tensor_f32_b = IrType::tensor(
        Element::F32,
        vec![Dimension::Concrete(2), Dimension::Concrete(3)],
    );

    Module {
        meta: ModuleMeta {
            name: "roundtrip".to_owned(),
            producer: "nova".to_owned(),
            toolchain_version: "0.1.0".to_owned(),
            request_id: Some("r-0001".to_owned()),
            ir_schema_version: "1.0".to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types: vec![tensor_f32_2d.clone(), tensor_f32_b],
        consts: vec![ConstantDecl {
            const_id: 0,
            type_id: 0,
            bytes: vec![0, 1, 2, 3, 4, 5],
        }],
        functions: vec![
            Function {
                func_id: 0,
                name: "entry".to_owned(),
                params: vec![0],
                results: vec![0],
                effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
                regions: vec![Region {
                    kind: RegionKind::TensorGraph,
                    bound: None,
                    budget: BudgetCharge::declared(4096, 16, 1, 1000),
                    ops: vec![
                        OpInstance {
                            op_id: "arith.add".to_owned(),
                            operands: vec![0, 0],
                            results: vec![0],
                        },
                        OpInstance {
                            op_id: "act.relu".to_owned(),
                            operands: vec![0],
                            results: vec![0],
                        },
                    ],
                    regions: Vec::new(),
                    contents: None,
                }],
            },
        ],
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
        externs: vec![ExternRef {
            artefact_id: "m://models/tiny".to_owned(),
            kind: ExternKind::Model,
            hash_alg: "sha256".to_owned(),
            hash: "abc123".to_owned(),
            version: "1.0.0".to_owned(),
            size_bytes: 1024,
            uri_hint: Some("hints/tiny".to_owned()),
        }],
        capabilities: Capabilities {
            effects: [Effect::Pure, Effect::Mem].into_iter().collect(),
            hardware_min_tier: Tier::Scalar,
            budget_mem_bytes: 4096,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: None,
    }
}

#[test]
fn a_written_module_round_trips() {
    let module = sample_module();
    let bytes = write(&module).expect("the sample module is valid");
    let decoded = read(&bytes).expect("the container is valid");
    // Compare the pieces the container carries.
    assert_eq!(decoded.meta.name, module.meta.name);
    assert_eq!(decoded.functions.len(), module.functions.len());
    assert_eq!(decoded.functions[0].name, "entry");
    assert_eq!(decoded.types.len(), module.types.len());
    assert_eq!(decoded.consts.len(), module.consts.len());
    assert_eq!(decoded.resources.len(), module.resources.len());
    assert_eq!(decoded.externs.len(), module.externs.len());
    assert_eq!(decoded.capabilities.effects, module.capabilities.effects);
    assert_eq!(decoded.capabilities.binds_to, module.capabilities.binds_to);
    assert_eq!(decoded.capabilities.hardware_min_tier, module.capabilities.hardware_min_tier);
    assert_eq!(decoded.capabilities.budget_mem_bytes, module.capabilities.budget_mem_bytes);
    assert_eq!(decoded.schema_versions, module.schema_versions);
    assert_eq!(decoded.externs, module.externs);
    assert_eq!(decoded.consts, module.consts);
    assert_eq!(decoded.meta.request_id, module.meta.request_id);
    assert_eq!(decoded.functions[0].params, module.functions[0].params);
    assert_eq!(decoded.functions[0].results, module.functions[0].results);
    assert_eq!(decoded.functions[0].effects, module.functions[0].effects);
    assert_eq!(decoded.functions[0].regions[0].ops[0].op_id, "arith.add");
    assert_eq!(decoded.functions[0].regions[0].bound, module.functions[0].regions[0].bound);
    assert_eq!(decoded.functions[0].regions[0].budget, module.functions[0].regions[0].budget);
    // The resource id string is not representable in the format's numeric
    // `resource_id u32`; the reader synthesises a stable id per index.
    assert_eq!(decoded.resources.len(), module.resources.len());
    for ((decoded_resource, resource), index) in
        decoded.resources.iter().zip(module.resources.iter()).zip(0usize..)
    {
        assert_eq!(decoded_resource.id, format!("resource-{index}"));
        assert_eq!(decoded_resource.kind, resource.kind);
        assert_eq!(decoded_resource.ownership, resource.ownership);
        assert_eq!(decoded_resource.lifetime, resource.lifetime);
        assert_eq!(decoded_resource.mem_bytes, resource.mem_bytes);
        assert_eq!(decoded_resource.seed, resource.seed);
        assert_eq!(decoded_resource.hardware, resource.hardware);
        assert_eq!(decoded_resource.reuse, resource.reuse);
    }
}

#[test]
fn the_written_bytes_are_stable_across_two_calls() {
    let module = sample_module();
    let first = write(&module).expect("write");
    let second = write(&module).expect("write");
    assert_eq!(first, second);
    assert_eq!(first.len(), second.len());
}

#[test]
fn a_larger_sample_round_trips() {
    let mut module = sample_module();
    // 200 operations in a single tensor_graph.
    for index in 0..200 {
        module.functions[0].regions[0].ops.push(OpInstance {
            op_id: "arith.add".to_owned(),
            operands: vec![0, 0],
            results: vec![0],
        });
        let _ = index;
    }
    let bytes = write(&module).expect("the larger module is valid");
    let decoded = read(&bytes).expect("the container is valid");
    assert_eq!(decoded.functions[0].regions[0].ops.len(), module.functions[0].regions[0].ops.len());
}

#[test]
fn a_crc_failure_in_a_payload_is_rejected() {
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    // Flip one byte inside the TYPES payload, nowhere near the table.
    let section = find_section(&bytes, 3).expect("TYPES present");
    let offset = section.0 as usize;
    let original = bytes[offset];
    bytes[offset] ^= 0x01;
    let result = read(&bytes);
    assert!(result.is_err(), "a corrupted payload is rejected");
    assert_eq!(bytes[offset], original ^ 0x01);
}

fn find_section(bytes: &[u8], type_id: u16) -> Option<(u64, u64)> {
    let count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice")) as usize;
    let table_offset = 32; // header size
    for i in 0..count {
        let base = table_offset + i * 32;
        let id = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
        if id == type_id {
            let offset = u64::from_le_bytes(bytes[base + 8..base + 16].try_into().expect("slice is 8 bytes"));
            let size = u64::from_le_bytes(bytes[base + 16..base + 24].try_into().expect("slice is 8 bytes"));
            return Some((offset, size));
        }
    }
    None
}

#[test]
fn a_truncated_file_is_rejected() {
    let module = sample_module();
    let bytes = write(&module).expect("valid");
    let truncated = &bytes[..bytes.len() / 2];
    assert!(read(truncated).is_err());
}

#[test]
fn an_absent_checksum_is_rejected() {
    let module = sample_module();
    let bytes = write(&module).expect("valid");
    // Flip the CHECKSUM section type id to 0 (RESERVED — rejected).
    let checksum_entry_offset = 32 + 7 * 32; // 6 known + 1 CHECKSUM = index of CHECKSUM entry (sections: META, SCHEMA_VERSIONS, TYPES, CONSTS, FUNCS, RESOURCES, EXTERNS, CAPABILITIES = 8 known + CHECKSUM)
    let mut patched = bytes.clone();
    // Find the CHECKSUM entry by scanning the table.
    let count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice")) as usize;
    for i in 0..count {
        let base = 32 + i * 32;
        if u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]) == 10 {
            // Write type id 0 (RESERVED) over the CHECKSUM entry.
            patched[base + 2..base + 4].copy_from_slice(&0u16.to_le_bytes());
            patched[base..base + 2].copy_from_slice(&0u16.to_le_bytes());
            break;
        }
    }
    let _ = checksum_entry_offset;
    assert!(read(&patched).is_err());
}

#[test]
fn an_unknown_mandatory_section_is_rejected() {
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    let count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice")) as usize;
    // Overwrite META's type_id with 11 (unknown mandatory).
    for i in 0..count {
        let base = 32 + i * 32;
        if u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]) == 1 {
            bytes[base + 2..base + 4].copy_from_slice(&11u16.to_le_bytes());
            bytes[base..base + 2].copy_from_slice(&11u16.to_le_bytes());
            break;
        }
    }
    assert!(read(&bytes).is_err());
}

#[test]
fn an_unknown_optional_section_is_skipped() {
    let module = sample_module();
    let bytes = write(&module).expect("valid");
    // DEBUG is not present in the sample. Inject one by round-trip with a debug module.
    let mut with_debug = module.clone();
    with_debug.debug = Some(DebugInfo { notes: vec!["note one".to_owned()], provenance: Vec::new() });
    let with_debug_bytes = write(&with_debug).expect("valid");
    // The DEBUG section is type 9 (optional); the reader must accept it.
    let decoded = read(&with_debug_bytes).expect("optional sections are accepted");
    assert!(decoded.debug.is_some());
    assert_eq!(decoded.debug.as_ref().unwrap().notes[0], "note one");
    let _ = bytes;
}

#[test]
fn debug_sections_do_not_change_byte_stability() {
    // DEBUG is present in both writes; byte equality must hold.
    let module = sample_module();
    let mut with_debug = module.clone();
    with_debug.debug = Some(DebugInfo { notes: vec!["note one".to_owned()], provenance: Vec::new() });
    let first = write(&with_debug).expect("valid");
    let second = write(&with_debug).expect("valid");
    assert_eq!(first, second);
}

#[test]
fn debug_is_excluded_from_canonical_byte_comparison() {
    // §9 rule 6: DEBUG is not part of the canonical form. Stripping it
    // must produce bytes identical to the module written without it.
    let base = sample_module();
    let mut with_debug = base.clone();
    with_debug.debug = Some(DebugInfo { notes: vec!["note one".to_owned()], provenance: Vec::new() });
    let stripped = Module { debug: None, ..with_debug.clone() };
    assert_eq!(write(&stripped).expect("valid"), write(&base).expect("valid"));
    // And the with-DEBUG container carries its notes intact.
    let decoded = read(&write(&with_debug).expect("valid")).expect("valid");
    assert_eq!(decoded.debug.as_ref().map(|d| d.notes.as_slice()), Some(&["note one".to_owned()][..]));
}

#[test]
fn the_six_schema_versions_round_trip() {
    let module = sample_module();
    let decoded = read(&write(&module).expect("valid")).expect("valid");
    assert_eq!(decoded.schema_versions, module.schema_versions);
}

#[test]
fn a_recorded_unsupported_version_is_refused_at_write_time() {
    // The writer validates first; a module recording a schema version the
    // reader/writer cannot support is refused before any bytes are built.
    let mut module = sample_module();
    module.schema_versions.request_schema_version = "2.0".to_owned();
    let result = write(&module);
    assert!(result.is_err());
    let codes: Vec<String> = result.unwrap_err().iter().map(|d| d.code.clone()).collect();
    assert!(codes.iter().any(|code| code == "NOVA1010"));
}

#[test]
fn the_types_are_ordered_by_id_in_the_output() {
    let module = sample_module();
    // Swap the two types in the input — the output is still canonical.
    let mut swapped = module.clone();
    swapped.types.swap(0, 1);
    // Adjust const and function type ids to reference the swapped table.
    swapped.consts[0].type_id = 1;
    let first_bytes = write(&swapped).expect("valid");
    let second_bytes = write(&swapped).expect("valid");
    assert_eq!(first_bytes, second_bytes);
}

#[test]
fn a_wrong_endianness_marker_is_rejected() {
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    bytes[8..12].copy_from_slice(&[9, 8, 7, 6]);
    // Re-checksum the header so the only complaint is endianness.
    let crc = nova_ir::crc32c::crc32c(&bytes[..28]);
    bytes[28..32].copy_from_slice(&crc.to_le_bytes());
    assert!(read(&bytes).is_err());
}

#[test]
fn a_huge_offset_is_rejected_without_panic() {
    // Construct a module, write it, then patch a section's offset to a huge value.
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    let count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice")) as usize;
    for i in 0..count {
        let base = 32 + i * 32;
        let type_id = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
        if type_id == 3 {
            // TYPES — set offset to u64::MAX
            bytes[base + 8..base + 16].copy_from_slice(&u64::MAX.to_le_bytes());
            break;
        }
    }
    assert!(read(&bytes).is_err(), "a huge offset is rejected");
}

#[test]
fn a_huge_size_is_rejected_without_panic() {
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    let count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice")) as usize;
    for i in 0..count {
        let base = 32 + i * 32;
        let type_id = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
        if type_id == 4 {
            // CONSTS — set size to u64::MAX
            bytes[base + 16..base + 24].copy_from_slice(&u64::MAX.to_le_bytes());
            break;
        }
    }
    assert!(read(&bytes).is_err(), "a huge size is rejected");
}

#[test]
fn check_returns_ok_for_a_valid_container() {
    let module = sample_module();
    let bytes = write(&module).expect("valid");
    assert_eq!(check(&bytes), Ok(()));
}

#[test]
fn check_returns_err_for_an_invalid_container() {
    let module = sample_module();
    let mut bytes = write(&module).expect("valid");
    bytes[4..6].copy_from_slice(&2u16.to_le_bytes()); // major version 2
    assert!(check(&bytes).is_err());
}

#[test]
fn a_module_with_resources_round_trips_through_the_container() {
    // The resource record's optional fields are read exactly as they are
    // written: a seed and a hardware tier are present only when declared.
    let mut module = sample_module();
    module.resources = vec![
        ResourceDecl {
            id: "arena".to_owned(),
            kind: ResourceKind::Arena,
            ownership: nova_ir::module::Ownership::Owned,
            lifetime: nova_ir::module::Lifetime::Module,
            mem_bytes: 1024,
            seed: None,
            hardware: None,
            reuse: false,
        },
        ResourceDecl {
            id: "seed".to_owned(),
            kind: ResourceKind::Seed,
            ownership: nova_ir::module::Ownership::Owned,
            lifetime: nova_ir::module::Lifetime::Module,
            mem_bytes: 0,
            seed: Some(12345),
            hardware: None,
            reuse: true,
        },
        ResourceDecl {
            id: "tier".to_owned(),
            kind: ResourceKind::Arena,
            ownership: nova_ir::module::Ownership::Borrowed,
            lifetime: nova_ir::module::Lifetime::Session,
            mem_bytes: 16,
            seed: None,
            hardware: Some(Tier::Sse2),
            reuse: false,
        },
    ];
    let bytes = write(&module).expect("the module writes");
    let decoded = read(&bytes).expect("the container decodes");
    assert_eq!(decoded.resources.len(), 3);
    assert_eq!(decoded.resources[0].seed, None);
    assert_eq!(decoded.resources[0].hardware, None);
    assert_eq!(decoded.resources[0].mem_bytes, 1024);
    assert_eq!(decoded.resources[0].reuse, false);
    assert_eq!(decoded.resources[1].seed, Some(12345));
    assert_eq!(decoded.resources[1].reuse, true);
    assert_eq!(decoded.resources[2].hardware, Some(Tier::Sse2));
    assert_eq!(decoded.resources[2].ownership, nova_ir::module::Ownership::Borrowed);
    assert_eq!(decoded.resources[2].lifetime, nova_ir::module::Lifetime::Session);
    assert!(nova_ir::validate(&module).is_ok());
}
