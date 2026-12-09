//! The `.nir` container writer.
//!
//! Produces the canonical bytes of a module: header, section table,
//! payload, all CRCs. Every section is aligned to eight bytes; the
//! header's checksum covers the twenty-eight bytes preceding it; the
//! final `CHECKSUM` section covers every byte before it.
//!
//! Writing a module is only possible from a module that [`validate`]
//! accepts — writing anything else would be producing a container the
//! reader is not obligated to accept, and that is not this writer's job.

use nova_errors::Diagnostic;

use crate::crc32c::crc32c;
use crate::module::{Module, SCHEMA_VERSION};
use crate::ops::OPERATIONS;
use crate::regions::RegionKind;
use crate::types::{Dimension, Element, IrType, Scalar};
use crate::validate::validate;

/// The container's format major version.
pub const NIR_FORMAT_MAJOR: u16 = 1;
/// The container's format minor version.
pub const NIR_FORMAT_MINOR: u16 = 0;

const HEADER_SIZE: usize = 32;
const SECTION_ENTRY_SIZE: usize = 32;
const MAGIC: [u8; 4] = *b"NIR\x01";
const ENDIANNESS: [u8; 4] = [1, 2, 3, 4];

// Section type ids (`spec/ir/nir-format.md` §5.1).
const TYPE_META: u16 = 1;
const TYPE_SCHEMA_VERSIONS: u16 = 2;
const TYPE_TYPES: u16 = 3;
const TYPE_CONSTS: u16 = 4;
const TYPE_FUNCS: u16 = 5;
const TYPE_RESOURCES: u16 = 6;
const TYPE_EXTERNS: u16 = 7;
const TYPE_CAPABILITIES: u16 = 8;
const TYPE_DEBUG: u16 = 9;
const TYPE_CHECKSUM: u16 = 10;

const FLAG_DEBUG_SECTIONS_PRESENT: u32 = 1 << 0;
const FLAG_MANDATORY: u32 = 1 << 0;
const FLAG_EMPTY: u32 = 1 << 1;

fn write_string(out: &mut Vec<u8>, value: &str) {
    let bytes = value.as_bytes();
    out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn write_effect_bitmask(effects: &std::collections::BTreeSet<nova_types::Effect>) -> u16 {
    let mut mask = 0u16;
    for effect in effects {
        let index = match effect {
            nova_types::Effect::Pure => 0,
            nova_types::Effect::Mem => 1,
            nova_types::Effect::Io => 2,
            nova_types::Effect::Fs => 3,
            nova_types::Effect::Net => 4,
            nova_types::Effect::Unsafe => 5,
        };
        mask |= 1 << index;
    }
    mask
}

fn write_ir_type(out: &mut Vec<u8>, ty: &IrType) {
    match ty {
        IrType::Scalar(scalar) => {
            out.extend_from_slice(&3u16.to_le_bytes());
            let code = Scalar::ALL.iter().position(|s| s == scalar).expect("scalar registered");
            out.extend_from_slice(&(code as u16).to_le_bytes());
        }
        IrType::Tensor { element, shape } => {
            out.extend_from_slice(&1u16.to_le_bytes());
            let code = Element::ALL.iter().position(|e| e == element).expect("element registered") as u8;
            out.push(code);
            out.push(u8::try_from(shape.rank.unwrap_or(0)).expect("rank fits"));
            match shape.rank {
                Some(_) => {
                    for dim in &shape.dims {
                        match dim {
                            Dimension::Concrete(n) => out.extend_from_slice(&n.to_le_bytes()),
                            Dimension::Symbolic(symbol) => {
                                // Symbolic dims are serialised as a marker.
                                out.extend_from_slice(&0xFFFF_FFFF_FFFF_FFFEu64.to_le_bytes());
                                out.extend_from_slice(&(u64::from(*symbol as u8)).to_le_bytes());
                            }
                        }
                    }
                }
                None => {}
            }
        }
        IrType::Buffer { element } => {
            out.extend_from_slice(&2u16.to_le_bytes());
            let code = Element::ALL.iter().position(|e| e == element).expect("element registered") as u8;
            out.push(code);
        }
        IrType::Str => out.extend_from_slice(&7u16.to_le_bytes()),
        IrType::Model => out.extend_from_slice(&4u16.to_le_bytes()),
        IrType::Tokenizer => out.extend_from_slice(&5u16.to_le_bytes()),
        IrType::Dataset => out.extend_from_slice(&6u16.to_le_bytes()),
        IrType::Fn { params, result } => {
            out.extend_from_slice(&8u16.to_le_bytes());
            out.extend_from_slice(&(params.len() as u16).to_le_bytes());
            for param in params {
                write_ir_type(out, param);
            }
            write_ir_type(out, result);
        }
        IrType::Option(inner) => {
            out.extend_from_slice(&9u16.to_le_bytes());
            write_ir_type(out, inner);
        }
        IrType::Result { ok, err } => {
            out.extend_from_slice(&10u16.to_le_bytes());
            write_ir_type(out, ok);
            write_ir_type(out, err);
        }
    }
}

fn write_region(out: &mut Vec<u8>, region: &crate::module::Region) {
    let kind_code = match region.kind {
        RegionKind::TensorGraph => 0u16,
        RegionKind::ControlRegion => 1,
        RegionKind::TrainLoop => 2,
        RegionKind::Orchestration => 3,
        RegionKind::DataSource => 4,
        RegionKind::Safepoint => 5,
    };
    out.extend_from_slice(&kind_code.to_le_bytes());
    match region.bound {
        Some(bound) => out.extend_from_slice(&bound.to_le_bytes()),
        None => out.extend_from_slice(&u64::MAX.to_le_bytes()),
    }
    let mem = region.budget.mem_bytes.unwrap_or(u64::MAX);
    let ops = region.budget.ops.unwrap_or(u64::MAX);
    let threads = region.budget.threads.unwrap_or(u32::MAX);
    let wall = region.budget.wall_ms.unwrap_or(u64::MAX);
    out.extend_from_slice(&mem.to_le_bytes());
    out.extend_from_slice(&ops.to_le_bytes());
    out.extend_from_slice(&threads.to_le_bytes());
    out.extend_from_slice(&wall.to_le_bytes());
    out.extend_from_slice(&(region.ops.len() as u32).to_le_bytes());
    for op in &region.ops {
        let bytes = op.op_id.as_bytes();
        out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(&(op.operands.len() as u32).to_le_bytes());
        for id in &op.operands {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(op.results.len() as u32).to_le_bytes());
        for id in &op.results {
            out.extend_from_slice(&id.to_le_bytes());
        }
    }
    out.extend_from_slice(&(region.regions.len() as u32).to_le_bytes());
    for child in &region.regions {
        write_region(out, child);
    }
    match &region.contents {
        Some(contents) => {
            out.push(1);
            out.extend_from_slice(&(contents.len() as u32).to_le_bytes());
            out.extend_from_slice(contents);
        }
        None => out.push(0),
    }
}

fn write_consts(out: &mut Vec<u8>, module: &Module) {
    for constant in &module.consts {
        out.extend_from_slice(&constant.const_id.to_le_bytes());
        out.extend_from_slice(&constant.type_id.to_le_bytes());
        // Element tag follows the type, not stored. Store raw element=0 for inline bytes.
        out.push(0);
        // flags: bit0 = inline
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(constant.bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&constant.bytes);
    }
}

fn write_funcs(out: &mut Vec<u8>, module: &Module) {
    for function in &module.functions {
        out.extend_from_slice(&function.func_id.to_le_bytes());
        let name = function.name.as_bytes();
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name);
        let signature = function.params.first().copied().unwrap_or(u32::MAX);
        out.extend_from_slice(&signature.to_le_bytes());
        // effects register: bitmask from function.effects
        out.extend_from_slice(&write_effect_bitmask(&function.effects).to_le_bytes());
        // param and result type lists
        out.extend_from_slice(&(function.params.len() as u32).to_le_bytes());
        for id in &function.params {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out.extend_from_slice(&(function.results.len() as u32).to_le_bytes());
        for id in &function.results {
            out.extend_from_slice(&id.to_le_bytes());
        }
        // region tree
        out.extend_from_slice(&(function.regions.len() as u32).to_le_bytes());
        for region in &function.regions {
            write_region(out, region);
        }
    }
}

fn write_resources(out: &mut Vec<u8>, module: &Module) {
    for resource in &module.resources {
        out.extend_from_slice(&(crate::value::ResourceKind::ALL
            .iter()
            .position(|kind| *kind == resource.kind)
            .expect("kind registered") as u8)
            .to_le_bytes());
        out.push(match resource.ownership {
            crate::module::Ownership::Owned => 0,
            crate::module::Ownership::Borrowed => 1,
        });
        out.push(match resource.lifetime {
            crate::module::Lifetime::Module => 0,
            crate::module::Lifetime::Session => 1,
            crate::module::Lifetime::TrainLoop => 2,
        });
        out.extend_from_slice(&resource.mem_bytes.to_le_bytes());
        out.push(u8::from(resource.reuse));
        match resource.seed {
            Some(seed) => {
                out.push(1);
                out.extend_from_slice(&seed.to_le_bytes());
            }
            None => out.push(0),
        }
        match resource.hardware {
            Some(tier) => {
                out.push(1);
                out.push(tier.rank());
            }
            None => out.push(0),
        }
    }
}

fn write_externs(out: &mut Vec<u8>, module: &Module) {
    for (index, extern_ref) in module.externs.iter().enumerate() {
        out.extend_from_slice(&(index as u32).to_le_bytes());
        let kind = match extern_ref.kind {
            crate::module::ExternKind::Model => 0u8,
            crate::module::ExternKind::Tokenizer => 1,
            crate::module::ExternKind::Dataset => 2,
            crate::module::ExternKind::Optimizer => 3,
        };
        out.push(kind);
        let artefact_id = extern_ref.artefact_id.as_bytes();
        out.extend_from_slice(&(artefact_id.len() as u16).to_le_bytes());
        out.extend_from_slice(artefact_id);
        let hash_alg = extern_ref.hash_alg.as_bytes();
        out.extend_from_slice(&(hash_alg.len() as u16).to_le_bytes());
        out.extend_from_slice(hash_alg);
        let hash = extern_ref.hash.as_bytes();
        out.extend_from_slice(&(hash.len() as u16).to_le_bytes());
        out.extend_from_slice(hash);
        let version = extern_ref.version.as_bytes();
        out.extend_from_slice(&(version.len() as u16).to_le_bytes());
        out.extend_from_slice(version);
        out.extend_from_slice(&extern_ref.size_bytes.to_le_bytes());
        match &extern_ref.uri_hint {
            Some(hint) => {
                out.push(1);
                write_string(out, hint);
            }
            None => out.push(0),
        }
    }
}

fn serialize_section(type_id: u16, module: &Module) -> Vec<u8> {
    let mut out = Vec::new();
    match type_id {
        TYPE_META => {
            let entries: [(u16, &str); 5] = [
                (0, &module.meta.producer),
                (1, &module.meta.toolchain_version),
                (2, &module.meta.name),
                (3, module.meta.request_id.as_deref().unwrap_or("")),
                (4, &module.meta.ir_schema_version),
            ];
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (id, value) in entries {
                out.extend_from_slice(&id.to_le_bytes());
                write_string(&mut out, value);
            }
        }
        TYPE_SCHEMA_VERSIONS => {
            // key_id, major, minor — in key order, carrying the module's
            // recorded versions, not the reader's defaults (§10).
            fn parse_version(value: &str) -> (u16, u16) {
                let mut parts = value.split('.');
                let major = parts.next().and_then(|part| part.parse::<u16>().ok()).unwrap_or(0);
                let minor = parts.next().and_then(|part| part.parse::<u16>().ok()).unwrap_or(0);
                (major, minor)
            }
            let versions = &module.schema_versions;
            let (a, b) = parse_version(&versions.ir_schema_version);
            let (c, d) = parse_version(&versions.request_schema_version);
            let (e, f) = parse_version(&versions.type_system_version);
            let (g, h) = parse_version(&versions.effect_set_version);
            let (i, j) = parse_version(&versions.resource_descriptor_version);
            let (k, l) = parse_version(&versions.codegen_abi_version);
            let entries = [
                (0u16, a, b),
                (1, c, d),
                (2, e, f),
                (3, g, h),
                (4, i, j),
                (5, k, l),
            ];
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (key, major, minor) in entries {
                out.extend_from_slice(&key.to_le_bytes());
                out.extend_from_slice(&major.to_le_bytes());
                out.extend_from_slice(&minor.to_le_bytes());
            }
        }
        TYPE_TYPES => {
            out.extend_from_slice(&(module.types.len() as u32).to_le_bytes());
            for (index, ty) in module.types.iter().enumerate() {
                out.extend_from_slice(&(index as u32).to_le_bytes());
                write_ir_type(&mut out, ty);
            }
        }
        TYPE_CONSTS => {
            out.extend_from_slice(&(module.consts.len() as u32).to_le_bytes());
            write_consts(&mut out, module);
        }
        TYPE_FUNCS => {
            out.extend_from_slice(&(module.functions.len() as u32).to_le_bytes());
            write_funcs(&mut out, module);
        }
        TYPE_RESOURCES => {
            out.extend_from_slice(&(module.resources.len() as u32).to_le_bytes());
            write_resources(&mut out, module);
        }
        TYPE_EXTERNS => {
            out.extend_from_slice(&(module.externs.len() as u32).to_le_bytes());
            write_externs(&mut out, module);
        }
        TYPE_CAPABILITIES => {
            out.extend_from_slice(&write_effect_bitmask(&module.capabilities.effects).to_le_bytes());
            out.push(module.capabilities.hardware_min_tier.rank());
            out.extend_from_slice(&module.capabilities.budget_mem_bytes.to_le_bytes());
            write_string(&mut out, &module.capabilities.binds_to);
        }
        TYPE_DEBUG => {
            let debug = module.debug.as_ref().expect("debug section only written when present");
            out.extend_from_slice(&(debug.notes.len() as u32).to_le_bytes());
            for note in &debug.notes {
                write_string(&mut out, note);
            }
            // Provenance block: a count followed by the records, in the
            // order the producer stored them. Absent (zero count) when the
            // module carries no provenance; the section is advisory and
            // excluded from every semantic comparison (§6.9, §9 rule 6).
            out.extend_from_slice(&(debug.provenance.len() as u32).to_le_bytes());
            for entry in &debug.provenance {
                out.extend_from_slice(&entry.func_id.to_le_bytes());
                out.extend_from_slice(&entry.op_index.to_le_bytes());
                write_string(&mut out, &entry.request_id);
                write_string(&mut out, &entry.request_path);
                write_string(&mut out, &entry.intent);
            }
        }
        _ => unreachable!("unknown section type"),
    }
    out
}

/// Writes a module to a container's bytes.
///
/// The module is validated first; an invalid module is refused with the
/// validator's diagnostic set (`NOVA8xxx`/`NOVA5xxx` family
/// conversions are *not* performed here — the validator's codes are the
/// contract, and this writer does not mask or rewrite them).
pub fn write(module: &Module) -> Result<Vec<u8>, Vec<Diagnostic>> {
    validate(module)?;

    // Ordered sections: canonical order, CHECKSUM already last.
    let mut order: Vec<u16> = vec![
        TYPE_META,
        TYPE_SCHEMA_VERSIONS,
        TYPE_TYPES,
        TYPE_CONSTS,
        TYPE_FUNCS,
        TYPE_RESOURCES,
        TYPE_EXTERNS,
        TYPE_CAPABILITIES,
    ];
    if module.externs.is_empty() {
        order.retain(|&t| t != TYPE_EXTERNS);
    }
    if module.consts.is_empty() {
        order.retain(|&t| t != TYPE_CONSTS);
    }
    if module.debug.is_some() {
        order.push(TYPE_DEBUG);
    }

    let payloads: Vec<Vec<u8>> = order.iter().map(|&t| serialize_section(t, module)).collect();
    let section_count = payloads.len() + 1;

    // Layout: header + section table + sections, 8-byte aligned.
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&NIR_FORMAT_MAJOR.to_le_bytes());
    out.extend_from_slice(&NIR_FORMAT_MINOR.to_le_bytes());
    out.extend_from_slice(&ENDIANNESS);
    let flags = if module.debug.is_some() { FLAG_DEBUG_SECTIONS_PRESENT } else { 0 };
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(section_count as u32).to_le_bytes());
    out.extend_from_slice(&(HEADER_SIZE as u64).to_le_bytes());
    // header_checksum placeholder; computed below
    out.extend_from_slice(&0u32.to_le_bytes());

    let table_offset = HEADER_SIZE;
    let table_len = section_count * SECTION_ENTRY_SIZE;
    let payload_start = table_offset + table_len;

    // Compute offsets.
    let mut offsets: Vec<usize> = Vec::with_capacity(payloads.len());
    let mut cursor = payload_start;
    for payload in &payloads {
        // Align this section's offset.
        let aligned = (cursor + 7) & !7;
        offsets.push(aligned);
        cursor = aligned + payload.len();
    }
    // The CHECKSUM section (last) also aligned.
    let checksum_offset = (cursor + 7) & !7;
    let checksum_size = 4usize;
    let after_checksum = checksum_offset + checksum_size;

    // Write section table.
    let mut table = Vec::with_capacity(table_len);
    for (index, &type_id) in order.iter().enumerate() {
        let offset = offsets[index];
        let size = payloads[index].len();
        let checksum = crc32c(&payloads[index]);
        let flags = if matches!(type_id, TYPE_META | TYPE_SCHEMA_VERSIONS | TYPE_TYPES | TYPE_FUNCS | TYPE_RESOURCES | TYPE_CAPABILITIES) {
            FLAG_MANDATORY
        } else {
            0
        };
        let flags = if size == 0 { flags | FLAG_EMPTY } else { flags };
        table.extend_from_slice(&(type_id).to_le_bytes());        // name_id == type_id
        table.extend_from_slice(&type_id.to_le_bytes());
        table.extend_from_slice(&flags.to_le_bytes());
        table.extend_from_slice(&(offset as u64).to_le_bytes());
        table.extend_from_slice(&(size as u64).to_le_bytes());
        table.extend_from_slice(&checksum.to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes()); // reserved, zero-filled
    }
    // CHECKSUM entry.
    table.extend_from_slice(&TYPE_CHECKSUM.to_le_bytes());
    table.extend_from_slice(&TYPE_CHECKSUM.to_le_bytes());
    table.extend_from_slice(&FLAG_MANDATORY.to_le_bytes());
    table.extend_from_slice(&(checksum_offset as u64).to_le_bytes());
    table.extend_from_slice(&(checksum_size as u64).to_le_bytes());
    // Placeholder: the CHECKSUM entry's own checksum is CRC32C of the
    // CHECKSUM payload, which is only known after the container digest is
    // computed. It is patched in below, and the container digest is
    // defined over the preceding container with this field set to zero.
    table.extend_from_slice(&0u32.to_le_bytes());
    table.extend_from_slice(&0u32.to_le_bytes()); // reserved, zero-filled

    debug_assert_eq!(table.len(), table_len);
    out.extend_from_slice(&table);

    // Write payloads, padding with zeros.
    for (index, payload) in payloads.iter().enumerate() {
        while out.len() < offsets[index] {
            out.push(0);
        }
        out.extend_from_slice(payload);
    }

    // Patch the header checksum first: CRC32C over the 28 preceding bytes.
    // Everything after this point must cover the patched header.
    let header_crc = crc32c(&out[..28]);
    out[28..32].copy_from_slice(&header_crc.to_le_bytes());

    // Pad to the CHECKSUM section, then store the CRC32C of every byte before it.
    while out.len() < checksum_offset {
        out.push(0);
    }
    let preceding_bytes = crc32c(&out);
    out.extend_from_slice(&preceding_bytes.to_le_bytes());

    // Patch the CHECKSUM section entry's own checksum in the table:
    // CRC32C over the CHECKSUM payload bytes (the stored CRC value).
    let entry_crc = crc32c(&preceding_bytes.to_le_bytes());
    let entry_start = table_offset + (section_count - 1) * SECTION_ENTRY_SIZE;
    out[entry_start + 24..entry_start + 28].copy_from_slice(&entry_crc.to_le_bytes());

    debug_assert_eq!(out.len(), after_checksum);

    Ok(out)
}

// Keep the linter quiet about unused constants when only some are used.
#[allow(dead_code)]
fn _assert_schema_version_stable() {
    assert_eq!(SCHEMA_VERSION, "1.0");
    assert!(OPERATIONS.len() >= 60);
}
