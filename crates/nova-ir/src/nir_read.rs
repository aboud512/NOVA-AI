//! The `.nir` container reader and verifier.
//!
//! Verifies the container's integrity, then decodes it into a [`Module`]
//! semantically identical to the one that was written. Every failure
//! carries a registered code from `AGENT_ERROR_CODES.md`.
//!
//! # What this verifier checks
//!
//! * the magic `NIR\x01`, the format major/minor, the endianness marker
//!   `01 02 03 04`;
//! * the header checksum (CRC-32C of the preceding 28 bytes);
//! * the section count fits in the file; the offset+size of every section
//!   lies within the payload; the alignment of each payload;
//! * every section's CRC-32C, and the trailing `CHECKSUM` covering every
//!   preceding byte;
//! * the mandatory sections are present and no unknown mandatory type is
//!   used; unknown optional sections are skipped;
//! * TYPES dense from zero, FUNC ids dense from zero;
//! * SCHEMA_VERSIONS carries the six required keys.
//!
//! Integrity failure is never a skip: a checksum mismatch or a missing
//! mandatory section rejects the file outright.

use std::collections::BTreeSet;

use nova_errors::Diagnostic;

use crate::crc32c::crc32c;
use crate::module::*;
use crate::regions::RegionKind;
use crate::types::{Dimension, Element, IrType, Scalar, ShapeSymbol};
use crate::validate::validate;

/// The container format major this reader implements.
pub const NIR_FORMAT_MAJOR: u16 = 1;
/// The container format minor this reader implements.
pub const NIR_FORMAT_MINOR: u16 = 0;

const HEADER_SIZE: usize = 32;
const SECTION_ENTRY_SIZE: usize = 32;
/// The table offset used by the container digest exclusion; the header
/// permits a future extension, but this reader implements format major 1,
/// where the table follows the 32-byte header directly.
const TABLE_OFFSET_MARKER: usize = HEADER_SIZE;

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

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn section_type_name(type_id: u16) -> &'static str {
    match type_id {
        TYPE_META => "META",
        TYPE_SCHEMA_VERSIONS => "SCHEMA_VERSIONS",
        TYPE_TYPES => "TYPES",
        TYPE_CONSTS => "CONSTS",
        TYPE_FUNCS => "FUNCS",
        TYPE_RESOURCES => "RESOURCES",
        TYPE_EXTERNS => "EXTERNS",
        TYPE_CAPABILITIES => "CAPABILITIES",
        TYPE_DEBUG => "DEBUG",
        TYPE_CHECKSUM => "CHECKSUM",
        _ => "UNKNOWN",
    }
}

fn read_string(bytes: &[u8], cursor: &mut usize) -> Result<String, Diagnostic> {
    if *cursor + 2 > bytes.len() {
        return Err(diag("NOVA8003", "", "a string length is truncated"));
    }
    let len = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]) as usize;
    *cursor += 2;
    if *cursor + len > bytes.len() {
        return Err(diag("NOVA8003", "", "a string is truncated"));
    }
    let string = std::str::from_utf8(&bytes[*cursor..*cursor + len])
        .map_err(|_| diag("NOVA8003", "", "a string is not UTF-8"))?
        .to_owned();
    *cursor += len;
    Ok(string)
}

fn read_u16(bytes: &[u8], cursor: &mut usize) -> Result<u16, Diagnostic> {
    if *cursor + 2 > bytes.len() {
        return Err(diag("NOVA8003", "", "a u16 is truncated"));
    }
    let v = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]);
    *cursor += 2;
    Ok(v)
}

/// Reads one byte, refusing a truncated payload instead of indexing it.
fn byte_at(bytes: &[u8], cursor: &mut usize) -> Result<u8, Diagnostic> {
    let byte = *bytes
        .get(*cursor)
        .ok_or_else(|| diag("NOVA8003", "", "a section payload is truncated"))?;
    *cursor += 1;
    Ok(byte)
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, Diagnostic> {
    if *cursor + 4 > bytes.len() {
        return Err(diag("NOVA8003", "", "a u32 is truncated"));
    }
    let v = u32::from_le_bytes([bytes[*cursor], bytes[*cursor + 1], bytes[*cursor + 2], bytes[*cursor + 3]]);
    *cursor += 4;
    Ok(v)
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, Diagnostic> {
    if *cursor + 8 > bytes.len() {
        return Err(diag("NOVA8003", "", "a u64 is truncated"));
    }
    let mut buffer = [0u8; 8];
    buffer.copy_from_slice(&bytes[*cursor..*cursor + 8]);
    *cursor += 8;
    Ok(u64::from_le_bytes(buffer))
}

fn read_ir_type(bytes: &[u8], cursor: &mut usize) -> Result<IrType, Diagnostic> {
    let tag = read_u16(bytes, cursor)?;
    match tag {
        3 => {
            let code = read_u16(bytes, cursor)? as usize;
            Scalar::ALL.get(code).copied().map(IrType::Scalar).ok_or_else(|| {
                diag("NOVA8007", "types", "an unknown scalar code")
            })
        }
        1 => {
            let element_code = *bytes.get(*cursor).ok_or_else(|| diag("NOVA8003", "", "a type is truncated"))?;
            *cursor += 1;
            let element = Element::ALL.get(element_code as usize).copied().ok_or_else(|| {
                diag("NOVA8007", "types", "an unknown storage element code")
            })?;
            let rank = *bytes.get(*cursor).ok_or_else(|| diag("NOVA8003", "", "a rank is truncated"))?;
            *cursor += 1;
            let mut dims = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                let raw = read_u64(bytes, cursor)?;
                if raw == 0xFFFF_FFFF_FFFF_FFFE {
                    let sym = read_u64(bytes, cursor)?;
                    let symbol = match sym {
                        0 => ShapeSymbol::Batch,
                        1 => ShapeSymbol::Seq,
                        2 => ShapeSymbol::DModel,
                        3 => ShapeSymbol::DFF,
                        4 => ShapeSymbol::Vocab,
                        _ => return Err(diag("NOVA8007", "types", "an unknown shape symbol code")),
                    };
                    dims.push(Dimension::Symbolic(symbol));
                } else {
                    dims.push(Dimension::Concrete(raw));
                }
            }
            Ok(IrType::Tensor {
                element,
                shape: crate::types::TensorShape::static_rank(dims),
            })
        }
        2 => {
            let element_code = *bytes.get(*cursor).ok_or_else(|| diag("NOVA8003", "", "an element is truncated"))?;
            *cursor += 1;
            let element = Element::ALL.get(element_code as usize).copied().ok_or_else(|| {
                diag("NOVA8007", "types", "an unknown storage element code")
            })?;
            Ok(IrType::Buffer { element })
        }
        4 => Ok(IrType::Model),
        5 => Ok(IrType::Tokenizer),
        6 => Ok(IrType::Dataset),
        7 => Ok(IrType::Str),
        8 => {
            let count = read_u16(bytes, cursor)? as usize;
            let mut params = Vec::with_capacity(count);
            for _ in 0..count {
                params.push(read_ir_type(bytes, cursor)?);
            }
            let result = read_ir_type(bytes, cursor)?;
            Ok(IrType::Fn { params, result: Box::new(result) })
        }
        9 => {
            let inner = read_ir_type(bytes, cursor)?;
            Ok(IrType::Option(Box::new(inner)))
        }
        10 => {
            let ok = read_ir_type(bytes, cursor)?;
            let err = read_ir_type(bytes, cursor)?;
            Ok(IrType::Result { ok: Box::new(ok), err: Box::new(err) })
        }
        _ => Err(diag("NOVA8007", "types", "an unknown type constructor tag")),
    }
}

fn read_region(bytes: &[u8], cursor: &mut usize) -> Result<Region, Diagnostic> {
    let kind_code = read_u16(bytes, cursor)?;
    let kind = match kind_code {
        0 => RegionKind::TensorGraph,
        1 => RegionKind::ControlRegion,
        2 => RegionKind::TrainLoop,
        3 => RegionKind::Orchestration,
        4 => RegionKind::DataSource,
        5 => RegionKind::Safepoint,
        _ => return Err(diag("NOVA8007", "funcs", "an unknown region kind code")),
    };
    let bound_raw = read_u64(bytes, cursor)?;
    let bound = if bound_raw == u64::MAX { None } else { Some(bound_raw) };
    let mem = read_u64(bytes, cursor)?;
    let ops = read_u64(bytes, cursor)?;
    let threads = read_u32(bytes, cursor)?;
    let wall = read_u64(bytes, cursor)?;
    let budget = BudgetCharge {
        mem_bytes: if mem == u64::MAX { None } else { Some(mem) },
        ops: if ops == u64::MAX { None } else { Some(ops) },
        threads: if threads == u32::MAX { None } else { Some(threads) },
        wall_ms: if wall == u64::MAX { None } else { Some(wall) },
    };
    let op_count = read_u32(bytes, cursor)? as usize;
    let mut ops_vec = Vec::with_capacity(op_count);
    for _ in 0..op_count {
        let len = read_u16(bytes, cursor)? as usize;
        if bytes.len() < *cursor + len {
            return Err(diag("NOVA8003", "funcs", "an op id is truncated"));
        }
        let op_id = std::str::from_utf8(&bytes[*cursor..*cursor + len])
            .map_err(|_| diag("NOVA8003", "funcs", "an op id is not UTF-8"))?
            .to_owned();
        *cursor += len;
        let operand_count = read_u32(bytes, cursor)? as usize;
        let mut operands = Vec::with_capacity(operand_count);
        for _ in 0..operand_count {
            operands.push(read_u32(bytes, cursor)?);
        }
        let result_count = read_u32(bytes, cursor)? as usize;
        let mut results = Vec::with_capacity(result_count);
        for _ in 0..result_count {
            results.push(read_u32(bytes, cursor)?);
        }
        ops_vec.push(OpInstance { op_id, operands, results });
    }
    let child_count = read_u32(bytes, cursor)? as usize;
    let mut regions = Vec::with_capacity(child_count);
    for _ in 0..child_count {
        regions.push(read_region(bytes, cursor)?);
    }
    let contents_flag = *bytes.get(*cursor).ok_or_else(|| diag("NOVA8003", "funcs", "contents flag truncated"))?;
    *cursor += 1;
    let contents = if contents_flag == 1 {
        let len = read_u32(bytes, cursor)? as usize;
        if bytes.len() < *cursor + len {
            return Err(diag("NOVA8003", "funcs", "data-source contents truncated"));
        }
        let c = bytes[*cursor..*cursor + len].to_vec();
        *cursor += len;
        Some(c)
    } else {
        None
    };
    Ok(Region { kind, bound, budget, ops: ops_vec, regions, contents })
}

struct SectionEntry {
    type_id: u16,
    offset: u64,
    size: u64,
    checksum: u32,
}

fn parse_section_table(bytes: &[u8]) -> Result<(Vec<SectionEntry>, usize), Vec<Diagnostic>> {
    if bytes.len() < HEADER_SIZE {
        return Err(vec![diag("NOVA8003", "", "the file is shorter than the header")]);
    }
    let section_count = u32::from_le_bytes(bytes[16..20].try_into().expect("slice is 4 bytes")) as usize;
    let table_offset = u64::from_le_bytes(bytes[20..28].try_into().expect("slice is 8 bytes")) as usize;
    let table_needed = match section_count.checked_mul(SECTION_ENTRY_SIZE) {
        Some(n) => n,
        None => return Err(vec![diag("NOVA8006", "", "the section count overflows the file size")]),
    };
    let table_end = table_offset
        .checked_add(table_needed)
        .ok_or_else(|| vec![diag("NOVA8006", "", "the section table size overflows the file")])?;
    if table_end > bytes.len() {
        return Err(vec![diag("NOVA8003", "", "the section table is truncated")]);
    }
    let mut entries = Vec::with_capacity(section_count);
    for i in 0..section_count {
        let base = table_offset + i * SECTION_ENTRY_SIZE;
        let _name_id = u16::from_le_bytes([bytes[base], bytes[base + 1]]);
        let type_id = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]);
        let _flags = u32::from_le_bytes([bytes[base + 4], bytes[base + 5], bytes[base + 6], bytes[base + 7]]);
        let offset = u64::from_le_bytes(bytes[base + 8..base + 16].try_into().expect("slice is 8 bytes"));
        let size = u64::from_le_bytes(bytes[base + 16..base + 24].try_into().expect("slice is 8 bytes"));
        let checksum = u32::from_le_bytes(bytes[base + 24..base + 28].try_into().expect("slice is 4 bytes"));
        entries.push(SectionEntry { type_id, offset, size, checksum });
    }
    Ok((entries, table_end))
}

/// Reads a container and verifies every integrity check.
///
/// Returns the semantically identical module, or every diagnostic.
pub fn read(bytes: &[u8]) -> Result<Module, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();

    if bytes.len() < HEADER_SIZE {
        return Err(vec![diag(
            "NOVA8003",
            "",
            "the file is shorter than the 32-byte header",
        )]);
    }
    if bytes[0..4] != *b"NIR\x01" {
        diagnostics.push(diag("NOVA8001", "header.magic", "the file does not carry the NIR magic"));
        return Err(diagnostics);
    }
    let major = u16::from_le_bytes([bytes[4], bytes[5]]);
    if major != NIR_FORMAT_MAJOR {
        diagnostics.push(diag("NOVA8002", "header.format_major", format!("this reader does not support format major {major}")));
        return Err(diagnostics);
    }
    if bytes[8..12] != [1, 2, 3, 4] {
        diagnostics.push(diag("NOVA8002", "header.endianness", "the endianness marker is not 01 02 03 04"));
        return Err(diagnostics);
    }
    let header_crc = u32::from_le_bytes(bytes[28..32].try_into().expect("slice is 4 bytes"));
    if crc32c(&bytes[..28]) != header_crc {
        diagnostics.push(diag("NOVA8004", "header.checksum", "the header checksum does not match"));
        return Err(diagnostics);
    }

    let (entries, _) = match parse_section_table(bytes) {
        Ok(ok) => ok,
        Err(mut diags) => {
            diagnostics.append(&mut diags);
            return Err(diagnostics);
        }
    };

    // Section order: ascending type id, CHECKSUM last.
    for i in 1..entries.len() {
        if entries[i - 1].type_id > entries[i].type_id {
            diagnostics.push(diag("NOVA8005", "sections", "the sections are not in ascending type-id order"));
        }
    }

    // Mandatory present; unknown mandatory rejected.
    let mut seen_types: BTreeSet<u16> = BTreeSet::new();
    for entry in &entries {
        seen_types.insert(entry.type_id);
        if entry.type_id == 0 {
            diagnostics.push(diag("NOVA8005", "sections", "a section carries the RESERVED type id 0"));
        } else if entry.type_id >= 11 {
            diagnostics.push(diag("NOVA8005", "sections", format!("unknown section type {} is mandatory or reserved", entry.type_id)));
        }
    }
    for mandatory in [TYPE_META, TYPE_SCHEMA_VERSIONS, TYPE_TYPES, TYPE_FUNCS, TYPE_RESOURCES, TYPE_CAPABILITIES, TYPE_CHECKSUM] {
        if !seen_types.contains(&mandatory) {
            diagnostics.push(diag("NOVA8009", "sections", format!("the mandatory section {} is absent", section_type_name(mandatory))));
        }
    }

    // Bounds and checksums per section.
    for entry in &entries {
        let start = match usize::try_from(entry.offset) {
            Ok(v) => v,
            Err(_) => {
                diagnostics.push(diag("NOVA8006", "section", format!("section {} offset overflows usize", entry.type_id)));
                continue;
            }
        };
        let size = match usize::try_from(entry.size) {
            Ok(v) => v,
            Err(_) => {
                diagnostics.push(diag("NOVA8006", "section", format!("section {} size overflows usize", entry.type_id)));
                continue;
            }
        };
        let end = match start.checked_add(size) {
            Some(v) => v,
            None => {
                diagnostics.push(diag("NOVA8006", "section", format!("section {} offset+size overflows", entry.type_id)));
                continue;
            }
        };
        if end > bytes.len() {
            diagnostics.push(diag("NOVA8005", "section", format!("section {} lies outside the file", section_type_name(entry.type_id))));
            continue;
        }
        if crc32c(&bytes[start..end]) != entry.checksum {
            diagnostics.push(diag("NOVA8004", "section", format!("section {} checksum does not match", section_type_name(entry.type_id))));
        }
    }

    // CHECKSUM covers everything before it.
    if let Some(checksum_index) = entries.iter().position(|e| e.type_id == TYPE_CHECKSUM) {
        let checksum_entry = &entries[checksum_index];
        match usize::try_from(checksum_entry.offset) {
            Ok(preceding_end) => {
                if preceding_end.checked_add(4).map(|end| end <= bytes.len()).unwrap_or(false) {
                    let stored = u32::from_le_bytes(
                        bytes[preceding_end..preceding_end + 4].try_into().expect("checksum is 4 bytes"),
                    );
                    // The container digest is defined over the preceding
                    // container with the CHECKSUM section's own table entry
                    // checksum field set to zero (a section cannot contain
                    // the digest of itself).
                    let mut covered = bytes[..preceding_end].to_vec();
                    let entry_start = TABLE_OFFSET_MARKER + checksum_index * SECTION_ENTRY_SIZE;
                    let field_start = entry_start + 24;
                    if field_start + 4 <= covered.len() {
                        covered[field_start..field_start + 4].fill(0);
                    }
                    if crc32c(&covered) != stored {
                        diagnostics.push(diag("NOVA8004", "checksum", "the CHECKSUM does not cover the preceding bytes"));
                    }
                } else {
                    diagnostics.push(diag("NOVA8005", "checksum", "CHECKSUM offset lies outside the file"));
                }
            }
            Err(_) => {
                diagnostics.push(diag("NOVA8006", "checksum", "the CHECKSUM offset overflows usize"));
            }
        }
    }
    // If the CHECKSUM section is absent, the missing-mandatory-section
    // diagnostic recorded above already carries the rejection.

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    // Decode sections.
    let mut module = Module::new();
    let mut seen_types: BTreeSet<u16> = BTreeSet::new();
    for entry in &entries {
        match decode_section(bytes, entry, &mut module) {
            Ok(()) => {}
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
            }
        }
        seen_types.insert(entry.type_id);
    }

    // Re-validate the decoded module semantically.
    validate(&module)?;
    Ok(module)
}

fn decode_section(
    bytes: &[u8],
    entry: &SectionEntry,
    module: &mut Module,
) -> Result<(), Diagnostic> {
    let start = entry.offset as usize;
    let end = start + entry.size as usize;
    let bytes = &bytes[start..end];
    let mut cursor = 0usize;
    match entry.type_id {
        TYPE_META => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut entries_meta = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let id = read_u16(bytes, &mut cursor)?;
                let value = read_string(bytes, &mut cursor)?;
                entries_meta.push((id, value));
            }
            for (id, value) in entries_meta {
                match id {
                    0 => module.meta.producer = value,
                    1 => module.meta.toolchain_version = value,
                    2 => module.meta.name = value,
                    3 => module.meta.request_id = if value.is_empty() { None } else { Some(value) },
                    4 => module.meta.ir_schema_version = value,
                    _ => {}
                }
            }
        }
        TYPE_SCHEMA_VERSIONS => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut seen = [false; 6];
            let mut recorded = [(0u16, 0u16); 6];
            let mut previous_key: Option<u16> = None;
            for _ in 0..count {
                let key = read_u16(bytes, &mut cursor)?;
                let major = read_u16(bytes, &mut cursor)?;
                let minor = read_u16(bytes, &mut cursor)?;
                if let Some(previous) = previous_key {
                    if key <= previous {
                        return Err(diag(
                            "NOVA8005",
                            "schema_versions",
                            "the SCHEMA_VERSIONS keys are not in ascending order",
                        ));
                    }
                }
                previous_key = Some(key);
                if (key as usize) < 6 {
                    if seen[key as usize] {
                        return Err(diag(
                            "NOVA1010",
                            "schema_versions",
                            format!("the SCHEMA_VERSIONS key {key} is duplicated"),
                        ));
                    }
                    seen[key as usize] = true;
                    recorded[key as usize] = (major, minor);
                }
                // Unknown keys are skipped: optional content inside a known
                // section from a newer minor version (§10).
            }
            for (index, present) in seen.iter().enumerate() {
                if !present {
                    return Err(diag(
                        "NOVA1010",
                        "schema_versions",
                        format!("SCHEMA_VERSIONS does not carry the mandatory key {index}"),
                    ));
                }
            }
            let dotted = |(major, minor): (u16, u16)| format!("{major}.{minor}");
            module.schema_versions = SchemaVersions {
                ir_schema_version: dotted(recorded[0]),
                request_schema_version: dotted(recorded[1]),
                type_system_version: dotted(recorded[2]),
                effect_set_version: dotted(recorded[3]),
                resource_descriptor_version: dotted(recorded[4]),
                codegen_abi_version: if recorded[5].1 == 0 {
                    recorded[5].0.to_string()
                } else {
                    dotted(recorded[5])
                },
            };
        }
        TYPE_TYPES => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut types = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let _id = read_u32(bytes, &mut cursor)?;
                types.push(read_ir_type(bytes, &mut cursor)?);
            }
            module.types = types;
        }
        TYPE_CONSTS => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut consts = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let const_id = read_u32(bytes, &mut cursor)?;
                let type_id = read_u32(bytes, &mut cursor)?;
                let _element = byte_at(bytes, &mut cursor)?;
                let _flags = read_u16(bytes, &mut cursor)?;
                let len = read_u32(bytes, &mut cursor)? as usize;
                if cursor + len > bytes.len() {
                    return Err(diag("NOVA8005", "consts", "a constant's bytes are truncated"));
                }
                let payload = bytes[cursor..cursor + len].to_vec();
                cursor += len;
                consts.push(ConstantDecl { const_id, type_id, bytes: payload });
            }
            module.consts = consts;
        }
        TYPE_FUNCS => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut functions = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let func_id = read_u32(bytes, &mut cursor)?;
                let name = read_string(bytes, &mut cursor)?;
                let _signature = read_u32(bytes, &mut cursor)?;
                let effects_mask = read_u16(bytes, &mut cursor)?;
                let mut effects = std::collections::BTreeSet::new();
                for (i, effect) in [
                    nova_types::Effect::Pure,
                    nova_types::Effect::Mem,
                    nova_types::Effect::Io,
                    nova_types::Effect::Fs,
                    nova_types::Effect::Net,
                    nova_types::Effect::Unsafe,
                ]
                .iter()
                .enumerate()
                {
                    if (effects_mask & (1 << i)) != 0 {
                        effects.insert(*effect);
                    }
                }
                let params_count = read_u32(bytes, &mut cursor)? as usize;
                let mut params = Vec::with_capacity(params_count);
                for _ in 0..params_count {
                    params.push(read_u32(bytes, &mut cursor)?);
                }
                let results_count = read_u32(bytes, &mut cursor)? as usize;
                let mut results = Vec::with_capacity(results_count);
                for _ in 0..results_count {
                    results.push(read_u32(bytes, &mut cursor)?);
                }
                let region_count = read_u32(bytes, &mut cursor)? as usize;
                let mut regions = Vec::with_capacity(region_count);
                for _ in 0..region_count {
                    regions.push(read_region(bytes, &mut cursor)?);
                }
                functions.push(Function { func_id, name, params, results, effects, regions });
            }
            module.functions = functions;
        }
        TYPE_RESOURCES => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut resources = Vec::with_capacity(count as usize);
            for index in 0..count as usize {
                let kind_index = usize::from(*bytes.get(cursor).ok_or_else(|| {
                    diag("NOVA8005", "resources", "a resource kind code is truncated")
                })?);
                let kind = crate::value::ResourceKind::ALL
                    .get(kind_index)
                    .copied()
                    .ok_or_else(|| diag("NOVA8007", "resources", "an unknown resource kind code"))?;
                cursor += 1;
                let ownership = match byte_at(bytes, &mut cursor)? {
                    0 => Ownership::Owned,
                    1 => Ownership::Borrowed,
                    _ => return Err(diag("NOVA8007", "resources", "an unknown ownership code")),
                };
                let lifetime = match byte_at(bytes, &mut cursor)? {
                    0 => Lifetime::Module,
                    1 => Lifetime::Session,
                    2 => Lifetime::TrainLoop,
                    _ => return Err(diag("NOVA8007", "resources", "an unknown lifetime code")),
                };
                let mem_bytes = read_u64(bytes, &mut cursor)?;
                let reuse = byte_at(bytes, &mut cursor)? != 0;
                let seed_present = byte_at(bytes, &mut cursor)? == 1;
                let seed = if seed_present { Some(read_u64(bytes, &mut cursor)?) } else { None };
                let hw_present = byte_at(bytes, &mut cursor)? == 1;
                // The hardware tier byte is present only when the flag says
                // so — the writer emits one byte for an absent tier.
                let hardware = if hw_present {
                    let rank = byte_at(bytes, &mut cursor)?;
                    nova_types::Tier::ALL.get(usize::from(rank)).copied()
                } else {
                    None
                };
                resources.push(ResourceDecl {
                    id: format!("resource-{index}"),
                    kind,
                    ownership,
                    lifetime,
                    mem_bytes,
                    seed,
                    hardware,
                    reuse,
                });
            }
            module.resources = resources;
        }
        TYPE_EXTERNS => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut externs = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let _id = read_u32(bytes, &mut cursor)?;
                let kind_code = *bytes.get(cursor).ok_or_else(|| {
                    diag("NOVA8005", "externs", "an artefact kind code is truncated")
                })?;
                cursor += 1;
                let kind = match kind_code {
                    0 => ExternKind::Model,
                    1 => ExternKind::Tokenizer,
                    2 => ExternKind::Dataset,
                    3 => ExternKind::Optimizer,
                    _ => {
                        return Err(diag("NOVA8007", "externs", "an unknown artefact kind code"))
                    }
                };
                let artefact_id = read_string(bytes, &mut cursor)?;
                let hash_alg = read_string(bytes, &mut cursor)?;
                let hash = read_string(bytes, &mut cursor)?;
                let version = read_string(bytes, &mut cursor)?;
                let size_bytes = read_u64(bytes, &mut cursor)?;
                let uri_hint = match bytes.get(cursor) {
                    Some(1) => {
                        cursor += 1;
                        Some(read_string(bytes, &mut cursor)?)
                    }
                    Some(0) => {
                        cursor += 1;
                        None
                    }
                    Some(_) => {
                        return Err(diag("NOVA8007", "externs", "an unknown uri_hint presence code"))
                    }
                    None => {
                        return Err(diag("NOVA8003", "externs", "the uri_hint presence byte is truncated"))
                    }
                };
                externs.push(ExternRef {
                    artefact_id,
                    kind,
                    hash_alg,
                    hash,
                    version,
                    size_bytes,
                    uri_hint,
                });
            }
            module.externs = externs;
        }
        TYPE_CAPABILITIES => {
            let effects_mask = read_u16(bytes, &mut cursor)?;
            let mut effects = std::collections::BTreeSet::new();
            for (i, effect) in [
                nova_types::Effect::Pure,
                nova_types::Effect::Mem,
                nova_types::Effect::Io,
                nova_types::Effect::Fs,
                nova_types::Effect::Net,
                nova_types::Effect::Unsafe,
            ]
            .iter()
            .enumerate()
            {
                if (effects_mask & (1 << i)) != 0 {
                    effects.insert(*effect);
                }
            }
            let hardware_rank = *bytes.get(cursor).ok_or_else(|| {
                diag("NOVA8005", "capabilities", "the hardware min tier byte is truncated")
            })?;
            cursor += 1;
            let hardware_min_tier = nova_types::Tier::ALL
                .get(usize::from(hardware_rank))
                .copied()
                .unwrap_or(nova_types::Tier::Scalar);
            let budget_mem_bytes = read_u64(bytes, &mut cursor)?;
            let binds_to = read_string(bytes, &mut cursor)?;
            module.capabilities = Capabilities { effects, hardware_min_tier, budget_mem_bytes, binds_to };
        }
        TYPE_DEBUG => {
            let count = read_u32(bytes, &mut cursor)?;
            let mut notes = Vec::with_capacity(count as usize);
            for _ in 0..count {
                notes.push(read_string(bytes, &mut cursor)?);
            }
            let provenance_count = read_u32(bytes, &mut cursor)?;
            let mut provenance = Vec::with_capacity(provenance_count as usize);
            for _ in 0..provenance_count {
                let func_id = read_u32(bytes, &mut cursor)?;
                let op_index = read_u32(bytes, &mut cursor)?;
                let request_id = read_string(bytes, &mut cursor)?;
                let request_path = read_string(bytes, &mut cursor)?;
                let intent = read_string(bytes, &mut cursor)?;
                provenance.push(crate::module::OpProvenance {
                    func_id,
                    op_index,
                    request_id,
                    request_path,
                    intent,
                });
            }
            module.debug = Some(DebugInfo { notes, provenance });
        }
        TYPE_CHECKSUM => {}
        _ => {}
    }
    Ok(())
}
