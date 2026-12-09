//! R-4-U1-FIX-001 — CRC32C fallback path, verified end-to-end through the
//! real NVM reader with tiny, reproducible containers.
//!
//! Every container here is built in-memory by `build_tiny_container` and
//! laid out exactly like the real `.nvm` format (header → section table →
//! sections, every CRC sealed at build time). Tests call the production
//! entry `ModelInventory::from_bytes` and record the outcome the reader
//! actually produces — no production code was changed and no test-only
//! probe exists in the production path. The strategy-selection decision
//! (fused vs legacy) is therefore exercised through the reader itself; it
//! is not externally observable per fixture and is assessed via the
//! geometry gate (`ranges_are_walkable`, covered by unit tests in
//! `fused_crc.rs`) plus the end-to-end equivalence evidenced here.
//!
//! Fixture map (all CRCs sealed at build time unless the case says a byte
//! is flipped after sealing):
//!
//! | Fixture | Geometry | Expected reader outcome |
//! |---|---|---|
//! | A `contiguous_tensors_accept` | 3 tensors packed in WEIGHTS | accepted (fused) |
//! | B `gap_in_weights_accept_and_refuse` | tensors + 24 B non-tensor gap | accepted; corrupt gap byte → NOVA8004 (section) |
//! | C `overlapping_tensors_fall_back_and_refuse` | two tensors overlap | NOVA8005 (legacy) |
//! | D `tensor_in_optional_section_accepts` | payload fully in EXTRA (optional) section | accepted (legacy) |
//! | D2 `tensor_straddles_mandatory_sections_accepts` | payload crosses META→ARCH_DESC | accepted (legacy) |
//! | E `out_of_file_payload_refuses_safely` | payload range beyond EOF | NOVA8003 (legacy, no panic) |
//! | F `offset_size_overflow_refuses` | aligned offset + size overflows | NOVA8006 (legacy) |
//! | G1 `rank_zero_refuses` / G2 `rank_nine_refuses` | malformed shape metadata | NOVA8005 (legacy) |
//! | G3 `tensor_count_mismatch_refuses` | header declares one tensor too many | NOVA8005 |
//! | G4 `truncated_file_refuses` | file ends mid-section | NOVA8003 |
//! | H `corrupt_tensor_byte_is_section_first_everywhere` | one WEIGHTS byte flipped | NOVA8004 section-first |
//! | I `corrupt_meta_byte_refuses` | one META byte flipped | NOVA8004 section META |
//! | J `reference_crcs_match_direct_computation` | accepted geometry | tensor/section CRCs == direct crc32c |
//! | K `determinism` | same bytes twice / corrupt twice | identical outcomes |

use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig};
use nova_ir::crc32c::crc32c;

const TOOL: &[u8] = b"nova-r4u1-fix001";
const ALIGN: u64 = 8;

fn align_up(n: u64) -> u64 {
    (n + ALIGN - 1) / ALIGN * ALIGN
}

/// Where the C tensor's bytes live when the fixture asks for it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// All three tensors packed inside WEIGHTS.
    Weights,
    /// Tensors plus 24 gap bytes between t.a and t.b inside WEIGHTS.
    WithGap,
    /// t.a and t.b ranges overlap (directory declares it).
    Overlapping,
    /// t.c lives fully inside the EXTRA (optional, skipped) section.
    OptionalExtras,
    /// t.c straddles the boundary between META and ARCH_DESC.
    Straddling,
    /// t.b declares a range beyond EOF.
    OutOfFile,
    /// t.a declares an 8-aligned offset whose addition with size overflows.
    Overflow,
    /// Header declares one tensor too many.
    TensorCountMismatch,
}

struct TinyLayout {
    file: Vec<u8>,
    sections: Vec<SectionInfo>,
    tensor_offsets: Vec<u64>,
    tensor_sizes: Vec<u64>,
}

struct SectionInfo {
    name: String,
    offset: u64,
    size: u64,
    checksum: u32,
    flags: u32,
}

struct TinyTensor {
    name: &'static str,
    shape: Vec<u64>,
    payload: Vec<u8>,
    /// When set, the directory declares this CRC instead of crc32c(payload).
    declared_crc: Option<u32>,
}

fn tiny_tensors() -> Vec<TinyTensor> {
    let m = |i: u8, n: usize| (0..n).map(|k| i.wrapping_mul(31) ^ (k as u8).wrapping_mul(17).wrapping_add(0x41)).collect::<Vec<u8>>();
    vec![
        TinyTensor { name: "t.a", shape: vec![8], payload: m(0x11, 32), declared_crc: None },
        TinyTensor { name: "t.b", shape: vec![2, 8], payload: m(0x22, 64), declared_crc: None },
        TinyTensor { name: "t.c", shape: vec![4, 4], payload: m(0x33, 64), declared_crc: None },
    ]
}

fn build_tiny_container(placement: Placement) -> TinyLayout {
    let mut tensors = tiny_tensors();
    // Straddling fixture: t.c's declared payload IS the 48 bytes that will
    // sit across the META→ARCH_DESC boundary (8 B of META tail + 40 B of
    // ARCH_DESC) — deterministic and free of any CRC circularity.
    let arch_fixed: Vec<u8> = {
        let mut arch = Vec::with_capacity(40);
        arch.extend_from_slice(&1u32.to_le_bytes()); // block_count
        arch.extend_from_slice(&2u32.to_le_bytes()); // head_count
        arch.extend_from_slice(&4u32.to_le_bytes()); // head_dim
        arch.extend_from_slice(&1u32.to_le_bytes()); // kv_head_count
        arch.extend_from_slice(&8u32.to_le_bytes()); // ffn_width
        arch.extend_from_slice(&1u16.to_le_bytes()); // norm_type
        arch.extend_from_slice(&1u16.to_le_bytes()); // position_type
        arch.extend_from_slice(&16u32.to_le_bytes()); // vocab
        arch.extend_from_slice(&1u32.to_le_bytes()); // tying_flags
        arch.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id
        arch.resize(40, 0);
        arch
    };
    let meta_fixed: Vec<u8> = b"tiny-nova-r4u1-fix001-meta!\0\0\0\0\0".to_vec();
    if placement == Placement::Straddling {
        assert!(meta_fixed.len() >= 8 && arch_fixed.len() == 40);
        let mut payload = meta_fixed[meta_fixed.len() - 8..].to_vec();
        payload.extend_from_slice(&arch_fixed);
        tensors[2] = TinyTensor { name: "t.c", shape: vec![12], payload, declared_crc: None };
    }

    // ---- WEIGHTS payload ---------------------------------------------------
    fn place(weights: &mut Vec<u8>, rel_end: &mut u64, payload: &[u8]) -> u64 {
        let start = *rel_end;
        weights.extend_from_slice(payload);
        *rel_end += payload.len() as u64;
        start
    }
    let mut weights: Vec<u8> = Vec::new();
    let mut rel: Vec<u64> = Vec::new();
    let mut rel_end = 0u64;
    let a_rel = place(&mut weights, &mut rel_end, &tensors[0].payload);
    rel.push(a_rel);
    if placement == Placement::WithGap {
        weights.extend_from_slice(&[0xA5u8; 24]);
        rel_end += 24;
    }
    let b_rel = place(&mut weights, &mut rel_end, &tensors[1].payload);
    rel.push(b_rel);
    let need_c_in_weights = !matches!(placement, Placement::OptionalExtras | Placement::Straddling);
    if need_c_in_weights {
        let c_rel = place(&mut weights, &mut rel_end, &tensors[2].payload);
        rel.push(c_rel);
    }

    // ---- section payloads ---------------------------------------------------
    // The TENSORS directory length depends only on ranks (fixed up front),
    // so the layout computed in this pass is FINAL — offsets never shift.
    let directory_len: usize = tensors
        .iter()
        .map(|t| 32 + 2 + 4 + 8 * t.shape.len() + 4 + 8 * t.shape.len() + 16 + 8 + 8 + 4)
        .sum();
    let mut sections: Vec<(String, Vec<u8>, u32)> = vec![
        ("META".into(), meta_fixed.clone(), 0),
        ("ARCH_DESC".into(), arch_fixed.clone(), 0),
        ("TENSORS".into(), vec![0u8; directory_len], 0),
        ("WEIGHTS".into(), weights.clone(), 0x2),
    ];
    if placement == Placement::OptionalExtras {
        sections.push(("EXTRA".into(), tensors[2].payload.clone(), 0x1));
    }

    // ---- absolute offsets (final) -------------------------------------------
    let tool_len = TOOL.len() as u64;
    let header_fields_len = 4 + 2 + 2 + 4 + 4 + 4 + tool_len + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4;
    let header_length = align_up(header_fields_len);
    let table_offset = header_length;
    let section_count = sections.len() as u64;
    let sections_start = align_up(table_offset + section_count * 40);

    let mut laid: Vec<SectionInfo> = Vec::with_capacity(sections.len());
    let mut off = sections_start;
    for (name, payload, flags) in &sections {
        off = align_up(off);
        laid.push(SectionInfo {
            name: name.clone(),
            offset: off,
            size: payload.len() as u64,
            checksum: crc32c(payload),
            flags: *flags,
        });
        off += payload.len() as u64;
    }
    let weights_offset = laid.iter().find(|s| s.name == "WEIGHTS").unwrap().offset;
    let meta_off = laid.iter().find(|s| s.name == "META").unwrap().offset;
    let meta_size = laid.iter().find(|s| s.name == "META").unwrap().size;
    let extra_offset = laid.iter().find(|s| s.name == "EXTRA").map(|s| s.offset);
    let file_end = off;

    // ---- tensor declared offsets -------------------------------------------
    let mut tensor_offsets: Vec<u64> = Vec::with_capacity(3);
    tensor_offsets.push(weights_offset + rel[0]);
    tensor_offsets.push(weights_offset + rel[1]);
    match placement {
        Placement::Weights | Placement::WithGap | Placement::TensorCountMismatch => {
            tensor_offsets.push(weights_offset + rel[2]);
        }
        Placement::Overlapping => {
            // declared ranges: t.b starts inside t.a; t.c normal. The declared
            // CRC of t.b must match the bytes the reader will slice — otherwise
            // the reader refuses at NOVA8004 (which is also correct) before ever
            // reaching the overlap check. These bytes are deterministically
            // constructible because the payloads are known.
            tensor_offsets[1] = tensor_offsets[0] + 8;
            let mut sliced = tensors[0].payload[8..].to_vec();
            sliced.extend_from_slice(&tensors[1].payload[..tensors[1].payload.len() - 24]);
            tensors[1].declared_crc = Some(crc32c(&sliced));
            tensor_offsets.push(weights_offset + rel[2]);
        }
        Placement::OptionalExtras => {
            tensor_offsets.push(extra_offset.expect("EXTRA exists"));
        }
        Placement::Straddling => {
            tensor_offsets.push(meta_off + meta_size - 8);
        }
        Placement::OutOfFile => {
            tensor_offsets[1] = file_end + 64; // beyond EOF
            tensor_offsets.push(weights_offset + rel[2]);
        }
        Placement::Overflow => {
            tensor_offsets[0] = u64::MAX - 7; // 8-aligned; offset + size overflows
            tensor_offsets.push(weights_offset + rel[2]);
        }
    }

    // ---- TENSORS directory ---------------------------------------------------
    let mut directory = Vec::<u8>::new();
    for (index, t) in tensors.iter().enumerate() {
        let volume: u64 = t.shape.iter().product();
        let size = volume * 4;
        debug_assert_eq!(size, t.payload.len() as u64);
        let mut name_field = [0u8; 32];
        name_field[..t.name.len()].copy_from_slice(t.name.as_bytes());
        directory.extend_from_slice(&name_field);
        directory.extend_from_slice(&1u16.to_le_bytes()); // dtype = f32
        directory.extend_from_slice(&(t.shape.len() as u32).to_le_bytes()); // rank
        for dim in &t.shape {
            directory.extend_from_slice(&dim.to_le_bytes());
        }
        directory.extend_from_slice(&0u32.to_le_bytes()); // layout = row-major
        let mut strides = vec![1u64; t.shape.len()];
        for i in (0..t.shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * t.shape[i + 1];
        }
        for stride in &strides {
            directory.extend_from_slice(&stride.to_le_bytes());
        }
        directory.extend_from_slice(&1.0f32.to_le_bytes());
        directory.extend_from_slice(&0.0f32.to_le_bytes());
        directory.extend_from_slice(&0u32.to_le_bytes()); // group_size
        directory.extend_from_slice(&0u32.to_le_bytes()); // quant_flags
        directory.extend_from_slice(&tensor_offsets[index].to_le_bytes());
        directory.extend_from_slice(&(size).to_le_bytes());
        let declared = t.declared_crc.unwrap_or_else(|| crc32c(&t.payload));
        directory.extend_from_slice(&declared.to_le_bytes());
    }
    sections.iter_mut().find(|s| s.0 == "TENSORS").unwrap().1 = directory;
    // Recompute section checksums over the FINAL payloads (offsets are stable
    // because every payload length was known in the first pass).
    for (section, entry) in sections.iter().zip(laid.iter_mut()) {
        entry.checksum = crc32c(&section.1);
    }

    // ---- assemble the file -----------------------------------------------------
    let parameter_count: u64 = tensors.iter().map(|t| t.shape.iter().product::<u64>()).sum();
    let declared_tensor_count = match placement {
        Placement::TensorCountMismatch => tensors.len() as u32 + 1,
        _ => tensors.len() as u32,
    };
    let mut file = Vec::with_capacity(off as usize);
    let mut header = Vec::with_capacity(header_length as usize);
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // major
    header.extend_from_slice(&0u16.to_le_bytes()); // minor
    header.extend_from_slice(&1u32.to_le_bytes()); // flags = EMBEDDED_WEIGHTS
    header.extend_from_slice(b"\x01\x02\x03\x04"); // endianness
    header.extend_from_slice(&(TOOL.len() as u32).to_le_bytes());
    header.extend_from_slice(TOOL);
    header.extend_from_slice(&2u32.to_le_bytes()); // architecture_id = 2
    header.extend_from_slice(&parameter_count.to_le_bytes());
    header.extend_from_slice(&declared_tensor_count.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    header.extend_from_slice(&(sections[0].1.len() as u32).to_le_bytes()); // metadata_length
    header.extend_from_slice(&(header_length as u32).to_le_bytes());
    header.extend_from_slice(&table_offset.to_le_bytes());
    header.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    let header_crc = crc32c(&header);
    header.extend_from_slice(&header_crc.to_le_bytes());
    header.resize(header_length as usize, 0);
    file.extend_from_slice(&header);

    let mut table = Vec::<u8>::with_capacity(sections.len() * 40);
    for (name, _payload, _flags) in &sections {
        let s = laid.iter().find(|s| s.name == *name).unwrap();
        let mut name_field = [0u8; 16];
        name_field[..name.len()].copy_from_slice(name.as_bytes());
        table.extend_from_slice(&name_field);
        table.extend_from_slice(&s.offset.to_le_bytes());
        table.extend_from_slice(&s.size.to_le_bytes());
        table.extend_from_slice(&s.checksum.to_le_bytes());
        table.extend_from_slice(&s.flags.to_le_bytes());
    }
    file.extend_from_slice(&table);

    for (name, payload, _flags) in &sections {
        let pad = (align_up(file.len() as u64) - file.len() as u64) as usize;
        file.resize(file.len() + pad, 0);
        let _ = name;
        file.extend_from_slice(payload);
    }

    TinyLayout {
        file,
        sections: laid,
        tensor_offsets,
        tensor_sizes: tensors.iter().map(|t| t.payload.len() as u64).collect(),
    }
}

fn default_config() -> NvmReaderConfig {
    NvmReaderConfig {
        max_file_bytes: 1 << 26,
        max_declared_section_bytes: 1 << 26,
        max_section_count: 64,
        max_tensor_count: 1_000,
        max_producer_toolchain_bytes: 4096,
    }
}

fn expect_ok(layout: &TinyLayout, label: &str) -> ModelInventory {
    match ModelInventory::from_bytes(&layout.file, &default_config()) {
        Ok(inventory) => inventory,
        Err(error) => panic!("{label}: expected acceptance, got {error}"),
    }
}

fn expect_code(layout: &TinyLayout, label: &str, code: &str) -> String {
    match ModelInventory::from_bytes(&layout.file, &default_config()) {
        Ok(_) => panic!("{label}: expected refusal {code}, got acceptance"),
        Err(error) => {
            assert_eq!(error.code, code, "{label}: unexpected error code: {error}");
            error.message
        }
    }
}

// ============================================================================
// Fixture A — contiguous tensors, correct CRCs: accepted
// ============================================================================
#[test]
fn contiguous_tensors_accept() {
    let layout = build_tiny_container(Placement::Weights);
    let inv = expect_ok(&layout, "A");
    assert_eq!(inv.tensors.len(), 3);
    // Reference comparison: checksums must equal direct crc32c of the payloads.
    for tensor in &inv.tensors {
        let start = tensor.offset as usize;
        let end = start + tensor.size as usize;
        assert_eq!(tensor.checksum, crc32c(&layout.file[start..end]));
    }
}

// ============================================================================
// Fixture B — gap bytes inside WEIGHTS: accepted; corrupt gap byte refused
// ============================================================================
#[test]
fn gap_in_weights_accept() {
    let layout = build_tiny_container(Placement::WithGap);
    let inv = expect_ok(&layout, "B");
    assert_eq!(inv.tensors.len(), 3);
}

#[test]
fn corrupt_gap_byte_refuses_with_section_code() {
    let layout = build_tiny_container(Placement::WithGap);
    // The gap lives between t.a and t.b inside WEIGHTS; find it via offsets.
    let a_end = layout.tensor_offsets[0] + layout.tensor_sizes[0];
    let gap_start = a_end as usize; // gap starts exactly after tensor a (8-aligned already)
    let mut file = layout.file.clone();
    file[gap_start + 3] ^= 0x40;
    match ModelInventory::from_bytes(&file, &default_config()) {
        Ok(_) => panic!("corrupt gap byte was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8004"),
    }
}

// ============================================================================
// Fixture C — overlapping tensor ranges: legacy path, overlapping refused
// ============================================================================
#[test]
fn overlapping_tensors_fall_back_and_refuse() {
    let layout = build_tiny_container(Placement::Overlapping);
    let message = expect_code(&layout, "C", "NOVA8005");
    assert!(message.contains("overlap"), "unexpected message: {message}");
}

// ============================================================================
// Fixture D — payload fully inside an optional section: accepted (legacy)
// ============================================================================
#[test]
fn tensor_in_optional_section_accepts() {
    let layout = build_tiny_container(Placement::OptionalExtras);
    let inv = expect_ok(&layout, "D");
    assert_eq!(inv.tensors.len(), 3);
    for tensor in &inv.tensors {
        let start = tensor.offset as usize;
        let end = start + tensor.size as usize;
        assert_eq!(tensor.checksum, crc32c(&layout.file[start..end]));
    }
}

// ============================================================================
// Fixture D2 — payload straddling two mandatory sections: accepted (legacy)
// ============================================================================
#[test]
fn tensor_straddles_mandatory_sections_accepts() {
    let layout = build_tiny_container(Placement::Straddling);
    let inv = expect_ok(&layout, "D2");
    assert_eq!(inv.tensors.len(), 3);
    // The straddling tensor's bytes occupy the tail of META and the head of
    // ARCH_DESC — verify its declared CRC matches the direct computation.
    let straddle = &inv.tensors[2];
    let start = straddle.offset as usize;
    let end = start + straddle.size as usize;
    assert_eq!(straddle.checksum, crc32c(&layout.file[start..end]));
}

// ============================================================================
// Fixture E — payload range beyond EOF: refused safely, no panic
// ============================================================================
#[test]
fn out_of_file_payload_refuses_safely() {
    let layout = build_tiny_container(Placement::OutOfFile);
    let message = expect_code(&layout, "E", "NOVA8003");
    assert!(!message.is_empty());
}

// ============================================================================
// Fixture F — offset + size overflow: refused safely
// ============================================================================
#[test]
fn offset_size_overflow_refuses() {
    let layout = build_tiny_container(Placement::Overflow);
    expect_code(&layout, "F", "NOVA8006");
}

// ============================================================================
// Fixture G1/G2 — malformed rank metadata: refused
// ============================================================================
fn rank_override_layout(rank: u32) -> TinyLayout {
    let layout = build_tiny_container(Placement::Weights);
    // Patch t.a's rank inside the TENSORS directory, then reseal the TENSORS
    // section CRC so the reader reaches the semantic rank check (NOVA8005).
    let dir_off = layout.sections.iter().find(|s| s.name == "TENSORS").unwrap().offset as usize;
    let rank_off = dir_off + 32 + 2; // name(32) + dtype(2)
    let mut file = layout.file.clone();
    file[rank_off..rank_off + 4].copy_from_slice(&rank.to_le_bytes());
    let tensors = layout.sections.iter().find(|s| s.name == "TENSORS").unwrap();
    let new_section_crc = crc32c(&file[tensors.offset as usize..(tensors.offset + tensors.size) as usize]);
    let table_offset = {
        let header_fields_len = 4 + 2 + 2 + 4 + 4 + 4 + TOOL.len() as u64 + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4;
        align_up(header_fields_len)
    };
    let entries = ["META", "ARCH_DESC", "TENSORS", "WEIGHTS"];
    let index = entries.iter().position(|n| *n == "TENSORS").unwrap();
    let checksum_at = table_offset as usize + index * 40 + 16 + 8 + 8;
    file[checksum_at..checksum_at + 4].copy_from_slice(&new_section_crc.to_le_bytes());
    TinyLayout { file, sections: layout.sections, tensor_offsets: layout.tensor_offsets, tensor_sizes: layout.tensor_sizes }
}

#[test]
fn rank_zero_refuses() {
    let layout = rank_override_layout(0);
    expect_code(&layout, "G1", "NOVA8005");
}

#[test]
fn rank_nine_refuses() {
    let layout = rank_override_layout(9);
    expect_code(&layout, "G2", "NOVA8005");
}

// ============================================================================
// Fixture G3 — header declares one tensor too many
// ============================================================================
#[test]
fn tensor_count_mismatch_refuses() {
    let layout = build_tiny_container(Placement::TensorCountMismatch);
    expect_code(&layout, "G3", "NOVA8005");
}

// ============================================================================
// Fixture G4 — file ends inside a section payload: refused
// ============================================================================
#[test]
fn truncated_file_refuses() {
    let layout = build_tiny_container(Placement::Weights);
    let full = layout.file;
    let truncated = &full[..full.len() - 7];
    match ModelInventory::from_bytes(truncated, &default_config()) {
        Ok(_) => panic!("truncated container was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8003"),
    }
}

// ============================================================================
// Fixture H — one WEIGHTS payload byte flipped: section error fires first
// ============================================================================
#[test]
fn corrupt_tensor_byte_is_section_first_everywhere() {
    let layout = build_tiny_container(Placement::Weights);
    let victim = layout.tensor_offsets[0] as usize + 5;
    let mut file = layout.file.clone();
    file[victim] ^= 0x01;
    match ModelInventory::from_bytes(&file, &default_config()) {
        Ok(_) => panic!("corrupt container was accepted"),
        Err(error) => {
            assert_eq!(error.code, "NOVA8004");
            assert!(
                error.message.contains("section"),
                "section-first refusal expected, got: {}",
                error.message
            );
        }
    }
}

// ============================================================================
// Fixture I — META byte flipped: refusal before anything downstream
// ============================================================================
#[test]
fn corrupt_meta_byte_refuses() {
    let layout = build_tiny_container(Placement::Weights);
    let meta_off = layout.sections.iter().find(|s| s.name == "META").unwrap().offset as usize;
    let mut file = layout.file.clone();
    file[meta_off + 2] ^= 0x20;
    match ModelInventory::from_bytes(&file, &default_config()) {
        Ok(_) => panic!("corrupt META was accepted"),
        Err(error) => {
            assert_eq!(error.code, "NOVA8004");
            assert!(error.message.contains("\"META\""), "META error expected: {}", error.message);
        }
    }
}

// ============================================================================
// Fixture J — reference CRC comparison on every accepted geometry
// ============================================================================
#[test]
fn reference_crcs_match_direct_computation() {
    for placement in [Placement::Weights, Placement::WithGap, Placement::OptionalExtras, Placement::Straddling] {
        let layout = build_tiny_container(placement);
        let inv = expect_ok(&layout, "J");
        for tensor in &inv.tensors {
            let start = tensor.offset as usize;
            let end = start + tensor.size as usize;
            assert_eq!(tensor.checksum, crc32c(&layout.file[start..end]));
        }
        for section in &inv.sections {
            let start = section.offset as usize;
            let end = start + section.size as usize;
            assert_eq!(section.checksum, crc32c(&layout.file[start..end]));
        }
    }
}

// ============================================================================
// Fixture K — determinism: identical bytes → identical outcome
// ============================================================================
#[test]
fn determinism() {
    let first = build_tiny_container(Placement::Weights);
    let second = build_tiny_container(Placement::Weights);
    assert_eq!(first.file, second.file);
    let a = ModelInventory::from_bytes(&first.file, &default_config()).map(|i| i.tensors.len());
    let b = ModelInventory::from_bytes(&second.file, &default_config()).map(|i| i.tensors.len());
    assert_eq!(a.ok(), b.ok());
    // corrupt the same byte twice → identical refusal
    let mut x = first.file.clone();
    let mut y = second.file.clone();
    x[100] ^= 0x10;
    y[100] ^= 0x10;
    let ex = ModelInventory::from_bytes(&x, &default_config()).unwrap_err();
    let ey = ModelInventory::from_bytes(&y, &default_config()).unwrap_err();
    assert_eq!(ex.code, ey.code);
    assert_eq!(ex.message, ey.message);
}
