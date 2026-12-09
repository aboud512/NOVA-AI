//! Tests for the streaming weight arena (`MEMORY_ENGINE_SPEC.md` §7,
//! `MODEL_FORMAT_SPEC.md` §3).
//!
//! These tests build synthetic `.nvm` containers and drive the arena
//! through `read_chunk`, asserting the integrity and residency rules.

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ResourceEnvelope};
use nova_ir::crc32c::crc32c;
use nova_runtime::weight_arena::{
    ARTEFACT_HASH_MISMATCH, BAD_MAGIC, CHECKSUM_MISMATCH, TRUNCATED, WeightArena,
};

const KIB: u64 = 1024;

/// Builds a minimal valid `.nvm` container with the given sections.
///
/// Each section is `(name, payload)`. Offsets, sizes and checksums are
/// consistent; payloads are 8-byte aligned.
///
/// Returns the file bytes and, per section, its `(offset, size)` in the file.
fn build_nvm(sections: &[(&str, &[u8])]) -> (Vec<u8>, Vec<(u64, u64)>) {
    const HEADER_FIXED: u64 = 60; // magic..header_checksum inclusive

    let mut offset = HEADER_FIXED + (sections.len() as u64) * 40;
    let mut entries = Vec::new();
    let mut section_ranges = Vec::new();
    for (name, payload) in sections {
        entries.push((*name, offset, payload.len() as u64, crc32c(payload)));
        section_ranges.push((offset, payload.len() as u64));
        offset += payload.len() as u64;
    }

    let section_count = sections.len() as u32;
    let section_table_offset = HEADER_FIXED;
    let header_length = section_table_offset + section_count as u64 * 40;

    let mut header = Vec::new();
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // format_major
    header.extend_from_slice(&0u16.to_le_bytes()); // format_minor
    header.extend_from_slice(&0u32.to_le_bytes()); // flags
    header.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]); // endianness
    header.extend_from_slice(&0u16.to_le_bytes()); // producer_len
    header.extend_from_slice(&0u32.to_le_bytes()); // architecture_id
    header.extend_from_slice(&0u64.to_le_bytes()); // parameter_count
    header.extend_from_slice(&0u32.to_le_bytes()); // tensor_count
    header.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id
    header.extend_from_slice(&0u32.to_le_bytes()); // metadata_length
    header.extend_from_slice(&(header_length as u32).to_le_bytes()); // header_length
    header.extend_from_slice(&section_table_offset.to_le_bytes());
    header.extend_from_slice(&section_count.to_le_bytes());
    let header_checksum = crc32c(&header);
    header.extend_from_slice(&header_checksum.to_le_bytes());

    let mut table = Vec::new();
    for (name, offset, size, checksum) in entries {
        let mut name_bytes = [0u8; 16];
        let nb = name.as_bytes();
        name_bytes[..nb.len()].copy_from_slice(nb);
        table.extend_from_slice(&name_bytes);
        table.extend_from_slice(&offset.to_le_bytes());
        table.extend_from_slice(&size.to_le_bytes());
        table.extend_from_slice(&checksum.to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes()); // flags
    }

    let mut payloads_buf = Vec::new();
    for (_, payload) in sections {
        payloads_buf.extend_from_slice(payload);
        let rem = payload.len() % 8;
        if rem != 0 {
            payloads_buf.extend(std::iter::repeat(0u8).take(8 - rem));
        }
    }

    let mut file = header;
    file.extend_from_slice(&table);
    file.extend_from_slice(&payloads_buf);
    (file, section_ranges)
}

/// Builds a `.nvm` with one section whose declared checksum is wrong.
///
/// Returns the file bytes and the section's `(offset, size)`.
fn build_nvm_crc_mismatch(name: &str, payload: &[u8], wrong_checksum: u32) -> (Vec<u8>, (u64, u64)) {
    const HEADER_FIXED: u64 = 60;
    let offset = HEADER_FIXED + 40;
    let header_length = HEADER_FIXED + 40;

    let mut header = Vec::new();
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&(header_length as u32).to_le_bytes());
    header.extend_from_slice(&(HEADER_FIXED as u64).to_le_bytes()); // section table right after header
    header.extend_from_slice(&1u32.to_le_bytes());
    let header_checksum = crc32c(&header);
    header.extend_from_slice(&header_checksum.to_le_bytes());

    let mut table = Vec::new();
    let mut name_bytes = [0u8; 16];
    let nb = name.as_bytes();
    name_bytes[..nb.len()].copy_from_slice(nb);
    table.extend_from_slice(&name_bytes);
    table.extend_from_slice(&offset.to_le_bytes());
    table.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    table.extend_from_slice(&wrong_checksum.to_le_bytes());
    table.extend_from_slice(&0u32.to_le_bytes());

    let mut file = header;
    file.extend_from_slice(&table);
    file.extend_from_slice(payload);
    (file, (offset, payload.len() as u64))
}

fn tmp_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("nova_weight_arena_tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn session_ledger(limit: u64) -> (Ledger, BudgetPath) {
    let mut envelope = ResourceEnvelope::new();
    envelope = envelope.with_limit(BudgetLevel::Session, limit);
    let path = BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session]);
    (Ledger::with_envelope(&envelope), path)
}

fn operation_ledger(session_limit: u64, op_limit: u64) -> (Ledger, BudgetPath) {
    let mut envelope = ResourceEnvelope::new();
    envelope = envelope.with_limit(BudgetLevel::Session, session_limit);
    envelope = envelope.with_limit(BudgetLevel::Operation, op_limit);
    let path = BudgetPath::of([
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation,
    ]);
    (Ledger::with_envelope(&envelope), path)
}

#[test]
fn an_arena_opens_a_valid_nvm_container_and_reports_section_count() {
    let path = tmp_dir().join("valid.nvm");
    let (file, _) = build_nvm(&[("weights", b"hello world weights")]);
    std::fs::write(&path, &file).unwrap();

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();
    assert_eq!(arena.section_count(), 1);
    drop(arena);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn a_bad_magic_is_refused_with_nova8001() {
    let path = tmp_dir().join("bad_magic.nvm");
    std::fs::write(&path, b"XXXX\x02rest").unwrap();

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let err = WeightArena::open(&path, &path_levels, &mut ledger).unwrap_err();
    assert_eq!(err.code, BAD_MAGIC);
}

#[test]
fn an_unsupported_major_version_is_refused_with_nova8002() {
    let path = tmp_dir().join("version.nvm");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"NVM\x01");
    bytes.extend_from_slice(&9u16.to_le_bytes()); // unsupported major
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    std::fs::write(&path, &bytes).unwrap();

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let err = WeightArena::open(&path, &path_levels, &mut ledger).unwrap_err();
    assert_eq!(err.code, "NOVA8002");
}

#[test]
fn a_truncated_file_is_refused_with_nova8003() {
    let path = tmp_dir().join("truncated.nvm");
    std::fs::write(&path, b"NVM\x01").unwrap(); // only the magic

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let err = WeightArena::open(&path, &path_levels, &mut ledger).unwrap_err();
    assert_eq!(err.code, TRUNCATED);
}

#[test]
fn a_missing_artefact_is_refused_with_nova8012() {
    let path = tmp_dir().join("does_not_exist.nvm");
    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let err = WeightArena::open(&path, &path_levels, &mut ledger).unwrap_err();
    assert_eq!(err.code, ARTEFACT_HASH_MISMATCH);
}

#[test]
fn a_crc_mismatch_is_refused_with_nova8004_before_allocation() {
    let path = tmp_dir().join("crc.nvm");
    let payload = b"some payload bytes";
    let (file, (offset, size)) = build_nvm_crc_mismatch("weights", payload, 0xDEAD_BEEF);
    std::fs::write(&path, &file).unwrap();

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    let mut arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();

    let err = arena.read_chunk(offset, size).unwrap_err();
    assert_eq!(err.code, CHECKSUM_MISMATCH);
    // No bytes were handed out; nothing is reserved.
    assert_eq!(arena.charged_bytes(), 0);
    drop(arena);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn a_chunk_larger_than_the_session_budget_is_refused_with_nova4001() {
    let path = tmp_dir().join("big.nvm");
    let payload = vec![0u8; (4 * KIB * KIB) as usize]; // 4 MiB
    let (file, ranges) = build_nvm(&[("weights", &payload)]);
    std::fs::write(&path, &file).unwrap();

    // Session ceiling is only 1 MiB.
    let (mut ledger, path_levels) = session_ledger(1 * KIB * KIB);
    let mut arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();

    let err = arena.read_chunk(ranges[0].0, 4 * KIB * KIB).unwrap_err();
    assert_eq!(err.code, "NOVA4001");
    assert_eq!(arena.charged_bytes(), 0);
    drop(arena);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn a_chunk_larger_than_the_operation_charge_is_refused_with_nova4021() {
    let path = tmp_dir().join("op_big.nvm");
    let payload = vec![0u8; (8 * KIB) as usize]; // 8 KiB section
    let (file, ranges) = build_nvm(&[("weights", &payload)]);
    std::fs::write(&path, &file).unwrap();

    let (mut ledger, path_levels) = operation_ledger(16 * KIB * KIB, 4 * KIB);
    let mut arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();

    // The section is 8 KiB but the operation charge ceiling is 4 KiB, so a
    // full-section read is refused before any byte is loaded.
    let err = arena.read_chunk(ranges[0].0, ranges[0].1).unwrap_err();
    assert_eq!(err.code, "NOVA4021");
    assert_eq!(arena.charged_bytes(), 0);
    drop(arena);
    assert_eq!(ledger.reserved_at(BudgetLevel::Operation), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn loaded_bytes_are_charged_and_released_on_drop() {
    let path = tmp_dir().join("residency.nvm");
    let payload = vec![0xABu8; (8 * KIB) as usize];
    let (file, ranges) = build_nvm(&[("weights", &payload)]);
    std::fs::write(&path, &file).unwrap();

    let (mut ledger, path_levels) = session_ledger(16 * KIB * KIB);
    {
        let mut arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();
        let bytes = arena.read_chunk(ranges[0].0, 8 * KIB).unwrap();
        assert_eq!(bytes.len(), (8 * KIB) as usize);
        assert!(bytes.iter().all(|b| *b == 0xAB));
        assert_eq!(arena.charged_bytes(), 8 * KIB);
    } // arena dropped → reservation released
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
    assert_eq!(ledger.outstanding_reservations(), 0);
}

#[test]
fn streaming_chunks_never_exceed_the_budget() {
    let path = tmp_dir().join("stream.nvm");
    // Four 64 KiB sections; the budget holds exactly one at a time.
    let chunk = vec![0x41u8; (64 * KIB) as usize];
    let sections = [
        ("a", chunk.as_slice()),
        ("b", chunk.as_slice()),
        ("c", chunk.as_slice()),
        ("d", chunk.as_slice()),
    ];
    let (file, ranges) = build_nvm(&sections);
    std::fs::write(&path, &file).unwrap();

    // Budget allows only one 64 KiB chunk resident at a time.
    let (mut ledger, path_levels) = session_ledger(64 * KIB);
    let mut arena = WeightArena::open(&path, &path_levels, &mut ledger).unwrap();

    for i in 0..4 {
        let bytes = arena.read_chunk(ranges[i].0, ranges[i].1).unwrap();
        assert_eq!(bytes.len(), (64 * KIB) as usize);
        assert!(bytes.iter().all(|b| *b == 0x41));
        // At all times only one chunk is resident: exactly 64 KiB, never more.
        assert_eq!(arena.charged_bytes(), 64 * KIB);
    }
    // After the last chunk is still held; dropping releases it.
    drop(arena);
    assert_eq!(ledger.outstanding_reservations(), 0);
    assert_eq!(ledger.reserved_at(BudgetLevel::Session), 0);
}
