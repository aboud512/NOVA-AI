//! P6-A2 test suite — the §4 real forward pass (Addendum to Phase 6,
//! 2026-11-14).
//!
//! Containers are built from the §4-shaped random fixture (architecture id
//! `2`, seed 20260813) in-memory or inside temporary directories; nothing is
//! committed. The weights are random — every assertion here is about the
//! path, not about any capability.
//!
//! The §4-small tamper test (`final_norm_applied_after_blocks`) zeroes the
//! `final_norm.weight` payload in-place and re-seals the affected CRCs
//! (tensor payload CRC, `TENSORS` and `WEIGHTS` section-table CRCs). If the
//! production path applied no final norm, the logits would survive the
//! tamper non-zero; observed: they are exactly `0.0f32`. That is the
//! mandated "compare against a reference without the final norm" in the
//! only form this module can express without touching the production code.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

// The §4-small vocabulary is 262 (id 2); the engine no longer exports dimension constants.
const REAL_VOCAB: usize = 262;
use nova_engine::RealModel;
use nova_models::fixture::build_real_model;
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!("nova-engine-test-{}-{id}-{tag}", std::process::id()));
    path
}

fn with_temp_file(tag: &str, bytes: &[u8], check: impl FnOnce(&std::path::Path)) {
    let path = temp_path(tag);
    fs::write(&path, bytes).expect("temp file writes");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&path)));
    let _ = fs::remove_file(&path);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}

/// The reference seed of the §4-shaped fixture (build_real_model(seed)).
const REAL_SEED: u64 = 20260813;

fn model_bytes() -> Vec<u8> {
    build_real_model(REAL_SEED)
}

fn load_model() -> RealModel {
    RealModel::from_bytes(&model_bytes()).expect("the §4-shaped fixture loads")
}

// ---------- local Castagnoli (test-only) ----------

const fn castagnoli_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x82F6_3B78 } else { crc >> 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

fn crc32c(data: &[u8]) -> u32 {
    let table = castagnoli_table();
    let mut crc = !0u32;
    for &byte in data {
        crc = (crc >> 8) ^ table[((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    !crc
}

// ---------- local section scanning (test-only) ----------

fn field_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("slice length checked"))
}

fn section_table_offset_field(bytes: &[u8]) -> usize {
    let tool_len = field_u32(bytes, 16) as usize;
    20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4
}

fn section_count_field(bytes: &[u8]) -> usize {
    section_table_offset_field(bytes) + 8
}

fn section_payload_range(bytes: &[u8], name: &str) -> (usize, usize) {
    let table_offset = {
        let field = section_table_offset_field(bytes);
        u64::from_le_bytes(bytes[field..field + 8].try_into().expect("slice length checked")) as usize
    };
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    for index in 0..section_count {
        let entry_start = table_offset + index * 40;
        let entry = &bytes[entry_start..entry_start + 40];
        let name_len = entry[..16].iter().position(|&b| b == 0).unwrap_or(16);
        if &entry[..name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(entry[16..24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(entry[24..32].try_into().expect("slice length checked")) as usize;
            return (offset, size);
        }
    }
    panic!("section {name} not found in fixture image");
}

fn reseal_section(bytes: &mut [u8], name: &str) {
    let table_offset = {
        let field = section_table_offset_field(bytes);
        u64::from_le_bytes(bytes[field..field + 8].try_into().expect("slice length checked")) as usize
    };
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    for index in 0..section_count {
        let entry_start = table_offset + index * 40;
        let entry = &bytes[entry_start..entry_start + 40];
        let name_len = entry[..16].iter().position(|&b| b == 0).unwrap_or(16);
        if &entry[..name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(entry[16..24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(entry[24..32].try_into().expect("slice length checked")) as usize;
            let computed = crc32c(&bytes[offset..offset + size]);
            bytes[entry_start + 32..entry_start + 36].copy_from_slice(&computed.to_le_bytes());
            return;
        }
    }
    panic!("section {name} not found in fixture image");
}

/// Locate the per-tensor CRC32C field of one tensor inside the TENSORS
/// directory payload, scanning entries by name (rank-aware).
fn tensor_crc_field(directory: &[u8], target: &str) -> usize {
    let mut cursor = 0usize;
    while cursor < directory.len() {
        let name_field = &directory[cursor..cursor + 32];
        let name_len = name_field.iter().position(|&b| b == 0).unwrap_or(32);
        let name = std::str::from_utf8(&name_field[..name_len]).expect("UTF-8 name").to_string();
        let rank = u32::from_le_bytes(directory[cursor + 34..cursor + 38].try_into().expect("slice")) as usize;
        let entry_size = 32 + 2 + 4 + 8 * rank + 4 + 8 * rank + 16 + 8 + 8 + 4;
        if name == target {
            return cursor + entry_size - 4;
        }
        cursor += entry_size;
    }
    panic!("tensor {target:?} not found in the TENSORS directory");
}

/// Zero the `final_norm.weight` payload in-place and re-seal the three CRCs
/// the edit invalidates. Returns the tampered bytes.
fn zero_final_norm_weight(bytes: &[u8]) -> Vec<u8> {
    // The reader has verified every CRC on this image; we only need the tensor's offset and size.
    let inventory = ModelInventory::from_bytes(bytes, &NvmReaderConfig::default())
        .expect("an untampered §4-shaped container passes the reader");
    let final_norm = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == "final_norm.weight")
        .expect("the contract declares final_norm.weight");
    let (start, size) = (final_norm.offset as usize, final_norm.size as usize);

    let mut tampered = bytes.to_vec();
    for byte in &mut tampered[start..start + size] {
        *byte = 0;
    }

    // 1) the per-tensor CRC inside the TENSORS directory
    let new_crc = crc32c(&tampered[start..start + size]);
    let (tensors_offset, tensors_size) = section_payload_range(&tampered, "TENSORS");
    let directory = &mut tampered[tensors_offset..tensors_offset + tensors_size];
    let crc_field = tensor_crc_field(directory, "final_norm.weight");
    directory[crc_field..crc_field + 4].copy_from_slice(&new_crc.to_le_bytes());

    // 2) the TENSORS section-table CRC (its payload changed)
    reseal_section(&mut tampered, "TENSORS");
    // 3) the WEIGHTS section-table CRC (its payload changed)
    reseal_section(&mut tampered, "WEIGHTS");
    tampered
}

// ---------- the tests ----------

#[test]
fn real_forward_matches_scalar_reference_bitwise() {
    let model = load_model();
    for ids in [&[7u32][..], &[7, 11][..], &[1, 5, 9, 13, 17, 21, 3, 8][..]] {
        let dispatched = model.forward(ids).expect("the dispatched path runs");
        let reference = model
            .forward_scalar_reference(ids)
            .expect("the scalar reference runs");
        assert_eq!(
            dispatched, reference,
            "bitwise mismatch between dispatched and reference logits for ids {ids:?}"
        );
    }
}

#[test]
fn same_ids_same_logits_twice() {
    let model = load_model();
    let ids = [1, 5, 9, 13, 17, 21, 3, 8];
    let a = model.forward(&ids).expect("the forward pass runs");
    let b = model.forward(&ids).expect("the forward pass runs again");
    assert_eq!(a, b, "the same ids must produce identical logits");
}

#[test]
fn different_ids_different_logits() {
    let model = load_model();
    let a = model.forward(&[7]).expect("the forward pass runs");
    let b = model.forward(&[8]).expect("the forward pass runs");
    assert_ne!(a, b, "different token ids must produce different logits");
}

#[test]
fn logits_layout_is_row_major_vocab() {
    let model = load_model();
    let ids = [1, 5, 9];
    let logits = model.forward(&ids).expect("the forward pass runs");
    let rows = ids.len();
    assert_eq!(
        logits.len(),
        rows * REAL_VOCAB,
        "the logits layout is [T, 262] row-major, flattened"
    );
    // Causal row identity: row 0 of a multi-token forward sees only token 0,
    // so it must equal the row of the single-token forward, bit for bit.
    let single = model.forward(&ids[..1]).expect("the single-token forward runs");
    assert_eq!(
        &logits[..REAL_VOCAB],
        &single[..],
        "row 0 of the causal forward must equal the single-token logits"
    );
}

#[test]
fn empty_ids_refused_with_nova2104() {
    let model = load_model();
    let error = model.forward(&[]).expect_err("empty ids must be refused");
    assert_eq!(error.code, "NOVA2104");
}

#[test]
fn out_of_range_token_id_refused_with_nova2104() {
    let model = load_model();
    for ids in [&[262u32][..], &[263][..], &[u32::MAX][..], &[1, 262][..]] {
        let error = model
            .forward(ids)
            .expect_err("an out-of-range id must be refused");
        assert_eq!(error.code, "NOVA2104", "ids {ids:?} must be refused with NOVA2104");
    }
}

#[test]
fn deterministic_across_fixture_rebuilds() {
    let bytes_a = model_bytes();
    let bytes_b = build_real_model(REAL_SEED);
    assert_eq!(bytes_a, bytes_b, "same seed must produce byte-identical containers");
    let ids = [1, 5, 9, 13, 17, 21, 3, 8];
    with_temp_file("rebuild-a", &bytes_a, |path| {
        let a = RealModel::load(path).expect("the rebuilt container loads");
        let logits_a = a.forward(&ids).expect("the forward pass runs");
        with_temp_file("rebuild-b", &bytes_b, |path| {
            let b = RealModel::load(path).expect("the rebuilt container loads");
            let logits_b = b.forward(&ids).expect("the forward pass runs");
            assert_eq!(logits_a, logits_b, "identical containers must produce bit-identical logits");
        });
    });
}

#[test]
fn logits_are_not_uniform_over_vocab() {
    let model = load_model();
    let logits = model.forward(&[7, 11]).expect("the forward pass runs");
    assert!(
        logits.iter().any(|&value| value != 0.0),
        "the logits must not be all zero"
    );
    // At least one row must carry a non-degenerate spread over the vocabulary.
    let spread = logits.chunks_exact(REAL_VOCAB).any(|row| {
        let max = row.iter().copied().fold(f32::MIN, f32::max);
        let min = row.iter().copied().fold(f32::MAX, f32::min);
        max - min > 1e-6
    });
    assert!(spread, "the logits must not be constant over the vocabulary");
}

#[test]
fn final_norm_applied_after_blocks() {
    let bytes = model_bytes();
    let tampered = zero_final_norm_weight(&bytes);
    // The tamper produced a valid container (only the final norm is neutered).
    let model = RealModel::from_bytes(&tampered)
        .expect("the zeroed-final-norm container still passes the reader");
    let ids = [7, 11];
    let logits = model.forward(&ids).expect("the forward pass runs on the tampered container");
    assert!(
        logits.iter().all(|&value| value == 0.0f32),
        "zeroing final_norm.weight must zero the logits (rmsnorm multiplies by the weight); \
         the final norm is on the path"
    );
    // Both the dispatched path and the scalar reference carry the norm.
    let reference = model
        .forward_scalar_reference(&ids)
        .expect("the scalar reference runs on the tampered container");
    assert!(
        reference.iter().all(|&value| value == 0.0f32),
        "the scalar reference must agree on the neutered final norm"
    );
    // Sanity: the untampered model produces non-zero logits (i.e. the tamper is what zeroed them).
    let intact = RealModel::from_bytes(&bytes).expect("the untampered container loads");
    let intact_logits = intact.forward(&ids).expect("the forward pass runs on the intact container");
    assert!(
        intact_logits.iter().any(|&value| value != 0.0f32),
        "the untampered model must produce non-zero logits"
    );
}
