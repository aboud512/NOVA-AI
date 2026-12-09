//! Shared helpers for the `nova-models` integration suites: temp-file
//! handling and header re-sealing after in-place edits of a fixture image.
//!
//! Nothing is committed as a binary fixture — every test builds its
//! containers into a temporary directory and removes the file afterwards.
//! Each test binary uses a different subset of these helpers, hence the
//! module-level allow.

#![allow(dead_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A unique temporary path for one test case.
pub fn temp_path(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!("nova-models-test-{}-{id}-{tag}", std::process::id()));
    path
}

/// Write `bytes` to a fresh temp path, run `check` on it, and always remove the file.
pub fn with_temp_file(tag: &str, bytes: &[u8], check: impl FnOnce(&std::path::Path)) {
    let path = temp_path(tag);
    fs::write(&path, bytes).expect("temp file writes");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&path)));
    let _ = fs::remove_file(&path);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}

/// Read a `u32` little-endian field at `offset`.
fn field_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("slice length checked"))
}

/// Find the header checksum offset of a fixture `.nvm` image:
/// tool_len is stored at byte 16; the checksum field sits after
/// `architecture_id u32 | parameter_count u64 | tensor_count u32 |
/// quant_scheme_id u16 | metadata_length u32 | header_length u32 |
/// section_table_offset u64 | section_count u32`.
pub fn nvm_header_checksum_offset(bytes: &[u8]) -> usize {
    let tool_len = field_u32(bytes, 16) as usize;
    20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4
}

/// Find the header checksum offset of a fixture `.nvt` image.
pub fn nvt_header_checksum_offset(bytes: &[u8]) -> usize {
    let tool_len = field_u32(bytes, 16) as usize;
    20 + tool_len + 4 + 4 + 8 + 4
}

/// Re-seal the header CRC32C of a `.nvm` image after an in-place header edit.
pub fn reseal_nvm_header(bytes: &mut [u8]) {
    let offset = nvm_header_checksum_offset(bytes);
    let computed = nova_ir::crc32c::crc32c(&bytes[..offset]);
    bytes[offset..offset + 4].copy_from_slice(&computed.to_le_bytes());
}

/// Re-seal the header CRC32C of a `.nvt` image after an in-place header edit.
pub fn reseal_nvt_header(bytes: &mut [u8]) {
    let offset = nvt_header_checksum_offset(bytes);
    let computed = nova_ir::crc32c::crc32c(&bytes[..offset]);
    bytes[offset..offset + 4].copy_from_slice(&computed.to_le_bytes());
}

/// Re-seal the CRC32C of one section of a fixture image after an in-place edit.
/// `name` must match a section in the image's table.
pub fn reseal_section(bytes: &mut [u8], name: &str) {
    let table_offset = field_u64(bytes, section_table_offset_field(bytes)) as usize;
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;

    // First pass: locate the entry and compute the new CRC (immutable borrow).
    let mut patch: Option<(usize, u32)> = None;
    for index in 0..section_count {
        let entry_start = table_offset + index * 40;
        let entry = &bytes[entry_start..entry_start + 40];
        let name_len = entry[..16].iter().position(|&b| b == 0).unwrap_or(16);
        if &entry[..name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(entry[16..24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(entry[24..32].try_into().expect("slice length checked")) as usize;
            let computed = nova_ir::crc32c::crc32c(&bytes[offset..offset + size]);
            patch = Some((entry_start + 32, computed));
            break;
        }
    }
    if let Some((checksum_field, computed)) = patch {
        bytes[checksum_field..checksum_field + 4].copy_from_slice(&computed.to_le_bytes());
    }
}

/// Locate a section's payload range `(offset, size)` in a fixture image by scanning the table.
pub fn section_payload_range(bytes: &[u8], name: &str) -> (usize, usize) {
    let table_offset = field_u64(bytes, section_table_offset_field(bytes)) as usize;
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

fn section_table_offset_field(bytes: &[u8]) -> usize {
    // .nvm: after producer_toolchain; .nvt: after vocab_size/merge_count.
    let tool_len = field_u32(bytes, 16) as usize;
    if bytes.starts_with(b"NVM\x01") {
        20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4
    } else {
        20 + tool_len + 4 + 4
    }
}

fn section_count_field(bytes: &[u8]) -> usize {
    // .nvm: ... | section_table_offset u64 | section_count u32
    // .nvt: ... | section_table_offset u64 | section_count u32
    section_table_offset_field(bytes) + 8
}

fn field_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("slice length checked"))
}
