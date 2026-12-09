//! Tests for NOVA-DART file store.
//!
//! These tests are in the tests/ directory so they can use std::fs for
//! test fixture creation without violating the nova-core boundary rule.

use nova_dart::file_store::ResidualFileStore;
use nova_dart::tile::TileMetadata;
use nova_ir::crc32c::crc32c;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};

const FILE_HEADER_SIZE: u64 = 40;
const DART_FILE_MAGIC: u32 = 0x44415254;
const DART_FILE_VERSION: u16 = 1;

fn make_test_file(path: &std::path::Path, tiles: &[(u64, TileMetadata, &[u16])]) {
    let mut file = File::create(path).unwrap();

    // Write placeholder header (will be fixed after index is known).
    let header_pos = file.stream_position().unwrap();
    file.write_all(&[0u8; FILE_HEADER_SIZE as usize]).unwrap();

    // Write tile payloads and build index.
    let mut index_entries = Vec::new();
    let mut offset = header_pos + FILE_HEADER_SIZE;
    let mut total_residual = 0u64;

    for (tile_id, meta, payload) in tiles {
        let payload_bytes: Vec<u8> = payload
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let checksum = crc32c(&payload_bytes);

        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&payload_bytes).unwrap();

        index_entries.push((
            *tile_id,
            meta.tensor_id,
            offset,
            payload_bytes.len() as u64,
            checksum,
            meta.k_start as u64,
            meta.k_end as u64,
            meta.n_start as u64,
            meta.n_end as u64,
            16u8,
        ));
        offset += payload_bytes.len() as u64;
        total_residual += payload_bytes.len() as u64;
    }

    let index_offset = offset;
    let index_size = (index_entries.len() as u64) * 69;

    // Write index.
    for (tile_id, tensor_id, off, len, cksum, ks, ke, ns, ne, prec) in &index_entries {
        file.write_all(&tile_id.to_le_bytes()).unwrap();
        file.write_all(&tensor_id.to_le_bytes()).unwrap();
        file.write_all(&off.to_le_bytes()).unwrap();
        file.write_all(&len.to_le_bytes()).unwrap();
        file.write_all(&cksum.to_le_bytes()).unwrap();
        file.write_all(&ks.to_le_bytes()).unwrap();
        file.write_all(&ke.to_le_bytes()).unwrap();
        file.write_all(&ns.to_le_bytes()).unwrap();
        file.write_all(&ne.to_le_bytes()).unwrap();
        file.write_all(&[*prec]).unwrap();
    }

    // Fix up header.
    let index_end = file.stream_position().unwrap();
    file.seek(SeekFrom::Start(header_pos)).unwrap();
    file.write_all(&DART_FILE_MAGIC.to_le_bytes()).unwrap();
    file.write_all(&DART_FILE_VERSION.to_le_bytes()).unwrap();
    file.write_all(&(FILE_HEADER_SIZE as u16).to_le_bytes()).unwrap();
    file.write_all(&(index_entries.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&total_residual.to_le_bytes()).unwrap();
    file.write_all(&index_offset.to_le_bytes()).unwrap();
    file.write_all(&index_size.to_le_bytes()).unwrap();
    file.seek(SeekFrom::Start(index_end)).unwrap();
}

fn tempfile_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("nova_dart_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn open_and_read_tile() {
    let dir = tempfile_dir();
    let path = dir.join("test_residual.bin");

    let meta = TileMetadata {
        tile_id: 1,
        tensor_id: 0,
        k_start: 0,
        k_end: 2,
        n_start: 0,
        n_end: 2,
        residual_offset: 0,
        residual_size_bytes: 8,
        max_abs_residual: 1.0,
        encoding_error_bound: 0.001,
        checksum: 0,
        precision_bits: 16,
    };
    let payload = [0x3000u16, 0x3100, 0x3200, 0x3300];

    make_test_file(&path, &[(1, meta, &payload)]);

    let mut store = ResidualFileStore::open(&path).unwrap();
    let read = store.read_tile(1).unwrap();
    assert_eq!(read, payload);
    assert_eq!(store.bytes_read(), 8);
    assert_eq!(store.read_ops(), 1);
}

#[test]
fn read_multiple_tiles() {
    let dir = tempfile_dir();
    let path = dir.join("multi_residual.bin");

    let meta1 = TileMetadata {
        tile_id: 1,
        tensor_id: 0,
        k_start: 0,
        k_end: 2,
        n_start: 0,
        n_end: 2,
        residual_offset: 0,
        residual_size_bytes: 8,
        max_abs_residual: 1.0,
        encoding_error_bound: 0.001,
        checksum: 0,
        precision_bits: 16,
    };
    let meta2 = TileMetadata {
        tile_id: 2,
        tensor_id: 0,
        k_start: 2,
        k_end: 4,
        n_start: 2,
        n_end: 4,
        residual_offset: 0,
        residual_size_bytes: 8,
        max_abs_residual: 1.0,
        encoding_error_bound: 0.001,
        checksum: 0,
        precision_bits: 16,
    };
    let payload1 = [0x3000u16, 0x3100, 0x3200, 0x3300];
    let payload2 = [0x3400u16, 0x3500, 0x3600, 0x3700];

    make_test_file(&path, &[(1, meta1, &payload1), (2, meta2, &payload2)]);

    let mut store = ResidualFileStore::open(&path).unwrap();
    let read1 = store.read_tile(1).unwrap();
    let read2 = store.read_tile(2).unwrap();
    assert_eq!(read1, payload1);
    assert_eq!(read2, payload2);
    assert_eq!(store.bytes_read(), 16);
    assert_eq!(store.read_ops(), 2);
}

#[test]
fn unknown_tile_refused() {
    let dir = tempfile_dir();
    let path = dir.join("empty_residual.bin");
    let meta = TileMetadata {
        tile_id: 1,
        tensor_id: 0,
        k_start: 0,
        k_end: 1,
        n_start: 0,
        n_end: 1,
        residual_offset: 0,
        residual_size_bytes: 2,
        max_abs_residual: 1.0,
        encoding_error_bound: 0.0,
        checksum: 0,
        precision_bits: 16,
    };
    make_test_file(&path, &[(1, meta, &[0x3000u16])]);

    let mut store = ResidualFileStore::open(&path).unwrap();
    assert!(store.read_tile(999).is_err());
}

#[test]
fn checksum_mismatch_detected() {
    let dir = tempfile_dir();
    let path = dir.join("bad_residual.bin");

    // Write a file with a deliberately wrong checksum in the index.
    let mut file = File::create(&path).unwrap();
    file.write_all(&[0u8; FILE_HEADER_SIZE as usize]).unwrap();

    let payload = [0x3000u16, 0x3100];
    let payload_bytes: Vec<u8> = payload.iter().flat_map(|v| v.to_le_bytes()).collect();
    file.write_all(&payload_bytes).unwrap();

    // Wrong checksum.
    let wrong_checksum: u32 = 0xDEADBEEF;
    let tile_id: u64 = 1;
    let tensor_id: u64 = 0;
    let offset: u64 = FILE_HEADER_SIZE;
    let len: u64 = 4;
    let index_offset = FILE_HEADER_SIZE + len; // Index starts after payload
    file.write_all(&tile_id.to_le_bytes()).unwrap();
    file.write_all(&tensor_id.to_le_bytes()).unwrap();
    file.write_all(&offset.to_le_bytes()).unwrap();
    file.write_all(&len.to_le_bytes()).unwrap();
    file.write_all(&wrong_checksum.to_le_bytes()).unwrap();
    file.write_all(&0u64.to_le_bytes()).unwrap(); // k_start
    file.write_all(&1u64.to_le_bytes()).unwrap(); // k_end
    file.write_all(&0u64.to_le_bytes()).unwrap(); // n_start
    file.write_all(&2u64.to_le_bytes()).unwrap(); // n_end
    file.write_all(&[16u8]).unwrap();

    file.write_all(&0u64.to_le_bytes()).unwrap(); // tensor_count = 1
    file.flush().unwrap();

    // Re-open and fix header properly.
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(&DART_FILE_MAGIC.to_le_bytes()).unwrap();
    file.write_all(&DART_FILE_VERSION.to_le_bytes()).unwrap();
    file.write_all(&(FILE_HEADER_SIZE as u16).to_le_bytes()).unwrap();
    file.write_all(&1u64.to_le_bytes()).unwrap(); // tensor_count
    file.write_all(&4u64.to_le_bytes()).unwrap(); // residual_bytes
    file.write_all(&index_offset.to_le_bytes()).unwrap(); // index_offset
    file.write_all(&69u64.to_le_bytes()).unwrap(); // index_size

    let mut store = ResidualFileStore::open(&path).unwrap();
    assert!(matches!(
        store.read_tile(1),
        Err(nova_dart::error::DartError::ChecksumMismatch)
    ));
}

#[test]
fn truncated_file_refused() {
    let dir = tempfile_dir();
    let path = dir.join("truncated.bin");

    let meta = TileMetadata {
        tile_id: 1,
        tensor_id: 0,
        k_start: 0,
        k_end: 1,
        n_start: 0,
        n_end: 2,
        residual_offset: 0,
        residual_size_bytes: 4,
        max_abs_residual: 1.0,
        encoding_error_bound: 0.0,
        checksum: 0,
        precision_bits: 16,
    };
    // Only write 2 bytes instead of 4.
    let payload = [0x3000u16];
    make_test_file(&path, &[(1, meta, &payload)]);

    let mut store = ResidualFileStore::open(&path).unwrap();
    assert!(store.read_tile(1).is_err());
}