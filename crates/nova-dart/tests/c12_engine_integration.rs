//! DART-C12 — engine-level integration tests for the v2Experiment residual
//! path. Proves that an attached INT8 source actually replaces BF16 residual
//! bytes, and that corruption is surfaced instead of silently falling back.

#![cfg(feature = "dart-int8-experimental")]

use std::fs::File;
use std::sync::{Arc, Mutex};

use nova_dart::error::DartError;
use nova_dart::experimental_format::{
    write_experimental, ExperimentalResidualIndex, ExperimentalTile,
};
use nova_dart::file_store::{int8_tile_reads, int8_tile_reads_reset, ResidualFileStore};
use nova_dart::representation::f32_to_f16_bits;
use nova_dart::tile::TilingPlan;
use nova_dart::writer::DartWriter;

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("nova_c12_{name}_{}.bin", std::process::id()))
}

/// Build a minimal BF16 `.dart` file with one 64x64 tile whose residual is a
/// constant `value`, then return its path and tile id.
fn bf16_fixture(name: &str, value: f32) -> (std::path::PathBuf, u64) {
    let path = temp(name);
    let k = 64usize;
    let n = 64usize;
    let residual: Vec<u16> = (0..k * n).map(|_| f32_to_f16_bits(value)).collect();
    let weights = nova_dart::representation::ProgressiveWeights {
        base_i8: vec![0i8; k * n],
        base_scale: vec![1.0f32; k],
        residual_f16: Some(residual.clone()),
        k,
        n,
    };
    let plan = TilingPlan::new(64, 64, k, n).unwrap();
    let (meta, _) = plan.tile_metadata(0, 0, 1, 100, 0.0, 0.0, &residual).unwrap();
    let mut writer = DartWriter::new(File::create(&path).unwrap()).unwrap();
    writer.write_tensor(1, &weights, &[meta]).unwrap();
    writer.finish().unwrap();
    (path, 100)
}

/// Build a v2Experiment file for tile 100 with constant residual `value`.
fn int8_fixture(name: &str, value: f32) -> std::path::PathBuf {
    let path = temp(name);
    let tile = ExperimentalTile {
        tensor_id: 1,
        tile_id: 100,
        k_start: 0,
        k_end: 64,
        n_start: 0,
        n_end: 64,
        values: vec![value; 64 * 64],
    };
    write_experimental(&path, 256, 64, 64, &[tile]).unwrap();
    path
}

#[test]
fn attached_int8_source_replaces_bf16_residual_bytes() {
    // BF16 residual = 0.01, INT8 residual = 0.50. If the engine reads the
    // INT8 path, decoded values must be near 0.50, not 0.01.
    let (bf16_path, tile_id) = bf16_fixture("bf16_attach", 0.01);
    let int8_path = int8_fixture("int8_attach", 0.50);

    let mut store = ResidualFileStore::open(&bf16_path).unwrap();
    let index = ExperimentalResidualIndex::open(&int8_path).unwrap();
    int8_tile_reads_reset();
    store.attach_int8_source(Arc::new(Mutex::new(index)));

    let payload = store.read_tile(tile_id).unwrap();
    assert_eq!(payload.len(), 64 * 64);
    let decoded = f32::from_bits((payload[0] as u32) << 16);
    assert!(
        (decoded - 0.50).abs() < 1e-3,
        "expected INT8 residual ~0.50, got {decoded} — BF16 fallback detected"
    );
    assert_eq!(int8_tile_reads(), 1, "INT8 diagnostic counter did not increment");

    let _ = std::fs::remove_file(&bf16_path);
    let _ = std::fs::remove_file(&int8_path);
}

#[test]
fn corrupted_int8_payload_is_rejected_without_bf16_fallback() {
    let (bf16_path, tile_id) = bf16_fixture("bf16_corrupt", 0.01);
    let int8_path = int8_fixture("int8_corrupt", 0.50);

    // Flip one byte inside the first scale/payload region (offset 64).
    let mut bytes = std::fs::read(&int8_path).unwrap();
    bytes[64 + 2] ^= 0x40;
    std::fs::write(&int8_path, &bytes).unwrap();

    let mut store = ResidualFileStore::open(&bf16_path).unwrap();
    let index = ExperimentalResidualIndex::open(&int8_path).unwrap();
    store.attach_int8_source(Arc::new(Mutex::new(index)));
    let err = store.read_tile(tile_id).unwrap_err();
    assert_eq!(err, DartError::ChecksumMismatch, "corrupt INT8 tile was accepted");

    let _ = std::fs::remove_file(&bf16_path);
    let _ = std::fs::remove_file(&int8_path);
}

#[test]
fn unsupported_version_is_rejected_at_open() {
    let path = int8_fixture("int8_version", 0.25);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[9] = 99; // unsupported version
    // Repair header CRC so the version check is the first failure.
    let crc = nova_ir::crc32c::crc32c(&bytes[..60]);
    bytes[60..64].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(
        ExperimentalResidualIndex::open(&path).unwrap_err(),
        DartError::InvalidTileMetadata
    );
    let _ = std::fs::remove_file(&path);
}
