//! DART-C13 — safe synthetic prototype of a combined base + INT8-residual
//! container. Demonstrates that a single file can serve both sections without
//! changing the C12 artefacts or the default path. This is a prototype test,
//! not a production format.

#![cfg(feature = "dart-int8-experimental")]

use std::fs::File;
use std::io::Read;

use nova_dart::experimental_format::{
    write_experimental, ExperimentalResidualIndex, ExperimentalTile,
};
use nova_dart::file_store::ResidualFileStore;
use nova_dart::representation::f32_to_f16_bits;
use nova_dart::tile::TilingPlan;
use nova_dart::writer::DartWriter;

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("nova_c13_{name}_{}.bin", std::process::id()))
}

#[test]
fn combined_container_serves_base_and_int8_residual() {
    let k = 64usize;
    let n = 64usize;
    let bf16_path = temp("bf16");
    let exp_path = temp("exp");
    let combined_path = temp("combined");

    // Minimal BF16 container with one tensor and one tile.
    let residual: Vec<u16> = (0..k * n).map(|_| f32_to_f16_bits(0.01)).collect();
    let weights = nova_dart::representation::ProgressiveWeights {
        base_i8: vec![3i8; k * n],
        base_scale: vec![0.5f32; k],
        residual_f16: Some(residual.clone()),
        k,
        n,
    };
    let plan = TilingPlan::new(64, 64, k, n).unwrap();
    let (meta, _) = plan.tile_metadata(0, 0, 1, 100, 0.0, 0.0, &residual).unwrap();
    let mut writer = DartWriter::new(File::create(&bf16_path).unwrap()).unwrap();
    writer.write_tensor(1, &weights, &[meta]).unwrap();
    writer.finish().unwrap();

    // INT8 residual container for the same tile.
    let tile = ExperimentalTile {
        tensor_id: 1,
        tile_id: 100,
        k_start: 0,
        k_end: 64,
        n_start: 0,
        n_end: 64,
        values: vec![0.5f32; k * n],
    };
    write_experimental(&exp_path, 256, 64, 64, &[tile]).unwrap();

    // Prototype combined container: header + base + whole v2Experiment file.
    let base_i8: Vec<u8> = weights.base_i8.iter().map(|&v| v as u8).collect();
    let base_scale: Vec<u8> = weights
        .base_scale
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let exp_bytes = std::fs::read(&exp_path).unwrap();
    let mut combined = Vec::new();
    combined.extend_from_slice(b"COMBINED");
    combined.extend_from_slice(&(base_i8.len() as u64).to_le_bytes());
    combined.extend_from_slice(&(base_scale.len() as u64).to_le_bytes());
    combined.extend_from_slice(&(exp_bytes.len() as u64).to_le_bytes());
    combined.extend_from_slice(&base_i8);
    combined.extend_from_slice(&base_scale);
    combined.extend_from_slice(&exp_bytes);
    std::fs::write(&combined_path, &combined).unwrap();

    // Read the prototype back: base and residual both come from one file.
    let mut reader = File::open(&combined_path).unwrap();
    let mut header = [0u8; 8];
    reader.read_exact(&mut header).unwrap();
    assert_eq!(&header, b"COMBINED");
    let mut lens = [0u8; 24];
    reader.read_exact(&mut lens).unwrap();
    let i8_len = u64::from_le_bytes(lens[0..8].try_into().unwrap()) as usize;
    let scale_len = u64::from_le_bytes(lens[8..16].try_into().unwrap()) as usize;
    let exp_len = u64::from_le_bytes(lens[16..24].try_into().unwrap()) as usize;
    let mut got_i8 = vec![0u8; i8_len];
    reader.read_exact(&mut got_i8).unwrap();
    assert_eq!(got_i8, base_i8);
    let mut got_scale = vec![0u8; scale_len];
    reader.read_exact(&mut got_scale).unwrap();
    assert_eq!(got_scale, base_scale);
    let mut got_exp = vec![0u8; exp_len];
    reader.read_exact(&mut got_exp).unwrap();
    assert_eq!(got_exp, exp_bytes);

    // The embedded v2Experiment section still verifies and decodes.
    std::fs::write(&exp_path, &got_exp).unwrap();
    let mut index = ExperimentalResidualIndex::open(&exp_path).unwrap();
    let decoded = index.read_tile_decoded(100).unwrap();
    let max_err = decoded
        .iter()
        .map(|v| (v - 0.5f32).abs())
        .fold(0f32, f32::max);
    assert!(max_err < 1e-4, "combined residual decode error {max_err}");

    // Original BF16 store still opens (no regression from the prototype).
    let store = ResidualFileStore::open(&bf16_path).unwrap();
    assert_eq!(store.tiles.len(), 1);

    let _ = std::fs::remove_file(&bf16_path);
    let _ = std::fs::remove_file(&exp_path);
    let _ = std::fs::remove_file(&combined_path);
}
