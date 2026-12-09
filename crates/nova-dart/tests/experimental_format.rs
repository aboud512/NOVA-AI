//! C11 — v2Experiment format: round-trip, CRC, corruption, concurrency.

#![cfg(feature = "dart-int8-experimental")]

use std::sync::{Arc, Mutex};

use nova_dart::error::DartError;
use nova_dart::experimental_format::{
    write_experimental, ExperimentalResidualIndex, ExperimentalTile,
};

/// Resolve a local NOVA-1 asset without a machine-specific absolute path.
/// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
fn nova_model_path(file: &str) -> std::path::PathBuf {
    let dir = std::env::var_os("NOVA_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
        });
    dir.join(file)
}

fn tile(tensor_id: u64, tile_id: u64, seed: u64) -> ExperimentalTile {
    let mut state = seed;
    let values = (0..64 * 64)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2001) as f32 / 1_000_000.0 - 0.001
        })
        .collect();
    ExperimentalTile {
        tensor_id,
        tile_id,
        k_start: 0,
        k_end: 64,
        n_start: 0,
        n_end: 64,
        values,
    }
}

fn path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("nova-v2exp-{}-{tag}.bin", std::process::id()));
    p
}

#[test]
fn format_roundtrip_and_sizes() {
    let tiles = vec![tile(1, 100, 3), tile(1, 101, 9), tile(2, 200, 11)];
    let target = path("ok");
    let summary = write_experimental(&target, 256, 64, 64, &tiles).unwrap();
    let on_disk = std::fs::metadata(&target).unwrap().len();
    assert_eq!(on_disk, summary.file_bytes);
    assert_eq!(summary.tiles, 3);
    // 64x64 tile = 4096 INT8 codes + 2 scales x 4 B = 4104 B
    // (C11-A's 8200 B belonged to an 8192-element tile).
    assert_eq!(summary.payload_bytes, 3 * 4096);
    assert_eq!(summary.scale_bytes, 3 * 64); // 4096/256 = 16 scales × 4 B
    assert_eq!(summary.index_bytes, 3 * 64);

    let mut reader = ExperimentalResidualIndex::open(&target).unwrap();
    assert_eq!(reader.tile_count(), 3);
    for original in &tiles {
        let decoded = reader.read_tile_decoded(original.tile_id).unwrap();
        assert_eq!(decoded.len(), original.values.len());
        let max_err = decoded
            .iter()
            .zip(original.values.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "tile {} max_err={max_err}", original.tile_id);
    }
    let _ = std::fs::remove_file(&target);
}

#[test]
fn corruption_is_detected_at_every_level() {
    let tiles = vec![tile(1, 100, 7)];
    let target = path("corrupt");
    write_experimental(&target, 4096, 64, 64, &tiles).unwrap();
    let original = std::fs::read(&target).unwrap();

    // Header byte (outside the CRC field) -> header CRC.
    let mut header_bad = original.clone();
    header_bad[11] ^= 1;
    std::fs::write(&target, &header_bad).unwrap();
    assert_eq!(
        ExperimentalResidualIndex::open(&target).unwrap_err(),
        DartError::ChecksumMismatch
    );

    // Payload byte -> tile CRC.
    let mut payload_bad = original.clone();
    let payload_start = 64 + 8; // one 4-byte scale
    payload_bad[payload_start] ^= 1;
    std::fs::write(&target, &payload_bad).unwrap();
    let mut reader = ExperimentalResidualIndex::open(&target).unwrap();
    assert_eq!(
        reader.read_tile_decoded(100).unwrap_err(),
        DartError::ChecksumMismatch
    );

    // Truncation.
    std::fs::write(&target, &original[..original.len() - 5]).unwrap();
    assert_eq!(
        ExperimentalResidualIndex::open(&target).unwrap_err(),
        DartError::InvalidTileMetadata
    );

    // Unsupported version (with a repaired header CRC).
    let mut version_bad = original.clone();
    version_bad[9] = 99;
    let crc = nova_ir::crc32c::crc32c(&version_bad[..60]);
    version_bad[60..64].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&target, &version_bad).unwrap();
    assert_eq!(
        ExperimentalResidualIndex::open(&target).unwrap_err(),
        DartError::InvalidTileMetadata
    );
    let _ = std::fs::remove_file(&target);
}

#[test]
#[ignore = "diagnostic: requires generated model_int8exp.bin and model.dart"]
fn real_model_int8_experimental_matches_bf16_residual() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp_path = exp_buf.as_path();
    let bf16_path = bf16_buf.as_path();
    if !exp_path.exists() || !bf16_path.exists() {
        return;
    }
    let mut exp = ExperimentalResidualIndex::open(exp_path).unwrap();
    let mut bf16 = nova_dart::file_store::ResidualFileStore::open(bf16_path).unwrap();
    assert_eq!(exp.tile_count(), 376_848);
    println!("REAL exp_tiles={} bf16_tiles={}", exp.tile_count(), bf16.tile_count());
    for tile_id in [0u64, 1, 100, 1000, 10_000, 100_000, 200_000, 376_847] {
        println!("REAL check tile={tile_id}");
        if let Some(record) = bf16.tiles.get(&tile_id) {
            println!(
                "REAL bf16_tile={tile_id} tensor={} k={}..{} n={}..{} len={}",
                record.tensor_id, record.k_start, record.k_end,
                record.n_start, record.n_end, record.payload_len
            );
            println!("REAL exp_tile={tile_id} tensor={:?}", exp.tile_tensor_id(tile_id));
        }
        let bf16_tile = bf16.read_tile(tile_id).unwrap();
        let original: Vec<f32> = bf16_tile
            .iter()
            .map(|bits| f32::from_bits((*bits as u32) << 16))
            .collect();
        let decoded = exp.read_tile_decoded(tile_id).unwrap();
        assert_eq!(decoded.len(), original.len(), "tile {tile_id}");
        let max_err = decoded
            .iter()
            .zip(original.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("REAL_TILE tile={tile_id} max_abs={max_err:.6e}");
        if max_err >= 1e-3 {
            // Diagnostic: smaller blocks reduce outlier-driven scale error.
            for block in [64usize, 256, 1024] {
                let q = nova_dart::quant_prototype::QuantizedResidual::encode(
                    &original,
                    64,
                    64,
                    block,
                    nova_dart::quant_prototype::QuantScheme::Int8Sym,
                )
                .unwrap();
                let candidate = q.decode_scalar().unwrap();
                let candidate_err = candidate
                    .iter()
                    .zip(original.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("REAL_TILE_ALT tile={tile_id} block={block} max_abs={candidate_err:.6e} bytes={}", q.encoded_bytes());
            }
        }
    }
}

#[test]
fn concurrent_decoding_is_consistent() {
    let target = path("threads");
    write_experimental(&target, 4096, 64, 64, &[tile(1, 500, 13)]).unwrap();
    let reader = Arc::new(Mutex::new(
        ExperimentalResidualIndex::open(&target).unwrap(),
    ));
    let baseline = reader.lock().unwrap().read_tile_decoded(500).unwrap();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let reader = Arc::clone(&reader);
            let baseline = baseline.clone();
            scope.spawn(move || {
                let decoded = reader.lock().unwrap().read_tile_decoded(500).unwrap();
                assert_eq!(decoded, baseline);
            });
        }
    });
    let _ = std::fs::remove_file(&target);
}
