//! Phase A — DART v2 writer round-trip and numeric equivalence.
//! No engine involvement: this proves the container is self-contained and
//! that the existing v1 reader can still read v2 residual tiles.

use std::io::Cursor;

use nova_dart::file_store::ResidualFileStore;
use nova_dart::representation::ProgressiveWeights;
use nova_dart::tile::build_tile_metadata;
use nova_dart::writer::DartWriter;

fn fixture() -> (Vec<f32>, ProgressiveWeights, Vec<nova_dart::tile::TileMetadata>) {
    let w: Vec<f32> = (0..16)
        .map(|i| ((i as f32) * 0.37 - 2.5) * (if i % 3 == 0 { -1.0 } else { 1.0 }))
        .collect();
    let pw = ProgressiveWeights::from_f32(&w, 4, 4).expect("representation builds");
    let mut base = vec![0.0f32; 16];
    for row in 0..4 {
        for col in 0..4 {
            base[row * 4 + col] = pw.base_i8[row * 4 + col] as f32 * pw.base_scale[row];
        }
    }
    let residual: Vec<f32> = (0..16).map(|i| w[i] - base[i]).collect();
    let tiles = build_tile_metadata(
        0,
        4,
        4,
        2,
        2,
        &residual,
        pw.residual_f16.as_ref().unwrap(),
    )
    .expect("tile metadata builds");
    (w, pw, tiles)
}

#[test]
fn v2_container_is_self_contained_and_bit_exact_on_tiles() {
    let (original, pw, tiles) = fixture();
    let tile_ids: Vec<u64> = tiles.iter().map(|t| t.tile_id).collect();

    let mut cursor = Cursor::new(Vec::new());
    let mut writer = DartWriter::new(&mut cursor).expect("writer opens");
    writer
        .write_tensor(0, &pw, &tiles)
        .expect("tensor writes");
    let summary = writer.finish().expect("container finalises");
    assert_eq!(summary.tensors, 1);
    assert_eq!(summary.tiles, tiles.len());

    let path = std::env::temp_dir().join(format!(
        "nova-dart-v2-roundtrip-{}.dart",
        std::process::id()
    ));
    std::fs::write(&path, cursor.into_inner()).expect("fixture writes");

    let mut store = ResidualFileStore::open(&path).expect("v1 reader opens v2 container");
    assert_eq!(store.tile_count(), tiles.len());

    let residual = pw.residual_f16.as_ref().unwrap();
    for &tile_id in &tile_ids {
        let meta = tiles[tile_id as usize].clone();
        let loaded = store.read_tile(tile_id).expect("tile reads with CRC-32C");
        let mut expected = Vec::new();
        for row in meta.k_start..meta.k_end {
            for col in meta.n_start..meta.n_end {
                expected.push(residual[row * 4 + col]);
            }
        }
        assert_eq!(loaded, expected, "tile payload is bit-exact");
    }

    let (base_i8, base_scale) = store.read_base(0).expect("base section reads");
    assert_eq!(base_i8, pw.base_i8);
    assert_eq!(base_scale, pw.base_scale);

    let decoded = pw.decode_to_f32().expect("progressive decode");
    let max_err = decoded
        .iter()
        .zip(original.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("max_abs_error_vs_original_f32={max_err}");
    assert!(max_err < 0.05, "lossy residual error must stay small");
    let _ = std::fs::remove_file(&path);
}
