//! Phase 1 gate: one parsed index shared by all tensors, byte-identical reads.

use std::io::Cursor;

use nova_dart::file_store::ResidualFileStore;
use nova_dart::representation::ProgressiveWeights;
use nova_dart::tile::build_tile_metadata;
use nova_dart::writer::DartWriter;
use nova_dart::SharedResidualIndex;

fn tensor(seed: f32) -> (ProgressiveWeights, Vec<nova_dart::tile::TileMetadata>) {
    let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05 + seed).collect();
    let pw = ProgressiveWeights::from_f32(&w, 4, 4).unwrap();
    let mut base = vec![0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            base[r * 4 + c] = pw.base_i8[r * 4 + c] as f32 * pw.base_scale[r];
        }
    }
    let residual: Vec<f32> = (0..16).map(|i| w[i] - base[i]).collect();
    let tiles = build_tile_metadata(0, 4, 4, 2, 2, &residual, pw.residual_f16.as_ref().unwrap()).unwrap();
    (pw, tiles)
}

#[test]
fn shared_index_is_single_copy_with_identical_reads() {
    let (p0, mut t0) = tensor(0.0);
    let (p1, mut t1) = tensor(1.0);
    for tile in t0.iter_mut() { tile.tensor_id = 0; }
    for tile in t1.iter_mut() { tile.tensor_id = 1; }
    // Re-key each tensor's tile ids into disjoint global ranges.
    for (i, tile) in t1.iter_mut().enumerate() { tile.tile_id = 4 + i as u64; }

    let mut cursor = Cursor::new(Vec::new());
    let mut writer = DartWriter::new(&mut cursor).unwrap();
    writer.write_tensor(0, &p0, &t0).unwrap();
    writer.write_tensor(1, &p1, &t1).unwrap();
    let summary = writer.finish().unwrap();
    assert_eq!(summary.tensors, 2);
    assert_eq!(summary.tiles, 8);

    let path = std::env::temp_dir().join(format!("nova-shared-index-{}.dart", std::process::id()));
    std::fs::write(&path, cursor.into_inner()).unwrap();

    let shared = SharedResidualIndex::open(&path).unwrap();
    assert_eq!(shared.tile_count(), 8);
    assert_eq!(shared.tensor_partition_count(), 2);

    let mut s0 = shared.store_for(0).unwrap();
    let mut s1 = shared.store_for(1).unwrap();
    assert!(s0.same_index(&s1), "both stores must share the index allocation");
    assert_eq!(s0.tiles.len(), 4, "per-tensor view, not the full index");
    assert_eq!(s1.tiles.len(), 4);

    let mut legacy = ResidualFileStore::open(&path).unwrap();
    let pairs: Vec<(u64, u64)> = s0
        .tiles
        .iter()
        .chain(s1.tiles.iter())
        .map(|(id, record)| (*id, record.tensor_id))
        .collect();
    for (id, tensor_id) in pairs {
        let view = if tensor_id == 0 { &mut s0 } else { &mut s1 };
        assert_eq!(view.read_tile(id).unwrap(), legacy.read_tile(id).unwrap(), "tile {id}");
    }

    // Concurrent reads use one lock-protected cursor and stay deterministic.
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let shared = shared.clone();
            scope.spawn(move || {
                let mut store = shared.store_for(0).unwrap();
                for id in shared.tiles_for(0).iter().map(|r| r.tile_id) {
                    assert!(!store.read_tile(id).unwrap().is_empty());
                }
            });
        }
    });
    let _ = std::fs::remove_file(&path);
}
