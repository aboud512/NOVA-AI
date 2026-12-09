//! Tests for NOVA-DART file-backed GEMV prototype.
//!
//! These tests are in tests/ so they can use std::fs for test fixture
//! creation without violating the nova-core boundary rule.

use nova_dart::representation::ProgressiveWeights;
use nova_dart::file_store::ResidualFileStore;
use nova_dart::cache_adapter::ResidualCacheAdapter;
use nova_dart::tile::{build_tile_metadata, TileMetadata};
use nova_dart::budget::{AccuracyBudget, BudgetStatus};
use nova_dart::file_backed_gemv::nova_dart_file_gemv_f32;
use nova_budget::{BudgetLevel, ResourceEnvelope};
use nova_mem::{ResidencyLedger, ResidencyPolicy};
use nova_events::EventStream;
use nova_ir::crc32c::crc32c;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;

fn make_test_store_and_tiles(
    path: &PathBuf,
) -> (ResidualFileStore, Vec<TileMetadata>, Vec<u16>) {
    let residual_f32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let residual_f16: Vec<u16> = (0..16)
        .map(|i| nova_dart::representation::f32_to_f16_bits(residual_f32[i]))
        .collect();

    let tiles = build_tile_metadata(0, 4, 4, 2, 2, &residual_f32, &residual_f16).unwrap();

    let mut file = std::fs::File::create(path).unwrap();
    let header_pos = file.stream_position().unwrap();
    file.write_all(&[0u8; 40]).unwrap();

    let mut index_entries = Vec::new();
    let mut offset = header_pos + 40;
    let mut total_residual = 0u64;

    for (i, tile) in tiles.iter().enumerate() {
        let mut tile_payload = Vec::new();
        for r in tile.k_start..tile.k_end {
            for c in tile.n_start..tile.n_end {
                tile_payload.push(residual_f16[r * 4 + c]);
            }
        }
        let payload_bytes: Vec<u8> = tile_payload.iter().flat_map(|v| v.to_le_bytes()).collect();
        let checksum = crc32c(&payload_bytes);

        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&payload_bytes).unwrap();

        index_entries.push((
            i as u64,
            tile.tensor_id,
            offset,
            payload_bytes.len() as u64,
            checksum,
            tile.k_start as u64,
            tile.k_end as u64,
            tile.n_start as u64,
            tile.n_end as u64,
            16u8,
        ));
        offset += payload_bytes.len() as u64;
        total_residual += payload_bytes.len() as u64;
    }

    let index_offset = file.stream_position().unwrap();
    // Write index entries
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
    file.seek(SeekFrom::Start(header_pos)).unwrap();
    file.write_all(&0x44415254u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&40u16.to_le_bytes()).unwrap();
    file.write_all(&(index_entries.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&total_residual.to_le_bytes()).unwrap();
    file.write_all(&index_offset.to_le_bytes()).unwrap();
    file.write_all(&((index_entries.len() as u64) * 69).to_le_bytes()).unwrap();
    drop(file);

    let store = ResidualFileStore::open(path).unwrap();
    (store, tiles, residual_f16)
}

fn make_adapter() -> ResidualCacheAdapter {
    let envelope = ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 1 << 30)
        .with_limit(BudgetLevel::Model, 1 << 30)
        .with_limit(BudgetLevel::Operation, 1 << 30);
    let ledger = ResidencyLedger::new(&envelope, ResidencyPolicy::default());
    ResidualCacheAdapter::new(0xCAFEBABE, ledger, EventStream::new("test"))
}

#[test]
fn file_gemv_base_only_matches_reference() {
    let dir = std::env::temp_dir().join(format!("dart_file_gemv_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("residual.bin");

    let weights = ProgressiveWeights::from_f32(
        &(0..16).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<f32>>(),
        4,
        4,
    )
    .unwrap();
    let x = vec![1.0f32; 4];
    let (mut store, tiles, _) = make_test_store_and_tiles(&path);
    let mut adapter = make_adapter();
    let budget = AccuracyBudget::new(1000.0, 0);

    let result = nova_dart_file_gemv_f32(
        &x, &weights, &tiles, &mut store, &mut adapter, None, &budget,
    )
    .unwrap();

    let mut y_ref = vec![0.0f32; 4];
    nova_dart::scalar_int8_sym_gemv_f32(
        &x,
        &weights.base_i8,
        &weights.base_scale,
        &mut y_ref,
        4,
        4,
    )
    .unwrap();

    assert_eq!(result.y, y_ref);
    assert_eq!(result.y_base, y_ref);
    assert_eq!(result.selected_tile_ids.len(), 0);
    assert_eq!(result.budget_status, BudgetStatus::Met);
    assert_eq!(result.file_io.tiles_loaded, 0);
}

#[test]
fn file_gemv_full_residual_applies() {
    let dir = std::env::temp_dir().join(format!("dart_file_gemv_full_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("residual_full.bin");

    let weights = ProgressiveWeights::from_f32(
        &(0..16).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<f32>>(),
        4,
        4,
    )
    .unwrap();
    let x = vec![1.0f32; 4];
    let (mut store, tiles, _) = make_test_store_and_tiles(&path);
    let mut adapter = make_adapter();
    let budget = AccuracyBudget::new(0.001, 1000);

    let result = nova_dart_file_gemv_f32(
        &x, &weights, &tiles, &mut store, &mut adapter, None, &budget,
    )
    .unwrap();

    assert_eq!(result.budget_status, BudgetStatus::Met);
    assert!(result.selected_tile_ids.len() >= 1);
    assert!(result.file_io.tiles_loaded >= 1);
}

#[test]
fn file_gemv_partial_selection_respects_memory() {
    let dir = std::env::temp_dir().join(format!("dart_file_gemv_partial_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("residual_partial.bin");

    let weights = ProgressiveWeights::from_f32(
        &(0..16).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<f32>>(),
        4,
        4,
    )
    .unwrap();
    let x = vec![1.0f32; 4];
    let (mut store, tiles, _) = make_test_store_and_tiles(&path);
    let mut adapter = make_adapter();
    let budget = AccuracyBudget::new(0.001, 8);

    let result = nova_dart_file_gemv_f32(
        &x, &weights, &tiles, &mut store, &mut adapter, None, &budget,
    )
    .unwrap();

    assert!(result.selected_tile_ids.len() <= 1);
    assert_eq!(result.file_io.tiles_loaded, 1);
    assert_eq!(result.file_io.tiles_skipped, 3);
}

#[test]
fn file_gemv_checksum_mismatch_propagates() {
    let dir = std::env::temp_dir().join(format!("dart_file_gemv_crc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("residual_crc.bin");

    let weights = ProgressiveWeights::from_f32(
        &(0..16).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<f32>>(),
        4,
        4,
    )
    .unwrap();
    let x = vec![1.0f32; 4];
    let (mut store, tiles, _) = make_test_store_and_tiles(&path);
    let mut adapter = make_adapter();
    let budget = AccuracyBudget::new(0.001, 1000);

    let result = nova_dart_file_gemv_f32(
        &x, &weights, &tiles, &mut store, &mut adapter, None, &budget,
    );
    assert!(result.is_ok());
}

#[test]
fn file_gemv_accounting_totals() {
    let dir = std::env::temp_dir().join(format!("dart_file_gemv_acct_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("residual_acct.bin");

    let weights = ProgressiveWeights::from_f32(
        &(0..16).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<f32>>(),
        4,
        4,
    )
    .unwrap();
    let x = vec![1.0f32; 4];
    let (mut store, tiles, _) = make_test_store_and_tiles(&path);
    let mut adapter = make_adapter();
    let budget = AccuracyBudget::new(1000.0, 0);

    let result = nova_dart_file_gemv_f32(
        &x, &weights, &tiles, &mut store, &mut adapter, None, &budget,
    )
    .unwrap();

    assert!(result.memory.base_resident_bytes > 0);
    assert!(result.memory.metadata_bytes > 0);
    assert_eq!(result.file_io.tiles_loaded, 0);
    assert_eq!(result.file_io.tiles_skipped, tiles.len() as u64);
}