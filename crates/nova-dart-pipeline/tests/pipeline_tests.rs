//! C-3 — Integration tests for NOVA-DART Pipeline.
//!
//! These tests are in tests/ directory to allow std::fs usage for test fixture
//! creation without violating the nova-core boundary rule.

use nova_dart_pipeline::layer::{DenseLayer, LayerConfig};
use nova_dart_pipeline::pipeline::{ExecutionController, ExecutionMode};
use nova_dart::budget::AccuracyBudget;
use nova_dart::representation::ProgressiveWeights;
use nova_dart::file_store::ResidualFileStore;
use nova_dart::tile::{build_tile_metadata, TileMetadata};
use std::io::{Read, Seek, Write};
use std::path::PathBuf;

fn make_test_store_and_tiles(
    path: &PathBuf,
    k: usize,
    n: usize,
    tile_k: usize,
    tile_n: usize,
) -> (ResidualFileStore, Vec<TileMetadata>, ProgressiveWeights) {
    let weights: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let pw = ProgressiveWeights::from_f32(&weights, k, n).unwrap();

    // Compute residual F32 values
    let mut residual_f32 = vec![0.0f32; k * n];
    for r in 0..k {
        let scale = pw.base_scale[r];
        let row_start = r * n;
        for c in 0..n {
            let base_val = pw.base_i8[row_start + c] as f32 * scale;
            residual_f32[row_start + c] = weights[row_start + c] - base_val;
        }
    }
    let residual_f16: Vec<u16> = (0..(k * n))
        .map(|i| nova_dart::representation::f32_to_f16_bits(residual_f32[i]))
        .collect();

    let tiles = build_tile_metadata(0, k, n, tile_k, tile_n, &residual_f32, &residual_f16).unwrap();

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
                let idx = r * n + c;
                tile_payload.push(residual_f16[idx]);
            }
        }
        let payload_bytes: Vec<u8> = tile_payload.iter().flat_map(|v| v.to_le_bytes()).collect();
        let checksum = nova_ir::crc32c::crc32c(&payload_bytes);

        file.seek(std::io::SeekFrom::Start(offset)).unwrap();
        file.write_all(&payload_bytes).unwrap();

        index_entries.push((
            i as u64,
            0, // tensor_id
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
    // Write index entries at index_offset
    file.seek(std::io::SeekFrom::Start(index_offset)).unwrap();
    for (tile_id, tensor_id, off, len, cksum, ks, ke, ns, ne, prec) in &index_entries {
        file.write_all(&tile_id.to_le_bytes()).unwrap();
        file.write_all(&(*tensor_id as u64).to_le_bytes()).unwrap();
        file.write_all(&off.to_le_bytes()).unwrap();
        file.write_all(&len.to_le_bytes()).unwrap();
        file.write_all(&cksum.to_le_bytes()).unwrap();
        file.write_all(&ks.to_le_bytes()).unwrap();
        file.write_all(&ke.to_le_bytes()).unwrap();
        file.write_all(&ns.to_le_bytes()).unwrap();
        file.write_all(&ne.to_le_bytes()).unwrap();
        file.write_all(&[*prec]).unwrap();
    }
    file.seek(std::io::SeekFrom::Start(header_pos)).unwrap();
    file.write_all(&0x44415254u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&40u16.to_le_bytes()).unwrap();
    file.write_all(&(index_entries.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&total_residual.to_le_bytes()).unwrap();
    file.write_all(&index_offset.to_le_bytes()).unwrap();
    file.write_all(&((index_entries.len() as u64) * 69).to_le_bytes()).unwrap();
    file.sync_all().unwrap();
    eprintln!("DEBUG: file size after write: {}", std::fs::metadata(path).unwrap().len());
    drop(file);

    eprintln!("DEBUG: file size after write: {}", std::fs::metadata(path).unwrap().len());
    eprintln!("DEBUG: index_offset: {}", index_offset);
    eprintln!("DEBUG: total_residual: {}", total_residual);
    eprintln!("DEBUG: index_entries.len(): {}", index_entries.len());

    let store = match ResidualFileStore::open(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("DEBUG: open failed: {:?}", e);
            if let Ok(metadata) = std::fs::metadata(path) {
                eprintln!("DEBUG: file size: {}", metadata.len());
                eprintln!("DEBUG: expected size: {}", 40 + tiles.len() as u64 * 69 + tiles.iter().map(|t| t.k_len() * t.n_len() * 2).sum::<usize>() as u64);
            }
            if let Ok(mut f) = std::fs::File::open(path) {
                let mut buf = [0u8; 40];
                if f.read_exact(&mut buf).is_ok() {
                    eprintln!("DEBUG: header magic: {:08x}", u32::from_le_bytes([buf[0],buf[1],buf[2],buf[3]]));
                    eprintln!("DEBUG: header version: {}", u16::from_le_bytes([buf[4],buf[5]]));
                    eprintln!("DEBUG: header_size: {}", u16::from_le_bytes([buf[6],buf[7]]));
                    eprintln!("DEBUG: tensor_count: {}", u64::from_le_bytes([buf[8],buf[9],buf[10],buf[11],buf[12],buf[13],buf[14],buf[15]]));
                    eprintln!("DEBUG: residual_bytes: {}", u64::from_le_bytes([buf[16],buf[17],buf[18],buf[19],buf[20],buf[21],buf[22],buf[23]]));
                    eprintln!("DEBUG: index_offset: {}", u64::from_le_bytes([buf[24],buf[25],buf[26],buf[27],buf[28],buf[29],buf[30],buf[31]]));
                    eprintln!("DEBUG: index_size: {}", u64::from_le_bytes([buf[32],buf[33],buf[34],buf[35],buf[36],buf[37],buf[38],buf[39]]));
                }
            }
            panic!("store open failed: {:?}", e);
        }
    };
    (store, tiles, pw)
}

fn make_layer_config(layer_id: u64, k: usize, n: usize) -> LayerConfig {
    LayerConfig {
        layer_id,
        k,
        n,
        tile_k: k / 2,
        tile_n: n / 2,
        tensor_id: 0,
    }
}

fn make_weights(k: usize, n: usize) -> Vec<f32> {
    (0..(k * n)).map(|i| (i as f32) * 0.5 - 3.0).collect()
}

fn make_activations(m: usize, k: usize) -> Vec<f32> {
    (0..(m * k)).map(|i| (i as f32) * 0.25 - 1.0).collect()
}

fn make_empty_store(path: &std::path::Path) -> ResidualFileStore {
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&0x44415254u32.to_le_bytes()).unwrap(); // magic
    file.write_all(&1u16.to_le_bytes()).unwrap(); // version
    file.write_all(&40u16.to_le_bytes()).unwrap(); // header_size
    file.write_all(&0u64.to_le_bytes()).unwrap(); // tensor_count
    file.write_all(&0u64.to_le_bytes()).unwrap(); // residual_bytes
    let index_offset = 40u64;
    file.write_all(&index_offset.to_le_bytes()).unwrap(); // index_offset
    file.write_all(&0u64.to_le_bytes()).unwrap(); // index_size
    drop(file);
    ResidualFileStore::open(path).unwrap()
}

#[test]
fn single_layer_gemm_base_only() {
    let config = make_layer_config(0, 4, 4);
    let weights = make_weights(4, 4);
    let layer = DenseLayer::base_only(config, &weights).unwrap();
    let activations = make_activations(3, 4);

    let mut controller = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::BaseOnly,
        AccuracyBudget::new(1000.0, 0),
        0,
    );

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store.bin");
    let mut store = make_empty_store(&path);

    let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();
    assert_eq!(result.output.len(), 3 * 4);
    assert_eq!(result.output_base.len(), 3 * 4);
    assert_eq!(result.selected_tile_ids.len(), 0);
    assert_eq!(result.budget_status, nova_dart::budget::BudgetStatus::Met);
}

#[test]
fn single_layer_gemv_base_only() {
    let config = make_layer_config(0, 4, 4);
    let weights = make_weights(4, 4);
    let layer = DenseLayer::base_only(config, &weights).unwrap();
    let activations = make_activations(1, 4);

    let mut controller = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::BaseOnly,
        AccuracyBudget::new(1000.0, 0),
        0,
    );

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test2_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store2.bin");
    let mut store = make_empty_store(&path);

    let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();
    assert_eq!(result.output.len(), 4);
    assert_eq!(result.output_base.len(), 4);
    assert_eq!(result.selected_tile_ids.len(), 0);
    assert_eq!(result.budget_status, nova_dart::budget::BudgetStatus::Met);
}

#[test]
fn multi_layer_execution() {
    let config1 = make_layer_config(0, 4, 4);
    let config2 = make_layer_config(1, 4, 4);
    let weights1 = make_weights(4, 4);
    let weights2 = make_weights(4, 4);
    let layer1 = DenseLayer::base_only(config1, &weights1).unwrap();
    let layer2 = DenseLayer::base_only(config2, &weights2).unwrap();
    let activations = make_activations(2, 4);

    let mut controller = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::BaseOnly,
        AccuracyBudget::new(1000.0, 0),
        0,
    );

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test3_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store3.bin");
    let mut store = make_empty_store(&path);

    let result = controller.execute_pipeline(&[layer1, layer2], &activations, &mut store).unwrap();
    assert_eq!(result.layer_results.len(), 2);
    assert_eq!(result.final_output.len(), 2 * 4);
    assert!(result.all_budgets_met);
}

#[test]
fn deterministic_execution() {
    let config = make_layer_config(0, 4, 4);
    let weights = make_weights(4, 4);
    let layer = DenseLayer::base_only(config, &weights).unwrap();
    let activations = make_activations(2, 4);

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test4_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store4.bin");
    let mut store = make_empty_store(&path);

    let mut c1 = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::BaseOnly,
        AccuracyBudget::new(1000.0, 0),
        0,
    );
    let mut c2 = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::BaseOnly,
        AccuracyBudget::new(1000.0, 0),
        0,
    );

    let r1 = c1.execute_layer(&layer, &activations, &mut store).unwrap();
    let r2 = c2.execute_layer(&layer, &activations, &mut store).unwrap();

    assert_eq!(r1.output, r2.output);
    assert_eq!(r1.output_base, r2.output_base);
}

#[test]
fn full_residual_selection() {
    let config = make_layer_config(0, 4, 4);
    let weights = make_weights(4, 4);
    let layer = DenseLayer::from_f32(config, &weights).unwrap();
    let activations = make_activations(2, 4);

    let mut controller = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::FullResidual,
        AccuracyBudget::new(0.001, 10000),
        10000,
    );

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test5_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store5.bin");
    let (mut store, _tiles, _) = make_test_store_and_tiles(&path, 4, 4, 2, 2);

    let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();
    assert!(result.selected_tile_ids.len() >= 1);
    assert_eq!(result.budget_status, nova_dart::budget::BudgetStatus::Met);
}

#[test]
fn accuracy_budget_unmet() {
    let config = make_layer_config(0, 4, 4);
    let weights = make_weights(4, 4);
    let layer = DenseLayer::from_f32(config, &weights).unwrap();
    let activations = make_activations(2, 4);

    let mut controller = ExecutionController::new(
        0xCAFEBABE,
        ExecutionMode::PartialResidual,
        AccuracyBudget::new(0.001, 0),
        0,
    );

    let dir = std::env::temp_dir().join(format!("dart_pipeline_test6_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_store6.bin");
    let (mut store, _tiles, _) = make_test_store_and_tiles(&path, 4, 4, 2, 2);

    let result = controller.execute_layer(&layer, &activations, &mut store).unwrap();
    assert_eq!(result.selected_tile_ids.len(), 0);
}