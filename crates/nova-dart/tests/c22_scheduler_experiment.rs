//! DART-C22 — isolated Base+Residual scheduling experiment (test-only).
//!
//! Compares two orderings of the SAME existing operations on the SAME real
//! DART tiles, without changing any kernel, arithmetic order, or engine path:
//!
//!   interleaved : for each tile, stage raw INT8 payload, then apply it
//!   stage_first : stage all tiles of one tensor (bounded byte budget), then
//!                 apply them in the identical order
//!
//! Both write residual contributions into y in the same tile/row/column order,
//! so FP32 accumulation semantics are unchanged. This module is NEVER used by
//! production code; it is a benchmark-only prototype.

#![cfg(feature = "dart-int8-fused-experimental")]

use std::time::Instant;

use nova_dart::cache_adapter::{fused_outcomes_reset, ResidualCacheAdapter};
use nova_dart::experimental_format::ExperimentalResidualIndex;
use nova_budget::ResourceEnvelope;
use nova_events::EventStream;
use nova_mem::{cache::TileKey, ResidencyLedger, ResidencyPolicy};
use nova_tensor::apply_int8_residual_gemv_f32_auto;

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

const CAP: usize = 160_000;
const BUDGET: u64 = 16 * 1024 * 1024;

fn adapter() -> ResidualCacheAdapter {
    let mut cache = ResidualCacheAdapter::new(
        0xC22,
        ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
        EventStream::new("c22-scheduler"),
    );
    cache.set_int8_ceiling(BUDGET);
    cache
}

fn apply_one(
    cache: &mut ResidualCacheAdapter,
    y: &mut [f32],
    x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize,
) {
    let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: (k0 * 1000 + n0) as u64 };
    let payload = cache.get_int8(key).expect("staged payload");
    apply_int8_residual_gemv_f32_auto(
        y, &payload.codes, &payload.scales, x,
        k0, k1, n0, n1, CAP, payload.block,
    ).unwrap();
    cache.unpin_int8(key);
}

#[test]
#[ignore = "C22 scheduler experiment: streams real model files"]
fn scheduler_order_preserves_math_and_is_measurable() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp_path = exp_buf.as_path();
    let bf16_path = bf16_buf.as_path();
    if !exp_path.exists() || !bf16_path.exists() { return; }
    let store = nova_dart::file_store::ResidualFileStore::open(bf16_path).unwrap();
    // One real tensor: first id with the common 3,360-tile family.
    let tensor_id = store.tiles.values()
        .find(|r| r.tensor_id != 0 && (r.k_end - r.k_start) == 64 && (r.n_end - r.n_start) == 64)
        .map(|r| r.tensor_id).unwrap_or(1);
    let tiles: Vec<(u64, usize, usize, usize, usize)> = store.tiles.values()
        .filter(|r| r.tensor_id == tensor_id)
        .map(|r| (r.tile_id, r.k_start, r.k_end, r.n_start, r.n_end))
        .collect();
    assert!(!tiles.is_empty());
    let bytes: u64 = tiles.len() as u64 * 4160;
    assert!(bytes <= BUDGET, "experiment budget must hold one tensor");

    let mut index = ExperimentalResidualIndex::open(exp_path).unwrap();
    let x: Vec<f32> = (0..CAP).map(|i| ((i as f32 * 0.013).sin()) * 0.01).collect();
    let y0 = vec![0.0f32; CAP];
    const REPS: usize = 30;

    // Baseline: interleave staging and application.
    fused_outcomes_reset();
    let mut y_inter = y0.clone();
    let started = Instant::now();
    for _ in 0..REPS {
        y_inter.copy_from_slice(&y0);
        let mut cache = adapter();
        for &(id, k0, k1, n0, n1) in &tiles {
            let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: (k0 * 1000 + n0) as u64 };
            let (scales, codes) = index.read_tile_raw(id).unwrap();
            cache.insert_int8(key, codes, scales, 256).unwrap();
            apply_one(&mut cache, &mut y_inter, &x, k0, k1, n0, n1);
        }
        assert!(cache.int8_resident_bytes() <= BUDGET);
    }
    let inter_ms = started.elapsed().as_secs_f64() * 1000.0;

    // Candidate: stage all payloads first (bounded), then apply in same order.
    fused_outcomes_reset();
    let mut y_stage = y0.clone();
    let started = Instant::now();
    for _ in 0..REPS {
        y_stage.copy_from_slice(&y0);
        let mut cache = adapter();
        for &(id, k0, k1, n0, n1) in &tiles {
            let key = TileKey { model_fingerprint: 0, tensor_id: 1, tile_offset: (k0 * 1000 + n0) as u64 };
            let (scales, codes) = index.read_tile_raw(id).unwrap();
            cache.insert_int8(key, codes, scales, 256).unwrap();
            let _ = (k0, k1, n0, n1);
        }
        assert!(cache.int8_resident_bytes() <= BUDGET);
        for &(_, k0, k1, n0, n1) in &tiles {
            apply_one(&mut cache, &mut y_stage, &x, k0, k1, n0, n1);
        }
    }
    let stage_ms = started.elapsed().as_secs_f64() * 1000.0;

    let max_err = y_inter.iter().zip(&y_stage)
        .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!(
        "C22-SCHEDULER tensor={} tiles={} reps={} interleaved_ms={:.2} stage_first_ms={:.2} max_abs={:.3e}",
        tensor_id, tiles.len(), REPS, inter_ms, stage_ms, max_err
    );
    assert_eq!(max_err, 0.0, "scheduler must not change FP32 accumulation result");
}
