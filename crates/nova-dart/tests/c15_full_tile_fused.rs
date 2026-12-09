//! DART-C15 — full-scale fused INT8 GEMV validation (all indexed tiles).
//! Ignored by default; streams the real files.

#![cfg(feature = "dart-int8-fused-experimental")]

mod common;

use std::io::Write;

use nova_dart::experimental_format::ExperimentalResidualIndex;
use nova_dart::file_store::ResidualFileStore;
use nova_tensor::apply_int8_residual_gemv_f32;
use nova_tensor::residual_simd::{apply_residual_gemv, ResidualPolicy};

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

#[test]
#[ignore = "C15 full-scale evidence: streams 4.7 GiB of real tiles"]
fn fused_all_tiles_match_bf16_gemv() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp_path = exp_buf.as_path();
    let bf16_path = bf16_buf.as_path();
    assert!(exp_path.exists() && bf16_path.exists());
    let mut exp = ExperimentalResidualIndex::open(exp_path).unwrap();
    let mut bf16 = ResidualFileStore::open(bf16_path).unwrap();
    assert_eq!(exp.tile_count(), bf16.tiles.len());

    const CAP: usize = 160_000;
    let x: Vec<f32> = (0..CAP)
        .map(|i| ((i as f32 * 0.017).sin() as f32) * 0.01)
        .collect();
    let mut y_ref = vec![0.0f32; CAP];
    let mut y_fused = vec![0.0f32; CAP];

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;
    let mut nan_inf = 0u64;
    let mut over_1e_3 = 0u64;
    let mut over_1e_2 = 0u64;
    let mut supported = 0u64;
    let mut unsupported = 0u64;

    let ids: Vec<u64> = bf16.tiles.keys().copied().collect();
    for (iteration, tile_id) in ids.iter().enumerate() {
        let (k0, k1, n0, n1) = {
            let rec = bf16.tiles.get(tile_id).unwrap();
            (rec.k_start, rec.k_end, rec.n_start, rec.n_end)
        };
        // GEMV support requires the tile to fit the activation/output buffers
        // and to have the canonical 256-element block scaling.
        if k1 > CAP || n1 > CAP || n1 <= n0 || k1 <= k0 {
            unsupported += 1;
            continue;
        }
        let raw = bf16.read_tile(*tile_id).unwrap();
        let mut bytes = Vec::with_capacity(raw.len() * 2);
        for value in raw {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let (scales, codes) = exp.read_tile_raw(*tile_id).unwrap();
        if scales.len() != (codes.len() / 256) {
            unsupported += 1;
            continue;
        }
        for region in [&mut y_ref, &mut y_fused] {
            for value in region[n0..n1].iter_mut() {
                *value = 0.0;
            }
        }
        apply_residual_gemv(
            &mut y_ref, &bytes, &x, k0, k1, n0, n1, CAP, ResidualPolicy::ForceScalar,
        )
        .unwrap();
        apply_int8_residual_gemv_f32(
            &mut y_fused, &codes, &scales, &x, k0, k1, n0, n1, CAP, 256,
        )
        .unwrap();
        for (a, b) in y_ref[n0..n1].iter().zip(y_fused[n0..n1].iter()) {
            let err = (a - b).abs();
            if err.is_nan() || err.is_infinite() {
                nan_inf += 1;
                continue;
            }
            max_abs = max_abs.max(err);
            sum_abs += err as f64;
            sum_sq += (err as f64) * (err as f64);
            if err > 1e-3 { over_1e_3 += 1; }
            if err > 1e-2 { over_1e_2 += 1; }
            count += 1;
        }
        supported += 1;
        if (iteration + 1) % 50_000 == 0 {
            println!("C15 progress tiles={}/{} max_abs={:.3e}", iteration + 1, ids.len(), max_abs);
        }
    }
    let mae = if count > 0 { sum_abs / count as f64 } else { 0.0 };
    let rmse = if count > 0 { (sum_sq / count as f64).sqrt() } else { 0.0 };
    println!(
        concat!(
            "C15 RESULT supported={} unsupported={} elements={} ",
            "max_abs={:.6e} mae={:.6e} rmse={:.6e} over_1e-2={} ",
            "over_1e-3={} nan_inf={}"
        ),
        supported, unsupported, count, max_abs, mae, rmse, over_1e_2, over_1e_3, nan_inf
    );

    let out = std::env::var("C15_FULL_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| common::evidence_file("C15", "full_tile_fused.json"));
    let mut file = std::fs::File::create(&out).unwrap();
    writeln!(file, "{{").unwrap();
    writeln!(file, "  \"supported_tiles\": {supported},").unwrap();
    writeln!(file, "  \"unsupported_tiles\": {unsupported},").unwrap();
    writeln!(file, "  \"elements\": {count},").unwrap();
    writeln!(file, "  \"max_abs\": {max_abs:.9e},").unwrap();
    writeln!(file, "  \"mae\": {mae:.9e},").unwrap();
    writeln!(file, "  \"rmse\": {rmse:.9e},").unwrap();
    writeln!(file, "  \"over_1e_2\": {over_1e_2},").unwrap();
    writeln!(file, "  \"over_1e_3\": {over_1e_3},").unwrap();
    writeln!(file, "  \"nan_inf\": {nan_inf}").unwrap();
    writeln!(file, "}}").unwrap();

    assert_eq!(nan_inf, 0);
    assert!(max_abs < 1e-2, "fused GEMV bound exceeded: {max_abs}");
}
