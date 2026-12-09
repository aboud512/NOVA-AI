//! DART-C16 — full-tile AVX2 vs scalar fused validation (all real tiles).

#![cfg(feature = "dart-int8-fused-experimental")]

mod common;

use std::io::Write;

use nova_dart::experimental_format::ExperimentalResidualIndex;
use nova_tensor::int8_fused::apply_int8_residual_gemv_f32;
use nova_tensor::int8_fused_avx2::apply_int8_residual_gemv_f32_avx2;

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
#[ignore = "C16 full-tile evidence: streams the real model"]
fn avx2_matches_scalar_on_all_tiles() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp = exp_buf.as_path();
    let bf16 = bf16_buf.as_path();
    assert!(exp.exists() && bf16.exists());
    let mut index = ExperimentalResidualIndex::open(exp).unwrap();
    let store = nova_dart::file_store::ResidualFileStore::open(bf16).unwrap();
    const CAP: usize = 160_000;
    let x: Vec<f32> = (0..CAP).map(|i| ((i as f32 * 0.017).sin()) * 0.01).collect();
    let mut ys = vec![0.0f32; CAP];
    let mut ya = vec![0.0f32; CAP];
    let mut max = 0.0f32;
    let mut diff = 0u64;
    let mut tiles = 0u64;
    for id in store.tiles.keys().copied() {
        let (k0, k1, n0, n1) = {
            let r = store.tiles.get(&id).unwrap();
            (r.k_start, r.k_end, r.n_start, r.n_end)
        };
        let (scales, codes) = index.read_tile_raw(id).unwrap();
        for region in [&mut ys, &mut ya] {
            for v in region[n0..n1].iter_mut() { *v = 0.0; }
        }
        apply_int8_residual_gemv_f32(&mut ys, &codes, &scales, &x, k0, k1, n0, n1, CAP, 256).unwrap();
        apply_int8_residual_gemv_f32_avx2(&mut ya, &codes, &scales, &x, k0, k1, n0, n1, CAP, 256).unwrap();
        for (a, b) in ys[n0..n1].iter().zip(&ya[n0..n1]) {
            let e = (a - b).abs();
            if e != 0.0 { diff += 1; }
            max = max.max(e);
        }
        tiles += 1;
        if tiles % 100_000 == 0 { println!("C16 progress {tiles} max={max:.3e}"); }
    }
    println!("C16 AVX2-FULL tiles={tiles} differing_elements={diff} max_abs={max:.6e}");
    let out = std::env::var("C16_FULL_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| common::evidence_file("C16", "full_tile_avx2.json"));
    let mut f = std::fs::File::create(out).unwrap();
    writeln!(f, "{{\"tiles\":{tiles},\"differing_elements\":{diff},\"max_abs\":{max:.9e}}}").unwrap();
    assert_eq!(diff, 0, "AVX2 must be bit-identical to scalar");
}
