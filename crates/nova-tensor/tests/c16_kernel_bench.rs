//! DART-C16 — isolated kernel benchmark: scalar fused vs AVX2 fused vs FMA.
//! Prints JSON-friendly lines; ignored by default.

use std::time::Instant;

use nova_tensor::int8_fused::apply_int8_residual_gemv_f32;
use nova_tensor::int8_fused_avx2::{
    apply_int8_residual_gemv_f32_avx2, apply_int8_residual_gemv_f32_fma,
};

fn bench_case(k: usize, n: usize, block: usize, reps: usize) {
    let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.013).sin() * 0.01).collect();
    let codes: Vec<u8> = (0..k * n).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let scales: Vec<f32> = (0..(k * n).div_ceil(block)).map(|i| 0.001 + (i % 5) as f32 * 0.0005).collect();
    let y0 = vec![0.0f32; n];
    let mut ys = y0.clone();
    let mut ya = y0.clone();
    let mut yf = y0.clone();

    // warm-up
    for _ in 0..3 {
        apply_int8_residual_gemv_f32(&mut ys, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
        apply_int8_residual_gemv_f32_avx2(&mut ya, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
        apply_int8_residual_gemv_f32_fma(&mut yf, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
    }
    let mut ts = 0u128;
    let mut ta = 0u128;
    let mut tf = 0u128;
    for _ in 0..reps {
        ys.copy_from_slice(&y0);
        let started = Instant::now();
        apply_int8_residual_gemv_f32(&mut ys, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
        ts += started.elapsed().as_nanos();
        ya.copy_from_slice(&y0);
        let started = Instant::now();
        apply_int8_residual_gemv_f32_avx2(&mut ya, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
        ta += started.elapsed().as_nanos();
        yf.copy_from_slice(&y0);
        let started = Instant::now();
        apply_int8_residual_gemv_f32_fma(&mut yf, &codes, &scales, &x, 0, k, 0, n, n, block).unwrap();
        tf += started.elapsed().as_nanos();
    }
    let e = ys.iter().zip(&ya).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!(
        "C16-KERNEL k={k} n={n} block={block} reps={reps} scalar_ms={:.3} avx2_ms={:.3} fma_ms={:.3} speedup={:.2} max_err={e:.3e}",
        ts as f64 / 1e6, ta as f64 / 1e6, tf as f64 / 1e6, ts as f64 / ta as f64
    );
}

#[test]
#[ignore = "C16 kernel benchmark"]
fn kernel_benchmark() {
    assert!(nova_tensor::avx2_available());
    for (k, n, b, r) in [(64, 64, 256, 500), (64, 65, 256, 500), (1, 64, 256, 2000), (128, 256, 256, 200)] {
        bench_case(k, n, b, r);
    }
}
