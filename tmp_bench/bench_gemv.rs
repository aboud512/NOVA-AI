//! E-1 local A/B measurement for the widened AVX2+F16C GEMV (local-only, never published).
use nova_tensor::blocking::{gemm_blocked, ReduceOrder};
use nova_tensor::f16_scalar::scalar_f16_gemv_f32;
use nova_tensor::{avx2_f16c_gemv_f32, f16c_available};
use std::time::Instant;

fn weights(k: usize, n: usize) -> Vec<u16> {
    (0..(k * n))
        .map(|i| 0x3000u16.wrapping_add(((i.wrapping_mul(37)) % 0x0800) as u16))
        .collect()
}
fn acts(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32) * 0.001 - 3.0).collect()
}

fn bench(name: &str, runs: usize, mut f: impl FnMut()) -> f64 {
    // warmup
    for _ in 0..runs / 10.max(1) { f(); }
    let t = Instant::now();
    for _ in 0..runs { f(); }
    let secs = t.elapsed().as_secs_f64();
    println!("{name:>34}: {:>9.3} ms/call", secs * 1e3 / runs as f64);
    secs * 1e3 / runs as f64
}

fn main() {
    assert!(nova_tensor::avx2_available() && f16c_available(), "host needs AVX2+F16C");
    // Qwen2.5-0.5B-like decode shapes: [k, n] F16 weight, m=1.
    let shapes = [(896usize, 4864usize), (896, 2560), (4864, 4864), (3072, 896)];
    let mut worst = f64::MAX;
    for &(k, n) in &shapes {
        let x = acts(k);
        let w = weights(k, n);
        let mut y = vec![0.0f32; n];
        let runs = if k * n > 10_000_000 { 20 } else { 60 };
        let simd = bench(&format!("simd gemv k={k} n={n}"), runs, || {
            avx2_f16c_gemv_f32(&x, &w, &mut y, k, n).unwrap();
        });
        let sc = bench(&format!("scalar ref k={k} n={n}"), runs, || {
            scalar_f16_gemv_f32(&x, &w, &mut y, k, n).unwrap();
        });
        // Bitwise pin on this shape too.
        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        avx2_f16c_gemv_f32(&x, &w, &mut a, k, n).unwrap();
        scalar_f16_gemv_f32(&x, &w, &mut b, k, n).unwrap();
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   "bitwise divergence at k={k} n={n}");
        let ratio = sc / simd;
        println!("   speedup vs scalar ref: {ratio:.2}x  (bitwise OK)");
        worst = worst.min(ratio);
    }
    println!("worst-case speedup: {worst:.2}x");
}
