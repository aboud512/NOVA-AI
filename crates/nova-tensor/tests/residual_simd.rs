//! C7 — residual application: SIMD/scalar equivalence and microbenchmark.

use std::time::Instant;

use nova_tensor::residual_simd::{apply_residual_gemv, ResidualPolicy};

fn tile(k_len: usize, n_len: usize, n0: usize, seed: u64) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Finite bf16 residual patterns (exponent 0x38..0x40), like real weights.
    let mut bits: Vec<u16> = Vec::with_capacity(k_len * n_len);
    for _ in 0..k_len * n_len {
        let exponent = 0x38u16 + ((next() % 9) as u16);
        let sign = ((next() & 1) as u16) << 15;
        bits.push(sign | (exponent << 7) | ((next() & 0x7f) as u16));
    }
    let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..k_len).map(|_| ((next() % 401) as f32 - 200.0) * 0.001).collect();
    let y: Vec<f32> = (0..n_len + n0 + 8).map(|_| (next() % 97) as f32 * 0.01).collect();
    (bytes, x, y)
}

#[test]
fn simd_residual_matches_scalar_bitwise() {
    for (k_len, n_len, n0) in [(1usize, 1usize, 0usize), (7, 1, 3), (8, 8, 5), (64, 64, 7), (32, 130, 1)] {
        for seed in [0u64, 7, 99] {
            let (bytes, x, y) = tile(k_len, n_len, n0, seed);
            let mut scalar = y.clone();
            let mut simd = y.clone();
            let n = y.len();
            apply_residual_gemv(
                &mut scalar, &bytes, &x, 0, k_len, n0, n0 + n_len, n, ResidualPolicy::ForceScalar,
            ).unwrap();
            apply_residual_gemv(
                &mut simd, &bytes, &x, 0, k_len, n0, n0 + n_len, n, ResidualPolicy::Auto,
            ).unwrap();
            for (i, (a, b)) in scalar.iter().zip(simd.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "lane {i} k={k_len} n={n_len} n0={n0}");
            }
        }
    }
}

#[test]
fn concurrent_residual_application_is_consistent() {
    let (bytes, x, y) = tile(64, 64, 3, 11);
    let n = y.len();
    let expected = {
        let mut out = y.clone();
        apply_residual_gemv(&mut out, &bytes, &x, 0, 64, 3, 67, n, ResidualPolicy::ForceScalar).unwrap();
        out
    };
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let bytes = bytes.clone();
            let x = x.clone();
            let y = y.clone();
            let expected = expected.clone();
            scope.spawn(move || {
                let mut out = y;
                apply_residual_gemv(&mut out, &bytes, &x, 0, 64, 3, 67, n, ResidualPolicy::Auto).unwrap();
                assert_eq!(out, expected);
            });
        }
    });
}

#[test]
#[ignore = "microbenchmark — run with --ignored --nocapture"]
fn residual_apply_microbenchmark() {
    let (bytes, x, y) = tile(64, 64, 0, 3);
    let iterations = 20_000;
    let n = y.len();
    let started = Instant::now();
    for _ in 0..iterations {
        let mut out = y.clone();
        apply_residual_gemv(&mut out, &bytes, &x, 0, 64, 0, 64, n, ResidualPolicy::ForceScalar).unwrap();
        std::hint::black_box(out);
    }
    let scalar = started.elapsed();
    let started = Instant::now();
    for _ in 0..iterations {
        let mut out = y.clone();
        apply_residual_gemv(&mut out, &bytes, &x, 0, 64, 0, 64, n, ResidualPolicy::Auto).unwrap();
        std::hint::black_box(out);
    }
    let simd = started.elapsed();
    eprintln!("residual apply: scalar={scalar:?} simd={simd:?} iterations={iterations}");
}
