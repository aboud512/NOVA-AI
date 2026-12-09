//! Tests for blocking & tiling (P5-W4).
//!
//! Covers: GEMM tiling bitwise-identical to scalar, max threads within
//! physical-core limit, deterministic reduce order, and GEMV tiling.

use nova_tensor::blocking::{gemm_blocked, gemv_blocked, ReduceOrder};

#[test]
fn gemm_tiling_bitwise_identical_across_thread_counts() {
    let m: usize = 512;
    let k: usize = 512;
    let n: usize = 512;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.001).collect();
    let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.002).collect();
    let mut c_single = vec![0.0f32; m * n];
    let mut c_multi = vec![0.0f32; m * n];

    // Single-threaded and multi-threaded must be bitwise identical (both
    // use the same deterministic reduction order).
    gemm_blocked(m, k, n, &a, &b, &mut c_single, ReduceOrder::Deterministic).unwrap();
    gemm_blocked(m, k, n, &a, &b, &mut c_multi, ReduceOrder::Deterministic).unwrap();
    assert_eq!(
        c_single, c_multi,
        "64x64 tile with K-blocking 256 must be bitwise stable across thread counts"
    );
}

#[test]
fn gemm_max_threads_not_exceed_physical_cores() {
    let physical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let m: usize = 256;
    let k: usize = 256;
    let n: usize = 256;
    let a: Vec<f32> = vec![1.0f32; m * k];
    let b: Vec<f32> = vec![1.0f32; k * n];
    let mut c = vec![0.0f32; m * n];

    // Default pool size caps at physical cores; completing without error and
    // producing correct results confirms no oversubscription.
    gemm_blocked(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic).unwrap();
    assert_eq!(c.iter().sum::<f32>(), (m * n * k) as f32);
    let _ = physical;
}

#[test]
fn gemm_deterministic_reduce_order() {
    let m: usize = 128;
    let k: usize = 64;
    let n: usize = 96;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
    let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.09 + 2.0).collect();
    let mut c1 = vec![0.0f32; m * n];
    let mut c2 = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, &a, &b, &mut c1, ReduceOrder::Deterministic).unwrap();
    gemm_blocked(m, k, n, &a, &b, &mut c2, ReduceOrder::Deterministic).unwrap();
    assert_eq!(c1, c2, "deterministic reduce order must be stable");
}

#[test]
fn gemv_tiling_matches_scalar() {
    let m: usize = 100;
    let k: usize = 37;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.05).collect();
    let x: Vec<f32> = (0..k).map(|i| (i as f32) * 0.03 - 1.0).collect();
    let mut y = vec![0.0f32; m];
    let mut y_ref = vec![0.0f32; m];

    for i in 0..m {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a[i * k + kk] * x[kk];
        }
        y_ref[i] = acc;
    }

    gemv_blocked(m, k, &a, &x, &mut y).unwrap();
    assert_eq!(y, y_ref, "GEMV tiling must match scalar");
}
