//! R-2 — the AVX2/SSE2 GEMM and GEMV kernels vs the scalar reference.
//! Every assertion is byte-level (`to_bits()`), per the project's rule that
//! equivalence is bitwise, never "close enough".

use nova_tensor::blocking::{gemm_blocked, ReduceOrder};

fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn check_bits_eq(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

fn shapes() -> &'static [(usize, usize, usize)] {
    &[
        (1, 1, 1),
        (1, 3, 5),
        (2, 4, 3),
        (4, 4, 4),
        (1, 1536, 1536),
        (2, 16, 17),   // n not divisible by 8 or 4
        (3, 5, 9),     // n = 9: tail of 1
        (1, 1536, 8960),  // gate/up shape
        (1, 8960, 1536),  // down projection shape
        (2, 1536, 1536),
        (1, 2, 8),
        (1, 2, 7),
        (5, 7, 6),
        (1, 64, 64),
    ]
}

#[test]
fn gemm_blocked_matches_scalar_reference_bitwise() {
    for &(m, k, n) in shapes() {
        let a: Vec<f32> = (0..(m * k))
            .map(|i| (i as f32) * 0.13 - 7.0)
            .collect();
        let b: Vec<f32> = (0..(k * n))
            .map(|i| (i as f32) * 0.09 + 2.0)
            .collect();
        let mut c = vec![0.0f32; m * n];
        gemm_blocked(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic).expect("gemm succeeds");
        let r = reference(&a, &b, m, k, n);
        assert_eq!(
            check_bits_eq(&c),
            check_bits_eq(&r),
            "shape m={m} k={k} n={n} diverges from the scalar reference bitwise"
        );
    }
}

#[test]
fn dispatched_path_is_deterministic() {
    let m = 2;
    let k = 64;
    let n = 40;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.31).collect();
    let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.17 - 3.0).collect();
    let mut c1 = vec![0.0f32; m * n];
    let mut c2 = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, &a, &b, &mut c1, ReduceOrder::Deterministic).unwrap();
    gemm_blocked(m, k, n, &a, &b, &mut c2, ReduceOrder::Deterministic).unwrap();
    assert_eq!(c1, c2);
}

#[test]
fn negative_and_zero_extremes_are_stable() {
    let m = 1;
    let k = 16;
    let n = 16;
    let a: Vec<f32> = vec![0.0f32, -0.0f32, 1.5, -3.25, 0.0, 1e-4, -1e4, 0.5, -0.5, 2.0, -2.0, 0.125, -0.125, 8.0, -8.0, 3.5];
    let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32 - 128.0) * 0.37).collect();
    let mut c = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic).unwrap();
    let r = reference(&a, &b, m, k, n);
    assert_eq!(check_bits_eq(&c), check_bits_eq(&r));
}
