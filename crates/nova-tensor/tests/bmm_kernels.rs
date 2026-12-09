//! `matmul.bmm` conformance.
//!
//! §7 `matmul.gemm/bmm/gemv` — relative `1e-4`. The blocked path is compared
//! against a direct scalar reference: integer-valued fixtures bitwise
//! (accumulation order is irrelevant), floating fixtures within the §7 bound.
//! Also: determinism, empty inputs, `k == 0`, and the shape guards.

use nova_tensor::{bmm, BmmError};

fn naive_bmm(
    a: &[f32],
    b: &[f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        for i in 0..m {
            for t in 0..k {
                let a_v = a[bi * m * k + i * k + t];
                if a_v == 0.0 {
                    continue;
                }
                for j in 0..n {
                    out[bi * m * n + i * n + j] += a_v * b[bi * k * n + t * n + j];
                }
            }
        }
    }
    out
}

fn assert_close(a: &[f32], reference: &[f32], bound: f64, what: &str) {
    assert_eq!(a.len(), reference.len(), "{what}: length differs");
    for (index, (x, r)) in a.iter().zip(reference).enumerate() {
        let denominator = (*x as f64).abs().max((*r as f64).abs()).max(1e-30);
        let rel = ((*x as f64) - (*r as f64)).abs() / denominator;
        assert!(
            *x == *r || rel <= bound,
            "{what} lane {index}: got {x}, reference {r}, relative deviation {rel} (bound {bound})"
        );
    }
}

#[test]
fn bmm_matches_the_scalar_reference() {
    let batch = 3;
    let m = 4;
    let k = 5;
    let n = 6;
    let a: Vec<f32> = (0..batch * m * k).map(|i| (i as f32) * 0.37 - 4.0).collect();
    let b: Vec<f32> = (0..batch * k * n).map(|i| (i as f32) * 0.29 + 0.5).collect();
    let out = bmm(&a, &b, batch, m, k, n).unwrap();
    let reference = naive_bmm(&a, &b, batch, m, k, n);
    assert_close(&out, &reference, 1e-4, "bmm");
}

#[test]
fn integer_fixtures_are_bitwise_exact() {
    // batch0 [[2,1],[0,3]] × [[1,4],[5,6]] = [[7,14],[15,18]];
    // batch1 [[4,0],[1,1]] × [[2,2],[7,1]] = [[8,8],[9,3]].
    let a: Vec<f32> = vec![2.0, 1.0, 0.0, 3.0, 4.0, 0.0, 1.0, 1.0];
    let b: Vec<f32> = vec![1.0, 4.0, 5.0, 6.0, 2.0, 2.0, 7.0, 1.0];
    let out = bmm(&a, &b, 2, 2, 2, 2).unwrap();
    assert_eq!(out, vec![7.0, 14.0, 15.0, 18.0, 8.0, 8.0, 9.0, 3.0]);
}

#[test]
fn empty_inputs_and_zero_extents() {
    assert_eq!(bmm(&[], &[], 0, 3, 3, 3).unwrap(), Vec::<f32>::new());
    assert_eq!(bmm(&[], &[1.0, 2.0], 1, 0, 1, 2).unwrap(), Vec::<f32>::new());
    assert_eq!(bmm(&[1.0, 2.0], &[], 1, 2, 1, 0).unwrap(), Vec::<f32>::new());
    assert_eq!(bmm(&[], &[], 2, 2, 0, 3).unwrap(), vec![0.0; 12]);
}

#[test]
fn shape_mismatch_is_refused_with_registered_code() {
    assert_eq!(bmm(&[1.0, 2.0], &[1.0], 1, 2, 2, 2), Err(BmmError::DimMismatch));
    assert_eq!(bmm(&[1.0], &[1.0], 2, 1, 1, 1), Err(BmmError::DimMismatch));
    assert_eq!(bmm(&[], &[], 3, 2, 2, 2), Err(BmmError::DimMismatch));
    assert_eq!(bmm(&[1.0], &[1.0], 2, 1, 1, 1).unwrap_err().code(), "NOVA2005");
}

#[test]
fn deterministic_bitwise_across_calls() {
    let a: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5).collect();
    let b: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let first = bmm(&a, &b, 2, 2, 3, 2).unwrap();
    let second = bmm(&a, &b, 2, 2, 3, 2).unwrap();
    assert_eq!(first, second);
}
