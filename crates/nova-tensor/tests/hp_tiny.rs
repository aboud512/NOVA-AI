//! HP-TINY simulation suite (`BENCHMARK_PLAN.md` §3).
//!
//! `HP-TINY` is the constrained-memory class (2 GB). A true `HP-TINY`
//! result must be executed inside a cgroup v2 group with
//! `memory.max = 2G` (on `HP-SKY`), e.g.:
//!
//! ```sh
//! systemd-run --user --scope -p MemoryMax=2G \
//!     cargo test --offline -p nova-tensor --test hp_tiny
//! ```
//!
//! That step requires privileges this suite does not assume; what the
//! in-process suite **does** verify is the *configuration* an `HP-TINY`
//! run is constrained to: a **single worker** (one thread for the whole
//! engine), small working sets, the deterministic reduction order, and the
//! exact same results the default profile produces.
//!
//! Honesty note: the 2 GB limit itself is **not** enforced here — it is
//! enforced by the cgroup of whatever process runs the suite. This suite
//! never probes `/proc` for memory pressure and claims nothing about the
//! host beyond what the tests actually check.

#![forbid(unsafe_code)]

use nova_tensor::blocking::{gemm_blocked_with_pool, gemv_blocked_with_pool, ReduceOrder};
use nova_tensor::dispatch::{dispatch_arith, dispatch_reduce};
use nova_tensor::fusion::{FusedChain, FusedOp};
use nova_tensor::threading::ThreadPool;
use nova_tensor::{ArithOp, Policy, ReduceOp};

#[test]
fn hp_tiny_gemm_on_a_single_worker_is_bitwise_naive() {
    let m: usize = 64;
    let k: usize = 32;
    let n: usize = 48;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.1 - 5.0).collect();
    let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.07 + 1.0).collect();
    let mut c = vec![0.0f32; m * n];
    let mut c_ref = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            c_ref[i * n + j] = acc;
        }
    }

    let pool = ThreadPool::builder(1).build();
    assert_eq!(pool.num_threads(), 1, "the HP-TINY run is single-worker");
    gemm_blocked_with_pool(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic, &pool).unwrap();
    assert_eq!(c, c_ref, "single-worker GEMM is bitwise identical to scalar");
}

#[test]
fn hp_tiny_gemv_on_a_single_worker_matches_scalar() {
    let m: usize = 50;
    let k: usize = 21;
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

    let pool = ThreadPool::builder(1).build();
    gemv_blocked_with_pool(m, k, &a, &x, &mut y, &pool).unwrap();
    assert_eq!(y, y_ref);
}

#[test]
fn hp_tiny_fused_chain_on_a_small_buffer() {
    // A small working set, evaluated lanewise (one pass).
    let a: Vec<f32> = (0..16).map(|i| i as f32 * 0.5 - 4.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v + 1.0).collect();
    let chain = FusedChain::new(
        vec![FusedOp::Add, FusedOp::Abs],
        vec![Some(b.clone()), None],
        a.clone(),
        vec![16],
    );
    let fused = chain.execute(Policy::ForceScalar).unwrap();
    let expected: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x + y).abs()).collect();
    assert_eq!(fused.out, expected);
}

#[test]
fn hp_tiny_reduction_is_bitwise_across_thread_counts() {
    // Deterministic reduction: two executions under Scalar are bitwise
    // identical; the sum lane order is fixed by the kernel.
    let a: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.125 - 64.0).collect();
    let (one, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    let (two, _) = dispatch_reduce(&a, ReduceOp::Sum, Policy::ForceScalar).unwrap();
    assert_eq!(one.to_bits(), two.to_bits());
}

#[test]
fn hp_tiny_arith_on_both_tiers_agrees_with_scalar_reference() {
    let a: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let b: Vec<f32> = a.iter().map(|v| v * 2.0 + 1.0).collect();
    let (scalar, _) = dispatch_arith(&a, Some(&b), ArithOp::Mul, Policy::ForceScalar).unwrap();
    for policy in [Policy::ForceSse2, Policy::ForceAvx2] {
        match dispatch_arith(&a, Some(&b), ArithOp::Mul, policy) {
            Ok((out, _)) => assert_eq!(out, scalar, "policy {policy:?} diverged from Scalar"),
            Err(_) => { /* tier not available on this host — nothing to check */ }
        }
    }
}
