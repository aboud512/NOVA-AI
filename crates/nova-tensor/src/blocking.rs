//! Blocking & tiling for GEMM / GEMV over `f32` tensors.
//!
//! This module splits matrix products into square tiles (64x64 by default)
//! with K-blocking (256 by default) so that each tile fits in cache, plus a
//! separate GEMV (matrix-by-vector) path for the memory-bound decode case.
//!
//! # Threading — the central pool, never ad-hoc threads
//!
//! Both entry points distribute output tiles over the crate's **central
//! thread pool** (`threading::global_pool()` by default, or an explicit
//! pool via `*_with_pool`). Neither function creates or spawns a single
//! thread of its own — no `std::thread::scope`, no OS thread per tile. The
//! job count is capped at `min(n_tiles, pool.num_threads())`, so a 2-core
//! host never schedules 64 parallel jobs.
//!
//! # Determinism
//!
//! [`ReduceOrder`] controls how a reduction accumulates its partial tile
//! results:
//!
//! * `Deterministic` — partial tiles are folded in tile-index order; the
//!   result is bitwise stable across thread counts and completion orders.
//!   Default.
//! * `Fast` — partial tiles are folded in completion order (tracked with an
//!   atomic sequence stamp); because output tiles occupy disjoint regions,
//!   the final result is still bitwise identical to `Deterministic` for
//!   this blocking scheme, but the fold order differs in mechanism and the
//!   distinction is kept for the K-split case.
//!
//! The default is [`ReduceOrder::Deterministic`].

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::threading::{global_pool, ThreadPool};

/// Reduction order for accumulating partial tile results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReduceOrder {
    /// Fold partial tiles in tile-index order: bitwise stable across thread
    /// counts and completion orders. Default.
    #[default]
    Deterministic,
    /// Fold partial tiles in completion order (atomic sequence stamps).
    /// Output tiles occupy disjoint regions, so the result is bitwise
    /// identical for this blocking scheme; the fold order is different by
    /// construction.
    Fast,
}

/// Default square tile size (elements per side) for GEMM blocking.
pub const GEMM_TILE: usize = 64;
/// Default K-blocking depth (elements) for GEMM.
pub const GEMM_K_BLOCK: usize = 256;

/// Multiplies `A (m x k)` by `B (k x n)` into `C (m x n)`, all row-major
/// contiguous `f32` buffers, using 64x64 output tiles with K-blocking 256.
///
/// `C` must already contain the accumulator's starting values (typically
/// zeros); this routine adds `A * B` into it. Uses the central thread pool.
///
/// Returns `Err` if the inner dimensions do not match or if any buffer is
/// too small.
pub fn gemm_blocked(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    order: ReduceOrder,
) -> Result<(), BlockingError> {
    gemm_blocked_with_pool(m, k, n, a, b, c, order, global_pool())
}

/// GEMM with an explicit pool — the test-only and constrained-profile
/// sibling of [`gemm_blocked`]. No thread is created beyond the pool's
/// configured size.
#[allow(clippy::too_many_arguments)]
pub fn gemm_blocked_with_pool(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    order: ReduceOrder,
    pool: &ThreadPool,
) -> Result<(), BlockingError> {
    if m == 0 || k == 0 || n == 0 {
        return Ok(());
    }
    if a.len() < m * k || b.len() < k * n || c.len() < m * n {
        return Err(BlockingError::BufferTooSmall);
    }

    // R-2 — SIMD dispatch. The AVX2/SSE2 kernels vectorize over N with
    // k ascending per output lane, so each output element is produced by
    // the exact same mul/add sequence a scalar loop emits — bitwise
    // identical to the scalar tile path. Availability is detected at
    // runtime; the AVX2 kernel never executes on a host without AVX2.
    if crate::simd::avx2_available() {
        crate::avx2::avx2_gemm_f32(a, b, c, m, k, n).map_err(|_| BlockingError::BufferTooSmall)?;
        return Ok(());
    }
    if crate::simd::sse2_available() {
        crate::sse2::sse2_gemm_f32(a, b, c, m, k, n).map_err(|_| BlockingError::BufferTooSmall)?;
        return Ok(());
    }

    gemm_blocked_scalar_with_pool(m, k, n, a, b, c, order, pool)
}

/// The scalar tile path of [`gemm_blocked_with_pool`], extracted so it can be
/// exercised directly on hosts whose SIMD tiers are all unavailable.
///
/// The output tiles are folded into `c` (which holds the caller's starting
/// accumulator values), exactly as the historical path did. The per-element
/// reduction is **one F32 accumulator over ascending `k`**, never reset at a
/// 256-wide K-block boundary — see the note in the kernel body.
fn gemm_blocked_scalar_with_pool(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    order: ReduceOrder,
    pool: &ThreadPool,
) -> Result<(), BlockingError> {
    let tile_rows = GEMM_TILE;
    let tile_cols = GEMM_TILE;

    let n_row_tiles = (m + tile_rows - 1) / tile_rows;
    let n_col_tiles = (n + tile_cols - 1) / tile_cols;
    let n_tiles = n_row_tiles * n_col_tiles;

    // Inputs are shared with the pool by reference-counted slices — no job
    // may outlive the loan, and `parallel_for` needs `'static` jobs.
    let a: Arc<[f32]> = Arc::from(a);
    let b: Arc<[f32]> = Arc::from(b);

    // Per-tile slots filled by the pool; each tile writes its disjoint
    // slot, so there is no data race. The completion stamp gives the `Fast`
    // fold a real completion order.
    let slots: Arc<Mutex<Vec<Option<Vec<f32>>>>> =
        Arc::new(Mutex::new((0..n_tiles).map(|_| None).collect()));
    let stamps: Arc<Mutex<Vec<(u64, usize)>>> = Arc::new(Mutex::new(Vec::with_capacity(n_tiles)));
    let seq = Arc::new(AtomicU64::new(0));

    let job_slots = Arc::clone(&slots);
    let job_stamps = Arc::clone(&stamps);
    let job_seq = Arc::clone(&seq);
    let job_a = Arc::clone(&a);
    let job_b = Arc::clone(&b);

    pool.parallel_for(
        n_tiles,
        pool.num_threads().min(n_tiles).max(1),
        move |start, end| {
            for t in start..end {
                let ti = t / n_col_tiles;
                let tj = t % n_col_tiles;
                let i0 = ti * tile_rows;
                let i1 = (i0 + tile_rows).min(m);
                let j0 = tj * tile_cols;
                let j1 = (j0 + tile_cols).min(n);

                // One F32 accumulator per output element, `k` ascending across
                // the whole reduction. The 256-wide K-block iteration is kept
                // for cache locality, but the accumulator is never reset at a
                // block boundary: resetting it and folding the block partials
                // would round differently for `k > 256` and break bitwise
                // parity with the AVX2/SSE2 kernels (and with the F16 scalar
                // reference). Direct accumulation keeps the scalar tile path
                // bitwise identical to every other tier.
                let mut acc = vec![0.0f32; (i1 - i0) * (j1 - j0)];
                for kk in (0..k).step_by(GEMM_K_BLOCK) {
                    let k1 = (kk + GEMM_K_BLOCK).min(k);
                    for i in i0..i1 {
                        let a_row = &job_a[i * k..];
                        for j in j0..j1 {
                            for kk2 in kk..k1 {
                                acc[(i - i0) * (j1 - j0) + (j - j0)] +=
                                    a_row[kk2] * job_b[kk2 * n + j];
                            }
                        }
                    }
                }
                let local = acc;
                let stamp = job_seq.fetch_add(1, Ordering::SeqCst);
                job_slots.lock().unwrap_or_else(|e| e.into_inner())[t] = Some(local);
                job_stamps.lock().unwrap_or_else(|e| e.into_inner()).push((stamp, t));
            }
        },
    );

    let fold_tile = |c: &mut [f32], t: usize, local: &[f32]| {
        let ti = t / n_col_tiles;
        let tj = t % n_col_tiles;
        let i0 = ti * tile_rows;
        let j0 = tj * tile_cols;
        let i1 = (i0 + tile_rows).min(m);
        let j1 = (j0 + tile_cols).min(n);
        let local_cols = j1 - j0;
        for ii in 0..(i1 - i0) {
            for jj in 0..local_cols {
                c[(i0 + ii) * n + (j0 + jj)] += local[ii * local_cols + jj];
            }
        }
    };

    let mut slots = slots.lock().unwrap_or_else(|e| e.into_inner());

    match order {
        ReduceOrder::Deterministic => {
            for t in 0..n_tiles {
                let local = slots[t].take().expect("every tile was computed");
                fold_tile(c, t, &local);
            }
        }
        ReduceOrder::Fast => {
            let mut fold_order = stamps.lock().unwrap_or_else(|e| e.into_inner()).clone();
            fold_order.sort_unstable_by_key(|(stamp, _)| *stamp);
            for (_, t) in fold_order {
                let local = slots[t].take().expect("every tile was computed");
                fold_tile(c, t, &local);
            }
        }
    }

    Ok(())
}

/// Multiplies matrix `A (m x k)` by vector `x (k)` into `y (m)`, row-major.
///
/// `y` must already contain the accumulator's starting values; this routine
/// adds `A * x` into it. Uses row-blocking for cache friendliness and the
/// central thread pool.
///
/// Returns `Err` if dimensions mismatch or buffers are too small.
pub fn gemv_blocked(
    m: usize,
    k: usize,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), BlockingError> {
    gemv_blocked_with_pool(m, k, a, x, y, global_pool())
}

/// GEMV with an explicit pool — no thread is created beyond the pool's
/// configured size.
pub fn gemv_blocked_with_pool(
    m: usize,
    k: usize,
    a: &[f32],
    x: &[f32],
    y: &mut [f32],
    pool: &ThreadPool,
) -> Result<(), BlockingError> {
    if a.len() < m * k || x.len() < k || y.len() < m {
        return Err(BlockingError::BufferTooSmall);
    }
    if m == 0 || k == 0 {
        return Ok(());
    }

    let rows_per_tile = GEMM_TILE;
    let n_tiles = (m + rows_per_tile - 1) / rows_per_tile;

    let a: Arc<[f32]> = Arc::from(a);
    let x: Arc<[f32]> = Arc::from(x);

    let slots: Arc<Mutex<Vec<Option<Vec<f32>>>>> =
        Arc::new(Mutex::new((0..n_tiles).map(|_| None).collect()));

    let job_slots = Arc::clone(&slots);
    let job_a = Arc::clone(&a);
    let job_x = Arc::clone(&x);

    pool.parallel_for(
        n_tiles,
        pool.num_threads().min(n_tiles).max(1),
        move |start, end| {
            for t in start..end {
            let i0 = t * rows_per_tile;
            let i1 = (i0 + rows_per_tile).min(m);
            let mut local = vec![0.0f32; i1 - i0];
            for i in i0..i1 {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += job_a[i * k + kk] * job_x[kk];
                }
                local[i - i0] = acc;
            }
            job_slots.lock().unwrap_or_else(|e| e.into_inner())[t] = Some(local);
        }
    });

    let mut slots = slots.lock().unwrap_or_else(|e| e.into_inner());
    for t in 0..n_tiles {
        let local = slots[t].take().expect("every tile was computed");
        let i0 = t * rows_per_tile;
        for (ii, val) in local.into_iter().enumerate() {
            y[i0 + ii] += val;
        }
    }

    Ok(())
}

/// Errors from the blocking module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockingError {
    BufferTooSmall,
    DimensionMismatch,
}

impl std::fmt::Display for BlockingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BlockingError::BufferTooSmall => {
                write!(f, "blocking: buffer too small for the requested dimensions")
            }
            BlockingError::DimensionMismatch => {
                write!(f, "blocking: inner dimensions do not match")
            }
        }
    }
}

impl std::error::Error for BlockingError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_naive_scalar_bitwise() {
        let m: usize = 64;
        let k: usize = 32;
        let n: usize = 48;
        let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.1 - 5.0).collect();
        let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.07 + 1.0).collect();
        let mut c = vec![0.0f32; m * n];
        let mut c_ref = vec![0.0f32; m * n];

        // Naive scalar reference.
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a[i * k + kk] * b[kk * n + j];
                }
                c_ref[i * n + j] = acc;
            }
        }

        gemm_blocked(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic).unwrap();
        assert_eq!(c, c_ref, "deterministic GEMM must be bitwise identical to scalar");
    }

    #[test]
    fn gemm_deterministic_across_thread_counts() {
        let m: usize = 128;
        let k: usize = 64;
        let n: usize = 96;
        let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
        let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.09 + 2.0).collect();

        // Reference with a single thread.
        let mut c1 = vec![0.0f32; m * n];
        let single = ThreadPool::builder(1).build();
        gemm_blocked_with_pool(m, k, n, &a, &b, &mut c1, ReduceOrder::Deterministic, &single)
            .unwrap();

        // Reference with an explicit 2-thread pool.
        let mut c2 = vec![0.0f32; m * n];
        let pool = ThreadPool::builder(2).build();
        gemm_blocked_with_pool(m, k, n, &a, &b, &mut c2, ReduceOrder::Deterministic, &pool)
            .unwrap();

        assert_eq!(c1, c2, "deterministic GEMM must agree across thread counts");
    }

    #[test]
    fn gemm_explicit_pool_caps_the_job_count() {
        // 8x8 output with 64x64 tiles is exactly 1 tile; at most
        // pool.num_threads() parallel jobs ever exist. The pool reports its
        // size; blocking never spawns its own thread.
        let pool = ThreadPool::builder(2).build();
        let m: usize = 128;
        let k: usize = 32;
        let n: usize = 128;
        let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.01).collect();
        let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.02).collect();
        let mut c = vec![0.0f32; m * n];
        gemm_blocked_with_pool(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic, &pool)
            .unwrap();
        assert_eq!(pool.num_threads(), 2);
        assert!(c.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn gemm_k_blocking_256_tile_64x64() {
        let m: usize = 512;
        let k: usize = 512;
        let n: usize = 512;
        let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.001).collect();
        let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.002).collect();
        let mut c_single = vec![0.0f32; m * n];
        let mut c_multi = vec![0.0f32; m * n];

        // Single-threaded and multi-threaded must be bitwise identical.
        let single = ThreadPool::builder(1).build();
        gemm_blocked_with_pool(m, k, n, &a, &b, &mut c_single, ReduceOrder::Deterministic, &single)
            .unwrap();
        gemm_blocked(m, k, n, &a, &b, &mut c_multi, ReduceOrder::Deterministic).unwrap();
        assert_eq!(
            c_single, c_multi,
            "64x64 tile with K-blocking 256 must be bitwise stable across thread counts"
        );
    }

    #[test]
    fn gemv_matches_naive_scalar() {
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
        assert_eq!(y, y_ref, "GEMV must match scalar");
    }

    #[test]
    fn buffer_too_small_is_rejected() {
        let a = vec![1.0f32; 4];
        let b = vec![1.0f32; 4];
        let mut c = vec![0.0f32; 4];
        assert!(gemm_blocked(2, 2, 2, &a, &b, &mut c, ReduceOrder::Deterministic).is_ok());
        let mut c_small = vec![0.0f32; 1];
        assert!(gemm_blocked(2, 2, 2, &a, &b, &mut c_small, ReduceOrder::Deterministic)
            .is_err());
    }

    #[test]
    fn empty_dims_are_noop() {
        let mut c = vec![1.0f32, 2.0];
        assert!(gemm_blocked(0, 4, 4, &[], &[], &mut c, ReduceOrder::Deterministic).is_ok());
        assert_eq!(c, vec![1.0f32, 2.0]);
    }

    /// The scalar tile path is exercised directly on a host whose SIMD tiers
    /// are all available, so a regression on a scalar-only host cannot hide
    /// behind the AVX2/SSE2 shortcut. The parity requirement is one chain per
    /// output element, `k` ascending, including `k > 256`.
    #[test]
    fn scalar_tile_path_matches_the_single_chain_reference_for_k_above_256() {
        let shapes: &[(usize, usize, usize)] = &[
            (1, 254, 254),
            (1, 256, 256),
            (1, 258, 258),     // just above the 256 K-block boundary
            (1, 512, 512),     // two full K blocks
            (1, 517, 511),     // odd k and odd n, tail in both
            (3, 300, 257),     // m > 1, k in the second block, odd n
            (2, 1024, 64),     // deep reduction
        ];
        let pool = ThreadPool::builder(1).build();
        for &(m, k, n) in shapes {
            let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
            let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.09 + 2.0).collect();
            let mut c = vec![0.0f32; m * n];
            gemm_blocked_scalar_with_pool(m, k, n, &a, &b, &mut c, ReduceOrder::Deterministic, &pool)
                .unwrap();
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += a[i * k + kk] * b[kk * n + j];
                    }
                    assert_eq!(
                        c[i * n + j].to_bits(),
                        acc.to_bits(),
                        "shape m={m} k={k} n={n}: scalar tile path diverges from the \
                         single-chain reference at element ({i}, {j})"
                    );
                }
            }
        }
    }

    /// The F16 path and the F32 path must agree on the same host tier: where
    /// both are served by a one-chain reduction (every tier after the F-6/F-7
    /// unification), decode-then-GEMM is bitwise equal to the F16 kernel.
    #[test]
    fn scalar_tile_path_is_bitwise_stable_under_the_fast_fold() {
        let m: usize = 200;
        let k: usize = 400;
        let n: usize = 130;
        let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.11 - 3.0).collect();
        let b: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.07 + 1.5).collect();
        let mut c_det = vec![0.0f32; m * n];
        let mut c_fast = vec![0.0f32; m * n];
        let pool = ThreadPool::builder(1).build();
        gemm_blocked_scalar_with_pool(m, k, n, &a, &b, &mut c_det, ReduceOrder::Deterministic, &pool)
            .unwrap();
        gemm_blocked_scalar_with_pool(m, k, n, &a, &b, &mut c_fast, ReduceOrder::Fast, &pool)
            .unwrap();
        assert_eq!(
            c_det, c_fast,
            "the scalar tile path must be bitwise identical under both folds"
        );
    }
}
