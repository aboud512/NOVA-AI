//! DART-C16 — AVX2 fused INT8 residual GEMV kernel.
//!
//! Computes the same operation as `int8_fused::apply_int8_residual_gemv_f32`:
//!
//!   y[n0 + c] += x[k0 + r] * (codes[r*n_len + c] as i8 as f32
//!                             * scales[(r*n_len + c) / block])
//!
//! directly from raw codes + scales — no BF16/f32 tile is materialised.
//! The scalar implementation in `int8_fused.rs` is preserved as the portable
//! reference and fallback. This module follows the crate's existing pattern:
//! an `unsafe #[target_feature]` kernel behind a safe wrapper that checks
//! runtime CPU features before executing.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::int8_fused::{apply_int8_residual_gemv_f32, FusedInt8Error};
use crate::simd::{avx2_available, fma_available};

static AVX2_OPS: AtomicU64 = AtomicU64::new(0);
static FMA_OPS: AtomicU64 = AtomicU64::new(0);
static SCALAR_OPS: AtomicU64 = AtomicU64::new(0);
static AVX2_TAIL_OPS: AtomicU64 = AtomicU64::new(0);

/// C16 dispatch counters: (avx2 calls, fma calls, scalar-fallback calls,
/// avx2 calls that needed a scalar tail).
pub fn fused_dispatch_outcomes() -> (u64, u64, u64, u64) {
    (
        AVX2_OPS.load(Ordering::Relaxed),
        FMA_OPS.load(Ordering::Relaxed),
        SCALAR_OPS.load(Ordering::Relaxed),
        AVX2_TAIL_OPS.load(Ordering::Relaxed),
    )
}

pub fn fused_dispatch_reset() {
    AVX2_OPS.store(0, Ordering::Relaxed);
    FMA_OPS.store(0, Ordering::Relaxed);
    SCALAR_OPS.store(0, Ordering::Relaxed);
    AVX2_TAIL_OPS.store(0, Ordering::Relaxed);
}

fn validate(
    codes: &[u8], scales: &[f32], x: &[f32], n: usize,
    k0: usize, k1: usize, n0: usize, n1: usize, block: usize,
) -> Result<usize, FusedInt8Error> {
    if block == 0 || k1 <= k0 || n1 <= n0 || k1 > x.len() || n1 > n {
        return Err(FusedInt8Error::BufferTooSmall);
    }
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    let count = k_len.checked_mul(n_len).ok_or(FusedInt8Error::BufferTooSmall)?;
    if codes.len() < count || scales.len() < count.div_ceil(block) {
        return Err(FusedInt8Error::BufferTooSmall);
    }
    for scale in scales.iter().take(count.div_ceil(block)) {
        if !scale.is_finite() {
            return Err(FusedInt8Error::BadScale);
        }
    }
    Ok(count)
}

/// AVX2 kernel. `use_fma` must only be true when FMA is detected.
#[target_feature(enable = "avx2")]
unsafe fn kernel(
    y: &mut [f32], codes: &[u8], scales: &[f32], x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize, _n: usize,
    block: usize, use_fma: bool,
) {
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    // C18: when a row is aligned to a scale block (block % n_len == 0), the
    // scale is constant across the whole row: idx/block == (row*n_len)/block
    // for every column. This is the real DART layout (n_len=64, block=256,
    // i.e. 4 rows per block). Hoist the gather+divide out of the vector loop.
    let row_aligned = block % n_len == 0;
    let bidx = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let vblock = _mm256_set1_epi32(block as i32);
    let mut used_tail = false;

    for row in 0..k_len {
        let activation = x[k0 + row];
        let row_base = (row * n_len) as i32;
        let act = _mm256_set1_ps(activation);
        // Constant scale for this row when aligned; otherwise unused.
        let row_scale = if row_aligned {
            _mm256_set1_ps(*scales.get(row * n_len / block).unwrap_or(&0.0))
        } else {
            _mm256_setzero_ps()
        };
        let mut col = 0usize;
        while col + 8 <= n_len {
            let scale = if row_aligned {
                row_scale
            } else {
                // Global element index = row*n_len + col + lane.
                let idx = _mm256_add_epi32(_mm256_set1_epi32(row_base + col as i32), bidx);
                _mm256_i32gather_ps(
                    scales.as_ptr(), _mm256_div_epi32_safe(idx, vblock),
                    std::mem::size_of::<f32>() as i32,
                )
            };
            // Load exactly 8 codes (one i8 per output lane) — no OOB read.
            let raw8 = _mm_loadl_epi64(codes.as_ptr().add(row_base as usize + col) as *const __m128i);
            let code_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw8));
            let weighted = _mm256_mul_ps(code_f, scale);
            let yptr = y.as_mut_ptr().add(n0 + col);
            let yv = _mm256_loadu_ps(yptr);
            let out = if use_fma {
                _mm256_fmadd_ps(act, weighted, yv)
            } else {
                _mm256_add_ps(yv, _mm256_mul_ps(act, weighted))
            };
            _mm256_storeu_ps(yptr, out);
            col += 8;
        }
        if col < n_len {
            used_tail = true;
            for c in col..n_len {
                let idx = row * n_len + c;
                y[n0 + c] += activation * (codes[idx] as i8 as f32 * scales[idx / block]);
            }
        }
    }
    if used_tail {
        AVX2_TAIL_OPS.fetch_add(1, Ordering::Relaxed);
    }
}

// Helper: divide each i32 lane by a positive block (block is 256 in DART).
// Uses float conversion because AVX2 has no integer divide; block values are
// small positive powers/sizes, so f32 division is exact enough for indices
// up to 2^24 and the result is truncated.
#[target_feature(enable = "avx2")]
unsafe fn div_epi32_safe(v: __m256i, block: __m256i) -> __m256i {
    let vf = _mm256_cvtepi32_ps(v);
    let bf = _mm256_cvtepi32_ps(block);
    let q = _mm256_div_ps(vf, bf);
    _mm256_cvttps_epi32(q)
}

// Alias used inside kernel for readability.
#[allow(non_snake_case)]
#[target_feature(enable = "avx2")]
unsafe fn _mm256_div_epi32_safe(v: __m256i, block: __m256i) -> __m256i {
    div_epi32_safe(v, block)
}

/// AVX2 fused GEMV. Returns `Unavailable` on hosts without AVX2.
pub fn apply_int8_residual_gemv_f32_avx2(
    y: &mut [f32], codes: &[u8], scales: &[f32], x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize, n: usize, block: usize,
) -> Result<(), FusedInt8Error> {
    if !avx2_available() {
        return Err(FusedInt8Error::Unavailable);
    }
    validate(codes, scales, x, n, k0, k1, n0, n1, block)?;
    // SAFETY: `avx2_available()` and `validate(...)` succeeded above.
    unsafe { kernel(y, codes, scales, x, k0, k1, n0, n1, n, block, false) };
    AVX2_OPS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// AVX2+FMA fused GEMV. Returns `Unavailable` unless both features exist.
pub fn apply_int8_residual_gemv_f32_fma(
    y: &mut [f32], codes: &[u8], scales: &[f32], x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize, n: usize, block: usize,
) -> Result<(), FusedInt8Error> {
    if !avx2_available() || !fma_available() {
        return Err(FusedInt8Error::Unavailable);
    }
    validate(codes, scales, x, n, k0, k1, n0, n1, block)?;
    // SAFETY: `avx2_available()`, `fma_available()`, and `validate(...)` succeeded above.
    unsafe { kernel_fma(y, codes, scales, x, k0, k1, n0, n1, n, block) };
    FMA_OPS.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_fma(
    y: &mut [f32], codes: &[u8], scales: &[f32], x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize, _n: usize, block: usize,
) {
    // Same algorithm as `kernel`; FMA is only used for the final add.
    let k_len = k1 - k0;
    let n_len = n1 - n0;
    let row_aligned = block % n_len == 0;
    let bidx = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let vblock = _mm256_set1_epi32(block as i32);
    let mut used_tail = false;
    for row in 0..k_len {
        let activation = x[k0 + row];
        let row_base = row * n_len;
        let act = _mm256_set1_ps(activation);
        let row_scale = if row_aligned {
            _mm256_set1_ps(*scales.get(row * n_len / block).unwrap_or(&0.0))
        } else {
            _mm256_setzero_ps()
        };
        let mut col = 0usize;
        while col + 8 <= n_len {
            let scale = if row_aligned {
                row_scale
            } else {
                let idx = _mm256_add_epi32(_mm256_set1_epi32((row_base + col) as i32), bidx);
                let sidx = _mm256_cvttps_epi32(_mm256_div_ps(
                    _mm256_cvtepi32_ps(idx), _mm256_cvtepi32_ps(vblock),
                ));
                _mm256_i32gather_ps(scales.as_ptr(), sidx, 4)
            };
            let raw8 = _mm_loadl_epi64(codes.as_ptr().add(row_base + col) as *const __m128i);
            let code_f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw8));
            let weighted = _mm256_mul_ps(code_f, scale);
            let yptr = y.as_mut_ptr().add(n0 + col);
            let yv = _mm256_loadu_ps(yptr);
            let out = _mm256_fmadd_ps(act, weighted, yv);
            _mm256_storeu_ps(yptr, out);
            col += 8;
        }
        if col < n_len {
            used_tail = true;
            for c in col..n_len {
                let idx = row * n_len + c;
                y[n0 + c] += activation * (codes[idx] as i8 as f32 * scales[idx / block]);
            }
        }
    }
    if used_tail {
        AVX2_TAIL_OPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Runtime-dispatching wrapper: AVX2 when detected, scalar otherwise.
static USE_FMA: AtomicBool = AtomicBool::new(false);

/// C17: opt-in full-model FMA selection. Independent of the feature flag;
/// off by default, so C16 AVX2-only behaviour is the baseline.
pub fn set_fused_fma(enabled: bool) {
    USE_FMA.store(enabled && fma_available(), Ordering::Relaxed);
}

pub fn fused_fma_enabled() -> bool {
    USE_FMA.load(Ordering::Relaxed)
}

pub fn apply_int8_residual_gemv_f32_auto(
    y: &mut [f32], codes: &[u8], scales: &[f32], x: &[f32],
    k0: usize, k1: usize, n0: usize, n1: usize, n: usize, block: usize,
) -> Result<(), FusedInt8Error> {
    if USE_FMA.load(Ordering::Relaxed) && fma_available() {
        return apply_int8_residual_gemv_f32_fma(y, codes, scales, x, k0, k1, n0, n1, n, block);
    }
    if avx2_available() {
        apply_int8_residual_gemv_f32_avx2(y, codes, scales, x, k0, k1, n0, n1, n, block)
    } else {
        SCALAR_OPS.fetch_add(1, Ordering::Relaxed);
        apply_int8_residual_gemv_f32(y, codes, scales, x, k0, k1, n0, n1, n, block)
    }
}
