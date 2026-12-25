//! AVX2 kernels for `f32` tensors — real `__m256` intrinsics.
//!
//! # What this module is
//!
//! The AVX2 tier of the Tensor Engine: elementwise arithmetic
//! (`add`/`sub`/`mul`/`div`/`neg`/`abs`/`min`/`max`) and reductions
//! (`sum`/`mean`) over `f32` slices, executed with the AVX instructions
//! `_mm256_add_ps`, `_mm256_sub_ps`, `_mm256_mul_ps`, `_mm256_div_ps`,
//! `_mm256_min_ps`, `_mm256_max_ps`, and `_mm256_hadd_ps`-free horizontal
//! reductions.
//!
//! # The `unsafe` boundary
//!
//! Every kernel body is an `unsafe fn` annotated `#[target_feature(enable =
//! "avx2")]` (intrinsics require the AVX2 target feature). The public
//! entry points (`avx2_arith_f32`, `avx2_reduce_f32`) are **safe**: they
//! check `simd::avx2_available()` first and refuse with
//! `Avx2Error::Unavailable` otherwise, so a kernel never executes on a host
//! that does not report AVX2. The `unsafe` blocks inside the kernels carry
//! a one-line safety argument (pointer offsets are in-bounds by loop
//! construction; `loadu`/`storeu` accept unaligned addresses).
//!
//! All length handling: the vector loop runs over `len / 8` blocks of
//! eight lanes; the remainder (`len % 8`) falls back to the SSE2-safe path
//! (four lanes at a time, then lanewise) so a tail never executes an
//! undetected instruction. Binary operations require equal-length inputs
//! and refuse with `Avx2Error::LengthMismatch` before any `unsafe` runs.
//!
//! # Determinism
//!
//! The kernels are pure functions of their inputs: fixed lane order, fixed
//! reduction tree, no thread, no clock, no global state. Two executions of
//! the same input produce bit-identical output.

use crate::simd;
use std::arch::x86_64::*;

/// Why an AVX2 kernel could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Avx2Error {
    /// The host does not report AVX2 support.
    Unavailable,
    /// The input slice is empty (reduction only).
    Empty,
    /// The two input slices differ in length.
    LengthMismatch,
    /// This kernel is not implemented — the max/min reductions have no
    /// AVX2 path yet (`dispatch_reduce` serves them via the scalar fold).
    Unsupported,
}

/// Sign mask for `xor` (negation): all lanes `0x8000_0000`.
#[target_feature(enable = "avx2")]
unsafe fn sign_mask256() -> __m256 {
    // SAFETY: pure constant construction; requires AVX (guaranteed by AVX2).
    _mm256_set1_ps(-0.0f32)
}

/// Absolute-value mask: all lanes `0x7FFF_FFFF`.
#[target_feature(enable = "avx2")]
unsafe fn abs_mask256() -> __m256 {
    // SAFETY: pure constant construction; requires AVX (guaranteed by AVX2).
    _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff))
}

#[target_feature(enable = "avx2")]
unsafe fn add_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: `i + 8 <= a.len() <= {a,b,out}.len()` by the caller's
        // argument convention; loadu/storeu accept unaligned addresses.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: `i + 4 <= a.len()`; SSE (not AVX2) suffices — SSE2 is a
        // subset capability of every AVX2 host.
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_add_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i] + b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn sub_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_sub_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_sub_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i] - b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn mul_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i] * b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn div_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_div_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_div_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i] / b[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn min_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_min_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_min_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i].min(b[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn max_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_max_ps(x, y));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_max_ps(x, y));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i].max(b[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn neg_ps(a: &[f32], out: &mut [f32]) {
    let sign = sign_mask256();
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_xor_ps(x, sign));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let sign128 = _mm_set1_ps(-0.0f32);
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_xor_ps(x, sign128));
        i += 4;
    }
    while i < a.len() {
        out[i] = -a[i];
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn abs_ps(a: &[f32], out: &mut [f32]) {
    let mask = abs_mask256();
    let mut i = 0;
    while i + 8 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_and_ps(x, mask));
        i += 8;
    }
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps` (SSE2 subset path).
        let mask128 = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_and_ps(x, mask128));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i].abs();
        i += 1;
    }
}

/// AVX2 element-wise arithmetic on two equal-length slices.
///
/// When `b` is `None`, the operation is unary (Neg / Abs).
/// Refuses with `Avx2Error::Unavailable` on a host without AVX2, before any
/// `unsafe` executes.
/// Same dispatch as [`avx2_arith_f32`], writing into a caller-provided
/// `out` slice instead of a fresh `Vec`. `out.len()` must equal `a.len()`.
/// The arithmetic kernels, their order and their rounding are unchanged —
/// this is the exact body moved, not a re-implementation. Nothing is read
/// from `out`; every element is written by the kernel.
pub fn avx2_arith_f32_into(
    a: &[f32],
    b: Option<&[f32]>,
    op: crate::sse2::ArithOp,
    out: &mut [f32],
) -> Result<(), Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    if out.len() != a.len() {
        return Err(Avx2Error::LengthMismatch);
    }
    use crate::sse2::ArithOp::*;
    match op {
        Add | Sub | Mul | Div | Min | Max => {
            let b = b.ok_or(Avx2Error::LengthMismatch)?;
            if b.len() != a.len() {
                return Err(Avx2Error::LengthMismatch);
            }
            // SAFETY: availability was checked above; pointers are
            // in-bounds by the loop construction; alignment is not required.
            unsafe {
                match op {
                    Add => add_ps(a, b, out),
                    Sub => sub_ps(a, b, out),
                    Mul => mul_ps(a, b, out),
                    Div => div_ps(a, b, out),
                    Min => min_ps(a, b, out),
                    Max => max_ps(a, b, out),
                    _ => unreachable!("binary-op match is exhaustive above"),
                }
            }
        }
        Neg => {
            // SAFETY: as above; unary kernel takes no second operand.
            unsafe { neg_ps(a, out) };
        }
        Abs => {
            // SAFETY: as above; unary kernel takes no second operand.
            unsafe { abs_ps(a, out) };
        }
    }
    Ok(())
}

/// Element-wise AVX2 arithmetic into a fresh `Vec`.
pub fn avx2_arith_f32(
    a: &[f32],
    b: Option<&[f32]>,
    op: crate::sse2::ArithOp,
) -> Result<Vec<f32>, Avx2Error> {
    let mut out = vec![0.0f32; a.len()];
    avx2_arith_f32_into(a, b, op, &mut out)?;
    Ok(out)
}

/// Horizontal sum of eight lanes, deterministic order.
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum256(v: __m256) -> f32 {
    // SAFETY: extracts and adds; requires AVX (guaranteed by AVX2).
    let hi = _mm256_extractf128_ps(v, 1); // lanes 4..8
    let lo = _mm256_castps256_ps128(v); // lanes 0..4
    let sum = _mm_add_ps(lo, hi); // 4 lanes
    let sum_lo = _mm_movehl_ps(sum, sum);
    let sum = _mm_add_ps(sum, sum_lo);
    let sum_hi = _mm_shuffle_ps(sum, sum, 0b0000_0001);
    let sum = _mm_add_ss(sum, sum_hi);
    _mm_cvtss_f32(sum)
}

/// AVX2 reduction over an `f32` slice.
///
/// `Sum` accumulates eight lane accumulators in a fixed order; `Mean` adds
/// the divide by `len`. Empty slice refuses `Avx2Error::Empty` for `Mean`;
/// `Sum` returns `0.0`.
pub fn avx2_reduce_f32(a: &[f32], op: crate::sse2::ReduceOp) -> Result<f32, Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    use crate::sse2::ReduceOp::*;
    match op {
        // The max/min reductions are IEEE-exact scalar folds in this crate;
        // they are never routed to SIMD here.
        Max | Min => return Err(Avx2Error::Unsupported),
        Sum | Mean => {
            if a.is_empty() {
                return match op {
                    Sum => Ok(0.0f32),
                    Mean => Err(Avx2Error::Empty),
                    // The max/min reductions never reach this arm.
                    Max | Min => return Err(Avx2Error::Unsupported),
                };
            }
            // SAFETY: availability checked; loop stays in bounds.
            let total = unsafe {
                let mut acc = _mm256_setzero_ps();
                let mut i = 0;
                while i + 8 <= a.len() {
                    acc = _mm256_add_ps(acc, _mm256_loadu_ps(a.as_ptr().add(i)));
                    i += 8;
                }
                let mut tail = horizontal_sum256(acc);
                while i + 4 <= a.len() {
                    let x = _mm_loadu_ps(a.as_ptr().add(i));
                    let y = _mm_movehl_ps(x, x);
                    let s = _mm_add_ps(x, y);
                    let z = _mm_shuffle_ps(s, s, 0b0000_0001);
                    let s = _mm_add_ss(s, z);
                    tail += _mm_cvtss_f32(s);
                    i += 4;
                }
                while i < a.len() {
                    tail += a[i];
                    i += 1;
                }
                tail
            };
            Ok(match op {
                Sum => total,
                Mean => total / a.len() as f32,
                // The max/min reductions never reach this arm.
                Max | Min => unreachable!("dispatch never routes max/min to SIMD"),
            })
        }
    }
}

/// Why an AVX2 GEMM/GEMV could not run. Reuses [`Avx2Error`].
///
/// Entry points below never execute an `unsafe` block before
/// `simd::avx2_available()` has returned `true`, so on a host without AVX2
/// the caller always sees `Avx2Error::Unavailable`.

/// AVX2 GEMM on `[k, n]` row-major B — the R-1 operand layout.
///
/// `C[i, j] = sum_k A[i, k] * B[k, j]`, accumulate k ascending, no FMA,
/// no horizontal reduction — each output lane is an independent scalar
/// chain, bitwise identical to the scalar reference.
///
/// Proof of bitwise identity vs scalar (single accumulator, ascending k):
/// every lane performs exactly the same `mul` then `add` sequence in the
/// same order as the scalar loop; AVX2 `mul`/`add` are lane-wise IEEE
/// round-to-nearest-even operations identical to scalar `f32` ops.
pub fn avx2_gemm_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    if a.len() < m * k || b.len() < k * n || c.len() < m * n {
        return Err(Avx2Error::LengthMismatch);
    }
    // SAFETY: availability checked above; pointer arithmetic stays in
    // bounds by the loop construction (i < m, kk < k, j0 + 8 <= n, tail
    // j < n); `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemm_rows(a, b, c, m, k, n) };
    Ok(())
}

/// AVX2 GEMV (`m == 1`): `y[j] = sum_k x[k] * B[k, j]`, same bitwise
/// equivalence argument as [`avx2_gemm_f32`].
pub fn avx2_gemv_f32(
    x: &[f32],
    b: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    if x.len() < k || b.len() < k * n || y.len() < n {
        return Err(Avx2Error::LengthMismatch);
    }
    // SAFETY: availability checked; all pointers in bounds; unaligned OK.
    unsafe { gemv_row(x, b, y, k, n) };
    Ok(())
}

/// Row wise AVX2 kernel — one row of A (a `1 × k` vector) times `[k, n]` B.
/// Row `i` of C is computed independently; order of the k accumulation is
/// ascending everywhere, matching the scalar lane-for-lane.
#[target_feature(enable = "avx2")]
unsafe fn gemm_rows(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        gemv_row(a_row, b, c_row, k, n);
    }
}

/// The single-row kernel used by both GEMM (per row) and GEMV (whole call).
#[target_feature(enable = "avx2")]
unsafe fn gemv_row(x: &[f32], b: &[f32], y: &mut [f32], k: usize, n: usize) {
    let mut j0 = 0;
    while j0 + 8 <= n {
        let mut acc = _mm256_setzero_ps();
        for kk in 0..k {
            // Broadcast the scalar weight for this k step to all 8 lanes.
            let a_bcast = _mm256_set1_ps(x[kk]);
            let b_vec = _mm256_loadu_ps(b.as_ptr().add(kk * n + j0));
            // Lane-wise mul then add — same rounding as scalar `acc += x * b`.
            acc = _mm256_add_ps(acc, _mm256_mul_ps(a_bcast, b_vec));
        }
        _mm256_storeu_ps(y.as_mut_ptr().add(j0), acc);
        j0 += 8;
    }
    // Tail: fewer than 8 outputs left — do them scalar, lane-for-lane.
    for j in j0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += x[kk] * b[kk * n + j];
        }
        y[j] = acc;
    }
}

// ---------------------------------------------------------------------------
// C5 — INT8-symmetric GEMV/GEMM (DART base weights)
//
// Eight adjacent outputs are processed per AVX2 vector. For a fixed k step
// the eight INT8 weights are contiguous in the [k, n] row-major layout, so
// one 8-byte load feeds all lanes. The per-output accumulation order over k
// stays ascending and uses the exact scalar operation sequence:
//   ws   = (w as f32) * scale
//   prod = x * ws
//   acc  = acc + prod
// no FMA, hence bitwise agreement with the scalar kernel.
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
unsafe fn int8_gemv_kernel(
    x: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) {
    let mut j0 = 0usize;
    while j0 + 8 <= n {
        let mut acc = _mm256_setzero_ps();
        for kk in 0..k {
            let row = b_i8.as_ptr().add(kk * n + j0);
            // SAFETY: j0 + 8 <= n and kk < k ⇒ the 8-byte read is in bounds.
            let raw = _mm_loadl_epi64(row as *const __m128i);
            // Eight INT8 weights → eight F32 lanes: two 4-wide sign-extends
            // of the low/high halves of the 8-byte load.
            let lo = _mm_cvtepi8_epi32(raw);
            let hi = _mm_cvtepi8_epi32(_mm_srli_si128::<4>(raw));
            let wide = _mm256_set_m128i(hi, lo);
            let weights = _mm256_cvtepi32_ps(wide);
            let scales = _mm256_set1_ps(b_scale[kk]);
            let decoded = _mm256_mul_ps(weights, scales);
            let activations = _mm256_set1_ps(x[kk]);
            let product = _mm256_mul_ps(activations, decoded);
            acc = _mm256_add_ps(acc, product);
        }
        // SAFETY: j0 + 8 <= n ⇒ the 8-f32 store is in bounds; storeu permits
        // an unaligned destination.
        unsafe { _mm256_storeu_ps(y.as_mut_ptr().add(j0), acc) };
        j0 += 8;
    }
    for j in j0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            let decoded = (b_i8[kk * n + j] as f32) * b_scale[kk];
            acc = acc + (x[kk] * decoded);
        }
        y[j] = acc;
    }
}

/// AVX2 INT8-symmetric GEMV with F32 accumulation.
pub fn avx2_int8_sym_gemv_f32(
    x: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    if x.len() < k || b_i8.len() < k * n || b_scale.len() < k || y.len() < n {
        return Err(Avx2Error::LengthMismatch);
    }
    // SAFETY: availability checked; all slice bounds validated above.
    unsafe { int8_gemv_kernel(x, b_i8, b_scale, y, k, n) };
    Ok(())
}

/// AVX2 INT8-symmetric GEMM: independent rows, each using the GEMV kernel.
pub fn avx2_int8_sym_gemm_f32(
    a: &[f32],
    b_i8: &[i8],
    b_scale: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Avx2Error> {
    if !simd::avx2_available() {
        return Err(Avx2Error::Unavailable);
    }
    if a.len() < m * k || b_i8.len() < k * n || b_scale.len() < k || c.len() < m * n {
        return Err(Avx2Error::LengthMismatch);
    }
    for i in 0..m {
        let x = &a[i * k..i * k + k];
        let y = &mut c[i * n..i * n + n];
        // SAFETY: availability and all bounds checked above.
        unsafe { int8_gemv_kernel(x, b_i8, b_scale, y, k, n) };
    }
    Ok(())
}

// --- C6 — SSE4.2 CRC-32C (Castagnoli) -------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_hardware_kernel(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let mut index = 0usize;
    while index + 8 <= data.len() {
        let mut word = [0u8; 8];
        word.copy_from_slice(&data[index..index + 8]);
        crc = _mm_crc32_u64(u64::from(crc), u64::from_le_bytes(word)) as u32;
        index += 8;
    }
    while index < data.len() {
        crc = _mm_crc32_u8(crc, data[index]);
        index += 1;
    }
    !crc
}

/// Hardware CRC-32C, or `None` when SSE4.2 is unavailable.
#[cfg(target_arch = "x86_64")]
pub fn crc32c_hardware(data: &[u8]) -> Option<u32> {
    if !std::arch::is_x86_feature_detected!("sse4.2") {
        return None;
    }
    // SAFETY: runtime detection above; all reads are bounded by the loops.
    Some(unsafe { crc32c_hardware_kernel(data) })
}

#[cfg(not(target_arch = "x86_64"))]
pub fn crc32c_hardware(_data: &[u8]) -> Option<u32> {
    None
}

// --- C7 — AVX2 residual application ---------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_residual_gemv_kernel(
    y: &mut [f32],
    bytes: &[u8],
    x: &[f32],
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    n: usize,
) {
    let mut index = 0usize;
    for r in k0..k1 {
        let activation = x[r];
        let xv = _mm256_set1_ps(activation);
        let mut c = n0;
        while c + 8 <= n1 {
            // SAFETY: index+16 <= bytes.len() by tile construction; c+8 <= n.
            let raw = _mm_loadu_si128(bytes.as_ptr().add(index * 2) as *const __m128i);
            let bits = _mm256_cvtepu16_epi32(raw);
            let decoded = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
            let product = _mm256_mul_ps(xv, decoded);
            let out = _mm256_loadu_ps(y.as_ptr().add(c));
            _mm256_storeu_ps(y.as_mut_ptr().add(c), _mm256_add_ps(out, product));
            index += 8;
            c += 8;
        }
        while c < n1 {
            let bits = u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]);
            let decoded = f32::from_bits((bits as u32) << 16);
            y[c] += activation * decoded;
            index += 1;
            c += 1;
        }
    }
    let _ = n;
}

#[cfg(target_arch = "x86_64")]
pub fn apply_residual_gemv_avx2(
    y: &mut [f32],
    bytes: &[u8],
    x: &[f32],
    k0: usize,
    k1: usize,
    n0: usize,
    n1: usize,
    n: usize,
) -> bool {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return false;
    }
    if bytes.len() < (k1 - k0) * (n1 - n0) * 2 || y.len() < n || x.len() < k1 {
        return false;
    }
    // SAFETY: availability and bounds checked above.
    unsafe { apply_residual_gemv_kernel(y, bytes, x, k0, k1, n0, n1, n) };
    true
}

#[cfg(not(target_arch = "x86_64"))]
pub fn apply_residual_gemv_avx2(
    _y: &mut [f32],
    _bytes: &[u8],
    _x: &[f32],
    _k0: usize,
    _k1: usize,
    _n0: usize,
    _n1: usize,
    _n: usize,
) -> bool {
    false
}

// --- C10 prototype — INT8 block decoder -----------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_int8_block_kernel(codes: &[u8], scale: f32, out: &mut [f32]) {
    let scale_vec = _mm256_set1_ps(scale);
    let sign_flip = _mm256_set1_epi32(0x80);
    let bias = _mm256_set1_epi32(128);
    let mut index = 0usize;
    while index + 8 <= out.len() {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&codes[index..index + 8]);
        let bytes = _mm_loadl_epi64(raw.as_ptr() as *const __m128i);
        let wide = _mm256_cvtepu8_epi32(bytes);
        // Two's-complement i8 stored as u8: flip sign bit, then unbias.
        let signed = _mm256_sub_epi32(_mm256_xor_si256(wide, sign_flip), bias);
        let values = _mm256_mul_ps(_mm256_cvtepi32_ps(signed), scale_vec);
        _mm256_storeu_ps(out.as_mut_ptr().add(index), values);
        index += 8;
    }
    while index < out.len() {
        out[index] = (codes[index] as i8) as f32 * scale;
        index += 1;
    }
}

/// AVX2 INT8 block decode; returns false when unavailable or on bad sizes.
#[cfg(target_arch = "x86_64")]
pub fn decode_int8_block_avx2(codes: &[u8], scale: f32, out: &mut [f32]) -> bool {
    if !std::arch::is_x86_feature_detected!("avx2") || codes.len() < out.len() {
        return false;
    }
    // SAFETY: AVX2 support and `codes.len() >= out.len()` were checked above.
    unsafe { decode_int8_block_kernel(codes, scale, out) };
    true
}

#[cfg(not(target_arch = "x86_64"))]
pub fn decode_int8_block_avx2(_codes: &[u8], _scale: f32, _out: &mut [f32]) -> bool {
    false
}
