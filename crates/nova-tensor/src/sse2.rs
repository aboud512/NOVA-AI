//! SSE2 kernels for `f32` tensors — real `__m128` intrinsics.
//!
//! # What this module is
//!
//! The SSE2 tier of the Tensor Engine: elementwise arithmetic
//! (`add`/`sub`/`mul`/`div`/`neg`/`abs`/`min`/`max`) and reductions
//! (`sum`/`mean`) over `f32` slices, executed with the SSE2 instructions
//! `_mm_add_ps`, `_mm_sub_ps`, `_mm_mul_ps`, `_mm_div_ps`, `_mm_min_ps`,
//! `_mm_max_ps`, and shuffle/add horizontal reductions.
//!
//! # The `unsafe` boundary
//!
//! Every kernel body is an `unsafe fn` annotated `#[target_feature(enable =
//! "sse2")]` (intrinsics require the SSE2 target feature). The public
//! entry points (`sse2_arith_f32`, `sse2_reduce_f32`) are **safe**: they
//! check `simd::sse2_available()` first and refuse with
//! `Sse2Error::Unavailable` otherwise, so a kernel never executes on a host
//! that does not report SSE2. The `unsafe` blocks inside the kernels carry
//! a one-line safety argument (pointer offsets are in-bounds by loop
//! construction; `loadu`/`storeu` accept unaligned addresses).
//!
//! All length handling: the vector loop runs over `len / 4` blocks of four
//! lanes; the remainder (`len % 4`) is processed lanewise at the end. Binary
//! operations require equal-length inputs and refuse with
//! `Sse2Error::LengthMismatch` before any `unsafe` runs.
//!
//! # Determinism
//!
//! The kernels are pure functions of their inputs: fixed lane order, fixed
//! reduction tree, no thread, no clock, no global state. Two executions of
//! the same input produce bit-identical output.

use crate::simd;
use std::arch::x86_64::*;

/// Element-wise arithmetic operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Min,
    Max,
}

/// Reduction operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    /// Maximum fold; IEEE-exact (no rounding). Scalar-only in this crate.
    Max,
    /// Minimum fold; IEEE-exact (no rounding). Scalar-only in this crate.
    Min,
}

/// Why an SSE2 kernel could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sse2Error {
    /// The host does not report SSE2 support.
    Unavailable,
    /// The input slice is empty (reduction only).
    Empty,
    /// The two input slices differ in length.
    LengthMismatch,
    /// This kernel is not implemented — the max/min reductions have no
    /// SSE2 path yet (`dispatch_reduce` serves them via the scalar fold).
    Unsupported,
}

/// Sign mask for `xor` (negation): all lanes `0x8000_0000`.
#[target_feature(enable = "sse2")]
unsafe fn sign_mask() -> __m128 {
    // SAFETY: pure constant construction; requires SSE (guaranteed by SSE2).
    _mm_set1_ps(-0.0f32)
}

/// Absolute-value mask: all lanes `0x7FFF_FFFF`.
#[target_feature(enable = "sse2")]
unsafe fn abs_mask() -> __m128 {
    // SAFETY: pure constant construction; requires SSE (guaranteed by SSE2).
    _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff))
}

#[target_feature(enable = "sse2")]
unsafe fn add_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: `i + 4 <= a.len() <= {a,b,out}.len()` by the caller's
        // argument convention; loadu/storeu accept unaligned addresses.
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

#[target_feature(enable = "sse2")]
unsafe fn sub_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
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

#[target_feature(enable = "sse2")]
unsafe fn mul_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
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

#[target_feature(enable = "sse2")]
unsafe fn div_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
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

#[target_feature(enable = "sse2")]
unsafe fn min_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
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

#[target_feature(enable = "sse2")]
unsafe fn max_ps(a: &[f32], b: &[f32], out: &mut [f32]) {
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`.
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

#[target_feature(enable = "sse2")]
unsafe fn neg_ps(a: &[f32], out: &mut [f32]) {
    let sign = sign_mask();
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`; `out` is scratch lanes.
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_xor_ps(x, sign));
        i += 4;
    }
    while i < a.len() {
        out[i] = -a[i];
        i += 1;
    }
}

#[target_feature(enable = "sse2")]
unsafe fn abs_ps(a: &[f32], out: &mut [f32]) {
    let mask = abs_mask();
    let mut i = 0;
    while i + 4 <= a.len() {
        // SAFETY: same invariants as `add_ps`; `out` is scratch lanes.
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_and_ps(x, mask));
        i += 4;
    }
    while i < a.len() {
        out[i] = a[i].abs();
        i += 1;
    }
}

/// SSE2 element-wise arithmetic on two equal-length slices.
///
/// When `b` is `None`, the operation is unary (Neg / Abs).
/// Refuses with `Sse2Error::Unavailable` on a host without SSE2, before any
/// `unsafe` executes.
/// Same dispatch as [`sse2_arith_f32`], writing into a caller-provided
/// `out` slice instead of a fresh `Vec`. `out.len()` must equal `a.len()`.
/// The arithmetic kernels, their order and their rounding are unchanged —
/// this is the exact body moved, not a re-implementation. Nothing is read
/// from `out`; every element is written by the kernel.
pub fn sse2_arith_f32_into(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
    out: &mut [f32],
) -> Result<(), Sse2Error> {
    if !simd::sse2_available() {
        return Err(Sse2Error::Unavailable);
    }
    if out.len() != a.len() {
        return Err(Sse2Error::LengthMismatch);
    }
    match op {
        ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Min | ArithOp::Max => {
            let b = b.ok_or(Sse2Error::LengthMismatch)?;
            if b.len() != a.len() {
                return Err(Sse2Error::LengthMismatch);
            }
            // SAFETY: availability was checked above; pointers are
            // in-bounds by the loop construction; alignment is not required
            // (`loadu`/`storeu`).
            unsafe {
                match op {
                    ArithOp::Add => add_ps(a, b, out),
                    ArithOp::Sub => sub_ps(a, b, out),
                    ArithOp::Mul => mul_ps(a, b, out),
                    ArithOp::Div => div_ps(a, b, out),
                    ArithOp::Min => min_ps(a, b, out),
                    ArithOp::Max => max_ps(a, b, out),
                    _ => unreachable!("binary-op match is exhaustive above"),
                }
            }
        }
        ArithOp::Neg => {
            // SAFETY: as above; unary kernel takes no second operand.
            unsafe { neg_ps(a, out) };
        }
        ArithOp::Abs => {
            // SAFETY: as above; unary kernel takes no second operand.
            unsafe { abs_ps(a, out) };
        }
    }
    Ok(())
}

/// Element-wise SSE2 arithmetic into a fresh `Vec`.
pub fn sse2_arith_f32(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
) -> Result<Vec<f32>, Sse2Error> {
    let mut out = vec![0.0f32; a.len()];
    sse2_arith_f32_into(a, b, op, &mut out)?;
    Ok(out)
}

/// Horizontal sum of four lanes, deterministic order.
#[target_feature(enable = "sse2")]
unsafe fn horizontal_sum(v: __m128) -> f32 {
    // SAFETY: shuffles and adds; requires SSE (guaranteed by SSE2).
    let sum_lo = _mm_movehl_ps(v, v); // [z, y, z, y]
    let sum = _mm_add_ps(v, sum_lo); // [x+z, y+w, ?, ?]
    let sum_hi = _mm_shuffle_ps(sum, sum, 0b0000_0001); // [y+w, ?, ?, ?]
    let sum = _mm_add_ss(sum, sum_hi); // [x+z+y+w]
    _mm_cvtss_f32(sum)
}

/// SSE2 reduction over an `f32` slice.
///
/// `Sum` accumulates four lane accumulators in a fixed order; `Mean` adds
/// the divide by `len`. Empty slice refuses `Sse2Error::Empty` (`Sum`
/// returns `0.0`).
pub fn sse2_reduce_f32(a: &[f32], op: ReduceOp) -> Result<f32, Sse2Error> {
    if !simd::sse2_available() {
        return Err(Sse2Error::Unavailable);
    }
    match op {
        // The max/min reductions are IEEE-exact scalar folds in this crate;
        // they are never routed to SIMD here.
        ReduceOp::Max | ReduceOp::Min => Err(Sse2Error::Unsupported),
        ReduceOp::Sum | ReduceOp::Mean => {
            if a.is_empty() {
                return match op {
                    ReduceOp::Sum => Ok(0.0f32),
                    ReduceOp::Mean => Err(Sse2Error::Empty),
                    // The max/min reductions never reach this arm — they are
                    // refused as `Unsupported` above before reaching here.
                    ReduceOp::Max | ReduceOp::Min => Err(Sse2Error::Unsupported),
                };
            }
            // SAFETY: availability checked; loop stays in bounds; the
            // horizontal step runs once at the end.
            let total = unsafe {
                let mut acc = _mm_setzero_ps();
                let mut i = 0;
                while i + 4 <= a.len() {
                    acc = _mm_add_ps(acc, _mm_loadu_ps(a.as_ptr().add(i)));
                    i += 4;
                }
                let mut tail = horizontal_sum(acc);
                while i < a.len() {
                    tail += a[i];
                    i += 1;
                }
                tail
            };
            Ok(match op {
                ReduceOp::Sum => total,
                ReduceOp::Mean => total / a.len() as f32,
                // The max/min reductions never reach this arm.
                ReduceOp::Max | ReduceOp::Min => unreachable!("dispatch never routes max/min to SIMD"),
            })
        }
    }
}

/// SSE2 GEMM on `[k, n]` row-major B. Same contract as the AVX2 kernel:
/// k ascending, no FMA, per-lane bit-identical to the scalar reference.
/// Handles 4 F32 lanes at a time. Tail handled lane-for-lane.
pub fn sse2_gemm_f32(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<(), Sse2Error> {
    if !simd::sse2_available() {
        return Err(Sse2Error::Unavailable);
    }
    if a.len() < m * k || b.len() < k * n || c.len() < m * n {
        return Err(Sse2Error::LengthMismatch);
    }
    // SAFETY: availability checked; pointer arithmetic in bounds by
    // construction; `loadu`/`storeu` accept unaligned addresses.
    unsafe { gemm_rows(a, b, c, m, k, n) };
    Ok(())
}

/// SSE2 GEMV (`m == 1`): `y[j] = sum_k x[k] * B[k, j]`.
pub fn sse2_gemv_f32(
    x: &[f32],
    b: &[f32],
    y: &mut [f32],
    k: usize,
    n: usize,
) -> Result<(), Sse2Error> {
    if !simd::sse2_available() {
        return Err(Sse2Error::Unavailable);
    }
    if x.len() < k || b.len() < k * n || y.len() < n {
        return Err(Sse2Error::LengthMismatch);
    }
    // SAFETY: availability checked; all pointers in bounds; unaligned OK.
    unsafe { gemv_row(x, b, y, k, n) };
    Ok(())
}

/// Row wise SSE2 kernel, mirroring the AVX2 structure at 4 lanes.
#[target_feature(enable = "sse2")]
unsafe fn gemm_rows(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        gemv_row(a_row, b, c_row, k, n);
    }
}

/// The single-row kernel used by both GEMM (per row) and GEMV (whole call).
#[target_feature(enable = "sse2")]
unsafe fn gemv_row(x: &[f32], b: &[f32], y: &mut [f32], k: usize, n: usize) {
    let mut j0 = 0;
    while j0 + 4 <= n {
        let mut acc = _mm_setzero_ps();
        for kk in 0..k {
            // Broadcast the scalar for this k step into all 4 lanes.
            let a_bcast = _mm_set1_ps(x[kk]);
            let b_vec = _mm_loadu_ps(b.as_ptr().add(kk * n + j0));
            acc = _mm_add_ps(acc, _mm_mul_ps(a_bcast, b_vec));
        }
        _mm_storeu_ps(y.as_mut_ptr().add(j0), acc);
        j0 += 4;
    }
    for j in j0..n {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += x[kk] * b[kk * n + j];
        }
        y[j] = acc;
    }
}
