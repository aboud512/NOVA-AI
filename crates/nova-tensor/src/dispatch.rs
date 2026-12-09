//! Dispatch table: Scalar → SSE2 → AVX2.
//!
//! Selects which kernel tier serves an operation. AVX2 is used when the
//! host reports it via `simd::host_tier()`, otherwise SSE2, otherwise
//! Scalar. Forcing a tier that the host cannot provide is refused with
//! `NOVA6004` (`kernel_not_found`).

#![forbid(unsafe_code)]

use crate::sse2::{ArithOp, ReduceOp, sse2_arith_f32_into, sse2_reduce_f32, Sse2Error};
use crate::simd::{avx2_available, f16c_available, host_tier, sse2_available, SimdTier};
use crate::avx2::{avx2_arith_f32_into, avx2_reduce_f32, Avx2Error};
use crate::avx2_f16::{
    avx2_f16_gemm_f32, avx2_f16_gemv_accumulate_f32, avx2_f16_gemv_f32,
    avx2_f16c_gemm_f32, avx2_f16c_gemv_accumulate_f32, avx2_f16c_gemv_f32,
};
use crate::sse2_f16::{sse2_f16_gemm_f32, sse2_f16_gemv_accumulate_f32, sse2_f16_gemv_f32};
use nova_errors::Diagnostic;

/// The registered code of a kernel that could not be selected
/// (`NOVA6004` `kernel_not_found`).
pub const KERNEL_NOT_FOUND: &str = "NOVA6004";

/// The dispatch policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Pick the best available tier (AVX2 → SSE2 → Scalar).
    Auto,
    /// Always use Scalar.
    ForceScalar,
    /// Require SSE2; refuse if the host does not report SSE2 support.
    ForceSse2,
    /// Require AVX2; refuse if the host does not report AVX2 support.
    ForceAvx2,
    /// Require AVX-512F; refuse with `NOVA6004` if the host does not report
    /// AVX-512F support (i.e. outside the `modern-mode` simulation and
    /// without a real AVX-512F detection).
    ForceAvx512f,
}

/// The tier actually used to serve an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Scalar,
    Sse2,
    Avx2,
    /// AVX-512F — a **simulation slot** (`modern-mode`).
    ///
    /// No AVX-512 kernel exists in this crate (`ADR-0027` reserves the slot,
    /// phases 1–9). Whenever this tier is selected (only by `Policy::Auto`
    /// with `avx512f_available()`, or explicitly by `Policy::ForceAvx512f`),
    /// the operation is served by the **AVX2 kernels**. Nothing in this
    /// crate executes an AVX-512 instruction; the tier name reflects the
    /// detection, not an implementation, and carries no performance
    /// meaning. It exists so the tier architecture can be exercised on an
    /// HP-MODERN-class host profile — it is not an AVX-512 implementation.
    Avx512f,
}

/// Selects the tier for `policy`.
///
/// `ForceAvx2` / `ForceSse2` are refused with `NOVA6004` when the
/// requested tier is not detected on the host.
pub fn select_tier(policy: Policy) -> Result<Tier, Diagnostic> {
    match policy {
        Policy::ForceScalar => Ok(Tier::Scalar),
        Policy::ForceSse2 => {
            if matches!(host_tier(), SimdTier::Sse2 | SimdTier::Avx2 | SimdTier::Avx512f) {
                Ok(Tier::Sse2)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "SSE2 requested but the host does not report SSE2 support",
                ))
            }
        }
        Policy::ForceAvx2 => {
            if avx2_available() {
                Ok(Tier::Avx2)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "AVX2 requested but the host does not report AVX2 support",
                ))
            }
        }
        Policy::ForceAvx512f => {
            if crate::simd::avx512f_available() {
                // Simulation slot or a real AVX-512F detection; served by the
                // AVX2 kernels — see `Tier::Avx512f`.
                Ok(Tier::Avx512f)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "AVX-512F requested but the host does not report AVX-512F support",
                ))
            }
        }
        Policy::Auto => match host_tier() {
            SimdTier::Scalar => Ok(Tier::Scalar),
            SimdTier::Sse2 => Ok(Tier::Sse2),
            SimdTier::Avx2 => Ok(Tier::Avx2),
            SimdTier::Avx512f => Ok(Tier::Avx512f),
        },
    }
}

/// Dispatches an element-wise arithmetic operation.
///
/// Returns the result vector and the tier that served it.
/// The tier dispatch shared by [`dispatch_arith`] and [`dispatch_arith_into`].
/// Identical tier selection, identical kernel routing and identical error
/// mapping in both entry points by construction.
fn arith_into_inner(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
    policy: Policy,
    out: &mut [f32],
) -> Result<Tier, Diagnostic> {
    if out.len() != a.len() {
        return Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "the output slice length must equal the input length",
        ));
    }
    let tier = select_tier(policy)?;
    match tier {
        // `Avx512f` is a simulation slot (`modern-mode`): served by the AVX2 kernels.
        Tier::Avx2 | Tier::Avx512f => avx2_arith_f32_into(a, b, op, out).map_err(|e| match e {
            Avx2Error::Unavailable => Diagnostic::new(KERNEL_NOT_FOUND, "AVX2 unavailable"),
            Avx2Error::LengthMismatch => Diagnostic::new(
                KERNEL_NOT_FOUND,
                "AVX2 kernel: input lengths differ",
            ),
            _ => Diagnostic::new(KERNEL_NOT_FOUND, "AVX2 kernel error"),
        })?,
        Tier::Sse2 => sse2_arith_f32_into(a, b, op, out).map_err(|e| match e {
            Sse2Error::Unavailable => Diagnostic::new(KERNEL_NOT_FOUND, "SSE2 unavailable"),
            Sse2Error::LengthMismatch => Diagnostic::new(
                KERNEL_NOT_FOUND,
                "SSE2 kernel: input lengths differ",
            ),
            _ => Diagnostic::new(KERNEL_NOT_FOUND, "SSE2 kernel error"),
        })?,
        Tier::Scalar => scalar_arith_into(a, b, op, out),
    };
    Ok(tier)
}

/// Element-wise arithmetic into a caller-provided `out` slice. `out.len()`
/// must equal `a.len()`; every element of `out` is written by the served
/// tier. Nothing is read from `out`. Kernels, rounding and tier selection
/// are exactly those of [`dispatch_arith`].
pub fn dispatch_arith_into(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
    policy: Policy,
    out: &mut [f32],
) -> Result<Tier, Diagnostic> {
    arith_into_inner(a, b, op, policy, out)
}

pub fn dispatch_arith(
    a: &[f32],
    b: Option<&[f32]>,
    op: ArithOp,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    let mut out = vec![0.0f32; a.len()];
    let tier = arith_into_inner(a, b, op, policy, &mut out)?;
    Ok((out, tier))
}

/// Dispatches a reduction operation.
///
/// `reduce.max` / `reduce.min` have **no SIMD kernel** in this crate: they
/// are IEEE-exact folds served via the scalar reference on every host; a
/// forced SIMD request is refused with `NOVA6004` rather than mislabeled.
/// The fold order is fixed, so repeated execution is bitwise identical.
///
/// Returns the result scalar and the tier that served it.
pub fn dispatch_reduce(
    a: &[f32],
    op: ReduceOp,
    policy: Policy,
) -> Result<(f32, Tier), Diagnostic> {
    match op {
        ReduceOp::Max | ReduceOp::Min => {
            return match policy {
                Policy::Auto | Policy::ForceScalar => {
                    if a.is_empty() {
                        return Err(Diagnostic::new(
                            "NOVA7011",
                            "a reduction over an empty tensor is undefined",
                        ));
                    }
                    Ok((scalar_reduce(a, op), Tier::Scalar))
                }
                Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => {
                    Err(Diagnostic::new(
                        KERNEL_NOT_FOUND,
                        "no SIMD kernel for `reduce.max`/`reduce.min` on this tier; the fold is the IEEE-exact scalar reference",
                    ))
                }
            };
        }
        ReduceOp::Sum | ReduceOp::Mean => {}
    }
    let tier = select_tier(policy)?;
    let out = match tier {
        Tier::Avx2 | Tier::Avx512f => avx2_reduce_f32(a, op).map_err(|e| match e {
            Avx2Error::Unavailable => Diagnostic::new(KERNEL_NOT_FOUND, "AVX2 unavailable"),
            Avx2Error::Empty => Diagnostic::new(KERNEL_NOT_FOUND, "empty reduction"),
            _ => Diagnostic::new(KERNEL_NOT_FOUND, "AVX2 kernel error"),
        })?,
        Tier::Sse2 => sse2_reduce_f32(a, op).map_err(|e| match e {
            Sse2Error::Unavailable => Diagnostic::new(KERNEL_NOT_FOUND, "SSE2 unavailable"),
            Sse2Error::Empty => Diagnostic::new(KERNEL_NOT_FOUND, "empty reduction"),
            _ => Diagnostic::new(KERNEL_NOT_FOUND, "SSE2 kernel error"),
        })?,
        Tier::Scalar => scalar_reduce(a, op),
    };
    Ok((out, tier))
}

/// Scalar reference element-wise arithmetic, into a caller-provided slice.
/// `out.len()` must equal `a.len()`. Every element of `out` is written.
fn scalar_arith_into(a: &[f32], b: Option<&[f32]>, op: ArithOp, out: &mut [f32]) {
    assert_eq!(out.len(), a.len());
    match op {
        ArithOp::Add => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v + b[i];
            }
        }
        ArithOp::Sub => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v - b[i];
            }
        }
        ArithOp::Mul => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v * b[i];
            }
        }
        ArithOp::Div => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v / b[i];
            }
        }
        ArithOp::Neg => {
            for (i, v) in a.iter().enumerate() {
                out[i] = -v;
            }
        }
        ArithOp::Abs => {
            for (i, v) in a.iter().enumerate() {
                out[i] = v.abs();
            }
        }
        ArithOp::Min => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v.min(b[i]);
            }
        }
        ArithOp::Max => {
            let b = b.expect("binary op needs a second operand");
            assert_eq!(b.len(), a.len());
            for (i, v) in a.iter().enumerate() {
                out[i] = v.max(b[i]);
            }
        }
    }
}


/// Scalar reference reduction.
fn scalar_reduce(a: &[f32], op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => a.iter().sum(),
        ReduceOp::Mean => {
            if a.is_empty() {
                0.0
            } else {
                a.iter().sum::<f32>() / a.len() as f32
            }
        }
        ReduceOp::Max => a.iter().copied().fold(f32::MIN, f32::max),
        ReduceOp::Min => a.iter().copied().fold(f32::MAX, f32::min),
    }
}

/// Dispatches an activation operation.
///
/// * `Relu` is served by the intrinsic `arith.max` path — real SSE2/AVX2
///   code on those hosts, Scalar otherwise, forced tiers refused per the
///   usual `select_tier` rule.
/// * Transcendental ops (`Sigmoid`, `Tanh`, `Silu`, `Gelu`, `Softmax`)
///   have **no SIMD kernel in this crate**; they are evaluated with the
///   correctly-rounded scalar elementary path on every host, which is
///   bitwise identical everywhere. `Auto` and `ForceScalar` serve
///   `Tier::Scalar`; `ForceSse2` / `ForceAvx2` are **refused** with
///   `NOVA6004` rather than mislabeled as SIMD.
pub fn dispatch_act(
    x: &[f32],
    op: crate::act_kernels::ActOp,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match op {
        crate::act_kernels::ActOp::Relu => {
            let zeros = vec![0.0f32; x.len()];
            let (out, tier) = dispatch_arith(x, Some(&zeros), ArithOp::Max, policy)?;
            Ok((out, tier))
        }
        other => match policy {
            Policy::Auto | Policy::ForceScalar => {
                Ok((crate::act_kernels::act_f32(x, other), Tier::Scalar))
            }
            Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
                KERNEL_NOT_FOUND,
                format!(
                    "no SIMD kernel for `{}` on this tier; the elementary function is the correctly-rounded scalar one, and it is the same on every host",
                    other.as_str()
                ),
            )),
        },
    }
}

/// `reduce.argmax` — the index of the **first** maximum.
///
/// `reduce.argmin` — the index of the **first** minimum.
///
/// First-best on ties (`strict` `>` / `<` comparisons), matching the
/// `nova-vm` reference `reduce_arg` fold — the index is exact, no rounding,
/// no approximation. NaN behaviour is IEEE: **comparisons with NaN are
/// false**, so an incumbent NaN at index 0 stays `0` forever; a later NaN
/// never replaces a finite incumbent. All-NaN input yields index `0`.
///
/// No SIMD kernel exists for these ops anywhere in this crate — the fold is
/// the ordered scan shared by every host; `ForceSse2` / `ForceAvx2` /
/// `ForceAvx512f` are **refused** with `NOVA6004`, never mislabeled as SIMD.
/// An empty input is refused with `NOVA7011` (`arg* over an empty tensor is
/// undefined` — the registered semantics, verbatim).
pub fn dispatch_reduce_argmax(a: &[f32], policy: Policy) -> Result<(usize, Tier), Diagnostic> {
    dispatch_arg(a, true, policy)
}

/// See [`dispatch_reduce_argmax`].
pub fn dispatch_reduce_argmin(a: &[f32], policy: Policy) -> Result<(usize, Tier), Diagnostic> {
    dispatch_arg(a, false, policy)
}

fn dispatch_arg(a: &[f32], find_max: bool, policy: Policy) -> Result<(usize, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            if a.is_empty() {
                return Err(Diagnostic::new(
                    "NOVA7011",
                    "arg* over an empty tensor is undefined",
                ));
            }
            let mut best = 0usize;
            let mut best_value = a[0];
            for (index, &value) in a.iter().enumerate().skip(1) {
                let better = if find_max { value > best_value } else { value < best_value };
                if better {
                    best = index;
                    best_value = value;
                }
            }
            Ok((best, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `reduce.argmax`/`reduce.argmin` on this tier; the fold is the ordered scan, identical on every host",
        )),
    }
}

/// Dispatches `norm.rms` — `x / sqrt(mean(x²) + ε) · scale`, row by row.
///
/// Row statistics (mean of squares) are plain scalar loops, shared by
/// every tier — one code path, one set of bits. The elementwise stage is
/// tiered (`mul` then `div` via `dispatch_arith`), so an SSE2/AVX2 request
/// is served by real intrinsics with bitwise agreement.
pub fn dispatch_rms_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    eps: f32,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    crate::norm_kernels::validate_rows(x, rows, cols, scale, None, eps)
        .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;

    // Row statistics — one scalar loop, shared by every tier.
    let mut denom_broadcast = Vec::with_capacity(x.len());
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
        let denom = (sum_sq / cols as f32 + eps).sqrt();
        denom_broadcast.extend(std::iter::repeat(denom).take(cols));
    }
    let scale_broadcast: Vec<f32> = (0..rows)
        .flat_map(|_| scale.iter().copied())
        .collect();

    let (scaled, mul_tier) = dispatch_arith(x, Some(&scale_broadcast), ArithOp::Mul, policy)?;
    let (out, div_tier) = dispatch_arith(&scaled, Some(&denom_broadcast), ArithOp::Div, policy)?;
    debug_assert_eq!(mul_tier, div_tier);
    Ok((out, div_tier))
}

/// Dispatches `norm.batch` — `(x − mean) / sqrt(var + ε) · scale + shift`,
/// column statistics across the batch.
///
/// `var` is the population variance (`/ batch`), computed **per feature
/// column across the batch** — the defining difference from `norm.layer`
/// (per-row statistics). The row-statistics stage is one scalar loop,
/// shared by every tier; the elementwise stage is tiered
/// (`sub`, `div`, `mul`, `add` via `dispatch_arith`).
pub fn dispatch_batch_norm(
    x: &[f32],
    batch: usize,
    features: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    crate::norm_kernels::validate_rows(x, batch, features, scale, Some(shift), eps)
        .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;

    // Column statistics — one scalar loop over columns, shared by every tier.
    let mut mean_broadcast = Vec::with_capacity(x.len());
    let mut denom_broadcast = Vec::with_capacity(x.len());
    let mut means = Vec::with_capacity(features);
    let mut demoninators = Vec::with_capacity(features);
    for col in 0..features {
        let mean: f32 = (0..batch)
            .map(|row| x[row * features + col])
            .sum::<f32>()
            / batch as f32;
        let var: f32 = (0..batch)
            .map(|row| {
                let d = x[row * features + col] - mean;
                d * d
            })
            .sum::<f32>()
            / batch as f32;
        means.push(mean);
        demoninators.push((var + eps).sqrt());
    }
    for _ in 0..batch {
        mean_broadcast.extend_from_slice(&means);
        denom_broadcast.extend_from_slice(&demoninators);
    }
    let scale_broadcast: Vec<f32> = (0..batch)
        .flat_map(|_| scale.iter().copied())
        .collect();
    let shift_broadcast: Vec<f32> = (0..batch)
        .flat_map(|_| shift.iter().copied())
        .collect();

    let (centered, sub_tier) = dispatch_arith(x, Some(&mean_broadcast), ArithOp::Sub, policy)?;
    let (normalized, div_tier) =
        dispatch_arith(&centered, Some(&denom_broadcast), ArithOp::Div, policy)?;
    let (scaled, mul_tier) =
        dispatch_arith(&normalized, Some(&scale_broadcast), ArithOp::Mul, policy)?;
    let (out, add_tier) =
        dispatch_arith(&scaled, Some(&shift_broadcast), ArithOp::Add, policy)?;
    debug_assert_eq!(sub_tier, div_tier);
    debug_assert_eq!(div_tier, mul_tier);
    debug_assert_eq!(mul_tier, add_tier);
    Ok((out, add_tier))
}

/// Dispatches `norm.layer` — `(x - mean(x)) / sqrt(var(x) + ε) · scale + shift`,
/// row by row.
///
/// `var` is the population variance (`/ n`). Row statistics are one scalar
/// loop, shared by every tier; the elementwise stage is tiered
/// (`sub`, `div`, `mul`, `add` via `dispatch_arith`).
pub fn dispatch_layer_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    shift: &[f32],
    eps: f32,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    crate::norm_kernels::validate_rows(x, rows, cols, scale, Some(shift), eps)
        .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;

    // Row statistics — one scalar loop, shared by every tier.
    let mut mean_broadcast = Vec::with_capacity(x.len());
    let mut denom_broadcast = Vec::with_capacity(x.len());
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let mean = slice.iter().sum::<f32>() / cols as f32;
        let var: f32 = slice
            .iter()
            .map(|v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / cols as f32;
        let denom = (var + eps).sqrt();
        mean_broadcast.extend(std::iter::repeat(mean).take(cols));
        denom_broadcast.extend(std::iter::repeat(denom).take(cols));
    }
    let scale_broadcast: Vec<f32> = (0..rows)
        .flat_map(|_| scale.iter().copied())
        .collect();
    let shift_broadcast: Vec<f32> = (0..rows)
        .flat_map(|_| shift.iter().copied())
        .collect();

    let (centered, sub_tier) = dispatch_arith(x, Some(&mean_broadcast), ArithOp::Sub, policy)?;
    let (normalized, div_tier) =
        dispatch_arith(&centered, Some(&denom_broadcast), ArithOp::Div, policy)?;
    let (scaled, mul_tier) =
        dispatch_arith(&normalized, Some(&scale_broadcast), ArithOp::Mul, policy)?;
    let (out, add_tier) =
        dispatch_arith(&scaled, Some(&shift_broadcast), ArithOp::Add, policy)?;
    debug_assert_eq!(sub_tier, div_tier);
    debug_assert_eq!(div_tier, mul_tier);
    debug_assert_eq!(mul_tier, add_tier);
    Ok((out, add_tier))
}

/// Dispatches `act.swiglu` — `gate · silu(x)`, elementwise.
///
/// `gate` and `up` are `f32` slices of identical length. The silu stage needs the
/// elementary sigmoid; there is **no SIMD elementary path anywhere in this crate**, so
/// every tier computes the one correctly-rounded scalar kernel — bitwise identical on
/// every host. `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004`.
pub fn dispatch_swiglu(
    gate: &[f32],
    up: &[f32],
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::act_kernels::act_swiglu(gate, up)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `act.swiglu` on this tier; the silu stage is the correctly-rounded scalar elementary path, and it is the same on every host",
        )),
    }
}

/// Dispatches `rope.apply` — the per-pair rotary rotation.
///
/// See `rope_kernels::rope_apply`. The rotation needs the elementary trigonometric
/// functions; there is **no SIMD trigonometric path in this crate**, so every tier
/// computes the one correctly-rounded scalar kernel — bitwise identical on every host.
/// `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004`.
pub fn dispatch_rope_apply(
    x: &[f32],
    angles: &[f32],
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::rope_kernels::rope_apply(x, angles)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `rope.apply` on this tier; the trigonometric stage is the correctly-rounded scalar elementary path, and it is the same on every host",
        )),
    }
}

/// Dispatches `rope.rotate_half` — `cat(-x[n/2:], x[:n/2])`.
///
/// An exact permutation-and-negation on `f32`; computed identically on every tier.
/// `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004` — no SIMD kernel exists in
/// this crate, and a forced request is never mislabeled as served.
pub fn dispatch_rope_rotate_half(
    x: &[f32],
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::rope_kernels::rope_rotate_half(x)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `rope.rotate_half` on this tier; the permutation is exact and identical on every host",
        )),
    }
}

/// Dispatches `attn.causal_mask` — the row-major `seq × seq` causal mask.
///
/// `seq == 0` yields an empty mask. There is no SIMD mask path in this crate;
/// `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004`.
pub fn dispatch_causal_mask(
    seq: usize,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::attn_kernels::causal_mask(seq)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `attn.causal_mask` on this tier; the fill is the same on every host",
        )),
    }
}

/// Dispatches `attn.scaled_dot_product` — single-head causal attention.
///
/// See `attn_kernels::scaled_dot_product`. The operator needs `exp` and an
/// accumulation; there is **no SIMD attention path in this crate**, so every tier
/// computes the one correctly-rounded scalar kernel — bitwise identical on every host.
/// `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004`.
pub fn dispatch_scaled_dot_product(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    d: usize,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::attn_kernels::scaled_dot_product(q, k, v, seq, d)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `attn.scaled_dot_product` on this tier; the attention stage is the correctly-rounded scalar elementary path, and it is the same on every host",
        )),
    }
}

/// Dispatches `attn.grouped` — GQA/MQA grouped-query attention.
///
/// See `attn_kernels::grouped_attention`. No SIMD grouped-attention path exists in this
/// crate; `ForceSse2`/`ForceAvx2` are **refused** with `NOVA6004`.
pub fn dispatch_grouped_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    policy: Policy,
) -> Result<(Vec<f32>, Tier), Diagnostic> {
    match policy {
        Policy::Auto | Policy::ForceScalar => {
            let out = crate::attn_kernels::grouped_attention(q, k, v, seq, head_dim, n_heads, n_kv_heads)
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;
            Ok((out, Tier::Scalar))
        }
        Policy::ForceSse2 | Policy::ForceAvx2 | Policy::ForceAvx512f => Err(Diagnostic::new(
            KERNEL_NOT_FOUND,
            "no SIMD kernel for `attn.grouped` on this tier; the attention stage is the correctly-rounded scalar elementary path, and it is the same on every host",
        )),
    }
}

/// Reusable broadcast workspace for [`dispatch_rms_norm_into`].
///
/// `dispatch_rms_norm` allocates two fresh broadcast vectors per call
/// (`denom_broadcast` and `scale_broadcast`) — for the decode path that is
/// two allocations every RMS-norm call. This workspace owns those two
/// vectors and refills them in place. The arithmetic itself (one scalar
/// row-statistics pass, then `Mul` by the scale row and `Div` by the
/// denominator broadcast, in the same order as before) is unchanged.
///
/// Lifetime is controlled by the caller; no global state is kept.
#[derive(Debug)]
pub struct RmsNormScratch {
    denom_broadcast: Vec<f32>,
    scale_broadcast: Vec<f32>,
    /// The `x * scale` intermediate — reused across calls, written in place
    /// by [`dispatch_arith_into`] before the division.
    scaled: Vec<f32>,
}

impl RmsNormScratch {
    /// An empty workspace. Buffers grow on first use and keep their capacity.
    pub fn new() -> Self {
        Self {
            denom_broadcast: Vec::new(),
            scale_broadcast: Vec::new(),
            scaled: Vec::new(),
        }
    }

    /// Total elements held by the workspace (grows once, then stable).
    pub fn capacity(&self) -> usize {
        self.denom_broadcast.capacity() + self.scale_broadcast.capacity() + self.scaled.capacity()
    }
}

impl Default for RmsNormScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Buffer-reusing variant of [`dispatch_rms_norm`]. The arithmetic sequence,
/// the reduction math, the kernels and the tier selection are byte-for-byte
/// the same; the broadcast vectors and the `x * scale` intermediate are
/// reused across calls instead of being allocated per call, and the final
/// division is written directly into the caller's `out` buffer — **no
/// temporary vectors are created on this path**. `out` keeps whatever
/// capacity it already holds (ownership is not swapped out); if its capacity
/// is insufficient it grows as usual for a `Vec`.
///
/// Memory: the broadcast buffers and the `x * scale` intermediate grow
/// monotonically to `rows * cols` elements and keep their capacity; `out`
/// receives exactly the `rows * cols` results, fully overwritten on every
/// call.
pub fn dispatch_rms_norm_into(
    x: &[f32],
    rows: usize,
    cols: usize,
    scale: &[f32],
    eps: f32,
    policy: Policy,
    scratch: &mut RmsNormScratch,
    out: &mut Vec<f32>,
) -> Result<Tier, Diagnostic> {
    crate::norm_kernels::validate_rows(x, rows, cols, scale, None, eps)
        .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?;

    // Row statistics — one scalar loop, identical math to dispatch_rms_norm,
    // reusing the broadcast buffer instead of allocating a fresh one.
    scratch.denom_broadcast.resize(x.len(), 0.0);
    let mut cursor = 0usize;
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let sum_sq: f32 = slice.iter().map(|v| v * v).sum();
        let denom = (sum_sq / cols as f32 + eps).sqrt();
        for _ in 0..cols {
            scratch.denom_broadcast[cursor] = denom;
            cursor += 1;
        }
    }
    debug_assert_eq!(cursor, x.len());
    scratch.scale_broadcast.resize(x.len(), 0.0);
    let mut cursor = 0usize;
    for _ in 0..rows {
        scratch.scale_broadcast[cursor..cursor + cols].copy_from_slice(scale);
        cursor += cols;
    }
    debug_assert_eq!(cursor, x.len());

    // The `x * scale` intermediate lives in the reusable workspace; the
    // division is written directly into the caller's `out` buffer — no
    // temporary vectors are created on this path. `out.clear()` +
    // `resize` keep any existing capacity; every element is then fully
    // overwritten by the division kernel.
    scratch.scaled.clear();
    scratch.scaled.resize(x.len(), 0.0);
    let mul_tier =
        dispatch_arith_into(x, Some(&scratch.scale_broadcast), ArithOp::Mul, policy, &mut scratch.scaled)?;
    out.clear();
    out.resize(x.len(), 0.0);
    let div_tier = dispatch_arith_into(&scratch.scaled, Some(&scratch.denom_broadcast), ArithOp::Div, policy, out)?;
    debug_assert_eq!(mul_tier, div_tier);
    Ok(div_tier)
}

/// Selects the tier for an F16-operand GEMM/GEMV (`ADR-0032` §3.3).
///
/// `Auto`: AVX2 (served by the F16C kernel when F16C is detected, otherwise by
/// the AVX2 scalar-decode kernel) → SSE2 → Scalar. `ForceSse2` / `ForceAvx2`
/// / `ForceAvx512f` are refused with `NOVA6004` when the host cannot provide
/// the requested tier; `ForceScalar` always succeeds.
///
/// The returned [`Tier`] names the SIMD class, not the decode: `Tier::Avx2`
/// may be served by [`crate::avx2_f16::avx2_f16c_gemm_f32`] or
/// [`crate::avx2_f16::avx2_f16_gemm_f32`] — both are bitwise identical.
pub fn select_f16_tier(policy: Policy) -> Result<Tier, Diagnostic> {
    match policy {
        Policy::ForceScalar => Ok(Tier::Scalar),
        Policy::ForceSse2 => {
            if sse2_available() {
                Ok(Tier::Sse2)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "SSE2 requested but the host does not report SSE2 support",
                ))
            }
        }
        Policy::ForceAvx2 => {
            if avx2_available() {
                Ok(Tier::Avx2)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "AVX2 requested but the host does not report AVX2 support",
                ))
            }
        }
        Policy::ForceAvx512f => {
            if crate::simd::avx512f_available() {
                Ok(Tier::Avx512f)
            } else {
                Err(Diagnostic::new(
                    KERNEL_NOT_FOUND,
                    "AVX-512F requested but the host does not report AVX-512F support",
                ))
            }
        }
        Policy::Auto => {
            if avx2_available() {
                Ok(Tier::Avx2)
            } else if sse2_available() {
                Ok(Tier::Sse2)
            } else {
                Ok(Tier::Scalar)
            }
        }
    }
}

/// Dispatches an F16-operand GEMV with F32 accumulation.
///
/// `y[j] = Σ_{k} x[k] * decode(b_f16[k, j])`, one F32 accumulator per output
/// lane, `k` ascending, no FMA — bitwise identical to
/// [`crate::f16_scalar::scalar_f16_gemv_f32`] on every tier. Returns the tier
/// that served the call.
pub fn dispatch_f16_gemv_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    policy: Policy,
) -> Result<Tier, Diagnostic> {
    let tier = select_f16_tier(policy)?;
    match tier {
        Tier::Avx2 | Tier::Avx512f => {
            let result = if f16c_available() {
                avx2_f16c_gemv_f32(x, b_f16, y, k, n)
            } else {
                avx2_f16_gemv_f32(x, b_f16, y, k, n)
            };
            result.map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("AVX2 F16 GEMV kernel: {e}"))
            })?;
        }
        Tier::Sse2 => {
            sse2_f16_gemv_f32(x, b_f16, y, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("SSE2 F16 GEMV kernel: {e}"))
            })?;
        }
        Tier::Scalar => {
            crate::f16_scalar::scalar_f16_gemv_f32(x, b_f16, y, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("scalar F16 GEMV kernel: {e}"))
            })?;
        }
    }
    Ok(tier)
}

/// Dispatches an F16-operand GEMV in accumulate mode: adds the tile's
/// contribution into the existing `y` instead of overwriting it.
///
/// Same tiers and the same per-lane, `k`-ascending F32 chain as
/// [`dispatch_f16_gemv_f32`]; each output accumulator starts from `y[j]`, so a
/// tiled caller that processes `k` ranges in ascending order reproduces the
/// full-call result bit for bit.
pub fn dispatch_f16_gemv_accumulate_f32(
    x: &[f32],
    b_f16: &[u16],
    y: &mut [f32],
    k: usize,
    n: usize,
    policy: Policy,
) -> Result<Tier, Diagnostic> {
    let tier = select_f16_tier(policy)?;
    match tier {
        Tier::Avx2 | Tier::Avx512f => {
            let result = if f16c_available() {
                avx2_f16c_gemv_accumulate_f32(x, b_f16, y, k, n)
            } else {
                avx2_f16_gemv_accumulate_f32(x, b_f16, y, k, n)
            };
            result.map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("AVX2 F16 GEMV (accumulate) kernel: {e}"))
            })?;
        }
        Tier::Sse2 => {
            sse2_f16_gemv_accumulate_f32(x, b_f16, y, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("SSE2 F16 GEMV (accumulate) kernel: {e}"))
            })?;
        }
        Tier::Scalar => {
            crate::f16_scalar::scalar_f16_gemv_accumulate_f32(x, b_f16, y, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("scalar F16 GEMV (accumulate) kernel: {e}"))
            })?;
        }
    }
    Ok(tier)
}

/// Dispatches an F16-operand GEMM with F32 accumulation.
///
/// `c[i, j] = Σ_{k} a[i, k] * decode(b_f16[k, j])`; rows are independent and
/// each output element owns one accumulator. Bitwise identical to
/// [`crate::f16_scalar::scalar_f16_gemm_f32`] on every tier. Returns the tier
/// that served the call.
pub fn dispatch_f16_gemm_f32(
    a: &[f32],
    b_f16: &[u16],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    policy: Policy,
) -> Result<Tier, Diagnostic> {
    let tier = select_f16_tier(policy)?;
    match tier {
        Tier::Avx2 | Tier::Avx512f => {
            let result = if f16c_available() {
                avx2_f16c_gemm_f32(a, b_f16, c, m, k, n)
            } else {
                avx2_f16_gemm_f32(a, b_f16, c, m, k, n)
            };
            result.map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("AVX2 F16 GEMM kernel: {e}"))
            })?;
        }
        Tier::Sse2 => {
            sse2_f16_gemm_f32(a, b_f16, c, m, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("SSE2 F16 GEMM kernel: {e}"))
            })?;
        }
        Tier::Scalar => {
            crate::f16_scalar::scalar_f16_gemm_f32(a, b_f16, c, m, k, n).map_err(|e| {
                Diagnostic::new(KERNEL_NOT_FOUND, format!("scalar F16 GEMM kernel: {e}"))
            })?;
        }
    }
    Ok(tier)
}

#[cfg(test)]
mod accumulate_equivalence_tests {
    use super::*;

    /// Exact binary16 patterns for small values (decode is exact).
    const PATTERNS: [u16; 8] = [0x3c00, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800];

    #[test]
    fn tiled_accumulate_is_bitwise_equal_to_full_gemv_per_tier() {
        let k = 16usize;
        let n = 24usize;
        let mut weights = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                weights[kk * n + j] = PATTERNS[(kk * 7 + j * 3) % PATTERNS.len()];
            }
        }
        let x: Vec<f32> = (0..k).map(|kk| ((kk as f32) - 7.5) / 16.0).collect();
        let mut tested = 0;
        for policy in [Policy::ForceScalar, Policy::ForceSse2, Policy::ForceAvx2, Policy::Auto] {
            if select_f16_tier(policy).is_err() {
                continue;
            }
            tested += 1;
            let mut full = vec![0f32; n];
            dispatch_f16_gemv_f32(&x, &weights, &mut full, k, n, policy).expect("full");
            let mut tiled = vec![0f32; n];
            let tile_k = 4usize;
            for start in (0..k).step_by(tile_k) {
                dispatch_f16_gemv_accumulate_f32(
                    &x[start..start + tile_k],
                    &weights[start * n..(start + tile_k) * n],
                    &mut tiled,
                    tile_k,
                    n,
                    policy,
                )
                .expect("tile");
            }
            for j in 0..n {
                assert_eq!(tiled[j].to_bits(), full[j].to_bits(), "tier {tested} lane {j}");
            }
            eprintln!("bitwise tier verified: tier_index={tested}");
        }
        assert!(tested >= 1, "at least the scalar tier must be testable");
    }

    #[test]
    fn accumulate_mode_starts_from_the_existing_output() {
        let k = 4usize;
        let n = 8usize;
        let weights = vec![0x3c00u16; k * n]; // 1.0
        let x = vec![1.0f32; k];
        let mut y = vec![5.0f32; n];
        dispatch_f16_gemv_accumulate_f32(&x, &weights, &mut y, k, n, Policy::ForceScalar).expect("accumulate");
        for value in y {
            assert_eq!(value, 9.0); // 5 + 4*1
        }
    }
}

#[cfg(test)]
mod accumulate_failure_tests {
    use super::*;
    use crate::f16_scalar::scalar_f16_gemv_accumulate_f32;

    fn operands(k: usize, n: usize) -> (Vec<f32>, Vec<u16>) {
        let patterns = [0x3c00u16, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800];
        let x: Vec<f32> = (0..k).map(|kk| ((kk as f32) - 3.5) / 8.0).collect();
        let mut weights = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                weights[kk * n + j] = patterns[(kk + j) % patterns.len()];
            }
        }
        (x, weights)
    }

    fn available_policies() -> Vec<Policy> {
        let mut out = Vec::new();
        for policy in [Policy::ForceScalar, Policy::ForceSse2, Policy::ForceAvx2, Policy::Auto] {
            if select_f16_tier(policy).is_ok() {
                out.push(policy);
            }
        }
        out
    }

    #[test]
    fn short_input_is_refused_without_writing_output() {
        let (x, weights) = operands(8, 16);
        for policy in available_policies() {
            let mut y = [7.0f32; 16];
            assert!(dispatch_f16_gemv_accumulate_f32(&x[..4], &weights, &mut y, 8, 16, policy).is_err());
            assert!(y.iter().all(|v| *v == 7.0), "no output write on refusal");
        }
    }

    #[test]
    fn short_output_is_refused() {
        let (x, weights) = operands(8, 16);
        for policy in available_policies() {
            let mut y = [7.0f32; 8];
            assert!(dispatch_f16_gemv_accumulate_f32(&x, &weights, &mut y, 8, 16, policy).is_err());
            assert!(y.iter().all(|v| *v == 7.0));
        }
    }

    #[test]
    fn short_tile_payload_is_refused() {
        let (x, weights) = operands(8, 16);
        for policy in available_policies() {
            let mut y = [7.0f32; 16];
            assert!(dispatch_f16_gemv_accumulate_f32(&x, &weights[..8 * 16 - 1], &mut y, 8, 16, policy).is_err());
            assert!(y.iter().all(|v| *v == 7.0));
        }
    }

    #[test]
    fn dimension_overflow_is_refused() {
        let mut y = [0.0f32; 1];
        assert!(dispatch_f16_gemv_accumulate_f32(&[0.0], &[0u16], &mut y, usize::MAX, 2, Policy::ForceScalar).is_err());
    }

    #[test]
    fn zero_length_dimensions_are_no_ops() {
        let mut y = [3.0f32; 4];
        dispatch_f16_gemv_accumulate_f32(&[], &[], &mut y, 0, 4, Policy::ForceScalar).expect("k = 0");
        assert_eq!(y, [3.0; 4]);
        let mut empty: [f32; 0] = [];
        dispatch_f16_gemv_accumulate_f32(&[1.0; 4], &[0u16; 4], &mut empty, 4, 0, Policy::ForceScalar).expect("n = 0");
    }

    #[test]
    fn unsupported_tier_is_refused_before_the_kernel() {
        if select_f16_tier(Policy::ForceAvx512f).is_err() {
            let mut y = [1.0f32; 8];
            assert!(dispatch_f16_gemv_accumulate_f32(&[0.0; 4], &[0u16; 32], &mut y, 4, 8, Policy::ForceAvx512f).is_err());
            assert_eq!(y, [1.0; 8], "no kernel ran");
        }
    }

    #[test]
    fn scalar_tier_accumulates() {
        assert!(select_f16_tier(Policy::ForceScalar).is_ok());
        let (x, weights) = operands(8, 16);
        let mut y = [2.0f32; 16];
        scalar_f16_gemv_accumulate_f32(&x, &weights, &mut y, 8, 16).expect("scalar");
        assert_ne!(y, [2.0; 16]);
    }
}

#[cfg(test)]
mod accumulate_tail_tests {
    use super::*;

    #[test]
    fn accumulate_tail_lanes_match_the_full_gemv() {
        // n = 5 is not a multiple of the 8-lane (AVX2) or 4-lane (SSE2) width,
        // so the scalar tail of the accumulate path is exercised.
        let k = 8usize;
        let n = 5usize;
        let patterns = [0x3c00u16, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800];
        let mut weights = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                weights[kk * n + j] = patterns[(kk + j) % patterns.len()];
            }
        }
        let x: Vec<f32> = (0..k).map(|kk| ((kk as f32) - 3.5) / 8.0).collect();
        let mut full = [0f32; 5];
        dispatch_f16_gemv_f32(&x, &weights, &mut full, k, n, Policy::Auto).expect("full");
        let mut tiled = [0f32; 5];
        for start in (0..k).step_by(4) {
            dispatch_f16_gemv_accumulate_f32(&x[start..start + 4], &weights[start * n..(start + 4) * n], &mut tiled, 4, n, Policy::Auto).expect("tile");
        }
        for j in 0..n {
            assert_eq!(tiled[j].to_bits(), full[j].to_bits(), "tail lane {j}");
        }
    }
}
