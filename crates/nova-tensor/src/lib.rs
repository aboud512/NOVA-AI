//! Nova Tensor Engine — foundation (Phase 5, unit P5-W1).
//!
//! The tensor crate owns the **runtime tensor value**: a descriptor
//! (buffer + shape + strides + offset + dtype) plus the element type
//! lattice (`TensorElement`) and the memory-layout helper (`Layout`).
//!
//! # What this crate is
//!
//! * `Tensor<T>` — an owned tensor over elements `T: TensorElement`.
//! * `TensorView` / `TensorViewMut` — zero-copy views over the same buffer.
//! * `Shape` — concrete dimension extents, rank and element count.
//! * `Layout` — row-major contiguous stride computation.
//! * `DataType` / `TensorElement` — the published element types
//!   (`f32`, `f16`, `bf16`, `i8`, `u8`, `i32`, `f64`).
//!
//! # What this crate does not do
//!
//! * **No SIMD, no AVX2, no SSE, no GPU.** Scalar review only; optimised
//!   tiers land in P5-W2 (SSE2) and P5-W3 (AVX2).
//! * **No IR, no compiler, no kernel.** This crate is the tensor value
//!   representation; it does not import or modify `nova-ir`.
//! * **No measurement, no benchmark.**
//! * **No `unsafe`, no `libc`, no external crate.**

//! # The `unsafe` policy of this crate
//!
//! The only `unsafe` code in this crate lives in `sse2.rs` and `avx2.rs`:
//! `#[target_feature]` intrinsic kernels called through safe wrappers that
//! verify CPU availability before any `unsafe` executes. Every other
//! module carries `#![forbid(unsafe_code)]`, and a conformance test
//! (`tests/unsafe_boundary.rs`) fails if any `unsafe` appears outside the
//! two kernel modules. No `libc`, no external crate.

#![deny(missing_debug_implementations)]

#[cfg(all(feature = "legacy-mode", feature = "modern-mode"))]
compile_error!(
    "features `legacy-mode` and `modern-mode` are mutually exclusive: a build cannot \
     simulate two contradictory host classes at once (HP-LEGACY restricts the tier ceiling \
     to SSE2; HP-MODERN claims AVX-512F — served by the AVX2 kernels — preferring it over AVX2)"
);

pub mod dtype;
pub mod bf16_scalar;
pub mod int8_scalar;
pub mod int8_simd;
pub mod crc32c_hw;
pub mod residual_simd;
pub mod int8_fused_avx2;
pub mod int8_fused;
pub mod f16_convert;
pub mod f16_scalar;
pub mod layout;
pub mod resident;
pub mod shape;
pub mod simd;
pub mod sse2;
pub mod sse2_f16;
pub mod avx2;
pub mod avx2_f16;
pub mod tensor;
pub mod threading;
pub mod blocking;
pub mod dispatch;
pub mod adaptive;
pub mod fusion;
pub mod autotune;
pub mod quant_calib;
pub mod act_kernels;
pub mod norm_kernels;
pub mod rope_kernels;
pub mod attn_kernels;
pub mod bmm_kernels;
pub mod quant_kernels;
pub mod q4_0;

#[cfg(test)]
mod tests;

pub use dtype::{DataType, F16, Bf16, TensorElement};
pub use f16_convert::f16_to_f32_into;
pub use bf16_scalar::{decode_bf16, bf16_to_f32_into, scalar_bf16_gemv_f32, scalar_bf16_gemm_f32, ScalarBf16Error};
pub use int8_scalar::{dequantize_symmetric_int8_rowwise, quantize_symmetric_int8_rowwise, scalar_int8_sym_gemv_f32, scalar_int8_sym_gemm_f32, ScalarInt8SymError};
pub use int8_fused_avx2::{apply_int8_residual_gemv_f32_avx2, apply_int8_residual_gemv_f32_auto, apply_int8_residual_gemv_f32_fma, fused_dispatch_outcomes, fused_dispatch_reset, set_fused_fma, fused_fma_enabled};
pub use int8_fused::{apply_int8_residual_gemv_f32, FusedInt8Error};
pub use f16_scalar::{scalar_f16_gemv_f32, scalar_f16_gemm_f32, ScalarF16Error};
pub use resident::{
    decode_f16_payload, f16_bits, plan_resident_bytes, ResidentAccounting, ResidentError,
    ResidentLayout, ResidentPlanEntry, ResidentTensor, ResidentWeights, StoragePlan, WeightOwner,
    WeightRole,
};
pub use dispatch::{dispatch_act, dispatch_arith, dispatch_batch_norm, dispatch_causal_mask, dispatch_grouped_attention, dispatch_reduce_argmin, dispatch_reduce_argmax, dispatch_scaled_dot_product, dispatch_layer_norm, dispatch_reduce, dispatch_rms_norm, dispatch_rms_norm_into, dispatch_arith_into, RmsNormScratch, dispatch_rope_apply, dispatch_rope_rotate_half, dispatch_swiglu, dispatch_f16_gemm_f32, dispatch_f16_gemv_f32, select_f16_tier, KERNEL_NOT_FOUND, Policy, Tier};
pub use layout::Layout;
pub use shape::Shape;
pub use act_kernels::{
    act_f32, act_gelu, act_relu, act_sigmoid, act_silu, act_softmax, act_swiglu, act_tanh,
    ActOp, SwigluError,
};
pub use bmm_kernels::{bmm, BmmError};
pub use quant_kernels::{dequantize_symmetric_int8, quantize_symmetric_int8, QuantError};
pub use norm_kernels::{batch_norm, layer_norm, rms_norm, NormError};
pub use rope_kernels::{rope_apply, rope_rotate_half, RopeError};
pub use attn_kernels::{causal_mask, grouped_attention, scaled_dot_product, AttnError};
pub use simd::{avx512f_available, avx2_available, f16c_available, host_tier, sse2_available, SimdTier};
pub use sse2::{ArithOp, ReduceOp, Sse2Error};
pub use sse2_f16::{sse2_f16_gemm_f32, sse2_f16_gemv_f32, Sse2F16Error};
pub use avx2::Avx2Error;
pub use avx2_f16::{
    avx2_f16_gemm_f32, avx2_f16_gemv_f32, avx2_f16c_gemm_f32, avx2_f16c_gemv_f32,
    Avx2F16Error,
};
pub use tensor::{Tensor, TensorError, TensorView, TensorViewMut};
pub use threading::{ThreadPool, ThreadPoolBuilder, Barrier, parallel_for, global_pool};
pub use blocking::{ReduceOrder, gemm_blocked, gemm_blocked_with_pool, gemv_blocked, gemv_blocked_with_pool, BlockingError, GEMM_TILE, GEMM_K_BLOCK};
pub use adaptive::{AdaptiveIntelligence, HardwareProfile, ShapeClass, KernelSelection};
pub use fusion::{FusedChain, FusedResult, FusedOp, FUSION_FAILED};
pub use autotune::{Autotuner, AutotuneResult, CandidateTier, AUTOTUNE_FAILED};
pub use quant_calib::{QuantCalibration, QuantScheme, QuantCalibError, calibrate, QUANT_CALIBRATION_FAILED};
