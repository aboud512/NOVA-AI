//! DART-C24 — scalar fallback / CPU compatibility qualification (test-only).

#[test]
fn dispatch_matches_detected_features() {
    let avx2 = nova_tensor::avx2_available();
    let fma = nova_tensor::simd::fma_available();
    println!("C24-DISPATCH avx2={avx2} fma={fma}");

    let codes = [1u8, 255u8, 2u8, 254u8];
    let scales = [0.01f32, 0.02f32];
    let x = [1.0f32, 0.5f32];
    let mut y_auto = [0.0f32; 2];
    let mut y_scalar = [0.0f32; 2];

    let (avx2_before, fma_before, scalar_before, tails_before) =
        nova_tensor::fused_dispatch_outcomes();
    nova_tensor::apply_int8_residual_gemv_f32_auto(
        &mut y_auto, &codes, &scales, &x, 0, 2, 0, 2, 2, 2,
    ).unwrap();
    nova_tensor::apply_int8_residual_gemv_f32(
        &mut y_scalar, &codes, &scales, &x, 0, 2, 0, 2, 2, 2,
    ).unwrap();
    let (avx2_after, _fma_after, scalar_after, _tails) =
        nova_tensor::fused_dispatch_outcomes();

    assert_eq!(y_auto, y_scalar, "auto dispatch must be numerically identical to scalar");
    if avx2 {
        assert_eq!(avx2_after - avx2_before, 1, "AVX2 host must dispatch AVX2");
        assert_eq!(scalar_after - scalar_before, 0, "no scalar fallback on AVX2 host");
    } else {
        assert_eq!(scalar_after - scalar_before, 1, "no-AVX2 host must dispatch scalar");
        assert_eq!(avx2_after - avx2_before, 0);
    }
    if !fma {
        // Separate FMA detection: must refuse when FMA absent/masked.
        assert!(nova_tensor::apply_int8_residual_gemv_f32_fma(
            &mut y_auto, &codes, &scales, &x, 0, 2, 0, 2, 2, 2,
        ).is_err());
    }
    let _ = (fma_before, tails_before);
}
