//! DART-C25 — expanded test-only FMA+subnormal matrix on the actual FMA
//! kernel. MXCSR changes are isolated and fully restored.

#[cfg(target_arch = "x86_64")]
unsafe fn get_mxcsr() -> u32 {
    let mut v = 0u32;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack));
    v
}
#[cfg(target_arch = "x86_64")]
unsafe fn set_mxcsr(v: u32) {
    std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack));
}
const FTZ: u32 = 1 << 15;
const DAZ: u32 = 1 << 6;

struct Guard(u32);
impl Guard {
    fn new() -> Self { Self(if cfg!(target_arch = "x86_64") { unsafe { get_mxcsr() } } else { 0 }) }
}
impl Drop for Guard {
    fn drop(&mut self) { if cfg!(target_arch = "x86_64") { unsafe { set_mxcsr(self.0) } } }
}

#[test]
fn fma_subnormal_matrix() {
    if !nova_tensor::avx2_available() || !nova_tensor::simd::fma_available() { return; }
    let _g = Guard::new();
    let original = _g.0;
    // (code, scale bits, x bits, initial y bits, expected default FMA bits)
    let cases: &[(&str, i8, u32, u32, u32, u32)] = &[
        ("min_sub", 1, 0x00000001, 0x3f800000, 0, 0x00000001),
        ("neg_min_sub", -1, 0x00000001, 0x3f800000, 0, 0x80000001),
        ("max_sub", 1, 0x007fffff, 0x3f800000, 0, 0x007fffff),
        ("smallest_normal", 1, 0x00800000, 0x3f800000, 0, 0x00800000),
        ("sub_x127", 127, 0x00000001, 0x3f800000, 0, 0x0000007f),
        ("sub_x1_activ_half", 1, 0x00000001, 0x3f000000, 0, 0x00000000),
        ("cancel_to_zero", 1, 0x00000001, 0x3f800000, 0x80000001, 0),
        ("pos_zero_scale", 1, 0, 0x3f800000, 0, 0),
        ("neg_zero_scale", -1, 0x80000000, 0x3f800000, 0, 0),
    ];
    let mxcsr_modes = [(0u32, 0u32, "FTZ0_DAZ0"), (FTZ, 0, "FTZ1_DAZ0"),
                      (0, DAZ, "FTZ0_DAZ1"), (FTZ, DAZ, "FTZ1_DAZ1")];
    for (name, code, scale_bits, x_bits, y_bits, expected_default) in cases {
        for (ftz, daz, mode) in mxcsr_modes {
            unsafe { set_mxcsr((original & !(FTZ | DAZ)) | ftz | daz) };
            let before = nova_tensor::fused_dispatch_outcomes().1;
            let mut y = [f32::from_bits(*y_bits)];
            nova_tensor::apply_int8_residual_gemv_f32_fma(
                &mut y, &[*code as u8], &[f32::from_bits(*scale_bits)],
                &[f32::from_bits(*x_bits)], 0, 1, 0, 1, 1, 1,
            ).unwrap();
            let after = nova_tensor::fused_dispatch_outcomes().1;
            assert_eq!(after - before, 1, "{name}/{mode}: FMA not executed");
            let got = y[0].to_bits();
            println!("C25-FMA name={name} mode={mode} scale_bits={scale_bits:#010x} out_bits={got:#010x}");
            if ftz == 0 && daz == 0 {
                assert_eq!(got, *expected_default, "{name}: default FMA bit mismatch");
            }
        }
    }
    unsafe { set_mxcsr(original) };
    assert_eq!(unsafe { get_mxcsr() }, original, "MXCSR not restored");
}
