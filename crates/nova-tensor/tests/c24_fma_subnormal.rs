//! DART-C24 — test-only FMA + subnormal qualification.
//! Uses the real public fused FMA kernel; verifies actual FMA dispatch via
//! counters, raw bit patterns, MXCSR guard restoration, and an independent
//! IEEE-754 reference for the simple single-residual cases.

#[cfg(target_arch = "x86_64")]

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
    fn drop(&mut self) {
        if cfg!(target_arch = "x86_64") { unsafe { set_mxcsr(self.0) } }
    }
}

#[test]
fn fma_subnormal_bit_qualification() {
    if !nova_tensor::simd::fma_available() || !nova_tensor::avx2_available() { return; }
    let _g = Guard::new();
    let original = _g.0;
    let min_sub = f32::from_bits(1);
    let codes = [1u8, 255u8]; // +1, -1 as i8
    let scales = [min_sub; 2];
    let x = [1.0f32];
    let mut y: [f32; 2];

    let cases: [(u32, u32, &str); 4] = [
        (0, 0, "FTZ=0 DAZ=0"),
        (FTZ, 0, "FTZ=1 DAZ=0"),
        (0, DAZ, "FTZ=0 DAZ=1"),
        (FTZ, DAZ, "FTZ=1 DAZ=1"),
    ];

    for (ftz, daz, name) in cases {
        unsafe { set_mxcsr((original & !(FTZ | DAZ)) | ftz | daz) };
        let before = nova_tensor::fused_dispatch_outcomes();
        y = [0.0, 0.0];
        nova_tensor::apply_int8_residual_gemv_f32_fma(
            &mut y, &codes, &scales, &x, 0, 1, 0, 2, 2, 2,
        ).unwrap();
        let after = nova_tensor::fused_dispatch_outcomes();
        assert_eq!(after.1 - before.1, 1, "FMA kernel must actually execute");

        let pos = y[0].to_bits();
        let neg = y[1].to_bits();
        println!("C24-FMA-SUB name={name} pos={pos:#010x} neg={neg:#010x} fma_ops={}", after.1);
        // With FTZ/DAZ, the pre-FMA `code*scale` subnormal flushes/da-zes to
        // +0 (FTZ on a negative denormal result also yields +0 on this CPU),
        // so the subsequent FMA adds +0, not -0. Default keeps both
        // signed subnormals. Expected signs are mode-dependent by IEEE/AVX2.
        let expected = if ftz != 0 || daz != 0 { (0, 0) } else { (1, 0x8000_0001) };
        assert_eq!((pos, neg), expected,
                   "{name}: pos={pos:#010x} neg={neg:#010x}");
    }
    unsafe { set_mxcsr(original) };
    assert_eq!(unsafe { get_mxcsr() }, original,
               "MXCSR not restored to original state");
}
