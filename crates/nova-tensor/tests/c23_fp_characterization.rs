//! DART-C23 — IEEE-754 test-only characterization: signed zero, FTZ/DAZ,
//! scalar vs AVX2/FMA behaviour. Never used in production paths.

#[cfg(target_arch = "x86_64")]


const FTZ: u32 = 1 << 15;
const DAZ: u32 = 1 << 6;

#[cfg(target_arch = "x86_64")]
unsafe fn get_mxcsr() -> u32 {
    let mut value = 0u32;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut value, options(nostack));
    value
}

#[cfg(target_arch = "x86_64")]
unsafe fn set_mxcsr(value: u32) {
    std::arch::asm!("ldmxcsr [{}]", in(reg) &value, options(nostack));
}

struct MxcsrGuard(u32);
impl MxcsrGuard {
    #[cfg(target_arch = "x86_64")]
    fn new() -> Self {
        let original = unsafe { get_mxcsr() };
        Self(original)
    }
    #[cfg(not(target_arch = "x86_64"))]
    fn new() -> Self { Self(0) }
}
impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe { set_mxcsr(self.0) };
    }
}

#[cfg(target_arch = "x86_64")]
fn mxcsr() -> u32 { unsafe { get_mxcsr() } }
#[cfg(not(target_arch = "x86_64"))]
fn mxcsr() -> u32 { 0 }

fn bits(v: f32) -> u32 { v.to_bits() }
fn sign(v: f32) -> bool { bits(v) >> 31 == 1 }

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_ps(a: f32, b: f32, c: f32) -> f32 {
    use std::arch::x86_64::{_mm256_cvtss_f32, _mm256_fmadd_ps, _mm256_set1_ps};
    _mm256_cvtss_f32(_mm256_fmadd_ps(
        _mm256_set1_ps(a), _mm256_set1_ps(b), _mm256_set1_ps(c),
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vmul_ps(a: f32, b: f32) -> f32 {
    use std::arch::x86_64::{_mm256_cvtss_f32, _mm256_mul_ps, _mm256_set1_ps};
    _mm256_cvtss_f32(_mm256_mul_ps(_mm256_set1_ps(a), _mm256_set1_ps(b)))
}

#[test]
fn signed_zero_characterization() {
    let _guard = MxcsrGuard::new();
    let pz = 0.0f32;
    let nz = -0.0f32;
    let one = std::hint::black_box(1.0f32);

    let cases: Vec<(&str, f32, bool)> = vec![
        ("+0", pz, false),
        ("-0", nz, true),
        ("+0 * +1", pz * one, false),
        ("-0 * +1", nz * one, true),
        ("+0 * -1", pz * -one, true),
        ("-0 * -1", nz * -one, false),
        ("-0 + +0", nz + pz, false),
        ("-0 + -0", nz + nz, true),
        ("+0 - +0", pz - pz, false),
        ("-0 - +0", nz - pz, true),
    ];
    for (name, value, expected_sign) in cases {
        assert_eq!(sign(value), expected_sign,
                   "{name}: bits={:#010x}", bits(value));
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        unsafe {
            let f1 = fma_ps(one, pz, pz);
            let f2 = fma_ps(one, nz, pz);
            let f3 = fma_ps(-one, nz, nz);
            assert!(!sign(f1), "fma(+0): bits={:#010x}", bits(f1));
            // IEEE 754 round-to-nearest: -0 + +0 = +0; -0 + -0 = -0.
            let f4 = fma_ps(one, nz, nz);
            let f5 = fma_ps(-one, pz, nz);
            assert!(!sign(f2), "fma(1,-0,+0): bits={:#010x}", bits(f2));
            assert!(sign(f4), "fma(1,-0,-0): bits={:#010x}", bits(f4));
            assert!(!sign(f3), "fma(-1,-0,-0): bits={:#010x}", bits(f3));
            assert!(sign(f5), "fma(-1,+0,-0): bits={:#010x}", bits(f5));
        }
    }
    assert_eq!(mxcsr() & (FTZ | DAZ), _guard.0 & (FTZ | DAZ), "MXCSR not restored");
}

#[test]
fn ftz_daz_characterization() {
    if !std::arch::is_x86_feature_detected!("avx2") { return; }
    let _guard = MxcsrGuard::new();
    let sub = f32::from_bits(1); // smallest positive subnormal
    let neg_sub = f32::from_bits(0x8000_0001);
    let one = std::hint::black_box(1.0f32);

    // Observational default state
    let default = mxcsr();
    let ftz_default = default & FTZ != 0;
    let daz_default = default & DAZ != 0;

    // FTZ off / DAZ off: subnormal must survive multiplication.
    unsafe { set_mxcsr((default & !(FTZ | DAZ)) | 0x1f80) };
    let normal_mul = (std::hint::black_box(sub) * one).to_bits();
    let simd_mul = unsafe { vmul_ps(sub, one).to_bits() };
    assert_eq!(normal_mul, 1);
    assert_eq!(simd_mul, 1);

    // FTZ on: result subnormal flushes to +0 for positive input.
    unsafe { set_mxcsr((default | FTZ) & !DAZ) };
    let ftz_scalar = (std::hint::black_box(sub) * one).to_bits();
    let ftz_simd = unsafe { vmul_ps(sub, one).to_bits() };
    assert_eq!(ftz_scalar, 0);
    assert_eq!(ftz_simd, 0);
    let ftz_neg = (std::hint::black_box(neg_sub) * one).to_bits();
    assert_eq!(ftz_neg, 0x8000_0000, "negative subnormal flushes to -0");

    // DAZ on: subnormal input treated as zero (FTZ off so normal results are kept).
    unsafe { set_mxcsr((default | DAZ) & !FTZ) };
    let daz_scalar = (std::hint::black_box(sub) * one).to_bits();
    let daz_simd = unsafe { vmul_ps(sub, one).to_bits() };
    assert_eq!(daz_scalar, 0);
    assert_eq!(daz_simd, 0);

    assert_eq!(mxcsr(), (default | DAZ) & !FTZ, "test left MXCSR changed");
    println!(
        "C23-FP default MXCSR={:#010x} FTZ={} DAZ={} sub_normal={:#x} ftz={:#x} daz={:#x}",
        default, ftz_default, daz_default, normal_mul, ftz_simd, daz_simd
    );
}
