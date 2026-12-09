//! C6 — safe runtime dispatch for CRC-32C (Castagnoli).
//!
//! The SSE4.2 kernel lives in `avx2.rs`, the only module allowed to contain
//! `unsafe` alongside `sse2.rs`. This module is policy and dispatch only:
//! hardware when the host reports SSE4.2, slicing-by-8 otherwise, and a
//! byte-at-a-time reference always available. Every backend returns the
//! identical value (verified by `tests/crc32c_hw.rs`).

use nova_ir::crc32c::{crc32c, crc32c_slicing8};

pub use crate::avx2::crc32c_hardware;

/// Which CRC implementation to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrcPolicy {
    Auto,
    ForceScalar,
    ForceSlicing8,
    ForceHardware,
}

/// Which implementation actually served a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrcBackend {
    Scalar,
    Slicing8,
    Hardware,
}

pub fn hardware_available() -> bool {
    crc32c_hardware(&[]).is_some()
}

pub fn crc32c_with_policy(data: &[u8], policy: CrcPolicy) -> Result<(u32, CrcBackend), CrcPolicy> {
    match policy {
        CrcPolicy::ForceScalar => Ok((crc32c(data), CrcBackend::Scalar)),
        CrcPolicy::ForceSlicing8 => Ok((crc32c_slicing8(data), CrcBackend::Slicing8)),
        CrcPolicy::ForceHardware => match crc32c_hardware(data) {
            Some(value) => Ok((value, CrcBackend::Hardware)),
            None => Err(CrcPolicy::ForceHardware),
        },
        CrcPolicy::Auto => match crc32c_hardware(data) {
            Some(value) => Ok((value, CrcBackend::Hardware)),
            None => Ok((crc32c_slicing8(data), CrcBackend::Slicing8)),
        },
    }
}

pub fn crc32c_fast(data: &[u8]) -> u32 {
    crc32c_with_policy(data, CrcPolicy::Auto)
        .map(|(value, _)| value)
        .unwrap_or_else(|_| crc32c(data))
}
