//! C6 — CRC32C backend equivalence, corruption detection and microbenchmark.

use std::sync::Arc;
use std::time::Instant;

use nova_ir::crc32c::{crc32c, crc32c_slicing8};
use nova_tensor::crc32c_hw::{crc32c_fast, crc32c_hardware, crc32c_with_policy, CrcBackend, CrcPolicy};

fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xff) as u8
        })
        .collect()
}

#[test]
fn all_backends_match_the_reference() {
    for len in [0usize, 1, 7, 8, 15, 16, 64, 256, 4096, 8192, 65_536] {
        for seed in [0u64, 1, 42] {
            let data = bytes(len, seed);
            // Misaligned slice to exercise byte tails after an 8-byte word.
            let padded = bytes(len + 3, seed ^ 7);
            for sample in [data.as_slice(), &padded[3..]] {
                let reference = crc32c(sample);
                assert_eq!(crc32c_slicing8(sample), reference, "slicing8 len={len}");
                assert_eq!(crc32c_fast(sample), reference, "fast len={len}");
                for policy in [
                    CrcPolicy::ForceScalar,
                    CrcPolicy::ForceSlicing8,
                    CrcPolicy::Auto,
                ] {
                    let (value, _) = crc32c_with_policy(sample, policy).unwrap();
                    assert_eq!(value, reference, "policy {policy:?} len={len}");
                }
                if let Some(value) = crc32c_hardware(sample) {
                    assert_eq!(value, reference, "hardware len={len}");
                    let (v, backend) =
                        crc32c_with_policy(sample, CrcPolicy::ForceHardware).unwrap();
                    assert_eq!(v, reference);
                    assert_eq!(backend, CrcBackend::Hardware);
                }
            }
        }
    }
}

#[test]
fn corruption_is_detected_by_every_backend() {
    let mut data = bytes(4096, 9);
    let reference = crc32c(&data);
    data[1234] ^= 0xff;
    assert_ne!(crc32c(&data), reference);
    assert_ne!(crc32c_fast(&data), reference);
    assert_ne!(crc32c_slicing8(&data), reference);
}

#[test]
fn concurrent_hardware_reads_are_consistent() {
    let data = Arc::new(bytes(64 * 1024, 11));
    let expected = crc32c(&data);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let data = Arc::clone(&data);
            scope.spawn(move || assert_eq!(crc32c_fast(&data), expected));
        }
    });
}

#[test]
#[ignore = "microbenchmark — run with --ignored --nocapture"]
fn crc_throughput_microbenchmark() {
    let data = bytes(4 * 1024 * 1024, 3);
    let iterations = 20;
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(crc32c(&data));
    }
    let scalar = started.elapsed();
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(crc32c_slicing8(&data));
    }
    let slicing = started.elapsed();
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(crc32c_fast(&data));
    }
    let fast = started.elapsed();
    let mib = (data.len() * iterations) as f64 / (1024.0 * 1024.0);
    eprintln!(
        "CRC throughput: scalar={:.0} MiB/s slicing8={:.0} MiB/s fast={:.0} MiB/s",
        mib / scalar.as_secs_f64(),
        mib / slicing.as_secs_f64(),
        mib / fast.as_secs_f64()
    );
}
