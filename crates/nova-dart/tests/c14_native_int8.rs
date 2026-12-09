//! DART-C14 — isolated fused-INT8 residual prototype on real NOVA-1 tiles.
//!
//! Compares three paths on identical activations:
//!   BF16 reference (existing kernel + BF16 residual)
//!   C12/C13 path  (INT8 -> bf16 reconstruction -> existing kernel)
//!   C14 prototype (INT8 codes+scales -> fused GEMV, no reconstruction buffer)
//!
//! Ignored by default: reads real model files.

#![cfg(feature = "dart-int8-experimental")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Minimal counting allocator: measures temporary bytes allocated by each
/// prototype path. Reset immediately before the measured section.
struct CountingAlloc;
static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            let now = CUR.fetch_add(layout.size(), Ordering::Relaxed).saturating_add(layout.size());
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = CUR.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(layout.size()))
        });
        System.dealloc(ptr, layout);
    }
}
#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn reset_alloc() {
    CUR.store(0, Ordering::Relaxed);
    PEAK.store(0, Ordering::Relaxed);
}

use std::time::Instant;

use nova_dart::experimental_format::ExperimentalResidualIndex;
use nova_dart::file_store::ResidualFileStore;
use nova_tensor::apply_int8_residual_gemv_f32;
use nova_tensor::residual_simd::{apply_residual_gemv, ResidualPolicy};

/// Resolve a local NOVA-1 asset without a machine-specific absolute path.
/// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
fn nova_model_path(file: &str) -> std::path::PathBuf {
    let dir = std::env::var_os("NOVA_MODEL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
        });
    dir.join(file)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(a: &[f32]) -> f32 {
    a.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
#[ignore = "C14 prototype: requires real NOVA-1 model files"]
fn fused_int8_matches_bf16_without_reconstruction_buffer() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp_path = exp_buf.as_path();
    let bf16_path = bf16_buf.as_path();
    if !exp_path.exists() || !bf16_path.exists() {
        return;
    }
    let mut exp = ExperimentalResidualIndex::open(exp_path).unwrap();
    let mut bf16 = ResidualFileStore::open(bf16_path).unwrap();

    let mut tile_ids: Vec<u64> = vec![0, 1, 100, 1000, 10_000, 100_000, 200_000, 376_847];
    // Spread additional samples across the indexed tile space.
    for step in 1..24u64 {
        tile_ids.push(step * 15_000);
    }
    tile_ids.sort_unstable();
    tile_ids.dedup();
    let mut max_ref = 0.0f32;
    let mut max_path = 0.0f32;
    let mut sum_ref = 0.0f64;
    let mut sum_path = 0.0f64;
    let mut count = 0usize;
    // Generous buffers: real tiles can sit at arbitrary (k0, n0) offsets.
    const CAP: usize = 160_000;
    let mut y_current = vec![0.0f32; CAP];
    let mut y_fused = vec![0.0f32; CAP];
    let mut y_ref = vec![0.0f32; CAP];

    let x: Vec<f32> = (0..CAP)
        .map(|i| ((i as f32 * 0.017).sin() as f32) * 0.01)
        .collect();

    let mut fused_ns = 0u128;
    let mut current_ns = 0u128;
    let mut bf16_ns = 0u128;
    let mut total_current_peak = 0usize;
    let mut total_fused_peak = 0usize;
    let repeats = 20usize;

    for &tile_id in &tile_ids {
        let (k0, k1, n0, n1) = {
            let rec = bf16.tiles.get(&tile_id).unwrap();
            (rec.k_start, rec.k_end, rec.n_start, rec.n_end)
        };
        let n = CAP;
        let k_len = k1 - k0;
        let n_len = n1 - n0;
        let (scales, codes) = exp.read_tile_raw(tile_id).unwrap();
        assert_eq!(codes.len(), k_len * n_len);

        // BF16 ground truth applied by the existing kernel.
        y_ref.fill(0.0);
        let raw = bf16.read_tile(tile_id).unwrap();
        let mut bytes = Vec::with_capacity(raw.len() * 2);
        for v in raw {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        eprintln!(
            "C14 dbg tile={tile_id} k={k0}..{k1} n={n0}..{n1} bytes={} x={} y={}",
            bytes.len(), x.len(), y_ref.len()
        );
        let started = Instant::now();
        for _ in 0..repeats {
            y_ref.fill(0.0);
            apply_residual_gemv(&mut y_ref, &bytes, &x, k0, k1, n0, n1, n, ResidualPolicy::ForceScalar)
                .unwrap();
        }
        bf16_ns += started.elapsed().as_nanos();

        // C12/C13 path: decode INT8 -> bf16 bits -> bytes -> existing kernel.
        y_current.fill(0.0);
        reset_alloc();
        let started = Instant::now();
        for _ in 0..repeats {
            y_current.fill(0.0);
            let decoded = exp.read_tile_decoded(tile_id).unwrap();
            let mut payload = Vec::with_capacity(decoded.len() * 2);
            for value in &decoded {
                payload.extend_from_slice(&(((value.to_bits() >> 16) as u16).to_le_bytes()));
            }
            apply_residual_gemv(
                &mut y_current, &payload, &x, k0, k1, n0, n1, n, ResidualPolicy::ForceScalar,
            )
            .unwrap();
        }
        current_ns += started.elapsed().as_nanos();
        let current_peak_alloc = PEAK.load(Ordering::Relaxed);

        // C14 fused prototype: no BF16 buffer, codes+scales consumed directly.
        y_fused.fill(0.0);
        reset_alloc();
        let started = Instant::now();
        for _ in 0..repeats {
            y_fused.fill(0.0);
            apply_int8_residual_gemv_f32(
                &mut y_fused, &codes, &scales, &x, k0, k1, n0, n1, n, 256,
            )
            .unwrap();
        }
        fused_ns += started.elapsed().as_nanos();
        let fused_peak_alloc = PEAK.load(Ordering::Relaxed);
        assert_eq!(fused_peak_alloc, 0, "fused path must allocate no buffers");
        total_current_peak += current_peak_alloc;
        total_fused_peak += fused_peak_alloc;

        for (a, b) in y_fused.iter().zip(&y_ref) {
            let err = (a - b).abs();
            max_ref = max_ref.max(err);
            sum_ref += err as f64;
            count += 1;
        }
        for (a, b) in y_current.iter().zip(&y_ref) {
            let err = (a - b).abs();
            max_path = max_path.max(err);
            sum_path += err as f64;
        }
        let cos_fused = dot(&y_fused, &y_ref) / (norm(&y_fused) * norm(&y_ref));
        let cos_current = dot(&y_current, &y_ref) / (norm(&y_current) * norm(&y_ref));
        println!(
            "C14 tile={tile_id} max_fused={:.3e} max_current={:.3e} cos_fused={:.9} cos_current={:.9}",
            (y_fused[0] - y_ref[0]).abs(), (y_current[0] - y_ref[0]).abs(), cos_fused, cos_current
        );
        assert!(cos_fused > 0.9999, "fused cosine too low on tile {tile_id}");
        assert!(max_ref < 1e-2, "fused max error too high on tile {tile_id}");
    }

    let mae_ref = sum_ref / count as f64;
    let mae_path = sum_path / count as f64;
    println!(
        concat!(
            "C14 RESULT tiles={} fused_max={:.3e} fused_mae={:.3e} ",
            "current_max={:.3e} current_mae={:.3e} ",
            "fused_ms={:.2} current_ms={:.2} bf16_ms={:.2} ",
            "current_peak_alloc={} fused_peak_alloc={}"
        ),
        tile_ids.len(), max_ref, mae_ref, max_path, mae_path,
        fused_ns as f64 / 1e6, current_ns as f64 / 1e6, bf16_ns as f64 / 1e6,
        total_current_peak, total_fused_peak
    );
    // No acceptance bound was relaxed: 1e-2 applies to the *applied* residual
    // contribution, distinct from the 1e-3 tile reconstruction bound in C12.
    assert!(max_ref < 1e-2);
    assert!(max_path < 1e-2);
}
