//! C10 — quantization prototype validation (independent of the engine path).

use nova_dart::error::DartError;
use nova_dart::file_store::ResidualFileStore;
use nova_dart::quant_prototype::{
    error_metrics, QuantScheme, QuantizedResidual,
};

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

fn sample(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state % 2001) as f32 - 1000.0) * 1e-6
        })
        .collect()
}

#[test]
fn encode_decode_roundtrip_and_error_budget() {
    for scheme in [QuantScheme::Int8Sym, QuantScheme::Int4Sym] {
        for block in [1usize, 7, 16, 64, 4096] {
            let values = sample(42, 4096);
            let quantized = QuantizedResidual::encode(&values, 64, 64, block, scheme).unwrap();
            let decoded = quantized.decode_scalar().unwrap();
            let metrics = error_metrics(&values, &decoded).unwrap();
            assert!(metrics.max_abs < 1e-3, "{scheme:?} block={block} max={}", metrics.max_abs);
            // INT4 measurably loses cosine on this synthetic set (0.99827 at
            // block=7); keep separate honest thresholds rather than hiding it.
            let cosine_floor = match scheme {
                QuantScheme::Int8Sym => 0.999,
                // Measured 0.9976–0.9979 on the synthetic and real samples.
                QuantScheme::Int4Sym => 0.9974,
            };
            assert!(metrics.cosine > cosine_floor, "{scheme:?} block={block} cosine={}", metrics.cosine);
        }
    }
}

#[test]
fn serialized_size_forensics_per_8192_element_tile() {
    let values = sample(1, 8192); // 64x64 tile
    for (scheme, block, expected) in [
        (QuantScheme::Int8Sym, 4096usize, 8200usize),
        (QuantScheme::Int4Sym, 64usize, 4608usize),
    ] {
        let q = QuantizedResidual::encode(&values, 64, 128, block, scheme).unwrap();
        let blocks = 8192 / block;
        let payload = match scheme {
            QuantScheme::Int8Sym => 8192,
            QuantScheme::Int4Sym => 8192 / 2,
        };
        assert_eq!(q.codes.len(), payload);
        assert_eq!(q.scales.len(), blocks);
        assert_eq!(q.encoded_bytes(), payload + blocks * 4);
        assert_eq!(q.encoded_bytes(), expected);
        println!(
            "SIZE scheme={scheme:?} block={block} raw_bf16=16384 payload={payload} scales={} total={} no_crc_no_header=true",
            blocks * 4,
            q.encoded_bytes()
        );
    }
}

#[test]
fn boundary_values_and_corruption() {
    let values = [0.0f32, -0.0, 1e-12, -1e-12, 0.001, -0.001, f32::MIN_POSITIVE];
    let q = QuantizedResidual::encode(&values, 1, values.len(), 4, QuantScheme::Int8Sym).unwrap();
    let decoded = q.decode_scalar().unwrap();
    assert_eq!(decoded.len(), values.len());
    assert!(decoded.iter().all(|v| v.is_finite()));

    let mut corrupted = q.clone();
    corrupted.codes[0] = 250; // still valid i8, different value
    assert_ne!(corrupted.decode_scalar().unwrap(), decoded);

    let mut bad = q.clone();
    bad.scales.clear();
    assert_eq!(bad.decode_scalar().unwrap_err(), DartError::InvalidTileMetadata);
}

#[test]
fn avx2_decode_matches_scalar_bitwise() {
    let values = sample(123, 4096);
    for scheme in [QuantScheme::Int8Sym, QuantScheme::Int4Sym] {
        let q = QuantizedResidual::encode(&values, 64, 64, 64, scheme).unwrap();
        let scalar = q.decode_scalar().unwrap();
        let auto = q.decode_auto().unwrap();
        for (i, (a, b)) in scalar.iter().zip(auto.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{scheme:?} lane {i}");
        }
    }
}

#[test]
#[ignore = "microbenchmark — run with --ignored --nocapture"]
fn decode_throughput() {
    use std::time::Instant;
    let values = sample(5, 64 * 4096);
    let q = QuantizedResidual::encode(&values, 64, 4096, 64, QuantScheme::Int8Sym).unwrap();
    let iterations = 200;
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(q.decode_scalar().unwrap());
    }
    let scalar = started.elapsed();
    let started = Instant::now();
    for _ in 0..iterations {
        std::hint::black_box(q.decode_auto().unwrap());
    }
    let auto = started.elapsed();
    println!(
        "DECODE scalar={scalar:?} auto={auto:?} bytes={} iterations={iterations}",
        q.encoded_bytes()
    );
}

#[test]
fn concurrent_decoding_is_consistent() {
    let values = sample(7, 4096);
    let q = QuantizedResidual::encode(&values, 64, 64, 64, QuantScheme::Int4Sym).unwrap();
    let expected = q.decode_scalar().unwrap();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let q = q.clone();
            let expected = expected.clone();
            scope.spawn(move || assert_eq!(q.decode_scalar().unwrap(), expected));
        }
    });
}

#[test]
#[ignore = "diagnostic: requires NOVA-1/model.dart"]
fn real_residual_quantization_candidates() {
    let path_buf = nova_model_path("model.dart");
    let path = path_buf.as_path();
    if !path.exists() {
        return;
    }
    let mut store = ResidualFileStore::open(path).expect("dart opens");
    for (label, tensor_id) in [("attn_q", 1u64), ("ffn_gate", 5u64)] {
        let ids: Vec<u64> = store
            .tiles
            .values()
            .filter(|record| record.tensor_id == tensor_id)
            .take(2)
            .map(|record| record.tile_id)
            .collect();
        let mut values = Vec::new();
        for id in ids {
            let tile = store.read_tile(id).unwrap();
            values.extend(tile.iter().map(|bits| f32::from_bits((*bits as u32) << 16)));
        }
        let k = 64usize;
        let n = values.len() / k;
        for (scheme, blocks) in [
            (QuantScheme::Int8Sym, vec![16usize, 64, 256, 4096]),
            (QuantScheme::Int4Sym, vec![16usize, 64, 256]),
        ] {
            for block in blocks {
                let q = QuantizedResidual::encode(&values, k, n, block, scheme).unwrap();
                let decoded = q.decode_scalar().unwrap();
                let metrics = error_metrics(&values, &decoded).unwrap();
                println!(
                    "CANDIDATE type={label} scheme={scheme:?} block={block} bytes={} original_bytes={} max_abs={:.6e} rmse={:.6e} cosine={:.8}",
                    q.encoded_bytes(), values.len() * 2, metrics.max_abs, metrics.rmse, metrics.cosine
                );
            }
        }
    }
}
