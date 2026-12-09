//! DART-C12 — full-coverage numerical validation of the v2Experiment INT8
//! residual path against the BF16 `.dart` reference.
//!
//! Ignored by default: streams the real 1.6 GiB experimental file and 3.1 GiB
//! BF16 tile data, so it is only run explicitly for evidence collection.
//!
//! Usage:
//!   cargo test -p nova-dart --features dart-int8-experimental \
//!     --test c12_full_accuracy -- --ignored --nocapture

#![cfg(feature = "dart-int8-experimental")]

mod common;

use std::collections::BTreeMap;
use std::io::Write;

use nova_dart::experimental_format::ExperimentalResidualIndex;
use nova_dart::file_store::ResidualFileStore;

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

#[derive(Default, Clone, Copy)]
struct Acc {
    tiles: u64,
    elements: u64,
    max_abs: f32,
    sum_abs: f64,
    sum_sq: f64,
    over_1e_3: u64,
    over_1e_4: u64,
    over_1e_5: u64,
    nan_inf: u64,
    max_rel: f32,
}

impl Acc {
    fn add(&mut self, decoded: &[f32], original: &[f32]) {
        self.tiles += 1;
        self.elements += decoded.len() as u64;
        for (a, b) in decoded.iter().zip(original.iter()) {
            let err = (a - b).abs();
            if err.is_nan() || err.is_infinite() {
                self.nan_inf += 1;
                continue;
            }
            self.max_abs = self.max_abs.max(err);
            self.sum_abs += err as f64;
            self.sum_sq += (err as f64) * (err as f64);
            if err > 1e-3 { self.over_1e_3 += 1; }
            if err > 1e-4 { self.over_1e_4 += 1; }
            if err > 1e-5 { self.over_1e_5 += 1; }
            let denom = b.abs().max(1e-12);
            self.max_rel = self.max_rel.max(err / denom);
        }
    }

    fn json(&self) -> String {
        let mae = if self.elements > 0 { self.sum_abs / self.elements as f64 } else { 0.0 };
        let rmse = if self.elements > 0 { (self.sum_sq / self.elements as f64).sqrt() } else { 0.0 };
        format!(
            "{{\"tiles\":{},\"elements\":{},\"max_abs\":{:e},\"mae\":{:e},\"rmse\":{:e},\"over_1e_3\":{},\"over_1e_4\":{},\"over_1e_5\":{},\"nan_inf\":{},\"max_rel\":{:e}}}",
            self.tiles, self.elements, self.max_abs, mae, rmse,
            self.over_1e_3, self.over_1e_4, self.over_1e_5, self.nan_inf, self.max_rel
        )
    }
}

#[test]
#[ignore = "full real-model accuracy evidence: streams 4.7 GiB of real tiles"]
fn c12_full_tile_accuracy_vs_bf16() {
    let exp_buf = nova_model_path("model_int8exp.bin");
    let bf16_buf = nova_model_path("model.dart");
    let exp_path = exp_buf.as_path();
    let bf16_path = bf16_buf.as_path();
    assert!(exp_path.exists(), "missing experimental file");
    assert!(bf16_path.exists(), "missing BF16 file");

    let mut exp = ExperimentalResidualIndex::open(exp_path).expect("open experimental");
    let mut bf16 = ResidualFileStore::open(bf16_path).expect("open BF16 store");
    let exp_tiles = exp.tile_count();
    let bf16_tiles = bf16.tiles.len();
    println!("C12 exp_tiles={exp_tiles} bf16_tiles={bf16_tiles}");
    assert_eq!(exp_tiles, bf16_tiles, "tile count mismatch");

    let mut overall = Acc::default();
    let mut per_tensor: BTreeMap<u64, Acc> = BTreeMap::new();
    let mut checked = 0u64;
    let mut worst: Vec<(u64, f32)> = Vec::new();

    // Iterate every tile id present in the authoritative BF16 index.
    let ids: Vec<u64> = bf16.tiles.keys().copied().collect();
    for tile_id in ids {
        let (tensor_id, expected_len) = {
            let record = bf16.tiles.get(&tile_id).unwrap();
            (record.tensor_id, record.k_len() * record.n_len())
        };
        let bf16_raw = bf16.read_tile(tile_id).expect("BF16 tile read");
        assert_eq!(bf16_raw.len(), expected_len);
        let original: Vec<f32> = bf16_raw
            .iter()
            .map(|bits| f32::from_bits((*bits as u32) << 16))
            .collect();
        let decoded = exp.read_tile_decoded(tile_id).expect("INT8 tile decode");
        assert_eq!(decoded.len(), original.len(), "tile {tile_id} length mismatch");

        let mut local = Acc::default();
        local.add(&decoded, &original);
        overall.add(&decoded, &original);
        per_tensor.entry(tensor_id).or_default().add(&decoded, &original);
        if local.max_abs > 0.0 {
            worst.push((tile_id, local.max_abs));
        }
        checked += 1;
        if checked % 25_000 == 0 {
            println!("C12 progress tiles={checked}/{bf16_tiles} max_abs={:.3e}", overall.max_abs);
        }
    }

    worst.sort_by(|a, b| b.1.total_cmp(&a.1));
    worst.truncate(20);

    let mae = overall.sum_abs / overall.elements as f64;
    let rmse = (overall.sum_sq / overall.elements as f64).sqrt();
    println!(
        "C12 RESULT checked={checked} max_abs={:.4e} mae={:.4e} rmse={:.4e} over1e-3={} over1e-4={} over1e-5={} nan_inf={}",
        overall.max_abs, mae, rmse, overall.over_1e_3, overall.over_1e_4, overall.over_1e_5, overall.nan_inf
    );

    // Write machine-readable evidence.
    let out = std::env::var("C12_ACCURACY_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| common::evidence_file("C12", "accuracy_full.json"));
    let mut f = std::fs::File::create(&out).expect("create evidence");
    writeln!(f, "{{").unwrap();
    writeln!(f, "  \"source_exp\": \"{}\",", exp_path.display()).unwrap();
    writeln!(f, "  \"source_bf16\": \"{}\",", bf16_path.display()).unwrap();
    writeln!(f, "  \"tiles_checked\": {},", checked).unwrap();
    writeln!(f, "  \"overall\": {},", overall.json()).unwrap();
    writeln!(f, "  \"per_tensor\": {{").unwrap();
    for (i, (tid, acc)) in per_tensor.iter().enumerate() {
        let comma = if i + 1 < per_tensor.len() { "," } else { "" };
        writeln!(f, "    \"{}\": {}{}", tid, acc.json(), comma).unwrap();
    }
    writeln!(f, "  }},").unwrap();
    writeln!(f, "  \"worst_tiles\": [").unwrap();
    for (i, (tid, err)) in worst.iter().enumerate() {
        let comma = if i + 1 < worst.len() { "," } else { "" };
        writeln!(f, "    {{\"tile_id\":{},\"max_abs\":{:e}}}{}", tid, err, comma).unwrap();
    }
    writeln!(f, "  ]").unwrap();
    writeln!(f, "}}").unwrap();
    println!("C12 evidence written to {}", out.display());

    assert_eq!(checked, bf16_tiles as u64, "not all tiles checked");
    assert_eq!(overall.nan_inf, 0, "unexpected NaN/Inf");
    // Threshold chosen from C11 verified bounds (<1.18e-5 on samples), not
    // relaxed to force a pass. Full coverage must stay below 1e-3.
    assert!(overall.max_abs < 1e-3, "max_abs too large: {}", overall.max_abs);
}
