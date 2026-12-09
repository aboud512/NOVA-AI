//! C10-A — diagnostic: distribution of stored DART residuals by layer type.
//! Ignored by default; requires the local 4.6 GB model.dart artefact.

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

fn describe(label: &str, values: &[f32]) {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let mean = values.iter().sum::<f32>() / n as f32;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let pct = |p: usize| sorted[(p * (n - 1)) / 100];
    let near_zero = values.iter().filter(|v| v.abs() < 1e-4).count();
    let outliers = values.iter().filter(|v| v.abs() > 4.0 * variance.sqrt()).count();
    println!(
        "TYPE={label} n={n} min={:.6e} max={:.6e} mean={:.6e} std={:.6e} p1={:.6e} p50={:.6e} p99={:.6e} zero_pct={:.2} outlier_pct={:.3}",
        sorted[0], sorted[n - 1], mean, variance.sqrt(),
        pct(1), pct(50), pct(99),
        100.0 * near_zero as f32 / n as f32,
        100.0 * outliers as f32 / n as f32,
    );
}

#[test]
#[ignore = "diagnostic: requires NOVA-1/model.dart"]
fn dart_residual_distribution() {
    let path_buf = nova_model_path("model.dart");
    let path = path_buf.as_path();
    if !path.exists() {
        return;
    }
    let mut store = ResidualFileStore::open(path).expect("dart opens");
    // Converter order: embed=0; per layer q=1,k=2,v=3,o=4,gate=5,up=6,down=7.
    let targets = [
        ("embed", 0u64),
        ("attn_q", 1),
        ("attn_o", 4),
        ("ffn_gate", 5),
        ("ffn_down", 7),
    ];
    for (label, tensor_id) in targets {
        let ids: Vec<u64> = store
            .tiles
            .values()
            .filter(|record| record.tensor_id == tensor_id)
            .take(4)
            .map(|record| record.tile_id)
            .collect();
        let mut values = Vec::new();
        for id in ids {
            let tile = store.read_tile(id).expect("tile reads");
            values.extend(tile.iter().map(|bits| f32::from_bits((*bits as u32) << 16)));
        }
        describe(label, &values);
    }
}
