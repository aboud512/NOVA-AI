//! Diagnostic footprint of the real NOVA-1 DART container. Skips cleanly if
//! the local model artefact is absent. No production behaviour is changed.

use std::fs;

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

#[test]
#[ignore = "diagnostic: requires the local 4.6 GB model.dart artefact"]
fn real_dart_container_footprint() {
    let path_buf = nova_model_path("model.dart");
    let path = path_buf.as_path();
    if !path.exists() {
        eprintln!("model.dart absent — footprint skipped");
        return;
    }
    let store = ResidualFileStore::open(path).expect("dart opens");
    let tiles = store.tile_count();
    eprintln!("tiles_per_store={tiles}");
    eprintln!("index_logical_bytes={}", tiles * 69);
    eprintln!("index_btree_estimated_bytes={}", tiles * 154);

    // Base index sits after the tile index; parse it directly from the file.
    let bytes = fs::read(path).expect("dart reads");
    let footer = &bytes[bytes.len() - 40..];
    assert_eq!(&footer[..8], b"DARTBASE");
    let base_index_offset = u64::from_le_bytes(footer[8..16].try_into().unwrap()) as usize;
    let count = u64::from_le_bytes(footer[32..40].try_into().unwrap()) as usize;
    let mut all = 0u64;
    let mut attn = 0u64;
    for id in 0..count {
        let at = base_index_offset + id * 56;
        let tensor_id = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let i8_len = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap());
        let scale_len = u64::from_le_bytes(bytes[at + 32..at + 40].try_into().unwrap());
        let total = i8_len + scale_len;
        all += total;
        // Converter order: id 0 = embed; then 7 matrices per layer:
        // q, k, v, o, gate, up, down.
        let family = if tensor_id == 0 { 99 } else { (tensor_id - 1) % 7 };
        if family <= 3 {
            attn += total;
        }
    }
    eprintln!("base_total_bytes={all}");
    eprintln!("base_bytes_for_112_attn_matrices={attn}");
}
