//! C4-A diagnostic: physical order of residual tiles on disk.
//! Ignored by default because it needs the local 4.6 GB artefact.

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
#[ignore = "diagnostic: requires NOVA-1/model.dart"]
fn dart_tile_physical_order() {
    let path_buf = nova_model_path("model.dart");
    let path = path_buf.as_path();
    if !path.exists() {
        return;
    }
    let store = ResidualFileStore::open(path).expect("dart opens");
    let mut records: Vec<_> = store.tiles.values().collect();
    records.sort_by_key(|r| r.tile_id);
    let mut inversions = 0usize;
    let mut gaps = 0u64;
    let mut prev_end: Option<u64> = None;
    for record in &records {
        if let Some(end) = prev_end {
            if record.file_offset < end {
                inversions += 1;
            } else {
                gaps += record.file_offset - end;
            }
        }
        prev_end = Some(record.file_offset + record.payload_len);
    }
    eprintln!("tiles={}", records.len());
    eprintln!("order_inversions={inversions}");
    eprintln!("inter_tile_gap_bytes={gaps}");
    eprintln!("avg_payload_bytes={}", records.iter().map(|r| r.payload_len).sum::<u64>() / records.len() as u64);
}
