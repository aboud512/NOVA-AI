//! Diagnostic-only layout measurement for the DART memory forensics report.
//! Does not change any production behaviour.

use std::collections::BTreeMap;

use nova_dart::file_store::ResidualTileRecord;
use nova_dart::tile::TileMetadata;

#[test]
fn dart_struct_sizes_and_btree_overhead() {
    eprintln!("size_of::<ResidualTileRecord> = {}", std::mem::size_of::<ResidualTileRecord>());
    eprintln!("size_of::<TileMetadata> = {}", std::mem::size_of::<TileMetadata>());
    eprintln!(
        "size_of::<(u64, ResidualTileRecord)> = {}",
        std::mem::size_of::<(u64, ResidualTileRecord)>()
    );

    let before = nova_core::procfs::vmrss_bytes().unwrap_or(0);
    let mut map: BTreeMap<u64, ResidualTileRecord> = BTreeMap::new();
    for id in 0..100_000u64 {
        map.insert(
            id,
            ResidualTileRecord {
                tile_id: id,
                tensor_id: 0,
                k_start: 0,
                k_end: 16,
                n_start: 0,
                n_end: 16,
                file_offset: 0,
                payload_len: 512,
                checksum: 0,
                precision_bits: 16,
            },
        );
    }
    std::hint::black_box(&map);
    let after = nova_core::procfs::vmrss_bytes().unwrap_or(0);
    let per_entry = (after.saturating_sub(before)) / 100_000;
    eprintln!("RSS for 100000 BTreeMap entries: {} bytes", after.saturating_sub(before));
    eprintln!("approx RSS per BTreeMap tile entry: {per_entry} bytes");
    assert_eq!(map.len(), 100_000);
}
