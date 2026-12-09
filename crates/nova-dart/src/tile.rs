//! C-1 — Residual Tiling for NOVA-DART.
//!
//! Splits residual data into independently loadable tiles with metadata
//! that supports conservative error estimation without reading the full
//! payload.

use crate::error::DartError;

/// Metadata for one residual tile.
#[derive(Debug, Clone, PartialEq)]
pub struct TileMetadata {
    /// Globally unique tile identifier.
    pub tile_id: u64,
    /// Tensor identifier the tile belongs to.
    pub tensor_id: u64,
    /// K range [k_start, k_end) covered by this tile.
    pub k_start: usize,
    pub k_end: usize,
    /// N range [n_start, n_end) covered by this tile.
    pub n_start: usize,
    pub n_end: usize,
    /// Offset into the residual F16 payload buffer.
    pub residual_offset: usize,
    /// Size of this tile's payload in bytes.
    pub residual_size_bytes: usize,
    /// Maximum absolute residual value in this tile (F32, before F16
    /// encoding). Used for conservative error bounds without reading payload.
    pub max_abs_residual: f32,
    /// Encoding error bound: maximum error introduced by F16 encoding of
    /// residuals in this tile.
    pub encoding_error_bound: f32,
    /// FNV-1a 32-bit checksum of the tile's F16 payload.
    pub checksum: u32,
    /// Precision level of the residual encoding (16 = F16).
    pub precision_bits: u8,
}

impl TileMetadata {
    /// Number of K elements in this tile.
    pub fn k_len(&self) -> usize {
        self.k_end - self.k_start
    }

    /// Number of N elements in this tile.
    pub fn n_len(&self) -> usize {
        self.n_end - self.n_start
    }

    /// Number of elements in this tile.
    pub fn element_count(&self) -> usize {
        self.k_len() * self.n_len()
    }
}

/// A tiling plan: how to split a `[k, n]` residual matrix into tiles.
#[derive(Debug, Clone)]
pub struct TilingPlan {
    /// Tile size in K dimension.
    pub tile_k: usize,
    /// Tile size in N dimension.
    pub tile_n: usize,
    /// Total K dimension.
    pub k: usize,
    /// Total N dimension.
    pub n: usize,
}

impl TilingPlan {
    /// Create a tiling plan, handling partial edge tiles correctly.
    pub fn new(tile_k: usize, tile_n: usize, k: usize, n: usize) -> Result<Self, DartError> {
        if tile_k == 0 || tile_n == 0 {
            return Err(DartError::InvalidTileMetadata);
        }
        Ok(Self {
            tile_k,
            tile_n,
            k,
            n,
        })
    }

    /// Number of tiles along K.
    pub fn k_tiles(&self) -> usize {
        if self.k == 0 { 0 } else { (self.k + self.tile_k - 1) / self.tile_k }
    }

    /// Number of tiles along N.
    pub fn n_tiles(&self) -> usize {
        if self.n == 0 { 0 } else { (self.n + self.tile_n - 1) / self.tile_n }
    }

    /// Total number of tiles.
    pub fn total_tiles(&self) -> usize {
        self.k_tiles() * self.n_tiles()
    }

    /// Metadata for the tile at (k_tile, n_tile), with a given tensor_id and
    /// starting tile_id. Returns the metadata and the next tile_id.
    pub fn tile_metadata(
        &self,
        k_tile: usize,
        n_tile: usize,
        tensor_id: u64,
        mut tile_id: u64,
        max_abs_residual: f32,
        encoding_error_bound: f32,
        residual_payload: &[u16],
    ) -> Result<(TileMetadata, u64), DartError> {
        if k_tile >= self.k_tiles() || n_tile >= self.n_tiles() {
            return Err(DartError::InvalidTileMetadata);
        }

        let k_start = k_tile * self.tile_k;
        let k_end = ((k_tile + 1) * self.tile_k).min(self.k);
        let n_start = n_tile * self.tile_n;
        let n_end = ((n_tile + 1) * self.tile_n).min(self.n);

        // Compute the offset into the flat residual payload for this tile.
        // The residual is stored row-major [k, n]; tile (k_tile, n_tile)
        // covers rows k_start..k_end and columns n_start..n_end.
        let row_len = self.n;
        let offset = k_start * row_len + n_start;

        // Compute the size: for a full tile it's k_len * n_len * 2 bytes;
        // edge tiles may have partial rows/columns.
        let k_len = k_end - k_start;
        let n_len = n_end - n_start;
        // Each row of the tile contributes n_len elements; there are k_len
        // such rows, but they are not contiguous in the flat buffer if
        // n_len < row_len. We compute the byte span of the bounding box.
        let residual_size_bytes = k_len * n_len * std::mem::size_of::<u16>();

        // Compute checksum from the actual tile elements (row by row).
        let tile_elements: Vec<u16> = (k_start..k_end)
            .flat_map(|r| {
                let row_start = r * row_len;
                residual_payload[row_start + n_start..row_start + n_end].to_vec()
            })
            .collect();
        let checksum = fnv_hash_u16(&tile_elements);

        let meta = TileMetadata {
            tile_id,
            tensor_id,
            k_start,
            k_end,
            n_start,
            n_end,
            residual_offset: offset * std::mem::size_of::<u16>(),
            residual_size_bytes,
            max_abs_residual,
            encoding_error_bound,
            checksum,
            precision_bits: 16,
        };

        tile_id += 1;
        Ok((meta, tile_id))
    }
}

/// FNV-1a 32-bit hash of a byte slice.
fn fnv_hash_32(data: &[u8]) -> u32 {
    const FNV_OFFSET: u32 = 216_613_626;
    const FNV_PRIME: u32 = 16_777_619;
    let mut h = FNV_OFFSET;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Hash a slice of u16 as bytes (little-endian).
pub fn fnv_hash_u16(data: &[u16]) -> u32 {
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fnv_hash_32(&bytes)
}

/// Build tile metadata for all tiles of a residual matrix, computing
/// per-tile max absolute residual and encoding error bound from the actual
/// F32 residual values.
pub fn build_tile_metadata(
    tensor_id: u64,
    k: usize,
    n: usize,
    tile_k: usize,
    tile_n: usize,
    residual_f32: &[f32], // [k, n] row-major, the true F32 residuals
    residual_f16: &[u16],  // [k, n] row-major, the encoded F16 residuals
) -> Result<Vec<TileMetadata>, DartError> {
    let expected = k.checked_mul(n).ok_or(DartError::DimensionOverflow)?;
    if residual_f32.len() != expected || residual_f16.len() != expected {
        return Err(DartError::BufferTooSmall);
    }

    let plan = TilingPlan::new(tile_k, tile_n, k, n)?;
    let mut metadatas = Vec::with_capacity(plan.total_tiles());
    let mut tile_id: u64 = 0;

    for kt in 0..plan.k_tiles() {
        for nt in 0..plan.n_tiles() {
            let k_start = kt * plan.tile_k;
            let k_end = ((kt + 1) * plan.tile_k).min(k);
            let n_start = nt * plan.tile_n;
            let n_end = ((nt + 1) * plan.tile_n).min(n);

            // Compute max absolute residual and max encoding error in this tile.
            let mut max_abs_res = 0.0f32;
            let mut max_enc_err = 0.0f32;
            for r in k_start..k_end {
                for c in n_start..n_end {
                    let idx = r * n + c;
                    let res_val = residual_f32[idx];
                    let abs_res = res_val.abs();
                    if abs_res > max_abs_res {
                        max_abs_res = abs_res;
                    }
                    // Encoding error: difference between F32 residual and
                    // F16-decoded residual.
                    let decoded = crate::representation::f16_bits_to_f32(residual_f16[idx]);
                    let enc_err = (res_val - decoded).abs();
                    if enc_err > max_enc_err {
                        max_enc_err = enc_err;
                    }
                }
            }

            // Compute checksum of this tile's F16 payload.
            let tile_payload: Vec<u16> = (k_start..k_end)
                .flat_map(|r| {
                    let row_start = r * n;
                    residual_f16[row_start + n_start..row_start + n_end].to_vec()
                })
                .collect();
            let checksum = fnv_hash_u16(&tile_payload);

            let row_len = n;
            let offset = k_start * row_len + n_start;
            let k_len = k_end - k_start;
            let n_len = n_end - n_start;

            metadatas.push(TileMetadata {
                tile_id,
                tensor_id,
                k_start,
                k_end,
                n_start,
                n_end,
                residual_offset: offset * std::mem::size_of::<u16>(),
                residual_size_bytes: k_len * n_len * std::mem::size_of::<u16>(),
                max_abs_residual: max_abs_res,
                encoding_error_bound: max_enc_err,
                checksum,
                precision_bits: 16,
            });
            tile_id += 1;
        }
    }

    Ok(metadatas)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiling_plan_edge_tiles() {
        let plan = TilingPlan::new(3, 3, 10, 10).unwrap();
        assert_eq!(plan.k_tiles(), 4); // 3,3,3,1
        assert_eq!(plan.n_tiles(), 4);
        assert_eq!(plan.total_tiles(), 16);

        // Last tile along K covers rows 9..10.
        let (meta, _) = plan
            .tile_metadata(
                3, 0, 0, 0, 1.0, 0.0, &[0u16; 100],
            )
            .unwrap();
        assert_eq!(meta.k_start, 9);
        assert_eq!(meta.k_end, 10);
        assert_eq!(meta.k_len(), 1);
    }

    #[test]
    fn tiling_plan_zero_dims() {
        let plan = TilingPlan::new(4, 4, 0, 5).unwrap();
        assert_eq!(plan.k_tiles(), 0);
        assert_eq!(plan.total_tiles(), 0);
    }

    #[test]
    fn tile_metadata_builds() {
        let k = 6;
        let n = 6;
        let residual_f32: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.1 - 2.0).collect();
        let residual_f16: Vec<u16> = (0..(k * n))
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let metadatas = build_tile_metadata(0, k, n, 2, 2, &residual_f32, &residual_f16).unwrap();
        assert_eq!(metadatas.len(), 9); // 3x3 tiles of 2x2

        // First tile: k=0..2, n=0..2
        assert_eq!(metadatas[0].k_start, 0);
        assert_eq!(metadatas[0].k_end, 2);
        assert_eq!(metadatas[0].n_start, 0);
        assert_eq!(metadatas[0].n_end, 2);
        assert!(metadatas[0].max_abs_residual > 0.0);
        assert_eq!(metadatas[0].precision_bits, 16);
    }

    #[test]
    fn checksum_changes_on_corruption() {
        let k = 4;
        let n = 4;
        let residual_f32: Vec<f32> = (0..(k * n)).map(|i| (i as f32) * 0.5).collect();
        let residual_f16: Vec<u16> = (0..(k * n))
            .map(|i| crate::representation::f32_to_f16_bits(residual_f32[i]))
            .collect();

        let metadatas = build_tile_metadata(0, k, n, 2, 2, &residual_f32, &residual_f16).unwrap();
        let orig_checksum = metadatas[0].checksum;

        // Corrupt one F16 value and recompute.
        let mut corrupted = residual_f16.clone();
        corrupted[0] = 0xDEAD;
        let metadatas2 = build_tile_metadata(0, k, n, 2, 2, &residual_f32, &corrupted).unwrap();
        assert_ne!(orig_checksum, metadatas2[0].checksum);
    }

    #[test]
    fn wrong_length_refused() {
        let residual_f32 = vec![1.0f32; 16];
        let residual_f16 = vec![0u16; 8];
        assert!(build_tile_metadata(0, 4, 4, 2, 2, &residual_f32, &residual_f16).is_err());
    }
}
