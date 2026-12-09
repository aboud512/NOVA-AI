//! C-3 — Dense Layer Definition for NOVA-DART Pipeline.
//!
//! Defines a single dense layer with its progressive weight representation,
//! residual tiles, and activations. A layer computes:
//!
//! \[ Y = X \cdot W = X \cdot W_{\text{base}} + \sum \text{selected residual tiles} \]
//!
//! where \(W_{\text{base}}\) is the INT8-symmetric base and residual tiles are
//! F16-encoded corrections loaded on demand from disk.

use nova_dart::representation::ProgressiveWeights;
use nova_dart::tile::{build_tile_metadata, TileMetadata};
use nova_dart::error::DartError;

/// Configuration for building a dense layer.
#[derive(Debug, Clone)]
pub struct LayerConfig {
    /// Layer identifier (for logging and accounting).
    pub layer_id: u64,
    /// Reduction dimension K (input features).
    pub k: usize,
    /// Output dimension N (output features).
    pub n: usize,
    /// Tile size in K dimension for residual tiling.
    pub tile_k: usize,
    /// Tile size in N dimension for residual tiling.
    pub tile_n: usize,
    /// Tensor identifier used in tile metadata.
    pub tensor_id: u64,
}

/// A single dense layer with progressive weight representation and residual tiles.
#[derive(Debug, Clone)]
pub struct DenseLayer {
    /// Layer configuration.
    pub config: LayerConfig,
    /// Progressive weight representation (INT8 base + F16 residual).
    pub weights: ProgressiveWeights,
    /// Residual tile metadata for all tiles of this layer.
    pub tiles: Vec<TileMetadata>,
    /// Number of tiles.
    pub tile_count: usize,
}

impl DenseLayer {
    /// Build a dense layer from F32 weights.
    ///
    /// Quantises weights to INT8-symmetric base, computes F16 residuals, and
    /// builds tile metadata for all tiles. The residual file is NOT created
    /// here — it is created by the pipeline controller when writing the
    /// residual file store.
    ///
    /// # Errors
    ///
    /// * [`DartError::DimensionOverflow`] — dimension product overflows.
    /// * [`DartError::BadScale`] — a base scale is invalid.
    /// * [`DartError::BufferTooSmall`] — weights buffer has wrong length.
    pub fn from_f32(
        config: LayerConfig,
        weights: &[f32],
    ) -> Result<Self, DartError> {
        let expected = config.k.checked_mul(config.n).ok_or(DartError::DimensionOverflow)?;
        if weights.len() != expected {
            return Err(DartError::BufferTooSmall);
        }

        // Build progressive weight representation (INT8 base + F16 residual).
        let pw = ProgressiveWeights::from_f32(weights, config.k, config.n)?;

        // Build tile metadata for residual tiling.
        let residual_f16 = pw.residual_f16.as_ref()
            .ok_or(DartError::InvalidResidualValue)?;
        let tiles = build_tile_metadata(
            config.tensor_id,
            config.k,
            config.n,
            config.tile_k,
            config.tile_n,
            &compute_residual_f32(weights, &pw)?,
            residual_f16,
        )?;

        let tile_count = tiles.len();
        Ok(Self {
            config,
            weights: pw,
            tiles,
            tile_count,
        })
    }

    /// Build a base-only dense layer (no residual tiles).
    pub fn base_only(
        config: LayerConfig,
        weights: &[f32],
    ) -> Result<Self, DartError> {
        let expected = config.k.checked_mul(config.n).ok_or(DartError::DimensionOverflow)?;
        if weights.len() != expected {
            return Err(DartError::BufferTooSmall);
        }

        let pw = ProgressiveWeights::base_only(weights, config.k, config.n)?;

        Ok(Self {
            config,
            weights: pw,
            tiles: Vec::new(),
            tile_count: 0,
        })
    }

    /// Total bytes of base storage (INT8 weights + F32 scales).
    pub fn base_bytes(&self) -> usize {
        self.weights.base_bytes()
    }

    /// Total bytes of residual storage (F16 weights), or 0 if none.
    pub fn residual_bytes(&self) -> usize {
        self.weights.residual_bytes()
    }

    /// Total logical storage bytes (base + residual).
    pub fn total_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    /// Number of tiles.
    pub fn num_tiles(&self) -> usize {
        self.tiles.len()
    }
}

/// Compute the F32 residual values W - W_base for tile metadata computation.
fn compute_residual_f32(
    weights: &[f32],
    pw: &ProgressiveWeights,
) -> Result<Vec<f32>, DartError> {
    let expected = pw.k.checked_mul(pw.n).ok_or(DartError::DimensionOverflow)?;
    if weights.len() != expected {
        return Err(DartError::BufferTooSmall);
    }

    let mut residual = vec![0.0f32; expected];
    for r in 0..pw.k {
        let scale = pw.base_scale[r];
        let row_start = r * pw.n;
        for c in 0..pw.n {
            let base_val = pw.base_i8[row_start + c] as f32 * scale;
            residual[row_start + c] = weights[row_start + c] - base_val;
        }
    }

    Ok(residual)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_from_f32_builds() {
        let config = LayerConfig {
            layer_id: 0,
            k: 4,
            n: 4,
            tile_k: 2,
            tile_n: 2,
            tensor_id: 0,
        };
        let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let layer = DenseLayer::from_f32(config, &w).unwrap();
        assert_eq!(layer.config.k, 4);
        assert_eq!(layer.config.n, 4);
        assert_eq!(layer.tile_count, 4); // 2x2 tiling of 4x4 = 4 tiles
        assert!(layer.base_bytes() > 0);
        assert!(layer.residual_bytes() > 0);
    }

    #[test]
    fn layer_base_only_builds() {
        let config = LayerConfig {
            layer_id: 0,
            k: 4,
            n: 4,
            tile_k: 2,
            tile_n: 2,
            tensor_id: 0,
        };
        let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let layer = DenseLayer::base_only(config, &w).unwrap();
        assert_eq!(layer.tile_count, 0);
        assert_eq!(layer.tiles.len(), 0);
        assert!(layer.base_bytes() > 0);
        assert_eq!(layer.residual_bytes(), 0);
    }

    #[test]
    fn layer_byte_accounting() {
        let config = LayerConfig {
            layer_id: 0,
            k: 4,
            n: 4,
            tile_k: 2,
            tile_n: 2,
            tensor_id: 0,
        };
        let w: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let layer = DenseLayer::from_f32(config, &w).unwrap();
        // base: 16 i8 + 4 f32 scales = 16 + 16 = 32 bytes
        assert_eq!(layer.base_bytes(), 16 * 1 + 4 * 4);
        // residual: 16 u16 = 32 bytes
        assert_eq!(layer.residual_bytes(), 16 * 2);
        assert_eq!(layer.total_bytes(), 32 + 32);
    }

    #[test]
    fn layer_dimension_overflow_refused() {
        let config = LayerConfig {
            layer_id: 0,
            k: usize::MAX,
            n: usize::MAX,
            tile_k: 2,
            tile_n: 2,
            tensor_id: 0,
        };
        let w: Vec<f32> = vec![];
        assert!(DenseLayer::from_f32(config, &w).is_err());
    }

    #[test]
    fn layer_wrong_length_refused() {
        let config = LayerConfig {
            layer_id: 0,
            k: 2,
            n: 2,
            tile_k: 1,
            tile_n: 1,
            tensor_id: 0,
        };
        let w: Vec<f32> = vec![1.0, 2.0]; // only 2 elements, need 4
        assert!(DenseLayer::from_f32(config, &w).is_err());
    }
}
