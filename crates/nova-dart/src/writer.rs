//! DART v2 writer — self-contained progressive weight containers.
//!
//! Layout (all integers little-endian):
//!
//! ```text
//! [40-byte header, v1-compatible]        magic, version=2, tile_count,
//!                                        payload_bytes, tile_index_offset/size
//! [payload area]                         per tensor: INT8 base bytes, F32 row
//!                                        scales, then one F16 tile payload each
//! [tile index]                           tile_count × 69 bytes (v1 layout,
//!                                        CRC-32C checksums)
//! [base index]                           tensor_count × 56 bytes
//! [40-byte footer]                       b"DARTBASE", base_index_offset/size,
//!                                        base_payload_bytes, tensor_count
//! ```
//!
//! A v1 reader (`ResidualFileStore::open`) ignores everything after the tile
//! index, so existing files and readers are unaffected. The base section is
//! consumed by [`ResidualFileStore::read_base`](crate::file_store::ResidualFileStore::read_base).
//! This module performs no inference and never allocates a full model image.

use std::io::{Seek, SeekFrom, Write};

use crate::error::DartError;
use crate::representation::ProgressiveWeights;
use crate::tile::TileMetadata;

const MAGIC: u32 = 0x4441_5254; // "DART"
const VERSION: u16 = 2;
const HEADER_SIZE: u64 = 40;
const TILE_INDEX_ENTRY: u64 = 69;
const BASE_INDEX_ENTRY: u64 = 56;
const FOOTER_MAGIC: [u8; 8] = *b"DARTBASE";
const FOOTER_SIZE: u64 = 40;

fn u32_at(buf: &mut [u8], v: u32) {
    buf[..4].copy_from_slice(&v.to_le_bytes());
}
fn u64_at(buf: &mut [u8], v: u64) {
    buf[..8].copy_from_slice(&v.to_le_bytes());
}

#[derive(Debug, Clone)]
struct BaseRecord {
    tensor_id: u64,
    i8_offset: u64,
    i8_len: u64,
    scale_offset: u64,
    scale_len: u64,
    k: u64,
    n: u64,
}

#[derive(Debug, Clone)]
struct TileRecord {
    tile_id: u64,
    tensor_id: u64,
    file_offset: u64,
    payload_len: u64,
    checksum: u32,
    k_start: u64,
    k_end: u64,
    n_start: u64,
    n_end: u64,
}

/// What was written — counters only, never a performance claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DartFileSummary {
    pub tensors: usize,
    pub tiles: usize,
    pub base_bytes: u64,
    pub residual_bytes: u64,
    pub file_bytes: u64,
}

/// Streaming writer: one tensor at a time, so a large model never needs all
/// of its progressive weights in memory simultaneously.
pub struct DartWriter<W: Write + Seek> {
    sink: W,
    cursor: u64,
    base_records: Vec<BaseRecord>,
    tile_records: Vec<TileRecord>,
    base_bytes: u64,
    residual_bytes: u64,
}

impl<W: Write + Seek> DartWriter<W> {
    /// Reserve the header and start the payload area.
    pub fn new(mut sink: W) -> Result<Self, DartError> {
        sink.seek(SeekFrom::Start(0)).map_err(|_| DartError::IoError)?;
        sink.write_all(&[0u8; HEADER_SIZE as usize])
            .map_err(|_| DartError::IoError)?;
        Ok(Self {
            sink,
            cursor: HEADER_SIZE,
            base_records: Vec::new(),
            tile_records: Vec::new(),
            base_bytes: 0,
            residual_bytes: 0,
        })
    }

    /// Write one tensor: INT8 base + F32 row scales + all residual tiles.
    /// Tile metadata must belong to `weights` (same `k`, `n`, residual data).
    pub fn write_tensor(
        &mut self,
        tensor_id: u64,
        weights: &ProgressiveWeights,
        tiles: &[TileMetadata],
    ) -> Result<(), DartError> {
        let i8_offset = self.cursor;
        let i8_bytes: Vec<u8> = weights.base_i8.iter().map(|&b| b as u8).collect();
        self.sink
            .write_all(&i8_bytes)
            .map_err(|_| DartError::IoError)?;
        self.cursor += i8_bytes.len() as u64;

        let scale_offset = self.cursor;
        let mut scale_bytes = Vec::with_capacity(weights.base_scale.len() * 4);
        for &scale in &weights.base_scale {
            scale_bytes.extend_from_slice(&scale.to_le_bytes());
        }
        self.sink
            .write_all(&scale_bytes)
            .map_err(|_| DartError::IoError)?;
        self.cursor += scale_bytes.len() as u64;

        self.base_records.push(BaseRecord {
            tensor_id,
            i8_offset,
            i8_len: i8_bytes.len() as u64,
            scale_offset,
            scale_len: scale_bytes.len() as u64,
            k: weights.k as u64,
            n: weights.n as u64,
        });
        self.base_bytes += (i8_bytes.len() + scale_bytes.len()) as u64;

        let residual = weights
            .residual_f16
            .as_ref()
            .ok_or(DartError::InvalidTileMetadata)?;
        for tile in tiles {
            if tile.k_end > weights.k || tile.n_end > weights.n || tile.precision_bits != 16 {
                return Err(DartError::InvalidTileMetadata);
            }
            let mut payload = Vec::with_capacity(tile.element_count() * 2);
            for row in tile.k_start..tile.k_end {
                let row_start = row * weights.n;
                for col in tile.n_start..tile.n_end {
                    payload.extend_from_slice(&residual[row_start + col].to_le_bytes());
                }
            }
            if payload.len() as u64 != tile.residual_size_bytes as u64 {
                return Err(DartError::InvalidTileMetadata);
            }
            // The v1 reader verifies CRC-32C over the payload bytes — never
            // the FNV value carried in TileMetadata::checksum.
            let checksum = nova_ir::crc32c::crc32c(&payload);
            let file_offset = self.cursor;
            self.sink
                .write_all(&payload)
                .map_err(|_| DartError::IoError)?;
            self.cursor += payload.len() as u64;
            self.residual_bytes += payload.len() as u64;
            self.tile_records.push(TileRecord {
                tile_id: tile.tile_id,
                tensor_id,
                file_offset,
                payload_len: payload.len() as u64,
                checksum,
                k_start: tile.k_start as u64,
                k_end: tile.k_end as u64,
                n_start: tile.n_start as u64,
                n_end: tile.n_end as u64,
            });
        }
        Ok(())
    }

    /// Write tile index, base index, footer, then patch the header.
    pub fn finish(mut self) -> Result<DartFileSummary, DartError> {
        let tile_index_offset = self.cursor;
        let tile_index_size = self
            .tile_records
            .len()
            .checked_mul(TILE_INDEX_ENTRY as usize)
            .ok_or(DartError::DimensionOverflow)? as u64;
        for record in &self.tile_records {
            let mut entry = [0u8; TILE_INDEX_ENTRY as usize];
            u64_at(&mut entry[0..8], record.tile_id);
            u64_at(&mut entry[8..16], record.tensor_id);
            u64_at(&mut entry[16..24], record.file_offset);
            u64_at(&mut entry[24..32], record.payload_len);
            u32_at(&mut entry[32..36], record.checksum);
            u64_at(&mut entry[36..44], record.k_start);
            u64_at(&mut entry[44..52], record.k_end);
            u64_at(&mut entry[52..60], record.n_start);
            u64_at(&mut entry[60..68], record.n_end);
            entry[68] = 16; // precision_bits
            self.sink
                .write_all(&entry)
                .map_err(|_| DartError::IoError)?;
        }
        self.cursor += tile_index_size;

        let base_index_offset = self.cursor;
        let base_index_size = self
            .base_records
            .len()
            .checked_mul(BASE_INDEX_ENTRY as usize)
            .ok_or(DartError::DimensionOverflow)? as u64;
        for record in &self.base_records {
            let mut entry = [0u8; BASE_INDEX_ENTRY as usize];
            u64_at(&mut entry[0..8], record.tensor_id);
            u64_at(&mut entry[8..16], record.i8_offset);
            u64_at(&mut entry[16..24], record.i8_len);
            u64_at(&mut entry[24..32], record.scale_offset);
            u64_at(&mut entry[32..40], record.scale_len);
            u64_at(&mut entry[40..48], record.k);
            u64_at(&mut entry[48..56], record.n);
            self.sink
                .write_all(&entry)
                .map_err(|_| DartError::IoError)?;
        }
        self.cursor += base_index_size;

        let mut footer = [0u8; FOOTER_SIZE as usize];
        footer[..8].copy_from_slice(&FOOTER_MAGIC);
        u64_at(&mut footer[8..16], base_index_offset);
        u64_at(&mut footer[16..24], base_index_size);
        u64_at(&mut footer[24..32], self.base_bytes);
        u64_at(&mut footer[32..40], self.base_records.len() as u64);
        self.sink
            .write_all(&footer)
            .map_err(|_| DartError::IoError)?;
        self.cursor += FOOTER_SIZE;

        self.sink
            .seek(SeekFrom::Start(0))
            .map_err(|_| DartError::IoError)?;
        let mut header = [0u8; HEADER_SIZE as usize];
        u32_at(&mut header[0..4], MAGIC);
        header[4..6].copy_from_slice(&VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&(HEADER_SIZE as u16).to_le_bytes());
        // The v1 reader's `tensor_count` field is actually the tile count.
        u64_at(&mut header[8..16], self.tile_records.len() as u64);
        u64_at(
            &mut header[16..24],
            self.base_bytes + self.residual_bytes,
        );
        u64_at(&mut header[24..32], tile_index_offset);
        u64_at(&mut header[32..40], tile_index_size);
        self.sink
            .write_all(&header)
            .map_err(|_| DartError::IoError)?;
        self.sink
            .seek(SeekFrom::Start(self.cursor))
            .map_err(|_| DartError::IoError)?;

        Ok(DartFileSummary {
            tensors: self.base_records.len(),
            tiles: self.tile_records.len(),
            base_bytes: self.base_bytes,
            residual_bytes: self.residual_bytes,
            file_bytes: self.cursor,
        })
    }
}
