//! C11 — DART v2Experiment: self-describing INT8 block-scaled residual file.
//!
//! This format is EXPERIMENTAL and feature-gated (`dart-int8-experimental`).
//! The default BF16 `.dart` format and its reader are unchanged. No silent
//! fallback between the two formats is ever attempted.
//!
//! All integers are little-endian; no Rust struct memory layout is serialized.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::DartError;
use crate::quant_prototype::{QuantScheme, QuantizedResidual};

pub const EXPERIMENTAL_MAGIC: [u8; 8] = *b"DARTEXP1";
pub const EXPERIMENTAL_VERSION: u16 = 1;
pub const QUANT_INT8: u8 = 1;
pub const SCALE_F32_LE: u8 = 1;
pub const CHECKSUM_CRC32C: u8 = 1;
pub const HEADER_SIZE: usize = 64;
pub const TILE_RECORD_SIZE: usize = 64;

fn put_u32(buf: &mut [u8], value: u32) {
    buf[..4].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(buf: &mut [u8], value: u64) {
    buf[..8].copy_from_slice(&value.to_le_bytes());
}

/// One tile to serialize: geometry plus the true F32 residual values.
#[derive(Debug, Clone)]
pub struct ExperimentalTile {
    pub tensor_id: u64,
    pub tile_id: u64,
    pub k_start: usize,
    pub k_end: usize,
    pub n_start: usize,
    pub n_end: usize,
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExperimentalTileView {
    pub tile_id: u64,
    pub tensor_id: u64,
    pub k_start: usize,
    pub k_end: usize,
    pub n_start: usize,
    pub n_end: usize,
    pub payload_len: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ExperimentalSummary {
    pub tiles: usize,
    pub payload_bytes: u64,
    pub scale_bytes: u64,
    pub index_bytes: u64,
    pub file_bytes: u64,
}

/// A parsed v2Experiment file with one shared, bounded read cursor.
#[derive(Debug)]
pub struct ExperimentalResidualIndex {
    file: fs::File,
    block_size: usize,
    tile_rows: usize,
    tile_cols: usize,
    records: BTreeMap<u64, ExperimentalTileRecord>,
    /// Optional bounded sequential read window (bytes). 0 = direct reads,
    /// which is the C12 default and remains unchanged.
    readahead_cap: usize,
    window: Vec<u8>,
    window_offset: u64,
    file_len: u64,
}

/// Number of tile reads served from the bounded window vs refilling it.
static READAHEAD_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static READAHEAD_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Opt-in readahead diagnostics for C13.
pub fn readahead_outcomes() -> (u64, u64) {
    (
        READAHEAD_HITS.load(std::sync::atomic::Ordering::Relaxed),
        READAHEAD_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Reset the readahead counters (for paired measurements).
pub fn readahead_reset() {
    READAHEAD_HITS.store(0, std::sync::atomic::Ordering::Relaxed);
    READAHEAD_MISSES.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Debug, Clone)]
struct ExperimentalTileRecord {
    tile_id: u64,
    tensor_id: u64,
    k_start: usize,
    k_end: usize,
    n_start: usize,
    n_end: usize,
    block_count: usize,
    payload_offset: u64,
    payload_len: u64,
    scale_offset: u64,
    crc: u32,
}

/// Write a deterministic v2Experiment file from residual values.
pub fn write_experimental(
    path: &Path,
    block_size: usize,
    tile_rows: usize,
    tile_cols: usize,
    tiles: &[ExperimentalTile],
) -> Result<ExperimentalSummary, DartError> {
    if block_size == 0 || tile_rows == 0 || tile_cols == 0 {
        return Err(DartError::InvalidTileMetadata);
    }
    let mut file = fs::File::create(path).map_err(|_| DartError::IoError)?;
    file.write_all(&[0u8; HEADER_SIZE]).map_err(|_| DartError::IoError)?;
    let mut cursor = HEADER_SIZE as u64;
    let mut summary = ExperimentalSummary::default();
    let mut records = Vec::new();

    for tile in tiles {
        let expected = (tile.k_end - tile.k_start) * (tile.n_end - tile.n_start);
        if tile.values.len() != expected {
            return Err(DartError::BufferTooSmall);
        }
        let quantized = QuantizedResidual::encode(
            &tile.values,
            tile.k_end - tile.k_start,
            tile.n_end - tile.n_start,
            block_size,
            QuantScheme::Int8Sym,
        )?;
        let scale_offset = cursor;
        for scale in &quantized.scales {
            file.write_all(&scale.to_le_bytes())
                .map_err(|_| DartError::IoError)?;
        }
        cursor += (quantized.scales.len() * 4) as u64;
        let payload_offset = cursor;
        file.write_all(&quantized.codes)
            .map_err(|_| DartError::IoError)?;
        cursor += quantized.codes.len() as u64;

        let mut checked = Vec::with_capacity(quantized.scales.len() * 4 + quantized.codes.len());
        for scale in &quantized.scales {
            checked.extend_from_slice(&scale.to_le_bytes());
        }
        checked.extend_from_slice(&quantized.codes);
        let crc = nova_ir::crc32c::crc32c(&checked);
        records.push(ExperimentalTileRecord {
            tile_id: tile.tile_id,
            tensor_id: tile.tensor_id,
            k_start: tile.k_start,
            k_end: tile.k_end,
            n_start: tile.n_start,
            n_end: tile.n_end,
            block_count: quantized.scales.len(),
            payload_offset,
            payload_len: quantized.codes.len() as u64,
            scale_offset,
            crc,
        });
        summary.payload_bytes += quantized.codes.len() as u64;
        summary.scale_bytes += (quantized.scales.len() * 4) as u64;
        summary.tiles += 1;
    }

    let _index_offset = cursor;
    let mut index = Vec::with_capacity(records.len() * TILE_RECORD_SIZE);
    for record in &records {
        let mut entry = [0u8; TILE_RECORD_SIZE];
        put_u64(&mut entry[0..8], record.tensor_id);
        // tile_id is the BTreeMap key in the reader; stored in k/n ranges here.
        put_u64(&mut entry[8..16], record.tile_id);
        put_u32(&mut entry[60..64], record.k_start as u32);
        put_u32(&mut entry[16..20], record.k_end as u32);
        put_u32(&mut entry[20..24], record.n_start as u32);
        put_u32(&mut entry[24..28], record.n_end as u32);
        put_u32(&mut entry[28..32], record.block_count as u32);
        put_u64(&mut entry[32..40], record.payload_offset);
        put_u64(&mut entry[40..48], record.payload_len);
        put_u64(&mut entry[48..56], record.scale_offset);
        put_u32(&mut entry[56..60], record.crc);
        // 60..64 already carries k_start (see above), not zero padding.
        index.extend_from_slice(&entry);
    }
    file.write_all(&index).map_err(|_| DartError::IoError)?;
    cursor += index.len() as u64;
    let index_crc = nova_ir::crc32c::crc32c(&index);
    summary.index_bytes = index.len() as u64;
    summary.file_bytes = cursor;

    let mut header = [0u8; HEADER_SIZE];
    header[..8].copy_from_slice(&EXPERIMENTAL_MAGIC);
    header[8..10].copy_from_slice(&EXPERIMENTAL_VERSION.to_le_bytes());
    header[10] = QUANT_INT8;
    put_u32(&mut header[11..15], block_size as u32);
    put_u32(&mut header[15..19], tile_rows as u32);
    put_u32(&mut header[19..23], tile_cols as u32);
    put_u64(&mut header[23..31], (tile_rows * tile_cols) as u64);
    header[31] = SCALE_F32_LE;
    put_u64(&mut header[32..40], index.len() as u64);
    put_u64(&mut header[40..48], summary.payload_bytes + summary.scale_bytes);
    header[48] = CHECKSUM_CRC32C;
    put_u32(&mut header[49..53], index_crc);
    // Header CRC covers bytes 0..60; stored in 60..64.
    let header_crc = nova_ir::crc32c::crc32c(&header[..60]);
    put_u32(&mut header[60..64], header_crc);

    file.seek(SeekFrom::Start(0)).map_err(|_| DartError::IoError)?;
    file.write_all(&header).map_err(|_| DartError::IoError)?;
    file.seek(SeekFrom::Start(cursor))
        .map_err(|_| DartError::IoError)?;
    Ok(summary)
}

impl ExperimentalResidualIndex {
    /// Open and fully validate a v2Experiment container.
    pub fn open(path: &Path) -> Result<Self, DartError> {
        let mut file = fs::File::open(path).map_err(|_| DartError::InvalidTileMetadata)?;
        let mut header = [0u8; HEADER_SIZE];
        file.read_exact(&mut header)
            .map_err(|_| DartError::InvalidTileMetadata)?;
        if header[..8] != EXPERIMENTAL_MAGIC {
            return Err(DartError::InvalidTileMetadata);
        }
        let version = u16::from_le_bytes([header[8], header[9]]);
        if version != EXPERIMENTAL_VERSION {
            return Err(DartError::InvalidTileMetadata);
        }
        if header[10] != QUANT_INT8 || header[31] != SCALE_F32_LE || header[48] != CHECKSUM_CRC32C {
            return Err(DartError::InvalidTileMetadata);
        }
        let expected_header_crc = nova_ir::crc32c::crc32c(&header[..60]);
        if u32::from_le_bytes(header[60..64].try_into().unwrap()) != expected_header_crc {
            return Err(DartError::ChecksumMismatch);
        }
        let block_size = u32::from_le_bytes(header[11..15].try_into().unwrap()) as usize;
        let tile_rows = u32::from_le_bytes(header[15..19].try_into().unwrap()) as usize;
        let tile_cols = u32::from_le_bytes(header[19..23].try_into().unwrap()) as usize;
        let index_len = u64::from_le_bytes(header[32..40].try_into().unwrap());
        if index_len % TILE_RECORD_SIZE as u64 != 0 {
            return Err(DartError::InvalidTileMetadata);
        }
        let payload_total = u64::from_le_bytes(header[40..48].try_into().unwrap());
        let index_offset = HEADER_SIZE as u64 + payload_total;
        file.seek(SeekFrom::Start(index_offset))
            .map_err(|_| DartError::InvalidTileMetadata)?;
        let mut index = vec![0u8; index_len as usize];
        file.read_exact(&mut index)
            .map_err(|_| DartError::InvalidTileMetadata)?;
        if nova_ir::crc32c::crc32c(&index)
            != u32::from_le_bytes(header[49..53].try_into().unwrap())
        {
            return Err(DartError::ChecksumMismatch);
        }
        let mut records = BTreeMap::new();
        for entry in index.chunks_exact(TILE_RECORD_SIZE) {
            let tile_id = u64::from_le_bytes(entry[8..16].try_into().unwrap());
            let record = ExperimentalTileRecord {
                tile_id,
                tensor_id: u64::from_le_bytes(entry[0..8].try_into().unwrap()),
                k_start: u32::from_le_bytes(entry[60..64].try_into().unwrap()) as usize,
                k_end: u32::from_le_bytes(entry[16..20].try_into().unwrap()) as usize,
                n_start: u32::from_le_bytes(entry[20..24].try_into().unwrap()) as usize,
                n_end: u32::from_le_bytes(entry[24..28].try_into().unwrap()) as usize,
                block_count: u32::from_le_bytes(entry[28..32].try_into().unwrap()) as usize,
                payload_offset: u64::from_le_bytes(entry[32..40].try_into().unwrap()),
                payload_len: u64::from_le_bytes(entry[40..48].try_into().unwrap()),
                scale_offset: u64::from_le_bytes(entry[48..56].try_into().unwrap()),
                crc: u32::from_le_bytes(entry[56..60].try_into().unwrap()),
            };
            records.insert(tile_id, record);
        }
        let file_len = file
            .seek(SeekFrom::End(0))
            .map_err(|_| DartError::InvalidTileMetadata)?;
        // C13: opt-in bounded readahead. Env is read once at open; the default
        // (unset / 0) keeps the exact C12 direct-read behaviour.
        let readahead_cap = nova_core::env::var("NOVA_INT8_READAHEAD_KIB")
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0)
            .saturating_mul(1024);
        Ok(Self {
            file,
            block_size,
            tile_rows,
            tile_cols,
            records,
            readahead_cap,
            window: Vec::new(),
            window_offset: 0,
            file_len,
        })
    }

    pub fn tile_count(&self) -> usize {
        self.records.len()
    }

    pub fn tile_tensor_id(&self, tile_id: u64) -> Option<u64> {
        self.records.get(&tile_id).map(|record| record.tensor_id)
    }

    /// Logical tile geometry for one tensor (no payload bytes copied).
    pub fn tiles_for(&self, tensor_id: u64) -> Vec<ExperimentalTileView> {
        self.records
            .values()
            .filter(|record| record.tensor_id == tensor_id)
            .map(|record| ExperimentalTileView {
                tile_id: record.tile_id,
                tensor_id: record.tensor_id,
                k_start: record.k_start,
                k_end: record.k_end,
                n_start: record.n_start,
                n_end: record.n_end,
                payload_len: record.payload_len,
            })
            .collect()
    }

    /// Read one tile's raw (scales, codes) with CRC verification, without
    /// materialising a dequantised F32 tile. Used by the C14 fused prototype.
    #[cfg(feature = "dart-int8-experimental")]
    pub fn read_tile_raw(&mut self, tile_id: u64) -> Result<(Vec<f32>, Vec<u8>), DartError> {
        let (scale_offset, scale_bytes, payload_len, crc) = {
            let record = self
                .records
                .get(&tile_id)
                .ok_or(DartError::InvalidTileMetadata)?;
            (
                record.scale_offset,
                record.block_count * 4,
                record.payload_len as usize,
                record.crc,
            )
        };
        let total = scale_bytes + payload_len;
        let checked = if self.readahead_cap == 0 {
            self.file
                .seek(SeekFrom::Start(scale_offset))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let mut bytes = vec![0u8; total];
            self.file
                .read_exact(&mut bytes)
                .map_err(|_| DartError::InvalidTileMetadata)?;
            bytes
        } else {
            // Reuse the same bounded-window logic as read_tile_decoded via a
            // private helper; here we keep it simple by fetching directly.
            self.file
                .seek(SeekFrom::Start(scale_offset))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let mut bytes = vec![0u8; total];
            self.file
                .read_exact(&mut bytes)
                .map_err(|_| DartError::InvalidTileMetadata)?;
            READAHEAD_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            bytes
        };
        if nova_ir::crc32c::crc32c(&checked) != crc {
            return Err(DartError::ChecksumMismatch);
        }
        let (scales_bytes, codes) = checked.split_at(scale_bytes);
        let scales = scales_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((scales, codes.to_vec()))
    }

    /// Decode one tile to F32, verifying its independent scale+payload CRC.
    pub fn read_tile_decoded(&mut self, tile_id: u64) -> Result<Vec<f32>, DartError> {
        let record = self
            .records
            .get(&tile_id)
            .ok_or(DartError::InvalidTileMetadata)?;
        let (scale_offset, block_count, payload_len, crc, _k, _n) = (
            record.scale_offset,
            record.block_count,
            record.payload_len as usize,
            record.crc,
            record.k_end - record.k_start,
            record.n_end - record.n_start,
        );
        let scale_bytes = block_count * 4;
        let total = scale_bytes + payload_len;

        // C13: opt-in bounded readahead. The window covers scales || payload
        // contiguously; CRC still covers the exact same bytes as before.
        let checked = if self.readahead_cap == 0 {
            self.file
                .seek(SeekFrom::Start(scale_offset))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let mut bytes = vec![0u8; total];
            self.file
                .read_exact(&mut bytes)
                .map_err(|_| DartError::InvalidTileMetadata)?;
            bytes
        } else {
            let end = scale_offset.saturating_add(total as u64);
            let window_end = self.window_offset.saturating_add(self.window.len() as u64);
            if scale_offset >= self.window_offset && end <= window_end {
                READAHEAD_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let start = (scale_offset - self.window_offset) as usize;
                self.window[start..start + total].to_vec()
            } else {
                READAHEAD_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let available = self.file_len.saturating_sub(scale_offset);
                let cap = (self.readahead_cap as u64).min(available);
                if cap < total as u64 {
                    return Err(DartError::InvalidTileMetadata);
                }
                self.file
                    .seek(SeekFrom::Start(scale_offset))
                    .map_err(|_| DartError::InvalidTileMetadata)?;
                self.window.resize(cap as usize, 0);
                self.file
                    .read_exact(&mut self.window)
                    .map_err(|_| DartError::InvalidTileMetadata)?;
                self.window_offset = scale_offset;
                self.window[..total].to_vec()
            }
        };
        if nova_ir::crc32c::crc32c(&checked) != crc {
            return Err(DartError::ChecksumMismatch);
        }
        let (scales, codes) = checked.split_at(scale_bytes);
        let scale_values: Vec<f32> = scales
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let codes = codes.to_vec();
        let quantized = QuantizedResidual {
            scheme: QuantScheme::Int8Sym,
            block: self.block_size,
            k: record.k_end - record.k_start,
            n: record.n_end - record.n_start,
            codes,
            scales: scale_values,
        };
        // Edge tiles may be smaller than tile_rows × tile_cols.
        if quantized.k == 0
            || quantized.n == 0
            || quantized.k > self.tile_rows
            || quantized.n > self.tile_cols
            || quantized.codes.len() != quantized.k * quantized.n
        {
            if nova_core::env::var("NOVA_DART_DEBUG").is_some() {
                eprintln!(
                    "[EXP] tile={tile_id} k={} n={} codes={} rows={} cols={}",
                    quantized.k, quantized.n, quantized.codes.len(), self.tile_rows, self.tile_cols
                );
            }
            return Err(DartError::InvalidTileMetadata);
        }
        if nova_core::env::var("NOVA_INT8_FORCE_SCALAR").is_some() {
            quantized.decode_scalar()
        } else {
            quantized.decode_auto()
        }
    }
}
