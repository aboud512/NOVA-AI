//! C-2 — File-Backed Residual Store for NOVA-DART.
//!
//! Manages residual tiles on disk, readable independently via
//! [`StreamingTensorReader`](crate::nova_mem::streaming::StreamingTensorReader).
//! Uses a synthetic binary file format separate from the NVM model format.
//!
//! # File format
//!
//! ```text
//! +---------------------+  <-- offset 0
//! | File Header         |  magic(4) + version(2) + header_size(2)
//! |                     |  tensor_count(8) + residual_bytes(8)
//! |                     |  index_offset(8) + index_size(8)
//! +---------------------+
//! | Tile Index          |  per tile: tile_id(8) + tensor_id(8)
//! |                     |  offset(8) + length(8) + checksum(4)
//! |                     |  k_start(8) + k_end(8) + n_start(8) + n_end(8)
//! +---------------------+  <-- index_offset
//! | Tile Payloads       |  F16 residual bytes, one tile per entry
//! +---------------------+
//! ```
//!
//! # Design
//!
//! * **Independent tile reads:** each tile can be read at its own offset
//!   without reading surrounding tiles.
//! * **Bounded memory:** uses [`StreamingTensorReader`] for chunked,
//!   CRC-verified reads (64 KiB chunks).
//! * **Checksum verification:** every tile payload carries an FNV-1a-32
//!   checksum stored in the index; verified on read.
//! * **No NVM format changes:** this is a separate synthetic file format
//!   used only by NOVA-DART.

use std::collections::BTreeMap;
use std::io::SeekFrom;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

fn cached_crc_policy() -> u8 {
    static POLICY: OnceLock<u8> = OnceLock::new();
    *POLICY.get_or_init(|| match nova_core::env::var("NOVA_CRC_POLICY").as_deref() {
        Some("scalar") => 1,
        Some("slicing8") => 2,
        _ => 0,
    })
}
use std::time::Instant;

use crate::error::DartError;
use crate::tile::TileMetadata;
use nova_budget::{MemoryBudget, MemoryCategory, MemoryReservation};
use nova_core::fs::File as NovaCoreFile;
use nova_tensor::crc32c_hw::{crc32c_fast, crc32c_with_policy, CrcPolicy};

/// Diagnostic counters for C3 performance forensics. Always-on atomics are
/// cheap; they are never used to change behaviour or results.
static IO_BYTES: AtomicU64 = AtomicU64::new(0);
static IO_OPS: AtomicU64 = AtomicU64::new(0);
static IO_READ_NS: AtomicU64 = AtomicU64::new(0);
static IO_CRC_NS: AtomicU64 = AtomicU64::new(0);
static WINDOW_REFILLS: AtomicU64 = AtomicU64::new(0);
static WINDOW_BYTES: AtomicU64 = AtomicU64::new(0);

/// Number of residual tiles decoded from a v2Experiment INT8 source.
/// Zero on the BF16 default path; an opt-in diagnostic proving which path ran.
#[cfg(feature = "dart-int8-experimental")]
static INT8_TILE_READS: AtomicU64 = AtomicU64::new(0);

/// See [`INT8_TILE_READS`].
#[cfg(feature = "dart-int8-experimental")]
pub fn int8_tile_reads() -> u64 {
    INT8_TILE_READS.load(Ordering::Relaxed)
}

/// Reset the INT8 diagnostic counter (for paired BF16/INT8 measurements).
#[cfg(feature = "dart-int8-experimental")]
pub fn int8_tile_reads_reset() {
    INT8_TILE_READS.store(0, Ordering::Relaxed);
}

/// 4 MiB bounded sequential window: ~512 tiles per file read instead of one
/// seek+read per 8 KiB tile. Bounded, so RSS cannot grow with model size.
const READAHEAD_BYTES: u64 = 4 * 1024 * 1024;

/// Snapshot of real file-backed tile I/O since the last reset.
#[derive(Debug, Clone, Copy, Default)]
pub struct DartIoSnapshot {
    pub bytes: u64,
    pub read_ops: u64,
    pub read_ns: u64,
    pub crc_ns: u64,
    pub window_refills: u64,
    pub window_bytes: u64,
}

pub fn dart_io_snapshot() -> DartIoSnapshot {
    DartIoSnapshot {
        bytes: IO_BYTES.load(Ordering::Relaxed),
        read_ops: IO_OPS.load(Ordering::Relaxed),
        read_ns: IO_READ_NS.load(Ordering::Relaxed),
        crc_ns: IO_CRC_NS.load(Ordering::Relaxed),
        window_refills: WINDOW_REFILLS.load(Ordering::Relaxed),
        window_bytes: WINDOW_BYTES.load(Ordering::Relaxed),
    }
}

pub fn dart_io_reset() {
    IO_BYTES.store(0, Ordering::Relaxed);
    IO_OPS.store(0, Ordering::Relaxed);
    IO_READ_NS.store(0, Ordering::Relaxed);
    IO_CRC_NS.store(0, Ordering::Relaxed);
    WINDOW_REFILLS.store(0, Ordering::Relaxed);
    WINDOW_BYTES.store(0, Ordering::Relaxed);
}

/// Magic number for NOVA-DART residual files.
const DART_FILE_MAGIC: u32 = 0x44415254; // "DART"

/// File format version.
const DART_FILE_VERSION: u16 = 1;

/// Size of the fixed file header in bytes.
const FILE_HEADER_SIZE: u64 = 40; // magic(4) + version(2) + header_size(2) + tensor_count(8) + residual_bytes(8) + index_offset(8) + index_size(8)

/// v2 base-section footer, written after the v1-compatible tile index.
const BASE_FOOTER_MAGIC: [u8; 8] = *b"DARTBASE";
const BASE_FOOTER_SIZE: u64 = 40; // magic(8) + base_index_offset(8) + size(8) + bytes(8) + count(8)
const BASE_INDEX_ENTRY: u64 = 56; // tensor_id, i8_off, i8_len, scale_off, scale_len, k, n (8 each)

/// Per-tile index entry in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidualTileRecord {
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
    /// Byte offset of this tile's payload in the file.
    pub file_offset: u64,
    /// Length of this tile's payload in bytes.
    pub payload_len: u64,
    /// FNV-1a-32 checksum of the tile's F16 payload.
    pub checksum: u32,
    /// Precision level of the residual encoding (16 = F16).
    pub precision_bits: u8,
}

impl ResidualTileRecord {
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

/// Header of a NOVA-DART residual file.
#[derive(Debug, Clone)]
pub struct ResidualFileHeader {
    pub version: u16,
    pub tensor_count: u64,
    pub residual_bytes: u64,
    pub index_offset: u64,
    pub index_size: u64,
}

/// One file cursor plus one bounded sequential read-ahead window.
#[derive(Debug)]
struct FileCursor {
    file: NovaCoreFile,
    file_len: u64,
    window: Vec<u8>,
    window_start: u64,
    window_valid: bool,
    /// Charge for the bounded read-ahead window (file lifetime). Held for
    /// its Drop; never read.
    #[allow(dead_code)]
    window_reservation: Option<MemoryReservation>,
}

#[derive(Debug)]
struct SharedResidualIndexInner {
    path: PathBuf,
    header: ResidualFileHeader,
    /// The single authoritative tile index for this `.dart` file.
    tiles: BTreeMap<u64, ResidualTileRecord>,
    /// Small logical partition: tensor_id → its tile ids. No record copies.
    by_tensor: BTreeMap<u64, Vec<u64>>,
    /// One seek cursor and window, protected for concurrent readers.
    file: Mutex<FileCursor>,
    /// Optional shared memory budget for this file's buffers.
    budget: Option<MemoryBudget>,
}

/// A parsed `.dart` index shared by every tensor of one loaded model.
///
/// Before this type existed, `load_dart` opened the file once per tensor and
/// each store kept a complete copy of the tile index. One `SharedResidualIndex`
/// keeps exactly one copy and hands out lightweight per-tensor projections.
#[derive(Debug, Clone)]
pub struct SharedResidualIndex {
    inner: Arc<SharedResidualIndexInner>,
}

impl SharedResidualIndex {
    /// Parse a `.dart` container exactly once.
    pub fn open(path: &std::path::Path) -> Result<Self, DartError> {
        Self::open_with_budget(path, None)
    }

    /// As [`Self::open`], charging this file's read window to an existing
    /// shared memory budget. No budget is created here.
    pub fn open_with_budget(
        path: &std::path::Path,
        budget: Option<MemoryBudget>,
    ) -> Result<Self, DartError> {
        let base = ResidualFileStore::open(path)?;
        let mut by_tensor: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for (&tile_id, record) in &base.tiles {
            by_tensor
                .entry(record.tensor_id)
                .or_insert_with(Vec::new)
                .push(tile_id);
        }
        let file_len = base.file.len().map_err(|_| DartError::InvalidTileMetadata)?;
        // The window is allocated once with READAHEAD_BYTES capacity and
        // reused for the whole file lifetime: charge it once, before the
        // allocation, when a budget is attached.
        let window_reservation = match &budget {
            Some(budget) => Some(
                budget
                    .try_reserve(MemoryCategory::TensorStaging, READAHEAD_BYTES)
                    .map_err(|_| DartError::MemoryBudgetExceeded)?,
            ),
            None => None,
        };
        Ok(Self {
            inner: Arc::new(SharedResidualIndexInner {
                path: path.to_path_buf(),
                header: base.header.clone(),
                tiles: base.tiles,
                by_tensor,
                file: Mutex::new(FileCursor {
                    file: base.file,
                    file_len,
                    window: Vec::with_capacity(READAHEAD_BYTES as usize),
                    window_start: 0,
                    window_valid: false,
                    window_reservation,
                }),
                budget,
            }),
        })
    }

    /// Number of tensor partitions present in the shared index.
    pub fn tensor_partition_count(&self) -> usize {
        self.inner.by_tensor.len()
    }

    /// Number of tile records held (one copy for the whole model).
    pub fn tile_count(&self) -> usize {
        self.inner.tiles.len()
    }

    /// Two stores built from this index compare equal by allocation identity.
    pub fn same_index(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Per-tensor projection: only this tensor's tile records, never the
    /// complete index. Values are cloned records (72 B each), not the map.
    pub fn tiles_for(&self, tensor_id: u64) -> Vec<ResidualTileRecord> {
        self.inner
            .by_tensor
            .get(&tensor_id)
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| self.inner.tiles.get(id).cloned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Build a lightweight store view over the shared index.
    pub fn store_for(&self, tensor_id: u64) -> Result<ResidualFileStore, DartError> {
        let file = nova_core::fs::open(&self.inner.path)
            .map_err(|_| DartError::InvalidTileMetadata)?;
        Ok(ResidualFileStore {
            file,
            header: self.inner.header.clone(),
            tiles: self
                .inner
                .by_tensor
                .get(&tensor_id)
                .map(|ids| {
                    ids.iter()
                        .filter_map(|id| self.inner.tiles.get(id).map(|r| (*id, r.clone())))
                        .collect()
                })
                .unwrap_or_default(),
            bytes_read: 0,
            read_ops: 0,
            shared: Some(Arc::clone(&self.inner)),
            #[cfg(feature = "dart-int8-experimental")]
            int8_source: None,
        })
    }

}

impl SharedResidualIndexInner {
    fn record(&self, tile_id: u64) -> Option<&ResidualTileRecord> {
        self.tiles.get(&tile_id)
    }

    fn read_payload(&self, record: &ResidualTileRecord) -> Result<Vec<u16>, DartError> {
        let mut cursor = self.file.lock().map_err(|_| DartError::IoError)?;
        let len = record.payload_len;
        let end = record
            .file_offset
            .checked_add(len)
            .ok_or(DartError::DimensionOverflow)?;
        if end > cursor.file_len {
            return Err(DartError::InvalidTileMetadata);
        }

        let covered = cursor.window_valid
            && record.file_offset >= cursor.window_start
            && end <= cursor.window_start + cursor.window.len() as u64;
        if !covered {
            // One bounded sequential read up to READAHEAD_BYTES. Tiles are
            // physically ordered on disk (C4-A: 0 inversions), so consecutive
            // GEMM tile accesses hit this window.
            let read_len = READAHEAD_BYTES.min(cursor.file_len - record.file_offset);
            let mut window = std::mem::take(&mut cursor.window);
            window.clear();
            window.resize(read_len as usize, 0);
            let started = Instant::now();
            cursor
                .file
                .seek(SeekFrom::Start(record.file_offset))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            cursor
                .file
                .read_exact(&mut window)
                .map_err(|_| DartError::InvalidTileMetadata)?;
            cursor.window = window;
            IO_READ_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            IO_BYTES.fetch_add(read_len, Ordering::Relaxed);
            IO_OPS.fetch_add(1, Ordering::Relaxed);
            WINDOW_REFILLS.fetch_add(1, Ordering::Relaxed);
            WINDOW_BYTES.fetch_add(read_len, Ordering::Relaxed);
            cursor.window_start = record.file_offset;
            cursor.window_valid = true;
        }

        let offset = (record.file_offset - cursor.window_start) as usize;
        let size = len as usize;
        let bytes = cursor
            .window
            .get(offset..offset + size)
            .ok_or(DartError::InvalidTileMetadata)?;
        let crc_started = Instant::now();
        // Diagnostic override for C6 benchmarks; default stays hardware-fast.
        let computed = match cached_crc_policy() {
            1 => crc32c_with_policy(bytes, CrcPolicy::ForceScalar)
                .map(|(c, _)| c)
                .unwrap_or_else(|_| crc32c_fast(bytes)),
            2 => crc32c_with_policy(bytes, CrcPolicy::ForceSlicing8)
                .map(|(c, _)| c)
                .unwrap_or_else(|_| crc32c_fast(bytes)),
            _ => crc32c_fast(bytes),
        };
        IO_CRC_NS.fetch_add(crc_started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if computed != record.checksum {
            return Err(DartError::ChecksumMismatch);
        }
        Ok(bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect())
    }
}

/// Shared by the legacy store and the shared-index store so both paths
/// perform byte-for-byte identical reads and CRC checks.
fn read_tile_payload(
    file: &mut NovaCoreFile,
    record: &ResidualTileRecord,
) -> Result<Vec<u16>, DartError> {
    let expected_elements = record.element_count();
    let expected_bytes = expected_elements
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or(DartError::DimensionOverflow)? as u64;
    if record.payload_len != expected_bytes {
        return Err(DartError::InvalidTileMetadata);
    }
    let read_started = Instant::now();
    file.seek(SeekFrom::Start(record.file_offset))
        .map_err(|_| DartError::InvalidTileMetadata)?;
    let mut payload_bytes = vec![0u8; expected_bytes as usize];
    file.read_exact(&mut payload_bytes)
        .map_err(|_| DartError::InvalidTileMetadata)?;
    IO_READ_NS.fetch_add(read_started.elapsed().as_nanos() as u64, Ordering::Relaxed);

    let crc_started = Instant::now();
    let computed_crc = nova_ir::crc32c::crc32c(&payload_bytes);
    IO_CRC_NS.fetch_add(crc_started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    IO_BYTES.fetch_add(record.payload_len, Ordering::Relaxed);
    IO_OPS.fetch_add(1, Ordering::Relaxed);
    if computed_crc != record.checksum {
        return Err(DartError::ChecksumMismatch);
    }
    let mut payload = Vec::with_capacity(expected_elements);
    for chunk in payload_bytes.chunks_exact(2) {
        payload.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    if payload.len() != expected_elements {
        return Err(DartError::BufferTooSmall);
    }
    Ok(payload)
}

/// The file-backed residual store.
///
/// Opens a residual file and provides [`read_tile`](Self::read_tile) to
/// read individual tiles on demand with CRC verification.
///
/// Does not load all tiles into RAM at once; each read is bounded by
/// [`StreamingTensorReader`](crate::nova_mem::streaming::StreamingTensorReader).
pub struct ResidualFileStore {
    /// Open file handle for reading tile payloads.
    pub file: NovaCoreFile,
    /// Parsed file header.
    pub header: ResidualFileHeader,
    /// Tile index, keyed by tile_id.
    pub tiles: BTreeMap<u64, ResidualTileRecord>,
    /// Total bytes actually read from the file (logical I/O accounting).
    pub bytes_read: u64,
    /// Number of tile read operations.
    pub read_ops: u64,
    /// When set, the authoritative index and seek cursor are shared with
    /// every other store from the same `.dart` file.
    shared: Option<Arc<SharedResidualIndexInner>>,
    /// Optional v2Experiment INT8 residual source. When present, `read_tile`
    /// decodes the residual from this container (CRC verified by the reader)
    /// instead of from the BF16 `.dart` payload. `None` is the BF16 default.
    #[cfg(feature = "dart-int8-experimental")]
    pub int8_source: Option<
        Arc<Mutex<crate::experimental_format::ExperimentalResidualIndex>>,
    >,
}

impl ResidualFileStore {
    /// Open a residual file and parse its header and tile index.
    ///
    /// # Errors
    ///
    /// * [`DartError::InvalidTileMetadata`] — file is malformed or truncated.
    pub fn open(path: &std::path::Path) -> Result<Self, DartError> {
        let mut file = nova_core::fs::open(path)
            .map_err(|_e| DartError::InvalidTileMetadata)?;

        // Read the fixed header.
        let mut header_buf = [0u8; FILE_HEADER_SIZE as usize];
        file.read_exact(&mut header_buf)
            .map_err(|_e| DartError::InvalidTileMetadata)?;

        let magic = u32::from_le_bytes([header_buf[0], header_buf[1], header_buf[2], header_buf[3]]);
        if magic != DART_FILE_MAGIC {
            return Err(DartError::InvalidTileMetadata);
        }
        let version = u16::from_le_bytes([header_buf[4], header_buf[5]]);
        // v2 keeps the v1 header, payload and tile index byte-for-byte and
        // appends a base section after the index. Old readers simply ignore it.
        if version != DART_FILE_VERSION && version != 2 {
            return Err(DartError::InvalidTileMetadata);
        }
        let _header_size = u16::from_le_bytes([header_buf[6], header_buf[7]]);
        let tensor_count = u64::from_le_bytes([
            header_buf[8], header_buf[9], header_buf[10], header_buf[11],
            header_buf[12], header_buf[13], header_buf[14], header_buf[15],
        ]);
        let residual_bytes = u64::from_le_bytes([
            header_buf[16], header_buf[17], header_buf[18], header_buf[19],
            header_buf[20], header_buf[21], header_buf[22], header_buf[23],
        ]);
        let index_offset = u64::from_le_bytes([
            header_buf[24], header_buf[25], header_buf[26], header_buf[27],
            header_buf[28], header_buf[29], header_buf[30], header_buf[31],
        ]);

        // Read the tile index.
        let index_size = tensor_count
            .checked_mul(69)
            .ok_or(DartError::DimensionOverflow)?; // 8*8 + 4 + 1 = 69 bytes per index entry

        file.seek(SeekFrom::Start(index_offset))
            .map_err(|_e| DartError::InvalidTileMetadata)?;
        let mut index_buf = vec![0u8; index_size as usize];
        file.read_exact(&mut index_buf)
            .map_err(|_e| DartError::InvalidTileMetadata)?;

        let mut tiles = BTreeMap::new();
        let mut idx = 0usize;
        for _ in 0..tensor_count {
            let tile_id = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]);
            idx += 8;
            let tensor_id = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]);
            idx += 8;
            let file_offset = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]);
            idx += 8;
            let payload_len = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]);
            idx += 8;
            let checksum = u32::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
            ]);
            idx += 4;
            let k_start = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]) as usize;
            idx += 8;
            let k_end = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]) as usize;
            idx += 8;
            let n_start = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]) as usize;
            idx += 8;
            let n_end = u64::from_le_bytes([
                index_buf[idx], index_buf[idx + 1], index_buf[idx + 2], index_buf[idx + 3],
                index_buf[idx + 4], index_buf[idx + 5], index_buf[idx + 6], index_buf[idx + 7],
            ]) as usize;
            idx += 8;
            let _precision_bits = index_buf[idx];
            idx += 1;

            tiles.insert(
                tile_id,
                ResidualTileRecord {
                    tile_id,
                    tensor_id,
                    k_start,
                    k_end,
                    n_start,
                    n_end,
                    file_offset,
                    payload_len,
                    checksum,
                    precision_bits: 16,
                },
            );
        }

        Ok(Self {
            file,
            header: ResidualFileHeader {
                version,
                tensor_count,
                residual_bytes,
                index_offset,
                index_size,
            },
            tiles,
            bytes_read: 0,
            read_ops: 0,
            shared: None,
            #[cfg(feature = "dart-int8-experimental")]
            int8_source: None,
        })
    }

    /// Whether two stores came from the same shared index allocation.
    pub fn same_index(&self, other: &Self) -> bool {
        match (&self.shared, &other.shared) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => std::ptr::eq(self, other),
            _ => false,
        }
    }

    /// Attach a v2Experiment INT8 residual source to this store. When set,
    /// `read_tile` decodes residuals from the experimental container (whose
    /// reader verifies CRC) instead of from the BF16 `.dart` payload. The
    /// BF16 default path is untouched when this is `None`.
    #[cfg(feature = "dart-int8-experimental")]
    pub fn attach_int8_source(
        &mut self,
        source: Arc<Mutex<crate::experimental_format::ExperimentalResidualIndex>>,
    ) {
        self.int8_source = Some(source);
    }

    /// Read one tile's F16 payload from the file, verifying its checksum.
    ///
    /// Uses [`StreamingTensorReader`] for bounded, chunked reads.
    /// Does not read any bytes outside this tile's payload range.
    ///
    /// When an INT8 source is attached, the payload is reconstructed from the
    /// v2Experiment block-scaled residual (CRC verified by that reader) and
    /// re-encoded as the binary16-style bit patterns the DART kernel consumes.
    ///
    /// # Errors
    ///
    /// * [`DartError::InvalidTileMetadata`] — tile_id not found in index.
    /// * [`DartError::ChecksumMismatch`] — payload checksum mismatch.
    /// * [`DartError::BufferTooSmall`] — unexpected payload length.
    pub fn read_tile(&mut self, tile_id: u64) -> Result<Vec<u16>, DartError> {
        #[cfg(feature = "dart-int8-experimental")]
        if let Some(source) = self.int8_source.as_ref() {
            let mut guard = source
                .lock()
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let decoded = guard.read_tile_decoded(tile_id)?;
            // Geometry must match the authoritative BF16 tile index; otherwise
            // the residual would be applied to the wrong matrix region.
            let expected = self
                .tiles
                .get(&tile_id)
                .map(|record| record.k_len() * record.n_len())
                .ok_or(DartError::InvalidTileMetadata)?;
            if decoded.len() != expected {
                return Err(DartError::BufferTooSmall);
            }
            let payload: Vec<u16> = decoded
                .iter()
                .map(|value| (value.to_bits() >> 16) as u16)
                .collect();
            // Logical I/O accounting: the bytes consumed from the experimental
            // container for this tile (scale + code payload).
            let logical = payload.len() as u64 * 2;
            self.bytes_read = self.bytes_read.saturating_add(logical);
            self.read_ops = self.read_ops.saturating_add(1);
            // Feed the same global diagnostic counters the BF16 path uses so
            // DART-PERF reports comparable logical I/O for both paths.
            IO_BYTES.fetch_add(logical, Ordering::Relaxed);
            IO_OPS.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "dart-int8-experimental")]
            INT8_TILE_READS.fetch_add(1, Ordering::Relaxed);
            return Ok(payload);
        }

        // Both branches call the same reader and verifier: byte-for-byte
        // identical to the pre-sharing implementation.
        let (payload, bytes) = match self.shared.as_ref() {
            Some(shared) => {
                let record = shared
                    .record(tile_id)
                    .ok_or(DartError::InvalidTileMetadata)?;
                let bytes = record.payload_len;
                (shared.read_payload(record)?, bytes)
            }
            None => {
                let record = self
                    .tiles
                    .get(&tile_id)
                    .ok_or(DartError::InvalidTileMetadata)?;
                let bytes = record.payload_len;
                (read_tile_payload(&mut self.file, record)?, bytes)
            }
        };

        self.bytes_read = self.bytes_read.saturating_add(bytes);
        self.read_ops = self.read_ops.saturating_add(1);

        Ok(payload)
    }

    /// Read a tensor's INT8 base and per-row scales from a v2 container.
    ///
    /// v1 files have no base section and are refused with
    /// [`DartError::InvalidTileMetadata`]. The tile index is unchanged, so
    /// v1 readers can still open v2 files and read their residual tiles.
    pub fn read_base(&mut self, tensor_id: u64) -> Result<(Vec<i8>, Vec<f32>), DartError> {
        let file_len = self
            .file
            .seek(SeekFrom::End(0))
            .map_err(|_| DartError::InvalidTileMetadata)?;
        if file_len < BASE_FOOTER_SIZE {
            return Err(DartError::InvalidTileMetadata);
        }
        self.file
            .seek(SeekFrom::End(-(BASE_FOOTER_SIZE as i64)))
            .map_err(|_| DartError::InvalidTileMetadata)?;
        let mut footer = [0u8; BASE_FOOTER_SIZE as usize];
        self.file
            .read_exact(&mut footer)
            .map_err(|_| DartError::InvalidTileMetadata)?;
        if footer[..8] != BASE_FOOTER_MAGIC {
            return Err(DartError::InvalidTileMetadata);
        }
        let index_offset = u64::from_le_bytes(footer[8..16].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
        let index_size = u64::from_le_bytes(footer[16..24].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
        let count = u64::from_le_bytes(footer[32..40].try_into().map_err(|_| DartError::InvalidTileMetadata)?);

        self.file
            .seek(SeekFrom::Start(index_offset))
            .map_err(|_| DartError::InvalidTileMetadata)?;
        // P1-02-W2R: the temporary index buffer is charged for its short
        // lifetime when a shared budget is attached; it is released on return.
        let _index_reservation =
            match self.shared.as_ref().and_then(|shared| shared.budget.as_ref()) {
                Some(budget) => Some(
                    budget
                        .try_reserve(MemoryCategory::TensorStaging, index_size)
                        .map_err(|_| DartError::MemoryBudgetExceeded)?,
                ),
                None => None,
            };
        let mut index = vec![0u8; index_size as usize];
        self.file
            .read_exact(&mut index)
            .map_err(|_| DartError::InvalidTileMetadata)?;

        for i in 0..count as usize {
            let at = i
                .checked_mul(BASE_INDEX_ENTRY as usize)
                .ok_or(DartError::DimensionOverflow)?;
            if at + BASE_INDEX_ENTRY as usize > index.len() {
                return Err(DartError::InvalidTileMetadata);
            }
            let id = u64::from_le_bytes(index[at..at + 8].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
            if id != tensor_id {
                continue;
            }
            let i8_off = u64::from_le_bytes(index[at + 8..at + 16].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
            let i8_len = u64::from_le_bytes(index[at + 16..at + 24].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
            let scale_off = u64::from_le_bytes(index[at + 24..at + 32].try_into().map_err(|_| DartError::InvalidTileMetadata)?);
            let scale_len = u64::from_le_bytes(index[at + 32..at + 40].try_into().map_err(|_| DartError::InvalidTileMetadata)?);

            self.file
                .seek(SeekFrom::Start(i8_off))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let mut raw = vec![0u8; i8_len as usize];
            self.file
                .read_exact(&mut raw)
                .map_err(|_| DartError::InvalidTileMetadata)?;
            self.file
                .seek(SeekFrom::Start(scale_off))
                .map_err(|_| DartError::InvalidTileMetadata)?;
            let mut scale_bytes = vec![0u8; scale_len as usize];
            self.file
                .read_exact(&mut scale_bytes)
                .map_err(|_| DartError::InvalidTileMetadata)?;

            let base_i8 = raw.into_iter().map(|b| b as i8).collect();
            let base_scale = scale_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            return Ok((base_i8, base_scale));
        }
        Err(DartError::InvalidTileMetadata)
    }

    /// Convert a [`TileMetadata`] to a [`ResidualTileRecord`].
    pub fn record_from_metadata(
        tile_id: u64,
        meta: &TileMetadata,
        file_offset: u64,
    ) -> ResidualTileRecord {
        ResidualTileRecord {
            tile_id,
            tensor_id: meta.tensor_id,
            k_start: meta.k_start,
            k_end: meta.k_end,
            n_start: meta.n_start,
            n_end: meta.n_end,
            file_offset,
            payload_len: meta.residual_size_bytes as u64,
            checksum: meta.checksum,
            precision_bits: meta.precision_bits,
        }
    }

    /// Number of indexed tiles.
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Total bytes read from the file so far.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Number of tile read operations performed.
    pub fn read_ops(&self) -> u64 {
        self.read_ops
    }
}
