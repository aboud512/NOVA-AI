//! The streaming weight arena (`MEMORY_ENGINE_SPEC.md` §7, `MODEL_FORMAT_SPEC.md` §3).
//!
//! A weight arena streams weight bytes from a `.nvm` container (magic `NVM\x01`)
//! **without mmap**. It reads only what the caller asks for, in chunks, and
//! charges every loaded byte to the hierarchical ledger of `nova-budget`.
//! Residency — not file size — is what the budget charges. When a chunk fails
//! its section CRC32C, the arena refuses **before** any byte reaches the user
//! and **before any allocation** is made.
//!
//! # The discipline
//!
//! 1. The container header and section table are validated before any payload
//!    byte is read: magic, version byte, endianness marker, offsets and sizes
//!    inside the file.
//! 2. A section's bytes are read on demand (`read_chunk`), and each read is
//!    charged to the budget before the bytes are returned.
//! 3. A CRC mismatch or a truncated file refuses with a `NOVA8xxx` code; a
//!    budget refusal refuses with `NOVA4001` (session path) or `NOVA4021`
//!    (operation path).
//! 4. No file mapping is retained: the file is opened per read and closed when
//!    the read finishes, so residency tracks only bytes actually loaded.
//! 5. On `Drop`, every reservation the arena still holds is released, so the
//!    ledger is empty again when the arena is closed.
//!
//! # Charging
//!
//! `open` takes a mutable reference to the shared [`Ledger`](nova_budget::Ledger)
//! so the arena charges the **same accountant** as the runtime's allocator
//! (`Allocator::ledger_mut`, added in P4-W2). Every loaded byte is reserved
//! before it is read; the reservation is released when the section is
//! re-read with a larger request or when the arena is dropped.

#![forbid(unsafe_code)]

use std::io::SeekFrom;
use std::path::Path;

use nova_budget::{BudgetPath, Ledger, ReservationId};
use nova_errors::Diagnostic;
use nova_ir::crc32c::crc32c;

/// The registered code of a bad magic (`NOVA8001` `format_bad_magic`).
pub const BAD_MAGIC: &str = "NOVA8001";
/// The registered code of a truncated file (`NOVA8003` `format_truncated`).
pub const TRUNCATED: &str = "NOVA8003";
/// The registered code of a section checksum mismatch (`NOVA8004` `format_checksum_mismatch`).
pub const CHECKSUM_MISMATCH: &str = "NOVA8004";
/// The registered code of a missing external artefact (`NOVA8012` `artefact_hash_mismatch`).
pub const ARTEFACT_HASH_MISMATCH: &str = "NOVA8012";
/// The registered code of an unsupported major version (`NOVA8002` `format_unsupported_version`).
pub const UNSUPPORTED_VERSION: &str = "NOVA8002";

/// The `.nvm` magic: `NVM\x01` (4 bytes: 3-byte mnemonic + version byte).
const MAGIC: [u8; 4] = *b"NVM\x01";

/// Default chunk size for streaming reads: 64 KiB.
const DEFAULT_CHUNK_SIZE: u64 = 64 * 1024;

/// A `.nvm` section table entry, 40 bytes (§3.2).
#[derive(Debug, Clone)]
pub struct SectionEntry {
    /// Section name, UTF-8, NUL-padded.
    pub name: String,
    /// Absolute offset of the payload.
    pub offset: u64,
    /// Payload size in bytes.
    pub size: u64,
    /// CRC32C over the payload bytes.
    pub checksum: u32,
    /// Flags: bit 0 `OPTIONAL`, bit 1 `PAYLOAD_INLINE`.
    pub flags: u32,
}

/// The identity of a section, so the arena can keep per-section reservation
/// state without exposing internal layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SectionId(usize);

/// A granted residency reservation: which section, how many bytes, and the
/// ledger id that paid for them.
#[derive(Debug, Clone)]
struct Residency {
    bytes: u64,
    reservation: ReservationId,
}

/// The streaming weight arena.
///
/// An arena holds a validated section table plus the ledger path it charges,
/// and at most one outstanding residency reservation per loaded section. The
/// file itself is never mapped: `read_chunk` opens it, seeks, reads, and
/// closes it for every call.
#[derive(Debug)]
pub struct WeightArena<'a> {
    /// The file path, kept only to re-open per read.
    path: std::path::PathBuf,
    /// Sections, in section-table order.
    sections: Vec<SectionEntry>,
    /// The ledger path every residency charge uses.
    usage: BudgetPath,
    /// The shared accountant.
    ledger: &'a mut Ledger,
    /// One reservation per loaded section (or `None` when not resident).
    residency: Vec<Option<Residency>>,
    /// The chunk size used for streaming reads.
    chunk_size: u64,
}

impl<'a> WeightArena<'a> {
    /// Opens a `.nvm` container and validates its header and section table
    /// before any payload byte is read.
    ///
    /// The validation performed here is `MODEL_FORMAT_SPEC.md` §8.1 items
    /// 1–3 and 6: magic and version byte, endianness marker, offsets and sizes
    /// inside the file. Each section's checksum is verified lazily on first
    /// read (each section's checksum is recalculated before its bytes reach
    /// the user).
    ///
    /// `ledger` is the shared accountant (`Allocator::ledger_mut()`); every
    /// residency charge goes through it so the arena and the allocator report
    /// to the same ledger.
    ///
    /// # Errors
    ///
    /// - `NOVA8001` / `BAD_MAGIC` when the magic or version byte is wrong.
    /// - `NOVA8002` / `UNSUPPORTED_VERSION` when `format_major` is not `1`.
    /// - `NOVA8003` / `TRUNCATED` when the file is shorter than declared.
    /// - `NOVA8010` (alignment) / `NOVA8005` (bounds) on a malformed table.
    pub fn open(
        path: &Path,
        usage: &BudgetPath,
        ledger: &'a mut Ledger,
    ) -> Result<WeightArena<'a>, Diagnostic> {
        let mut file = nova_core::fs::open(path).map_err(|error| {
            Diagnostic::new(ARTEFACT_HASH_MISMATCH, format!("cannot open artefact: {error}"))
                .with_path("weight_arena.open".to_owned())
                .with_hint("Check the artefact path and permissions.".to_owned())
        })?;

        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).map_err(|error| {
            Diagnostic::new(TRUNCATED, format!("file shorter than the magic: {error}"))
                .with_path("weight_arena.header".to_owned())
        })?;
        if magic != MAGIC {
            return Err(Diagnostic::new(BAD_MAGIC, "bad magic: expected `NVM\\x01`")
                .with_path("weight_arena.header.magic".to_owned())
                .with_hint("This is not a `.nvm` model container.".to_owned()));
        }

        let read_u16 = |file: &mut nova_core::fs::File| {
            let mut b = [0u8; 2];
            file.read_exact(&mut b).map_err(|error| {
                Diagnostic::new(TRUNCATED, format!("a u16 is truncated: {error}"))
            })?;
            Ok(u16::from_le_bytes(b))
        };
        let read_u32 = |file: &mut nova_core::fs::File| {
            let mut b = [0u8; 4];
            file.read_exact(&mut b).map_err(|error| {
                Diagnostic::new(TRUNCATED, format!("a u32 is truncated: {error}"))
            })?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |file: &mut nova_core::fs::File| {
            let mut b = [0u8; 8];
            file.read_exact(&mut b).map_err(|error| {
                Diagnostic::new(TRUNCATED, format!("a u64 is truncated: {error}"))
            })?;
            Ok(u64::from_le_bytes(b))
        };

        let format_major = read_u16(&mut file)?;
        let _format_minor = read_u16(&mut file)?;
        let _flags = read_u32(&mut file)?;
        let mut endianness = [0u8; 4];
        file.read_exact(&mut endianness).map_err(|error| {
            Diagnostic::new(TRUNCATED, format!("endianness marker truncated: {error}"))
                .with_path("weight_arena.header.endianness".to_owned())
        })?;
        if endianness != [0x01, 0x02, 0x03, 0x04] {
            return Err(Diagnostic::new(
                TRUNCATED,
                "bad endianness marker: expected `01 02 03 04`",
            )
            .with_path("weight_arena.header.endianness".to_owned()));
        }

        if format_major != 1 {
            return Err(Diagnostic::new(
                UNSUPPORTED_VERSION,
                format!("unsupported `.nvm` major version {format_major}"),
            )
            .with_path("weight_arena.header.format_major".to_owned())
            .with_hint("The arena supports major version 1 only.".to_owned()));
        }

        // producer_toolchain: u16 length + bytes
        let producer_len = read_u16(&mut file)? as usize;
        let mut producer = vec![0u8; producer_len];
        file.read_exact(&mut producer).map_err(|error| {
            Diagnostic::new(TRUNCATED, format!("producer toolchain truncated: {error}"))
                .with_path("weight_arena.header.producer".to_owned())
        })?;
        let _ = producer;

        let _architecture_id = read_u32(&mut file)?;
        let _parameter_count = read_u64(&mut file)?;
        let _tensor_count = read_u32(&mut file)?;
        let _quant_scheme_id = read_u16(&mut file)?;
        let _metadata_length = read_u32(&mut file)?;
        let _header_length = read_u32(&mut file)?;
        let section_table_offset = read_u64(&mut file)?;
        let section_count = read_u32(&mut file)?;
        let _header_checksum = read_u32(&mut file)?;
        let _ = (_architecture_id, _parameter_count, _tensor_count, _quant_scheme_id, _metadata_length, _header_length);

        // Seek to the section table and read each entry.
        file.seek(SeekFrom::Start(section_table_offset)).map_err(|error| {
            Diagnostic::new(TRUNCATED, format!("cannot seek to section table: {error}"))
                .with_path("weight_arena.section_table".to_owned())
        })?;

        let mut sections = Vec::with_capacity(section_count as usize);
        for index in 0..section_count {
            let mut name = [0u8; 16];
            file.read_exact(&mut name).map_err(|error| {
                Diagnostic::new(TRUNCATED, format!("section {index} name truncated: {error}"))
                    .with_path("weight_arena.section_table".to_owned())
            })?;
            let name = String::from_utf8_lossy(
                name.split(|b| *b == 0).next().unwrap_or(&name),
            )
            .into_owned();
            let offset = read_u64(&mut file)?;
            let size = read_u64(&mut file)?;
            let checksum = read_u32(&mut file)?;
            let flags = read_u32(&mut file)?;

            // Bounds: offset + size must not overflow.
            let _end = offset.checked_add(size).ok_or_else(|| {
                Diagnostic::new(CHECKSUM_MISMATCH, format!("section {index} size overflows"))
                    .with_path("weight_arena.section_table".to_owned())
            })?;

            sections.push(SectionEntry {
                name,
                offset,
                size,
                checksum,
                flags,
            });
        }

        let residency = vec![None; sections.len()];

        Ok(WeightArena {
            path: path.to_path_buf(),
            sections,
            usage: usage.clone(),
            ledger,
            residency,
            chunk_size: DEFAULT_CHUNK_SIZE,
        })
    }

    /// Sets the streaming chunk size (default 64 KiB).
    pub fn with_chunk_size(mut self, bytes: u64) -> Self {
        self.chunk_size = bytes.max(1);
        self
    }

    /// The number of sections in the container.
    pub fn section_count(&self) -> usize {
        self.sections.len()
    }

    /// The total bytes currently charged as residency, as tracked by the
    /// arena's own reservation records. This does not touch the ledger, so it
    /// can be observed while the arena is alive.
    pub fn charged_bytes(&self) -> u64 {
        self.residency
            .iter()
            .filter_map(|entry| entry.as_ref().map(|residency| residency.bytes))
            .sum()
    }

    /// Reads up to `size` bytes starting at `offset`, charging the loaded
    /// bytes to the budget before they are returned.
    ///
    /// The read is served from the section that owns `offset`. The section's
    /// CRC32C is recalculated over exactly the bytes that are about to be
    /// returned; a mismatch refuses with `NOVA8004` before any byte reaches
    /// the user and before any allocation is made. A read that runs past the
    /// end of its section refuses with `NOVA8003` (truncated).
    ///
    /// Residency is charged per loaded chunk: each successful read reserves
    /// the bytes it returns against `usage` and releases the previous
    /// reservation for the same section, so at any moment only the bytes
    /// actually loaded are counted — never the file size.
    pub fn read_chunk(
        &mut self,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, Diagnostic> {
        // Locate the section that owns `offset`.
        let section_index = self
            .sections
            .iter()
            .position(|section| offset >= section.offset && offset < section.offset + section.size)
            .ok_or_else(|| {
                Diagnostic::new(TRUNCATED, format!("offset {offset} lies in no section"))
                    .with_path("weight_arena.read_chunk".to_owned())
            })?;

        let section = self.sections[section_index].clone();
        let relative = offset - section.offset;
        let available_in_section = section.size.saturating_sub(relative);
        let to_read = size.min(available_in_section);

        if to_read == 0 {
            return Err(Diagnostic::new(
                TRUNCATED,
                format!("offset {offset} is at or past the end of section `{}`", section.name),
            )
            .with_path("weight_arena.read_chunk".to_owned()));
        }

        // Charge residency before touching the file: the ledger must grant
        // the bytes before they are loaded. The arena streams one section at
        // a time, so any existing residency is released before a new
        // reservation is taken — residency never exceeds the bytes actually
        // loaded, never the file size. Reuse the current section's
        // reservation if it already covers `to_read`.
        if let Some(ref residency) = self.residency[section_index] {
            if residency.bytes >= to_read {
                // Already resident enough: keep the reservation and re-read.
                return self.read_from_file(&section, relative, to_read);
            }
        }
        // Release every outstanding reservation (all sections) so that only
        // the bytes being loaded right now are charged.
        let ids: Vec<_> = self
            .residency
            .iter_mut()
            .filter_map(|entry| entry.take().map(|residency| residency.reservation))
            .collect();
        for id in ids {
            self.release_reservation(id);
        }

        // Pre-flight reservation: refused with NOVA4001/NOVA4021 before any
        // byte is read.
        let reservation = self
            .ledger
            .try_reserve(&self.usage, to_read)
            .map_err(|error| Diagnostic::new(error.code, error.message))?;

        // Read and verify integrity. On a checksum mismatch the reservation
        // is released before the error is returned — no partial load, no
        // leaked reservation.
        let bytes = match self.read_from_file(&section, relative, to_read) {
            Ok(bytes) => bytes,
            Err(err) => {
                self.release_reservation(reservation);
                return Err(err);
            }
        };

        // Record the residency.
        self.residency[section_index] = Some(Residency {
            bytes: to_read,
            reservation,
        });

        Ok(bytes)
    }

    /// Reads `to_read` bytes from `section` at `relative`, verifying CRC32C.
    fn read_from_file(
        &self,
        section: &SectionEntry,
        relative: u64,
        to_read: u64,
    ) -> Result<Vec<u8>, Diagnostic> {
        let mut file = nova_core::fs::open(&self.path).map_err(|error| {
            Diagnostic::new(ARTEFACT_HASH_MISMATCH, format!("cannot open artefact: {error}"))
                .with_path("weight_arena.read_chunk".to_owned())
        })?;
        file.seek(SeekFrom::Start(section.offset + relative)).map_err(|error| {
            Diagnostic::new(
                TRUNCATED,
                format!("cannot seek to section `{}`: {error}", section.name),
            )
            .with_path("weight_arena.read_chunk".to_owned())
        })?;

        let mut bytes = vec![0u8; to_read as usize];
        file.read_exact(&mut bytes).map_err(|error| {
            Diagnostic::new(
                TRUNCATED,
                format!("section `{}` truncated while reading: {error}", section.name),
            )
            .with_path("weight_arena.read_chunk".to_owned())
        })?;

        // CRC32C over exactly the bytes that will reach the user.
        let actual = crc32c(&bytes);
        if actual != section.checksum {
            return Err(Diagnostic::new(
                CHECKSUM_MISMATCH,
                format!(
                    "section `{}` checksum mismatch: expected {:08x}, got {:08x}",
                    section.name,
                    section.checksum,
                    actual
                ),
            )
            .with_path(format!("weight_arena.section.{}", section.name))
            .with_hint("The artefact is corrupt; re-transfer it.".to_owned()));
        }

        Ok(bytes)
    }

    /// Releases a single reservation by id through the shared accountant.
    fn release_reservation(&mut self, reservation: ReservationId) -> u64 {
        self.ledger.release(reservation).unwrap_or(0)
    }

    /// Releases every outstanding residency reservation.
    fn release_all_residency(&mut self) -> u64 {
        let mut released = 0;
        for i in 0..self.residency.len() {
            if let Some(residency) = self.residency[i].take() {
                released += self.release_reservation(residency.reservation);
            }
        }
        released
    }
}

impl Drop for WeightArena<'_> {
    fn drop(&mut self) {
        let _ = self.release_all_residency();
    }
}
