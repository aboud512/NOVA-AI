//! NOVA AI — the `.nvm` model and `.nvt` tokenizer containers.
//!
//! **Phase 6.** Containers and read-validation (P6-W1), plus the native
//! byte-level BPE tokenizer (P6-W2):
//!
//! * the `.nvm` model container — header and section-table validation,
//!   CRC32C verification of every section the reader reads, the tensor
//!   directory inventory, and the architecture-descriptor report
//!   (see [`nvm::ModelInventory::open`]);
//! * the `.nvt` tokenizer container — the same discipline applied to the
//!   vocabulary, the merge list, the special tokens and the normaliser
//!   rules (see [`nvt::TokenizerInventory::open`]);
//! * the native byte-level BPE tokenizer on top of that reader
//!   (see [`tokenizer::Tokenizer`]) — deterministic, total, lossless,
//!   with a streaming encoder and hold-back; no external tokenizer runtime
//!   anywhere in the path;
//! * the synthetic fixture builder (see [`fixture`]) — deterministic bytes
//!   for a tiny random-seed model and tokenizer, used by the test suites.
//!   [`fixture::TINY_SEED`] is 20260813. Since the P6-A1 addendum (2026-11-14)
//!   the same module also builds the §4-shaped real fixture
//!   ([`fixture::build_real_model`], architecture id `2`, GQA shapes, tied
//!   embeddings): a path sample of **random** weights — not a model, not a
//!   capability, not the §4 implementation (that work begins at P6-A2).
//!
//! # What this crate is not
//!
//! This crate is **not** an inference engine. It performs no forward pass,
//! no prefill or decode path, and it executes no `model.*` IR op. It wires no
//! KV cache. Nothing here is measured. The models in the fixtures are
//! **path samples** — random tensors drawn from a fixed seed — not models,
//! not capabilities, not releases and never benchmark claims. No external
//! weights are read, stored or referenced by this crate.
//!
//! `MODEL_FORMAT_SPEC.md` is a *draft, documented* specification and
//! `INFERENCE_ENGINE_SPEC.md` is a *proposed, documented* specification.
//! Neither is ratified; ratification is the project lead's decision. The
//! layouts implemented here follow the spec where it is concrete and record
//! provisional choices where it is not (each such choice is marked
//! `provisional` in the code and in `PHASE6_REPORT.md`).
//!
//! # Reading through `std::fs` — the sanctioned exception
//!
//! This crate reads containers with [`std::fs`] (see the `open` functions).
//! That is the same pattern sanctioned for `crates/nova-runtime/src/weight_arena.rs`
//! — the only OS-touching module in `nova-runtime` — and it is recorded here
//! as a deliberate, documented decision rather than a leak: the readers open
//! exactly the one container file the caller names and never touch anything
//! else — no process spawning, no networking, no writes, no other paths.
//! Everything outside this crate that needs a container goes through these
//! readers. `tests/boundary.rs` pins that surface (no `unsafe`, no
//! process or network API, no dependency beyond `nova-ir`).
//!
//! CRCs are computed with [`nova_ir::crc32c`] (Castagnoli), the same
//! digest used by the `.nir` container. There is no `unsafe` in this crate.
//!
//! # Forward compatibility
//!
//! An unknown **optional** section is skipped (never read, never CRC-checked)
//! and its name is reported in `skipped_optional_sections`; it would be
//! preserved byte-for-byte on a rewrite. An unknown **mandatory** section is
//! rejected with [`FormatError`] code `NOVA8009`. A failing checksum is an
//! error, never a skip.
//!
//! # Error codes
//!
//! Every rejection carries a registered `NOVA8xxx` code from
//! `AGENT_ERROR_CODES.md`:
//!
//! | Situation | Code |
//! |---|---|
//! | Bad magic, or the endianness marker is not exactly `01 02 03 04` | `NOVA8001` |
//! | `format_major` not supported by this reader | `NOVA8002` |
//! | File shorter than its declared size (header, table, section or payload cut short) | `NOVA8003` |
//! | A section (or the header) checksum does not match | `NOVA8004` |
//! | Overlapping sections, sections out of order, reserved flag bits, inconsistent declarations | `NOVA8005` |
//! | Size arithmetic overflowed while validating the file | `NOVA8006` |
//! | The architecture descriptor is absent, or the architecture id is unsupported | `NOVA8007` |
//! | The quantisation scheme id is not supported | `NOVA8008` |
//! | A mandatory section is absent, or an unknown mandatory section is present | `NOVA8009` |
//! | A payload does not satisfy the 8-byte alignment rule | `NOVA8010` |
//! | The `.nvt` tokenizer is structurally inconsistent | `NOVA8015` |

#![forbid(unsafe_code)]

use std::fmt;

pub mod fixture;
pub mod json_lite;
pub mod nvm;
mod fused_crc;
pub(crate) use fused_crc::{fused_verify_embedded, ranges_are_offset_monotone, ranges_are_walkable, scan_embedded_ranges};

pub mod nvm_write;
pub mod nvt;
pub mod qwen2p5;
pub mod qwen2_tokenizer;
pub mod qwen2_unicode_tables;
pub mod safetensors;
pub mod tokenizer;


pub use nvm::{
    ArchitectureDescriptor, ModelInventory, QuantParams, ReaderConfig as NvmReaderConfig,
    TensorDType, TensorInfo, ARCHITECTURE_QWEN2P5_DECODER_ONLY,
};
pub use nvt::{NormaliserInfo, SpecialToken, TokenInfo, TokenizerInventory, ReaderConfig as NvtReaderConfig};
pub use tokenizer::{ChunkedEncoder, SpecialRecognition, Tokenizer};

/// One published rejection from the container reader.
///
/// `code` is always a registered `NOVA8xxx` code from `AGENT_ERROR_CODES.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatError {
    /// The registered `NOVA8xxx` diagnostic code.
    pub code: &'static str,
    /// Human-readable detail. Never a path from the container; never trusted input.
    pub message: String,
}

impl FormatError {
    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
        FormatError {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        FormatError::new(
            "NOVA8003",
            format!("container cannot be read: {e}"),
        )
    }
}

/// A read-only byte cursor over a container image. All multi-byte scalars are
/// little-endian (`MODEL_FORMAT_SPEC.md` §2.1); every read is bounds-checked.
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Cursor { bytes, pos: 0 }
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| FormatError::new("NOVA8006", "cursor arithmetic overflowed"))?;
        if end > self.bytes.len() {
            return Err(FormatError::new(
                "NOVA8003",
                format!("file is shorter than its declared size at offset {} (wanted {} more bytes)", self.pos, n),
            ));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    pub(crate) fn u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn u16(&mut self) -> Result<u16, FormatError> {
        let raw: [u8; 2] = self.take(2)?.try_into().expect("take(2) yields 2 bytes");
        Ok(u16::from_le_bytes(raw))
    }

    pub(crate) fn u32(&mut self) -> Result<u32, FormatError> {
        let raw: [u8; 4] = self.take(4)?.try_into().expect("take(4) yields 4 bytes");
        Ok(u32::from_le_bytes(raw))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, FormatError> {
        let raw: [u8; 8] = self.take(8)?.try_into().expect("take(8) yields 8 bytes");
        Ok(u64::from_le_bytes(raw))
    }

    pub(crate) fn f32(&mut self) -> Result<f32, FormatError> {
        let raw: [u8; 4] = self.take(4)?.try_into().expect("take(4) yields 4 bytes");
        Ok(f32::from_le_bytes(raw))
    }
}

/// Slice `bytes[offset..offset+len]` with overflow-safe, bounds-checked arithmetic.
/// A range that runs past the end of the file is reported as `NOVA8003`
/// (the file is shorter than its declared size).
pub(crate) fn slice_at(bytes: &[u8], offset: u64, len: u64) -> Result<&[u8], FormatError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| FormatError::new("NOVA8006", "offset + size overflowed"))?;
    if end > bytes.len() as u64 {
        return Err(FormatError::new(
            "NOVA8003",
            format!("declared range [{offset}, {end}) falls outside the file ({} bytes)", bytes.len()),
        ));
    }
    Ok(&bytes[offset as usize..end as usize])
}

/// CRC32C (Castagnoli) of `data`, via the shared [`nova_ir::crc32c`] digest.
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    nova_ir::crc32c::crc32c(data)
}

/// One entry of the section table (shared by `.nvm` and `.nvt`).
///
/// Layout (40 bytes, `MODEL_FORMAT_SPEC.md` §3.2): `name` (16 bytes, UTF-8,
/// NUL-padded, not NUL-terminated) | `offset` u64 | `size` u64 | `checksum`
/// u32 | `flags` u32 (bit 0 `OPTIONAL`, bit 1 `PAYLOAD_INLINE`, bits 2–31
/// reserved and required to be zero).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionInfo {
    /// The section name (NUL padding removed).
    pub name: String,
    /// Absolute offset of the section payload.
    pub offset: u64,
    /// Declared payload size in bytes.
    pub size: u64,
    /// CRC32C over the payload bytes.
    pub checksum: u32,
    /// The raw flags word (bit 0 `OPTIONAL`, bit 1 `PAYLOAD_INLINE`).
    pub flags: u32,
}

impl SectionInfo {
    /// `true` when bit 0 (`OPTIONAL`) is set.
    pub fn is_optional(&self) -> bool {
        self.flags & 0x1 != 0
    }

    /// `true` when bit 1 (`PAYLOAD_INLINE`) is set.
    pub fn is_inline(&self) -> bool {
        self.flags & 0x2 != 0
    }

    /// Total bytes on disk including alignment padding are reported by the caller.
    pub(crate) fn end(&self) -> Result<u64, FormatError> {
        self.offset
            .checked_add(self.size)
            .ok_or_else(|| FormatError::new("NOVA8006", format!("section {:?} offset + size overflowed", self.name)))
    }
}

/// Parse the section table and validate every per-section fact that does not
/// depend on the container flavour:
///
/// * the table offset is 8-aligned, the table lies inside the file, and the
///   entry bytes are well-formed;
/// * section names are non-empty printable ASCII;
/// * reserved flag bits (2–31) are zero;
/// * every section offset is 8-aligned ([`FormatError`] `NOVA8010`) and its
///   range lies inside the file ([`FormatError`] `NOVA8003`);
/// * no two section ranges overlap; no section starts before the end of the
///   table; sizes stay below `max_declared_section_bytes`.
///
/// Overflow-safe arithmetic is used throughout (§8.1 item 4 of the spec).
pub(crate) fn parse_section_table(
    file: &[u8],
    table_offset: u64,
    section_count: u32,
    table_end: u64,
    max_declared_section_bytes: u64,
    max_section_count: u32,
) -> Result<Vec<SectionInfo>, FormatError> {
    if (table_offset & 7) != 0 {
        return Err(FormatError::new(
            "NOVA8010",
            format!("section table offset {table_offset} is not 8-byte aligned"),
        ));
    }
    if section_count > max_section_count {
        return Err(FormatError::new(
            "NOVA8005",
            format!("section count {section_count} exceeds the reader maximum {max_section_count}"),
        ));
    }
    let table_bytes = (section_count as u64)
        .checked_mul(40)
        .ok_or_else(|| FormatError::new("NOVA8006", "section count * 40 overflowed"))?;
    let end = table_offset
        .checked_add(table_bytes)
        .ok_or_else(|| FormatError::new("NOVA8006", "section table offset + size overflowed"))?;
    if end > file.len() as u64 {
        return Err(FormatError::new(
            "NOVA8003",
            format!("section table [{table_offset}, {end}) falls outside the file ({} bytes)", file.len()),
        ));
    }

    let mut sections = Vec::with_capacity(section_count as usize);
    for index in 0..section_count as usize {
        let entry_offset = table_offset as usize + index * 40;
        let raw = &file[entry_offset..entry_offset + 40];
        let name_raw = &raw[0..16];
        let name_end = name_raw
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(16);
        let name_bytes = &name_raw[..name_end];
        if name_bytes.is_empty() {
            return Err(FormatError::new("NOVA8005", format!("section table entry {index} has an empty name")));
        }
        if !name_bytes
            .iter()
            .all(|&b| (0x21..=0x7e).contains(&b) && b != 0)
        {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section table entry {index} carries a non-printable-ASCII name"),
            ));
        }
        let name = String::from_utf8(name_bytes.to_vec())
            .map_err(|_| FormatError::new("NOVA8005", format!("section table entry {index} name is not valid UTF-8")))?;
        let mut cur = Cursor::new(&raw[16..]);
        let offset = cur.u64()?;
        let size = cur.u64()?;
        let checksum = cur.u32()?;
        let flags = cur.u32()?;
        if flags & !0x3 != 0 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section {name:?} carries reserved flag bits set ({flags:#010x})"),
            ));
        }
        if size > max_declared_section_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section {name:?} declares {size} bytes, over the reader maximum {max_declared_section_bytes}"),
            ));
        }
        if size > 0 && (offset & 7) != 0 {
            return Err(FormatError::new(
                "NOVA8010",
                format!("section {name:?} payload offset {offset} is not 8-byte aligned"),
            ));
        }
        let section_end = offset
            .checked_add(size)
            .ok_or_else(|| FormatError::new("NOVA8006", format!("section {name:?} offset + size overflowed")))?;
        if section_end > file.len() as u64 {
            return Err(FormatError::new(
                "NOVA8003",
                format!("section {name:?} range [{offset}, {section_end}) falls outside the file ({} bytes)", file.len()),
            ));
        }
        if offset < table_end {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section {name:?} starts at {offset}, before the end of the section table ({table_end})"),
            ));
        }
        sections.push(SectionInfo {
            name,
            offset,
            size,
            checksum,
            flags,
        });
    }

    // Sections must not overlap each other.
    let mut by_offset: Vec<&SectionInfo> = sections.iter().collect();
    by_offset.sort_by_key(|s| s.offset);
    for pair in by_offset.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.end()? > b.offset {
            return Err(FormatError::new(
                "NOVA8005",
                format!("sections {:?} and {:?} overlap", a.name, b.name),
            ));
        }
    }

    Ok(sections)
}

/// Split parsed sections into the mandatory set this container flavour knows,
/// the known optional sections, and the unknown sections.
///
/// * a known mandatory section that is absent ⇒ `absent_code`;
/// * an unknown mandatory section ⇒ [`FormatError`] `NOVA8009`;
/// * an unknown optional section ⇒ skipped and reported (never read).
pub(crate) fn partition_sections(
    sections: Vec<SectionInfo>,
    known_mandatory: &[&str],
    known_optional: &[&str],
    absent_code: impl Fn(&str) -> &'static str,
) -> Result<(Vec<SectionInfo>, Vec<String>), FormatError> {
    let mut known = Vec::with_capacity(sections.len());
    let mut skipped = Vec::new();
    for section in sections {
        if known_mandatory.contains(&section.name.as_str()) || known_optional.contains(&section.name.as_str()) {
            known.push(section);
        } else if section.is_optional() {
            skipped.push(section.name);
        } else {
            return Err(FormatError::new(
                "NOVA8009",
                format!("unknown mandatory section {:?} is present", section.name),
            ));
        }
    }
    for mandatory in known_mandatory {
        if !known.iter().any(|s| s.name == *mandatory) {
            return Err(FormatError::new(
                absent_code(mandatory),
                format!("mandatory section {mandatory:?} is absent"),
            ));
        }
    }
    Ok((known, skipped))
}

/// Verify the CRC32C of every section in `sections` by reading it.
/// Unknown optional sections are never passed here — they are skipped
/// without being read (forward compatibility).
pub(crate) fn verify_section_checksums(file: &[u8], sections: &[SectionInfo]) -> Result<(), FormatError> {
    for section in sections {
        let payload = slice_at(file, section.offset, section.size)?;
        let computed = crc32c(payload);
        if computed != section.checksum {
            return Err(FormatError::new(
                "NOVA8004",
                format!(
                    "section {:?} checksum mismatch (declared {:#010x}, computed {:#010x})",
                    section.name, section.checksum, computed
                ),
            ));
        }
    }
    Ok(())
}

/// Sum of declared bytes: header + section table + all section payloads.
/// Used for the reference-reader footprint report (§9 item 7 of the spec) —
/// the declared footprint, never the resident one.
pub(crate) fn declared_footprint(sections: &[SectionInfo], table_bytes: u64, header_length: u64) -> u64 {
    let mut total = header_length.saturating_add(table_bytes);
    for section in sections {
        total = total.saturating_add(section.size);
    }
    total
}

/// Width in bytes of a stored element, by element type id (`.nvm` §3.3).
///
/// `DATA0`/`0` is reserved; `1..=7` map to the spec's list:
/// `1` f32, `2` f16, `3` bf16, `4` i8, `5` u8, `6` i32, `7` f64.
pub(crate) fn dtype_byte_width(dtype: u16) -> Option<u64> {
    match dtype {
        1 => Some(4),
        2 | 3 => Some(2),
        4 | 5 => Some(1),
        6 => Some(4),
        7 => Some(8),
        _ => None,
    }
}
