//! The `.nvt` tokenizer container — reference reader and structural validation.
//!
//! Implements `MODEL_FORMAT_SPEC.md` §4 with the same §8.1 discipline as
//! [`crate::nvm`]: magic and version byte, the endianness marker, overflow-safe
//! arithmetic, 8-byte alignment, configured maxima, CRC32C verification of
//! every section the reader reads, and — for the tokenizer — the structural
//! rules the spec makes mandatory: the vocabulary, the merge list and the
//! normaliser rules are mandatory; ids are dense over `0..V-1`; a tokenizer
//! that cannot be evaluated byte-exactly is rejected.
//!
//! # What is validated — and what is not
//!
//! This reader validates **structure and integrity only**. It does not
//! execute BPE, it does not normalise text, and it does not tokenise. The
//! merge list defines segmentation and the vocabulary defines the id space,
//! and that is all this module reasons about. Special tokens are recorded,
//! never split, and never executed. Nothing here is a tokenisation
//! capability claim.
//!
//! # Layout (provisional where the draft spec is silent)
//!
//! ```text
//! 0   magic "NVT\x01" (4)
//! 4   format_major u16          — this reader supports major 1 only
//! 6   format_minor u16
//! 8   flags u32                 — no defined bits; reserved, must be zero
//! 12  endianness_marker (4)     — literally 01 02 03 04
//! 16  producer_toolchain_len u32
//! 20  producer_toolchain (len bytes, UTF-8)
//!     vocab_size u32            — total entries of the vocabulary (ids are exactly 0..V-1)
//!     merge_count u32           — number of (u32, u32) pairs in MERGES
//!     section_table_offset u64  — absolute offset of the section table (8-aligned)
//!     section_count u32
//!     header_checksum u32       — CRC32C over all preceding header bytes
//!     then zero padding to header_length (8-aligned)
//! ```
//!
//! Mandatory sections: `VOCAB`, `MERGES`, `NORMALISER`. `SPECIAL` is known
//! and optional. `NORMALISER` is exactly 6 bytes: `profile_id` u16 |
//! `case_fold` u8 (0 or 1) | `pretokenizer_rule_set_id` u16 |
//! `byte_to_unicode_version` u8.
//!
//! # Provisional choices recorded (spec is a draft)
//!
//! * the `.nvt` header field order above is fixed by this reader; the spec
//!   fixes only the section set and the integrity rules.
//! * every structural inconsistency found in the tokenizer (non-dense ids,
//!   trailing garbage in a mandatory section, a merge referencing an id not
//!   below `vocab_size`, a special token id out of range, a duplicate
//!   special name, `case_fold` outside {0, 1}) is rejected with `NOVA8015`
//!   (`tokenizer_invalid`).
//! * an absent mandatory section is rejected with `NOVA8009`; an unknown
//!   mandatory section is rejected with `NOVA8009` (nearest registered
//!   mandatory-section family, sub-codes provisional per §8.3).

use std::fs;
use std::path::Path;

use crate::{
    crc32c, declared_footprint, partition_sections, parse_section_table,
    slice_at, verify_section_checksums, Cursor, FormatError, SectionInfo,
};

/// The only format major version this reader supports.
pub const FORMAT_MAJOR: u16 = 1;

/// One vocabulary entry: the id and the raw byte string it stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenInfo {
    /// The token id (exactly `0..vocab_size-1`, dense and sequenced).
    pub id: u32,
    /// The raw byte string (byte-level BPE: ids `0..=255` are single bytes).
    pub bytes: Vec<u8>,
}

/// One special token: a named entry with an id and treatment flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialToken {
    /// The special token's name, e.g. `<eos>`.
    pub name: String,
    /// Its id within the vocabulary's id space.
    pub id: u32,
    /// Treatment flags (bit 0 `ADDED` · bit 1 `NEVER_SPLIT` · bit 2 `CONTROL`; bits 3–31 reserved, must be zero).
    pub flags: u32,
}

/// The normaliser rules block (exactly 6 bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormaliserInfo {
    /// Normalisation profile id (provisional: `1` byte-level BPE profile).
    pub profile_id: u16,
    /// Case-folding flag.
    pub case_fold: bool,
    /// Pre-tokenisation rule set id.
    pub pretokenizer_rule_set_id: u16,
    /// Version of the byte-to-unicode mapping.
    pub byte_to_unicode_version: u8,
}

/// Reader limits — configuration, not format constants (spec §10 item 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReaderConfig {
    /// Refuse files larger than this.
    pub max_file_bytes: u64,
    /// Refuse any single section declaring more than this.
    pub max_declared_section_bytes: u64,
    /// Refuse more section table entries than this.
    pub max_section_count: u32,
    /// Refuse a vocabulary larger than this.
    pub max_vocab_size: u32,
    /// Refuse more merges than this.
    pub max_merge_count: u32,
    /// Refuse a longer `producer_toolchain` string than this.
    pub max_producer_toolchain_bytes: u32,
}

impl Default for ReaderConfig {
    fn default() -> Self {
        ReaderConfig {
            max_file_bytes: 1024 * 1024 * 1024,
            max_declared_section_bytes: 256 * 1024 * 1024,
            max_section_count: 1024,
            max_vocab_size: 1_000_000,
            max_merge_count: 1_000_000,
            max_producer_toolchain_bytes: 4096,
        }
    }
}

/// The validated reference inventory of a `.nvt` file.
///
/// The vocabulary and merge list are materialised — they *are* the
/// tokenizer's data — but nothing is tokenised and no text is processed.
#[derive(Debug, Clone)]
pub struct TokenizerInventory {
    /// Format major version (always `1` for this reader).
    pub format_major: u16,
    /// Format minor version as recorded.
    pub format_minor: u16,
    /// The producing toolchain string from the header.
    pub producer_toolchain: String,
    /// Total vocabulary size (`vocab_size` from the header; ids are exactly `0..vocab_size-1`).
    pub vocab_size: u32,
    /// The number of merge rules (pairs) in the merge list.
    pub merge_count: u32,
    /// The vocabulary, in id order.
    pub vocab: Vec<TokenInfo>,
    /// The ordered BPE merge rules.
    pub merges: Vec<(u32, u32)>,
    /// The special tokens, in file order.
    pub specials: Vec<SpecialToken>,
    /// The normaliser rules.
    pub normaliser: NormaliserInfo,
    /// The section table, in file order (all sections, including skipped names).
    pub sections: Vec<SectionInfo>,
    /// Unknown optional sections that were not read or CRC-checked.
    pub skipped_optional_sections: Vec<String>,
    /// Sum of declared bytes: header + table + all section payloads.
    pub declared_footprint: u64,
}

const KNOWN_MANDATORY: &[&str] = &["VOCAB", "MERGES", "NORMALISER"];
const KNOWN_OPTIONAL: &[&str] = &["SPECIAL"];

impl TokenizerInventory {
    /// Open a `.nvt` file with the default reader limits and validate it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::open_with_config(path, &ReaderConfig::default())
    }

    /// Open a `.nvt` file with explicit reader limits.
    pub fn open_with_config(path: impl AsRef<Path>, config: &ReaderConfig) -> Result<Self, FormatError> {
        let metadata = fs::metadata(path.as_ref()).map_err(|e| {
            FormatError::new(
                "NOVA8003",
                format!("container cannot be opened ({}): {e}", path.as_ref().display()),
            )
        })?;
        if metadata.len() > config.max_file_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!("file of {} bytes exceeds the reader maximum {}", metadata.len(), config.max_file_bytes),
            ));
        }
        let file = fs::read(path.as_ref())?;
        Self::from_bytes(&file, config)
    }

    /// Validate an already-loaded container image. Exposed for tests and for
    /// in-memory callers; `open` is the normal path.
    pub fn from_bytes(file: &[u8], config: &ReaderConfig) -> Result<Self, FormatError> {
        if file.len() < 16 {
            return Err(FormatError::new(
                "NOVA8003",
                format!("file is {} bytes, shorter than the fixed header prefix", file.len()),
            ));
        }
        if &file[0..4] != b"NVT\x01" {
            return Err(FormatError::new("NOVA8001", "file does not carry the NVT\\x01 magic and version byte"));
        }

        let mut head = Cursor::new(file);
        let _magic = head.take(4)?;
        let format_major = head.u16()?;
        let format_minor = head.u16()?;
        let flags = head.u32()?;
        let endianness = head.take(4)?;
        if format_major != FORMAT_MAJOR {
            return Err(FormatError::new(
                "NOVA8002",
                format!("format major version {format_major} is not supported by this reader (supports {FORMAT_MAJOR})"),
            ));
        }
        if endianness != b"\x01\x02\x03\x04" {
            return Err(FormatError::new(
                "NOVA8001",
                "endianness marker is not exactly 01 02 03 04",
            ));
        }
        if flags != 0 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("header flags {flags:#010x} carry reserved bits set (no flag is defined for the .nvt container)"),
            ));
        }

        let tool_len = head.u32()?;
        if tool_len > config.max_producer_toolchain_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!("producer_toolchain declares {tool_len} bytes, over the reader maximum {}", config.max_producer_toolchain_bytes),
            ));
        }
        let tool_bytes = head.take(tool_len as usize)?;
        let producer_toolchain = String::from_utf8(tool_bytes.to_vec()).map_err(|_| {
            FormatError::new("NOVA8005", "producer_toolchain is not valid UTF-8")
        })?;

        let vocab_size = head.u32()?;
        let merge_count = head.u32()?;
        let section_table_offset = head.u64()?;
        let section_count = head.u32()?;
        let header_checksum = head.u32()?;
        let checksum_offset = head.position() - 4;

        if file.len() < checksum_offset + 4 {
            return Err(FormatError::new(
                "NOVA8003",
                format!("file is {} bytes, shorter than the declared header checksum field at {checksum_offset}", file.len()),
            ));
        }
        let computed = crc32c(&file[..checksum_offset]);
        if computed != header_checksum {
            return Err(FormatError::new(
                "NOVA8004",
                format!("header checksum mismatch (declared {header_checksum:#010x}, computed {computed:#010x})"),
            ));
        }

        // header_length is derived, not stored: the .nvt header is exactly
        // checksum_offset + 4 bytes, zero-padded to 8.
        let header_length = ((checksum_offset + 4) as u64).div_ceil(8) * 8;
        if (header_length as usize) > file.len() {
            return Err(FormatError::new(
                "NOVA8003",
                format!("file is {} bytes, shorter than the {header_length}-byte header", file.len()),
            ));
        }
        if file[checksum_offset + 4..header_length as usize]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(FormatError::new(
                "NOVA8005",
                "header padding between the checksum field and the end of the header is not zero-filled",
            ));
        }
        if section_table_offset < header_length {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section table offset {section_table_offset} precedes the end of the header ({header_length})"),
            ));
        }

        if vocab_size == 0 || vocab_size > config.max_vocab_size {
            return Err(FormatError::new(
                "NOVA8005",
                format!("vocab_size {vocab_size} is out of range (maximum {})", config.max_vocab_size),
            ));
        }
        if merge_count > config.max_merge_count {
            return Err(FormatError::new(
                "NOVA8005",
                format!("merge_count {merge_count} exceeds the reader maximum {}", config.max_merge_count),
            ));
        }

        let table_bytes = (section_count as u64)
            .checked_mul(40)
            .ok_or_else(|| FormatError::new("NOVA8006", "section count * 40 overflowed"))?;
        let table_end = section_table_offset
            .checked_add(table_bytes)
            .ok_or_else(|| FormatError::new("NOVA8006", "section table offset + size overflowed"))?;
        let sections = parse_section_table(
            file,
            section_table_offset,
            section_count,
            table_end,
            config.max_declared_section_bytes,
            config.max_section_count,
        )?;
        let footprint = declared_footprint(&sections, table_bytes, header_length);
        let all_sections = sections.clone();

        let (known, skipped_optional_sections) = partition_sections(
            sections,
            KNOWN_MANDATORY,
            KNOWN_OPTIONAL,
            |_| "NOVA8009",
        )?;

        verify_section_checksums(file, &known)?;

        // --- VOCAB payload. ---
        let vocab_section = known.iter().find(|s| s.name == "VOCAB").expect("VOCAB presence enforced");
        let vocab_bytes = slice_at(file, vocab_section.offset, vocab_section.size)?;
        let vocab = parse_vocab(vocab_bytes, vocab_size)?;

        // --- MERGES payload. ---
        let merges_section = known.iter().find(|s| s.name == "MERGES").expect("MERGES presence enforced");
        let merges_bytes = slice_at(file, merges_section.offset, merges_section.size)?;
        let merges = parse_merges(merges_bytes, merge_count, vocab_size)?;

        // --- SPECIAL payload (optional). ---
        let specials = match known.iter().find(|s| s.name == "SPECIAL") {
            Some(section) => {
                let bytes = slice_at(file, section.offset, section.size)?;
                parse_specials(bytes, vocab_size)?
            }
            None => Vec::new(),
        };

        // --- NORMALISER payload. ---
        let normaliser_section = known.iter().find(|s| s.name == "NORMALISER").expect("NORMALISER presence enforced");
        let normaliser_bytes = slice_at(file, normaliser_section.offset, normaliser_section.size)?;
        let normaliser = parse_normaliser(normaliser_bytes)?;

        Ok(TokenizerInventory {
            format_major,
            format_minor,
            producer_toolchain,
            vocab_size,
            merge_count,
            vocab,
            merges,
            specials,
            normaliser,
            sections: all_sections,
            skipped_optional_sections,
            declared_footprint: footprint,
        })
    }
}

fn parse_vocab(bytes: &[u8], vocab_size: u32) -> Result<Vec<TokenInfo>, FormatError> {
    let mut cur = Cursor::new(bytes);
    let mut vocab = Vec::with_capacity(vocab_size as usize);
    while cur.remaining() > 0 {
        let id = cur.u32()?;
        let len = cur.u32()? as usize;
        if len == 0 {
            return Err(FormatError::new(
                "NOVA8015",
                format!("VOCAB entry {id} declares a zero-length byte string"),
            ));
        }
        let token_bytes = cur.take(len)?.to_vec();
        let expected_id = vocab.len() as u32;
        if id != expected_id {
            return Err(FormatError::new(
                "NOVA8015",
                format!("VOCAB ids are not dense and sequential: entry {vocab_len} carries id {id}", vocab_len = vocab.len()),
            ));
        }
        vocab.push(TokenInfo { id, bytes: token_bytes });
    }
    if vocab.len() as u32 != vocab_size {
        return Err(FormatError::new(
            "NOVA8015",
            format!("VOCAB holds {} entries but the header declares vocab_size {vocab_size}", vocab.len()),
        ));
    }
    Ok(vocab)
}

fn parse_merges(bytes: &[u8], merge_count: u32, vocab_size: u32) -> Result<Vec<(u32, u32)>, FormatError> {
    let expected = (merge_count as u64)
        .checked_mul(8)
        .ok_or_else(|| FormatError::new("NOVA8006", "merge count * 8 overflowed"))?;
    if bytes.len() as u64 != expected {
        return Err(FormatError::new(
            "NOVA8015",
            format!("MERGES section holds {} bytes but merge_count {merge_count} requires {expected}", bytes.len()),
        ));
    }
    let mut cur = Cursor::new(bytes);
    let mut merges = Vec::with_capacity(merge_count as usize);
    for index in 0..merge_count {
        let a = cur.u32()?;
        let b = cur.u32()?;
        if a >= vocab_size || b >= vocab_size {
            return Err(FormatError::new(
                "NOVA8015",
                format!("merge {index} references ids ({a}, {b}) but vocab_size is {vocab_size}"),
            ));
        }
        merges.push((a, b));
    }
    Ok(merges)
}

fn parse_specials(bytes: &[u8], vocab_size: u32) -> Result<Vec<SpecialToken>, FormatError> {
    let mut cur = Cursor::new(bytes);
    let mut specials: Vec<SpecialToken> = Vec::new();
    while cur.remaining() > 0 {
        let name_len = cur.u32()? as usize;
        if name_len == 0 || name_len > 4096 {
            return Err(FormatError::new(
                "NOVA8015",
                format!("SPECIAL entry carries an invalid name length {name_len}"),
            ));
        }
        let name_bytes = cur.take(name_len)?;
        let name = String::from_utf8(name_bytes.to_vec()).map_err(|_| {
            FormatError::new("NOVA8015", "SPECIAL entry name is not valid UTF-8")
        })?;
        if !name.chars().all(|c| !c.is_control()) {
            return Err(FormatError::new(
                "NOVA8015",
                format!("SPECIAL entry name {name:?} carries a control character"),
            ));
        }
        let id = cur.u32()?;
        let flags = cur.u32()?;
        if id >= vocab_size {
            return Err(FormatError::new(
                "NOVA8015",
                format!("SPECIAL token {name:?} carries id {id} but vocab_size is {vocab_size}"),
            ));
        }
        if flags & !0x7 != 0 {
            return Err(FormatError::new(
                "NOVA8015",
                format!("SPECIAL token {name:?} carries reserved treatment flag bits set ({flags:#010x})"),
            ));
        }
        if specials.iter().any(|s| s.name == name) {
            return Err(FormatError::new(
                "NOVA8015",
                format!("SPECIAL carries duplicate name {name:?}"),
            ));
        }
        specials.push(SpecialToken { name, id, flags });
    }
    Ok(specials)
}

fn parse_normaliser(bytes: &[u8]) -> Result<NormaliserInfo, FormatError> {
    if bytes.len() != 6 {
        return Err(FormatError::new(
            "NOVA8015",
            format!("NORMALISER is {} bytes; exactly 6 are required", bytes.len()),
        ));
    }
    let mut cur = Cursor::new(bytes);
    let profile_id = cur.u16()?;
    let case_fold_raw = cur.u8()?;
    let pretokenizer_rule_set_id = cur.u16()?;
    let byte_to_unicode_version = cur.u8()?;
    if case_fold_raw > 1 {
        return Err(FormatError::new(
            "NOVA8015",
            format!("NORMALISER case_fold must be 0 or 1, found {case_fold_raw}"),
        ));
    }
    Ok(NormaliserInfo {
        profile_id,
        case_fold: case_fold_raw == 1,
        pretokenizer_rule_set_id,
        byte_to_unicode_version,
    })
}
