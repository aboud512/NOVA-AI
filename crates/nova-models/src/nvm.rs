//! The `.nvm` model container — reference reader and read-validation.
//!
//! Implements `MODEL_FORMAT_SPEC.md` §3 (header, section table, tensor
//! directory, architecture descriptor) with the §8.1 validation rules:
//! magic and version byte first, the endianness marker exactly
//! `01 02 03 04`, overflow-safe offset/size arithmetic, 8-byte alignment of
//! payload offsets, configured maxima, cross-referenced tensor count and
//! parameter count, and CRC32C verification of every section the reader
//! actually reads. Unknown **optional** sections are skipped without being
//! read and are reported by name; an unknown **mandatory** section is
//! rejected with `NOVA8009`.
//!
//! # Layout (provisional where the draft spec is silent)
//!
//! ```text
//! 0   magic "NVM\x01" (4)
//! 4   format_major u16          — this reader supports major 1 only
//! 6   format_minor u16          — accepted unchanged within major 1 (§7)
//! 8   flags u32                 — bit 0 EMBEDDED_WEIGHTS; bits 1–31 reserved, must be zero
//! 12  endianness_marker (4)     — literally 01 02 03 04
//! 16  producer_toolchain_len u32
//! 20  producer_toolchain (len bytes, UTF-8, e.g. "nova-models fixture 0.1.0 (synthetic)")
//!     architecture_id u32       — 1 = decoder-only transformer (synthetic tiny), 2 = decoder-only transformer (§4-shaped small), 3 = Qwen2.5 decoder-only fine-tunes (ratified for NOVA-1 by ADR-0031 REV1, 2026-12-06)
//!     parameter_count u64       — cross-checked against the tensor directory
//!     tensor_count u32          — cross-checked against the tensor directory
//!     quant_scheme_id u16       — 0 none · 1 int8_sym · 2 int4_sym_g128 · 3 int4_affine_g64 (provisional ids)
//!     metadata_length u32       — must equal the META section size
//!     header_length u32         — total header size including this field and the checksum
//!     section_table_offset u64  — absolute offset of the section table (8-aligned)
//!     section_count u32
//!     header_checksum u32       — CRC32C over all preceding header bytes
//!     then zero padding to header_length (8-aligned)
//! ```
//!
//! Section table (40 bytes per entry, spec §3.2): `name` (16 bytes, UTF-8,
//! NUL-padded) | `offset` u64 | `size` u64 | `checksum` u32 | `flags` u32
//! (bit 0 `OPTIONAL`, bit 1 `PAYLOAD_INLINE`, bits 2–31 reserved, must be zero).
//!
//! Sections are laid out after the table and are 8-byte aligned; padding is
//! zero-filled. Mandatory sections: `META`, `ARCH_DESC`, `TENSORS`.
//! `WEIGHTS` (concatenated embedded payload blocks) is known-optional: in
//! external mode it is absent and tensor offsets are zero.
//!
//! # Payload verification
//!
//! The reference reader verifies the CRC of every section it reads (§9 item
//! 6) and, in embedded mode, additionally CRC-checks each tensor payload
//! against the tensor directory (spec §3.3). Payload bytes are read
//! transiently and are never retained beyond the check; nothing here
//! exposes weight bytes to callers — the inventory is names, shapes,
//! dtypes, layouts and quantisation parameters only.
//!
//! # Provisional choices recorded (spec is a draft)
//!
//! * dtype ids: `1` f32 · `2` f16 · `3` bf16 · `4` i8 · `5` u8 · `6` i32 · `7` f64.
//! * quantisation scheme ids as listed above; id `0` means *none* (raw
//!   element, `size == shape_volume × element_width`).
//! * architecture ids `1` (decoder-only transformer, synthetic tiny) and `2`
//!   (decoder-only transformer, §4-shaped small) are supported. Id `2` was
//!   added by the P6-A1 addendum (2026-11-14); id `3` (ratified for NOVA-1 —
//!   ADR-0031 REV1, 2026-12-06; broader Qwen2.5 compatibility unverified)
//!   added by the NOVA-1 integration addendum (2026-11-16).
//!   Ids `4`… remain unsupported and are rejected with `NOVA8007`.
//! * an absent architecture descriptor is reported with `NOVA8007` (the
//!   architecture cannot be known, let alone supported); any other absent
//!   mandatory section is reported with `NOVA8009`.
//! * an unknown mandatory section is reported with `NOVA8009` (the nearest
//!   registered mandatory-section family; sub-codes are provisional at this
//!   stage per `MODEL_FORMAT_SPEC.md` §8.3).

use std::fs;
use std::io::{Read as IoRead, Seek as IoSeek, SeekFrom};
use std::path::Path;

use nova_ir::crc32c::{crc32c_finish, crc32c_step, RAW_CRC_INIT};

use crate::{
    crc32c, declared_footprint, dtype_byte_width, fused_verify_embedded, partition_sections,
    parse_section_table, ranges_are_offset_monotone, ranges_are_walkable, scan_embedded_ranges, slice_at,
    verify_section_checksums, Cursor, FormatError, SectionInfo,
};

/// The only format major version this reader supports.
pub const FORMAT_MAJOR: u16 = 1;

/// The architecture id of the first supported architecture (decoder-only Transformer, synthetic tiny).
pub const ARCHITECTURE_DECODER_ONLY_TRANSFORMER: u32 = 1;
/// The architecture id of the §4-shaped small architecture (P6-A1 addendum).
pub const ARCHITECTURE_DECODER_ONLY_TRANSFORMER_SMALL: u32 = 2;
/// The architecture id of the Qwen2.5 decoder-only fine-tunes served by this project (NOVA-1).
///
/// Architecture ID 3 is ratified for NOVA-1; broader model compatibility remains
/// unverified unless separately established.
pub const ARCHITECTURE_QWEN2P5_DECODER_ONLY: u32 = 3;

/// Tensor element storage types (`MODEL_FORMAT_SPEC.md` §3.3), with the provisional ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    /// `1` — 4 bytes.
    F32,
    /// `2` — 2 bytes.
    F16,
    /// `3` — 2 bytes.
    Bf16,
    /// `4` — 1 byte.
    I8,
    /// `5` — 1 byte.
    U8,
    /// `6` — 4 bytes.
    I32,
    /// `7` — 8 bytes.
    F64,
}

impl TensorDType {
    /// The wire id (`u16`).
    pub fn as_u16(self) -> u16 {
        match self {
            TensorDType::F32 => 1,
            TensorDType::F16 => 2,
            TensorDType::Bf16 => 3,
            TensorDType::I8 => 4,
            TensorDType::U8 => 5,
            TensorDType::I32 => 6,
            TensorDType::F64 => 7,
        }
    }

    /// The element width in bytes.
    pub fn byte_width(self) -> u64 {
        dtype_byte_width(self.as_u16()).expect("every TensorDType variant has a width")
    }

    /// The wire name, e.g. `f32`.
    pub fn name(self) -> &'static str {
        match self {
            TensorDType::F32 => "f32",
            TensorDType::F16 => "f16",
            TensorDType::Bf16 => "bf16",
            TensorDType::I8 => "i8",
            TensorDType::U8 => "u8",
            TensorDType::I32 => "i32",
            TensorDType::F64 => "f64",
        }
    }

    fn from_u16(id: u16) -> Option<Self> {
        match id {
            1 => Some(TensorDType::F32),
            2 => Some(TensorDType::F16),
            3 => Some(TensorDType::Bf16),
            4 => Some(TensorDType::I8),
            5 => Some(TensorDType::U8),
            6 => Some(TensorDType::I32),
            7 => Some(TensorDType::F64),
            _ => None,
        }
    }
}

/// The architecture descriptor block (`ARCH_DESC`, exactly 40 bytes).
///
/// Payload (all little-endian): `block_count` u32 | `head_count` u32 |
/// `head_dim` u32 | `kv_head_count` u32 | `ffn_width` u32 | `norm_type`
/// u16 | `position_type` u16 | `vocab_size` u32 | `tying_flags` u32 |
/// `quant_scheme_id` u16 | 6 bytes of zero padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchitectureDescriptor {
    /// Number of Transformer blocks.
    pub block_count: u32,
    /// Number of attention heads.
    pub head_count: u32,
    /// Dimension of each head.
    pub head_dim: u32,
    /// Number of key/value heads (for grouped-query attention).
    pub kv_head_count: u32,
    /// Feed-forward width.
    pub ffn_width: u32,
    /// Normalisation type id (provisional: `1` RMSNorm · `2` LayerNorm).
    pub norm_type: u16,
    /// Position encoding type id (provisional: `1` RoPE).
    pub position_type: u16,
    /// Vocabulary size this architecture was built for.
    pub vocab_size: u32,
    /// Embedding-tying flags (bit 0 ties embeddings with the LM head).
    pub tying_flags: u32,
    /// The quantisation scheme id recorded in the descriptor (must match the header).
    pub quant_scheme_id: u16,
}

/// The quantisation parameters block of a tensor directory entry (16 bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantParams {
    /// Quantisation scale (1.0 when the scheme is `none`).
    pub scale: f32,
    /// Quantisation zero point (0.0 when the scheme is `none`).
    pub zero_point: f32,
    /// Quantisation group size (0 when the scheme is `none`).
    pub group_size: u32,
    /// Scheme-specific flags, stored raw.
    pub flags: u32,
}

/// One entry of the tensor directory — name, dtype, shape, layout and
/// quantisation parameters, plus the declared payload location and checksum.
///
/// The payload bytes are never retained by this inventory.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// The tensor name (NUL padding removed), e.g. `layers.0.attn.weight`.
    pub name: String,
    /// The element storage type.
    pub dtype: TensorDType,
    /// The static rank (`D`, the number of dimensions). Always ≥ 1.
    pub rank: u32,
    /// Dimension sizes, row-major order.
    pub shape: Vec<u64>,
    /// Layout id (`0` row-major contiguous · `1` blocked · `2` panel).
    pub layout: u32,
    /// Strides in elements, consistent with `layout` (validated for layout 0).
    pub strides: Vec<u64>,
    /// The quantisation parameters recorded for this tensor.
    pub quant: QuantParams,
    /// Absolute offset of the payload, or `0` in external-reference mode.
    pub offset: u64,
    /// Declared payload size in bytes.
    pub size: u64,
    /// CRC32C over the payload bytes (the declared value; verified on read).
    pub checksum: u32,
}

/// Reader limits — configuration, not format constants (spec §10 item 6).
/// The defaults are safety caps for this reader, not a claim about any model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReaderConfig {
    /// Refuse files larger than this.
    pub max_file_bytes: u64,
    /// Refuse any single section declaring more than this.
    pub max_declared_section_bytes: u64,
    /// Refuse more section table entries than this.
    pub max_section_count: u32,
    /// Refuse more tensor directory entries than this.
    pub max_tensor_count: u32,
    /// Refuse a longer `producer_toolchain` string than this.
    pub max_producer_toolchain_bytes: u32,
}

impl Default for ReaderConfig {
    fn default() -> Self {
        ReaderConfig {
            max_file_bytes: 8 * 1024 * 1024 * 1024,
            max_declared_section_bytes: 1024 * 1024 * 1024,
            max_section_count: 1024,
            max_tensor_count: 1_000_000,
            max_producer_toolchain_bytes: 4096,
        }
    }
}

/// The validated reference inventory of a `.nvm` file.
///
/// Everything a caller is allowed to know without loading weight bytes:
/// the header fields, the architecture descriptor, the tensor directory and
/// the section table. Payload bytes are not exposed.
#[derive(Debug, Clone)]
pub struct ModelInventory {
    /// Format major version (always `1` for this reader).
    pub format_major: u16,
    /// Format minor version as recorded.
    pub format_minor: u16,
    /// `true` when the file declares embedded weights (header flags bit 0).
    pub embedded_weights: bool,
    /// The producing toolchain string from the header.
    pub producer_toolchain: String,
    /// The architecture family id from the header.
    pub architecture_id: u32,
    /// Total scalar parameter count declared by the file (cross-checked).
    pub parameter_count: u64,
    /// Number of tensor directory entries (cross-checked).
    pub tensor_count: u32,
    /// The quantisation scheme id from the header.
    pub quant_scheme_id: u16,
    /// Length of the META payload in bytes (the payload itself is not exposed).
    pub meta_length: u32,
    /// The architecture descriptor block.
    pub architecture: ArchitectureDescriptor,
    /// The tensor directory.
    pub tensors: Vec<TensorInfo>,
    /// The section table, in file order (all sections, including skipped names).
    pub sections: Vec<SectionInfo>,
    /// Unknown optional sections that were not read or CRC-checked.
    pub skipped_optional_sections: Vec<String>,
    /// Sum of declared bytes: header + table + all section payloads.
    pub declared_footprint: u64,
    /// FNV-1a-64 of the embedded payload sequence in directory order,
    /// computed during the single verification pass when the directory
    /// order is file-offset monotone (the FNV fold). `None` when the fold
    /// was not applied (legacy path) or the container carries no embedded
    /// payload — callers fall back to `weights_fingerprint`.
    pub weights_fnv: Option<u64>,
}

const KNOWN_MANDATORY: &[&str] = &["META", "ARCH_DESC", "TENSORS"];
const KNOWN_OPTIONAL: &[&str] = &["WEIGHTS"];

impl ModelInventory {
    /// Open a `.nvm` file with the default reader limits and validate it.
    ///
    /// Reads exactly the one file named by `path` (see the crate-level
    /// documentation for the `std::fs` sanction). Payloads are read
    /// transiently for CRC verification and are never retained.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        Self::open_with_config(path, &ReaderConfig::default())
    }

    /// Open a `.nvm` file with explicit reader limits.
    pub fn open_with_config(path: impl AsRef<Path>, config: &ReaderConfig) -> Result<Self, FormatError> {
        let metadata = fs::metadata(path.as_ref()).map_err(|e| {
            FormatError::new(
                "NOVA8003",
                format!("container cannot be opened ({} bytes unavailable): {e}", path.as_ref().display()),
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
        // --- Header: magic, major version, endianness marker. ---
        if file.len() < 16 {
            return Err(FormatError::new(
                "NOVA8003",
                format!("file is {} bytes, shorter than the fixed header prefix", file.len()),
            ));
        }
        if &file[0..4] != b"NVM\x01" {
            return Err(FormatError::new("NOVA8001", "file does not carry the NVM\\x01 magic and version byte"));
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
        if flags & !0x1 != 0 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("header flags {flags:#010x} carry reserved bits set (only bit 0 EMBEDDED_WEIGHTS is defined)"),
            ));
        }
        let embedded_weights = flags & 0x1 != 0;

        // --- producer_toolchain, then the rest of the header fields. ---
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

        let architecture_id = head.u32()?;
        let parameter_count = head.u64()?;
        let tensor_count = head.u32()?;
        let quant_scheme_id = head.u16()?;
        let metadata_length = head.u32()?;
        let header_length = head.u32()?;
        let section_table_offset = head.u64()?;
        let section_count = head.u32()?;
        let header_checksum = head.u32()?;
        let checksum_offset = head.position() - 4;

        // --- Header CRC: the very first integrity gate (§8.1 item 9, header scope). ---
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

        // --- Header geometry. ---
        if (header_length as u64) < (checksum_offset + 4) as u64 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("header_length {header_length} is smaller than the header checksum field end {}", checksum_offset + 4),
            ));
        }
        if (header_length & 7) != 0 {
            return Err(FormatError::new(
                "NOVA8010",
                format!("header_length {header_length} is not 8-byte aligned"),
            ));
        }
        if header_length as u64 > file.len() as u64 {
            return Err(FormatError::new(
                "NOVA8003",
                format!("header_length {header_length} exceeds the file size {}", file.len()),
            ));
        }
        if file[checksum_offset + 4..header_length as usize]
            .iter()
            .any(|&b| b != 0)
        {
            return Err(FormatError::new(
                "NOVA8005",
                "header padding between the checksum field and header_length is not zero-filled",
            ));
        }
        if section_table_offset < header_length as u64 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("section table offset {section_table_offset} precedes the end of the header ({header_length})"),
            ));
        }

        // --- Declared quantisation and architecture. ---
        if quant_scheme_id > 3 {
            return Err(FormatError::new(
                "NOVA8008",
                format!("quantisation scheme id {quant_scheme_id} is not supported (0 none, 1 int8_sym, 2 int4_sym_g128, 3 int4_affine_g64)"),
            ));
        }
        if architecture_id != ARCHITECTURE_DECODER_ONLY_TRANSFORMER
            && architecture_id != ARCHITECTURE_DECODER_ONLY_TRANSFORMER_SMALL
            && architecture_id != ARCHITECTURE_QWEN2P5_DECODER_ONLY
        {
            return Err(FormatError::new(
                "NOVA8007",
                format!(
                    "architecture id {architecture_id} is not supported by this reader (supported: {ARCHITECTURE_DECODER_ONLY_TRANSFORMER}, {ARCHITECTURE_DECODER_ONLY_TRANSFORMER_SMALL}, {ARCHITECTURE_QWEN2P5_DECODER_ONLY})"
                ),
            ));
        }
        if tensor_count > config.max_tensor_count {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor count {tensor_count} exceeds the reader maximum {}", config.max_tensor_count),
            ));
        }

        // --- Section table. ---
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
        let footprint = declared_footprint(&sections, table_bytes, header_length as u64);
        let all_sections = sections.clone();

        // --- Mandatory/known/unknown. ---
        let (known, skipped_optional_sections) = partition_sections(
            sections,
            KNOWN_MANDATORY,
            KNOWN_OPTIONAL,
            |name| {
                if name == "ARCH_DESC" {
                    "NOVA8007"
                } else {
                    "NOVA8009"
                }
            },
        )?;

        // --- CRC verification of every known section (unknown optional ones
        // are skipped, not read). When the embedded-tensor geometry allows
        // it (disjoint ranges, each fully inside one mandatory section),
        // the payload bytes are walked ONCE — per-tensor CRCs are computed
        // and each mandatory section CRC is derived by exact GF(2)
        // combination. Otherwise the previous two-pass verification runs
        // verbatim. Both paths keep the same refusal order (sections in
        // table order, then tensors in directory order) and the same codes.
        let precomputed: Option<(Vec<u32>, u64)> = (|| {
            if !embedded_weights {
                return None; // external-reference containers carry no payload CRCs
            }
            let tensors_section = known.iter().find(|s| s.name == "TENSORS")?;
            let directory = slice_at(file, tensors_section.offset, tensors_section.size).ok()?;
            let ranges = scan_embedded_ranges(directory, file.len() as u64)?;
            if !ranges_are_walkable(&ranges, &known, file.len() as u64) {
                return None;
            }
            // The FNV fold hashes the payload sequence in directory order
            // inside the verification pass; that requires the directory
            // order to be file-offset monotone. Containers whose directory
            // is unsorted fall back to the legacy path with the standalone
            // fingerprint — acceptance behaviour is unchanged.
            if !ranges_are_offset_monotone(&ranges) {
                return None;
            }
            fused_verify_embedded(file, &known, &ranges).ok()
        })();
        let weights_fnv: Option<u64> = precomputed.as_ref().map(|(_, fnv)| *fnv);
        let precomputed_tensor_crcs: Option<&[u32]> = precomputed.as_ref().map(|(crcs, _)| crcs.as_slice());
        if precomputed_tensor_crcs.is_none() {
            verify_section_checksums(file, &known)?;
        }

        // --- META payload: length must match the header cross-reference. ---
        let meta = known.iter().find(|s| s.name == "META").expect("META presence enforced");
        if meta.size != metadata_length as u64 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("META section size {} does not match metadata_length {metadata_length}", meta.size),
            ));
        }

        // --- ARCH_DESC payload. ---
        let arch_section = known.iter().find(|s| s.name == "ARCH_DESC").expect("ARCH_DESC presence enforced");
        let arch_bytes = slice_at(file, arch_section.offset, arch_section.size)?;
        let architecture = parse_architecture_descriptor(arch_bytes, quant_scheme_id)?;

        // --- TENSORS payload. ---
        let tensors_section = known.iter().find(|s| s.name == "TENSORS").expect("TENSORS presence enforced");
        let tensors_bytes = slice_at(file, tensors_section.offset, tensors_section.size)?;
        let tensors = parse_tensor_directory(
            tensors_bytes,
            file,
            embedded_weights,
            tensor_count,
            parameter_count,
            quant_scheme_id,
            precomputed_tensor_crcs,
        )?;

        Ok(ModelInventory {
            weights_fnv,
            format_major,
            format_minor,
            embedded_weights,
            producer_toolchain,
            architecture_id,
            parameter_count,
            tensor_count,
            quant_scheme_id,
            meta_length: metadata_length,
            architecture,
            tensors,
            sections: all_sections,
            skipped_optional_sections,
            declared_footprint: footprint,
        })
    }
}

fn parse_architecture_descriptor(
    bytes: &[u8],
    header_quant_scheme_id: u16,
) -> Result<ArchitectureDescriptor, FormatError> {
    if bytes.len() != 40 {
        return Err(FormatError::new(
            "NOVA8005",
            format!("ARCH_DESC is {} bytes; exactly 40 are required", bytes.len()),
        ));
    }
    if bytes[34..].iter().any(|&b| b != 0) {
        return Err(FormatError::new(
            "NOVA8005",
            "ARCH_DESC padding bytes (34..40) are not zero-filled",
        ));
    }
    let mut cur = Cursor::new(bytes);
    let block_count = cur.u32()?;
    let head_count = cur.u32()?;
    let head_dim = cur.u32()?;
    let kv_head_count = cur.u32()?;
    let ffn_width = cur.u32()?;
    let norm_type = cur.u16()?;
    let position_type = cur.u16()?;
    let vocab_size = cur.u32()?;
    let tying_flags = cur.u32()?;
    let quant_scheme_id = cur.u16()?;
    if vocab_size == 0 {
        return Err(FormatError::new(
            "NOVA8005",
            "ARCH_DESC declares vocab_size 0",
        ));
    }
    if quant_scheme_id != header_quant_scheme_id {
        return Err(FormatError::new(
            "NOVA8005",
            format!(
                "ARCH_DESC quant_scheme_id {quant_scheme_id} does not match the header's {header_quant_scheme_id}"
            ),
        ));
    }
    Ok(ArchitectureDescriptor {
        block_count,
        head_count,
        head_dim,
        kv_head_count,
        ffn_width,
        norm_type,
        position_type,
        vocab_size,
        tying_flags,
        quant_scheme_id,
    })
}

fn parse_tensor_directory(
    directory: &[u8],
    file: &[u8],
    embedded_weights: bool,
    declared_tensor_count: u32,
    declared_parameter_count: u64,
    quant_scheme_id: u16,
    precomputed_crcs: Option<&[u32]>,
) -> Result<Vec<TensorInfo>, FormatError> {
    let mut cur = Cursor::new(directory);
    let mut tensors = Vec::new();
    let mut volume_sum: u64 = 0;

    while cur.remaining() > 0 {
        let name_field = cur.take(32)?;
        let name_end = name_field.iter().position(|&b| b == 0).unwrap_or(32);
        let name_bytes = &name_field[..name_end];
        if name_bytes.is_empty() {
            return Err(FormatError::new("NOVA8005", "tensor directory entry carries an empty name"));
        }
        if !name_bytes.iter().all(|&b| (0x21..=0x7e).contains(&b)) {
            return Err(FormatError::new(
                "NOVA8005",
                "tensor directory entry carries a non-printable-ASCII name",
            ));
        }
        let name = String::from_utf8(name_bytes.to_vec())
            .map_err(|_| FormatError::new("NOVA8005", "tensor directory name is not valid UTF-8"))?;

        let dtype_id = cur.u16()?;
        let rank = cur.u32()?;
        if rank == 0 || rank > 8 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor {name:?} declares rank {rank}; rank must be between 1 and 8"),
            ));
        }
        let dtype = TensorDType::from_u16(dtype_id).ok_or_else(|| {
            FormatError::new(
                "NOVA8005",
                format!("tensor {name:?} declares unknown element type id {dtype_id}"),
            )
        })?;

        let mut shape = Vec::with_capacity(rank as usize);
        let mut volume: u64 = 1;
        for _ in 0..rank {
            let dim = cur.u64()?;
            if dim == 0 {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {name:?} declares a zero-sized dimension"),
                ));
            }
            volume = volume
                .checked_mul(dim)
                .ok_or_else(|| FormatError::new("NOVA8006", format!("tensor {name:?} shape volume overflowed")))?;
            shape.push(dim);
        }
        let layout = cur.u32()?;
        if layout > 2 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor {name:?} declares unknown layout id {layout}"),
            ));
        }
        let mut strides = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            strides.push(cur.u64()?);
        }
        if layout == 0 {
            // Row-major contiguous: stride[i] = product of shape[i+1..].
            let mut expected = vec![1u64; rank as usize];
            for i in (0..rank as usize - 1).rev() {
                expected[i] = expected[i + 1]
                    .checked_mul(shape[i + 1])
                    .ok_or_else(|| FormatError::new("NOVA8006", format!("tensor {name:?} stride arithmetic overflowed")))?;
            }
            if strides != expected {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor {name:?} declares strides inconsistent with row-major layout 0"),
                ));
            }
        }

        let scale = cur.f32()?;
        let zero_point = cur.f32()?;
        let group_size = cur.u32()?;
        let quant_flags = cur.u32()?;
        let offset = cur.u64()?;
        let size = cur.u64()?;
        let checksum = cur.u32()?;

        // --- Declared size vs shape volume × element width (§8.1 item 10). ---
        let width = dtype.byte_width();
        let expected_bytes = match quant_scheme_id {
            0 => volume
                .checked_mul(width)
                .ok_or_else(|| FormatError::new("NOVA8006", format!("tensor {name:?} byte-size arithmetic overflowed")))?,
            1 => volume, // int8_sym: one byte per element
            2 | 3 => volume.div_ceil(2), // int4 schemes: packed, two elements per byte
            _ => {
                return Err(FormatError::new(
                    "NOVA8008",
                    format!("tensor {name:?} references unsupported quantisation scheme {quant_scheme_id}"),
                ))
            }
        };
        if size != expected_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor {name:?} declares size {size} but shape volume × element width gives {expected_bytes}"),
            ));
        }

        // --- Payload location and checksum. ---
        if embedded_weights {
            if (offset & 7) != 0 {
                return Err(FormatError::new(
                    "NOVA8010",
                    format!("tensor {name:?} payload offset {offset} is not 8-byte aligned"),
                ));
            }
            let computed = match precomputed_crcs {
                // The bounds scan already verified offset + size ≤ file.len();
                // the single-pass walk produced this CRC over the same bytes.
                Some(crcs) => crcs[tensors.len()],
                None => {
                    let payload = slice_at(file, offset, size)?;
                    crc32c(payload)
                }
            };
            if computed != checksum {
                return Err(FormatError::new(
                    "NOVA8004",
                    format!("tensor {name:?} payload checksum mismatch (declared {checksum:#010x}, computed {computed:#010x})"),
                ));
            }
        } else if offset != 0 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor {name:?} declares offset {offset} in external-reference mode; offset must be 0"),
            ));
        }

        volume_sum = volume_sum
            .checked_add(volume)
            .ok_or_else(|| FormatError::new("NOVA8006", "parameter count arithmetic overflowed"))?;

        if tensors.iter().any(|t: &TensorInfo| t.name == name) {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor directory carries duplicate name {name:?}"),
            ));
        }

        tensors.push(TensorInfo {
            name,
            dtype,
            rank,
            shape,
            layout,
            strides,
            quant: QuantParams {
                scale,
                zero_point,
                group_size,
                flags: quant_flags,
            },
            offset,
            size,
            checksum,
        });
    }

    // --- Embedded payloads must not overlap each other. ---
    if embedded_weights {
        let mut by_offset: Vec<&TensorInfo> = tensors.iter().collect();
        by_offset.sort_by_key(|t| t.offset);
        for pair in by_offset.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let a_end = a
                .offset
                .checked_add(a.size)
                .ok_or_else(|| FormatError::new("NOVA8006", format!("tensor {:?} offset + size overflowed", a.name)))?;
            if a_end > b.offset {
                return Err(FormatError::new(
                    "NOVA8005",
                    format!("tensor payloads {:?} and {:?} overlap", a.name, b.name),
                ));
            }
        }
    }

    if tensors.len() as u64 != declared_tensor_count as u64 {
        return Err(FormatError::new(
            "NOVA8005",
            format!("tensor directory holds {} entries but the header declares {declared_tensor_count}", tensors.len()),
        ));
    }
    if volume_sum != declared_parameter_count {
        return Err(FormatError::new(
            "NOVA8005",
            format!("tensor directory shape volumes sum to {volume_sum} but the header declares parameter_count {declared_parameter_count}"),
        ));
    }
    Ok(tensors)
}

/// Stream one byte range through a bounded buffer, returning its CRC-32C.
/// When `fnv` is supplied every byte is also folded into the running FNV-1a-64
/// state, reproducing the standalone weights fingerprint exactly.
fn stream_crc_range(
    file: &mut fs::File,
    file_len: u64,
    offset: u64,
    size: u64,
    mut fnv: Option<&mut u64>,
) -> Result<u32, FormatError> {
    let end = offset.checked_add(size).ok_or_else(|| {
        FormatError::new("NOVA8006", "range offset + size overflowed")
    })?;
    if end > file_len {
        return Err(FormatError::new(
            "NOVA8003",
            format!("declared range [{offset}, {end}) falls outside the file ({file_len} bytes)"),
        ));
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
    let mut buffer = vec![0u8; 64 * 1024];
    let mut remaining = size;
    let mut state = RAW_CRC_INIT;
    while remaining > 0 {
        let take = (buffer.len() as u64).min(remaining) as usize;
        file.read_exact(&mut buffer[..take])
            .map_err(|e| FormatError::new("NOVA8003", format!("range read failed: {e}")))?;
        for &byte in &buffer[..take] {
            state = crc32c_step(state, byte);
            if let Some(hash) = fnv.as_deref_mut() {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        remaining -= take as u64;
    }
    Ok(crc32c_finish(state))
}

/// Parse the small section-table slice with the same rules as the in-memory
/// reader, but checking ranges against the real file length instead of a
/// full-file image.
fn parse_section_table_streaming(
    table: &[u8],
    table_end: u64,
    file_len: u64,
    config: &ReaderConfig,
) -> Result<Vec<SectionInfo>, FormatError> {
    let mut sections = Vec::new();
    for (index, raw) in table.chunks_exact(40).enumerate() {
        let name_raw = &raw[0..16];
        let name_end = name_raw.iter().position(|&b| b == 0).unwrap_or(16);
        let name_bytes = &name_raw[..name_end];
        if name_bytes.is_empty() {
            return Err(FormatError::new("NOVA8005", format!("section entry {index} has an empty name")));
        }
        if !name_bytes.iter().all(|&b| (0x21..=0x7e).contains(&b)) {
            return Err(FormatError::new("NOVA8005", format!("section entry {index} has a non-printable name")));
        }
        let name = String::from_utf8(name_bytes.to_vec())
            .map_err(|_| FormatError::new("NOVA8005", "section name is not valid UTF-8"))?;
        let mut cur = Cursor::new(&raw[16..]);
        let offset = cur.u64()?;
        let size = cur.u64()?;
        let checksum = cur.u32()?;
        let flags = cur.u32()?;
        if flags & !0x3 != 0 {
            return Err(FormatError::new("NOVA8005", format!("section {name:?} carries reserved flags")));
        }
        if size > config.max_declared_section_bytes {
            return Err(FormatError::new("NOVA8005", format!("section {name:?} exceeds the declared-size maximum")));
        }
        if size > 0 && (offset & 7) != 0 {
            return Err(FormatError::new("NOVA8010", format!("section {name:?} payload offset is not 8-aligned")));
        }
        let end = offset.checked_add(size)
            .ok_or_else(|| FormatError::new("NOVA8006", "section range overflowed"))?;
        if end > file_len {
            return Err(FormatError::new("NOVA8003", format!("section {name:?} range falls outside the file")));
        }
        if offset < table_end {
            return Err(FormatError::new("NOVA8005", format!("section {name:?} starts inside the section table")));
        }
        sections.push(SectionInfo { name, offset, size, checksum, flags });
    }
    let mut by_offset: Vec<&SectionInfo> = sections.iter().collect();
    by_offset.sort_by_key(|s| s.offset);
    for pair in by_offset.windows(2) {
        if pair[0].end()? > pair[1].offset {
            return Err(FormatError::new("NOVA8005", "sections overlap"));
        }
    }
    Ok(sections)
}

impl ModelInventory {
    /// Validate a `.nvm` container with bounded memory. Only the header, the
    /// section table and the small metadata sections are retained; every
    /// section and tensor payload is streamed in 64 KiB chunks for CRC
    /// verification and never accumulated into a full-file image.
    ///
    /// `from_bytes` / `open_with_config` are deliberately untouched: the F16
    /// path keeps its byte-for-byte acceptance behaviour. This is an
    /// additional, opt-in reader used by the DART loader.
    pub fn validate_streaming(
        path: impl AsRef<Path>,
        config: &ReaderConfig,
    ) -> Result<Self, FormatError> {
        let mut file = fs::File::open(path.as_ref()).map_err(|e| {
            FormatError::new("NOVA8003", format!("container cannot be opened: {e}"))
        })?;
        let file_len = file.metadata().map_err(|e| {
            FormatError::new("NOVA8003", format!("container metadata unavailable: {e}"))
        })?.len();
        if file_len > config.max_file_bytes {
            return Err(FormatError::new(
                "NOVA8005",
                format!("file of {file_len} bytes exceeds the reader maximum {}", config.max_file_bytes),
            ));
        }

        // --- Header prefix: magic/version/flags/endianness, then tool_len. ---
        let mut prefix16 = [0u8; 16];
        file.read_exact(&mut prefix16)
            .map_err(|e| FormatError::new("NOVA8003", format!("header prefix read failed: {e}")))?;
        if &prefix16[0..4] != b"NVM\x01" {
            return Err(FormatError::new("NOVA8001", "file does not carry the NVM\\x01 magic and version byte"));
        }
        if &prefix16[12..16] != b"\x01\x02\x03\x04" {
            return Err(FormatError::new("NOVA8001", "endianness marker is not exactly 01 02 03 04"));
        }
        let format_major = u16::from_le_bytes([prefix16[4], prefix16[5]]);
        let format_minor = u16::from_le_bytes([prefix16[6], prefix16[7]]);
        let flags = u32::from_le_bytes([prefix16[8], prefix16[9], prefix16[10], prefix16[11]]);
        if format_major != FORMAT_MAJOR {
            return Err(FormatError::new("NOVA8002", format!("format major version {format_major} is not supported")));
        }
        if flags & !0x1 != 0 {
            return Err(FormatError::new("NOVA8005", "header flags carry reserved bits set"));
        }
        let embedded_weights = flags & 0x1 != 0;

        let mut tool_len_bytes = [0u8; 4];
        file.read_exact(&mut tool_len_bytes)
            .map_err(|e| FormatError::new("NOVA8003", format!("toolchain length read failed: {e}")))?;
        let tool_len = u32::from_le_bytes(tool_len_bytes) as usize;
        if tool_len as u32 > config.max_producer_toolchain_bytes {
            return Err(FormatError::new("NOVA8005", "producer_toolchain exceeds the reader maximum"));
        }
        let prefix_len = 20usize + tool_len + 42;
        if prefix_len as u64 > file_len {
            return Err(FormatError::new("NOVA8003", "file is shorter than its declared header"));
        }
        let mut prefix = vec![0u8; prefix_len];
        prefix[..16].copy_from_slice(&prefix16);
        prefix[16..20].copy_from_slice(&tool_len_bytes);
        file.seek(SeekFrom::Start(20)).map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
        file.read_exact(&mut prefix[20..])
            .map_err(|e| FormatError::new("NOVA8003", format!("header read failed: {e}")))?;

        let mut cur = Cursor::new(&prefix);
        let _magic = cur.take(4)?;
        let _major = cur.u16()?;
        let _minor = cur.u16()?;
        let _flags = cur.u32()?;
        let _endian = cur.take(4)?;
        let _declared_tool_len = cur.u32()?;
        let tool = cur.take(tool_len)?;
        let producer_toolchain = String::from_utf8(tool.to_vec())
            .map_err(|_| FormatError::new("NOVA8005", "producer_toolchain is not valid UTF-8"))?;
        let architecture_id = cur.u32()?;
        let parameter_count = cur.u64()?;
        let tensor_count = cur.u32()?;
        let quant_scheme_id = cur.u16()?;
        let metadata_length = cur.u32()?;
        let header_length = cur.u32()?;
        let section_table_offset = cur.u64()?;
        let section_count = cur.u32()?;
        let header_checksum = cur.u32()?;
        let checksum_offset = cur.position() - 4;

        let computed_header = crate::crc32c(&prefix[..checksum_offset]);
        if computed_header != header_checksum {
            return Err(FormatError::new(
                "NOVA8004",
                format!("header checksum mismatch (declared {header_checksum:#010x}, computed {computed_header:#010x})"),
            ));
        }
        if header_length as u64 > file_len {
            return Err(FormatError::new("NOVA8003", "header_length exceeds the file size"));
        }
        // Header padding is bounded by header_length (small) — stream it.
        let padding_start = checksum_offset + 4;
        if header_length as usize > padding_start {
            let mut pad = vec![0u8; 64 * 1024];
            let mut pos = padding_start as u64;
            while pos < header_length as u64 {
                let take = (pad.len() as u64).min(header_length as u64 - pos) as usize;
                file.seek(SeekFrom::Start(pos)).map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
                file.read_exact(&mut pad[..take])
                    .map_err(|e| FormatError::new("NOVA8003", format!("header padding read failed: {e}")))?;
                if pad[..take].iter().any(|&b| b != 0) {
                    return Err(FormatError::new("NOVA8005", "header padding is not zero-filled"));
                }
                pos += take as u64;
            }
        }

        let table_bytes = (section_count as u64).checked_mul(40)
            .ok_or_else(|| FormatError::new("NOVA8006", "section count * 40 overflowed"))?;
        let table_end = section_table_offset.checked_add(table_bytes)
            .ok_or_else(|| FormatError::new("NOVA8006", "section table range overflowed"))?;
        if table_end > file_len {
            return Err(FormatError::new("NOVA8003", "section table falls outside the file"));
        }
        let mut table = vec![0u8; table_bytes as usize];
        file.seek(SeekFrom::Start(section_table_offset))
            .map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
        file.read_exact(&mut table)
            .map_err(|e| FormatError::new("NOVA8003", format!("section table read failed: {e}")))?;
        let sections = parse_section_table_streaming(&table, table_end, file_len, config)?;
        let (known, skipped_optional_sections) = partition_sections(
            sections.clone(), KNOWN_MANDATORY, KNOWN_OPTIONAL,
            |name| if name == "ARCH_DESC" { "NOVA8007" } else { "NOVA8009" },
        )?;

        // Every known section CRC is verified by a bounded read.
        for section in &known {
            let crc = stream_crc_range(&mut file, file_len, section.offset, section.size, None)?;
            if crc != section.checksum {
                return Err(FormatError::new(
                    "NOVA8004",
                    format!("section {:?} checksum mismatch", section.name),
                ));
            }
        }
        let footprint = declared_footprint(&sections, table_bytes, header_length as u64);

        let meta = known.iter().find(|s| s.name == "META").expect("META presence enforced");
        if meta.size != metadata_length as u64 {
            return Err(FormatError::new("NOVA8005", "META section size does not match metadata_length"));
        }
        // The META payload is already covered by the section CRC walk; its
        // bytes are intentionally not retained.
        let _ = meta.size;

        let arch_section = known.iter().find(|s| s.name == "ARCH_DESC").expect("ARCH_DESC presence enforced");
        let mut arch_bytes = vec![0u8; arch_section.size as usize];
        file.seek(SeekFrom::Start(arch_section.offset))
            .map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
        file.read_exact(&mut arch_bytes)
            .map_err(|e| FormatError::new("NOVA8003", format!("ARCH_DESC read failed: {e}")))?;
        let architecture = parse_architecture_descriptor(&arch_bytes, quant_scheme_id)?;

        let tensors_section = known.iter().find(|s| s.name == "TENSORS").expect("TENSORS presence enforced");
        let mut directory = vec![0u8; tensors_section.size as usize];
        file.seek(SeekFrom::Start(tensors_section.offset))
            .map_err(|e| FormatError::new("NOVA8003", format!("seek failed: {e}")))?;
        file.read_exact(&mut directory)
            .map_err(|e| FormatError::new("NOVA8003", format!("TENSORS read failed: {e}")))?;

        // Lightweight range scan: collect each tensor's (offset, size) so the
        // payloads can be verified in a streaming pass. The authoritative
        // parse (names, shapes, strides, counts, checksums) still runs below.
        let mut range_cur = Cursor::new(&directory);
        let mut ranges = Vec::new();
        while range_cur.remaining() > 0 {
            range_cur.take(32)?;
            let dtype_id = range_cur.u16()?;
            if TensorDType::from_u16(dtype_id).is_none() {
                return Err(FormatError::new("NOVA8005", "tensor directory declares an unknown element type"));
            }
            let rank = range_cur.u32()? as usize;
            if rank == 0 || rank > 8 {
                return Err(FormatError::new("NOVA8005", "tensor rank outside 1..8"));
            }
            range_cur.take(rank * 8)?; // shape
            range_cur.take(4)?;        // layout
            range_cur.take(rank * 8)?; // strides
            range_cur.take(16)?;       // scale, zero_point, group_size, flags
            let offset = range_cur.u64()?;
            let size = range_cur.u64()?;
            let _declared_crc = range_cur.u32()?;
            ranges.push((offset, size));
        }

        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        let mut tensor_crcs = Vec::with_capacity(ranges.len());
        for &(offset, size) in &ranges {
            let fold = if embedded_weights { Some(&mut fnv) } else { None };
            tensor_crcs.push(stream_crc_range(&mut file, file_len, offset, size, fold)?);
        }
        let tensors = parse_tensor_directory(
            &directory,
            &[], // never touched when precomputed CRCs are supplied
            embedded_weights,
            tensor_count,
            parameter_count,
            quant_scheme_id,
            Some(&tensor_crcs),
        )?;

        Ok(ModelInventory {
            weights_fnv: if embedded_weights { Some(fnv) } else { None },
            format_major,
            format_minor,
            embedded_weights,
            producer_toolchain,
            architecture_id,
            parameter_count,
            tensor_count,
            quant_scheme_id,
            meta_length: metadata_length,
            architecture,
            tensors,
            sections,
            skipped_optional_sections,
            declared_footprint: footprint,
        })
    }
}
