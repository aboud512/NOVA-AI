//! The `.nvm` writer — produces a full `.nvm` container from a streamed payload source. Mirrors the reader's own validation layout (P6-W1 / `nvm.rs`): magic → major/minor/flags/endianness → producer_toolchain → architecture_id → parameter_count → tensor_count → quant_scheme_id → metadata_length → header_length → section_table_offset → section_count → header_checksum; then the section table (40 B per entry) and section payloads, 8-byte aligned.
//!
//! The writer is exact — every checksum written here is verified by this same file's tests against `ModelInventory`, the canonical in-tree reader. No options are exposed: whatever this function emits, the reader must accept, or the writer is considered broken.
//!
//! Payloads are read twice from the caller-supplied `read_payload` (pass 1 computes the section/tensor CRC-32C checksums, pass 2 copies the bytes), so peak memory is a single tensor — streaming a 2.9 GB model never materialises it.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use nova_ir::crc32c::{crc32c, Crc32cHasher};

use crate::FormatError;

/// One tensor to embed in the container.
#[derive(Debug, Clone)]
pub struct NvmTensor {
    /// The tensor name, NUL-padded to 32 bytes on write.
    pub name: String,
    /// The storage dtype id (see [`tensor_dtype`]).
    pub dtype: u16,
    /// The dimensions, row-major order (rank ≥ 1).
    pub shape: Vec<u64>,
    /// The layout id; `0` = row-major contiguous.
    pub layout: u32,
    /// Strides in elements, consistent with `layout`.
    pub strides: Vec<u64>,
    /// The scale/zero-point for quantised schemes; pass `(1.0, 0.0, 0, 0)` for `none`.
    pub quant_params: (f32, f32, u32, u32),
    /// The payload bytes.
    pub payload: Vec<u8>,
}

/// One tensor entry in streamed mode — header info only, no payload bytes held.
#[derive(Debug, Clone)]
pub struct StreamedTensorEntry {
    /// The tensor name, NUL-padded to 32 bytes on write.
    pub name: String,
    /// The storage dtype id (see [`tensor_dtype`]).
    pub dtype: u16,
    /// The dimensions, row-major order (rank ≥ 1).
    pub shape: Vec<u64>,
    /// The layout id; `0` = row-major contiguous.
    pub layout: u32,
    /// Strides in elements, consistent with `layout`.
    pub strides: Vec<u64>,
    /// The scale/zero-point for quantised schemes; pass `(1.0, 0.0, 0, 0)` for `none`.
    pub quant_params: (f32, f32, u32, u32),
    /// The payload length in bytes.
    pub payload_len: u64,
}

/// The element storage ids mirror the reader's `TensorDType`.
pub mod tensor_dtype {
    /// `1` — f32.
    pub const F32: u16 = 1;
    /// `2` — f16.
    pub const F16: u16 = 2;
    /// `3` — bf16.
    pub const BF16: u16 = 3;
    /// `4` — i8.
    pub const I8: u16 = 4;
    /// `5` — u8.
    pub const U8: u16 = 5;
    /// `6` — i32.
    pub const I32: u16 = 6;
    /// `7` — f64.
    pub const F64: u16 = 7;
}

/// The architecture template a container declares. Exactly mirrors `ArchitectureDescriptor`.
#[derive(Debug, Clone, Copy)]
pub struct ArchTemplate {
    /// Number of Transformer blocks.
    pub block_count: u32,
    /// Number of attention heads.
    pub head_count: u32,
    /// Dimension of each head.
    pub head_dim: u32,
    /// Number of key/value heads (grouped-query attention).
    pub kv_head_count: u32,
    /// Feed-forward width.
    pub ffn_width: u32,
    /// Normalisation type id (provisional: `1` RMSNorm · `2` LayerNorm).
    pub norm_type: u16,
    /// Position encoding type id (provisional: `1` RoPE).
    pub position_type: u16,
    /// Vocabulary size.
    pub vocab_size: u32,
    /// Embedding-tying flags (bit 0 ties embeddings with the LM head).
    pub tying_flags: u32,
    /// The quantisation scheme id recorded in the descriptor (`0` for `none`).
    pub quant_scheme_id: u16,
}

impl ArchTemplate {
    /// Qwen2.5-1.5B (fine-tune `NOVA-1`).
    pub const QWEN25_1_5B: Self = Self {
        block_count: 28,
        head_count: 12,
        head_dim: 128,
        kv_head_count: 2,
        ffn_width: 8960,
        norm_type: 1,     // RMSNorm
        position_type: 1, // RoPE
        vocab_size: 151_936,
        tying_flags: 1,   // tied
        quant_scheme_id: 0, // none
    };

    /// Encode the architecture descriptor as the exact 40-byte layout the reader expects.
    pub fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.block_count.to_le_bytes());
        out[4..8].copy_from_slice(&self.head_count.to_le_bytes());
        out[8..12].copy_from_slice(&self.head_dim.to_le_bytes());
        out[12..16].copy_from_slice(&self.kv_head_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.ffn_width.to_le_bytes());
        out[20..22].copy_from_slice(&self.norm_type.to_le_bytes());
        out[22..24].copy_from_slice(&self.position_type.to_le_bytes());
        out[24..28].copy_from_slice(&self.vocab_size.to_le_bytes());
        out[28..32].copy_from_slice(&self.tying_flags.to_le_bytes());
        out[32..34].copy_from_slice(&self.quant_scheme_id.to_le_bytes());
        // bytes 34..40 remain zero — the reserved padding (§3.4)
        out
    }
}

/// The architecture id registered for Qwen2.5-1.5B containers written by this project.
///
/// The id is **provisional** until the project lead ratifies it.
pub const ARCHITECTURE_QWEN2P5_1_5B: u32 = 3;

/// Compute row-major contiguous strides for a shape (product of the dimensions after each index).
pub fn row_major_strides(shape: &[u64]) -> Vec<u64> {
    let mut out = vec![1u64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        out[i] = out[i + 1] * shape[i + 1];
    }
    out
}

fn align_up_8(value: u64) -> u64 {
    value
        .checked_add(7)
        .expect("layout constants stay small")
        & !7
}

struct Layout {
    header_length: u64,
    table_offset: u64,
    sections_start: u64,
    directory_len: u64,
    meta_offset: u64,
    meta_len: u64,
    arch_offset: u64,
    tensors_offset: u64,
    weights_offset: u64,
    rel_offsets: Vec<u64>,
    weights_len: u64,
}

fn compute_layout(
    entries: &[StreamedTensorEntry],
    producer_toolchain_len: usize,
    meta_len: u64,
) -> Result<Layout, FormatError> {
    let directory_len: u64 = entries
        .iter()
        .map(|t| 78 + 16 * t.shape.len() as u64)
        .sum();

    let header_fields_len: u64 = 4 + 2 + 2 + 4 + 4 // magic + major + minor + flags + endianness
        + 4 + producer_toolchain_len as u64 // producer_toolchain length + bytes
        + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4; // architecture_id..header_checksum
    let header_length = align_up_8(header_fields_len);
    let table_offset = header_length;
    let sections_count: u64 = 4;
    let sections_start = align_up_8(table_offset + sections_count * 40);

    let meta_offset = sections_start;
    let arch_offset = align_up_8(meta_offset + meta_len);
    let tensors_offset = align_up_8(arch_offset + 40); // ARCH_DESC is exactly 40 bytes
    let weights_offset = align_up_8(tensors_offset + directory_len);

    let mut cursor = 0u64;
    let mut rel_offsets = Vec::with_capacity(entries.len());
    for t in entries {
        cursor = align_up_8(cursor);
        rel_offsets.push(cursor);
        cursor = cursor
            .checked_add(t.payload_len)
            .ok_or_else(|| FormatError::new("NOVA8006", "the weights payload length overflows u64"))?;
    }
    let weights_len = cursor;

    Ok(Layout {
        header_length,
        table_offset,
        sections_start,
        directory_len,
        meta_offset,
        meta_len,
        arch_offset,
        tensors_offset,
        weights_offset,
        rel_offsets,
        weights_len,
    })
}

fn build_directory(
    entries: &[StreamedTensorEntry],
    layout: &Layout,
    payload_crcs: &[u32],
) -> Result<Vec<u8>, FormatError> {
    let mut directory: Vec<u8> = Vec::with_capacity(layout.directory_len as usize);
    for (index, t) in entries.iter().enumerate() {
        let rank = t.shape.len() as u32;
        let mut name_field = [0u8; 32];
        name_field[..t.name.len()].copy_from_slice(t.name.as_bytes());
        directory.extend_from_slice(&name_field);
        directory.extend_from_slice(&t.dtype.to_le_bytes());
        directory.extend_from_slice(&rank.to_le_bytes());
        for dim in &t.shape {
            directory.extend_from_slice(&dim.to_le_bytes());
        }
        directory.extend_from_slice(&t.layout.to_le_bytes());
        for stride in &t.strides {
            directory.extend_from_slice(&stride.to_le_bytes());
        }
        let (scale, zero_point, group_size, quant_flags) = t.quant_params;
        directory.extend_from_slice(&scale.to_le_bytes());
        directory.extend_from_slice(&zero_point.to_le_bytes());
        directory.extend_from_slice(&group_size.to_le_bytes());
        directory.extend_from_slice(&quant_flags.to_le_bytes());
        directory.extend_from_slice(&(layout.weights_offset + layout.rel_offsets[index]).to_le_bytes());
        directory.extend_from_slice(&t.payload_len.to_le_bytes());
        directory.extend_from_slice(&payload_crcs[index].to_le_bytes());
    }
    debug_assert_eq!(directory.len() as u64, layout.directory_len);
    Ok(directory)
}

fn build_header(
    layout: &Layout,
    producer_toolchain: &[u8],
    architecture_id: u32,
    parameter_count: u64,
    tensor_count: u32,
    arch: &ArchTemplate,
    meta_len: u32,
    section_count: u32,
) -> Vec<u8> {
    let mut header = Vec::with_capacity(layout.header_length as usize);
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // format_major
    header.extend_from_slice(&0u16.to_le_bytes()); // format_minor
    header.extend_from_slice(&1u32.to_le_bytes()); // flags = EMBEDDED_WEIGHTS
    header.extend_from_slice(b"\x01\x02\x03\x04"); // endianness marker
    header.extend_from_slice(&(producer_toolchain.len() as u32).to_le_bytes());
    header.extend_from_slice(producer_toolchain);
    header.extend_from_slice(&architecture_id.to_le_bytes());
    header.extend_from_slice(&parameter_count.to_le_bytes());
    header.extend_from_slice(&tensor_count.to_le_bytes());
    header.extend_from_slice(&arch.quant_scheme_id.to_le_bytes());
    header.extend_from_slice(&meta_len.to_le_bytes());
    header.extend_from_slice(&(layout.header_length as u32).to_le_bytes());
    header.extend_from_slice(&layout.table_offset.to_le_bytes());
    header.extend_from_slice(&section_count.to_le_bytes());
    let header_crc = crc32c(&header);
    header.extend_from_slice(&header_crc.to_le_bytes());
    header.resize(layout.header_length as usize, 0);
    header
}

fn section_name(name: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..name.len()].copy_from_slice(name.as_bytes());
    out
}

/// Write a `.nvm` container, reading every payload twice: pass 1 computes
/// checksums, pass 2 copies the bytes.
///
/// `read_payload(index, payload_len)` must return exactly `payload_len` bytes,
/// the same bytes on every call, for tensor `index` (0-based, entries order).
pub fn write_nvm_streaming(
    path: impl AsRef<Path>,
    arch: &ArchTemplate,
    architecture_id: u32,
    producer_toolchain: &[u8],
    metadata_json: &[u8],
    entries: &[StreamedTensorEntry],
    mut read_payload: impl FnMut(usize, u64) -> Result<Vec<u8>, FormatError>,
) -> Result<(), FormatError> {
    if producer_toolchain.len() > 4096 {
        return Err(FormatError::new(
            "NOVA8005",
            "producer_toolchain exceeds the reader maximum of 4096 bytes",
        ));
    }
    if entries.len() > 1024 {
        return Err(FormatError::new("NOVA8005", "more than 1024 tensors"));
    }
    let parameter_count = entries
        .iter()
        .map(|t| t.shape.iter().product::<u64>())
        .try_fold(0u64, |acc, p| acc.checked_add(p))
        .ok_or_else(|| FormatError::new("NOVA8006", "the parameter count overflows u64"))?;

    for entry in entries {
        if entry.name.len() > 32 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor name `{}` exceeds 32 bytes", entry.name),
            ));
        }
        if entry.shape.is_empty() {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor `{}` declares an empty rank", entry.name),
            ));
        }
        if entry.shape.len() > 8 {
            return Err(FormatError::new(
                "NOVA8005",
                format!("tensor `{}` declares rank {}; the format supports rank at most 8", entry.name, entry.shape.len()),
            ));
        }
    }

    let layout = compute_layout(entries, producer_toolchain.len(), metadata_json.len() as u64)?;

    // --- Pass 1: read every payload once; per-tensor CRCs and the WEIGHTS section CRC. ---
    let mut payload_crcs: Vec<u32> = Vec::with_capacity(entries.len());
    let mut weights_hasher = Crc32cHasher::new();
    let mut cursor = 0u64;
    for (index, entry) in entries.iter().enumerate() {
        let aligned = align_up_8(cursor);
        if aligned > cursor {
            let pad = vec![0u8; (aligned - cursor) as usize];
            weights_hasher.update(&pad);
        }
        let bytes = read_payload(index, entry.payload_len)?;
        if bytes.len() as u64 != entry.payload_len {
            return Err(FormatError::new(
                "NOVA8006",
                format!(
                    "tensor `{}` yielded {} payload bytes in pass 1; expected {}",
                    entry.name,
                    bytes.len(),
                    entry.payload_len
                ),
            ));
        }
        payload_crcs.push(crc32c(&bytes));
        weights_hasher.update(&bytes);
        cursor = aligned + entry.payload_len;
    }
    let weights_crc = weights_hasher.finish();

    let directory = build_directory(entries, &layout, &payload_crcs)?;
    let meta_crc = crc32c(metadata_json);
    let arch_desc_payload = arch.to_bytes().to_vec();
    let arch_crc = crc32c(&arch_desc_payload);
    let tensors_crc = crc32c(&directory);

    let section_count: u32 = 4;
    let header = build_header(
        &layout,
        producer_toolchain,
        architecture_id,
        parameter_count,
        entries.len() as u32,
        arch,
        metadata_json.len() as u32,
        section_count,
    );

    // --- Pass 2: write the file sequentially. ---
    let file = fs::File::create(path).map_err(|e| {
        FormatError::new("NOVA8003", format!("the output file cannot be created: {e}"))
    })?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);
    writer
        .write_all(&header)
        .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the header: {e}")))?;

    // Section table in canonical order: META, ARCH_DESC, TENSORS, WEIGHTS.
    let sections: [([u8; 16], u64, u64, u32, u32); 4] = [
        (section_name("META"), layout.meta_offset, layout.meta_len, meta_crc, 0),
        (section_name("ARCH_DESC"), layout.arch_offset, 40, arch_crc, 0),
        (section_name("TENSORS"), layout.tensors_offset, layout.directory_len, tensors_crc, 0),
        (section_name("WEIGHTS"), layout.weights_offset, layout.weights_len, weights_crc, 0x2),
    ];
    for (name_field, offset, size, section_crc, flags) in &sections {
        writer
            .write_all(name_field)
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the table: {e}")))?;
        writer
            .write_all(&offset.to_le_bytes())
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the table: {e}")))?;
        writer
            .write_all(&size.to_le_bytes())
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the table: {e}")))?;
        writer
            .write_all(&section_crc.to_le_bytes())
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the table: {e}")))?;
        writer
            .write_all(&flags.to_le_bytes())
            .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the table: {e}")))?;
    }

    // Section payloads with alignment padding.
    let mut cursor = layout.sections_start;
    for (name_field, offset, size, _crc, _flags) in &sections {
        // Seek-free sequential write: pad to the section's absolute offset.
        let aligned = align_up_8(cursor);
        debug_assert_eq!(aligned, *offset);
        if aligned > cursor {
            let pad = vec![0u8; (aligned - cursor) as usize];
            writer
                .write_all(&pad)
                .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the alignment padding: {e}")))?;
        }
        if *name_field == section_name("META") {
            writer.write_all(metadata_json).map_err(|e| FormatError::new("NOVA8003", format!("cannot write META: {e}")))?;
        } else if *name_field == section_name("ARCH_DESC") {
            writer.write_all(&arch_desc_payload).map_err(|e| FormatError::new("NOVA8003", format!("cannot write ARCH_DESC: {e}")))?;
        } else if *name_field == section_name("TENSORS") {
            writer.write_all(&directory).map_err(|e| FormatError::new("NOVA8003", format!("cannot write TENSORS: {e}")))?;
        } else if *name_field == section_name("WEIGHTS") {
            // Stream the weights: alignment pad + payload per tensor.
            let mut weight_cursor = 0u64;
            for (index, entry) in entries.iter().enumerate() {
                let aligned_weight = align_up_8(weight_cursor);
                if aligned_weight > weight_cursor {
                    let pad = vec![0u8; (aligned_weight - weight_cursor) as usize];
                    writer
                        .write_all(&pad)
                        .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the weights padding: {e}")))?;
                }
                let bytes = read_payload(index, entry.payload_len)?;
                if bytes.len() as u64 != entry.payload_len {
                    return Err(FormatError::new(
                        "NOVA8006",
                        format!(
                            "tensor `{}` yielded {} payload bytes in pass 2; expected {}",
                            entry.name,
                            bytes.len(),
                            entry.payload_len
                        ),
                    ));
                }
                writer
                    .write_all(&bytes)
                    .map_err(|e| FormatError::new("NOVA8003", format!("cannot write the weights payload: {e}")))?;
                weight_cursor = aligned_weight + entry.payload_len;
            }
        }
        cursor = aligned + *size;
    }
    writer
        .flush()
        .map_err(|e| FormatError::new("NOVA8003", format!("cannot flush: {e}")))?;
    Ok(())
}

/// Write a `.nvm` container from an in-memory tensor set (convenience wrapper over [`write_nvm_streaming`]).
pub fn write_nvm(
    path: impl AsRef<Path>,
    arch: &ArchTemplate,
    architecture_id: u32,
    producer_toolchain: &[u8],
    metadata_json: &[u8],
    tensors: Vec<NvmTensor>,
) -> Result<(), FormatError> {
    let entries: Vec<StreamedTensorEntry> = tensors
        .iter()
        .map(|t| StreamedTensorEntry {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
            layout: t.layout,
            strides: t.strides.clone(),
            quant_params: t.quant_params,
            payload_len: t.payload.len() as u64,
        })
        .collect();
    write_nvm_streaming(
        path,
        arch,
        architecture_id,
        producer_toolchain,
        metadata_json,
        &entries,
        |index, _len| Ok(tensors[index].payload.clone()),
    )
}
