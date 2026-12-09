//! The `.nvc` training-checkpoint container (Phase 7, unit P7-W4) —
//! `MODEL_FORMAT_SPEC.md` §6, implemented from scratch for the §4-shaped
//! (id `2`) training path.
//!
//! # What a checkpoint is — and what it is not
//!
//! §6 of the spec fixes the content: the full parameter set as a tensor
//! directory (`TENSORS`), the optimiser state with the optimiser kind
//! recorded (`OPTIMISER`), the step counter so resume is exact
//! (`STEP_COUNTER`), the RNG state(s) so data-order randomness is
//! reproducible (`RNG_STATE`), the data cursor (`DATA_CURSOR`), and the
//! producing toolchain and format versions (`META`). This is a **training
//! state artefact, nothing else** — not a model (`.nvm` is), not a
//! capability, not a claim of any kind, and never publishable as either.
//!
//! # Atomicity (§6)
//!
//! A checkpoint is written to a **temporary name in the destination
//! directory** (`File::create` + `write_all` + `sync_all`), and only then
//! **atomically renamed** into place (`fs::rename` — an atomic rename on
//! POSIX). Any failure before the rename removes the temporary file and
//! leaves the destination untouched — no partial checkpoint is ever
//! visible at `path`. The `COMPLETION` section (`NOVA1\0\0\0`) records the
//! completion flag; a checkpoint whose `COMPLETION` section is absent is
//! rejected as an **incomplete** checkpoint rather than resumed from.
//!
//! # `.nvc` layout (exact bytes; the draft spec leaves bytes to the format)
//!
//! ```text
//! 0   magic "NVC\x01" (4)
//! 4   format_major u16          — exactly 1
//! 6   format_minor u16          — accepted unchanged within major 1 (§7)
//! 8   flags u32                 — exactly 1 (EMBEDDED)
//! 12  endianness_marker (4)     — literally 01 02 03 04
//! 16  producer_toolchain_len u32  — exactly 24 for this format version (§6 normative)
//! 20  producer_toolchain (24 bytes, UTF-8) — "nova-training 0.1.0 (W4)"
//! 44  architecture_id u32       — exactly 2 (the §4-shaped architecture)
//! 48  parameter_count u64       — cross-checked (263_104 for id 2)
//! 56  tensor_count u32          — cross-checked (38 for id 2)
//! 60  quant_scheme_id u16       — exactly 0 (none — this path serves fp32 only)
//! 62  metadata_length u32       — must equal the META section size
//! 66  header_length u32         — total header size including this field and the checksum
//! 70  section_table_offset u64  — absolute offset of the section table (8-aligned)
//! 78  section_count u32         — 9, in fixed order
//! 82  header_checksum u32       — CRC32C over all preceding header bytes
//!     zero padding to header_length (8-aligned)
//! ```
//!
//! Section table (40 bytes per entry, `MODEL_FORMAT_SPEC.md` §3.2 shape,
//! with `flags` required to be zero here):
//! `name` (16 bytes, UTF-8, NUL-padded) | `offset` u64 | `size` u64 |
//! `checksum` u32 | `flags` u32.
//!
//! Sections in file order: `META` · `ARCH_DESC` (exactly 40 bytes — the
//! §4-shaped descriptor: block/heads/head_dim/kv/ffn, `norm_type` 1 =
//! RMSNorm, `position_type` 1 = RoPE, `vocab_size` 262, `tying_flags`
//! bit 0, `quant_scheme_id` 0) · `TENSORS` (the full parameter set — 38
//! entries for id 2, names exactly as the fixture/`real_forward` use them;
//! payload offsets are **relative to the WEIGHTS section payload**, not
//! file-absolute) · `WEIGHTS` (concatenated fp32 payloads, 8-aligned
//! relative offsets) · `OPTIMISER` (kind 1 = the implemented
//! bias-corrected Adam: β₁, β₂, ε recorded — **not** AdamW with decoupled
//! weight decay, which this core does not implement — plus one `m`/`v`
//! pair per tensor, in the same order as `TENSORS`) · `STEP_COUNTER`
//! (u64 LE) · `RNG_STATE` (kind 1 = FIXTURE; seed u64 + stream_offset
//! u64 — always 0: the corpus is consumed sequentially, no shuffle) ·
//! `DATA_CURSOR` (fnv-1a-64 of the corpus bytes · shard u64 = 0 · sample
//! u64 = step) · `COMPLETION`.
//!
//! # No code is shared with the `.nvm` reader or writer
//!
//! This module is a from-scratch implementation of the checkpoint format —
//! same design principles (validation before any payload byte is used,
//! CRC-32C on every section, overflow-safe arithmetic, 8-byte alignment,
//! mandatory sections), independently written. `nova-ir` supplies only the
//! CRC-32C primitive.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use nova_errors::Diagnostic;
use nova_ir::crc32c::crc32c;

use crate::backward;
use crate::train::{
    FFN_WIDTH, HEAD_DIM, HEADS, HIDDEN, KV_HEADS, KV_WIDTH, LAYERS, PARAMETER_COUNT, TrainParams,
    VOCAB,
};

/// The `.nvc` magic (`"NVC\x01"`).
pub const NVC_MAGIC: [u8; 4] = *b"NVC\x01";
/// Format major version this reader supports.
pub const NVC_FORMAT_MAJOR: u16 = 1;
/// Format minor version this writer produces (accepted unchanged within major 1, spec §7).
pub const NVC_FORMAT_MINOR: u16 = 0;
/// Header flags bit 0 — all sections are embedded in the file.
pub const NVC_EMBEDDED: u32 = 1;
/// The producer toolchain string — exactly 24 bytes (§6 normative).
pub const PRODUCER_TOOLCHAIN: &[u8; 24] = b"nova-training 0.1.0 (W4)";
/// The only architecture id this checkpoint format supports.
pub const CHECKPOINT_ARCHITECTURE_ID: u32 = 2;
/// The §4-shaped tensor count — cross-checked.
pub const CHECKPOINT_TENSOR_COUNT: u32 = 38;
/// The number of sections in file order.
pub const NVC_SECTION_COUNT: u32 = 9;
/// Optimiser kind id: `1` — the implemented bias-corrected Adam (β₁, β₂, ε).
/// AdamW with decoupled weight decay is not implemented by this core.
pub const OPTIMISER_KIND_ADAM: u32 = 1;
/// RNG kind id: `1` — the seeded fixture stream (splitmix64 as recorded in P6-W4).
pub const RNG_KIND_FIXTURE: u32 = 1;

const ARCH_DESC_LEN: usize = 40;
const STEP_COUNTER_LEN: usize = 8;
const RNG_STATE_LEN: usize = 20;
const DATA_CURSOR_LEN: usize = 24;
const MAX_FILE_BYTES: u64 = 1 << 31;
const MAX_SECTIONS: u32 = 64;
const KNOWN_MANDATORY: &[&str] = &[
    "META", "ARCH_DESC", "TENSORS", "WEIGHTS", "OPTIMISER", "STEP_COUNTER", "RNG_STATE",
    "DATA_CURSOR", "COMPLETION",
];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn diag(code: &'static str, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message.into())
}

/// FNV-1a (64-bit) over `data` — the corpus fingerprint recorded in
/// `DATA_CURSOR`. Independently written here (the same family as the
/// O6-FIX weights fingerprint).
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn expected_tensors() -> Vec<(String, Vec<u64>)> {
    let hnd = HIDDEN as u64;
    let kv = KV_WIDTH as u64;
    let ffn = FFN_WIDTH as u64;
    let voc = VOCAB as u64;
    let mut out = vec![
        ("embed.weight".to_string(), vec![voc, hnd]),
        ("final_norm.weight".to_string(), vec![hnd]),
    ];
    for layer in 0..LAYERS {
        out.push((format!("layers.{layer}.norm.attn.weight"), vec![hnd]));
        out.push((format!("layers.{layer}.norm.ffn.weight"), vec![hnd]));
        out.push((format!("layers.{layer}.attn.q.weight"), vec![hnd, hnd]));
        out.push((format!("layers.{layer}.attn.k.weight"), vec![kv, hnd]));
        out.push((format!("layers.{layer}.attn.v.weight"), vec![kv, hnd]));
        out.push((format!("layers.{layer}.attn.o.weight"), vec![hnd, hnd]));
        out.push((format!("layers.{layer}.ffn.gate.weight"), vec![ffn, hnd]));
        out.push((format!("layers.{layer}.ffn.up.weight"), vec![ffn, hnd]));
        out.push((format!("layers.{layer}.ffn.down.weight"), vec![hnd, ffn]));
    }
    out
}

fn tensor_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn shape_volume(shape: &[u64]) -> u64 {
    shape.iter().product()
}

fn row_major_strides(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1u64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn align_up_8(value: u64) -> u64 {
    (value + 7) & !7
}

fn checked_add_u64(a: u64, b: u64, what: &str) -> Result<u64, Diagnostic> {
    a.checked_add(b).ok_or_else(|| diag("NOVA8006", format!("{what} overflowed")))
}

// ───────────────────────────────────────────────────────────────
// Encoding
// ───────────────────────────────────────────────────────────────

struct EncodedTensor {
    name: String,
    shape: Vec<u64>,
    payload: Vec<u8>,
    /// Section-relative offset into the WEIGHTS payload (0-based).
    offset: u64,
    checksum: u32,
}

/// Everything a checkpoint needs to resume a run bit for bit.
#[derive(Debug, Clone)]
pub struct CheckpointInput<'a> {
    /// The current parameter values.
    pub params: &'a TrainParams,
    /// Adam first moment.
    pub m: &'a backward::ParamsGrad,
    /// Adam second moment.
    pub v: &'a backward::ParamsGrad,
    /// The absolute number of Adam updates applied so far.
    pub step: u64,
    /// The RNG seed of the producing run (fixture semantics).
    pub rng_seed: u64,
    /// The RNG stream offset — always 0 (the corpus is consumed sequentially; no shuffle).
    pub rng_stream_offset: u64,
    /// Adam β₁.
    pub beta1: f32,
    /// Adam β₂.
    pub beta2: f32,
    /// Adam ε.
    pub eps: f32,
    /// The raw corpus bytes — hashed into `DATA_CURSOR` (the reference the run depended on).
    pub corpus: &'a [u8],
}

fn build_tensors(params: &TrainParams) -> Result<Vec<EncodedTensor>, Diagnostic> {
    let expected = expected_tensors();
    let blocks = crate::train::param_blocks_pub(params);
    if blocks.len() != expected.len() {
        return Err(diag(
            "NOVA8005",
            format!("the parameter layout carries {} blocks; the checkpoint directory expects {}", blocks.len(), expected.len()),
        ));
    }
    let mut out = Vec::with_capacity(expected.len());
    for ((name, shape), block) in expected.into_iter().zip(blocks) {
        if block.len() as u64 != shape_volume(&shape) {
            return Err(diag(
                "NOVA8005",
                format!("tensor {name:?} does not match its expected §4-shaped volume"),
            ));
        }
        out.push(EncodedTensor {
            name,
            shape,
            payload: tensor_bytes(block),
            offset: 0,
            checksum: 0,
        });
    }
    Ok(out)
}

fn build_meta(seed: u64, step: u64) -> Vec<u8> {
    format!(
        "{{\"name\":\"nova-training checkpoint\",\"format\":\"nvc/1\",\"toolchain\":\"nova-training 0.1.0\",\"ir_version\":\"1\",\"schema_version\":\"1\",\"architecture_id\":2,\"seed\":{seed},\"step\":{step},\"note\":\"training state checkpoint - not a model, not a capability, never a claim\"}}"
    )
    .into_bytes()
}

fn build_arch_desc() -> Vec<u8> {
    let mut out = Vec::with_capacity(ARCH_DESC_LEN);
    out.extend_from_slice(&(LAYERS as u32).to_le_bytes());
    out.extend_from_slice(&(HEADS as u32).to_le_bytes());
    out.extend_from_slice(&(HEAD_DIM as u32).to_le_bytes());
    out.extend_from_slice(&(KV_HEADS as u32).to_le_bytes());
    out.extend_from_slice(&(FFN_WIDTH as u32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // norm_type = RMSNorm
    out.extend_from_slice(&1u16.to_le_bytes()); // position_type = RoPE
    out.extend_from_slice(&(VOCAB as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // tying_flags (bit 0 = tied embeddings)
    out.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    out.extend_from_slice(&[0u8; 6]);
    out
}

fn build_directory(tensors: &[EncodedTensor]) -> Vec<u8> {
    let mut directory = Vec::new();
    for tensor in tensors {
        let name_bytes = tensor.name.as_bytes();
        let mut name_field = [0u8; 32];
        name_field[..name_bytes.len()].copy_from_slice(name_bytes);
        directory.extend_from_slice(&name_field);
        directory.extend_from_slice(&1u16.to_le_bytes()); // dtype = f32
        directory.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes()); // rank
        for dim in &tensor.shape {
            directory.extend_from_slice(&dim.to_le_bytes());
        }
        directory.extend_from_slice(&0u32.to_le_bytes()); // layout = row-major
        for stride in row_major_strides(&tensor.shape) {
            directory.extend_from_slice(&stride.to_le_bytes());
        }
        directory.extend_from_slice(&1.0f32.to_le_bytes()); // quant scale
        directory.extend_from_slice(&0.0f32.to_le_bytes()); // quant zero point
        directory.extend_from_slice(&0u32.to_le_bytes()); // quant group size
        directory.extend_from_slice(&0u32.to_le_bytes()); // quant flags
        directory.extend_from_slice(&tensor.offset.to_le_bytes());
        directory.extend_from_slice(&(tensor.payload.len() as u64).to_le_bytes());
        directory.extend_from_slice(&tensor.checksum.to_le_bytes());
    }
    directory
}

fn build_optimiser(
    tensors: &[EncodedTensor],
    m: &backward::ParamsGrad,
    v: &backward::ParamsGrad,
    beta1: f32,
    beta2: f32,
    eps: f32,
) -> Result<Vec<u8>, Diagnostic> {
    let mut out = Vec::new();
    out.extend_from_slice(&OPTIMISER_KIND_ADAM.to_le_bytes());
    out.extend_from_slice(&beta1.to_le_bytes());
    out.extend_from_slice(&beta2.to_le_bytes());
    out.extend_from_slice(&eps.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    let m_blocks = m.blocks();
    let v_blocks = v.blocks();
    if m_blocks.len() != tensors.len() || v_blocks.len() != tensors.len() {
        return Err(diag(
            "NOVA8005",
            format!(
                "the optimiser state carries {} m-blocks / {} v-blocks for {} tensors",
                m_blocks.len(),
                v_blocks.len(),
                tensors.len()
            ),
        ));
    }
    for ((tensor, m_block), v_block) in tensors.iter().zip(m_blocks).zip(v_blocks) {
        let name_bytes = tensor.name.as_bytes();
        let mut name_field = [0u8; 32];
        name_field[..name_bytes.len()].copy_from_slice(name_bytes);
        out.extend_from_slice(&name_field);
        out.extend_from_slice(&(m_block.len() as u64).to_le_bytes());
        out.extend_from_slice(&(v_block.len() as u64).to_le_bytes());
        out.extend_from_slice(&tensor_bytes(m_block));
        out.extend_from_slice(&tensor_bytes(v_block));
    }
    Ok(out)
}

/// Assemble the complete `.nvc` image in memory.
pub(crate) fn encode_checkpoint(input: &CheckpointInput<'_>) -> Result<Vec<u8>, Diagnostic> {
    let CheckpointInput {
        params,
        m,
        v,
        step,
        rng_seed,
        rng_stream_offset,
        beta1,
        beta2,
        eps,
        corpus,
    } = input;

    let mut tensors = build_tensors(params)?;
    let mut weights = Vec::new();
    for tensor in &mut tensors {
        let aligned = align_up_8(weights.len() as u64) as usize;
        weights.resize(aligned, 0);
        tensor.offset = weights.len() as u64;
        tensor.checksum = crc32c(&tensor.payload);
        weights.extend_from_slice(&tensor.payload);
    }

    let corpus_fnv = fnv1a64(corpus);
    let meta = build_meta(*rng_seed, *step);
    let arch = build_arch_desc();
    let directory = build_directory(&tensors);
    let optimiser = build_optimiser(&tensors, m, v, *beta1, *beta2, *eps)?;
    let step_counter = step.to_le_bytes().to_vec();
    let mut rng_state = Vec::with_capacity(RNG_STATE_LEN);
    rng_state.extend_from_slice(&RNG_KIND_FIXTURE.to_le_bytes());
    rng_state.extend_from_slice(&rng_seed.to_le_bytes());
    rng_state.extend_from_slice(&rng_stream_offset.to_le_bytes());
    let mut data_cursor = Vec::with_capacity(DATA_CURSOR_LEN);
    data_cursor.extend_from_slice(&corpus_fnv.to_le_bytes());
    data_cursor.extend_from_slice(&0u64.to_le_bytes()); // shard — 0, sequential corpus
    data_cursor.extend_from_slice(&step.to_le_bytes()); // sample — = step (windows consumed)

    let sections: Vec<(&'static str, Vec<u8>)> = vec![
        ("META", meta),
        ("ARCH_DESC", arch),
        ("TENSORS", directory),
        ("WEIGHTS", weights),
        ("OPTIMISER", optimiser),
        ("STEP_COUNTER", step_counter),
        ("RNG_STATE", rng_state),
        ("DATA_CURSOR", data_cursor),
        ("COMPLETION", b"NOVA1\0\0\0".to_vec()),
    ];
    debug_assert_eq!(sections.len() as u32, NVC_SECTION_COUNT);

    // ── header geometry ──────────────────────────────────────────────
    let section_count = sections.len() as u32;
    let table_bytes = u64::from(section_count) * 40;
    let tool_len = PRODUCER_TOOLCHAIN.len() as u64;
    let fixed_end: u64 = 4 + 2 + 2 + 4 + 4 + 4 + tool_len + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4;
    let header_length = align_up_8(fixed_end);
    let section_table_offset = header_length;
    let meta_len = sections[0].1.len() as u32;

    let mut header = Vec::with_capacity(header_length as usize);
    header.extend_from_slice(&NVC_MAGIC);
    header.extend_from_slice(&NVC_FORMAT_MAJOR.to_le_bytes());
    header.extend_from_slice(&NVC_FORMAT_MINOR.to_le_bytes());
    header.extend_from_slice(&NVC_EMBEDDED.to_le_bytes());
    header.extend_from_slice(b"\x01\x02\x03\x04");
    header.extend_from_slice(&(PRODUCER_TOOLCHAIN.len() as u32).to_le_bytes());
    header.extend_from_slice(PRODUCER_TOOLCHAIN);
    header.extend_from_slice(&CHECKPOINT_ARCHITECTURE_ID.to_le_bytes());
    header.extend_from_slice(&PARAMETER_COUNT.to_le_bytes());
    header.extend_from_slice(&CHECKPOINT_TENSOR_COUNT.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id
    header.extend_from_slice(&meta_len.to_le_bytes());
    header.extend_from_slice(&(header_length as u32).to_le_bytes());
    header.extend_from_slice(&section_table_offset.to_le_bytes());
    header.extend_from_slice(&section_count.to_le_bytes());
    let header_checksum = crc32c(&header);
    header.extend_from_slice(&header_checksum.to_le_bytes());
    // Zero padding to the 8-aligned header_length — the reader enforces zero fill.
    header.resize(header_length as usize, 0);
    debug_assert_eq!(header.len() as u64 % 8, 0);
    debug_assert_eq!(header.len() as u64, header_length);

    // ── two-phase assembly (the layout must be known before the table can be written) ──
    let table_end = checked_add_u64(section_table_offset, table_bytes, "section table end")?;
    let mut cursor = align_up_8(table_end);
    let mut entries: Vec<([u8; 16], u64, u64, u32)> = Vec::with_capacity(sections.len());
    for (name, payload) in &sections {
        let mut name_field = [0u8; 16];
        let name_bytes = name.as_bytes();
        name_field[..name_bytes.len()].copy_from_slice(name_bytes);
        let offset = cursor;
        let section_end = checked_add_u64(offset, payload.len() as u64, "section end")?;
        cursor = align_up_8(section_end);
        entries.push((name_field, offset, payload.len() as u64, crc32c(payload)));
    }
    let footprint = cursor;

    let mut image = Vec::with_capacity(footprint as usize);
    image.extend_from_slice(&header);
    for (name_field, offset, size, checksum) in &entries {
        image.extend_from_slice(name_field);
        image.extend_from_slice(&offset.to_le_bytes());
        image.extend_from_slice(&size.to_le_bytes());
        image.extend_from_slice(&checksum.to_le_bytes());
        image.extend_from_slice(&0u32.to_le_bytes()); // flags — zero in this format version
    }
    let mut built = table_end;
    for (_, payload) in &sections {
        let aligned = align_up_8(built);
        image.resize(aligned as usize, 0);
        image.extend_from_slice(payload);
        built = aligned + payload.len() as u64;
    }
    image.resize(footprint as usize, 0); // zero tail padding to the 8-aligned footprint
    debug_assert_eq!(image.len() as u64, footprint);
    Ok(image)
}

// ───────────────────────────────────────────────────────────────
// Decoding / read-validation (spec §8.1, applied to `.nvc`)
// ───────────────────────────────────────────────────────────────

fn u32_at(file: &[u8], at: usize) -> Result<u32, Diagnostic> {
    let bytes: [u8; 4] = file
        .get(at..at + 4)
        .ok_or_else(|| diag("NOVA8003", format!("file is {} bytes, shorter than the field at {at}", file.len())))?
        .try_into()
        .expect("slice of 4");
    Ok(u32::from_le_bytes(bytes))
}

fn u64_at(file: &[u8], at: usize) -> Result<u64, Diagnostic> {
    let bytes: [u8; 8] = file
        .get(at..at + 8)
        .ok_or_else(|| diag("NOVA8003", format!("file is {} bytes, shorter than the field at {at}", file.len())))?
        .try_into()
        .expect("slice of 8");
    Ok(u64::from_le_bytes(bytes))
}

fn u16_at(file: &[u8], at: usize) -> Result<u16, Diagnostic> {
    let bytes: [u8; 2] = file
        .get(at..at + 2)
        .ok_or_else(|| diag("NOVA8003", format!("file is {} bytes, shorter than the field at {at}", file.len())))?
        .try_into()
        .expect("slice of 2");
    Ok(u16::from_le_bytes(bytes))
}

fn slice_at<'a>(file: &'a [u8], offset: u64, size: u64) -> Result<&'a [u8], Diagnostic> {
    let start = usize::try_from(offset).map_err(|_| diag("NOVA8006", "section offset does not fit a usize"))?;
    let size_usize = usize::try_from(size).map_err(|_| diag("NOVA8006", "section size does not fit a usize"))?;
    let end = start.checked_add(size_usize).ok_or_else(|| diag("NOVA8006", "section offset + size overflowed"))?;
    file.get(start..end)
        .ok_or_else(|| diag("NOVA8003", format!("section at {offset}..{size} falls outside the file ({} bytes)", file.len())))
}

struct SectionInfo {
    name: String,
    offset: u64,
    size: u64,
    checksum: u32,
}

/// A loaded checkpoint — the resumable state of a training run, fully validated.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// The absolute number of Adam updates applied so far.
    pub step: u64,
    /// The RNG seed of the producing run (fixture semantics).
    pub rng_seed: u64,
    /// The RNG stream offset (always 0 — sequential corpus, no shuffle).
    pub rng_stream_offset: u64,
    /// fnv-1a-64 of the corpus bytes the run consumed.
    pub corpus_fnv1a: u64,
    /// The shard index of the data cursor (0).
    pub data_shard: u64,
    /// The sample index of the data cursor (= the step count).
    pub sample: u64,
    /// Optimiser kind id (`1` = bias-corrected Adam).
    pub optimiser_kind: u32,
    /// Adam β₁ as recorded in the checkpoint.
    pub beta1: f32,
    /// Adam β₂ as recorded in the checkpoint.
    pub beta2: f32,
    /// Adam ε as recorded in the checkpoint.
    pub eps: f32,
    /// Total scalar parameter count (cross-checked).
    pub parameter_count: u64,
    /// Tensor directory entry count (cross-checked).
    pub tensor_count: u32,
    /// The declared footprint — header + table + sections (== the file size of a well-formed checkpoint).
    pub declared_footprint: u64,
    /// The parameter values at save time.
    pub params: TrainParams,
    /// Adam first moment.
    pub m: backward::ParamsGrad,
    /// Adam second moment.
    pub v: backward::ParamsGrad,
}

fn read_sections(file: &[u8], table_offset: u64, section_count: u32) -> Result<Vec<SectionInfo>, Diagnostic> {
    if section_count > MAX_SECTIONS {
        return Err(diag(
            "NOVA8005",
            format!("section count {section_count} exceeds the reader maximum {MAX_SECTIONS}"),
        ));
    }
    let table_bytes = u64::from(section_count)
        .checked_mul(40)
        .ok_or_else(|| diag("NOVA8006", "section count × 40 overflowed"))?;
    let table_end = checked_add_u64(table_offset, table_bytes, "section table end")?;
    if table_end > file.len() as u64 {
        return Err(diag(
            "NOVA8003",
            format!("section table ends at {table_end}, beyond the file size {}", file.len()),
        ));
    }
    let mut sections = Vec::with_capacity(section_count as usize);
    for index in 0..section_count {
        let at = (table_offset as usize) + index as usize * 40;
        let name_bytes = &file[at..at + 16];
        let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(16);
        let name = String::from_utf8_lossy(&name_bytes[..name_end]).into_owned();
        let offset = u64_at(file, at + 16)?;
        let size = u64_at(file, at + 24)?;
        let checksum = u32_at(file, at + 32)?;
        let flags = u32_at(file, at + 36)?;
        if flags != 0 {
            return Err(diag(
                "NOVA8005",
                format!("section {name:?} declares flags {flags}; this format version requires zero flags"),
            ));
        }
        let end = checked_add_u64(offset, size, "section end")?;
        if end > file.len() as u64 {
            return Err(diag(
                "NOVA8003",
                format!("section {name:?} ends at {end}, beyond the file size {}", file.len()),
            ));
        }
        if (offset & 7) != 0 {
            return Err(diag(
                "NOVA8010",
                format!("section {name:?} payload offset {offset} is not 8-byte aligned"),
            ));
        }
        sections.push(SectionInfo { name, offset, size, checksum });
    }
    Ok(sections)
}

fn verify_section_crc(file: &[u8], section: &SectionInfo) -> Result<(), Diagnostic> {
    let payload = slice_at(file, section.offset, section.size)?;
    let computed = crc32c(payload);
    if computed != section.checksum {
        return Err(diag(
            "NOVA8004",
            format!(
                "section {:?} checksum mismatch (declared {:#010x}, computed {:#010x})",
                section.name, section.checksum, computed
            ),
        ));
    }
    Ok(())
}

fn parsed_tensor_directory(
    weights_payload: &[u8],
    tensors_bytes: &[u8],
    declared_count: u32,
    declared_volume: u64,
) -> Result<Vec<(String, Vec<u64>, u64, u64, u32)>, Diagnostic> {
    // Returns (name, shape, section_relative_offset, size, checksum) in directory order.
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut volume_sum: u64 = 0;
    while cursor < tensors_bytes.len() {
        let remaining = &tensors_bytes[cursor..];
        if remaining.len() < 32 + 2 + 4 {
            return Err(diag("NOVA8005", "tensor directory entry is truncated"));
        }
        let name_field = &remaining[..32];
        let name_end = name_field.iter().position(|&b| b == 0).unwrap_or(32);
        let name_bytes = &name_field[..name_end];
        if name_bytes.is_empty() {
            return Err(diag("NOVA8005", "tensor directory entry carries an empty name"));
        }
        let name = String::from_utf8(name_bytes.to_vec())
            .map_err(|_| diag("NOVA8005", "tensor directory name is not valid UTF-8"))?;
        let dtype_id = u16_at(tensors_bytes, cursor + 32)?;
        let rank = u32_at(tensors_bytes, cursor + 34)? as usize;
        if dtype_id != 1 {
            return Err(diag(
                "NOVA8007",
                format!("tensor {name:?} declares dtype id {dtype_id}; this checkpoint path serves unquantised f32 only"),
            ));
        }
        if rank == 0 || rank > 8 {
            return Err(diag("NOVA8005", format!("tensor {name:?} declares rank {rank}; rank must be between 1 and 8")));
        }
        let mut shape = Vec::with_capacity(rank);
        let mut volume: u64 = 1;
        let shape_at = cursor + 38;
        for i in 0..rank {
            let dim = u64_at(tensors_bytes, shape_at + i * 8)?;
            if dim == 0 {
                return Err(diag("NOVA8005", format!("tensor {name:?} declares a zero-sized dimension")));
            }
            volume = volume
                .checked_mul(dim)
                .ok_or_else(|| diag("NOVA8006", format!("tensor {name:?} shape volume overflowed")))?;
            shape.push(dim);
        }
        let strides_at = shape_at + rank * 8;
        let layout = u32_at(tensors_bytes, strides_at)?;
        if layout != 0 {
            return Err(diag(
                "NOVA8005",
                format!("tensor {name:?} declares layout {layout}; this checkpoint path requires layout 0 (row-major)"),
            ));
        }
        let expected_strides = row_major_strides(&shape);
        for i in 0..rank {
            let stride = u64_at(tensors_bytes, strides_at + 4 + i * 8)?;
            if stride != expected_strides[i] {
                return Err(diag(
                    "NOVA8005",
                    format!("tensor {name:?} declares strides inconsistent with row-major layout 0"),
                ));
            }
        }
        let quant_at = strides_at + 4 + rank * 8;
        let scale = f32::from_le_bytes(tensors_bytes[quant_at..quant_at + 4].try_into().map_err(|_| diag("NOVA8003", "quant scale field is truncated"))?);
        let zero_point = f32::from_le_bytes(tensors_bytes[quant_at + 4..quant_at + 8].try_into().map_err(|_| diag("NOVA8003", "quant zero-point field is truncated"))?);
        let group_size = u32_at(tensors_bytes, quant_at + 8)?;
        let quant_flags = u32_at(tensors_bytes, quant_at + 12)?;
        if scale != 1.0 || zero_point != 0.0 || group_size != 0 || quant_flags != 0 {
            return Err(diag(
                "NOVA8007",
                format!("tensor {name:?} declares quantisation parameters; this checkpoint path serves unquantised f32 only"),
            ));
        }
        let offset_at = quant_at + 16;
        let offset = u64_at(tensors_bytes, offset_at)?; // relative to WEIGHTS payload
        let size = u64_at(tensors_bytes, offset_at + 8)?;
        let checksum = u32_at(tensors_bytes, offset_at + 16)?;
        let expected_size = volume
            .checked_mul(4)
            .ok_or_else(|| diag("NOVA8006", format!("tensor {name:?} byte-size arithmetic overflowed")))?;
        if size != expected_size {
            return Err(diag(
                "NOVA8005",
                format!("tensor {name:?} declares size {size} but shape volume × f32 width gives {expected_size}"),
            ));
        }
        let start = usize::try_from(offset).map_err(|_| diag("NOVA8006", "tensor payload offset does not fit a usize"))?;
        let size_usize = usize::try_from(size).map_err(|_| diag("NOVA8006", "tensor payload size does not fit a usize"))?;
        let end = start.checked_add(size_usize).ok_or_else(|| diag("NOVA8006", "tensor payload offset + size overflowed"))?;
        let payload = weights_payload
            .get(start..end)
            .ok_or_else(|| diag("NOVA8003", format!("tensor {name:?} payload falls outside the WEIGHTS section")))?;
        let computed_crc = crc32c(payload);
        if computed_crc != checksum {
            return Err(diag(
                "NOVA8004",
                format!("tensor {name:?} payload checksum mismatch (declared {checksum:#010x}, computed {computed_crc:#010x})"),
            ));
        }
        volume_sum = volume_sum
            .checked_add(volume)
            .ok_or_else(|| diag("NOVA8006", "parameter count arithmetic overflowed"))?;
        out.push((name, shape, offset, size, checksum));
        cursor = offset_at + 20;
    }
    if out.len() as u64 != u64::from(declared_count) {
        return Err(diag(
            "NOVA8005",
            format!("tensor directory holds {} entries but the header declares {declared_count}", out.len()),
        ));
    }
    if volume_sum != declared_volume {
        return Err(diag(
            "NOVA8005",
            format!("tensor directory shape volumes sum to {volume_sum} but the header declares parameter_count {declared_volume}"),
        ));
    }
    Ok(out)
}

fn params_blocks_from_words(blocks: Vec<Vec<f32>>) -> Result<TrainParams, Diagnostic> {
    let expected = expected_tensors();
    if blocks.len() != expected.len() {
        return Err(diag("NOVA8006", "parameter block count mismatch"));
    }
    let mut iter = blocks.into_iter();
    let mut next = || -> Result<Vec<f32>, Diagnostic> {
        iter.next()
            .ok_or_else(|| diag("NOVA8006", "parameter block stream ended early"))
    };
    let mut params = TrainParams {
        embed: next()?,
        final_norm: next()?,
        norm_attn: std::array::from_fn(|_| Vec::new()),
        norm_ffn: std::array::from_fn(|_| Vec::new()),
        q: std::array::from_fn(|_| Vec::new()),
        k: std::array::from_fn(|_| Vec::new()),
        v: std::array::from_fn(|_| Vec::new()),
        o: std::array::from_fn(|_| Vec::new()),
        gate: std::array::from_fn(|_| Vec::new()),
        up: std::array::from_fn(|_| Vec::new()),
        down: std::array::from_fn(|_| Vec::new()),
    };
    for layer in 0..LAYERS {
        params.norm_attn[layer] = next()?;
        params.norm_ffn[layer] = next()?;
        params.q[layer] = next()?;
        params.k[layer] = next()?;
        params.v[layer] = next()?;
        params.o[layer] = next()?;
        params.gate[layer] = next()?;
        params.up[layer] = next()?;
        params.down[layer] = next()?;
    }
    Ok(params)
}

fn parse_arch_desc(bytes: &[u8]) -> Result<ArchitectureId2, Diagnostic> {
    if bytes.len() != ARCH_DESC_LEN {
        return Err(diag("NOVA8005", format!("ARCH_DESC is {} bytes; exactly 40 are required", bytes.len())));
    }
    if bytes[34..].iter().any(|&b| b != 0) {
        return Err(diag("NOVA8005", "ARCH_DESC padding bytes (34..40) are not zero-filled"));
    }
    let block_count = u32::from_le_bytes(bytes[0..4].try_into().expect("4 LE bytes"));
    let head_count = u32::from_le_bytes(bytes[4..8].try_into().expect("4 LE bytes"));
    let head_dim = u32::from_le_bytes(bytes[8..12].try_into().expect("4 LE bytes"));
    let kv_head_count = u32::from_le_bytes(bytes[12..16].try_into().expect("4 LE bytes"));
    let ffn_width = u32::from_le_bytes(bytes[16..20].try_into().expect("4 LE bytes"));
    let norm_type = u16::from_le_bytes(bytes[20..22].try_into().expect("2 LE bytes"));
    let position_type = u16::from_le_bytes(bytes[22..24].try_into().expect("2 LE bytes"));
    let vocab_size = u32::from_le_bytes(bytes[24..28].try_into().expect("4 LE bytes"));
    let tying_flags = u32::from_le_bytes(bytes[28..32].try_into().expect("4 LE bytes"));
    let quant_scheme_id = u16::from_le_bytes(bytes[32..34].try_into().expect("2 LE bytes"));
    fn arch_mismatch(what: &str) -> Diagnostic {
        diag("NOVA8007", format!("ARCH_DESC {what} differs from the §4-shaped contract this checkpoint path serves"))
    }
    if block_count != LAYERS as u32 { return Err(arch_mismatch("block_count")); }
    if head_count != HEADS as u32 { return Err(arch_mismatch("head_count")); }
    if head_dim != HEAD_DIM as u32 { return Err(arch_mismatch("head_dim")); }
    if kv_head_count != KV_HEADS as u32 { return Err(arch_mismatch("kv_head_count")); }
    if ffn_width != FFN_WIDTH as u32 { return Err(arch_mismatch("ffn_width")); }
    if norm_type != 1 { return Err(arch_mismatch("norm_type")); }
    if position_type != 1 { return Err(arch_mismatch("position_type")); }
    if vocab_size != VOCAB as u32 { return Err(arch_mismatch("vocab_size")); }
    if tying_flags & 1 == 0 { return Err(arch_mismatch("tying_flags bit 0")); }
    if quant_scheme_id != 0 { return Err(arch_mismatch("quant_scheme_id")); }
    Ok(ArchitectureId2)
}

struct ArchitectureId2;

/// Validate a complete `.nvc` image and build the resumable state from it.
pub fn from_bytes(file: &[u8]) -> Result<Checkpoint, Diagnostic> {
    if file.len() < 16 {
        return Err(diag("NOVA8003", format!("file is {} bytes, shorter than the fixed header prefix", file.len())));
    }
    if file.len() as u64 > MAX_FILE_BYTES {
        return Err(diag("NOVA8005", format!("file of {} bytes exceeds the reader maximum {MAX_FILE_BYTES}", file.len())));
    }
    if &file[0..4] != NVC_MAGIC {
        return Err(diag("NOVA8001", "file does not carry the NVC\\x01 magic and version byte"));
    }
    let format_major = u16_at(file, 4)?;
    let _format_minor = u16_at(file, 6)?;
    let flags = u32_at(file, 8)?;
    let endianness = &file[12..16];
    if format_major != NVC_FORMAT_MAJOR {
        return Err(diag("NOVA8002", format!("format major version {format_major} is not supported by this reader (supports {NVC_FORMAT_MAJOR})")));
    }
    if endianness != b"\x01\x02\x03\x04" {
        return Err(diag("NOVA8001", "endianness marker is not exactly 01 02 03 04"));
    }
    if flags != NVC_EMBEDDED {
        return Err(diag("NOVA8005", format!("header flags {flags:#010x}; this format version requires exactly bit 0 (EMBEDDED)")));
    }
    let tool_len = u32_at(file, 16)? as usize;
    if tool_len != PRODUCER_TOOLCHAIN.len() {
        return Err(diag("NOVA8005", format!("producer_toolchain declares {tool_len} bytes; this format version requires exactly {}", PRODUCER_TOOLCHAIN.len())));
    }
    let tool_end = 20 + tool_len;
    let producer_toolchain = std::str::from_utf8(&file[20..tool_end])
        .map_err(|_| diag("NOVA8005", "producer_toolchain is not valid UTF-8"))?
        .to_owned();
    if producer_toolchain.as_bytes() != PRODUCER_TOOLCHAIN {
        return Err(diag("NOVA8007", format!("producer toolchain {producer_toolchain:?} is not supported by this reader (expected {:?})", String::from_utf8_lossy(PRODUCER_TOOLCHAIN))));
    }
    let architecture_id = u32_at(file, tool_end)?;
    let parameter_count = u64_at(file, tool_end + 4)?;
    let tensor_count = u32_at(file, tool_end + 12)?;
    let quant_scheme_id = u16_at(file, tool_end + 16)?;
    let metadata_length = u32_at(file, tool_end + 18)?;
    let header_length = u32_at(file, tool_end + 22)? as u64;
    let section_table_offset = u64_at(file, tool_end + 26)?;
    let section_count = u32_at(file, tool_end + 34)?;
    let checksum_offset = tool_end + 38;
    if file.len() < checksum_offset + 4 {
        return Err(diag("NOVA8003", format!("file is {} bytes, shorter than the header checksum field", file.len())));
    }
    let declared_checksum = u32_at(file, checksum_offset)?;
    let computed_header = crc32c(&file[..checksum_offset]);
    if computed_header != declared_checksum {
        return Err(diag("NOVA8004", format!("header checksum mismatch (declared {declared_checksum:#010x}, computed {computed_header:#010x})")));
    }
    if header_length < (checksum_offset as u64 + 4) {
        return Err(diag("NOVA8005", format!("header_length {header_length} is smaller than the header checksum field end {}", checksum_offset + 4)));
    }
    if (header_length & 7) != 0 {
        return Err(diag("NOVA8010", format!("header_length {header_length} is not 8-byte aligned")));
    }
    if header_length > file.len() as u64 {
        return Err(diag("NOVA8003", format!("header_length {header_length} exceeds the file size {}", file.len())));
    }
    if file[checksum_offset + 4..header_length as usize].iter().any(|&b| b != 0) {
        return Err(diag("NOVA8005", "header padding between the checksum field and header_length is not zero-filled"));
    }
    if section_table_offset != header_length {
        return Err(diag("NOVA8005", format!("section table offset {section_table_offset} does not equal header_length {header_length}")));
    }
    if quant_scheme_id != 0 {
        return Err(diag("NOVA8008", format!("quantisation scheme id {quant_scheme_id} is not supported (0 none)")));
    }
    if architecture_id != CHECKPOINT_ARCHITECTURE_ID {
        return Err(diag(
            "NOVA8007",
            format!("architecture id {architecture_id} is not supported by this checkpoint reader (supported: {CHECKPOINT_ARCHITECTURE_ID}; id 1 is the synthetic tiny architecture)"),
        ));
    }
    if tensor_count != CHECKPOINT_TENSOR_COUNT {
        return Err(diag("NOVA8007", format!("tensor count {tensor_count} is not the §4-shaped contract ({CHECKPOINT_TENSOR_COUNT})")));
    }
    if parameter_count != PARAMETER_COUNT {
        return Err(diag("NOVA8007", format!("parameter count {parameter_count} is not the §4-shaped contract ({PARAMETER_COUNT})")));
    }

    // ── sections: all 9 mandatory; anything unknown is refused ──
    let sections = read_sections(file, section_table_offset, section_count)?;
    for section in &sections {
        if !KNOWN_MANDATORY.contains(&section.name.as_str()) {
            return Err(diag(
                "NOVA8009",
                format!("unknown mandatory section {:?} is not part of this checkpoint format", section.name),
            ));
        }
    }
    for mandatory in KNOWN_MANDATORY {
        if !sections.iter().any(|section| section.name == *mandatory) {
            return Err(diag(
                "NOVA8009",
                format!("mandatory section {mandatory} is absent — the checkpoint is incomplete and is refused (§6 atomicity rule)"),
            ));
        }
    }
    for section in &sections {
        verify_section_crc(file, section)?;
    }
    let section_bytes = |name: &str| -> Result<&[u8], Diagnostic> {
        let section = sections.iter().find(|s| s.name == name).expect("presence enforced above");
        slice_at(file, section.offset, section.size)
    };

    // ── META: size cross-check and format marker ──
    let meta = section_bytes("META")?;
    if meta.len() as u64 != u64::from(metadata_length) {
        return Err(diag("NOVA8005", format!("META section size {} does not match metadata_length {metadata_length}", meta.len())));
    }
    if !meta.windows(5).any(|window| window == b"nvc/1") {
        return Err(diag("NOVA8005", "META payload does not declare the nvc/1 format marker"));
    }

    // ── ARCH_DESC ──
    let arch = section_bytes("ARCH_DESC")?;
    parse_arch_desc(arch)?;

    // ── WEIGHTS + TENSORS: directory validated, payloads CRC-checked ──
    let weights = section_bytes("WEIGHTS")?;
    let directory = section_bytes("TENSORS")?;
    let tensors = parsed_tensor_directory(weights, directory, tensor_count, parameter_count)?;
    let expected = expected_tensors();
    for (tensor, (expected_name, expected_shape)) in tensors.iter().zip(expected.iter()) {
        if tensor.0 != *expected_name {
            return Err(diag(
                "NOVA8007",
                format!("tensor directory entry {:?} does not match the §4-shaped order (expected {:?})", tensor.0, expected_name),
            ));
        }
        if tensor.1 != *expected_shape {
            return Err(diag(
                "NOVA8007",
                format!("tensor {:?} declares shape {:?}; the §4-shaped contract requires {expected_shape:?}", tensor.0, tensor.1),
            ));
        }
    }

    // ── OPTIMISER ──
    let optimiser = section_bytes("OPTIMISER")?;
    if optimiser.len() < 20 {
        return Err(diag("NOVA8005", "OPTIMISER section is truncated"));
    }
    let optimiser_kind = u32_at(optimiser, 0)?;
    if optimiser_kind != OPTIMISER_KIND_ADAM {
        return Err(diag("NOVA8007", format!("optimiser kind {optimiser_kind} is not supported by this reader (1 = bias-corrected Adam)")));
    }
    let beta1 = f32::from_le_bytes(optimiser[4..8].try_into().expect("4 LE bytes"));
    let beta2 = f32::from_le_bytes(optimiser[8..12].try_into().expect("4 LE bytes"));
    let eps = f32::from_le_bytes(optimiser[12..16].try_into().expect("4 LE bytes"));
    let optimiser_count = u32_at(optimiser, 16)? as usize;
    if optimiser_count != CHECKPOINT_TENSOR_COUNT as usize {
        return Err(diag("NOVA8005", format!("OPTIMISER declares {optimiser_count} tensors; the §4-shaped contract requires {CHECKPOINT_TENSOR_COUNT}")));
    }
    let mut words: Vec<Vec<f32>> = Vec::with_capacity(tensors.len());
    let mut m_words: Vec<Vec<f32>> = Vec::with_capacity(tensors.len());
    let mut v_words: Vec<Vec<f32>> = Vec::with_capacity(tensors.len());
    let mut m_lens = Vec::with_capacity(tensors.len());
    let mut v_lens = Vec::with_capacity(tensors.len());
    let mut at = 20usize;
    for (name, shape, offset, size, _checksum) in &tensors {
        if at + 32 + 8 + 8 > optimiser.len() {
            return Err(diag("NOVA8005", format!("OPTIMISER entry for tensor {name:?} is truncated")));
        }
        let name_field = &optimiser[at..at + 32];
        let name_end = name_field.iter().position(|&b| b == 0).unwrap_or(32);
        let entry_name = std::str::from_utf8(&name_field[..name_end])
            .map_err(|_| diag("NOVA8005", "OPTIMISER entry name is not valid UTF-8"))?;
        if entry_name != name.as_str() {
            return Err(diag(
                "NOVA8005",
                format!("OPTIMISER entry {entry_name:?} does not match the tensor directory order (expected {name:?})"),
            ));
        }
        let m_elems = u64_at(optimiser, at + 32)?;
        let v_elems = u64_at(optimiser, at + 40)?;
        let volume = shape_volume(shape);
        if m_elems != volume || v_elems != volume {
            return Err(diag(
                "NOVA8005",
                format!("OPTIMISER entry for tensor {name:?} declares m/v sizes ({m_elems}/{v_elems}) != the tensor volume ({volume})"),
            ));
        }
        let m_bytes = m_elems as usize * 4;
        let v_bytes = v_elems as usize * 4;
        let m_start = at + 48;
        let v_start = m_start + m_bytes;
        let v_end = v_start + v_bytes;
        if v_end > optimiser.len() {
            return Err(diag("NOVA8005", format!("OPTIMISER entry for tensor {name:?} exceeds the section")));
        }
        let m_payload: Vec<f32> = optimiser[m_start..v_start]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("chunks_exact(4)")))
            .collect();
        let v_payload: Vec<f32> = optimiser[v_start..v_end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("chunks_exact(4)")))
            .collect();
        m_lens.push(m_elems);
        v_lens.push(v_elems);
        m_words.push(m_payload);
        v_words.push(v_payload);
        let w_start = usize::try_from(*offset).map_err(|_| diag("NOVA8006", "tensor offset does not fit a usize"))?;
        let w_end = w_start + *size as usize;
        let w_payload = &weights[w_start..w_end];
        let w_values: Vec<f32> = w_payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("chunks_exact(4)")))
            .collect();
        words.push(w_values);
        at = v_end;
    }
    let _ = m_lens;
    let _ = v_lens;

    // ── params/m/v reconstruction ──
    let params = params_blocks_from_words(words)?;
    let mut m = backward::ParamsGrad::zeros();
    let mut v = backward::ParamsGrad::zeros();
    {
        let m_blocks = m.blocks_mut();
        let v_blocks = v.blocks_mut();
        for ((m_block, v_block), (m_words_block, v_words_block)) in
            m_blocks.into_iter().zip(v_blocks).zip(m_words.into_iter().zip(v_words))
        {
            if m_block.len() != m_words_block.len() || v_block.len() != v_words_block.len() {
                return Err(diag("NOVA8006", "optimiser block length mismatch"));
            }
            m_block.copy_from_slice(&m_words_block);
            v_block.copy_from_slice(&v_words_block);
        }
    }

    // ── STEP_COUNTER / RNG_STATE / DATA_CURSOR / COMPLETION ──
    let step_counter = section_bytes("STEP_COUNTER")?;
    if step_counter.len() != STEP_COUNTER_LEN {
        return Err(diag("NOVA8005", format!("STEP_COUNTER is {} bytes; exactly 8 are required", step_counter.len())));
    }
    let step = u64::from_le_bytes(step_counter.try_into().expect("8 LE bytes"));
    let rng_state = section_bytes("RNG_STATE")?;
    if rng_state.len() != RNG_STATE_LEN {
        return Err(diag("NOVA8005", format!("RNG_STATE is {} bytes; exactly 20 are required", rng_state.len())));
    }
    let rng_kind = u32_at(rng_state, 0)?;
    if rng_kind != RNG_KIND_FIXTURE {
        return Err(diag("NOVA8007", format!("RNG_STATE kind {rng_kind} is not supported by this reader (1 = FIXTURE)")));
    }
    let rng_seed = u64_at(rng_state, 4)?;
    let rng_stream_offset = u64_at(rng_state, 12)?;
    let data_cursor = section_bytes("DATA_CURSOR")?;
    if data_cursor.len() != DATA_CURSOR_LEN {
        return Err(diag("NOVA8005", format!("DATA_CURSOR is {} bytes; exactly 24 are required", data_cursor.len())));
    }
    let corpus_fnv1a = u64_at(data_cursor, 0)?;
    let data_shard = u64_at(data_cursor, 8)?;
    let sample = u64_at(data_cursor, 16)?;
    let completion = section_bytes("COMPLETION")?;
    if completion != b"NOVA1\0\0\0" {
        return Err(diag("NOVA8005", "COMPLETION section carries an unexpected payload; the checkpoint is refused"));
    }

    // ── footprint ──
    let mut footprint = header_length;
    footprint = checked_add_u64(footprint, section_table_bytes(section_count), "section table footprint")?;
    for section in &sections {
        footprint = checked_add_u64(align_up_8(footprint), section.size, "section footprint")?;
    }
    footprint = align_up_8(footprint);

    Ok(Checkpoint {
        step,
        rng_seed,
        rng_stream_offset,
        corpus_fnv1a,
        data_shard,
        sample,
        optimiser_kind,
        beta1,
        beta2,
        eps,
        parameter_count,
        tensor_count,
        declared_footprint: footprint,
        params,
        m,
        v,
    })
}

fn section_table_bytes(section_count: u32) -> u64 {
    u64::from(section_count) * 40
}

/// Write a checkpoint to `path` — atomically.
///
/// The image is fully built and validated in memory, written to a
/// **temporary name in the destination directory** (create + truncate,
/// flushed via `sync_all`), and only then renamed into place. Any failure
/// before the rename removes the temporary file and leaves `path`
/// untouched — no partial checkpoint is ever visible at `path`.
pub fn save_checkpoint(path: &Path, input: &CheckpointInput<'_>) -> Result<(), Diagnostic> {
    let bytes = encode_checkpoint(input)?;
    let parent = path.parent().ok_or_else(|| {
        diag("NOVA8003", format!("checkpoint path {} has no parent directory", path.display()))
    })?;
    let file_name = path.file_name().and_then(|name| name.to_str()).ok_or_else(|| {
        diag("NOVA8003", format!("checkpoint path {} is not a file path", path.display()))
    })?;
    let temp = parent.join(format!(
        ".{}-{}-{}.tmp",
        file_name,
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> Result<(), Diagnostic> {
        let mut file = fs::File::create(&temp)
            .map_err(|e| diag("NOVA8003", format!("checkpoint temp file cannot be created at {}: {e}", temp.display())))?;
        file.write_all(&bytes)
            .map_err(|e| diag("NOVA8003", format!("checkpoint cannot be written to {}: {e}", temp.display())))?;
        file.sync_all()
            .map_err(|e| diag("NOVA8003", format!("checkpoint cannot be synced at {}: {e}", temp.display())))?;
        Ok(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    fs::rename(&temp, path).map_err(|e| {
        let _ = fs::remove_file(&temp);
        diag("NOVA8003", format!("checkpoint cannot be renamed into place at {}: {e}", path.display()))
    })
}

/// Load and validate a checkpoint from `path`.
///
/// Any validation failure — bad magic, unsupported version, wrong
/// architecture id, inconsistent cross-references, CRC mismatch, absent
/// `COMPLETION` — refuses the checkpoint with a registered `NOVA8xxx`
/// code. Nothing from the file is trusted before the whole validation
/// passes.
pub fn load_checkpoint(path: &Path) -> Result<Checkpoint, Diagnostic> {
    let bytes = fs::read(path)
        .map_err(|e| diag("NOVA8003", format!("checkpoint cannot be read from {}: {e}", path.display())))?;
    from_bytes(&bytes)
}
