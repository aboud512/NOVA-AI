//! The synthetic fixture builder — deterministic bytes for a tiny random-seed
//! model and tokenizer.
//!
//! **Test and diagnostic tooling.** The model written by
//! [`build_synthetic_model`] is a path sample: 2 Transformer layers, hidden
//! size 16, vocabulary 64, tensors drawn from a splitmix64 stream seeded
//! with [`TINY_SEED`] (20260813). It is **not a model**, **not a capability**,
//! **not a release** and **never a benchmark claim**. No real weights are
//! read, stored or referenced anywhere in this crate.
//!
//! * Same seed ⇒ **byte-identical** file (proven by the test suites).
//! * Different seed ⇒ different tensor payloads and different bytes.
//! * Nothing here is committed as a binary fixture — the test suites build
//!   containers into temporary directories. `.gitignore` already excludes
//!   `*.nvm` and `*.nvt`.
//!
//! The builders also produce the deliberately broken containers used by the
//! corruption suites (see [`SyntheticModelVariant`] and
//! [`SyntheticTokenizerVariant`]). Section order in the table is the order
//! the payloads are laid in the file; the reader does not depend on it (no
//! canonical section order is published — `MODEL_FORMAT_SPEC.md` §3.2
//! references one that §7 does not enumerate).
//!
//! ## The §4-shaped real fixture (P6-A1 — Addendum to Phase 6, 2026-11-14)
//!
//! [`build_real_model`] writes a second, distinct artefact: a decoder-only
//! Transformer `.nvm` sized after §4 of `INFERENCE_ENGINE_SPEC.md` —
//! architecture id `2`, hidden 64, 4 pre-norm blocks, 4 attention heads,
//! 2 key/value heads (grouped-query attention), head dimension 16, FFN
//! width 256, vocabulary 262 (unified with the byte-level BPE tokenizer),
//! tied embeddings (`tying_flags` bit 0 = 1, no `lm_head.weight`), RMSNorm
//! and RoPE (provisional descriptor ids, exactly as in the synthetic
//! fixture), no quantisation. The weight tensors are **random**, drawn
//! from a splitmix64 stream seeded with the caller's seed (the reference
//! seed is 20260813) with a Gaussian distribution scaled `1/sqrt(fan_in)`
//! (for each tensor, `fan_in` is the last axis of its shape — the input
//! axis of a row-major `[out, in]` projection, or the width of a 1-D norm
//! vector; there are no zero/zebrane-initialised tensors).
//!
//! This fixture is a **path sample**. It carries no learned structure,
//! it is **not a model**, **not a capability**, **not a release** and
//! **never a benchmark claim**; random weights cannot establish any
//! capability. It is **not the §4 implementation** either — the
//! architecture work (pre-norm structure, RoPE, SwiGLU, GQA, KV cache,
//! EOS) begins at P6-A2, and nothing in this module executes a forward
//! pass or a token sampling step. `REAL_MAX_POSITIONS` (64) is recorded
//! as a fixture constant only; it is **not** a container field — the
//! fixed 40-byte `ARCH_DESC` layout is unchanged. `architecture_id = 2`
//! is provisional (documented in `PHASE6_REPORT.md`); id `1` remains the
//! synthetic tiny architecture. The synthetic design above is unchanged:
//! same seed ⇒ byte-identical synthetic bytes.
//!
//! Nothing here is committed as a binary fixture — the test suites build
//! containers into temporary directories. `.gitignore` already excludes
//! `*.nvm`.

use crate::SectionInfo;

/// The fixed seed of the tiny synthetic model.
pub const TINY_SEED: u64 = 20260813;

/// Number of Transformer blocks in the synthetic architecture descriptor.
pub const TINY_LAYERS: u32 = 2;
/// Hidden width of the synthetic architecture.
pub const TINY_HIDDEN: u64 = 16;
/// Vocabulary size of the synthetic architecture and tokenizer.
pub const TINY_VOCAB: u64 = 64;
/// Head count of the synthetic architecture descriptor.
pub const TINY_HEADS: u32 = 2;
/// Head dimension of the synthetic architecture descriptor.
pub const TINY_HEAD_DIM: u32 = 8;
/// Feed-forward width of the synthetic architecture descriptor.
pub const TINY_FFN_WIDTH: u32 = 32;

/// The `producer_toolchain` string written into every fixture container.
pub const FIXTURE_TOOLCHAIN: &[u8] = b"nova-models fixture 0.1.0 (synthetic)";

/// The `producer_toolchain` string written into the §4-shaped real fixture's containers.
pub const REAL_TOOLCHAIN: &[u8] = b"nova-models fixture 0.1.0 (real-small)";
/// Architecture id of the §4-shaped small architecture (P6-A1 addendum).
/// `1` remains the synthetic tiny architecture. Id `2` is **provisional**.
pub const REAL_ARCHITECTURE_ID: u32 = 2;
/// Transformer blocks in the §4-shaped small architecture.
pub const REAL_LAYERS: u32 = 4;
/// Hidden width.
pub const REAL_HIDDEN: u64 = 64;
/// Vocabulary size — unified with the byte-level BPE tokenizer (`TOKENIZER_VOCAB_SIZE = 262`).
pub const REAL_VOCAB: u64 = 262;
/// Query head count.
pub const REAL_HEADS: u32 = 4;
/// Key/value head count (one K and one V projection serve a group of query heads).
pub const REAL_KV_HEADS: u32 = 2;
/// Head dimension.
pub const REAL_HEAD_DIM: u32 = 16;
/// Feed-forward width.
pub const REAL_FFN_WIDTH: u32 = 256;
/// Row width of the K and V projections (`kv_heads · head_dim`).
pub const REAL_KV_WIDTH: u64 = REAL_KV_HEADS as u64 * REAL_HEAD_DIM as u64;
/// Maximum sequence positions the §4-shaped fixture is shaped for.
/// **Not** a container field — the 40-byte `ARCH_DESC` layout is unchanged.
pub const REAL_MAX_POSITIONS: u64 = 64;

/// Deterministic splitmix64 stream — the only randomness source in the fixtures.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A `f32` in `[-1, 1)`.
    fn next_f32(&mut self) -> f32 {
        let unit = (self.next_u64() >> 40) as u32; // 24 bits of mantissa
        (unit as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }

    /// A value in `0..upper`.
    fn below(&mut self, upper: u64) -> u64 {
        self.next_u64() % upper
    }

    /// A `f64` uniform in `(0, 1]` — shifted off zero so the Box-Muller `ln` is finite.
    fn next_open01(&mut self) -> f64 {
        // 53 bits of mantissa from the 64-bit stream.
        let unit = self.next_u64() >> 11;
        ((unit as f64) + 0.5) / (1u64 << 53) as f64
    }

    /// A standard Gaussian via the Box-Muller transform.
    ///
    /// This is the only place transcendental math enters the fixtures; the
    /// distribution is Gaussian with zero mean and unit variance. Callers
    /// scale by `1/sqrt(fan_in)`; see [`gaussian_payload`].
    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        let radius = (-2.0 * u1.ln()).sqrt();
        (radius * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn align_up_8(value: u64) -> u64 {
    value.checked_add(7).expect("fixture offsets stay small") & !7
}

fn crc32c(data: &[u8]) -> u32 {
    nova_ir::crc32c::crc32c(data)
}

fn meta_payload(seed: u64) -> Vec<u8> {
    format!(
        "{{\"name\":\"nova-synthetic-tiny\",\"seed\":{seed},\"layers\":{TINY_LAYERS},\"hidden\":{TINY_HIDDEN},\"vocab\":{TINY_VOCAB},\"note\":\"synthetic random tensors — a path sample, never a capability\"}}"
    )
    .into_bytes()
}

fn arch_payload() -> Vec<u8> {
    let mut arch_payload = Vec::with_capacity(40);
    arch_payload.extend_from_slice(&TINY_LAYERS.to_le_bytes()); // block_count
    arch_payload.extend_from_slice(&TINY_HEADS.to_le_bytes()); // head_count
    arch_payload.extend_from_slice(&TINY_HEAD_DIM.to_le_bytes()); // head_dim
    arch_payload.extend_from_slice(&TINY_HEADS.to_le_bytes()); // kv_head_count
    arch_payload.extend_from_slice(&TINY_FFN_WIDTH.to_le_bytes()); // ffn_width
    arch_payload.extend_from_slice(&1u16.to_le_bytes()); // norm_type = RMSNorm (provisional id)
    arch_payload.extend_from_slice(&1u16.to_le_bytes()); // position_type = RoPE (provisional id)
    arch_payload.extend_from_slice(&(TINY_VOCAB as u32).to_le_bytes()); // vocab_size
    arch_payload.extend_from_slice(&0u32.to_le_bytes()); // tying_flags
    arch_payload.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    arch_payload.extend_from_slice(&[0u8; 6]); // zero padding to exactly 40 bytes
    debug_assert_eq!(arch_payload.len(), 40);
    arch_payload
}

/// One tensor the synthetic model carries: a name and a shape.
#[derive(Debug, Clone)]
struct TensorSpec {
    name: String,
    shape: Vec<u64>,
}

fn tiny_tensor_specs() -> Vec<TensorSpec> {
    let mut specs = vec![
        TensorSpec { name: "embed.weight".into(), shape: vec![TINY_VOCAB, TINY_HIDDEN] },
        TensorSpec { name: "lm_head.weight".into(), shape: vec![TINY_VOCAB, TINY_HIDDEN] },
        TensorSpec { name: "final_norm.weight".into(), shape: vec![TINY_HIDDEN] },
    ];
    for layer in 0..TINY_LAYERS {
        specs.push(TensorSpec {
            name: format!("layers.{layer}.attn.weight"),
            shape: vec![TINY_HIDDEN, TINY_HIDDEN],
        });
        specs.push(TensorSpec {
            name: format!("layers.{layer}.ffn.weight"),
            shape: vec![u64::from(TINY_FFN_WIDTH), TINY_HIDDEN],
        });
    }
    specs
}

fn row_major_strides(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1u64; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Size of one tensor directory entry.
fn directory_entry_size(rank: u64) -> u64 {
    32 // name
        + 2 // dtype
        + 4 // rank
        + 8 * rank // shape
        + 4 // layout
        + 8 * rank // strides
        + 16 // quant_params
        + 8 + 8 + 4 // offset, size, checksum
}

/// A section payload and its table flags, before the table is laid out.
struct SectionOut {
    name: String,
    payload: Vec<u8>,
    flags: u32,
}

/// Lay sections out sequentially from `sections_start`, 8-aligned, and return the table entries.
fn layout_sections(sections: &[SectionOut], sections_start: u64) -> Vec<SectionInfo> {
    let mut laid = Vec::with_capacity(sections.len());
    let mut cursor = sections_start;
    for section in sections {
        let offset = align_up_8(cursor);
        cursor = offset + section.payload.len() as u64;
        laid.push(SectionInfo {
            name: section.name.clone(),
            offset,
            size: section.payload.len() as u64,
            checksum: crc32c(&section.payload),
            flags: section.flags,
        });
    }
    laid
}

fn table_bytes(entries: &[SectionInfo]) -> Vec<u8> {
    let mut table = Vec::with_capacity(entries.len() * 40);
    for entry in entries {
        let mut name_field = [0u8; 16];
        name_field[..entry.name.len()].copy_from_slice(entry.name.as_bytes());
        table.extend_from_slice(&name_field);
        table.extend_from_slice(&entry.offset.to_le_bytes());
        table.extend_from_slice(&entry.size.to_le_bytes());
        table.extend_from_slice(&entry.checksum.to_le_bytes());
        table.extend_from_slice(&entry.flags.to_le_bytes());
    }
    table
}

fn assemble_file(header: Vec<u8>, header_length: u64, table_offset: u64, laid: &[SectionInfo], sections: &[SectionOut]) -> Vec<u8> {
    let table = table_bytes(laid);
    let total = laid
        .last()
        .map(|s| s.offset + s.size)
        .unwrap_or(table_offset + table.len() as u64);
    let mut file = Vec::with_capacity(total as usize);
    file.extend_from_slice(&header);
    file.resize(table_offset as usize, 0);
    file.extend_from_slice(&table);
    for entry in laid {
        file.resize(entry.offset as usize, 0);
        let section = sections
            .iter()
            .find(|s| s.name == entry.name)
            .expect("every laid section exists in the section list");
        file.extend_from_slice(&section.payload);
    }
    debug_assert_eq!(file.len() as u64, total);
    let _ = header_length;
    file
}

/// The `.nvm` variants the fixture can build. `Missing*` produce containers
/// that are deliberately invalid in exactly one way each, for the corruption
/// suites.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticModelVariant {
    /// The standard, valid tiny synthetic model.
    Standard,
    /// `ARCH_DESC` is replaced by an unknown optional section — the mandatory architecture descriptor is absent.
    MissingArchDescriptor,
    /// The `META` section is absent.
    MissingMeta,
    /// The `TENSORS` section is absent.
    MissingTensors,
    /// An additional unknown optional section `XNOVA7` is present — it must be skipped, not rejected.
    UnknownOptionalSection,
}

/// Build the synthetic `.nvm` container bytes.
///
/// Same seed ⇒ byte-identical output. The container is valid for
/// [`crate::nvm::ModelInventory::open`] unless `variant` says otherwise.
pub fn build_synthetic_model(seed: u64) -> Vec<u8> {
    build_synthetic_model_variant(seed, SyntheticModelVariant::Standard)
}

/// Build a (possibly deliberately broken) synthetic `.nvm` container.
pub fn build_synthetic_model_variant(seed: u64, variant: SyntheticModelVariant) -> Vec<u8> {
    let specs = tiny_tensor_specs();
    let mut rng = Rng::new(seed);

    // Tensor payloads — random f32 bytes drawn from the seed.
    let payloads: Vec<Vec<u8>> = specs
        .iter()
        .map(|spec| {
            let count: u64 = spec.shape.iter().product();
            let mut bytes = Vec::with_capacity((count * 4) as usize);
            for _ in 0..count {
                bytes.extend_from_slice(&rng.next_f32().to_le_bytes());
            }
            bytes
        })
        .collect();

    // WEIGHTS payload: payload blocks 8-aligned relative to the file
    // (sections are 8-aligned and blocks are 8-aligned).
    let mut weights_payload = Vec::new();
    let mut rel_offsets = Vec::with_capacity(specs.len());
    for payload in &payloads {
        let aligned = align_up_8(weights_payload.len() as u64);
        weights_payload.resize(aligned as usize, 0);
        rel_offsets.push(weights_payload.len() as u64);
        weights_payload.extend_from_slice(payload);
    }

    let meta = meta_payload(seed);
    let arch = arch_payload();
    let directory_size: u64 = specs
        .iter()
        .map(|spec| directory_entry_size(spec.shape.len() as u64))
        .sum();
    let parameter_count: u64 = specs
        .iter()
        .map(|spec| spec.shape.iter().product::<u64>())
        .sum();

    // Section list; TENSORS payload is filled in once absolute offsets are known.
    let mut sections: Vec<SectionOut> = Vec::with_capacity(5);
    if variant != SyntheticModelVariant::MissingMeta {
        sections.push(SectionOut { name: "META".into(), payload: meta, flags: 0 });
    }
    match variant {
        SyntheticModelVariant::MissingArchDescriptor => {
            sections.push(SectionOut {
                name: "XDESC".into(),
                payload: b"unknown optional stand-in".to_vec(),
                flags: 0x1,
            });
        }
        _ => {
            sections.push(SectionOut { name: "ARCH_DESC".into(), payload: arch, flags: 0 });
        }
    }
    if variant != SyntheticModelVariant::MissingTensors {
        sections.push(SectionOut {
            name: "TENSORS".into(),
            payload: vec![0u8; directory_size as usize],
            flags: 0,
        });
    }
    sections.push(SectionOut { name: "WEIGHTS".into(), payload: weights_payload, flags: 0x2 });
    if variant == SyntheticModelVariant::UnknownOptionalSection {
        sections.push(SectionOut {
            name: "XNOVA7".into(),
            payload: b"optional section payload - skipped by readers".to_vec(),
            flags: 0x1,
        });
    }

    // Lay out sections.
    let tool = FIXTURE_TOOLCHAIN;
    let header_fields_len = 4 + 2 + 2 + 4 + 4 // magic, major, minor, flags, endianness
        + 4 + tool.len() as u64 // producer_toolchain
        + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4; // architecture_id .. header_checksum
    let header_length = align_up_8(header_fields_len);
    let table_offset = header_length;
    let sections_start = align_up_8(table_offset + sections.len() as u64 * 40);
    let laid = layout_sections(&sections, sections_start);
    let weights_offset = laid
        .iter()
        .find(|s| s.name == "WEIGHTS")
        .expect("WEIGHTS section always present")
        .offset;

    // Build the tensor directory now that absolute offsets are known.
    if variant != SyntheticModelVariant::MissingTensors {
        let mut directory = Vec::with_capacity(directory_size as usize);
        for (index, spec) in specs.iter().enumerate() {
            let rank = spec.shape.len() as u32;
            let mut name_field = [0u8; 32];
            name_field[..spec.name.len()].copy_from_slice(spec.name.as_bytes());
            directory.extend_from_slice(&name_field);
            directory.extend_from_slice(&1u16.to_le_bytes()); // dtype = f32
            directory.extend_from_slice(&rank.to_le_bytes());
            for dim in &spec.shape {
                directory.extend_from_slice(&dim.to_le_bytes());
            }
            directory.extend_from_slice(&0u32.to_le_bytes()); // layout = row-major
            for stride in row_major_strides(&spec.shape) {
                directory.extend_from_slice(&stride.to_le_bytes());
            }
            directory.extend_from_slice(&1.0f32.to_le_bytes()); // scale
            directory.extend_from_slice(&0.0f32.to_le_bytes()); // zero_point
            directory.extend_from_slice(&0u32.to_le_bytes()); // group_size
            directory.extend_from_slice(&0u32.to_le_bytes()); // quant flags
            directory.extend_from_slice(&(weights_offset + rel_offsets[index]).to_le_bytes());
            directory.extend_from_slice(&(payloads[index].len() as u64).to_le_bytes());
            directory.extend_from_slice(&crc32c(&payloads[index]).to_le_bytes());
        }
        debug_assert_eq!(directory.len() as u64, directory_size);
        let tensors_section = sections.iter_mut().find(|s| s.name == "TENSORS");
        if let Some(section) = tensors_section {
            section.payload = directory;
        }
    }

    // Re-lay sections with the final TENSORS payload (sizes unchanged, offsets unchanged).
    let laid = layout_sections(&sections, sections_start);

    // Header.
    let meta_capacity = meta_payload(seed).len() as u32;
    let mut header = Vec::with_capacity(header_length as usize);
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // format_major
    header.extend_from_slice(&0u16.to_le_bytes()); // format_minor
    header.extend_from_slice(&1u32.to_le_bytes()); // flags: EMBEDDED_WEIGHTS
    header.extend_from_slice(b"\x01\x02\x03\x04"); // endianness marker
    header.extend_from_slice(&(tool.len() as u32).to_le_bytes());
    header.extend_from_slice(tool);
    header.extend_from_slice(&1u32.to_le_bytes()); // architecture_id = decoder-only transformer
    header.extend_from_slice(&parameter_count.to_le_bytes());
    header.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    header.extend_from_slice(&meta_capacity.to_le_bytes()); // metadata_length
    header.extend_from_slice(&(header_length as u32).to_le_bytes());
    header.extend_from_slice(&table_offset.to_le_bytes());
    header.extend_from_slice(&(laid.len() as u32).to_le_bytes());
    let header_crc = crc32c(&header);
    header.extend_from_slice(&header_crc.to_le_bytes());
    header.resize(header_length as usize, 0);

    assemble_file(header, header_length, table_offset, &laid, &sections)
}

/// Fan-in used for the `1/sqrt(fan_in)` Gaussian weight scale: the last
/// axis of the shape — the input axis of a row-major `[out, in]`
/// projection, or the width of a 1-D norm vector.
fn gaussian_fan_in(shape: &[u64]) -> u64 {
    shape.last().copied().expect("fixture shapes are non-empty")
}

/// Random Gaussian payload bytes for `shape`, scaled `1/sqrt(fan_in)`.
fn gaussian_payload(rng: &mut Rng, shape: &[u64]) -> Vec<u8> {
    let count: u64 = shape.iter().product();
    let scale = 1.0f32 / (gaussian_fan_in(shape) as f32).sqrt();
    let mut bytes = Vec::with_capacity((count * 4) as usize);
    for _ in 0..count {
        bytes.extend_from_slice(&(rng.next_gaussian() * scale).to_le_bytes());
    }
    bytes
}

fn real_meta_payload(seed: u64) -> Vec<u8> {
    format!(
        "{{\"name\":\"nova-real-small\",\"seed\":{seed},\"layers\":{REAL_LAYERS},\"hidden\":{REAL_HIDDEN},\"vocab\":{REAL_VOCAB},\"architecture_id\":{REAL_ARCHITECTURE_ID},\"max_positions\":{REAL_MAX_POSITIONS},\"note\":\"§4-shaped random tensors — a path sample, not a model, never a capability\"}}"
    )
    .into_bytes()
}

fn real_arch_payload() -> Vec<u8> {
    let mut arch_payload = Vec::with_capacity(40);
    arch_payload.extend_from_slice(&REAL_LAYERS.to_le_bytes()); // block_count = 4
    arch_payload.extend_from_slice(&REAL_HEADS.to_le_bytes()); // head_count = 4
    arch_payload.extend_from_slice(&REAL_HEAD_DIM.to_le_bytes()); // head_dim = 16
    arch_payload.extend_from_slice(&REAL_KV_HEADS.to_le_bytes()); // kv_head_count = 2 (GQA)
    arch_payload.extend_from_slice(&REAL_FFN_WIDTH.to_le_bytes()); // ffn_width = 256
    arch_payload.extend_from_slice(&1u16.to_le_bytes()); // norm_type = RMSNorm (provisional id)
    arch_payload.extend_from_slice(&1u16.to_le_bytes()); // position_type = RoPE (provisional id)
    arch_payload.extend_from_slice(&(REAL_VOCAB as u32).to_le_bytes()); // vocab_size = 262
    arch_payload.extend_from_slice(&1u32.to_le_bytes()); // tying_flags (bit 0 = tied embeddings)
    arch_payload.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    arch_payload.extend_from_slice(&[0u8; 6]); // zero padding to exactly 40 bytes
    debug_assert_eq!(arch_payload.len(), 40);
    arch_payload
}

/// The tensor inventory of the §4-shaped small architecture. Order is
/// fixed: `embed.weight`, `final_norm.weight`, then per layer the two norm
/// vectors, the query/key/value/output projections and the SwiGLU triple.
fn real_tensor_specs() -> Vec<TensorSpec> {
    let mut specs = vec![
        TensorSpec { name: "embed.weight".into(), shape: vec![REAL_VOCAB, REAL_HIDDEN] },
        TensorSpec { name: "final_norm.weight".into(), shape: vec![REAL_HIDDEN] },
    ];
    for layer in 0..REAL_LAYERS {
        specs.push(TensorSpec { name: format!("layers.{layer}.norm.attn.weight"), shape: vec![REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.norm.ffn.weight"), shape: vec![REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.attn.q.weight"), shape: vec![REAL_HIDDEN, REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.attn.k.weight"), shape: vec![REAL_KV_WIDTH, REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.attn.v.weight"), shape: vec![REAL_KV_WIDTH, REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.attn.o.weight"), shape: vec![REAL_HIDDEN, REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.ffn.gate.weight"), shape: vec![u64::from(REAL_FFN_WIDTH), REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.ffn.up.weight"), shape: vec![u64::from(REAL_FFN_WIDTH), REAL_HIDDEN] });
        specs.push(TensorSpec { name: format!("layers.{layer}.ffn.down.weight"), shape: vec![REAL_HIDDEN, u64::from(REAL_FFN_WIDTH)] });
    }
    specs
}

/// The `.nvm` variants the §4-shaped fixture can build. `Unknown*`,
/// `Missing*` and `Wrong*` produce containers deliberately invalid in
/// exactly one way each, for the negative tests in `tests/real_model.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealModelVariant {
    /// The standard, valid §4-shaped small model.
    Standard,
    /// `ARCH_DESC` is replaced by an unknown optional section; the
    /// mandatory architecture descriptor is absent and the reader rejects
    /// the container with `NOVA8007`.
    MissingArchDescriptor,
    /// The header `architecture_id` is set to `999`, an id no reader
    /// supports; the header CRC is recomputed by the builder, and the
    /// reader rejects the container with `NOVA8007`.
    ArchitectureIdUnknown,
    /// `layers.0.norm.attn.weight` is absent from the directory and its
    /// payload is excluded from `WEIGHTS`. The container is internally
    /// consistent (header, table and CRCs all recomputed); the §4-small
    /// contract check reports `NOVA8009`. The reader cannot know the
    /// architecture's mandatory names, so this refusal is the contract's —
    /// see `tests/real_model.rs`.
    MissingTensor,
    /// `layers.0.attn.k.weight` declares `[64, 32]` instead of `[32, 64]`.
    /// Strides are recomputed row-major, the payload bytes are unchanged
    /// (same element volume — this is the deliberate same-volume trick),
    /// and every checksum is recomputed, so the reader accepts the image.
    /// The §4-small contract check reports `NOVA8007` (see
    /// `tests/real_model.rs`).
    WrongTensorShape,
}

/// Build the §4-shaped small `.nvm` container bytes (architecture id `2`).
///
/// Same seed ⇒ byte-identical output. The weights are random Gaussian
/// tensors scaled `1/sqrt(fan_in)` from splitmix64(`seed`); they are a
/// path sample, not a model. The container is valid for
/// [`crate::nvm::ModelInventory::open`] unless `variant` says otherwise.
/// Tied embeddings: there is no `lm_head.weight`.
pub fn build_real_model(seed: u64) -> Vec<u8> {
    build_real_model_variant(seed, RealModelVariant::Standard)
}

/// Build a (possibly deliberately broken) §4-shaped small `.nvm` container.
///
/// Same seed ⇒ byte-identical output. See [`RealModelVariant`] for the
/// deliberately broken variants.
pub fn build_real_model_variant(seed: u64, variant: RealModelVariant) -> Vec<u8> {
    let mut specs = real_tensor_specs();
    match variant {
        RealModelVariant::Standard | RealModelVariant::ArchitectureIdUnknown => {}
        RealModelVariant::MissingTensor => {
            specs.retain(|spec| spec.name != "layers.0.norm.attn.weight");
        }
        RealModelVariant::WrongTensorShape => {
            let k = specs
                .iter_mut()
                .find(|spec| spec.name == "layers.0.attn.k.weight")
                .expect("the contract declares the k projection");
            k.shape = vec![REAL_HIDDEN, REAL_KV_WIDTH]; // [64, 32] — same volume, swapped axes
        }
        RealModelVariant::MissingArchDescriptor => {}
    }
    let mut rng = Rng::new(seed);

    // Tensor payloads — random Gaussian bytes drawn from the seed.
    let payloads: Vec<Vec<u8>> = specs
        .iter()
        .map(|spec| gaussian_payload(&mut rng, &spec.shape))
        .collect();

    // WEIGHTS payload: payload blocks 8-aligned relative to the file.
    let mut weights_payload = Vec::new();
    let mut rel_offsets = Vec::with_capacity(specs.len());
    for payload in &payloads {
        let aligned = align_up_8(weights_payload.len() as u64);
        weights_payload.resize(aligned as usize, 0);
        rel_offsets.push(weights_payload.len() as u64);
        weights_payload.extend_from_slice(payload);
    }

    let meta = real_meta_payload(seed);
    let arch = real_arch_payload();
    let directory_size: u64 = specs
        .iter()
        .map(|spec| directory_entry_size(spec.shape.len() as u64))
        .sum();
    let parameter_count: u64 = specs
        .iter()
        .map(|spec| spec.shape.iter().product::<u64>())
        .sum();

    // Section list; the TENSORS payload is filled in once absolute offsets are known.
    let mut sections: Vec<SectionOut> = Vec::with_capacity(4);
    sections.push(SectionOut { name: "META".into(), payload: meta, flags: 0 });
    match variant {
        RealModelVariant::MissingArchDescriptor => {
            sections.push(SectionOut {
                name: "XDESC".into(),
                payload: b"unknown optional stand-in for the absent descriptor".to_vec(),
                flags: 0x1,
            });
        }
        _ => {
            sections.push(SectionOut { name: "ARCH_DESC".into(), payload: arch, flags: 0 });
        }
    }
    sections.push(SectionOut {
        name: "TENSORS".into(),
        payload: vec![0u8; directory_size as usize],
        flags: 0,
    });
    sections.push(SectionOut { name: "WEIGHTS".into(), payload: weights_payload, flags: 0x2 });

    // Lay out sections.
    let tool = REAL_TOOLCHAIN;
    let header_fields_len = 4 + 2 + 2 + 4 + 4 // magic, major, minor, flags, endianness
        + 4 + tool.len() as u64 // producer_toolchain
        + 4 + 8 + 4 + 2 + 4 + 4 + 8 + 4 + 4; // architecture_id .. header_checksum
    let header_length = align_up_8(header_fields_len);
    let table_offset = header_length;
    let sections_start = align_up_8(table_offset + sections.len() as u64 * 40);
    let laid = layout_sections(&sections, sections_start);
    let weights_offset = laid
        .iter()
        .find(|s| s.name == "WEIGHTS")
        .expect("WEIGHTS section always present")
        .offset;

    // Architecture id recorded in the header; `999` for the deliberate-unknown variant.
    let architecture_id = match variant {
        RealModelVariant::ArchitectureIdUnknown => 999,
        _ => REAL_ARCHITECTURE_ID,
    };

    // Build the tensor directory now that absolute offsets are known.
    {
        let mut directory = Vec::with_capacity(directory_size as usize);
        for (index, spec) in specs.iter().enumerate() {
            let rank = spec.shape.len() as u32;
            let mut name_field = [0u8; 32];
            name_field[..spec.name.len()].copy_from_slice(spec.name.as_bytes());
            directory.extend_from_slice(&name_field);
            directory.extend_from_slice(&1u16.to_le_bytes()); // dtype = f32
            directory.extend_from_slice(&rank.to_le_bytes());
            for dim in &spec.shape {
                directory.extend_from_slice(&dim.to_le_bytes());
            }
            directory.extend_from_slice(&0u32.to_le_bytes()); // layout = row-major
            for stride in row_major_strides(&spec.shape) {
                directory.extend_from_slice(&stride.to_le_bytes());
            }
            directory.extend_from_slice(&1.0f32.to_le_bytes()); // scale
            directory.extend_from_slice(&0.0f32.to_le_bytes()); // zero_point
            directory.extend_from_slice(&0u32.to_le_bytes()); // group_size
            directory.extend_from_slice(&0u32.to_le_bytes()); // quant flags
            directory.extend_from_slice(&(weights_offset + rel_offsets[index]).to_le_bytes());
            directory.extend_from_slice(&(payloads[index].len() as u64).to_le_bytes());
            directory.extend_from_slice(&crc32c(&payloads[index]).to_le_bytes());
        }
        debug_assert_eq!(directory.len() as u64, directory_size);
        let tensors_section = sections.iter_mut().find(|s| s.name == "TENSORS");
        if let Some(section) = tensors_section {
            section.payload = directory;
        }
    }

    // Re-lay sections with the final TENSORS payload (sizes unchanged, offsets unchanged).
    let laid = layout_sections(&sections, sections_start);

    // Header.
    let meta_capacity = real_meta_payload(seed).len() as u32;
    let mut header = Vec::with_capacity(header_length as usize);
    header.extend_from_slice(b"NVM\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // format_major
    header.extend_from_slice(&0u16.to_le_bytes()); // format_minor
    header.extend_from_slice(&1u32.to_le_bytes()); // flags: EMBEDDED_WEIGHTS
    header.extend_from_slice(b"\x01\x02\x03\x04"); // endianness marker
    header.extend_from_slice(&(tool.len() as u32).to_le_bytes());
    header.extend_from_slice(tool);
    header.extend_from_slice(&architecture_id.to_le_bytes()); // architecture_id = 2 (provisional)
    header.extend_from_slice(&parameter_count.to_le_bytes());
    header.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes()); // quant_scheme_id = none
    header.extend_from_slice(&meta_capacity.to_le_bytes()); // metadata_length
    header.extend_from_slice(&(header_length as u32).to_le_bytes());
    header.extend_from_slice(&table_offset.to_le_bytes());
    header.extend_from_slice(&(laid.len() as u32).to_le_bytes());
    let header_crc = crc32c(&header);
    header.extend_from_slice(&header_crc.to_le_bytes());
    header.resize(header_length as usize, 0);

    assemble_file(header, header_length, table_offset, &laid, &sections)
}

/// The `.nvt` variants the fixture can build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyntheticTokenizerVariant {
    /// The standard, valid tiny synthetic tokenizer.
    Standard,
    /// The `VOCAB` section is absent.
    MissingVocab,
    /// The `MERGES` section is absent.
    MissingMerges,
    /// The `NORMALISER` section is absent.
    MissingNormaliser,
    /// An additional unknown optional section `XNOVA7` is present — it must be skipped, not rejected.
    UnknownOptionalSection,
}

/// Number of byte-alphabet ids (`0..=255`).
pub const BYTE_ALPHABET: u32 = 256;
/// Ids reserved for merge products start here.
pub const MERGE_PRODUCT_BASE: u32 = BYTE_ALPHABET;
/// Number of merge rules in the synthetic tokenizer.
pub const MERGE_COUNT: u32 = 4;
/// Id of the first special token (`<unk>`).
pub const SPECIAL_UNK_ID: u32 = BYTE_ALPHABET + MERGE_COUNT;
/// Id of the second special token (`<eos>`).
pub const SPECIAL_EOS_ID: u32 = SPECIAL_UNK_ID + 1;
/// Total vocabulary size of the synthetic tokenizer.
pub const TOKENIZER_VOCAB_SIZE: u32 = SPECIAL_EOS_ID + 1;

/// Build the synthetic `.nvt` container bytes.
///
/// Same seed ⇒ byte-identical output. The container is valid for
/// [`crate::nvt::TokenizerInventory::open`] unless `variant` says otherwise.
pub fn build_synthetic_tokenizer(seed: u64) -> Vec<u8> {
    build_synthetic_tokenizer_variant(seed, SyntheticTokenizerVariant::Standard)
}

/// Build a (possibly deliberately broken) synthetic `.nvt` container.
pub fn build_synthetic_tokenizer_variant(seed: u64, variant: SyntheticTokenizerVariant) -> Vec<u8> {
    let mut rng = Rng::new(seed);

    // Deterministic merge pairs drawn from the seed; products take new ids
    // starting at MERGE_PRODUCT_BASE.
    let merges: Vec<(u32, u32)> = (0..MERGE_COUNT)
        .map(|_| ((rng.below(BYTE_ALPHABET as u64)) as u32, (rng.below(BYTE_ALPHABET as u64)) as u32))
        .collect();

    // Vocabulary: 256 single bytes, then the merge products, then the specials.
    let mut tokens: Vec<Vec<u8>> = (0..BYTE_ALPHABET).map(|b| vec![b as u8]).collect();
    for &(a, b) in &merges {
        let mut merged = tokens[a as usize].clone();
        merged.extend_from_slice(&tokens[b as usize]);
        tokens.push(merged);
    }
    tokens.push(b"<unk>".to_vec());
    tokens.push(b"<eos>".to_vec());

    let mut vocab_payload = Vec::new();
    for (id, bytes) in tokens.iter().enumerate() {
        vocab_payload.extend_from_slice(&(id as u32).to_le_bytes());
        vocab_payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        vocab_payload.extend_from_slice(bytes);
    }

    let mut merges_payload = Vec::with_capacity(merges.len() * 8);
    for (a, b) in &merges {
        merges_payload.extend_from_slice(&a.to_le_bytes());
        merges_payload.extend_from_slice(&b.to_le_bytes());
    }

    let specials = [(b"<unk>".as_slice(), SPECIAL_UNK_ID, 0x5u32), (b"<eos>".as_slice(), SPECIAL_EOS_ID, 0x4u32)];
    let mut specials_payload = Vec::new();
    for (name, id, flags) in specials {
        specials_payload.extend_from_slice(&(name.len() as u32).to_le_bytes());
        specials_payload.extend_from_slice(name);
        specials_payload.extend_from_slice(&id.to_le_bytes());
        specials_payload.extend_from_slice(&flags.to_le_bytes());
    }

    let mut normaliser_payload = Vec::with_capacity(6);
    normaliser_payload.extend_from_slice(&1u16.to_le_bytes()); // profile_id = 1 (byte-level BPE profile, provisional)
    normaliser_payload.push(0); // case_fold = 0
    normaliser_payload.extend_from_slice(&1u16.to_le_bytes()); // pretokenizer_rule_set_id = 1
    normaliser_payload.push(1); // byte_to_unicode_version = 1

    let tool = FIXTURE_TOOLCHAIN;
    let checksum_offset = 4 + 2 + 2 + 4 + 4 + 4 + tool.len() as u64 + 4 + 4 + 8 + 4;
    let header_length = align_up_8(checksum_offset + 4);

    let mut sections: Vec<SectionOut> = Vec::with_capacity(5);
    if variant != SyntheticTokenizerVariant::MissingVocab {
        sections.push(SectionOut { name: "VOCAB".into(), payload: vocab_payload, flags: 0 });
    }
    if variant != SyntheticTokenizerVariant::MissingMerges {
        sections.push(SectionOut { name: "MERGES".into(), payload: merges_payload, flags: 0 });
    }
    sections.push(SectionOut { name: "SPECIAL".into(), payload: specials_payload, flags: 0x1 });
    if variant != SyntheticTokenizerVariant::MissingNormaliser {
        sections.push(SectionOut { name: "NORMALISER".into(), payload: normaliser_payload, flags: 0 });
    }
    if variant == SyntheticTokenizerVariant::UnknownOptionalSection {
        sections.push(SectionOut {
            name: "XNOVA7".into(),
            payload: b"optional section payload - skipped by readers".to_vec(),
            flags: 0x1,
        });
    }

    let table_offset = header_length;
    let sections_start = align_up_8(table_offset + sections.len() as u64 * 40);
    let laid = layout_sections(&sections, sections_start);

    let mut header = Vec::with_capacity(header_length as usize);
    header.extend_from_slice(b"NVT\x01");
    header.extend_from_slice(&1u16.to_le_bytes()); // format_major
    header.extend_from_slice(&0u16.to_le_bytes()); // format_minor
    header.extend_from_slice(&0u32.to_le_bytes()); // flags: none defined
    header.extend_from_slice(b"\x01\x02\x03\x04"); // endianness marker
    header.extend_from_slice(&(tool.len() as u32).to_le_bytes());
    header.extend_from_slice(tool);
    header.extend_from_slice(&TOKENIZER_VOCAB_SIZE.to_le_bytes());
    header.extend_from_slice(&MERGE_COUNT.to_le_bytes());
    header.extend_from_slice(&table_offset.to_le_bytes());
    header.extend_from_slice(&(laid.len() as u32).to_le_bytes());
    let header_crc = crc32c(&header);
    header.extend_from_slice(&header_crc.to_le_bytes());
    header.resize(header_length as usize, 0);

    assemble_file(header, header_length, table_offset, &laid, &sections)
}
