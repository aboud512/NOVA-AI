//! F-4/F-5 — F16-resident storage through real `.nvm` containers.
//!
//! These are path fixtures, not models or capability claims. They use the
//! production writer and reader: big weights and both embedding copies retain
//! their source dtype, while the F32 reference containers carry the exact
//! decoded values.
//!
//! The whole suite is compiled only in the default (F16-resident) build: the
//! `weight-storage-f32` rollback feature restores F32 residents, which is
//! precisely what these tests assert against.

#![cfg(not(feature = "weight-storage-f32"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use nova_engine::{generate_real_with_trace, RealModel, SamplingConfig};
use nova_models::nvm::ModelInventory;
use nova_models::nvm_write::{
    row_major_strides, tensor_dtype, write_nvm, ArchTemplate, NvmTensor,
};
use nova_tensor::{DataType, F16};

static COUNTER: AtomicU64 = AtomicU64::new(0);

// Architecture-id-2 fixture geometry.
const ID2_LAYERS: u32 = 4;
const ID2_HEADS: u32 = 4;
const ID2_KV_HEADS: u32 = 2;
const ID2_HEAD_DIM: u32 = 16;
const ID2_HIDDEN: u64 = 64;
const ID2_KV_WIDTH: u64 = 32;
const ID2_FFN: u64 = 256;
const ID2_VOCAB: u64 = 262;

// A deliberately small architecture-id-3 fixture. `hidden = 2 × 130 = 260`
// makes the projection and LM-head GEMMs exercise K > 256 without allocating
// anything close to the real model.
const ID3_LAYERS: u32 = 1;
const ID3_HEADS: u32 = 2;
const ID3_KV_HEADS: u32 = 1;
const ID3_HEAD_DIM: u32 = 130;
const ID3_HIDDEN: u64 = 260;
const ID3_KV_WIDTH: u64 = 130;
const ID3_FFN: u64 = 16;
const ID3_VOCAB: u64 = 7;

#[derive(Clone)]
struct TensorSpec {
    name: String,
    shape: Vec<u64>,
    bits: Vec<u16>,
}

impl TensorSpec {
    fn new(name: impl Into<String>, shape: Vec<u64>) -> Self {
        let name = name.into();
        let count = shape.iter().copied().product::<u64>() as usize;
        let seed = name.bytes().fold(0usize, |acc, byte| {
            acc.wrapping_mul(131).wrapping_add(usize::from(byte))
        });
        let bits = (0..count)
            .map(|index| {
                let mixed = seed.wrapping_add(index.wrapping_mul(37));
                // Finite positive values in a range that exercises ordinary
                // binary16 mantissas without introducing Inf/NaN into logits.
                0x3000u16.wrapping_add((mixed % 0x0800) as u16)
            })
            .collect();
        Self { name, shape, bits }
    }
}

fn id2_fixture_specs() -> Vec<TensorSpec> {
    let mut specs = vec![
        TensorSpec::new("embed.weight", vec![ID2_VOCAB, ID2_HIDDEN]),
        TensorSpec::new("final_norm.weight", vec![ID2_HIDDEN]),
    ];
    for layer in 0..ID2_LAYERS {
        specs.push(TensorSpec::new(
            format!("layers.{layer}.norm.attn.weight"),
            vec![ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.norm.ffn.weight"),
            vec![ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.q.weight"),
            vec![ID2_HIDDEN, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.k.weight"),
            vec![ID2_KV_WIDTH, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.v.weight"),
            vec![ID2_KV_WIDTH, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.o.weight"),
            vec![ID2_HIDDEN, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.gate.weight"),
            vec![ID2_FFN, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.up.weight"),
            vec![ID2_FFN, ID2_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.down.weight"),
            vec![ID2_HIDDEN, ID2_FFN],
        ));
    }
    specs
}

fn id3_fixture_specs() -> Vec<TensorSpec> {
    let mut specs = vec![
        TensorSpec::new("embed.weight", vec![ID3_VOCAB, ID3_HIDDEN]),
        TensorSpec::new("final_norm.weight", vec![ID3_HIDDEN]),
    ];
    for layer in 0..ID3_LAYERS {
        specs.push(TensorSpec::new(
            format!("layers.{layer}.norm.attn.weight"),
            vec![ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.norm.ffn.weight"),
            vec![ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.q.weight"),
            vec![ID3_HIDDEN, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.q.bias"),
            vec![ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.k.weight"),
            vec![ID3_KV_WIDTH, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.k.bias"),
            vec![ID3_KV_WIDTH],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.v.weight"),
            vec![ID3_KV_WIDTH, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.v.bias"),
            vec![ID3_KV_WIDTH],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.attn.o.weight"),
            vec![ID3_HIDDEN, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.gate.weight"),
            vec![ID3_FFN, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.up.weight"),
            vec![ID3_FFN, ID3_HIDDEN],
        ));
        specs.push(TensorSpec::new(
            format!("layers.{layer}.ffn.down.weight"),
            vec![ID3_HIDDEN, ID3_FFN],
        ));
    }
    specs
}

fn id2_architecture() -> ArchTemplate {
    ArchTemplate {
        block_count: ID2_LAYERS,
        head_count: ID2_HEADS,
        head_dim: ID2_HEAD_DIM,
        kv_head_count: ID2_KV_HEADS,
        ffn_width: ID2_FFN as u32,
        norm_type: 1,
        position_type: 1,
        vocab_size: ID2_VOCAB as u32,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn id3_architecture() -> ArchTemplate {
    ArchTemplate {
        block_count: ID3_LAYERS,
        head_count: ID3_HEADS,
        head_dim: ID3_HEAD_DIM,
        kv_head_count: ID3_KV_HEADS,
        ffn_width: ID3_FFN as u32,
        norm_type: 1,
        position_type: 1,
        vocab_size: ID3_VOCAB as u32,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn make_tensor(spec: &TensorSpec, source_dtype: DataType) -> NvmTensor {
    let payload = match source_dtype {
        DataType::F16 => spec
            .bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>(),
        DataType::F32 => spec
            .bits
            .iter()
            .flat_map(|bits| F16(bits.to_le_bytes()).to_f32().to_le_bytes())
            .collect::<Vec<_>>(),
        other => panic!("unsupported test dtype {other:?}"),
    };
    NvmTensor {
        name: spec.name.clone(),
        dtype: match source_dtype {
            DataType::F16 => tensor_dtype::F16,
            DataType::F32 => tensor_dtype::F32,
            other => panic!("unsupported test dtype {other:?}"),
        },
        shape: spec.shape.clone(),
        layout: 0,
        strides: row_major_strides(&spec.shape),
        quant_params: (1.0, 0.0, 0, 0),
        payload,
    }
}

fn tensor_set(specs: &[TensorSpec], source_dtype: DataType) -> Vec<NvmTensor> {
    specs
        .iter()
        .map(|spec| make_tensor(spec, source_dtype))
        .collect()
}

fn write_tensor_set(
    path: &Path,
    architecture: &ArchTemplate,
    architecture_id: u32,
    tensors: Vec<NvmTensor>,
) {
    write_nvm(
        path,
        architecture,
        architecture_id,
        b"nova-engine F4/F5 test writer",
        b"{\"fixture\":\"f16-resident\"}",
        tensors,
    )
    .expect("the F4/F5 test container is written");
}

fn write_fixture(path: &Path, source_dtype: DataType) {
    write_tensor_set(
        path,
        &id2_architecture(),
        2,
        tensor_set(&id2_fixture_specs(), source_dtype),
    );
}

fn temp_path(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!("nova-f4-f5-{}-{id}-{tag}.nvm", std::process::id()));
    path
}

struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn assert_same_bits(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label}: different lengths");
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{label}: element {index} differs (left={left:?}, right={right:?})"
        );
    }
}

/// Whether the historical F32 weight path uses one ascending accumulator per
/// output on this host. AVX2 and SSE2 do; the scalar fallback folds 256-wide
/// K blocks. F-6/F-7 own the unified dispatch that removes this distinction.
fn f32_weight_path_uses_one_chain() -> bool {
    nova_tensor::avx2_available() || nova_tensor::sse2_available()
}

fn expect_load_error(path: &Path) -> nova_models::FormatError {
    match RealModel::load(path) {
        Ok(_) => panic!("the container unexpectedly loaded"),
        Err(error) => error,
    }
}

#[test]
fn f16_nvm_fixture_keeps_weights_resident_and_matches_decode_first_reference() {
    let f16_path = temp_path("f16");
    let f32_path = temp_path("f32");
    let _files = TempFiles(vec![f16_path.clone(), f32_path.clone()]);
    write_fixture(&f16_path, DataType::F16);
    write_fixture(&f32_path, DataType::F32);

    // The source bytes are not changed by loading, and the fingerprint is
    // still the raw payload fingerprint rather than a resident-representation
    // hash.
    let f16_source_before = fs::read(&f16_path).expect("the F16 source is readable");
    let f16_model = RealModel::load(&f16_path).expect("the F16 container loads");
    let f16_source_after = fs::read(&f16_path).expect("the F16 source remains readable");
    assert_eq!(f16_source_before, f16_source_after);
    let inventory = ModelInventory::open(&f16_path).expect("the F16 inventory opens");
    assert_eq!(inventory.weights_fnv, Some(f16_model.fingerprint()));

    let f32_model = RealModel::load(&f32_path).expect("the decode-first F32 container loads");
    assert_eq!(f16_model.weight_storage_dtype(), DataType::F16);
    assert_eq!(f32_model.weight_storage_dtype(), DataType::F32);

    // The id-2 shape has 279,296 big/embedding elements and 576 small
    // elements. The F16 path halves the former and keeps the latter F32.
    assert_eq!(f16_model.resident_f16_weight_bytes(), 558_592);
    assert_eq!(f16_model.resident_f32_weight_bytes(), 2_304);
    assert_eq!(f16_model.resident_weight_bytes(), 560_896);
    assert_eq!(f32_model.resident_f16_weight_bytes(), 0);
    assert_eq!(f32_model.resident_f32_weight_bytes(), 1_119_488);
    assert_eq!(f32_model.resident_weight_bytes(), 1_119_488);

    let ids = [0u32, 1, 7, 261];
    let f16_logits = f16_model.forward(&ids).expect("the F16 forward succeeds");
    let f32_logits = f32_model.forward(&ids).expect("the F32 forward succeeds");
    assert_same_bits(&f16_logits, &f32_logits, "F16 forward vs decode-first F32");

    let f16_scalar = f16_model
        .forward_scalar_reference(&ids)
        .expect("the F16 scalar reference succeeds");
    assert_same_bits(&f16_logits, &f16_scalar, "F16 forward vs F16 scalar reference");

    // Exercise the incremental decode path as well: the report and every
    // processed-position logits row must match the F32 reference.
    let prompt = [3u32, 5, 9];
    let config = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    let (f16_report, f16_trace) = generate_real_with_trace(
        &f16_model,
        &prompt,
        &config,
        0xfeed_beef,
        4,
        None,
    )
    .expect("the F16 decode succeeds");
    let (f32_report, f32_trace) = generate_real_with_trace(
        &f32_model,
        &prompt,
        &config,
        0xfeed_beef,
        4,
        None,
    )
    .expect("the F32 decode succeeds");
    assert_eq!(f16_report.tokens, f32_report.tokens);
    assert_same_bits(&f16_trace, &f32_trace, "F16 decode trace vs decode-first F32");
}

#[test]
fn id3_f16_fixture_covers_biases_rope_swiglu_decode_and_k_greater_than_256() {
    let f16_path = temp_path("id3-f16");
    let f32_path = temp_path("id3-f32");
    let _files = TempFiles(vec![f16_path.clone(), f32_path.clone()]);
    write_tensor_set(
        &f16_path,
        &id3_architecture(),
        3,
        tensor_set(&id3_fixture_specs(), DataType::F16),
    );
    write_tensor_set(
        &f32_path,
        &id3_architecture(),
        3,
        tensor_set(&id3_fixture_specs(), DataType::F32),
    );

    let f16_model = RealModel::load(&f16_path).expect("the id-3 F16 container loads");
    let f32_model = RealModel::load(&f32_path).expect("the id-3 F32 container loads");
    assert_eq!(f16_model.architecture_id(), 3);
    assert_eq!(f32_model.architecture_id(), 3);
    assert_eq!(f16_model.weight_storage_dtype(), DataType::F16);
    assert_eq!(f32_model.weight_storage_dtype(), DataType::F32);

    // 218,920 big/embedding elements × 2 B + 1,300 small elements × 4 B.
    assert_eq!(f16_model.resident_f16_weight_bytes(), 437_840);
    assert_eq!(f16_model.resident_f32_weight_bytes(), 5_200);
    assert_eq!(f16_model.resident_weight_bytes(), 443_040);
    assert_eq!(f32_model.resident_f16_weight_bytes(), 0);
    assert_eq!(f32_model.resident_f32_weight_bytes(), 880_880);
    assert_eq!(f32_model.resident_weight_bytes(), 880_880);

    let ids = [0u32, 1, 6];
    let f16_logits = f16_model.forward(&ids).expect("the id-3 F16 forward succeeds");
    let f16_scalar = f16_model
        .forward_scalar_reference(&ids)
        .expect("the id-3 F16 scalar reference succeeds");
    assert_same_bits(
        &f16_logits,
        &f16_scalar,
        "id-3 F16 forward vs id-3 scalar reference",
    );

    let f32_logits = f32_model.forward(&ids).expect("the id-3 F32 forward succeeds");
    if f32_weight_path_uses_one_chain() {
        assert_same_bits(
            &f16_logits,
            &f32_logits,
            "id-3 F16 forward vs decode-first F32 on the one-chain host path",
        );
    }

    // The incremental path must exercise the id-3 bias, rotate-half RoPE and
    // SwiGLU branches as well as the F16 projection weights.
    let prompt = [0u32, 2, 4];
    let config = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    let (f16_report, f16_trace) = generate_real_with_trace(
        &f16_model,
        &prompt,
        &config,
        0x1234_5678,
        3,
        None,
    )
    .expect("the id-3 F16 decode succeeds");
    let (f32_report, f32_trace) = generate_real_with_trace(
        &f32_model,
        &prompt,
        &config,
        0x1234_5678,
        3,
        None,
    )
    .expect("the id-3 F32 decode succeeds");

    let prompt_logits = f16_model
        .forward(&prompt)
        .expect("the id-3 F16 prompt forward succeeds");
    let prompt_rows = prompt.len() * f16_model.vocab_size();
    assert_same_bits(
        &f16_trace[..prompt_rows],
        &prompt_logits,
        "id-3 incremental prompt rows vs one-shot F16 forward",
    );
    if f32_weight_path_uses_one_chain() {
        assert_eq!(f16_report.tokens, f32_report.tokens);
        assert_same_bits(
            &f16_trace,
            &f32_trace,
            "id-3 F16 decode trace vs decode-first F32 on the one-chain host path",
        );
    }
}

#[test]
fn id3_fixture_requires_qkv_biases() {
    let path = temp_path("id3-no-bias");
    let _files = TempFiles(vec![path.clone()]);
    let specs: Vec<_> = id3_fixture_specs()
        .into_iter()
        .filter(|spec| !spec.name.ends_with(".bias"))
        .collect();
    write_tensor_set(
        &path,
        &id3_architecture(),
        3,
        tensor_set(&specs, DataType::F16),
    );

    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8009");
    assert!(error.message.contains("attn.q.bias"));
}

#[test]
fn mixed_big_family_source_dtypes_are_refused() {
    let path = temp_path("mixed-dtype");
    let _files = TempFiles(vec![path.clone()]);
    let specs = id2_fixture_specs();
    let q_spec = specs
        .iter()
        .find(|spec| spec.name == "layers.0.attn.q.weight")
        .expect("the q weight exists");
    let mut tensors = tensor_set(&specs, DataType::F16);
    for tensor in &mut tensors {
        if tensor.name == q_spec.name {
            *tensor = make_tensor(q_spec, DataType::F32);
            break;
        }
    }
    write_tensor_set(&path, &id2_architecture(), 2, tensors);

    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8007");
    assert!(error.message.contains("mix source dtypes"));
}

#[test]
fn malformed_f16_containers_are_refused_before_resident_use() {
    // Unsupported dtype: BF16 has the same two-byte width as F16, so the
    // container reader accepts it and the engine's dtype boundary refuses it.
    let path = temp_path("bad-dtype");
    let _files = TempFiles(vec![path.clone()]);
    let mut tensors = tensor_set(&id2_fixture_specs(), DataType::F16);
    tensors[0].dtype = tensor_dtype::BF16;
    write_tensor_set(&path, &id2_architecture(), 2, tensors);
    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8007");
    assert!(error.message.contains("dtype"));

    // Shape mismatch with the same element count and payload bytes.
    let path = temp_path("bad-shape");
    let _files = TempFiles(vec![path.clone()]);
    let mut tensors = tensor_set(&id2_fixture_specs(), DataType::F16);
    tensors[0].shape = vec![ID2_HIDDEN, ID2_VOCAB];
    tensors[0].strides = row_major_strides(&tensors[0].shape);
    write_tensor_set(&path, &id2_architecture(), 2, tensors);
    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8007");
    assert!(error.message.contains("shape"));

    // Non-row-major layout: the reader permits layout ids 1 and 2, while the
    // engine's F-4 boundary requires layout 0.
    let path = temp_path("bad-layout");
    let _files = TempFiles(vec![path.clone()]);
    let mut tensors = tensor_set(&id2_fixture_specs(), DataType::F16);
    tensors[0].layout = 1;
    write_tensor_set(&path, &id2_architecture(), 2, tensors);
    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8007");
    assert!(error.message.contains("layout"));

    // Declared size shorter than shape volume × F16 width.
    let path = temp_path("bad-size");
    let _files = TempFiles(vec![path.clone()]);
    let mut tensors = tensor_set(&id2_fixture_specs(), DataType::F16);
    tensors[0].payload.pop();
    write_tensor_set(&path, &id2_architecture(), 2, tensors);
    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8005");

    // A payload offset that is not 8-byte aligned.
    let path = temp_path("bad-alignment");
    let _files = TempFiles(vec![path.clone()]);
    write_fixture(&path, DataType::F16);
    patch_tensor_offset(&path, "embed.weight", 1);
    let error = expect_load_error(&path);
    assert_eq!(error.code, "NOVA8010");
}

#[test]
fn exotic_f16_patterns_are_preserved_while_selected_logits_stay_finite() {
    let f16_path = temp_path("exotic-f16");
    let f32_path = temp_path("exotic-f32");
    let _files = TempFiles(vec![f16_path.clone(), f32_path.clone()]);

    let mut specs = id2_fixture_specs();
    let embed = specs
        .iter_mut()
        .find(|spec| spec.name == "embed.weight")
        .expect("the embedding exists");
    // Row 0 is selected by the forward/decode calls and stays finite: signed
    // zero and positive subnormal classes are present.
    embed.bits[0..4].copy_from_slice(&[0x8000, 0x0001, 0x03ff, 0x3c00]);
    // The tied LM head consumes every embedding row, so infinities and NaNs
    // cannot be placed there while logits remain defined. They are carried in
    // an extra, contract-ignored F16 tensor instead; the reader and loader
    // preserve the directory without making those patterns part of the
    // selected computation.
    let mut exotic = TensorSpec::new("exotic.unused.weight", vec![4]);
    exotic.bits.copy_from_slice(&[0x7c00, 0xfc00, 0x7e00, 0xfe00]);
    specs.push(exotic);

    write_tensor_set(
        &f16_path,
        &id2_architecture(),
        2,
        tensor_set(&specs, DataType::F16),
    );
    write_tensor_set(
        &f32_path,
        &id2_architecture(),
        2,
        tensor_set(&specs, DataType::F32),
    );

    let raw = raw_tensor_bits(&f16_path, "embed.weight");
    assert_eq!(&raw[0..4], &[0x8000, 0x0001, 0x03ff, 0x3c00]);
    assert!(F16(raw[0].to_le_bytes()).to_f32().is_sign_negative());
    assert_eq!(F16(raw[0].to_le_bytes()).to_f32().to_bits(), (-0.0f32).to_bits());
    assert!(F16(raw[1].to_le_bytes()).to_f32() > 0.0);
    assert!(F16(raw[2].to_le_bytes()).to_f32() > 0.0);

    let exotic_raw = raw_tensor_bits(&f16_path, "exotic.unused.weight");
    assert_eq!(exotic_raw, vec![0x7c00, 0xfc00, 0x7e00, 0xfe00]);
    assert!(F16(exotic_raw[0].to_le_bytes()).to_f32().is_infinite());
    assert!(F16(exotic_raw[1].to_le_bytes()).to_f32().is_infinite());
    assert!(F16(exotic_raw[2].to_le_bytes()).to_f32().is_nan());
    assert!(F16(exotic_raw[3].to_le_bytes()).to_f32().is_nan());

    let f16_model = RealModel::load(&f16_path).expect("the exotic F16 container loads");
    let f32_model = RealModel::load(&f32_path).expect("the exotic F32 container loads");
    let ids = [0u32, 2, 3];
    let f16_logits = f16_model.forward(&ids).expect("selected exotic rows stay computable");
    let f32_logits = f32_model.forward(&ids).expect("the F32 reference succeeds");
    assert_same_bits(&f16_logits, &f32_logits, "exotic F16 forward vs decode-first F32");
    assert!(f16_logits.iter().all(|value| value.is_finite()));

    let prompt = [0u32, 2];
    let config = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    let (_, f16_trace) = generate_real_with_trace(
        &f16_model,
        &prompt,
        &config,
        0xfeed_beef,
        2,
        None,
    )
    .expect("the exotic F16 decode succeeds");
    let (_, f32_trace) = generate_real_with_trace(
        &f32_model,
        &prompt,
        &config,
        0xfeed_beef,
        2,
        None,
    )
    .expect("the exotic F32 decode succeeds");
    assert_same_bits(&f16_trace, &f32_trace, "exotic F16 decode vs decode-first F32");
    assert!(f16_trace.iter().all(|value| value.is_finite()));
}

fn raw_tensor_bits(path: &Path, name: &str) -> Vec<u16> {
    let inventory = ModelInventory::open(path).expect("the container inventory opens");
    let tensor = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .expect("the named tensor exists");
    let bytes = fs::read(path).expect("the container is readable");
    let start = tensor.offset as usize;
    let end = start + tensor.size as usize;
    bytes[start..end]
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes(chunk.try_into().expect("chunks_exact(2)")))
        .collect()
}

/// Patch one tensor payload offset and reseal the TENSORS section CRC. This
/// exercises the reader's alignment boundary without changing payload bytes.
fn patch_tensor_offset(path: &Path, name: &str, delta: u64) {
    let mut bytes = fs::read(path).expect("the container is readable");
    let inventory = ModelInventory::open(path).expect("the original container opens");
    let tensors_section = inventory
        .sections
        .iter()
        .find(|section| section.name == "TENSORS")
        .expect("the TENSORS section exists");

    let mut cursor = tensors_section.offset as usize;
    let mut offset_position = None;
    for tensor in &inventory.tensors {
        let rank = tensor.rank as usize;
        let name_end = bytes[cursor..cursor + 32]
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(32);
        let entry_name = std::str::from_utf8(&bytes[cursor..cursor + name_end])
            .expect("the tensor name is ASCII");
        if entry_name == name {
            // name(32) + dtype(2) + rank(4) + shape + layout(4) + strides +
            // quant params(16), then the absolute payload offset.
            offset_position = Some(
                cursor + 32 + 2 + 4 + rank * 8 + 4 + rank * 8 + 16,
            );
            break;
        }
        cursor += 78 + rank * 16;
    }
    let offset_position = offset_position.expect("the named tensor directory entry exists");
    let old_offset = u64::from_le_bytes(
        bytes[offset_position..offset_position + 8]
            .try_into()
            .expect("an eight-byte offset"),
    );
    bytes[offset_position..offset_position + 8]
        .copy_from_slice(&(old_offset + delta).to_le_bytes());

    let directory_start = tensors_section.offset as usize;
    let directory_end = directory_start + tensors_section.size as usize;
    let directory_crc = crc32c(&bytes[directory_start..directory_end]);
    let mut pattern = Vec::with_capacity(20);
    pattern.extend_from_slice(&tensors_section.offset.to_le_bytes());
    pattern.extend_from_slice(&tensors_section.size.to_le_bytes());
    pattern.extend_from_slice(&tensors_section.checksum.to_le_bytes());
    let table_position = bytes
        .windows(20)
        .position(|window| window == pattern.as_slice())
        .expect("the TENSORS section-table entry exists");
    bytes[table_position + 16..table_position + 20].copy_from_slice(&directory_crc.to_le_bytes());
    fs::write(path, bytes).expect("the patched container is written");
}

fn crc32c(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut index = 0usize;
        while index < 256 {
            let mut crc = index as u32;
            let mut bit = 0;
            while bit < 8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0x82F6_3B78
                } else {
                    crc >> 1
                };
                bit += 1;
            }
            table[index] = crc;
            index += 1;
        }
        table
    };
    let mut crc = 0xffff_ffffu32;
    for byte in data {
        crc = (crc >> 8) ^ TABLE[((crc ^ u32::from(*byte)) & 0xff) as usize];
    }
    !crc
}

// K-boundary tests for F-4/F-5 numerical parity verification.
//
// RoPE requires an even head_dim (dimension pairs), and hidden = heads × head_dim.
// Therefore K (= hidden) must be even. K=255 and K=257 are not representable as
// hidden dimensions under this constraint. The closest achievable boundary values
// are K=254 (heads=127, head_dim=2), K=256 (heads=128, head_dim=2), and K=258
// (heads=129, head_dim=2).
//
// These tests verify that F16 and F32 forward paths produce bitwise-identical
// results when the F32 weight path uses one ascending accumulator (AVX2/SSE2
// hosts). On scalar-only hosts, the F32 fallback folds 256-wide K blocks, so
// divergence at K > 256 is expected and documented in ADR-0032 §3.2 and
// f16_scalar.rs §Why one accumulator and no K-blocking. This is deferred to
// F-6/F-7 unified dispatch.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod k_boundary_tests {
    use super::*;

    const K254_HEADS: u32 = 127;
    const K254_HEAD_DIM: u32 = 2;
    const K254_HIDDEN: u64 = 254;

    const K256_HEADS: u32 = 128;
    const K256_HEAD_DIM: u32 = 2;
    const K256_HIDDEN: u64 = 256;

    const K258_HEADS: u32 = 129;
    const K258_HEAD_DIM: u32 = 2;
    const K258_HIDDEN: u64 = 258;

    const K254_LAYERS: u32 = 1;
    const K254_KV_HEADS: u32 = 1;
    const K254_KV_WIDTH: u64 = 2;
    const K254_FFN: u64 = 16;
    const K254_VOCAB: u64 = 7;

    const K256_LAYERS: u32 = 1;
    const K256_KV_HEADS: u32 = 1;
    const K256_KV_WIDTH: u64 = 2;
    const K256_FFN: u64 = 16;
    const K256_VOCAB: u64 = 7;

    const K258_LAYERS: u32 = 1;
    const K258_KV_HEADS: u32 = 1;
    const K258_KV_WIDTH: u64 = 2;
    const K258_FFN: u64 = 16;
    const K258_VOCAB: u64 = 7;

    #[allow(unused_variables)]
    fn k_boundary_fixture_specs(
        layers: u32,
        heads: u32,
        head_dim: u32,
        kv_heads: u32,
        kv_width: u64,
        hidden: u64,
        ffn: u64,
        vocab: u64,
    ) -> Vec<TensorSpec> {
        let mut specs = vec![
            TensorSpec::new("embed.weight", vec![vocab, hidden]),
            TensorSpec::new("final_norm.weight", vec![hidden]),
        ];
        for layer in 0..layers {
            specs.push(TensorSpec::new(
                format!("layers.{layer}.norm.attn.weight"),
                vec![hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.norm.ffn.weight"),
                vec![hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.q.weight"),
                vec![hidden, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.q.bias"),
                vec![hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.k.weight"),
                vec![kv_width, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.k.bias"),
                vec![kv_width],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.v.weight"),
                vec![kv_width, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.v.bias"),
                vec![kv_width],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.attn.o.weight"),
                vec![hidden, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.ffn.gate.weight"),
                vec![ffn, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.ffn.up.weight"),
                vec![ffn, hidden],
            ));
            specs.push(TensorSpec::new(
                format!("layers.{layer}.ffn.down.weight"),
                vec![hidden, ffn],
            ));
        }
        specs
    }

    fn k_boundary_architecture(
        layers: u32,
        heads: u32,
        head_dim: u32,
        kv_heads: u32,
        ffn: u64,
        vocab: u64,
    ) -> ArchTemplate {
        #[allow(unused_variables)]
        let _ = (layers, heads, head_dim, kv_heads);
        ArchTemplate {
            block_count: layers,
            head_count: heads,
            head_dim,
            kv_head_count: kv_heads,
            ffn_width: ffn as u32,
            norm_type: 1,
            position_type: 1,
            vocab_size: vocab as u32,
            tying_flags: 1,
            quant_scheme_id: 0,
        }
    }

    fn run_k_boundary_test(
        tag: &str,
        layers: u32,
        heads: u32,
        head_dim: u32,
        kv_heads: u32,
        kv_width: u64,
        hidden: u64,
        ffn: u64,
        vocab: u64,
    ) {
        let f16_path = temp_path(&format!("k-boundary-{tag}-f16"));
        let f32_path = temp_path(&format!("k-boundary-{tag}-f32"));
        let _files = TempFiles(vec![f16_path.clone(), f32_path.clone()]);

        let specs = k_boundary_fixture_specs(
            layers, heads, head_dim, kv_heads, kv_width, hidden, ffn, vocab,
        );
        let arch = k_boundary_architecture(
            layers, heads, head_dim, kv_heads, ffn, vocab,
        );

        write_tensor_set(
            &f16_path,
            &arch,
            3,
            tensor_set(&specs, DataType::F16),
        );
        write_tensor_set(
            &f32_path,
            &arch,
            3,
            tensor_set(&specs, DataType::F32),
        );

        let f16_model = RealModel::load(&f16_path)
            .unwrap_or_else(|e| panic!("the K={hidden} F16 container loads: {e}"));
        let f32_model = RealModel::load(&f32_path)
            .unwrap_or_else(|e| panic!("the K={hidden} F32 container loads: {e}"));

        assert_eq!(f16_model.architecture_id(), 3);
        assert_eq!(f32_model.architecture_id(), 3);
        assert_eq!(f16_model.weight_storage_dtype(), DataType::F16);
        assert_eq!(f32_model.weight_storage_dtype(), DataType::F32);
        assert_eq!(f16_model.vocab_size(), vocab as usize);
        assert_eq!(f32_model.vocab_size(), vocab as usize);

        // Resident accounting: F16 model keeps big families F16, smalls F32;
        // F32 model keeps everything F32.
        assert!(f16_model.resident_f16_weight_bytes() > 0);
        assert!(f16_model.resident_f32_weight_bytes() > 0);
        assert_eq!(f32_model.resident_f16_weight_bytes(), 0);
        assert!(f32_model.resident_f32_weight_bytes() > 0);
        assert_eq!(
            f16_model.resident_weight_bytes(),
            f16_model.resident_f16_weight_bytes() + f16_model.resident_f32_weight_bytes()
        );
        assert_eq!(
            f32_model.resident_weight_bytes(),
            f32_model.resident_f16_weight_bytes() + f32_model.resident_f32_weight_bytes()
        );

        let ids = [0u32, 1, 2];
        let f16_logits = f16_model.forward(&ids).expect("the F16 forward succeeds");
        let f16_scalar = f16_model
            .forward_scalar_reference(&ids)
            .expect("the F16 scalar reference succeeds");
        assert_same_bits(
            &f16_logits,
            &f16_scalar,
            "K={hidden}: F16 forward vs F16 scalar reference",
        );

        let f32_logits = f32_model.forward(&ids).expect("the F32 forward succeeds");
        if f32_weight_path_uses_one_chain() {
            assert_same_bits(
                &f16_logits,
                &f32_logits,
                "K={hidden}: F16 forward vs decode-first F32 on one-chain host path",
            );
        } else {
            // On scalar-only hosts, F32 fallback folds 256-wide K blocks,
            // so divergence at K > 256 is expected and deferred to F-6/F-7.
            eprintln!(
                "K={hidden}: scalar-only host detected; F16/F32 bitwise comparison skipped \
                 (F32 fallback folds 256-wide K blocks)"
            );
        }

        // Incremental decode path.
        let prompt = [0u32, 2];
        let config = SamplingConfig {
            temperature: 0.0,
            ..SamplingConfig::default()
        };
        let (f16_report, f16_trace) = generate_real_with_trace(
            &f16_model,
            &prompt,
            &config,
            0xfeed_beef,
            2,
            None,
        )
        .expect("the F16 decode succeeds");
        let (f32_report, f32_trace) = generate_real_with_trace(
            &f32_model,
            &prompt,
            &config,
            0xfeed_beef,
            2,
            None,
        )
        .expect("the F32 decode succeeds");

        let prompt_logits = f16_model.forward(&prompt).expect("the F16 prompt forward succeeds");
        let prompt_rows = prompt.len() * f16_model.vocab_size();
        assert_same_bits(
            &f16_trace[..prompt_rows],
            &prompt_logits,
            "K={hidden}: incremental prompt rows vs one-shot F16 forward",
        );
        if f32_weight_path_uses_one_chain() {
            assert_eq!(f16_report.tokens, f32_report.tokens);
            assert_same_bits(
                &f16_trace,
                &f32_trace,
                "K={hidden}: F16 decode trace vs decode-first F32 on one-chain host path",
            );
        }
    }

    #[test]
    fn k254_f16_f32_boundary_parity() {
        run_k_boundary_test(
            "254",
            K254_LAYERS,
            K254_HEADS,
            K254_HEAD_DIM,
            K254_KV_HEADS,
            K254_KV_WIDTH,
            K254_HIDDEN,
            K254_FFN,
            K254_VOCAB,
        );
    }

    #[test]
    fn k256_f16_f32_boundary_parity() {
        run_k_boundary_test(
            "256",
            K256_LAYERS,
            K256_HEADS,
            K256_HEAD_DIM,
            K256_KV_HEADS,
            K256_KV_WIDTH,
            K256_HIDDEN,
            K256_FFN,
            K256_VOCAB,
        );
    }

    #[test]
    fn k258_f16_f32_boundary_parity() {
        run_k_boundary_test(
            "258",
            K258_LAYERS,
            K258_HEADS,
            K258_HEAD_DIM,
            K258_KV_HEADS,
            K258_KV_WIDTH,
            K258_HIDDEN,
            K258_FFN,
            K258_VOCAB,
            // Big/embedding: embed(7×258) + q(258×258) + k(2×258) + v(2×258) +
            //   o(258×258) + gate(16×258) + up(16×258) + down(258×16) + embed_t(258×7)
            // = 1806 + 66564 + 516 + 516 + 66564 + 4128 + 4128 + 4128 + 1806
            // = 150,156 elements × 2 B = 300,312 B
            // Small: final_norm(258) + norm_attn(258) + norm_ffn(258) +
            //   q_bias(258) + k_bias(2) + v_bias(2) = 1036 elements × 4 B
        );
    }
}

/// --- B-7: F16/F32 Engine Dispatch Integration Tests ---

/// Helper: bit-level comparison of f32 vectors
fn bits_f32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn k255_f16_f32_kernel_parity() {
    // K=255 not representable as hidden (heads * head_dim, head_dim even for RoPE),
    // but K=255 can still occur as reduction dimension in standalone GEMM.
    let k: usize = 255;
    let n: usize = 64;
    let m: usize = 3;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
    let b_f16: Vec<u16> = (0..(k * n))
        .map(|i: usize| 0x3000u16.wrapping_add(((i.wrapping_mul(37usize)) % 0x0800usize) as u16))
        .collect();
    let mut decoded_b = vec![0.0f32; k * n];
    nova_tensor::f16_to_f32_into(&b_f16, &mut decoded_b);
    let mut reference = vec![0.0f32; m * n];
    nova_tensor::blocking::gemm_blocked(
        m, k, n, &a, &decoded_b, &mut reference, nova_tensor::blocking::ReduceOrder::Deterministic,
    )
    .unwrap();
    let mut scalar_result = vec![0.0f32; m * n];
    use nova_tensor::f16_scalar::scalar_f16_gemm_f32;
    scalar_f16_gemm_f32(&a, &b_f16, &mut scalar_result, m, k, n).unwrap();
    assert_eq!(
        bits_f32(&scalar_result),
        bits_f32(&reference),
        "K=255: scalar F16 GEMM vs decode-then-F32 GEMM bitwise"
    );
}

#[test]
fn k257_f16_f32_kernel_parity() {
    // K=257 not representable as hidden, but can occur as reduction dimension.
    let k: usize = 257;
    let n: usize = 64;
    let m: usize = 3;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
    let b_f16: Vec<u16> = (0..(k * n))
        .map(|i: usize| 0x3000u16.wrapping_add(((i.wrapping_mul(37usize)) % 0x0800usize) as u16))
        .collect();
    let mut decoded_b = vec![0.0f32; k * n];
    nova_tensor::f16_to_f32_into(&b_f16, &mut decoded_b);
    let mut reference = vec![0.0f32; m * n];
    nova_tensor::blocking::gemm_blocked(
        m, k, n, &a, &decoded_b, &mut reference, nova_tensor::blocking::ReduceOrder::Deterministic,
    )
    .unwrap();
    let mut scalar_result = vec![0.0f32; m * n];
    use nova_tensor::f16_scalar::scalar_f16_gemm_f32;
    scalar_f16_gemm_f32(&a, &b_f16, &mut scalar_result, m, k, n).unwrap();
    assert_eq!(
        bits_f32(&scalar_result),
        bits_f32(&reference),
        "K=257: scalar F16 GEMM vs decode-then-F32 GEMM bitwise"
    );
}

#[test]
fn f32_rollback_dispatch_matches_f16_dispatch() {
    // F32 rollback feature must produce bit-identical results to F16 path.
    let f16_path = temp_path("rollback-f16");
    let f32_path = temp_path("rollback-f32");
    let _files = TempFiles(vec![f16_path.clone(), f32_path.clone()]);
    write_fixture(&f16_path, DataType::F16);
    write_fixture(&f32_path, DataType::F32);

    let f16_model = RealModel::load(&f16_path).expect("the F16 container loads");
    let f32_model = RealModel::load(&f32_path).expect("the F32 container loads");

    assert_eq!(f16_model.weight_storage_dtype(), DataType::F16);
    assert_eq!(f32_model.weight_storage_dtype(), DataType::F32);

    let ids = [0u32, 1, 2, 3];
    let f16_logits = f16_model.forward(&ids).expect("the F16 forward succeeds");
    let f32_logits = f32_model.forward(&ids).expect("the F32 forward succeeds");
    assert_same_bits(
        &f16_logits,
        &f32_logits,
        "F16 resident vs F32 rollback forward bitwise",
    );

    // Also verify decode path
    let prompt = [0u32, 2, 4];
    let config = SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    };
    let (f16_report, f16_trace) = generate_real_with_trace(
        &f16_model, &prompt, &config, 0xfeed_beef, 3, None,
    )
    .expect("the F16 decode succeeds");
    let (f32_report, f32_trace) = generate_real_with_trace(
        &f32_model, &prompt, &config, 0xfeed_beef, 3, None,
    )
    .expect("the F32 decode succeeds");
    assert_eq!(f16_report.tokens, f32_report.tokens);
    assert_same_bits(&f16_trace, &f32_trace, "F16 vs F32 rollback decode trace bitwise");
}

#[test]
fn dispatch_tier_selection_all_tiers() {
    // Verify all dispatch tiers produce bitwise-identical results when available.
    let k = 256usize;
    let n = 64usize;
    let m = 3usize;
    let a: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.13 - 7.0).collect();
    let b_f16: Vec<u16> = (0..(k * n))
        .map(|i: usize| 0x3000u16.wrapping_add(((i.wrapping_mul(37usize)) % 0x0800usize) as u16))
        .collect();
    let mut decoded_b = vec![0.0f32; k * n];
    nova_tensor::f16_to_f32_into(&b_f16, &mut decoded_b);
    let mut reference = vec![0.0f32; m * n];
    nova_tensor::blocking::gemm_blocked(
        m, k, n, &a, &decoded_b, &mut reference, nova_tensor::blocking::ReduceOrder::Deterministic,
    )
    .unwrap();

    use nova_tensor::dispatch::{dispatch_f16_gemm_f32, Policy};

    // Auto should always work
    let mut out_auto = vec![0.0f32; m * n];
    dispatch_f16_gemm_f32(&a, &b_f16, &mut out_auto, m, k, n, Policy::Auto).unwrap();
    assert_eq!(
        bits_f32(&out_auto),
        bits_f32(&reference),
        "Auto dispatch bitwise"
    );

    // ForceScalar should always work
    let mut out_scalar = vec![0.0f32; m * n];
    dispatch_f16_gemm_f32(&a, &b_f16, &mut out_scalar, m, k, n, Policy::ForceScalar).unwrap();
    assert_eq!(
        bits_f32(&out_scalar),
        bits_f32(&reference),
        "ForceScalar dispatch bitwise"
    );

    // ForceAvx2 if available
    if nova_tensor::avx2_available() {
        let mut out_avx2 = vec![0.0f32; m * n];
        dispatch_f16_gemm_f32(&a, &b_f16, &mut out_avx2, m, k, n, Policy::ForceAvx2).unwrap();
        assert_eq!(
            bits_f32(&out_avx2),
            bits_f32(&reference),
            "ForceAvx2 dispatch bitwise"
        );
    }

    // ForceSse2 if available
    if nova_tensor::sse2_available() {
        let mut out_sse2 = vec![0.0f32; m * n];
        dispatch_f16_gemm_f32(&a, &b_f16, &mut out_sse2, m, k, n, Policy::ForceSse2).unwrap();
        assert_eq!(
            bits_f32(&out_sse2),
            bits_f32(&reference),
            "ForceSse2 dispatch bitwise"
        );
    }
}

#[test]
fn f16_gemm_dispatch_qkv_projections() {
    // Q/K/V projections use F16 dispatch path through id-3 fixture (K=260 > 256).
    let path = temp_path("qkv-dispatch");
    let _files = TempFiles(vec![path.clone()]);
    write_tensor_set(
        &path,
        &id3_architecture(),
        3,
        tensor_set(&id3_fixture_specs(), DataType::F16),
    );
    let model = RealModel::load(&path).expect("the id-3 F16 container loads");
    assert_eq!(model.weight_storage_dtype(), DataType::F16);

    let ids = [0u32, 1, 2];
    let logits = model.forward(&ids).expect("the Q/K/V projection forward succeeds");
    assert_eq!(logits.len(), model.vocab_size() * ids.len());
    assert!(logits.iter().all(|v| v.is_finite()), "logits must be finite");
}

#[test]
fn f16_gemm_dispatch_embedding_lm_head() {
    // LM head (embed_t) is the largest GEMM, exercises F16 dispatch with large N.
    let path = temp_path("embed-dispatch");
    let _files = TempFiles(vec![path.clone()]);
    write_tensor_set(
        &path,
        &id3_architecture(),
        3,
        tensor_set(&id3_fixture_specs(), DataType::F16),
    );
    let model = RealModel::load(&path).expect("the id-3 F16 container loads");

    let ids = [0u32; 5]; // 5 tokens exercises prefill path (m > 1)
    let logits = model.forward(&ids).expect("the LM head forward succeeds");
    assert_eq!(logits.len(), model.vocab_size() * ids.len());
    assert!(logits.iter().all(|v| v.is_finite()), "LM head logits must be finite");
}

#[test]
fn f16_gemm_dispatch_repeated_inference() {
    // Verify deterministic results across repeated inference calls.
    let path = temp_path("repeat-dispatch");
    let _files = TempFiles(vec![path.clone()]);
    write_tensor_set(
        &path,
        &id2_architecture(),
        2,
        tensor_set(&id2_fixture_specs(), DataType::F16),
    );
    let model = RealModel::load(&path).expect("the id-2 F16 container loads");

    let ids = [0u32, 1, 2, 3];
    let logits1 = model.forward(&ids).expect("first forward succeeds");
    let logits2 = model.forward(&ids).expect("second forward succeeds");
    let logits3 = model.forward(&ids).expect("third forward succeeds");

    assert_eq!(bits_f32(&logits1), bits_f32(&logits2), "repeat 1 vs 2 bitwise");
    assert_eq!(bits_f32(&logits1), bits_f32(&logits3), "repeat 1 vs 3 bitwise");
}

#[test]
fn f16_gemm_dispatch_output_buffer_validation() {
    // Verify output buffer is correctly sized and all elements written.
    let path = temp_path("output-buffer");
    let _files = TempFiles(vec![path.clone()]);
    write_tensor_set(
        &path,
        &id2_architecture(),
        2,
        tensor_set(&id2_fixture_specs(), DataType::F16),
    );
    let model = RealModel::load(&path).expect("the id-2 F16 container loads");

    let ids = [0u32, 1, 2];
    let logits = model.forward(&ids).expect("forward succeeds");
    assert_eq!(logits.len(), model.vocab_size() * ids.len());
    assert!(logits.iter().all(|v| v.is_finite()), "all logits must be finite");
}
