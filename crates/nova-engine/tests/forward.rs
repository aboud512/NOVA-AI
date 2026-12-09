//! P6-W3 test suite — the synthetic forward path.
//!
//! Containers are built from the synthetic fixture (seed 20260813) inside
//! temporary directories (or in-memory images); nothing is committed.
//! Corruption tests re-seal section CRCs after byte edits with a local
//! Castagnoli implementation (test-only; `nova-engine` itself never computes
//! a CRC).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use nova_engine::{SyntheticModel, SYNTHETIC_VOCAB};
use nova_models::fixture::{build_synthetic_model, TINY_SEED};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut path = std::env::temp_dir();
    path.push(format!("nova-engine-test-{}-{id}-{tag}", std::process::id()));
    path
}

fn with_temp_file(tag: &str, bytes: &[u8], check: impl FnOnce(&std::path::Path)) {
    let path = temp_path(tag);
    fs::write(&path, bytes).expect("temp file writes");
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&path)));
    let _ = fs::remove_file(&path);
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
}

fn fixture_bytes() -> Vec<u8> {
    build_synthetic_model(TINY_SEED)
}

fn load_fixture() -> SyntheticModel {
    let bytes = fixture_bytes();
    SyntheticModel::from_bytes(&bytes).expect("the synthetic fixture loads")
}

// ---------- local Castagnoli (test-only) ----------

const fn castagnoli_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x82F6_3B78 } else { crc >> 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

fn crc32c(data: &[u8]) -> u32 {
    let table = castagnoli_table();
    let mut crc = !0u32;
    for &byte in data {
        crc = (crc >> 8) ^ table[((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    !crc
}

// ---------- local section scanning (test-only) ----------

fn field_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("slice length checked"))
}

fn section_table_offset_field(bytes: &[u8]) -> usize {
    let tool_len = field_u32(bytes, 16) as usize;
    20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4
}

fn section_count_field(bytes: &[u8]) -> usize {
    section_table_offset_field(bytes) + 8
}

fn section_payload_range(bytes: &[u8], name: &str) -> (usize, usize) {
    let table_offset = u64::from_le_bytes(
        bytes[section_table_offset_field(bytes)..section_table_offset_field(bytes) + 8]
            .try_into()
            .expect("slice length checked"),
    ) as usize;
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    for index in 0..section_count {
        let entry = table_offset + index * 40;
        let name_len = bytes[entry..entry + 16].iter().position(|&b| b == 0).unwrap_or(16);
        if &bytes[entry..entry + name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(bytes[entry + 16..entry + 24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(bytes[entry + 24..entry + 32].try_into().expect("slice length checked")) as usize;
            return (offset, size);
        }
    }
    panic!("section {name} not found");
}

/// Locate a tensor's directory entry by name; returns the entry start.
fn tensor_entry_offset(bytes: &[u8], name: &str) -> usize {
    let (dir_offset, dir_size) = section_payload_range(bytes, "TENSORS");
    let dir = &bytes[dir_offset..dir_offset + dir_size];
    let mut cursor = 0usize;
    while cursor < dir.len() {
        let entry_start = cursor;
        let name_len = dir[cursor..cursor + 32].iter().position(|&b| b == 0).unwrap_or(32);
        let entry_name = &dir[cursor..cursor + name_len];
        // Tensors in the synthetic fixture are rank 2 except final_norm (rank 1).
        let rank = u32::from_le_bytes(dir[cursor + 34..cursor + 38].try_into().expect("slice length checked")) as u64;
        let shape_len = 8 * rank as usize;
        if entry_name == name.as_bytes() {
            return dir_offset + entry_start;
        }
        cursor += 32 + 2 + 4 + shape_len + 4 + shape_len + 16 + 8 + 8 + 4;
    }
    panic!("tensor {name} not found");
}

/// Re-seal the CRC of one section in the image after an in-place edit.
fn reseal_section(bytes: &mut [u8], name: &str) {
    let table_offset = u64::from_le_bytes(
        bytes[section_table_offset_field(bytes)..section_table_offset_field(bytes) + 8]
            .try_into()
            .expect("slice length checked"),
    ) as usize;
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    let mut patch: Option<(usize, u32)> = None;
    for index in 0..section_count {
        let entry = table_offset + index * 40;
        let name_len = bytes[entry..entry + 16].iter().position(|&b| b == 0).unwrap_or(16);
        if &bytes[entry..entry + name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(bytes[entry + 16..entry + 24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(bytes[entry + 24..entry + 32].try_into().expect("slice length checked")) as usize;
            let computed = crc32c(&bytes[offset..offset + size]);
            patch = Some((entry + 32, computed));
            break;
        }
    }
    let (checksum_field, computed) = patch.expect("section exists");
    bytes[checksum_field..checksum_field + 4].copy_from_slice(&computed.to_le_bytes());
}

// ---------- required tests ----------

#[test]
fn forward_matches_scalar_reference_bitwise() {
    let model = load_fixture();
    // The empty case is a refusal, not a comparison.
    match model.forward(&[]) {
        Ok(_) => panic!("empty ids must be refused"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
    }
    for ids in [&[0u32][..], &[5, 7][..], &[1, 2, 3, 4, 5, 6, 7, 8][..]] {
        let produced = model.forward(ids).expect("forward pass succeeds");
        let reference = model.forward_scalar_reference(ids).expect("reference succeeds");
        assert_eq!(produced.len(), reference.len());
        assert_eq!(produced, reference, "ids {ids:?}: dispatched path must be bitwise identical to the scalar reference");
    }
}

#[test]
fn same_ids_same_logits_twice() {
    let model = load_fixture();
    let ids = [3u32, 1, 4, 1, 5, 9, 2, 6];
    let first = model.forward(&ids).expect("first run succeeds");
    let second = model.forward(&ids).expect("second run succeeds");
    assert_eq!(first, second, "bitwise run-to-run determinism is required");
}

#[test]
fn different_ids_different_logits() {
    let model = load_fixture();
    let a = model.forward(&[0]).expect("forward [0] succeeds");
    let b = model.forward(&[1]).expect("forward [1] succeeds");
    assert_ne!(a, b, "different ids must produce different logits");
}

#[test]
fn logits_layout_is_row_major_vocab() {
    let model = load_fixture();
    let produced = model.forward(&[5]).expect("forward succeeds");
    assert_eq!(produced.len(), SYNTHETIC_VOCAB, "one token, [1, 64] output");
    // Layout is row-major over the vocabulary axis: compare every vocab id
    // against an independently computed f64 run of the same synthetic contract.
    let bytes = fixture_bytes();
    let expected = manual_f64_logits(&bytes, 5);
    for vocab_id in 0..SYNTHETIC_VOCAB {
        let delta = (produced[vocab_id] as f64 - expected[vocab_id]).abs();
        assert!(
            delta < 1e-3,
            "vocab id {vocab_id}: f32 path {:?} vs f64 manual {:?} (delta {delta})",
            produced[vocab_id], expected[vocab_id]
        );
    }
}

#[test]
fn dimension_mismatch_refused_with_nova8007() {
    // Corrupt the attn tensor's declared shape to [1, 256] with consistent
    // strides [256, 1]: every container-level check still passes; the loader
    // must refuse this architecture with NOVA8007.
    let mut bytes = fixture_bytes();
    let entry = tensor_entry_offset(&bytes, "layers.0.attn.weight");
    let shape0 = entry + 32 + 2 + 4;
    let shape1 = shape0 + 8;
    let strides0 = entry + 32 + 2 + 4 + 16 + 4;
    let strides1 = strides0 + 8;
    bytes[shape0..shape0 + 8].copy_from_slice(&1u64.to_le_bytes());
    bytes[shape1..shape1 + 8].copy_from_slice(&256u64.to_le_bytes());
    // shape stays rank 2: expected row-major strides for [1, 256] are [256, 1]
    bytes[strides0..strides0 + 8].copy_from_slice(&256u64.to_le_bytes());
    bytes[strides1..strides1 + 8].copy_from_slice(&1u64.to_le_bytes());
    reseal_section(&mut bytes, "TENSORS");
    match SyntheticModel::from_bytes(&bytes) {
        Ok(_) => panic!("a corrupted tensor shape was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8007", "unexpected error: {error}"),
    }
}

#[test]
fn missing_tensor_refused_with_nova8009() {
    // Rename layers.1.ffn.weight to layers.1.ffn.weigtt (same length, unique,
    // printable) and re-seal the TENSORS section; the container validates,
    // but the mandatory tensor is absent — NOVA8009.
    let mut bytes = fixture_bytes();
    let entry = tensor_entry_offset(&bytes, "layers.1.ffn.weight");
    bytes[entry..entry + 19].copy_from_slice(b"layers.1.ffn.weigtt");
    reseal_section(&mut bytes, "TENSORS");
    match SyntheticModel::from_bytes(&bytes) {
        Ok(_) => panic!("a model with a missing mandatory tensor was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8009", "unexpected error: {error}"),
    }
}

#[test]
fn determinism_across_fixture_rebuilds() {
    let a = fixture_bytes();
    let b = fixture_bytes();
    assert_eq!(a, b, "identical seed produces byte-identical containers");
    let model_a = SyntheticModel::from_bytes(&a).expect("first build loads");
    let model_b = SyntheticModel::from_bytes(&b).expect("second build loads");
    let ids = [9u32, 9, 8, 1, 2];
    assert_eq!(
        model_a.forward(&ids).expect("forward A succeeds"),
        model_b.forward(&ids).expect("forward B succeeds"),
        "identical containers must produce bitwise identical logits"
    );
    // And across temp files on disk.
    with_temp_file("model-a", &a, |path_a| {
        with_temp_file("model-b", &b, |path_b| {
            let model_a = SyntheticModel::load(path_a).expect("loads from disk");
            let model_b = SyntheticModel::load(path_b).expect("loads from disk");
            assert_eq!(
                model_a.forward(&ids).expect("forward A succeeds"),
                model_b.forward(&ids).expect("forward B succeeds")
            );
        });
    });
}

#[test]
fn out_of_range_token_refused_with_nova2104() {
    let model = load_fixture();
    for bad in [SYNTHETIC_VOCAB as u32, SYNTHETIC_VOCAB as u32 + 1, u32::MAX] {
        match model.forward(&[bad]) {
            Ok(_) => panic!("id {bad} was accepted"),
            Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
        }
    }
}

#[test]
fn empty_ids_refused_with_nova2104() {
    let model = load_fixture();
    match model.forward(&[]) {
        Ok(_) => panic!("empty ids were accepted"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
    }
    // The scalar reference refuses the same input, for symmetry.
    match model.forward_scalar_reference(&[]) {
        Ok(_) => panic!("empty ids were accepted by the reference"),
        Err(diagnostic) => assert_eq!(diagnostic.code, "NOVA2104"),
    }
}

#[test]
fn load_from_disk_roundtrip() {
    let bytes = fixture_bytes();
    with_temp_file("model-load", &bytes, |path| {
        let model = SyntheticModel::load(path).expect("fixture loads from disk");
        let ids = [0u32, 42, 42, 7];
        let logits = model.forward(&ids).expect("forward succeeds");
        assert_eq!(logits.len(), ids.len() * SYNTHETIC_VOCAB);
    });
}

// ---------- manual f64 transcription of the synthetic contract ----------
//
// Independent of the implementation under test: same semantics, f64 throughout,
// then each vocab id is compared against the f32 pipeline.

fn tensor_f64(bytes: &[u8], name: &str) -> Vec<f64> {
    let vectors = nova_models::ModelInventory::from_bytes(
        bytes,
        &nova_models::NvmReaderConfig::default(),
    )
    .expect("fixture validates")
    .tensors;
    let tensor = vectors.iter().find(|t| t.name == name).expect("tensor present");
    let start = tensor.offset as usize;
    let size = tensor.size as usize;
    bytes[start..start + size]
        .chunks_exact(4)
        .map(|chunk| f64::from(f32::from_le_bytes(chunk.try_into().expect("4 bytes"))))
        .collect()
}

fn gemm_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, b_row_major_kn: bool) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let b_value = if b_row_major_kn {
                    b[kk * n + j]
                } else {
                    b[j * k + kk]
                };
                acc += a[i * k + kk] * b_value;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn manual_f64_logits(bytes: &[u8], token: u32) -> Vec<f64> {
    let embed = tensor_f64(bytes, "embed.weight");
    let lm_head = tensor_f64(bytes, "lm_head.weight");
    let final_norm = tensor_f64(bytes, "final_norm.weight");
    let attn0 = tensor_f64(bytes, "layers.0.attn.weight");
    let attn1 = tensor_f64(bytes, "layers.1.attn.weight");
    let ffn0 = tensor_f64(bytes, "layers.0.ffn.weight");
    let ffn1 = tensor_f64(bytes, "layers.1.ffn.weight");

    let t = 1usize;
    let mut h: Vec<f64> = embed[token as usize * 16..(token as usize + 1) * 16].to_vec();

    for (attn, ffn) in [(attn0, ffn0), (attn1, ffn1)] {
        // q = h · attn^T
        let q = gemm_f64(&h, &attn, t, 16, 16, false);
        // For T == 1 the attention row is softmax([x]) == [1.0], so
        // a = p · q = q and the residual is h + q.
        h = h.iter().zip(q.iter()).map(|(x, y)| x + y).collect();

        // z = gelu(h · ffn^T), tanh approximation in f64
        let z_pre = gemm_f64(&h, &ffn, t, 16, 32, false);
        let z: Vec<f64> = z_pre
            .iter()
            .map(|&x| {
                let inner = 0.797_884_560_803_865_4 * (x + 0.044_715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            })
            .collect();
        let down = gemm_f64(&z, &ffn, t, 32, 16, true);
        h = h.iter().zip(down.iter()).map(|(x, y)| x + y).collect();
    }

    // rmsnorm — scale only
    let sum_sq: f64 = h.iter().map(|v| v * v).sum();
    let denom = (sum_sq / 16.0 + 1e-6).sqrt();
    let h: Vec<f64> = h
        .iter()
        .zip(final_norm.iter())
        .map(|(x, scale)| (x * scale) / denom)
        .collect();

    gemm_f64(&h, &lm_head, t, 16, 64, false)
}
