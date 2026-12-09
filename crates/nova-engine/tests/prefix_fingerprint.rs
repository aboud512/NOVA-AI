//! O6-FIX test suite — weights fingerprint in the KV prefix key
//! (2026-11-14).
//!
//! The prefix key must distinguish two weight sets: `model_id` now embeds
//! the FNV-1a-64 fingerprint of the payload bytes of every tensor in the
//! directory order (`nova_engine::weights_fingerprint`), computed at load.
//! These tests pin the contract:
//!
//! * identical rebuild ⇒ identical fingerprint ⇒ the same-weights restore
//!   path (`pages_shared > 0`) works — `fingerprint_is_stable_across_rebuilds_of_the_same_seed`;
//! * two different weight sets ⇒ different fingerprints ⇒ never shared —
//!   `different_weights_never_share_prefix_pages` (with the instance-local
//!   registry this means: the second model's registry is cold, so it
//!   restores nothing; the fingerprint additionally makes a future
//!   shared/global registry key spaces disjoint by construction);
//! * one corrupted tensor with a locally resealed CRC ⇒ the fingerprint
//!   changes — `fingerprint_changes_when_one_tensor_differs`.
//! * two rebuilt models of the same seed produce the identical prefix key —
//!   `prefix_key_for_identical_rebuild_matches`.
//!
//! Containers are built in memory or in temp files; nothing is committed.

use nova_engine::{RealModel, SamplingConfig, SyntheticModel, generate, generate_real};
use nova_runtime::kv_cache::{KVQuant, KvCache};
use nova_models::fixture::{
    TINY_SEED, build_real_model, build_synthetic_model,
};
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig};

const REAL_SEED: u64 = 20260813;
const REAL_SEED_B: u64 = 20260814;

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

fn load_real(seed: u64) -> RealModel {
    RealModel::from_bytes(&build_real_model(seed)).expect("the §4-shaped fixture loads")
}

fn load_synthetic(seed: u64) -> SyntheticModel {
    SyntheticModel::from_bytes(&build_synthetic_model(seed)).expect("the synthetic fixture loads")
}

// ---------- local Castagnoli + section scanning (test-only) ----------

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
    let table_offset = {
        let field = section_table_offset_field(bytes);
        u64::from_le_bytes(bytes[field..field + 8].try_into().expect("slice length checked")) as usize
    };
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    for index in 0..section_count {
        let entry_start = table_offset + index * 40;
        let entry = &bytes[entry_start..entry_start + 40];
        let name_len = entry[..16].iter().position(|&b| b == 0).unwrap_or(16);
        if &entry[..name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(entry[16..24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(entry[24..32].try_into().expect("slice length checked")) as usize;
            return (offset, size);
        }
    }
    panic!("section {name} not found in fixture image");
}

fn reseal_section(bytes: &mut [u8], name: &str) {
    let table_offset = {
        let field = section_table_offset_field(bytes);
        u64::from_le_bytes(bytes[field..field + 8].try_into().expect("slice length checked")) as usize
    };
    let section_count = field_u32(bytes, section_count_field(bytes)) as usize;
    for index in 0..section_count {
        let entry_start = table_offset + index * 40;
        let entry = &bytes[entry_start..entry_start + 40];
        let name_len = entry[..16].iter().position(|&b| b == 0).unwrap_or(16);
        if &entry[..name_len] == name.as_bytes() {
            let offset = u64::from_le_bytes(entry[16..24].try_into().expect("slice length checked")) as usize;
            let size = u64::from_le_bytes(entry[24..32].try_into().expect("slice length checked")) as usize;
            let computed = crc32c(&bytes[offset..offset + size]);
            bytes[entry_start + 32..entry_start + 36].copy_from_slice(&computed.to_le_bytes());
            return;
        }
    }
    panic!("section {name} not found in fixture image");
}

/// Locate the per-tensor CRC field of one tensor inside the TENSORS
/// directory payload, scanning entries by name (rank-aware).
fn tensor_crc_field(directory: &[u8], target: &str) -> usize {
    let mut cursor = 0usize;
    while cursor < directory.len() {
        let name_field = &directory[cursor..cursor + 32];
        let name_len = name_field.iter().position(|&b| b == 0).unwrap_or(32);
        let name = std::str::from_utf8(&name_field[..name_len]).expect("UTF-8 name").to_string();
        let rank = u32::from_le_bytes(directory[cursor + 34..cursor + 38].try_into().expect("slice")) as usize;
        let entry_size = 32 + 2 + 4 + 8 * rank + 4 + 8 * rank + 16 + 8 + 8 + 4;
        if name == target {
            return cursor + entry_size - 4;
        }
        cursor += entry_size;
    }
    panic!("tensor {target:?} not found in the TENSORS directory");
}

/// XOR one byte of one tensor's payload in-place and re-seal the three CRCs
/// the edit invalidates (tensor payload CRC + TENSORS + WEIGHTS sections).
fn tamper_one_tensor_byte(bytes: &[u8], tensor_name: &str) -> Vec<u8> {
    let inventory = ModelInventory::from_bytes(bytes, &NvmReaderConfig::default())
        .expect("an untampered container passes the reader");
    let tensor = inventory
        .tensors
        .iter()
        .find(|t| t.name == tensor_name)
        .expect("the contract declares the tensor");
    let (start, size) = (tensor.offset as usize, tensor.size as usize);

    let mut tampered = bytes.to_vec();
    tampered[start] ^= 0x01;

    // 1) the per-tensor CRC inside the TENSORS directory
    let new_crc = crc32c(&tampered[start..start + size]);
    let (tensors_offset, tensors_size) = section_payload_range(&tampered, "TENSORS");
    let directory = &mut tampered[tensors_offset..tensors_offset + tensors_size];
    let crc_field = tensor_crc_field(directory, tensor_name);
    directory[crc_field..crc_field + 4].copy_from_slice(&new_crc.to_le_bytes());

    // 2) the TENSORS section-table CRC; 3) the WEIGHTS section-table CRC
    reseal_section(&mut tampered, "TENSORS");
    reseal_section(&mut tampered, "WEIGHTS");
    tampered
}

// ---------- the tests ----------

#[test]
fn fingerprint_is_stable_across_rebuilds_of_the_same_seed() {
    // Same seed ⇒ byte-identical containers ⇒ identical fingerprints.
    let real_a = build_real_model(REAL_SEED);
    let real_b = build_real_model(REAL_SEED);
    assert_eq!(real_a, real_b, "same seed must produce byte-identical containers");
    let model_a = RealModel::from_bytes(&real_a).expect("the fixture loads");
    let model_b = RealModel::from_bytes(&real_b).expect("the rebuilt fixture loads");
    assert_eq!(model_a.fingerprint(), model_b.fingerprint(), "identical rebuilds must fingerprint identically");

    let synth_a = build_synthetic_model(TINY_SEED);
    let synth_b = build_synthetic_model(TINY_SEED);
    assert_eq!(synth_a, synth_b, "same seed must produce byte-identical synthetic containers");
    let syn_a = SyntheticModel::from_bytes(&synth_a).expect("the fixture loads");
    let syn_b = SyntheticModel::from_bytes(&synth_b).expect("the rebuilt fixture loads");
    assert_eq!(syn_a.fingerprint(), syn_b.fingerprint());

    // The same-weights restore path works under the fingerprinted key: a
    // second identical generation on the same instance shares pages.
    let report_first = generate_real(&model_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the first generation runs");
    let report_second = generate_real(&model_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the second generation runs");
    assert_eq!(report_first.pages_shared, 0);
    assert!(report_second.pages_shared > 0, "the same-weights repeat call must restore pages");

    let report_synthetic = generate(&syn_a, &[5, 7, 9], &GREEDY, 1, 2).expect("the synthetic run");
    assert_eq!(report_synthetic.pages_shared, 0);
    let report_synthetic_again = generate(&syn_a, &[5, 7, 9], &GREEDY, 1, 2).expect("the synthetic run again");
    assert!(report_synthetic_again.pages_shared > 0);
}

#[test]
fn different_weights_never_share_prefix_pages() {
    let model_a = load_real(REAL_SEED);
    let model_b = load_real(REAL_SEED_B);
    assert_ne!(model_a.fingerprint(), model_b.fingerprint(), "different weight sets must fingerprint differently");

    // The second model's registry is cold for the same prefix: nothing restores.
    let report_b_first = generate_real(&model_b, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the seed-B model runs");
    assert_eq!(report_b_first.pages_shared, 0, "a cold registry restores nothing");

    // Its own repeat call restores — same weights, same instance.
    let report_b_again = generate_real(&model_b, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the seed-B model runs again");
    assert!(report_b_again.pages_shared > 0, "its own same-weights repeat call restores");

    // The two models never collide on the fingerprint even with the same prefix:
    // each fills its own registry from its own weights.
    let report_a_first = generate_real(&model_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the seed-A model first call");
    assert_eq!(report_a_first.pages_shared, 0, "a cold registry restores nothing");
    let report_a_repeat = generate_real(&model_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the seed-A model repeat call");
    let report_b_third = generate_real(&model_b, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the seed-B model third call");
    assert!(report_a_repeat.pages_shared > 0);
    assert!(report_b_third.pages_shared > 0);
    assert_ne!(model_a.fingerprint(), model_b.fingerprint());

    // Same guarantee for the synthetic path.
    let synth_a = load_synthetic(TINY_SEED);
    let synth_b = load_synthetic(20260815);
    assert_ne!(synth_a.fingerprint(), synth_b.fingerprint());
    let report_synth_b = generate(&synth_b, &[5, 7, 9], &GREEDY, 1, 2).expect("the synthetic B run");
    assert_eq!(report_synth_b.pages_shared, 0);
}

#[test]
fn fingerprint_changes_when_one_tensor_differs() {
    let bytes = build_real_model(REAL_SEED);
    let intact = RealModel::from_bytes(&bytes).expect("the untampered fixture loads");

    let tampered = tamper_one_tensor_byte(&bytes, "final_norm.weight");
    // The tampered container is a valid image (payload CRC resealed): it loads.
    let tampered_model = RealModel::from_bytes(&tampered)
        .expect("the tampered container still passes the reader");
    assert_ne!(
        intact.fingerprint(),
        tampered_model.fingerprint(),
        "a single flipped payload byte must change the fingerprint"
    );

    // Same for the synthetic path.
    let synth_bytes = build_synthetic_model(TINY_SEED);
    let synth_intact = SyntheticModel::from_bytes(&synth_bytes).expect("the untampered fixture loads");
    let synth_tampered = tamper_one_tensor_byte(&synth_bytes, "final_norm.weight");
    let synth_tampered_model = SyntheticModel::from_bytes(&synth_tampered)
        .expect("the tampered container still passes the reader");
    assert_ne!(synth_intact.fingerprint(), synth_tampered_model.fingerprint());
}

#[test]
fn prefix_key_for_identical_rebuild_matches() {
    // The fingerprinted model id is a stable function of the container
    // bytes: two independently rebuilt models of the same seed produce the
    // identical prefix key (and different keys across seeds), on both paths.
    let tokens = [5u64, 7, 9, 11];

    let real_a = build_real_model(REAL_SEED);
    let real_b = build_real_model(REAL_SEED);
    assert_eq!(real_a, real_b);
    let real_a = RealModel::from_bytes(&real_a).expect("the fixture loads");
    let real_b = RealModel::from_bytes(&real_b).expect("the rebuilt fixture loads");
    let real_a_id = format!("nova-real-small@{:016x}", real_a.fingerprint());
    let real_b_id = format!("nova-real-small@{:016x}", real_b.fingerprint());
    assert_eq!(real_a_id, real_b_id, "same-seed rebuilds must key identically");
    let real_seed_b = RealModel::from_bytes(&build_real_model(REAL_SEED_B)).expect("the fixture loads");
    let real_seed_b_id = format!("nova-real-small@{:016x}", real_seed_b.fingerprint());
    assert_ne!(real_a_id, real_seed_b_id, "different weight sets must key differently");
    let key_a = KvCache::prefix_key(&real_a_id, &tokens, KVQuant::None, 4);
    let key_b = KvCache::prefix_key(&real_b_id, &tokens, KVQuant::None, 4);
    let key_seed_b = KvCache::prefix_key(&real_seed_b_id, &tokens, KVQuant::None, 4);
    assert_eq!(key_a, key_b);
    assert_ne!(key_a, key_seed_b);

    let syn_a = build_synthetic_model(TINY_SEED);
    let syn_b = build_synthetic_model(TINY_SEED);
    assert_eq!(syn_a, syn_b);
    let syn_a = SyntheticModel::from_bytes(&syn_a).expect("the fixture loads");
    let syn_b = SyntheticModel::from_bytes(&syn_b).expect("the rebuilt fixture loads");
    let syn_a_id = format!("nova-synthetic-tiny@{:016x}", syn_a.fingerprint());
    let syn_b_id = format!("nova-synthetic-tiny@{:016x}", syn_b.fingerprint());
    assert_eq!(syn_a_id, syn_b_id);
    let key_a_s = KvCache::prefix_key(&syn_a_id, &tokens, KVQuant::None, 4);
    let key_b_s = KvCache::prefix_key(&syn_b_id, &tokens, KVQuant::None, 4);
    assert_eq!(key_a_s, key_b_s);
    assert_ne!(key_a_s, key_seed_b);

    // And the same-weights restore path engages under the matched key.
    let report = generate_real(&real_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the first generation runs");
    assert_eq!(report.pages_shared, 0);
    let repeat = generate_real(&real_a, &[5, 7, 9], &GREEDY, 1, 2, None)
        .expect("the repeat generation runs");
    assert!(repeat.pages_shared > 0);
}
