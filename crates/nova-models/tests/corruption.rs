//! Corruption suites: every single-byte edit to a fixture image must be
//! rejected with the registered code the format promises — or, for unknown
//! optional sections, accepted without being read.

mod common;

use common::{reseal_nvm_header, reseal_nvt_header, reseal_section, section_payload_range};
use nova_models::fixture::{
    build_synthetic_model, build_synthetic_model_variant, build_synthetic_tokenizer,
    build_synthetic_tokenizer_variant, SyntheticModelVariant, SyntheticTokenizerVariant, TINY_SEED,
};
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig};
use nova_models::nvt::{TokenizerInventory, ReaderConfig as NvtReaderConfig};

fn expect_nvm_code(bytes: &[u8], code: &str) {
    match ModelInventory::from_bytes(bytes, &NvmReaderConfig::default()) {
        Ok(_) => panic!("corrupt container was accepted; expected {code}"),
        Err(error) => assert_eq!(error.code, code, "unexpected error: {error}"),
    }
}

fn expect_nvt_code(bytes: &[u8], code: &str) {
    match TokenizerInventory::from_bytes(bytes, &NvtReaderConfig::default()) {
        Ok(_) => panic!("corrupt tokenizer was accepted; expected {code}"),
        Err(error) => assert_eq!(error.code, code, "unexpected error: {error}"),
    }
}

// ---------- .nvm ----------

#[test]
fn nvm_bad_magic_is_nova8001() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    bytes[0] = b'X';
    expect_nvm_code(&bytes, "NOVA8001");

    let mut bytes = build_synthetic_model(TINY_SEED);
    bytes[3] = 0x02; // wrong version byte in the 4-byte magic
    expect_nvm_code(&bytes, "NOVA8001");
}

#[test]
fn nvm_unsupported_major_is_nova8002() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
    reseal_nvm_header(&mut bytes);
    expect_nvm_code(&bytes, "NOVA8002");
}

#[test]
fn nvm_bad_endianness_marker_is_nova8001() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    bytes[14] = 0x09; // inside the 01 02 03 04 marker
    expect_nvm_code(&bytes, "NOVA8001");
}

#[test]
fn nvm_truncated_file_is_nova8003() {
    let bytes = build_synthetic_model(TINY_SEED);
    let truncated = &bytes[..bytes.len() - 37];
    expect_nvm_code(truncated, "NOVA8003");

    // A file shorter than the fixed prefix.
    let short = &bytes[..12];
    expect_nvm_code(short, "NOVA8003");
}

#[test]
fn nvm_bad_header_checksum_is_nova8004() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    bytes[25] ^= 0x01; // inside the producer_toolchain string
    expect_nvm_code(&bytes, "NOVA8004");
}

#[test]
fn nvm_bad_section_checksum_is_nova8004() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "WEIGHTS");
    bytes[offset + 3] ^= 0x40;
    // Do NOT reseal: the manifest CRC must fail.
    expect_nvm_code(&bytes, "NOVA8004");
}

#[test]
fn nvm_bad_tensor_payload_checksum_is_nova8004() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "WEIGHTS");
    bytes[offset + 11] ^= 0x01;
    // Reseal the WEIGHTS section so the directory CRC path is the one that fails.
    reseal_section(&mut bytes, "WEIGHTS");
    expect_nvm_code(&bytes, "NOVA8004");
}

#[test]
fn nvm_tensor_count_mismatch_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let tensor_count_offset = {
        let tool_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        20 + tool_len + 4 + 8
    };
    bytes[tensor_count_offset..tensor_count_offset + 4].copy_from_slice(&6u32.to_le_bytes());
    reseal_nvm_header(&mut bytes);
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_parameter_count_mismatch_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let parameter_count_offset = {
        let tool_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        20 + tool_len + 4
    };
    bytes[parameter_count_offset..parameter_count_offset + 8].copy_from_slice(&3601u64.to_le_bytes());
    reseal_nvm_header(&mut bytes);
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_shape_volume_overflow_is_nova8006() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "TENSORS");
    // Embed tensor: name[32] | dtype u16 | rank u32 | shape[0] u64 — set a dimension to u64::MAX.
    let shape0_offset = offset + 32 + 2 + 4;
    bytes[shape0_offset..shape0_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    reseal_section(&mut bytes, "TENSORS");
    expect_nvm_code(&bytes, "NOVA8006");
}

#[test]
fn nvm_section_offset_beyond_eof_is_nova8003() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let file_len = bytes.len() as u64;
    let (offset_field, _) = section_field_offsets(&bytes, "META");
    bytes[offset_field..offset_field + 8].copy_from_slice(&(file_len + 64).to_le_bytes());
    expect_nvm_code(&bytes, "NOVA8003");
}

#[test]
fn nvm_misaligned_section_offset_is_nova8010() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (offset_field, _) = section_field_offsets(&bytes, "ARCH_DESC");
    let current = u64::from_le_bytes(bytes[offset_field..offset_field + 8].try_into().unwrap());
    bytes[offset_field..offset_field + 8].copy_from_slice(&(current + 1).to_le_bytes());
    expect_nvm_code(&bytes, "NOVA8010");
}

#[test]
fn nvm_overlapping_sections_are_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (meta_offset_field, _) = section_field_offsets(&bytes, "META");
    let (arch_offset_field, _) = section_field_offsets(&bytes, "ARCH_DESC");
    let meta_offset = u64::from_le_bytes(bytes[meta_offset_field..meta_offset_field + 8].try_into().unwrap());
    // Both entries point at the META payload; the ranges nest, which is an overlap.
    bytes[arch_offset_field..arch_offset_field + 8].copy_from_slice(&meta_offset.to_le_bytes());
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_missing_meta_is_nova8009() {
    let bytes = build_synthetic_model_variant(TINY_SEED, SyntheticModelVariant::MissingMeta);
    expect_nvm_code(&bytes, "NOVA8009");
}

#[test]
fn nvm_missing_tensors_is_nova8009() {
    let bytes = build_synthetic_model_variant(TINY_SEED, SyntheticModelVariant::MissingTensors);
    expect_nvm_code(&bytes, "NOVA8009");
}

#[test]
fn nvm_missing_architecture_descriptor_is_nova8007() {
    let bytes = build_synthetic_model_variant(TINY_SEED, SyntheticModelVariant::MissingArchDescriptor);
    expect_nvm_code(&bytes, "NOVA8007");
}

#[test]
fn nvm_unknown_mandatory_section_is_nova8009() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let table_offset = u64::from_le_bytes(bytes[section_table_offset_field(&bytes)..][..8].try_into().unwrap()) as usize;
    // Rename META (the first table entry) to XMETA — unknown, not optional.
    bytes[table_offset..table_offset + 16].fill(0);
    bytes[table_offset..table_offset + 5].copy_from_slice(b"XMETA");
    expect_nvm_code(&bytes, "NOVA8009");
}

#[test]
fn nvm_unknown_optional_section_with_bad_crc_is_skipped() {
    let mut bytes = build_synthetic_model_variant(TINY_SEED, SyntheticModelVariant::UnknownOptionalSection);
    let (offset, _) = section_payload_range(&bytes, "XNOVA7");
    bytes[offset] ^= 0x01; // corrupt the skipped section; it must not be read at all
    let inventory = ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default())
        .expect("a corrupted unknown optional section must be skipped, never rejected nor read");
    assert_eq!(inventory.skipped_optional_sections, vec!["XNOVA7".to_string()]);
}

#[test]
fn nvm_shape_mismatch_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "TENSORS");
    // Embed tensor name is "embed.weight"; its rank/shape follow name[32] | dtype u16 | rank u32 | shape[0] u64.
    let shape0_offset = offset + 32 + 2 + 4;
    let sixty = u64::from_le_bytes(bytes[shape0_offset..shape0_offset + 8].try_into().unwrap());
    assert_eq!(sixty, 64);
    bytes[shape0_offset..shape0_offset + 8].copy_from_slice(&65u64.to_le_bytes());
    reseal_section(&mut bytes, "TENSORS");
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_external_mode_with_nonzero_offsets_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    // Clear the EMBEDDED_WEIGHTS flag bit; tensor offsets must then be zero.
    bytes[8..12].copy_from_slice(&0u32.to_le_bytes());
    reseal_nvm_header(&mut bytes);
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_declared_size_over_reader_maximum_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let (_, size_offset) = section_field_offsets(&bytes, "META");
    let over = u64::from(NvmReaderConfig::default().max_declared_section_bytes) + 1;
    bytes[size_offset..size_offset + 8].copy_from_slice(&over.to_le_bytes());
    expect_nvm_code(&bytes, "NOVA8005");
}

#[test]
fn nvm_section_count_over_reader_maximum_is_nova8005() {
    let mut bytes = build_synthetic_model(TINY_SEED);
    let count_offset = section_count_field(&bytes);
    bytes[count_offset..count_offset + 4].copy_from_slice(&(NvmReaderConfig::default().max_section_count + 1).to_le_bytes());
    reseal_nvm_header(&mut bytes);
    expect_nvm_code(&bytes, "NOVA8005");
}

// ---------- .nvt ----------

#[test]
fn nvt_bad_magic_is_nova8001() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    bytes[0] = b'X';
    expect_nvt_code(&bytes, "NOVA8001");

    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    bytes[3] = 0x02; // wrong version byte in the 4-byte magic
    expect_nvt_code(&bytes, "NOVA8001");
}

#[test]
fn nvt_unsupported_major_is_nova8002() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
    reseal_nvt_header(&mut bytes);
    expect_nvt_code(&bytes, "NOVA8002");
}

#[test]
fn nvt_bad_endianness_marker_is_nova8001() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    bytes[13] = 0x00;
    expect_nvt_code(&bytes, "NOVA8001");
}

#[test]
fn nvt_truncated_file_is_nova8003() {
    let bytes = build_synthetic_tokenizer(TINY_SEED);
    let truncated = &bytes[..bytes.len() - 29];
    expect_nvt_code(truncated, "NOVA8003");

    let short = &bytes[..10];
    expect_nvt_code(short, "NOVA8003");
}

#[test]
fn nvt_bad_header_checksum_is_nova8004() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    bytes[22] ^= 0x01;
    expect_nvt_code(&bytes, "NOVA8004");
}

#[test]
fn nvt_bad_vocab_section_checksum_is_nova8004() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "VOCAB");
    bytes[offset + 7] ^= 0x01;
    expect_nvt_code(&bytes, "NOVA8004");
}

#[test]
fn nvt_merge_referencing_out_of_range_id_is_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "MERGES");
    bytes[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    reseal_section(&mut bytes, "MERGES");
    expect_nvt_code(&bytes, "NOVA8015");
}

#[test]
fn nvt_non_dense_vocab_ids_are_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "VOCAB");
    // The first vocabulary entry must carry id 0; corrupt it.
    bytes[offset] ^= 0x01;
    reseal_section(&mut bytes, "VOCAB");
    expect_nvt_code(&bytes, "NOVA8015");
}

#[test]
fn nvt_missing_vocab_is_nova8009() {
    let bytes = build_synthetic_tokenizer_variant(TINY_SEED, SyntheticTokenizerVariant::MissingVocab);
    expect_nvt_code(&bytes, "NOVA8009");
}

#[test]
fn nvt_missing_merges_is_nova8009() {
    let bytes = build_synthetic_tokenizer_variant(TINY_SEED, SyntheticTokenizerVariant::MissingMerges);
    expect_nvt_code(&bytes, "NOVA8009");
}

#[test]
fn nvt_missing_normaliser_is_nova8009() {
    let bytes = build_synthetic_tokenizer_variant(TINY_SEED, SyntheticTokenizerVariant::MissingNormaliser);
    expect_nvt_code(&bytes, "NOVA8009");
}

#[test]
fn nvt_unknown_mandatory_section_is_nova8009() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let table_offset = nvt_table_offset(&bytes);
    // Rename VOCAB (the first table entry) to XVOCAB — unknown, not optional.
    bytes[table_offset..table_offset + 16].fill(0);
    bytes[table_offset..table_offset + 6].copy_from_slice(b"XVOCAB");
    expect_nvt_code(&bytes, "NOVA8009");
}

#[test]
fn nvt_unknown_optional_section_with_bad_crc_is_skipped() {
    let mut bytes = build_synthetic_tokenizer_variant(TINY_SEED, SyntheticTokenizerVariant::UnknownOptionalSection);
    let (offset, _) = section_payload_range(&bytes, "XNOVA7");
    bytes[offset] ^= 0x01;
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("a corrupted unknown optional section must be skipped, never rejected nor read");
    assert_eq!(inventory.skipped_optional_sections, vec!["XNOVA7".to_string()]);
}

#[test]
fn nvt_special_token_id_out_of_range_is_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, size) = section_payload_range(&bytes, "SPECIAL");
    // First special entry: name len u32 | name bytes | id u32 | flags u32.
    let name_len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    let id_offset = offset + 4 + name_len;
    bytes[id_offset..id_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let _ = size;
    reseal_section(&mut bytes, "SPECIAL");
    expect_nvt_code(&bytes, "NOVA8015");
}

#[test]
fn nvt_case_fold_out_of_range_is_nova8015() {
    let mut bytes = build_synthetic_tokenizer(TINY_SEED);
    let (offset, _) = section_payload_range(&bytes, "NORMALISER");
    bytes[offset + 2] = 0x02; // case_fold must be 0 or 1
    reseal_section(&mut bytes, "NORMALISER");
    expect_nvt_code(&bytes, "NOVA8015");
}

// ---------- shared field helpers ----------

fn section_table_offset_field(bytes: &[u8]) -> usize {
    let tool_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4
}

fn nvt_table_offset(bytes: &[u8]) -> usize {
    let tool_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let at = 20 + tool_len + 4 + 4;
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize
}

fn section_count_field(bytes: &[u8]) -> usize {
    section_table_offset_field(bytes) + 8
}

/// Returns `(offset_field, size_field)` byte offsets inside the table entry for `name`.
fn section_field_offsets(bytes: &[u8], name: &str) -> (usize, usize) {
    let tool_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let table_offset_at = if bytes.starts_with(b"NVM\x01") {
        20 + tool_len + 4 + 8 + 4 + 2 + 4 + 4
    } else {
        20 + tool_len + 4 + 4
    };
    let table_offset = u64::from_le_bytes(bytes[table_offset_at..table_offset_at + 8].try_into().unwrap()) as usize;
    let section_count = u32::from_le_bytes(bytes[table_offset_at + 8..table_offset_at + 12].try_into().unwrap()) as usize;
    for index in 0..section_count {
        let entry = table_offset + index * 40;
        let name_len = bytes[entry..entry + 16].iter().position(|&b| b == 0).unwrap_or(16);
        if &bytes[entry..entry + name_len] == name.as_bytes() {
            return (entry + 16, entry + 24);
        }
    }
    panic!("section {name} not found");
}
