//! Round-trip tests: build the synthetic fixtures, validate them, and check
//! that every declared fact reconciles. Nothing here is committed; containers
//! are built in temporary directories per test.

mod common;

use common::{temp_path, with_temp_file};
use nova_models::fixture::{
    build_synthetic_model, build_synthetic_tokenizer, SyntheticModelVariant, SyntheticTokenizerVariant,
    TINY_HIDDEN, TINY_LAYERS, TINY_SEED, TINY_VOCAB, TINY_FFN_WIDTH, TOKENIZER_VOCAB_SIZE,
    SPECIAL_EOS_ID, SPECIAL_UNK_ID, MERGE_COUNT, MERGE_PRODUCT_BASE,
};
use nova_models::fixture::build_synthetic_model_variant;
use nova_models::nvm::{ModelInventory, ReaderConfig};
use nova_models::nvt::TokenizerInventory;
use nova_models::TensorDType;

#[test]
fn synthetic_model_is_byte_deterministic() {
    let a = build_synthetic_model(TINY_SEED);
    let b = build_synthetic_model(TINY_SEED);
    assert_eq!(a, b, "same seed must produce a byte-identical container");

    let other = build_synthetic_model(TINY_SEED + 1);
    assert_ne!(a, other, "different seeds must produce different containers");
}

#[test]
fn synthetic_tokenizer_is_byte_deterministic() {
    let a = build_synthetic_tokenizer(TINY_SEED);
    let b = build_synthetic_tokenizer(TINY_SEED);
    assert_eq!(a, b, "same seed must produce a byte-identical tokenizer");

    let other = build_synthetic_tokenizer(TINY_SEED + 1);
    assert_ne!(a, other, "different seeds must produce different tokenizers");
}

#[test]
fn synthetic_model_opens_and_matches_the_spec() {
    let bytes = build_synthetic_model(TINY_SEED);
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default()).expect("fixture model validates");

    assert!(inventory.embedded_weights);
    assert_eq!(inventory.format_major, 1);
    assert_eq!(inventory.format_minor, 0);
    assert_eq!(inventory.architecture_id, 1);
    assert_eq!(inventory.quant_scheme_id, 0);
    assert_eq!(inventory.parameter_count, 3600);
    assert_eq!(inventory.tensor_count as usize, inventory.tensors.len());
    assert_eq!(inventory.tensors.len(), 7);
    assert_eq!(inventory.producer_toolchain, "nova-models fixture 0.1.0 (synthetic)");
    assert!(inventory.skipped_optional_sections.is_empty());

    // The architecture descriptor matches the synthetic spec.
    let arch = &inventory.architecture;
    assert_eq!(arch.block_count, TINY_LAYERS);
    assert_eq!(arch.head_count, 2);
    assert_eq!(arch.head_dim, 8);
    assert_eq!(arch.kv_head_count, 2);
    assert_eq!(arch.ffn_width, TINY_FFN_WIDTH);
    assert_eq!(arch.vocab_size as u64, TINY_VOCAB);
    assert_eq!(arch.norm_type, 1);
    assert_eq!(arch.position_type, 1);
    assert_eq!(arch.quant_scheme_id, 0);

    // The tensor inventory is complete and in fixture order.
    let names: Vec<&str> = inventory.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "embed.weight",
            "lm_head.weight",
            "final_norm.weight",
            "layers.0.attn.weight",
            "layers.0.ffn.weight",
            "layers.1.attn.weight",
            "layers.1.ffn.weight",
        ]
    );
    for tensor in &inventory.tensors {
        assert_eq!(tensor.dtype, TensorDType::F32);
        assert_eq!(tensor.layout, 0);
        assert!(!tensor.shape.is_empty());
        assert_eq!(tensor.strides.len(), tensor.shape.len());
        assert_eq!(tensor.size, tensor.shape.iter().product::<u64>() * 4);
        // The checksum declared in the directory verifies against the payload bytes.
        let payload = &bytes[tensor.offset as usize..(tensor.offset + tensor.size) as usize];
        assert_eq!(nova_ir::crc32c::crc32c(payload), tensor.checksum);
    }
    let embed = &inventory.tensors[0];
    assert_eq!(embed.shape, vec![TINY_VOCAB, TINY_HIDDEN]);
    assert_eq!(embed.strides, vec![TINY_HIDDEN, 1]);
    let norm = &inventory.tensors[2];
    assert_eq!(norm.shape, vec![TINY_HIDDEN]);

    // The section table lists exactly META, ARCH_DESC, TENSORS, WEIGHTS.
    let section_names: Vec<&str> = inventory.sections.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(section_names, ["META", "ARCH_DESC", "TENSORS", "WEIGHTS"]);
    assert!(inventory.declared_footprint > 0);
    assert!(inventory.declared_footprint <= bytes.len() as u64);
}

#[test]
fn synthetic_model_opens_from_disk() {
    let bytes = build_synthetic_model(TINY_SEED);
    with_temp_file("model-roundtrip", &bytes, |path| {
        let inventory = ModelInventory::open(path).expect("fixture model opens from disk");
        assert_eq!(inventory.tensors.len(), 7);
        assert!(inventory.meta_length > 0);
    });
}

#[test]
fn synthetic_model_meta_length_matches() {
    let bytes = build_synthetic_model(TINY_SEED);
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default()).expect("fixture model validates");
    let meta = inventory
        .sections
        .iter()
        .find(|s| s.name == "META")
        .expect("META present");
    assert_eq!(meta.size, inventory.meta_length as u64);
}

#[test]
fn synthetic_tokenizer_opens_and_matches_the_spec() {
    let bytes = build_synthetic_tokenizer(TINY_SEED);
    let inventory = TokenizerInventory::from_bytes(&bytes, &nova_models::nvt::ReaderConfig::default())
        .expect("fixture tokenizer validates");

    assert_eq!(inventory.format_major, 1);
    assert_eq!(inventory.vocab_size, TOKENIZER_VOCAB_SIZE);
    assert_eq!(inventory.merge_count, MERGE_COUNT);
    assert_eq!(inventory.vocab.len(), TOKENIZER_VOCAB_SIZE as usize);
    assert_eq!(inventory.merges.len(), MERGE_COUNT as usize);

    // Ids are dense over 0..V-1 in order.
    for (index, token) in inventory.vocab.iter().enumerate() {
        assert_eq!(token.id as usize, index);
        assert!(!token.bytes.is_empty());
    }
    // Byte alphabet: ids 0..=255 are single bytes.
    for id in 0..=255usize {
        assert_eq!(inventory.vocab[id].bytes, vec![id as u8]);
    }
    // Merge products are recorded at MERGE_PRODUCT_BASE.. and reference existing ids.
    for (index, product) in inventory.vocab[MERGE_PRODUCT_BASE as usize..][..MERGE_COUNT as usize].iter().enumerate() {
        let (a, b) = inventory.merges[index];
        let mut expected = inventory.vocab[a as usize].bytes.clone();
        expected.extend_from_slice(&inventory.vocab[b as usize].bytes);
        assert_eq!(product.bytes, expected);
    }
    // Merge endpoints are below vocab_size.
    for (a, b) in &inventory.merges {
        assert!(*a < inventory.vocab_size);
        assert!(*b < inventory.vocab_size);
    }
    // Special tokens and normaliser.
    let names: Vec<&str> = inventory.specials.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["<unk>", "<eos>"]);
    assert_eq!(inventory.specials[0].id, SPECIAL_UNK_ID);
    assert_eq!(inventory.specials[1].id, SPECIAL_EOS_ID);
    assert_eq!(inventory.normaliser.profile_id, 1);
    assert!(!inventory.normaliser.case_fold);
    assert_eq!(inventory.normaliser.pretokenizer_rule_set_id, 1);
    assert_eq!(inventory.normaliser.byte_to_unicode_version, 1);

    assert_eq!(
        inventory.sections.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        ["VOCAB", "MERGES", "SPECIAL", "NORMALISER"]
    );
    assert!(inventory.skipped_optional_sections.is_empty());
}

#[test]
fn synthetic_tokenizer_opens_from_disk() {
    let bytes = build_synthetic_tokenizer(TINY_SEED);
    with_temp_file("tokenizer-roundtrip", &bytes, |path| {
        let inventory = TokenizerInventory::open(path).expect("fixture tokenizer opens from disk");
        assert_eq!(inventory.vocab.len(), TOKENIZER_VOCAB_SIZE as usize);
    });
}

#[test]
fn unknown_optional_sections_are_skipped_and_reported() {
    let model_bytes = nova_models::fixture::build_synthetic_model_variant(
        TINY_SEED,
        SyntheticModelVariant::UnknownOptionalSection,
    );
    let inventory = ModelInventory::from_bytes(&model_bytes, &ReaderConfig::default())
        .expect("unknown optional section must be skipped, not rejected");
    assert_eq!(inventory.skipped_optional_sections, vec!["XNOVA7".to_string()]);
    // The skipped section is still reported in the section table.
    assert!(inventory.sections.iter().any(|s| s.name == "XNOVA7"));

    let tokenizer_bytes = nova_models::fixture::build_synthetic_tokenizer_variant(
        TINY_SEED,
        SyntheticTokenizerVariant::UnknownOptionalSection,
    );
    let inventory = TokenizerInventory::from_bytes(
        &tokenizer_bytes,
        &nova_models::nvt::ReaderConfig::default(),
    )
    .expect("unknown optional section must be skipped, not rejected");
    assert_eq!(inventory.skipped_optional_sections, vec!["XNOVA7".to_string()]);
}

#[test]
fn sections_are_8_byte_aligned_in_fixture() {
    let bytes = build_synthetic_model(TINY_SEED);
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default()).expect("fixture model validates");
    for section in &inventory.sections {
        assert_eq!(section.offset & 7, 0, "section {:?} is not 8-aligned", section.name);
    }
    for tensor in &inventory.tensors {
        assert_eq!(tensor.offset & 7, 0, "tensor {:?} is not 8-aligned", tensor.name);
    }
    let tokenizer_bytes = build_synthetic_tokenizer(TINY_SEED);
    let inventory =
        TokenizerInventory::from_bytes(&tokenizer_bytes, &nova_models::nvt::ReaderConfig::default())
            .expect("fixture tokenizer validates");
    for section in &inventory.sections {
        assert_eq!(section.offset & 7, 0, "section {:?} is not 8-aligned", section.name);
    }
}

#[test]
fn synthetic_model_variants_build() {
    // Every variant builds; the corruption suite asserts which ones validate.
    for variant in [
        SyntheticModelVariant::Standard,
        SyntheticModelVariant::MissingArchDescriptor,
        SyntheticModelVariant::MissingMeta,
        SyntheticModelVariant::MissingTensors,
        SyntheticModelVariant::UnknownOptionalSection,
    ] {
        let bytes = build_synthetic_model_variant(TINY_SEED, variant);
        assert!(bytes.len() > 64);
    }
}

#[test]
fn fixture_payload_never_crosses_the_file() {
    // The fixture's declared footprint is bounded by the file itself.
    let bytes = build_synthetic_model(TINY_SEED);
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default()).expect("fixture model validates");
    let end = inventory
        .sections
        .iter()
        .map(|s| s.offset + s.size)
        .max()
        .expect("at least one section");
    assert_eq!(end, bytes.len() as u64);
    // And every section lies wholly inside the file.
    for section in &inventory.sections {
        assert!(section.offset + section.size <= bytes.len() as u64);
    }
}

#[test]
fn fixture_temp_files_are_removed() {
    // with_temp_file removes the file even if the check panics.
    let path = temp_path("self-check");
    with_temp_file("self-check", b"nova", |_| {});
    assert!(!path.exists());
}
