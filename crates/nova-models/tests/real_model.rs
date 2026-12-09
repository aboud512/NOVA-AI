//! The §4-shaped real fixture (P6-A1 — Addendum to Phase 6, 2026-11-14).
//!
//! Pins the `.nvm` container built by [`nova_models::fixture::build_real_model`]:
//! deterministic bytes, the architecture descriptor (id `2`, tied embeddings,
//! grouped-query attention shapes), the tensor inventory (names and shapes),
//! `parameter_count = 263_104`, and the deliberate refusals of the broken
//! variants.
//!
//! The weights are **random** (splitmix64 with seed 20260813, Gaussian,
//! `1/sqrt(fan_in)` scale). This artefact is a path sample: **not a model**,
//! **not a capability**, and **not the §4 implementation** (that work begins
//! at P6-A2). Nothing here is a benchmark claim. No binary fixture is
//! committed — every test works on in-memory bytes.
//!
//! # Where each refusal comes from
//!
//! The container reader (`nvm::ModelInventory::from_bytes`) validates
//! container structure only; it cannot know an architecture's mandatory
//! tensor names or shapes. The §4-small contract check is therefore
//! **test-local** ([`check_real_model_contract`] below) and reports:
//!
//! * a missing mandatory tensor ⇒ `NOVA8009` (the registered diagnostic for
//!   a missing section/mandatory part),
//! * a wrong tensor shape ⇒ `NOVA8007` (the registered diagnostic for an
//!   architecture the format path cannot accept as specified).
//!
//! The `ArchitectureIdUnknown` and `MissingArchDescriptor` variants are
//! rejected by the reader itself (`NOVA8007`), no contract check involved.
//! The `WrongTensorShape` variant is internally consistent (same element
//! volume, strides recomputed row-major, checksums resealed) and therefore
//! **passes** the reader — only the contract check refuses it. The tests pin
//! both facts.

mod common;

use common::section_payload_range;

use nova_models::fixture::{
    build_real_model, build_real_model_variant, build_synthetic_model, RealModelVariant,
    REAL_ARCHITECTURE_ID, REAL_TOOLCHAIN, TINY_SEED,
};
use nova_models::nvm::{ModelInventory, ReaderConfig as NvmReaderConfig};

/// The reference seed of the real fixture (identical value to `TINY_SEED`;
/// kept as a separate name because the real contract does not alias the
/// synthetic fixture's constant).
const REAL_SEED: u64 = 20260813;

/// Total number of tensors the §4-small architecture declares.
const REAL_TENSOR_COUNT: usize = 38;

/// Total parameter count, computed arithmetically:
/// embed 262×64 + final_norm 64
/// + 4 × (norm.attn 64 + norm.ffn 64 + q 64×64 + k 32×64 + v 32×64 + o 64×64
///        + gate 256×64 + up 256×64 + down 64×256)
/// = 16_768 + 64 + 4 × (128 + 12_288 + 49_152) = 263_104.
const REAL_PARAMETER_COUNT: u64 = 263_104;

/// FNV-1a (64-bit) of the synthetic fixture bytes, recorded at the P6-A1
/// addendum (2026-11-14) as a drift tripwire for `SYNTHETIC_*`. This is a
/// hash constant, not a binary artefact.
const SYNTHETIC_FINGERPRINT: u64 = 0x0864_28be_9ac6_6715;
/// Length of the synthetic fixture in bytes (drift tripwire, with [`SYNTHETIC_FINGERPRINT`]).
const SYNTHETIC_LEN: usize = 15_616;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The §4-small (architecture id 2) tensor contract: every mandatory name →
/// its exact shape, written as literals so the test pins the contract and
/// not the builder's constants.
fn real_model_contract() -> Vec<(String, Vec<u64>)> {
    let mut contract = vec![
        ("embed.weight".to_string(), vec![262, 64]),
        ("final_norm.weight".to_string(), vec![64]),
    ];
    for layer in 0..4u32 {
        contract.push((format!("layers.{layer}.norm.attn.weight"), vec![64]));
        contract.push((format!("layers.{layer}.norm.ffn.weight"), vec![64]));
        contract.push((format!("layers.{layer}.attn.q.weight"), vec![64, 64]));
        contract.push((format!("layers.{layer}.attn.k.weight"), vec![32, 64]));
        contract.push((format!("layers.{layer}.attn.v.weight"), vec![32, 64]));
        contract.push((format!("layers.{layer}.attn.o.weight"), vec![64, 64]));
        contract.push((format!("layers.{layer}.ffn.gate.weight"), vec![256, 64]));
        contract.push((format!("layers.{layer}.ffn.up.weight"), vec![256, 64]));
        contract.push((format!("layers.{layer}.ffn.down.weight"), vec![64, 256]));
    }
    contract
}

/// Test-local rejection from the §4-small contract check.
#[derive(Debug)]
struct ContractFailure {
    code: &'static str,
    message: String,
}

/// Validate a parsed inventory against the §4-small contract.
///
/// * a mandatory name absent from the directory ⇒ `NOVA8009`,
/// * a declared shape different from the contract's ⇒ `NOVA8007`.
fn check_real_model_contract(inventory: &ModelInventory) -> Result<(), ContractFailure> {
    for (name, shape) in real_model_contract() {
        match inventory.tensors.iter().find(|tensor| tensor.name == name) {
            None => {
                return Err(ContractFailure {
                    code: "NOVA8009",
                    message: format!("mandatory tensor {name:?} is absent from the directory"),
                });
            }
            Some(tensor) => {
                if tensor.shape != shape {
                    return Err(ContractFailure {
                        code: "NOVA8007",
                        message: format!(
                            "tensor {name:?} declares shape {:?}; the §4-small contract requires {shape:?}",
                            tensor.shape
                        ),
                    });
                }
            }
        }
    }
    Ok(())
}

#[test]
fn real_model_builds_deterministically() {
    let a = build_real_model(REAL_SEED);
    let b = build_real_model(REAL_SEED);
    assert_eq!(a, b, "same seed must produce byte-identical containers");
}

#[test]
fn real_model_header_and_arch_descriptor_match() {
    let bytes = build_real_model(REAL_SEED);
    let inventory =
        ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()).expect("a valid §4-shaped container");
    assert_eq!(inventory.architecture_id, REAL_ARCHITECTURE_ID);
    assert_eq!(inventory.architecture_id, 2);
    assert_eq!(inventory.quant_scheme_id, 0);
    assert!(inventory.embedded_weights);
    assert_eq!(inventory.tensor_count as usize, REAL_TENSOR_COUNT);
    assert_eq!(
        inventory.producer_toolchain,
        String::from_utf8(REAL_TOOLCHAIN.to_vec()).expect("the toolchain string is UTF-8")
    );
    let arch = &inventory.architecture;
    assert_eq!(arch.block_count, 4);
    assert_eq!(arch.head_count, 4);
    assert_eq!(arch.head_dim, 16);
    assert_eq!(arch.kv_head_count, 2);
    assert_eq!(arch.ffn_width, 256);
    assert_eq!(arch.norm_type, 1);
    assert_eq!(arch.position_type, 1);
    assert_eq!(arch.vocab_size, 262);
    assert_eq!(arch.tying_flags, 1);
    assert_eq!(arch.tying_flags & 1, 1, "tying_flags bit 0 must be set (tied embeddings)");
    assert_eq!(arch.quant_scheme_id, 0);
}

#[test]
fn real_model_tensor_names_and_shapes() {
    let bytes = build_real_model(REAL_SEED);
    let inventory =
        ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()).expect("a valid §4-shaped container");
    let expected = real_model_contract();
    assert_eq!(inventory.tensors.len(), expected.len());
    for (tensor, (name, shape)) in inventory.tensors.iter().zip(&expected) {
        assert_eq!(&tensor.name, name);
        assert_eq!(&tensor.shape, shape);
    }
    assert!(
        !inventory.tensors.iter().any(|tensor| tensor.name == "lm_head.weight"),
        "tied embeddings: the §4-small fixture declares no lm_head.weight"
    );
}

#[test]
fn real_model_sections_validate_via_inventory() {
    let bytes = build_real_model(REAL_SEED);
    let inventory =
        ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()).expect("a valid §4-shaped container");
    let names: Vec<&str> = inventory.sections.iter().map(|section| section.name.as_str()).collect();
    assert_eq!(names, ["META", "ARCH_DESC", "TENSORS", "WEIGHTS"]);
    assert!(inventory.skipped_optional_sections.is_empty());
}

#[test]
fn real_model_parameter_count_is_263_104() {
    let bytes = build_real_model(REAL_SEED);
    let inventory =
        ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()).expect("a valid §4-shaped container");
    assert_eq!(inventory.parameter_count, REAL_PARAMETER_COUNT);
    assert_eq!(REAL_PARAMETER_COUNT, 263_104);
    let volume_sum: u64 = inventory
        .tensors
        .iter()
        .map(|tensor| tensor.shape.iter().product::<u64>())
        .sum();
    assert_eq!(volume_sum, 263_104);
}

#[test]
fn build_synthetic_model_bytes_unchanged() {
    let bytes = build_synthetic_model(TINY_SEED);
    assert_eq!(bytes.len(), SYNTHETIC_LEN, "the synthetic fixture length drifted");
    assert_eq!(
        fnv1a64(&bytes),
        SYNTHETIC_FINGERPRINT,
        "the synthetic fixture bytes drifted (FNV-1a tripwire)"
    );
}

#[test]
fn missing_norm_attn_weight_refused_with_nova8009() {
    let bytes = build_real_model_variant(REAL_SEED, RealModelVariant::MissingTensor);
    let inventory = ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default())
        .expect("the missing-tensor container is internally consistent and passes the reader");
    assert_eq!(inventory.tensor_count as usize, REAL_TENSOR_COUNT - 1);
    assert!(!inventory.tensors.iter().any(|tensor| tensor.name == "layers.0.norm.attn.weight"));
    let failure = check_real_model_contract(&inventory)
        .expect_err("the §4-small contract must refuse the missing mandatory tensor");
    assert_eq!(failure.code, "NOVA8009", "unexpected contract failure: {}", failure.message);
}

#[test]
fn unknown_architecture_id_refused_with_nova8007() {
    let bytes = build_real_model_variant(REAL_SEED, RealModelVariant::ArchitectureIdUnknown);
    match ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()) {
        Ok(_) => panic!("an unsupported architecture id was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8007", "unexpected error: {error}"),
    }
}

#[test]
fn missing_architecture_descriptor_refused_with_nova8007() {
    let bytes = build_real_model_variant(REAL_SEED, RealModelVariant::MissingArchDescriptor);
    match ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default()) {
        Ok(_) => panic!("a container without ARCH_DESC was accepted"),
        Err(error) => assert_eq!(error.code, "NOVA8007", "unexpected error: {error}"),
    }
}

#[test]
fn wrong_tensor_shape_refused_with_nova8007() {
    let bytes = build_real_model_variant(REAL_SEED, RealModelVariant::WrongTensorShape);
    let inventory = ModelInventory::from_bytes(&bytes, &NvmReaderConfig::default())
        .expect("the same-volume shape swap passes the reader; only the contract can refuse it");
    let k = inventory
        .tensors
        .iter()
        .find(|tensor| tensor.name == "layers.0.attn.k.weight")
        .expect("the k projection is present");
    assert_eq!(k.shape, vec![64, 32], "the deliberate same-volume axis swap is pinned");
    let failure = check_real_model_contract(&inventory)
        .expect_err("the §4-small contract must refuse the swapped shape");
    assert_eq!(failure.code, "NOVA8007", "unexpected contract failure: {}", failure.message);
}

#[test]
fn tying_flags_bit0_is_set() {
    let bytes = build_real_model(REAL_SEED);
    let (offset, size) = section_payload_range(&bytes, "ARCH_DESC");
    assert_eq!(size, 40);
    let arch = &bytes[offset..offset + size];
    assert_eq!(&arch[28..32], &1u32.to_le_bytes(), "tying_flags must carry bit 0 (tied embeddings)");
    assert_eq!(&arch[32..34], &0u16.to_le_bytes(), "quant_scheme_id must be 0 (none)");
    assert_eq!(&arch[34..40], &[0u8; 6], "ARCH_DESC padding bytes must be zero-filled");
}
