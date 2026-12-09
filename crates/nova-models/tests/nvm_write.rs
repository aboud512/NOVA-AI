//! Tests for the `.nvm` writer (`nvm_write`): small synthetic containers
//! written to temporary directories and re-read by the canonical in-tree
//! reader. No production model bytes are used here.

mod common;

use common::temp_path;
use nova_models::nvm::{ModelInventory, ReaderConfig};
use nova_models::nvm_write::{
    row_major_strides, write_nvm, ArchTemplate, NvmTensor, ARCHITECTURE_QWEN2P5_1_5B,
};
use nova_models::TensorDType;

fn tiny_template() -> ArchTemplate {
    ArchTemplate {
        block_count: 1,
        head_count: 1,
        head_dim: 2,
        kv_head_count: 1,
        ffn_width: 4,
        norm_type: 1,
        position_type: 1,
        vocab_size: 4,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn tiny_tensors() -> Vec<NvmTensor> {
    let make = |name: &str, shape: Vec<u64>, payload: Vec<u8>| NvmTensor {
        name: name.to_string(),
        dtype: 1, // f32
        shape: shape.clone(),
        layout: 0,
        strides: row_major_strides(&shape),
        quant_params: (1.0, 0.0, 0, 0),
        payload,
    };
    vec![
        make("embed.weight", vec![4, 2], vec![0u8; 32]),
        make("final_norm.weight", vec![2], vec![1u8; 8]),
        make("layers.0.attn.q.weight", vec![2, 2], vec![2u8; 16]),
    ]
}

#[test]
fn written_container_passes_the_canonical_reader() {
    let tag = "writer-roundtrip";
    let path = temp_path(tag);
    let tensors = tiny_tensors();
    let payloads: Vec<Vec<u8>> = tensors.iter().map(|t| t.payload.clone()).collect();
    write_nvm(
        &path,
        &tiny_template(),
        ARCHITECTURE_QWEN2P5_1_5B,
        b"nova-models test writer",
        br#"{"tool":"test"}"#,
        tensors,
    )
    .expect("the writer emits a container the reader accepts");
    let inventory = ModelInventory::open(&path).expect("the canonical reader accepts the written container");
    assert_eq!(inventory.architecture_id, ARCHITECTURE_QWEN2P5_1_5B);
    assert_eq!(inventory.tensor_count, 3);
    assert_eq!(inventory.parameter_count, 4 * 2 + 2 + 2 * 2);
    assert_eq!(inventory.format_major, 1);
    assert_eq!(inventory.architecture.block_count, 1);
    assert_eq!(inventory.architecture.ffn_width, 4);
    assert_eq!(inventory.architecture.vocab_size, 4);
    let names: Vec<&str> = inventory.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["embed.weight", "final_norm.weight", "layers.0.attn.q.weight"]);
    let bytes = std::fs::read(&path).expect("the container is readable");
    let _ = std::fs::remove_file(&path);
    for (index, tensor) in inventory.tensors.iter().enumerate() {
        let start = tensor.offset as usize;
        let end = start + tensor.size as usize;
        assert_eq!(&bytes[start..end], payloads[index].as_slice(), "payload {} must round-trip verbatim", tensor.name);
    }
}

#[test]
fn row_major_strides_are_exact() {
    assert_eq!(row_major_strides(&[6]), vec![1]);
    assert_eq!(row_major_strides(&[3, 4]), vec![4, 1]);
    assert_eq!(row_major_strides(&[2, 3, 4]), vec![12, 4, 1]);
}

#[test]
fn written_container_detects_bit_flips_in_weights() {
    let tag = "writer-bit-flip";
    let path = temp_path(tag);
    let tensors = tiny_tensors();
    write_nvm(
        &path,
        &tiny_template(),
        ARCHITECTURE_QWEN2P5_1_5B,
        b"nova-models test writer",
        br#"{"tool":"test"}"#,
        tensors,
    )
    .expect("the writer emits a container");
    let mut bytes = std::fs::read(&path).expect("the container is readable");
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default()).expect("accepted");
    let flip_at = inventory.tensors[0].offset as usize;
    bytes[flip_at] ^= 0x01;
    let inventory = ModelInventory::from_bytes(&bytes, &ReaderConfig::default());
    let _ = std::fs::remove_file(&path);
    assert!(inventory.is_err(), "a corrupted payload must fail the reader's CRC verification");
}

#[test]
fn tensor_name_over_32_bytes_is_refused() {
    let tag = "writer-name-too-long";
    let path = temp_path(tag);
    let mut tensors = tiny_tensors();
    tensors[0].name = "this-name-is-definitely-longer-than-thirty-two-bytes".to_string();
    let result = write_nvm(
        &path,
        &tiny_template(),
        ARCHITECTURE_QWEN2P5_1_5B,
        b"nova-models test writer",
        br#"{"tool":"test"}"#,
        tensors,
    );
    let _ = std::fs::remove_file(&path);
    assert!(result.is_err(), "a >32-byte tensor name must be refused by the writer");
}

#[test]
fn round_trip_matches_f16_and_f32_dtypes() {
    let tag = "writer-f16";
    let path = temp_path(tag);
    let mut tensors = tiny_tensors();
    // Overwrite the payload dtype of one tensor with f16 and keep the payload consistent.
    tensors[0].dtype = 2;
    tensors[0].payload = (0..4 * 2 * 2).map(|i| (i as u8).wrapping_mul(7)).collect();
    write_nvm(
        &path,
        &tiny_template(),
        ARCHITECTURE_QWEN2P5_1_5B,
        b"nova-models test writer",
        br#"{"tool":"test"}"#,
        tensors,
    )
    .expect("the writer emits a container");
    let inventory = ModelInventory::open(&path).expect("accepted");
    let _ = std::fs::remove_file(&path);
    assert_eq!(inventory.tensors[0].dtype, TensorDType::F16);
    assert_eq!(inventory.tensors[1].dtype, TensorDType::F32);
}
