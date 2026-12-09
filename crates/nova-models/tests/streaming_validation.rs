//! Streaming validation acceptance parity with the in-memory reader.

use std::fs;
use std::path::PathBuf;

use nova_models::nvm_write::{row_major_strides, tensor_dtype, write_nvm, ArchTemplate, NvmTensor};
use nova_models::{ModelInventory, NvmReaderConfig};

fn path(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("nova-streaming-{}-{tag}.nvm", std::process::id()));
    p
}

fn template() -> ArchTemplate {
    ArchTemplate {
        block_count: 2,
        head_count: 2,
        head_dim: 4,
        kv_head_count: 1,
        ffn_width: 8,
        norm_type: 1,
        position_type: 1,
        vocab_size: 16,
        tying_flags: 1,
        quant_scheme_id: 0,
    }
}

fn tensors() -> Vec<NvmTensor> {
    let make = |name: &str, shape: Vec<u64>, payload: Vec<u8>| NvmTensor {
        name: name.to_string(),
        dtype: tensor_dtype::F32,
        shape: shape.clone(),
        layout: 0,
        strides: row_major_strides(&shape),
        quant_params: (1.0, 0.0, 0, 0),
        payload,
    };
    vec![
        make("embed.weight", vec![16, 8], vec![0u8; 512]),
        make("final_norm.weight", vec![8], vec![1u8; 32]),
        make("layers.0.attn.q.weight", vec![8, 8], vec![2u8; 256]),
        make("layers.0.norm.attn.weight", vec![8], vec![3u8; 32]),
    ]
}

#[test]
fn streaming_reader_accepts_the_same_inventory() {
    let target = path("ok");
    write_nvm(&target, &template(), 2, b"streaming test", br#"{"tool":"test"}"#, tensors())
        .expect("fixture writes");
    let cfg = NvmReaderConfig::default();
    let bytes = fs::read(&target).expect("fixture reads");
    let in_memory = ModelInventory::from_bytes(&bytes, &cfg).expect("in-memory reader accepts");
    let streaming = ModelInventory::validate_streaming(&target, &cfg).expect("streaming reader accepts");

    assert_eq!(in_memory.architecture_id, streaming.architecture_id);
    assert_eq!(in_memory.parameter_count, streaming.parameter_count);
    assert_eq!(in_memory.tensor_count, streaming.tensor_count);
    assert_eq!(in_memory.producer_toolchain, streaming.producer_toolchain);
    assert_eq!(in_memory.weights_fnv, streaming.weights_fnv);
    assert_eq!(in_memory.tensors.len(), streaming.tensors.len());
    for (a, b) in in_memory.tensors.iter().zip(streaming.tensors.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.offset, b.offset);
        assert_eq!(a.size, b.size);
        assert_eq!(a.checksum, b.checksum);
    }
    let _ = fs::remove_file(&target);
}

#[test]
fn streaming_reader_refuses_corruption_with_the_same_code() {
    let target = path("corrupt");
    write_nvm(&target, &template(), 2, b"streaming test", br#"{"tool":"test"}"#, tensors())
        .expect("fixture writes");
    let mut bytes = fs::read(&target).expect("fixture reads");
    let len = bytes.len();
    bytes[len / 2] ^= 0xff; // flip a payload byte
    fs::write(&target, &bytes).expect("corruption writes");

    let cfg = NvmReaderConfig::default();
    let in_memory = ModelInventory::from_bytes(&bytes, &cfg).unwrap_err();
    let streaming = ModelInventory::validate_streaming(&target, &cfg).unwrap_err();
    assert_eq!(in_memory.code, "NOVA8004", "{in_memory:?}");
    assert_eq!(streaming.code, "NOVA8004", "{streaming:?}");
    let _ = fs::remove_file(&target);
}
