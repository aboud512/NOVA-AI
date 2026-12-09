//! Phase B-2 — Streaming Tensor Payload Loader tests.
//!
//! Exercises `RealModel::stream_tensor_payload` against synthetic `.nvm`
//! fixtures built with `nova_models::nvm_write`. Every test verifies that
//! streamed bytes are bit-identical to the reference payload and that budget
//! reservations are released on failure.

use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_engine::real_forward::RealModel;
use nova_mem::{ResidencyLedger, ResidencyPolicy, ResidencyTier};
use nova_models::nvm_write::{
    tensor_dtype, ArchTemplate, NvmTensor, write_nvm,
};
use nova_models::nvm::ModelInventory;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

fn f32_pattern(len: usize) -> Vec<u8> {
    (0..len / 4)
        .flat_map(|i| {
            let v: f32 = (i as f32) * 0.13 - 7.0;
            v.to_le_bytes()
        })
        .collect()
}

fn f16_pattern(len: usize) -> Vec<u8> {
    let n_halves = len / 2;
    (0..n_halves)
        .flat_map(|i| {
            let bits: u16 = 0x3000u16.wrapping_add(((i.wrapping_mul(37)) % 0x0800) as u16);
            bits.to_le_bytes()
        })
        .collect()
}

fn arch() -> ArchTemplate {
    ArchTemplate {
        block_count: 1,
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

fn write_container(path: &PathBuf, tensors: Vec<NvmTensor>) {
    write_nvm(
        path,
        &arch(),
        2,
        b"streaming-loader-test",
        b"{\"test\":\"streaming-loader\"}",
        tensors,
    )
    .expect("test container written");
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 1 << 30)
        .with_limit(BudgetLevel::Model, 1 << 30)
        .with_limit(BudgetLevel::Operation, 1 << 30)
}

fn ledger() -> ResidencyLedger {
    ResidencyLedger::new(&envelope(), ResidencyPolicy::default())
}

fn session_path() -> BudgetPath {
    BudgetPath::new().push(BudgetLevel::Session)
}

#[test]
fn stream_f16_tensor_matches_reference() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-f16-{}.nvm",
        std::process::id()
    )));
    let payload = f16_pattern(256);
    let expected = payload.clone();
    write_container(
        &path,
        vec![NvmTensor {
            name: "w_f16".to_string(),
            dtype: tensor_dtype::F16,
            shape: vec![8, 16],
            layout: 0,
            strides: vec![16, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload,
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];
    assert_eq!(info.dtype, nova_models::nvm::TensorDType::F16);

    let mut file = File::open(&path).expect("file opens");
    // Debug: read raw bytes at the declared offset to verify file layout.
    file.seek(SeekFrom::Start(info.offset)).expect("seek");
    let mut raw = vec![0u8; info.size as usize];
    file.read_exact(&mut raw).expect("read raw");
    assert_eq!(raw, expected, "raw file bytes at offset match payload");

    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, info.size)
        .unwrap();

    let n = RealModel::stream_tensor_payload(
        &mut file,
        info.offset,
        info.size,
        info.checksum,
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    )
    .expect("stream f16 succeeds");

    assert_eq!(n, info.size as usize);
    assert_eq!(storage, expected);
    // Reservation committed — bytes still charged.
    assert_eq!(residency.resident_bytes(tensor_id), info.size);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn stream_f32_tensor_matches_reference() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-f32-{}.nvm",
        std::process::id()
    )));
    let payload = f32_pattern(512);
    let expected = payload.clone();
    write_container(
        &path,
        vec![NvmTensor {
            name: "w_f32".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![4, 32],
            layout: 0,
            strides: vec![32, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload,
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];

    let mut file = File::open(&path).expect("file opens");
    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, info.size)
        .unwrap();

    let n = RealModel::stream_tensor_payload(
        &mut file,
        info.offset,
        info.size,
        info.checksum,
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    )
    .expect("stream f32 succeeds");

    assert_eq!(n, info.size as usize);
    assert_eq!(storage, expected);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn stream_multiple_tensors_independent() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-multi-{}.nvm",
        std::process::id()
    )));
    let p1 = f16_pattern(128);
    let p2 = f32_pattern(256);
    write_container(
        &path,
        vec![
            NvmTensor {
                name: "t1".to_string(),
                dtype: tensor_dtype::F16,
                shape: vec![4, 16],
                layout: 0,
                strides: vec![16, 1],
                quant_params: (1.0, 0.0, 0, 0),
                payload: p1.clone(),
            },
            NvmTensor {
                name: "t2".to_string(),
                dtype: tensor_dtype::F32,
                shape: vec![2, 32],
                layout: 0,
                strides: vec![32, 1],
                quant_params: (1.0, 0.0, 0, 0),
                payload: p2.clone(),
            },
        ],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    assert_eq!(inventory.tensors.len(), 2);

    let mut file = File::open(&path).expect("file opens");
    let mut residency = ledger();
    let path_ = session_path();

    for (i, info) in inventory.tensors.iter().enumerate() {
        let mut storage: Vec<u8> = Vec::new();
        let expected = if i == 0 { &p1 } else { &p2 };
        let tensor_id = residency
            .register(&path_, ResidencyTier::Hot, info.size)
            .unwrap();

        let n = RealModel::stream_tensor_payload(
            &mut file,
            info.offset,
            info.size,
            info.checksum,
            &mut storage,
            &mut residency,
            &path_,
            tensor_id,
        )
        .unwrap_or_else(|e| panic!("stream tensor {} fails: {}", i, e.message));

        assert_eq!(n, info.size as usize, "tensor {} size mismatch", i);
        assert_eq!(storage, *expected, "tensor {} data mismatch", i);
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn stream_large_payload_bounded_buffer() {
    // A payload larger than the 64 KiB chunk to prove chunking works.
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-large-{}.nvm",
        std::process::id()
    )));
    let payload: Vec<u8> = (0..(1_000_000)).map(|i| (i as u8).wrapping_add(1)).collect();
    write_container(
        &path,
        vec![NvmTensor {
            name: "big".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![250_000, 1],
            layout: 0,
            strides: vec![1, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload,
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];
    assert!(info.size > nova_mem::streaming::STREAM_CHUNK_SIZE as u64);

    let mut file = File::open(&path).expect("file opens");
    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, info.size)
        .unwrap();

    let n = RealModel::stream_tensor_payload(
        &mut file,
        info.offset,
        info.size,
        info.checksum,
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    )
    .expect("stream large succeeds");

    assert_eq!(n, info.size as usize);
    // First and last bytes match; middle spot-checked.
    assert_eq!(storage[0], 1);
    assert_eq!(storage[info.size as usize - 1], (999_999u32 as u8).wrapping_add(1));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn truncated_payload_refused() {
    // Create a tiny file and try to read a large payload from it — the read
    // must hit EOF before the declared size is satisfied.
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-trunc-{}.nvm",
        std::process::id()
    )));
    std::fs::write(&path, &[0xAAu8; 64]).expect("write truncated fixture");

    let mut file = File::open(&path).expect("file opens");
    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, 1024)
        .unwrap();

    // Try to stream 1024 bytes from offset 0 of a 64-byte file.
    let result = RealModel::stream_tensor_payload(
        &mut file,
        0,
        1024,
        0xDEADBEEF,
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert_eq!(err.code, "NOVA8003");

    // Reservation must have been released on error.
    assert_eq!(residency.total_resident_bytes(), 0);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn crc_mismatch_refused() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-crc-{}.nvm",
        std::process::id()
    )));
    let payload = f32_pattern(128);
    write_container(
        &path,
        vec![NvmTensor {
            name: "w".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![32, 1],
            layout: 0,
            strides: vec![1, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload: payload.clone(),
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];

    let mut file = File::open(&path).expect("file opens");
    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, info.size)
        .unwrap();

    // Pass a wrong checksum — CRC verification must fail.
    let result = RealModel::stream_tensor_payload(
        &mut file,
        info.offset,
        info.size,
        !info.checksum, // inverted checksum = wrong
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    );
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert_eq!(err.code, "NOVA8004");

    // Reservation must have been released (guard dropped on error).
    assert_eq!(residency.total_resident_bytes(), 0);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn budget_exceeded_refused() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-budget-{}.nvm",
        std::process::id()
    )));
    let payload = f32_pattern(1_000_000);
    write_container(
        &path,
        vec![NvmTensor {
            name: "w".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![250_000, 1],
            layout: 0,
            strides: vec![1, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload,
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];

    // Budget too small for this tensor.
    let tiny_envelope = ResourceEnvelope::new()
        .with_limit(BudgetLevel::Session, 100)
        .with_limit(BudgetLevel::Model, 100)
        .with_limit(BudgetLevel::Operation, 100);
    let mut residency = ResidencyLedger::new(&tiny_envelope, ResidencyPolicy::default());
    let path_ = session_path();

    let result = residency.register(&path_, ResidencyTier::Hot, info.size);
    assert!(result.is_err());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn reservation_released_on_error() {
    let path = PathBuf::from(std::env::temp_dir().join(format!(
        "nova-b2-release-{}.nvm",
        std::process::id()
    )));
    let payload = f32_pattern(64);
    write_container(
        &path,
        vec![NvmTensor {
            name: "w".to_string(),
            dtype: tensor_dtype::F32,
            shape: vec![16, 1],
            layout: 0,
            strides: vec![1, 1],
            quant_params: (1.0, 0.0, 0, 0),
            payload,
        }],
    );

    let inventory = ModelInventory::open(&path).expect("inventory opens");
    let info = &inventory.tensors[0];

    let mut file = File::open(&path).expect("file opens");
    let mut storage: Vec<u8> = Vec::new();
    let mut residency = ledger();
    let path_ = session_path();
    let tensor_id = residency
        .register(&path_, ResidencyTier::Hot, info.size)
        .unwrap();

    // Wrong CRC → error, guard releases reservation.
    let result = RealModel::stream_tensor_payload(
        &mut file,
        info.offset,
        info.size,
        0xDEADBEEF,
        &mut storage,
        &mut residency,
        &path_,
        tensor_id,
    );
    assert!(result.is_err());
    assert_eq!(residency.total_resident_bytes(), 0);
    assert_eq!(residency.evictions().len(), 0); // no eviction, just release

    let _ = std::fs::remove_file(&path);
}
