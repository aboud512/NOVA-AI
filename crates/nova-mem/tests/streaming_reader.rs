//! Integration tests for `nova-mem::streaming` (Phase B, unit B-2).
//!
//! These tests live in `tests/` (not `src/`) so they can use `std::fs::File`
//! without tripping the `nova-core` workspace boundary scan.

use nova_mem::streaming::{StreamingTensorReader, STREAM_CHUNK_SIZE};
use nova_ir::crc32c::crc32c;
use std::fs::File;
use std::path::PathBuf;

fn temp_file() -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "nova-mem-stream-{pid}-{id}.bin",
        pid = std::process::id(),
        id = id
    ));
    let _ = std::fs::remove_file(&path);
    path
}

fn write_file(path: &PathBuf, data: &[u8]) {
    std::fs::write(path, data).expect("write test fixture");
}

#[test]
fn full_payload_crc_matches() {
    let data: Vec<u8> = (0..100_000)
        .map(|i: i32| (i.wrapping_mul(7) as u8 ^ 0xA5u8) as u8)
        .collect();
    let expected = crc32c(&data);
    let path = temp_file();
    write_file(&path, &data);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 0, data.len() as u64, expected).unwrap();
    let mut total = 0usize;
    while let Some(chunk) = reader.next_chunk().unwrap() {
        total += chunk.len();
    }
    assert_eq!(total, data.len());
    reader.verify().unwrap();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn truncated_payload_is_refused() {
    let data: Vec<u8> = vec![0x11u8; 1_000];
    let expected = crc32c(&data);
    let path = temp_file();
    write_file(&path, &data);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 0, 2_000, expected).unwrap();
    let mut got = 0usize;
    loop {
        match reader.next_chunk() {
            Ok(Some(chunk)) => got += chunk.len(),
            Ok(None) => break,
            Err(_) => break,
        }
    }
    assert_eq!(got, 1_000);
    let err = reader.verify().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn corrupt_payload_is_refused() {
    let mut data: Vec<u8> = vec![0x22u8; 500];
    data[250] ^= 0xFF;
    let expected = crc32c(&data);
    data[250] ^= 0xFF;
    let path = temp_file();
    write_file(&path, &data);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 0, 500, expected).unwrap();
    while let Some(chunk) = reader.next_chunk().unwrap() {
        let _ = chunk.len();
    }
    let err = reader.verify().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn reads_respect_chunk_bound() {
    let data: Vec<u8> = vec![0u8; 10];
    let expected = crc32c(&data);
    let path = temp_file();
    write_file(&path, &data);
    let mut file = File::open(&path).expect("open fixture");
    let reader =
        StreamingTensorReader::new(&mut file, 0, 10, expected).unwrap();
    // Chunk size is an internal constant; verify via behaviour instead:
    // a small payload should be delivered in a single chunk.
    let mut chunks = 0usize;
    let mut total = 0usize;
    drop(reader);
    let mut file2 = File::open(&path).expect("open fixture");
    let mut reader2 =
        StreamingTensorReader::new(&mut file2, 0, 10, expected).unwrap();
    while let Some(chunk) = reader2.next_chunk().unwrap() {
        assert!(chunk.len() <= STREAM_CHUNK_SIZE);
        total += chunk.len();
        chunks += 1;
    }
    assert_eq!(chunks, 1);
    assert_eq!(total, 10);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn empty_payload_is_valid() {
    let expected = crc32c(&[]);
    let path = temp_file();
    write_file(&path, &[]);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 0, 0, expected).unwrap();
    assert_eq!(reader.next_chunk().unwrap(), None);
    reader.verify().unwrap();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn larger_than_chunk_reads_in_multiple_chunks() {
    let data: Vec<u8> = (0..(2 * STREAM_CHUNK_SIZE + 100))
        .map(|i| (i as u8).wrapping_add(1))
        .collect();
    let expected = crc32c(&data);
    let path = temp_file();
    write_file(&path, &data);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 0, data.len() as u64, expected).unwrap();
    let mut chunks = 0usize;
    let mut total = 0usize;
    while let Some(chunk) = reader.next_chunk().unwrap() {
        assert!(chunk.len() <= STREAM_CHUNK_SIZE);
        total += chunk.len();
        chunks += 1;
    }
    assert!(chunks > 1, "expected multiple chunks for large payload");
    assert_eq!(total, data.len());
    reader.verify().unwrap();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn read_from_midfile_works() {
    let prefix: Vec<u8> = vec![0x00u8; 1024];
    let payload: Vec<u8> = (0..500).map(|i| (i as u8).wrapping_add(1)).collect();
    let mut all = prefix.clone();
    all.extend_from_slice(&payload);
    let payload_crc = crc32c(&payload);
    let path = temp_file();
    write_file(&path, &all);
    let mut file = File::open(&path).expect("open fixture");
    let mut reader =
        StreamingTensorReader::new(&mut file, 1024, 500, payload_crc).unwrap();
    let mut total = 0usize;
    while let Some(chunk) = reader.next_chunk().unwrap() {
        total += chunk.len();
    }
    assert_eq!(total, 500);
    reader.verify().unwrap();
    let _ = std::fs::remove_file(&path);
}
