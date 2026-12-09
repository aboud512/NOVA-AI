//! P7-W4 test suite — the `.nvc` checkpoint container and the
//! bitwise resume-equivalence proof (Phase 7, unit P7-W4).
//!
//! Containers are built in temp directories; nothing is committed.
//! Every number printed by the training path is a local observation on
//! this host and is never published. The corpus is the committed fixture
//! `docs/fixtures/tiny_corpus_latin.txt`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

use nova_ir::crc32c::crc32c;
use nova_models::fixture::{TINY_SEED, build_synthetic_tokenizer};
use nova_training::backward::ParamsGrad;
use nova_training::{
    CheckpointInput, TrainConfig, load_checkpoint, load_encoded_corpus, load_params, resume_training,
    save_checkpoint, train, train_resumed,
};

const REAL_SEED: u64 = 20260813;
const PARAMETER_COUNT: u64 = 263_104;
const TENSOR_COUNT: u32 = 38;

fn corpus_bytes() -> Vec<u8> {
    fs::read(corpus_path()).expect("the corpus fixture is committed")
}

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("fixtures")
        .join("tiny_corpus_latin.txt")
}

fn tokenizer_path() -> PathBuf {
    // Unique per call — tests run in parallel threads of one process.
    let path = std::env::temp_dir().join(format!(
        "nova-checkpoint-test-{}-{}-tok.nvt",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, build_synthetic_tokenizer(TINY_SEED)).expect("temp tokenizer writes");
    path
}

fn load_ids() -> Vec<u32> {
    let tok = tokenizer_path();
    let ids = load_encoded_corpus(&corpus_path(), &tok).expect("the corpus encodes");
    let _ = fs::remove_file(&tok);
    ids
}

fn config(steps: usize) -> TrainConfig {
    TrainConfig {
        lr: 3e-3,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        steps,
        context: 16,
        advance: 16,
    }
}

fn temp_path(tag: &str) -> PathBuf {
    // Unique per call — tests run in parallel threads of one process.
    std::env::temp_dir().join(format!(
        "nova-checkpoint-test-{}-{}-{tag}.nvc",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

/// All parameters of the §4-shaped model, flattened in checkpoint order.
fn flatten_params(params: &nova_training::TrainParams) -> Vec<f32> {
    let mut out = Vec::with_capacity(PARAMETER_COUNT as usize);
    out.extend_from_slice(&params.embed);
    out.extend_from_slice(&params.final_norm);
    for layer in 0..4 {
        out.extend_from_slice(&params.norm_attn[layer]);
        out.extend_from_slice(&params.norm_ffn[layer]);
        out.extend_from_slice(&params.q[layer]);
        out.extend_from_slice(&params.k[layer]);
        out.extend_from_slice(&params.v[layer]);
        out.extend_from_slice(&params.o[layer]);
        out.extend_from_slice(&params.gate[layer]);
        out.extend_from_slice(&params.up[layer]);
        out.extend_from_slice(&params.down[layer]);
    }
    out
}

fn flatten_grad(grad: &ParamsGrad) -> Vec<f32> {
    let mut out = Vec::with_capacity(PARAMETER_COUNT as usize);
    out.extend_from_slice(&grad.embed);
    out.extend_from_slice(&grad.final_norm);
    for layer in 0..4 {
        out.extend_from_slice(&grad.norm_attn[layer]);
        out.extend_from_slice(&grad.norm_ffn[layer]);
        out.extend_from_slice(&grad.q[layer]);
        out.extend_from_slice(&grad.k[layer]);
        out.extend_from_slice(&grad.v[layer]);
        out.extend_from_slice(&grad.o[layer]);
        out.extend_from_slice(&grad.gate[layer]);
        out.extend_from_slice(&grad.up[layer]);
        out.extend_from_slice(&grad.down[layer]);
    }
    out
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn run_params_and_state(ids: &[u32], steps: usize) -> (nova_training::TrainParams, ParamsGrad, ParamsGrad, nova_training::TrainReport) {
    let mut params = load_params(REAL_SEED).expect("fixture loads");
    let mut m = ParamsGrad::zeros();
    let mut v = ParamsGrad::zeros();
    let report = train_resumed(&mut params, ids, &config(steps), &mut m, &mut v, 0).expect("the run completes");
    (params, m, v, report)
}

fn save(path: &PathBuf, params: &nova_training::TrainParams, m: &ParamsGrad, v: &ParamsGrad, step: u64) {
    save_checkpoint(
        path,
        &CheckpointInput {
            params,
            m,
            v,
            step,
            rng_seed: REAL_SEED,
            rng_stream_offset: 0,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            corpus: &corpus_bytes(),
        },
    )
    .expect("the checkpoint saves");
}

/// Locate one section's (offset, size) by walking the section table.
/// Layout (documented in checkpoint.rs): header 82 bytes up to the
/// table offset at bytes 70..78; `section_count` at bytes 78..82;
/// 40-byte entries: name[16] | offset u64 | size u64 | checksum u32 | flags u32.
fn find_section(file: &[u8], want: &str) -> (u64, u64) {
    let table_offset = u64::from_le_bytes(file[70..78].try_into().expect("8 LE bytes"));
    let section_count = u32::from_le_bytes(file[78..82].try_into().expect("4 LE bytes"));
    for index in 0..section_count as usize {
        let at = table_offset as usize + index * 40;
        let name = &file[at..at + 16];
        let end = name.iter().position(|&b| b == 0).unwrap_or(16);
        if &name[..end] == want.as_bytes() {
            let offset = u64::from_le_bytes(file[at + 16..at + 24].try_into().expect("8 LE bytes"));
            let size = u64::from_le_bytes(file[at + 24..at + 32].try_into().expect("8 LE bytes"));
            return (offset, size);
        }
    }
    panic!("section {want} is absent");
}

/// The header checksum sits at `20 + 24 + 38 = 82` (see checkpoint.rs).
const HEADER_CHECKSUM_OFFSET: usize = 82;
const ARCHITECTURE_ID_OFFSET: usize = 44;

fn patch_architecture_id_and_reseal(file: &mut Vec<u8>, id: u32) {
    file[ARCHITECTURE_ID_OFFSET..ARCHITECTURE_ID_OFFSET + 4].copy_from_slice(&id.to_le_bytes());
    let resealed = crc32c(&file[..HEADER_CHECKSUM_OFFSET]);
    file[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 4].copy_from_slice(&resealed.to_le_bytes());
}

#[test]
fn checkpoint_roundtrip_preserves_tensors_and_optimizer() {
    let ids = load_ids();
    let (params, m, v, report) = run_params_and_state(&ids, 100);
    assert_eq!(report.losses.len(), 100);

    let path = temp_path("roundtrip");
    save(&path, &params, &m, &v, 100);

    let checkpoint = load_checkpoint(&path).expect("the saved checkpoint loads");
    let _ = fs::remove_file(&path);

    assert_eq!(checkpoint.step, 100);
    assert_eq!(checkpoint.rng_seed, REAL_SEED);
    assert_eq!(checkpoint.rng_stream_offset, 0);
    assert_eq!(checkpoint.data_shard, 0);
    assert_eq!(checkpoint.sample, 100);
    assert_eq!(checkpoint.optimiser_kind, 1);
    assert_eq!(checkpoint.beta1, 0.9);
    assert_eq!(checkpoint.beta2, 0.95);
    assert_eq!(checkpoint.eps, 1e-8);
    assert_eq!(checkpoint.parameter_count, PARAMETER_COUNT);
    assert_eq!(checkpoint.tensor_count, TENSOR_COUNT);
    assert_eq!(checkpoint.corpus_fnv1a, nova_training::checkpoint::fnv1a64(&corpus_bytes()));

    assert!(
        bits_eq(&flatten_params(&params), &flatten_params(&checkpoint.params)),
        "parameters must round-trip bit for bit"
    );
    assert!(
        bits_eq(&flatten_grad(&m), &flatten_grad(&checkpoint.m)),
        "Adam m must round-trip bit for bit"
    );
    assert!(
        bits_eq(&flatten_grad(&v), &flatten_grad(&checkpoint.v)),
        "Adam v must round-trip bit for bit"
    );
}

#[test]
fn resume_matches_uninterrupted_bitwise() {
    let ids = load_ids();

    // Continuous reference: one uninterrupted 200-step run.
    let mut reference = load_params(REAL_SEED).expect("fixture loads");
    let continuous = train(&mut reference, &ids, &config(200)).expect("the 200-step run completes");

    // Split run: 100 steps, save, load, 100 more.
    let (first, m, v, first_report) = run_params_and_state(&ids, 100);
    assert_eq!(first_report.losses.len(), 100);
    // Sanity: the first half of the split run must match the continuous run.
    assert!(
        bits_eq(&continuous.losses[..100], &first_report.losses),
        "the split run's first 100 steps must equal the continuous run bit for bit"
    );

    let path = temp_path("resume");
    save(&path, &first, &m, &v, 100);
    let mut checkpoint = load_checkpoint(&path).expect("the saved checkpoint loads");

    let cfg = config(100);
    let resumed_report = train_resumed(
        &mut checkpoint.params,
        &ids,
        &cfg,
        &mut checkpoint.m,
        &mut checkpoint.v,
        checkpoint.step,
    )
    .expect("the resumed run completes");
    let _ = fs::remove_file(&path);

    assert_eq!(resumed_report.losses.len(), 100);
    assert!(
        bits_eq(&continuous.losses[100..], &resumed_report.losses),
        "the resumed run's losses must match the continuous run's steps 100..200 bit for bit"
    );
    assert!(
        bits_eq(&flatten_params(&reference), &flatten_params(&checkpoint.params)),
        "the resumed parameters must match the uninterrupted trajectory bit for bit"
    );

    // The resumed optimiser state is also the reference's.
    let mut reference_m = ParamsGrad::zeros();
    let mut reference_v = ParamsGrad::zeros();
    let mut reference_params = load_params(REAL_SEED).expect("fixture loads");
    let _ = train_resumed(&mut reference_params, &ids, &config(200), &mut reference_m, &mut reference_v, 0)
        .expect("the 200-step run completes");
    assert!(bits_eq(&flatten_grad(&reference_m), &flatten_grad(&checkpoint.m)));
    assert!(bits_eq(&flatten_grad(&reference_v), &flatten_grad(&checkpoint.v)));
}

#[test]
fn corrupt_checkpoint_refuses_with_nova8004() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 20);

    let path = temp_path("corrupt");
    save(&path, &params, &m, &v, 20);

    let mut bytes = fs::read(&path).expect("the checkpoint is on disk");
    // Flip one byte inside the OPTIMISER section payload — the section
    // CRC32C is the failing gate.
    let (offset, _size) = find_section(&bytes, "OPTIMISER");
    bytes[offset as usize + 10] ^= 0x01;
    fs::write(&path, &bytes).expect("the tampered checkpoint writes");

    let error = load_checkpoint(&path).expect_err("a tampered OPTIMISER section must be refused");
    let _ = fs::remove_file(&path);
    assert_eq!(error.code, "NOVA8004");
}

#[test]
fn incomplete_checkpoint_refused() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 20);

    let path = temp_path("incomplete");
    save(&path, &params, &m, &v, 20);

    // Simulate an interrupted write whose table lost the COMPLETION entry:
    // zero the COMPLETION table entry's name (16 bytes) in place — no CRCs
    // to recompute; the COMPLETION section is absent from the reader's view.
    let mut bytes = fs::read(&path).expect("the checkpoint is on disk");
    let table_offset = u64::from_le_bytes(bytes[70..78].try_into().expect("8 LE bytes"));
    let section_count = u32::from_le_bytes(bytes[78..82].try_into().expect("4 LE bytes"));
    let mut zeroed = false;
    for index in 0..section_count as usize {
        let at = table_offset as usize + index * 40;
        if &bytes[at..at + 16] == b"COMPLETION\0\0\0\0\0\0" {
            for byte in &mut bytes[at..at + 16] {
                *byte = 0;
            }
            zeroed = true;
        }
    }
    assert!(zeroed, "the COMPLETION table entry must exist in a complete checkpoint");
    fs::write(&path, &bytes).expect("the tampered checkpoint writes");

    let error = load_checkpoint(&path).expect_err("a checkpoint without COMPLETION must be refused");
    assert_eq!(error.code, "NOVA8009", "missing COMPLETION is the incomplete-checkpoint signature (§6 atomicity rule)");

    // A truncated file is refused as well (the first section beyond the file end is REPORTED — §8.3).
    let truncated = temp_path("incomplete-truncated");
    let full = fs::read(&path).expect("the tampered checkpoint is on disk");
    fs::write(&truncated, &full[..full.len() - 16]).expect("the truncated checkpoint writes");
    let truncated_error = load_checkpoint(&truncated).expect_err("a truncated checkpoint must be refused");
    let _ = fs::remove_file(&truncated);
    let _ = fs::remove_file(&path);
    assert_eq!(truncated_error.code, "NOVA8003", "a truncated checkpoint reports the first section beyond the file end (recorded: {:?})", truncated_error.code);
}

#[test]
fn wrong_architecture_id_refused_with_nova8007() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 20);

    let path = temp_path("wrong-arch");
    save(&path, &params, &m, &v, 20);

    let mut bytes = fs::read(&path).expect("the checkpoint is on disk");
    patch_architecture_id_and_reseal(&mut bytes, 1); // id 1 = synthetic tiny — not this path
    fs::write(&path, &bytes).expect("the tampered checkpoint writes");

    let error = load_checkpoint(&path).expect_err("a checkpoint with architecture id 1 must be refused");
    let _ = fs::remove_file(&path);
    assert_eq!(error.code, "NOVA8007");
}

#[test]
fn checkpoint_file_size_matches_inventory() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 20);

    let path = temp_path("size");
    save(&path, &params, &m, &v, 20);

    let metadata = fs::metadata(&path).expect("the checkpoint is on disk");
    let checkpoint = load_checkpoint(&path).expect("the saved checkpoint loads");
    let _ = fs::remove_file(&path);

    assert_eq!(
        metadata.len(),
        checkpoint.declared_footprint,
        "the file size must equal the declared footprint (header + table + sections)"
    );
    assert_eq!(checkpoint.parameter_count, PARAMETER_COUNT);
    assert_eq!(checkpoint.tensor_count, TENSOR_COUNT);
    assert_eq!(checkpoint.step, 20);
}

#[test]
fn atomicity_temp_file_is_cleaned_on_failure() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 10);

    // Case 1: the destination's parent does not exist — the temp write fails,
    // nothing is created anywhere.
    let missing_parent = std::env::temp_dir().join(format!("nova-checkpoint-test-{}-no-such-dir-xyz", std::process::id()));
    let target = missing_parent.join("checkpoint.nvc");
    let result = save_checkpoint(
        &target,
        &CheckpointInput {
            params: &params,
            m: &m,
            v: &v,
            step: 10,
            rng_seed: REAL_SEED,
            rng_stream_offset: 0,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            corpus: &corpus_bytes(),
        },
    );
    assert!(result.is_err(), "saving into a missing directory must fail");
    assert!(!target.exists(), "the final name must never appear when the write fails");

    // Case 2: the final path is a directory — the rename fails; the temp file
    // must be cleaned (the temp name is gone, the directory is untouched).
    let dir_path = temp_path("atomicity-dir");
    fs::create_dir_all(&dir_path).expect("the pre-created directory works");
    let entries_before = fs::read_dir(&dir_path).expect("the directory reads").count();
    let result = save_checkpoint(
        &dir_path,
        &CheckpointInput {
            params: &params,
            m: &m,
            v: &v,
            step: 10,
            rng_seed: REAL_SEED,
            rng_stream_offset: 0,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            corpus: &corpus_bytes(),
        },
    );
    assert!(result.is_err(), "renaming the temp file over a directory must fail");
    let entries_after = fs::read_dir(&dir_path).expect("the directory reads").count();
    assert_eq!(
        entries_before, entries_after,
        "the temp file must be cleaned on failure — the directory holds exactly what it held before"
    );
    let _ = fs::remove_dir_all(&dir_path);
}

#[test]
fn resume_refuses_architecture_mismatch() {
    let ids = load_ids();
    let (params, m, v, _) = run_params_and_state(&ids, 20);

    let path = temp_path("resume-arch");
    save(&path, &params, &m, &v, 20);

    let mut bytes = fs::read(&path).expect("the checkpoint is on disk");
    patch_architecture_id_and_reseal(&mut bytes, 1); // id 1 — not this path
    fs::write(&path, &bytes).expect("the tampered checkpoint writes");

    let error = resume_training(&path, &ids, &config(20)).expect_err("resuming a mismatched checkpoint must refuse before any step");
    let _ = fs::remove_file(&path);
    assert_eq!(error.code, "NOVA8007");
}
