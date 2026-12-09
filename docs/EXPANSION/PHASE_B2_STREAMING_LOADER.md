# NOVA-AI — Phase B-2: Streaming Tensor Payload Engine
**Document ID:** NOVA-EXP-B2-001  
**Version:** 0.1  
**Date:** 2026-11-21  
**Status:** Implemented, Built, Tested, Verified  
**Repository:** `<LOCAL_WORKSPACE>`  
**Branch:** `feat/phase1-agent-interface` (uncommitted working tree)  

---

## 1. Purpose

Phase B-2 implements a **Streaming Tensor Payload Loader** for NOVA-AI. The goal is to read tensor payloads from `.nvm` model containers in fixed-size chunks without materialising the full model image in RAM. This is the foundation for running models larger than physical memory.

The loader integrates with:

| Component | Role |
|---|---|
| `nova-mem::ResidencyLedger` | Budget pre-flight reservation before any byte is read |
| `nova-budget::Ledger` | Hierarchical accounting (process → session → model → layer → op) |
| `nova-mem::BudgetReservationGuard` | RAII release of reservations on failure |
| `nova-mem::streaming::StreamingTensorReader` | Bounded, chunked, CRC-verified payload reader |
| `nova-engine::RealModel::stream_tensor_payload` | Engine-level streaming entry point |
| `.nvm` format (`nova-models`) | Container metadata (offsets, sizes, CRCs, dtypes) |

---

## 2. Architecture

### 2.1 Components

| File | Component | Responsibility |
|---|---|---|
| `crates/nova-mem/src/streaming.rs` | `StreamingTensorReader<R>` | Generic chunked reader with incremental CRC-32C |
| `crates/nova-mem/src/guard.rs` | `BudgetReservationGuard` | RAII budget release on failure |
| `crates/nova-mem/src/lib.rs` | `ResidencyLedger` | Per-tensor tier + budget tracking (B-1) |
| `crates/nova-engine/src/real_forward.rs` | `RealModel::stream_tensor_payload` | Engine entry point, wires reader + budget + guard |

### 2.2 Data flow

```
caller
  │
  ▼
ModelInventory::open(path)          // validate .nvm, read metadata (offsets, sizes, CRCs)
  │
  ▼
for each tensor:
  ├─ ResidencyLedger::register(path, Hot, size)   // reserve bytes in budget
  ├─ BudgetReservationGuard::new(...)              // RAII guard
  ├─ File::open(path)                              // open container
  ├─ RealModel::stream_tensor_payload(...)
  │    ├─ StreamingTensorReader::new(file, offset, size, crc)  // seek + init
  │    ├─ loop: next_chunk() → 64 KiB chunks, incremental CRC
  │    └─ verify() → CRC match + complete read
  ├─ guard.commit()                                // keep reservation on success
  └─ storage: Vec<u8>                              // caller-provided destination
```

On any failure (truncated payload, CRC mismatch, I/O error, budget overrun), the `BudgetReservationGuard` drops without `commit()`, releasing the reservation back to `nova-budget`.

### 2.3 Memory bounds

| Item | Value | Rationale |
|---|---|---|
| Streaming chunk size | 64 KiB (`STREAM_CHUNK_SIZE`) | Constant, independent of tensor size |
| Temporary payload buffer | None | Chunks are processed directly into caller storage |
| Full image residency | Never | Only one tensor payload is open at a time |
| Budget reservation | Per-tensor, pre-flight | Refused before any byte is read if over budget |

---

## 3. API

### 3.1 `StreamingTensorReader<R>` (`nova-mem::streaming`)

Generic over `R: Read + Seek`. Reads a payload region in bounded chunks.

```rust
pub const STREAM_CHUNK_SIZE: usize = 64 * 1024;

pub struct StreamingTensorReader<R: Read + Seek> { ... }

impl<R: Read + Seek> StreamingTensorReader<R> {
    pub fn new(reader: &mut R, offset: u64, size: u64, expected_crc: u32) -> io::Result<Self>
    pub fn next_chunk(&mut self) -> io::Result<Option<&[u8]>>
    pub fn verify(self) -> io::Result<()>
    pub fn remaining(&self) -> u64
}
```

### 3.2 `BudgetReservationGuard` (`nova-mem::guard`)

```rust
pub struct BudgetReservationGuard<'a> { ... }

impl<'a> BudgetReservationGuard<'a> {
    pub fn new(ledger: &'a mut ResidencyLedger, path: BudgetPath, tensor_id: u64) -> Self
    pub fn commit(mut self)  // keep reservation on success
}
// Drop releases the reservation if commit() was not called
```

### 3.3 `RealModel::stream_tensor_payload` (`nova-engine`)

```rust
pub fn stream_tensor_payload(
    reader: &mut (impl Read + Seek),
    offset: u64,
    size: u64,
    declared_crc: u32,
    storage: &mut Vec<u8>,
    residency: &mut ResidencyLedger,
    path: &BudgetPath,
    tensor_id: u64,
) -> Result<usize, FormatError>
```

Returns the number of bytes stored. On success, the budget reservation is committed. On any error, the guard releases it.

---

## 4. Compatibility

| Constraint | Status |
|---|---|
| F16 Resident Storage | Preserved — dtype-driven, unchanged |
| F32 Rollback (`weight-storage-f32`) | Preserved — untouched |
| Architecture ID 3 | Preserved — untouched |
| NVM Model Format | Preserved — byte-stable |
| `from_bytes` in-memory path | Preserved — separate from streaming path |
| F-1…F-7, F-11 tests | All green — no regressions |
| `unsafe` outside kernel modules | None added — `#![forbid(unsafe_code)]` |
| External dependencies | None — workspace path deps only |

The streaming loader is **additive**: `load(path)` and `from_bytes(bytes)` continue to work exactly as before. The streaming path (`stream_tensor_payload`) is a new, separate entry point.

---

## 5. Error handling

| Condition | Code | Behaviour |
|---|---|---|
| Budget overrun | `NOVA4001` | Refused before any byte read; reservation released |
| Premature EOF | `NOVA8003` | `UnexpectedEof`; reservation released |
| CRC mismatch | `NOVA8004` | `InvalidData`; reservation released |
| I/O error | `NOVA8003` | Underlying error; reservation released |
| Dimension overflow | `NOVA8006` | Checked arithmetic; refused before allocation |

---

## 6. Test results

`cargo test -p nova-mem -p nova-engine --test streaming_loader`:

| Test | Result |
|---|---|
| `stream_f16_tensor_matches_reference` | Passed |
| `stream_f32_tensor_matches_reference` | Passed |
| `stream_multiple_tensors_independent` | Passed |
| `stream_large_payload_bounded_buffer` | Passed (>64 KiB payload) |
| `truncated_payload_refused` | Passed (EOF → NOVA8003) |
| `crc_mismatch_refused` | Passed (CRC → NOVA8004) |
| `budget_exceeded_refused` | Passed (over-budget → NOVA4001) |
| `reservation_released_on_error` | Passed (guard releases on failure) |

`cargo test --workspace`: **all green, 0 warnings**.

`cargo test -p nova-mem --test streaming_reader` (integration): **all green**.

---

## 7. Evidence

| Artifact | Path | SHA256 |
|---|---|---|
| Streaming reader source | `crates/nova-mem/src/streaming.rs` | (git diff) |
| Budget guard source | `crates/nova-mem/src/guard.rs` | (git diff) |
| Engine integration | `crates/nova-engine/src/real_forward.rs` | (git diff) |
| Engine tests | `crates/nova-engine/tests/streaming_loader.rs` | (git diff) |
| Integration tests | `crates/nova-mem/tests/streaming_reader.rs` | (git diff) |
| Workspace Cargo.toml | `Cargo.toml` | (git diff) |
| Engine Cargo.toml | `crates/nova-engine/Cargo.toml` | (git diff) |

Evidence preserved under `$NOVA_EVIDENCE_DIR/B2/`.

---

## 8. Limitations (not blocking B-2)

| Limitation | Disposition |
|---|---|
| No lazy/on-demand inference | Streaming loader ≠ lazy residency. Model weights are still fully resident after load. |
| No partial model residency | Only whole-tensor streaming is implemented. Per-tile paging is D-1. |
| No real-model run | Tested on synthetic fixtures only. Real-model RSS measurement (F-10) requires project-lead authorisation. |
| No `mmap` | Reader uses `std::fs::File` via `Read + Seek`, consistent with project no-`mmap` rule. |

---

## 9. Maturity

| Criterion | Status |
|---|---|
| Implemented | ✅ Streaming loader, budget guard, engine integration |
| Built | ✅ `cargo build --offline` green, 0 warnings |
| Tested | ✅ 8 unit + 6 integration tests, all green |
| Verified | ✅ Bitwise data equality, budget release on error, boundary conformance |
| Accepted | ⏳ Pending project-lead ruling |
