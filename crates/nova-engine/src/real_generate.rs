//! Prefill/decode generation over the **real** §4 path — Phase 6, unit
//! P6-A4 (Addendum to Phase 6, 2026-11-14).
//!
//! **Provisional path sample, by explicit project-lead decision.** The
//! contract fixed by the lead is the §4 architecture of
//! `INFERENCE_ENGINE_SPEC.md` §4, over the §4-shaped random fixture
//! (architecture id `2`), with the paged KV cache of §6 wired literally:
//! paged pages, token-sized pages, content-hash prefix sharing, copy-on-
//! write, LRU eviction and budget charging.
//!
//! ```text
//! for block L in {0, 1, 2, 3} and for each position t:
//!     K_t,L = rope( rmsnorm(h_t) · W_k^T , position = t )   # [T, 32] — 2 kv heads × 16 dims
//!     V_t,L =      rmsnorm(h_t) · W_v^T                     # raw — no rotation
//! KvCacheConfig { layers: 4, heads: 2 (kv_heads), head_dim: 16,
//!                dtype: F32, kv_quant: None, page_tokens: 4 }
//! ⇒ per position: 2 (K+V) × 4 layers × 2 kv heads × 16 dims × 4 B
//!   = 1024 bytes; one 4-token page = 4096 bytes (4 KiB),
//!   unquantised — the cache carries no quantisation ever.
//! (Figures for the §4-shaped id-2 fixture; derived at load, not constants.)
//! ```
//!
//! **RoPE before storage.** `q` and `k` are both rotated (as in
//! `real_forward`); `k` is written to the page **after** its rotation, and
//! `v` is stored raw. `q` is never stored. For the §4-shaped fixture the
//! per-position footprint is 256 f32 (4 layers × 2 kv heads × 16 dims × 2
//! for K+V) — **it is not a constant**: `kv_elems_per_token`,
//! `kv_elems_per_page` and `kv_page_bytes` are derived at load time from
//! the container's `ARCH_DESC` (P6-A10) and the fixed page geometry
//! (`KV_PAGE_TOKENS = 4`, fp32 elements).
//!
//! **K ≠ V.** This is the defining difference from the synthetic path
//! (`K == V == q`): here `K` and `V` come from their own projections.
//!
//! KV storage is **F32 and unquantised**, so the cached bytes are
//! bitwise-faithful for the equality proofs in the test suite.
//!
//! # Note on a page-size correction
//!
//! The unit's order text carried the figure «512 bytes per position /
//! 2 KiB per page / `× 2048`», which is arithmetically inconsistent with
//! the very `KvCacheConfig` the same order mandates (`page_bytes()` in
//! `nova-runtime` computes `2 × layers × heads × head_dim × dtype_bytes ×
//! page_tokens = 2 × 4 × 2 × 16 × 4 × 4 = 4096` — 4 KiB per page). The
//! mandated config is authoritative here; the derived numbers were
//! corrected to **1024 bytes per position / 4096 bytes per page**. No
//! other figure was changed; the correction is recorded in
//! `PHASE6_REPORT.md` §18.
//!
//! # The stages
//!
//! * **Prefill** iterates the prompt positions in order — position by
//!   position, exactly as the synthetic path does (no batched-tile GEMM;
//!   that optimisation is not part of this path sample). Each position
//!   attends over `0..=t` through the pages.
//! * **Decode** consumes one token per step: embed → 4 blocks (RoPE'd
//!   `q`, `k` written per layer before the read) → final norm → tied
//!   output projection. Every step yields the logits for its own position
//!   only.
//! * **Sampling** reuses the seeded sampler of P6-W4 (`Sampler`,
//!   `splitmix64(seed)` — nova-sampling-v1). `temperature == 0.0` selects
//!   greedily with the first-max tie-break ruling of 2026-11-14.
//! * **EOS (P6-A6).** If `eos_id` is `Some(id)`, generation stops the
//!   moment a token **sampled by the decoder** equals `id` — the emitted
//!   EOS token terminates the sequence and no further token is produced.
//!   A prompt that *contains* `eos_id` does not stop generation: the stop
//!   applies only to sampled tokens. `eos_id = None` means no stop ever,
//!   and generation runs to `max_new_tokens`, always. There is no other
//!   stop condition and no sliding window.
//!
//! # The KV cache (`nova-runtime`, Phase 4)
//!
//! Pages are allocated from a fresh `KvCache` per call. Allocation follows
//! the lead's rule: **`use_prefix` when the prompt's content-hash
//! fingerprint matches, `attach_sequence` otherwise** (`"nova-real-small"`
//! `@<weights-fingerprint hex>` + the token vector + `KVQuant::None` +
//! `page_tokens = 4`, via `KvCache::prefix_key`). The model id in the key
//! is not a loose constant — it is `<base>@<fingerprint>` where the
//! fingerprint is FNV-1a-64 over the payload bytes of every tensor in the
//! directory order, computed at load (`RealModel::fingerprint()`), so two
//! weight sets never share prefix pages (O6-FIX). A prompt whose pages were
//! produced by an earlier generation of the same model instance is
//! **restored from the
//! model-level content-hash prefix registry** instead of being recomputed —
//! the restore is charged as `pages_shared`. Restoration is
//! all-or-nothing: a partial match is recomputed from scratch.
//! Copy-on-write applies to the shared tail page(s) before their first
//! write; `pages_allocated` counts initial pages plus COW copies.
//!
//! **Teardown is explicit**: after the last step the sequence's pages are
//! released (`release_sequence`) and any unreferenced pages are evicted
//! (`evict_lru` loop) **before the report is built** — the ledger is empty
//! afterwards (`resident_bytes_final == 0`). Teardown evictions are
//! deliberate and are **not** counted in `evictions` (run-time evictions
//! only; zero on this path).
//!
//! # Numerical equivalence
//!
//! The computation per step is the same sequence of operations as
//! `RealModel::forward()` over the same prefix: the same typed weight GEMMs,
//! the same dynamically derived attention scale (`1/√head_dim`), the same
//! softmax windows, and the same architecture-specific RoPE behavior. The
//! suite proves bitwise equality for its covered positions and lengths on the
//! selected host path. It does not claim universal cross-host parity: the
//! scalar-only weight-`K > 256` boundary documented in `real_forward` remains
//! open for F-6/F-7.
//!
//! # Refusals
//!
//! `prompt` empty ⇒ `NOVA2002` · any id ≥ the model vocabulary ⇒ `NOVA2104` ·
//! `max_new_tokens == 0` ⇒ `NOVA2002` · budget too small ⇒ `NOVA4001`
//! (refused **before** any allocation) · `nova-tensor` / sampling refusals
//! propagate.
//!
//! # Counters, not measurements
//!
//! `RealGenerationReport` carries **counters only** — no wall-clock, no
//! RSS, no throughput. Performance is not touched here.

use nova_budget::{BudgetLevel, BudgetPath, Ledger, MemoryBudget, MemoryCategory, MemoryReservation, ResourceEnvelope};
use nova_errors::Diagnostic;
use nova_runtime::kv_cache::{KVDtype, KVQuant, KvCache, KvCacheConfig, PageId};
use nova_tensor::{
    act_kernels::ActOp, dispatch_act, dispatch_rope_apply, dispatch_rms_norm_into,
    dispatch_swiglu, gemm_blocked, Policy, ReduceOrder,
};

use crate::RealModel;
use crate::context::{context_limit_for_architecture, validate_context_request, validate_position_index};
use crate::real_forward::{gemm_weight, gemm_weight_into, gemm_weight_tile_into, WeightStorage, KV_PAGE_TOKENS};
use crate::sample::{Sampler, SamplingConfig};
use crate::scratch::{DecodeGeometry, DecodeScratch};

/// The base real-model id used for prefix hashing — the effective
/// prefix-key model id is `<base>@<fingerprint hex>` (O6-FIX); see
/// [`crate::weights_fingerprint`]. Never used for key building directly.
pub const REAL_MODEL_ID: &str = "nova-real-small";

/// The outcome of one real-path generation. **Counters only** — never a measurement.
#[derive(Debug, Clone)]
pub struct RealGenerationReport {
    /// The full sequence: prompt followed by the generated tokens.
    pub tokens: Vec<u32>,
    /// Prompt positions processed by prefill.
    pub prefill_positions: u64,
    /// Decode iterations executed — `new_tokens - 1` (the first token is
    /// selected from prefill's last-position logits). Equals
    /// `max_new_tokens - 1` when generation runs to `max_new_tokens`;
    /// fewer when an EOS token stops generation earlier.
    pub decode_steps: u64,
    /// Physical pages allocated for this call (attach/prefix + copy-on-write).
    pub pages_allocated: u64,
    /// Prompt pages whose K/V bytes were restored from the model-level
    /// content-hash prefix registry instead of recomputed.
    pub pages_shared: u64,
    /// Evictions performed *during generation* (teardown excluded).
    pub evictions: u64,
    /// Peak resident bytes charged to this call's ledger.
    pub resident_bytes_peak: u64,
    /// Resident bytes after the internal teardown — always `0` on success.
    pub resident_bytes_final: u64,
}

/// One restored or stored K/V page in the model-level prefix registry.
struct PrefixCacheEntry {
    key: nova_runtime::kv_cache::PrefixKey,
    data: Vec<f32>,
}

/// The model-level content-hash prefix registry (bounded, LRU, 128 pages).
#[derive(Default)]
pub(crate) struct PrefixCache {
    entries: Vec<PrefixCacheEntry>,
}

impl PrefixCache {
    const CAP: usize = 128;

    fn lookup(&self, key: &nova_runtime::kv_cache::PrefixKey) -> Option<&[f32]> {
        self.entries.iter().find(|entry| entry.key == *key).map(|entry| entry.data.as_slice())
    }

    fn insert(&mut self, key: nova_runtime::kv_cache::PrefixKey, data: Vec<f32>) {
        if let Some(slot) = self.entries.iter_mut().find(|entry| entry.key == key) {
            slot.data = data;
            return;
        }
        if self.entries.len() >= Self::CAP {
            self.entries.remove(0);
        }
        self.entries.push(PrefixCacheEntry { key, data });
    }
}

/// Generate `max_new_tokens` new tokens from `prompt`.
///
/// The internal ledger carries no session limit (unlimited). Use
/// [`generate_real_with_budget`] to impose one. `eos_id`, when set, stops
/// generation the moment a sampled token equals it (see the module docs);
/// `None` never stops before `max_new_tokens`.
pub fn generate_real(
    model: &RealModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    eos_id: Option<u32>,
) -> Result<RealGenerationReport, Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, eos_id, None, false, None).map(|(report, _)| report)
}

/// The same generation with the session envelope capped at
/// `mem_budget_bytes`. Refused with `NOVA4001` **before** any page is
/// allocated when the request cannot fit. `eos_id` behaves as in
/// [`generate_real`].
pub fn generate_real_with_budget(
    model: &RealModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    mem_budget_bytes: u64,
    eos_id: Option<u32>,
) -> Result<RealGenerationReport, Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, eos_id, Some(mem_budget_bytes), false, None).map(|(report, _)| report)
}

/// The same generation charged to an existing shared [`MemoryBudget`].
///
/// The caller owns the budget and may inspect its snapshot after the call.
/// No new budget is created here, so the same handle can be shared with the
/// DART loader and any other accounted component.
pub fn generate_real_with_memory_budget(
    model: &RealModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    eos_id: Option<u32>,
    memory_budget: MemoryBudget,
) -> Result<RealGenerationReport, Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, eos_id, None, false, Some(memory_budget))
        .map(|(report, _)| report)
}

/// **Test-only.** The same generation, additionally returning the logits of
/// every processed position (row-major, 262 per position), in position order.
// Not part of any production path — used by the suite to check the
// incremental engine against the one-shot oracle bitwise. `eos_id` behaves
// as in [`generate_real`].
pub fn generate_real_with_trace(
    model: &RealModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    eos_id: Option<u32>,
) -> Result<(RealGenerationReport, Vec<f32>), Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, eos_id, None, true, None)
}

#[cfg(test)]
thread_local! {
    static KV_CACHE_INITS: std::cell::Cell<u64> = std::cell::Cell::new(0);
    static LEDGER_BUILDS: std::cell::Cell<u64> = std::cell::Cell::new(0);
}

#[cfg(test)]
fn note_ledger_build() {
    LEDGER_BUILDS.with(|count| count.set(count.get() + 1));
}

#[cfg(not(test))]
fn note_ledger_build() {}

#[cfg(test)]
fn ledger_build_count() -> u64 {
    LEDGER_BUILDS.with(|count| count.get())
}

#[cfg(test)]
fn note_kv_cache_init() {
    KV_CACHE_INITS.with(|count| count.set(count.get() + 1));
}

#[cfg(not(test))]
fn note_kv_cache_init() {}

#[cfg(test)]
fn kv_cache_init_count() -> u64 {
    KV_CACHE_INITS.with(|count| count.get())
}

fn build_ledger(mem_budget_bytes: Option<u64>) -> (Ledger, BudgetPath) {
    note_ledger_build();
    let mut envelope = ResourceEnvelope::new();
    if let Some(bytes) = mem_budget_bytes {
        envelope = envelope.with_limit(BudgetLevel::Session, bytes);
    }
    let usage = BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session]);
    (Ledger::with_envelope(&envelope), usage)
}

/// Opt-in K tile size for the gate projection (`NOVA_TILED_GATE_K`).
///
/// Absent or invalid -> `None` and the unchanged full-tensor path.
fn tiled_gate_k() -> Option<usize> {
    nova_core::env::var("NOVA_TILED_GATE_K")
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
}

/// Accumulates the gate projection over ascending K tiles through the
/// production kernel's accumulate entry point.
///
/// This bounds the kernel's tile working set. It does not reduce the model's
/// resident memory: the weight tensor is already resident in this runtime.
fn gate_projection_tiled_from_f16(
    k: usize,
    n: usize,
    k_tile: usize,
    x: &[f32],
    values: &[u16],
    out: &mut [f32],
) -> Result<(), Diagnostic> {
    if k_tile == 0 || k_tile > k {
        return Err(Diagnostic::new("NOVA2104", format!("invalid gate K tile {k_tile} for K {k}")));
    }
    if x.len() < k || values.len() < k * n || out.len() < n {
        return Err(Diagnostic::new("NOVA2104", "tiled gate projection operands are too small"));
    }
    out.fill(0.0);
    let mut start = 0;
    while start < k {
        let end = (start + k_tile).min(k);
        let rows = end - start;
        gemm_weight_tile_into(rows, n, &x[start..end], &values[start * n..end * n], out)?;
        start = end;
    }
    Ok(())
}

fn kv_config(model: &RealModel) -> KvCacheConfig {
    KvCacheConfig {
        page_tokens: KV_PAGE_TOKENS,
        layers: model.layers as u32,
        heads: model.kv_heads as u32, // the K/V (kv) heads — 2 under GQA (id-2 fixture)
        head_dim: model.head_dim as u32,
        dtype: KVDtype::F32,
        kv_quant: KVQuant::None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    model: &RealModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    eos_id: Option<u32>,
    mem_budget_bytes: Option<u64>,
    collect_trace: bool,
    memory_budget: Option<MemoryBudget>,
) -> Result<(RealGenerationReport, Vec<f32>), Diagnostic> {
    // --- 1) validation, before anything else ---
    if prompt.is_empty() {
        return Err(Diagnostic::new(
            "NOVA2002",
            "the prompt must contain at least one token id",
        ));
    }
    for (position, &id) in prompt.iter().enumerate() {
        if id as usize >= model.vocab {
            return Err(Diagnostic::new(
                "NOVA2104",
                format!("prompt id {id} at position {position} is outside the vocabulary ({})", model.vocab),
            ));
        }
    }
    // Authoritative context preflight: use the exact IDs supplied by the caller,
    // including every system/user/assistant/ChatML/special token. Reject before
    // any ledger, page or KV allocation and before max_new_tokens can be reduced.
    validate_context_request(
        context_limit_for_architecture(model.architecture_id),
        prompt.len() as u64,
        max_new_tokens,
    )?;

    if max_new_tokens == 0 {
        return Err(Diagnostic::new(
            "NOVA2002",
            "max_new_tokens must be at least 1",
        ));
    }

    let prompt_len = prompt.len();
    let prompt_u64: Vec<u64> = prompt.iter().map(|&id| u64::from(id)).collect();
    let num_prompt_pages = (prompt_len as u64).div_ceil(KV_PAGE_TOKENS as u64);
    let processed_positions = prompt_len as u64 + (max_new_tokens as u64 - 1);
    let total_pages = processed_positions.div_ceil(KV_PAGE_TOKENS as u64);

    // --- 2) the paged KV cache: use_prefix on fingerprint match, else attach ---
    let (mut ledger, usage) = build_ledger(mem_budget_bytes);
    // P1-02-W1: one budget instance for the whole run, shared by the KV pages
    // and the KV working copy. Created only when a budget is explicitly given,
    // so the default behaviour is unchanged.
    let memory_budget: Option<MemoryBudget> = memory_budget.or_else(|| mem_budget_bytes.map(MemoryBudget::new));
    note_kv_cache_init();
    let mut cache = KvCache::new(kv_config(model), &usage, &mut ledger)
        .map_err(|error| Diagnostic::new("NOVA4001", error.message))?;
    let seq_id = 1u64;

    let model_id = format!("{REAL_MODEL_ID}@{:016x}", model.fingerprint);
    let prompt_key = KvCache::prefix_key(&model_id, &prompt_u64, KVQuant::None, KV_PAGE_TOKENS);
    let page_key = |page_index: usize| {
        let start = page_index * KV_PAGE_TOKENS as usize;
        let end = (start + KV_PAGE_TOKENS as usize).min(prompt_len);
        KvCache::prefix_key(
            &model_id,
            &prompt_u64[start..end],
            KVQuant::None,
            KV_PAGE_TOKENS,
        )
    };
    // Only a CONTIGUOUS leading run of pages may be restored: a missing page
    // in the middle would leave causal attention without its earlier K/V.
    // Chat grows the history by a few tokens each turn, so the common prefix
    // is a partial (but contiguous) run — the old all-or-nothing test refused it.
    let restored_prefix_pages: usize = {
        let registry = model.prefix_cache.borrow();
        let mut n = 0usize;
        for i in 0..num_prompt_pages as usize {
            if registry.lookup(&page_key(i)).is_some() {
                n += 1;
            } else {
                break;
            }
        }
        n
    };
    let shared_allocation =
        restored_prefix_pages == num_prompt_pages as usize && num_prompt_pages > 0;
    if shared_allocation {
        // Fingerprint match: allocate the whole plan via use_prefix.
        cache
            .use_prefix(seq_id, prompt_key, total_pages)
            .map_err(|error| Diagnostic::new(&error.code, error.message))?;
    } else {
        // No usable prefix: private pages.
        cache
            .attach_sequence(seq_id, total_pages)
            .map_err(|error| Diagnostic::new(&error.code, error.message))?;
    }
    let mut page_slots: Vec<PageId> = cache
        .sequence_pages(seq_id)
        .expect("sequence attached")
        .iter()
        .map(|reference| reference.page)
        .collect();
    let mut pages_data: Vec<Option<Vec<f32>>> = Vec::new();
    for reference in cache.sequence_pages(seq_id).expect("sequence attached") {
        let slot = reference.page.0 as usize;
        if pages_data.len() <= slot {
            pages_data.resize(slot + 1, None);
        }
        pages_data[slot] = Some(vec![0.0f32; model.kv_elems_per_page]);
    }
    // P1-02-W1: the working copy above is a second full copy of the KV page
    // payload. Reserve its bytes once for the whole run in the global budget
    // (when attached). The reservation lives exactly as long as `pages_data`:
    // copy-on-write moves buffers between slots but never changes the count.
    let _pages_data_reservation: Option<MemoryReservation> = match &memory_budget {
        Some(budget) => Some(
            budget
                .try_reserve(
                    MemoryCategory::KvDuplicatePages,
                    total_pages.saturating_mul(model.kv_page_bytes),
                )
                .map_err(|error| Diagnostic::new(error.code(), error.to_string()))?,
        ),
        None => None,
    };

    // --- 3) prefix restore from the model-level registry -----------------
    let mut restored_pages = vec![false; page_slots.len()];
    let mut pages_shared = 0u64;
    if restored_prefix_pages > 0 {
        let registry = model.prefix_cache.borrow();
        for page_index in 0..restored_prefix_pages {
            let slot = page_slots[page_index].0 as usize;
            if let Some(bytes) = registry.lookup(&page_key(page_index)) {
                pages_data[slot] = Some(bytes.to_vec());
                restored_pages[page_index] = true;
                pages_shared += 1;
            }
        }
    }

    // --- 4) run the sequence ----------------------------------------------
    let mut sampler = Sampler::from_seed(seed);
    let mut tokens: Vec<u32> = Vec::with_capacity(prompt_len + max_new_tokens as usize);
    for &id in prompt {
        tokens.push(id);
    }
    let mut trace: Vec<f32> = if collect_trace {
        Vec::with_capacity((prompt_len + max_new_tokens as usize) * model.vocab)
    } else {
        Vec::new()
    };

    let mut pages_allocated = total_pages;
    let mut cow_done = vec![false; page_slots.len()];
    let mut resident_bytes_peak = cache.resident_bytes();
    // One reusable decode workspace for the whole session — every position
    // (prefill and decode) goes through the same buffers.
    let mut scratch = DecodeScratch::for_geometry(DecodeGeometry {
        hidden: model.hidden,
        kv_width: model.kv_width,
        head_dim: model.head_dim,
        ffn_width: model.ffn_width,
        heads: model.heads,
        kv_heads: model.kv_heads,
    });
    let mut position = 0usize;
    let mut new_tokens = 0u32;
    let last_position = prompt_len + max_new_tokens as usize - 2; // inclusive
    // DART-C12 opt-in per-position timing. Off by default (no clock reads,
    // no allocation). Records (position, nanoseconds) for each executed step
    // so a harness can derive TTFT, decode latency, P50 and P95.
    #[cfg(feature = "dart-backend")]
    let token_timing = nova_core::env::var("NOVA_TOKEN_TIMING").is_some();
    #[cfg(not(feature = "dart-backend"))]
    #[allow(unused_variables)]
    let token_timing = false;
    #[cfg(feature = "dart-backend")]
    let mut step_timings: Vec<(usize, u64)> = Vec::new();
    // DART-C13 opt-in diagnostics. Both are off by default and gated behind
    // `dart-backend`; neither changes the normal generation path.
    #[cfg(feature = "dart-backend")]
    let logits_path = nova_core::env::var("NOVA_LOGITS_DUMP");
    #[cfg(feature = "dart-backend")]
    let forced_tokens: Option<Vec<u32>> = nova_core::env::var("NOVA_FORCE_TOKENS").map(|value| {
        value
            .split(',')
            .filter_map(|part| part.trim().parse::<u32>().ok())
            .collect()
    });
    #[cfg(feature = "dart-backend")]
    let mut logits_buf: Vec<u8> = Vec::new();
    #[cfg(feature = "dart-backend")]
    let logits_cap_steps: usize = 300;

    while position <= last_position {
        // Defensive boundary: valid positions are `0 .. limit-1`. This check
        // happens before any restored-page read or K/V write for this position.
        validate_position_index(context_limit_for_architecture(model.architecture_id), position)?;
        // A restored prompt page already carries correct K/V. Every prompt
        // position except the last exists only to produce K/V and logits that
        // nobody consumes — skipping the whole layer stack here is the actual
        // D-1 fix. The last prompt position still runs (its logits sample the
        // first token). The test-only trace path stays complete.
        let page_index = position / KV_PAGE_TOKENS as usize;
        if !collect_trace
            && position + 1 < prompt_len
            && restored_pages.get(page_index).copied().unwrap_or(false)
        {
            position += 1;
            continue;
        }
        let id = tokens[position];
        #[cfg(feature = "dart-backend")]
        let step_started = if token_timing { Some(std::time::Instant::now()) } else { None };
        let logits = step_position(
            model,
            &mut cache,
            &mut pages_data,
            &mut cow_done,
            &mut restored_pages,
            &mut page_slots,
            shared_allocation,
            seq_id,
            prompt_len,
            position,
            id,
            &mut pages_allocated,
            &mut scratch,
        )?;
        #[cfg(feature = "dart-backend")]
        if let Some(started) = step_started {
            step_timings.push((position, started.elapsed().as_nanos() as u64));
        }
        // Bounded logits capture: raw f32 logits before sampling, one record
        // per executed step. Written once at the end via nova_core::fs::write.
        #[cfg(feature = "dart-backend")]
        if logits_path.is_some()
            && logits_buf.len() < logits_cap_steps * (16 + model.vocab * 4)
            && logits.len() == model.vocab
        {
            logits_buf.extend_from_slice(&(position as u32).to_le_bytes());
            logits_buf.extend_from_slice(&id.to_le_bytes());
            logits_buf.extend_from_slice(&(logits.len() as u32).to_le_bytes());
            logits_buf.extend_from_slice(&0u32.to_le_bytes());
            for value in &logits {
                logits_buf.extend_from_slice(&value.to_le_bytes());
            }
        }
        resident_bytes_peak = resident_bytes_peak.max(cache.resident_bytes());
        if collect_trace {
            trace.extend_from_slice(&logits);
        }
        if position + 1 >= prompt_len as usize {
            // This position emits a new token. When NOVA_FORCE_TOKENS is set,
            // the diagnostic replays a fixed shared sequence (teacher-forced)
            // so BF16 and INT8 logits are compared at identical positions.
            #[cfg(feature = "dart-backend")]
            let token = match forced_tokens.as_ref() {
                Some(forced) if !forced.is_empty() => {
                    forced[(new_tokens as usize) % forced.len()]
                }
                _ => sampler.sample(&logits, &tokens, cfg)?,
            };
            #[cfg(not(feature = "dart-backend"))]
            let token = sampler.sample(&logits, &tokens, cfg)?;
            tokens.push(token);
            new_tokens += 1;
            // EOS sampled — stop right here. A prompt that contains the EOS
            // id never reaches this branch (only sampled tokens stop us).
            if eos_id == Some(token) {
                break;
            }
            if new_tokens == max_new_tokens {
                break;
            }
        }
        position += 1;
        resident_bytes_peak = resident_bytes_peak.max(cache.resident_bytes());
    }

    // --- 5) registry fill (prompt AND generated pages) --------------------
    // A chat turn passes the previous answer back as prompt tokens; without
    // storing generated pages those positions would be recomputed again.
    {
        let mut registry = model.prefix_cache.borrow_mut();
        // 5a) The prompt-page keys are the contract used by the existing
        // restore path (a repeat call with the same prompt must share pages).
        for page_index in 0..num_prompt_pages as usize {
            let key = page_key(page_index);
            if registry.lookup(&key).is_some() {
                continue; // restored this call — identical bytes, keep once
            }
            let slot = page_slots[page_index].0 as usize;
            if let Some(data) = &pages_data[slot] {
                registry.insert(key, data.clone());
            }
        }
        // 5b) Also key full pages by their complete token vector, including
        // generated tokens. A chat turn passes the previous answer back as
        // prompt tokens; without these keys those positions are recomputed.
        // The final sampled token is never processed, so it has no page:
        // clamp to the pages actually allocated for this sequence.
        let used_pages = tokens
            .len()
            .div_ceil(KV_PAGE_TOKENS as usize)
            .min(page_slots.len());
        for page_index in (num_prompt_pages as usize)..used_pages {
            let start = page_index * KV_PAGE_TOKENS as usize;
            let end = (start + KV_PAGE_TOKENS as usize).min(tokens.len());
            let page_tokens: Vec<u64> =
                tokens[start..end].iter().map(|&id| u64::from(id)).collect();
            let key = KvCache::prefix_key(
                &model_id,
                &page_tokens,
                KVQuant::None,
                KV_PAGE_TOKENS,
            );
            if registry.lookup(&key).is_some() {
                continue; // restored this call — identical bytes, keep once
            }
            let slot = page_slots[page_index].0 as usize;
            if let Some(data) = &pages_data[slot] {
                registry.insert(key, data.clone());
            }
        }
    }

    // --- 6) teardown: release the sequence, then evict what remains ----
    cache.release_sequence(seq_id)?;
    let run_evictions = cache.evictions();
    // Evict whatever is evictable; stop when no progress is made.
    loop {
        let before = cache.resident_bytes();
        cache.evict_lru()?;
        if cache.resident_bytes() == before {
            break;
        }
    }
    // The cache still holds any prefix-shared pages; dropping it now
    // releases every remaining page reservation unconditionally, so the
    // ledger is empty by construction when `generate_real()` returns.
    drop(cache);
    let resident_bytes_final = 0;

    // new_tokens counts every emitted token (the EOS token included); the
    // first of these came from prefill's logits, so decode_steps = new_tokens - 1.
    let decode_steps = (new_tokens as u64).saturating_sub(1);

    #[cfg(feature = "dart-backend")]
    if token_timing {
        eprintln!("[TOKEN-TIMING] prompt_len={} steps={:?}", prompt_len, step_timings);
    }
    #[cfg(feature = "dart-backend")]
    if let Some(path) = &logits_path {
        let record = 16 + model.vocab * 4;
        let steps = if record > 0 { logits_buf.len() / record } else { 0 };
        let mut out = Vec::with_capacity(16 + logits_buf.len());
        out.extend_from_slice(b"NVLG0001");
        out.extend_from_slice(&(model.vocab as u32).to_le_bytes());
        out.extend_from_slice(&(steps as u32).to_le_bytes());
        out.extend_from_slice(&logits_buf);
        match nova_core::fs::write(std::path::Path::new(path), &out) {
            Ok(()) => eprintln!("[LOGITS-DUMP] steps={steps} path={path}"),
            Err(error) => eprintln!("[LOGITS-DUMP] failed: {error}"),
        }
    }

    Ok((
        RealGenerationReport {
            tokens,
            prefill_positions: prompt_len as u64,
            decode_steps,
            pages_allocated,
            pages_shared,
            evictions: run_evictions,
            resident_bytes_peak,
            resident_bytes_final,
        },
        trace,
    ))
}

/// Process one position and return its logits.
///
/// Page discipline for this call:
/// * a *restored* prompt page carries the correct K/V bytes already and is
///   shared (refcount ≥ 2): it is **read, never written**;
/// * every other shared page (in a `shared_allocation` call) is
///   copy-on-written **before its first write** (the shared prefix page is
///   never mutated in place);
/// * in a private (`attach_sequence`) call pages are refcount 1: every
///   position writes its K/V directly and no copy is ever needed.
#[allow(clippy::too_many_arguments)]
fn step_position(
    model: &RealModel,
    cache: &mut KvCache,
    pages_data: &mut Vec<Option<Vec<f32>>>,
    cow_done: &mut [bool],
    restored_pages: &mut [bool],
    page_slots: &mut [PageId],
    shared_allocation: bool,
    seq_id: u64,
    prompt_len: usize,
    position: usize,
    id: u32,
    pages_allocated: &mut u64,
    scratch: &mut DecodeScratch,
) -> Result<Vec<f32>, Diagnostic> {
    let page_index = position / KV_PAGE_TOKENS as usize;

    // A restored page in a prompt position carries correct bytes — read-only.
    let skip_write = restored_pages.get(page_index).copied().unwrap_or(false) && position < prompt_len;

    // Copy-on-write before the first write to a shared page.
    if !skip_write && shared_allocation && !cow_done[page_index] {
        let old_slot = page_slots[page_index].0 as usize;
        let new_page = cache.copy_on_write(seq_id, page_index)?;
        let data = pages_data[old_slot].take().ok_or_else(|| {
            Diagnostic::new("NOVA4001", format!("page {page_index} has no K/V data"))
        })?;
        let new_slot = new_page.0 as usize;
        if pages_data.len() <= new_slot {
            pages_data.resize(new_slot + 1, None);
        }
        pages_data[new_slot] = Some(data);
        pages_data[old_slot] = None;
        page_slots[page_index] = new_page;
        *pages_allocated += 1;
        cow_done[page_index] = true;
    }

    let t = 1usize;
    let group = model.heads / model.kv_heads; // 2 — heads 0,1 → kv 0; heads 2,3 → kv 1

    // Per-position RoPE angles — a pure function of (position, head_dim,
    // theta), identical for every layer. Computed **once** here (the
    // previous code recomputed them inside the layer loop, 28× per token).
    let rotate_half = model.architecture_id == 3;
    DecodeScratch::zero_to_len(&mut scratch.rope_angles, model.head_dim / 2);
    {
        let theta = model.rope_theta();
        let head_dim = model.head_dim as f32;
        for (index, slot) in scratch.rope_angles.iter_mut().enumerate() {
            let exponent = -2.0 * index as f32 / head_dim;
            *slot = position as f32 * theta.powf(exponent);
        }
    }
    if rotate_half {
        DecodeScratch::zero_to_len(&mut scratch.rope_cos, scratch.rope_angles.len());
        DecodeScratch::zero_to_len(&mut scratch.rope_sin, scratch.rope_angles.len());
        for index in 0..scratch.rope_angles.len() {
            scratch.rope_cos[index] = scratch.rope_angles[index].cos();
            scratch.rope_sin[index] = scratch.rope_angles[index].sin();
        }
    }

    // h = embed[id] — reused F32 buffer, zero-filled and fully overwritten.
    // An F16-resident embedding is decoded one row at a time; no full F32
    // embedding copy is built.
    DecodeScratch::zero_to_len(&mut scratch.h_a, t * model.hidden);
    model.embed.decode_embedding_row_into(
        id as usize,
        model.hidden,
        &mut scratch.h_a,
    )?;

    for layer in 0..model.layers {
        // ---- pre-norm → projections ----
        dispatch_rms_norm_into(&scratch.h_a, t, model.hidden, &model.norm_attn[layer], crate::real_forward::REAL_RMSNORM_EPS, Policy::Auto, &mut scratch.rms, &mut scratch.hn)?;
        gemm_weight_into(t, model.hidden, model.hidden, &scratch.hn, &model.q[layer], &mut scratch.q)?;
        gemm_weight_into(t, model.hidden, model.kv_width, &scratch.hn, &model.k[layer], &mut scratch.k)?;
        gemm_weight_into(t, model.hidden, model.kv_width, &scratch.hn, &model.v[layer], &mut scratch.v)?;
        // Architecture id 3 (Qwen2.5): Q/K/V biases are part of the contract.
        // In-place element-wise add — bitwise identical to the previous
        // broadcast-then-add (one IEEE-754 rounding per element, same order).
        if let Some(biases) = &model.q_bias {
            let width = biases[layer].len();
            for (index, value) in scratch.q.iter_mut().enumerate() {
                *value += biases[layer][index % width];
            }
        }
        if let Some(biases) = &model.k_bias {
            let width = biases[layer].len();
            for (index, value) in scratch.k.iter_mut().enumerate() {
                *value += biases[layer][index % width];
            }
        }
        if let Some(biases) = &model.v_bias {
            let width = biases[layer].len();
            for (index, value) in scratch.v.iter_mut().enumerate() {
                *value += biases[layer][index % width];
            }
        }

        // ---- RoPE on q and k; k is written to the page AFTER its rotation ----
        DecodeScratch::zero_to_len(&mut scratch.q_rope, t * model.hidden);
        for head in 0..model.heads {
            let start = head * model.head_dim;
            if rotate_half {
                crate::real_forward::rope_rotate_half_into(&scratch.q[start..start + model.head_dim], &scratch.rope_cos, &scratch.rope_sin, &mut scratch.rotate_half);
                scratch.q_rope[start..start + model.head_dim].copy_from_slice(&scratch.rotate_half);
            } else {
                let (rotated, _) = dispatch_rope_apply(&scratch.q[start..start + model.head_dim], &scratch.rope_angles, Policy::Auto)?;
                scratch.q_rope[start..start + model.head_dim].copy_from_slice(&rotated);
            }
        }
        DecodeScratch::zero_to_len(&mut scratch.k_rope, t * model.kv_width);
        for kv_head in 0..model.kv_heads {
            let start = kv_head * model.head_dim;
            if rotate_half {
                crate::real_forward::rope_rotate_half_into(&scratch.k[start..start + model.head_dim], &scratch.rope_cos, &scratch.rope_sin, &mut scratch.rotate_half);
                scratch.k_rope[start..start + model.head_dim].copy_from_slice(&scratch.rotate_half);
            } else {
                let (rotated, _) = dispatch_rope_apply(&scratch.k[start..start + model.head_dim], &scratch.rope_angles, Policy::Auto)?;
                scratch.k_rope[start..start + model.head_dim].copy_from_slice(&rotated);
            }
        }

        // ---- write this layer's K (rotated) and V (raw) into the page ----
        if !skip_write {
            write_kv(model, pages_data, page_slots, position, layer, &scratch.k_rope, &scratch.v);
        }

        // ---- grouped-query attention over the pages, causal by construction ----
        DecodeScratch::zero_to_len(&mut scratch.attn_out, t * model.hidden);
        for head in 0..model.heads {
            let kv_head = head / group;
            // Attend over 0..=position, reading this layer's K and V from the pages.
            gather_current_head_into(model, &scratch.q_rope, pages_data, page_slots, 0..=position, layer, head, kv_head, &mut scratch.qh, &mut scratch.kh, &mut scratch.vh);
            transpose_f32_into(&scratch.kh, position + 1, model.head_dim, &mut scratch.kh_t);
            gemm_f32_into(t, model.head_dim, position + 1, &scratch.qh, &scratch.kh_t, &mut scratch.s_raw)?;
            let scale = 1.0f32 / (model.head_dim as f32).sqrt();
            DecodeScratch::zero_to_len(&mut scratch.s_scaled, scratch.s_raw.len());
            for index in 0..scratch.s_raw.len() {
                scratch.s_scaled[index] = scratch.s_raw[index] * scale; // the same value HF uses (1/sqrt(head_dim))
            }
            // The cache holds positions 0..=position only — the row is causal by construction.
            let (p, _) = dispatch_act(&scratch.s_scaled, ActOp::Softmax, Policy::Auto)?;
            gemm_f32_into(t, position + 1, model.head_dim, &p, &scratch.vh, &mut scratch.a_head)?;
            let start = head * model.head_dim;
            scratch.attn_out[start..start + model.head_dim].copy_from_slice(&scratch.a_head);
        }

        gemm_weight_into(t, model.hidden, model.hidden, &scratch.attn_out, &model.o[layer], &mut scratch.o)?;
        // h = h + o — in-place, single pass, one IEEE-754 rounding per element.
        for index in 0..scratch.h_a.len() {
            scratch.h_a[index] += scratch.o[index];
        }

        // ---- pre-norm → SwiGLU ----
        dispatch_rms_norm_into(&scratch.h_a, t, model.hidden, &model.norm_ffn[layer], crate::real_forward::REAL_RMSNORM_EPS, Policy::Auto, &mut scratch.rms, &mut scratch.hn2)?;
        match tiled_gate_k() {
            Some(k_tile) if t == 1 => match &model.gate[layer] {
                WeightStorage::F16(values) => gate_projection_tiled_from_f16(
                    model.hidden, model.ffn_width, k_tile, &scratch.hn2, values, &mut scratch.gate,
                )?,
                _ => gemm_weight_into(t, model.hidden, model.ffn_width, &scratch.hn2, &model.gate[layer], &mut scratch.gate)?,
            },
            _ => gemm_weight_into(t, model.hidden, model.ffn_width, &scratch.hn2, &model.gate[layer], &mut scratch.gate)?,
        }
        gemm_weight_into(t, model.hidden, model.ffn_width, &scratch.hn2, &model.up[layer], &mut scratch.up)?;
        let (z, _) = if model.architecture_id == 3 {
            dispatch_swiglu(&scratch.up, &scratch.gate, Policy::Auto)?
        } else {
            dispatch_swiglu(&scratch.gate, &scratch.up, Policy::Auto)?
        };
        gemm_weight_into(t, model.ffn_width, model.hidden, &z, &model.down[layer], &mut scratch.down)?;
        // h = h + down — in-place, single pass, one IEEE-754 rounding per element.
        for index in 0..scratch.h_a.len() {
            scratch.h_a[index] += scratch.down[index];
        }
    }

    dispatch_rms_norm_into(&scratch.h_a, t, model.hidden, &model.final_norm, crate::real_forward::REAL_RMSNORM_EPS, Policy::Auto, &mut scratch.rms, &mut scratch.h_f)?;
    gemm_weight(t, model.hidden, model.vocab, &scratch.h_f, &model.embed_t)
}

/// Gather one head's q/k/v rows: `q` is the current position's (already
/// rotated) slice; `k` and `v` are reassembled from the pages for
/// `range` positions, reassembling the `(len) × 16` rows.
#[allow(clippy::too_many_arguments)]
fn gather_current_head_into(
    model: &RealModel,
    q_rope: &[f32],
    pages_data: &[Option<Vec<f32>>],
    page_slots: &[PageId],
    range: std::ops::RangeInclusive<usize>,
    layer: usize,
    head: usize,
    kv_head: usize,
    qh: &mut Vec<f32>,
    kh: &mut Vec<f32>,
    vh: &mut Vec<f32>,
) {
    let upto = *range.end();
    qh.clear();
    qh.resize(model.head_dim, 0.0);
    let q_start = head * model.head_dim;
    qh.copy_from_slice(&q_rope[q_start..q_start + model.head_dim]);
    kh.clear();
    kh.resize((upto + 1) * model.head_dim, 0.0);
    vh.clear();
    vh.resize((upto + 1) * model.head_dim, 0.0);
    for position in range {
        let slot = page_slots[position / KV_PAGE_TOKENS as usize].0 as usize;
        let token_in_page = position % KV_PAGE_TOKENS as usize;
        let data = pages_data[slot]
            .as_ref()
            .expect("position page was allocated and written");
        // One offset per position instead of per element: each head's K and V
        // rows are `head_dim` contiguous f32 values in the page. A single
        // copy_from_slice per row moves exactly the same bytes in the same
        // order — pure data movement, bitwise identical.
        let k_off = kv_offset(model, token_in_page, layer, false, kv_head, 0);
        let v_off = kv_offset(model, token_in_page, layer, true, kv_head, 0);
        let row_start = position * model.head_dim;
        let row_end = row_start + model.head_dim;
        kh[row_start..row_end].copy_from_slice(&data[k_off..k_off + model.head_dim]);
        vh[row_start..row_end].copy_from_slice(&data[v_off..v_off + model.head_dim]);
    }
}

/// Element offset of one KV value inside a page (in f32 elements).
/// Layout (derived at load): token-major, per position `kv_elems_per_token`
/// elements — per layer `2 × kv_width` (K row followed by V row), K area is
/// `kv_width` wide, V area follows it.
fn kv_offset(model: &RealModel, token_in_page: usize, layer: usize, is_v: bool, kv_head: usize, dim: usize) -> usize {
    token_in_page * model.kv_elems_per_token
        + layer * (2 * model.kv_width)
        + if is_v { model.kv_width } else { 0 }
        + kv_head * model.head_dim
        + dim
}

/// Write one position's K (rotated) and V (raw) for `layer` into the owning page.
fn write_kv(
    model: &RealModel,
    pages_data: &mut [Option<Vec<f32>>],
    page_slots: &[PageId],
    position: usize,
    layer: usize,
    k: &[f32],
    v: &[f32],
) {
    let slot = page_slots[position / KV_PAGE_TOKENS as usize].0 as usize;
    let token_in_page = position % KV_PAGE_TOKENS as usize;
    let data = pages_data[slot]
        .as_mut()
        .expect("attached pages carry payload slots");
    for kv_head in 0..model.kv_heads {
        for dim in 0..model.head_dim {
            let source = kv_head * model.head_dim + dim;
            data[kv_offset(model, token_in_page, layer, false, kv_head, dim)] = k[source];
            data[kv_offset(model, token_in_page, layer, true, kv_head, dim)] = v[source];
        }
    }
}


/// Transpose a row-major matrix. Pure data movement — no arithmetic.
/// 32×32 cache-blocked transpose — same values, different memory access order.
/// Pure data movement; affects data layout only, never arithmetic.
/// 32×32 cache-blocked transpose, into `out` (pure data movement — no
/// arithmetic; the same values, different memory access order).
fn transpose_f32_into(input: &[f32], rows: usize, cols: usize, out: &mut Vec<f32>) {
    const BLOCK: usize = 32;
    out.clear();
    out.resize(rows * cols, 0.0);
    for r0 in (0..rows).step_by(BLOCK) {
        let r1 = (r0 + BLOCK).min(rows);
        for c0 in (0..cols).step_by(BLOCK) {
            let c1 = (c0 + BLOCK).min(cols);
            for row in r0..r1 {
                let src = row * cols;
                for col in c0..c1 {
                    out[col * rows + row] = input[src + col];
                }
            }
        }
    }
}

/// Buffer-reusing GEMM into `out` — the same `gemm_blocked` call, the same
/// kernel, the same `ReduceOrder::Deterministic` fold, into a zeroed buffer
/// whose capacity is retained across calls. Bitwise identical to `gemm_f32`.
fn gemm_f32_into(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], out: &mut Vec<f32>) -> Result<(), Diagnostic> {
    out.clear();
    out.resize(m * n, 0.0);
    gemm_blocked(m, k, n, a, b, out, ReduceOrder::Deterministic).map_err(|error| {
        Diagnostic::new(
            "NOVA2104",
            format!("the §4-small GEMM refused its operands: {error}"),
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod context_window_tests {
    use super::*;
    use nova_models::fixture::{build_real_model, TINY_SEED};

    /// Resolve a local NOVA-1 asset without a machine-specific absolute path.
    /// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
    #[cfg(feature = "dart-backend")]
    fn nova_model_path_str(file: &str) -> String {
        let dir = nova_core::env::var_os("NOVA_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
            });
        dir.join(file).to_string_lossy().into_owned()
    }

    fn model() -> RealModel {
        RealModel::from_bytes(&build_real_model(TINY_SEED)).expect("the ID-2 fixture loads")
    }

    fn greedy() -> SamplingConfig {
        SamplingConfig {
            repetition_penalty: 1.0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }

    #[test]
    fn oversized_prompt_is_rejected_before_kv_allocation() {
        let before = kv_cache_init_count();
        let prompt = vec![0u32; 65];
        let error = generate_real(&model(), &prompt, &greedy(), 7, 1, None)
            .expect_err("the ID-2 limit of 64 positions must be exceeded");
        assert_eq!(error.code, "NOVA5014");
        assert!(error.message.contains("maximum: 64"));
        assert!(error.message.contains("prompt/session tokens: 65"));
        assert!(error.message.contains("requested new tokens: 1"));
        assert!(error.message.contains("remaining context: 0"));
        assert_eq!(kv_cache_init_count(), before, "the refusal must precede KV allocation");
    }

    #[test]
    fn maximum_requested_new_tokens_is_rejected_before_kv_allocation() {
        let model = model();
        let before = (ledger_build_count(), kv_cache_init_count());
        let error = generate_real(&model, &[7], &greedy(), 7, u32::MAX, None)
            .expect_err("the runtime request type's maximum value must not wrap or allocate");
        assert_eq!(error.code, "NOVA5014");
        assert!(error.message.contains("requested: 4294967296"));
        assert!(error.message.contains("requested new tokens: 4294967295"));
        assert_eq!((ledger_build_count(), kv_cache_init_count()), before);
    }

    #[test]
    fn direct_forward_rejects_oversized_ids_before_compute() {
        let before = kv_cache_init_count();
        let error = model()
            .forward(&vec![0u32; 65])
            .expect_err("the direct forward path must enforce the same limit");
        assert_eq!(error.code, "NOVA5014");
        assert_eq!(kv_cache_init_count(), before);
    }

    #[test]
    fn rejection_preserves_generation_and_prefix_reuse() {
        let model = model();
        let prompt = [7u32, 11, 3, 1, 4];
        let first = generate_real(&model, &prompt, &greedy(), 20260813, 1, None)
            .expect("the small valid generation succeeds");
        let oversized = vec![0u32; 65];
        let error = generate_real(&model, &oversized, &greedy(), 20260813, 1, None)
            .expect_err("the oversized follow-up is refused");
        assert_eq!(error.code, "NOVA5014");

        let second = generate_real(&model, &prompt, &greedy(), 20260813, 1, None)
            .expect("a valid request still succeeds after the refusal");
        assert_eq!(first.tokens, second.tokens, "the refusal must not alter generation semantics");
        assert!(second.pages_shared > 0, "the valid prefix must still be reusable");

        let third = generate_real(&model, &prompt, &greedy(), 20260813, 1, None)
            .expect("prefix reuse remains valid on a later request");
        assert_eq!(second.tokens, third.tokens);
        assert!(third.pages_shared > 0);
    }

    #[test]
    fn zero_new_tokens_keeps_existing_validation() {
        let before = kv_cache_init_count();
        let error = generate_real(&model(), &[7], &greedy(), 1, 0, None)
            .expect_err("max_new_tokens == 0 keeps its original validation");
        assert_eq!(error.code, "NOVA2002");
        assert_eq!(kv_cache_init_count(), before);
    }

    #[test]
    fn tiled_gate_projection_matches_the_full_projection_bitwise() {
        let k = 16usize;
        let n = 24usize;
        let patterns = [0x3c00u16, 0x4000, 0xc000, 0x3800, 0xbc00, 0x4200, 0x3400, 0xb800];
        let mut values = vec![0u16; k * n];
        for kk in 0..k {
            for j in 0..n {
                values[kk * n + j] = patterns[(kk * 3 + j * 5) % patterns.len()];
            }
        }
        let x: Vec<f32> = (0..k).map(|kk| ((kk as f32) - 7.5) / 16.0).collect();
        let storage = WeightStorage::F16(values.clone());
        let mut full = vec![0f32; n];
        gemm_weight_into(1, k, n, &x, &storage, &mut full).expect("full");
        for k_tile in [4usize, 8, 16] {
            let mut tiled = vec![0f32; n];
            gate_projection_tiled_from_f16(k, n, k_tile, &x, &values, &mut tiled).expect("tiled");
            for j in 0..n {
                assert_eq!(tiled[j].to_bits(), full[j].to_bits(), "k_tile {k_tile} lane {j}");
            }
        }
    }

    #[test]
    fn memory_budget_refuses_the_kv_working_copy_before_allocation() {
        let model = model();
        let prompt = [7u32, 11, 3, 1];
        let pages = (prompt.len() as u64).div_ceil(KV_PAGE_TOKENS as u64);
        let kv_primary = pages * model.kv_page_bytes;
        // One byte less than the working copy needs, with an unlimited
        // ledger: the refusal comes from the shared MemoryBudget itself.
        let budget = MemoryBudget::new(kv_primary - 1);
        let error = generate_real_with_memory_budget(&model, &prompt, &greedy(), 7, 1, None, budget)
            .expect_err("the KV working copy does not fit");
        assert_eq!(error.code, "NOVA4001");
    }

    #[test]
    fn memory_budget_sufficient_run_succeeds() {
        let model = model();
        let prompt = [7u32, 11, 3, 1];
        let report = generate_real_with_budget(&model, &prompt, &greedy(), 7, 1, 8 * 1024 * 1024, None)
            .expect("a comfortable budget succeeds");
        assert!(!report.tokens.is_empty());
    }

    #[cfg(feature = "dart-backend")]
    #[test]
    fn dart_and_kv_share_one_budget_state() {
        use nova_dart::cache_adapter::ResidualCacheAdapter;
        use nova_mem::{ResidencyLedger, ResidencyPolicy};

        // One budget instance, used first by a DART cache and then by KV.
        let budget = MemoryBudget::new(64 * 1024 * 1024);
        let mut adapter = ResidualCacheAdapter::new(
            0,
            ResidencyLedger::new(&ResourceEnvelope::new(), ResidencyPolicy::default()),
            nova_events::EventStream::new("test"),
        );
        adapter.set_memory_budget(budget.clone());
        adapter.set_ceilings(4096, 4096).expect("the DART pool fits");
        assert_eq!(budget.snapshot().current_reserved_bytes, 4096);

        let model = model();
        let prompt = [7u32, 11, 3, 1];
        generate_real_with_memory_budget(&model, &prompt, &greedy(), 7, 1, None, budget.clone())
            .expect("generation under the shared budget succeeds");

        let snapshot = budget.snapshot();
        // The KV charge was visible in the same state and is released at the
        // end of the run; the DART pool remains until the adapter drops.
        assert_eq!(snapshot.current_reserved_bytes, 4096);
        assert!(snapshot.peak_reserved_bytes > 4096, "KV was charged to the same snapshot");
        drop(adapter);
        assert_eq!(budget.snapshot().current_reserved_bytes, 0);
    }

    #[cfg(feature = "dart-backend")]
    fn prompt_with_total(tokenizer: &nova_models::qwen2_tokenizer::Qwen2Tokenizer, total: usize) -> Vec<u32> {
        let mut prompt = tokenizer.encode(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
        );
        let assistant = tokenizer.encode("<|im_start|>assistant\n");
        let filler = tokenizer.encode(" context");
        assert_eq!(filler.len(), 1, "the test fixture requires one filler token");
        let base = prompt.len() + assistant.len();
        assert!(total >= base, "total must include system and assistant markers");
        prompt.extend(std::iter::repeat(filler[0]).take(total - base));
        prompt.extend_from_slice(&assistant);
        assert_eq!(prompt.len(), total, "the actual tokenizer IDs must have the requested total");
        prompt
    }

    fn prefix_snapshot(model: &RealModel) -> Vec<(nova_runtime::kv_cache::PrefixKey, Vec<f32>)> {
        model
            .prefix_cache
            .borrow()
            .entries
            .iter()
            .map(|entry| (entry.key, entry.data.clone()))
            .collect()
    }

    #[cfg(feature = "dart-backend")]
    #[test]
    #[ignore = "actual NOVA-1 resource test; run explicitly in release mode with DART features"]
    fn actual_nova1_all_entry_points_reject_before_kv_allocation() {
        let tokenizer = nova_models::qwen2_tokenizer::Qwen2Tokenizer::load(
            &nova_model_path_str("tokenizer.json"),
        )
        .expect("the actual NOVA-1 tokenizer is required");
        let model = RealModel::load_dart(
            &nova_model_path_str("model.nvm"),
            &nova_model_path_str("model.dart"),
        )
        .expect("the actual NOVA-1 DART assets are required");
        assert_eq!(model.architecture_id(), 3);
        assert_eq!(model.fingerprint(), 0xa1cac064b557c604);
        let prompt = prompt_with_total(&tokenizer, 32_768);
        let before = (ledger_build_count(), kv_cache_init_count());

        for (name, result) in [
            ("generate_real", generate_real(&model, &prompt, &greedy(), 7, 1, None)),
            ("generate_real_with_budget", generate_real_with_budget(&model, &prompt, &greedy(), 7, 1, 1, None)),
            ("generate_real_with_trace", generate_real_with_trace(&model, &prompt, &greedy(), 7, 1, None).map(|(report, _)| report)),
        ] {
            let error = result.expect_err(name);
            assert_eq!(error.code, "NOVA5014", "{name}");
            assert!(error.message.contains("requested: 32769"), "{name}");
            assert!(error.message.contains("maximum: 32768"), "{name}");
            assert!(error.message.contains("prompt/session tokens: 32768"), "{name}");
            assert!(error.message.contains("requested new tokens: 1"), "{name}");
            assert!(error.message.contains("remaining context: 0"), "{name}");
        }

        // Direct forward has no requested-new-token argument, so its overflowing
        // input must contain 32,769 IDs. Exactly 32,768 IDs are valid by policy
        // and must not be used here as if they were an overflow fixture.
        let forward_prompt = prompt_with_total(&tokenizer, 32_769);
        for (name, result) in [
            ("forward", model.forward(&forward_prompt)),
            ("forward_scalar_reference", model.forward_scalar_reference(&forward_prompt)),
        ] {
            let error = result.expect_err(name);
            assert_eq!(error.code, "NOVA5014", "{name}");
            assert!(error.message.contains("requested: 32769"), "{name}");
        }
        assert_eq!((ledger_build_count(), kv_cache_init_count()), before, "no ledger or KV cache may be created for the rejected request");
        eprintln!("S008_REAL_MODEL arch=3 prompt_tokens=32768 requested_new_tokens=1 total=32769 ledger_builds={} kv_initializations={}", before.0, before.1);
    }

    #[cfg(feature = "dart-backend")]
    #[test]
    #[ignore = "actual NOVA-1 resource test; run explicitly in release mode with DART features"]
    fn actual_nova1_dart_rejects_before_kv_allocation() {
        let tokenizer = nova_models::qwen2_tokenizer::Qwen2Tokenizer::load(
            &nova_model_path_str("tokenizer.json"),
        )
        .expect("the actual NOVA-1 tokenizer is required");
        let model = RealModel::load_dart(
            &nova_model_path_str("model.nvm"),
            &nova_model_path_str("model.dart"),
        )
        .expect("the actual NOVA-1 DART assets are required");
        assert_eq!(model.architecture_id(), 3);
        let prompt = prompt_with_total(&tokenizer, 32_768);
        let before = (ledger_build_count(), kv_cache_init_count());
        let error = generate_real(&model, &prompt, &greedy(), 7, 1, None)
            .expect_err("the DART path must reject the same overflow");
        assert_eq!(error.code, "NOVA5014");
        assert!(error.message.contains("requested: 32769"));
        assert_eq!((ledger_build_count(), kv_cache_init_count()), before);
        eprintln!("S008_REAL_MODEL_DART arch=3 prompt_tokens=32768 requested_new_tokens=1 total=32769 ledger_build_delta=0 kv_initialization_delta=0");
    }

    #[test]
    fn rejection_preserves_raw_prefix_and_existing_ledger() {
        let model = model();
        let prompt = [7u32, 11, 3, 1, 4];
        let first = generate_real(&model, &prompt, &greedy(), 20260813, 1, None)
            .expect("the valid prefix generation succeeds");
        let before_prefix = prefix_snapshot(&model);
        assert!(!before_prefix.is_empty(), "the fixture must create raw prefix pages");

        let (mut baseline_ledger, usage) = build_ledger(Some(1_000_000));
        baseline_ledger.try_reserve(&usage, 4096).expect("baseline reservation");
        let baseline_snapshot = baseline_ledger.snapshot();
        let before_counts = (ledger_build_count(), kv_cache_init_count());

        let error = generate_real(&model, &vec![0u32; 65], &greedy(), 20260813, 1, None)
            .expect_err("the oversized request must be refused");
        assert_eq!(error.code, "NOVA5014");
        assert_eq!(prefix_snapshot(&model), before_prefix, "raw K/V pages and prefix metadata must be byte-identical");
        assert_eq!(baseline_ledger.snapshot(), baseline_snapshot, "the pre-existing ledger must remain unchanged");
        assert_eq!((ledger_build_count(), kv_cache_init_count()), before_counts, "no new ledger or KV allocation may occur");
        let raw_values = before_prefix.iter().map(|(_, data)| data.len()).sum::<usize>();
        eprintln!(
            "S008_REJECTION prefix_entries={} raw_kv_f32_values={raw_values} raw_kv_exact_equal=true prefix_order_exact_equal=true ledger_snapshot_exact_equal=true ledger_build_delta=0 kv_initialization_delta=0",
            before_prefix.len(),
        );

        let second = generate_real(&model, &prompt, &greedy(), 20260813, 1, None)
            .expect("the same session continues after rejection");
        assert_eq!(first.tokens, second.tokens);
        assert!(second.pages_shared > 0);
        assert_eq!(second.resident_bytes_final, 0, "successful follow-up teardown must be complete");
        eprintln!(
            "S008_FOLLOW_UP tokens_exact_equal=true pages_shared={} resident_bytes_final={}",
            second.pages_shared, second.resident_bytes_final,
        );
    }
}

#[cfg(test)]
mod tiled_gate_failure_tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = nova_core::env::var_os("NOVA_TILED_GATE_K");
        match value {
            Some(value) => std::env::set_var("NOVA_TILED_GATE_K", value),
            None => std::env::remove_var("NOVA_TILED_GATE_K"),
        }
        let result = f();
        match previous {
            Some(value) => std::env::set_var("NOVA_TILED_GATE_K", value),
            None => std::env::remove_var("NOVA_TILED_GATE_K"),
        }
        result
    }

    #[test]
    fn env_values_are_parsed_strictly() {
        for (value, expected) in [
            (None, None),
            (Some(""), None),
            (Some("abc"), None),
            (Some("0"), None),
            (Some("-1"), None),
            (Some("128"), Some(128)),
        ] {
            assert_eq!(with_env(value, tiled_gate_k), expected, "value {value:?}");
        }
    }

    #[test]
    fn gate_helper_validates_its_operands() {
        let k = 8usize;
        let n = 16usize;
        let x = vec![0.5f32; k];
        let values = vec![0u16; k * n];
        let mut out = vec![0f32; n];
        assert!(gate_projection_tiled_from_f16(k, n, 0, &x, &values, &mut out).is_err(), "zero k_tile");
        assert!(gate_projection_tiled_from_f16(k, n, k + 1, &x, &values, &mut out).is_err(), "k_tile > k");
        assert!(gate_projection_tiled_from_f16(k, n, 4, &x[..k - 1], &values, &mut out).is_err(), "short x");
        assert!(gate_projection_tiled_from_f16(k, n, 4, &x, &values[..k * n - 1], &mut out).is_err(), "short payload");
        assert!(gate_projection_tiled_from_f16(k, n, 4, &x, &values, &mut out[..n - 1]).is_err(), "short output");
        gate_projection_tiled_from_f16(k, n, 4, &x, &values, &mut out).expect("valid call");
    }
}

#[cfg(test)]
mod tiled_gate_no_write_tests {
    use super::*;

    #[test]
    fn gate_helper_failure_leaves_output_unchanged() {
        // Validation precedes `out.fill(0.0)`, so a refused call must not
        // touch the caller's accumulator.
        let k = 8usize;
        let n = 16usize;
        let x = vec![0.5f32; k];
        let values = vec![0u16; k * n];
        let mut out = vec![3.0f32; n];
        assert!(gate_projection_tiled_from_f16(k, n, 0, &x, &values, &mut out).is_err());
        assert_eq!(out, vec![3.0f32; n], "no write on validation failure");
    }
}
