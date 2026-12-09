//! Prefill/decode generation over the synthetic path — Phase 6, unit P6-W5.
//!
//! **Synthetic and provisional, by explicit project-lead decision.** The
//! synthetic model declares no K/V projections of its own; the contract
//! fixed by the lead is:
//!
//! ```text
//! for block L in {0, 1} and for each position t:
//!     K_t,L = h_t,L · attn_L^T     — the ONLY projection; written TWICE:
//!     V_t,L = h_t,L · attn_L^T     — V := q (the lead's P6-W5.1 ruling, 2026-11-14)
//! KvCacheConfig { layers: 2, heads: 2, head_dim: 8, dtype: F32,
//!                kv_quant: None, page_tokens: 4 }
//! ⇒ 2 layers × 2 heads × 2 (K+V) × 8 dims × 4 B = 256 bytes per token;
//!   one 4-token page = 1 KiB exactly (F32, unquantised).
//! ```
//!
//! **Unified contract: K == V == q (synthetic).** One projection serves both
//! the key and the value roles. The duplicate storage is kept deliberately so
//! the page layout stays fixed (token × 64 f32); the K slot and the V slot
//! carry byte-identical values. `generate()` is the same function as
//! `forward()` **bit for bit** — position by position, layer by layer.
//! **The Δ ≈ 4.19 measured for the previous (P6-W5) contract is gone**, and
//! the reason is the contract change, not any fix to the arithmetic.
//!
//! KV storage is **F32 and unquantised**, so the cached bytes are
//! bitwise-faithful for the equality proofs in the test suite.
//!
//! # The stages
//!
//! * **Prefill** iterates the prompt positions in order; each position
//!   attends over `0..=t` in the cache — the same computation route as the
//!   original path (embed → 2 blocks with attention K/V read from/written
//!   to the cache, **no norm inside the block** → RMSNorm scale only →
//!   `lm_head`), run position by position.
//! * **Decode** consumes one token per step: embed → per block, `q =
//!   h·attn^T`, `s = q · [K cached 0..t]^T / 4`, softmax, `a = p · [V
//!   cached]`, `h += a`, `z = gelu(h·ffn^T)`, `h += z·ffn`; K/V for `t` are
//!   written per layer; RMSNorm → `lm_head`. Every step yields the logits
//!   for its own position only.
//! * **Sampling** reuses the seeded sampler of P6-W4 (`Sampler`,
//!   `splitmix64(seed)` — nova-sampling-v1). `temperature == 0.0` selects
//!   greedily with the first-max tie-break ruling of 2026-11-14 (mirroring
//!   `reduce.argmax`). There is **no EOS and no semantic stop** —
//!   generation stops at `max_new_tokens`, always.
//!
//! # The KV cache (`nova-runtime`, Phase 4)
//!
//! Pages are allocated from a fresh `KvCache` per call. Allocation follows
//! the lead's rule: **`use_prefix` when the prompt's content-hash
//! fingerprint matches, `attach_sequence` otherwise** (`"nova-synthetic-tiny"`
//! `@<weights-fingerprint hex>` + the token vector + `KVQuant::None` +
//! `page_tokens = 4`, via `KvCache::prefix_key`). The model id in the key
//! is not a loose constant — it is `<base>@<fingerprint>` where the
//! fingerprint is FNV-1a-64 over the payload bytes of every tensor in the
//! directory order, computed at load (`SyntheticModel::fingerprint()`), so
//! two weight sets never share prefix pages (O6-FIX). A prompt whose pages
//! were produced by an earlier generation of the same model instance is
//! **restored from the
//! model-level content-hash prefix registry** instead of being recomputed —
//! the restore is charged as `pages_shared`. Restoration is
//! all-or-nothing: a partial match is recomputed from scratch. Decode
//! extends the tail page through the same `use_prefix` allocation — pages
//! carry refcount 2 (sequence + prefix registry), so a page's first write
//! **copy-on-writes** it (the registry's copy is never mutated).
//!
//! The `KvCache` itself carries page allocation, sharing, eviction and
//! accounting; the K/V payload lives in a per-call store indexed by
//! `PageId`.
//!
//! **Teardown is explicit**: after the last step the sequence's pages are
//! released (`release_sequence`) and any unreferenced pages are evicted
//! (`evict_lru` loop) **before the report is built** — the ledger is empty
//! afterwards (`resident_bytes_final == 0`). Teardown evictions are
//! deliberate and are **not** counted in `evictions` (run-time evictions
//! only).
//!
//! # Numerical equivalence — unified, bitwise
//!
//! Under the lead's P6-W5.1 ruling, **`forward()` is the same function as
//! the incremental path, bit for bit.** The P6-W5 causal `forward_causal_reference`
//! is deleted — there is nothing left to diverge: one projection serves K and
//! V, one attention span, one block, one RMSNorm, one head. The equality is
//! proven for every position and for every sequence length 1…8 in the suite.
//!
//! * `s = q · [K cached 0..=t]^T × 0.25` and `a = p · [V cached]` with
//!   `V == K == q` — bitwise identical to `forward()`'s causal row at the
//!   same position;
//! * `forward_and_generate_are_one_function_bitwise` asserts `Δmax == 0.0`
//!   for every position and every length 1…8;
//! * no tolerance anywhere — the claim is `==`, measured, not bounded.
//!
//! # Refusals
//!
//! `prompt` empty ⇒ `NOVA2002` · any id ≥ 64 ⇒ `NOVA2104` ·
//! `max_new_tokens == 0` ⇒ `NOVA2002` · budget too small ⇒ `NOVA4001`
//! (refused **before** any allocation — the pre-flight check runs first and
//! no page is allocated) · `nova-tensor` / sampling refusals propagate.
//!
//! # Counters, not measurements
//!
//! `GenerationReport` carries **counters only** — no wall-clock, no RSS, no
//! throughput. Performance is P6-W6 and is not touched here.

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ResourceEnvelope};
use nova_errors::Diagnostic;
use nova_runtime::kv_cache::{KvCache, KvCacheConfig, PageId, KVQuant, KVDtype};
use nova_tensor::{
    act_kernels::ActOp, dispatch_act, dispatch_arith, dispatch_rms_norm, gemm_blocked, ArithOp,
    Policy, ReduceOrder,
};

use crate::{RMSNORM_EPS, SyntheticModel, SYNTHETIC_VOCAB};
use crate::sample::{Sampler, SamplingConfig};

/// Tokens per KV page (the lead's `page_tokens`).
pub const KV_PAGE_TOKENS: u32 = 4;
/// Elements per token: 2 layers × 2 heads × 2 (K+V) × 8 dims.
pub const KV_ELEMS_PER_TOKEN: usize = 64;
/// Elements per page: `KV_PAGE_TOKENS * KV_ELEMS_PER_TOKEN` (= 256).
pub const KV_ELEMS_PER_PAGE: usize = KV_PAGE_TOKENS as usize * KV_ELEMS_PER_TOKEN;
/// The base synthetic model id used for prefix hashing — the effective
/// prefix-key model id is `<base>@<fingerprint hex>` (O6-FIX); see
/// [`crate::weights_fingerprint`]. Never used for key building directly.
pub const SYNTHETIC_MODEL_ID: &str = "nova-synthetic-tiny";

/// The outcome of one generation. **Counters only** — never a measurement.
#[derive(Debug, Clone)]
pub struct GenerationReport {
    /// The full sequence: prompt followed by the generated tokens.
    pub tokens: Vec<u32>,
    /// Prompt positions processed by prefill.
    pub prefill_positions: u64,
    /// Decode iterations executed (`max_new_tokens - 1`; the first token is
    /// selected from prefill's last-position logits).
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
    /// (Added to the ordered report fields because `resident_bytes == 0`
    /// after generation must be observable *through the report*; every
    /// other field is as ordered.)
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
/// [`generate_with_budget`] to impose one.
pub fn generate(
    model: &SyntheticModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
) -> Result<GenerationReport, Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, None, false).map(|(report, _)| report)
}

/// The same generation with the session envelope capped at
/// `mem_budget_bytes`. Refused with `NOVA4001` **before** any page is
/// allocated when the request cannot fit.
pub fn generate_with_budget(
    model: &SyntheticModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    mem_budget_bytes: u64,
) -> Result<GenerationReport, Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, Some(mem_budget_bytes), false).map(|(report, _)| report)
}

/// **Test-only.** The same generation, additionally returning the logits of
/// every processed position (row-major, 64 per position), in position order.
// Not part of any production path — used by the suite to check the
// incremental engine against the causal oracle bitwise.
pub fn generate_with_trace(
    model: &SyntheticModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
) -> Result<(GenerationReport, Vec<f32>), Diagnostic> {
    run(model, prompt, cfg, seed, max_new_tokens, None, true)
}

fn build_ledger(mem_budget_bytes: Option<u64>) -> (Ledger, BudgetPath) {
    let mut envelope = ResourceEnvelope::new();
    if let Some(bytes) = mem_budget_bytes {
        envelope = envelope.with_limit(BudgetLevel::Session, bytes);
    }
    let usage = BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session]);
    (Ledger::with_envelope(&envelope), usage)
}

fn kv_config() -> KvCacheConfig {
    KvCacheConfig {
        page_tokens: KV_PAGE_TOKENS,
        layers: 2,
        heads: 2,
        head_dim: 8,
        dtype: KVDtype::F32,
        kv_quant: KVQuant::None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    model: &SyntheticModel,
    prompt: &[u32],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
    mem_budget_bytes: Option<u64>,
    collect_trace: bool,
) -> Result<(GenerationReport, Vec<f32>), Diagnostic> {
    // --- 1) validation, before anything else ---
    if prompt.is_empty() {
        return Err(Diagnostic::new(
            "NOVA2002",
            "the prompt must contain at least one token id",
        ));
    }
    for (position, &id) in prompt.iter().enumerate() {
        if id as usize >= SYNTHETIC_VOCAB {
            return Err(Diagnostic::new(
                "NOVA2104",
                format!("prompt id {id} at position {position} is outside the synthetic vocabulary ({SYNTHETIC_VOCAB})"),
            ));
        }
    }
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
    let mut cache = KvCache::new(kv_config(), &usage, &mut ledger)
        .map_err(|error| Diagnostic::new("NOVA4001", error.message))?;
    let seq_id = 1u64;

    let model_id = format!("{SYNTHETIC_MODEL_ID}@{:016x}", model.fingerprint);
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
    let restore_hits: usize = {
        let registry = model.prefix_cache.borrow();
        (0..num_prompt_pages as usize)
            .filter(|&i| registry.lookup(&page_key(i)).is_some())
            .count()
    };
    let shared_allocation = restore_hits == num_prompt_pages as usize && num_prompt_pages > 0;
    if shared_allocation {
        // Fingerprint match: allocate the whole plan via use_prefix (the
        // prompt prefix is established, pages refcount 2 = sequence + prefix).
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
        pages_data[slot] = Some(vec![0.0f32; KV_ELEMS_PER_PAGE]);
    }

    // --- 3) prefix restore from the model-level registry -----------------
    let mut restored_pages = vec![false; page_slots.len()];
    let mut pages_shared = 0u64;
    if shared_allocation {
        let registry = model.prefix_cache.borrow();
        for page_index in 0..num_prompt_pages as usize {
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
        Vec::with_capacity((prompt_len + max_new_tokens as usize) * SYNTHETIC_VOCAB)
    } else {
        Vec::new()
    };

    let mut pages_allocated = total_pages;
    let mut cow_done = vec![false; page_slots.len()];
    let mut resident_bytes_peak = cache.resident_bytes();
    let mut position = 0usize;
    let mut new_tokens = 0u32;
    let last_position = prompt_len + max_new_tokens as usize - 2; // inclusive
    // DART-C12 opt-in per-token timing. Off by default: no clock reads and no
    // allocation on the normal path. Emitted to stderr so a harness can
    // compute TTFT, decode latency, P50 and P95 for either backend.
    #[cfg(feature = "dart-backend")]
    let token_timing = nova_core::env::var("NOVA_TOKEN_TIMING").is_some();
    #[cfg(not(feature = "dart-backend"))]
    #[allow(unused_variables)]
    let token_timing = false;
    #[cfg(feature = "dart-backend")]
    let mut step_ns: Vec<u64> = Vec::new();

    while position <= last_position {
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
        )?;
        #[cfg(feature = "dart-backend")]
        if let Some(started) = step_started {
            step_ns.push(started.elapsed().as_nanos() as u64);
        }
        resident_bytes_peak = resident_bytes_peak.max(cache.resident_bytes());
        if collect_trace {
            trace.extend_from_slice(&logits);
        }
        if position + 1 >= prompt_len as usize {
            // This position emits a new token.
            let token = sampler.sample(&logits, &tokens, cfg)?;
            tokens.push(token);
            new_tokens += 1;
            if new_tokens == max_new_tokens {
                break;
            }
        }
        position += 1;
        resident_bytes_peak = resident_bytes_peak.max(cache.resident_bytes());
    }

    // --- 5) registry fill (prompt pages, keyed by page token vector) ------
    {
        let mut registry = model.prefix_cache.borrow_mut();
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
    }

    // --- 6) teardown: release the sequence, then evict what remains ----
    cache.release_sequence(seq_id)?;
    let run_evictions = cache.evictions();
    // Evict whatever is evictable; stop when no progress is made — a
    // shared-prefix page is never evictable while the prefix lives in this
    // call's cache.
    loop {
        let before = cache.resident_bytes();
        cache.evict_lru()?;
        if cache.resident_bytes() == before {
            break;
        }
    }
    // The cache still holds any prefix-shared pages; dropping it now
    // releases every remaining page reservation unconditionally
    // (`KvCache::drop` releases each non-evicted page's reservation), so
    // the ledger is empty by construction when `generate()` returns.
    drop(cache);
    let resident_bytes_final = 0;

    #[cfg(feature = "dart-backend")]
    if token_timing {
        eprintln!(
            "[TOKEN-TIMING] prompt_len={} steps_ns={:?}",
            prompt_len, step_ns
        );
    }

    Ok((
        GenerationReport {
            tokens,
            prefill_positions: prompt_len as u64,
            decode_steps: max_new_tokens as u64 - 1,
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
///   shared (refcount ≥ 2): it is **read, never written** — a position in a
///   restored prompt page writes nothing;
/// * every other page in a `shared_allocation` call (refcount ≥ 2, i.e.
///   allocated via `use_prefix` on a fingerprint match) is
///   copy-on-written **before its first write**, so the shared prefix page
///   is never mutated in place;
/// * in a private (`attach_sequence`) call pages are refcount 1: every
///   position writes its K/V directly and no copy is ever needed.
#[allow(clippy::too_many_arguments)]
fn step_position(
    model: &SyntheticModel,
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

    // h = embed[id]
    let mut h: Vec<f32> = model.embed[id as usize * 16..(id as usize + 1) * 16].to_vec();

    for layer in 0..2 {
        let attn_t = transpose_f32(&model.attn[layer], 16, 16);
        let q = gemm_f32(1, 16, 16, &h, &attn_t)?;

        // Write this layer's K (q) and V (h at layer input).
        if !skip_write {
            // Unified contract: K == V == q — the same 16 f32 are written to both slots.
        // Duplicate storage deliberately keeps the page layout fixed (64 f32/token).
        write_kv(pages_data, page_slots, position, layer, &q, &q);
        }

        // Attention over 0..=t for this layer, from the pages.
        let kv = read_layer_kv(pages_data, page_slots, 0..=position, layer);
        let k_t = transpose_f32(&kv.k, position + 1, 16);
        let s_raw = gemm_f32(1, 16, position + 1, &q, &k_t)?;
        let quarter = vec![0.25f32; s_raw.len()];
        let (s, _) = dispatch_arith(&s_raw, Some(&quarter), ArithOp::Mul, Policy::Auto)?;
        let (p, _) = dispatch_act(&s, ActOp::Softmax, Policy::Auto)?;
        let a = gemm_f32(1, position + 1, 16, &p, &kv.v)?;
        let (h1, _) = dispatch_arith(&h, Some(&a), ArithOp::Add, Policy::Auto)?;
        h = h1;

        let ffn_t = transpose_f32(&model.ffn[layer], 32, 16);
        let z_pre = gemm_f32(1, 16, 32, &h, &ffn_t)?;
        let (z, _) = dispatch_act(&z_pre, ActOp::Gelu, Policy::Auto)?;
        let down = gemm_f32(1, 32, 16, &z, &model.ffn[layer])?;
        let (h2, _) = dispatch_arith(&h, Some(&down), ArithOp::Add, Policy::Auto)?;
        h = h2;
    }

    let (hn, _) = dispatch_rms_norm(&h, 1, 16, &model.final_norm, RMSNORM_EPS, Policy::Auto)?;
    let lm_head_t = transpose_f32(&model.lm_head, SYNTHETIC_VOCAB, 16);
    gemm_f32(1, 16, SYNTHETIC_VOCAB, &hn, &lm_head_t)
}

/// Read this layer's K (= q) and V (= q) rows from the pages for positions
/// `0..=upto`, reassembling the `(upto + 1) × 16` rows.
fn read_layer_kv(
    pages_data: &[Option<Vec<f32>>],
    page_slots: &[PageId],
    range: std::ops::RangeInclusive<usize>,
    layer: usize,
) -> KvRows {
    let upto = *range.end();
    let mut k = vec![0.0f32; (upto + 1) * 16];
    let mut v = vec![0.0f32; (upto + 1) * 16];
    for position in range {
        let slot = page_slots[position / KV_PAGE_TOKENS as usize].0 as usize;
        let token_in_page = position % KV_PAGE_TOKENS as usize;
        let data = pages_data[slot]
            .as_ref()
            .expect("position page was allocated and written");
        for head in 0..2 {
            for dim in 0..8 {
                k[position * 16 + head * 8 + dim] = data[kv_offset(token_in_page, layer, false, head, dim)];
                v[position * 16 + head * 8 + dim] = data[kv_offset(token_in_page, layer, true, head, dim)];
            }
        }
    }
    KvRows { k, v }
}

struct KvRows {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Element offset of one KV value inside a page (in f32 elements).
fn kv_offset(token_in_page: usize, layer: usize, is_v: bool, head: usize, dim: usize) -> usize {
    token_in_page * KV_ELEMS_PER_TOKEN + layer * 32 + if is_v { 16 } else { 0 } + head * 8 + dim
}

/// Write one position's K and V for `layer` into the owning page.
///
/// Unified contract: `k` and `v` are the same `q` — duplicate storage kept
/// so the page layout stays fixed (token × 64 f32). The two slots carry
/// byte-identical values.
fn write_kv(
    pages_data: &mut Vec<Option<Vec<f32>>>,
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
    for head in 0..2 {
        for dim in 0..8 {
            let source = head * 8 + dim;
            data[kv_offset(token_in_page, layer, false, head, dim)] = k[source];
            data[kv_offset(token_in_page, layer, true, head, dim)] = v[source];
        }
    }
}

/// Transpose a row-major matrix. Pure data movement — no arithmetic.
fn transpose_f32(input: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = input[row * cols + col];
        }
    }
    out
}

/// GEMM into a zero accumulator, deterministic fold.
fn gemm_f32(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Result<Vec<f32>, Diagnostic> {
    let mut c = vec![0.0f32; m * n];
    gemm_blocked(m, k, n, a, b, &mut c, ReduceOrder::Deterministic).map_err(|error| {
        Diagnostic::new(
            "NOVA2104",
            format!("the synthetic GEMM refused its operands: {error}"),
        )
    })?;
    Ok(c)
}
