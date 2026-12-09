# MEMORY_ENGINE_SPEC — NOVA AI Memory Engine

**Document ID:** NOVA-MEM-001
**Version:** 0.1 (Phase 0)
**Status:** Ratified — project lead, 2026-11-14. *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
**Date:** 2026-11-13
**Depends on:** `PROJECT_SPEC.md` (§5.6 M1–M7, §6 N4–N6, §7.1), `ARCHITECTURE.md` (§3.2, §6, §8), `decisions/ADR-0004`, `decisions/ADR-0009`, `decisions/ADR-0013`
**Related ADRs:** ADR-0004 (memory management algorithms) · ADR-0009 (versioning policy) · ADR-0013 (NOVA IR central contract) · ADR-0018 (agent session model) · ADR-0021 (unified type system) · ADR-0026 (AI model / agent host / NOVA separation)

> **Phase-0 note.** This is a specification, not a report. It states no measured result: no throughput, no latency, no residency figure, no peak-RSS value, no proven capability. Research targets referenced here — for example running a 1 B-parameter INT4 model on a 4 GB device, or training entirely within 4 GB — remain targets until measured. The engine described here provides **memory budgeting, memory-pressure management and safe failure**. It does **not** prevent out-of-memory exhaustion in general; see §4.5.

## 1. Purpose and scope

The memory engine is the project-owned component that owns every byte the system allocates: allocators matched to lifetime classes, a hierarchical budget manager with pre-flight reservation, memory-pressure detection and degradation, a paged KV cache, demand-paged weight residency, activation-lifetime management, and allocator-level metrics.

In scope: allocation policy, budget accounting, reservation semantics, the structured failure path, KV-cache paging, weight streaming, activation lifetime and reuse, allocator metrics. Out of scope: tensor layout and kernel numerics (`TENSOR_ENGINE_SPEC.md`), model-container parsing (`MODEL_FORMAT_SPEC.md`), ABI and frame layout (`RUNTIME_SPEC.md`), and any language-level garbage-collection semantics — the no-collector rule is a language-level rule as well as an engine-level one.

| Requirement | Covered in |
|---|---|
| M1 arena (bump) allocation for transient data | §3.1 |
| M2 pool/slab allocation for reusable fixed-size buffers | §3.2 |
| M3 mmap-backed file-backed weight storage with lazy paging | §3.4, §7 |
| M4 hierarchical budget with pre-flight reservation | §4 |
| M5 paged KV cache with prefix sharing and quantised option | §6 |
| M6 activation checkpointing and in-place operations | §8 |
| M7 allocator metrics: count, bytes, peak, reuse ratio | §9 |

## 2. Memory model

The memory model is **explicit, budgeted, and deterministically owned**.

* **Explicit.** Every live byte is attributable to an owner. Allocation and release are explicit operations in the IR and in the engine; there is no implicit reclamation and no unreachable-memory collection.
* **Budgeted.** Every allocation is charged to a budget node before it is granted (§4). Bytes are not "requested and hoped for"; they are reserved or refused.
* **Deterministically owned.** The owner of a buffer is known from the IR's ownership rules and the engine's allocator bookkeeping. Two runs of the same validated IR against the same budget configuration allocate the same byte counts in the same places.

### 2.1 No garbage collector, and why
**The NOVA memory engine implements no tracing garbage collector, and NOVA has no language-level GC.** This is a hard rule. A collector would defeat the deterministic budget guarantees on which the project's RAM-constrained research targets depend: peak resident set size would become a function of collector heuristics and of allocation history rather than of the declared working set, and collection pauses would be inserted at points the program cannot predict and cannot budget for. It would also make the memory behaviour of the system a property of an implementation detail rather than of the request — exactly the property the agent-facing contract requires to be inspectable. The cost of the rule is accepted honestly: library and engine code must express lifetimes explicitly, enforced by the ownership rules and by review rather than by a runtime heuristic.
### 2.2 Deterministic Semantics vs Reproducible Execution
These are distinct properties, and the engine claims only the first.

| Property | Definition | Engine's obligation |
|---|---|---|
| **Deterministic Semantics** | The same inputs produce the same *defined outputs*. | Allocation order, arena address, pool reuse order and thread interleaving must not change the values an operation computes. A recycled buffer must be fully rewritten before it is read. |
| **Reproducible Execution** | The same inputs *and the same toolchain* produce byte-identical artefacts. | Strictly stronger: it additionally requires identical toolchain version, seeds, budget configuration, reduction-order mode and hardware profile. |

The engine provides the memory-side preconditions for both and asserts neither beyond them. In particular, it never claims that two different machines, or the same machine under different memory pressure, produce identical artefact bytes.

## 3. Allocator taxonomy

Four allocator families plus a stack and a scratch path, matched to lifetime classes. One facade, one accountant: every allocator reports to the budget accountant in §4, so accounting cannot drift between allocators.

| # | Allocator | Lifetime class | Mechanism |
|---|---|---|---|
| 3.1 | Bump arena | per-thread, per-module transient data | allocate-forward pointer, bulk reset, no per-object free |
| 3.2 | Slab / pool | reusable fixed-size buffers (activations) | free lists per size class, buffers recycled |
| 3.3 | Aligned allocation | SIMD-aligned buffers and descriptors | 64-byte alignment guarantee |
| 3.4 | File-backed weight arena | model weights | `mmap` of the `.nvm` file, lazy paging |
| 3.5 | Stack | call frames and small temporaries | bounded, growth by guard pages |
| 3.6 | Scratch allocator | transient working buffers inside a region | reusable block, released at region exit |
| 3.7 | Fallback path | allocation that no specialised path fits | general path, always accounted, never unaccounted |

**3.1 Bump arena.** One arena per thread per module. Allocation is a pointer increment; release is a bulk reset that invalidates every buffer in the arena. Long-lived data must never be allocated from an arena; arenas hold data whose lifetime is bounded by a region or module scope, and the ownership rules make that visible at authoring time.

**3.2 Slab / pool.** Free lists per size class, used for the reusable fixed-size buffers that dominate inference traffic: activation buffers, temporary KV staging buffers, dequantisation scratch. A buffer returned to a pool is *recycled, not zeroed*; correctness rests on the producer rewriting the region it publishes.

**3.3 Aligned allocation.** Allocations that require a specific alignment are served from a dedicated aligned path with a **64-byte** guarantee, matching the alignment used by the vectorised execution tiers and by tensor descriptors. Over-alignment requests are rounded up to the next supported boundary and the rounding is charged to the budget.

**3.4 File-backed weight arena.** Model weights are mapped from the `.nvm` container with `mmap`; pages are faulted in lazily as tensors are touched. Residency — not file size — is what the budget charges (§7).

**3.5 Stack.** Bounded call stacks with guard pages. Stack growth is charged to the owning budget node so stack use cannot escape accounting. Stack overflow is a structured fault (§10), not silent corruption.

**3.6 Scratch allocator.** Per-region working memory: a region reserves one scratch block up front, sized by the region's declared working set, and releases it at region exit. Used by kernels that need a temporary not worth a dedicated pool class.

**3.7 Fallback path.** Any allocation no specialised path can serve falls through to a general path, which is **still metered**: charged to the budget, counted in the metrics, and subject to the same reservation rules. The fallback exists to avoid failure on an unexpected shape, not to create an unaccounted path. Whether it is permitted inside a strictly budgeted workload is an open question (§11).

## 4. Memory budgeting

### 4.1 Budget hierarchy
Budgets are hierarchical, and every node inherits the ceiling of its parent.

| Level | Scope | Typical owner |
|---|---|---|
| process | whole runtime instance | session manager |
| session | one agent session | request handler |
| model | one loaded model artefact | inference / training engine |
| layer | one transformer layer | model executor |
| operation | one IR operation | tensor engine kernel |

A reservation is granted only if **every** level on the path can accommodate it. A refusal at any level refuses the whole request.

### 4.2 Pre-flight reservation semantics
1. The operation computes its required byte count from the IR's declared shapes and the engine's layout rules. The count is a function of the request, not of the machine's current free memory.
2. The operation **reserves before it touches memory**. No byte is written, mapped or faulted before the reservation is granted.
3. If the reservation cannot be granted at any level, **the operation does not begin** and returns a structured error (§4.4).
4. The reservation is released when the operation completes and reconciled against actual consumption; the difference returns to the parent node.
5. A granted reservation is *authoritative for that operation*: the operation must not exceed it. Exceeding a granted reservation is a defect, detected by accounting reconciliation and reported as such.

This ordering is what makes the failure informative: the refusal names the operation and the bytes, instead of surfacing later as an ambiguous allocation failure.

### 4.3 Charging rules
* Bytes are charged to the **node that requested them** and propagate upward as committed usage.
* Pooled buffers are charged when first reserved into a pool class, not on every reuse; reuse is a reuse ratio, not a new charge.
* File-backed weight pages are charged as they become resident.
* KV pages are charged to the session node owning the sequence; shared pages are charged once, to the physical owner (§6.5).
* Reserved-but-unused bytes are visible to the parent as committed usage until released, so a leak appears as budget divergence rather than as silent growth.

### 4.4 The structured budget error
Budget refusal is a value, not an abort:

```
OutOfBudget {
  code:            "NOVA4xxx",        // family: ownership / memory / budgets
  kind:            "OutOfBudget",
  path:            ["process", "session", "model", "layer", "op"],
  failed_level:    "op",               // the budget level that refused the request
  requested_bytes: 1048576,
  available_bytes: 262144,
  reserved_bytes:  524288,
  allocation_kind: "scratch",          // arena|pool|aligned|file_backed|paged|stack|scratch
  request_id:      "…",
  message:         "…"
}
```

The error carries **requested versus available bytes** and **the budget path that failed**, so a consumer can decide whether to retry smaller, request a larger session budget, or refuse. Exact code allocation within the `NOVA4xxx` family is pending `AGENT_ERROR_CODES.md`; the family assignment is normative here.

### 4.5 What is and is not promised about OOM
**For a workload that operates within a declared budget, the engine's design intent is that no OOM kill occurs on account of a budget refusal.** Budget exhaustion is detected at reservation time and reported as the structured `OutOfBudget` error before the allocation is attempted, so the refusal path itself does not consume the memory it could not afford, and it does not terminate the process.

This is a statement about the reservation discipline, **not a promise that out-of-memory exhaustion can be prevented**. Exhaustion cannot be prevented in general; it can only be **budgeted, detected and handled**. Concretely:

* A workload that exceeds its budget in a way the reservations did not cover — a kernel touching memory outside its reservation, or an accounting defect — may still be terminated by the operating system.
* A process co-resident with other memory-hungry workloads can be killed externally regardless of NOVA's accounting.
* The engine's accounting is an *engine-level* view; the process-level resident set size is a separate observation (§5.1), and the two are published together rather than conflated.

The engine therefore guarantees **safe, structured failure on budget refusal** and makes no claim of immunity to out-of-memory conditions.

## 5. Memory pressure management

### 5.1 Detection sources
| Source | Signal |
|---|---|
| `/proc/meminfo` | `MemAvailable`, `MemFree`, `Cached`, `SwapFree` |
| cgroup v2 | `memory.max`, `memory.current`, `memory.high`, `memory.events` (`high`, `max`, `oom` counters) |
| cgroup v1 (fallback) | `memory.limit_in_bytes`, `memory.usage_in_bytes`, `memory.failcnt` |
| process-level | `VmRSS` from `/proc/self/status`, `smaps_rollup` |
| engine-internal | budget utilisation ratio, pool miss rate, allocation rate, weight-arena page-fault rate |

The engine reports its **own accounting** and the **observed system state** as two separate figures. Divergence between them is a defect to be investigated, never a rounding detail to be smoothed over.

### 5.2 Degradation ladder
Under pressure the engine may walk down a fixed ladder. Each step is individually observable.

| Step | Action | What it changes |
|---|---|---|
| D1 | Drop prefetch | Stop issuing `WILLNEED` hints; release cold pages with `DONTNEED` |
| D2 | Shrink batch | Reduce inference batch or training micro-batch, within the declared bounds |
| D3 | Reduce context | Apply the declared sliding-window / context-shifting policy, shrinking the KV working set |
| D4 | Switch quantisation | Use a coarser declared scheme (`int8_sym`, `int4_sym_g128`, `int4_affine_g64`) if such an artefact is available |
| D5 | Refuse | Return a structured error and stop the affected work |

### 5.3 When degradation is allowed, and when it is forbidden
**Allowed** when the changed behaviour is still semantically defined, is within the parameters declared by the request, and is reported: evicting or downgrading KV pages (§6); dropping prefetch and releasing cold weight pages; shrinking an inference batch where the request declares a permitted range; applying the declared context-window policy.

**Forbidden** when the change would alter results, budgets or guarantees:

* changing the reduction-order mode (`deterministic` ↔ `fast`) — this is a semantic change, not a degradation lever;
* changing quantisation **during a training loop** — the optimisation trajectory would change;
* changing a batch or context parameter **inside** a training iteration, except at a declared checkpoint boundary and only where the request permits it;
* degrading a run that was declared reproducible, unless the degradation is itself recorded as part of the run's record;
* any degradation that would exceed, or silently reinterpret, a declared capability or budget grant.

### 5.4 Degradation is always reported, never silent
Every ladder step that is taken emits an event on the `nova.events/1` stream, increments a degradation counter (§9), and annotates the final `nova.request.result/1` with the degraded configuration. A result produced under degradation must be distinguishable by the consumer from a result produced without it. **Silent degradation is not acceptable**, and a consumer that ignores the annotation is accepting degraded output by choice.

## 6. Paged KV cache

**6.1 Pages and page size.** The KV cache is a paged region: fixed-size pages, allocated on demand, released by eviction. The **page size is expressed in tokens** and is a declared parameter of the request (`kv_page_tokens`); candidate values are small powers of two, and the choice trades prefix-sharing granularity against internal fragmentation of the last partially filled page. The physical byte size of a page is derived from the token count, the layer count, the head count, the head dimension and the per-element storage type.

**6.2 Page table.** A per-model page table maps sequence identifiers to ordered lists of physical page identifiers, with the token range each page covers and its reference state (shared, private, evicted). The page table is an engine structure, not IR state; the IR carries the KV configuration, never the page table.

**6.3 Prefix sharing.** Two sequences sharing a token prefix share the corresponding physical pages. Sharing is keyed by a **content hash** over the token prefix together with the model identity, the KV quantisation scheme and the page-token count, so pages are shared only when their contents are provably identical. A page whose contents are about to diverge is **copied** before mutation (copy-on-write); a shared page is never mutated in place.

**6.4 Eviction.** Eviction is **LRU** over the physical pages of the region, with pages belonging to active sequences protected until the sequence is released or the pressure policy applies (§5.2 D3). Evicted pages release their budget charge. Eviction is counted and reported; a workload that evicts continuously is a workload whose context does not fit, and that fact must be visible.

**6.5 Optional int8 symmetric per-head KV quantisation.** The KV cache may be stored with the `int8_sym` scheme and a **per-head** scale, so each head's value range is normalised independently. This is optional and must be declared: it changes stored precision and therefore interacts with the accuracy tolerances of the tensor engine's verification harness. Accounting is unaffected by the scheme — a page's charged bytes are the bytes it actually occupies at the declared scheme.

**6.6 Accounting.** A page is charged to the session node owning the sequence. A **shared** page is charged once, to its physical owner; a sequence that references it holds a reference, not a charge. Eviction and release return the charge, so a leaked reference shows up as budget divergence rather than as growth. Page charges participate in the same hierarchy as every other allocation and can themselves trigger a refusal.

## 7. Streaming weights

**7.1 Demand paging.** Weights are mapped from the `.nvm` container and faulted in **on demand**: a tensor page is faulted when the tensor that owns it is first touched, and residency — not file size — is what the budget charges. A workload that touches only part of a model pays only for the part it touched.

**7.2 Paging hints.** The engine issues paging hints of three kinds: `WILLNEED` to prefetch pages for a tensor known to be needed next, `RANDOM` to announce non-sequential access for weight regions, and `DONTNEED` to release cold pages under pressure (§5.2 D1). Hints are advisory to the operating system and are never treated as a correctness or accounting mechanism; the engine must behave correctly with them disabled.

**7.3 Chunked read fallback.** Where a memory-mapped file arena is unavailable — or where mapping fails — the engine falls back to **chunked reads** into a scratch arena: the file is read in declared chunks, each chunk is charged on entry and released on exit, and the engine never holds more than the chunk budget at once. The fallback is a *degraded residency mode*: it is slower, it is reported, and a run using it is distinguishable from a mapped run in the metrics.

**7.4 Refusal on oversized declarations.** If the **declared size** of a model artefact exceeds the model-level budget, the load is **refused up front** with the structured `OutOfBudget` error naming the artefact and the declared size. The engine does not silently load a truncated model, does not proceed with a partially mapped artefact, and does not defer the refusal to the first fault. Whether a partial-model residency mode should ever be permitted is an open question (§11).

## 8. Activation memory

**8.1 Liveness-based release.** An activation buffer's last use is determined from the IR region that produced it. After that point the buffer is released to its pool, whether or not the enclosing region has finished. Last-use release keeps the activation working set proportional to the *live* graph rather than to the region size.

**8.2 In-place operations.** Where an operation's semantics permit it and the buffer is uniquely owned, the operation may write **in place** into an input buffer instead of allocating an output. In-place legality is a property of the op and the ownership state, decided by the compiler's lowering and re-checked by the runtime against the buffer's reference state; a buffer with more than one live reference is never written in place.

**8.3 Buffer reuse.** Reuse across operations is provided by the slab pools (§3.2). A pool is keyed by size class; a buffer returned to a pool is recycled without zeroing and is fully rewritten before publication.

**8.4 Activation checkpointing (training).** For training, the engine supports **activation checkpointing**: selected boundary activations are retained while the activations between checkpoints are discarded and recomputed during the backward pass. Whether checkpointing is on by default or opt-in is an open question (§11); the memory cost of recomputation is traded explicitly against activation residency, and the trade is reported in the metrics.

**8.5 Steady-state inference allocation — a goal, not a result.** **Design goal:** in steady-state inference, after warm-up, the engine should perform no new buffer allocations for the recurring activation path — buffers are recycled from the pools rather than created. This is stated as a goal to be measured by the benchmark harness, and it is **not** a claimed result. The relevant metrics are the allocation count per decoded token and the pool reuse ratio (§9); both are to be measured, not asserted.

## 9. Allocator metrics

### 9.1 Counters
| Counter | Meaning |
|---|---|
| `allocations_count` | successful allocation calls, per allocator kind |
| `bytes_requested_total` | total bytes asked for by callers |
| `bytes_reserved_peak` | peak committed bytes, per budget level |
| `bytes_live` | currently charged bytes |
| `reuse_ratio` | pool hits ÷ (pool hits + pool misses) |
| `arena_reset_count` / `arena_bytes_reclaimed` | bulk reclamations |
| `page_faults` / `bytes_faulted` | weight-arena residency events |
| `budget_refusals_count` | refusals, per budget level |
| `degradation_count` | ladder steps taken, per step |
| `kv_pages_resident` / `kv_pages_shared` / `kv_evictions` | KV region state |

### 9.2 Collection
Counters are **sharded per thread** and updated without a lock on the allocation path; they are aggregated at safepoints, at region boundaries and at session end. Timers and pressure samples are taken at observation points rather than on the allocation path. A snapshot is exposed through the runtime metrics interface.

### 9.3 Feeding the benchmark harness
The harness consumes the counters alongside the **process-level resident set measurement**, and publishes both together. Engine accounting that diverges from the process-level observation is reported as a defect in the check rather than reconciled silently. Every result file records the hardware profile, the toolchain versions, the seeds and the command line, so a metrics snapshot is attributable to a specific run.

## 10. Failure modes

| Failure | Structured error | Code family | Behaviour |
|---|---|---|---|
| Budget exceeded at any level | `OutOfBudget` with requested vs available bytes and the failed budget path | `NOVA4xxx` | Operation does not begin; nothing is allocated; process continues |
| Memory pressure, degradation exhausted | `OutOfBudget` or resource-exhausted error, with the ladder history attached | `NOVA4xxx` | Refuse the work; report the degraded steps already taken |
| Mapping failure (file-backed arena) | `MappingFailed` naming the artefact, offset and length | `NOVA4xxx` | Fall back to chunked reads if permitted by configuration, else refuse |
| Corrupt weight file | `CorruptArtefact` naming the artefact, section and expected digest | `NOVA8xxx` | Refuse the load; never map a partially corrupt tensor as valid |
| Contention on shared pools | `Contention` naming the pool class and contended node | `NOVA4xxx` | Bounded wait, then structured failure; never unbounded blocking |
| Accounting divergence (reserved ≠ committed) | `AccountingDivergence` naming the node and both totals | `NOVA4xxx` | Treated as a defect; the run is flagged, not smoothed over |

Fatal conditions — a stack overflow, an allocator invariant violation, a runtime assertion failure — are **not** expressed as recoverable error values. They abort the process with a structured report and never leave silent corruption behind (see `RUNTIME_SPEC.md` §8).

## 11. Open questions

1. Are slab pools per-thread, per-model, or both, and how are pool buffers charged to the hierarchy in the shared case?
2. What thresholds trigger each degradation step — fixed constants, or profile-derived (`HP-LEGACY`, `HP-SKY`, `HP-MODERN`, `HP-ARM`, `HP-TINY`) and request-derived?
3. Is activation checkpointing on by default or opt-in for training?
4. Is the file-backed weight arena mandatory on all targets, or optional where a page cache is unavailable?
5. May a budgeted workload fall back to the general allocator path (§3.7), or must the fallback be refused when the request declares a strict budget contract?
6. Is a partial-model residency mode ever permitted when the declared artefact size exceeds the budget (§7.4)?
7. What chunk size does the chunked read fallback use, and is it declared per request or derived from the hardware profile?
8. Should the paging-hint set be advisory-only, or may a hint be required for correctness? (This specification assumes advisory-only.)
9. Should the KV page-token count be fixed by the hardware profile, declared per request, or negotiated?

## 12. Conformance requirements

Verification is by inspection of the normative documents and by future test suites. **No outcome is claimed here.**

| # | Requirement | Verification (future) |
|---|---|---|
| M1 | Bump arena allocation; bulk reset; no per-object free | `tests/memory/arena.rs` — reset semantics, use-after-reset detection |
| M2 | Pool allocation with reuse accounting | `tests/memory/pool.rs` — reuse ratio, buffer rewrite-before-read invariant |
| M3 | File-backed weight arena with lazy paging | `tests/memory/weights.rs` — residency charged on touch, not on file size |
| M4 | Hierarchical budget with pre-flight reservation | `tests/memory/budget.rs` — refusal at each level; refusal leaves process state unchanged |
| M5 | Paged KV cache with prefix sharing and quantised option | `tests/memory/kv.rs` — sharing correctness, copy-on-write, LRU eviction, per-head `int8_sym` scales |
| M6 | Activation checkpointing and in-place operations | `tests/memory/activation.rs` — checkpoint/resume equivalence; in-place only on uniquely owned buffers |
| M7 | Allocator metrics: count, bytes, peak, reuse ratio | `tests/memory/metrics.rs` — counters reconcile with the accountant and with the process measurement |
| — | No garbage collector anywhere in the engine | `grep -rn -i 'collector\|garbage' crates/` — matches are prohibition statements only |
| — | Budget refusal is a value, never an abort | `tests/memory/refusal.rs` — the process survives and reports `OutOfBudget` |
| — | Exhaustion is not promised to be prevented | Document check — §4.5 states budgeting, detection and handling only |
| — | Degradation is never silent | `tests/memory/degradation.rs` — every ladder step emits an event and increments a counter |
| — | Determinism wording | Document check — "Deterministic Semantics" and "Reproducible Execution" are not conflated |
| — | No OOM-prevention promise in the API surface | Document and header review — no text claims exhaustion cannot occur |

**Ratification note.** This document is **Proposed — awaiting ratification**. It records design intent and contractual obligations, not measurement. Ratifying it ratifies the no-collector rule, the budget hierarchy and the safe-failure contract together, since changing any one of them invalidates the premises of the budget-dependent research targets.
> *(Status: Ratified by the project lead, 2026-11-14 — this ruling supersedes any earlier draft/proposed/unratified note in this document; historical sections are unchanged.)*
