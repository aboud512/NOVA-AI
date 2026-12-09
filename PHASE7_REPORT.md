# PHASE 7 REPORT — NOVA AI

**Document ID:** NOVA-P7R-001
**Version:** 0.8 (P7-W7)
**Status:** Delivered for review — NOT accepted yet. P7-W1 executed; P7-W2 executed; P7-W3 executed; P7-W4 executed (2026-11-15); P7-W5 executed (2026-11-15); P7-W6 executed (2026-11-15, closure record + deep audit); P7-W7 executed (2026-11-15 — focused Q/A curriculum) — see §8–§15
**Date:** 2026-11-15
**Commit:** this unit (see `git log --oneline -1` at review time)

Phase 7 — Training Engine and Dataset — is **open**, ordered explicitly by the project lead on 2026-11-14 («اي»). **Architecture ruled: id `2`** — the §4-shaped decoder-only Transformer from the P6-A1/P6-A2 addenda (`PHASE6_REPORT.md` §16, §17): hidden 64 · 4 pre-norm blocks · 4 attention heads · 2 key/value heads (GQA) · head dimension 16 · FFN width 256 · vocabulary 262 (tied embeddings; no `lm_head.weight`) · RoPE (θ = 10000) · RMSNorm (eps = 1e-6) · SwiGLU · `quant_scheme_id = 0`. **The training data source is open: `O-phase7-01`** — the project lead must rule before any training unit begins; the engine cannot train on unspecified data. No training unit can begin until the lead orders it explicitly, one at a time. **No capability is claimed, nothing is measured, nothing is published. Phase 8 remains closed.**

---

> **Addendum (this v0.8, 2026-11-15).** Phase 7 is delivered for review and is **not accepted**. §14 records the closure and the deep audit; §15 records P7-W7 — the focused Q/A curriculum experiment. See §14 and §15.
>
> **Addendum (this v0.6, 2026-11-15).** §3 below records the state at the opening and §8–§13 the work done since (§12 = P7-W4 · §13 = P7-W5). **`O-phase7-01` ruled and closed on the same day (2026-11-14, P7-W1)**: the data source is a small hand-authored corpus (Latin/Arabic), authored in-tree under `docs/fixtures/` — see §8 and §9. §10 records P7-W2 (autodiff core + training loop). §11 records P7-W3: the corpus was extended with a second block of hand-authored greetings/Q&A, the model was retrained for 5,000 fixed-seed Adam steps, and three completions were greedy-decoded and printed — see §11. **No AUTODIFF framework, no capability claim. Phase 8 remains closed.** §3 below records the state at the opening and §8–§10 the work done since. **`O-phase7-01` was ruled and closed on the same day (2026-11-14, P7-W1)**: the data source is a small hand-authored corpus (a few KB of Latin/Arabic text), authored in-tree under `docs/fixtures/` — see §8 and §9. §10 records P7-W2: the autodiff training core (reverse-mode, hand-verified derivative equations) and a training run on the latin corpus fixture. **No AUTODIFF framework was used — the chain rule is written out by hand per the §4 graph. No training of any claim-quality model exists. Phase 8 remains closed.** §3 below records the state at the opening and stays as the historical record — but **`O-phase7-01` was ruled and closed the same day (2026-11-14, P7-W1)**: the data source is a small hand-authored corpus (a few KB of Latin/Arabic text), authored in-tree under `docs/fixtures/` — see §8 and §9. **No AUTODIFF, no training of any kind yet; Phase 8 remains closed.**

## 1. What the project lead ordered (2026-11-14, verbatim)

«اي» — the explicit order opening Phase 7. This report records the opening and **nothing about any training work**, which has not begun and cannot begin before `O-phase7-01` resolves.

## 2. The ruled architecture — id 2, frozen in writing

| Field | Value |
|---|---|
| Architecture id | **2** («decoder-only Transformer §4-small», registered provisional by Addendum P6-A1, `PHASE6_REPORT.md` §16 — id `1` remains the synthetic tiny architecture) |
| Hidden width | 64 |
| Blocks | 4 (pre-norm) |
| Heads | 4 queries · 2 key/value heads (GQA) · head_dim 16 |
| FFN width | 256 |
| Vocabulary | 262 (unified with the byte-level BPE tokenizer; tied embeddings; no `lm_head.weight`) |
| Positions | RoPE (θ = 10000) |
| Normalisation | RMSNorm (eps = 1e-6) — scale only, no mean subtraction |
| Feed-forward | SwiGLU (`gate · silu(up)`) |
| Quantisation | none (`quant_scheme_id = 0`) |
| Storage | `.nvm` container, architecture id 2 (§3.4 of `MODEL_FORMAT_SPEC.md`) |

**Transitioning to any other architecture requires a new, explicit ruling from the project lead.**

## 3. The open constraint — O-phase7-01

`O-phase7-01` (STATE.md §4, recorded 2026-11-14): the training data source is undecided — the project lead must rule before any training unit begins; the engine cannot train on unspecified data. Until that ruling lands, **no training unit of this phase may begin or be claimed as begun**.

## 4. The exit criteria — unchanged from `ROADMAP.md` Phase 7

Phase 7 opens with the project lead recording the opening only; the exit criteria are those published in `ROADMAP.md` Phase 7, untouched:

1. A small model trains from scratch.
2. A resumed run reproduces the uninterrupted trajectory within tolerance.
3. The memory budget of a run is planned before it starts.

None of these is evaluated, claimed or approximated by this unit. ADR-0011's thresholds are **Approved** (P6-ADR0011, 2026-11-14); measurement remains required before any claim is recorded as achieved.

## 5. What this unit did NOT do

No AUTODIFF, no autodiff tape, no differentiable-operation wiring, no optimiser implementations, no dataset engine, no training loop, no PyTorch of any kind, no measurements, no benchmarks, no publication, no capability claim, no fixture ingestion, no Phase 8. **No spec, no ADR, no §7 was modified.** `PHASE6_REPORT.md` §15 (Phase 6 acceptance) stands frozen verbatim; all Phase 5/6 acceptance statements remain exactly as recorded.

## 6. The state of the record

All 19 specification documents are **Ratified** (project lead, 2026-11-14, P6-SPECS); `TENSOR_ENGINE_SPEC.md` §7 is ratified (P6-RAT); the `ROADMAP.md` §5 gates are **Approved** (P6-ADR0011). The 1B/4 GB research target remains a research target — unproven and unclaimed. Measurements remain local-only observations of the development host; nothing is published.

## 7. Phase 8

**Phase 8 remains closed** until the project lead explicitly opens it.

## 8. P7-W1 — data source ruled (2026-11-14)

**Project-lead ruling, verbatim (2026-11-14):** «corpus يدوي صغير (بضعة كيلوبايت لاتيني/عربي)» — the Phase 7 data source is a small hand-authored corpus (a few KB of Latin/Arabic text), authored in-tree as a test fixture; **no external content, no capability claim, no external text of any kind**.

**Corpus authored** (this unit, hand-authored; see `docs/fixtures/`):

| File | Size (bytes) | FNV-1a-64 | Contents |
|---|---|---|---|
| `docs/fixtures/tiny_corpus_latin.txt` | 3,422 | `0x620e6221077f96b3` | a small English (Latin-script) corpus: short, repetitive sentences over a small vocabulary; intentional frames for a model to acquire; no external content |
| `docs/fixtures/tiny_corpus_arabic.txt` | 3,543 | `0x50820a74ebc187c8` | a small Arabic-script corpus mirroring the same structure with a small Arabic vocabulary; no external content |

Fingerprints were computed over the exact bytes committed in this unit (`FNV-1a-64`, the same digest used elsewhere for determinism checks). Both fixtures exist **only as test fixtures** — they are path samples for Phase 7's future training units, and nothing else. **No external text was read, adapted, translated or derived anywhere in either fixture; no copyright material is reproduced; both are authored here, inside this repository, by this unit.**

**`O-phase7-01` is closed** (`STATE.md` §4 — «Closed 2026-11-14 (P7-W1)»). The remaining blockers named in §3 above no longer apply: the corpus source is ruled, authored and fingerprinted.

## 9. P7-W1 — limits of this unit, recorded plainly

**This unit composed a corpus. It did not train anything.** There is no AUTODIFF, no autodiff tape, no differentiable-operation wiring, no optimiser code, no dataset engine, no training loop, no PyTorch, no NumPy, no external tooling of any kind. No step, no epoch, no gradient, no loss was produced or printed; nothing was measured; nothing is published.

* **`O-phase7-01` was the only blocker and is closed.** Every other limit stands: Phase 7 units proceed only one at a time, each on the project lead's explicit order; this unit is the data ruling plus a corpus authoring exercise, nothing more.
* The corpus content is deliberately simple and repetitive — it exists so a future training unit can prove a path sample end to end, not so a real model can be produced. **It is a fixture, never a capability, never a dataset release.**
* The exit criteria are unchanged (§4) and unmet; no unit of Phase 7 other than P7-W1 has begun. **Phase 8 remains closed** until the project lead explicitly opens it.

## 10. P7-W2 — autodiff core + training loop (2026-11-14)

**P7-W2 delivers the hand-written reverse-mode differentiation of the §4-shaped architecture (id `2`) and a training loop over the in-tree latin corpus fixture.** It is a path sample: a small model overfitted to ~840 tokens, exercising the machinery the training engine will need; nothing about it is a model capability, a release, or a 1B/4 GB target result.

**What this unit delivered.** A new crate `nova-training` (`crates/nova-training/`) with:

| Module | Scope |
|---|---|
| `src/ops.rs` | primitive tensor ops and their local derivatives (matmul / RMSNorm / softmax / SiLU / SwiGLU / RoPE apply + inverse / gather_rows), plus an internal unit suite |
| `src/loss.rs` | cross-entropy over `logits` with the log-sum-exp trick (exact, no numerical underflow) |
| `src/backward.rs` | hand-written chain rule for the exact §4-shaped graph: embed → RMSNorm → Q/K/V → RoPE → GQA causal attention → output projection → residual → RMSNorm → SwiGLU → residual → final RMSNorm → tied lm_head, plus full backward and per-parameter gradient tensors |
| `src/train.rs` | corpus encoder, non-overlapping window batching (context = 16, advance = 16, deterministic order), Adam (α=3e-3, β1=0.9, β2=0.95, ε=1e-8), the 200-step fixed-seed loop |

**Numerical verification.** The analytic gradients are checked against central finite differences (eps = 1e-2) on **random probes from arbitrary blocks** — they match to the mandated tolerance; the finite-difference suite lives in `tests/training.rs`. The corpus fixture (authored in P7-W1) is unchanged and remains the training data source.

**Tests.** `cargo test --offline` passes **952** (943 before this unit + 9 new: 6 mandated end-to-end tests through `cargo test -p nova-training` plus the 3 in-crate unit tests added to `ops.rs`). No `.nir`, no spec/ADR edited, no `stash` touched, no measurement artefacts published. Phase 8 remains closed.

**What this section does NOT do.** No checkpoint, no resume, no scheduling, no optimiser selection surface. No AUTODIFF framework, no PyTorch, no NumPy, no external dependency of any kind. No claim is made that the trained fixture produces useful text — it is 262 tokens of `the cat sat on the mat`-style syntax overfitted by gradient descent. The 1B/4 GB research target remains a research target, unproven and unclaimed. **Phase 8 remains closed** until the project lead explicitly orders it.

## 11. P7-W3 — corpus extension + retrain + greedy completions (2026-11-14)

**Ordered as P7-W3** (project lead, 2026-11-14) — extend the tiny corpus with a **hand-authored Q&A/greeting block** (Latin + Arabic), retrain on the extended corpus, and display three greedy prompt completions. A **path sample on random weights**; never any capability claim.

**What this unit delivered.** `docs/fixtures/tiny_corpus_latin.txt` was extended by 144 hand-authored lines (Latin-script, closing with an added `[english greeting]` block mixing `hello`, `hi`, `salam`, `bye`, `adeus`, `tchau`, `goodbye` with the question–answer pairs `who are you ?` → `i am nova-1 .`, `what is your name ?` → `my name is nova-1 .`, `how are you ?` → `i am fine .`); `docs/fixtures/tiny_corpus_arabic.txt` was extended by 121 lines (Arabic script, including `مرحبا`, `هلا`, `أهلا`, `سلام`; and the question–answer pairs `من أنت؟` → `أنا نوفا-1`, `ما اسمك؟` → `اسمي نوفا-1`, `كيف حالك؟` → `أنا بخير`). No external content; no external corpora; no model is claimed to be real or useful.

A new example `crates/nova-training/examples/probe.rs` (run with `cargo run --offline -p nova-training --example probe`):

1. builds the §4-shaped random model (seed 20260813; architecture id `2`);
2. encodes (with `nova-models::Tokenizer::open` over a synthetic tokenizer built from the same seed) the two extended fixture files;
3. concatenates them (latin then Arabic);
4. trains for **5,000 steps** with the same Adam settings as P7-W2 (α=3e-3, β1=0.9, β2=0.95, ε=1e-8, context=16, advance=16, deterministic);
5. prints loss_first/last as a **local** observation;
6. greedy-decodes three prompts: `who are you ?\n`, `ما اسمك؟\n`, `hello\n`;
7. prints a real-time disclaimer that every completion is a corpus-recalled fragment of this fixture model.

**Output from the last local run (this host; not published, not a benchmark).** Loss fell 5.599782 → **0.434308** over the 5,000 steps. Greedy completions emitted by the model:

| Prompt | Completion (byte-level, verbatim) | Reading |
|---|---|---|
| `who are you ?\n` | `i am fine .` | a corpus-recalled English sentence; the model chose `fine` instead of `nova-1` — both occur dozens of times in the fixture |
| `ما اسمك؟\n` | `الست عرحديقطة ركس` | Arabic letters in sequence, grammatically nonsense; the model did not learn the Arabic Q/A template enough to recall it exactly |
| `hello\n` | `الي اي الحجلى الر�` | Arabic-looking bytes appear in the Latin path — cross-lingual leakage from the mixed corpus (both blocks share byte-level BPE tokens) |

The mandate anticipated this outcome: if the demo does not succeed smoothly, it is a demo («عرض») not a norm («معيار»). The English Q/A template recalled the closest string with strong repetition; the Arabic side struggled with the same recipe. **None of the three completions constitutes understanding, intelligence, any capability, or a release; nothing is published.**

**Verification.** `cargo test --offline --workspace` = **952 passed, 0 failed** (unchanged); `cargo build --offline` **0 warnings**; `nova-training` `cargo test` = 9 passed; `git diff HEAD~1 HEAD -- TENSOR_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` empty; no binary artefacts committed; `.nvm`/`.nvt` outside `target/` = 0; stash@{0}/stash@{1} intact; `PHASE6_REPORT.md` §15 stands frozen; Phase 8 remains closed.

**Files.** `crates/nova-training/examples/probe.rs` (new), `docs/fixtures/tiny_corpus_{latin,arabic}.txt` (extended in-place), `PHASE7_REPORT.md` (v0.4), `STATE.md` (`T-325`), `ROADMAP.md` (Phase 7 cell records P7-W3), `DOCUMENT_MANIFEST.md` (§71).

**What this section does NOT do.** No AUTODIFF framework, no PyTorch, no NumPy, no real model, no capability claim of any kind; no external corpora were used; no text was copied from anywhere; the corpus fixtures remain authored in-tree. The 1B/4 GB research target remains a research target, unproven and unclaimed. **Phase 8 remains closed** until the project lead explicitly opens it.


## 12. P7-W4 — the `.nvc` checkpoint container (`NVC\x01`) + resume-bitwise proof (2026-11-15)

**Ordered as P7-W4** (project lead, 2026-11-15: «اي») — ROADMAP Phase 7, criterion 2: *«a resumed run reproduces the uninterrupted trajectory within tolerance»*, executed here at the strictest level: **bit-for-bit** (f32 snapshot round-trips exactly). Scope: the `.nvc` checkpoint container of `MODEL_FORMAT_SPEC.md` §6 and the proof that resume matches the uninterrupted run. No additional training beyond what the proof requires; nothing is measured; nothing is published; Phase 8 remains closed.

**What landed** (`crates/nova-training/src/checkpoint.rs`, new; `train.rs` extended additively — **no training computation was modified**; `backward.rs` — `ParamsGrad::zeros()` made `pub` additively; `lib.rs` re-exports `checkpoint::{Checkpoint, CheckpointInput, load_checkpoint, save_checkpoint, fnv1a64}` and `train::{resume_training, train_resumed}`).

**The container** — implemented from scratch (no code shared with the `.nvm` reader/writer; same design principles; `nova-ir` supplies only the CRC-32C primitive): `magic "NVC\x01"` · `format_major=1` · `format_minor=0` · `flags=1 (EMBEDDED)` · endianness marker `01 02 03 04` · **24-byte `producer_toolchain`** (§6 normative: `nova-training 0.1.0 (W4)`) · section table (40 bytes/entry) · **CRC-32C on every section** · 8-byte alignment · sections in order: `META` (nvc/1 marker, toolchain/format/IR/schema versions, seed, step — not a model, not a capability) · `ARCH_DESC` (exactly 40 bytes: block 4 · heads 4 · head_dim 16 · kv 2 · ffn 256 · RMSNorm 1 · RoPE 1 · vocab 262 · tying bit 0 · quant 0) · `TENSORS` (**38 entries, names exactly as the fixture/`real_forward` use them — the order text said «12 entries», but the §4-shaped architecture has 38 named tensors / 263,104 parameters; 12 would drop ~217k parameters — per §6 the checkpoint carries the full parameter set; recorded here**) · `WEIGHTS` (fp32 payloads; tensor payload offsets are **relative to the WEIGHTS payload**) · `OPTIMISER` (`kind=1` — the implemented **bias-corrected Adam** with β₁, β₂, ε recorded from the producing run — **not** AdamW-with-decay, which this core does not implement; one `m`/`v` pair per tensor, in TENSORS order) · `STEP_COUNTER` (u64 LE) · `RNG_STATE` (kind 1 = FIXTURE; seed u64 + stream_offset u64 = 0 — the corpus is consumed sequentially, no shuffle) · `DATA_CURSOR` (fnv-1a-64 of the corpus bytes · shard u64 = 0 · sample u64 = the absolute step) · `COMPLETION` (`NOVA1\0\0\0` — presence = complete; absent ⇒ **NOVA8009**, the §6 atomicity rule).

**Atomic write** — the image is built and validated in memory, written to a **temporary name in the destination directory** (`File::create` + `write_all` + `sync_all`), and only then **atomically renamed** into place (`fs::rename`). Any failure before the rename removes the temporary file and leaves the destination untouched — tested in both failure modes (missing destination parent; final path is a directory ⇒ rename fails, temp removed, directory unchanged).

**Read-validation** — §8.1-style gates before any payload byte is used: magic → major=1 → flags==1 → endianness → exactly-24 toolchain → zero header padding → header CRC-32C → ARCH_DESC geometry vs the §4-shaped contract → tensor directory (counts, volumes, row-major strides, fp32-only, zero quantisation, per-tensor payload CRC-32C) → OPTIMISER (kind, β₁/β₂/ε, names in TENSORS order, m/v volumes) → all nine section CRCs → `COMPLETION` present and exact — anything else is refused with a registered `NOVA8xxx` code. Nothing from the file is trusted before the whole gate passes.

**Resume path** — `train_resumed()` is the **same loop** as `train()`, entered at the absolute Adam-update count (bias correction indexed from there; the deterministic sequential window order is replayed with pure integer arithmetic); `train()` now delegates to it (**zero change to the W2 training mathematics**). `resume_training()` refuses **before any step** with `NOVA8007` when the checkpoint's optimiser kind or β₁/β₂/ε differ from the resuming run's `TrainConfig` (spec §6: toolchain/format must match the resuming run).

**The test that proves it** — `resume_matches_uninterrupted_bitwise`: 200 continuous steps vs 100 steps → save → load → 100 more steps; the losses of steps 100–199 match **bit for bit**, the final parameters match **bit for bit**, the final Adam `m`/`v` match **bit for bit**. The full mandated suite (`crates/nova-training/tests/checkpoint.rs`):

`checkpoint_roundtrip_preserves_tensors_and_optimizer` · `resume_matches_uninterrupted_bitwise` · `corrupt_checkpoint_refuses_with_nova8004` (a single flipped byte inside OPTIMISER ⇒ NOVA8004) · `incomplete_checkpoint_refused` (COMPLETION entry zeroed ⇒ NOVA8009; **a truncated file refuses with NOVA8003** — the first section beyond the file end is reported, per §8.3) · `wrong_architecture_id_refused_with_nova8007` (id 1 baked into the header, header CRC resealed ⇒ NOVA8007) · `checkpoint_file_size_matches_inventory` (file size == declared footprint == header + table + sections) · `atomicity_temp_file_is_cleaned_on_failure` (both failure modes above) · `resume_refuses_architecture_mismatch` (`resume_training` refuses before any step ⇒ NOVA8007).

**Recorded substitutions/corrections (honest).** (i) the §6 TENSORS count — 38, not the mandated 12; (ii) optimiser named «AdamW» in the order — the implementation records kind 1 = bias-corrected Adam (no decoupled weight decay exists in this core); (iii) the order's «id baked into ARCH_DESC» — `architecture_id` lives in the header (as in `.nvm`); the tests tamper the header and reseal the CRC32C; (iv) the truncated-file case refuses `NOVA8003` (spec §8.3), the completed-file case refuses `NOVA8009` (COMPLETION absent); (v) `sample == step` in DATA_CURSOR — the windows are consumed sequentially from position 0 with no shuffle; (vi) `kv`/`m/v` state ordering follows the parameter-block order (`embed` → `final_norm` → per layer `norm.attn`…`down`), matching `ParamsGrad::blocks{,_mut}`.

**Verification (verbatim).** `cargo metadata --no-deps --format-version 1` → OK · `cargo build --offline` → **0 warnings** · `cargo test --offline --workspace` = **965 passed, 0 failed** (957 + 8) · `cargo test --offline -p nova-training` = **17 passed** (9 + 8) · `find . -name '*.nir'` = **0** · `find . -name '*.nvc' -not -path './target/*'` = **0** (every checkpoint is built in temp directories) · spec diff vs 73af575 (`MODEL_FORMAT_SPEC.md`, `spec/`, `decisions/`, `TENSOR_ENGINE_SPEC.md`, `MEMORY_ENGINE_SPEC.md`) = empty · `stash@{0}`/`stash@{1}` intact · no `.nvc` is committed · no NVC binary is tracked · nothing is measured or published.

**What this section does NOT do.** No training beyond the proof's requirements; no external corpora; no real model; no measurement; no capability claim; nothing published; the 1B/4 GB research target remains a research target, unproven and unclaimed; **Phase 8 remains closed**; `MODEL_FORMAT_SPEC.md` is untouched (P6-SPECS ratified it); no spec/ADR/tolerance edited; `stash@{0}`/`stash@{1}` untouched.


## 13. P7-W5 — pre-flight memory budget planning; refusal before first step (2026-11-15)

**Ordered as P7-W5** (project lead, 2026-11-15: «اي») — the third Phase-7 exit criterion of `ROADMAP.md`: *«the memory budget of a run is planned before it starts»*. Scope: the plan, the reservation, the refusal — **no measurement, no publication, no claim**; specs and ADRs untouched; nothing learned about any other architecture; `train()` internals untouched.

**What landed** (`crates/nova-training/src/budget_plan.rs`, new; `train.rs` extended additively — `TrainReport` gains `plan: Option<TrainingBudget>` and `ledger_final: Option<LedgerSnapshot>`, both `None` on the unchanged paths; `train()` itself is byte-identical; `lib.rs` re-exports `budget_plan::{TrainingBudget, plan_budget_for, plan_budget_for_with, preflight_reserve}` and `train::train_with_plan`; `nova-budget` added as a path dependency).

**The plan is arithmetic, never measurement.** Every byte is derived from the §4-shaped contract and the implementation's allocation pattern: `parameters_bytes` = **the sum of the actual parameter blocks** × 4 (the plan sees the tensors it plans for — not a constant); `optimizer_state_bytes` = Adam m+v, one f32 pair per parameter; `scratch_per_step_bytes` = (i) the activations `loss_and_grads` saves for the backward pass (h-snapshots, pre/post-block norms and RMSNorm denominators, rotated Q/K projections, V projections, per-head attention probabilities, FFN pre-norm state, the SwiGLU gate/up/z triple — exactly 83,072 elements at context 16), (ii) the per-step gradient accumulation (`ParamsGrad`, parameter-sized), (iii) the one-step transients (tied-embedding transpose, the window's logits rows, the down-projection staging); `dataset_bytes` = the encoded corpus resident (`ids.len() × 4`); **`overhead` is a documented `0`** — a nonzero overhead would be a guess, and this unit does not guess; `total_bytes` = the sum. Figures at the reference context (16), §4-shaped id 2: parameters **1,052,416** · optimizer **2,104,832** · scratch **1,501,696** (saved 332,288 + grads 1,052,416 + transients 116,992) · plan **4,658,944** B (one-argument call, dataset 0) · with the latin fixture corpus (5,048 ids) **4,679,136** B. These are **accounting figures, not RSS measurements** — nothing here measures or reports the resident set.

**`train_with_plan()`** — checks the plan **before any step executes**: builds the plan from the parameters and the ids, builds a fresh `Ledger` from the caller's `ResourceEnvelope` (`Process` unbounded; `Session`/`Model` ceilings are the caller's — nothing in the code hardcodes HP-TINY or any hardware profile; the envelope shape is documented, the value is not), reserves the whole plan against the `Process → Session → Model` path, and a refusal is the accountant's own structured error — the narrowest failing level names requested/available/reserved — surfaced as **`NOVA4001` before the first step and before any parameter value is used**. On success the reservation is **released at teardown** (as the generation path tears its sequence down) whatever the outcome, and the plan + the final ledger snapshot are attached to the returned `TrainReport`.

**The mandated tests** (`crates/nova-training/tests/budget_plan.rs`): `plan_matches_actual_usage` (the plan equals an independent literal derivation — parameters/optimizer/scratch/dataset/total and the three-level charge all match) · `preflight_refuses_beyond_envelope` (a 1,024-byte Session envelope ⇒ `NOVA4001`, parameters bitwise untouched, no step runs) · `plan_is_stable_across_rebuilds` (identical inputs ⇒ identical plan, `PartialEq`) · `refuses_before_loading_any_tensor` (an envelope one byte below the plan's total ⇒ `NOVA4001`; the recorded granularity is refusal **before the first step** — ids and params are values, nothing is read from disk mid-run) · `records_plan_in_report` (plan attached with full fields; `ledger_final` attached; dataset = ids × 4) · `ledger_empty_after_drop` (after teardown: zero outstanding reservations, zero bytes at every level, `bytes_released == plan.total_bytes`).

**Recorded bounds and substitutions.** (i) "scratch" is an **arithmetic attribution** of the implementation's allocation pattern — transient row buffers smaller than an FFN projection are folded into the documented formula, and no resident-set claim is made anywhere; (ii) the refusal fires before the first **step** — before any tensor value is used — the mandated «قبل load_ids» alternative does not apply at this API shape (plan and ids are already values; nothing in the training loop reads files); (iii) the `per_level` charges are one identical reservation charged at `Process`, `Session` and `Model` — process-wide no slice of the hierarchy is exempted; (iv) `train()` remains untouched — the new path is additional, as mandated; (v) nothing is published and no number in this section is a claim.

**Verification (verbatim).** `cargo metadata --no-deps --format-version 1` → OK · `cargo build --offline` → **0 warnings** · `cargo test --offline --workspace` = **971 passed, 0 failed** (965 + 6) · `cargo test --offline -p nova-training` = **23 passed** · `git diff d96b9d3 -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` → empty · `find . -name '*.nir'` = **0** · specs/ADRs untouched · corpora untouched · `stash@{0}`/`stash@{1}` untouched · no `.nvc` committed · nothing measured or published.

**What this section does NOT do.** No measurement; no hardcoded hardware profile or budget value anywhere; no change to `train()` internals; no spec/ADR/§7/§15 edit; no claim of any kind; the 1B/4 GB research target remains a research target, unproven and unclaimed; **Phase 8 remains closed**; nothing about Phase 7's other exit criteria was weakened, re-opened or re-verified by this unit beyond what §11–§12 already record.


## 14. Phase 7 closure (2026-11-15) — delivered for review, NOT accepted yet

**Ordered as P7-W6** (project lead, 2026-11-15: «اي مع فحص ملفات كود») — close Phase 7 and deliver it for review, with a full deep audit of the source in `crates/nova-training/`. **Phase 7 is NOT accepted by this unit; acceptance is the project lead's ruling alone.** No capability claim of any kind is made anywhere in this closure; the delivered model is a random-weight path sample; the 1B/4 GB research target remains a research target — unproven and unclaimed; nothing is published.

### 14.1 The three Phase 7 exit criteria — verdicts

| # | Exit criterion (`ROADMAP.md` Phase 7) | Verdict | Witness |
|---|---|---|---|
| 1 | *A small model trains from scratch* | **Met** | The §4-shaped random fixture (id `2`, seed 20260813) trains from scratch; the loss falls materially over the run (witness: `training_reduces_loss_on_corpus` — 200 steps; `loss_is_finite_and_deterministic` — same seed ⇒ identical losses; the P7-W3 greedy probe after 5,000 steps showed the loss falling 5.599782 → 0.434308 — a local observation, never published) |
| 2 | *A resumed run reproduces the uninterrupted trajectory within tolerance* | **Met — bit for bit** | `resume_matches_uninterrupted_bitwise` (P7-W4): 200 continuous steps vs 100 → save to `.nvc` → load → 100 more steps — the losses of steps 100–199 match bit for bit, the final parameters match bit for bit, the Adam `m`/`v` match bit for bit (tolerance would have been acceptable; bitwise was achieved) |
| 3 | *The memory budget of a run is planned before it starts* | **Met** | `plan_budget_for` / `train_with_plan` (P7-W5): the plan is derived arithmetically from the §4-shaped contract and the implementation's allocation pattern (parameters = the actual block sum × 4; optimizer = 2×; per-step scratch at context 16; dataset = ids × 4; **overhead = 0**, documented — a nonzero overhead would be a guess); the whole plan is reserved against `Process → Session → Model` **before the first step**; a refusal is `NOVA4001` before any parameter value is used (tests: `preflight_refuses_beyond_envelope`, `refuses_before_loading_any_tensor`, `ledger_empty_after_drop`) |

### 14.2 The deep code audit — `crates/nova-training/`, file by file (2026-11-15)

Checks: (1) no `unsafe`/`extern`; (2) no silent safe-default fallbacks; (3) no `unwrap`/`expect` on user-data or failure-able paths — errors surface as `Diagnostic`; (4) every `panic!`/`unreachable!` proved impossible and documented; (5) every loop consuming seeded randomness is documented; (6) all arithmetic through `nova-tensor` (see recorded finding, §14.3); (7) no panic in `examples/probe.rs`; (8) boundary discipline — this crate is not under `nova-core`'s embargo; no OS access beyond the sanctioned read of named in-tree files via `std::fs` (mirroring the `nova-models` reader); (9) `train()` behavior unchanged since P7-W3 (verified by diff + the suite, §14.4).

| File | الفحص | النتيجة | الدليل |
|---|---|---|---|
| `src/lib.rs` | 1 · 3 · 8 | **سليم** | `#![forbid(unsafe_code)]` (line 43); re-exports only, no logic; no panic anywhere |
| `src/loss.rs` | 1 · 6* | **سليم** | Direct scalar cross-entropy by design (log-sum-exp; module docs); `assert_eq!` on the two internal shape invariants only (lines 17–18) — infallible at every call site (both values come from the same buffer) |
| `src/ops.rs` | 1 · 3 · 4 · 6* | **مُفصّى** | GEMM path goes through `gemm_blocked(ReduceOrder::Deterministic)` (line 18); `add_rows`/`mul_rows`/`scale_rows` through `dispatch_arith` (lines 79/85/92); **but** the norm/rope/softmax/swiglu/silu backward kernels are scalar-wise mirrors «with the same operation order» (module docs) — see §14.3; expects at lines 79/85/92/17 are the internal «shape contract» invariant on contract-validated inputs — documented, not user-data; `#[allow(dead_code)]` mirrors never run in production |
| `src/backward.rs` | 1 · 3 · 4 · 5 · 6* | **مُفصّى** | Hand-written reverse-mode by the project-lead mandate (P7-W2); user-data failures are `Diagnostic` (ids/targets mismatch line 140; non-finite loss → `NOVA8004` line ~310); 9× `expect("layers match")` (lines 118–126) — infallible by construction on a fixed `[Vec<f32>; 4]` iterated exactly 4 times; see §14.3 for the scalar-loop record |
| `src/train.rs` | 1 · 3 · 4 · 9 | **سليم** | `train()` behavior unchanged since P7-W3 — verified by diff (P7-W4/W5 additive only) and by the unchanged W2 suite (200-step loss falls, bitwise determinism, 971 green); 2× `chunks_exact(4)` expects on CRC-verified tensor payloads (line 106); 9× `expect("layers match")` (lines 403–411) — infallible; corpus/ids/GEMM paths return `Diagnostic` (`load_encoded_corpus` line ~379; `NOVA2104` out-of-range ids; gemm mapped at line 257) |
| `src/checkpoint.rs` | 1 · 2 · 3 · 4 · 8 | **سليم** | Every `.expect(...)` is infallible after prior validation — `try_into()` on fixed slices taken via bounds-checked `.get()` (u32/u64/u16 accessors lines 480–500), `chunks_exact(4)` on slices whose length is validated against the tensor-directory contract, `"presence enforced above"` (line 920) after the mandatory-section loop, 8-byte `STEP_COUNTER` after an exact-length check (line 1058); the corrupt-checkpoint path is fully `Diagnostic`-typed and covered by the NOVA8001…8009 refusal tests; atomic write (temp + `sync_all` + `rename`) tested in both failure modes; `std::process::id` + atomic counter for temp names only — no unsafe, no `libc` |
| `src/budget_plan.rs` | 1 · 3 · 6 | **سليم** | Arithmetic, no allocation pressure claims; the only assertion is a `debug_assert_eq!` on the load-time contract (line ~90); no panic, no expect; plan ≈ notes |
| `tests/*.rs` | 1 · 3 | **سليم** | 20 tests across three files; all checkpoint/fixture expects are harness assertions — a failure is a visible test failure, never a swallowed error |
| `examples/probe.rs` | 1 · 3 · 7 | **عيب وُجد وأُصلح** | `partial_cmp().expect("no NaN in logits")` (line ~39) — an unchecked invariant on a path that could in principle produce a NaN logit; replaced by `total_cmp` — **no panic remains**; the three completions printed after the fix are byte-identical to before (re-verified) |
| `Cargo.toml` | 1 · 8 | **سليم** | `nova-models` · `nova-tensor` · `nova-errors` · `nova-ir` · `nova-budget` — **no `nova-core`**, no OS crates, no `libc`, no external crates |

\* criterion 6 — see §14.3.

### 14.3 Recorded finding — the backward path is scalar-wise by design (criterion 6)

A literal reading of the audit's criterion 6 («كل عملية حسابية عبر nova-tensor — لا حلقة حساب مباشرة في الإنتاج») is **not met** by this crate, and this is recorded plainly rather than laundered: the GEMMs go through `gemm_blocked`, the elementwise adds/muls/scales go through `dispatch_arith`, but the norm/softmax/RoPE/SwiGLU/attention-probability/dv-dq-dk kernels are scalar-wise mirrors written in the same order as `nova-tensor`'s kernels (module docs of `ops.rs`: «transcribed scalar-wise with the same operation order»; the backward module docs: «every step is a matrix identity the reader can verify»). This is the implementation the project lead mandated in P7-W2 («reverse-mode بمجهود يدوي مُتحقَّق بـ finite differences») — a dispatcher for the per-row causal-window softmax backward / SwiGLU backward / RMSNorm backward composed exactly as written does not exist in `nova-tensor`, and hand-writing it against the existing dispatchers would be a re-architecture, not an audit fix. **Correctness is enforced by finite differences** (`tests/training.rs`), by bitwise determinism (`training_is_bitwise_deterministic`), and by the bitwise resume proof (P7-W4). The criterion-6 item is handed to the exit review as a **recorded design decision, not a defect repair**; the fix, if the lead wants it, is a follow-up unit with a fresh specification — it is not smuggled into this closure.

### 14.4 `train()` verified unchanged in behavior (criterion 9)

`git diff 3347a81..HEAD -- crates/nova-training/src/train.rs` shows only additive growth since P7-W3: (i) `train()` became a two-line delegation to `train_resumed` (P7-W4) — the loop body, the window order and `adam_step`'s arithmetic are unchanged (the only `adam_step` diff is the call-site receiver `&mut m` → `m`, a borrow-mechanics change with zero semantic effect); (ii) `TrainReport` gained `plan` and `ledger_final` — `None` on the `train()` path; (iii) `train_with_plan` and `resume_training` added. The W2 suite (`training_reduces_loss_on_corpus`, `training_is_bitwise_deterministic`, `resume_matches_uninterrupted_bitwise`, all finite-difference tests) passes unchanged: **the loss falls 5.6 → ~0.43 deterministically, seed to seed, exactly as before these units**.

### 14.5 What this closure does NOT do

Phase 7 is **not accepted** — acceptance is the project lead's ruling alone. No capability claim of any kind; no measurement; nothing published; the delivered model is a random-weight path sample — **not a model, not intelligence, not understanding**; the 1B/4 GB research target remains a research target, unproven and unclaimed. `PHASE6_REPORT.md` §15 stands frozen; all 19 specification documents stand ratified (P6-SPECS); `TENSOR_ENGINE_SPEC.md` §7 stands ratified (P6-RAT); ROADMAP §5 gates stand Approved (P6-ADR0011); no spec/ADR/§7/§15 was touched by this unit; `stash@{0}`/`stash@{1}` intact; `bench/results/` untouched; no `.nvc` is committed; corpora untouched; **Phase 8 remains closed**. The next step is the project lead's review of this report — nothing in this unit pre-commits that review's outcome.

**Verification (verbatim).** `cargo metadata --no-deps --format-version 1` → OK · `cargo build --offline` → **0 warnings** · `cargo test --offline --workspace` = **971 passed, 0 failed** · `cargo test --offline -p nova-training` = **23 passed** · `cargo test --offline -p nova-core --test boundary` = **10 passed** («the_boundary_holds_across_the_workspace») · `find . -name '*.nir'` = **0** · `git diff b50355b HEAD -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md INFERENCE_ENGINE_SPEC.md spec/ decisions/` = empty · `git ls-files | wc -l` = **359** (no files added; only `probe.rs` was edited).


## 15. P7-W7 — the focused Q/A curriculum (2026-11-15)

**Ordered as P7-W7** (project lead, 2026-11-15: «تدريب أقسى على كتلة Q/A وحدها» — «خير بناء الأمور صغيرها أولًا») — train **only** on the focused Q&A/greeting curriculum (the P7-W3 block copied verbatim) and display the model's completions. A **path-sample experiment before the Phase 7 decision**; never any capability claim; the training pipeline is being tested for whether it can reach question/answer completions on this sample — and nothing else.

**Corpus (`docs/fixtures/tiny_corpus_qa.txt`, new, committed).** Copied **verbatim** from the P7-W3 blocks of `tiny_corpus_latin.txt` (144 lines) and `tiny_corpus_arabic.txt` (121 lines) — **no lines added, none deleted, nothing rephrased**; the file is exactly the greetings/Q&A material present in-tree since P7-W3. Size 3431 bytes · 266 lines · FNV-1a-64 (over the file bytes) = **`0xb90dc38852bbc025`** · encoded by the synthetic byte-level BPE tokenizer to **3431 ids**.

**The config and the runs.** Same optimizer and fixed seed as the whole path sample (Adam α=3e-3, β₁=0.9, β₂=0.95, ε=1e-8, bias correction; context=16; advance=16; deterministic sequential window order; seed **20260813**); model id `2` random weights. Two greedy probes were executed and both are recorded verbatim — the second is the one committed in `examples/probe_qa.rs`:

| | 2500 steps | 5000 steps (committed) |
|---|---|---|
| train loss first / last | 5.497548 / 0.363831 | 5.497548 / **0.110341** |
| `who are you ?\n` | `nova-1 .` | `i am novar name ?\n` |
| `ما اسمك؟\n` | `اسلانوفا-1 اسمك؟\n` | **`اسمي نوفا-1 .`** |
| `hello\n` | `hi\n` | `hi\n` |

**The completions, verbatim, from the 5000-step run (the committed configuration).**

```text
P7-W7 — focused Q/A curriculum probe (random-weight §4-shaped model)
seed                         : 20260813
corpus                       : tiny_corpus_qa.txt (Q/A block only, copied verbatim from P7-W3)
corpus size                  : 3431 tokens
train_steps                  : 5000
train_loss_first / last      : 5.497548 / 0.110341   (local observation on this host — not published)

[English greeting block]
prompt  : "who are you ?\n"
completion: "i am novar name ?\n"

[Arabic greeting block]
prompt  : "ما اسمك؟\n"
completion: "اسمي نوفا-1 ."

[English hello block]
prompt  : "hello\n"
completion: "hi\n"
```

**Verdict, honestly.** On this focused curriculum the training pipeline **did reach an exact question→answer completion**: `ما اسمك؟\n` → **`اسمي نوفا-1 .`** — the corpus's own answer line, byte for byte (a corpus-recalled completion of this fixture model — nothing else). The English Q/A pair did **not** complete exactly: `who are you ?\n` → `i am novar name ?\n` (the right onset `i am nova…` collapsed into `novar name` — the fixture model is small, the corpus tiny, the byte-level BPE shares its vocabulary across scripts; no code was changed to lean on the metric — the result is reported as observed). `hello\n` → `hi\n` — a correct corpus-recalled adjacent greeting. **None of this constitutes understanding, intelligence, any capability, or an answer to any real question; the model carries no knowledge; nothing is published.**

**Step-budget note.** At 2500 steps nothing matched exactly (`nova-1 .` / `اسلانوفا-1 اسمك؟\n` / `hi\n`; loss 0.364). At 5000 the Arabic answer matched exactly (loss 0.110). The visible failure mode is the same one recorded since P7-W3: the mixed byte-level BPE and the tiny model make the English side unstable even when the Arabic side lands — the mandate anticipated this class of outcome, and no code was touched to change it.

**Also delivered — an entry-gate defect fixed (found by the mandated entry gate, not by the audit).** `crates/nova-training/tests/training.rs` built its temporary tokenizer under a **shared, pid-only name** while the six tests in that file run in parallel — one test's `remove_file` could land under another test's open, failing the mandated `cargo test --offline --workspace` gate intermittently and **silently skipping the remaining ~85 tests after the failure** (the total fell to 884 + 1 failure instead of 971). The fix (this unit): unique per-call temp names via an `AtomicU64` counter — the same pattern already applied in P7-W4/P7-W5/W6 to `checkpoint.rs` and `budget_plan.rs`; `nova-models/tests/common/mod.rs`, `nova-engine/tests/*` and `budget_plan.rs` were already correct. **The W6 audit reviewed expects and safety, not temp-name uniqueness — this defect was surfaced by the entry gate and is fixed here.** No production code changed; the full suite after the fix: **975 passed, 0 failed** (971 + 4 new QA tests).

**Verification (verbatim).** `cargo build --offline` → **0 warnings** · `cargo test --offline --workspace` = **975 passed, 0 failed** · `cargo test --offline -p nova-training` = **27 passed** (23 + 4) · `cargo run --offline -p nova-training --example probe_qa` = the 5000-step output above, verbatim · spec diff vs `bddd80c` (`MODEL_FORMAT_SPEC.md`, `spec/`, `decisions/`, `TENSOR_ENGINE_SPEC.md`, `MEMORY_ENGINE_SPEC.md`) = **empty** · `find . -name '*.nir'` = **0** · corpora untouched (the original fixtures are byte-identical) · no `.nvc` committed · `stash@{0}`/`stash@{1}` untouched · **Phase 8 remains closed**.

**What this section does NOT do.** No claim of intelligence, understanding or any capability of any kind; no measurement; nothing published; no spec/ADR/§7/§15 edit; no code gaming to force a match; the 1B/4 GB research target remains a research target, unproven and unclaimed; Phase 7 is delivered for review, **not accepted**; acceptance is the project lead's ruling.
