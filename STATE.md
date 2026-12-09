# STATE — NOVA AI

**Last updated:** 2026-11-24 (DART memory forensics — diagnosis only; see §0. Older phase records below are unchanged.)

**Architecture ID 3 — publication note:** ADR-0031 REV1 was ratified by owner decision D-06 on **2026-12-06 for NOVA-1 only**. Historical rows below keep their then-current "provisional / unratified" wording as dated records and are superseded by that ruling. Broader Qwen2.5 compatibility remains unverified, ADR-0032 scope is unchanged, and the external S010/D-06 approval evidence is **not present in this repository**.
**Phase:** **7 — Training Engine and Dataset — DELIVERED FOR REVIEW — NOT accepted yet (2026-11-15, P7-W6).** Phase 8 remains closed. This is an **addendum to the Phase 6 delivered-for-review stack**, not a new phase: the brief's seven units are audit → design/ADR → converter → engine support → tokenizer → inference → verification/report. Architecture ruled: **id 2** (the §4-shaped fixture — hidden 64 · 4 blocks · 4 heads · 2 KV heads (GQA) · head_dim 16 · ffn 256 · vocab 262 · tied embeddings). Data source RULED and closed (P7-W1, 2026-11-14). P7-W2 executed (2026-11-14); P7-W3 executed (2026-11-14); P7-W4 executed (2026-11-15 — `.nvc` checkpoint + bitwise resume proof); P7-W5 executed (2026-11-15 — pre-flight memory budget planning; refusal `NOVA4001` before the first step); P7-W6 executed (2026-11-15 — Phase 7 closure record + deep code audit of `nova-training`). All three Phase 7 exit criteria are met (see PHASE7_REPORT.md v0.7 §14); **acceptance is the project lead's ruling alone — this unit does not accept Phase 7**. The delivered model is a random-weight path sample — not a capability; nothing is published; the 1B/4 GB research target remains a research target, unproven and unclaimed. Phase 8 remains closed. next step = **Review PHASE7_REPORT.md — Phase 7 delivered for review; Phase 8 remains closed**.
**Phase 0 status:** **accepted** — the project lead reviewed `PHASE0_REPORT.md` and ruled on the fourteen open decisions in the session of 2026-11-13 (§2.1)
**Tracked files:** 362 present — 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3 + 27 Phase 4 (including `PHASE4_REPORT.md`) + 22 Phase 5 `nova-tensor` files + 1 Phase 5 `nova-bench` file (`src/schema.rs`) + `PHASE5_REPORT.md` + 4 repair/simulation files (`legacy_simulation.rs`, `hp_tiny.rs`, `unsafe_boundary.rs`, `modern_simulation.rs`) + 8 W2 files (`crates/nova-core`: `Cargo.toml`, `src/{lib,procfs,sysfs,cmd,fs,env}.rs`, `tests/boundary.rs`) + 3 W3 files (`crates/nova-vm-executor/{Cargo.toml, src/lib.rs}`, `crates/nova-conformance/tests/spine_vertical.rs`) + 4 R1 files (`crates/nova-tensor/{src/act_kernels.rs, src/norm_kernels.rs, tests/act_kernels.rs, tests/norm_kernels.rs}`) + 2 R2 files (`crates/nova-vm/tests/tensor_delegation.rs`, `crates/nova-conformance/tests/spine_tensor.rs`) + 4 R3 files (`crates/nova-tensor/{src/rope_kernels.rs, src/attn_kernels.rs, tests/rope_kernels.rs, tests/attn_kernels.rs}`) + 1 R4 file (`crates/nova-tensor/tests/modern_simulation.rs`) + 5 R6 files (`crates/nova-tensor/src/bmm_kernels.rs`, `crates/nova-tensor/src/quant_kernels.rs`, `crates/nova-tensor/tests/bmm_kernels.rs`, `crates/nova-tensor/tests/quant_kernels.rs`, `crates/nova-tensor/tests/reduce_max_min.rs`) + 1 R7 file (`crates/nova-tensor/tests/reduce_arg.rs`) + 1 S-ALL file (`S_ALL_AUDIT.md`) + 10 P6-W1 files (`crates/nova-models/{Cargo.toml,src/{lib.rs,nvm.rs,nvt.rs,fixture.rs},tests/{common/mod.rs,roundtrip.rs,corruption.rs,boundary.rs}}` + `PHASE6_REPORT.md`) + 2 P6-W2 files (`crates/nova-models/src/tokenizer.rs`, `crates/nova-models/tests/tokenizer.rs`) + 4 P6-W3 files (`crates/nova-engine/{Cargo.toml,src/{lib.rs,forward.rs},tests/forward.rs}`) + 2 P6-W4 files (`crates/nova-engine/{src/sample.rs,tests/sampling.rs}`) + 2 P6-W5 files (`crates/nova-engine/{src/generate.rs,tests/generate.rs}`) + 1 P6-W6 file (`crates/nova-engine/examples/local_probe.rs`) + 1 P6-A1 file (`crates/nova-models/tests/real_model.rs`; `fixture.rs`, `nvm.rs`, `lib.rs` edited additively) + 2 P6-A2 files (`crates/nova-engine/src/real_forward.rs`, `crates/nova-engine/tests/real_forward.rs`; `lib.rs` edited additively) + 2 P6-A4 files (`crates/nova-engine/src/real_generate.rs`, `crates/nova-engine/tests/real_generate.rs`; `lib.rs` + `real_forward.rs` edited additively — visibility/fields only) + 2 P6-A6 files (`crates/nova-engine/src/full_chain.rs`, `crates/nova-engine/tests/full_chain.rs`; `real_generate.rs` edited additively — `eos_id` parameter and EOS stop; `tests/real_generate.rs` call sites pass `None`; `lib.rs` edited) + 1 P6-A8 file (`crates/nova-engine/examples/real_probe.rs`) + 1 O6-FIX file (`crates/nova-engine/tests/prefix_fingerprint.rs`; `lib.rs`, `forward.rs`, `generate.rs`, `real_forward.rs`, `real_generate.rs` edited additively — weights fingerprint folded into the KV prefix key); + 1 P7-OPEN file (`PHASE7_REPORT.md`) + 2 P7-W1 files (`docs/fixtures/tiny_corpus_latin.txt`, `docs/fixtures/tiny_corpus_arabic.txt`) + 7 P7-W2 files (`crates/nova-training/{Cargo.toml,src/{lib.rs,ops.rs,loss.rs,backward.rs,train.rs},tests/training.rs}` — workspace `Cargo.toml` and `Cargo.lock` edited) + 1 P7-W3 file (`crates/nova-training/examples/probe.rs`) + 2 P7-W4 files (`crates/nova-training/{src/checkpoint.rs,tests/checkpoint.rs}`) + 2 P7-W5 files (`crates/nova-training/{src/budget_plan.rs,tests/budget_plan.rs}`) + 3 P7-W7 files (`crates/nova-training/examples/probe_qa.rs`, `crates/nova-training/tests/qa_curriculum.rs`, `docs/fixtures/tiny_corpus_qa.txt`; `tests/training.rs` edited additively — parallel-safe temp names); the census is recorded in `DOCUMENT_MANIFEST.md` §7…§76** (each section records the tracked-file census at its time)
**Baseline commit:** Phase 0 baseline is `b532df6` (tag `baseline/phase0-start`); the branch `feat/phase0-foundation` is a pointer to the completed Phase 0 baseline and `master` carries the commits that followed it (currently `39aead3`)
**Current branch:** `feat/phase1-agent-interface`, branched from `master` @ `39aead3` — not from the tag and not from `feat/phase0-foundation`
**Executable code written:** `nova-types` (shared vocabulary), `nova-canonical` (canonical JSON model), `nova-errors` (diagnostic registry), `nova-request` (the request contract), `nova-budget` (hierarchical budget accounting), `nova-capabilities` (the capability document), `nova-session` (lifecycle, grants, isolation, cancellation, teardown), `nova-events` (the `nova.events/1` stream), `nova-validate` (the eight-stage validation pipeline), `nova-agent-interface` (the in-process agent interface), `nova-ipc` (the optional stdio JSON-RPC extension), `nova-stub-executor` (the Phase 1 production stub), `nova-conformance` (the conformance suites), `nova-ir` (the IR core: lattice, module model, validator, the `.nir` container, the builders, the optimizer framework, the legalisation plan, the kernel table), `nova-vm` (the semantic reference interpreter; `ExecutionReport` carries `allocation_count` and `alloc_bytes`), `nova-bench` (the benchmark harness; `nova.bench-result/1`), `nova-models` (Phase 6 P6-W1: the `.nvm` and `.nvt` containers — readers, read-validation, synthetic fixture builder; P6-W2: the native byte-level BPE tokenizer — encode/decode/streaming; P6-A1 addendum (2026-11-14): the §4-shaped real fixture builder — architecture id `2`, GQA shapes, tied embeddings, random weights, a path sample, not the §4 implementation) and `nova-engine` (Phase 6 P6-W3: the synthetic forward pass; P6-W4: the seeded sampler; P6-W5: prefill/decode generation with the paged KV cache; P6-W5.1: the unified `K == V == q` contract; P6-W6: the local measurement example `local_probe.rs` — a path sample, not a supported architecture; §6 of `INFERENCE_ENGINE_SPEC.md` wired in the synthetic limits; P6-A2 addendum (2026-11-14): the §4 real forward pass — `RealModel`; P6-A4 addendum (2026-11-14): real-path generation over the paged KV cache — `real_generate` (K≠V, RoPE pre-write, §6 wired literally: 4-token pages, prefix sharing, COW, LRU, budget charging); P6-A6 addendum (2026-11-14): EOS stop + the full chain — `full_chain` (bytes → native BPE → generate → decode; EOS derived from the tokenizer's special-token table); P6-A8 addendum (2026-11-14): the local probe example `real_probe` (HP-SKY, local only — a measurement artefact gitignored, never committed, never a capability; measurements are local observations of this host, never published)). **No inference engine, no model capability** **No engine, no kernel, no runtime, no memory allocator**

---

## 0. DART Memory — تشخيص وتحسين 2026-11-24

**ما أُنجز:** (1) تحقيق قياسي كامل في RSS (`DART_MEMORY_FORENSICS.md`)؛ (2) تنفيذ `SharedResidualIndex` — فهرس `.dart` يُقرأ مرة واحدة، projctions صغيرة لكل موتر، قارئ ملف محمي بـ `Mutex`؛ (3) إصلاح مطابقة `.ffn.` ورفع الاستبدالات 112 → 196؛ (4) تصحيح المحوّل لتبديل الأبعاد بما يطابق pre-transpose للمحرك؛ (5) إعادة قياس RSS ثلاث مرات. التقرير التنفيذي: `DART_SHARED_INDEX_IMPLEMENTATION.md`.

**النتائج المثبتة:** F16 RSS 3437 MiB · DART قبل 8617 MiB · DART بعد **2251/2249/2271 MiB (متوسط 2257)** — **أقل من 4096 MiB بالقياس**. خطأ التمثيل `3.04e-5 < 1e-3`؛ parity على fixture: `max_abs≈0.0499` (حاجز تجريبي). الاختبارات: 1341 افتراضي / 1344 مع الـ feature، 0 فاشل، 0 تحذيرات.

**ما تبقّى:** التوليد الكامل بالنموذج الحقيقي مع 196 مصفوفة DART تجاوز 300 ثانية لتوكين واحد (قراءات residual من القرص) — لم يُحسَّن بعد. `embed`/`embed_t` ما زالا F16. لا توجد أدلة heap خارجية.

**الخطوة التالية:** تقليل زمن GEMV file-backed (تجميع قراءات البلاطات)، ثم إدخال `embed` في DART إن لزم — كلاهما يحتاج بوابة دقة جديدة.

**الأخطاء المفتوحة:** `D-1` (بطء decode) ما زال مفتوحاً؛ انحراف مخرجات DART عن F16 موثّق؛ DART ليس مساراً افتراضياً (feature `dart-backend` معطّلة)؛ Phase 7 غير مقبولة وADR-0031 مقترح.

---

## 0.1 DART-C3 — تحليل وتحسين الأداء 2026-11-24

**ما أُنجز:** تحقيق C3-A/C3-B بأدوات قياس داخلية (I/O، CRC، زمن GEMM، cache)؛ أُثبتت أربعة أسباب: قراءة مكررة لكل بلاطة، تصادم مفتاح cache بـ `k_start`، تطبيق residual دون ضرب في التنشيط، و196 cache بسقف 256 MiB. نُفّذت تحسينات C3-C: استخدام بايتات الـ cache مباشرة، مفتاح `tile_id` فريد، ضرب الـ residual في التنشيط، وسقف 8 MiB لكل موتر. التقرير: `DART_C3_PERFORMANCE_REPORT.md`.

**القياسات:** fixture `read_ops` 80→64، `bytes` 589824→491520، خطأ F16 0.0499→**7.75e-7**؛ أوضاع base/partial/full مقاسة. النموذج الحقيقي: RSS بعد التحميل 2150–2271 MiB، أثناء التوليد **3764 MiB** (<4096 ✅) مقابل 4866 MiB قبل التقييد. الاختبارات: 1341/1344 ناجحة، 0 فاشل، 0 تحذيرات.

**ما تبقّى:** **زمن التوليد لم يتحسن** — توكن واحد >180 s. السبب: 2.44 GB residual تُقرأ في كل pass بينما ميزانية الـ cache محدودة بـ <4 GiB RSS. محاولات cache مشترك (1 GiB/256 MiB/16 MiB) فشلت أو سببت thrashing.

**الخطوة التالية:** تقليل حجم بيانات الـ residual لكل pass (تنظيم بلاطات أكبر/قراءة متسلسلة دفعة واحدة) أو رفع سقف الذاكرة بإذن صريح — كلاهما خارج نطاق هذه المرحلة.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ انحراف F16/DART السابق تحسّن لكنه غير مطبّق كمسار افتراضي؛ `dart-backend` معطّل افتراضياً؛ Phase 7 غير مقبولة.

---

## 0.2 DART-C4 — Storage Streaming 2026-11-24

**ما أُنجز:** فحص ترتيب البلاطات (0 انقلاب فيزيائي، 1.31 GB فجوات بين الموترات)، واستبدال seek لكل بلاطة بنافذة قراءة متسلسلة واحدة مشتركة بحد 4 MiB مع CRC لكل بلاطة من النافذة. لا تغيير في تنسيق `.dart` ولا إعادة توليد. التقرير: `DART_C4_STORAGE_STREAMING_REPORT.md`.

**القياسات (500 استدعاء GEMM، متوسط 3 تشغيلات):** `read_ops` 753312 → **1603** (≈470×)، زمن GEMM 60798 → **50417 ms** (≈17% أسرع)، RSS أثناء التوليد **3768 MiB** (<4096 ✅)، بايتات +9%. Full-residual مقابل F16: **7.75e-7**. الاختبارات 1341/1344 ناجحة، 0 فاشل.

**ما تبقّى:** توكن واحد ما زال >180 s حتى في وضع Base Only ⇒ المسيطر هو حساب INT8 scalar GEMV لا I/O. لم يُنفّذ double buffering لأنه لا يعالج السبب المسيطر.

**الخطوة التالية:** قرار معماري: نواة INT8 SIMD (أو تقليل حجم residual بقرار quantization منفصل) قبل أي محاولة إضافية لتحسين التخزين.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ `dart-backend` معطّل افتراضياً؛ Phase 7 غير مقبولة؛ RSS أثناء التوليد قريب من السقف (3768/4096).

---

## 0.3 DART-C5 — SIMD INT8 2026-11-24

**ما أُنجز:** نوى AVX2 لـ INT8 GEMV/GEMM في `avx2.rs` (8 مخرجات/متجه، نفس ترتيب العمليات، لا FMA)، ومُوزّع آمن `int8_simd.rs` مع `Policy::Auto` و fallback إلى Scalar و`legacy-mode`. DART يستخدم المُوزّع. التقرير: `DART_C5_SIMD_PERFORMANCE_REPORT.md`.

**القياسات:** microbenchmark GEMV 116.1 → **19.1 ms** (6.1×)؛ على النموذج الحقيقي عند 500 استدعاء GEMM: زمن GEMM 50417 → **41547 ms** (≈17.6%)، RSS ≤3768 MiB (<4096 ✅)، CRC ≈47% من زمن GEMM عند 100 استدعاء ⇒ الاختناق التالي. التكافؤ bitwise مع Scalar مثبت؛ DART/F16 `7.75e-7` محفوظ؛ الاختبارات 1344/1347 ناجحة، 0 فاشل.

**ما تبقّى:** توكن واحد >150 s؛ تحسين CRC32C مطلوب؛ ARM NEON لم يُنفّذ؛ لا اختبار على CPU قديم حقيقي (فقط `legacy-mode`).

**الخطوة التالية:** تحسين CRC32C (slicing-by-8 أو CLMUL بقرار صريح)، ثم إعادة قياس التوكن الكامل.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ `dart-backend` معطّل افتراضياً؛ Phase 7 غير مقبولة.

---

## 0.4 DART-C6 — CRC32C العتادي 2026-11-24

**ما أُنجز:** `crc32c_slicing8` في `nova_ir`، ونواة SSE4.2 CRC32C في `avx2.rs` (unsafe مقصور عليها)، ومُوزّع آمن `crc32c_hw.rs` مع Auto/Scalar/Slicing8/Hardware. ربط نافذة DART بـ `crc32c_fast` مع مفتاح تشخيصي `NOVA_CRC_POLICY`. التقرير: `DART_C6_CRC32C_ACCELERATION_REPORT.md`.

**القياسات:** throughput 337 → 1330 (slicing8) → **6892 MiB/s** (SSE4.2). CRC عند 100 استدعاء 3608 → **203 ms**؛ GEMM عند 500 استدعاء 41547 → **23202 ms** (44% أسرع). زمن التوكن: scalar >420 s · slicing8 285.6 s · **SSE4.2 229.5 s**. RSS **3769 MiB** (<4096 ✅). كل الخلفيات متطابقة bitwise مع المرجع؛ تلف البيانات مكتشف؛ اختبارات 1347/1350 ناجحة.

**ما تبقّى:** زمن التوكن ~230 s ما زال بعيداً عن F16؛ تطبيق الـ residual/gather هو المرشح التالي؛ PCLMULQDQ وARM NEON لم يُنفّذا.

**الخطوة التالية:** تحليل تطبيق الـ residual (bf16 decode + gather) أو قرار PCLMULQDQ بقياس مخصص.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ لا اختبار على CPU قديم فعلي (فقط `ForceScalar`)؛ `dart-backend` معطّل افتراضياً.

---

## 0.5 DART-C7 — Residual Application 2026-11-24

**ما أُنجز:** عدّادات زمن apply/convert/select في `nova_dart::profile`؛ إلغاء تحويل `bytes→u16` لكل بلاطة؛ تطبيق residual متجهي AVX2 مباشر من البايتات مع `ForceScalar` fallback في `residual_simd.rs`؛ نواة unsafe مقصورة على `avx2.rs`. التقرير: `DART_C7_RESIDUAL_APPLICATION_REPORT.md`.

**القياسات:** convert عند 500 استدعاء 441.8 → **3.7 ms**؛ GEMM 23,202 → **20,168 ms** (13%)؛ توكن كامل 229.5 → **198.3 s** (13.6%)؛ RSS ≤3769 MiB (<4096 ✅). SIMD/scalar bitwise متطابق على أنماط محدودة؛ DART/F16 7.75e-7 محفوظ؛ اختبارات 1349/1352 ناجحة.

**ما تبقّى:** الاختناق الآن هو 64.6 GB I/O و96.8M eviction بسبب سقف cache 8 MiB/موتر؛ لا حل ضمن سقف RSS الحالي دون قرار جديد. اختلاف بتات NaN مع أنماط bf16 عشوائية غير محدودة موثّق.

**الخطوة التالية:** قرار معماري: رفع سقف الذاكرة أو تقليل عدد passes؛ لا تحسين تخزين إضافي مجدي تحت 4096 MiB.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ ARM NEON لم يُنفّذ؛ `dart-backend` معطّل افتراضياً.

---

## 0.6 DART-C8 — Cache & Scheduling Audit 2026-11-24

**ما أُنجز:** تدقيق عدّادات C8-A أثبت أن 64.6 GB هي بايتات قراءة فيزيائية لنافذة 4 MiB (15,400 استدعاء read)، وأن طلبات `read_tile` المنطقية ~8.3M (≈22× لكل بلاطة فريدة). اكتُشف خطأ قياس: عدّادات cache تراكمية تُجمع كل استدعاء ⇒ تضخيم evictions من 1.78M إلى 6.58M عند 1300 استدعاء؛ أُصلحت إلى delta مع اختبار انحدار. جُعل قياس الزمن opt-in (`NOVA_DART_PERF`). التقرير: `DART_C8_CACHE_SCHEDULING_REPORT.md`. الأدلة الدائمة: `$NOVA_EVIDENCE_DIR/C8/`.

**القياسات:** hit rate ≈7.2%؛ evictions≈misses ⇒ كل إدراج يُخرج بلاطة؛ reuse distance ≈ التوكن الكامل مقابل سقف 8 MiB/موتر (مصفوفة FFN تحتاج ~27 MB). RSS 3616 MiB (<4096 ✅). زمن التوكن: C7 198.3 s مقابل C8 221.3/222.9 s (تشغيلان مكتملان، آخران تجاوزا 300 s) ⇒ **لا تحسن مثبت**. الاختبارات 1349/1353 ناجحة، 0 تحذيرات.

**ما تبقّى:** لا توجد إعادة استخدام كافية تحت سقف 4096 MiB؛ لم يُنفّذ جدول بلاطات متقدم (لا دليل يدعمه بعد تصحيح العدّادات).

**الخطوة التالية (C9):** قرار معماري: رفع سقف RSS إلى ~6 GiB أو تقليل عدد passes — لا فائدة متوقعة من مزيد cache ضمن 4096 MiB.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ تباين زمن التوكن مرتفع على المضيف؛ لا قياس cache-miss على مستوى CPU (perf غير متوفر).

---

## 0.7 DART-C9 — القرار المعماري 2026-11-25

**ما أُنجز:** إعادة baseline مضبوط (CPU i5-7200U، AVX2+SSE4.2، load 1.36، RAM متاحة 10.4 GB؛ 3 تشغيلات عند 500 استدعاء GEMM: 18.4/22.2/23.2 s، 6.72 GB I/O، RSS 3769 MiB). اختبار ميزانيات 8/10/12/16/32/64 MiB لكل موتر؛ تحليل pass reduction؛ قرار معماري. التقرير: `DART_C9_ARCHITECTURAL_DECISION_REPORT.md`. الأدلة: `$NOVA_EVIDENCE_DIR/C9/`.

**النتائج:** 32–64 MiB تخفض I/O إلى 2.94 GB وتُلغي الـ evictions لكن RSS ~5000 MiB (**فوق السقف**). 10 MiB تبقى تحت السقف (3945 MiB) لكنها لا تحسّن I/O أو الزمن. تقليل passes مستحيل بسبب الاعتمادية السببية. لم تكتمل محاولات التوكن الكامل خلال 300 s. الدقة 7.75e-7 محفوظة؛ الاختبارات 1349/1353 ناجحة.

**ما تبقّى:** قرار خارجي: رفع السقف إلى 6 GiB (فائدة تقنية مثبتة) أو إغلاق المسار. لا تغيير افتراضي معتمد.

**الخطوة التالية (C10):** انتظار تفويض رفع RSS إلى 6 GiB، أو قرار quantization جديد لتقليل حجم الـ residual. لا توصية ثالثة تحت 4096 MiB.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ تباين زمن التوكن مرتفع؛ لا قياس توكن كامل نهائي للمسار A.

---

## 0.8 DART-C10 — Residual Quantization Prototype 2026-11-27

**ما أُنجز:** تحليل توزيع residual من `model.dart` (bf16-style 16-bit، tile 64×64/8192 B، قيم ≤2.4e-3، صفر 10–27%، outliers <0.03%)؛ Prototype مستقل `quant_prototype.rs` لـ INT8/INT4 block scaling مع مفكّك Scalar وAVX2 (INT8)؛ تحقق عددي واسع. التقرير: `DART_C10_RESIDUAL_QUANTIZATION_REPORT.md`. الأدلة: `$NOVA_EVIDENCE_DIR/C10/`.

**النتائج:** INT8 block=4096: 8,200 B (2×)، max_abs 9.37e-6، cosine 0.99996. INT4 block=64: 4,608 B (3.55×)، max_abs 1.67e-4، cosine 0.99762. مفكّك INT8 AVX2 98.7 → 20.2 ms (≈4.9×) وبتطابق bitwise. الاختبارات 1353/1357 ناجحة، 0 تحذيرات. **لا قياس RSS/GEMM/توكن للprototype** (غير مدمج).

**ما تبقّى:** دمج تجريبي خلف feature مع صيغة ملف تجريبية وCRC، ثم قياس توكن كامل قبل أي اعتماد.

**الخطوة التالية (C11):** دمج INT8 block=4096 في feature منفصلة وقياس I/O/RSS/الزمن والدقة مقابل C9.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ INT4 مفكّكه Scalar فقط؛ Prototype بلا CRC/صيغة ملف؛ لا يُغيّر المسار الافتراضي.

---

## 0.9 DART-C11 — INT8 Experimental Integration 2026-11-27

**ما أُنجز:** حسم تعارض الحجوم (8200 B كانت لـ8192 عنصراً؛ بلاطة DART الحقيقية 4096 عنصراً ⇒ BF16 8192 B). صممت صيغة `DART v2Experiment` بـ magic/version/quant-type/block/CRC مستقل لكل tile وللindex وللهيدر. دمج INT8 block-scaled خلف feature `dart-int8-experimental` مع أمر `nova convert-int8`. بلاطة حقيقية: block=4096 فشل (>1e-3)، block=256 نجح (≈6e-6). التقرير: `DART_C11_INT8_INTEGRATION_REPORT.md`. الأدلة: `$NOVA_EVIDENCE_DIR/C11/`.

**النتائج:** ملف تجريبي 1,591,806,016 B / 376,848 بلاطة (ضغط residual ≈1.94×)؛ 8 بلاطات حقيقية max_abs 3.6e-6…1.18e-5؛ CRC/تلف/تزامن/إصدار مدعوم في الاختبارات؛ 1354 افتراضي و1361 مع feature، 0 فاشل/0 تحذيرات. **BF16 بقي افتراضياً**. **لا قياس RSS/Physical I/O/زمن توكن** لأن INT8 غير موصول بـ `load_dart`.

**ما تبقّى:** دمج `ExperimentalResidualIndex` في `load_dart` خلف feature وقياس الأداء الكامل.

**الخطوة التالية (C12):** ربط INT8 بمسار التحميل التجريبي، قياس RSS/IО/زمن التوكن/الدقة مقابل BF16 قبل أي اعتماد.

**الأخطاء المفتوحة:** `D-1` ما زال مفتوحاً؛ INT4 لم يُدمج؛ لا اختبار CPU قديم حقيقي؛ لا تحسن أداء مُعلن.

---

## 1. Completed — with evidence

### 1.1 Architecture direction

The project was reframed from a programming-language project to an **AI-Native Computing System**. Three contracts are now separated and specified independently:

| Contract | Document | Status |
|---|---|---|
| NOVA Agent Interface (public surface) | `NOVA_AGENT_INTERFACE_SPEC.md` | Written |
| Structured Request (request contract, `nova.request/1`) | `STRUCTURED_REQUEST_SCHEMA.md` | Written |
| NOVA IR (internal central representation) | `NOVA_IR_SPEC.md`, `spec/ir/nir-format.md` | Written |

The boundaries between the **AI Model**, the **Agent Host** and **NOVA** are defined in `ARCHITECTURE.md` §2 and `SECURITY_MODEL.md` §2. NOVA embeds neither a model nor an agent host.

### 1.2 Specification set

| Area | Documents | Status |
|---|---|---|
| Core project | `README.md`, `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `DOCUMENT_MANIFEST.md` | Written |
| Agent-facing contracts | `NOVA_AGENT_INTERFACE_SPEC.md`, `AGENT_CAPABILITY_DISCOVERY_SPEC.md`, `STRUCTURED_REQUEST_SCHEMA.md`, `AGENT_ERROR_CODES.md`, `AGENT_SESSION_MODEL.md` | Written |
| IR and execution | `NOVA_IR_SPEC.md`, `spec/ir/nir-format.md`, `NOVA_GRAPH_EXECUTION_MODEL.md`, `COMPILER_SPEC.md`, `RUNTIME_SPEC.md` | Written |
| Engines | `MEMORY_ENGINE_SPEC.md`, `TENSOR_ENGINE_SPEC.md`, `INFERENCE_ENGINE_SPEC.md`, `TRAINING_ENGINE_SPEC.md`, `MODEL_FORMAT_SPEC.md` | Written |
| Governance | `SECURITY_MODEL.md`, `BENCHMARK_PLAN.md`, `SURFACE_LANGUAGE_SPEC.md` | Written |
| Reporting | `STATE.md`, `PHASE0_REPORT.md` | Written |

### 1.2.1 Phase 1 progress

| Unit | Scope | Status |
|---|---|---|
| W1 | The project-lead ruling recorded; the Rust workspace established (13 crates, zero external dependencies) | **Done** — §2.1, T-17…T-25 |
| W2 | Crate layout normalised to `src/lib.rs`; `nova-types` and `nova-canonical` implemented | **Done** — T-26…T-31 |
| W3 | `nova-errors` (the diagnostic registry) and `nova-request` (the request contract) | **Done** — T-32…T-38 |
| W4 | `nova-budget` + `nova-capabilities` | **Done** — T-39…T-45 |
| W5 | `nova-session` + `nova-events` | **Done** — T-46…T-51 |
| W6 | `nova-validate` | **Done** — T-52…T-58 |
| W7 | `nova-agent-interface` | **Done** — T-59…T-63 |
| W8 | `nova-ipc` + `nova-stub-executor` + conformance | **Done** — T-64…T-70 |
| Phase 1 accepted | The acceptance of the phase's exit criteria by the project lead, recorded in `PHASE1_REPORT.md` | **Accepted 2026-11-13** — T-71 |
| Phase 2 accepted | The acceptance of Phase 2's four exit criteria by the project lead, recorded in `PHASE2_REPORT.md`; the strict-positive bound rule is restored; the adopted `.nir` readings are accepted; `O-phase2-04` left pending | **Accepted 2026-11-13** — T-101…T-104 |
| P-W1 done | `nova-ir` — the lattice, the value model, the six-region registry and the op catalogue at metadata level | **Done 2026-11-13** — T-72…T-75 |
| P-W2 done | The IR module model (`nova-ir/src/module.rs`) and its static validator (`nova-ir/src/validate.rs`, 23 tests); no `.nir` reader/writer, no VM, no engine | **Done 2026-11-13** — T-76…T-80 |
| P-W3 done | The `.nir` container reader and writer (`nova-ir/src/nir_read.rs`, `nir_write.rs`, `nir.rs`, `crc32c.rs`; 18 tests); no VM, no engine, no `.nir` file created | **Done 2026-11-13** — T-81…T-86 |
| P-W4 done | The `nova-vm` semantic reference interpreter (the ADR-0025 oracle; 31 tests): bounded regions, deterministic reductions, seeded RNG, trace; no engines, no `.nir` | **Done 2026-11-13** — T-87…T-93 |
| P-W5 done | The provenance surface in the `DEBUG` section (round-trips byte-for-byte, excluded from the canonical comparison, never on a semantic path) and the Phase 2 exit-criteria evidence (`PHASE2_REPORT.md`, the round-trip conformance test) — delivered for review and **accepted the same day** | **Done 2026-11-13** — T-94…T-100; accepted — T-101…T-104 |
| Phase 2 accepted | The acceptance of the phase's exit criteria by the project lead, recorded in `PHASE2_REPORT.md` | **Accepted 2026-11-13** — T-101…T-104 |
| Phase 3 accepted | The IR builders (six intents, provenance-bearing), the two lead-added IR ops, the optimizer framework with `OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC` (registered, disabled), the legalisation plan and the kernel-selection table (descriptors only), the benchmark harness, and the Phase 3 exit evidence (`PHASE3_REPORT.md`) | **Accepted 2026-11-13** — T-105…T-148; one exit criterion not met (no measurement recorded — `O-phase3-04` stays open) |
| Phase 4 — **accepted 2026-11-13 · re-audited 2026-11-14 (§5.1 + HP-TINY + full re-verification)** — P4-W1…P4-W5 done — PHASE4_REPORT.md (§10 appendix) | The runtime core, the memory-engine foundation and the **graph runner** (`nova-runtime`): the NOVA ABI v0 semantic contract, the allocator facade over the one accountant, the arena/pool/aligned/scratch/fallback paths, the counters, the execution zones per region kind, the cooperative cancellation, the resource registry, the event trace and the teardown accounting; **the streaming weight arena and the paged KV cache** (`P4-W3`) and **memory-pressure management with the degradation ladder** (`P4-W4`): prefetch → batch → context → quant → refuse, every step a `nova.events/1` warning (`NOVA4014`); no `mmap`, no engine, no degradation ladder beyond the specified one, no engine, no threads, no scheduler execution; **P4-W5** delivered `PHASE4_REPORT.md` (`464ecc7`); the acceptance is recorded in `73b377a`, `ROADMAP.md` (Phase 4 status) and this ledger | **Accepted 2026-11-13** — T-181…T-186 |
| Phase 5 — **Accepted with recorded conditions (2026-11-14, T-286, da541e4)** (P5-W1…P5-W7 done, `PHASE5_REPORT.md` **v1.8** — repair pass applied; **W1** constitutional coherence done; **W2** done: the `nova-core` OS-boundary crate — **W3 done**: the vertical spine `agent → validate → IR → nova-vm → result ok:true` runs end to end in `spine_vertical` with no stub executor; **W4 done**: the v1.2 report sync; **R1 done**: the `act.*` and `norm.*` kernels — `relu/gelu/silu/sigmoid/tanh/softmax` + `norm.rms/norm.layer`; **R2 done**: `nova-vm` delegates f32 lanes to nova-tensor; **R3 done**: catalogue completion — `act.swiglu` (`gate · silu(x)`), `rope.apply`/`rope.rotate_half`, `attn.scaled_dot_product`/`attn.causal_mask`/`attn.grouped` (GQA/MQA); all four active passes measured once each on HP-SKY (local observations only; **not published claims**; artefacts untracked); **R4 done**: `norm.batch` implemented; `modern-mode` (HP-MODERN detection simulation; AVX-512F reported, served by the AVX2 kernels, no AVX-512 executed); `HP-ARM` declared unavailable in this phase (deferred, `ADR-0027`); **R5 done — §7 completed** (`attn.scaled_dot_product`, `attn.grouped`, `act.swiglu` rows **added**, nothing modified); the final verification meal ran (step 8 found and fixed an `unwrap_or(Effect::Pure)` in OP-CSE's `is_pure` — pinned by a test; **720 passed**); **R6 done** (the full audit: all 21 crates build offline with **0 warnings**; `reduce.max`/`reduce.min` and `matmul.bmm` and `quant.*` (`int8_sym` absmax) implemented; one fusion verification-record defect found and fixed; **747 passed**); **R7 done** (catalogue closure — `reduce.argmax`/`reduce.argmin` implemented with first-max/first-min (lead ruling 2026-11-14), `nova-vm` f32 arg lanes delegated; §7 gains exactly one exact row; **766 passed**)) | **Nova Tensor Engine optimization stack** (`nova-tensor`): P5-W4 threading & blocking carried forward; **P5-W5 adds** operator fusion (`FusedChain` for elementwise chains), adaptive intelligence (`AdaptiveIntelligence` with `HardwareProfile` and kernel selection), auto-tuning (`Autotuner` with candidate kernels, measurement, per-profile caching), and quantization calibration (`calibrate` for `int8_sym`, `int4_sym_g128`, `int4_affine_g64` scales with `NOVA8023` refusal). **P5-W6 adds** the benchmark harness reworked to the `nova.bench-result/1` result schema (`crates/nova-bench`): the paired runner (pass-enabled vs pass-disabled) executed through the `nova-vm` reference interpreter, raw samples per arm (nanos from the injected clock, operations, allocation count, in-memory artefact bytes, warm-ups flagged and excluded from the statistics), the §8 artefact set (`result.json` source of truth, `summary.md`, `env.json`, `command.txt`, `stdout.log`) under `bench/results/<date>/<profile>/<benchmark-id>/`, deterministic FNV-1a-64 run ids, environment capture (CPU features, total/available RAM, `rustc`/`cargo` versions, git revision); `nova-vm`'s `ExecutionReport` gained the additive `allocation_count`/`alloc_bytes` fields. No measurement engine, no engine benchmark, no `.nir` on disk, no performance claim, no AVX-512, no GPU, no engine, no SIMD beyond AVX2. | **Started 2026-11-13** — T-200…T-235, W2…W4 done (T-240…T-248), **R1 done** (T-249…T-255), **R2 done** (T-256…T-262), **R3 done** (T-263…T-270), **R4 done** (T-271…T-274), **R5 done** (T-275) and **R6 done** (T-276…T-281); next step = **Accepted with recorded conditions (2026-11-14, T-286, da541e4)** — see `PHASE5_REPORT.md` §15 and `STATE.md` `T-286`; the eight recorded conditions remain binding as written; the Phase 6 opening was subsequently ordered explicitly by the project lead (T-294) |
| Phase 3 delivered for review | The IR builders (six intents, provenance-bearing), the two lead-added IR ops, the optimizer framework with `OP-CONST`, `OP-DCE`, `OP-CSE`, `OP-SHAPE-SPEC` (registered, disabled), the legalisation plan and the kernel-selection table (descriptors only), the benchmark harness, and the Phase 3 exit evidence (`PHASE3_REPORT.md`) | **Delivered 2026-11-13** — T-105…T-147; next step = project-lead review |

**W2 — what was delivered:**

* **Crate layout normalised (O-12).** All thirteen crates moved from `crates/nova-*/lib.rs` to
  `crates/nova-*/src/lib.rs`, and the `[lib] path` override was removed from every manifest, so
  cargo's default target path applies. The move was made with `git mv`, so the history shows a
  rename rather than a delete-and-add.
* **`nova-types` — the shared Phase 1 vocabulary.** Schema ids (8), the effect set (6), the
  execution tiers with their semantic order (5), the error-code families (9) with the shape of a
  code and the three severities, and the type-lattice names (scalar types, storage elements, rank,
  shape symbols). It contains **no validation logic, no IR logic and no error registry**: the
  registry is `nova-errors` (W3) and the validator is `nova-validate` (W6). `Grad<T,D>` is
  **excluded** and explicitly reserved for type system 1.1, per the 2026-11-13 ruling.
* **`nova-canonical` — the canonical JSON model of ADR-0024.** A value model whose objects are
  `BTreeMap`s, so the canonical key order is the ascending byte order of the keys and never
  depends on insertion order or on a hash seed; a strict reader that rejects malformed input with a
  structured error and never panics; and a writer with one fixed escaping policy, decimal integers,
  shortest round-tripping floats that stay distinguishable from integers, compact output, LF-only
  line endings and no byte-order mark. Duplicate keys are an error at parse time, never a silent
  last-wins.
* **Zero external dependencies.** The workspace still resolves entirely against `std`; `libc` is
  not used.

**W3 — what was delivered:**

* **`nova-errors` — the diagnostic registry.** A faithful Rust transcription of
  `AGENT_ERROR_CODES.md`: all **105** published codes, each with its name, its severity and its
  stage, written out as an explicit static table. The registry is verified *mechanically*, not by
  hand: `tests/registry_coverage.rs` parses the document and checks agreement in **both**
  directions — every documented code has an entry, every entry is documented, every severity and
  stage matches, the counts are equal, every family is covered, and the reserved internal range
  `NOVA<x>990`–`NOVA<x>999` is never exposed to a client. A deliberate drift of the table (a
  dropped code, a changed severity, a duplicated code) was injected to confirm the test fails.
  The crate also owns the `nova.error/1` **diagnostic** type, whose severity and stage are taken
  from the registry rather than from the call site, so they cannot drift.
* **`nova-request` — the request contract.** The `nova.request/1` deserialiser, the envelope-shape
  validation and the canonical writer. The **envelope** is typed (schema id, request id, client,
  intent, requires, resources, seed); the **payload** is kept as a canonical value and is not
  interpreted, because payload conformance belongs to the validator (W6). Every rejection carries a
  registered code, and the two published examples (§9.1, §9.2) parse and round-trip.
* **A real defect found and fixed.** The canonical reader reported a *truncated* document as
  `UnexpectedToken`; the registry's wording for end-of-input is `NOVA0101` ("the request bytes could
  not be decoded"), and `NOVA0102` is for "a token appeared where the grammar does not allow it".
  The reader now distinguishes the two, so `{"a":1` and `{"a":}` map to different codes.
* **Fuzzing.** A seeded, deterministic corpus in `nova-request`: the published examples, malformed
  documents, every byte-mutation and truncation of every seed, and **5 000** generated documents
  from an explicit PRNG (no external crate, no framework). No panic, no unbounded recursion, no
  unbounded allocation; a 100 000-deep document is refused with `NOVA0108` and an oversized one
  with `NOVA0109`.

**W4 — what was delivered:**

* **`nova-budget` — the accounting half of the memory budget.** The hierarchy
  `process → session → model → layer → operation` (`MEMORY_ENGINE_SPEC.md` §4.1), a
  `ResourceEnvelope` that declares a ceiling per level, and a `Ledger` that holds the bytes reserved
  at each level, the peak, the outstanding reservations and the release counters. A reservation is
  granted **only if every level on the path can accommodate it**, and it is taken **before** the work
  starts — there is no "try it and see". A refusal leaves the accounting untouched and names the
  **narrowest** level that could not accommodate the request, so the caller is told which ceiling to
  raise. Every addition is checked: an overflow is **refused**, never wrapped.
* **The structured refusal.** `OutOfBudgetError` is a **value, not an abort** (`MEMORY_ENGINE_SPEC.md`
  §4.4): it carries the registered code, the failing level, the path, the requested bytes, the
  available bytes and the reserved bytes. The code is chosen by the failing level — `NOVA4001`
  (`memory_budget_exceeded`) for a session-or-above overrun, `NOVA4021` (`budget_charge_exceeded`)
  for an operation-level charge — and it is looked up in the `nova-errors` registry at construction,
  so a refusal always names a published code. No code was invented.
* **The crate allocates nothing.** `nova-budget` counts; it does not allocate, does not call an
  allocator, does not map memory and does not run anything. `reserved_bytes` is an accounting figure,
  not a measurement of the process's resident set. The crate claims no ability to prevent memory
  exhaustion — it claims only that an over-budget request is refused **safely and structurally**,
  which is the distinction `MEMORY_ENGINE_SPEC.md` §4.5 draws.
* **`nova-capabilities` — the `nova.capabilities/1` document.** All ten sections of
  `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3: `schema`, `generated_at_ms`, `versions`, `hardware`,
  `operations`, `types`, `constraints`, `formats`, `quantization_schemes`, `benchmarks`. The
  operation catalogue holds **50** published operations — the high-tier convenience operations, the
  low-tier graph builder with the tensor operations, and the inference, training and data
  operations — each with its tier, signature, effects, minimum tier, resource **hints**, error codes
  and notes. Every effect comes from the published effect set, every error code is registered, and
  every minimum tier is a published tier; a test checks all three against `nova-types` and
  `AGENT_ERROR_CODES.md` directly.
* **The hardware profile is detected, not assumed.** `std::arch::is_x86_feature_detected!` for the
  CPU features, `/proc/cpuinfo` for the vendor, model and core counts, `/proc/meminfo` for the
  memory, `/sys/devices/system/cpu/cpu0/cache/` for the cache sizes, and `/proc/version` for the
  kernel. A figure that cannot be detected is **absent** (`null`), never guessed. The `profile_id` is
  `HP-SKY` only when the machine's own characteristics match that published profile; otherwise it is
  `UNKNOWN`, because attributing another machine's specification to this one would be a false claim.
* **`.nir` stays non-writable.** The IR container is compiler output: agents read it and never author
  it (ADR-0013). The `writable` flag is `false` for `.nir` and `true` for the four artefact kinds,
  and a test asserts exactly that.
* **One source of truth for the constraints.** The limit values of
  `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5 are exported as Rust constants, the document is rendered
  from them, and a test compares the two — so `nova-validate` (W6) can enforce exactly what the
  document publishes, and the catalogue cannot publish a limit the validator does not enforce. The one
  machine-dependent constraint is `max_threads`: the published ceiling (4) bounded by the machine's own
  logical thread count (4 here, so the two agree).
* **The document is deterministic.** It carries no wall-clock time and no random value:
  `generated_at_ms` is a **monotonic offset** (zero by default), and two builds of the same profile
  produce byte-identical canonical bytes. The one live figure is `ram_available_bytes`, which the
  discovery specification defines as *the currently available amount at discovery time* and as
  advisory; every other detected field is stable between two detections.
* **Benchmark identifiers are only ever published ones.** `BENCHMARK_PLAN.md` names the benchmark
  identifiers by group (`BM-COMP-*`, `BM-RUN-*`, `BM-MEM-*`, `BM-TENSOR-*`, `BM-INFER-*`, `BM-TRAIN-*`,
  `BM-FMT-*`) and spells out two concretely: `BM-TENSOR-GEMM-AVX2` and `BM-MEM-BUDGET-LIMIT`. The
  catalogue publishes those two and the seven group namespaces, and **no identifier was invented**; a
  test asserts that every identifier the catalogue publishes appears verbatim in `BENCHMARK_PLAN.md`.
  No measurement, throughput or speed is claimed anywhere.

**W5 — what was delivered:**

* **`nova-events` — the `nova.events/1` stream.** A bounded ring of `MAX_EVENTS_BUFFERED` (4096,
  taken from the published constraint catalogue in `nova-capabilities`, so the two cannot drift), an
  append-only event log whose sequence numbers are issued by the session-owned counter and increase
  monotonically along the retained stream, a monotonic clock only (`std::time::Instant` in production,
  an explicit `LogicalClock` in tests — `at_ms` is an elapsed-time offset, never a wall-clock
  timestamp), a `nova.events/1` canonical document writer and a strict reader whose rejections carry
  registered codes, and an overflow law: when the ring is full the oldest event is evicted and the
  overflow is reported as a `warning` event carrying `NOVA7008` (`event_buffer_overflow`), with the
  exact eviction count — never dropped silently. The ring never exceeds its capacity. The events of
  one request and the lifecycle events are totally ordered by the single per-session sequence; the
  events of different sessions carry no ordering relationship, because the counter belongs to the
  session.
* **`nova-session` — the session model.** The lifecycle of `AGENT_SESSION_MODEL.md` §2
  (`created → capabilities granted → ready ⇄ busy → draining → closed`); the capability discipline of
  §4: a session holds only `pure` until a manifest is installed, the **first** manifest is the
  issuance and later manifests may only narrow or revoke — widening requires a new manifest from the
  Agent Host (ADR-0026) and is refused with `NOVA3001`; a request whose effects are not a subset of
  the granted set is refused at admission with `NOVA3002` (`NOVA3004` for `unsafe`, `NOVA3005` for
  `net`) **before** any validation, lowering or budget charge; the refusal names the missing effect;
  revocation is immediate for admission. The resource envelope of §5 is accounting only — it refuses
  or accounts, it never maps memory, and it claims no ability to prevent exhaustion. Isolation of
  §6: every session owns its grants, envelope, ledger, cancellation token, counters and event stream;
  there is no shared mutable state. Cancellation (§7) is cooperative and scoped, and it is a
  **distinct outcome** (`NOVA7009`), not a failure — a request-scope cancellation leaves the session
  `ready`, a session-scope cancellation moves it to `draining`. Teardown (§10) is deterministic and
  complete: every outstanding reservation is returned, the final accounting report is emitted as the
  detail of a terminal `completion` event, and the session becomes `closed`, terminal.
* **Two defects found and fixed (P1-9, P1-10).** (i) `AdmissionRejection::missing_effect` existed but
  nothing populated it, so the admission refusal for an ungranted effect did **not** name the missing
  effect, contrary to `AGENT_SESSION_MODEL.md` §4 and to the crate's own API; the effect-refusal path
  now carries the missing effect. (ii) On buffer overflow the `warning` event was sequenced **before**
  the event that triggered the overflow and pushed into the ring first, so the retained stream was
  not monotonic in the sequence numbers — contrary to `AGENT_SESSION_MODEL.md` §9, rule 1; verified
  with a temporary scratch check (since deleted) showing `NonMonotonic { previous: 4098, current:
  4097 }` from `nova_events::check`, fixed by appending the triggering event before the warning. All
  eviction semantics — two evictions per overflow, the warning always observable, the ring never
  over capacity — are unchanged.
* **One test defect fixed (the only change to the tests' expectations).** The lifecycle test expected
  `CAPABILITY_NOT_GRANTED` (`NOVA3002`) for an ungranted `net` effect, although the implementation
  refuses `net` with the more specific `NETWORK_NOT_PERMITTED` (`NOVA3005`). The test now imports
  `NETWORK_NOT_PERMITTED` and asserts `code == NETWORK_NOT_PERMITTED`, `code == "NOVA3005"` and
  `missing_effect == Some(Effect::Net)`. The map in `src/lib.rs` was not touched by this change. A
  second test carried an unused `mut` (`session_isolation.rs`), removed.
* **The session is not a process, a container or a thread.** It starts no thread, maps no memory,
  allocates no buffer and executes nothing; the observation points of a cancellation (region
  boundaries, loop iterations, kernel boundaries, budget checkpoints) belong to the runtime, which
  lands later. `#![forbid(unsafe_code)]` in both crates; no external crate, no `libc`; no wall-clock
  timestamp, no random source, no `l_tid`, no UUID anywhere in the events.

**W6 — what was delivered:**

* **The eight-stage pipeline, in the published order.** `nova-validate` implements
  `STRUCTURED_REQUEST_SCHEMA.md` §5 exactly: (1) envelope — schema id, required fields, identifier form;
  (2) deserialisation — types, ranges, enumerations, canonical form (a document that passed stage 1
  yields stage-2 diagnostics by construction); (3) schema — the payload against the intent's schema;
  (4) capability — `requires.effects` and the effects of every catalogue operation of the plan against
  the session's grants; (5) resource — `resources` against the session envelope, plus a shape-driven
  memory estimate of the concrete tensors (symbolic dimensions are left out, never guessed);
  (6) type / shape — the lattice, duplicate identifiers, the cycle check, the elementwise
  broadcasting rule, the published node ceiling; (7) IR plan construction — region legality, the
  published `MAX_CONTROL_BOUND` and `MAX_REGION_NESTING` enforcement, the seed rule, provenance;
  (8) emission — the canonical serialisation of the plan. The **first** rejecting stage is returned
  with its full diagnostic set; later stages never run, and validation is deterministic.
* **The catalogue is the authority, mechanically.** Every operation published in
  `nova-capabilities` validates through the pipeline (50/50); every effect each operation requires
  is in the published effect set; every tier is published; every code each operation lists in its
  `errors` field is registered. Each catalogue operation is reachable through its intent (tensor and
  const ops via `build_graph`, `data.stream` via a training request carrying `data`, `training.step`
  and `training.checkpoint` as graph ops).
* **Every rejection carries a registered code.** The validator names 34 codes, all published in
  `AGENT_ERROR_CODES.md` and all present in `nova-errors`; a test parses the document and asserts the
  agreement, and a battery of scenarios through the public pipeline asserts that every code actually
  emitted is registered. Unknown-field rejection (`NOVA1002`), unknown enum value (`NOVA1003`),
  catalogue-unknown op (`NOVA1001`), grant precision (`NOVA3002`/`NOVA3003`/`NOVA3004`/`NOVA3005`),
  envelope overrun (`NOVA4001`), thread limit (`NOVA4022`), wall clock (`NOVA4023`), unbounded bound
  (`NOVA5014`), cycle (`NOVA5016`), missing seed (`NOVA5017`), duplicate identifier (`NOVA5025`) and
  the stage-1 set (`NOVA0101`…`NOVA1010`) are all exercised by test.
* **"First stage error comes first" is proven, not claimed.** `tests/pipeline_order.rs` injects an
  error latently present at a later stage alongside the stage that must win, for stages 1–7 (stage 8
  is infallible by construction), and asserts the earliest stage wins, with only that stage's codes.
* **The capability matrix is exhaustive.** All 2^5 = 32 declared sets × all 32 granted sets × 3
  intents = 3072 cases agree with the documented rule (the first missing effect in the published
  order decides; `unsafe` → `NOVA3004`, `net` → `NOVA3005`, otherwise `NOVA3002`), including the
  operation-level rule (an ungranted catalogue-required effect refuses even a fully declared request).
* **What W6 emits is the plan, never IR.** The `IrPlan` carries the request's identity and intent, the
  region kinds from the published six, the declared loop bound (training's `steps`), one provenance
  record per planned operation with its `request_path` (`intent` or `payload.graph.nodes[i].op` or
  `payload.data`), the declared and catalogue-required effect sets (sorted) and the seed. No `.nir`
  is produced, nothing is written to disk, no kernel runs, no memory is mapped, no benchmark is
  executed. `run_benchmark` is a catalogue-identity check only — the id must be published; no
  measurement exists or is claimed.
* **Determinism is a tested property.** Two runs of the same document produce equal plans and equal
  failure values; the plan bytes survive a parse → re-canonicalise round-trip unchanged; provenance
  ordinals are sequential; the effect summaries are sorted.
* **Two defects found and fixed (P1-11, P1-12).** (i) The Kahn in-degree for cycle detection counted
  references to graph *inputs* as dependencies, so a single-node graph was reported as a cycle —
  fixed so only node outputs count; the cycle is reported as one diagnostic naming all cyclic nodes,
  sorted and capped. (ii) Optional payload fields of the sampling/context/kv_cache/batching/
  optimizer/checkpoint objects were treated as mandatory (phantom `NOVA1006`); the validator now
  distinguishes required from optional exactly as §4 publishes them. The decisions are recorded in
  §2.2.5.

**W7 — what was delivered:**

* **The in-process public surface, per `NOVA_AGENT_INTERFACE_SPEC.md` §2.1.** `LocalNovaAgentInterface`
  implements the typed API: `capabilities` (the cached `nova.capabilities/1` document,
  `generated_at_ms = 0`, byte-reproducible between calls on one instance), `operations(filter)` (an
  unknown id in the filter matches nothing — an empty list is the documented answer, a registered
  code is not fabricated; a *submitted request* naming an unpublished operation id is refused with the
  registered `NOVA1001`, exercised by test), `open_session` (first manifest is the issuance, narrowing
  only after; envelope declared by the caller), `session_info`, `close_session` (teardown report via
  nova-session; pending requests are drained to `cancelled` first), `submit`, `status`, `result`,
  `cancel`, `events` (an owned snapshot; the live stream is never exposed), `inspect_ir` (the
  validated plan, `nova.ir/1`) and `inspect_capabilities`.
* **The failure paths are structured and registered.** Every refusal is a `Result<_, InterfaceFailure>`
  carrying every diagnostic of its stage; `InterfaceFailure::error_document` maps it to the published
  `nova.error/1` shape. Unknown handles are never a panic — cross-instance handles are invalid, which
  is what makes handles unforgeable (`NOVA7005`). A closed session refuses submissions (`NOVA7002`);
  a missing executor refuses `result` (`NOVA7003`); a cancelled request refuses `result`
  (`NOVA7009`); an ungranted `net` effect is refused with the precise `NOVA3005` before the executor
  is reached, and a graph naming `no.such.op` is refused with `NOVA1001` — the executor is never
  invoked in either case (both asserted, with a counting stub executor).
* **Synchronous, single-threaded, in-process execution.** The executor is a trait object (`Executor`)
  installed with `set_executor`; it runs inline on the caller's stack inside `result()`. No async
  runtime, no threads, no cross-thread backpressure machinery is built — an executor may re-enter the
  interface, and no instance-held lock is held while it runs. Phase 1 ships no execution engine; the
  production stub executor and the IPC transport are W8. Without an executor, `submit`/`status` work
  and `result` fails with the registered `NOVA7003` — documented, not hidden.
* **No fabrication.** The interface emits **no** phase events of its own (only nova-session's
  admission/terminal events appear in the stream), no wall-clock figure anywhere, no measurement in
  any metric (`null` unless the executor measured it), and no `.nir`, file or directory is ever
  written. The one artifact the interface curates is the validated plan plus `plan_hash`, an
  **FNV-1a-64** digest of the canonical plan bytes — labelled non-cryptographic, never a substitute
  for the artefact model's `hash_alg`.
* **Provenance is inspectable.** `inspect_ir` renders `nova.ir/1` with one region per planned region
  kind, the planned ops with their `request_path`, the catalogue-required effects, the request's
  `requires.hardware.min_tier`, and the extern artefact identities (including the weights
  `id`/`version`/`hash_alg`/`hash`) read from the request itself. Two identical requests in two
  sessions produce byte-identical plan hashes (asserted).
* **27 tests, all green.** `interface_conformance` (14), `discovery` (6), `events_and_result` (7);
  zero warnings; zero panics — including invalid cross-instance handles.

**W8 — what was delivered:**

* **`nova-ipc` — the optional stdio JSON-RPC extension, complete and honest.** The framing is
  LF-terminated NDJSON exactly as `NOVA_AGENT_INTERFACE_SPEC.md` §2.2 shows: one JSON document per
  line, one response per request, every document in the in-process path's schema set, unaltered.
  The crate is a **pure transcoder**: it maps wire ids (`session-N`, `request-N`, minted
  per connection, deterministic) to the interface's opaque handles and moves documents both ways.
  Wire identity lives on the connection — an unrecognised id is `NOVA7005`, exactly as in-process.
  Frame rules: size limit `max_request_bytes` = 16 MiB enforced **at read time** (an oversized
  line is answered with `NOVA0109` and discarded without being stored — the line reader never
  accumulates an unbounded input); depth limit 64 → `NOVA0108`; duplicate JSON key → `NOVA0106`;
  connection ids are non-empty, connection-scoped and never repeated (`NOVA0106`), and numeric ids
  are strictly increasing per connection (`NOVA2002`); unknown method → `NOVA1001`; unknown request
  field → `NOVA1002`; `params.session` is required on `nova.submit`. No daemon is spawned, no
  socket is opened, no filesystem is touched; tests run everything against an in-memory pipe. The
  IPC path produces **byte-identical** documents to the in-process path — proved in `ipc_parity`.
* **`nova-stub-executor` — the Phase 1 production stub.** Deliberately engine-free: it executes no
  operation, reads no artefact, maps no memory, measures nothing, and says so in every document it
  produces. Deterministic: same `IrPlan` ⇒ byte-identical document across calls and across instances.
  It implements the `Executor` trait of `nova-agent-interface`. It carries the FNV-1a-64 digest of
  the canonical plan bytes as a labelled, non-cryptographic artifact; every metric is `null`; every
  note names it a stub that must be replaced. Phase 1 exits on an honest occupant of the executor
  slot, not on a claimed engine.
* **`nova-conformance` — the link tests and the exit-criteria evidence as tests.** Six suites, all
  green standalone (`cargo test -p nova-conformance`): `agent_flow` (discover → compose → submit →
  observe → error, using only published ids), `reject_path` (every rejection with its precise
  registered code, the session ready again after a refusal, ordering observable), 
  `canonical_determinism` (byte-stability across 100 runs, two instances), `fuzz_corpus` (seeded,
  mutations of every published seed through the whole pipeline — no panic, only registered codes),
  `ipc_parity` (result, inspection and error documents byte-identical across the two paths), and
  `exit_gates` (the six Phase 1 exit criteria, one test each, including the constraint document
  check against the module the validator actually enforces).
* **Phase 1 exit criteria — recorded, with evidence, and accepted.** All six criteria of the
  brief (discover→…→error via published ids; the document publishes exactly the enforced
  constraints; every rejection carries a registered code; canonical output byte-stable across 100
  runs; fuzzing produces no panic; the gate/roadmap updated) are verified by the tests above, and
  the project lead accepted the phase on 2026-11-13 — evidence, prior to acceptance, and now the
  record of an accepted phase. No benchmark exists anywhere in the phase; the exit criteria are
  functional, per ADR-0011 and §2.1. See `PHASE1_REPORT.md`.
* **Two defects fixed (P1-14, P1-15).** (i) The `DOCUMENT_MANIFEST.md` sentence "The six crates
  that W3, W4 and W5 implemented…" was stale and survived the W6/W7 edits (their row updates were
  applied, the sentence was not); corrected to the true implemented set. (ii) The first frame reader
  accumulated an unbounded line into memory before checking its length; replaced by a
  `take(max_request_bytes + 1)`-bounded reader that answers `NOVA0109` and discards the remainder
  without storing it.

### 1.3 Decision record

32 ADRs (`decisions/ADR-0001…0031` plus the new `ADR-0032`) plus the index `decisions/README.md`. Verified classification:

| Status | Count | IDs |
|---|---|---|
| Approved (معتمد بالكامل) | 25 | 0002, 0004, 0005, 0006, 0007, 0009, 0010, 0012, 0013, 0014, 0016, 0017, 0018, 0019, 0020, 0021, 0022, 0023, 0024, 0025, 0026, 0027, 0029, 0030, 0032 |
| Partially approved (معتمد جزئياً) | 3 | 0001, 0011, 0015 |
| Proposed (مقترح) | 2 | 0028, 0031 |
| Cancelled (ملغى) | 1 | 0003 |
| Needs re-evaluation (يحتاج إعادة تقييم) | 1 | 0008 — superseded by ADR-0030 |

The classification changed on 2026-11-13 by the project lead's ruling (§2.1): ten ADRs moved from
Proposed to Approved, ADR-0030 was created and supersedes ADR-0008, ADR-0011 and ADR-0015 were confirmed
partially approved, and ADR-0028 was deferred to the Phase 8 gate and left Proposed.

### 1.4 Corrections applied during Phase 0

| # | Correction | Where it landed |
|---|---|---|
| 1 | False "Phase 0 complete" claims removed | `README.md` status and phase gate |
| 2 | "Prevent OOM" replaced by budgeting + pressure management + safe failure | `MEMORY_ENGINE_SPEC.md`, `ARCHITECTURE.md` A4, `SECURITY_MODEL.md` |
| 3 | Absolute determinism split into Deterministic Semantics and Reproducible Execution | `NOVA_IR_SPEC.md` §9, `TENSOR_ENGINE_SPEC.md`, `RUNTIME_SPEC.md` |
| 4 | Effect system and capability-based runtime security | `NOVA_IR_SPEC.md` §7, `SECURITY_MODEL.md` §4–§5 |
| 5 | Structured JSON diagnostics with a stable code registry | `AGENT_ERROR_CODES.md` (9 families) |
| 6 | Agent introspection surface | `AGENT_CAPABILITY_DISCOVERY_SPEC.md`, `NOVA_AGENT_INTERFACE_SPEC.md` §5–§6 |
| 7 | Reference interpreter reframed as semantic reference and differential oracle, plus five verification pillars | `ARCHITECTURE.md` §12, `COMPILER_SPEC.md`, `TENSOR_ENGINE_SPEC.md` §10, ADR-0025 |
| 8 | Prefill and decode separated | `INFERENCE_ENGINE_SPEC.md` §5 |
| 9 | Scalar / SSE2 / AVX2 tiers with detection and fallback; AVX-512 optional future only | `TENSOR_ENGINE_SPEC.md` §4, `ARCHITECTURE.md` §7, ADR-0027 |
| 10 | Dataset, quantisation, adaptive and autotuning engines reinstated as independent components | `PROJECT_SPEC.md` §5.10–§5.13, `ARCHITECTURE.md` §4.2 |
| 11 | 1B/4 GB and training/4 GB kept as separate research targets | `PROJECT_SPEC.md` §7.1 |
| 12 | Self-hosting split into three concepts and made a long-term optional target | ADR-0017, `ARCHITECTURE.md` §13 |
| 13 | No superiority claim over Rust or C | `BENCHMARK_PLAN.md` fairness rules and anti-gaming rules |
| 14 | Rust bootstrap scope narrowed; engine language policy opened as a study | ADR-0002, ADR-0028 |
| 15 | `.nir` made self-describing, with external artefacts referenced by id, hash and version | ADR-0029, `NOVA_IR_SPEC.md` §8, `spec/ir/nir-format.md` §7–§8 |
| 16 | File counts replaced by a counted, path-complete manifest | `DOCUMENT_MANIFEST.md` |
| 17 | ADR numbering and classification reconciled; no decision recorded as approved without evidence | `decisions/README.md` |

The table holds **17** corrections. `PHASE0_REPORT.md` §1 said "Sixteen" and was corrected to
"Seventeen" on 2026-11-13 (T-22 below). The corrections themselves are unchanged by the Phase 1 ruling —
the ruling changed the *status* of records, not the corrections applied during Phase 0.

### 1.4.1 Corrections applied during Phase 1

| # | Correction | Where it landed |
|---|---|---|
| P1-1 | `PHASE0_REPORT.md` said "Sixteen substantive corrections" against the 17 rows of §1.4 | `PHASE0_REPORT.md` §1 |
| P1-2 | The `decisions/README.md` link check matched a shell pattern inside a fenced code block and reported two false positives | `DOCUMENT_MANIFEST.md` §8 |
| P1-3 | `PHASE0_REPORT.md` asserted "not yet accepted" and "Phase 1 has not started" after the ruling | `PHASE0_REPORT.md` header, §17, §19 |
| P1-4 | `Grad<T,D>` was listed in the type lattice without the 1.1 reservation the ruling set | `NOVA_IR_SPEC.md` §4.3, `TRAINING_ENGINE_SPEC.md` §2.2 and §13 Q2, ADR-0021 §7 |
| P1-5 | `ARCHITECTURE.md` §15 still listed ADR-0008 as needing re-evaluation | `ARCHITECTURE.md` §15 |
| P1-6 | `DOCUMENT_MANIFEST.md` counted only the 57 Phase 0 files while the tree carried the Phase 1 workspace | `DOCUMENT_MANIFEST.md` §1, §7, §8, §9 (O-11) |
| P1-7 | The Phase 1 crates used a placeholder `lib.rs` at the crate root instead of the conventional `src/lib.rs` | all 13 crate manifests (O-12) |
| P1-8 | The canonical reader reported a truncated document as `UnexpectedToken` (`NOVA0102`), although the registry reserves `NOVA0101` for input that "could not be decoded" and `NOVA0102` for a token that *appeared* where the grammar does not allow it | `crates/nova-canonical/src/parse.rs` — end-of-input inside an object is now reported as `UnexpectedEnd` |
| P1-9 | An admission refusal for an ungranted effect did not name the missing effect: `AdmissionRejection::missing_effect` existed in the API but nothing populated it, contrary to `AGENT_SESSION_MODEL.md` §4 ("a `NOVA3xxx` diagnostic naming the missing effect") | `crates/nova-session/src/lib.rs` — the refusal path now propagates `Option<Effect>`; the test asserting `missing_effect == Some(Effect::Net)` passes |
| P1-10 | On event-buffer overflow the `NOVA7008` warning was sequenced before the event that triggered the overflow and pushed into the ring first, leaving the retained stream non-monotonic in the sequence numbers — contrary to `AGENT_SESSION_MODEL.md` §9, rule 1 (verified: `nova_events::check` reported `NonMonotonic { previous: 4098, current: 4097 }`) | `crates/nova-events/src/stream.rs` — the triggering event is appended before the warning; eviction semantics unchanged |
| P1-11 | Every single-node graph was reported as a cycle: the Kahn in-degree counted references to graph *inputs* as dependencies, so `x` (a graph input) kept a consumer's in-degree positive forever | `crates/nova-validate/src/stage6_type_shape.rs` — only node outputs count as dependencies; one diagnostic lists every cyclic node, sorted and capped at eight names |
| P1-12 | Optional payload fields (sampling `top_k`/`max_tokens`, context, kv_cache, batching, optimizer `betas`/`warmup`/`schedule`, checkpoint details) were treated as mandatory, producing phantom `NOVA1006` rejections on documents conforming to `STRUCTURED_REQUEST_SCHEMA.md` §4.3–§4.4 | `crates/nova-validate/src/stage3_schema.rs` — required vs optional now distinguished per the schema; the decisions are recorded in §2.2.5 |
| P1-13 | `nova-session` keeps its in-flight request ledger keyed by `request_id`: a second request reusing the same id in one session overwrites the first reservation record (the `accepted` counter counts both; the second's release replaces the first's) | Not changed in W7 — changing W5's ledger semantics is outside this unit's mandate. Recorded as O-20; W7's tests use distinct `request_id`s, as `STRUCTURED_REQUEST_SCHEMA.md` §2 requires ("unique per client") |
| P1-14 | `DOCUMENT_MANIFEST.md` §9.2 carried the stale sentence "The six crates that W3, W4 and W5 implemented…" through W6 and W7: the crate-census sentence was not updated with the per-crate rows | corrected in W8 to "The ten crates that W2…W7 implemented…"; the census counter flow is now exercised every unit |
| P1-15 | The first IPC frame reader accumulated a line into memory before checking its length — an unbounded-memory vector on a hostile connection | `crates/nova-ipc/src/stdio.rs` — a `take(max_request_bytes + 1)`-bounded reader answers `NOVA0109` for an oversized line and discards the remainder without storing it; the published ceiling is enforced at read time |

### 1.5 Environment verification

`rustc`/`cargo` 1.99.1 · `gcc` 16.2.1 · `clang` 22.1.8 · `python3` 3.14.8 · Intel Core i5-7200U (2C/4T, AVX2 + FMA, no AVX-512) · 16 GB RAM · Nobara Linux 44 · NVMe. Confirmed on 2026-11-12 and re-checked during Phase 0.

## 2. Remaining

### 2.1 Before Phase 1 begins — **CLOSED 2026-11-13**

1. **Ratify or defer the open decisions.** The 11 Proposed ADRs and the 1 needing re-evaluation, plus the open halves of the 3 partially approved ones, need a ruling from the project lead. Until then they are guidance, not commitments.
2. **Review this Phase 0 report.** Phase 1 does not start before the review (project rule 7).
3. **Ratify the numeric thresholds** proposed in `ROADMAP.md` §5 and `BENCHMARK_PLAN.md`.

**Closure.** The project lead reviewed `PHASE0_REPORT.md` and ruled on all fourteen open decisions in the
session of 2026-11-13. The rulings, as recorded:

| ADR | Ruling | Recorded in |
|---|---|---|
| 0004, 0006, 0007, 0009, 0018, 0021, 0022, 0023, 0024, 0025 | **Approved** | the ADR's own status field and *Approval evidence* |
| 0011 | **Partially approved** — the principle is ratified; the numeric thresholds remain Proposed | ADR-0011 |
| 0015 | **Partially approved** — the in-process core is approved; the IPC/MCP transport remains an optional, unratified extension | ADR-0015 |
| 0028 | **Deferred** to the Phase 8 gate; remains Proposed and non-binding | ADR-0028 |
| 0008 | **Superseded** by the new ADR-0030; status left unchanged and marked | ADR-0008, ADR-0030 |
| 0021 (scope) | `Grad<T,D>` **excluded** from type system 1.0; reserved for 1.1 | ADR-0021 §7, `NOVA_IR_SPEC.md` §4.3, `TRAINING_ENGINE_SPEC.md` §2.2 |

The approval evidence written verbatim into each ADR reads:

> Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log).

**Threshold status (item 3): explicitly left open.** The numeric thresholds in `ROADMAP.md` §5 are *not*
ratified by this ruling. ADR-0011's principle — no capability claim without a reproducible benchmark — is
binding, and the benchmark harness lands in Phase 3, so Phase 1's exit criteria are **functional**, not
numeric, and no Phase 1 result may be presented as a performance or capability claim.

### 2.2 Deliberately not done in Phase 0

| Item | Reason |
|---|---|
| `spec/grammar/nova.ebnf` | The surface language is optional; no grammar is committed (ADR-0014). Listed as deferred in the manifest. |
| `ENGINE_LANGUAGE_POLICY_STUDY.md` | The engine and kernel language policy is an open study (ADR-0028); scheduled for the Phase 8 gate. |
| Any executable code | Phase 0 produces documentation only (constraint X4). |
| Any benchmark or measurement | No harness exists yet; the benchmark engine lands in Phase 3. |

### 2.2.1 Deliberately not done in W2

| Item | Reason |
|---|---|
| A `nova.request/1` parser | That is `nova-request` (W3). W2 delivered only the generic canonical JSON model, which W3 will build the request deserialiser on. |
| The full diagnostic registry | That is `nova-errors` (W3). `nova-types` carries only the nine families, the shape of a code and the three severities — no code-to-name table, so no registry can drift. |
| Any validator | That is `nova-validate` (W6). `nova-types` and `nova-canonical` name and serialise; they decide nothing. |
| Any IR, region, operation or module | The NOVA IR is Phase 2 (ADR-0013). `nova-types` contains no IR vocabulary and no way to build one. |
| `Grad<T,D>` | Reserved for type system 1.1 by the 2026-11-13 ruling; it is not part of type system 1.0 and does not appear in the lattice. |
| A pretty-printer as *the* canonical form | ADR-0024 §2.3 keeps the canonical serialisation and the human rendering distinct. The canonical form is compact; the indented rendering is an explicitly requested projection and is not canonical. |
| `libc` | Not needed: the workspace resolves against `std` alone (ADR-0010 §2.2). |

### 2.2.2 Deliberately not done in W3

| Item | Reason |
|---|---|
| A full error registry in `nova-types` | The registry belongs to `nova-errors` (W3); `nova-types` carries only the nine families, the shape of a code and the three severities, so no registry can be duplicated or drift. |
| Payload-schema validation | Whether a payload conforms to its intent's schema is stage 3 of the pipeline (`STRUCTURED_REQUEST_SCHEMA.md` §5) and belongs to `nova-validate` (W6). W3 checks the envelope only. |
| Capability and budget checking | Whether the requested effects are granted (stage 4) and whether the resources fit the envelope (stage 5) are the validator's stages, and they need a session, which does not exist until W5. |
| Type, shape and broadcasting checks | Stage 6 of the pipeline, and the type lattice's full projection — `nova-validate` (W6). |
| IR construction | The NOVA IR is Phase 2 (ADR-0013). No IR is built, emitted or inspected anywhere in W3. |
| A `min_reader_version` negotiation | The field is accepted in the envelope, but the version-compatibility rule it triggers is part of schema validation (stage 3), and the schema publishes no minor-version table to negotiate against yet. |
| Changing `AGENT_ERROR_CODES.md` or `STRUCTURED_REQUEST_SCHEMA.md` | Both are the binding references. W3 found no contradiction in either, so neither was edited; the stage derivation is stated in `nova-errors/src/stage.rs` and checked against §1.1 by test. |

### 2.2.3 Deliberately not done in W4

| Item | Reason |
|---|---|
| A real allocator | `nova-budget` is **accounting only**. It does not allocate, does not call an allocator, does not map memory and does not run a runtime. The allocator taxonomy, the arenas, the pools and the paged KV cache are `MEMORY_ENGINE_SPEC.md` §3 and §6 and belong to the memory engine, which lands later. |
| A memory-pressure manager | The degradation ladder (`MEMORY_ENGINE_SPEC.md` §5.2) is a specification, not an implementation. W4 publishes no ladder, performs no degradation and claims no recovery from pressure. |
| Session grants and cancellation | Granting capabilities, isolating a session and cancelling work belong to the session model — `AGENT_SESSION_MODEL.md` and `nova-session` (W5). |
| Payload-schema validation | Whether a payload conforms to its intent's schema, and the capability and budget checks of stages 3–5 of the pipeline, belong to `nova-validate` (W6). W4 publishes the catalogues and the accounting; it decides nothing about a request. |
| IR construction or inspection | The NOVA IR is Phase 2 (ADR-0013). No IR module is built, emitted or inspected in W4. `inspect` appears in the catalogue because the catalogue names **what exists as an interface**, not because the capability crate implements it. |
| A benchmark run | The benchmark catalogue is a **catalogue**. No benchmark was executed, no result artefact was produced, and no throughput, speed or peak-RSS figure is claimed anywhere in W4. |
| Treating the resource hints as measurements | `mem_bytes_hint` and `scratch_bytes_hint` are hints for early budget estimation, published as such (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.3). They are not guarantees, not measurements and not derived from a run. |
| New benchmark identifiers | `BENCHMARK_PLAN.md` publishes the identifiers by group and spells out only `BM-TENSOR-GEMM-AVX2` and `BM-MEM-BUDGET-LIMIT`. The catalogue publishes those and the group namespaces; **no identifier was synthesised**. Amending the plan to add a per-case identifier list is a decision for the project lead (O-16). |
| An unratified tier beyond the detected ones | AVX-512 appears in the vocabulary (`nova-types`) as an optional future target, but it is absent from this machine's tier list because it was not detected. NEON is a Phase 10 item and is not claimed (ADR-0027). |
| Changing `BENCHMARK_PLAN.md`, `AGENT_ERROR_CODES.md`, `STRUCTURED_REQUEST_SCHEMA.md` or `AGENT_CAPABILITY_DISCOVERY_SPEC.md` | All four are binding references. W4 found no contradiction that needed an edit; where a document leaves a question open, the question is recorded as an open issue rather than answered by inventing a rule. |

### 2.2.4 Deliberately not done in W5

| Item | Reason |
|---|---|
| A thread scheduler, a worker pool or any spawned thread | W5 implements the **logical** session and its accounting. It starts no thread, holds no thread and maps no memory; the thread allowance is a declared ceiling that admission refuses to exceed, nothing more. The runtime lands later. |
| A memory allocator, arenas or mappings | Same boundary: the envelope and the ledger are accounting figures. No byte of memory is allocated, reserved or mapped by `nova-session` or `nova-events`. |
| Cancellation observation points | The token and its scope are implemented; the points at which the runtime observes the token (region boundaries, loop iterations, engine kernel boundaries, budget checkpoints) belong to the runtime and are recorded as O-18. |
| Executing, validating or lowering a request | Admission refuses or accepts; it never executes. Validation is W6 (`nova-validate`); lowering and IR are out of Phase 1 by design. |
| Widening a grant from inside the session | A later manifest may only narrow. Widening requires a new manifest issued by the Agent Host (ADR-0026); `nova-session` contains no path by which a client can widen what it holds. |
| A wall-clock timestamp anywhere in the events | `at_ms` is a monotonic offset, and the production clock reads `std::time::Instant`. No `SystemTime`, no date, no random source, no `l_tid`, no UUID. |
| Cross-session event ordering | Rule 4 of `AGENT_SESSION_MODEL.md` §9: the sequence counter belongs to the session; two sessions' streams have no ordering relationship, and no cross-session comparison is implemented. |
| B claimed throughput, latency or capacity figure | No benchmark was run and no measurement is claimed. The Phase 1 exit criteria are functional, not numeric. |
| Changing `AGENT_SESSION_MODEL.md`, `AGENT_ERROR_CODES.md` or `NOVA_AGENT_INTERFACE_SPEC.md` | All three are binding references. W5 found no contradiction that needed an edit; the two implementation defects it did find (P1-9, P1-10) were fixed in code, not by editing the contracts. |

### 2.2.5 Deliberately not done in W6

| Item | Reason |
|---|---|
| An IR module, a `.nir` file, or any lowering | Stage 7 builds the provenance-bearing **plan** — the audit trail of what the validator decided. The IR is Phase 2 (ADR-0013); no IR is constructed, and `.nir` is never written (nor could it be: writing one is Phase 2's work and the IR bytes are not this unit's to emit). |
| Execution of any kind | No kernel, no interpreter, no RNG seeding, no memory mapping, no allocator call, no file or socket is opened. `run_benchmark` is a catalogue-identity check: the id must be published; nothing is measured. |
| Data-source streaming | `data_source` is treated strictly as a specification in the plan. No dataset is opened, streamed or materialised; the `prefetch` bound is enforced against the published ceiling (`DATA_SOURCE_MAX_PREFETCH = 8`), nothing more. |
| A machine-dependent hardware check of `min_tier` | The validator checks `requires.hardware.min_tier` is a published tier (stage 2) and nothing else, because whether this machine offers AVX2 is a property of the machine and the Host's policy, not of the document. The effective ceiling of the machine lives in the discovery document (`min(MAX_THREADS, logical threads)`). |
| The closed set of `inspect` target kinds | `STRUCTURED_REQUEST_SCHEMA.md` §3 names three read-back targets but publishes **no** closed enumeration of kinds. The validator therefore enforces a non-empty string `kind` and string types for the optional `id`/`version`/`hash`, and deliberately does not invent a set the document does not publish. Recorded as O-19. |
| Per-operation input/output signatures | The catalogue publishes per-operation parameter kinds (e.g. `tensor`), not full element/shape signatures. Stage 6 enforces the lattice and broadcasting for elementwise binary operators and the published node ceiling; it does not pretend to a signature check the catalogue does not carry. |
| Judgement calls on requiredness where §4 is silent (recorded decisions) | `steps` is mandatory (`STRUCTURED_REQUEST_SCHEMA.md` §4.4). The `loss` object and `optimizer` object are mandatory for `configure_training`; `prompt.kind` and `prompt.value` are mandatory for `configure_inference`; the seven `params`, `norm`, `activation`, `position` and `family` are mandatory for the descriptor (§4.1); weights' `id`/`version`/`hash_alg`/`hash` are mandatory when `weights` is present. Optional: `sampling` (strategy, temperature, top_k, top_p, min_p, repetition_penalty, max_tokens), `context`, `kv_cache`, `batching`, `clip`, `checkpoint` details, optimizer `betas`/`warmup`/`schedule`/`weight_decay`, batch `micro_batch`, top-level `data`. Unknown fields at the payload root and inside the published sub-objects are rejected (`NOVA1002`, R4 same minor version). A document wanting stricter-required semantics must amend the schema, not the validator. |
| A randomness accounting beyond the seed rule | The validator requires the envelope `seed` when a `rand.*` node, a non-greedy sampling strategy or training from randomly-initialised weights is involved (`NOVA5017`), but seeds no RNG and makes no claim about streams. |
| A claim about `configure_*` op effects conflicting with the published example | The catalogue is authoritative: `configure_inference` and `configure_training` require `mem` **and** `fs` (`operate.toml` in `nova-capabilities`), so a session lacking `fs` is refused at stage 4 even for a request declaring `mem` only — the published minimal example is conforming under a session holding the effects the operation needs. |
| Changing `STRUCTURED_REQUEST_SCHEMA.md` or `AGENT_ERROR_CODES.md` | The schema and the registry are binding. W6 found no contradiction in them; where the schema is silent (the inspect target kinds above, the requiredness of sampling fields), the decision is recorded here and in O-19 rather than edited in the document. |

### 2.2.6 Deliberately not done in W7

| Item | Reason |
|---|---|
| Any execution | The interface mediates; it does not run kernels, models, training or benchmarks. The stub executor used in tests is local to the test files; the production stub executor is **W8**. No measurement, throughput or latency figure is produced by this crate. |
| `phase_start`/`phase_end` events emitted by the interface itself | The stream carries exactly what `nova-session` emits (admission, terminal outcomes, lifecycle). Fabricating phase events the runtime does not produce would misrepresent the pipeline; the interface's role is admission and mediation, not execution. |
| An async or multi-threaded executor contract | The in-process Phase 1 executor is synchronous and on the caller's stack. Async, worker pools and safepoints belong to the runtime phases, by ADR-0018 and `NOVA_AGENT_INTERFACE_SPEC.md` §7; backpressure rules from that section are honoured by construction (a bounded ring already exists in `nova-events`, and `result` is inline). |
| `nova.ipc/1` or stdio transport | W8, and optional at that (ADR-0015, unratified). |
| A global registry, static handles or cross-instance handle resolution | Handles are per-instance counters; one instance cannot see another's sessions or requests. "No global state that leaks requests across tests" is a hard constraint of the brief. |
| `.nir`, an IR module, or any lowering | `inspect_ir` returns the validated plan only — the audit trail, never an implementation, and never a written file. |
| Claiming `Queued` or `Rejected` as reachable states | The enum carries the published names; Phase 1 exposes `accepted`, `executing` (transient), `completed`, `failed`, `cancelled`. `queued` is covered by `accepted` (nothing to wait for inline) and `rejected` is covered by the refusal paths that never issue a handle. Both are kept in the enum for contract completeness and documented as such. |
| A `SessionDocument` for an unknown session handle | `session_info` returns `Result<_, _>`; an unknown handle is `NOVA7005`, never a fabricated document (an adaptation of the spec's non-failing sketch, declared in the module docs of `interface.rs`). |
| Changing `NOVA_AGENT_INTERFACE_SPEC.md` or other binding references | The interface was implemented against §2.1 semantics; no contradiction was found in the document; the three Rust-surface adaptations (typed error, `session_info` failure channel, `operations` returning a `Vec` with empty-on-unknown semantics) are documented in the crate, not in the spec, which stays the contract. |

### 2.2.7 Deliberately not done in W8

| Item | Reason |
|---|---|
| Any MCP-compatible mapping | `ADR-0015` keeps the MCP mapping **proposed**, never implemented. The stdio transport shipped is exactly the §2.2 framing; nothing else. |
| A daemon, socket, service or installed binary | W8 ships the framing and the dispatcher. Wiring to a real process is the host's decision; no long-running daemon exists in this repository. |
| Any engine, interpreter, kernel or IR | The stub executor produces a document that says nothing ran. Phases 2+ own the IR, the engines and the benchmarks. |
| Streaming over the duplex | `nova.events.subscribe` answers with the **current snapshot**; there is no push channel across the pipe, and one is not invented. |
| A `nova.error/1` request id for frame-level failures | A malformed frame has no request to name; the document carries the fixed marker `nova-ipc`, which is never a request id. Recorded as O-21. |
| Claiming Phase 1 is accepted | Exit-criteria evidence is complete (T-64…T-70, §Phase 1 exit criteria below); acceptance is a project-lead decision. Nothing here is a benchmark, a capability claim or a throughput figure. |
| Changing any binding contract to fit the implementation | No document was edited in W8 to legalise a decision; the framing implements §2.2 as written, and the two design markers (`nova-ipc`, the FNV-1a-64 `plan_hash`) are recorded in the code and here. |

## 3. Next step

**Phase 1 — Agent Interface, Schema and Discovery** is open (entry criteria in `ROADMAP.md` §2, closed in
§2.1 above). The unit sequence and its acceptance criteria are fixed as follows.

1. **W1 — ruling recorded + workspace established.** *(done)*: the ADRs, the index, the
   supersession map and the matching spec updates; the Rust workspace with 13 crates and no external
   dependencies.
2. **W2 — `nova-types` + `nova-canonical`.** *(done)*: the crate layout normalised to `src/lib.rs`
   (O-12); the shared vocabulary implemented; the canonical JSON model implemented; the file census
   recorded in the manifest (O-11).
3. **W3 — `nova-errors` + `nova-request`.** *(done)*: the diagnostic registry transcribed from
   `AGENT_ERROR_CODES.md` and verified against it mechanically; the `nova.error/1` diagnostic type;
   the `nova.request/1` deserialiser, its envelope-shape validation and its canonical writer; a
   seeded fuzz corpus.
4. **W4 — `nova-budget` + `nova-capabilities`.** *(done)*: the hierarchical resource envelope and the
   reserve/release ledger with the structured `OutOfBudget` refusal; the `nova.capabilities/1`
   builder with the detected hardware profile and the operation, type, constraint, format,
   quantisation and benchmark catalogues.
5. **W5 — `nova-session` + `nova-events`** *(done)*: the session lifecycle, grants, isolation,
   cancellation and teardown accounting, and `nova.events/1` with a single total order per session
   and a bounded buffer.
6. **W6 — `nova-validate`** *(done)*: the eight-stage validation pipeline in fixed order, with
   provenance-bearing IR plan emission, deterministic diagnostics and a fully-checked catalogue.
7. **W7 — `nova-agent-interface`** *(done)*: the public in-process typed API — discovery, sessions,
   submission, status, result, cancellation, events, plan inspection, no execution engine.
8. **W8 — `nova-ipc` + `nova-stub-executor` + conformance** *(done)*: the optional stdio transport,
   the stub executor, the conformance suites, and the Phase 1 exit criteria recorded in §5 (T-64…T-70).

**Phase 3 — accepted (2026-11-13).** Phase 2 accepted 2026-11-13; Phase 3 was opened by the project lead's order and its units are delivered. The next step is the project lead's review; Phase 4 does not open.

## 3.1 Phase 2 — accepted (2026-11-13)

**Phase 2 — IR Foundation and Semantic Reference** was opened by order of the project lead, as recorded in the acceptance
of Phase 1 (`PHASE1_REPORT.md`, `STATE.md` §1.2.1), and was **accepted 2026-11-13** by the project lead — recorded in
`PHASE2_REPORT.md` (acceptance decisions) and in `STATE.md` (this section and §1.2.1). Phase 3 does not open
except on explicit order of the project lead; it must not begin in this session.

| Unit | Scope | Status |
|---|---|---|
| P-W1 | The `nova-ir` crate: the IR type lattice (`NOVA_IR_SPEC.md` §4), the value model (typed descriptors, no buffers), the six-region registry and the operation catalogue at metadata level | **Done 2026-11-13** — `crates/nova-ir/{Cargo.toml,src/lib.rs,types.rs,value.rs,regions.rs,ops.rs,tests/ir_core.rs}`; T-72…T-75; no `.nir`, no validator, no IR construction |
| P-W2 | The IR module model (`crates/nova-ir/src/module.rs`) and its static validator (`crates/nova-ir/src/validate.rs`): schema versions, type table coherence, op signatures, region bounds and nesting, effect and budget rules, seeds, externs, and module preservation | **Done 2026-11-13** — `crates/nova-ir/{src/module.rs,src/lower.rs,src/validate.rs,tests/validator.rs}`; T-76…T-80; deterministic; every rejection a registered code; no `.nir`, no VM, no engine |
| P-W3 | The `.nir` container reader and writer (`spec/ir/nir-format.md`): CRC-32C from scratch, canonical section ordering, integrity checks and full round-trip | **Done 2026-11-13** — `crates/nova-ir/{src/crc32c.rs,src/nir.rs,src/nir_read.rs,src/nir_write.rs,tests/nir_container.rs}`; T-81…T-86; no VM, no engine, no `.nir` file created |
| P-W4 | The `nova-vm` semantic reference interpreter: executes a validated `Module` through its entry function — bounded regions with per-operation budget charging, fixed deterministic reductions, seeded randomness, two-level trace — producing the deterministic execution report | **Done 2026-11-13** — `crates/nova-vm/{Cargo.toml,src/lib.rs,src/exec.rs,src/ops.rs,src/trace.rs,tests/interpreter.rs,tests/trace.rs}`; T-87…T-93; no engines, no kernels, no `.nir`, no clock, no threads |
| P-W5 | The provenance surface (`OpProvenance`, the `DEBUG` section, `.nir` round-trip) and the Phase 2 exit-criteria evidence; `PHASE2_REPORT.md` delivered for review | **Done 2026-11-13** — `crates/nova-ir/{src/module.rs,src/nir_read.rs,src/nir_write.rs,src/lib.rs}`, `crates/nova-vm/{src/exec.rs,src/lib.rs,src/trace.rs,tests/provenance.rs}`, `crates/nova-conformance/tests/phase2_roundtrip.rs`, `PHASE2_REPORT.md`; T-94…T-100; no engines, no `.nir` on disk, Phase 2 **accepted** 2026-11-13 |

What is deliberately **not** delivered in P-W1/P-W2: no IR module is constructed from a request and lowered to IR;
no `.nir` file is ever created; no optimization pass exists; no benchmark is run. The
interpreter now exists as `nova-vm`; the native execution path and every engine are later units' work.
Phase 2 is accepted (2026-11-13); Phase 3 does not open without the project lead's explicit order.

**Manifest complete.** `DOCUMENT_MANIFEST.md` §10, §10.1, §10.2, §10.3 and §10.4 record the Phase 2 crates; the grand total is **202**.

**Phase 5 delivered for review — NOT accepted yet (P5-W1…P5-W7 done, repair pass applied, W1 done, W2 done, W3 done, W4 done, R1 done, R2 done, R3 done, R4 done, R5 done, R6 done, **R7 done**; `PHASE5_REPORT.md` v1.8, 2026-11-14). Phase 4 accepted 2026-11-13.** Phase 4 was **accepted** on 2026-11-13 (`PHASE4_REPORT.md`, commits `464ecc7` + `73b377a`) and Phase 5 was opened by the project lead's explicit order. P5-W1 (the Nova Tensor foundation: `Tensor<T>`, `Shape`, `Layout`, `DataType`/`TensorElement`), P5-W2 (SSE2 kernels for arith `add/sub/mul/div/neg/abs/min/max` and reduce `sum/mean`; SSE2 + Scalar dispatch table), P5-W3 (AVX2 kernels for arith `add/sub/mul/div/neg/abs/min/max` and reduce `sum/mean`; three-tier dispatch `AVX2 → SSE2 → Scalar`; AVX2 availability detection; refusal `NOVA6004` when AVX2 forced but unavailable), P5-W4 (thread pool with `parallel_for` over output tiles and `Barrier` for region boundaries; GEMM 64x64 tiles with K-blocking 256 and separate GEMV path; `ReduceOrder::{Deterministic, Fast}` default deterministic), and **P5-W5 (operator fusion `FusedChain` for elementwise chains; adaptive intelligence `AdaptiveIntelligence` with `HardwareProfile` and kernel selection; auto-tuning `Autotuner` with candidate kernels, measurement, per-profile caching; quantization calibration `calibrate` for `int8_sym`, `int4_sym_g128`, `int4_affine_g64` scales with `NOVA8023` refusal)** are delivered in `crates/nova-tensor/`. **P5-W6 (the benchmark harness and the §8 result artefacts, `nova.bench-result/1`)** is delivered in `crates/nova-bench/` (`src/schema.rs` the schema — `SCHEMA_ID`, `RawSample`, `Summary`, `Status`, `ToleranceCheck`; `src/runner.rs` the paired runner and the environment capture and the injected `Clock`; `src/results.rs` the document builder and the §8 artefact writer; `tests/harness.rs` the conformance suite) with the additive `allocation_count`/`alloc_bytes` fields on `nova-vm`'s `ExecutionReport`. The `phase3_exit` conformance expectation was moved to the new envelope id. No measurement is published, no engine benchmark runs, no `.nir` is written, no artefact is committed, and no performance claim is made. **Repair pass (v1.1, ordered after v1.0's review round).** The SSE2/AVX2 kernels are now real `__m128`/`__m256` intrinsics (`_mm_add_ps` … `_mm256_max_ps`) with lanewise remainder tails and availability-checked safe wrappers (`NOVA6004` when forced-but-unavailable); `fusion.rs` is a genuine lanewise single-pass fused kernel (no per-op dispatch, no intermediate buffers, 1e-6-relative fallback to the unfused path — `TENSOR_ENGINE_SPEC.md` §7); `autotune.rs` measures candidates with `std::time::Instant` (warm-up + 9 timed reps, median) and caches per (shape class, profile) — the hardcoded costs are gone; `blocking.rs` runs GEMM/GEMV on the central `ThreadPool` (`parallel_for`, job count capped at `min(n_tiles, pool.num_threads())`, no ad-hoc threads, explicit-pool variants added); `TENSOR_ENGINE_SPEC.md` §7 is the **proposed** tolerance table (ADR-0025 pillar 3; not ratified; single source — the standalone tolerance file was created and deleted in the same review cycle); elementwise float is relative `1e-6`, reductions relative `1e-5`; `--features legacy-mode` simulates HP-LEGACY (`legacy_simulation` suite, forced AVX2 refused); `hp_tiny` suite passes in-process and under `systemd-run --user --scope -p MemoryMax=2G` (literal: 5 passed); `tests/unsafe_boundary.rs` enforces that `unsafe` appears only in `sse2.rs`/`avx2.rs`; remainder-tail tests (`len % 4`, `len % 8`) added to the SSE2/AVX2 suites. Activation/normalization kernels now exist (R1); attention and RoPE now exist (R3, below); `norm.batch` remains **absent** (out of Phase 5 scope, `O-phase5-03`). **R1 (activation and normalization kernels — `crates/nova-tensor/src/{act_kernels,norm_kernels}.rs`)** implements the `act.*` and `norm.*` families of `NOVA_IR_SPEC.md` §6: `act.relu/gelu/silu/sigmoid/tanh/softmax` (scalar elementary path; `Relu` via the intrinsic `arith.max` tiers) and `norm.rms/norm.layer` (population variance; `norm.batch` not implemented — out of Phase 5 scope). Forced requests for transcendental kernels on an SIMD tier are refused with `NOVA6004`, never mislabeled. **W3 (the vertical spine — `crates/nova-vm-executor` + `crates/nova-conformance/tests/spine_vertical.rs`)** makes the agent→validate→IR→nova-vm→result path execute end to end: `NovaVmExecutor` lowers a validated `build_graph` document with the real builder and runs it on the real reference interpreter, returning `ok: true` with the interpreter's own values in the `results` artifact; other intents are refused honestly (`NOVA7003`); no stub is on this path. **R2 (nova-vm delegates to nova-tensor; one local measurement; `PHASE5_REPORT.md` v1.3 — this unit).** `nova-vm` now depends on `nova-tensor` (path dependency): f32 lanes of `arith.add/sub/mul/div/neg/abs/min/max` and the summation stage of `reduce.sum`/`reduce.mean` are served by `nova_tensor::dispatch_arith`/`dispatch_reduce` (`Policy::Auto`, AVX2 → SSE2 → Scalar on this host) whenever both operands are `f32` and the shapes are identical; otherwise the internal implementation runs unchanged (broadcast logic untouched). The delegation has an exact guard story: `arith.div`'s `NOVA7011` zero-divisor check runs **before** routing (nova-tensor's `Div` lane does not trap); `add/sub/mul/div/neg/abs` keep the `finish_float` non-finite trap (`NOVA7011`); `min`/`max` pass through raw; `reduce.mean` keeps the VM's own divide-by-count. Semantics match the pre-change interpreter bitwise for the covered fixtures (integer-valued f32; finite lanes); `reduce.*` may differ in the last ULP on non-integer sums (§7 reductions tolerance `1e-5`); `min`/`max` NaN-lane behaviour follows the serving tier (Rust semantics on `Scalar`, `MINPS`/`MAXPS` on SSE2/AVX2 — scoped, documented). **One measurement was recorded** on HP-SKY (`BM-COMP-PASS-OP-CONST`, `NOVA_BENCH_WRITE=1`, run id `run-31a3960b53e86566`, status `ok`, 2026-11-13 UTC — the host's UTC date; wall artefact under `bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/result.json`, gitignored and uncommitted): it is a **local observation of the host, not a published benchmark claim**, and it partially closes `O-phase3-04` — the published-result half remains open. **R3 (catalogue completion + all four passes measured; `PHASE5_REPORT.md` v1.4 — this unit).** The `act.*`/`rope.*`/`attn.*` catalogue families are now complete and tested: `act.swiglu` (`gate · silu(x)`, binary, gate/up share shape — `NOVA6004` under forced SIMD), `rope.apply` (per-pair rotation from an `angles` tensor; `cos(0)`/`sin(0)` fixture is bitwise; §7 class `1e-6`), `rope.rotate_half` (exact permutation-negation), `attn.scaled_dot_product` (single-head causal; max-shifted softmax; stable at `1e18` magnitudes), `attn.causal_mask` (`0.0` on/below diagonal, `-inf` beyond) and `attn.grouped` (GQA/MQA — K/V head groups; `n_kv_heads == 1` ⇒ MQA). Every transcendental/`exp` kernel has **no SIMD path anywhere in this crate**; `ForceSse2`/`ForceAvx2` requests are refused with `NOVA6004`. Attention has no §7 tolerance row; the attention suite bounds the stages by the `act.softmax` class (`1e-5`) as a conservative proxy — the table is untouched. **All four active passes were measured once each on HP-SKY** (`NOVA_BENCH_WRITE=1`, 2026-11-13 UTC, artefacts under `bench/results/2026-11-13/HP-SKY/<case>/result.json`, gitignored and untracked): `BM-COMP-PASS-OP-CONST` `run-fd5e7e0d464ebac1`, `BM-COMP-PASS-OP-DCE` `run-02f2d311cc48d1c2`, `BM-COMP-PASS-OP-CSE` `run-577de86ddd772a33`, `BM-COMP-PASS-OP-SHAPE-SPEC` `run-b971c7b57e60964b` — every one `status: ok`, **local observations of the host, not published benchmark claims**. **R4 (norm.batch + modern-mode; `PHASE5_REPORT.md` v1.5 — this unit).** `norm.batch` is implemented per spec §5/§7 (population variance per **feature column across the batch**, γ/β broadcast, no running-statistics state; `NOVA2005` on a zero batch; `NOVA2002` on bad ε; `dispatch_batch_norm` — column statistics one scalar loop shared by every tier, elementwise stage tiered via `dispatch_arith`). **`modern-mode`** mirrors `legacy-mode` as a **detection** simulation: `avx512f_available()` ⇒ `true` under the feature, real detection otherwise; `host_tier()` prefers `Avx512f`; `Policy::Auto` selects it; **every AVX-512F request is served by the AVX2 kernels — no AVX-512 instruction exists in this crate** (ADR-0027 keeps AVX-512 out of phases 1–9; the slot is reserved); `Policy::ForceAvx512f` is refused with `NOVA6004` when the host does not claim it; `legacy-mode` and `modern-mode` are mutually exclusive (`compile_error!` on the combination). **`HP-ARM` is declared unavailable in this phase — AArch64 is a later target and unsupported on this host** (`ADR-0027`); **`HP-MODERN` is simulated via `--features modern-mode` and remains physically untested**. **R5 (§7 completed + the final verification meal; `PHASE5_REPORT.md` v1.6 — this unit).** `TENSOR_ENGINE_SPEC.md` §7 — the single tolerance source since W1 — is now **complete**: `attn.scaled_dot_product` and `attn.grouped` (bounded by the `act.softmax` class, `1e-5`/`1e-6`) and `act.swiglu` (`1e-6`/`1e-7`, declared explicitly even though the elementwise class already covered it) were **added**; `rope.apply` and `norm.batch` rows **already existed and were not modified**; existing rows were **not touched**; a coverage note now sits above the table. The final verification meal ran end to end — and **found one real constitutional defect**: `crates/nova-ir/src/optimize/cse.rs` carried an `unwrap_or(Effect::Pure)` on its `is_pure` decision path (unknown opcode or unparseable effect treated as pure ⇒ OP-CSE could have combined them) — the exact anti-pattern W1 eliminated in `deadcode.rs`. It was **fixed to the strict convention** (no default-to-pure fallback anywhere) and pinned by `an_unknown_opcode_is_never_combined_by_cse`; the two doc-string occurrences of the literal were reworded; `grep -rn 'unwrap_or(Effect::Pure)' crates/` is now **0 matches**. The meal otherwise passes: see `PHASE5_REPORT.md` §12.  **R6 (the full Phase 5 audit — `PHASE5_REPORT.md` v1.7; this unit).** The audit executed everything and fixed what it found: all 21 crates build offline with **0 warnings** (the four pre-existing warnings — two in `nova-tensor` reserved `TensorView` fields, two in `nova-runtime` dead private fields — fixed with zero behavior change). All 21 mandatory scans pass, including `grep -rn 'unwrap_or(Effect::Pure)' crates/` → **0** (R5's fix holds) and the unsafe scan (`sse2.rs`/`avx2.rs` only). The spec↔implementation matrix closes the catalogue except `reduce.argmax`/`reduce.argmin`, which are **missing and blocked on a tie-break ruling** (spec silent — not invented). Three missing ops implemented and tested (`reduce.max`/`reduce.min` IEEE-exact folds, refused `NOVA6004` under forced SIMD; `matmul.bmm` — blocked path, deterministic, bitwise-exact integer fixtures; `quant.quantize`/`dequantize` — symmetric absmax `int8_sym`). One real defect of the R5 class found and fixed: **`crates/nova-tensor/src/fusion.rs` mapped a refused forced-tier request to `Tier::Scalar` in the verification record** — fixed to propagate the dispatcher's refusal (`NOVA6004`), pinned by `verification_tier_propagates_the_dispatchers_outcome_not_a_silent_scalar`. The docs are v1.7. **R7 (catalogue closure — `PHASE5_REPORT.md` v1.8; this unit).** The final gap in the §5 catalogue is closed: `reduce.argmax` and `reduce.argmin` are implemented in `nova-tensor` (`dispatch.rs::dispatch_reduce_argmax/argmin` — a linear ordered fold with strict `>`/`<`; **first-max / first-min** on ties — the 2026-11-14 lead ruling, mirroring the `nova-vm` reference fold bit-for-bit; NaN incumbent at index 0 stays; a later NaN never replaces a finite incumbent; all-NaN yields index 0; empty `NOVA7011` (verbatim registered text); no SIMD kernel — forced `ForceSse2`/`ForceAvx2`/`ForceAvx512f` refused `NOVA6004`). `nova-vm`'s f32 arg lanes now **delegate** to the single source (the integer lane remains in the reference interpreter — `nova-tensor` has no integer lane; documented; i32 fixtures pinned in `crates/nova-vm/tests/interpreter.rs`). §7 gained **one** exact row and **one** note line; **no existing §7 row was modified**. Gate all green: `nova-vm` **50 passed**, `spine_vertical` 5, `spine_tensor` 5, `canonical_determinism` 5, `reduce_arg` suite **11 passed**; workspace **766**. **P5-W7 (the Phase 5 closure — `PHASE5_REPORT.md`)** delivers Phase 5 for review: the exit criteria recorded with the evidence that exists (B1 **Met**; B2 **Met at unit level** — there is no native engine; B3 **Met, locally only** — nothing published; R3 **Partially met** — HP-SKY local observation, HP-LEGACY simulated, HP-MODERN simulated, HP-TINY cgroup; **HP-ARM unavailable**); Phase 5 is **not accepted** and Phase 6 does not open without the project lead's explicit order. **Phase 5 in progress — Phase 4 accepted (2026-11-13)؛ Phase 5 غير مقبولة.** The next step is the project-lead review of `PHASE5_REPORT.md`; the exact order is «Review PHASE5_REPORT.md v1.8 and accept or reject Phase 5».

### 3.3 Phase 4 — Runtime and Memory Engine

**Phase 4 — Runtime and Memory Engine** was opened by the project lead's explicit order of
2026-11-13, after the acceptance of Phase 3. It proceeds in units, exactly as Phases 1, 2 and 3
did.

| Unit | Scope | Status |
|---|---|---|
| P4-W1 | The runtime core and the memory-engine foundation: the NOVA ABI v0 **semantic contract** (version line, handle encoding, descriptor invariants, the `NOVA6005` refusal), the allocator facade that reserves from the one accountant (`nova-budget`) before any byte is handed out, the five allocator paths (bump arena, slab/pool, aligned, scratch, metered fallback), the counters, and the runtime core that loads a validated module | **Done 2026-11-13** — `crates/nova-runtime/{Cargo.toml,src/lib.rs,src/abi.rs,src/allocator.rs,src/arena.rs,src/pool.rs,src/aligned.rs,src/scratch.rs,src/fallback.rs,src/metrics.rs,tests/budget_refusal.rs,tests/allocator.rs}`; T-150…T-153; the binary ABI surface is deferred (`O-phase4-01`), `mmap` is unavailable (`O-phase4-02`); no engine, no threads, no scheduler, no measurement |
| P4-W2 | The graph runner: the **execution zones** per region kind (`tensor_graph` dataflow of ready nodes, `control_region` bounded ring loop charged per iteration, `train_loop` with steps and checkpoint boundaries, `orchestration` ordered stages with acquire→dispatch→release, `data_source` a price list and never a read, `safepoint` the observation points), the **pre-flight reservation** before every operation, the **cooperative cancellation** at the region and iteration boundaries (`NOVA7009`), the resource registry (`NOVA5024`, `NOVA4024`), the event trace and the **teardown accounting** (`nova-session`'s `AccountingReport`) | **Done 2026-11-13** — `crates/nova-runtime/src/{runner.rs,safepoint.rs,cancel.rs,teardown.rs,resources.rs,trace.rs}` and `crates/nova-runtime/tests/{runner.rs,teardown.rs}`; T-155…T-159; the dispatch is **structural** — no engine, no thread, no scheduler execution, no measurement |

What is deliberately **not** delivered in P4-W1 and P4-W2: no engine, no kernel, no thread, no
scheduler execution, no binary ABI surface, no weight arena (the streaming arena is `P4-W3`), no
KV cache, no degradation ladder, no `.nir` on disk, and **no measurement of any kind**.

### 3.2 Phase 3 — IR Foundation to the Request→IR Builder

**Phase 3 — Request→IR Builder and Benchmark Harness** was opened by the project lead after the acceptance of Phase 2 (2026-11-13). Phase 3 proceeds in units, exactly as Phases 1 and 2 did.

| Unit | Scope | Status |
|---|---|---|
| P3-W1 | The IR builder core: a validated `build_graph` request (intent `build_graph`, the validation plan as its second argument) is lowered into a validated `Module` — one `entry` function, one `tensor_graph` region, catalogue effects as the union, the request's resource envelope into the budgets, one provenance record per op (`payload.graph.nodes[i].op`); the built module is re-validated before it is returned | **Done 2026-11-13** — `crates/nova-ir/{src/builder.rs,tests/builder.rs}`; T-105…T-110; no optimizer passes, no harness, no engine |
| P3-W2 | The inference builder: a validated `configure_inference` request is lowered into a validated `Module` — one `entry` function, one `orchestration` region (`resource.acquire_model`, `resource.acquire_tokenizer`, `model.forward` prefill, a `control_region` decode loop bounded by `sampling.max_tokens`, then the releases), effects `{mem, fs}`, one provenance record per op (`payload.architecture` or `payload.inference`); the built module is re-validated before it is returned | **Done 2026-11-13** — `crates/nova-ir/{src/builder_inference.rs,tests/builder_inference.rs}`; T-111…T-116; no engines, no kernels, no `.nir`, no benchmark |
| P3-W3 | The training builder `build_configure_training` (one `train_loop` region bounded by `training.steps`, budget = the declared envelope, one `model.forward` per step, effects `{mem}` + `{fs}` with a checkpoint path, `seed` resource for from-scratch training, one provenance record per op) **and**, per the project lead's instruction, the two new IR ops `tokenizer.encode` and `sampling.apply` (existing `resource` and `model` families; `mem` effects; `quant_affinity` false); the `.nir` format is untouched | **Done 2026-11-13** — `crates/nova-ir/{src/builder_training.rs,src/ops.rs,tests/builder_training.rs,tests/ir_core.rs}`; T-117…T-122; no engines, no kernels, no `.nir`, no benchmark |
| P3-W4 | The three remaining intents: `describe_model` (normalised architecture descriptor; effects `{pure}`, zero ops), `run_benchmark` (the dispatch signature of one benchmark; `control_region` bound 1, effects `{mem, fs, pure}`, the benchmark id encoded as a `const.tensor` payload), `inspect` (the read-only stub; effects `{pure}`, zero ops, `notes` carries `payload.target`); every built module re-validates | **Done 2026-11-13** — `crates/nova-ir/{src/builder_describe.rs,src/builder_benchmark.rs,src/builder_inspect.rs,tests/builder_other_intents.rs}`; T-123…T-127; no engines, no kernels, no `.nir`, no benchmark run |
| P3-W5 | The optimizer framework and the first passes: `OP-CONST` (f32/integer lanes, FIFO constant consumption, scalar/tensor folds), `OP-DCE` (pure ops never removed when effectful; fixpoint collapse), `OP-CSE` (pure ops only; `const.*` never combined), `OP-SHAPE-SPEC` (registered, disabled); no pass enabled by default; unknown ids refused with `NOVA5010` | **Done 2026-11-13** — `crates/nova-ir/{src/optimize/mod.rs,src/optimize/const_fold.rs,src/optimize/deadcode.rs,src/optimize/cse.rs,src/optimize/shape_spec.rs,tests/optimize.rs}`, `crates/nova-ir/Cargo.toml` (dev-dep on `nova-vm`), `crates/nova-ir/src/lib.rs`; T-128…T-132; no engines, no kernels, no `.nir`, **no measurement run** |
| P3-W6 | The legalisation plan (`crates/nova-ir/src/legalise.rs`) — a **description** of the units a scheduler would place; no code is generated, the module is read and never written — the kernel-selection table (`kernel_select.rs`): every catalogue operation has candidates, a shape-class eligibility list, the owning engine, a rationale and the Scalar reference as the fallback of last resort (ADR-0027 §1, §6); an unknown op is `NOVA5010` and an op without a candidate for the shape class is `NOVA8021`, never a silent default — and the **benchmark harness** (`crates/nova-bench`): the registry (four active pass benchmarks; the two published engine benchmarks stay `planned`), the environment capture, the paired runner (pass disabled vs enabled, raw samples of both arms, the arms checked semantically equal under `nova-vm`) and the §8 result writer. **No measurement is published, no engine benchmark is run, no result is committed** | **Done 2026-11-13** — `crates/nova-ir/{src/legalise.rs,src/kernel_select.rs,tests/legalise.rs}`, `crates/nova-bench/{Cargo.toml,src/lib.rs,src/registry.rs,src/runner.rs,src/results.rs,tests/harness.rs}`, `bench/README.md`; T-133…T-140; no engine, no kernel, no runtime, no `.nir` |
| P3-W7 | The Phase 3 exit evidence (`crates/nova-conformance/tests/phase3_exit.rs`) — the three exit criteria of `ROADMAP.md` §2, Phase 3, carried by tests — and `PHASE3_REPORT.md` for the project lead's review. The evidence found and fixed a defect in the `.nir` reader (the resource-record decode advanced one byte too far and indexed the payload unchecked); a regression test pins it | **Done 2026-11-13** — `crates/nova-conformance/tests/phase3_exit.rs`, `PHASE3_REPORT.md`, `crates/nova-ir/src/nir_read.rs`, `crates/nova-ir/tests/nir_container.rs`; T-141…T-147; criterion 2 (**every pass has a measurement**) is **not met** — no measurement has been recorded |

What is deliberately **not** delivered in P3-W1…P3-W7: no runtime, no memory allocator, no engine, no kernel, no benchmark run and no measurement, no `.nir` file, no performance claim. The builders build only their intents; every other intent is refused with `NOVA5010`.

**Manifest complete for P3-W1…P3-W7.** `DOCUMENT_MANIFEST.md` §11–§17 record the P3-W1 through P3-W7 files; the grand total is **230**.

## 4. Open issues

| # | Issue | Impact | Owner |
|---|---|---|---|
| O-01 | ~~11 decisions are Proposed (0004, 0006, 0007, 0009, 0018, 0021, 0022, 0023, 0024, 0025, 0028)~~ | **Closed 2026-11-13** — ten of them ratified as Approved by the project-lead ruling; only ADR-0028 remains Proposed, and it is deferred to the Phase 8 gate | Closed |
| O-02 | ~~ADR-0008 (modules and libraries) needs re-evaluation against the capability-catalogue direction~~ | **Closed 2026-11-13** — re-evaluated and superseded by ADR-0030 ("Capability catalogue replaces the file-based module system"); ADR-0008 retained with a supersession pointer | Closed |
| O-03 | ~~ADR-0011 numeric thresholds are proposed, not ratified~~ | **Closed 2026-11-14 (P6-ADR0011) — ROADMAP §5 thresholds Approved by lead 2026-11-14** — the project lead ruled «أُصدّق العتبات»; values remain «to be calibrated» where written as such, and measurements remain required before any claim is recorded as achieved (ADR-0011 §4); calibration needs the Phase 3 harness — unchanged | Closed |
| O-04 | ADR-0015's IPC transport and any MCP mapping are unratified extensions | Determines the external-agent integration shape. **Confirmed 2026-11-13**: the IPC transport ships in Phase 1 as an **optional, non-normative extension** with no authority over the interface semantics; MCP mapping remains unratified and out of scope | Project lead |
| O-05 | ~~`Grad<T,D>` was added to the type lattice~~ | **Closed 2026-11-13** — `Grad<T,D>` is **reserved for type system 1.1** and is not part of 1.0; recorded in ADR-0021 §7, `NOVA_IR_SPEC.md` §4.3, `TRAINING_ENGINE_SPEC.md` §2.2 and §13 Q2. The 1.1 bump is future work | Closed |
| O-06 | ~~The surface-language grammar is deferred; the language's usefulness for SL-1…SL-8 is asserted but unproven~~ | **Closed 2026-11-14 (P6-DEFER)** — surface-language grammar remains deferred to the Phase 9 gate, as an explicit ruling of the project lead; SL-1…SL-8 viability is evaluated at Phase 9, never before | Closed |
| O-07 | ~~The engine and kernel implementation language is undecided~~ | **Closed 2026-11-14 (P6-DEFER)** — engine and kernel implementation language deferred to the Phase 8 gate by the project lead; no implementation constraint is imposed before Phase 8 | Closed |
| O-08 | The project was not a git repository before this phase; it is initialised now with a single baseline commit `b532df6` (tag `baseline/phase0-start`, branch `feat/phase0-foundation`) | Change history starts at Phase 0 | Resolved |
| O-09 | `spec/grammar/` exists as an empty directory | Cosmetic; it will hold the deferred grammar | Resolved |
| O-10 | The `HP-MODERN`, `HP-ARM` and real `HP-LEGACY` profiles have no hardware available in this environment | Those profiles can only be simulated or run later | Project lead |
| O-11 | ~~The Phase 1 crate set (13 crates) and their names are not yet recorded in `DOCUMENT_MANIFEST.md`~~ | **Closed 2026-11-13 (W3)** — the manifest now has §9 listing every Phase 1 addition by path and purpose, §7 carries the Phase 0 count (57) **unchanged** alongside the Phase 1 count (50) and the grand total (107), §9.4 lists the files Phase 1 modified rather than added, and §8's procedure verifies the tracked set with `git ls-files` and asserts that no Phase 0 file was removed | Closed |
| O-12 | ~~The Phase 1 crates carry a placeholder `lib.rs` at the crate root instead of the conventional `src/lib.rs`~~ | **Closed 2026-11-13 (W2)** — all 13 crates moved to `crates/nova-*/src/lib.rs` with `git mv`, and the `[lib] path` override was removed from every manifest so cargo's default target path applies. The move is recorded as a rename, and no comment or definition was lost | Closed |
| O-13 | ~~The specification documents' own **Status** fields still read `Proposed — awaiting ratification` (20 documents), although the ADRs they rest on are now ratified~~ | **Closed 2026-11-14 (P6-SPECS) — all 19 specification documents ratified by lead ruling 2026-11-14** (the remaining doc, `TENSOR_ENGINE_SPEC.md`, was ratified earlier the same day by P6-RAT; `BENCHMARK_PLAN.md`, `COMPILER_SPEC.md`, `SECURITY_MODEL.md`, `MODEL_FORMAT_SPEC.md` and `spec/ir/nir-format.md` were table-styled; the other 14 were plain Status fields; the four self-declared «Phase-0 / ratification note» statements carry the explicit supersede parenthetical appended) | Closed |
| O-14 | The request schema's envelope table (§2) does not say whether `requires.effects` may be empty, and the pipeline table (§5) does not say which stage owns the *envelope* checks of a request whose intent is `inspect` | W3 accepts an empty `effects` array (the field is present and well-typed) and rejects an absent one, because the schema marks `requires.effects` required but says nothing about its contents. An agent may therefore submit a request that declares no effects. If the lead intends a non-empty minimum, that is a schema clarification, not a code change | Project lead |
| O-15 | `min_reader_version` is accepted in the envelope but no minor-version compatibility rule is implemented | The schema publishes no minor-version table, and ADR-0009 (versioning policy) is ratified but does not enumerate the schema's minor versions. W3 accepts the field and ignores it; the negotiation rule belongs with schema validation (W6) or a schema amendment | Project lead + agent |

| O-16 | The benchmark catalogue's identifier naming diverges from the names used elsewhere: `BENCHMARK_PLAN.md` names identifiers by group (`BM-TENSOR-*` …) and spells out only two concretely, while other project material refers to benchmarks by a `group.verb` form (`compiler.build`, `tensor.matmul.gemm`) | W4 publishes **only** identifiers that appear verbatim in `BENCHMARK_PLAN.md` — the seven group namespaces plus `BM-TENSOR-GEMM-AVX2` and `BM-MEM-BUDGET-LIMIT` — and a test proves it. The `group.verb` form was therefore **not** published as an official identifier. Publishing a per-case identifier list, or amending the plan to adopt the `group.verb` form, is a decision for the project lead; `BENCHMARK_PLAN.md` was not edited within W4 | Project lead |
| O-17 | `constraints.max_threads` is published as a fixed 4, but it is the one constraint that depends on the machine: a request may not ask for more parallelism than the host has | W4 publishes the **effective** ceiling `min(published ceiling, detected logical threads)` — 4 on the reference machine, where the two agree — and exports the platform constant separately, so `nova-validate` (W6) can enforce the published ceiling without a machine-dependent rule. A machine with fewer logical threads publishes a lower ceiling. The discovery specification publishes a single fixed value and does not say what happens on a smaller host | Project lead |
| O-18 | The cancellation observation points of `AGENT_SESSION_MODEL.md` §7 (region boundaries, loop iterations, engine kernel boundaries, budget checkpoints) are not implemented | W5 implements the token and its scope only — a request-scope cancellation marks the named request, a session-scope cancellation marks the session and moves it to `draining`. The points at which the runtime consults the token belong to the runtime, which lands after Phase 1's interface is complete; until then a cancellation is an asserted outcome with released reservations, not an interrupt of running code | Recorded — runtime phases |
| O-19 | The set of `inspect` target kinds is not published as a closed enumeration anywhere | W6 enforces a non-empty `kind` string and string-typed optional fields only; no set was invented. Whether `ir_module` / `capabilities` / `result` (or another triple) should become the published kinds is a schema decision for the project lead; until then any non-empty kind is accepted | Project lead |
| O-20 | `nova-session`'s in-flight request ledger is keyed by `request_id` only | A client that reuses a `request_id` while the earlier request is in flight overwrites the reservation record (the `accepted` counter counts both; `teardown` cancels only what the ledger still holds — observed in W7 development: two requests, one id, one reservation released). `STRUCTURED_REQUEST_SCHEMA.md` §2 requires uniqueness per client; W7's tests comply. Enforcing uniqueness at admission, or keying the ledger by a composite, is a decision for the project lead; W7 does not change W5 semantics | Project lead |
| O-21 | Frame-level IPC failures carry a connection-level error document whose `request_id` is the fixed marker `nova-ipc` | A frame that fails before any request exists has nothing else to name; the marker is not a request id and never collides with one. Whether `nova.error/1` should gain a documented connection-level shape (or the marker standardised) is a decision for the project lead | Project lead |
| O-phase2-01 | The IR crate name — ADR-0013 calls the artefact the IR and the schema id is `nova.ir/1`; the workspace member that hosts the lattice is named `nova-ir`, and the inspection surface already carries the handle `nova.ir/1` | **Closed 2026-11-13** — the project lead's P-W1 brief directs: keep `nova-ir`; no rename to `nova-ir-core` without an explicit order from the project lead. No document, no ADR and no schema was edited to settle it | Closed |
| O-phase2-02 | Two internal inconsistencies in `spec/ir/nir-format.md` (a Phase 0 draft) surfaced during P-W3 and were resolved in the reader/writer without editing the spec: (i) §5's field table sums to 28 bytes per section-table entry while §11.5 computes the table span as `section_count * 32` — P-W3 implements **32-byte entries** (the six documented fields followed by four zero reserved bytes, consistent with §9.5's zero padding and §11.5's arithmetic); (ii) §6.10 as literally written is unverifiable — the trailing CHECKSUM covers "every preceding byte", which includes the CHECKSUM section's own table entry checksum field, and a field cannot contain the digest of itself — P-W3 **defines the container digest as the CRC-32C of the preceding container with the CHECKSUM section's own table entry checksum field zeroed**, and verifies it exactly that way; every other field (header CRC, per-section CRCs, the CHECKSUM payload's own CRC stored in its table entry) is verified as written | **Closed 2026-11-13** — the project lead accepts the adopted `.nir` readings as implemented (32-byte entries; the CHECKSUM algorithm as implemented in P-W3). If the format specification is formally revised in future, the change belongs to the spec first; the code follows the spec | Closed |
| O-phase2-03 | P-W2 (`validate.rs`) rejected a static region bound of zero with `NOVA5012` ("the bound must be a positive static integer") — a threshold the spec does not fix: `NOVA_IR_SPEC.md` §5.1 and ADR-0019 require only a **static** bound; zero iterations is a legal bounded execution. P-W4's mandatory test ("loop bound=0 → executes 0 iterations") was unreachable through the validated entry point otherwise. **Decision recorded**: the positivity threshold was relaxed in `validate.rs` to presence-only (`Some(_)` accepted; `None` still `NOVA5012`), one test in `tests/validator.rs` pins the acceptance, and `VALIDATOR_CODES` is unchanged — no code added, no code removed, no published invariant weakened. The interpreter still validates before executing and relies on presence-only validation; an empty body executes zero iterations and charges no budget | **Closed 2026-11-13** — the project lead ruled: the bound must be `Some(n)` with `n > 0`, and zero is rejected with `NOVA5012`, exactly as the original P-W2 rule. The P-W4 presence-only relaxation is **reverted** (`validate.rs` restored; the validator test now pins the rejection; the interpreter test now asserts refusal before execution). `VALIDATOR_CODES` is unchanged | Closed |
| O-phase2-04 | The P-W5 brief asked that provenance «not appear in the semantic checksum». The adopted `.nir` reading (P-W3, `O-phase2-02`) gives the container a single checksum law — every preceding byte, DEBUG included — which is an **integrity** law, not a semantic one | **Open — not decided by the project lead (2026-11-13)**. As recorded by the lead: the canonical comparison excludes DEBUG; the container CHECKSUM still verifies every byte including DEBUG; there is no term «semantic checksum» in the adopted specification; the decision is pending. P-W5's working rule stands unchanged until the lead decides | Open — pending the project lead's decision |
| O-phase3-01 | The `configure_inference` artefact records carry no `size_bytes` anywhere the schema admits them — `architecture.weights` is `{id, version, hash_alg, hash}` only (`STRUCTURED_REQUEST_SCHEMA.md` §4.1) and `requires.externs` is a bare id list; `.nir` §8 (`NOVA_IR_SPEC.md` §8.2, `spec/ir/nir-format.md` §6.7/§8) requires every extern entry to be a *complete* reference record with `size_bytes > 0`, and the inference builder fabricates none | **Open — not decided by the project lead (2026-11-13)**. As recorded: a request whose artefact record is incomplete per `.nir` §8 (the §9.1 example **verbatim**, including its `requires.externs`) is refused with `NOVA5024`; the maximal §9.1-shaped request *without* artefacts builds a valid module. Also open: the published catalogue has no `tokenizer.encode`, `inference.prefill`, `inference.decode_step` or `sampling.apply`, so the prompt-encode and sampling stages are not expressible in the IR; closing either requires a schema or catalogue decision by the lead — not an editing decision of the builders | Open — the project lead |
| O-phase4-01 | The **NOVA ABI v0 binary surface** (System V register classes, `extern "C"`, pointer descriptors) cannot exist under the project's no-libc / no-`unsafe` rules. P4-W1 delivers the **semantic contract only** — the version line ("NOVA ABI v0", major 0, minor 0), the handle encoding (index + generation), the descriptor invariants, and the version refusal (`NOVA6005`). The binary surface belongs to the **native path** (ADR-0016) and needs an ADR under ADR-0010 §2.2 | **Open — awaiting ratification** (recorded by the project lead's instruction of 2026-11-13, before any Phase 4 code) |
| O-phase4-03 | `MEMORY_ENGINE_SPEC.md` §5.1 lists five detection sources; at Phase 4 delivery only `/proc/meminfo` was implemented. The 2026-11-14 re-audit implemented cgroup v2, cgroup v1 (fallback) and process-level `VmRSS`; the **engine-internal** signals (budget-utilisation ratio, pool miss rate, allocation rate, weight-arena page-fault rate) require instrumenting the allocation path — a decision of the project lead or a later phase. `MEMORY_ENGINE_SPEC.md` remains **proposed**; its table is unchanged | **Open** — recorded 2026-11-14; engine-internal detection unimplemented |
| O-phase4-02 | **`mmap` is unavailable** (no libc, no `unsafe`), so the file-backed weight arena of `MEMORY_ENGINE_SPEC.md` §3.4 is implemented as a **streaming arena** that faults pages in on demand. The semantics are identical: **residency is charged against the budget, never the file size**. A reversal to `mmap` requires an ADR under ADR-0010 §2.2 | **Open — awaiting ratification** (recorded by the project lead's instruction of 2026-11-13, before any Phase 4 code) |
| O-phase3-04 | The optimiser passes carry their written correctness obligations and their catalogue entries (`BM-COMP-PASS-OP-*`), and the harness can produce a §8 artefact with a run id. **Local measurements now exist, one per active pass, on HP-SKY** (R2: `BM-COMP-PASS-OP-CONST` `run-31a3960b53e86566`; R3: CONST `run-fd5e7e0d464ebac1`, DCE `run-02f2d311cc48d1c2`, CSE `run-577de86ddd772a33`, SHAPE-SPEC `run-b971c7b57e60964b`) — every one `status: ok`, artefacts gitignored and untracked. **Local measurement: closed. Published measurement: undecided** — no figure is published and no artefact is committed (ADR-0011's thresholds are unratified, `O-03`); the engine benchmarks of the catalogue cannot run at all (no engine exists) | **Partially closed — 2026-11-14**. The measurement half exists *locally* for all four active passes; it is not a published claim. Publishing it (or amending the criterion) is the lead's decision | Open — the project lead |
| O-phase3-03 | `BENCHMARK_PLAN.md` §8 gives the `result.json` a `schema` field and prescribes for it "the schema id of the envelope (`nova.request.result/1`, per `COMPILER_SPEC.md` §11)"; `COMPILER_SPEC.md` §11 lists `nova bench` as producing `nova.request.result/1` (an envelope carrying the §8 result document). There is therefore **no published benchmark-artefact schema id** — the envelope id is what the adopted documents name for the artefact | **Closed 2026-11-13 (P5-W6)** — the project lead's P5-W6 order settles it: the result artefact's schema id is **`nova.bench-result/1`**, defined once in `crates/nova-bench/src/schema.rs`. The agent-facing request-result envelope keeps `nova.request.result/1` (`nova-types`, `nova-agent-interface`); the two are different documents. `nova-bench` writes `nova.bench-result/1` and `nova-conformance/tests/phase3_exit.rs` was moved to it (an expectation update, not a behaviour change) | Closed — the project lead (P5-W6 order) |
| O-phase5-01 | `DOCUMENT_MANIFEST.md` §22–§26 claimed 8+4+3+4+8 = 27 additions for Phase 5; `git` shows 22 (P5-W3's edited `dispatch.rs` was counted as an addition; §26 listed four test files — `tests/adaptive.rs`, `tests/fusion.rs`, `tests/autotune.rs`, `tests/quant_calib.rs` — that were never added; the P5-W5 suites live as unit tests inside the src modules) | **Closed 2026-11-13 (P5-W6-1)** — `git ls-files` is authoritative: 257 (after `PHASE4_REPORT.md`) + 22 Phase 5 + 1 (`nova-bench/src/schema.rs`) = **280**. §7 and §27 of the manifest now carry the correct arithmetic and the §26 list is annotated | Closed |
| O-phase5-02 | When P5-W6 began, the working tree carried an uncommitted, non-building P5-W6 attempt: `Cargo.toml` with a duplicated `nova-bench` workspace member, `crates/nova-bench/Cargo.toml` rewritten in a non-inheriting style (pinned `rust-version = "1.99"` etc.) and depending on `nova-runtime`/`nova-budget` for no stated reason, `src/lib.rs` reduced to a stub, `src/schema.rs` with a wrong schema id (`nova.request.result/1`) and missing mandatory fields, and `tests/harness.rs` containing the Phase 4 weight-arena suite verbatim (it referenced `WeightArena::open` with undefined variables and could not compile) | **Recorded 2026-11-13 (P5-W6)** — the attempt was **not discarded and not merged**: it was set aside with `git stash push -u -m "P5-W6 pre-existing uncommitted attempt (broken) — preserved, not discarded"`. P5-W6 was rebuilt from `HEAD` (`897639c`); the stash can be inspected (`git stash list` / `git stash show -p`) or dropped by the project lead at any time | Recorded — the project lead |
| O-phase5-03 | Phase 5 scope vs `ROADMAP.md`'s Phase 5 task list («operation catalogue; the Scalar reference for every operation; … the tolerance tables») — **activation (`act.relu` et al.), normalization and attention kernels do not exist** | **Addressed by R1–R4 — fully** — since the repair-pass note was recorded, the catalogue became complete: activation incl. `act.swiglu` (R1/R3), normalization `norm.rms`/`norm.layer`/**`norm.batch`** (R1/R4), RoPE and attention kernels (R3); `nova-vm` delegates its f32 arith/reduce path to `nova-tensor` (R2). `TENSOR_ENGINE_SPEC.md` §7 was **not** touched (elementwise `1e-6`; the attn.* proxy is documented, not ratified). The lead may amend Phase 5's gate or schedule anything else | Open — the project lead |
| O-phase5-04 | Phase 4's status wording was inconsistent across documents: `ROADMAP.md` recorded Phase 4 as «Accepted 2026-11-13 — see PHASE4_REPORT.md and STATE.md», `STATE.md` recorded Phase 4 as «delivered for review», and `PHASE4_REPORT.md`'s intro said «Phase 4 is accepted by this report» while its §8 said «delivered for review — NOT accepted yet»; the acceptance existed in git (`73b377a`) but STATE.md never recorded it and PHASE4_REPORT was internally contradictory | **Closed 2026-11-13 (W1)** — `PHASE4_REPORT.md` now reads `Accepted — project lead, 2026-11-13` uniformly (Status, intro, §1, §2, §4, §5, §7, §8, §9), `STATE.md` carries the acceptance (header, §1.2.1, §3.3, T-rows), `ROADMAP.md` unchanged (already «Accepted 2026-11-13»), and the gate row T-185…T-186 records the evidence verbatim | Closed |
| O-phase5-05 | `HP-ARM` cannot be tested or claimed on this host (AArch64, NEON) | **Documented as deferred** — **`HP-ARM` is declared unavailable in this phase**; NEON is a later platform target (`ADR-0027`); the lead may schedule it when AArch64 hardware exists | Open — deferred |
| O-phase5-06 | ~~`TENSOR_ENGINE_SPEC.md` §7 tolerance table is proposed, not ratified~~ | **Closed 2026-11-14 (P6-RAT)** — the project lead ruled «أصادقه الآن كما هو» (2026-11-14): §7 ratified as-is, every value unchanged; only the document `Status` (line 5), the Phase-0 note (line 10) and the §7.1 preamble (line 169) were flipped to ratified; no table row added, removed, or widened; `O-03` (ADR-0011 thresholds) remains open — a separate decision | Closed |
| O-phase3-02 | The P3-W4 brief requested the `run_benchmark` builder to declare only the `pure` effect set; the catalogue operation `run_benchmark` carries `Effect::Mem` and `Effect::Fs` (`nova-capabilities/src/operations.rs`), and a module whose manifest admitted anything less would fail re-validation with `NOVA3003` | **Open — recorded 2026-11-13**. The builder emits `{mem, fs, pure}` — the smallest set passing the catalogue and the validator (`pure` is additionally required by the emitted `const.tensor`); the benchmark is **never executed** and the module is a dispatch *signature*, not a measurement. Closing this requires a lead decision: accept the `{mem, fs, pure}` superset, or change the catalogue's effect requirement for `run_benchmark` — not an editing decision of the builders | Open — the project lead |
| O-phase6-01 | ~~الـ prefix registry حقل داخل RealModel (real_forward.rs / real_generate.rs سطر 162)، مفتاحه token page vector فقط بدون بصمة للأوزان. لا تلوث بين نماذج مختلفة بالتصميم الحالي. خطر مشروط: إذا تغيّرت أوزان نفس النموذج (Phase 7) بدون مسح الـ cache، يعود K/V قديم بصمت.~~ | **Closed 2026-11-14 (O6-FIX)** — a **weights fingerprint** (FNV-1a-64 over the payload bytes of every tensor in the directory order, computed at load; `nova_engine::weights_fingerprint`) is now folded into the prefix key: the effective `model_id` is `<base>@<fingerprint hex>` (`nova-synthetic-tiny@…`, `nova-real-small@…`); both paths (`generate.rs`, `real_generate.rs`) and both models (`SyntheticModel`/`RealModel`) carry it; pinned by three tests (`fingerprint_is_stable_for_identical_rebuild`, `different_weights_never_restore_pages`, `fingerprint_changes_when_tensor_differs`); no K/V change, no quant change, no SPEC edit | Closed |
| O-phase7-01 | ~~training data source undecided — the project lead must rule before any training unit begins; the engine cannot train on unspecified data~~ | **Closed 2026-11-14 (P7-W1)** — data source ruled: a small hand-authored corpus (a few KB of Latin/Arabic text), authored in-tree as a test fixture; no external content; no capability claim | Closed |

## 5. Tests and results

All checks below were executed on the working tree on 2026-11-13. Results are recorded verbatim; no result is asserted that was not run.

| # | Check | Command | Result |
|---|---|---|---|
| T-01 | Tracked file count matches the manifest | `find . -type f -not -path './.git/*' \| wc -l` | **57 / 57** — matches `DOCUMENT_MANIFEST.md` §7 |
| T-02 | No empty file | `find . -type f -not -path './.git/*' -empty` | **0 empty files** |
| T-03 | No broken internal link | per-file link resolution against the filesystem | **0 missing targets** |
| T-04 | Deferred entries absent | `ls spec/grammar/nova.ebnf ENGINE_LANGUAGE_POLICY_STUDY.md` | **not present**, as required |
| T-05 | No false completion claim | scan for "Phase 0 done/complete", "specification complete" | **0 hits** after exclusions |
| T-06 | No OOM-prevention or absolute-determinism claim | targeted scan for "prevent/guarantee OOM", "fully deterministic" | **0 hits** (only explicit negations and definitions of the two determinism terms) |
| T-07 | AVX-512 appears only as optional/future | targeted scan | **all hits are exclusions or deferrals**; the discovery document reports `avx512f: false` for `HP-SKY` |
| T-08 | Every error code used is registered | set difference of used codes against `AGENT_ERROR_CODES.md` | **0 unregistered codes** |
| T-09 | Every ADR status matches the index | per-ADR status field vs `decisions/README.md` row | **29 / 29 match** |
| T-10 | ADR status counts match the index summary | count of `**Status**` fields | **13 / 3 / 11 / 1 / 1 = 29** |
| T-11 | No ADR id outside the registered range | scan for `ADR-nnnn` | **0 out-of-range references** |
| T-12 | Magic bytes consistent | scan for the six magic values | **`NIR\x01`, `NRQ\x01`, `NVM\x01`, `NVT\x01`, `NVD\x01`, `NVC\x01` only** |
| T-13 | Schema ids consistent | scan for `nova.*/1` | **8 ids, no strays** |
| T-14 | No prohibited core dependency | scan for LLVM / PyTorch / TensorFlow / llama.cpp outside prohibitions | **0 violations** |
| T-15 | Tier selection is a lower bound only | scan for tier selection in requests | **`hardware.min_tier` only**; tier override is internal and test-only |
| T-16 | Cross-references to `PROJECT_SPEC.md` sections resolve after renumbering | manual re-check of the "Depends on" headers | **5 headers corrected** (inference, memory, runtime, tensor, training) |
| T-17 | ADR status census matches the index and the printed counts | `grep -h -m1 '^\| \*\*Status\*\* \|' decisions/ADR-*.md \| sed 's/\| \*\*Status\*\* \| //; s/ \|$//' \| sort \| uniq -c` vs the `decisions/README.md` index table and summary | **24 Approved · 3 Partially approved · 1 Proposed · 1 Cancelled · 1 Needs re-evaluation = 30**, identical from the ADR files, from the index table and from the printed summary; 30 ADR files |
| T-18 | Every ADR ruled on carries the approval-evidence text verbatim, and the 13 pre-approved ADRs are untouched | evidence-string match per ADR; `git diff --quiet` per pre-approved ADR | **15 / 15 ruled ADRs carry the verbatim evidence; 13 / 13 pre-approved ADRs UNCHANGED** |
| T-19 | The Rust workspace resolves and builds with no external dependency | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile**; **13 packages**, **0 external dependency entries** across the workspace |
| T-20 | No broken internal link, with fenced code blocks excluded | the corrected `find … -print0 \| xargs -0 awk …` check now recorded in `DOCUMENT_MANIFEST.md` §8 | **0 broken links** (the previous `grep` form produced 2 false positives from a shell pattern inside a fenced block) |
| T-21 | Toolchain re-verified | `gcc --version` · `clang --version` · `python3 --version` · `rustc --version` · `cargo --version` | **gcc 16.2.1** · **clang 22.1.8** · **Python 3.14.8** · **rustc 1.99.1** · **cargo 1.99.1** — matches §1.5 |
| T-22 | Phase 0 correction count matches the table | count the numbered rows of §1.4 vs `PHASE0_REPORT.md` §1 | **17 rows** in §1.4; `PHASE0_REPORT.md` §1 corrected from "Sixteen" to **"Seventeen"** |
| T-23 | No empty file after the workspace was created | `find . -type f -not -path './.git/*' -not -path './target/*' -empty` | **0 empty files** — the 13 placeholder targets carry a doc comment, not an empty file |
| T-24 | Every error code used is still registered | set difference of used codes against `AGENT_ERROR_CODES.md` | **0 unregistered codes**; **105 codes** registered; the reserved `NOVA<x>990`–`999` internal ranges remain unused |

**Not applicable in Phase 0** (no code exists, by design): compiler tests, runtime tests, tensor accuracy tests, inference and training runs, format fuzzing, and benchmark measurements. Their suites are specified in the relevant documents and land in Phases 1–8.

**Phase 1 status.** W1 executed the ruling and established the workspace; W2 implemented the crate
layout, `nova-types` and `nova-canonical`; W3 implemented the diagnostic registry and the
`nova.request/1` contract; W4 implemented the hierarchical budget accounting and the
`nova.capabilities/1` discovery document; W5 implemented `nova-session` and `nova-events`; W6
implemented the eight-stage validation pipeline; W7 implemented the in-process agent interface; W8
implemented the optional stdio extension, the production stub executor and the conformance suites.
**Phase 1 was accepted 2026-11-13 by the project lead — see `PHASE1_REPORT.md`.**
The Phase 0 test rows above still describe the tree,
except T-01 (file count), which is superseded by T-31, T-36, T-42, T-49, T-56, T-61, T-68, T-71, T-75, T-79, T-84, T-91, T-98, T-109, T-115, T-121, T-127, T-132, T-137, T-144, T-154 and T-159 because the
tree now also carries the Phase 1 files, the acceptance report and the Phase 2 crates. The remaining Phase 1 conformance evidence is now in place: the interface-level conformance and the
end-to-end round trip landed with W8; the exit criteria of the phase are recorded verbatim in
**Phase 1 exit criteria — evidence (W8)** above, with the tests that carry them.

| # | Check | Command | Result |
|---|---|---|---|
| T-26 | The workspace resolves after the layout normalisation | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` | **OK** |
| T-27 | The workspace builds after the layout normalisation | `cargo build --offline` | **Finished `dev` profile** — no errors, no warnings |
| T-28 | `nova-types` conformance | `cargo test --offline -p nova-types` | **5 passed, 0 failed** — schema ids literal, effects literal, error families literal, tier order Scalar→SSE2→AVX2, `Grad` absent from type system 1.0 |
| T-29 | `nova-canonical` conformance | `cargo test --offline -p nova-canonical` | **14 passed, 0 failed** — key order canonicalised, arrays ordered, escaping fixed, integers stable, floats shortest round-trip, bool distinct, duplicate keys rejected, parse∘canonicalise equal, canonicalise twice byte-identical, LF only and no BOM, no clock/random source, malformed input does not panic |
| T-30 | The whole workspace passes | `cargo test --offline` | **19 passed, 0 failed** across 13 crates; 26 empty test targets (the crates that are still placeholders) |
| T-31 | The file census matches the manifest | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **96 = 96** at the end of W2 = 57 Phase 0 (unchanged, verified against `b532df6`) + 39 Phase 1 additions; **superseded by T-36** after W3 |
| T-32 | The diagnostic registry matches `AGENT_ERROR_CODES.md` in both directions | `cargo test --offline -p nova-errors` | **12 passed, 0 failed** — every documented code has an entry, no entry is undocumented, every severity matches, every stage matches, the counts are equal, every family is covered, no duplicate, and the reserved range `NOVA<x>990`–`999` is never exposed |
| T-33 | The registry test detects a drifted table | inject a dropped code, a changed severity and a duplicate into `ENTRIES`, then re-run the coverage test | **the test fails** on all three (7 of 12 tests failed: `every_documented_code_has_an_entry`, `every_severity_matches`, `no_entry_exists_that_the_document_does_not_publish`, `duplicate_codes_are_rejected`, `severities_cover_both_published_levels`, `the_entry_count_equals_the_documented_count`, `lookup_by_code_works`); the table was then restored and the suite returned to 12/12 |
| T-34 | The request contract conforms | `cargo test --offline -p nova-request` | **27 passed, 0 failed** (20 conformance + 7 fuzz) — both published examples parse, write/parse round-trips, the canonical bytes are stable, and every rejection carries a registered code |
| T-35 | The fuzz corpus produces no panic | `cargo test --offline -p nova-request --test fuzz_deserialise` | **7 passed, 0 failed** — the seed corpus, every byte mutation and truncation of every seed, 5 000 generated documents, a 100 000-deep document refused with `NOVA0108`, an oversized document refused with `NOVA0109`, and the corpus proven reproducible |
| T-36 | The file census after W3 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **107 = 107** = 57 Phase 0 (unchanged, verified against `b532df6`) + 50 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-37 | The whole workspace passes | `cargo test --offline` | **58 passed, 0 failed** across 13 crates; no test target failed, and no compiler warning was emitted |
| T-38 | No prohibited dependency and no `unsafe` | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · the crate-level `#![forbid(unsafe_code)]` plus a source scan in the request crate's own test | **0 matches** for the prohibited dependencies; the request crate's own test asserts its sources contain no `unsafe` (the `forbid(unsafe_code)` attribute is excluded from the scan, since it names the attribute rather than using it) |

| T-39 | The budget accounting conforms | `cargo test --offline -p nova-budget` | **17 passed, 0 failed** — a reservation of exactly the budget is granted; an overrun of the session envelope is refused with `NOVA4001`; an overrun of the operation budget is refused with `NOVA4021`; the refusal carries the requested bytes, the available bytes and the path; the code is registered; a release restores the capacity; the peak survives a release; repeated reservations accumulate; the aggregate never exceeds the ceiling; no figure can go negative; an arithmetic overflow is refused rather than wrapped; a level without a ceiling is unbounded; a refusal leaves the accounting untouched |
| T-40 | The capability document conforms | `cargo test --offline -p nova-capabilities` | **33 passed, 0 failed** — the document parses as a canonical value and round-trips; the schema id is exactly `nova.capabilities/1`; all ten sections are present and there are no others; the versions section carries all eight versions; `.nir` is `writable: false` and the only writable formats are `.nvm`, `.nvt`, `.nvd`, `.nvc`; the quantisation schemes are exactly the three published ones; the hardware profile matches `std::arch` and `/proc` on this machine; the tiers are `scalar, sse2, avx2` in ascending order; `max_tier` is `avx2`; `avx512f` equals the actual detection (`false`); the `profile_id` is `HP-SKY` only if the machine's own characteristics match it, otherwise `UNKNOWN`; the high-tier and low-tier operations are all published; no operation id is duplicated and none is hidden from the catalogue; every effect is in the published effect set; every error code is registered and appears in `AGENT_ERROR_CODES.md`; every minimum tier is recognised; the format magic bytes are exact and match the published specification; the constraints match the exported constants and the published specification; the types section matches the lattice and excludes the reserved `Grad`; every conversion is between published types; the benchmark catalogue names only identifiers that appear verbatim in `BENCHMARK_PLAN.md`; the document is byte-reproducible from the same profile; two detections agree on every field except the advisory `ram_available_bytes`; the document carries no wall-clock time |
| T-41 | The whole workspace passes | `cargo test --offline` | **108 passed, 0 failed** across 13 crates (12 + 14 + 17 + 20 + 33 + 5 + 7 in the non-empty targets, and 26 empty targets); no test target failed and no compiler warning was emitted |
| T-42 | The file census after W4 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **120 = 120** = 57 Phase 0 (unchanged, verified against `b532df6`) + 63 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-43 | No prohibited dependency, no `libc`, no `unsafe` block | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `grep -rn "unsafe" crates/` (excluding the `forbid(unsafe_code)` attribute and the published effect name `unsafe`) | **0 matches** for the prohibited dependencies (the capability test assembles those names from halves so that it does not itself create a false positive); **0 `unsafe` blocks** — the only occurrences of the word are the published effect name, the crate-level `forbid(unsafe_code)` attributes, and W3's own no-unsafe test |
| T-44 | The manifest's own verification procedure | `DOCUMENT_MANIFEST.md` §8, steps 1–4 | **0 empty files**; **no Phase 0 file removed** (the set difference against `b532df6` is empty); **the deferred entries do not exist**; **0 broken internal links** (the fenced-block-aware awk check) |
| T-45 | The workspace resolves and builds after W4 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-46 | `nova-session` conforms | `cargo test --offline -p nova-session` | **34 passed, 0 failed** (19 lifecycle incl. the refusal-with-a-capability-code case now asserting `NOVA3005`, 6 isolation, 9 teardown); 0 warnings. One test defect fixed: a lifecycle test expected `CAPABILITY_NOT_GRANTED` (`NOVA3002`) for an ungranted `net` effect, corrected to the more specific `NETWORK_NOT_PERMITTED` (`NOVA3005`); one unused `mut` removed in `session_isolation.rs` |
| T-47 | `nova-events` conforms | `cargo test --offline -p nova-events` | **22 passed, 0 failed** (11 order/buffer, 11 document); 0 warnings. One implementation defect fixed (P1-10): the overflow warning was sequenced before the triggering event, breaking §9 rule 1; the retained stream is now monotonic across an overflow, with the eviction semantics unchanged |
| T-48 | The whole workspace passes | `cargo test --offline` | **164 passed, 0 failed** across 13 crates — observed twice (once after the two test fixes, once after the `nova-events` ordering fix); a scan of the output for compiler warnings and failures finds none — the only occurrences of the strings "warning" and "failed" are test names and `0 failed` counters |
| T-49 | The file census after W5 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **134 = 134** = 57 Phase 0 (unchanged, verified against `b532df6`) + 77 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-50 | Contract review of W5 (`AGENT_SESSION_MODEL.md`, `AGENT_ERROR_CODES.md`, ADR-0026) | source read of `crates/nova-session/src/*.rs` and `crates/nova-events/src/*.rs`; targeted greps for `unsafe`, `libc`, threads, mappings, wall clock, `l_tid`, UUID; set difference of used codes against the registry | **No thread, no mapping, no execute path; grants narrowable but never client-widenable (`NOVA3001` for a widening manifest); missing grant ⇒ registered `NOVA3xxx` (3001/3002/3004/3005); envelope refuses or accounts, never allocates; cancellation distinct (`NOVA7009`) from failure; teardown releases every reservation and emits the report; seq monotonic per session (after P1-10); overflow ⇒ `NOVA7008` warning, never silent; no wall-clock timestamp; `#![forbid(unsafe_code)]`; no external crate; 0 unregistered codes** |
| T-51 | The workspace resolves and builds after W5 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-52 | `nova-validate` conforms | `cargo test --offline -p nova-validate` | **25 passed, 0 failed** (9 pipeline order, 4 catalogue conformance, 6 error-code coverage, 5 determinism, 1 capability matrix); 0 warnings |
| T-53 | The whole workspace passes | `cargo test --offline` | **189 passed, 0 failed** across 13 crates (164 before W6 + 25 new); no test target failed and no compiler warning was emitted |
| T-54 | The catalogue is reachable and in sync | `cargo test --offline -p nova-validate --test catalogue_conformance --test capability_matrix` | **4 + 1 tests** — every one of the **50** published operations validates through the pipeline; every op's effects are in the published effect set, every tier is published, every code in every op's `errors` field is registered; the 3 × 32 × 32 = **3072** grant/declared cases agree with the documented rule |
| T-55 | Every rejection is a registered code | `cargo test --offline -p nova-validate --test error_code_coverage` | **6 tests** — the 34 codes the validator names are all in `AGENT_ERROR_CODES.md` (parsed from the document) and in `nova-errors`; a battery of scenarios through the public pipeline emits only registered codes |
| T-56 | The file census after W6 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **152 = 152** = 57 Phase 0 (unchanged, verified against `b532df6`) + 95 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-57 | No prohibited dependency, no `libc`, no `unsafe` block | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `grep -rn "unsafe" crates/` (excluding the `forbid(unsafe_code)` attributes and the published effect name `unsafe`) | **0 matches** for the prohibited dependencies; **0 `unsafe` blocks** — the only occurrences of the word are the published effect name, the crate-level `forbid(unsafe_code)` attributes, and W3's own no-unsafe test |
| T-58 | The workspace resolves and builds after W6 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-59 | `nova-agent-interface` conforms | `cargo test --offline -p nova-agent-interface` | **27 passed, 0 failed** (14 interface conformance, 6 discovery, 7 events & result); 0 warnings |
| T-60 | The whole workspace passes | `cargo test --offline` | **216 passed, 0 failed** across 13 crates (189 before W7 + 27 new); 46 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-61 | The file census after W7 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **162 = 162** = 57 Phase 0 (unchanged, verified against `b532df6`) + 105 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-62 | No prohibited dependency, no `libc`, no `unsafe` block | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `grep -rn "unsafe" crates/` | **0 matches** for the prohibited dependencies; the only occurrences of the word are the published effect name, the crate-level `forbid(unsafe_code)` attributes, and W3's own no-unsafe test |
| T-63 | The workspace resolves and builds after W7 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-64 | `nova-ipc` conforms | `cargo test --offline -p nova-ipc` | **12 passed, 0 failed** — nine methods round-trip over the in-memory duplex; invalid frame, unknown method, unknown operation, non-object frame, oversized frame (`NOVA0109`), duplicate id (`NOVA0106`), non-increasing numeric id (`NOVA2002`), string ids, depth (`NOVA0108`), unparseable bytes (`NOVA0102`, echoed id `null`), IPC/in-process document parity; 0 warnings |
| T-65 | `nova-stub-executor` conforms | `cargo test --offline -p nova-stub-executor` | **7 passed, 0 failed** — same plan ⇒ byte-identical document; identical plans through two configurations ⇒ identical bytes; document round-trips through the canonical reader; no metric is ever declared; document names itself a stub with the plan hash; repeated calls identical; kind follows intent; 0 warnings |
| T-66 | `nova-conformance` conforms | `cargo test --offline -p nova-conformance` | **25 passed, 0 failed** (2 agent flow, 8 rejection paths, 5 canonical determinism, 1 fuzz corpus, 3 IPC parity, 6 exit gates); 0 warnings |
| T-67 | The whole workspace passes | `cargo test --offline` | **260 passed, 0 failed** across 13 crates (216 before W8 + 44 new); 54 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-68 | The file census after W8 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **175 = 175** = 57 Phase 0 (unchanged, verified against `b532df6`) + 118 Phase 1 additions, matching `DOCUMENT_MANIFEST.md` §7 and §9 |
| T-69 | No prohibited dependency, no `libc`, no `unsafe` block | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `grep -rn "unsafe" crates/` (excluding the `forbid(unsafe_code)` attributes and the published effect name `unsafe`) | **0 matches** for the prohibited dependencies; **0 `unsafe` blocks** — the only occurrences of the word are the published effect name and the crate-level `forbid(unsafe_code)` attributes |
| T-70 | The workspace resolves and builds after W8 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-71 | Phase 1 acceptance: the tree, the census and the suite at the acceptance commit | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` · `cargo test --offline` · `cargo build --offline` | **176 = 176** tracked files (57 Phase 0 + 119 Phase 1, including `PHASE1_REPORT.md`); **260 passed, 0 failed, 0 compiler warnings**; build **Finished `dev` profile**; tree clean after the acceptance commit |
| T-72 | The workspace resolves and builds with the P-W1 crate present | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` resolves as `path` dep on `nova-types` only |
| T-73 | `nova-ir` conformance | `cargo test --offline -p nova-ir` | **30 passed, 0 failed** — lattice equality structural (nested types included), scalar/element sets exact, widening rules per the published family order, no `Grad` in 1.0, exactly six region kinds, 77 operation ids, every op's effects in the published set, no `net`/`unsafe` in the catalogue; 0 warnings |
| T-74 | The whole workspace passes with P-W1 | `cargo test --offline` | **290 passed, 0 failed** across 14 crates (260 before P-W1 + 30 new); 57 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-75 | The file census after P-W1 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **183 = 183** = 57 Phase 0 + 119 Phase 1 + 7 Phase 2 P-W1, matching `DOCUMENT_MANIFEST.md` §7 and §10; no `.nir` anywhere in the tree; the prohibited-dependency scan finds nothing |
| T-76 | The workspace resolves and builds with the P-W2 files | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-77 | `nova-ir` conformance | `cargo test --offline -p nova-ir` | **53 passed, 0 failed** (30 lattice + 23 validator); 0 warnings |
| T-78 | The whole workspace passes with P-W2 | `cargo test --offline` | **313 passed, 0 failed** across 14 crates (290 before P-W2 + 23 new); 58 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-79 | The file census after P-W2 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **187 = 187** = 57 Phase 0 + 119 Phase 1 + 11 Phase 2, matching `DOCUMENT_MANIFEST.md` §7, §10 and §10.1 |
| T-80 | Prohibited dependencies and unsafe after P-W2 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; the only occurrences of the word are the published effect name and the crate-level `forbid(unsafe_code)` attributes |
| T-81 | The workspace resolves and builds with the P-W3 files | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings |
| T-82 | `nova-ir` conformance | `cargo test --offline -p nova-ir` | **73 passed, 0 failed** (30 lattice + 23 validator + 18 container + 2 CRC-32C vectors); 0 warnings |
| T-83 | The whole workspace passes with P-W3 | `cargo test --offline` | **333 passed, 0 failed** across 14 crates (313 before P-W3 + 20 new: 18 container + 2 CRC-32C); 59 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-84 | The file census after P-W3 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **192 = 192** = 57 Phase 0 + 119 Phase 1 + 16 Phase 2, matching `DOCUMENT_MANIFEST.md` §7, §10, §10.1 and §10.2 |
| T-85 | Prohibited dependencies and unsafe after P-W3 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; the prohibited-dependency scan finds nothing |
| T-86 | The container round-trips byte-identically and its integrity checks reject | `cargo test --offline -p nova-ir --test nir_container` | **18 passed, 0 failed** — round-trip including every field the container carries (with synthesized resource ids), byte stability, canonical bytes excluding DEBUG, recorded schema versions round-tripping, unsupported recorded version refused at write time, 200-op sample, CRC-32C payload failure rejected, truncation rejected, absent/unknown mandatory rejected, unknown optional skipped, wrong endianness rejected, huge offset/size rejected without panic, `check()` ok and err paths |
| T-87 | The workspace resolves and builds with the P-W4 member | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-vm` resolves as a 15th workspace member, path deps only |
| T-88 | `nova-vm` conformance | `cargo test --offline -p nova-vm` | **31 passed, 0 failed** (25 interpreter + 6 trace); 0 warnings; the 100-mutation fuzz round runs with a fixed xorshift32 seed and never panics |
| T-89 | The whole workspace passes with P-W4 | `cargo test --offline` | **365 passed, 0 failed** across 15 crates (333 before P-W4 + 32 new: 31 nova-vm + 1 validator test); 63 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-90 | nova-ir suite after the zero-bound relaxation | `cargo test --offline -p nova-ir` | **74 passed, 0 failed** (30 lattice + 2 CRC-32C + 18 container + 24 validator — the validator gained one test pinning that a static bound of zero is accepted, `NOVA5012` remaining presence-only); the validator's registered code set is unchanged (`VALIDATOR_CODES`) |
| T-91 | The file census after P-W4 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **199 = 199** = 57 Phase 0 + 119 Phase 1 + 23 Phase 2, matching `DOCUMENT_MANIFEST.md` §7, §10, §10.1, §10.2 and §10.3 |
| T-92 | Prohibited dependencies and unsafe after P-W4 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; `nova-vm` forbids `unsafe` and links nothing |
| T-93 | The reference executes the sample module end-to-end | `cargo test --offline -p nova-vm --test interpreter a_module_executes_const_arith_reduce_and_returns_the_result` · `…the_same_ir_produces_identical_report_bytes` | the `const -> arith -> reduce.sum` module yields `20.0`; two executions produce byte-identical canonical reports; dependency-ordered op trace; `NOVA5010` rejects `matmul.gemm`; `NOVA4021` stops an exhausted budget; `NOVA7003` rejects an unresolvable operand; `NOVA7006` rejects artefact acquisition |
| T-94 | The workspace resolves and builds with the P-W5 surface | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` and `nova-vm` keep their path dependencies only |
| T-95 | `nova-ir` conformance after the DEBUG extension | `cargo test --offline -p nova-ir` | **74 passed, 0 failed** (30 lattice + 2 CRC-32C + 18 container + 24 validator); the extended `DEBUG` payload (notes + provenance block) round-trips byte-for-byte; 0 warnings |
| T-96 | `nova-vm` conformance after the provenance surface | `cargo test --offline -p nova-vm` | **36 passed, 0 failed** (25 interpreter + 6 trace + 5 provenance); provenance absent ⇒ byte-identical report vs P-W4; attached ⇒ identical except the trace carries the records; 0 warnings |
| T-97 | The whole workspace passes with P-W5 | `cargo test --offline` | **371 passed, 0 failed** across 15 crates (365 before P-W5 + 6 new: 5 provenance + 1 conformance round-trip); 65 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-98 | The file census after P-W5 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **202 = 202** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2, matching `DOCUMENT_MANIFEST.md` §7, §10, §10.1, §10.2, §10.3 and §10.4; `PHASE2_REPORT.md` is tracked at the repository root |
| T-99 | Prohibited dependencies and unsafe after P-W5 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; `nova-vm` forbids `unsafe` and links nothing new |
| T-100 | Provenance is advisory and the Phase 2 evidence holds end to end | `cargo test --offline -p nova-conformance --test phase2_roundtrip` · `cargo test --offline -p nova-vm --test provenance` | the round-trip test builds the module with full provenance, writes `.nir` bytes, reads, validates, executes twice — **byte-identical reports** and result `20.0`; provenance absent ⇒ identical execution, identical error codes (`NOVA5010` on the unsupported-op fixture), absent from canonical bytes; present ⇒ verbatim in trace events, in exact operation order |
| T-101 | The strict-positive bound rule is restored after the lead's acceptance decision | `cargo test --offline -p nova-ir --test validator a_control_region_with_a_zero_bound_is_rejected_with_nova5012` · `cargo test --offline -p nova-vm --test interpreter a_loop_bound_of_zero_is_rejected_before_execution` · `grep -n "Some(bound) if bound > 0" crates/nova-ir/src/validate.rs` | both tests **1 passed**; `validate.rs` carries the original P-W2 rule (`Some(n)` with `n > 0`, else `NOVA5012`); the presence-only line is gone; `VALIDATOR_CODES` is unchanged (no code added, removed or renamed) |
| T-102 | The whole workspace still passes after the revert | `cargo test --offline` | **371 passed, 0 failed** across 15 crates — unchanged from the P-W5 baseline (the validator test and the interpreter zero-bound test were rewritten to the rejection readings; no test count changed); 65 `test result: ok` lines; `cargo build --offline` emits no warnings |
| T-103 | The file census is unchanged by the acceptance follow-up | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **202 = 202** — no file added, removed or renamed by the P-W5 acceptance commit or by this one; matches `DOCUMENT_MANIFEST.md` §7 |
| T-104 | Prohibited dependencies and unsafe after the acceptance follow-up | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree |
| T-105 | The workspace resolves and builds with the P3-W1 builder | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` gains path deps on `nova-canonical`, `nova-request`, `nova-validate` (+ `nova-session` dev-dep); no cycle |
| T-106 | `nova-ir` conformance with the builder | `cargo test --offline -p nova-ir` | **83 passed, 0 failed** (74 before P3-W1 + 9 builder); 0 warnings |
| T-107 | Builder conformance | `cargo test --offline -p nova-ir --test builder` | **9 passed, 0 failed** — sample builds and re-validates; round-trip matches builder-owned fields verbatim; provenance per op matches `payload.graph.nodes[i].op`; `NOVA1001` (pipeline), `NOVA5025`, `NOVA1006`, `NOVA5024` rejections; byte-identical rebuild |
| T-108 | The whole workspace passes with P3-W1 | `cargo test --offline` | **380 passed, 0 failed** across 15 crates (371 before P3-W1 + 9 builder); 66 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-109 | The file census after P3-W1 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **204 = 204** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 2 Phase 3 P3-W1, matching `DOCUMENT_MANIFEST.md` §11 |
| T-110 | Prohibited dependencies and unsafe after P3-W1 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; the builder performs no execution and links nothing new |
| T-111 | The workspace resolves and builds with the P3-W2 inference builder | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` unchanged for this unit — no new dependencies |
| T-112 | `nova-ir` conformance with the inference builder | `cargo test --offline -p nova-ir` | **93 passed, 0 failed** (83 before P3-W2 + 10 inference builder); 0 warnings |
| T-113 | Inference builder conformance | `cargo test --offline -p nova-ir --test builder_inference` | **10 passed, 0 failed** — maximal §9.1-shaped request builds a valid module with the full stage structure; per-op provenance from `payload.architecture`/`payload.inference`; decode `control_region` bounded by `max_tokens = 32`; `NOVA5010` for other intents; `NOVA5024` for the verbatim §9.1 artefact; `NOVA1007` at stage 3 for a blank artefact id; `NOVA1004` for a non-`text` prompt kind; byte-identical rebuild |
| T-114 | The whole workspace passes with P3-W2 | `cargo test --offline` | **390 passed, 0 failed** across 15 crates (380 before P3-W2 + 10 new); 67 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-115 | The file census after P3-W2 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **206 = 206** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 4 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11 and §12 |
| T-116 | Prohibited dependencies and unsafe after P3-W2 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; the inference builder opens no file, socket, device or dataset — it never executes |
| T-117 | The workspace resolves and builds with the P3-W3 ops and builder | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` unchanged for this unit — no new dependencies |
| T-118 | `nova-ir` conformance with the P3-W3 ops and the training builder | `cargo test --offline -p nova-ir` | **103 passed, 0 failed** (93 before P3-W3 + 7 training builder + 3 task-A ops tests); 0 warnings; the two lead-added ops are published and unique (`lookup("tokenizer.encode")`, `lookup("sampling.apply")`) |
| T-119 | Training builder conformance | `cargo test --offline -p nova-ir --test builder_training` | **7 passed, 0 failed** — the §4.4-shaped request builds a `train_loop` module with `bound = 1000`, effects `{mem, fs}`, the seed resource, and one `model.forward` op with `payload.architecture` provenance; `NOVA1006` (missing steps), `NOVA3003` (checkpoint path without `fs`), `NOVA5024` (weights artefact), `NOVA5010` (other intents); byte-identical rebuild |
| T-120 | The whole workspace passes with P3-W3 | `cargo test --offline` | **400 passed, 0 failed** across 15 crates (390 before P3-W3 + 10 new: 7 training builder + 3 task-A); 68 `test result: ok` lines; no test target failed and no compiler warning was emitted; the `ir_core` catalogue expectation updated to 79 |
| T-121 | The file census after P3-W3 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **208 = 208** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 6 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11, §12 and §13 |
| T-122 | Prohibited dependencies and unsafe after P3-W3 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; no `.nir` file exists anywhere in the tree; the training builder opens no file, socket, device or dataset — it never executes |
| T-123 | The workspace resolves and builds with the P3-W4 builders | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` unchanged for this unit — no new dependencies |
| T-124 | `nova-ir` conformance with the three other-intent builders | `cargo test --offline -p nova-ir` | **115 passed, 0 failed** (103 before P3-W4 + 12 new); 0 warnings; every built module re-validates |
| T-125 | The three remaining-intent builders conformance | `cargo test --offline -p nova-ir --test builder_other_intents` | **12 passed, 0 failed** — describe_model builds the artefact-free architecture (effects `{pure}`, provenance empty, `notes` carries `payload.architecture`); the verbatim §4.1 weights artefact refused `NOVA5024`; `NOVA5010` for wrong intents; `BM-TENSOR-GEMM-AVX2` builds the `control_region` dispatch module (`const.tensor` payload = the id bytes); unknown ids refused at stage 3 with `NOVA1001`; byte-identical rebuilds |
| T-126 | The whole workspace passes with P3-W4 | `cargo test --offline` | **412 passed, 0 failed** across 15 crates (400 before P3-W4 + 12 new); 69 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-127 | The file census after P3-W4 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **212 = 212** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 10 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§14 |
| T-128 | The workspace resolves and builds with the P3-W5 optimizer | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-ir` gains only a **dev-dependency** on `nova-vm` (tests only) |
| T-129 | `nova-ir` conformance with the optimizer | `cargo test --offline -p nova-ir` | **124 passed, 0 failed** (115 before P3-W5 + 9 new); 0 warnings; every pass re-validates the module it touched; `OP-SHAPE-SPEC` is registered and disabled |
| T-130 | Optimizer conformance | `cargo test --offline -p nova-ir --test optimize` | **9 passed, 0 failed** — fold correctness (equal to the unfolded execution), dead-op removal with effectful ops preserved, identical-op collapse, `const.*` never combined, shape-spec no-op, unknown-pass `NOVA5010`, composed CSE+DCE, `.nir` round-trip |
| T-131 | The whole workspace passes with P3-W5 | `cargo test --offline` | **421 passed, 0 failed** across 15 crates (412 before P3-W5 + 9 new); 70 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-132 | The file census after P3-W5 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **218 = 218** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 16 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§15 |
| T-133 | The workspace resolves and builds with the P3-W6 legalisation, kernel table and harness | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-bench` is the workspace's 16th member, path dependencies only |
| T-134 | The legalisation and kernel-selection conformance | `cargo test --offline -p nova-ir --test legalise` | **9 passed, 0 failed** — the module legalises and keeps validating, the plan leaves the module unchanged, no observable semantics change, every catalogue operation has a specification, every specification falls back to the Scalar reference, unknown op `NOVA5010`, no candidate for the shape class `NOVA8021`; no kernel is synthesised |
| T-135 | The benchmark harness conformance | `cargo test --offline -p nova-bench` | **9 passed, 0 failed** — the four active pass benchmarks run, produce distinct run ids, carry `HP-SKY` and the captured environment, record the raw samples of both arms and agree semantically; the engine benchmarks stay `planned`; no artefact is written outside the temporary directory |
| T-136 | The whole workspace passes with P3-W6 | `cargo test --offline` | **439 passed, 0 failed** across 16 crates (421 before P3-W6 + 9 legalisation + 9 harness); no test target failed and no compiler warning was emitted |
| T-137 | The file census after P3-W6 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **228 = 228** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 26 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§16; `bench/results/` is a directory, ignored and untracked |
| T-138 | No benchmark artefact and no engine claim exist | `find . -name "*.nir" \| wc -l` · `git status --short` · the harness suite's artefact assertions | **0** `.nir` files; the harness writes only to a temporary directory unless `NOVA_BENCH_WRITE=1`; every document states that no performance claim is made and that no engine benchmark was run |
| T-139 | The kernel-selection fallbacks | `cargo test --offline -p nova-ir --test legalise` | every specification's fallback is the Scalar reference (ADR-0027 §1); `matmul.gemm` prefers the tiled AVX2 path and falls back to the Scalar reference; the reductions carry the deterministic tree |
| T-140 | Prohibited dependencies and unsafe after P3-W6 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **0 matches**; `nova-bench` links nothing external; no engine, kernel, runtime or `.nir` file was created |
| T-141 | The Phase 3 exit evidence | `cargo test --offline -p nova-conformance --test phase3_exit` | **9 passed, 0 failed** — the six intents each produce a valid module with complete provenance (one record per op, non-empty request path, the right intent) and survive the `.nir` round trip; every optimiser pass carries a written obligation and a catalogue entry; the harness produces a §8 artefact with a run id; no engine benchmark has been run; the legalisation plan generates nothing; the kernel table falls back to the Scalar reference |
| T-142 | The defect the exit evidence found, and its fix | `cargo test --offline -p nova-ir --test nir_container` | the `.nir` reader's resource-record decode advanced one byte past the record when no hardware tier was declared and indexed the payload unchecked (a mismatch with the writer and a panic risk on a malformed payload); the reader now mirrors the writer exactly and reads every byte safely; **19 passed** (18 + the new regression test) |
| T-143 | The whole workspace passes with P3-W7 | `cargo test --offline` | **449 passed, 0 failed** across 16 crates (439 before P3-W7 + 9 exit evidence + 1 regression); 75 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-144 | The file census after P3-W7 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **230 = 230** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§17 |
| T-145 | The exit criteria, as they stand | `PHASE3_REPORT.md` §3 | criterion 1 **pass** (with the documented `O-phase3-01` exception); criterion 2 **not met** — every pass has its obligation and its catalogue entry, but **no measurement has been recorded**; criterion 3 **pass** for the harness's own capability, with no engine benchmark artefact |
| T-146 | Prohibited dependencies, artefacts and claims after P3-W7 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `find . -name "*.nir" \| wc -l` · `find bench/results -name result.json \| wc -l` | **0** matches; **0** `.nir` files; **0** committed benchmark artefacts; no performance claim appears in any Phase 3 document |
| T-147 | Phase 4 is not opened | `ROADMAP.md` (Phase 3 status) · `PHASE3_REPORT.md` §7–§8 | Phase 3 is **accepted** (2026-11-13); one exit criterion is not met; the report states that Phase 4 opens only by explicit order of the project lead |
| T-155 | The workspace resolves and builds with the P4-W2 graph runner | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; the runner, the cancellation view, the safepoints, the resources, the trace and the teardown are registered in `nova-runtime`, and `src/allocator.rs` gained `ledger_mut` so that the runner charges the **one** accountant |
| T-156 | The execution zones, the readiness rule and the cancellation | `cargo test --offline -p nova-runtime --test runner` | **16 passed, 0 failed** — a `const → arith → reduce` graph executes in order and deterministically; a node is ready only when its operands are produced **and** its reservation is granted; a node whose operands can never be produced is never dispatched; a cancellation at a loop iteration stops the run cleanly with `NOVA7009` and a `phase_end` carrying the reason; an operation beyond the region's declared budget is refused with `NOVA4021` **before** it runs; a region beyond the session budget is refused with `NOVA4001`; an orchestration stage's resources are released at the stage end; a stage that holds a resource is reported (`NOVA4024`); a failed acquire is refused (`NOVA5024`); a safepoint is observed; a data source is priced and never read; the dispatch routes each operation to its owner; a training loop counts its steps and marks its checkpoints; and the crate starts no thread |
| T-157 | The teardown and the final accounting | `cargo test --offline -p nova-runtime --test teardown` | **6 passed, 0 failed** — the teardown leaves the ledger empty; the report carries `bytes_reserved`, `peak_bytes_reserved`, `bytes_released`, `allocation_count`, `operations_executed` and `events_emitted`, with a zero `wall_clock_ms`; every reservation the runtime still holds is released; a reservation the teardown cannot release is reported as a residual; and a cancelled or refused run also tears down cleanly |
| T-158 | The whole workspace passes with P4-W2 | `cargo test --offline` | **493 passed, 0 failed** across 16 crates (471 before P4-W2 + 22 new); no test target failed and no compiler warning was emitted |
| T-159 | The file census after P4-W2 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **250 = 250** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3 + 20 Phase 4, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§19 |
| T-150 | The workspace resolves and builds with the P4-W1 runtime core | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** — no errors and no warnings; `nova-runtime` is the workspace's 17th member, path dependencies only |
| T-151 | The budget-refusal discipline | `cargo test --offline -p nova-runtime --test budget_refusal` | **8 passed, 0 failed** — a session/model/layer overrun refuses `NOVA4001`, an operation charge `NOVA4021`, a refusal allocates nothing and moves no counter, the narrowest failing level is named with the whole path, **`NOVA4002` never appears**, a grant is authoritative (`NOVA4003`), the release reconciles, and every level of the hierarchy carries and returns the charge |
| T-152 | The allocator, the ABI contract and the runtime core | `cargo test --offline -p nova-runtime --test allocator` | **14 passed, 0 failed** — every family charges the one accountant before hand-out; a refusal leaves every family untouched; the pool recycles **without zeroing** and its classes are bounded; the aligned path rounds up and charges the rounding; what no class serves falls through to the metered fallback; the scratch block is released at region exit; the counters are exact; the ABI version, handle and descriptor rules hold; the runtime core loads a validated module and refuses a capability it is not granted (`NOVA3002`); the crate carries no `unsafe`, no `libc` and no binary ABI surface, and takes no measurement |
| T-153 | The whole workspace passes with P4-W1 | `cargo test --offline` | **471 passed, 0 failed** across 16 crates (449 before P4-W1 + 22 new); 79 `test result: ok` lines; no test target failed and no compiler warning was emitted |
| T-154 | The file census after P4-W1 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **242 = 242** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3 + 12 Phase 4, matching `DOCUMENT_MANIFEST.md` §7, §10, §11–§18 |
| T-149 | The Phase 4 gate opened | the project lead's order of 2026-11-13 (this session) · `ROADMAP.md` (Phase 3 status: **Accepted 2026-11-13**) · `PHASE3_REPORT.md` §3 | **Phase 3 accepted** (T-148) and **Phase 4 opened by explicit order** — the order is the project lead's, in this session; Phase 4 was not opened before it, and no Phase 4 unit may start without such an order. P4-W1 is the first unit: the runtime core and the memory-engine foundation; `O-phase4-01` and `O-phase4-02` are recorded before any code, and **no measurement is taken in Phase 4 yet** |
| T-148 | The project lead's acceptance of Phase 3 | the lead's decision of 2026-11-13, recorded in `PHASE3_REPORT.md` (Status and §1/§7/§8), `ROADMAP.md` (Phase 3 status) and `STATE.md` (§3.2, this row) | **Phase 3 accepted** — on the strength of the exit-criteria evidence of T-141…T-147. The acceptance keeps the **unmet criterion open** (`O-phase3-04`: every optimiser pass has its obligation and its catalogue entry, but **no measurement has been recorded**) and measures nothing; **Phase 4 is not opened by it** and opens only by explicit order of the project lead |
| T-200 | The workspace resolves and builds with P5-W6 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile**; `nova-vm` gains two additive public fields on `ExecutionReport` (`allocation_count`, `alloc_bytes`, both also in the canonical report bytes); `nova-conformance/tests/phase3_exit.rs` moved to the `nova.bench-result/1` envelope id |
| T-201 | `nova-bench` conforms | `cargo test --offline -p nova-bench` | **17 passed, 0 failed** — the four pass benchmarks run and produce distinct run ids; same inputs ⇒ same run id; byte-identical raw samples across executions under `LogicalClock`; the mandatory fields are present in the artefact; the paired comparison records both arms and warm-ups flagged; a synthetic divergence ⇒ `degraded`; an unrunnable spec ⇒ `failed`; the §8 artefact set is written and readable; the engine benchmarks stay `planned`; no `.nir` is written; no artefact is written by default |
| T-202 | `nova-vm` conformance after the additive counters | `cargo test --offline -p nova-vm` | **36 passed, 0 failed** (25 interpreter + 6 trace + 5 provenance) — unchanged test count; the canonical report bytes now carry `allocation_count` and `alloc_bytes` and remain deterministic |
| T-203 | `nova-tensor` unaffected | `cargo test --offline -p nova-tensor` | **73 passed, 0 failed** (50 tensor + 7 SSE2 + 4 AVX2 + 8 blocking + 4 threading) — P5-W6 does not touch the tensor engine's kernels |
| T-204 | The whole workspace passes with P5-W6 | `cargo test --offline` | **601 passed, 0 failed** across 18 crates (593 before P5-W6 − 9 replaced `nova-bench` tests + 17 new); 90 `test result: ok` lines; no test target failed |
| T-205 | The file census after P5-W6 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **280 = 280** = 57 Phase 0 + 119 Phase 1 + 26 Phase 2 + 28 Phase 3 + 27 Phase 4 (incl. `PHASE4_REPORT.md`) + 22 Phase 5 `nova-tensor` + 1 `nova-bench/src/schema.rs`; matches `DOCUMENT_MANIFEST.md` §7 and §27 |
| T-206 | Prohibited dependencies and artefacts after P5-W6 | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `find . -name "*.nir" | wc -l` | **0 matches**; **0** `.nir` files; no engine, kernel or GPU artefact; the artefact bytes carry no performance claim and no engine benchmark ran |
| T-207 | The harness artefact end-to-end example | scratch example (created, run, inspected, deleted) | `schema: nova.bench-result/1`; `status: ok`; `within_tolerance: true`; 14 raw samples, 4 flagged warm-ups, median/p95 per arm present; `git_revision` and `rustc`/`cargo` versions read from the live machine; **no claim, no engine, no `.nir`** |
| T-208 | The determinism of the run artefacts | `cargo test --offline -p nova-bench the_same_inputs_produce_the_same_run_id the_same_inputs_produce_byte_identical_raw_samples` | **2 passed** — same inputs + fresh `LogicalClock` ⇒ byte-identical run id and byte-identical `raw_samples` (warm-ups included) |
| T-209 | The schema id ruling | `grep -rn "nova.bench-result/1" crates/ --include=*.rs` · the `phase3_exit` artefact assertion | **9 occurrences across 4 files** (`nova-bench/src/schema.rs` defines it; `results.rs` writes it; `tests/harness.rs` asserts it; `nova-conformance/tests/phase3_exit.rs` expects it); `nova-types`/`nova-agent-interface` keep `nova.request.result/1` for the agent-facing request result; the two documents are distinct |
| T-210 | The workspace resolves and builds with P5-W7 | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** (the 2 pre-existing `nova-runtime` warnings unchanged); no code changed by P5-W7 |
| T-211 | Phase 5 delivered for review | this commit · `PHASE5_REPORT.md` · `ROADMAP.md` (Phase 5 status) · `STATE.md` (this row) · `DOCUMENT_MANIFEST.md` §28 | Phase 5 is **delivered for review, NOT accepted**; the report records the exit criteria honestly (R3 and B1–B3 **not met** in full); no measurement is published; Phase 6 does not open without the project lead's explicit order |
| T-212 | The file census after P5-W7 | `git ls-files | wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` | **281 = 281** = 280 (after P5-W6, T-205) + `PHASE5_REPORT.md`; matches `DOCUMENT_MANIFEST.md` §7, §8 and §28; `git status --short` clean after the commit |

| T-213 | The workspace resolves and builds with the Phase 5 repair | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile** (the 2 pre-existing `nova-runtime` warnings unchanged); `legacy-mode` feature declared in `crates/nova-tensor/Cargo.toml`; no new dependency |
| T-214 | `nova-tensor` conformance after the repair | `cargo test --offline -p nova-tensor` | **88 passed, 0 failed** — 55 lib (fusion is a single lanewise pass; autotune measures with `Instant`; GEMM/GEMV on the central pool; `gemm_explicit_pool_caps_the_job_count` pins the job cap) + 10 SSE2 + 9 AVX2 (incl. remainder tails) + 4 blocking + 4 threading + 5 HP-TINY + 1 unsafe-boundary |
| T-215 | The `legacy-mode` (HP-LEGACY) suite | `cargo test --offline -p nova-tensor --features legacy-mode` | **94 passed, 0 failed** — the default suite stays green with AVX2 reported unavailable; `legacy_simulation`: forced AVX2 refused with `NOVA6004`, auto tier capped at SSE2, agreement with Scalar held |
| T-216 | The HP-TINY suite, in-process and under cgroup v2 | `cargo test --offline -p nova-tensor --test hp_tiny` · `systemd-run --user --scope -p MemoryMax=2G -- cargo test --offline -p nova-tensor --test hp_tiny` | **5 passed, 0 failed** both times — single-worker GEMM/GEMV bitwise vs naive scalar; fused chain on a small buffer; Scalar determinism; both SIMD tiers agree with Scalar where available |
| T-217 | The whole workspace after the repair | `cargo test --offline` | **616 passed, 0 failed** across 18 crates (601 before the repair; the `nova-tensor` suite went 73 → 88); no test target failed |
| T-218 | The file census after the repair | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **285 = 285** = 281 (T-212) + 4 (the standalone tolerance file, `legacy_simulation.rs`, `hp_tiny.rs`, `unsafe_boundary.rs`); matches `DOCUMENT_MANIFEST.md` §7, §8, §29; `git status --short` clean after this commit |
| T-219 | No prohibited dependency and no `.nir` after the repair | `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` · `find . -name '*.nir' -not -path './target/*' \| wc -l` | **0 matches**; **0 `.nir` files**; `unsafe` exists only in `src/sse2.rs`/`src/avx2.rs` (enforced by `tests/unsafe_boundary.rs`); no engine, no kernel beyond the delivered tiers, no AVX-512 |
| T-220 | Phase 5 exit criteria recorded after the repair | `PHASE5_REPORT.md` §3, this commit | R1 **met at unit level** (proposed tolerance table), R2 **met at unit level** (HP-LEGACY simulated, HP-TINY under cgroup), R3 **partially met** (HP-MODERN/HP-ARM need hardware), B1 **not met** (activation/normalisation/attention absent — not in Phase 5 scope), B2 **not met** (no native engine), B3 **partially met** (tests green; no measurement recorded), B4 **met at unit level**; **Phase 5 delivered for review, NOT accepted; Phase 6 does not open** |

| T-160 | P4-W3 delivery (streaming weight arena + paged KV cache) | `git log --oneline --format="%h %s" -- grep P4-W3` · `PHASE4_REPORT.md` §3 | **Recorded** — `bbbec37`; suite totals recorded in PHASE4_REPORT.md §3 (10+10 tests), not re-run in this unit |
| T-161 | P4-W3 `weight_arena.rs`: magic/version/endianness checks before any byte is read; residual `NOVA8003`/`NOVA8004`/`NOVA8012`; residency charged not file size | as above | **Recorded** in PHASE4_REPORT.md §3 — CRC32C before any allocation on mismatch |
| T-162 | P4-W3 `kv_cache.rs`: token-sized pages, content-hash prefix sharing, copy-on-write, LRU eviction, budget-charged residency | as above | **Recorded** in PHASE4_REPORT.md §3 — 10 tests recorded, not re-run in this unit |
| T-163 | P4-W4 delivery (memory-pressure manager + degradation ladder) | `git log --oneline --format="%h %s" -- grep P4-W4` · `PHASE4_REPORT.md` §3 | **Recorded** — `cd14ea7`; `memory_pressure.rs`; every degradation step a `nova.events/1` `NOVA4014` warning; `NOVA4001`/`NOVA4021` when the ladder is exhausted; 7 tests recorded, not re-run in this unit |
| T-164 | P4-W4 HEAD census | `git ls-tree -r --name-only cd14ea7 \| wc -l` | **256 tracked** (literal, verified by this audit) |
| T-165 | P4-W5 delivery — `PHASE4_REPORT.md` added | `git log --oneline --format="%h %s" -- grep P4-W5` | **Recorded** — `464ecc7`; report Status line then: «Delivered for review — NOT accepted yet» |
| T-166 | P4-W5 `PHASE4_REPORT.md` census | `git ls-tree -r --name-only 464ecc7 \| wc -l` | **257 tracked** (literal, verified by this audit) |
| T-167 | Phase 3 acceptance finalization | `git log --oneline --format="%h %s" eea2d5b..add373e` | **Recorded** — taps the Phase 3 `PHASE3_REPORT.md` body to «Accepted»; no criterion was amended (criterion 2 not met, `O-phase3-04` open) |
| T-168 | Phase 3 acceptance: criterion 2 (measurement) **not met** | `PHASE3_REPORT.md` §3 criterion 2 | **Recorded** — obligation half proved by tests; measurement half does not exist; accepted by lead with the gap open |
| T-169 | Phase 4 acceptance — the record in git | `git show --stat --format= 73b377a` | **Recorded** — `73b377a` «record Phase 4 acceptance — Phase 4 accepted per project lead»; edits `PHASE4_REPORT.md` (intro line) and `ROADMAP.md` (Phase 4 status) only; **STATE.md was NOT edited by the commit** |
| T-170 | Phase 4 acceptance — `ROADMAP.md` | `git show 73b377a -- ROADMAP.md` | **Recorded** — Phase 4 status → «Accepted 2026-11-13 — see PHASE4_REPORT.md and STATE.md» |
| T-171 | Phase 4 acceptance — STATE.md never recorded it at the time | `git show --stat --format= 73b377a` | **Verified by this audit** — the commit's file list does not include `STATE.md`; STATE.md kept «delivered for review» until this unit |
| T-172 | Phase 4 acceptance — `PHASE4_REPORT.md` was internally contradictory | `git show 464ecc7:PHASE4_REPORT.md` intro vs §8 | **Verified by this audit** — intro said «accepted by this report», §8 said «not complete … delivered for review» |
| T-173 | Phase 4 acceptance — unify the report to a single status (this unit, W1) | this commit · `PHASE4_REPORT.md` | Status → «Accepted — project lead, 2026-11-13»; every §body section carries the acceptance; §9 gains the literal `ls-tree` census (`464ecc7`=257, `73b377a`=257) |
| T-174 | Phase 4 acceptance — census corrected to records | `PHASE4_REPORT.md` §9 · `git ls-tree -r --name-only <commit>` | **257 at delivery (`464ecc7`) and at acceptance (`73b377a`)** — the «256» carried by v1.0 was the pre-report tree (P4-W4) |
| T-175 | Phase 4 acceptance — ROADMAP.md left unchanged (already «Accepted») | `git diff` scope of this unit | Phase 4 cell already said «Accepted 2026-11-13» — untouched; the ledger now agrees with it |
| T-176 | Phase 4 acceptance — STATE.md header/table/§3/ledger | this unit · `STATE.md` lines 4–6, §1.2.1, §3.3, this row | Header names the acceptance; §1.2.1 Phase 4 row is «Accepted 2026-11-13»; next-step wording: «Phase 5 in progress — Phase 4 accepted؛ Phase 5 غير مقبولة» |
| T-177 | Phase 4 acceptance — Phase 5 evidence of explicit opening | `git log --oneline --reverse --format="%h %s" -- grep P5-W1` | **Recorded** — `884a612` «docs+code: implement P5-W1 — Nova Tensor foundation»; the order was the lead's, after the acceptance; no Phase 5 work precedes it |
| T-178 | Phase 4 acceptance — open decisions carried, never closed | `STATE.md` §4 `O-phase4-01`, `O-phase4-02`, `O-phase3-04`, `O-phase2-04` | **Recorded** — `O-phase4-01` deferred; `O-phase4-02` awaiting ratification; `O-phase3-04` open; none closed by the acceptance |
| T-179 | Phase 4 acceptance — State ledger row for acceptance T-rows | this commit | **Commit `73b377a` + `PHASE4_REPORT.md` v1.1 cite the same record — no figure, no benchmark, no measurement anywhere in the acceptance** |
| T-180 | Phase 4 acceptance — `O-phase5-04` closed by this unit | `STATE.md` §4, this commit | The contradiction mapping recorded in P5-W7 is resolved by this unit; the inconsistency class is closed |
| T-181 | Phase 4 acceptance — anchor: the commit that opened Phase 5 | `git log --oneline --reverse` | **Recorded** — Phase 5 opened 2026-11-13 by explicit lead order; acceptance precedes it in the history |
| T-182 | Phase 4 acceptance — acceptance preserved in git (not created) | `git show --stat --format= 73b377a` | **Recorded** — the acceptance already existed in git; this unit aligns the documents to it; no new acceptance is invented |
| T-183 | Phase 4 acceptance — `ROADMAP.md` | as above | **Unchanged** — «Accepted 2026-11-13 — see PHASE4_REPORT.md and STATE.md» |
| T-184 | Phase 4 acceptance — `PHASE4_REPORT.md` Status line | this commit · `PHASE4_REPORT.md` line 5 | «Accepted — project lead, 2026-11-13» |
| T-185 | Phase 4 acceptance — census consistency across the acceptance | `git ls-tree -r --name-only 464ecc7` · `… 73b377a` | **257 = 257** — delivery commit and acceptance commit agree |
| T-186 | Phase 4 acceptance — ledger closes the P4 chain | this unit · `STATE.md` §1.2.1 | Phase 4 row is «Accepted 2026-11-13» with this row’s evidence column |
| T-187 | P5-W1 — Nova Tensor foundation | this unit · `git show --stat --format= 884a612` | **Recorded** — `884a612`; 8 added files; 24 tests recorded passing in `PHASE5_REPORT.md` §1 |
| T-188 | P5-W2 — SSE2 kernels and dispatch | this unit · `git show --stat --format= 70c63bd` | **Recorded** — `70c63bd`; real `_mm_add_ps`-class intrinsics after the repair pass (`0f02d52`) |
| T-189 | P5-W3 — AVX2 kernels and dispatch | this unit · `git show --stat --format= fd5bbe3` | **Recorded** — `fd5bbe3`; three-tier `AVX2 → SSE2 → Scalar`; legacy-mode gates AVX2 for the HP-LEGACY simulation |
| T-190 | P5-W4 — Tensor threading & blocking | this unit · `git show --stat --format= 6344538` | **Recorded** — `6344538`; pool with `parallel_for` over output tiles; GEMM 64×64/K-256; `ReduceOrder::{Deterministic, Fast}`; 8 tests recorded |
| T-191 | P5-W5 — Tensor optimization stack | this unit · `git show --stat --format= 897639c` | **Recorded** — `897639c`; fusion (single lanewise pass since the repair), adaptive intelligence, measured autotune (median of Instant-based samples), quant calibration with `NOVA8023` refusal |
| T-192 | P5-W5 — the census discrepancy and its correction | this unit · `DOCUMENT_MANIFEST.md` §26 (note) · `git ls-tree` | **Recorded** — `O-phase5-01` filed; 22 files actual vs 27 claimed; manifest §26 lists 4 phantom test files; corrected |
| T-193 | P5-W6 — Benchmark harness & `nova.bench-result/1` | this unit · `git show --stat --format= 0dd4e58` | **Recorded** — `0dd4e58`; `src/schema.rs` the single `nova.bench-result/1` definition; paired comparison via `nova-vm`; deterministic FNV-1a-64 ids; warm-ups flagged; local artefacts only |
| T-194 | P5-W6 — `O-phase3-03` closed by the P5-W6 order | this unit · `STATE.md` §4 `O-phase3-03` | **Recorded** — the schema id ruling: `nova.bench-result/1`; the agent-facing envelope keeps `nova.request.result/1` |
| T-195 | P5-W7 — Phase 5 delivered for review | this unit · `git show --stat --format= 494f37a` | **Recorded** — `494f37a`; `PHASE5_REPORT.md` v1.0 |
| T-196 | Phase 5 — repair pass (v1.1) | this unit · `git show --stat --format= 0f02d52` | **Recorded** — `0f02d52`; real intrinsics; lanewise fusion; measured autotune; pool-based blocking; `legacy-mode`; `hp_tiny` (5 passed incl. cgroup v2 2 GiB scope) |
| T-197 | repair pass — HP-TINY under cgroup v2, literal | `systemd-run --user --scope -p MemoryMax=2G -- cargo test --offline -p nova-tensor --test hp_tiny` | **5 passed** (literal, 2026-11-13) |
| T-198 | repair pass — `legacy-mode` (HP-LEGACY simulation) | `cargo test --offline -p nova-tensor --features legacy-mode` | **94 passed** (literal, 2026-11-13) |
| T-199 | repair pass — the standalone tolerance file added then deleted by W1 | this unit · `git status --short` (deletion `c1d8a05`) | **Recorded** — created in `0f02d52`; deleted by this unit as the mandate required; superseded by `TENSOR_ENGINE_SPEC.md` §7; no tolerances exist anywhere except §7 |

| T-221 | W1 — the tolerance source is `TENSOR_ENGINE_SPEC.md` §7, nothing else | `grep -rn "1e-5\|1e-6" crates/nova-tensor --include=*.rs` · deletion commit `c1d8a05` | **All `crates/nova-tensor` tolerance literals are `1e-6`; the standalone tolerance file was deleted; code citations point at `TENSOR_ENGINE_SPEC.md` §7; the spec file is unchanged by this unit (`git diff -- TENSOR_ENGINE_SPEC.md` is empty)** |
| T-222 | W1 — OP-DCE treats unknown/unparseable ops as non-pure | `cargo test --offline -p nova-ir --test optimize` | **11 passed, 0 failed** — including the two new tests: `an_unknown_opcode_is_never_pure_and_never_removed_by_dce` (`mv.bogus` survives OP-DCE) and `an_op_whose_effect_string_is_unknown_is_not_pure`; `is_pure` has no `unwrap_or(Effect::Pure)` anywhere on the decision path |
| T-223 | W1 — Phase 4 ledger unified to «Accepted» | this commit · `PHASE4_REPORT.md` Status line · `STATE.md` line 4, §1.2.1, §3.3 · `git show --stat --format= 73b377a` | Status is «Accepted — project lead, 2026-11-13» in header/intro/§1/§2/§4/§5/§7/§8/§9; `ROADMAP.md` already said «Accepted 2026-11-13» and was left unchanged; `STATE.md` header carries «Phase 4 — Runtime and Memory Engine — accepted (2026-11-13)»; §1.2.1 row is «Accepted 2026-11-13»; next-step wording is «Phase 5 in progress — Phase 4 accepted؛ Phase 5 غير مقبولة»; the acceptance already existed in git (`73b377a`) — this unit only aligns the documents to it |
| T-224 | W1 — PHASE4_REPORT census correction | `PHASE4_REPORT.md` §9 · `git ls-tree -r --name-only <commit>` | **257 tracked at `464ecc7` (delivery) and at `73b377a` (acceptance)**; v1.0 said 256 (the pre-report tree); §9 now carries both figures |
| T-225 | W1 — `DOCUMENT_MANIFEST.md` synced | `DOCUMENT_MANIFEST.md` §7, §8, §27, §29, §30 | Code block says **284**; «expect 284»; §29 row annotated as superseded; new §30 records this unit (1 file deleted, 14 edited) |
| T-226 | W1 — the workspace at this commit | `cargo test --offline` | **619 passed, 0 failed** across 18 crates (616 before this unit; +2 DCE-strictness tests, +1 fusion-vs-unfused spec-margin cross-check) |
| T-227 | W2 — the `nova-core` crate builds | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline` | **metadata OK**; build **Finished `dev` profile**; `nova-core` is a workspace member with **zero dependencies** (`std` only) |
| T-228 | W2 — `nova-core` conformance | `cargo test --offline -p nova-core` | **9 passed, 0 failed** — `no_unsafe_in_nova_core`, `no_external_dependency_in_nova_core`, `no_business_logic_vocabulary_in_nova_core`, **`the_boundary_holds_across_the_workspace`** (all other crates' `src/` clean of `std::fs::`, `std::fs::File`, `std::process::Command`, `/proc/`, `/sys/`), plus live procfs/sysfs/cmd/fs round-trips |
| T-229 | W2 — the workspace boundary scan | `cargo test --offline -p nova-core --test boundary the_boundary_holds_across_the_workspace` | **1 passed, 0 failed** — every crate outside `nova-core` names no direct OS interface; comments stripped before the scan |
| T-230 | W2 — `nova-capabilities` still detects honestly through `nova-core` | `cargo test --offline -p nova-capabilities` | **33 passed, 0 failed** — HP-SKY gating, feature detection, cache parsing, memory detection unchanged in behaviour; reads go through `nova_core::procfs`/`nova_core::sysfs` |
| T-231 | W2 — `nova-runtime` unchanged in behaviour | `cargo test --offline -p nova-runtime` | **71 passed, 0 failed** — memory pressure `MemAvailable` via `nova_core::procfs::meminfo_field_kb`; the weight arena opens/reads via `nova_core::fs::File` |
| T-232 | W2 — `nova-bench` artefact writing | `cargo test --offline -p nova-bench` | **17 passed, 0 failed** — artefacts (`result.json`, `summary.md`, `env.json`, `command.txt`, `stdout.log`) written through `nova_core::fs::{create_dir_all, write}`; toolchain capture through `nova_core::cmd::output` |
| T-233 | W2 — the whole workspace | `cargo test --offline` | **628 passed, 0 failed** across 19 crates (619 before W2 + 9 new); 96 `test result: ok` lines |
| T-234 | W2 — the census after W2 | `git ls-files \| wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' \| wc -l` | **291 = 291** = 284 (T-226) + 7 (`crates/nova-core/**`); matches `DOCUMENT_MANIFEST.md` §7, §8, §31; `git status --short` clean after this commit |
| T-235 | W2 — no engine, no kernel, no phase opened | `git show --stat --format= <this commit>` | **7 files added, 13 files edited, 0 deleted** — `nova-core` contains no business logic, no HP-SKY classification, no degradation ladder; every other crate only had its OS access relocated to the boundary (tests/integration and `Cargo.lock` count as edited files) |

| T-236 | W2 boundary completion — the scan is proven, not asserted | `crates/nova-core/tests/boundary.rs::the_boundary_holds_across_the_workspace` with a scratch violator | **The test fails with exactly 1 violation naming `crates/tmp-boundary-demo/src/lib.rs: contains `std::env::var(`**; the scratch crate was deleted in the same unit; no scratch artefact is tracked |
| T-237 | W2 boundary completion — env-var reads relocated | `grep -rn "std::env::var(\|std::env::var_os(" crates/*/src/` | **0 hits** outside `nova-core`; `nova-core::env::var` is the only reader (`nova-bench` toolchain/git-revision capture, `nova-vm` provenance opt-in) |
| T-238 | W2 boundary completion — the workspace | `cargo test --offline` | **630 passed, 0 failed** across 19 crates (628 at `4486196` + 2 new `env::tests`) |
| T-239 | W2 boundary completion — the census | `git ls-files | wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` | **292 = 292** = 291 (T-234) + `crates/nova-core/src/env.rs`; matches `DOCUMENT_MANIFEST.md` §7, §8, §32; `git status --short` clean after this commit |
| T-240 | W3 — Executor trait extended with the validated document | `grep -n "fn execute" crates/nova-agent-interface/src/executor.rs` | **Done** — `fn execute(&self, plan: &IrPlan, document: &nova_canonical::Value) -> ResultDocument;` — production stub executor and all conformance suites migrated to the two-argument call |
| T-241 | W3 — nova-vm-executor crate created | `cargo metadata --no-deps --format-version 1 > /dev/null && echo OK` · `cargo build --offline -p nova-vm-executor` | **Done** — `nova-vm-executor` (path deps: nova-agent-interface, nova-canonical, nova-errors, nova-ir, nova-request, nova-validate, nova-vm) — `NovaVmExecutor`; no external crate, no unsafe, no libc |
| T-242 | W3 — the builder can lower constant payloads submitted in documents | `cargo test --offline -p nova-ir` | **11 passed, 0 failed** — `const.tensor` nodes carrying `attrs.values` (a JSON array of literals) lower with an `f32` little-endian payload; everything else is unread as before; a literal fixture as published in `STRUCTURED_REQUEST_SCHEMA.md` §4.2 works end to end |
| T-243 | W3 — the spine executes end to end with no stub | `cargo test --offline -p nova-conformance --test spine_vertical` | **5 passed, 0 failed** — discovery → open_session → submit → status → `result(ok: true)`; artifacts carry `plan` (real op list) and `results` (`result_0` = rank-0 f32 tensor, data `[3.388212203979492]` — the interpreter's own output for seed 7); determinism: two fresh instances byte-identical documents |
| T-244 | W3 — the spine refuses honestly where it must | as above (same suite) | **Done as tests** — missing `fs` grant ⇒ admission refusal `NOVA3002` before execution; no executor installed ⇒ `NOVA7003`; `describe_model` intent ⇒ honest `ok: false` + `NOVA7003` diagnostics artifact (no fabricated execution, no engine claimed) |
| T-245 | W3 — the whole workspace | `cargo test --offline` | **635 passed, 0 failed** across 20 crates (630 at W2 completion + 5 spine tests) |
| T-246 | W3 — census and boundaries | `git ls-files | wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` · `grep -rn -E 'llama_cpp\|torch\|tensorflow\|llvm\|inkwell' crates/` | **295 = 295** = 292 (W2) + 3 (`crates/nova-vm-executor/{Cargo.toml, src/lib.rs}`, `crates/nova-conformance/tests/spine_vertical.rs`); **0** prohibited matches; no engine, no kernel, no `.nir` on disk, no measurement claimed |
| T-247 | W4 — `PHASE5_REPORT.md` v1.2 (rename of the header `Version`/`Status`/`Commit` line and §2 what-changed table, rewritten §3 evidence, §4 repair-chain, §5 evidence-by-unit, §6 files, §7 what Phase 5 did not establish, §8 open issues, §9 the lead's rule of engagement, §10 explicit statement, §11 what is not included) | this unit · `PHASE5_REPORT.md` | v1.2 supersedes v1.1 in full; the report delivers Phase 5 for review; no acceptance is granted; no measurement is published; Phase 6 does not open |
| T-248 | W4 — `STATE.md` + `ROADMAP.md` + `DOCUMENT_MANIFEST.md` ledger sync | this unit · the three files | `STATE.md` header states «delivered for review — NOT accepted yet» and the lead-review next step; §3.3 title matches; Phase 4 acceptance consistent; `ROADMAP.md` Phase 5 cell gains the v1.2 line and keeps «Delivered for review — NOT accepted yet»; `DOCUMENT_MANIFEST.md` gains §34 (this unit: the four document files); census stays 295 — no file added, none removed |
| T-249 | R1 — the `act.*` family implemented | `cargo test --offline -p nova-tensor --test act_kernels` | **10 passed, 0 failed** — every op matches the scalar reference within the §7 bound (`1e-6`; `softmax` at the spec's `1e-5`); `Relu` is served by real SSE2/AVX2 intrinsics via `dispatch_arith`; transcendental ops refused under `ForceSse2`/`ForceAvx2` with `NOVA6004`; empty slice → empty result; stability at `1e30`; determinism |
| T-250 | R1 — the `norm.*` family implemented | `cargo test --offline -p nova-tensor --test norm_kernels` | **8 passed, 0 failed** — `rms_norm`/`layer_norm` match the scalar reference within `1e-5`; all three tiers produce identical tier-stage bits; `norm.batch` not implemented (out of Phase 5 scope); shape/ε guards refuse with `NOVA2005`/`NOVA2002` |
| T-251 | R1 — the shared scalar path and tiering, stated exactly | `cargo test --offline -p nova-tensor --test act_kernels transcendental_ops_refuse_forced_avx2_with_nova6004` | **1 passed** — no SIMD implementation exists for transcendentals in this crate; refusing beats mislabelling; `Relu` computes via the intrinsic `arith.max` tiers |
| T-252 | R1 — `dispatch` extended | `crates/nova-tensor/src/dispatch.rs` | **`dispatch_act`, `dispatch_rms_norm`, `dispatch_layer_norm`** added: `Relu` through intrinsic `arith.max`; row statistics (mean of squares, mean, population variance) one scalar loop shared by all tiers; elementwise stage tiered via `dispatch_arith` (real SSE2/AVX2 mul/div/add/sub) |
| T-253 | R1 — the whole workspace | `cargo test --offline` | **664 passed, 0 failed** across 20 crates (635 before this unit; +29: 11 in-module unit tests, 10 act_kernels, 8 norm_kernels) |
| T-254 | R1 — census | `git ls-files | wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` | **299 = 299** = 295 (W4) + 4 (`act_kernels.rs`, `norm_kernels.rs`, `tests/act_kernels.rs`, `tests/norm_kernels.rs`) |
| T-255 | R1 — no engines, no spec/ADR/tolerance changed | `grep -rn -E 'llama_cpp|torch|tensorflow|llvm|inkwell' crates/` · `git diff --stat` scope | **0 matches**; no spec, no ADR, no tolerance value was touched; `norm.batch` deliberately absent |
| T-256 | R2 — nova-vm delegates f32 arith/reduce to nova-tensor | `crates/nova-vm/Cargo.toml` · `crates/nova-vm/src/ops.rs` (`f32_binary_via_tensor`, `elementwise_unary`, `reduce_all`) · `git diff --stat` | `nova-vm` depends on `nova-tensor` (path); f32 lanes of `arith.add/sub/mul/div/neg/abs/min/max` route to `dispatch_arith` and `reduce.sum`/`reduce.mean` route the summation to `dispatch_reduce` (`Policy::Auto`) on identical shapes; broadcast/integer/non-f32 lanes keep the internal path; `arith.div` keeps `NOVA7011`, `finish_float` preserved |
| T-257 | R2 — semantics unchanged; pre-change equivalence proven | `crates/nova-vm/tests/tensor_delegation.rs` (6 tests) · `crates/nova-conformance/tests/spine_tensor.rs` (5 tests) · `cargo test --offline` | **bitwise** equality vs direct `dispatch_arith`/`dispatch_reduce` for `add/sub/mul/div/min/max/neg/abs` and integer-valued reduce fixtures; `NOVA7011` zero-divisor guard proven; broadcast and integer fallbacks proven unchanged; spine `result_0` equals `dispatch_reduce(dispatch_arith(…))` bitwise; seed 7 pinned output unchanged; `host_tier()` is AVX2/SSE2 on this host |
| T-258 | R2 — one local measurement recorded (Part B) | `bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/result.json` (gitignored, untracked) · `NOVA_BENCH_WRITE=1` run with `HarnessOptions::repository` | run id `run-31a3960b53e86566` · status `ok` · `git_revision` `0226e7a764f47fcc3025754ae13669f59e09da99` (R1 HEAD; the working tree of this unit was built into the binary) · command line `nova bench --profile HP-SKY --group compiler --case BM-COMP-PASS-OP-CONST --repeat 5 --warmup 2` · 14 raw samples (5 per arm + 4 warm-ups, flagged) · `within_tolerance=true` · **this is a local observation of the host, not a published benchmark claim**; `O-phase3-04` is partially closed (the local half only); the published-result half remains open |
| T-259 | R2 — the artefact is not committed and no claim is made | `git status --short` · `git ls-files bench/results` · `ls bench/results/*/HP-SKY/*/result.json` | `bench/results/` is gitignored; artefacts are not tracked; nothing about speed, throughput or latency is claimed anywhere; the scratch example used to run the case was deleted before delivery |
| T-260 | R2 — the workspace is green | `cargo test --offline` · `cargo test --offline -p nova-vm` · `cargo test --offline -p nova-conformance` | **675 passed, 0 failed** across 20 crates (664 at R1 entry; +6 in `tensor_delegation`, +5 in `spine_tensor`); nova-vm **42**, nova-conformance **45** (spine_vertical 5 + spine_tensor 5) |
| T-261 | R2 — census | `git ls-files | wc -l` · `find . -type f -not -path './.git/*' -not -path './target/*' | wc -l` | **301 tracked** = 299 (R1) + 2 (`crates/nova-vm/tests/tensor_delegation.rs`, `crates/nova-conformance/tests/spine_tensor.rs`); `find` reports **306** — the 5 extra files are this unit's gitignored local measurement artefacts (`bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-CONST/`), intentionally untracked |
| T-262 | R2 — PHASE5_REPORT.md v1.3 and the ledgers | `PHASE5_REPORT.md` (v1.3, Date 2026-11-14) · `STATE.md` (this section) · `DOCUMENT_MANIFEST.md` §36 · `ROADMAP.md` (Phase 5 cell) | report records W1…W4, R1, R2; what delegated to nova-tensor; the one local measurement with the caveat; what is still absent (attention, RoPE, `norm.batch`; HP-MODERN/ARM; no native engine); B1/B2/B3 rows updated; next step verbatim = «Review PHASE5_REPORT.md and accept or reject Phase 5»; **Phase 5 is not accepted; Phase 6 does not open** |
| T-263 | R3 — `act.swiglu` implemented | `crates/nova-tensor/src/act_kernels.rs` (`act_swiglu`, `SwigluError`) · `dispatch.rs::dispatch_swiglu` · `cargo test --offline -p nova-tensor --test act_kernels` | **gate · silu(x)** per spec §5 (gate/up share shape); `NOVA2005` on length mismatch; `NOVA6004` under `ForceSse2`/`ForceAvx2`; empty pair → empty result; deterministic; §7 elementwise class (`1e-6`) |
| T-264 | R3 — `rope.apply` / `rope.rotate_half` implemented | `crates/nova-tensor/src/rope_kernels.rs` · `dispatch.rs::dispatch_rope_apply/dispatch_rope_rotate_half` · `cargo test --offline -p nova-tensor --test rope_kernels` | `rope.rotate_half` — exact `cat(-x[n/2:], x[:n/2])` permutation-negation, bitwise; `rope.apply` — per-pair rotation from an `angles` tensor (`x'[2i]=x·cosθ−y·sinθ`), `cos(0)`/`sin(0)` fixture is bitwise identity, §7 `rope.apply` class (`1e-6`); `NOVA6004` under forced SIMD; empty ⇒ empty; `NOVA2005` on odd length / angles ≠ n/2 |
| T-265 | R3 — `attn.*` family implemented | `crates/nova-tensor/src/attn_kernels.rs` · `dispatch.rs::dispatch_causal_mask/dispatch_scaled_dot_product/dispatch_grouped_attention` · `cargo test --offline -p nova-tensor --test attn_kernels` | `attn.causal_mask` — `0.0` on/below diagonal, `-inf` beyond; `attn.scaled_dot_product` — single-head causal, max-shifted softmax (stable at `1e18` magnitudes), matches the scalar reference and direct dispatch; `attn.grouped` — GQA/MQA via K/V head-group repetition (`n_kv_heads == 1` ⇒ MQA; per-head concatenation verified bitwise); all `NOVA6004` under forced SIMD; `NOVA2005` on bad shapes; `seq == 0` ⇒ empty out; attention has **no §7 tolerance row** — stages bounded by the `act.softmax` class (`1e-5`), the table untouched |
| T-266 | R3 — the R1/R2 legacy-mode tests are tier-aware | `crates/nova-tensor/tests/{act_kernels.rs, norm_kernels.rs}` | Forced-AVX2 assertions gated on `avx2_available()`; a forced request on a `legacy-mode` host is refused `NOVA6004` — and the tests now assert exactly that |
| T-267 | R3-B — all four active passes measured on HP-SKY | `bench/results/2026-11-13/HP-SKY/BM-COMP-PASS-OP-{CONST,DCE,CSE,SHAPE-SPEC}/result.json` (gitignored, untracked) · `NOVA_BENCH_WRITE=1` · `HarnessOptions::repository` | run ids — CONST **`run-fd5e7e0d464ebac1`** · DCE **`run-02f2d311cc48d1c2`** · CSE **`run-577de86ddd772a33`** · SHAPE-SPEC **`run-b971c7b57e60964b`** · every run `status: ok`, `git_revision` `183a01b2556d5cb56980b3523a46b78e716d56a0` (R2 HEAD; the working tree of this unit was built into the binaries), 5+5 samples with 4 flagged warm-ups each, `within_tolerance=true`, **local observations of the host, not published benchmark claims** |
| T-268 | R3-B — no artefact is committed and no claim is made | `git ls-files bench/results` → empty · `git status --short` clean after commit · `find` − `git ls-files` = 20 artefact files (4 cases × 5) | artefacts stay untracked; the scratch runner used for the four measurements was deleted before delivery; no performance figure appears anywhere |
| T-269 | R3 — the workspace is green | `cargo test --offline` · `cargo test --offline -p nova-tensor` · `cargo test --offline -p nova-tensor --features legacy-mode` | **710 passed, 0 failed** (675 at R2 + 35); `nova-tensor` **153 passed** (lib 80); `legacy-mode` **159 passed** |
| T-270 | R3 — PHASE5_REPORT.md v1.4 and the ledgers | `PHASE5_REPORT.md` (v1.4, Date 2026-11-14) · `STATE.md` (header, §1.2.1, §3.3, T-263…T-270) · `ROADMAP.md` (Phase 5 cell, HP-ARM pin) · `DOCUMENT_MANIFEST.md` §37 · census | B1 **Met** (full catalogue exists), B2 **Met at unit level** (nova-vm → nova-tensor bridge proven bitwise), B3 **Met, locally only** (4 passes measured once each; nothing published), R3 **Partial** (HP-SKY local, HP-LEGACY simulated, HP-TINY cgroup; **HP-MODERN/HP-ARM untested**); `norm.batch` absent; next step verbatim = «Review PHASE5_REPORT.md; Phase 6 does not open»; **Phase 5 is not accepted; Phase 6 does not open** |
| T-271 | R4 — `norm.batch` implemented | `crates/nova-tensor/src/norm_kernels.rs` (`batch_norm`, `NormError::BadEps` reuse) · `dispatch.rs::dispatch_batch_norm` · `cargo test --offline -p nova-tensor --test norm_kernels` | population variance **per feature column across the batch** (`/ batch`), γ/β broadcast, no running-statistics state; `NOVA2005` zero batch/cols; `NOVA2002` non-positive/NaN ε; elementwise stage tiered via `dispatch_arith`; §7 `norm.*` class (`1e-5`) |
| T-272 | R4 — `modern-mode` (HP-MODERN detection simulation) | `crates/nova-tensor/Cargo.toml` (`[features] modern-mode`) · `src/simd.rs` (`avx512f_available()`) · `src/lib.rs` (`compile_error!` gate) · `src/dispatch.rs` (`Tier::Avx512f` served by the AVX2 kernels; `Policy::ForceAvx512f`) · `tests/modern_simulation.rs` · `nova-bench/src/runner.rs` | `host_tier()` prefers `Avx512f`; `Policy::Auto` selects it (served by the AVX2 kernels — **no AVX-512 instruction exists in this crate**); forced AVX-512F refused `NOVA6004` when not claimed; `legacy-mode` untouched (**168 passed**); `modern-mode` **165 passed**; the two features together are **rejected at compile time** (`compile_error!`) |
| T-273 | R4 — `HP-ARM` declared unavailable; `HP-MODERN` documented as a simulation | `ROADMAP.md` (Phase 5 cell) · `PHASE5_REPORT.md` v1.5 | «HP-ARM is declared unavailable in this phase — AArch64 is a later target and unsupported on this host (ADR-0027)»; «HP-MODERN is simulated via `--features modern-mode`; physical hardware remains untested» — both lines verbatim in v1.5 §10 |
| T-274 | R4 — docs synced (`v1.5`) and the workspace is green | `PHASE5_REPORT.md` v1.5 · `STATE.md` (this section, `O-phase5-05`/`O-phase5-06` added; `O-phase3-04` reworded: **local measurement closed; published undecided**) · `ROADMAP.md` · `DOCUMENT_MANIFEST.md` §38 · `cargo test --offline` | **719 passed, 0 failed**; `nova-tensor` **162**; `legacy-mode` **168**; `modern-mode` **165**; census **306** tracked (`find` **326** — incl. 20 gitignored artefacts); next step verbatim = «Review PHASE5_REPORT.md; Phase 6 does not open»; **Phase 5 is not accepted; Phase 6 does not open** |
| T-275 | R5 — §7 complete; the final verification meal run; 720 passed confirmed | `TENSOR_ENGINE_SPEC.md` §7 (3 rows added) · `crates/nova-ir/src/optimize/cse.rs` (strict `is_pure`) · `crates/nova-ir/tests/optimize.rs` (pinning test) · `cargo test --offline` · `cargo test --offline --features legacy-mode` · `--features modern-mode` · `legacy-mode,modern-mode` | §7 now carries `attn.*` (`1e-5`/`1e-6`) and `act.swiglu` (`1e-6`/`1e-7`); rope.apply and norm.batch rows already existed; **no existing row changed**. Meal: 720 passed; boundary 9 passed; 0 `.nir`; 0 prohibited matches; **one defect found & fixed** (`unwrap_or(Effect::Pure)` — pinned by a test); `legacy-mode,modern-mode` rejected at compile time; bench `cargo run -- --help` cannot run (library-only crate) — nothing overwritten |
| T-276 | R6-A — crate inventory | `cargo build --offline` · `cargo test --offline -p <crate>` (all 21 crates) · `cargo metadata` | all 21 build; **0 warnings** (from 4 — all fixed, zero behavior change); every crate's tests pass; per-crate table in `PHASE5_REPORT.md` §13 |
| T-277 | R6-B — the 21 mandatory checks | each command verbatim · outputs in `PHASE5_REPORT.md` §13 | **747 passed**; boundary 9; optimize 12; unsafe scan sse2/avx2 only; `grep 'libc' crates/*/Cargo.toml` 0 (after one docstring reword) |
| T-278 | R6-C — the spec↔implementation matrix | table in `PHASE5_REPORT.md` §13C | **every §5 op dispositioned**; missing→implemented: `reduce.max`/`reduce.min`, `matmul.bmm`, `quant.quantize`/`quant.dequantize`; missing, lead decision: `reduce.argmax`/`reduce.argmin` (tie-break unspecified — not invented); out of order's scope: embed/gather/scatter/cast/rand/mem/model/ctl/io |
| T-279 | R6-E — one real defect found and fixed | `crates/nova-tensor/src/fusion.rs` (`dispatch_arith_tier`) | the fusion verification record silently mapped a refused forced-tier request to `Tier::Scalar`; now propagates the refusal (`NOVA6004`); pinned by `verification_tier_propagates_the_dispatchers_outcome_not_a_silent_scalar` |
| T-280 | R6-D — warnings, docstring, and ledger sync | `crates/nova-runtime/{src/kv_cache.rs, src/weight_arena.rs}` · `crates/nova-tensor/src/tensor.rs` · `crates/nova-core/Cargo.toml` · `PHASE5_REPORT.md` v1.7 · `STATE.md` · `ROADMAP.md` · `DOCUMENT_MANIFEST.md` §40 | workspace **0 warnings**; no public API or behavior change; ledgers v1.7 |
| T-281 | R6 — census and status | `git ls-files | wc -l` · `find` · `git status --short` · `git stash list` | **311 tracked** (306 + 5 new files); `find` **331** (20 gitignored artefacts); `stash@{0}`/`stash@{1}` untouched; nothing committed from `bench/results/` |
| T-282 | R7 — `reduce.argmax`/`reduce.argmin` in nova-tensor | `crates/nova-tensor/src/dispatch.rs` (`dispatch_reduce_argmax`, `dispatch_reduce_argmin`) · `crates/nova-tensor/tests/reduce_arg.rs` (11 tests) · `crates/nova-tensor/src/lib.rs` | first-max / first-min (lead ruling 2026-11-14); strict `>`/`<` fold; NaN → incumbent beats; all-NaN → 0; empty ⇒ `NOVA7011` (verbatim registered text); no SIMD — forced `ForceSse2/Avx2/Avx512f` ⇒ `NOVA6004` |
| T-283 | R7 — `nova-vm` f32 arg lanes delegate bitwise | `crates/nova-vm/src/ops.rs` (`reduce_arg`) · `crates/nova-vm/tests/interpreter.rs` (8 new tests) | f32 lanes route to `dispatch_reduce_argmax/argmin` with `Policy::Auto` (refusal propagates with the op's path — never a silent Scalar); i32 lanes remain in the reference interpreter (documented — no integer lane in `nova-tensor`); `cargo test -p nova-vm` → **50 passed**; conformance spine/tensors/determinism → 15 passed |
| T-284 | R7 — §7 one exact row + one note; docs synced | `TENSOR_ENGINE_SPEC.md` (`reduce.argmax/argmin` row, exact) · `PHASE5_REPORT.md` v1.8 · `STATE.md` (this section) · `ROADMAP.md` · `DOCUMENT_MANIFEST.md` §41 | §7 diff = exactly 2 additions; **no existing value changed**; next step verbatim = «Review PHASE5_REPORT.md v1.8 and accept or reject Phase 5»; **Phase 5 not accepted; Phase 6 does not open** |
| T-285 | R7.1 — report header bumped to v1.8 (documentation-only) | `PHASE5_REPORT.md` · `STATE.md` · `DOCUMENT_MANIFEST.md` §41 note | Version/Commit/intro now v1.8 ending in R7 (catalogue closure); B2 42→50; build & nova-vm verification blocks 42→50 and warnings→0; **§12/§13 untouched** (record 747/42 at their own time); no code, no §7, no ADR change; **Phase 5 not accepted; Phase 6 not opened** |
| T-286 | R8 — **Phase 5 accepted with recorded conditions** (project lead, 2026-11-14) | `PHASE5_REPORT.md` §15 (new) · `STATE.md` · `ROADMAP.md` · `DOCUMENT_MANIFEST.md` §42 | **Decision (verbatim):** «Phase 5 accepted with recorded conditions — project lead, 2026-11-14». **Conditions (verbatim):** (1) §7 تبقى proposed — هذا القبول لا يُصادِق عليها (O-phase5-06 / O-03 مفتوحتان)؛ (2) B2 Met at unit level فقط — لا يوجد محرك أصلي (nova-vm ↔ nova-tensor bitwise فقط)؛ (3) B3 Met locally only — O-phase3-04 (النصف المنشور) يبقى مفتوحًا؛ القياسات المحلية ليست claims منشورة؛ (4) B4 Partially met — الاختيار عبر Hardware Profile؛ لا مسار autotuned إنتاجي؛ (5) R3 Partially met — HP-SKY رصد محلي؛ HP-LEGACY/HP-MODERN محاكاة (لا عتاد فعلي)؛ HP-TINY عبر cgroup v2؛ HP-ARM مؤجلة لPhase 10 (ADR-0027)؛ (6) Phase 6 تبقى مغلقة ولا تفتح إلا بأمر القائد الصريح؛ (7) المعلّقات تبقى كما هي: O-03 (عتبات ADR-0011) · O-phase4-01 (ABI) · O-phase4-02 (mmap) · O-phase3-04؛ (8) القبول لا يُعلن NOVA AI نظامًا إنتاجيًا — Phase 5 سلّمت محرك التنسور فقط. **Phase 6 remains closed.** |
| T-287 | P4 — §5.1 detection sources (cgroup v2 + VmRSS + v1 fallback) | `crates/nova-core/src/cgroup.rs` · `crates/nova-core/src/lib.rs` · `crates/nova-core/src/procfs.rs` · `crates/nova-runtime/src/memory_pressure.rs` · `crates/nova-runtime/tests/memory_pressure.rs` · `crates/nova-core/tests/boundary.rs` | meminfo + cgroup v2 (`memory.max/.current/.high/.events`) + cgroup v1 (`limit_in_bytes/usage_in_bytes/failcnt`) + `VmRSS` from `/proc/self/status` — implemented end-to-end; engine-internal signals remain open (`O-phase4-03`); behaviour preserved when sources absent (`probe()` byte-for-byte prior behaviour) |
| T-288 | P4 — HP-TINY verified on `nova-runtime` | `systemd-run --user --scope -p MemoryMax=2G cargo test --offline -p nova-runtime` | scope `run-p2620514-i2620515.scope`; **79 passed; 0 failed** inside the 2 GiB cgroup |
| T-289 | P4 — full re-verification | literal rows in `PHASE4_REPORT.md` §10 table | 788 passed; 200/206/203 tensor; boundary 10; spines 5/5; determinism 5; avx2 9; criteria 8/10/6; 0 warnings; §7 untouched by this unit |
| T-290 | P4 — docs synced; Phase 4 acceptance unchanged | `PHASE4_REPORT.md` §10 · `STATE.md` (this row) · `ROADMAP.md` Phase 4 cell · `DOCUMENT_MANIFEST.md` §43 | acceptance remains 2026-11-13; Phase 6 remains closed; Phase 5 accepted with recorded conditions (R8) |
| T-291 | S-ALL — the all-phase audit | `S_ALL_AUDIT.md` (new) · `PHASE5_REPORT.md` §16 · `ROADMAP.md` (Phase 0–5 cells carry «Audited 2026-11-14 (S-ALL).») · `DOCUMENT_MANIFEST.md` §44 | 74,234 lines across 313 tracked files audited (layers stated honestly in the file); one defect found and fixed: the Phase 5 ROADMAP cell opened «Delivered for review — NOT accepted yet» after the 2026-11-14 acceptance ruling — flipped to «**Accepted with recorded conditions (2026-11-14) — see PHASE5_REPORT.md §15.**»; no mismatched claims beyond that; census now **314** |
| T-292 | S-ALL — every tracked file individually signed | the per-file table in `S_ALL_AUDIT.md` | all 313 files audited (314 tracked after `S_ALL_AUDIT.md` landed) listed with line count, audit class, and evidence; Cargo.lock flagged machine-generated; 62 `.md` claims-vs-tree verified; 227 `.rs` machine-checked against the whole build/test suite (788 passed) with 0 warnings; empty-file scan empty; Phase-0 corpus 57/57 unchanged; no deletion anywhere in the chain |
| T-293 | S-ALL — the audit is recorded without touching anything else | `S_ALL_AUDIT.md` · this row · `DOCUMENT_MANIFEST.md` §44 | no spec, no ADR, no tolerance changed; no artefact committed; `stash@{0}`/`stash@{1}` intact; Phase 6 remains closed until the lead opens it |
| T-294 | Phase 6 — the lead's explicit opening order of 2026-11-14 | `STATE.md` header · `ROADMAP.md` Phase 6 cell · `PHASE6_REPORT.md` v0.1 · this row | Phase 6 opened by «هسه ندخل على مرحله 6» (2026-11-14); decisions recorded verbatim: specs execute as-is (both stay documented/unratified); synthetic random-seed model (20260813) as a path sample, never a capability; measurements local-only, never published; P6-W1 = containers + read-validation only; 1B/4 GB is a research target, not a commitment; Phase 7 remains closed |
| T-295 | P6-W1 — `crates/nova-models` delivered | `crates/nova-models/{Cargo.toml,src/{lib.rs,nvm.rs,nvt.rs,fixture.rs},tests/{common/mod.rs,roundtrip.rs,corruption.rs,boundary.rs}}` · `PHASE6_REPORT.md` §2 | the `.nvm` reader (`ModelInventory::open`/`open_with_config`/`from_bytes`) with §8.1-style validation (magic ⇒ `NOVA8001`; major ⇒ `NOVA8002`; truncation ⇒ `NOVA8003`; CRC ⇒ `NOVA8004`; bounds/overlap/content ⇒ `NOVA8003`/`NOVA8005`; overflow ⇒ `NOVA8006`; alignment ⇒ `NOVA8010`; architecture absent/unsupported ⇒ `NOVA8007`; quantisation ⇒ `NOVA8008`; mandatory missing/unknown ⇒ `NOVA8009`); the `.nvt` reader analogue (`VOCAB`/`MERGES`/`NORMALISER` mandatory; `SPECIAL` known-optional; dense ids; `NOVA8015`); `#![forbid(unsafe_code)]`; only dependency `nova-ir` (CRC32C); reading via `std::fs` documented as the sanctioned exception (as `weight_arena.rs`); synthetic fixtures byte-deterministic per seed; no payload exposed or materialised beyond CRC verification; **no forward pass, no sampling, no `model.*` execution** |
| T-296 | P6-W1 — verification gates literal | `PHASE6_REPORT.md` §9 | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **841 passed** (788 + 53 new) · `nova-models` **53 passed** (boundary 4, corruption 37, roundtrip 12) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · prohibited-dependency greps **0** · specs untouched (`git diff 71603de HEAD -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md INFERENCE_ENGINE_SPEC.md spec/ decisions/` empty) · no `.nvm`/`.nvt` committed · census **324** tracked / **344** find |
| T-297 | P6-W2 — the native byte-level BPE tokenizer delivered | `crates/nova-models/src/tokenizer.rs` (new) · `crates/nova-models/tests/tokenizer.rs` (new) · `PHASE6_REPORT.md` §3 · this row | `Tokenizer::from_inventory`/`open` (profile=1 byte-level BPE, `case_fold=false`, pretok=1 identity; merge products resolve to vocab entries by byte-concat; any deviation ⇒ `NOVA8015`); `encode` total and infallible over arbitrary bytes (invalid UTF-8 included); non-CONTROL specials recognised literally (longest match, left to right, never split); CONTROL specials never produced from raw text (`SpecialRecognition::Literal` recorded); `decode` refuses out-of-range ids with `NOVA8015`; `ChunkedEncoder` with hold-back (trailing partial special + trailing BPE token) — `concat(push) ++ flush == encode` proven at **every chunk boundary** for ten inputs × both tokenizers; 22 fixed encode vectors + 15 fixed decode vectors pinned |
| T-298 | P6-W2 — verification gates literal | `PHASE6_REPORT.md` §5 · this row | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **857 passed** (788 + 53 + 16; 116 suite results) · `nova-models` **69 passed** (boundary 4 · corruption 37 · roundtrip 12 · tokenizer 16) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · specs untouched (`git diff d54aa24 HEAD -- …` empty) · no `.nvm`/`.nvt` committed · census **326** tracked / **346** find |
| T-299 | P6-W3 — the synthetic forward pass delivered | `crates/nova-engine/{Cargo.toml,src/lib.rs,src/forward.rs,tests/forward.rs}` · `PHASE6_REPORT.md` §4 · this row | `SyntheticModel::load` (embedded weights only — external mode ⇒ `NOVA8009`; missing mandatory tensor ⇒ `NOVA8009`; any dtype/shape/layout/strides deviation from the synthetic dictionary ⇒ `NOVA8007`); `forward(&self, ids: &[u32])` — empty ids ⇒ `NOVA2104`, id ≥ 64 ⇒ `NOVA2104`; every arithmetic step through `nova-tensor` (`Policy::Auto`, `ReduceOrder::Deterministic`): `gemm_blocked`, `dispatch_act`/`softmax|gelu`, `dispatch_rms_norm` (scale only, `eps = 1e-6` provisional; **no mean subtraction, no norm inside the block, RoPE not applied**); `forward_scalar_reference` documented test-only; **bitwise equality with the reference proven** on `[]` (refusal), `[0]`, `[5,7]`, `[1..8]`; cross-build bitwise determinism (fixture rebuilt ⇒ same logits, in memory and on disk); logits pinned against an independent f64 transcription (every vocab id, `1e-3` bound); 10 tests |
| T-300 | P6-W3 — verification gates literal | `PHASE6_REPORT.md` §6 · this row | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **867 passed** (788 + 53 + 16 + 10; 119 suite results) · `nova-engine` **10 passed** · `nova-models` **69 passed** (unchanged) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · specs untouched (`git diff 6cf0b29 HEAD -- …` empty) · no `.nvm`/`.nvt` committed · census **330** tracked / **350** find |
| T-301 | P6-W4 — the seeded sampler delivered | `crates/nova-engine/src/sample.rs` (new) · `crates/nova-engine/tests/sampling.rs` (new) · `PHASE6_REPORT.md` §5 · this row | `SamplingConfig` (penalty ≥ 1.0 applied first per §7; temperature ≥ 0.0, `0.0` ⇒ greedy with first-max tie-break per the 2026-11-14 lead ruling; `top_k` 0 = disabled; `top_p` ∈ (0, 1.0], 1.0 = disabled; `min_p` ∈ [0, 1), 0.0 = disabled); `Sampler::from_seed` — **explicit seed always required**, `splitmix64(seed)` documented "nova-sampling-v1"; §7 canonical order implemented literally (penalty → temperature → softmax → top-k → top-p → min-p → multinomial); refusals `NOVA2002` (config out of range/non-finite), `NOVA7011` (NaN/Inf logits), `NOVA2104` (empty logits / seen id out of range); no hash-map iteration; 20 tests with the required names |
| T-302 | P6-W4 — verification gates literal | `PHASE6_REPORT.md` §8 · this row | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **887 passed** (788 + 53 + 16 + 10 + 20; 120 suite results) · `nova-engine` **30 passed** (forward 10 · sampling 20) · `nova-models` **69 passed** (unchanged) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · specs untouched (`git diff d6160ac HEAD -- …` empty) · no `.nvm`/`.nvt` committed · census **332** tracked / **352** find |
| T-303 | P6-W5 — prefill/decode with the paged KV cache delivered | `crates/nova-engine/src/generate.rs` (new) · `crates/nova-engine/tests/generate.rs` (new) · `PHASE6_REPORT.md` §6 · this row | `KvCacheConfig { layers: 2, heads: 2, head_dim: 8, dtype: F32, kv_quant: None, page_tokens: 4 }` — 256 B/token, 1 KiB pages; `GenerationReport` (`tokens`, `prefill_positions`, `decode_steps`, `pages_allocated`, `pages_shared`, `evictions`, `resident_bytes_peak` + added `resident_bytes_final`, documented deviation); allocation rule **`use_prefix` on content-hash fingerprint match, `attach_sequence` otherwise**; **model-level content-hash prefix registry** (restores prompt K/V bytes instead of recomputing — `pages_shared`); **COW everywhere a shared page could diverge** (decode pages copied on first write; restored prompt pages read-only); **LRU eviction**; **ledger-charged** with `NOVA4001` refusal before allocation; teardown = `release_sequence` (+ best-effort LRU evict) + **`KvCache::drop`** (releases every remaining reservation unconditionally) ⇒ `resident_bytes_final == 0` proven by a budget refusal + successful restore double-call; **V = h** (the P6-W5 K/V contract — differs from P6-W3's `a = p · q`; bitwise vs the old `forward()` impossible by contract, measured Δ ≈ 4.19); bitwise proven instead: incremental == `forward_causal_reference` (every position) |
| T-304 | P6-W5 — verification gates literal | `PHASE6_REPORT.md` §9 · this row | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **898 passed** (788 + 53 + 16 + 10 + 20 + 11; 121 suite results) · `nova-engine` **41 passed** (forward 10 · sampling 20 · generate 11) · `nova-models` **69 passed** (unchanged) · `nova-runtime` **79 passed** (unchanged) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · specs untouched (`git diff 38e0fa5 HEAD -- …` empty) · no `.nvm`/`.nvt` committed · census **334** tracked / **354** find |
| T-305 | P6-W5.1 — the unified K/V contract (`V := q`) delivered | `crates/nova-engine/src/forward.rs` · `crates/nova-engine/src/generate.rs` · `crates/nova-engine/src/lib.rs` · `crates/nova-engine/tests/generate.rs` · `PHASE6_REPORT.md` v0.6 · this row | the lead's ruling of 2026-11-14 («توحيد العقد», answer to the agent's option (a)): `K == V == q` — one projection serves both roles (`write_kv` receives `q` twice; duplicate storage deliberately kept so the page layout stays fixed); attention row-causal in **both** paths in lockstep (`forward_scalar_reference` changed in the same way); `forward_causal_reference` **deleted**; `forward()` ≡ incremental path, **Δmax == 0.0** for every position and every length 1…8 (`forward_and_generate_are_one_function_bitwise`); `incremental_decode_matches_one_shot_bitwise` and `incremental_and_one_shot_agree_on_every_step` rewired to the full `forward()`; new tests `forward_and_generate_are_one_function_bitwise`, `shared_pages_still_copy_on_write` (restored page refcount ≥ 2 preserved; COW page counted in `pages_allocated`); 13 generate tests green; **Δ ≈ 4.19 gone — the reason is the contract change, not a numerical fix**; the P6-W3 full-square semantics is superseded by the same ruling; no storage optimisation; the `resident_bytes_final` field and the rest of P6-W5 stand as ruled |
| T-306 | P6-W6 — the local measurement on HP-SKY delivered | `crates/nova-engine/examples/local_probe.rs` (new) · `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json` (**gitignored — never committed, never published**) · `PHASE6_REPORT.md` §7 · this row | the lead ordered the local measurement executed on the synthetic path sample and recorded locally only; the probe records (all `Instant`, µs, medians, all local observations): `model_load_us` (median 7 × load) · `prefill_8_median_us` (median 30 × forward(8)) · `generate_8_median_us` (median 20 × generate(prompt 8 → max_new=8)) · `decode_median_us` = the difference · `prefill_positions_per_s` · `decode_tokens_per_s` · `peak_rss_bytes` (VmRSS before/after, the higher) · reproducibility (5/5 byte-identical seeded generations; `reproducibility_ok = true`) · the full-chain probe (`encode(b"01234567")` → ids → generate → decode — works end-to-end on this host; `full_chain_ok = true`) · the `\x80` refusal probe (id 128 ≥ 64 ⇒ `NOVA2104` by contract); artefact carries `run_id` (FNV-1a-64), host facts (cpuinfo i5-7200U, kernel, MemTotal, nproc 4), seed 20260813, all measurements, and the three caveats; **no number appears in any committed document as a benchmark or performance claim; the 1B/4 GB research target is not achieved or claimed** |
| T-307 | P6-W6 — verification gates literal | `PHASE6_REPORT.md` §9 · this row | `cargo metadata` OK · build **0 warnings** · `cargo test --offline` **900 passed** (788 + 53 + 16 + 10 + 20 + 13; 121 suite results; **no timing or measurement in the test suite**) · `nova-engine` **43 passed** (forward 10 · sampling 20 · generate 13) · `nova-models` **69 passed** (unchanged) · `nova-runtime` **79 passed** (unchanged) · `nova-core --test boundary` **10 passed** · `.nir` count **0** · specs untouched (`git diff 14fc16e HEAD -- …` empty) · result.json gitignored and uncommitted · census **335** tracked / **356** find |
| T-308 | DOC-README — README.md aligned to the current state | `README.md` (only file edited, with the two ledger entries) · this row · `DOCUMENT_MANIFEST.md` §52 | README.md refreshed 2026-11-14 to match the tree: Status line names Phase 6 open (P6-W1…W6 done; acceptance = lead's decision; Phases 0–5 accepted; Phase 7 closed); the stale «Phase 1 in progress / documentation only / no executable code» claims replaced everywhere (header, AR/EN summaries, §1, §4, §8, §9); document map now lists **31** documents (PHASE1…PHASE6 reports and S_ALL_AUDIT added; all linked paths verified to exist); ADRs count now 30 (ADR-0001…0030); no crate was touched; no spec, no ADR, no `crates/` file changed; no measurements or capability claims added; census unchanged (**335** tracked / **356** find); no open «README stale» item existed to close — the staleness was found by this unit's audit, not recorded as an open item beforehand |
| T-309 | P6-ACCEPT — Phase 6 accepted with recorded conditions (project lead, 2026-11-14) | `PHASE6_REPORT.md` §15 (new) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `README.md` · `DOCUMENT_MANIFEST.md` §53 | Decision (verbatim): «قرار قائد المشروع — Phase 6: مقبولة بشروط مسجلة (2026-11-14). قُبلت Phase 6 (Model Format and Inference) بناءً على فحص مستقل (P6-VERIFY): بناء نظيف 0 warnings، 900 اختبار ناجح و0 فاشل، 335 ملف متتبع، لا artefact قياس ملتزم، لا تعديل على أي spec أو ADR. الشروط: 1. النموذج synthetic path sample فقط. لا inference capability، ولا قدرة على تحميل أو تشغيل أي نموذج حقيقي. 2. بنود §4 من INFERENCE_ENGINE_SPEC (pre-norm، RoPE، SwiGLU، GQA، EOS، أوزان حقيقية) غير منفّذة أو جزئية. قرار الهيكل الذي سيُدرَّب في Phase 7 يُحسم بقرار صريح قبل فتح Phase 7. 3. هدف 1B/4GB يبقى research target ولا يُدّعى تحقيقه. 4. MODEL_FORMAT_SPEC وINFERENCE_ENGINE_SPEC وTENSOR_ENGINE_SPEC §7 تبقى غير مصدّقة، والبنود المفتوحة (O-03، O-phase3-04، O-phase4-01/02/03، O-phase5-06) بلا تغيير. 5. كل القياسات ملاحظات محلية غير منشورة وليست claims. 6. Phase 7 تبقى مغلقة حتى أمر صريح من قائد المشروع.»; no code, spec, ADR or crate changed; census **335** unchanged; Phase 7 remains closed |
| T-310 | P6-A1 — Addendum: the §4-shaped random fixture (architecture id 2, GQA shapes, tied embeddings, parameter_count 263,104) + the reader now supports id 2 | `PHASE6_REPORT.md` v0.8 §16 (new; §15 frozen verbatim) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §54 · `crates/nova-models/{src/fixture.rs, src/lib.rs, src/nvm.rs}` · `crates/nova-models/tests/real_model.rs` (new, 11 tests) | Addendum to Phase 6 — the §15 acceptance is unchanged and frozen. The real fixture (architecture id **2**, provisional; id 1 remains synthetic tiny): hidden 64 · 4 blocks · 4 heads · 2 KV heads (GQA) · head_dim 16 · ffn 256 · vocab 262 (tied embeddings — no `lm_head.weight`) · `quant_scheme_id` 0 · `max_positions` 64 (fixture constant, **not** a container field) · 40-byte `ARCH_DESC` layout unchanged · Gaussian 1/sqrt(fan_in) weights from splitmix64(seed), reference seed 20260813 · `parameter_count` **263,104** (asserted). The stale `ARCHITECTURE_TINY_CHAR_MLP` draft constant was removed (id 2 is now the §4-shaped id); the reader, not a spec, was extended. Verification: workspace build **0 warnings**; **911 passed, 0 failed** (900 + 11); `nova-models` **80** green; `nova-core --test boundary` **10** passed; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; no forward pass, no sampling, no measurement, no capability claim; census **336** tracked (335 + `tests/real_model.rs`) |
| T-311 | P6-A2 — Addendum: the §4 real forward pass (pre-norm + RMSNorm + RoPE + SwiGLU + GQA, tied embeddings, causal) on the §4-shaped random fixture | `PHASE6_REPORT.md` v0.9 §17 (new; §15 frozen verbatim; §16 unchanged) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §55 · `crates/nova-engine/src/real_forward.rs` (new) · `crates/nova-engine/tests/real_forward.rs` (new, 9 tests) · `crates/nova-engine/src/lib.rs` (module + re-export; synthetic path untouched) | Addendum to Phase 6 — the §15 acceptance is unchanged and frozen. `RealModel::load`/`from_bytes` (architecture id **2** enforced; id 1 refused `NOVA8007`; missing mandatory tensor `NOVA8009`; shape drift `NOVA8007`) → the literal §4 contract: `embed[ids]` → per block pre-norm `rmsnorm(..., eps = 1e-6)` → q/k/v projections (`[T,64]`/`[T,32]`/`[T,32]`) → RoPE on q and k only (`angle = position·10000^(−2i/16)`, provisional θ; derivation in code) → grouped-query causal attention (explicit mapping q heads 0,1→kv 0; 2,3→kv 1; `1/√16` scale; row i covers ≤ i) → output projection `W_o` → residual → pre-norm → SwiGLU (`gate·silu(up)`, as `act.swiglu`) → `W_down` → residual → final `rmsnorm` → tied output projection → logits `[T, 262]`. All arithmetic via `nova-tensor` (`Policy::Auto` + `ReduceOrder::Deterministic`). The dispatched path and the scalar reference agree **bit for bit**; causal row identity holds (row 0 of a multi-token forward equals the single-token logits); final norm demonstrably on the path (in-place zeroing + re-seal zeroes all logits, both paths). **No KV cache, no sampling, no EOS, no tokenizer wiring, no measurement, no capability claim; §4 remains unimplemented at scale.** Verification: workspace build **0 warnings**; **920 passed, 0 failed** (911 + 9); `nova-engine` **52** passed (+9); `nova-models` **80**; `nova-core --test boundary` **10** passed; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; census **338** tracked (336 + 2 new files) |
| T-312 | P6-A4 — Addendum: real-path generation over the paged KV cache (K≠V, RoPE before storage) | `PHASE6_REPORT.md` v0.10 §18 (new; §15 frozen verbatim; §16, §17 unchanged) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §56 · `crates/nova-engine/src/real_generate.rs` (new) · `crates/nova-engine/tests/real_generate.rs` (new, 12 tests) · `crates/nova-engine/src/lib.rs` (module + re-exports) · `crates/nova-engine/src/real_forward.rs` (**additive only**: fields became `pub(crate)` + a `pub(crate) prefix_cache` registry field — no semantic/numeric change) | Addendum to Phase 6 — the §15 acceptance is unchanged and frozen. `generate_real`/`generate_real_with_budget`/`generate_real_with_trace`; `KvCacheConfig{layers:4, heads:2, head_dim:16, F32, None, page_tokens:4}` — 256 f32 per position, **4096 B per page** (the order text's «512 B/position / 2 KiB / ×2048» was arithmetically inconsistent with that config; the config was taken as authoritative; correction recorded in `PHASE6_REPORT.md` §18). Per position: `K = rope(rmsnorm(h)·W_kᵀ)` (stored RoPE'd), `V = rmsnorm(h)·W_vᵀ` (raw), q never stored; prefill position-by-position; decode one token per step; P6-W4 sampler (greedy at temperature == 0.0, first-max tie-break); no EOS — stops at `max_new_tokens`. Prefix sharing identical to the synthetic path (model-level content-hash registry; all-or-nothing restore; COW on restored pages; `pages_shared` counts restored pages). Incremental ≡ one-shot **bit for bit** (prefill rows == full-forward rows; every decode step == the corresponding prefix row; every prefix 1..=4 == `forward()`). **No KV-cache quantisation, no EOS, no tokenizer wiring, no measurement, no capability claim; §6 wired in the limits of this path only.** Verification: workspace build **0 warnings**; **932 passed, 0 failed** (920 + 12); `nova-engine` **64** passed (+12); `nova-runtime` **79** (unchanged); `nova-models` **80** (unchanged); `nova-core --test boundary` **10** passed; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; census **340** tracked (338 + 2 new files) |
| T-313 | P6-A6 — Addendum: EOS stop + the full chain (bytes → BPE → generate → decode) | `PHASE6_REPORT.md` v0.11 §19 (new; §15 frozen verbatim; §16–§18 unchanged) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §57 · `crates/nova-engine/src/full_chain.rs` (new) · `crates/nova-engine/tests/full_chain.rs` (new, 7 tests) · `crates/nova-engine/src/real_generate.rs` (additive — `eos_id` parameter, EOS-stop branch, `decode_steps = new_tokens − 1`) · `crates/nova-engine/tests/real_generate.rs` (call sites pass `None`) · `crates/nova-engine/src/lib.rs` | Addendum to Phase 6 — the §15 acceptance is unchanged and frozen. `eos_id: Option<u32>` on `generate_real`/`generate_real_with_budget`/`generate_real_with_trace` (all previous call sites pass `None`): the sequence stops only when a **sampled** token equals `eos_id` (prompt-borne EOS never stops generation); `decode_steps = new_tokens − 1`. `full_chain`: `ids = tokenizer.encode(bytes)` → `eos_id = tokenizer.specials().iter().find(|s| s.name == "<eos>").map(|s| s.id)` — derived at call time, never hand-written; absent `<eos>` special ⇒ `None` (no stop) → `generate_real` → `tokenizer.decode(&generated_ids)` (generated ids only). No fallback anywhere — stage failures refuse with their own registered codes (`NOVA2002`/`NOVA2104`/`NOVA8015`). **No capability claim; output bytes are a random-weight walk; no measurement; no tokenizer change (P6-W2 untouched).** Verification: workspace build **0 warnings**; **939 passed, 0 failed** (932 + 7); `nova-engine` **71** passed (+7); `nova-models` **80** (unchanged); `nova-core --test boundary` **10** passed; `.nvm`/`.nvt` outside `target/` = 0; no `.nir`; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; census **342** tracked (340 + 2 new files) |
| T-314 | P6-A8 — Addendum: local probe of the real §4-shaped fixture on HP-SKY (local only, never published) | `PHASE6_REPORT.md` v0.12 §20 (new; §15 frozen verbatim; §16–§19 unchanged) · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §58 · `crates/nova-engine/examples/real_probe.rs` (new; run: `cargo run --offline -p nova-engine --example real_probe`) | Addendum to Phase 6 — the §15 acceptance is unchanged and frozen. The probe measures, on this host only: host capture (i5-7200U; Linux 6.18.55-200.lts.nobara.fc44.x86_64; MemTotal 16,224,704 kB; nproc 4; seed 20260813); `model_load_us` (median 7); `prefill_8_median_us` (median 30); `generate_8_median_us` (median 20); `decode_median_us`; `prefill_positions_per_s` / `decode_tokens_per_s` (derived, first token from prefill); `peak_rss_bytes` (VmRSS before/after, higher); `reproducibility_ok` (5 × `full_chain`, byte-identical generated ids — **5/5**); `full_chain_ok` (**true**). The artefact `bench/results/2026-11-14/HP-SKY/P6-A8-REAL-001/result.json` is **gitignored, never committed, never published**; no number from it is printed in any committed document; its caveats are recorded in §20. **Local observation on one host; not a model, not a capability; 1B/4 GB research target unclaimed.** Verification: workspace build **0 warnings**; `cargo test --offline` **939 passed, 0 failed** (unchanged); `nova-core --test boundary` **10** passed; `git status --short` after commit shows only the example (artefact untracked); no `.nir`; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; census **343** tracked (342 + 1 new file) |
| T-315 | P6-ACLOSE — Addendum to Phase 6 (P6-A1…P6-A8) closed and recorded | `PHASE6_REPORT.md` v0.13 §21 (new; §1–§20 untouched; §15 frozen verbatim; header `Version` ← 0.13, `Status` ← «Addendum to Phase 6 — COMPLETE and verified (P6-A1…P6-A8)») · `ROADMAP.md` (Phase 6 cell) · `STATE.md` (header + this row) · `DOCUMENT_MANIFEST.md` §59 | Documentation-only closure. The Addendum, delivered as five separate units and commits (`c87cb26` P6-A1 · `52a28e8` P6-A2 · `38770e3` P6-A4 · `6c3f0a2` P6-A6 · `3bc7c55` P6-A8), established that the §4-shaped architecture is buildable, computable and generative on this machine — **as a random-weight path sample**: pre-norm + RMSNorm + RoPE + GQA + SwiGLU, tied embeddings, paged KV with K≠V (RoPE pre-write), EOS stop derived from the tokenizer's specials, the full chain (bytes → native BPE → generate → decode), and a local-only probe. **P6-A3 (SwiGLU), P6-A5 (GQA) and P6-A7 (vocab-262) were never separate commits — subsumed into P6-A2/P6-A4/P6-A6 as recorded plainly in §21.1.** No real model exists; no meaningful text; no capability is claimed; the 1B/4 GB research target remains a labelled research target, unproven and unclaimed; measurements remain local-only and unpublished. **Training is the missing prerequisite — Phase 7 remains closed until the project lead explicitly orders it.** Verification: `cargo test --offline --workspace` **939 passed, 0 failed** (unchanged); no code, no spec, no ADR, no tolerance edited; no file added; census unchanged at **343**; `stash@{0}`/`stash@{1}` untouched; no acceptance was re-opened |
| T-316 | P6-AX-DOC — §8 architecture-id line annotated as superseded (id 2 is the §4-shaped small; reader accepts ids 1 and 2; numbering open) | `PHASE6_REPORT.md` §8 (one line, line 137: «… was the only supported id … (superseded 2026-11-14 by Addendum P6-A1, §16: **id `2` is the §4-shaped decoder-only Transformer — «decoder-only Transformer §4-small»**; the reader accepts ids `1` and `2`; architecture-id numbering remains an open question in the spec; ratification is the project lead's decision).*») · `DOCUMENT_MANIFEST.md` §61 · `STATE.md` (this row); `ROADMAP.md` unchanged | One line only: the bullet now reads in the past and carries the superseded marker in the style of a ROADMAP Phase-5 cell audit note — the original text is not deleted, and §8/§15/§1–§21 are otherwise untouched. Id `2` = §4-shaped decoder-only Transformer («decoder-only Transformer §4-small», registered provisional by Addendum P6-A1); id `1` remains the synthetic tiny architecture; architecture-id numbering remains an open question in `MODEL_FORMAT_SPEC.md` (§10 item 3); ratification is the project lead's decision — no spec edit. Verification: spec diffs empty; `cargo test --offline --workspace` **939 passed, 0 failed** (unchanged); `git ls-files | wc -l` **343**; census unchanged; no file added; `stash@{0}`/`stash@{1}` untouched; Phase 7 remains closed |
| T-317 | O6-FIX — weights fingerprint folded into the KV prefix key (closes O-phase6-01) | `crates/nova-engine/src/{lib.rs,forward.rs,generate.rs,real_forward.rs,real_generate.rs}` · `crates/nova-engine/tests/prefix_fingerprint.rs` (new, 4 tests) · `STATE.md` (`O-phase6-01` closed in §4 + this row) · `DOCUMENT_MANIFEST.md` §62 | One helper (`pub(crate) weights_fingerprint(inventory, bytes) -> u64` — FNV-1a-64 over the payload bytes of every tensor in directory order) feeds both paths. Each model computes the fingerprint at `from_bytes` (`SyntheticModel::fingerprint()` / `RealModel::fingerprint()`); the KV prefix key now embeds `<base>@<fingerprint hex>` (`nova-synthetic-tiny@…` for the synthetic path, `nova-real-small@…` for the §4 path) instead of the loose `model_id` — `KvCache::prefix_key` call sites pass the fingerprinted id; the base constants remain documented bases only. Pinned by four new tests (`fingerprint_is_stable_across_rebuilds_of_the_same_seed` · `different_weights_never_share_prefix_pages` · `fingerprint_changes_when_one_tensor_differs`, the latter flipping one payload byte of `final_norm.weight` with locally re-sealed CRCs · `prefix_key_for_identical_rebuild_matches` — key equality reconstructed and asserted on both paths, with `KVQuant::None, page_tokens = 4`). **No K/V contract, no quantisation policy, no SPEC, no ADR changed; no measurement, no claim.** Verification: workspace build **0 warnings**; **942 passed, 0 failed** (939 + 3); `nova-engine` **74** passed (+3); `nova-core --test boundary` **10** passed; **0** `.nir`; spec diffs vs `9875278` empty; `stash@{0}`/`stash@{1}` untouched; census **344** tracked (343 + 1 new test file) |
| T-318 | P6-RAT — `TENSOR_ENGINE_SPEC.md` §7 ratified by the project lead (2026-11-14) | `TENSOR_ENGINE_SPEC.md` (3 lines: Status ← «Ratified — project lead, 2026-11-14»; Phase-0 note ← «ratified tolerance value»; §7.1 preamble ← «ratified tolerance values … ratified by the project lead on 2026-11-14») · `PHASE6_REPORT.md` v0.14 §22 (new) · `STATE.md` (header + this row; `O-phase5-06` closed in §4) · `ROADMAP.md` (Phase 5 and Phase 6 cells) · `DOCUMENT_MANIFEST.md` §63 | Project-lead ruling (verbatim): «أصادقه الآن كما هو» — 2026-11-14. §7 ratified **as-is**: no value changed; no row added, removed or widened; the Phase-0 note, the §7.1 preamble and the document `Status` are the only spec edits. **O-phase5-06 closed; O-03 (ADR-0011) remains open** — a separate decision not covered by this ruling. `MODEL_FORMAT_SPEC.md`, `INFERENCE_ENGINE_SPEC.md`, `MEMORY_ENGINE_SPEC.md` remain unratified; `§15` of every report is untouched (historical text keeps the «proposed» wording as written at the time); no code touched. Verification: spec diff vs `e8cc587` = exactly those 3 lines; `cargo test --offline --workspace` **942 passed, 0 failed** (unchanged); `git ls-files | wc -l` **344** (unchanged); `stash@{0}`/`stash@{1}` intact; no acceptance was re-opened; Phase 7 remains closed |
| T-319 | O6-FIX (follow-up) — mandated test set completed: renames + the missing fourth test | `crates/nova-engine/tests/prefix_fingerprint.rs` (the three tests renamed to the mandated names; `prefix_key_for_identical_rebuild_matches` added) · `STATE.md` (T-317 updated + this row) · `DOCUMENT_MANIFEST.md` §64 | The mandated O6-FIX task (re-issued 2026-11-14) predates the actual completion `e8cc587` and `63a52f6` (P6-RAT); HEAD advanced past what the re-issued text described (expected `9875278`; actual `63a52f6`). The substantive work was already delivered by `e8cc587` — weights fingerprint on both models, fingerprinted prefix key on both paths, `O-phase6-01` closed. This row records closing the residue of the re-issued mandate precisely: (i) test names aligned to the list (`fingerprint_is_stable_across_rebuilds_of_the_same_seed` · `different_weights_never_share_prefix_pages` · `fingerprint_changes_when_one_tensor_differs`); (ii) the fourth mandated test added (`prefix_key_for_identical_rebuild_matches` — prefix key reconstructed for two same-seed rebuilds, on both paths, with seeded `KVQuant::None, page_tokens = 4`). Unused temp-file helpers removed from the test; **0 warnings**. Verification: workspace build **0 warnings**; **943 passed, 0 failed** (942 + 1); `nova-engine` **75** passed; `nova-core --test boundary` **10** passed; **0** `.nir`; no spec/ADR/crate-logic change; `stash@{0}`/`stash@{1}` untouched; census **344** (no file added); `O-phase6-01` remains **Closed** |
| T-320 | P6-ADR0011 — ADR-0011 numeric thresholds ratified (project lead, 2026-11-14) | `ROADMAP.md` (Status line ← «the numeric gates are **Approved — project lead, 2026-11-14**»; AR + EN preamble lines; §5 heading ← «Numeric thresholds — Approved»; intro ← Approved; column header ← «Threshold»; the blockquote in §5; all **9** Status cells «Proposed» → «**Approved — 2026-11-14 (ADR-0011)**») · `decisions/ADR-0011-numeric-success-criteria.md` (Status row ← «**Approved — project lead, 2026-11-14** …»; Approval evidence ← the follow-up ruling line appended verbatim; historical lines kept) · `STATE.md` (this row; `O-03` closed in §4) · `DOCUMENT_MANIFEST.md` §65 · `ROADMAP.md` | Project-lead ruling (verbatim): «أُصدّق العتبات» — 2026-11-14. §5 ratified as-is; **no threshold value changed**; `to be calibrated` stays as written; 9 rows on disk are Approved (the mandate text said 10; the file carries 9 — recorded plainly, none invented). **O-03 closed**; measurement remains required before any claim is recorded as achieved (ADR-0011 §4). No spec/ADR-other/crate/code changed; no §7; no Phase 7. Verification: spec and ADR diffs confined to the lines above; `cargo test --offline --workspace` **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` **344**; `stash@{0}`/`stash@{1}` intact; Phase 7 remains closed |
| T-321 | P6-SPECS — all 19 specification documents ratified (project lead, 2026-11-14) | 19 files: `AGENT_CAPABILITY_DISCOVERY_SPEC.md` · `AGENT_ERROR_CODES.md` · `AGENT_SESSION_MODEL.md` · `ARCHITECTURE.md` · `BENCHMARK_PLAN.md` · `COMPILER_SPEC.md` · `INFERENCE_ENGINE_SPEC.md` · `MEMORY_ENGINE_SPEC.md` · `NOVA_AGENT_INTERFACE_SPEC.md` · `NOVA_GRAPH_EXECUTION_MODEL.md` · `NOVA_IR_SPEC.md` · `PROJECT_SPEC.md` · `RUNTIME_SPEC.md` · `SECURITY_MODEL.md` · `STRUCTURED_REQUEST_SCHEMA.md` · `SURFACE_LANGUAGE_SPEC.md` · `TRAINING_ENGINE_SPEC.md` · `MODEL_FORMAT_SPEC.md` · `spec/ir/nir-format.md` (table-styled Status flipped in BENCHMARK_PLAN/COMPILER_SPEC/SECURITY_MODEL/MODEL_FORMAT_SPEC/nir-format) · `STATE.md` (this row; `O-13` closed in §4) · `DOCUMENT_MANIFEST.md` §66 | Project-lead ruling (verbatim): «أُصدّقها كلها (عام)» — 2026-11-14. Every spec's own `Status` flipped to «**Ratified — project lead, 2026-11-14**»; each flipped line carries the mandated supersede parenthetical; the four explicit self-declared draft/ratification-note spots gained it too (INFERENCE_ENGINE_SPEC.md, TRAINING_ENGINE_SPEC.md, MEMORY_ENGINE_SPEC.md, RUNTIME_SPEC.md). **No value, table, value, §-number or body line touched; no spec values; `TENSOR_ENGINE_SPEC.md` untouched (already Ratified — P6-RAT); ROADMAP phase cells untouched.** Verification: 19/19 present on disk (`test -e`); diff confined to the Status line/cell + the 4 annotation lines; `cargo test --offline --workspace` **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` **344**; `stash@{0}`/`stash@{1}` untouched; Phase 7 remains closed |
| T-322 | P7-OPEN — Phase 7 opened by the project lead's explicit order (2026-11-14) | `ROADMAP.md` (Phase 7 cell ← **Status (2026-11-14)** opened text, architecture id 2 ruled, O-phase7-01 open) · `STATE.md` (Phase line ← mandated text; this row; `O-phase7-01` added in §4) · `PHASE7_REPORT.md` (new, v0.1) · `README.md` (§9 Phase gate: Phase 7 ← «OPEN — opened by explicit order 2026-11-14 by the project lead; architecture id 2 ruled; Phase 8 remains closed»; the three stale «Phase 7 remains closed» lines in the README aligned) · `DOCUMENT_MANIFEST.md` §68 | Documentation only. The project lead opened Phase 7 on 2026-11-14 (verbatim order: «اي»). The training architecture is ruled: **id 2** (the §4-shaped decoder-only Transformer from the P6-A1/P6-A2 addenda — hidden 64 · 4 blocks · 4 heads · 2 KV heads (GQA) · head_dim 16 · ffn 256 · vocab 262 · tied embeddings · quant_scheme_id 0 · RoPE · RMSNorm · SwiGLU). **The training data source is undecided — `O-phase7-01`; no training unit can begin until the lead rules on it and orders units explicitly, one at a time.** No training, no AUTODIFF, no data, no nets, no PyTorch, no measurement, no capability claim; no spec/ADR/§7 touched; Phase 8 remains closed; `PHASE6_REPORT.md` §15 and every Phase 5/6 acceptance stand frozen. Verification: `cargo test --offline --workspace` **943 passed, 0 failed** (unchanged); `git ls-files | wc -l` **345** (`PHASE7_REPORT.md` added); spec diffs empty; `stash@{0}`/`stash@{1}` untouched |
| T-323 | P7-W1 — the Phase 7 data source ruled: a hand-authored tiny corpus in-tree | `docs/fixtures/tiny_corpus_latin.txt` (new, 3422 B, FNV-1a-64 `0x620e6221077f96b3`) · `docs/fixtures/tiny_corpus_arabic.txt` (new, 3543 B, FNV-1a-64 `0x50820a74ebc187c8`) · `PHASE7_REPORT.md` (v0.1 ← v0.2; the ruling recorded verbatim; §O-phase7-01 closed; corpus fingerprints section records both files) · `STATE.md` (this row; `O-phase7-01` closed in §4) · `DOCUMENT_MANIFEST.md` §69 | Project-lead ruling (verbatim): «corpus يدوي صغير (بضعة كيلوبايت لاتيني/عربي)» — 2026-11-14. The corpus is hand-authored in-tree under `docs/fixtures/` (a test fixture), with no external content, and no capability claim; the structure is simple and repetitive *on purpose* (short sentences, small vocabulary, intentional frames) — the corpus is a path sample for Phase 7's future training units, **never a model**. **No AUTODIFF, no training, no real weights, no PyTorch; Phase 7's units still only begin one at a time on the lead's explicit orders.** Verification: `cargo test --offline --workspace` **943 passed, 0 failed** (unchanged; no test touched); `git ls-files | wc -l` **347**; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; Phase 8 remains closed |
| T-324 | P7-W2 — autodiff core + training loop (Phase 7, unit P7-W2) | `crates/nova-training/` (new crate; `src/{lib,ops,loss,backward,train}.rs`, `tests/training.rs`) · `Cargo.toml` (workspace member added) · `PHASE7_REPORT.md` v0.3 §10 (new) · `STATE.md` (Phase line + this row; `O-phase7-01` closed in §4 earlier) · `ROADMAP.md` (Phase 7 cell ← AUTODIFF exists) · `DOCUMENT_MANIFEST.md` §70 | Project-lead order (2026-11-14): **build a hand-written reverse-mode autodiff engine for the §4-shaped architecture and an end-to-end training loop on the latin corpus fixture (`docs/fixtures/tiny_corpus_latin.txt`)**. Work: new `nova-training` crate; `ops.rs` — primitive tensor ops + local derivatives (matmul / RMSNorm / softmax / SiLU / SwiGLU / RoPE apply+inverse / gather_rows); `loss.rs` — exact cross-entropy via log-sum-exp; `backward.rs` — the chain rule written out by hand for the §4 graph (embed → pre-norm → Q/K/V → RoPE → GQA causal attention → output projection → residual → pre-norm → SwiGLU → residual → final norm → tied lm_head, all plus tied-embedding handling); `train.rs` — the 200-step Adam loop over non-overlapping context windows of size 16; `tests/training.rs` — 6 mandated end-to-end tests (gradients by finite differences at eps=1e-2 vs analytic gradients; window-level convergence materially reduces loss; determinism bitwise across rebuilds; refusals with registered codes). **No AUTODIFF framework, no PyTorch, no NumPy, no external numeric dependency.** Verification: `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` **952 passed, 0 failed** (943 + 9 new); spec diffs empty; no spec/ADR/§7 touched; no `.nir`; `stash@{0}`/`stash@{1}` untouched; no measurement artefacts committed; Phase 8 remains closed |
| T-325 | P7-W3 — corpus extended (Latin + Arabic Q&A/greetings) + model retrained + completions printed | `docs/fixtures/tiny_corpus_latin.txt` (extended with 144 hand-authored lines) · `docs/fixtures/tiny_corpus_arabic.txt` (extended with 121 hand-authored lines) · `crates/nova-training/examples/probe.rs` (new; greedy decoder over 5,000 fixed-seed Adam steps) · `PHASE7_REPORT.md` v0.4 §11 (new) · `ROADMAP.md` (Phase 7 cell records P7-W3) · `STATE.md` (Phase line + this row) · `DOCUMENT_MANIFEST.md` §71 | Project-lead directive (2026-11-14): extend the tiny corpus with hand-authored Q&A/greeting blocks; retrain on the extended blob; display three greedy completions. Corpus extension authored in-tree (no external text, no copyrighted material). The probe builds the model from seed 20260813, concatenates latin + arabic, trains for 5,000 steps (same Adam/context/seed as P7-W2); loss falls 5.60 → 0.43 (local observation). Greedy completions: English Q/A recall produced the corpus sentence `i am fine .` (a close corpus line, but not the Q/A exactly); Arabic produced Arabic-letter fragments that fail to realise `اسمي نوفا-1`; English `hello` leaks Arabic bytes from the mixed corpus. **This is a corpus-recalled fragment demo, not a capability; the mandate anticipated this failure mode («إن لم ينجح بسلاسة، فلا يكون معيارًا بل عرضًا»).** No AUTODIFF framework, no PyTorch, no NumPy; no claim of intelligence or understanding; nothing published; the 1B/4 GB research target remains a research target, unproven and unclaimed. Verification: `cargo test --offline --workspace` **952 passed, 0 failed**; `cargo build --offline` 0 warnings; `.nvm`/`.nvt` outside `target/` = 0; spec diffs empty; `stash@{0}`/`stash@{1}` untouched; census **355** tracked (`git ls-files | wc -l`); Phase 8 remains closed |
| T-326 | P6-A10 — Addendum to Phase 6: the real engine generalized — dimensions derived from `ARCH_DESC`, not constants | `crates/nova-engine/src/real_forward.rs` (edited — every `REAL_*` dimension constant removed from production code; dims derived at load: `layers` ← `block_count`, `heads` ← `head_count`, `kv_heads` ← `kv_head_count`, `head_dim`, `ffn_width`, `vocab` ← `vocab_size`; **`hidden` is not an `ARCH_DESC` field — derived as `head_count × head_dim`** (= 64 for the id-2 fixture); `kv_width` derived; KV page geometry computed at load: `kv_elems_per_token` (256) · `kv_elems_per_page` (1024) · **`kv_page_bytes`** (4096, fp32); tying/position/norm/quant ids recorded; new load-time validation with **registered codes only** (zero dimensions ⇒ `NOVA8007`; odd `head_dim`; `heads % kv_heads ≠ 0`; `norm_type ≠ 1`; `position_type ≠ 1`; tying bit 0 clear; `quant_scheme_id ≠ 0` — all `NOVA8007`); attention scale `1/sqrt(head_dim)` (bitwise identical at head_dim 16); `#[cfg(test)] mod p6_a10_tests` with the mandated tests) · `crates/nova-engine/src/real_generate.rs` (edited — `REAL_KV_PAGE_TOKENS`/`REAL_KV_ELEMS_*` removed; `kv_config(model)` derived from the loaded model; `KV_PAGE_TOKENS = 4` private — the lead's page-size ruling, a cache parameter not an architecture dimension; KV offsets/pages derived from model dims) · `crates/nova-engine/tests/real_forward.rs` and `tests/real_generate.rs` (edited — local `const REAL_VOCAB: usize = 262;`; **no assertion edited**) · `PHASE6_REPORT.md` v0.15 (§23 new; header bumped 0.14 → 0.15; **§15 frozen verbatim**) · `ROADMAP.md` (Phase 6 cell records Addendum P6-A10) · `STATE.md` (this row) · `DOCUMENT_MANIFEST.md` §72 | Project-lead directive (2026-11-15): «نعم — نفذ P6-A10 الآن» — **infrastructure only**: no GGUF reader, no converter, no measurement, nothing about NOVA-1 changed; the `.nvm` fixture untouched; the 40-byte `ARCH_DESC` layout untouched; id 2 stays «§4-shaped» — only the source of the dimensions moved (container → derived). **Verification:** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` **957 passed, 0 failed** (952 + 5); `cargo test --offline -p nova-engine` **80 passed** (75 + 5; the order's «71» is a stale figure); spec diffs empty (`git diff 3347a81 -- TENSOR_ENGINE_SPEC.md MEMORY_ENGINE_SPEC.md MODEL_FORMAT_SPEC.md spec/ decisions/` = 0 bytes); `find . -name '*.nir'` = **0**; surviving `REAL_*` tokens in `crates/nova-engine/src` confined to `#[cfg(test)]` fixture-consistency-check code (zero in production); `.nvm`/`.nvt` outside `target/` = 0; `stash@{0}`/`stash@{1}` untouched; census **355** (0 files added); Phase 8 remains closed; nothing published |
| T-327 | P7-W4 — the `.nvc` checkpoint container (`NVC\x01`) + resume-bitwise proof | `crates/nova-training/src/checkpoint.rs` (new — from-scratch NVC: `magic NVC\x01` · `format_major=1`/`minor=0` · `flags=1 EMBEDDED` · endianness · **24-byte producer_toolchain** (§6) · section table (40 B/entry) · CRC-32C per section · 8-byte alignment · sections: `META` · `ARCH_DESC` (40 B; id 2; tying=1; quant=0; vocab 262) · `TENSORS` (**38 entries** — see note) · `WEIGHTS` (payload-relative offsets) · `OPTIMISER` (kind 1 = bias-corrected Adam, β₁/β₂/ε recorded — **not** AdamW-with-decay) · `STEP_COUNTER` · `RNG_STATE` (FIXTURE; stream_offset 0) · `DATA_CURSOR` (fnv-1a-64 corpus · shard 0 · sample = step) · `COMPLETION` (`NOVA1\0\0\0` — presence = complete)) · `crates/nova-training/src/train.rs` (extended additively — `train_resumed()` is the same loop entered at the absolute Adam-update count; `train()` delegates; `resume_training()` refuses before any step on kind/β/ε mismatch ⇒ `NOVA8007`) · `crates/nova-training/src/backward.rs` (`ParamsGrad::zeros()` made `pub`, additive) · `crates/nova-training/src/lib.rs` (re-exports `checkpoint::{Checkpoint, CheckpointInput, load_checkpoint, save_checkpoint, fnv1a64}` + `train::{resume_training, train_resumed}`) · `crates/nova-training/tests/checkpoint.rs` (new — 8 mandated tests) · `crates/nova-training/Cargo.toml` (`nova-ir` path dependency for CRC-32C) · `PHASE7_REPORT.md` v0.5 (§12 new; header bumped; **§15-style records untouched**) · `ROADMAP.md` (Phase 7 cell) · `STATE.md` (this row) · `DOCUMENT_MANIFEST.md` §73 | Project-lead directive (2026-11-15): «اي» — ROADMAP Phase 7 criterion 2 executed at the strictest level: **a resumed run reproduces the uninterrupted trajectory bit for bit** (f32 round-trips exactly). No training beyond the proof; nothing measured; nothing published. Recorded substitutions: TENSORS **38** entries (the order's «12» would drop ~217k of 263,104 parameters — per §6 the full parameter set is checkpointed); optimiser recorded as kind 1 (bias-corrected Adam — the implementation; «AdamW» in the order is not implemented); the id-1 refusal test bakes the id into the header (as `.nvm` does) and reseals the CRC-32C; truncated files refuse `NOVA8003` (§8.3), absent `COMPLETION` refuses `NOVA8009`; `sample == step` (sequential corpus, no shuffle). **Verification:** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` **965 passed, 0 failed** (957 + 8); `cargo test --offline -p nova-training` **17 passed** (9 + 8); `.nir` = **0**; `.nvc` outside `target/` = **0**; spec diffs vs `73af575` empty; census **357** (355 + 2 new files); `stash@{0}`/`stash@{1}` untouched; Phase 8 remains closed; nothing published |
| T-328 | P7-W5 — pre-flight memory budget planning; refusal before first step (ROADMAP Phase 7 criterion 3) | `crates/nova-training/src/budget_plan.rs` (new — `TrainingBudget` + `plan_budget_for` (one-argument, reference context 16) + `plan_budget_for_with` (context, dataset) + `preflight_reserve` against the `Process → Session → Model` path; arithmetic plan, never measurement; `overhead = 0` documented) · `crates/nova-training/src/train.rs` (extended additively — `train_with_plan()` plans before the first step; `TrainReport` gains `plan` and `ledger_final` (both `None` on the unchanged paths); `train()` untouched) · `crates/nova-training/src/lib.rs` (re-exports) · `crates/nova-training/Cargo.toml` (`nova-budget` path dependency) · `crates/nova-training/tests/budget_plan.rs` (new — 6 mandated tests) · `PHASE7_REPORT.md` v0.6 (§13 new) · `ROADMAP.md` (Phase 7 cell records P7-W5 / criterion 3 met) · `STATE.md` (this row) · `DOCUMENT_MANIFEST.md` §74 | Project-lead directive (2026-11-15): «اي» — the third Phase-7 exit criterion: the memory budget of a run is planned before it starts. **Arithmetic plan, never measurement**: parameters = the actual block sum × 4; optimizer = 2×; scratch = saved activations (83,072 el @ ctx 16) + per-step grads + transients; dataset = ids × 4; overhead 0 (a nonzero overhead would be a guess). Figures @ context 16 / id 2: parameters 1,052,416 · optimizer 2,104,832 · scratch 1,501,696 · plan 4,658,944 B (plan-only) / 4,679,136 B (with latin fixture corpus, 5,048 ids). Refusal = `NOVA4001` **before the first step**, naming the widest-to-narrowest failing level (`nova-budget`'s own `OutOfBudgetError`), parameters bitwise untouched. Nothing in the code hardcodes a hardware profile — the caller builds the `ResourceEnvelope`. **Verification:** `cargo build --offline` **0 warnings**; `cargo test --offline --workspace` **971 passed, 0 failed** (965 + 6); `cargo test --offline -p nova-training` **23 passed**; spec diffs empty vs `d96b9d3`; `.nir` = **0**; `.nvc` outside `target/` = **0**; census **359** (357 + 2 new files); `stash@{0}`/`stash@{1}` untouched; Phase 8 remains closed; nothing published |
| T-329 | P7-W6 — Phase 7 closure record + the deep code audit of `nova-training` — delivered for review, NOT accepted | `PHASE7_REPORT.md` v0.7 (final for review: §14 records the three exit-criteria verdicts — criterion 1 **Met** (loss falls over the run; determinism bitwise), criterion 2 **Met bit for bit** (resume ≡ uninterrupted), criterion 3 **Met** (arithmetic plan + refusal before first step)) — and the full per-file audit table — `crates/nova-training/examples/probe.rs` (edited: `partial_cmp().expect("no NaN in logits")` → `total_cmp`; completions re-verified byte-identical) · `PHASE7_REPORT.md` (v0.7) · `STATE.md` (this row; Phase line ← delivered for review — NOT accepted yet) · `ROADMAP.md` (Phase 7 cell) · `DOCUMENT_MANIFEST.md` §75 | Project-lead directive (2026-11-15): «اي مع فحص ملفات كود» — close Phase 7 and deliver it for review with a deep code audit. Findings, plainly: (i) one blemish fixed in `probe.rs` (unchecked NaN invariant); (ii) criterion 6 is **not met literally** — the backward path's norm/softmax/RoPE/SwiGLU/attention kernels are scalar-wise mirrors by design (P7-W2 mandate); correctness is enforced by finite differences + bitwise determinism + the bitwise resume proof; recorded in §14.3 and handed to the exit review as a recorded design decision; (iii) `train()` behavior verified unchanged since P7-W3 (diff + suite); (iv) all `unsafe` = 0; all panics infallible-by-construction and documented; user-data failures surface as `Diagnostic` (NOVA-prefixed) throughout; `stash@{0}`/`stash@{1}` untouched; no spec/ADR/§7/§15 touched; nothing published; census **359** (no files added) |
| T-330 | P7-W7 — the focused Q/A curriculum: train only on the QA/greeting block; greedy probe reported honestly | `docs/fixtures/tiny_corpus_qa.txt` (new — 144 latin + 121 arabic lines copied verbatim from P7-W3; 3431 B; 266 lines; FNV-1a-64 `0xb90dc38852bbc025`; 3431 ids) · `crates/nova-training/examples/probe_qa.rs` (new — builds id 2 from seed 20260813; trains only on the QA corpus, Adam β₁=0.9/β₂=0.95/ε=1e-8 (α=3e-3), context=16; prints loss first/last + three greedy completions verbatim + the mandated caveat) · `crates/nova-training/tests/qa_curriculum.rs` (new — 4 tests) · `crates/nova-training/tests/training.rs` (edited — temp-tokenizer names made unique per call; a pid-only shared name raced across the six parallel tests and intermittently broke the workspace gate — found by the mandated entry gate, not by the audit; no production code changed) · `PHASE7_REPORT.md` v0.8 (§15 new) · `ROADMAP.md` (Phase 7 cell records P7-W7) · `STATE.md` (this row) · `DOCUMENT_MANIFEST.md` §76 | Project-lead directive (2026-11-15): «تدريب أقسى على كتلة Q/A وحدها» — focused curriculum, honest reporting. **The result, verbatim: on this curriculum the pipeline reached an exact Q/A completion — `ما اسمك؟\n` → `اسمي نوفا-1 .` (the corpus's own answer, byte for byte). The English side did NOT land: `who are you ?\n` → `i am novar name ?\n` (right onset, collapsed tail); `hello\n` → `hi\n` (valid adjacent-greeting recall). At 2500 steps nothing matched exactly (loss 0.364); at 5000 the Arabic answer matched (loss 0.110). No code was changed to lean on the metric — results reported as observed.** Not intelligence, not understanding, not any capability; nothing published; Phase 8 remains closed; census **362** (359 + 3 new files — QA corpus, probe_qa.rs, qa_curriculum.rs) |
### Phase 1 exit criteria — evidence (W8)

The functional exit criteria of `ROADMAP.md` §Phase 1 and of the W8 brief, each as an executable
check recorded in `T-64…T-71`. **Accepted 2026-11-13 by the project lead — this section is the
evidence of that acceptance, and `PHASE1_REPORT.md` is its record.** No benchmark exists anywhere in
Phase 1; the exit criteria are functional, per ADR-0011 and §2.1.

| # | Criterion | Test | Evidence |
|---|---|---|---|
| 1 | An agent completes discover → compose → submit → observe → error using only the published catalogue | `nova-conformance/tests/agent_flow.rs::an_agent_completes_the_loop_using_only_published_ids` · `an_error_at_the_end_of_the_loop_is_structured_and_registered` | The loop ran against the published document; every id it used was verified present in `nova.capabilities/1` before the request was submitted; the error path produced `NOVA1001` and the `nova.error/1` shape |
| 2 | The capability document publishes exactly the constraints the validator enforces | `nova-conformance/tests/exit_gates.rs::criterion_2_the_document_publishes_exactly_the_enforced_constraints` | `max_control_bound`, `max_region_nesting`, `max_graph_nodes`, `max_request_bytes`, `max_events_buffered`, `data_source_max_prefetch`, `default_threads`, `min_tier` read back from the document equal `nova-capabilities::constraints`' constants used by the validator; `max_threads` is the effective `min(4, detected logical threads)` |
| 3 | Every rejection carries a registered code | `nova-conformance/tests/exit_gates.rs::criterion_3_every_rejection_the_stack_can_emit_is_registered` · `unit_test` coverage across W6/W7 | The battery collects codes from the interface-level failures (e.g. `NOVA1001`, `NOVA3005`) and validator-level failures, and asserts every one exists in the `nova-errors` registry, which is verified against `AGENT_ERROR_CODES.md` in both directions |
| 4 | The canonical form is byte-stable across 100 runs | `nova-conformance/tests/canonical_determinism.rs` · `exit_gates.rs::criterion_4_canonical_output_is_byte_stable_across_100_runs` | Same document → same bytes, 100 iterations in a row, and identical across two independently configured instances (result document and plan hash) |
| 5 | fuzzing produces no panic | `nova-conformance/tests/fuzz_corpus.rs::fuzzing_produces_no_panic_and_only_registered_codes` · `exit_gates.rs::criterion_5_fuzzing_produces_no_panic` | Seeded corpus (flips, deletions, truncations of every published seed) — zero panics; every surfaced code is registered |
| 6 | The gate or the roadmap records the outcome | `nova-conformance/tests/exit_gates.rs::criterion_6_the_exit_gate_is_recorded` · this section and `ROADMAP.md` | This section; `ROADMAP.md` Phase 1 status records W8 done and review-pending; `DOCUMENT_MANIFEST.md` and this file carry the census |

**Accepted, not thereby proved beyond the evidence.** Phase 1 is accepted as to its gates; it is not
thereby proved "production-ready", released, or capable of any performance or capability figure —
those are not produced or claimed anywhere in this phase. The benchmark engine lands in Phase 3;
ADR-0011 ratified the principle (no capability claim without a reproducible benchmark) leaving the
numeric thresholds open. The acceptance is a project-lead decision on evidence, not a statement about
performance. No throughput, speed, capacity, latency or accuracy figure is produced, published or
implied anywhere in this phase.

### T-105 Phase 3 Acceptance Record

| T-105 | Phase 3 acceptance recorded | `grep -c "Accepted" PHASE3_REPORT.md` · `grep "Accepted 2026-11-13" ROADMAP.md` · `grep "Phase 3.*accepted" STATE.md` | **3 matches** — Phase 3 formally accepted by project lead on 2026-11-13; PHASE3_REPORT.md status updated; ROADMAP.md and STATE.md reflect acceptance; Phase 4 not started |

### T-105 Phase 3 Acceptance Record

| T-105 | Phase 3 acceptance recorded | `grep -c "Accepted" PHASE3_REPORT.md` · `grep "Accepted 2026-11-13" ROADMAP.md` · `grep "Phase 3.*accepted" STATE.md` | **3 matches** — Phase 3 formally accepted by project lead on 2026-11-13; PHASE3_REPORT.md status updated; ROADMAP.md and STATE.md reflect acceptance; Phase 4 not started |

## 6. Current constraints

1. Phase 0 produced no executable code. Phase 1 produces **the organised interface only** — no NOVA IR, no engines, no kernels.
2. No capability or performance claim may be recorded as achieved without a benchmark run id; none is recorded. The Phase 1 exit criteria are functional, not numeric: the benchmark harness lands in Phase 3.
3. The research targets R-1B-4GB, R-TRAIN-4GB, R-LEGACY, R-SPEED and R-SELFHOST remain **unproven**.
4. The compiler toolchain and runtime core are Rust (`std` + `libc`); the engine and kernel language policy is open (ADR-0028, deferred to the Phase 8 gate).
5. No LLVM, PyTorch, llama.cpp or TensorFlow in any core execution path.
6. The surface language is optional and has no committed grammar.
7. Clients may not author IR; all IR enters through validation.
8. The reference machine supports AVX2 but not AVX-512; AVX-512 is out of scope for phases 1–9.
9. Exhaustion of memory cannot be prevented in general — only budgeted, detected, degraded and failed safely.
10. **Phase 1 = organised interface only; no NIR and no engines.** No IR module, no tensor/inference/training engine, and no benchmark result may be produced or claimed in Phase 1. The `nova-ipc` transport is an **optional, non-normative extension** (ADR-0015, unratified) and carries no authority over the interface semantics.
11. Rust `std` only in Phase 1: the workspace has **zero external dependencies**, and `libc` is deliberately not used — the hardware profile is read through `/proc` and `std::arch`. A dependency may be admitted only with a recorded decision (ADR-0010 §2.2, §2.4).
12. A decision may not be changed without a new ADR plus a matching specification update; a ratified ADR is never edited to contradict its own header.
13. **Deterministic Semantics** and **Reproducible Execution** are distinct and are never merged or conflated; neither is ever claimed in the stronger absolute form.
14. **The canonical form is a pure function of its value.** It reads no clock, no random source, no environment variable and no address. Object keys are ordered by their UTF-8 bytes, never by insertion order and never by hash order (ADR-0024). Any future change to the canonical rules is a **major** schema change, not an edit.
15. **A rejection is a registered code.** Every diagnostic names a code published in `AGENT_ERROR_CODES.md`, and its severity and stage are taken from that registry rather than from the call site. The registry is verified against the document by test, in both directions, so the two cannot drift.
16. **The document is the authority, the code is its mirror.** `AGENT_ERROR_CODES.md` and `STRUCTURED_REQUEST_SCHEMA.md` were not edited in Phase 1, because W3 found no contradiction in them. Where the documents leave a question open, the question is recorded as an open issue rather than answered by inventing a rule.
17. **A budget refusal is a value, not an abort.** The hierarchy is `process → session → model → layer → operation`; a reservation is granted only if every level on the path can accommodate it, and it is taken before the work starts. A refusal names the failing level, the requested bytes, the available bytes and the path, and carries a registered code — `NOVA4001` for a session-or-above overrun, `NOVA4021` for an operation-level charge. **No `unsafe` abort, no `panic`, and no claim that memory exhaustion can be prevented** — only that an over-budget request is refused safely and structurally. Phase 1 implements **no allocator and no memory engine**: `reserved_bytes` is an accounting figure, not a resident-set measurement.
18. **The capability catalogue is authoritative.** An operation, type or constraint an agent uses must appear in the capability document it received; anything else is rejected. The catalogue states what an operation **needs** and what it can **produce**; it claims no implementation, no measurement and no speed. `mem_bytes_hint` and `scratch_bytes_hint` are **hints for early budget estimation**, not guarantees and not measurements.
19. **The hardware profile is detected, never assumed.** Every figure in the capability document's `hardware` section comes from `std::arch`, `/proc` or `/sys`. A figure that cannot be detected is **absent** (`null`), never guessed, and a machine that matches no published profile is `UNKNOWN` — attributing another machine's specification to this one would be a false claim. `.nir` remains **non-writable for clients** (ADR-0013): agents read an IR module, they never author one.
20. **A benchmark identifier is published only if it appears verbatim in `BENCHMARK_PLAN.md`.** The catalogue names the seven published group namespaces and the two identifiers the plan spells out; no identifier was synthesised, and no benchmark result, throughput or peak-RSS figure is claimed anywhere in Phase 1.

## 1.2.2 Qwen2.5-1.5B (NOVA-1) native integration — the NOVA-1 addendum (2026-11-16)

**Status: units 1–7 executed; NOT accepted; nothing published; Phase 8 remains closed.** This section records what is done, what remains, and the open errors, per the standing rule. The final evidence and acceptance-style decision live in `QWEN_NATIVE_INTEGRATION_REPORT.md` (created when the report lands) — everything here is subordinate to it.

| Unit | Delivered | Status |
|---|---|---|
| 1 — Repository & model audit | `QWEN_INTEGRATION_AUDIT.md` (facts verified on disk; parameter count 1,543,714,304; 338 tensors; 16 GB disk/11 GB RAM budget recorded); disk capacity measured before any conversion | **Done 2026-11-16** |
| 2 — Tensor mapping & format design | `QWEN_INTEGRATION_DESIGN.md` · `decisions/ADR-0031-qwen2p5-native-integration.md` (**REV1 ratified for NOVA-1**, D-06 2026-12-06) · architecture id **3** ratified for NOVA-1 (ADR-0031 REV1) | **Done 2026-11-16** |
| 3 — Safetensors→`.nvm` converter | `safetensors.rs` (reader obligations checked; header via in-tree `json_lite`), `nvm_write.rs` (exact writer; streaming; CRC-32C everywhere), `qwen2p5.rs` (338-tensor contract; injective name mapping; unit tests), `bin/nova_convert.rs` — output `NOVA-1/model.nvm` (3,087,487,056 B): **338/338 payloads byte-exact** vs source; parameter count 1,543,714,304; per-tensor CRC32C verified by the canonical reader | **Done 2026-11-16** |
| 4 — Native architecture support | Engine id 3: `RealModel::load` two-pass streaming (validated image dropped; ≈6.2 GB F32 model); F16→F32 decode at load; Q/K/V **biases** required & loaded; attention scale `1/√head_dim` (not hard-coded); per-architecture RoPE θ (`QWEN_ROPE_THETA` = 1e6); **rotate-half** RoPE + **`silu(gate)·up`** SwiGLU for id 3 (fixture semantics kept for id 2) | **Done 2026-11-16** — found and fixed 5 defects by the integration's own review (RoPE pairing, SwiGLU order, hard-coded 0.25 scale, Q/K/V bias absence in the decode path, 1 GiB reader section cap) |
| 5 — Tokenizer | **Native Qwen2 BPE** in-tree: NFC (Hangul algorithmic, 19,553 pinned vectors), the file's exact pretokenizer regex matched by a hand-written matcher (no regex engine), 151,387 merges resolved & validated at load, byte-level table, 22 added tokens matched literally longest-first; lossless round-trip on the Arabic/English/chat corpus; embedding-only ids 151665–151935 refused with a named error | **Done 2026-11-16** |
| 6 — Native inference | Chat-format prompt → Qwen2Tokenizer → `generate_real` (paged KV cache, COW, prefix sharing) → decode → bytes. English: **`The capital of France is Paris.` + `<|im_end|>`** (EOS honoured; deterministic ×3). Arabic (after a server restart interrupted the first run): **`عاصمة فرنسا هي باريس.<|im_end|>`** (EOS honoured; 12 decode steps; identical meaning) | **Done 2026-11-16** — Arabic verified; KV-cache numeric equivalence recorded as open U-4/D-2 in the report |
| 7 — Verification & measurements | Suite: **1007 passed, 0 failed** (975 baseline + 32 new; re-verified after the example edit). Load ≈ 33 s; peak RSS ≈ 7.9 GB; forward T=1 ≈ 12.9 s; decode ≈ 59–71 s/token under sustained load on HP-SKY (i5-7200U; probable thermal throttling; **local observation, never published, never a claim**). `.nvm` byte-determinism: two independent conversions are byte-identical (sha256 `5ec226f0043305f2f840a43b18924ff66da0fedd7963c863b89a55141b8a8dae`) | **Done 2026-11-16** — KV-cache numeric equivalence at id 3 stays open (U-4) |

**Remaining / next:** finish the report (`QWEN_NATIVE_INTEGRATION_REPORT.md` — final acceptance-style ruling by the project lead, not by this unit); ratify ADR-0031 (id 3) and the 8 GiB reader-policy note on the large-model path; review the working tree (no commits were created by this unit); `.gitignore` keeps `NOVA-1/` out of history (`*.nvm` too — `model.nvm` is never committed).

**Open errors / divergences (honest record):**

| # | Item | Status |
|---|---|---|
| D-1 | Decode ≈ 59–71 s/token vs ≈ 13 s one-shot — cause not established (thermal throttling plausible on the 15 W part); **not** investigated further in this delivery | Recorded; unmeasured claim refused |
| D-2 | Interleaved-RoPE / SwiGLU fixture semantics initially selected for id 3 produced deterministic gibberish; fixed in both forward paths; id 2 unchanged and bitwise-consistent with its earlier tests | Fixed + pinned by tests (argmax agreement, both paths) |
| D-3 | No cross-engine numerical verification exists anywhere in this delivery; correctness rests on the in-tree checks enumerated in `QWEN_INTEGRATION_DESIGN.md` §7 | Recorded constraint |
| D-4 | 271 embedding-only token ids (151665…151935) are unreachable from text; no decode/encode path touches them by construction | Documented |
| D-5 | NOVA-1 quality/fine-tuning objective/safety — unknown and unassessed; **no claim made, nothing published** | Recorded |
| D-6 | generation_config sampling (temp 0.7 / top-p 0.8 / top-k 20 / repetition penalty 1.1) — recorded; greedy decoding used in probes | Recorded |
| D-7 | Phase 7 acceptance is untouched by this addendum; Phase 8 remains closed; id 3 ratified for NOVA-1 (ADR-0031 REV1, D-06 2026-12-06) | Recorded |

## 1.2.3 Competitive Readiness & Native Platform Evolution — NOVA-VER-001 audit, then Gates 0–2 (2026-11-16/17)

**Status: Gate 0 (audit) and Gate 1 (plan) delivered; Gate 2 (R1 — `nova` CLI) delivered and stable; Phase 8 remains closed; Phase 7 remains delivered for review, NOT accepted; ADR-0031 was Proposed/unratified at the time (superseded 2026-12-06 by REV1, D-06).** Nothing in this section accepts anything.

| Gate | Delivered | Evidence |
|---|---|---|
| 0 — Verification audit | `NOVA_FULL_VERIFICATION_AUDIT.md` (independent re-verification, **this cycle**: KV-cache equivalence **bitwise 0.0 on 26 positions — U-4 closed**; EN+AR generation reproduced byte-identical, deterministic; suite re-run **1007/0**; 338/338 weights byte-exact re-proven; third independent conversion byte-identical `sha256 5ec226f…`) | Audit document §2–§18 |
| 1 — Competitive matrix + roadmap | `NOVA_COMPETITIVE_READINESS.md` (sources dated 2026-11-16: Ollama, LM Studio, llama.cpp, LocalAI, vLLM — product classes separated; NOVA matrix cells each carry evidence) · `NOVA_PRODUCT_ROADMAP.md` (six phases R1–R6 + R7/R8; five biggest gaps ranked: performance → runner/registry → quantization → REST/streaming → structured output/tools) · `NOVA_PRODUCT_ARCHITECTURE.md` (target layering: nova CLI → nova-api → nova-runtime → nova-engine → nova-tensor → nova-models → nova-core; hard identity guardrails) · `NOVA_PERFORMANCE_BASELINE.md` (fresh measurements: load 32.0 s, RSS peak 7.9 GB, forward T=1 21.5 s, T=26 91.9 s, EN 432.2 s/8 tok, AR 525.3 s/13 tok, **not a benchmark**) | 4 new documents |
| 2 — First unit (R1 — `nova` CLI) | `crates/nova-cli/` (new, **zero external dependencies**, binary `nova`): `nova info` (platform/engine summary, PROVISIONAL ids stated) · `nova models list [dir]` (scan `*.nvm`, CRC-verify each via the canonical reader, print arch/geometry/params/dtype/size/**OK|FAIL**; exit 1 on any failure) · `nova models inspect <file>` (full verified inventory: format, toolchain, ARCH_DESC, per-section CRC32C table, `integrity: OK`) — every output path exercised by **8 new integration tests** (`CARGO_BIN_EXE_nova`); corrupt-file behaviour verified (exit non-zero, `NOVA8xxx` code printed, honest FAIL row) | `cargo test --offline -p nova-cli` **8/8** · workspace suite **1015/0** · `nova-core --test boundary` **10/10** · real model: `nova models list NOVA-1` → `OK model.nvm arch=3 blocks=28 heads=12/2 d_head=128 ffn=8960 vocab=151936 params=1543714304 tensors=338 dtype=f16×338` · `nova models inspect NOVA-1/model.nvm` → integrity OK (header + all sections + every tensor CRC32C) |

**Remaining / next (in roadmap order, none started):** R2-1 (pre-transpose weights at load; bitwise-equivalence proof required) → R2-2 (GEMV-specialised decode) → R3 (REST/SSE) → R4 (quantization, INT8 first) → R5/R6/R7 → R8. **None of these is authorised; each opens only on the project lead's explicit order.**

**Open errors / notes:**

| # | Item | Status |
|---|---|---|
| P-1 | R1's `models list` hashes each model once per invocation (the reader has no header-only fast path by design — integrity is always paid for, never cached as a claim) | Documented design choice; acceptable for R1; revisit at R1-bis only with a lead decision |
| P-2 | `nova` exits 1 when any `.nvm` fails verification in `models list` | Deliberate (scripts must see failure); documented in `--help` |
| P-3 | No `nova run`/`nova chat`/`nova server` in R1 — tracked as R2-dependent in the roadmap | Deliberate scope cut |
| P-4 | id 3 ratified for NOVA-1 (ADR-0031 REV1, D-06 2026-12-06); ARCH_DESC id 3 unchanged; ADR-0031 was pending at the time (superseded by REV1 ratification) | Historical row; broader compatibility still unverified |
| P-5 | Phase 7 not accepted; Phase 8 closed; no new acceptance in this unit | Recorded |
| P-6 | Workspace Cargo.toml gained exactly one member (`crates/nova-cli`); no existing manifest touched; no API changed | Diff review: 1 line in `Cargo.toml` |

## 1.2.4 R-1 — Pre-transpose weights during model loading (2026-11-17)

**Status: delivered for review — NOT accepted.** One unit only: move the 197 weight-matrix transposes from every forward call into a single pass at load. No kernel, format, tokenizer, dispatcher, or phase-status change. Nothing else started.

| Item | Result |
|---|---|
| Scope | `nova-engine::real_forward.rs` + `real_generate.rs` only — loader builds transposed operand `b` once; forward/generate consume stored layouts; `transpose_f32` removed from all 18 weight call sites; 2 activation sites (`kh_t`) kept; scalar reference flipped to `b_is_transposed=false` with **bitwise-identical output** |
| Measured | Forward T=1: **3.3–4.3 s** (from 13.7–21.5 s) · T=4: **10.8–12.9 s** (from 18.6–27.6 s) · EN end-to-end **134 s** (from 432–631 s) · AR **151 s** (from 525–821 s) · load **+7–9 s** (pre-transpose paid once) · RSS +0.4–0.7 GB steady (embed_t only; other weights stored transposed instead of row-major) |
| Numerical | T=1/T=4 dispatched logits **SHA-256 identical** pre/post; scalar reference identical; argmax 8948 stable; **EN and AR ids byte-identical**; EN/AR determinism preserved; KV equivalence unchanged |
| Suite | **1017/0** (1015 + 2 new white-box layout tests in `r1_layout_tests` asserting each stored tensor equals a direct transposition of the source payload) |
| Residual | load regression +7–9 s per process; `embed_t` +934 MB steady; activation `kh_t` still per token; scalar-in-matmul GEMM untouched (R-2 territory) |
| Open | R-1 acceptance is the project lead's ruling — this unit accepts nothing, opens nothing, changes no phase |

## 1.2.5 R-2 — Native SIMD GEMM/GEMV engine (2026-11-17)

**Status: delivered for review — NOT accepted.** One unit only: real AVX2/SSE2 GEMM + GEMV kernels in `nova-tensor`, runtime dispatch (AVX2 → SSE2 → scalar) inside the existing `gemm_blocked`/`gemv_blocked` entry points; `nova-engine` consumes them unchanged. No format/tokeniser/kernel-of-record/ADR/Report/Phase changes.

| Item | Result |
|---|---|
| Kernels | `avx2.rs::avx2_gemm_f32/avx2_gemv_f32` and `sse2.rs::sse2_gemm_f32/sse2_gemv_f32` — real `__m256`/`__m128` intrinsics, k-ascending per lane, no FMA, no horizontal reduction, `loadu/storeu`, scalar tail for non-multiple-of-4/8 `n` |
| Dispatch | `gemm_blocked`/`gemv_blocked` dispatch AVX2 → SSE2 → scalar tile path (unchanged); `m == 1` routes straight to the GEMV-shaped kernel; the m>1 path vectorises per row |
| Measured | Q/K/V/O (1536², m=1): **1.68 ms** (scalar 11.6) · gate/up (1536×8960): **8.53 ms** (30.0) · down (8960×1536): **17.2 ms** (94.0) — 3.5–6.9× · **max abs diff vs scalar reference = 0.0 bitwise** · EN/AR ids byte-identical · T=1 **1.4 s** (from 4.2) · EN **51.9 s** · AR **61.1 s** · suite **1020/0** (+3 new bitwise kernel tests) · no R-1 regression · KV-cache bitwise equivalence intact |
| Files | `crates/nova-tensor/src/{avx2.rs, sse2.rs, blocking.rs}` · `crates/nova-tensor/tests/gemm_simd.rs` (new) · `NOVA_R2_SIMD_REPORT.md` · `NOVA_R2_PERFORMANCE_COMPARISON.md` · `STATE.md` |
| Open | R-2 acceptance is the project lead's ruling; R-3+ not started; Phase 8 closed; Phase 7 not accepted; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06) |

## 1.2.6 R-3-A — Decode Scratch Workspace (2026-11-18)

**Status: delivered for review — NOT accepted.** One unit only: a per-session reusable decode workspace (`DecodeScratch`) for the autoregressive decode path, plus a buffer-reusing RMSNorm entry point in `nova-tensor`. No format/tokenizer/loader/KV-cache/SIMD/thread-pool/ADR/gate changes.

| Item | Result |
|---|---|
| What | `crates/nova-engine/src/scratch.rs` — `DecodeScratch` (per-session, owned, no global state) threaded through `generate_real` → `run` → `step_position`; every hot buffer of the decode path reused (`h_a` residual chain in-place, projections, RoPE angles/cos/sin hoisted once per position, rotate-half results, attention slices/scores, RMSNorm broadcasts via new `nova_tensor::dispatch_rms_norm_into`/`RmsNormScratch`); `forward` (prefill) untouched; `forward_scalar_reference` untouched |
| Numerical | EN/AR ids **byte-identical to R-2** · dispatched vs reference **max abs diff = 0.000000e0** · argmax agreement true · KV-cache equivalence green · determinism green · suite **1023/0** (+3 new unit tests) |
| Memory | workspace ≈ 145 KB reserved + ~1.5 KB/position context growth (monotonic, freed at session end); ≈ −94% per-token const-size allocations vs R-2 (static estimate — **counts not instrumented**); **no RSS/wall-clock claim** |
| Known | prefill path unchanged; softmax/SwiGLU outputs kept fresh by design (kept, documented); run-to-run host noise ±10–15%; see `NOVA_R3A_DECODE_SCRATCH_REPORT.md` §14 |
| Files | `crates/nova-engine/src/{scratch.rs, lib.rs, real_generate.rs, real_forward.rs}` · `crates/nova-tensor/src/{dispatch.rs, lib.rs}` · reports `NOVA_R3A_DECODE_SCRATCH_REPORT.md`, `NOVA_MODEL_SCALING_STRATEGY.md` · this record |
| Open | R-3-A acceptance is the project lead's ruling; R-3-B not opened; scaling roadmap (`NOVA_MODEL_SCALING_STRATEGY.md`) is a plan, nothing built; Phase 8 closed; Phase 7 not accepted; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); nothing committed |

## 1.2.7 R-3-B — Session Lifecycle & Memory Reuse Verification (2026-11-18)

**Status: delivered for review — NOT accepted.** Verification unit for R-3-A's `DecodeScratch`. Zero production-source changes; only two new test files (`crates/nova-engine/tests/scratch_lifecycle.rs`, `crates/nova-tensor/tests/rms_norm_into.rs`) plus reports. No commit; R-3-A acceptance unchanged.

| Item | Result |
|---|---|
| Ownership/lifecycle | workspace created once per session (line 382, after cache attach), dropped with the frame; no statics/Rc/unsafe/thread_local; early-error path balanced by `KvCache::drop` (ledger zeroed) |
| Reuse correctness | every reused buffer fully rewritten before read (audited); capacity monotonic, never shrinks (unit tests); fresh workspaces zero-capacity; independent instances never alias (sentinel test); **one defect found**: `dispatch_rms_norm_into` moves a freshly allocated vector into `out`, dropping the caller's buffer — `hn`/`hn2`/`h_f` capacities NOT retained (DEF-R3B-001, minor, bitwise-zero impact, proposed one-line remedy, NOT applied) |
| Isolation | sequential sessions VERIFIED (fixture + real model EN→AR); budget-refused session leaves no residue; **concurrent sessions NOT VERIFIED** — `RealModel` is `!Sync` (`RefCell<PrefixCache>`); dual-model experiment infeasible on this host; no design exists |
| Numerical | EN/AR ids byte-identical; max abs diff 0.0; argmax 8948 agree; KV-cache equivalence green; RMSNorm `_into` bitwise vs reference incl. ForceScalar tier |
| Memory | peak RSS 7.01–7.02 GB across repeated probes; no growth across sequential sessions; context growth ≈1.55 KB/position (monotonic, released at drop) |
| Suite | **1033/0** (1023 + 10 new verification tests); boundary green; no regressions; no test weakened |
| Reports | `NOVA_R3B_SESSION_LIFECYCLE_REPORT.md` (18 sections) · `NOVA_R3B_SCALING_READINESS.md` (per-axis readiness: multi-session READY, different dims READY-with-burden, concurrency NOT READY, large models NOT IMPLEMENTED) |
| Open | R-3-A acceptance = lead's ruling; DEF-R3B-001 remedy = future authorized unit; allocation counts remain static estimates (NOT instrumented); Phase 8 closed; Phase 7 not accepted; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no R-4 |

## 1.2.8 R-3-B-FIX-001 — RMSNorm In-Place Buffer Reuse (2026-11-18)

**Status: delivered for review — NOT accepted.** Closes DEF-R3B-001 (found by R-3-B). Scope: `dispatch_rms_norm_into` only. No equation/kernel/tier/dispatch/layout/KV/arena change; one-line-class fix extended where construction required it (kernel `_into` twins — bodies moved, not re-implemented).

| Item | Result |
|---|---|
| Fix | `dispatch_rms_norm_into` no longer creates `scaled`/`out_vec` temporary vectors; `x * scale` is reused in `RmsNormScratch` (now 3 buffers); the Div writes **directly into the caller's `out`** via new `dispatch_arith_into` (same `select_tier`, same kernels, same error mapping); `dispatch_arith` delegates to the same inner (cannot diverge); `avx2_arith_f32_into`/`sse2_arith_f32_into` are the moved kernel bodies; boundary test (`unsafe` confinement) green |
| Capacity | Test A (pointer+capacity stable on repeat) — red pre-fix, green now · grow-then-stabilise (Test B) · shrink-keeps-capacity + no stale tail (Test C) · dirty sentinel fully overwritten (Test D) · boundary errors identical to reference (Test E) · broadcast capacity constant over 10 calls |
| Numerical | **bitwise identical** (Auto + ForceScalar + wide-value sweep, `to_bits`) · T=1 max abs diff **0.0** · argmax 8948 agree · EN/AR ids byte-identical · KV-cache equivalence green |
| Microbench | 1×1536 norm: 5514 → **3289 ns/call (~1.7×, 20k iters, this host)** — kernel-level only; **model-level effect below noise; none claimed** |
| Suite | **1039/0** (1033 + 6 new stability tests; 4 existing RMSNorm tests extended to the stronger contract) |
| Memory | ~114 fewer temporary Vec drops/token on the norm path (structural, not instrumented); peak RSS 7.02 GB unchanged |
| Files | `crates/nova-tensor/src/{avx2.rs, sse2.rs, dispatch.rs, lib.rs}` · `crates/nova-tensor/tests/rms_norm_into.rs` · `NOVA_R3B_FIX001_RMSNORM_REPORT.md` · this record |
| Open | R-3-A / R-3-B / R-3-B-FIX-001 are all delivered-not-accepted; acceptance = project lead; no R-4; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); Phase 8 closed; Phase 7 not accepted |

## 1.2.9 R-3 Final Acceptance Review + R-4 Model Loading Investigation (2026-11-18)

**Status: R-3 review DELIVERED — R-3 still delivered-not-accepted · R-4 is investigation only — nothing optimized, nothing implemented.** Read-only audits + measurement harnesses outside the repo. No source code changed; no commit; acceptance = project lead.

| Item | Result |
|---|---|
| R-3 acceptance audit | **READY WITH DOCUMENTED LIMITATIONS** (§11): R-3-A/R-3-B/FIX-001 re-verified against code and fresh runs — workspace-once-per-session, capacity retained, pointer stable, bit-exact numerics (EN/AR ids identical, max abs diff 0.0, argmax 8948), suite **1039/0** matched exactly, git integrity intact; limitations: concurrency NOT VERIFIED (`RealModel: !Sync`), allocation counts are estimates, model-level gain of FIX-001 unproven, prefill untouched |
| R-4 measured (this host) | load median **≈ 38.2 s** (39.0/37.0/38.2) · `fs::read` 2.47 s · CRC32C software byte-loop **8.53 + 8.49 s** (two passes, ~360 MB/s) · FNV-1a **4.16 s** · F16→F32 **≈ 7.7 s** (1.92 s measured per quarter) · R-1 transposes **≈ 4.3 s** (extrapolated) · model.nvm **2.88 GiB**, sha256 `5ec226f0…dade` intact |
| R-4 bottleneck | **verification-CPU-bound (software CRC+FNV ≈ 21 s ≈ 55% of load)**; not disk, not parser, not conversion |
| R-4 recommendations | U1 single-pass payload verification (fuse section+tensor CRC walks, checks unchanged) ≈ 8.5 s · U2 FNV fold-in (same order/value) ≈ 4.2 s · U3 hardware CRC32C — needs lead boundary-policy ruling (new `unsafe` in nova-ir) ≈ 14–16 s · U4 SIMD F16 unpack ≈ 4–6 s · U5 parallel verify (last) · **no integrity check removed or weakened in any proposal** |
| Reports | `NOVA_R3_FINAL_ACCEPTANCE_AUDIT.md` · `NOVA_R4_MODEL_LOADING_INVESTIGATION.md` · `NOVA_R4_MODEL_LOADING_RECOMMENDATIONS.md` |
| Open | R-4-U1 not started — needs lead's order; concurrency NOT VERIFIED; Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no R-5; nothing committed |

## 1.2.10 R-4-U1 — Single-Pass CRC32C Verification (2026-11-18)

**Status: delivered for review — NOT accepted.** One unit: the embedded-weights payload is walked **once** — per-tensor CRC32Cs are computed in the same pass and each mandatory section CRC is derived by exact GF(2) combination (`crc32c_combine`, reflected Castagnoli, RFC 3720-style algebra). **No check removed; no value, polynomial, order, code or message changed; legacy two-pass path preserved verbatim as fallback + reference.**

| Item | Result |
|---|---|
| Math proof (real container) | fold of 338 tensor CRCs reproduces WEIGHTS CRC **bit-exact** (`0x67b7c215`) · per-tensor 338/338 vs declared · 4096-byte exhaustive boundary splits · 64-segment associativity fold · two-segment sanity |
| Integrity contract | `NOVA8004` section-first priority, table order, then tensor compare in directory order (same loop position, same message) · unknown optionals never read · fallback to verbatim legacy on overlap/foreign/out-of-file/truncated ranges |
| Measured (this host, n=5, warm) | load **31.1 s median** (29.1/30.1/31.1/33.9/34.5) vs **38.2 s** before · CRC phase ≈ 17.0 s → **≈ 9.1 s** (−7.9 expected; −7.1 observed) · peak RSS unchanged (6.4–7.0 GB) |
| Numerical | EN/AR ids byte-identical · max abs diff 0.0 · argmax 8948 agree · top-5 identical · KV-equivalence green |
| Suite | **1051/0** (+4 combine tests, +8 fused-verify tests); corruption suite green; boundary green |
| Files | `crates/nova-ir/src/{crc32c.rs, lib.rs}` · `crates/nova-models/src/{lib.rs, nvm.rs, fused_crc.rs}` · reports `NOVA_R4_U1_CRC32C_REPORT.md`, `NOVA_R4_U1_PERFORMANCE_COMPARISON.md` · this record |
| Open | R-4-U1 acceptance = project lead; R-4-U2 (FNV fold) not started; R-4-U3 (hardware CRC32) unauthorized (unsafe policy); fallback-path fixture coverage = PARTIALLY VERIFIED; Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no commits |

## 1.2.11 R-4-U1-FIX-001 — CRC32C Fallback Path Verification (2026-11-18)

**Status: delivered for review — NOT accepted.** Verification unit: the legacy (two-pass) CRC path R-4-U1 falls back to is now proven **end-to-end through the production reader** on tiny reproducible NVM fixtures. **Zero production changes** — tests + report only.

| Item | Result |
|---|---|
| Fixtures | 16 new tests in `crates/nova-models/tests/fallback_verification.rs` — walkable (A/B/H/I/J/K) and forced-legacy geometries: overlap (NOVA8005), payload in OPTIONAL section (accept), straddle across mandatory sections (accept), out-of-file (NOVA8003), offset+size overflow (NOVA8006), rank 0/9 with resealed TENSORS (NOVA8005), tensor-count mismatch (NOVA8005), truncated file (NOVA8003), corrupt gap/META/WEIGHTS bytes (NOVA8004 section-first, identical to old reader) |
| Error contract | priority preserved everywhere compared (section-first, table order, then directory order) · message shapes unchanged · byte-flip without reseal correctly yields NOVA8004 before semantic checks (matches old reader) · overlapping ranges + valid CRCs correctly reach NOVA8005 overlap (CRC-before-overlap priority matches old reader) |
| Equivalence | accepted fixtures: tensor/section CRCs == direct `crc32c` to the full 32 bits · EN/AR ids byte-identical · max abs diff 0.0 · peak RSS 7.02 GB · sha256 `5ec226f0…dae` intact · load 28.1 s this run (background load ≈ 4.7) |
| Suite | **1067/0** (1051 + 16 fallback fixtures); corruption suite green; no regression |
| Limitations | path attribution PARTIALLY VERIFIED (no production probe — forbidden; geometry + outcome equivalence used); overlap fixture is intentionally CRC-valid (priority contract); no real-model fallback fixture exists (R-4-U1 fixtures make the real model walkable — fused path) |
| Open | acceptance = project lead; R-4-U2/U3 unopened (U3 needs unsafe policy); Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no commits |

## 1.2.12 R-4-U2 — FNV-1a Single-Pass Integration Investigation (2026-11-19)

**Status: delivered for review — investigation only. Nothing implemented.** Read-only audit + scratch measurements outside the repo. No source code modified; acceptance = project lead.

| Item | Result |
|---|---|
| Exact FNV scope (measured) | tensor payloads in **directory order** — replicated **bit-exact** (`0xa1cac064b557c604` reproduced twice: directory order 4.68 s, offset order 4.50 s — same value; the two orders coincide for this file) · scope = exactly the 338 tensors; metadata not hashed; gaps not hashed |
| Compatibility with R-4-U1 fused walk | **Compatible under one gate:** directory order == offset order (verified on the real file, programmatically) — the fold feeds **one continuous FNV state** in the same loop; **per-tensor FNV + combine is algebraically impossible** (FNV is not linear) and is explicitly rejected · fold must refuse and fall back to the standalone pass when the gate fails (unsorted directory, overlap, foreign payloads — all covered by the fallback decision matrix) |
| Prototype (scratch, RFC 3720-verified CRC) | combined single walk **9.28 s** (338/338 CRCs match declared; FNV exact) vs separate CRC 8.68 s + FNV 4.08 s → **expected net saving ≈ 3.5–4.5 s** (~13% of load) — measured components; **not a measured model-level claim** |
| Verdict | **SAFE TO IMPLEMENT WITH CONSTRAINTS** (single fold inside the fused walk; fallback for order-violating files; `weights_fingerprint` kept for fallback/reference; no FNV algorithm change; no CRC/NOVA8004/U1 change). Strategy C (fold into fs::read) rejected; Strategy B recommended |
| Reports | `NOVA_R4_U2_FNV_INVESTIGATION.md` (20 sections) · `NOVA_R4_U2_FNV_RECOMMENDATIONS.md` (U2-IMPL design + acceptance criteria) |
| Open | R-4-U2-IMPL not started — needs lead's order; R-4-U3 not authorized (unsafe policy); Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no commits; nothing published |

## 1.2.13 R-4-U2 — FNV-1a Folded into the CRC32C Verification Pass (2026-11-19)

**Status: delivered for review — NOT accepted.** One unit: the standalone FNV-1a fingerprint walk (~4.1–4.7 s) is eliminated; the hash is computed inline in the single verification pass. Zero format/algorithm/Model-ID/KV-cache changes.

| Item | Result |
|---|---|
| Fold | one continuous FNV-1a-64 state (basis `0xcbf29ce484222325`, prime `0x100000001b3`, wrapping, directory==offset order gated by new `ranges_are_offset_monotone`) feeds inside the fused walk; per-byte CRC step shared via new `nova-ir` primitives (`crc32c_step`/`crc32c_finish`/`RAW_CRC_INIT`, `#[inline]`, no `unsafe`) |
| Fallback | unsorted/non-monotone directory → legacy path + standalone `weights_fingerprint` verbatim (fixture-proven: shuffled-directory container loads; fingerprint == standalone exactly; the two orders hash differently) |
| Verified | real model fingerprint through production path = **`0xa1cac064b557c604`** · WEIGHTS CRC `0x67b7c215` · 338/338 tensor CRCs · suite **1074/0** (+7) · EN/AR ids byte-identical · max abs diff 0.0 · argmax 8948 · RSS 6.97 GB band unchanged |
| Performance | FNV walk **structurally eliminated** (~4.1–4.7 s of work removed); integrity ≈ 13.2–13.8 s → **≈ 9.3 s**; model load 30.3–30.6 s this session vs 28.1–31.1 before — within ±10–20 % host noise (load avg ≈ 6.7); **no end-to-end claim beyond noise** |
| Files | `crates/nova-ir/src/{crc32c.rs, lib.rs}` · `crates/nova-models/src/{fused_crc.rs, lib.rs, nvm.rs}` · `crates/nova-engine/src/real_forward.rs` · report `NOVA_R4_U2_IMPLEMENTATION_REPORT.md` · this record |
| Open | acceptance = project lead; R-4-U3 not authorized (unsafe policy); Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no commits; model-level speed unproven on this host |

---

## 2. Expansion — NOVA-AI Grand Engineering Expansion (Phase A–B)

**Source:** `docs/EXPANSION/MASTER_ARCHITECTURE.md` (NOVA-EXP-ARC-001, v0.1) and
`docs/EXPANSION/MASTER_ROADMAP.md` (NOVA-EXP-RM-001, v0.1). These are **designed
only** — no phase is accepted, and no ratified Phase 0–6 work is modified.

### 2.1 Phase A — Project Expansion Audit (Designed)

**Entry gate:** none (audit itself). **Exit gate:** passed.

| Item | Result |
|---|---|
| Repository state verified | branch `feat/phase1-agent-interface` @ `d42c8e2` (F-4/F-5); 2 stashes preserved; working tree carries uncommitted F-6/F-7/F-11 prototype + warning fixes |
| Compiler warnings | eliminated across the whole workspace (12 files); `cargo test --workspace --no-run` → **0 warnings** |
| F-6/F-7/F-11 prototype integrated | `avx2_f16.rs`, `sse2_f16.rs`, `dispatch.rs` (`dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32`/`select_f16_tier`), `simd.rs` (`f16c_available`), `real_forward.rs` F16 GEMM dispatch, `blocking.rs` unified single-chain accumulation, `tests/f16_dispatch.rs` (18 bitwise tests incl. K>256, exotic patterns, NOVA6004 refusal), `unsafe_boundary.rs` extended to 4 kernel modules |
| Whole-workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** (baseline preserved; F-4/F-5 default + rollback feature both green) |
| Documents created | `docs/EXPANSION/MASTER_ARCHITECTURE.md`, `docs/EXPANSION/MASTER_ROADMAP.md` (domains A–G, maturity scale Designed→Accepted, absolute constraints) |

### 2.2 Phase B — Runtime Foundation, unit B-1 — `nova-mem` (Implemented, Built, Tested)

**Entry gate:** Phase A exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New crate | `crates/nova-mem/` (`Cargo.toml`, `src/lib.rs`, `tests/residency.rs`); added to workspace members; zero external dependencies; `#![forbid(unsafe_code)]` |
| `ResidencyTier` | `Hot` / `Warm` / `Cold` |
| `ResidencyLedger` | per-tensor tier + resident/allocated bytes, backed by `nova-budget::Ledger`; pre-flight reservation before any tier change; eviction releases budget; `NOVA4001` refusal on over-budget |
| `ResidencyPolicy` | hot/warm ceilings, warm pressure fraction, default eviction priority |
| Tests | `cargo test -p nova-mem` → **11 passed, 0 failed** (6 unit + 5 integration) |
| Warnings | 0 |
| Next unit | B-2 streaming tensor loader — **COMPLETE (see §2.3)** |

### 2.3 Phase B — Runtime Foundation, unit B-2 — Streaming Tensor Payload Loader (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-1 exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New crate modules | `crates/nova-mem/src/streaming.rs` (`StreamingTensorReader<R: Read + Seek>`, 64 KiB bounded chunks, incremental CRC-32C), `crates/nova-mem/src/guard.rs` (`BudgetReservationGuard`, RAII release) |
| Engine integration | `RealModel::stream_tensor_payload` in `crates/nova-engine/src/real_forward.rs` — wires reader + `ResidencyLedger` + `BudgetReservationGuard` |
| Boundary conformance | No `std::fs::File` in source (generic `Read + Seek`); `nova-core` boundary test green |
| `nova-mem` tests | `cargo test -p nova-mem` → **19 passed, 0 failed** (13 unit + 6 integration: streaming reader) |
| `nova-engine` tests | `cargo test -p nova-engine --test streaming_loader` → **8 passed, 0 failed** (F16/F32/multi/large/truncated/CRC/budget/release) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B2_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B2_STREAMING_LOADER.md`; Evidence: `$NOVA_EVIDENCE_DIR/B2/` |
| Next unit | B-3 adaptive weight cache — **COMPLETE (see §2.3)** |

### 2.3 Phase B — Runtime Foundation, unit B-3 — Adaptive Weight Tile Cache (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-2 exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New module | `crates/nova-mem/src/cache.rs` — `WeightTileCache`, `TileEntry`, `TileKey`, `CacheLookup`, `CacheStats`, `CacheEvictionReason`; `MAX_CACHE_BYTES` = 256 MiB hard ceiling |
| Ledger extensions | `ResidencyLedger::try_reserve_bytes` and `release_by_id` added to `crates/nova-mem/src/lib.rs` |
| LRU eviction | ascending `last_access`, skip pinned tiles (`pin_count > 0`), emits `budget_warning`/`NOVA4014` event via `nova.events/1` |
| Budget integration | pre-flight reservation before storing; bytes released on eviction; no duplicate ledger |
| Pin protection | `pin`/`unpin`; pinned tiles never evicted |
| Per-model isolation | `model_fingerprint` fixed at construction; separate cache instances per model |
| `nova-mem` tests | `cargo test -p nova-mem` → **31 passed, 0 failed** (9 unit + 15 cache + 7 streaming reader) |
| `nova-core` boundary test | green (no `std::fs::File` outside `nova-core`) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B3_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B3_ADAPTIVE_WEIGHT_CACHE.md`; Evidence: `$NOVA_EVIDENCE_DIR/B3/` |
| Next unit | B-4 predictive prefetch safepoint in graph runner |

### 2.4 Phase B — Runtime Foundation, unit B-4 — Predictive Weight Prefetching (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-3 exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New module | `crates/nova-runtime/src/prefetch.rs` — `PrefetchPlanner`, `PrefetchSafepoint`, `PrefetchRequest`, `PrefetchOutcome`, `PrefetchStats`; `MAX_CACHE_BYTES` = 256 MiB hard ceiling (shared with cache) |
| Runner integration | `Runner` gains optional `prefetch`, `prefetch_cache`, `prefetch_reader` fields; `run_safepoint()` calls `prefetch.observe()` at each safepoint region; prefetch is best-effort, failures never fail the run |
| Custom trait | `ReadSeek: Read + Seek` defined for trait object compatibility |
| LRU eviction | ascending `last_access`, skip pinned tiles, emits `budget_warning`/`NOVA4014` event via `nova.events/1` (via cache) |
| Budget integration | pre-flight reservation via `ResidencyLedger::try_reserve_bytes` before storing; bytes released on eviction/refusal |
| Pin protection | `pin`/`unpin`; pinned tiles never evicted during prefetch |
| Per-model isolation | `model_fingerprint` fixed at construction; separate cache instances per model |
| `nova-runtime` tests | `cargo test -p nova-runtime --lib prefetch` → **10 passed, 0 failed** |
| `nova-runtime` runner tests | `cargo test -p nova-runtime --test runner` → all pass (updated `Runner::new` calls) |
| `nova-runtime` teardown tests | `cargo test -p nova-runtime --test teardown` → all pass (updated `Runner::new` calls) |
| `nova-core` boundary test | green (no `std::fs::File` outside `nova-core`) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B4_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B4_PREDICTIVE_PREFETCH.md`; Evidence: `$NOVA_EVIDENCE_DIR/B4/` |
| Next unit | B-5 BF16 tensor engine kernels — COMPLETE |

### 2.5 Phase B — Runtime Foundation, unit B-5 — BF16 Tensor Engine Kernels (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-4 exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New module | `crates/nova-tensor/src/bf16_scalar.rs` — `decode_bf16`, `bf16_to_f32_into`, `scalar_bf16_gemv_f32`, `scalar_bf16_gemm_f32`, `ScalarBf16Error` |
| lib.rs exports | `bf16_scalar` module added; `decode_bf16`, `bf16_to_f32_into`, `scalar_bf16_gemv_f32`, `scalar_bf16_gemm_f32`, `ScalarBf16Error` exported |
| BF16 decode | BF16 → F32: normals widen mantissa 7→23 bits (`mant << 16`), subnormals map to binary32 subnormal (`mant << 3`), infinities/NaNs carry exponent field and widened mantissa; exact for all 65,536 patterns |
| Scalar BF16 GEMV | `y[j] = Σ x[kk] * decode(b_bf16[kk*n+j])`, one F32 accumulator per output, k ascending, no FMA |
| Scalar BF16 GEMM | `c[i,j] = Σ a[i,kk] * decode(b_bf16[kk*n+j])`, rows independent, one accumulator per output |
| `nova-tensor` tests | `cargo test -p nova-tensor --test bf16_scalar` → **15 passed, 0 failed** |
| `nova-tensor` lib tests | `cargo test -p nova-tensor --lib` → all pass |
| `nova-core` boundary test | green (no `std::fs::File` outside `nova-core`) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B5_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B5_BF16_TENSOR_ENGINE.md`; Evidence: `$NOVA_EVIDENCE_DIR/B5/` |
| Next unit | B-6 INT8 `int8_sym` dequantise-on-demand kernel |

### 2.6 Phase B — Runtime Foundation, unit B-6 — INT8 Symmetric Quantisation Kernels (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-5 exit gate passed. **Exit gate:** passed.

| Item | Result |
|---|---|
| New module | `crates/nova-tensor/src/int8_scalar.rs` — `decode_i8_sym`, `quantize_symmetric_int8_rowwise`, `dequantize_symmetric_int8_rowwise`, `scalar_int8_sym_gemv_f32`, `scalar_int8_sym_gemm_f32`, `ScalarInt8SymError` |
| lib.rs exports | `int8_scalar` module added; `decode_bf16` → wait, `decode_i8_sym` is private; `bf16_to_f32_into`, `scalar_bf16_gemv_f32`, `scalar_bf16_gemm_f32`, `ScalarBf16Error`, `scalar_int8_sym_gemv_f32`, `scalar_int8_sym_gemm_f32`, `ScalarInt8SymError` exported |
| BF16 decode | `decode_bf16(bits: u16) -> f32`: BF16 → F32: normals widen mantissa 7→23 bits (`mant << 16`), subnormals map to binary32 subnormal (`mant << 3`), infinities/NaNs carry exponent field and widened mantissa; exact for all 65,536 patterns |
| Scalar BF16 GEMV | `y[j] = Σ x[kk] * decode(b_bf16[kk*n+j])`, one F32 accumulator per output, k ascending, no FMA |
| Scalar BF16 GEMM | `c[i,j] = Σ a[i,kk] * decode(b_bf16[kk*n+j])`, rows independent, one accumulator per output |
| INT8 decode | `decode_i8_sym(bits: i8, scale: f32) -> f32`: `bits as f32 * scale`, exact for every `i8` pattern |
| INT8 quantise | `quantize_symmetric_int8_rowwise(x: &[f32], rows: usize, cols: usize) -> Result<(Vec<i8>, Vec<f32>), ScalarInt8SymError>`: per-row `scale = max|row|/127`, `q = clamp(round(w/scale), -127, 127)`, all-zero row → `scale = 1.0` |
| INT8 dequantise | `dequantize_symmetric_int8_rowwise(q: &[i8], scales: &[f32], rows: usize, cols: usize, dst: &mut [f32]) -> Result<(), ScalarInt8SymError>`: `\hat{w} = q * scale` per row |
| Scalar INT8 GEMV | `y[j] = Σ_{kk=0..k} x[kk] * decode(b_i8[kk*n+j], b_scale[kk])`, one F32 accumulator per output, k ascending, no FMA |
| Scalar INT8 GEMM | `c[i,j] = Σ_{kk=0..k} a[i,kk] * decode(b_i8[kk*n+j], b_scale[kk])`, rows independent, one accumulator per output |
| `nova-tensor` tests | `cargo test -p nova-tensor --test int8_scalar` → **13 passed, 0 failed** |
| `nova-tensor` lib tests | `cargo test -p nova-tensor --lib` → all pass |
| `nova-core` boundary test | green (no `std::fs::File` outside `nova-core`) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B6_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B6_INT8_QUANTIZATION.md`; Evidence: `$NOVA_EVIDENCE_DIR/B6/` |
| Next unit | B-7 F-6/F-7/F-11 integration — wire `dispatch_f16_gemm_f32`/`dispatch_f16_gemv_f32` into `RealModel` GEMM call sites |

### 2.6.1 Phase B — Runtime Foundation, unit B-7 — Unified F16/F32 Engine Dispatch Integration (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-6 exit gate passed. **Exit gate:** passed.

| Item | Result |
|------|--------|
| Dispatch integration | `gemm_weight_into` (`real_forward.rs:1597`) branches on `m`: `m==1` → `dispatch_f16_gemv_f32` (GEMV), `m>1` → `dispatch_f16_gemm_f32` (GEMM), both with `Policy::Auto` |
| F32 weights | Unchanged: `gemm_blocked(..., ReduceOrder::Deterministic)` |
| F32 activations | Unchanged: `gemm_f32` / `gemm_f32_into` → `gemm_blocked` |
| Call sites modified | 15 (7 GEMM prefill + 8 GEMV decode) all routed through `gemm_weight`/`gemm_weight_into` |
| Call sites unchanged | 8 (5 F32 activation GEMMs, 3 naive reference paths) |
| F32 rollback | `weight-storage-f32` feature builds and passes; bitwise parity with F16 path verified |
| Dispatch tiers | Auto: AVX2+F16C → AVX2 scalar → SSE2 scalar → Scalar; host selects AVX2 scalar (no F16C on i5-7200U) |
| `nova-tensor` tests | `cargo test -p nova-tensor --test bf16_scalar` → **16 passed, 0 failed** |
| `nova-tensor` tests | `cargo test -p nova-tensor --test int8_scalar` → **13 passed, 0 failed** |
| `nova-engine` tests | `cargo test -p nova-engine --test f16_storage` → **17 passed, 0 failed** (8 new B-7 tests) |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Workspace + rollback | `cargo test --workspace --features weight-storage-f32` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_B7_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_B7_ENGINE_DISPATCH_INTEGRATION.md`; Evidence: `$NOVA_EVIDENCE_DIR/B7/` |
| SHA256 | `$NOVA_EVIDENCE_DIR/B7/SHA256SUMS` |

### 2.8 Phase C — NOVA-DART Prototype, unit C-1 — Dynamic Accuracy-guided Residual Tiling (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-7 exit gate passed. **Exit gate:** passed.

| Item | Result |
|------|--------|
| New crate | `crates/nova-dart/` — independent, no `unsafe`, no `libc`, no external crate beyond workspace path deps |
| Progressive weight representation | `W = W_base + R`: `W_base` = INT8 symmetric per-row scale (dequantised to F32), `R` = F16-encoded residual |
| Base INT8 encoder | `ProgressiveWeights::from_f32` / `base_only` — quantise F32 → INT8 + per-row scales |
| Residual F16 encoder | `f32_to_f16_bits` — binary32 → 16-bit truncation (8 exp + 7 mantissa bits), lossy |
| Tile metadata | `TileMetadata`: tile_id, tensor_id, K/N ranges, max_abs_residual, encoding_error_bound, checksum (FNV-1a), precision_bits |
| Tiling plan | `TilingPlan`: configurable tile_k × tile_n, handles partial edge tiles correctly |
| Error estimator | `ErrorEstimator`: metadata-only conservative bound `E_tj ≤ ||X_t||₁ × max|R_kj| + enc_bound` |
| Adaptive selector | `AdaptiveSelector`: greedy by error_reduction/size_bytes, deterministic tie-breaking by tile_id |
| Accuracy budget | `AccuracyBudget`: max_abs_error, max_per_output_error, max_residual_bytes; BudgetStatus::Met/Unmet |
| GEMV prototype | `nova_dart_gemv_f32`: base GEMV + selective residual application + checksum validation + accounting |
| GEMM prototype | `nova_dart_gemm_f32`: multi-row GEMM extension, error bounds across all rows |
| `nova-dart` tests | `cargo test -p nova-dart` → **38 passed, 0 failed, 0 warnings** |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Workspace + rollback | `cargo test --workspace --features weight-storage-f32` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_C1_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_C1_NOVA_DART_PROTOTYPE.md`; Evidence: `$NOVA_EVIDENCE_DIR/C1/` |
| SHA256 | `$NOVA_EVIDENCE_DIR/C1/SHA256SUMS` |

### 2.8 Phase C — NOVA-DART Prototype, unit C-2 — File-Backed Adaptive Residual Runtime (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-7 exit gate passed. **Exit gate:** passed.

| Item | Result |
|------|--------|
| New crate | `crates/nova-dart/` — independent, no `unsafe`, no `libc`, no external crate beyond workspace path deps |
| File-backed residual store | `ResidualFileStore`: INT8 base + F16 residual tiles stored on disk, read on demand via `StreamingTensorReader` (B-2) |
| Tile metadata | `TileMetadata`: tile_id, tensor_id, K/N ranges, max_abs_residual, encoding_error_bound, checksum (FNV-1a), precision_bits |
| Cache adapter | `ResidualCacheAdapter`: bridges `WeightTileCache` (B-3) with pin/unpin protection |
| Prefetch adapter | `ResidualPrefetchAdapter`: bridges `PrefetchPlanner` (B-4) with hit/waste tracking |
| Budget tracker | `DartBudgetTracker`: tracks base/residual/metadata/temporary bytes via `ResidencyLedger` (B-1) |
| File-backed GEMV | `nova_dart_file_gemv_f32`: base GEMV + selective residual application + checksum validation + accounting |
| File-backed GEMM | `nova_dart_file_gemm_f32`: multi-row GEMM extension, error bounds across all rows |
| `nova-dart` tests | `cargo test -p nova-dart` → **55 passed, 0 failed, 0 warnings** |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Workspace + rollback | `cargo test --workspace --features weight-storage-f32` → **0 failed, 0 warnings** |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_C2_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/MASTER_ROADMAP.md`; Evidence: `$NOVA_EVIDENCE_DIR/C2/` |
| SHA256 | `$NOVA_EVIDENCE_DIR/C2/SHA256SUMS` |

### 2.8 Phase C — NOVA-DART Prototype, unit C-3 — End-to-End Dense Execution Pipeline (Implemented, Built, Tested, Verified)

**Entry gate:** Phase B-7 exit gate passed. **Exit gate:** passed.

| Item | Result |
|------|--------|
| New crate | `crates/nova-dart-pipeline/` — independent, no `unsafe`, no `libc`, no external crate beyond workspace path deps |
| DenseLayer | `DenseLayer`, `LayerConfig` — single dense layer with progressive weight representation and tile metadata |
| ExecutionController | `ExecutionController` — orchestrates multi-layer execution with base GEMM/GEMV, adaptive tile selection, file-backed residual loading, cache integration, prefetch tracking, and memory budget management |
| Execution modes | BaseOnly (INT8 base only), PartialResidual (base + adaptive residual tiles), FullResidual (base + all residual tiles) |
| PipelineResult | `PipelineResult` — per-layer results, total bytes read/loaded/cached/skipped, peak working set, aggregate prefetch effectiveness, overall budget compliance |
| Benchmarking | `BenchmarkConfig`, `BenchmarkMode`, `run_benchmark`, `ComparisonResult` — comparative benchmarking across F32 baseline, INT8 base only, DART partial residual, DART full residual |
| `nova-dart-pipeline` tests | `cargo test -p nova-dart-pipeline` → **15 passed, 0 failed, 0 warnings** |
| Workspace regression | `cargo test --workspace` → **0 failed, 0 warnings** |
| Workspace + rollback | `cargo test --workspace --features weight-storage-f32` → **0 failed, 0 warnings** |
| Boundary test | `cargo test -p nova-core --test boundary` → passed (no `std::fs::` in `src/`) |
| Warnings | 0 |
| Evidence | Report: `NOVA_PHASE_C3_IMPLEMENTATION_REPORT.md`; Architecture: `docs/EXPANSION/PHASE_C3_END_TO_END_EXECUTION.md`; Benchmark: `NOVA_PHASE_C3_BENCHMARK_REPORT.md`; Evidence: `$NOVA_EVIDENCE_DIR/C3/` |
| SHA256 | `$NOVA_EVIDENCE_DIR/C3/SHA256SUMS` |

### 2.7 Open items (expansion, not blocking Phase B)

* NOVA-DART C-2 integration with nova-mem/nova-runtime — designed, not implemented.
* Real-model RSS measurement (F-10) — requires project-lead authorisation to run `NOVA-1/model.nvm`; not measured (accounting only, 3,554,465,792 B).
* F-8 logits-SHA acceptance — EN/AR logits binaries missing (DOC-03/DOC-05 unrecoverable).
* Phase 7 not accepted; Phase 8 closed; ADR-0031 unratified at the time (superseded 2026-12-06 by REV1 ratification, D-06); no commits; no push.

---

## 2.8 DART-C12 — INT8 engine integration and full validation (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD remains `44dde0e`; no commit, no
push; all C1–C11 uncommitted work and both stashes preserved.

| Item | Result |
|------|--------|
| Integration | `RealModel::load_dart_int8` wired INT8 residuals into `load_dart` via the existing `ResidualFileStore`; C11 `ExperimentalResidualIndex` reused; no parallel reader; kernel/cache/selector unchanged |
| Feature flag | `dart-int8-experimental` opt-in; default binary has no `--dart-int8` and reports `int8_tiles_decoded=0`; enabled binary reports `int8_tiles_decoded=319872` |
| Accuracy | 376,848/376,848 tiles (100 %), max_abs 9.509735e-05, MAE 1.51e-6, RMSE 1.98e-6, 0 over 1e-4, 0 NaN/Inf; token ids identical BF16 vs INT8: `[785,6722,315,9625]` |
| RSS | Measured, **no improvement**: peak VmHWM 5,107,455 KiB (BF16) vs 5,213,987 KiB (INT8), +2.1 % |
| I/O | Measured warm-cache: rchar 10.93 GB → 9.35 GB; read_bytes 6.34 GB → 4.18 GB; logical residual bytes 2.936 GB → 2.620 GB |
| Performance | 3 paired runs: wall 206.32 s → 164.21 s; generation 126.78 s → 91.32 s; decode P50 3,837 ms → 3,015 ms |
| Storage | Residual payload 3,087,138,816 B (BF16) vs 1,591,806,016 B (INT8 file), 1.939×; but additive on disk (+1.59 GB) because `.dart` base still required |
| Safety | Header/index/tile CRC, version, truncation, corruption, geometry checks reject dirty data; no silent BF16 fallback |
| Tests | Default 1354 passed/0 failed; features ON 1364 passed/0 failed; boundary 10 passed; C12 integration 3 passed; full accuracy 1 passed; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C12/`; report `DART_C12_FINAL_RESULTS.md`; `SHA256SUMS_FINAL` |
| Not verified | Logits/cosine similarity, cold-cache isolation, concurrent-load stress, long-generation cumulative error |
| Default decision | **BF16 remains default**; INT8 stays opt-in pending explicit review |

---

## 2.9 DART-C13 — Runtime memory, accuracy, readahead & storage (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD remains `44dde0e`; no commit, no
push; C1–C12 changes and both stashes preserved.

| Item | Result |
|------|--------|
| Benchmark integrity | C12 "0.04 vs 0.26 tok/s" resolved: prefill 102 s + decode 13 s ≈ generation 115 s; both figures correct but different denominators. TTFT redefined as cumulative prefill; P50/P90/P95 pooled from raw per-token samples |
| Gap 56,976 tiles | Verified as tensor 0 (embedding, 151936×1536), indexed but excluded by `is_dart_matrix`; requested = decoded = cached = 319,872; 0 failures — expected lazy loading |
| Logits diagnostic | Opt-in `NOVA_LOGITS_DUMP` + `NOVA_FORCE_TOKENS` (teacher forcing), gated behind `dart-backend`, no default overhead |
| Logits accuracy | 57/33/89 steps compared: max abs 0.0115–0.0175, cosine >0.999999, argmax 100 %, Top-5 100 %, KL <3e-7 — C12 logits gap closed |
| Cumulative error | Growth ratios 0.153–0.400 (<1): no accumulation through 64 tokens; 0 argmax mismatches |
| Readahead | Opt-in `NOVA_INT8_READAHEAD_KIB` (default 0); hit rate 93.3 %→99.9 %; full 376,848-tile accuracy unchanged at 256 KiB; no reliable wall/RSS gain |
| Memory | Peak RSS still higher for INT8 (+2.9 %); no runtime RAM reduction achieved; bounded cache test passes |
| Storage | Measured base 1.546 GB, BF16 residual 3.087 GB, INT8 residual 1.568 GB + 24 MB index; combined container ≈3.14 GB vs 6.25 GB (−33 % incl. .nvm); synthetic prototype passes |
| Tests | Default 1355 pass / 0 fail; features 1366 pass / 0 fail; boundary 10 pass; C13 new tests 2 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C13/` + `DART_C13_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Not verified | Cold cache, ≥5 runs/case, 128/256-token drift, full-size storage migration, parallel-load stress |
| Policy | **BF16 remains default**; INT8 remains experimental |

---

## 2.10 DART-C14 — Bounded runtime residency & fused INT8 prototype (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C13
work and both stashes preserved; BF16 default and INT8 experimental unchanged.

| Item | Result |
|------|--------|
| Memory forensics | Full Storage→Index→Read→Decode→Buffer→Cache→Compute→Release map; dominant base residency 1,546,212,864 B; residual temporaries ~24.7 KB/tile measured |
| Bounded residency | Existing `WeightTileCache`/`ResidualCacheAdapter` already byte-bounded with LRU + pins + counters; `c13_cache_bounded` passes; no duplicate cache added (global-budget design rejected as unsafe) |
| Native INT8 | Exact equation `y[c] += x[r]·(i8(code)·scale)` documented in `NATIVE_INT8_MATH.md`; `read_tile_raw()` + `apply_int8_residual_gemv_f32` prototype with **0 B** temporary allocation |
| Prototype accuracy | 31 real tiles, max abs vs BF16 5.970e-7, MAE 3.24e-11, cosine >0.99997, no NaN/Inf |
| Prototype speed | 620 tile applications: BF16 625.16 ms, current INT8 path 1,035.04 ms, fused 605.27 ms (−41.5 % vs current) — microkernel only, not tok/s |
| Storage re-audit | With `.nvm` on both sides: BF16 7,746,852,360 B, C12 INT8 9,338,658,376 B (+20.6 %), combined design ≈6,225,517,056 B; "33 %" applies vs C12 two-file layout, 19.6 % vs BF16 |
| Core answer | **Partially — prototype only.** Engine still reconstructs BF16; no production RAM saving measured. Prototype removes 765,824 B peak temp allocation per 31-tile batch → 0 B |
| Tests | Default 1355 pass; features 1366 pass; boundary 10 pass; fused prototype 1 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C14/` + `DART_C14_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Not verified | Engine integration of fused kernel, full-tile fused accuracy, end-to-end RSS/tokens, SIMD fused path |
| Policy | BF16 default; INT8 experimental; fused kernel has no production caller |

---

## 2.11 DART-C15 — Fused INT8 engine integration (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C14
work and both stashes preserved. BF16 default, INT8 and Fused experimental.

| Item | Result |
|------|--------|
| Typed cache payload | `Int8TilePayload` (codes+scales+block, 4,160 B/tile) separate from BF16; byte ceiling, LRU, pins, counters; 3 tests pass |
| Fused integration | `file_backed_gemv` uses fused kernel for supported GEMV tiles; mode C: 9,276,288 fused ops, 0 fallback; GEMM untouched |
| Feature flags | `dart-int8-fused-experimental` (default OFF), runtime `--dart-int8-fused`, `NOVA_DART_INT8_CACHE_MIB` |
| Full accuracy | 376,848/376,848 tiles, max_abs 2.254295e-6, MAE 8.06e-8, RMSE 1.11e-7, 0 NaN/Inf |
| Logits | forced 57 steps cosine 0.99999925; free 33 steps 0.99999879; 100% argmax/Top-5; KL <2.5e-7 |
| Memory | Peak VmHWM fused 3,890,880 KiB vs INT8 legacy 5,088,480 KiB (−1.14 GiB, −23.5%) — `VERIFIED` |
| Performance | Fused slower: 0.110 vs 0.330 decode tok/s (scalar fused kernel vs AVX2 BF16 kernel) — measured negative result |
| Bounded residency | 16 MiB typed cache: 100% fused; 8 MiB: 6.0M fused / 3.27M documented fallback |
| Tests | Default 1355 pass / 0 fail; fused features 1369 pass / 0 fail; boundary 10 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C15/` + `DART_C15_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Not verified | GEMM fusion, SIMD fused kernel, ≥5 runs/mode, 128/256-token generation |
| Policy | BF16 DEFAULT; INT8 + Fused EXPERIMENTAL |

---

## 2.12 DART-C16 — AVX2 fused INT8 kernel (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C15
work and both stashes preserved. BF16 default; INT8/Fused/AVX2 experimental.

| Item | Result |
|------|--------|
| AVX2 kernel | New `int8_fused_avx2.rs`; scalar reference preserved; runtime AVX2/FMA detection; 8-lane column vectorization with per-lane scale gather and scalar tail |
| Correctness | 376,848/376,848 tiles bit-identical to scalar (0 differing elements); all boundary/extreme/invalid-input tests pass |
| Kernel speed | 2.31–3.25× faster than scalar; FMA 7–26% faster again (not enabled in engine) |
| Model speed | 0.250 decode tok/s vs C15 scalar 0.110 (2.27×); 85.5% of BF16 (90% target missed by 4.5 points) |
| Memory | Peak RSS 3,893,490 KiB vs INT8 legacy 5,213,928 KiB = −1.26 GiB; 110% of C15 reduction retained |
| Diagnostics | avx2=9,276,288, scalar/fma/legacy fallback=0; cache inserts 319,872 |
| Tests | Default 1357 pass; fused features 1371 pass; boundary 10 pass; unsafe boundary 1 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C16/` + `DART_C16_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Not verified | 5 runs/mode, 128-token, GEMM fusion, FMA model-level, non-AVX2 hardware |
| Policy | BF16 DEFAULT; INT8/Fused/AVX2 EXPERIMENTAL |

---

## 2.13 DART-C17 — Runtime bottleneck reduction (2026-11-28)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C16
work and stashes preserved. BF16 default; all experimental paths opt-in.

| Item | Result |
|------|--------|
| Profiling | Residual fused apply 67.8%, Base GEMV 22.3% (already AVX2), traversal 8.5%, selector 0.3% after fix |
| Selector | Full-residual fast path: 20–38 s → 0.291 s; 5,684 fast calls, 0 full; identical tile selection |
| FMA | Full-model 0.311 tok/s vs AVX2 0.260 (+19.8%); 9.28 M FMA ops; logits cosine 0.99999925 / 0.99999879, 100% argmax |
| Base GEMV / traversal | NOT IMPLEMENTED — profiling did not justify (already SIMD / 8.5% / no cache misses) |
| Memory | Peak RSS 3.78 GB fused vs 5.09 GB INT8 legacy; 1.31 GiB saved = 99.2% of C16 retention |
| Performance | 5 runs/mode; BF16 0.460, INT8 legacy 0.421, AVX2 0.260, bounded 0.275, FMA 0.311 tok/s; 90% BF16 target not reached |
| Harness bug | `"0"` FMA env initially enabled FMA in all modes; fixed to `"1"`; AVX2 modes re-run |
| Tests | Default 1357 pass; fused 1371 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C17/` + `DART_C17_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Policy | BF16 DEFAULT; INT8/Fused/AVX2/FMA EXPERIMENTAL |

---

## 2.14 DART-C18 — Fused residual optimization (2026-11-28)

**Classification:** `PASS`. HEAD `44dde0e`; no commit/push; C1–C17 work and
stashes preserved. BF16 default; all experimental paths opt-in.

| Item | Result |
|------|--------|
| Residual kernel | Row-aligned scale broadcast replaces per-vector gather+divide (64-wide tiles, block 256); AVX2 3.61→1.065 ms (14.2× scalar), FMA 3.21→0.957 ms |
| Full-tile correctness | 376,848/376,848 tiles bit-identical to scalar (0 differing elements) |
| Full-model residual | 67.3 s → 13.4 s (−80.1%); GEMM 99.3 s → 45.0 s |
| Performance | Decode 0.594 tok/s AVX2 (132% BF16), 0.610 FMA (136%), 0.563 bounded; TTFT 49.5/48.5 s vs BF16 66.0 s |
| Memory | Peak RSS 3,758,801 KiB vs INT8 legacy 5,096,778 KiB = −1.28 GiB; 102% of C17 saving retained |
| Accuracy | 3 logits tests (forced/free, 2 prompts): cosine ≥0.9999987, argmax/Top-5 100%, KL <2.5e-7; FMA contract PROPOSED |
| Not implemented | Unified Base+Residual and batched traversal — evidence-based decisions |
| Tests | Default 1357 pass; fused 1371 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C18/` + `DART_C18_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Policy | BF16 DEFAULT; all experimental paths opt-in |

---

## 2.15 DART-C19 — Base audit, generalized scale audit, FMA contract (2026-11-29)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C18
work and stashes preserved. BF16 default; all experimental paths opt-in.

| Item | Result |
|------|--------|
| Base GEMV | NOT MODIFIED — already AVX2 with per-row scale broadcast (`_mm256_set1_ps`); no bit-identical gain identified |
| Scale broadcast | Audit found no further qualifying path; residual C18 implementation + generic gather fallback retained |
| FMA contract | VALIDATED — EXPERIMENTAL: 3 prompts, 6 comparisons, 454 steps (max 153), cosine min 0.99999879, argmax/Top-5 100%, KL max 2.45e-7; thresholds unchanged |
| Performance | C18 values preserved: FMA 0.610 tok/s (136% BF16), AVX2 0.594 (132%); no new kernel |
| Memory | 1,351,468 KiB (1.29 GiB) saved vs INT8 legacy = 100% of C18; no new allocation |
| Benchmark | C19: 1 run × 3 prompts × 32/64/forced-128; C18 5 runs/mode remains authoritative; P95 NOT VERIFIED |
| Tests | Default 1357 pass; fused 1371 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C19/` + `DART_C19_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Policy | BF16 DEFAULT; all experimental paths opt-in |

---

## 2.16 DART-C20 — FMA contract formalization & multi-prompt evidence (2026-11-29)

**Classification:** `PASS`. HEAD `44dde0e`; no commit/push; C1–C19 work and
stashes preserved. BF16 default; all experimental paths opt-in.

| Item | Result |
|------|--------|
| FMA contract | FORMALLY DOCUMENTED EXPERIMENTAL (`VALIDATED — EXPERIMENTAL`); thresholds unchanged: cosine ≥0.99999, argmax/Top-5 100%, KL ≤1e-6 |
| Accuracy | 3 prompts, forced 32/64/128 (57/89/153 steps) + free (EOS) — all pass, no argmax mismatch |
| Benchmark | 55 runs: 3 prompts × 5 modes (5/3/3 runs); all fused modes beat BF16 decode on all prompts (120–205%); P95 NOT VERIFIED |
| Memory | ~1.26 GiB saved vs INT8 legacy in C20 campaign (97.7% of C18 historical saving); no new allocation |
| FP32 order | Documented from source; unchanged (Base ascending kk → Residual ascending tiles/rows/cols) |
| Scheduling | NOT IMPLEMENTED — preparation ~0 ms, no cache misses; no queue/prefetch added |
| Tests | Default 1357 pass; fused 1371 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C20/` + `DART_C20_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Policy | BF16 DEFAULT; all experimental paths opt-in |

---

## 2.17 DART-C21 — FMA runtime qualification (2026-11-29)

**Classification:** `PASS`. HEAD `44dde0e`; no commit/push; C1–C20 work and
stashes preserved. BF16 default; experimental paths opt-in.

| Item | Result |
|------|--------|
| FMA qualification | VALIDATED — EXPERIMENTAL retained; explicit `fma_requested()` parser + regression test for the `"0"` bug (only code change) |
| Accuracy | 6 logits comparisons revalidated: forced 32/64/128 (57/89/153 steps) + 3 free prompts; cosine ≥0.99999879, argmax/Top-5 100%, KL ≤2.45e-7 |
| Benchmark | 120 runs: 3 prompts × 5 modes × 8 runs; all fused modes beat BF16 decode on all prompts (151–180%); FMA fastest short/long, bounded marginally fastest medium |
| Statistics | mean/median/P50/P90 saved; run-level P95 NOT VERIFIED (8 runs <30); per-token P95 descriptive |
| Memory | 1.21–1.27 GiB saved vs INT8 legacy in C21 campaign (94–98% of C18); stable across 8 processes/mode; no reconstruction buffer |
| Base GEMV | still dominant (20,321 ms / 38,951 ms GEMM = 52%), already AVX2; no rewrite |
| Tests | Default 1357 pass; fused 1372 pass; CLI flag test 12 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C21/` + `DART_C21_FINAL_RESULTS.md` + `SHA256SUMS_FINAL` |
| Policy | BF16 DEFAULT; INT8/Fused/AVX2/FMA/Bounded EXPERIMENTAL |

---

## 2.18 DART-C22 — Statistical qualification & FP contract (2026-11-30)

**Classification:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push;
C1–C21 work and stashes preserved. BF16 default; experimental paths opt-in.

| Item | Result |
|------|--------|
| Statistics | 250 independent runs: Short 30/mode (run-level P95 VERIFIED), Medium/Long 10/mode (P95 NOT VERIFIED) |
| Performance | All fused modes beat BF16 decode on all prompts; short wall P95 FMA 155.3 s vs BF16 182.8 s |
| FP contract | APPROVED — EXPERIMENTAL; only `"1"` enables FMA; scalar fallback + FP32 order documented |
| Forced lengths | 57/89/153 = 25 prefill steps + 32/64/128 generated — VERIFIED from raw |
| Memory units | kB (KiB) from /proc; conversions documented; C22 main-campaign peak RSS NOT VERIFIED after /tmp wipe; corrected mini-campaign pending |
| Scheduler | Test-only isolated prototype REJECTED: bit-identical but +4.2% slower (30 reps) |
| Tests | Default 1357 pass; fused 1372 pass; 0 warnings |
| Evidence | `$NOVA_EVIDENCE_DIR/C22/` + `DART_C22_FINAL_REPORT.md` |
| Policy | BF16 DEFAULT; FMA VALIDATED — EXPERIMENTAL; no production approval |

---

## 2.19 DART-C23 — paused qualification (2026-12-01)

**Status:** `PASS` (2026-12-02; all four workstreams complete).
HEAD `44dde0e`; no commit/push; C1–C22 and stashes preserved. BF16 default.

- Evidence C21/C22 SHA256 verified; manifests unchanged.
- Medium qualification COMPLETE: 30 runs/mode (10 C22 + 20 C23), P95 VERIFIED.
- Long campaign COMPLETE: 100 new runs; 30 runs/mode with C22, P95 VERIFIED.
- 179 per-run memory logs; flush-per-run JSONL (resume-safe).
- Signed-zero and FTZ/DAZ characterized with passing test-only tests;
  MXCSR default `0x1f80`, subnormals preserved, guard restores state.
- Numerical tolerances reviewed (cosine/KL RETAINED PROPOSED; argmax/Top-5
  APPROVED EXPERIMENTAL); reproducibility audit written.
- Regression: 1359/1374 pass, 0 warnings.
- Resume instructions: `$NOVA_EVIDENCE_DIR/C23/RESUME.md`.


---

## 2.20 DART-C24 — paused qualification (2026-12-03)

**Status:** `IN PROGRESS — PAUSED` by user request. HEAD `44dde0e`; no commit/push; C1–C23 and stashes preserved.

- Run forensics: 450 valid unique runs; 290 was an arithmetic error; 92 duplicates retained.
- Independent numerical validation: cosine/KL/argmax PASS; strict Top-5 FAILED on a near-tie → REJECTED.
- FMA+subnormal and scalar-fallback/CPU compatibility characterized; no production changes.
- Extended stats: 119/150 new runs saved; resume with `C24/RESUME.md`.
- Regression: 1361/1376 pass, 0 warnings.


---

## 2.21 DART-C24 — independent qualification (2026-12-03)

**Status:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C23 and stashes preserved.

- Run forensics: 450 valid unique C22/C23 runs; 290 is arithmetic error; 92 duplicates retained.
- Independent validation (3 new prompts, 18 runs): cosine/KL/argmax PASS; strict Top-5 FAILED on near-tie → REJECTED.
- FMA+subnormals: 4 MXCSR modes, bit-level evidence, FMA counter proof; scalar fallback and legacy-mode verified.
- Extended stats: 600 unique runs (40/combination); P95 empirical VERIFIED with wide rank intervals; 100-run target NOT met.
- Memory: 150 new runs, 0 missing VmHWM/PSS; ~1.26 GiB saving preserved.
- Regression: 1361/1376 pass, 0 warnings.


---

## 2.22 DART-C25 — extended final qualification (2026-12-04)

**Status:** `PASS WITH LIMITATIONS`. HEAD `44dde0e`; no commit/push; C1–C24 and stashes preserved.

- Evidence C21–C24 verified; 600 C24 + 75 C25 runs = 675 unique runs (45/combination); 100 target NOT MET.
- Empirical run-level P95 VERIFIED with wide rank intervals; no high-confidence tail claim.
- Tie-aware Top-5 metric frozen (tau=0.001 raw logits); independent validation 100%/100% but no near-tie encountered → RETAINED PROPOSED; strict Top-5 remains REJECTED.
- FMA subnormals: 9 bit cases x 4 MXCSR modes with real FMA counter proof; only one physical CPU → multi-CPU NOT VERIFIED.
- Scalar fallback: legacy-mode process executed model correctly; physical no-AVX2 NOT VERIFIED.
- Memory: 75 new runs, zero missing VmHWM/PSS, ~1.26–1.27 GiB saving.
- Regression: 1362/1377 pass, 0 warnings.
