# DART Memory Forensics — NOVA AI

**تاريخ التحقيق:** 2026-11-24 · **الفرع:** `feat/phase1-agent-interface` · **HEAD عند البدء:** `89c5169`
**نوع المهمة:** تشخيص وقياس فقط — لا إعادة تصميم، لا تحسينات تخمينية، لا Commit.
**الملف المرجعي:** `STATUS.md`، `STATE.md`، الكود المصدري، سجل Git، نتائج تشغيل فعلية محلية.

---

## 1. Executive Summary

ارتفاع RSS في مسار DART إلى ~8.6 GiB **ليس** ناتجاً عن `fs::read` (تم استبداله بـ `validate_streaming`)، ولا عن Allocator يحتفظ بصفحات قديمة، ولا عن مقابض الملفات. الأسباب المثبتة بالقياس والكود هي:

1. **تكرار فهرس البلاطات بالكامل داخل كل كائن `ResidualFileStore`:** كل عملية `open()` تبني `BTreeMap` من **376,848** بلاطة. `load_dart` يستدعيها **112 مرة**، فيُحتفظ بـ ~5.3 GiB من الفهارس المتطابقة. (Measured + Calculated)
2. **خطأ في مطابقة أسماء الموترات:** الشرط يبحث عن `.mlp.` بينما أسماء `.nvm` الفعلية تستخدم `.ffn.`. لذلك **112 مصفوفة فقط** من أصل 196 تحوّلت إلى DART؛ بقيت 84 مصفوفة `ffn` (2,312,196,096 B) و`embed.weight` (466,747,392 B) على F16، مع `embed_t` مشتق (~467 MB). هذا يفسّر 3152 MiB بعد `from_validated`. (Measured + Calculated)
3. قواعد INT8 نفسها صغيرة نسبياً: **154,542,080 B** للمصفوفات الـ112 المحوّلة. (Measured من ملف `.dart`)

**النتيجة:** المسار الحالي ليس "DART كامل" بل مسار هجين ناقص، وذاكرته أعلى من F16. هدف <4 GiB **لم يتحقق**، لكنه **قابل للتحقق حسابياً** بعد إصلاحين مرتبطين (ترتيب الإصلاح مهم — انظر §8).

---

## 2. Baseline

ظروف القياس: نفس النموذج `NOVA-1/model.nvm` و`model.dart`، نفس البناء `cargo build --release -p nova-cli --features dart-backend`، نفس الـ prompt، `--max-tokens 1`، ثلاث تشغيلات مستقلة، `/proc/self/status` + `/proc/self/smaps_rollup`.

| المقياس | F16 (3 تشغيلات) | DART (3 تشغيلات) |
|---|---:|---:|
| RSS بعد التحميل (MiB) | 3437 / 3437 / 3437 | 8819 / 8325 / 8708 |
| المتوسط (MiB) | **3437.0** | **8617.3** |
| VmHWM المتوسط (MiB) | 3438.0 | 8617.1 |
| RssAnon المتوسط (MiB) | 3434.2 | 8612.3 |
| RssFile المتوسط (MiB) | ~3.4 | ~3.5 |
| PSS المتوسط (MiB) | 3435.8 | 8613.1 |
| Private_Dirty ≈ | RssAnon | RssAnon |
| VmSize (MiB) | 3359 | 9281 |
| الفرق عن F16 | — | **+5180.3 MiB** |

القيود: `heaptrack`, `valgrind`, `perf` **غير موجودة** في البيئة (تحقّقنا بـ `command -v`). استخدمنا `/proc` المباشر وقياسات Rust داخلية. لم نثبّت حزماً.

---

## 3. Memory Breakdown

| المكوّن | الحجم | التصنيف | المصدر/الطريقة |
|---|---:|---|---|
| إجمالي أوزان F16 الأصلية | 3,553,886,208 B (3389 MiB) | Calculated | ADR-0032 §3.6 / `STATUS.md` |
| أوزان `.attn.` F16 التي استُبدلت | 308,281,344 B | Measured | `validate_streaming` + تجميع حسب الاسم |
| أوزان `.ffn.` F16 المتبقية | 2,312,196,096 B | Measured | نفس القياس |
| `embed.weight` المتبقي | 466,747,392 B | Measured | نفس القياس |
| `embed_t` المشتق | ~466,747,392 B | Calculated | تبديل `embed` عند التحميل |
| RSS بعد `from_validated` (سkeleton) | 3152 MiB | Measured | `[DART-STAGE] after from_validated` |
| قواعد INT8 للمصفوفات الـ112 | 154,542,080 B (147.4 MiB) | Measured | قراءة base index من `.dart` |
| إجمالي قواعد INT8 لكل الـ197 | 1,546,757,632 B | Measured | رأس `.dart` |
| بلاطات لكل `ResidualFileStore` | 376,848 | Measured | `ResidualFileStore::open` |
| حجم فهرس منطقي لكل متجر | 26,002,512 B | Calculated | 376,848 × 69 B |
| `size_of::<ResidualTileRecord>` | 72 B | Measured | `memory_layout.rs` |
| `size_of::<(u64, ResidualTileRecord)>` | 80 B | Measured | `memory_layout.rs` |
| تكلفة إدخال `BTreeMap` (100k) | 154 B/entry | Measured | RSS قبل/بعد إدراج 100,000 |
| تكلفة فعلية مستنتجة من التشغيل | ~132 B/entry | Calculated | (ΔRSS − bases) / (112 × 376,848) |
| فهرس resident لكل متجر | ~49.8 MB | Calculated | 376,848 × 132 B |
| إجمالي فهارس 112 متجراً | ~5.58 GB | Calculated | 112 × 49.8 MB |
| مقابض الملفات | 112 | Calculated | واحدة لكل `DartResident` |
| ذاكرة file-backed | ~3.5 MiB | Measured | `smaps_rollup` RssFile |

**مجهول (Unknown):** التوزيع الدقيق لكل بايت داخل الـ 3152 MiB من `from_validated` (لا يوجد heap profiler)، وحصة الـ allocator من fragmentation مقابل حجم الكائنات الحقيقي.

---

## 4. Stage-by-Stage Profiling

متوسط 3 تشغيلات لـ DART (MiB):

| المرحلة | المتوسط | الزيادة عن السابقة |
|---|---:|---:|
| `load_dart:enter` | 56 | — |
| بعد `validate_streaming` | 56 | **0** — نفي فرضية صورة `fs::read` |
| بعد `from_validated` (مصفوفات كبيرة مُتخطاة) | 3152 | +3096 |
| tensor_index=25 | 4044 | +892 |
| tensor_index=50 | 4733 | +689 |
| tensor_index=75 | 5635 | +902 |
| tensor_index=100 | 6231 | +596 |
| tensor_index=125 | 6856 | +625 |
| tensor_index=150 | 7515 | +659 |
| tensor_index=175 | 8097 | +582 |
| بعد تركيب كل القواعد (112 استبدالاً) | 8617 | +520 |
| بعد التحميل (CLI) | 8617 | 0 |

القيمة الفردية للمرحلة النهائية: 8819 / 8325 / 8708 MiB (تذبذب ±3%).

**الاستنتاج المرحلي:** صورة الملف لم تُحمّل (المرحلة 2 = 0 زيادة). الزيادة الكبرى الثانية تحدث أثناء تركيب قواعد DART، بمعدل ~50 MiB لكل مصفوفة — وهو نفس حجم فهرس كامل واحد.

---

## 5. Root Cause Analysis

مرتّبة حسب المساهمة المقاسة:

1. **تكرار الفهرس الكامل (أكبر سبب):** `ResidualFileStore::open` (`file_store.rs:126`) يقرأ كل مدخلات الفهرس ويبني `BTreeMap` من 376,848 عنصراً، ثم `load_dart` يفتح الملف 112 مرة ويحتفظ بكل المتاجر داخل `DartResident`. الحساب: 112 × 376,848 × 132 B ≈ 5.58 GB. هذا يطابق الزيادة المرحالية المقاسة (~5.3 GiB) ويمثّل ~64% من فارق DART عن F16. **مثبت**.
2. **خطأ تسمية `.mlp.` مقابل `.ffn.`:** `is_dart_matrix` في `real_forward.rs` يطلب `.mlp.` أو `.attn.`؛ أسماء `.nvm` تستخدم `.ffn.`. النتيجة: `replacements=112` فقط (مُطبوع تشخيصياً)، و84 مصفوفة `ffn` بقيت F16. **مثبت** بالكود وبعدد الاستبدالات وبقياس أوزان `.ffn.`.
3. **احتفاظ F16 بـ embed وembed_t:** ~934 MB. **مثبت** حسابياً ومتسق مع 3152 MiB.
4. **قواعد INT8:** 147 MiB. **مثبت**، مساهمة صغيرة.
5. **احتفاظ Allocator / مقابض الملفات / نسخ البيانات:** **لم يثبت كسبب رئيسي.** VmHWM ≈ RSS (فرق <200 MiB)، RssAnon ≈ 99.96% من RSS، PSS ≈ RSS (لا مشاركة)، RssFile ~3.5 MiB. أي أن الذاكرة "أنونيموس" نشطة من هياكل بيانات، لا صفحات محتفظة بعد التحرر ولا ملفات معيّنة.

**نفي فرضية سابقة:** "قراءة صورة 3 GB عبر `fs::read`" — نُفيت بالمرحلة 2 (zero delta) بعد استخدام `validate_streaming`.

---

## 6. Allocator Analysis

- `VmHWM - VmRSS`: F16 ~0.8 MiB، DART ~0–200 MiB ⇒ **لا يوجد تضخم كبير أثناء التحميل**؛ الذاكرة المقيمة هي نفسها الذاكرة المستخدمة فعلياً.
- `RssAnon / RssRSS`: 99.90% F16، 99.96% DART ⇒ كومات Rust (Vec/BTreeMap)، لا مخزن ملفات.
- `RssFile`: ~3.4–3.5 MiB في الاثنين ⇒ ملفات `.nvm`/`.dart` لا تُساهم في RSS.
- `Pss ≈ Rss - 2 MiB Shared_Clean` ⇒ **لا مشاركة بين العمليات**؛ لا يمكن تبرير الفرق بصفحات مشتركة.
- `VmSize` DART (9281 MiB) > RSS (8617 MiB) بـ ~664 MiB ⇒ ذاكرة افتراضية محجوزة غير ملموسة، متسقة مع سعة `Vec` أكبر من الطول/ avenir段落.

الخلاصة: المشكلة **Resident heap retained by data structures**، لا Allocator fragmentation.

---

## 7. F16 vs DART

| وجه المقارنة | F16 | DART الحالي |
|---|---|---|
| مسار التحقق | `from_bytes` (صورة كاملة) | `validate_streaming` (64 KiB chunks) |
| فهرس blob | لا يوجد | 376,848 × 112 نسخة |
| أوزان كبيرة | كلها F16 | 112 DART + 84 F16 |
| RSS | 3437 MiB | 8617 MiB |
| زمن التحميل | ~25 s | ~30–40 s |
| إخراج أول توكن | `The` | `cloak` (انحراف، موثّق سابقاً) |
| الحتمية | محفوظة | ليست مطابقة لـ F16؛ خطأ التمثيل <1e-3 لكن argmax greedy حسّاس |

DART الحالي **أبطأ وأكبر وأقل دقة** من F16 على هذا العتاد. لا يُنصح باستخدامه كمسار افتراضي.

---

## 8. Optimization Opportunities

| التحسين | الاستهلاك المستهدف | الوفر المتوقع (محسوب) | مخاطر التغيير | الأولوية |
|---|---|---|---|---|
| متجر `.dart` واحد مشترك + فهرس مقسّم حسب `tensor_id`، بدل 112 متجراً | تكرار الفهرس ~5.58 GB | ~5.3 GB (مطابق للقياس المرحلي) | متوسط: تغيير ملكية `ResidualFileStore`؛ لا يغيّر الحساب если بقيت البايتات نفسها | **1** |
| تخزين الفهرس كـ `Vec<ResidualTileRecord>` مضغوط لكل موتر بدل `BTreeMap` كامل | ~132 B → ~72 B/entry | ~2.2 GB إضافية | متوسط: ترتيب البحث؛ يجب الحفاظ على ترتيب القراءة | **2** |
| تصحيح `is_dart_matrix` ليشمل `.ffn.` مع الإبقاء على `.norm.` مستبعداً | 2312 MB F16 متبقية | −2312 MB، **لكن** +~1.39 GB قواعد + فهارس جديدة؛ صافٍ إيجابي **فقط بعد** التحسين 1 | مرتفع: يغيّر مسار الحساب لكل مصفوفات FFN؛ يحتاج إثبات bitwise/ RMSE جديد | **3** (بعد 1 و2) |
| إدخال `embed`/`embed_t` في DART | 934 MB | حتى ~0.9 GB | مرتفع جداً: `decode_embedding_row_into` وتوليد LM-head | 4 |
| تقليل `AccuracyBudget` من `-1.0` إلى حد حقيقي | لا يقلل RSS؛ يقلل زمن القرص | 0 MiB RSS | منخفض، لكن يغيّر الدقة | 5 (أداء لا ذاكرة) |

**تقدير بعد 1+2+3 (حسابي، غير مقاس):** 3152 − 2312 + 1390 + 26 ≈ **2256 MiB** (<4 GB). يجب التحقق بالقياس قبل الادعاء.

**تحذير:** تصحيح الاسم (3) **قبل** إزالة تكرار الفهرس سيزيد RSS بمقدار ~84 × 58 MB ≈ 4.9 GB — أي إلى ~13 GB. ترتيب التحسينات مهم.

---

## 9. Risks

- إصلاح مطابقة الأسماء يغيّر أي الأوزان تمر عبر DART ⇒ يغيّر الـ logits؛ يجب إعادة اختبار `dart_equivalence` على النموذج الحقيقي.
- مشاركة المتجر بين الخيوط/الطلبات: `RealModel: !Sync` بالفعل؛ لا يوجد تعدد جلسات مُتحقّق منه.
- تقليص الفهرس إلى `Vec` قد يغيّر ترتيب `read_tile`؛ يجب الحفاظ على الترتيب لضمان نفس تسلسل الجمع.
- أي تحسين يجب أن يبقى خلف `dart-backend` افتراضياً معطّلاً.

---

## 10. Recommended Next Phase

**الخطوة الهندسية التالية: وحدة "DART Shared Residual Index"** — متجر `.dart` واحد + فهرس مشترك مقسّم حسب `tensor_id`، بدون تغيير أي حساب. هذه أعلى وفر بأقل مخاطرة (لا تلمس logits). القياس المتوقع بعدها: RSS من ~8617 إلى ~3300 MiB (مع بقاء 84 مصفوفة F16). بعدها فقط تُصحَّح مطابقة `.ffn.` مع إعادة إثبات الدقة.

---

## 11. Files and Tests

**ملفات معدّلة خلال التحقيق (كلها تشخيصية مشروطة بمتغير بيئة أو `#[ignore]`):**
- `crates/nova-engine/src/real_forward.rs` — `dart_stage()` (env `NOVA_DART_STAGES`)، عدّاد `dart_replacements`، نقاط قياس.
- `crates/nova-cli/src/main.rs` — `dump_mem_metrics()` (env `NOVA_MEM_PROFILE`)، يستبدل `std::env::var_os` بـ `nova_core::env::var` احتراماً لاختبار الحدود.
- `crates/nova-engine/Cargo.toml` — `nova-core` اختياري ضمن `dart-backend`.
- `crates/nova-models/src/nvm.rs` — لم يُعدّل في هذه المرحلة (بقي من المرحلة السابقة).
- ملفات جديدة: `crates/nova-dart/tests/memory_layout.rs`, `crates/nova-dart/tests/footprint.rs`, `crates/nova-models/tests/real_footprint.rs`.
- أدلة محفوظة: `$TMPDIR/opencode/nova_forensics/SHA256SUMS`, `runs2/*.log`, سجلات الاختبارات.

**أوامر ونتائج فعلية:**
- `cargo test --workspace --offline` → **1340 passed / 0 failed / 3 ignored**, 0 warnings.
- `cargo test --workspace --features dart-backend --offline` → **1341 passed / 0 failed / 3 ignored**, 0 warnings.
- `cargo test --release -p nova-dart --test memory_layout -- --nocapture` → 154 B/entry.
- `cargo test --release -p nova-dart --test footprint -- --ignored --nocapture` → 376848 tiles, base 154,542,080 B.
- `cargo test --release -p nova-models --test real_footprint -- --ignored --nocapture` → ffn 2,312,196,096 B, embed 466,747,392 B.
- 3× تشغيل F16 + 3× تشغيل DART مع `NOVA_DART_STAGES=1 NOVA_MEM_PROFILE=1`.

---

## 12. Limitations

- لا يوجد heap profiler خارجي (heaptrack/valgrind/perf غير مثبتة)، لذا لا يمكن نسبة كل بايت إلى سطر تخصيص محدد.
- `RssAnon` لا يفصل بين `Vec` و`BTreeMap` وغيرها من الحاويات الداخلية؛ فصلناها بالقياس الاصطناعي لـ `BTreeMap` فقط.
- تكلفة 132 B/entry مستنتجة من ΔRSS وليست مقيسة مباشرة لكل عقدة على حدة.
- لم يُقَم قياس بعد تطبيق أي تحسين — كل أرقام §8 حسابية وليست نتائج تشغيل.
- انحراف مخرجات DART عن F16 موثّق سابقاً لكنه **لم يُعاد قياسه** في هذه المرحلة.
- `DART_MEMORY_FORENSICS.md` هو تقرير تشخيصي؛ لم يتم أي Commit.
