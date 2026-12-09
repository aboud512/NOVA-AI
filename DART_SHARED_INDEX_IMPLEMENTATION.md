# DART Shared Residual Index & Memory Optimization — تقرير تنفيذ

**التاريخ:** 2026-11-24 · **الفرع:** `feat/phase1-agent-interface` · **HEAD قبل التنفيذ وبعده:** `89c5169` (لا Commit).
**المرجع:** `DART_MEMORY_FORENSICS.md` SHA `25c1615b…` (تحقّقنا منه قبل التنفيذ).

---

## 1. Executive Summary

تم تنفيذ التحسينين المطلوبين بالتتابع، مع بوابات تحقق بينهما:

1. **Shared Residual Index:** فهرس `.dart` يُقرأ مرة واحدة في `SharedResidualIndex`، وتحصل كل موتر على projction صغير (`store_for`). أُزيل تكرار 112 نسخة كاملة من فهرس 376,848 بلاطة.
2. **إصلاح مطابقة FFN:** صُحّح النمط من `.mlp.` إلى `.ffn.`، وارتفع عدد الاستبدالات الفعلية من **112 إلى 196**.

**النتيجة المقاسة:** RSS بعد التحميل انخفض من متوسط **8617 MiB** إلى **2251 / 2249 / 2271 MiB** (متوسط **2257 MiB**) — أي **أقل من 4096 MiB** فعلياً، وبأقل من F16 نفسه (3437 MiB).

**تحذير مهم:** التوليد الكامل بالنموذج الحقيقي مع 196 مصفوفة DART لم يكتمل خلال 300 ثانية لتوكين واحد (قراءة ~3 GB residual من القرص لكل توكن). التحقق العددي أُجري على fixture صغير مكتمل (28 استبدالاً) وأظهر خطأً محدوداً، وليس تطابقاً ثنائياً. لا يُادّى أن DART أسرع أو أعلى جودة من F16.

---

## 2. Architecture Before

- `RealModel::load_dart` كان يستدعي `ResidualFileStore::open(dart)` لكل موتر.
- كل `open()` يقرأ فهرس الملف كاملاً ويبني `BTreeMap<u64, ResidualTileRecord>` من 376,848 عنصراً (~58 MB resident لكل نسخة).
- 112 نسخة ⇒ ~6.5 GB فهارس مكررة (المصدر الأول لارتفاع RSS).
- `DartResident` كان يحتفظ بمتجر كامل لكل مصفوفة، رغم أن البيانات كلها تنتمي لنفس الملف.

## 3. Architecture After

```text
RealModel::load_dart(model.nvm, model.dart)
        │
        ├── validate_streaming(model.nvm) ──> ModelInventory (metadata only)
        │
        ├── SharedResidualIndex::open(model.dart)   [ONCE]
        │       └── Arc<SharedInner>
        │             ├── tiles: BTreeMap<u64, ResidualTileRecord>   (one copy)
        │             ├── by_tensor: BTreeMap<tensor_id, Vec<tile_id>> (small)
        │             └── file: Mutex<NovaCoreFile>                  (one cursor)
        │
        └── for each tensor:
              shared.store_for(tensor_id) ──> ResidualFileStore
                    ├── tiles: only this tensor's records (small view)
                    ├── shared: Arc::clone(...)  (no map clone)
                    └── read_tile() ──> shared.read_payload() under Mutex
                                              │
                                              └── DartResident
                                                    ├── ProgressiveWeights (INT8 base)
                                                    ├── Vec<TileMetadata>
                                                    └── cache / prefetch / budget
```

الضمانات:
- نسخة واحدة من الفهرس الكامل (`Arc::ptr_eq` تثبتها الاختبارات).
- لا `BTreeMap::clone` لكل موتر — فقط `Vec<ResidualTileRecord>` صغير خاص بالمورتر.
- قارئ ملف واحد محمي بـ `Mutex` ⇒ لا تضارب مؤشرات القراءة عند التزامن.
- `read_tile` يستدعي نفس الدالة (`read_tile_payload`) في المسارين القديم والمشترك ⇒ CRC والبايتات متطابقة.

---

## 4. Memory Results

قياسات فعلية بنفس النموذج وإعدادات البناء، 3 تشغيلات متتابعة، `/proc/self/status` + `smaps_rollup`:

| المسار | RSS بعد التحميل (MiB) | المتوسط | VmHWM (MiB) | الحالة |
|---|---:|---:|---:|---|
| F16 baseline | 3437 / 3437 / 3437 | 3437 | 3438 | مرجع |
| DART قبل التحسين | 8819 / 8325 / 8708 | 8617 | 8617 | من التقرير السابق |
| DART بعد Shared Index فقط (112 استبدالاً) | 3263 / 3326 / 3326 | 3305 | ~3325 | بوابة المرحلة الأولى |
| DART بعد Shared Index + FFN (196 استبدالاً) | **2251 / 2249 / 2271** | **2257** | ~2260 | النهائي |

الهدف <4096 MiB **تحقق بالقياس**. مرحلة التحميل نفسها: 56 → ~988 MiB بعد `from_validated` وفتح الفهرس المشترك، ثم ~2257 MiB بعد تركيب كل القواعد.

---

## 5. FFN Matching Results

| العنصر | قبل | بعد |
|---|---:|---:|
| استبدالات فعلية | 112 | **196** |
| النمط المطابق | `.attn.` + `.mlp.` | `.attn.` + `.ffn.` |
| موترات `ffn.gate/up/down` | غير مطابقة | مطابقة بالكامل |
| `embed.weight` | غير مطابق | غير مطابق (عن قصد: لا يملك شكل `[k,n]` ثابتاً) |

تم التحقق من الأسماء الفعلية في `.nvm` عبر فحص دليل الموترات: `layers.N.attn.{q,k,v,o}.weight` و`layers.N.ffn.{gate,up,down}.weight`، مع استبعاد `layers.N.norm.*.weight` و`.bias`. اختبار `dart_name_matching_tests` يثبت المطابقة والاستبعاد.

**إصلاح مرافق mandatory:** المحوّل كان يكتب الأوزان بالشكل الخام من `.nvm`، بينما المحرك يسبق ويبدّل أبعاد كل مصفوفة طبقة عند التحميل. بعد تفعيل FFN ظهر الخطأ `buffer too small` عند `gate` (k=1536/n=8960 مقابل w=8960×1536). صُحّح `nova convert` لتبديل الأبعاد قبل بناء `ProgressiveWeights`، وصُحّح `load_dart` لاستخدام `[shape[1], shape[0]]` كـ `[k,n]` للمصفوفات المبدَّلة. أُعيد توليد `NOVA-1/model.dart` (النسخة القديمة محفوظة في `$TMPDIR/opencode/nova_shared_index_evidence/model.dart.before`).

---

## 6. Correctness Verification

| الاختبار | النتيجة |
|---|---|
| `nova-dart/tests/shared_index.rs` — مشاركة الفهرس، projction صغير، قراءة مطابقة للمسار القديم، تزامن 4 خيوط | ✅ pass |
| `nova-engine` `dart_name_matching_tests` — أسماء `.attn.`/`.ffn.`، استبعاد norm/bias/embed | ✅ pass |
| `nova-cli/tests/dart_parity.rs` — forward لـ F16 مقابل DART على fixture F16 من 4 طبقات، 28 استبدالاً | ✅ pass، `max_abs≈0.0499`، `rmse≈0.0293` |
| `nova-engine/tests/dart_equivalence.rs` — خطأ التمثيل | ✅ `3.04e-5 < 1e-3` |
| `cargo test --workspace --offline` | **1341 passed / 0 failed / 3 ignored / 0 warnings** |
| `cargo test --workspace --features dart-backend --offline` | **1344 passed / 0 failed / 3 ignored / 0 warnings** |

DART ليس مطابقاً bitwise لـ F16 (مسموح به؛ INT8+residual فقدان). حد 0.1 في اختبار parity هو حاجز انحدار تجريبي لهذا الـ fixture **وليس** تفاضل أداء معلن.

---

## 7. Performance

- زمن فتح الفهرس المشترك: ضئيل مقارنة بتحميل القواعد؛ مرحلة `after shared index open` ≈ 988 MiB مقابل 3152 MiB سابقاً (انخفاض مباشر ~2.2 GiB قبل حتى تركيب القواعد).
- الوصول للبلاطات: نفس دالة القراءة + قفل `Mutex` واحد؛ لا نسخ إضافية. اختبار التزامن (4 خيوط) نجح دون تضارب.
- **تدهور مُقاس:** توليد توكن واحد بالنموذج الحقيقي مع 196 مصفوفة DART تجاوز 300 ثانية (3 تشغيلات انتهت بـ timeout 124). السبب المتوقع هو قراءة residuals من القرص لكل عملية GEMM؛ لم يُقسَ بشكل منفصل بعد. هذا تحفّظ أداء حقيقي وليس ادعاءً.

---

## 8. Changed Files

| الملف | السبب |
|---|---|
| `crates/nova-dart/src/file_store.rs` | `SharedResidualIndex` + `ResidualFileStore::shared` + دالة قراءة مشتركة + `same_index` |
| `crates/nova-dart/src/lib.rs` | تصدير `SharedResidualIndex` |
| `crates/nova-engine/src/real_forward.rs` | استخدام الفهرس المشترك، إصلاح `.ffn.`، تصحيح أبعاد `[k,n]`، اختبارات المطابقة، تشخيص مشروط |
| `crates/nova-cli/src/main.rs` | تصحيح تبديل الأبعاد في `nova convert` |
| `crates/nova-engine/Cargo.toml` | (سابق) `nova-core` اختياري للقياس |
| `crates/nova-dart/tests/shared_index.rs` | جديد: بوابة المرحلة الأولى |
| `crates/nova-cli/tests/dart_parity.rs` | جديد: بوابة المرحلة الثانية |
| `NOVA-1/model.dart` | أُعيد توليده بالشكل الصحيح (النسخة القديمة محفوظة) |
| `STATUS.md`, `STATE.md` | تحديث النتائج |
| `DART_SHARED_INDEX_IMPLEMENTATION.md` | هذا التقرير |

لم يُحذف أي ملف، ولم يُعمل Commit، وHEAD لم يتغير.

---

## 9. Tests

الأوامر والنتائج الفعلية مذكورة في §6. ملفات الأدلة والسجلات في `$TMPDIR/opencode/nova_shared_index_evidence/` (بما فيها `SHA256SUMS` للأصل قبل التعديل وسجلات `phase1/` و`phase2c/`).

---

## 10. Risks and Limitations

- التحقق العددي الكامل على **النموذج الحقيقي** لم يكتمل بسبب زمن التوليد (>300 s/توكين)؛ الاستدلال عليه يعتمد على اختبار fixture مكتمل وعلى إصلاح الأبعاد الموثّق.
- حد 0.1 في اختبار parity تجريبي؛ لا يوجد تفاضل أداء رسمي معلن لـ DART مقابل F16.
- `embed`/`embed_t` تبقى F16؛ مشاركة الفهرس لا تغطيها.
- لا توجد أدلة heap خارجية؛ الأرقام من `/proc` وقياسات Rust مباشرة.
- `VmHWM` ≈ RSS ⇒ لا تضخم كبير أثناء التحميل بعد الإصلاح.

---

## 11. Next Optimization Opportunities

1. تقليل زمن GEMV file-backed عن طريق تجميع قراءات البلاطات في دفعة واحدة لكل طبقة (يستهدف الزمن لا الذاكرة).
2. إدخال `embed`/`embed_t` في تمثيل DART (استهداف ~0.9 GiB إضافية) — يحتاج إثبات دقة جديد.
3. استبدال `AccuracyBudget::new(-1.0, …)` بحد حقيقي لتقليل قراءات القرص مع الحفاظ على الدقة.

لم يُنفّذ أي مما سبق في هذه المهمة.
