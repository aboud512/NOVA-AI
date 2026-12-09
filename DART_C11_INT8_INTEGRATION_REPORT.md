# DART-C11 — INT8 Experimental Integration Report

**التاريخ:** 2026-11-27 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C10_RESIDUAL_QUANTIZATION_REPORT.md` SHA `acdd1bf2…`
**الأدلة الدائمة:** `$NOVA_EVIDENCE_DIR/C11/SHA256SUMS_FINAL` SHA `f9b1a1de…`
**ملف تجريبي:** `NOVA-1/model_int8exp.bin` — 1,591,806,016 B — SHA256 `0e789939…`

---

## 1. الملخص التنفيذي

تم حسم تعارض الحجوم، وتصميم صيغة **DART v2Experiment** القابلة للكتابة والقراءة والتحقق، ودمج INT8 block-scaled خلف feature `dart-int8-experimental` مع بقاء BF16 هو الافتراضي. وُجّد ملف INT8 تجريبي حقيقي من `model.nvm` (376,848 بلاطة) وأُعيد فتحه والتحقق من 8 بلاطات موزعة عبر النموذج: **max_abs 3.6e-6 إلى 1.18e-5** (<1e-3). **لم يُدمج INT8 في `RealModel::load_dart` بعد**، لذا لا توجد قياسات RSS أو Physical I/O أو زمن توكن — لا تُعلن أي تحسين أداء.

## 2. حالة المشروع قبل C11

BF16 هو التنسيق الافتراضي؛ C1–C9 محفوظة؛ Prototype INT8 في `quant_prototype.rs`؛ C10 رفض اعتماده قبل دمج وقياس.

## 3. سبب تعارض الحجوم (C11-A)

C10 قاس **8192 عنصراً** (tile 64×128) لا 4096 عنصراً:

| الحالة | عناصر | Raw BF16 | INT8 codes | Scales | إجمالي C10 |
|---|---:|---:|---:|---:|---:|
| C10 INT8 block=4096 | 8,192 | 16,384 B | 8,192 B | 2×4=8 B | **8,200 B** |
| C10 INT4 block=64 | 8,192 | 16,384 B | 4,096 B (packed) | 128×4=512 B | **4,608 B** |

208 بايت الـ8200 كانت payload+scales **دون CRC أو header**. أما بلاطة DART الحقيقية فهي 64×64=4096 عناصر ⇒ BF16 8,192 B، INT8 block=4096 = 4,104 B، INT4 block=64 = 2,304 B. أثبت الاختبار `serialized_size_forensics_per_8192_element_tile` الأرقام المذكورة.

## 4. الحجم الفعلي ونسب الضغط

من ملف v2Experiment الحقيقي:

| المكوّن | البايتات |
|---|---:|
| quantized payload | 1,543,569,408 |
| block scales | 24,118,272 |
| tile index | 24,118,272 |
| header | 64 |
| **إجمالي الملف** | **1,591,806,016** |

BF16 residual في `model.dart` = 3,087,138,816 B ⇒ **ضغط ملف Residual الكامل ≈1.94×**. على مستوى payload فقط: 4096→4104 B لكل tile INT8 (2× مقابل BF16 باستثناء الـ scales؛ مع scales 4104/8192 = 1.996×). **هذا ضغط تخزين، وليس دليلاً على تقليل RSS أو I/O بعد.**

## 5. تصميم v2Experiment

- Magic `DARTEXP1`، version=1، quant_type=INT8، block_size، tile dims، element count، scale encoding=f32_le، metadata/payload lengths، checksum alg=CRC32C، flags، reserved، و**header CRC** (CRC32C على أول 60 بايت).
- Tile record 64 B: tensor_id، tile_id، k/n ranges، block_count، payload/scale offsets، **tile CRC**، reserved.
- **قرار CRC**: لكل tile CRC مستقل يغطي `scales || payload`؛ وCRC للفهرس في الهيدر؛ وCRC للهيدر نفسه. لا خلط مع CRC ملف BF16 القديم.
- Endianness صغير صريح؛ لا تسلسل لبنية Rust الخام.
- الإصدار غير المدعوم يُرفض؛ التلف يُرفض بـ `ChecksumMismatch` أو `InvalidTileMetadata` لا بفك جزئي.

## 6. Encoder / Decoder

- Encoder من `quant_prototype.rs`: `scale = max|block| / 127`، `round()`، `clamp(-127,127)`، الأصفار code=0، INT8 two's-complement. حتمي لنفس المدخلات.
- **تصحيح مهم**: block=4096 فشل على بلاطات حقيقية بـ max_abs 1.8e-3 إلى 2.4e-3 (outlier يرفع الـscale). القياس أثبت أن **block=256** يحفظ الخطأ ~6e-6 بزيادة 56 B فقط لكل tile ⇒ اعتمده v2Experiment.
- Decoder Scalar + AVX2 (INT8 فقط، داخل `avx2.rs`) مع runtime detection و `NOVA_INT8_FORCE_SCALAR`؛ متطابقان bitwise.

## 7. Feature gating

- `dart-int8-experimental` في `nova-dart` و`nova-cli` (مع `dart-backend`).
- عند تفعيل `dart-int8-experimental` فقط: وحدة `experimental_format` وأمر `nova convert-int8`.
- BF16 `.dart` و`SharedResidualIndex` و`load_dart` الافتراضي **لم تتغير**. لا fallback صامت بين التنسيقين.
- `nova convert-int8` بدون feature يُرفض برسالة واضحة.

## 8. الملفات المتغيرة

`crates/nova-dart/src/experimental_format.rs` (جديد)، `lib.rs`، `Cargo.toml`، `crates/nova-cli/src/main.rs`، `Cargo.toml`، `crates/nova-tensor/src/avx2.rs` (مفكّك INT8)، `STATE.md`، هذا التقرير، واختبارات `experimental_format.rs` / `quant_prototype.rs`.

## 9. نتائج الاختبارات

- `cargo test --workspace --offline` → **1354 passed / 0 failed / 10 ignored / 0 warnings**.
- `cargo test --workspace --features dart-backend,dart-int8-experimental` → **1361 passed / 0 failed / 11 ignored / 0 warnings**.
- `experimental_format`: round-trip، أحجام، تلف الهيدر/ال payload/الفهرس، truncation، إصدار غير مدعوم، تزامن 8 خيوط — كلها **PASS**.
- `dart_parity` (BF16/F16) — لم يتأثر.

## 10. Numerical Validation (real model)

8 بلاطات موزعة (0، 1، 100، 1000، 10000، 100000، 200000، 376847) مقابل residual BF16 الأصلي:

| tile | max_abs |
|---:|---:|
| 0 | 5.37e-6 |
| 1 | 5.91e-6 |
| 100 | 5.05e-6 |
| 1000 | 3.61e-6 |
| 10000 | 4.87e-6 |
| 100000 | 6.56e-6 |
| 200000 | 1.03e-5 |
| 376847 | 1.18e-5 |

كلها <1e-3. لا NaN/Inf؛ لا overflow.

## 11. Loader وShared Index

الملف التجريبي أُعيد فتحه: **376,848 بلاطة**، مطابق لعدد بلاطات BF16؛ قُرئت بلاطات عشوائية ومتسلسلة وبتزامن؛ CRC لكل بلاطة نجح. `tile_tensor_id` يطابق توزيع BF16.

## 12. قياسات الذاكرة والقراءة المتاحة

**لم تُقس** داخل المحرك لأن INT8 غير موصول بـ `load_dart`. المتاح من هذا العمل: حجم الملف التجريبي (1.59 GB)، عدد البلاطات، وحجم كل بلاطة. لا RSS peek، لا Physical I/O، لا زمن GEMM/توكن.

## 13. I/O فيزيائي/منطقي

لا قياسات C11 للمحرك؛ الأرقام المرجعية C9 (6.72 GB / 1,603 read calls / 811,872 logical) خاصة بمسار BF16 وحده.

## 14. ما لم يُنفّذ

- لا دمج في `RealModel::load_dart` ⇒ لا استدلال INT8 فعلي.
- لا قياس RSS/Physical I/O/زمن التوكن.
- INT4 لم يُدمج؛ Encoder time وdecode-through-engine لم يُقسا.
- لا صيغة `.dart` تجريبية بامتداد رسمي — الملف `.bin` مستقل.

## 15. المخاطر والقيود

- block=256 زاد metadata بنسبة ~56 B/tile؛ لا يزال ضمن هدف الحجم.
- Prototype `quant_prototype.rs` بقي كما هو (C10 لم يُحذف).
- لا اختبار على CPU قديم حقيقي؛ Scalar متاح عبر `NOVA_INT8_FORCE_SCALAR`.

## 16. التوافق مع BF16

**VERIFIED**: المسار الافتراضي لم يتغير، اختبارات BF16/F16 وShared Index نجحت، ملفات `.dart` القديمة لم تُمس.

## 17. القرار

**EXPERIMENTAL — CONDITIONAL**. v2Experiment جاهزة للكتابة والقراءة والتحقق؛ INT8 دقيق على عينات حقيقية؛ لكن دون دمج محركي وقياس أداء لا يُعتمد رسمياً.

## 18. توصية C12

ربط `ExperimentalResidualIndex` بمسار `load_dart` خلف feature، مع قياس: peak RSS، Physical I/O، hit rate، decode overhead، زمن التوكن، ومقارنة DART/F16 على كل الطبقات قبل أي قرار اعتماد.

## 19. SHA256

```
$NOVA_EVIDENCE_DIR/C11/SHA256SUMS_FINAL = f9b1a1de114d41ac1984fdb92e20ed426a30372ddbb2ac08e953cd3fdcf75362
NOVA-1/model_int8exp.bin = 0e789939ebbc200d0bb4e287f9211a29ef64fc03aca9cc95def8b87b782fe17e
DART_C10_RESIDUAL_QUANTIZATION_REPORT.md = acdd1bf2884ea7236b79ffa3b4fec4124696b6f69e2b4c0b3eb5cf36d0b58cf6
```
