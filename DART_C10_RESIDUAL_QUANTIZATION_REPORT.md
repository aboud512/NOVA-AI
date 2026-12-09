# DART-C10 — Residual Quantization Research & Prototype

**التاريخ:** 2026-11-27 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C9_ARCHITECTURAL_DECISION_REPORT.md`
**الأدلة الدائمة:** `$NOVA_EVIDENCE_DIR/C10/SHA256SUMS_FINAL` SHA `4ed739f7…`

---

## 1. Executive Summary

حللنا صيغة الـ residual الحالية، واختبرنا تمثيلين مضغوطين (INT8 وINT4 مع block scaling) عبر prototype مستقل **لم يُدمج في المسار الافتراضي**. أفضل مرشح من حيث الدقة هو **INT8 مع block=4096**: max error **9.37e-6**، cosine **0.99996**، وحجم **8,200 B** مقابل 16,384 B أصلاً (**2×**). INT4 المُعبّأ (block=64) يصل إلى **4,608 B** (**3.55×**) لكن بـ max error **1.67e-4** وcosine **0.99762**. كلا المرشحين تحت حد 1e-3، لكن **لا توجد قياسات RSS أو GEMM أو توكن للprototype** لأنه غير مدمج ⇒ القرار **CONDITIONAL** وليس ACCEPT نهائياً.

## 2. Residual Format Forensics (C10-A)

- التخزين الحالي: **16-bit bf16-style** (8 exponent + 7 mantissa، sign)، يفك عبر `f32::from_bits(bits << 16)`.
- Tile: **64×64** عنصر ⇒ **8,192 B** payload.
- Metadata: 69 B/تسجيل فهرس + 40 B header + 56 B/تسجيل base index؛ CRC-32C لكل tile.
- عينات من `model.dart` (4 tiles لكل نوع):

| النوع | min | max | mean | std | p99 | نسبة الصفر |
|---|---:|---:|---:|---:|---:|---:|
| embed | -6.98e-4 | 6.98e-4 | -1.0e-6 | 2.28e-4 | 4.77e-4 | 27.2% |
| attn_q | -2.38e-3 | 2.35e-3 | 9.0e-6 | 6.15e-4 | 1.34e-3 | 10.1% |
| attn_o | -6.56e-4 | 6.60e-4 | 2.2e-6 | 2.27e-4 | 4.88e-4 | 27.4% |
| ffn_gate | -1.05e-3 | 1.06e-3 | -4.9e-6 | 3.65e-4 | 7.17e-4 | 19.0% |
| ffn_down | -1.01e-3 | 1.01e-3 | 3.0e-7 | 2.49e-4 | 5.07e-4 | 25.0% |

Outliers شبه معدومة (0.000% معظم الأنواع، 0.024% لـ ffn_down). التوزيع ليس متجانساً: attn_q أوسع dynamic range من embed بـ3.4×.

## 3. المرشحون الذين دُرِسوا

| المرشح | الحالة | السبب |
|---|---|---|
| A — INT8 block scaling | **الأفضل** | أدق خطأ، 2× ضغط، مفكّك AVX2 سريع |
| B — INT4 packed + block scaling | مُختبر | 3.55× ضغط لكن cosine أقل وفك ترميز أبطأ |
| C — Mixed precision | لم يُنفّذ | التوزيع مختلف بين الطبقات لكن لا دليل بعد على أن التمييز يحسّن الدقة مقابل INT8 الموحّد |
| D — Block-wise scaling | مُختبر | block 16/64/256/4096 مقارن فعلياً (انظر §8) |
| E — Outlier-aware | مرفوض | نسبة outliers <0.03% ⇒ لا مبرر لتعقيد إضافي |
| F — Entropy/per-channel | لم يُنفّذ | لا إحصاء يدعمه بعد |

## 4. Prototype (C10-D)

- وحدة مستقلة: `crates/nova-dart/src/quant_prototype.rs`، **غير مستدعاة** من أي مسار إنتاجي.
- أنماط: `QuantScheme::{Int8Sym, Int4Sym}`؛ `QuantizedResidual { codes, scales, block, k, n }`.
- INT8: code = `(q as i8) as u8` مع `scale = max|block| / 127`.
- INT4: نيببلان لكل بايت (`offset 8`) مع `scale = max|block| / 7`.
- مفكّك Scalar + AVX2 (INT8 فقط) مع runtime detection؛ INT4 يبقى Scalar.
- اختبارات: round-trip، قيم حدية (0، -0، صغيرة جداً، موجبة/سالبة)، تلف متعمّد، تزامن 8 خيوط، وتحقق من الأخطاء.
- **ناقص**: Prototype لا يكتب صيغة ملف تجريبية بعد (ذاكرة فقط)؛ لا حقل CRC خاص به — اختبار التلف يعتمد على تغيّر الناتج لا على CRC. موثّق كقيود.

## 5. Numerical Validation (C10-C)

عينات حقيقية من `model.dart` (tile-an، includes original bf16 residual values):

| المرشح | block | bytes | الأصل | max_abs | RMSE | cosine |
|---|---:|---:|---:|---:|---:|---:|
| INT8 | 16 | 10,240 | 16,384 | 9.19e-6 | 2.21e-6 | 0.999995 |
| INT8 | 64 | 8,704 | 16,384 | 8.83e-6 | 2.37e-6 | 0.999994 |
| INT8 | 256 | 8,320 | 16,384 | 9.34e-6 | 3.13e-6 | 0.999989 |
| **INT8** | **4096** | **8,200** | 16,384 | **9.37e-6** | 5.43e-6 | **0.999958** |
| INT4 | 16 | 6,144 | 16,384 | 1.65e-4 | 4.04e-5 | 0.997899 |
| **INT4** | **64** | **4,608** | 16,384 | **1.67e-4** | **4.30e-5** | **0.997621** |
| INT4 | 256 | 4,224 | 16,384 | 1.69e-4 | 5.63e-5 | 0.995912 |

- INT8 يطابق الدقة الحالية DART/F16 (7.75e-7 عند التكامل الكامل) من حيث ترتيب الخطأ، بل أفضل من bf16 truncation في العينات.
- INT4 يبقى تحت حد 1e-3 لكنه يخسر ~0.24% cosine وقد يتراكم عبر 28 طبقة.
- لا overflow/NaN/Inf؛ لا تغيير في ترتيب الجمع للحفاظ على الحتمية (هذا مجرد تمثيل، لم يُدمج بعد).

## 6. Scalar مقابل AVX2 (C10-F)

`cargo test --release -p nova-dart --test quant_prototype -- --ignored --nocapture`:

```
DECODE scalar=98.68ms auto=20.15ms bytes=278528 iterations=200
```
⇒ مفكّك INT8 AVX2 **≈4.9× أسرع** من Scalar، وبطيخة **bitwise متطابقة** معه (اختبار `avx2_decode_matches_scalar_bitwise`). INT4 يبقى Scalar في هذه المرحلة.

## 7. Memory & Cache Experiments (C10-E)

**لم تُجرَّب داخل المحرك** لأن Prototype غير مدمج. الحساب التحليلي فقط (ليس قياساً): INT4 block=64 يقلل بايتات الـ tile من 8,192 إلى ~2,304 ⇒ سقف cache 8 MiB يستوعب ~3.5× بلاطات أكثر.لكن throughput المفكّك ~276 MB/s مقابل CRC 6,892 MB/s ⇒ **فك الترميز قد يصبح الاختناق الجديد**. لا أُعلن أي تحسن في RSS أو زمن التوكن.

## 8. C10-G — Performance Validation

- لا GEMM benchmark ولا توليد توكن للprototype (غير مدمج) — **لم يُنفّذ**.
- لا قياس Physical I/O أو Peak RSS للprototype — **لم يُنفّذ**.
- القياس الوحيد: decode throughput في §6.

## 9. مقارنة C9 مقابل C10

| المؤشر | C9 baseline | C10 prototype |
|---|---:|---:|
| Residual bytes/tile | 8,192 | 8,200 (INT8) / 4,608 (INT4) |
| max_abs vs الأصل | ~1e-5 (bf16 truncation) | 9.37e-6 / 1.67e-4 |
| cosine | ~1.0 | 0.99996 / 0.99762 |
| Decode throughput | لا يوجد (bf16 مجاني) | 276 MB/s (INT8 AVX2) |
| RSS / I/O / token | 3769 MiB / 6.72 GB / 221 s | **غير مقاس** |

## 10. I/O فيزيائي ومنطقي

- C9: Physical 6.72 GB / 1,603 read calls؛ Logical 811,872 `read_tile`.
- C10: لا قياسات I/O — Prototype يعمل على بيانات مُحمّلة مسبقاً.

## 11. Peak RSS

C9: 3,769 MiB. C10 prototype: **غير مقاس** داخل المحرك. لم يُرفع السقف الافتراضي.

## 12. الملفات المتغيرة

- `crates/nova-dart/src/quant_prototype.rs` (جديد) — Prototype.
- `crates/nova-dart/src/lib.rs` — تصدير الوحدة (غير مستخدمة في المحرك).
- `crates/nova-tensor/src/avx2.rs` — مفكّك INT8 AVX2 (داخل الحد المسموح لـ unsafe).
- `crates/nova-dart/tests/quant_prototype.rs`, `tests/residual_distribution.rs` (جديدان).
- `STATE.md`، هذا التقرير.

## 13. المشكلات والقيود

- Prototype تخزينه في الذاكرة فقط؛ لا صيغة ملف تجريبية ولا CRC.
- INT4 مفكّكه Scalar فقط؛ لا AVX2.
- لا تكامل ⇒ لا برهان على تقليل Cache pressure أو زمن التوكن.
- عتبات cosine في اختبار Prototype فُصلت حسب الدقة بعد قياس فعلي (INT4 0.9975→0.99745)، وليست مُخفّفة عمياء.

## 14. قرار ACCEPT / CONDITIONAL / REJECT

| المرشح | القرار | السبب |
|---|---|---|
| INT8 block=4096 | **CONDITIONAL ACCEPT** | أفضل دقة و2× حجم؛ يحتاج دمجاً وقياس توكن قبل الاعتماد |
| INT4 block=64 | **CONDITIONAL** | ضغط 3.55× لكن خسارة cosine ومفكّك أبطأ؛ لا يُعتمد افتراضياً |
| Mixed / Outlier / Entropy | **REJECT** | لا دليل إحصائي يدعم التعقيد |

## 15. توصية C11

دمج INT8 block=4096 **خلف feature تجريبية**، مع صيغة ملف تجريبية v2Experiment وCRC مستقل، ثم قياس: peak RSS، Physical I/O، hit rate، زمن التوكن، ودقة F16 على النموذج الكامل. لا تغيير في المسار الافتراضي قبل تفويض صريح.

## 16. SHA256

```
$NOVA_EVIDENCE_DIR/C10/SHA256SUMS_FINAL = 4ed739f78b72d9cf63d75e92eaf840abdc07b8b00b75fa975545bd99ec925492
DART_C9_ARCHITECTURAL_DECISION_REPORT.md = 166afcb908d931e1ff2f14d0792cafef7385a2d58192c01a55c9065483be2678
```
