# DART-C6 — Hardware Accelerated CRC32C

**التاريخ:** 2026-11-24 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C5_SIMD_PERFORMANCE_REPORT.md` SHA `54637178…`
**الأدلة:** `$TMPDIR/opencode/nova_c6/SHA256SUMS_FINAL` SHA `42f1dea7…`

---

## 1. تشخيص التنفيذ السابق

`nova_ir::crc32c::crc32c` كان جدول-byte-at-a-time: `crc32c_step` لكل بايت. C5 قاس أن CRC يستهلك ~47% من زمن GEMM (3.608 s CRC مقابل 7.722 s GEMM عند 100 استدعاء GEMM). كل بلاطة (8192 B) تتحقق مرة واحدة عند القراءة الفعلية؛ مع نافذة C4 تُقرأ 4 MiB دفعة واحدة ويُحسب CRC لكل بلاطة من نطاقها. **لا توجد عمليات تحقق مكررة على نفس البيانات**: كل قراءة نافذة تُنتج CRC لكل بلاطة داخلها مرة واحدة. التحقق لا يمكن تعطيله دون إضعاف نموذج السلامة، لذا حُسّن التنفيذ لا الحذف.

## 2. التصاميم المدروسة

| التنفيذ | الحالة | السبب |
|---|---|---|
| Scalar byte-at-a-time | مُبقى كمرجع و fallback | متاح دائماً، بلا متطلبات عتاد |
| Slicing-by-8 | مُنفّذ في `nova_ir::crc32c` | 3.9× أسرع من Scalar، صافٍ وآمن |
| SSE4.2 `CRC32` | **مُختار** | 20× أسرع من Scalar في microbenchmark، ويتطلب SSE4.2 متوفراً على الجهاز |
| PCLMULQDQ | **لم يُنفّذ** | يحتاج folding/reduction مختلف ونطاق `unsafe` أكبر؛ لا يوجد قياس يدعم فائدته على بلاطات 8 KiB؛ المستخدم لم يطلب إلزاماً به |

المعالج الحالي يبلغ `sse4_2` و`pclmulqdq`؛ لكن الاختيار تم بالقياس لا بافتراض التوفر.

## 3. التصميم الجديد ومواضع `unsafe`

- نواة SSE4.2 في `nova-tensor/src/avx2.rs`: دالة `#[target_feature(enable="sse4.2")] unsafe fn` واحدة، تُستدعى فقط بعد `is_x86_feature_detected!("sse4.2")`. تقرأ 8 بايتات لكل `_mm_crc32_u64` ثم بايتات الذيل بـ `_mm_crc32_u8`، وتبدأ من `0xffff_ffff` وتُقلب النتيجة — مطابق تماماً للمرجع.
- `unsafe` مقصور على `avx2.rs` (و`sse2.rs`) وفق اختبار `unsafe_boundary` الذي تم تجاوزه.
- `nova-tensor/src/crc32c_hw.rs`: مُوزّع آمن بالكامل (`Auto`, `ForceScalar`, `ForceSlicing8`, `ForceHardware`) مع fallback إلى Slicing8 عند غياب SSE4.2. Core 2 Duo يعمل على المسار البرمجي.
- `nova-ir` يبقى خالياً من `unsafe`؛ `crc32c` المرجعي لم يتغير.
- `nova-dart/src/file_store.rs`: مسار النافذة المشتركة يستخدم `crc32c_fast` مع مفتاح تشخيصي `NOVA_CRC_POLICY=scalar|slicing8` للمقارنة. لا تغيير في تنسيق `.dart` أو ترتيب البيانات أو نافذة 4 MiB.

## 4. الملفات المعدّلة

- `crates/nova-ir/src/crc32c.rs` — إضافة `crc32c_slicing8` (safe، جدول 8×256).
- `crates/nova-tensor/src/avx2.rs` — نواة CRC العتادية.
- `crates/nova-tensor/src/crc32c_hw.rs` (جديد) — المُوزّع والسياسات.
- `crates/nova-tensor/src/lib.rs` — تصدير الوحدة.
- `crates/nova-dart/src/file_store.rs` — ربط نافذة القراءة بـ `crc32c_fast`.
- `crates/nova-tensor/tests/crc32c_hw.rs` (جديد) — التكافؤ/التلف/التزامن/Microbenchmark.
- `STATE.md`.

## 5. نتائج CRC Correctness

`cargo test -p nova-tensor --test crc32c_hw`:
- أحجام 0,1,7,8,15,16,64,256,4096,8192,65536 مع 3 بذور ومخزن مؤقت غير محاذي: **كل BACKENDS متطابقة مع المرجع bitwise**.
- تلف متعمّد: كل الخلفيات تكتشفه.
- 8 خيوط متزامنة: نفس النتيجة.
- `ForceHardware` يرفض فقط عند غياب الدعم؛ `ForceScalar` يعمل دائماً.
- `unsafe_boundary`: ناجح بعد نقل النواة إلى `avx2.rs`.

## 6. Microbenchmark (4 MiB، 20 تكراراً)

```
CRC throughput: scalar=337 MiB/s slicing8=1330 MiB/s fast=6892 MiB/s
```
硬件 ≈20× Scalar، و≈5.2× Slicing-by-8.

## 7. المسار المتكامل (نفس النموذج/الprompt/البناء)

### CRC وGEMM عند 100 و500 استدعاء

| المقياس | C5 (مرجع) | C6 |
|---|---:|---:|
| CRC عند 100 استدعاء | 3608 ms | **203 ms** (≈17.8× أسرع) |
| GEMM عند 100 استدعاء | 7722 ms | **4846 ms** |
| GEMM عند 500 استدعاء (متوسط 3) | 41,547 ms | **23,202 ms** (≈44% أسرع) |

### زمن التوكن الكامل (مقارنة بنفس البناء عبر `NOVA_CRC_POLICY`)

| تنفيذ CRC | زمن توكن واحد |
|---|---:|
| Scalar | **>420 s** (انتهى بـ timeout) |
| Slicing-by-8 | **285.6 s** |
| **SSE4.2 (الافتراضي)** | **229.5 s** |

ملاحظة: تحسن GEMM التراكمي لا يعود كله إلى CRC؛ نواة SIMD في C5 بقيت كما هي. جزء من الفرق يعود لتقليل زمن انتظار CRC داخل القفل المشترك وتحسن التدفق.

### الذاكرة

RSS أثناء التوليد: **3769 MiB** (عند 1300 استدعاء) — ✅ أقل من 4096 MiB.

### I/O

`file_bytes` و`file_ops` و`window_refills` مطابقة لـ C4/C5 (6.72 GB و1603 عند 500 استدعاء) — CRC لا يغيّر حجم القراءة.

## 8. اختبارات المشروع

- `cargo test --workspace --offline` → **1347 passed / 0 failed / 6 ignored / 0 warnings**.
- `cargo test --workspace --features dart-backend --offline` → **1350 passed / 0 failed / 6 ignored / 0 warnings**.

## 9. القيود والمخاطر

- SSE4.2 مشروط بالكشف وقت التشغيل؛ لا يوجد اختبار على معالج قديم حقيقي، فقط `ForceScalar`/`ForceSlicing8` على نفس الجهاز.
- PCLMULQDQ لم يُنفّذ؛ القرار موثّق في §2.
- زمن التوكن ما زال ~230 s؛ التحسين لا يصل إلى مستوى F16.
- لا يُدعى أن CRC وحده مسؤول عن تحسن GEMM؛ القياسات منفصلة.

## 10. أعمال غير مكتملة

- تحسين تطبيق الـ residual نفسه (bf16 decode + gather) — الاختناق التالي المحتمل.
- ARM NEON CRC32 على منصات ARM.
- PCLMULQDQ بعد microbenchmark يثبت جدواه.

## 11. SHA256

```
$TMPDIR/opencode/nova_c6/SHA256SUMS_FINAL = 42f1dea770bfef0b83dab5bde0cd663aaaf98eede4919b8ed973562cf06111a3
DART_C5_SIMD_PERFORMANCE_REPORT.md    = 5463717812b257a95d4d977c3ed07fae8a0450195669e2281b201fae47ed0abe
```
