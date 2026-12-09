# DART-C4 — Storage Architecture & Sequential Residual Streaming

**التاريخ:** 2026-11-24 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C3_PERFORMANCE_REPORT.md` SHA `ec93cc3e…`
**الأدلة:** `$TMPDIR/opencode/nova_c4/SHA256SUMS_FINAL` SHA `863f28c0…`

---

## 1. تشخيص C3

C3 أثبت أن 2.44 GB residual تُقرأ في كل pass، مع ~753,312 عملية قراءة عند 500 استدعاء GEMM، وRSS أثناء التوليد 3764 MiB، وزمن توكن >180 s. لم يكن واضحاً هل العشوائية في القراءة أم الحساب هي المسيطرة.

## 2. C4-A — Storage Forensics

فحص تنسيق `.dart` الحالي (`storage_layout.rs` على النموذج الحقيقي):

| القياس | النتيجة |
|---|---:|
| عدد البلاطات | 376,848 |
| انقلابات الترتيب الفيزيائي مقابل `tile_id` | **0** |
| فجوات بين مجموعات الموترات | 1,312,231,424 B |
| متوسط حجم البلاطة | 8,192 B |

البلاطات مرتبة فيزيائياً بالتسلسل داخل كل موتر؛ الفجوات هي أقسام الـ INT8 base بين الموترات. الوصول كان عشوائياً من حيث **تنفيذ seek لكل بلاطة** رغم الترتيب المتسلسل على القرص.

## 3. التصاميم المدروسة

| التصميم | القرار | السبب |
|---|---|---|
| إعادة ترتيب الملف + إصدار v3 | **لم يُنفّذ** | الترتيب الفيزيائي أصلاً متسلسل (0 انقلاب)؛ لا فائدة بإثبات من القياس |
| فهرس مشترك 256 MiB/1 GiB/16 MiB (C3) | مرفوض | thrashing أو توقف (موثّق في C3) |
| نافذة قراءة متسلسلة مشتركة | **مُختار** | نافذة واحدة مشتركة، حدّ ثابت، لا تعتمد على حجم النموذج |
| mmap | لم يُنفّذ | يتطلب `unsafe`/libc خارج السياق المسموح |
| double buffering | لم يُنفّذ | القياس لم يظهر أن I/O هو المسيطر (انظر §7) |

## 4. التصميم المختار

`SharedResidualIndex` يحتفظ بـ **FileCursor واحد** يضم مقبض الملف + نافذة `Vec<u8>` بحد **4 MiB** (تم رفعها من 256 KiB بعد قياس أفضل):

```text
tile request → is offset inside window?
   yes → slice + CRC32C + decode (no seek)
   no  → ONE bounded read of up to 4 MiB from tile offset → refill window
```
- النافذة **واحدة لكل ملف**.
- CRC يُحسب لكل بلاطة من نطاقها داخل النافذة ⇒ نفس التحقق، نفس الأخطاء.
- القفل `Mutex` يحمي المؤشر والنافذة معاً ⇒ تزامن آمن.
- لا تغيير في تنسيق `.dart`، لا إعادة توليد للنموذج، مسار C3 القديم (`ResidualFileStore::open` بدون shared) بقي كما هو.

## 5. الملفات المتغيرة

- `crates/nova-dart/src/file_store.rs` — `FileCursor`، نافذة 4 MiB، عدّادات `window_refills/window_bytes`، توسيع `DartIoSnapshot`.
- `crates/nova-dart/src/lib.rs` — تصدير الحقول الجديدة (عبر `DartIoSnapshot`).
- `crates/nova-engine/src/real_forward.rs` — عرض العدّادات في `DART-TRACE`.
- `crates/nova-cli/src/main.rs` — طباعة `window_refills/window_bytes`.
- `crates/nova-dart/tests/storage_layout.rs` — اختبار تشخيصي جديد (`#[ignore]`).
- `STATE.md` — تحديث الحالة.

## 6. قياسات I/O

نقطة المقارنة: 500 استدعاء GEMM، نفس النموذج/الprompt/البناء، متوسط 3 تشغيلات لـ C4.

| المقياس | C3 | C4 (نافذة 4 MiB) |
|---|---:|---:|
| `read_ops` | 753,312 | **1,603** (≈470× أقل) |
| بايتات مقروءة | 6.17 GB | 6.72 GB (+9% بسبب overshoot النافذة) |
| زمن GEMM التراكمي | 60,798 ms | **50,417 ms** (≈17% أسرع) |
| RSS أثناء التوليد | 3764 MiB | **3768 MiB** ✅ <4096 |

نتائج تشغيلات C4 الفردية عند 500 استدعاء: 55,425 / 48,645 / 47,183 ms.

## 7. زمن التوكين والسبب المتبقي

**لا يوجد توكن مكتمل خلال 180 s** في أي وضع (C3 وC4). الأهم: تشغيل مع `NOVA_DART_BUDGET=base` (لا يقرأ أي residual إطلاقاً) أيضاً تجاوز 180 s. ⇒ **القراءة ليست المسيطر الوحيد**؛ زمن الـ INT8 scalar GEMV لكل الطبقات/المواضع هو الجزء الأكبر. هذا يفسّر لماذا تحسّن I/O بنسبة 470× في عدد العمليات لم يترجم إلى تحسّن كبير في زمن التوكين.

## 8. الدقة (C4-F)

| الوضع | max_abs مقابل F16 |
|---|---:|
| Base Only | 0.015426248 |
| Partial | 0.015426248 |
| **Full Residual** | **7.748604e-7** |

`shared_index` و`dart_parity` و`storage_layout` تعمل؛ لم تعد مشكلة "إضافة residual دون ضرب في التنشيط".

## 9. الاختبارات

- `cargo test --workspace --offline` → **1341 passed / 0 failed / 4 ignored / 0 warnings**.
- `cargo test --workspace --features dart-backend --offline` → **1344 passed / 0 failed / 4 ignored / 0 warnings**.
- `cargo test -p nova-cli --features dart-backend --test dart_parity` → pass، full error 7.75e-7.
- `cargo test -p nova-dart --test shared_index` → pass.
- `cargo test --release -p nova-dart --test storage_layout -- --ignored` → 0 انقلاب.

## 10. مخاطر وقيود

- النافذة تقرأ حتى 4 MiB لكل refill؛ في الموترات الصغيرة قد تتجاوز حجم البيانات المطلوبة (overshoot 9%)، لكنها تبقى محدودة.
- تحسّن الزمن مقاس على 500 استدعاء (≈17%) وليس على توكن كامل (لم يكتمل).
- لا توجد أدوات profiling خارجية؛ القياسات من العدّادات الداخلية و`/proc`.
- `NOVA_DART_BUDGET` تشخيصي فقط؛ المسار الافتراضي لا يزال full residual.

## 11. أعمال غير مكتملة / قرار معماري مطلوب

- إكمال توكن واحد يتطلب تسريع **GEMV الأساسي** (SIMD INT8 بدل scalar) — خارج نطاق C4.
- خفض بايتات القراءة يتطلب تقليل حجم residual نفسها (قرار quantization جديد) — ممنوع في هذه المرحلة.
- Double buffering/تداخل IIO لم يُنفّذ لأن القياس أظهر أن الحساب هو المسيطر.

## 12. SHA256

```
$TMPDIR/opencode/nova_c4/SHA256SUMS_FINAL = 863f28c0062e7f00ff78e0a17ce48d5552b2d0866168eddfeaff44852fc6226d
DART_C3_PERFORMANCE_REPORT.md          = ec93cc3eea1a5cd0a7bbe79750c2751897fac95cfa8073089642a19ff2533593
```
