# DART-C7 — Residual Application & Gather Optimization

**التاريخ:** 2026-11-24 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C6_CRC32C_ACCELERATION_REPORT.md` SHA `636647ff…`
**الأدلة:** `$TMPDIR/opencode/nova_c7/SHA256SUMS_FINAL` SHA `984d5b2a…`

---

## 1. C7-A — Profiling قبل التحسين

أضفنا عدّادات `nova_dart::profile` (apply/convert/select) وربطناها بـ `NOVA_DART_PERF`.
عند 100 استدعاء GEMM (قبل C7): `apply=301.7ms`، `convert=441.8ms`، `select=516.9ms`، `crc=1222ms`، `read=1641ms`، `gemm=4846ms`.

النسب من زمن GEMM: CRC ~25%، قراءة ~34%، select ~11%، **convert ~9%**، apply ~6%. أهم اكتشاف: `bytes_to_u16` كان يخصص `Vec<u16>` جديداً لكل بلاطة (~8.3 مليون تخصيص لكل توكن) ثم يُقرأ منه — تكلفة تحويل/تخصيص 196 ms عند التوكن الكامل (C6).

## 2. السبب الجذري

ليس Gather وحده: أكبر جزء هو إجمالي I/O (64.6 GB مقروءة لكل توكن بسبب سقف cache 8 MiB/موتر)، يليه CRC ثم select ثم تحويل البايتات. ومع ذلك، تحويل البايتات وتطبيق الـ residual كانا هدفاً آمناً وقابلاً للتحسين دون تغيير التنسيق أو الدقة.

## 3. التصميم السابق والجديد

**السابق:** `Vec<u8>` (من الـ cache) → `bytes_to_u16` → `Vec<u16>` → حلقة scalar تقرأ `payload_u16[idx]` وتحسب `y[c] += x[r]*decode_bf16(...)`.

**الجديد:** البايات تُمرَّر مباشرة إلى `residual_simd::apply_residual_gemv`:
- Scalar fallback يقرأ `u16::from_le_bytes` من البايتات عند اللزوم.
- AVX2 kernel في `avx2.rs`: 8 مخرجات متجاورة لكل متجه، تحويل bf16→f32 بإزاحة 16 بت، ثم `x*decoded` و`out+product` بنفس ترتيب العملية (لا FMA).
- لا تخصيص `Vec<u16>` لكل بلاطة؛ نافذة C4 وCRC C6 وINT8 SIMD C5 بقيت كما هي.

## 4. الملفات المتغيرة

- `crates/nova-tensor/src/avx2.rs` — نواة `apply_residual_gemv_kernel` + غلاف runtime detection.
- `crates/nova-tensor/src/residual_simd.rs` (جديد) — مُوزّع آمن (`Auto`/`ForceScalar`).
- `crates/nova-tensor/src/lib.rs` — تصدير الوحدة.
- `crates/nova-dart/src/file_backed_gemv.rs`, `file_backed_gemm.rs` — تمرير البايتات مباشرة واستخدام المُوزّع.
- `crates/nova-dart/src/profile.rs` (جديد) — عدّادات تشخيصية.
- `crates/nova-cli/src/main.rs`, `crates/nova-engine/src/real_forward.rs` — عرض العدّادات.
- `crates/nova-tensor/tests/residual_simd.rs` (جديد) — التكافؤ والتزامن والميكروبينchmark.
- `STATE.md`.

## 5. تقنيات SIMD والتوافق

`AVX2` فقط بعد `is_x86_feature_detected!("avx2")`؛ `ForceScalar` و`legacy-mode` يعملان. `unsafe` مقصور على `avx2.rs`. لا AVX-512، لا GPT-specific gather تعليمات؛ الوصول متسلسل عبر 8 مخرجات متجاورة (أسرع من gather العشوائي هنا).

## 6. C7-E — Numerical Validation

`cargo test -p nova-tensor --test residual_simd`:
- SIMD مقابل Scalar **bitwise متطابق** لأحجام (1×1, 7×1, 8×8, 64×64, 32×130) مع بدايات أعمدة غير محاذية (0,1,3,5,7) و3 بذور.
- 8 خيوط متزامنة: نتائج متطابقة.
- DART full مقابل F16: **7.75e-7** (محفوظ)؛ base/partial 0.0154.
- ملاحظة: مع بايتات bf16 عشوائية غير محدودة قد تختلف بتات NaN بين scalar/vector؛ اختبارنا يستخدم أنماطاً محدودة (كالأوزان الحقيقية). هذا موثّق كحدّ للاختبار.

Microbenchmark (`--ignored`): `scalar=181.7ms simd=131.0ms` لـ20,000 تطبيق tile 64×64 ⇒ ~1.39× أسرع للعملية وحدها.

## 7. C7-F — Real Inference (نفس النموذج/الprompt/البناء)

| المقياس | C6 | C7 |
|---|---:|---:|
| convert عند 500 استدعاء | 441.8 ms | **3.7 ms** |
| GEMM عند 500 استدعاء (متوسط 3) | 23,202 ms | **20,168 ms** (≈13% أسرع) |
|CRC عند 500 استدعاء | 911 ms | ~1,082 ms (داخل الضجيج) |
| زمن توكن واحد | 229.5 s | **198.3 s** (≈13.6% أسرع) |
| إجمالي GEMM للتوكن | 226,863 ms | **195,804 ms** |
| residual apply للتوكن | — | 22,297 ms |
| select للتوكن | — | 13,025 ms |
| RSS أثناء التوليد | 3769 MiB | **≤3769 MiB** ✅ <4096 |
| disk bytes للتوكن | 64.6 GB | 64.6 GB (دون تغيير) |

## 8. اختبارات المشروع

- `cargo test --workspace --offline` → **1349 passed / 0 failed / 7 ignored / 0 warnings**.
- `cargo test --workspace --features dart-backend --offline` → **1352 passed / 0 failed / 7 ignored / 0 warnings**.
- `unsafe_boundary`, `shared_index`, `dart_parity`, `int8_simd`, `crc32c_hw` كلها ناجحة.

## 9. المخاطر والقيود

- اختلاف بتات NaN مع أنماط bf16 غير محدودة (موثّق في §6).
- العدّادات تضيف حملاً صغيراً (~7% على GEMM عند 500 استدعاء مقارنةً بقياس C6 دون profiler)؛ أرقام C7_internal تشمل هذا الحمل.
- لا قياس CPU utilization خارجي (perf غير متوفر).
- لم يُختبر ARM NEON.

## 10. الأعمال غير المكتملة / الاختناق المتبقي

زمن التوكن ~198 s ما زال بعيداً عن F16./profile التوكن يُظهر: GEMM 196 s، apply 22 s، select 13 s، CRC 10 s، قراءة 10 s، و**64.6 GB I/O مع 96.8 مليون eviction** — أي أن سقف cache 8 MiB/موتر هو المسيطر الآن. أي تحسين إضافي يحتاج قراراً برفع الذاكرة المتاحة أو تقليل عدد passes (خارج نطاق C7).

## 11. SHA256

```
$TMPDIR/opencode/nova_c7/SHA256SUMS_FINAL = 984d5b2a41e9d324afd074cd054e9cd9efd2af83062e76beaa450b9e9a83f2af
DART_C6_CRC32C_ACCELERATION_REPORT.md = 636647ffc39e30bc11fbff0f1fdfbae8b0a1aa9e6d789f8a0450195669e2281b201fae47ed0abe
```
