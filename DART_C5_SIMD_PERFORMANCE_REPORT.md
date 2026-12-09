# DART-C5 — SIMD INT8 GEMV Kernel Optimization

**التاريخ:** 2026-11-24 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع:** `DART_C4_STORAGE_STREAMING_REPORT.md` SHA `5ad12a5e…`
**الأدلة:** `$TMPDIR/opencode/nova_c5/SHA256SUMS_FINAL` SHA `fe1771df…`

---

## 1. Profiling قبل التحسين

C4 أثبت أن Base Only يتجاوز 180 s لتوكين واحد، وأن Jab القارئ لا يكفي. C5 فحص نواة `scalar_int8_sym_gemv_f32`: حلقة `j` خارجية و`kk` داخلية مع وصول بخطوة `n` إلى `b_i8[kk*n+j]` — تخصيص واحد لكل مخرج، لكن بدون أي متجهة.

الأدوات المتاحة: لا `perf`/`valgrind`/`strace`. استخدمنا العدّادات الداخلية (`NOVA_DART_PERF`, `NOVA_DART_PERF_TRACE`) و`/proc`.

## 2. سبب الاختناق المثبت

- نواة INT8 scalar هي المسار الوحيد لـ DART base GEMV/GEMM.
- C4: عند 500 استدعاء GEMM، زمن GEMM التراكمي ~50.4 s من أصل ~150 s ⇒ ≈34% من الزمن، وبقية الزمن في تطبيق الـ residual وCRC والانتباه.
- بعد SIMD انخفض زمن GEMM إلى ~41.5 s عند نفس النقطة، لكن CRC ظهر كمسيطر جديد: عند 100 استدعاء `crc_ms≈3608` مقابل `gemm_ms≈7722` ⇒ **CRC يستهلك ~47% من زمن GEMM** (1.47 GB تتحقق بـ software CRC32C).

## 3. التصميم السابق والجديد

**السابق:** `scalar_int8_sym_gemv_f32/gemm_f32` — حلقة scalar، `decode_i8_sym` عند كل عنصر.

**الجديد:**
- نوى AVX2 في `avx2.rs`: 8 مخرجات متجاورة لكل متجه؛ eight INT8 weights تُحمّل بـ 8-byte load وتُوسَّع إلى 8 F32 عبر نصفين 4-wide؛ ثم `w*scale` → `x*...` → `acc+...` بنفس ترتيب العمليات بالضبط (لا FMA).
- مُوزّع آمن `int8_simd.rs`: `Policy::Auto` → AVX2 عند `is_x86_feature_detected!("avx2")` وإلا Scalar؛ `ForceScalar` و`ForceAvx2` و`legacy-mode` مدعومة.
- DART يستدعي المُوزّع بدل النواة المباشرة.
- لا `unsafe` جديد خارج `avx2.rs`؛ لا تغيير في تنسيق DART أو الـ quantization.

## 4. الملفات المتغيرة

- `crates/nova-tensor/src/avx2.rs` — نوى `avx2_int8_sym_gemv_f32` / `avx2_int8_sym_gemm_f32`.
- `crates/nova-tensor/src/int8_simd.rs` (جديد) — المُوزّع الآمن + fallback.
- `crates/nova-tensor/src/int8_scalar.rs` — إضافة `ScalarInt8SymError::Unavailable` لحالة AVX2 مفروضة على جهاز غير داعم.
- `crates/nova-tensor/src/lib.rs` — تصدير الوحدة.
- `crates/nova-dart/src/file_backed_gemv.rs`, `file_backed_gemm.rs` — استخدام المُوزّع.
- `crates/nova-dart/src/{representation,gemv,gemm}.rs`, `crates/nova-dart-pipeline/src/{benchmark,pipeline}.rs` — أفرع الخطأ الجديدة.
- `crates/nova-engine/src/real_forward.rs` — إضافة crc/read ms إلى التتبّع.
- `crates/nova-tensor/tests/int8_simd.rs` (جديد) — تكافؤ bitwise + microbenchmark + fallback.
- `STATE.md`.

## 5. Microbenchmarks (تنفيذ فعلي)

`cargo test --release -p nova-tensor --test int8_simd -- --ignored --nocapture`:

```
gemv scalar=116.1ms simd=19.1ms iterations=5 k=1536 n=8960
```
⇒ **6.1× أسرع** لهذه النواة وحدها. لا يُعتبر دليلاً على تسريع التوليد (انظر §6).

## 6. Real Inference (نفس النموذج/الprompt/البناء، 3 تشغيلات)

| المقياس عند 500 استدعاء GEMM | C4 | C5 |
|---|---:|---:|
| زمن GEMM التراكمي (ms) | 50,417 | 44,547 / 39,944 / 41,149 → **متوسط 41,547** |
| التحسن | — | **≈17.6%** |
| بايتات مقروءة | 6.72 GB | 6.72 GB (مطابقة) |
| read_ops | 1,603 | 1,603 |
| RSS أثناء التوليد | 3768 MiB | **≤3768 MiB** ✅ <4096 |

التوكين الواحد ما زال **>150 s**: التحسن في GEMV لم يترجم إلى تسريع proportional لأن CRC وتطبيق الـ residual والانتباه تستهلك الجزء الأكبر.

## 7. الدقة

| الاختبار | النتيجة |
|---|---|
| SIMD GEMV مقابل Scalar (3 أشكال، بما فيها 1536×8960) | **bitwise متطابق** (كل `to_bits`) |
| SIMD GEMM مقابل Scalar | **bitwise متطابق** |
| `legacy-mode` (AVX2 مُعلن غير متاح) | Scalar، ونتائج متطابقة |
| `ForceScalar` / رفض مقياس سالب | ✅ |
| DART Full مقابل F16 | `7.75e-7` (محفوظ) |
| Base / Partial | `0.0154` / `0.0154` |

## 8. الاختبارات

- `cargo test --workspace --offline` → **1344 passed / 0 failed / 5 ignored / 0 warnings**.
- `cargo test --workspace --features dart-backend --offline` → **1347 passed / 0 failed / 5 ignored / 0 warnings**.
- `cargo test -p nova-tensor --test int8_simd` (افتراضي و`legacy-mode`) → ناجحة.
- `cargo test -p nova-cli --features dart-backend --test dart_parity` → ناجحة.

## 9. المخاطر والقيود

- نواة AVX2 تفترض `AVX2` عند وقت التشغيل فقط؛ لا AVX-512، لا تعليمات غير مدعومة.
- تحسين GEMV وحده لا يكفي؛ CRC البرمجي هو الاختناق التالي المقاس.
- لم يُجرَّب معالج قديم فعلي؛ `legacy-mode` يحاكي المسار فقط.
- لا يُدعى تحسّن زمن التوكن الكامل — التحسن مقاس على 500 استدعاء GEMM.

## 10. أعمال غير مكتملة / القرار التالي

- تحسين CRC32C (slicing-by-8 أو CLMUL مع موافقة صريحة على `unsafe` إضافي) — الاختناق التالي المُقاس.
- إعادة قياس توكن كامل بعد تحسين CRC.
- ARM NEON: الواجهة جاهزة، لم تُنفّذ.

## 11. SHA256

```
$TMPDIR/opencode/nova_c5/SHA256SUMS_FINAL = fe1771dfcf8b217b1d73525cfb35e412b0268e6829b0d9ab813c45609d44c4ce
DART_C4_STORAGE_STREAMING_REPORT.md   = 5ad12a5e2dc5385005d3bd9829db2858db78529488aa6d6d8e8f6e2013d41329
```
