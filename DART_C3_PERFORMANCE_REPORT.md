# DART-C3 — End-to-End Performance & Residency Optimization

**التاريخ:** 2026-11-24 · **HEAD قبل وبعد:** `44dde0e` (لا Commit) · **المرجع السابق:** `DART_SHARED_INDEX_IMPLEMENTATION.md` SHA `e826b5cf…`
**الأدلة:** `$TMPDIR/opencode/nova_c3/` (سجلات `baseline_real.log`, `after_keyfix.log`, `sharedcache16.log`, `cache8m.log`, `final_real.log`, اختبارات).

---

## 1. المشكلة الأصلية

توليد توكن واحد بالنموذج الحقيقي (196 مصفوفة DART) تجاوز 300 ثانية، مع انطباع بقراءة ~3 GB residual لكل GEMM. الهدف: تحديد السبب بالأدلة، تحسين I/O والـ residency دون تجاوز 4096 MiB RSS، وإثبات صحة النتائج.

## 2. السبب الجذري المثبت (أربعة أسباب)

| # | السبب | الدليل |
|---|---|---|
| 1 | **قراءة كل بلاطة مرتين**: مرة داخل `get_or_load` عند الـ miss، ومرة فوراً بعدها لتطبيق الـ residual — حتى على cache hit. | `file_backed_gemv.rs` / `gemm.rs`: `store.read_tile` في الموضعين. قياس fixture: `read_ops=80`, `bytes=589824` قبل الإصلاح. |
| 2 | **تصادم مفتاح الـ cache**: `TileKey.tile_offset = tile.k_start` ⇒ كل بلاطات نفس صف K تتشارك المفتاح ⇒ `AlreadyPinned` كاذب ⇒ **(أ) قراءة زائدة و(ب) تخطي تطبيق الـ residual بصمت**. | تتبّع `payload_pinned_none=791636` مقابل `payload_hits=20236` عند 500 استدعاء. |
| 3 | **تطبيق الـ residual دون ضربه في التنشيط**: `y[c] += residual` بدل `x[r] * residual` (و`a[i,k] * residual` في GEMM). | اختبار الأوضاع: base `0.0154` مقابل full `0.0508` قبل الإصلاح — الـ residual كان يُفسد النتيجة. |
| 4 | **196 cache مستقلة بسقف 256 MiB** ⇒ ذاكرة قابلة للنمو إلى ~50 GB نظرياً. | قياس RSS أثناء التوليد قبل التقييد: **4866 MiB**. |

## 3. الملفات التي تغيّرت

- `crates/nova-dart/src/file_store.rs` — عدّادات I/O/CRC (`dart_io_snapshot/reset`)، قياس زمن القراءة والتحقق.
- `crates/nova-dart/src/cache_adapter.rs` — `get_or_load_payload` (إعادة استخدام البايتات)، `set_ceilings`، عدّادات outcomes.
- `crates/nova-dart/src/file_backed_gemv.rs` — استخدام بايتات الـ cache، مفتاح فريد بـ `tile_id`، ضرب الـ residual في التنشيط.
- `crates/nova-dart/src/file_backed_gemm.rs` — نفس التعديلات للـ GEMM.
- `crates/nova-engine/src/real_forward.rs` — تتبّع أداء مجمّع (`dart_perf_snapshot/reset`)، سقف cache 8 MiB لكل موتر، قفل مشترك آمن، وضع الميزانية التشخيصي.
- `crates/nova-engine/src/lib.rs`, `crates/nova-dart/src/lib.rs` — تصدير واجهات القياس.
- `crates/nova-cli/src/main.rs` — طباعة `NOVA_DART_PERF` / `NOVA_DART_PERF_TRACE` / `NOVA_DART_STAGES`.
- `crates/nova-cli/tests/dart_parity.rs` — اختبار التكافؤ + مقارنة الأوضاع الثلاثة.
- `STATE.md` — تحديث الحالة.

## 4. التصميم السابق والجديد

**السابق:** `tile → get_or_load(read_tile) → read_tile(مرة ثانية) → apply(residual)` مع مفتاح `k_start` غير فريد و196 cache بسقف 256 MiB.

**الجديد:** `tile → get_or_load_payload(read_tile مرة واحدة) → فك البايتات المخزّنة → apply(x[r] × residual)` بمفتاح `tile_id` فريد، و196 cache بسقف **8 MiB** (≈1.57 GiB إجمالي). CRC يُتحقق عليه مرة واحدة عند القراءة الفعلية ويُعاد استخدام بايتاته الموثوقة من الـ cache.

## 5. نتائج القياس

### 5.1 Fixture (4 طبقات، 28 استبدالاً، قابلة للتكرار بالكامل)

| المقياس | قبل | بعد |
|---|---:|---:|
| `read_ops` | 80 | **64** |
| `bytes` | 589,824 | **491,520** |
| `crc_ns` | 15,146,290 | **11,507,571** |
| `gemm_ns` (تقريبي) | 102,936,897 | 110,396,819 (مع=single shared cache) |
| max_abs مقابل F16 | 0.0499 | **7.75e-7** |

### 5.2 النموذج الحقيقي (3 GB، prompt واحد، `--max-tokens 1`)

| الحالة | RSS بعد التحميل | RSS أثناء التوليد | `bytes` عند 500 استدعاء | زمن 500 استدعاء |
|---|---:|---:|---:|---:|
| F16 | 3437 MiB | — | — | — |
| DART قبل C3 | 2267 MiB | **4866 MiB** | 231 MB* | 25.8 s* |
| DART بعد C3 (8 MiB cache/موتر) | **2150–2271 MiB** | **3763–3764 MiB** | 6.17 GB* | 60.8 s* |

\* غير قابلة للمقارنة مباشرة: خط الأساس كان **يتخطى** معظم الـ residuals بسبب تصادم المفاتيح؛ بعد الإصلاح تُطبَّق كل البلاطات (2.44 GB لكل pass). انخفاض `read_ops` لكل بلاطة (2 → 1) مثبت؛ إجمالي البايتات ارتفع لأن العمل أصبح صحيحاً.

**الهدف <4096 MiB:** تحقق أثناء التوليد (3764 MiB). **تحسن زمن التوليد:** لم يتحقق — توكن واحد ما زال >180 s (انتهتRUNات بـ timeout 124).

## 6. Cache Statistics

من `[DART-TRACE]` عند 500 استدعاء (بعد): `loaded=811872`, `cached=58560`, `hits=79488`, `misses=1396512`, `evictions=1082208`. القيم تراكمية عبر الاستدعاءات (تُجمع في كل GEMM)، لذا هي مؤشر اتجاهي لا عدد فعلي فريد. مع 8 MiB لكل موتر يحدث eviction كثير؛ هذا هو السبب المتبقي في ارتفاع I/O.

## 7. مقارنة الدقة (C3-D، نفس الـ fixture والمدخلات)

| الوضع | max_abs مقابل F16 |
|---|---:|
| Base Only | 0.015426248 |
| Partial (budget 0.05) | 0.015426248 (لم يُختر أي بلاطة) |
| **Full Residual** | **0.0000007748604** |

## 8. تحسينات نجحت

1. إزالة القراءة المكررة (بايتات الـ cache تُستخدم مباشرة).
2. مفتاح cache فريد (`tile_id`) ⇒ منع التخطي الصامت.
3. ضرب الـ residual في التنشيط ⇒ تحسن الدقة من ~5e-2 إلى ~7.7e-7.
4. سقف cache 8 MiB/موتر ⇒ RSS أثناء التوليد 4866 → 3764 MiB.

## 9. تحسينات فشلت (موثّقة)

- cache مشترك 1 GiB و256 MiB: توقف التقدم (لا trace خلال 180–240 s).
- cache مشترك 16 MiB: I/O قفز إلى 6.55 GB عند 500 استدعاء مقابل 231 MB سابقاً (thrashing).
- 8 MiB/موتر: يحفظ RSS لكنه لا يكفي لإلغاء إعادة قراءة 2.44 GB لكل pass.

## 10. الأعمال غير المكتملة

- لم يتحسن زمن التوليد؛ السبب: حجم الـ residual (2.44 GB) أكبر من ميزانية الـ cache المسموح بها (<4 GiB RSS) ⇒ إعادة قراءة لكل pass.
- لم يُقَس زمن تحميل منفصل عن التوليد بشكل دقيق.
- لا توجد أدوات heap خارجية (perf/strace/valgrind غير موجودة).

## 11. المخاطر والقيود

- تغيير تطبيق الـ residual غيّر نتائج DART (لكنه جعلها مطابقة لـ F16 ضمن 1e-6 على الـ fixture)؛ أي مقارنة مع تقارير سابقة يجب أن تراعي ذلك.
- وضع `NOVA_DART_BUDGET` تشخيصي فقط ولا يغيّر المسار الافتراضي (full residual).
- لا يُدعى أن DART أسرع من F16 على هذا العتاد.

## 12. SHA256

```
$TMPDIR/opencode/nova_c3/SHA256SUMS  sha256 = 088edd6e86cd490e5627aba848ab12e714177fab942e1fa7425c7f7f5fd5f9c3
baseline_real.log                 sha256 = f0f45f975afea0dbd534afb60d123e51dc1b5b9739dd73ec99ca931b0ae61e67
after_keyfix.log                  sha256 = 11ff346a3e7762fbe1818ef9a0ea651b52289d86785af5b2604d70fdfd12b9ba
cache8m.log                       (included in SHA256SUMS)
final_real.log                    (included in SHA256SUMS)
```
تقرير هذا الملف نفسه: sha256 المتولّد بعد الكتابة مُثبّت في سجل الجلسة؛ الأدلة الخام في `$TMPDIR/opencode/nova_c3/`.
