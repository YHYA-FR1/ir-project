## 1) مجموعة البيانات المختارة

- beir/webis-touche2020/v2

## 2) النماذج المطلوبة

- TF-IDF
- BM25
- Embeddings
- Hybrid

## 3) مقاييس التقييم المطلوبة

- Precision@10
- Recall
- MAP
- nDCG

## 4) الميزة الإضافية المختارة

- RAG (Retrieval-Augmented Generation)

## 5) أعضاء الفريق والمسؤوليات

### محمد

مسؤول عن نواة النظام والتكامل الشامل لجميع أجزاء المشروع، ويشمل ذلك:

- تصميم هيكلية المشروع الكاملة من الصفر
- تحديد واجهات واضحة بين جميع المكونات (العقود)
- بناء ملف الدخول الرئيسي `main.py` الذي ينسّق جميع الخدمات
- دمج وحدات المعالجة المسبقة وTF-IDF وBM25 والتضمينات والاسترجاع
- بناء واجهة برمجة التطبيقات الموحدة لنواة محرك البحث
- بناء خط أنابيب التقييم (MAP / nDCG / Precision / Recall)
- ضمان عمل النظام من البداية إلى النهاية دون أخطاء قبل التسليم

### ريما

مسؤولة عن المعالجة المسبقة للنصوص، ويشمل ذلك:

- تنظيف النص
- التقطيع (Tokenization)
- إزالة كلمات الإيقاف (Stopword Removal)
- التجذيع أو الاشتقاق (Stemming or Lemmatization)
- معالجة الاستعلامات بنفس طريقة معالجة المستندات
- ضمان اتساق المعالجة المسبقة للمستندات والاستعلامات

### يزن

مسؤول عن TF-IDF والفهرسة وواجهة مستخدم بسيطة، ويشمل ذلك:

- الفهرس المقلوب (Inverted Index)
- نموذج فضاء المتجهات TF-IDF
- تحويل المستندات إلى متجهات
- تشابه جيب التمام بين الاستعلام والمستندات
- إرجاع أفضل k نتائج
- بناء واجهة بسيطة (Streamlit أو Flask أو واجهة Python أساسية)
- نظام استرجاع أساسي (Baseline Retrieval System)

### يحيى

مسؤول عن نماذج الاسترجاع المتقدمة، ويشمل ذلك:

- BM25 مع معاملات قابلة للضبط مثل k1 و b
- التضمينات باستخدام BERT أو Sentence Transformers
- حساب التشابه بين الاستعلام والمستندات
- استرجاع هجين بسيط اختياري بدمج BM25 والتضمينات

### احمد

مسؤول عن الميزة الإضافية، ويشمل ذلك:

- نظام RAG أو
- نمذجة الموضوعات (Topic Modeling) أو
- تجميع المستندات (Document Clustering)
- يجب أن تكون الميزة قابلة للاختبار بشكل مستقل دون الحاجة إلى النظام الكامل

هذا المستند هو المرجع الوحيد لأي قرارات لاحقة تتعلق بالمشروع.

---

## طبقات البنية المعمارية (SOA)

> **المرجع المعماري المحدّث (مطابق للكود):** [`ARCHITECTURE.md`](ARCHITECTURE.md) — يتضمن مخططات Mermaid وملكية كل طبقة.

| الطبقة | المسار | الدور |
|---|---|---|
| Dataset Loader | `dataset/` | نقطة الوصول الوحيدة لتحميل البيانات |
| Preprocessing | `preprocessing/` | تنظيف ومعالجة النصوص (ملفات شخصية حسب الوضع) |
| Indexing | `indexing/` | بناء وحفظ الفهارس + طبقة التخزين المؤقت `index_cache.py` |
| Retrieval | `retrieval/` | نماذج الاسترجاع (TF-IDF, BM25, Embeddings, Hybrid) |
| Search Engine Core | `search_engine/` | راوتر/سجل — لا خوارزميات استرجاع |
| Query Refinement | `query_refinement/` | مراحل تحسين الاستعلام (1–4) + PRF عبر `pipeline/prf_orchestration.py` |
| Ranking | `ranking/` | ترتيب بالدرجة؛ الدمج الهجين في `retrieval/hybrid_retriever.py` |
| Evaluation | `evaluation/` | مقاييس + تصدير تقييم runtime |
| Runtime | `runtime/` | **المالك التشغيلي** — `EngineRuntime`, `build_retriever` |
| Benchmark / Ablation | `benchmark/` | مقارنة نماذج ودراسات ablation |
| Analysis | `analysis/` | تحليل أخطاء per-query |
| UI | `ui/` | مدخل مستقل — يفوّض إلى `runtime/interactive_search.py` |
| Extra Features | `extra_features/rag/` | RAG (stub) |
| Models / Results | `models/`, `results/` | فهارس مُخزَّنة ومخرجات تقييم |

> للتفاصيل الكاملة عن العقود المجمدة وتوزيع الملكية، راجع [`TEAM_HANDOFF.md`](TEAM_HANDOFF.md) و [`ARCHITECTURE.md`](ARCHITECTURE.md).
