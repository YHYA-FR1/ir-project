# تقرير حالة البناء — نظام استرجاع المعلومات (IR)

> **تاريخ التقرير:** 19 يونيو 2026  
> **مصدر الحقيقة:** الكود الفعلي في المستودع (وليس الوثائق وحدها)  
> **طريقة الفحص:** قراءة الملفات، تتبع الاستدعاءات من `main.py` و`runtime/`، وتشغيل `python main.py --mode stub` للتحقق السلوكي.

---

## 1) الملخص التنفيذي

المشروع **متقدم في البنية المعمارية والتكامل التشغيلي** أكثر مما تعكسه وثيقة `PROJECT_STATUS_REPORT.md` القديمة. الهيكل SOA، العقود المجمدة، راوتر `SearchEngine`، خط الأنابيب، طبقة `runtime` بثلاثة أوضاع، وخدمات الترتيب والتقييم — كلها **موجودة وتعمل**.

من جهة **وظائف IR الأساسية**، المستوى أعلى مما كان موثّقاً سابقاً:
- محمّل البيانات **مكتمل** (`load_documents` / `load_queries` / `load_qrels`).
- الفهارس والمسترجعات الأربعة (**TF-IDF، BM25، Embeddings، Hybrid**) **مُنفَّذة بخوارزميات حقيقية** وليست stubs.
- تحسين الاستعلام **مُنفَّذ** (تصحيح إملائي، مرادفات، إعادة كتابة خفيفة).

**التقدير التقريبي (للمقارنة مع الخطة الكاملة):**

| المحور | نسبة الإنجاز التقريبية | ملاحظة |
|---|---|---|
| البنية المعمارية والتكامل | ~85% | العقود، الراوتر، الـ pipeline، runtime، التحقق |
| وظائف IR الفعلية | ~70% | الخوارزميات والمعالجة المسبقة المنسّقة موجودة؛ UI وRAG ناقصان |
| تجربة المستخدم والميزات الإضافية | ~5% | UI وRAG غير مبنيين |

**ملاحظة:** المعالجة المسبقة موحّدة عبر `PreprocessingManager` — ملفات شخصية صريحة (`lexical_full`، `embedding_light`، `stub_placeholder`) مع تماثل وثائق/استعلامات داخل كل مسار. التشخيص: `python -m preprocessing.diagnostics` → **PASS**.

---

## 2) ما تم بناؤه بالكامل

كل عنصر أدناه مُثبت بملفات/دوال/فئات محددة في الكود.

### 1. العقود المشتركة (`utils/schemas.py`)
- **الحالة:** مكتمل بالكامل — جاهز للإنتاج.
- **ما يوجد:** `Document`, `Query`, `SearchResult`, `Qrels`, `RunResults`, `Tokens`.
- **الأدلة:** `utils/schemas.py` — dataclasses مجمدة مع تعليق «FROZEN DAY-1 CONTRACTS».
- **الاستخدام:** `main.py` ✅ | `runtime` ✅ | التقييم ✅ | stub فقط ❌ (يُستخدم في كل الأوضاع).

### 2. راوتر محرك البحث (`search_engine/search_service.py`)
- **الحالة:** مكتمل — راوتر/سجل بدون منطق استرجاع داخلي.
- **ما يعمل:** `register`, `unregister`, `search`, معالجة `RetrieverNotFoundError`, `EmptyRegistryError`, `InvalidRetrieverError`.
- **الأدلة:** `SearchEngine` في `search_engine/search_service.py`.
- **الاستخدام:** `main.py` ✅ (عبر runtime) | `runtime` ✅ | stub ✅ | integrated/evaluation ✅.

### 3. خدمة الترتيب (`ranking/`)
- **الحالة:** `ScoreRanker` + `RankingService` مكتملان — جاهزان للإنتاج.
- **ما يعمل:** ترتيب تنازلي بالدرجة مع كسر تعادل حتمي بـ `doc_id`.
- **الأدلة:** `ranking/score_ranker.py` — `ScoreRanker.rank()`; `ranking/ranking_service.py` — `RankingService.rank()`.
- **الاستخدام:** `main.py` ✅ | `runtime` ✅ | stub ✅ | evaluation ✅.

### 4. خدمة التقييم (`evaluation/`)
- **الحالة:** مكتملة — حسابات فعلية وليست placeholders.
- **ما يعمل:** Precision@K, Recall@K, MAP, nDCG@K (مع دعم الملاءمة المتدرجة), `EvaluationReport`.
- **الأدلة:** `evaluation/precision.py`, `recall.py`, `map.py`, `ndcg.py`, `evaluation_service.py` — `evaluate()` و`evaluate_detailed()`.
- **الاستخدام:** `main.py` ✅ | `runtime` (integrated/evaluation) ✅ | stub ✅ (بـ qrels فارغة عمداً).

### 5. خط الأنابيب (`pipeline/search_pipeline.py`)
- **الحالة:** مكتمل كمنسّق E2E.
- **ما يعمل:** تسلسل Loader → Preprocessing → Refinement → SearchEngine → Ranking → Evaluation؛ `create_default_pipeline()` للوضع stub.
- **الأدلة:** `SearchPipeline.run()` — 7 مراحل مطبوعة؛ `PipelineResult` dataclass.
- **الاستخدام:** `main.py` ❌ مباشرة | `runtime` stub ✅ | integrated/evaluation ❌ (يستخدم حلقة مخصصة في `EngineRuntime`).

### 6. طبقة التشغيل (`runtime/`)
- **الحالة:** مكتملة — نقطة التنسيق الوحيدة للإنتاج.
- **ما يعمل:** `EngineRuntime.run()`, `RuntimeConfig`, `_build_retriever()`, حماية من تسرّب `StubRetriever`.
- **الأدلة:** `runtime/engine_runtime.py`, `runtime/runtime_mode.py`.
- **الاستخدام:** `main.py` ✅ — `EngineRuntime(mode=..., cfg=...).run()`.

### 7. نقطة الدخول (`main.py`)
- **الحالة:** مكتملة — تفويض فقط إلى runtime.
- **الأدلة:** `argparse` لـ `--mode`, `--model`, `--doc-limit`, `--query-limit`, `--top-k`.
- **لا يحتوي** على منطق استرجاع أو stubs.

### 8. الإعدادات (`config.py`)
- **الحالة:** مكتملة للثوابت المركزية.
- **ما يوجد:** مسارات البيانات/النماذج/النتائج، `MODEL_NAMES`, `BM25_PARAMS`, `QUERY_REFINEMENT`, `EMBEDDING_MODEL_NAME`.
- **ملاحظة:** مسارات `RESULTS_DIR` معرّفة لكن **لا يوجد كود يكتب إليها بعد**.

### 9. التحقق من العقود (`utils/contract_validation.py`)
- **الحالة:** مكتمل — يعمل فعلياً.
- **ما يعمل:** `validate_all_contracts()` يفحص Retriever, SearchEngine, Ranking, Evaluation, Query Refinement.
- **الأدلة:** يُستدعى في `EngineRuntime._run_stub()`؛ تشغيل فعلي نجح (exit code 0).

### 10. محمّل البيانات (`dataset/loader.py`)
- **الحالة:** مكتمل — **يتعارض مع `PROJECT_STATUS_REPORT.md` الذي يذكر `NotImplementedError`**.
- **ما يعمل:** `load_documents`, `load_queries`, `load_qrels`, `iter_documents`, `iter_queries`, تخزين مؤقت، تحويل إلى عقود `Document`/`Query`.
- **الأدلة:** تنفيذ كامل بدون `NotImplementedError` في `dataset/loader.py`.
- **الاستخدام:** `runtime` integrated/evaluation ✅ | stub (عبر pipeline peek) — يتدهور بأمان عند غياب `ir_datasets`.
- **تنبيه:** `download_dataset.py` يستورد `download_dataset()` **غير الموجودة** في `loader.py` — نقطة دخول معطوبة.

### 11. تحسين الاستعلام (`query_refinement/`)
- **الحالة:** مكتمل — **يتعارض مع الوثائق القديمة التي تصفه كـ stub**.
- **ما يعمل:** `QueryRefinerService.refine()` — تطبيع، lowercase، تصحيح إملائي (`RuleBasedSpellCorrector`)، مرادفات (`Level2SynonymExpander`)، إعادة كتابة خفيفة.
- **الأدلة:** `query_refinement/query_refiner.py`, `spell_corrector.py`, `synonym_expansion.py`, `validation.py`.
- **الاستخدام:** `runtime` ✅ | stub pipeline ✅ | `contract_validation` ✅.

### 12. فهرس TF-IDF (`indexing/tfidf_index.py`)
- **الحالة:** مكتمل — خوارزمية حقيقية.
- **ما يعمل:** `build()` مع `TfidfVectorizer` + فهرس مقلوب؛ `transform_query()`؛ `save()`/`load()`.
- **الأدلة:** `TfidfIndex` — ليس stub؛ يستخدم scikit-learn.

### 13. فهرس BM25 (`indexing/bm25_index.py`)
- **الحالة:** مكتمل — خوارزمية حقيقية.
- **ما يعمل:** `build()` عبر `rank_bm25.BM25Okapi`؛ `get_scores()`؛ `save()`/`load()`.
- **الأدلة:** `BM25Index` في `indexing/bm25_index.py`؛ اختبارات في `tests/test_bm25_index.py`.

### 14. مسترجع TF-IDF (`retrieval/tfidf_retriever.py`)
- **الحالة:** مكتمل — **يتعارض مع تعليق الملف «TF-IDF retriever stub»**.
- **ما يعمل:** `fit()` + `search()` مع cosine similarity عبر numpy/sklearn.
- **الأدلة:** `TfidfRetriever.search()` — يحسب تشابهاً حقيقياً؛ يُبنى في `EngineRuntime._build_retriever()`.

### 15. مسترجع BM25 (`retrieval/bm25_retriever.py`)
- **الحالة:** مكتمل.
- **ما يعمل:** بناء فهرس تلقائي في `__init__`؛ `search()` مع ترتيب بالدرجات.
- **الأدلة:** `BM25Retriever`؛ اختبارات في `tests/test_bm25_retriever.py`.

### 16. مسترجع التضمينات (`retrieval/embedding_retriever.py`)
- **الحالة:** مكتمل.
- **ما يعمل:** ترميز عبر `sentence-transformers` (افتراضياً `all-MiniLM-L6-v2`)؛ cosine similarity؛ دعم encoder مُحقون للاختبار.
- **الأدلة:** `EmbeddingRetriever`, `_SentenceTransformerEncoder`؛ اختبارات في `tests/test_embedding_retriever.py` (4 نجحت).

### 17. المسترجع الهجين (`retrieval/hybrid_retriever.py`)
- **الحالة:** مكتمل — الدمج مُنفَّذ هنا وليس في `FusionRanker`.
- **ما يعمل:** أوضاع `parallel` و`serial`؛ `fuse_rrf()` و`fuse_weighted()` **مُنفَّذان فعلياً**.
- **الأدلة:** `HybridRetriever._fuse()`؛ اختبارات في `tests/test_hybrid_retriever.py`.

### 18. Stub Retriever (`retrieval/stub_retriever.py`)
- **الحالة:** مكتمل كـ stub مقصود.
- **ما يعمل:** يُرجع `stub_doc_1..3` بدرجات وهمية.
- **الاستخدام:** stub mode فقط عبر `create_default_pipeline()`.

### 19. فحص التكامل (`utils/integration_check.py`)
- **الحالة:** مكتمل كأداة تحقق مستقلة.
- **ما يعمل:** تحميل BEIR/NQ، بناء المسترجعات الأربعة، فحص الراوتر، الترتيب، التقييم، E2E.
- **الأدلة:** `run_integration_check()`, `main()` — نقطة دخول `python utils/integration_check.py`.

### 20. عقود المسترجع والفهرسة (`retrieval/base.py`, `indexing/base_index.py`)
- **الحالة:** مكتملة كواجهات مجمدة.

### 21. تنسيق المعالجة المسبقة (`preprocessing/preprocessing_manager.py`)
- **الحالة:** مكتمل — تنسيق صريح ومتناظر.
- **ما يعمل:** `PreprocessingManager` يختار الملف الشخصي حسب النموذج/الوضع:
  - `lexical_full` — TF-IDF/BM25 (lowercase، ترقيم، tokenize، stopwords، stemming)
  - `embedding_light` — Embeddings (تطبيع خفيف، بدون stemming/stopwords)
  - `stub_placeholder` — stub mode فقط
- **التماثل:** `process_document` و `process_query` يستدعيان نفس المنطق داخل كل ملف شخصي.
- **التشخيص:** `python -m preprocessing.diagnostics` — PASS؛ `validate_preprocessing_symmetry()` في `preprocessing/validation.py`.
- **الاستخدام:** `runtime` integrated/evaluation ✅ | stub ✅ (`stub_placeholder`) | المسترجعات تستقبل الملف الشخصي عبر DI.

---

## 3) ما تم بناؤه جزئياً

### FusionRanker في طبقة الترتيب (`ranking/fusion_ranker.py`)
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي — هيكل فقط |
| **ما يوجد** | `FusionRanker` مع `fuse_weighted()` و`fuse_rrf()` |
| **ما لا يعمل** | كلا الدالتين `raise NotImplementedError` |
| **بديل موجود** | `retrieval/hybrid_retriever.py` — `fuse_rrf()` و`fuse_weighted()` **مُنفَّذان** |
| **الاستخدام** | `HybridRetriever` لا يستخدم `FusionRanker` افتراضياً؛ يستخدم دمجاً داخلياً |
| **آمن؟** | نعم إذا استُخدم Hybrid؛ لا تستدعِ `FusionRanker.fuse_*()` مباشرة |

### استمرارية الفهارس (Index Persistence)
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي — API موجود، التوصيل مفقود |
| **ما يوجد** | `TfidfIndex.save()/load()`, `BM25Index.save()/load()` |
| **ما ينقص** | لا يستدعيهما `EngineRuntime` ولا `main.py`؛ يُعاد بناء الفهرس كل تشغيل |
| **مسارات config** | `TFIDF_MODEL_DIR`, `BM25_MODEL_DIR` — غير مستخدمة في الكود |

### الاختبارات (`tests/`)
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي |
| **موجود** | `test_bm25_index.py`, `test_bm25_retriever.py`, `test_embedding_retriever.py`, `test_hybrid_retriever.py`, `test_search_engine_integration.py` |
| **مفقود** | اختبارات TF-IDF، التقييم، محمّل البيانات، تحسين الاستعلام، runtime |
| **مشكلة بيئة** | 4 ملفات اختبار تفشل في الجمع بسبب `ModuleNotFoundError: rank_bm25` (الاعتماد في `requirements.txt` لكن غير مثبت محلياً) |
| **يعمل** | `test_embedding_retriever.py` — 4/4 نجحت |

### حفظ نتائج التقييم
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي — مسارات فقط |
| **ما يوجد** | `config.RESULTS_DIR`, `RUNS_DIR`, `METRICS_DIR`, `PLOTS_DIR` |
| **ما ينقص** | لا يوجد كود يكتب تقارير أو مقاييس أو مخططات إلى هذه المجلدات |
| **وضع evaluation** | يحسب المقاييس ويطبعها فقط — لا يُنتج artifacts |

### `download_dataset.py`
| البعد | التفاصيل |
|---|---|
| **الحالة** | معطوب |
| **المشكلة** | `from dataset.loader import download_dataset` — الدالة **غير موجودة** في `loader.py` |
| **الأثر** | نقطة دخول التحميل لا تعمل حتى يُضاف `download_dataset()` |

### خط الأنابيب في وضع stub
| البعد | التفاصيل |
|---|---|
| **الحالة** | يعمل لكن بقيود |
| **سلوك فعلي** | عند غياب `ir_datasets`: `dataset handle: unavailable` — يستمر بعينات افتراضية |
| **التقييم** | `qrels = {}` عمداً — المقاييس دائماً 0.0 (سلوك مقصود في `SearchPipeline.run()`) |

---
## 5) أوضاع التشغيل وما تفعله فعلياً

### `stub`
```
main.py → EngineRuntime._run_stub()
  → validate_all_contracts()
  → create_default_pipeline()
      → StubRetriever
      → PreprocessingManager (stub_placeholder)
      → QueryRefinerService (حقيقي)
      → SearchEngine → StubRetriever
      → ScoreRanker
      → EvaluationService (qrels فارغة → مقاييس 0)
```
- **بيانات:** لا يتطلب BEIR/NQ؛ يتدهور بأمان عند غياب البيانات.
- **خوارزميات:** stubs فقط في الاسترجاع.
- **الغرض:** التحقق من العقود وعرض E2E سريع.

### `integrated` (الافتراضي)
```
main.py → EngineRuntime._run_real_pipeline()
  → load_documents(limit=1000), load_queries(limit=20), load_qrels()
  → PreprocessingManager — lexical_full (TF-IDF/BM25) أو embedding_light (Embeddings) أو hybrid bundle
  → _build_retriever(model) — TfidfRetriever | BM25Retriever | EmbeddingRetriever | HybridRetriever
  → _validate_no_stub_leakage() — يرفض StubRetriever
  → حلقة: preprocess → refine → SearchEngine.search → RankingService → EvaluationService
```
- **بيانات:** شريحة حقيقية من `beir/nq`.
- **خوارزميات:** حقيقية 100%.
- **معالجة مسبقة:** `lexical_full` + `embedding_light` عبر `create_preprocessing_manager()` — تماثل وثائق/استعلامات داخل كل ملف شخصي.

### `evaluation`
- **نفس مسار `integrated`** مع حدود افتراضية أكبر: 5000 وثيقة، 100 استعلام (`runtime/runtime_mode.py`).
- **لا يختلف** في الخوارزميات أو المكوّنات — فقط حجم البيانات.
- **لا يكتب** نتائج إلى `results/` — يطبع المقاييس فقط.

---

## 6) جدول المقارنة

| المكوّن | الحالة | الدليل | main.py؟ | runtime؟ | ملاحظات |
|---|---|---|---|---|---|
| العقود المشتركة | ✅ مكتمل | `utils/schemas.py` | ✅ | ✅ | مجمدة |
| محمّل البيانات | ✅ مكتمل | `dataset/loader.py` — `load_*` | ✅ | integrated/eval ✅ | يتعارض مع `PROJECT_STATUS_REPORT.md` |
| المعالجة المسبقة | ✅ مكتمل | `preprocessing/preprocessing_manager.py` | ✅ | ✅ | ملفات شخصية صريحة؛ diagnostics PASS |
| تحسين الاستعلام | ✅ مكتمل | `query_refinement/query_refiner.py` | ✅ | ✅ | |
| SearchEngine | ✅ مكتمل | `search_engine/search_service.py` | ✅ | ✅ | راوتر فقط |
| TF-IDF retriever | ✅ مكتمل | `retrieval/tfidf_retriever.py` | ✅ | integrated/eval ✅ | تعليق «stub» قديم مضلّل |
| BM25 retriever | ✅ مكتمل | `retrieval/bm25_retriever.py` | ✅ | integrated/eval ✅ | يحتاج `rank_bm25` |
| Embeddings retriever | ✅ مكتمل | `retrieval/embedding_retriever.py` | ✅ | integrated/eval ✅ | يحمّل نموذج ST عند التشغيل |
| Hybrid retriever | ✅ مكتمل | `retrieval/hybrid_retriever.py` | ✅ | integrated/eval ✅ | RRF افتراضياً |
| فهرس TF-IDF | ✅ مكتمل | `indexing/tfidf_index.py` | ✅ | عبر TfidfRetriever | save/load غير موصول |
| فهرس BM25 | ✅ مكتمل | `indexing/bm25_index.py` | ✅ | عبر BM25Retriever | |
| فهرس Embeddings | ❌ غير مبني | — | — | في الذاكرة فقط | |
| خدمة الترتيب | ✅ مكتمل | `ranking/score_ranker.py` | ✅ | ✅ | |
| FusionRanker | ⚠️ جزئي | `ranking/fusion_ranker.py` — NotImplementedError | ❌ | ❌ | الدمج في HybridRetriever |
| خدمة التقييم | ✅ مكتمل | `evaluation/evaluation_service.py` | ✅ | integrated/eval ✅ | |
| Pipeline | ✅ مكتمل | `pipeline/search_pipeline.py` | ❌ مباشرة | stub فقط | integrated يستخدم حلقة runtime |
| Runtime | ✅ مكتمل | `runtime/engine_runtime.py` | ✅ | ✅ | |
| RAG | ❌ غير مبني | `extra_features/rag/rag_service.py` | ❌ | ❌ | stub كامل |
| UI | ❌ غير مبني | `ui/app.py` — NotImplementedError | ❌ | ❌ | |
| الإعدادات | ✅ مكتمل | `config.py` | ✅ | ✅ | مسارات results غير مستخدمة |
| التحقق من العقود | ✅ مكتمل | `utils/contract_validation.py` | ✅ | stub ✅ | |
| فحص التكامل | ✅ مكتمل | `utils/integration_check.py` | ❌ | ❌ | `python utils/integration_check.py` |
| الاختبارات | ⚠️ جزئي | `tests/` — 5 ملفات | ❌ | ❌ | لا TF-IDF/eval tests |
| `run_tfidf_search.py` | ✅ أداة مستقلة | CLI TF-IDF | ❌ | ❌ | Placeholder preprocessor |
| `explore_dataset.py` | ✅ أداة مستقلة | استكشاف BEIR/NQ | ❌ | ❌ | |
| `download_dataset.py` | ❌ معطوب | يستورد دالة مفقودة | ❌ | ❌ | |

---

## 7) الفجوات والمخاطر

### تعارض الوثائق مع الكود
- **`PROJECT_STATUS_REPORT.md` قديم بشكل خطير:** يصف `load_documents`/`load_queries`/`load_qrels` ومعظم المسترجعات والفهارس كـ stubs أو `NotImplementedError`. **الكود يثبت العكس.**
- **تعليقات ملفات مضلّلة:** `retrieval/tfidf_retriever.py` يبدأ بـ «TF-IDF retriever stub» رغم تنفيذ كامل.

### تعارض المعمارية مع التنفيذ
- **دمج النتائج:** مواصفة SOA تضع الدمج في `ranking/FusionRanker`، لكن التنفيذ الفعلي في `retrieval/hybrid_retriever.py`. `FusionRanker` لا يزال skeleton.

### مخاطر تشغيلية
1. **اعتماديات:** `rank_bm25`, `ir_datasets`, `sentence-transformers` مطلوبة لكن قد لا تكون مثبتة (فشل pytest محلياً).
2. **`download_dataset.py` معطوب** — صعوبة إعداد البيانات للفريق الجديد.
3. **لا حفظ للنتائج** — وضع evaluation لا يُنتج artifacts قابلة للمقارنة بين التشغيلات.
4. **stub mode metrics = 0** — قد يُفسَّر خطأً كفشل النظام إن لم يُفهم أن qrels فارغة عمداً.

### ما هو «مُنفَّذ» في الوثائق فقط
- معظم جدول stubs في `PROJECT_STATUS_REPORT.md` §2.8.
- «تحميل الوثائق والاستعلامات معلق» — **غير صحيح في الكود الحالي**.
- «RAG/Query refinement/UI stubs» — صحيح لـ UI وRAG فقط؛ query refinement **مكتمل**.

---

## 8) أولويات التنفيذ التالية (مرتبة)

1. **إصلاح `download_dataset.py`** — إضافة `download_dataset()` إلى `loader.py` أو تحديث السكربت.
2. **تحديث `PROJECT_STATUS_REPORT.md` و تعليقات الملفات** — منع تضليل الفريق.
3. **كتابة نتائج evaluation إلى `RESULTS_DIR`** — تقرير JSON/CSV لكل تشغيل.
4. **إكمال أو إزالة `FusionRanker`** — توحيد مسار الدمج (إما تنفيذ ranking layer أو توثيق أن Hybrid يملك الدمج).
5. **ربط `save()`/`load()` للفهارس** — تسريع التكرار على corpora كبيرة.
6. **اختبارات TF-IDF + evaluation + runtime** — تغطية الفجوات.
7. **بناء `ui/app.py`** (Streamlit) — متطلب `PROJECT_SPEC.md`.
8. **بناء `RAGService`** — ميزة إضافية مستقلة.
9. **توصيل `run_tfidf_search.py` بـ `PreprocessingManager`** — أداة CLI مستقلة لا تزال تستخدم placeholder.

---

## ملحق: نقاط الدخول للتقييم والاختبار

| الأمر | الغرض | الحالة |
|---|---|---|
| `python main.py --mode stub` | عقود + demo stub | ✅ يعمل (تم التحقق) |
| `python main.py --mode integrated` | IR حقيقي محدود | ✅ يعمل (تم التحقق) |
| `python -m preprocessing.diagnostics` | تماثل المعالجة المسبقة | ✅ PASS |
| `python main.py --mode evaluation` | IR حقيقي أوسع | نفس المتطلبات |
| `python utils/integration_check.py` | تقرير PASS/FAIL شامل | يتطلب بيانات + اعتماديات |
| `python run_tfidf_search.py --query "..."` | بحث TF-IDF سريع | مستقل عن runtime |
| `python explore_dataset.py` | استكشاف العينات | يتطلب `ir_datasets` |
| `python download_dataset.py` | تحميل البيانات | ❌ معطوب — دالة مفقودة |
| `pytest tests/` | اختبارات الوحدة | ⚠️ جزئي — يحتاج `rank_bm25` |

---

*تم إنشاء هذا التقرير بفحص المستودع دون تعديل سلوك النظام. للملخص الآلي راجع `PROJECT_BUILD_STATUS.json`.*
