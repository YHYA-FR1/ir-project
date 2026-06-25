# تقرير حالة البناء — نظام استرجاع المعلومات (IR)

> **تاريخ التقرير:** 24 يونيو 2026  
> **مصدر الحقيقة:** الكود الفعلي في المستودع  
> **المرجع المعماري:** [`ARCHITECTURE.md`](ARCHITECTURE.md) — خريطة SOA ومخططات Mermaid  
> **طريقة الفحص:** قراءة الملفات، تتبع الاستدعاءات من `main.py` و`runtime/` و`benchmark/` و`analysis/` و`ui/`، وتشغيل `python main.py --mode stub` (نجح، exit code 0).

---

## 1) الملخص التنفيذي

المشروع **متقدم جداً في البنية المعمارية والتكامل التشغيلي**. الهيكل SOA، العقود المجمدة، راوتر `SearchEngine`، خط الأنابيب، طبقة `runtime` بثلاثة أوضاع، المسترجعات الأربعة، التقييم، ومعظم تحسين الاستعلام — كلها **موجودة في الكود وتعمل**.

من جهة **وظائف IR الأساسية**، المستوى أعلى مما تصفه `PROJECT_STATUS_REPORT.md` القديمة:
- محمّل البيانات **مكتمل** (`load_documents` / `load_queries` / `load_qrels`).
- الفهارس والمسترجعات الأربعة (**TF-IDF، BM25، Embeddings، Hybrid**) **خوارزميات حقيقية** وليست stubs.
- تحسين الاستعلام **المرحلة 1 (قائم على القواعد)** مفعّل افتراضياً؛ المراحل المتقدمة (WordNet، توسيع embeddings، PRF) **مُنفَّذة لكن معطّلة افتراضياً** في `config.QUERY_REFINEMENT`.
- **واجهة مستخدم ويب** (FastAPI + واجهة ثابتة + Streamlit) **مبنية وتعمل كمدخل مستقل** — تفوّض الفهرسة والبحث إلى `runtime/build_retriever` و`runtime/interactive_search` (ليست مكررة).
- **RAG** لا يزال stub كاملاً (`NotImplementedError`).

**التقدير التقريبي (للمقارنة مع الخطة الكاملة):**

| المحور | نسبة الإنجاز التقريبية | ملاحظة |
|---|---|---|
| البنية المعمارية والتكامل | ~90% | عقود، راوتر، pipeline، runtime، تحقق، benchmark، ablation، error analysis |
| وظائف IR الفعلية | ~75% | الاسترجاع كامل؛ تحسين الاستعلام المتقدم اختياري؛ RAG غائب |
| تجربة المستخدم والميزات الإضافية | ~55% | UI مستقل جاهز؛ غير مدمج في المسار الرئيسي؛ RAG غير مبني |

**تعارض وثائقي مهم:** `PROJECT_STATUS_REPORT.md` يصف مكوّنات كثيرة كـ stubs أو `NotImplementedError` — **الكود الحالي يثبت العكس** لمعظم طبقة الاسترجاع والتحميل والمعالجة المسبقة.

---

## 2) ما تم بناؤه بالكامل

كل عنصر أدناه مُثبت بملفات/دوال/فئات محددة.

### 1. العقود المشتركة (`utils/schemas.py`)
- **الحالة:** مكتمل — جاهز للإنتاج.
- **ما يوجد:** `Document`, `Query`, `SearchResult`, `Qrels`, `RunResults`, `Tokens`.
- **الأدلة:** `utils/schemas.py` — dataclasses مع تعليق «FROZEN DAY-1 CONTRACTS».
- **main.py:** ✅ (عبر runtime) | **runtime:** ✅ | **evaluation:** ✅ | **stub:** ✅

### 2. محمّل البيانات (`dataset/loader.py`)
- **الحالة:** مكتمل — **يتعارض مع `PROJECT_STATUS_REPORT.md`**.
- **ما يعمل:** `load_documents`, `load_queries`, `load_qrels`, `iter_documents`, `iter_queries`, `peek_first_samples`, تخزين مؤقت عبر `_get_dataset()`.
- **الأدلة:** تنفيذ كامل بدون `NotImplementedError`؛ يستدعي `ir_datasets.load` فقط من هنا.
- **main.py:** ✅ | **runtime integrated/evaluation:** ✅ | **stub:** ✅ (عبر `SearchPipeline` و`peek_first_samples` — نجح التشغيل الفعلي مع بيانات Touché 2020 v2).

### 3. المعالجة المسبقة (`preprocessing/`)
- **الحالة:** مكتمل — تنسيق صريح ومتناظر.
- **ما يعمل:** `PreprocessingManager` بملفات شخصية `lexical_full`, `embedding_light`, `stub_placeholder`؛ `create_preprocessing_manager()`؛ `validate_preprocessing_symmetry()` في `preprocessing/validation.py`.
- **الأدلة:** `preprocessing/preprocessing_manager.py`, `preprocessing/text_preprocessor.py`, `preprocessing/diagnostics.py`.
- **main.py:** ✅ | **runtime:** ✅ | **stub:** ✅ (`stub_placeholder`) | **integrated/evaluation:** ✅ (`lexical_full` + `embedding_light`).

### 4. راوتر محرك البحث (`search_engine/search_service.py`)
- **الحالة:** مكتمل — راوتر/سجل بدون منطق استرجاع داخلي.
- **ما يعمل:** `register`, `unregister`, `search`, `RetrieverNotFoundError`, `EmptyRegistryError`, `InvalidRetrieverError`.
- **الأدلة:** `SearchEngine` في `search_engine/search_service.py`.
- **main.py:** ✅ | **runtime:** ✅ | **جميع الأوضاع:** ✅

### 5. طبقة الاسترجاع — TF-IDF (`retrieval/tfidf_retriever.py`, `indexing/tfidf_index.py`)
- **الحالة:** مكتمل — خوارزمية حقيقية.
- **ما يعمل:** `TfidfIndex.build()` مع `TfidfVectorizer` + فهرس مقلوب؛ `TfidfRetriever.fit()` + `search()` مع cosine similarity؛ `save()`/`load()` على الفهرس.
- **الأدلة:** `indexing/tfidf_index.py`, `retrieval/tfidf_retriever.py`؛ يُبنى في `EngineRuntime._build_retriever()`.
- **main.py:** ✅ (`--model tfidf`) | **runtime:** ✅ integrated/evaluation

### 6. طبقة الاسترجاع — BM25 (`retrieval/bm25_retriever.py`, `indexing/bm25_index.py`)
- **الحالة:** مكتمل.
- **ما يعمل:** `BM25Index` عبر `rank_bm25.BM25Okapi`؛ `BM25Retriever` يبني الفهرس في `__init__`؛ `search()` مع ترتيب بالدرجات؛ `save()`/`load()`.
- **الأدلة:** `indexing/bm25_index.py`, `retrieval/bm25_retriever.py`؛ اختبارات في `tests/test_bm25_index.py`, `tests/test_bm25_retriever.py`.
- **main.py:** ✅ | **runtime:** ✅

### 7. طبقة الاسترجاع — Embeddings (`retrieval/embedding_retriever.py`)
- **الحالة:** مكتمل.
- **ما يعمل:** ترميز عبر `sentence-transformers` (افتراضياً `all-MiniLM-L6-v2`)؛ cosine similarity؛ دعم encoder مُحقون للاختبار.
- **الأدلة:** `EmbeddingRetriever`, `_SentenceTransformerEncoder`؛ اختبارات `tests/test_embedding_retriever.py`.
- **main.py:** ✅ (`--model embedding`) | **runtime:** ✅

### 8. طبقة الاسترجاع — Hybrid (`retrieval/hybrid_retriever.py`)
- **الحالة:** مكتمل — الدمج مُنفَّذ هنا وليس في `FusionRanker`.
- **ما يعمل:** أوضاع `parallel` و`serial`؛ `fuse_rrf()` و`fuse_weighted()` مُنفَّذان فعلياً؛ `HybridRetriever.from_config()`.
- **الأدلة:** `retrieval/hybrid_retriever.py`؛ اختبارات `tests/test_hybrid_retriever.py`, `tests/test_hybrid_modes.py`.
- **main.py:** ✅ (`--model hybrid`) | **runtime:** ✅

### 9. Stub Retriever (`retrieval/stub_retriever.py`)
- **الحالة:** مكتمل كـ stub مقصود.
- **ما يعمل:** يُرجع `stub_doc_1..3` بدرجات وهمية.
- **الاستخدام:** stub mode فقط عبر `create_default_pipeline()`.

### 10. خدمة الترتيب (`ranking/score_ranker.py`, `ranking/ranking_service.py`)
- **الحالة:** مكتمل — جاهز للإنتاج.
- **ما يعمل:** ترتيب تنازلي بالدرجة مع كسر تعادل حتمي بـ `doc_id`.
- **الأدلة:** `ScoreRanker.rank()`, `RankingService.rank()`.
- **main.py:** ✅ | **runtime:** ✅ | **stub:** ✅

### 11. خدمة التقييم (`evaluation/`)
- **الحالة:** مكتملة — حسابات فعلية.
- **ما يعمل:** Precision@K, Recall@K, MAP, nDCG@K؛ `EvaluationService.evaluate()` و`evaluate_detailed()`؛ `EvaluationReport`.
- **الأدلة:** `evaluation/precision.py`, `recall.py`, `map.py`, `ndcg.py`, `evaluation_service.py`.
- **main.py:** ✅ | **runtime:** ✅ integrated/evaluation | **stub:** ✅ (qrels فارغة عمداً → مقاييس 0.0)

### 12. خط الأنابيب (`pipeline/search_pipeline.py`, `pipeline/prf_orchestration.py`)
- **الحالة:** مكتمل كمنسّق E2E.
- **ما يعمل:** `SearchPipeline.run()` — 7 مراحل مطبوعة؛ `create_default_pipeline()` للوضع stub؛ `orchestrate_prf_search()` عند تفعيل PRF في runtime.
- **الأدلة:** `pipeline/search_pipeline.py`, `pipeline/prf_orchestration.py`.
- **main.py:** ❌ مباشرة | **runtime stub:** ✅ | **runtime integrated/evaluation:** يستخدم حلقة مخصصة في `EngineRuntime` (مع دعم PRF عند التفعيل).

### 13. طبقة التشغيل (`runtime/`)
- **الحالة:** مكتملة — نقطة التنسيق الوحيدة للإنتاج.
- **ما يعمل:** `EngineRuntime.run()`, `RuntimeConfig`, `_build_retriever()` / `build_retriever`, `_validate_no_stub_leakage()`.
- **الأدلة:** `runtime/engine_runtime.py`, `runtime/runtime_mode.py`.
- **main.py:** ✅ — `EngineRuntime(mode=..., cfg=...).run()`.

### 14. نقطة الدخول (`main.py`)
- **الحالة:** مكتملة — تفويض إلى runtime / benchmark / ablation / error analysis.
- **الأدلة:** `argparse` لـ `--mode`, `--model`, `--benchmark`, `--ablation`, `--error-analysis` وغيرها.
- **لا يحتوي** على منطق استرجاع مباشر.

### 15. الإعدادات (`config.py`)
- **الحالة:** مكتملة للثوابت المركزية.
- **ما يوجد:** مسارات البيانات/النماذج/النتائج، `MODEL_NAMES`, `BM25_PARAMS`, `HYBRID_PARAMS`, `QUERY_REFINEMENT`.
- **ملاحظة:** `METRICS_DIR` يُستخدم فعلياً من benchmark/ablation/error analysis — وليس من وضع `evaluation` في runtime.

### 16. التحقق من العقود (`utils/contract_validation.py`)
- **الحالة:** مكتمل — يعمل فعلياً.
- **ما يعمل:** `validate_all_contracts()` يفحص Retriever, SearchEngine, Ranking, Evaluation, Query Refinement.
- **الأدلة:** يُستدعى في `EngineRuntime._run_stub()`؛ تشغيل stub نجح (24 يونيو 2026).

### 17. تحسين الاستعلام — المرحلة 1 (`query_refinement/rule_based.py` ومرتبطاتها)
- **الحالة:** مكتمل — **مفعّل افتراضياً**.
- **ما يعمل:** تطبيع، lowercase، تصحيح إملائي (`RuleBasedSpellCorrector`)، مرادفات ثابتة (معطّلة افتراضياً)، إعادة كتابة خفيفة.
- **الأدلة:** `query_refinement/service.py` → `RuleBasedQueryExpander`؛ `spell_corrector.py`, `synonym_expansion.py`, `normalization.py`.
- **main.py:** ✅ | **runtime:** ✅ | **stub:** ✅ | **UI:** ✅

### 18. فحص التكامل (`utils/integration_check.py`)
- **الحالة:** مكتمل كأداة تحقق مستقلة.
- **ما يعمل:** تحميل Touché 2020 v2، بناء المسترجعات، فحص الراوتر، الترتيب، التقييم، E2E.
- **الأدلة:** `run_integration_check()`, `main()` — `python utils/integration_check.py`.

### 19. عقود المسترجع والفهرسة (`retrieval/base.py`, `indexing/base_index.py`)
- **الحالة:** مكتملة كواجهات/بروتوكولات مجمدة.

### 20. مقارنة النماذج — Benchmark (`benchmark/runner.py`, `benchmark/comparison.py`)
- **الحالة:** مكتمل — يكتب artifacts.
- **ما يعمل:** مقارنة baseline vs enhanced عبر جميع النماذج؛ تصدير MD/CSV/JSON إلى `config.METRICS_DIR`.
- **الأدلة:** `BenchmarkRunner.run()`, `ComparisonTable.save()`؛ `main.py --benchmark` و`python -m benchmark`.
- **main.py:** ✅ (`--benchmark`) | **runtime:** ❌

### 21. دراسة Ablation (`benchmark/ablation_runner.py`, `benchmark/ablation_pipeline.py`)
- **الحالة:** مكتمل — خمسة شروط تحسين استعلام × جميع النماذج.
- **ما يعمل:** `baseline`, `rule_based`, `rule_wordnet`, `rule_wordnet_embedding`, `rule_wordnet_embedding_prf`؛ تصدير تقارير إلى `METRICS_DIR`.
- **الأدلة:** `benchmark/ablation_config.py`, `benchmark/ablation_report.py`؛ `main.py --ablation`.
- **main.py:** ✅ | **runtime:** ❌

### 22. تحليل الأخطاء لكل استعلام (`analysis/runner.py`, `analysis/error_analysis.py`)
- **الحالة:** مكتمل — تشخيص per-query عبر شروط ablation.
- **ما يعمل:** تصنيف الاستعلامات، مجموعات الفشل، deltas، تصدير MD/CSV/JSON.
- **الأدلة:** `analysis/diagnostics_report.py` → `ErrorAnalysisReport.save()`؛ `main.py --error-analysis`.
- **main.py:** ✅ | **runtime:** ❌

### 23. أداة CLI لـ TF-IDF (`run_tfidf_search.py`)
- **الحالة:** مكتمل — يستخدم `PreprocessingManager` و`QueryRefiner` الحقيقيين (وليس placeholder).
- **الأدلة:** يستورد `create_preprocessing_manager` و`_build_retriever` من runtime.

---

## 3) ما تم بناؤه جزئياً

### تحسين الاستعلام — المراحل المتقدمة (WordNet، Embedding، PRF)
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي — الكود موجود لكن **غير مفعّل افتراضياً** |
| **ما يوجد** | `WordNetQueryExpander`, `EmbeddingQueryExpander`, `PRFQueryExpander`, `orchestrate_prf_search()` |
| **الإعداد الافتراضي** | `config.QUERY_REFINEMENT`: `enable_synonym_expansion=False`, `enable_wordnet_expansion=False`, `enable_embedding_expansion=False`, `enable_prf=False` |
| **متى يعمل** | عند تفعيل الأعلام يدوياً؛ ablation/error analysis تفعّل المراحل حسب الشرط؛ PRF يحتاج `PRFContext` + تمرير عبر `EngineRuntime` عند `enable_prf=True` |
| **آمن؟** | المرحلة 1 آمنة للإنتاج اليومي؛ المراحل 2–4 آمنة في وضع التجربة/ablation — تحتاج NLTK/WordNet وsentence-transformers ومسار PRF ثنائي المرور |

### واجهة المستخدم (`ui/`)
| البعد | التفاصيل |
|---|---|
| **الحالة** | مكتمل كمدخل مستقل — **موصول إلى runtime** |
| **ما يوجد** | FastAPI (`ui/api.py`), `IRWebService` (`ui/services.py`), واجهة ثابتة (`ui/static/`), Streamlit (`ui/app.py`) |
| **ما يعمل** | فهرسة، بحث basic/enhanced، PRF toggle، hybrid/BM25 params؛ يستدعي `build_retriever` + `run_interactive_search` |
| **ما ينقص** | تقييم batch في FastAPI؛ غير مدمج في `main.py`؛ `SearchPipeline` يطبع «UI reserved» في stub |
| **الدخول** | `python -m ui` أو `uvicorn ui.api:app` أو `streamlit run ui/app.py` |

### استمرارية الفهارس (Index Persistence)
| البعد | التفاصيل |
|---|---|
| **الحالة** | مكتمل — موصول عبر `build_retriever` |
| **ما يعمل** | `indexing/index_cache.py`, `indexing/retriever_cache.py`؛ مسارات من `config.TFIDF_MODEL_DIR`, `BM25_MODEL_DIR`, `EMBEDDINGS_MODEL_DIR`؛ `RuntimeConfig.use_index_cache` |
| **السلوك** | تحميل من القرص عند صلاحية metadata؛ إعادة بناء آمنة عند الغياب/عدم التطابق |

### حفظ نتائج وضع evaluation في runtime
| البعد | التفاصيل |
|---|---|
| **الحالة** | مكتمل |
| **ما يعمل** | `--mode evaluation` يكتب JSON/CSV/MD إلى `config.METRICS_DIR` عبر `RuntimeEvaluationArtifact` |

### FusionRanker (`ranking/fusion_ranker.py`)
| البعد | التفاصيل |
|---|---|
| **الحالة** | shim متوافق للخلف — **الدمج مملوك لـ `HybridRetriever`** |
| **ما يعمل** | يفوّض إلى `fuse_rrf()` و`fuse_weighted()` في `retrieval/hybrid_retriever.py` |
| **المالك الرسمي** | `HybridRetriever._fuse()` → `fuse_rrf` / `fuse_weighted` |

### الاختبارات (`tests/`)
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي |
| **موجود** | 7 ملفات: BM25 index/retriever، embedding، hybrid، hybrid modes، search engine integration، preprocessing unification |
| **مفقود** | اختبارات TF-IDF مباشرة، evaluation، dataset loader، runtime، query refinement، ablation |
| **بيئة** | `pytest` غير مثبت في البيئة الحالية (`No module named pytest`) |

### Benchmark — شرط «enhanced»
| البعد | التفاصيل |
|---|---|
| **الحالة** | جزئي وظيفياً |
| **السلوك** | `RAGEnhancementProvider.is_available()` يُرجع `False` لأن `RAGService` stub؛ enhanced = baseline فعلياً |
| **الأدلة** | `benchmark/enhancements.py` |

### `download_dataset.py`
| البعد | التفاصيل |
|---|---|
| **الحالة** | معطوب |
| **المشكلة** | `from dataset.loader import download_dataset` — الدالة **غير موجودة** في `loader.py` |
| **الأثر** | نقطة دخول التحميل المخصصة لا تعمل |

---

## 4) ما لم يُبنَ بعد

| المكوّن | الدليل |
|---|---|
| **RAG** | `extra_features/rag/rag_service.py` — `retrieve()`, `generate()`, `answer()` كلها `NotImplementedError` |
| **فهرس Embeddings منفصل** | التضمينات في الذاكرة داخل `EmbeddingRetriever` فقط — لا `indexing/embedding_index.py` |
| **FusionRanker (shim)** | `ranking/fusion_ranker.py` — يفوّض إلى `hybrid_retriever` (مُهمَل) |
| **`download_dataset()`** | غير موجود في `dataset/loader.py` |
| **دمج UI في `main.py`** | UI مدخل مستقل — `python -m ui` |
| **تفعيل تحسين الاستعلام الكامل افتراضياً** | المراحل 2–4 معطّلة في `config.py` |

---

## 5) أوضاع التشغيل وما تفعله فعلياً

### `stub`
```
main.py → EngineRuntime._run_stub()
  → validate_all_contracts()
  → create_default_pipeline()
      → StubRetriever
      → PreprocessingManager (stub_placeholder)
      → QueryRefinementService (حقيقي — المرحلة 1)
      → SearchEngine → StubRetriever
      → ScoreRanker
      → EvaluationService (qrels={} عمداً → مقاييس 0.0)
```
- **بيانات:** يحاول `peek_first_samples()` من Touché 2020 v2؛ يستمر بعينات افتراضية عند الفشل.
- **خوارزميات:** stubs في الاسترجاع فقط.
- **تحقق:** نجح التشغيل الفعلي 24/06/2026.

### `integrated` (الافتراضي)
```
main.py → EngineRuntime._run_real_pipeline()
  → load_documents(limit=1000), load_queries(limit=20), load_qrels()
  → PreprocessingManager (lexical_full + embedding_light)
  → _build_retriever(model) — TfidfRetriever | BM25Retriever | EmbeddingRetriever | HybridRetriever
  → _validate_no_stub_leakage()
  → حلقة: refine → SearchEngine.search → RankingService → EvaluationService
     (أو orchestrate_prf_search إذا enable_prf=True)
```
- **خوارزميات:** حقيقية 100%.
- **تحسين الاستعلام:** المرحلة 1 فقط افتراضياً (تصحيح إملائي + إعادة كتابة).

### `evaluation`
- **نفس مسار `integrated`** مع حدود أكبر: 5000 وثيقة، 100 استعلام (`runtime/runtime_mode.py`).
- **لا يختلف** في الخوارزميات — فقط حجم البيانات.
- **لا يكتب** artifacts — يطبع المقاييس فقط.

### نقاط دخول إضافية (خارج أوضاع runtime الثلاثة)
| الأمر | الغرض | stubs؟ |
|---|---|---|
| `python main.py --benchmark` | مقارنة نماذج baseline/enhanced | مسترجعات حقيقية؛ enhanced ≈ baseline (RAG غير متاح) |
| `python main.py --ablation` | خمسة شروط تحسين استعلام | حقيقي + مراحل refinement حسب الشرط |
| `python main.py --error-analysis` | تشخيص per-query | حقيقي |
| `python -m ui` | لوحة ويب FastAPI | اختياري stub عبر `use_stub` |
| `streamlit run ui/app.py` | واجهة Streamlit | اختياري stub |

---

## 6) جدول المقارنة

| المكوّن | الحالة | الدليل | main.py؟ | runtime؟ | ملاحظات |
|---|---|---|---|---|---|
| العقود المشتركة | ✅ مكتمل | `utils/schemas.py` | ✅ | ✅ | مجمدة |
| محمّل البيانات | ✅ مكتمل | `dataset/loader.py` | ✅ | integrated/eval ✅ | يتعارض مع `PROJECT_STATUS_REPORT.md` |
| `download_dataset` | ❌ غير مبني | `download_dataset.py` يستورد دالة مفقودة | ❌ | ❌ | معطوب |
| المعالجة المسبقة | ✅ مكتمل | `preprocessing/preprocessing_manager.py` | ✅ | ✅ | 3 ملفات شخصية |
| تحسين الاستعلام — مرحلة 1 | ✅ مكتمل | `query_refinement/rule_based.py` | ✅ | ✅ | افتراضي |
| تحسين الاستعلام — مراحل 2–4 | ⚠️ جزئي | `wordnet_expander.py`, `embedding_expander.py`, `prf_expander.py` | ✅ | ✅ عند التفعيل | معطّل في `config.py` |
| SearchEngine | ✅ مكتمل | `search_engine/search_service.py` | ✅ | ✅ | راوتر فقط |
| TF-IDF retriever | ✅ مكتمل | `retrieval/tfidf_retriever.py` | ✅ | ✅ | |
| BM25 retriever | ✅ مكتمل | `retrieval/bm25_retriever.py` | ✅ | ✅ | يحتاج `rank_bm25` |
| Embeddings retriever | ✅ مكتمل | `retrieval/embedding_retriever.py` | ✅ | ✅ | |
| Hybrid retriever | ✅ مكتمل | `retrieval/hybrid_retriever.py` | ✅ | ✅ | RRF افتراضياً |
| فهرس TF-IDF | ✅ مكتمل | `indexing/tfidf_index.py` | ✅ | عبر TfidfRetriever | save/load + cache |
| فهرس BM25 | ✅ مكتمل | `indexing/bm25_index.py` | ✅ | عبر BM25Retriever | save/load + cache |
| فهرس Embeddings | ⚠️ في الذاكرة | `retrieval/embedding_retriever.py` | ✅ | vectors.npz cache | لا طبقة indexing منفصلة |
| خدمة الترتيب | ✅ مكتمل | `ranking/score_ranker.py` | ✅ | ✅ | |
| FusionRanker | ✅ shim | `ranking/fusion_ranker.py` — يفوّض إلى hybrid_retriever | ❌ | ❌ | الدمج في HybridRetriever |
| خدمة التقييم | ✅ مكتمل | `evaluation/evaluation_service.py` | ✅ | integrated/eval ✅ | |
| Pipeline | ✅ مكتمل | `pipeline/search_pipeline.py` | ❌ مباشرة | stub ✅ | integrated: حلقة runtime |
| PRF orchestration | ✅ مكتمل | `pipeline/prf_orchestration.py` | ✅ | عند `enable_prf` | |
| Runtime | ✅ مكتمل | `runtime/engine_runtime.py` | ✅ | ✅ | |
| Benchmark | ✅ مكتمل | `benchmark/runner.py` | `--benchmark` | ❌ | يكتب artifacts |
| Ablation | ✅ مكتمل | `benchmark/ablation_runner.py` | `--ablation` | ❌ | 5 شروط |
| Error analysis | ✅ مكتمل | `analysis/runner.py` | `--error-analysis` | ❌ | per-query |
| RAG | ❌ غير مبني | `extra_features/rag/rag_service.py` | ❌ | ❌ | stub كامل |
| UI (FastAPI/Streamlit) | ✅ مكتمل | `ui/api.py`, `ui/services.py` | ❌ | عبر runtime | مدخل مستقل |
| الإعدادات | ✅ مكتمل | `config.py` | ✅ | ✅ | |
| التحقق من العقود | ✅ مكتمل | `utils/contract_validation.py` | ✅ | stub ✅ | |
| فحص التكامل | ✅ مكتمل | `utils/integration_check.py` | ❌ | ❌ | أداة مستقلة |
| الاختبارات | ⚠️ جزئي | `tests/` — 7 ملفات | ❌ | ❌ | تغطية جزئية |

---

## 7) الفجوات والمخاطر

### تعارض الوثائق مع الكود
- **`PROJECT_STATUS_REPORT.md` قديم:** يصف التحميل والمسترجعات كـ stubs — **غير صحيح**.
- **مرحلة UI في pipeline:** تطبع «reserved» رغم وجود `ui/` كامل — قد يُضلّل الفريق.

### تعارض المعمارية مع التنفيذ
- **دمج النتائج:** موحّد — المالك الرسمي `retrieval/hybrid_retriever.py`؛ `FusionRanker` shim مُهمَل للتوافق فقط.
- **تحسين الاستعلام:** أربع مراحل مُنفَّذة لكن الافتراضي يفعّل مرحلة واحدة فقط — الفريق قد يظن أن WordNet/PRF «غير مبني» رغم وجود الكود.

### مخاطر تشغيلية
1. **`download_dataset.py` معطوب** — صعوبة إعداد البيانات للفريق الجديد.
2. **اعتماديات:** `rank_bm25`, `ir_datasets`, `sentence-transformers`, `nltk` (لـ WordNet) قد لا تكون مثبتة.
3. **وضع evaluation لا يحفظ نتائج** — على عكس benchmark/ablation التي تكتب إلى `results/metrics/`.
4. **stub mode metrics = 0** — سلوك مقصود (qrels فارغة) لكن قد يُفسَّر كفشل.
5. **pytest غير متوفر** في البيئة الحالية — صعوبة التحقق الآلي المحلي.

### ما هو «مُنفَّذ» في الوثائق فقط
- جدول stubs في `PROJECT_STATUS_REPORT.md` §2.8 لمعظم المسترجعات والفهارس.
- «RAG مُنفَّذ» — **غير صحيح**؛ الكود stub فقط.
- «UI غير مبني» — **غير صحيح بالكامل**؛ UI موجود لكن غير مدمج في `main.py`.

---

## 8) أولويات التنفيذ التالية (مرتبة)

1. **إصلاح `download_dataset()`** في `dataset/loader.py` أو تحديث `download_dataset.py`.
2. **تحديث `PROJECT_STATUS_REPORT.md`** وتعليقات pipeline/UI — مواءمة الوثائق مع الكود.
3. **كتابة نتائج `--mode evaluation`** إلى `RESULTS_DIR` (مثل benchmark).
4. **ربط `save()`/`load()` للفهارس** في `EngineRuntime` لتسريع التكرار.
5. **توسيع الاختبارات** — TF-IDF، evaluation، runtime، query refinement؛ ضمان `pytest` في `requirements.txt`.
6. **دمج UI في المسار الرئيسي** (اختياري) أو إزالة رسالة «reserved» من pipeline.
7. **بناء `RAGService`** — ميزة إضافية مستقلة.
8. **تفعيل/توثيق مراحل refinement 2–4** للإنتاج إن كانت مطلوبة في الخطة.

---

## ملحق: نقاط الدخول

| الأمر | الغرض | الحالة |
|---|---|---|
| `python main.py --mode stub` | عقود + demo stub | ✅ تحقق 24/06/2026 |
| `python main.py --mode integrated` | IR حقيقي محدود | ✅ (يتطلب بيانات + اعتماديات) |
| `python main.py --mode evaluation` | IR أوسع | ✅ يطبع فقط — لا artifacts |
| `python main.py --benchmark` | مقارنة نماذج | ✅ يكتب إلى `results/metrics/` |
| `python main.py --ablation` | دراسة ablation | ✅ |
| `python main.py --error-analysis` | تحليل أخطاء | ✅ |
| `python -m preprocessing.diagnostics` | تماثل المعالجة المسبقة | ✅ |
| `python utils/integration_check.py` | تقرير PASS/FAIL | يتطلب بيانات |
| `python -m ui` | لوحة FastAPI | ⚠️ مستقل |
| `python download_dataset.py` | تحميل البيانات | ❌ دالة مفقودة |
| `pytest tests/` | اختبارات الوحدة | ⚠️ pytest غير مثبت محلياً |

---

*تم إنشاء هذا التقرير بفحص المستودع دون تعديل سلوك النظام. للملخص الآلي راجع `PROJECT_BUILD_STATUS.json`.*
