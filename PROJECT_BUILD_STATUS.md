# تقرير حالة البناء — نظام استرجاع المعلومات (IR)

> **تاريخ التقرير:** 24 يونيو 2026 (محدّث بعد دمج `yazan-indexing-TF_IDF` → `develop`)  
> **مصدر الحقيقة:** الكود الفعلي في المستودع  
> **المرجع المعماري:** [`ARCHITECTURE.md`](ARCHITECTURE.md)  
> **طريقة الفحص:** قراءة الملفات، تتبع الاستدعاءات من `main.py` / `runtime/` / `benchmark/` / `analysis/` / `ui/`، وتشغيل `python main.py --mode stub` (نجح).

---

## 1) الملخص التنفيذي

المشروع **متقدم جداً في البنية المعمارية والتكامل التشغيلي**. الهيكل SOA، العقود، راوتر `SearchEngine`، خط الأنابيب، طبقة `runtime`، المسترجعات الأربعة، التقييم، benchmark/ablation، وواجهة الويب — كلها **موجودة في الكود وتعمل**.

**ما تم إنجازه مؤخراً (فرع يزن + develop):**
- **واجهة ويب FastAPI** كاملة (`python -m ui`) موصولة بـ `runtime/interactive_search` (ليست تكراراً لمنطق الاسترجاع).
- **Hybrid Controls** مكشوفة في UI و API: Parallel / Serial، RRF / Weighted، candidate factor، توثيق عبر `GET /api/docs/hybrid`.
- **أعلام hybrid في CLI:** `--hybrid-mode` و `--hybrid-fusion` مع `--model hybrid`.
- **`HYBRID_PARAMS`** في `config.py` و `RuntimeConfig` كمصدر افتراضي مشترك.
- **`run_tfidf_search.py`** يستخدم `PreprocessingManager` والمسترجع الحقيقي.
- **دمج الفرع إلى `develop`** — الفريق يمكنه السحب من `origin/develop`.

**ما يزال ناقصاً:**
- **RAG** — stub كامل (`NotImplementedError`).
- **`download_dataset()`** — غير معرّف في `loader.py`؛ `download_dataset.py` معطوب.
- **UI** — مدخل مستقل (`python -m ui`) وليس فرعاً في `main.py`.
- **تحسين الاستعلام المتقدم** (WordNet / embedding expansion / PRF) — مُنفَّذ لكن **معطّل افتراضياً** في `config.py`.

**التقدير التقريبي:**

| المحور | نسبة الإنجاز | ملاحظة |
|---|---|---|
| البنية المعمارية والتكامل | ~**90%** | runtime، benchmark، ablation، error analysis، index cache |
| وظائف IR الفعلية | ~**78%** | الاسترجاع الأربع + hybrid كامل؛ RAG غائب |
| تجربة المستخدم والميزات الإضافية | ~**62%** | UI + hybrid controls + PRF toggle؛ RAG غير مبني |

**تعارض وثائقي:** `PROJECT_STATUS_REPORT.md` القديمة تصف التحميل والمسترجعات كـ stubs — **الكود يثبت العكس**.

---

## 2) ما تم بناؤه بالكامل

### نواة IR
| # | المكوّن | الدليل | الدخول |
|---|---|---|---|
| 1 | العقود المشتركة | `utils/schemas.py` | كل الأوضاع |
| 2 | محمّل البيانات | `dataset/loader.py` — `load_*`, `peek_first_samples` | runtime ✅ |
| 3 | المعالجة المسبقة | `preprocessing/preprocessing_manager.py` — 3 ملفات شخصية | runtime ✅ |
| 4 | SearchEngine (راوتر) | `search_engine/search_service.py` | runtime ✅ |
| 5 | TF-IDF | `indexing/tfidf_index.py`, `retrieval/tfidf_retriever.py` | `--model tfidf` |
| 6 | BM25 | `indexing/bm25_index.py`, `retrieval/bm25_retriever.py` | `--model bm25` |
| 7 | Embeddings | `retrieval/embedding_retriever.py` | `--model embedding` |
| 8 | Hybrid | `retrieval/hybrid_retriever.py` — parallel/serial، RRF/weighted، `HybridConfig` | `--model hybrid` + أعلام hybrid |
| 9 | Stub retriever | `retrieval/stub_retriever.py` | `--mode stub` فقط |
| 10 | الترتيب | `ranking/score_ranker.py`, `ranking/ranking_service.py` | runtime ✅ |
| 11 | التقييم | `evaluation/evaluation_service.py` — P@K, R@K, MAP, nDCG | integrated/evaluation |
| 12 | Pipeline + PRF | `pipeline/search_pipeline.py`, `pipeline/prf_orchestration.py` | stub + PRF عند التفعيل |
| 13 | Runtime | `runtime/engine_runtime.py`, `runtime/runtime_mode.py` | `main.py` |
| 14 | Interactive search | `runtime/interactive_search.py` — جلسة UI + `build_indexed_session` | `ui/` |
| 15 | الإعدادات | `config.py` — `BM25_PARAMS`, `HYBRID_PARAMS`, `QUERY_REFINEMENT` | مركزي |
| 16 | التحقق من العقود | `utils/contract_validation.py` | stub mode |
| 17 | تحسين استعلام — مرحلة 1 | `query_refinement/rule_based.py`, `service.py` | افتراضي ✅ |
| 18 | فحص التكامل | `utils/integration_check.py` | `python utils/integration_check.py` |
| 19 | CLI TF-IDF | `run_tfidf_search.py` | مستقل |

### Hybrid — تفاصيل التكامل
- **Backend:** `HybridRetriever.from_config()`, `fuse_rrf()`, `fuse_weighted()` في `retrieval/hybrid_retriever.py`.
- **CLI:** `python main.py --model hybrid --hybrid-mode parallel|serial --hybrid-fusion rrf|weighted`.
- **UI:** بطاقة Hybrid Controls في `ui/static/`؛ `POST /api/index` يقبل `hybrid_mode`, `fusion_strategy`, `hybrid_candidate_factor`, `rrf_k`.
- **التوثيق:** `retrieval/HYBRID_RETRIEVAL.md` + `GET /api/docs/hybrid`.
- **اختبارات:** `tests/test_hybrid_retriever.py`, `tests/test_hybrid_modes.py`.

### واجهة المستخدم (`ui/`)
- **FastAPI:** `ui/api.py`, `ui/services.py`, `ui/static/` — `python -m ui` → http://127.0.0.1:8080.
- **Streamlit:** `ui/app.py` — بديل اختياري.
- **ما يعمل:** فهرسة، بحث basic/enhanced، Demo mode، BM25 k1/b، **Hybrid Controls**، **PRF toggle** (نماذج lexical)، معاينة refinement، حالة index مع مطابقة الإعدادات.
- **التكامل:** `IRWebService` → `build_indexed_session` + `run_interactive_search` (نفس `build_retriever` و `execute_query_search`).

### أدوات التقييم والتحليل
| الأداة | الملفات | يكتب artifacts؟ |
|---|---|---|
| Benchmark | `benchmark/runner.py`, `comparison.py` | ✅ `results/metrics/` |
| Ablation | `benchmark/ablation_runner.py` | ✅ 5 شروط refinement |
| Error analysis | `analysis/runner.py` | ✅ per-query |
| Runtime evaluation | `evaluation/report.py` → `RuntimeEvaluationArtifact` | ✅ في `--mode evaluation` |

### استمرارية الفهارس
- **الملفات:** `indexing/index_cache.py`, `indexing/retriever_cache.py`.
- **التفعيل:** `RuntimeConfig.use_index_cache=True` (افتراضي) عبر `build_retriever()`.
- **المسارات:** `config.TFIDF_MODEL_DIR`, `BM25_MODEL_DIR`, `EMBEDDINGS_MODEL_DIR`.

### FusionRanker
- **الحالة:** shim للتوافق — يفوّض إلى `hybrid_retriever.fuse_rrf` / `fuse_weighted`.
- **المالك الرسمي:** `HybridRetriever._fuse()`.

---

## 3) ما تم بناؤه جزئياً

### تحسين الاستعلام — المراحل 2–4 (WordNet، Embedding expansion، PRF)
| البعد | التفاصيل |
|---|---|
| **الكود** | `wordnet_expander.py`, `embedding_expander.py`, `prf_expander.py`, `orchestrate_prf_search()` |
| **الافتراضي** | معطّل في `config.QUERY_REFINEMENT` |
| **متى يعمل** | أعلام يدوية؛ ablation/error-analysis؛ UI PRF toggle (enhanced + نموذج lexical) |
| **الاختبارات** | `tests/test_prf_runtime_mode.py` |

### واجهة المستخدم — فجوات متبقية
| ما ينقص | ملاحظة |
|---|---|
| تقييم batch عبر FastAPI | لا endpoint لتشغيل evaluation كامل |
| دمج في `main.py` | UI مدخل منفصل |
| رسالة pipeline | `SearchPipeline` يطبع «UI reserved» في stub رغم وجود `ui/` |

### Benchmark — شرط «enhanced»
- `RAGEnhancementProvider` يُرجع `False` → enhanced ≈ baseline حتى يُبنى RAG.

### الاختبارات (`tests/`)
| البعد | التفاصيل |
|---|---|
| **الملفات** | 12 ملف اختبار (+ `conftest.py`) |
| **التغطية** | BM25، embedding، hybrid، hybrid modes، search engine، preprocessing، index cache، UI/runtime wiring، PRF runtime، evaluation export |
| **مفقود** | TF-IDF مباشر، dataset loader، ablation end-to-end |
| **البيئة** | `pytest` في `requirements.txt`؛ بعض ملفات الاختبار قد تحتاج اعتماديات إضافية عند الجمع |

### `download_dataset.py`
- **معطوب:** يستورد `download_dataset()` غير الموجودة من `dataset/loader.py`.

---

## 4) ما لم يُبنَ بعد

| المكوّن | الدليل |
|---|---|
| **RAG** | `extra_features/rag/rag_service.py` — كل الطرق `NotImplementedError` |
| **فهرس Embeddings منفصل** | vectors في الذاكرة / cache فقط — لا `indexing/embedding_index.py` |
| **`download_dataset()`** | غير معرّف في المستودع |
| **UI داخل `main.py`** | `python -m ui` فقط |
| **Refinement كامل افتراضياً** | مراحل 2–4 معطّلة عمداً |

---

## 5) أوضاع التشغيل

### `stub`
```
main.py → EngineRuntime._run_stub()
  → validate_all_contracts()
  → SearchPipeline (StubRetriever, stub_placeholder, refinement حقيقي)
  → EvaluationService (qrels={} → مقاييس 0.0 عمداً)
```
- **بيانات:** يحاول `peek_first_samples()` من Touché 2020 v2؛ يستمر بعينات افتراضية عند الفشل.
- **خوارزميات:** stubs في الاسترجاع فقط.
- **تحقق:** نجح التشغيل الفعلي 24/06/2026.

### `integrated` (الافتراضي)
```
→ load_documents/queries/qrels (حدود: 1000 doc / 20 query)
→ build_retriever (مع index cache اختياري)
→ refine → search → rank → evaluate
→ (PRF ثنائي المرور عند enable_prf=True)
```

### `evaluation`
- نفس pipeline مع حدود أكبر (5000 doc / 100 query).
- **يكتب artifacts** JSON/CSV/MD إلى `config.METRICS_DIR` عبر `RuntimeEvaluationArtifact.save()`.

### نقاط دخول إضافية
| الأمر | الغرض |
|---|---|
| `python main.py --benchmark` | مقارنة نماذج (يكتب metrics) |
| `python main.py --ablation` | 5 شروط query refinement |
| `python main.py --error-analysis` | تشخيص per-query |
| `python main.py --compare-all` | مقارنة شاملة |
| `python -m benchmark --scaling` | اختبار قابلية التوسع |
| `python -m ui` | لوحة FastAPI |
| `streamlit run ui/app.py` | واجهة Streamlit |
| `python main.py --model hybrid --hybrid-mode serial` | hybrid serial من CLI |

---

## 6) جدول المقارنة السريع

| المكوّن | الحالة | main | runtime | UI |
|---|---|---|---|---|
| محمّل البيانات | ✅ | ✅ | ✅ | ✅ |
| `download_dataset` | ❌ | ❌ | ❌ | ❌ |
| TF-IDF / BM25 / Embedding | ✅ | ✅ | ✅ | ✅ |
| Hybrid (parallel/serial, RRF/weighted) | ✅ | ✅ CLI | ✅ | ✅ controls |
| Index cache | ✅ | ✅ | ✅ | ✅ (عبر runtime) |
| Query refinement مرحلة 1 | ✅ | ✅ | ✅ | ✅ enhanced |
| Query refinement 2–4 | ⚠️ opt-in | ✅ | ✅ | PRF toggle |
| Benchmark / Ablation / Error analysis | ✅ | ✅ flags | ❌ | ❌ |
| Runtime evaluation export | ✅ | ✅ eval mode | ✅ | ❌ |
| RAG | ❌ | ❌ | ❌ | ❌ |
| Web UI | ✅ | ❌ | عبر interactive_search | ✅ |
| الاختبارات | ⚠️ | — | جزئي | UI wiring ✅ |

---

## 7) الفجوات والمخاطر

1. **`PROJECT_STATUS_REPORT.md` قديم** — يضلّل بخصوص stubs.
2. **`download_dataset.py` معطوب** — عائق للفريق الجديد.
3. **اعتماديات:** `rank_bm25`, `ir_datasets`, `sentence-transformers`, `nltk` (WordNet).
4. **RAG غائب** — شرط benchmark «enhanced» لا يضيف قيمة فعلية.
5. **stub metrics = 0** — سلوك مقصود (qrels فارغة).
6. **UI in-memory index** — يُفقد عند إعادة تشغيل السيرفر (يحتاج rebuild).

---

## 8) أولويات التالية

1. إصلاح **`download_dataset()`** في `loader.py`.
2. تحديث **`PROJECT_STATUS_REPORT.md`** ليطابق الكود.
3. إزالة أو تحديث رسالة **«UI reserved»** في `SearchPipeline`.
4. توسيع **اختبارات TF-IDF / dataset loader**.
5. **RAGService** — إن كان مطلوباً في الخطة.
6. (اختياري) endpoint **batch evaluation** في FastAPI UI.

---

## ملحق: نقاط الدخول

| الأمر | الحالة |
|---|---|
| `python main.py --mode stub` | ✅ |
| `python main.py --mode integrated` | ✅ |
| `python main.py --mode evaluation` | ✅ يكتب إلى `results/metrics/` |
| `python main.py --benchmark` | ✅ |
| `python main.py --ablation` | ✅ |
| `python main.py --error-analysis` | ✅ |
| `python -m preprocessing.diagnostics` | ✅ |
| `python utils/integration_check.py` | ✅ (يتطلب بيانات) |
| `python -m ui` | ✅ FastAPI dashboard |
| `python download_dataset.py` | ❌ دالة مفقودة |
| `pytest tests/` | ⚠️ جزئي — راجع `requirements.txt` |

---

*للملخص الآلي راجع [`PROJECT_BUILD_STATUS.json`](PROJECT_BUILD_STATUS.json).*
