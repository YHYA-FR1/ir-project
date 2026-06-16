# تقرير حالة المشروع — نظام استرجاع المعلومات (IR)

> **تاريخ التقرير:** يونيو 2026
> **الحالة العامة:** الأساس المعماري مكتمل — جاهز للتطبيق الفعلي

---

## 1) نظرة عامة على المشروع

### ما هو هذا المشروع؟
نظام استرجاع معلومات (Information Retrieval) مبني بلغة Python 3.10، يستخدم مجموعة بيانات **beir/nq** ويدعم أربعة نماذج استرجاع:

- **TF-IDF** — نموذج الأساس (Vector Space Model)
- **BM25** — نموذج احتمالي متقدم
- **Embeddings** — استرجاع بالتضمينات الدلالية (BERT / Sentence Transformers)
- **Hybrid** — دمج بين BM25 والتضمينات

### ما المشكلة التي يحلها؟
بناء نظام بحث قادر على:
- استرجاع الوثائق ذات الصلة بناءً على استعلام نصي
- مقارنة أداء النماذج المختلفة باستخدام مقاييس معيارية
- إضافة ميزة RAG (الإجابة المُعززة بالاسترجاع) كميزة إضافية

### لماذا بُنيت المعمارية بهذا الشكل؟
اعتُمدت **معمارية SOA (Service-Oriented Architecture)** لأسباب عملية:
1. كل عضو في الفريق يعمل على وحدة مستقلة دون التدخل في عمل الآخرين
2. يمكن اختبار كل مكون بشكل منفصل
3. يمكن استبدال أي نموذج (TF-IDF, BM25, ...) دون تغيير بقية النظام
4. العقود المشتركة تضمن التكامل عند الدمج النهائي

---

## 2) ما تم بناؤه حتى الآن

### 2.1 البنية المعمارية (SOA Skeleton)

اكتمل هيكل المجلدات الكامل مع ملفات `__init__.py` في كل وحدة:

```
IR_Project/
├── main.py                      ✅ نقطة الدخول الوحيدة
├── config.py                    ✅ ثوابت المشروع المركزية
├── utils/schemas.py             ✅ العقود المشتركة المجمدة
├── utils/contract_validation.py ✅ اختبارات العقود التلقائية
├── dataset/loader.py            ✅ نقطة وصول البيانات (جزئي)
├── preprocessing/               ✅ الواجهة جاهزة — التنفيذ معلق
├── indexing/                    ✅ الواجهة جاهزة — التنفيذ معلق
├── retrieval/                   ✅ الواجهة جاهزة — التنفيذ معلق
├── search_engine/               ✅ مكتمل بالكامل
├── query_refinement/            ✅ الواجهة جاهزة — التنفيذ معلق
├── ranking/                     ✅ مكتمل بالكامل
├── evaluation/                  ✅ مكتمل بالكامل
├── pipeline/                    ✅ مكتمل بالكامل
├── extra_features/rag/          ✅ الواجهة جاهزة — التنفيذ معلق
└── ui/                          ✅ الواجهة جاهزة — التنفيذ معلق
```

### 2.2 العقود المشتركة (`utils/schemas.py`)

العقود مجمدة ومعرفة مرة واحدة فقط. لا يجوز إعادة تعريفها في أي مكان آخر.

### 2.3 محرك البحث (`search_engine/`)

مكتمل بالكامل كـ **راوتر/سجل** (Router/Registry) — لا يحتوي على منطق استرجاع:
- تسجيل النماذج ديناميكياً (`register`)
- توجيه الطلبات حسب اسم النموذج
- معالجة أخطاء واضحة (`RetrieverNotFoundError`, `EmptyRegistryError`, `InvalidRetrieverError`)

### 2.4 خدمة الترتيب (`ranking/`)

مكتملة بالكامل:
- **`ScoreRanker`**: ترتيب بالدرجة تنازلياً مع كسر التعادل بالـ doc_id
- **`FusionRanker`**: هيكل جاهز للدمج المستقبلي (weighted fusion + RRF) — التنفيذ معلق
- **`RankingService`**: نقطة الدخول عبر Dependency Injection

### 2.5 خدمة التقييم (`evaluation/`)

مكتملة بالكامل مع حسابات فعلية:
- **Precision@K** — دقة أعلى K نتيجة
- **Recall@K** — استدعاء أعلى K نتيجة
- **MAP** — متوسط الدقة المعدل
- **nDCG@K** — مكسب مخفض متراكم مع دعم الملاءمة المتدرجة
- **`EvaluationReport`**: تقرير مفصل لكل استعلام + متوسط مجمّع

### 2.6 خط الأنابيب (`pipeline/`)

مكتمل ويعمل من البداية إلى النهاية في وضع الاختبار:
```
Dataset Loader → Preprocessing → Query Refinement → SearchEngine
    → Retriever → RankingService → EvaluationService → UI
```

### 2.7 محمّل البيانات (`dataset/loader.py`)

جزئي — `load_dataset()` و `peek_first_samples()` تعملان. دوال تحميل الوثائق والاستعلامات لا تزال `NotImplementedError`.

### 2.8 Stubs المقصودة (جاهزة للتنفيذ لاحقاً)

| المكون | الملف | الحالة |
|---|---|---|
| المعالجة المسبقة | `preprocessing/text_preprocessor.py` | Stub — `TextPreprocessor.preprocess()` |
| فهرس TF-IDF | `indexing/tfidf_index.py` | Stub — `TfidfIndex` |
| فهرس BM25 | `indexing/bm25_index.py` | Stub — `BM25Index` |
| مسترجع TF-IDF | `retrieval/tfidf_retriever.py` | Stub — `TfidfRetriever.search()` |
| مسترجع BM25 | `retrieval/bm25_retriever.py` | Stub — `BM25Retriever.search()` |
| مسترجع Embeddings | `retrieval/embedding_retriever.py` | Stub — `EmbeddingRetriever.search()` |
| مسترجع Hybrid | `retrieval/hybrid_retriever.py` | Stub — `HybridRetriever.search()` |
| RAG | `extra_features/rag/rag_service.py` | Stub — `RAGService` |
| تحسين الاستعلام | `query_refinement/query_refiner.py` | Stub — `QueryRefiner.refine()` |
| واجهة المستخدم | `ui/app.py` | Stub — `main()` |
| دمج الفيوجن | `ranking/fusion_ranker.py` | Stub جزئي — `fuse_weighted()` و `fuse_rrf()` |

---

## 3) تدفق المعمارية الحالية

```
┌────────────────────────────────────────────────────────────────────┐
│                        pipeline/search_pipeline.py                 │
│                                                                     │
│  1. dataset/loader.py          ← تحميل أول وثيقة/استعلام/qrel     │
│         │                                                           │
│  2. preprocessing/             ← تحويل النص إلى tokens             │
│         │                                                           │
│  3. query_refinement/          ← تحسين الاستعلام (passthrough حالياً) │
│         │                                                           │
│  4. search_engine/             ← توجيه الطلب إلى المُسترجع        │
│         │                                                           │
│  5. retrieval/[model]          ← تنفيذ الاسترجاع الفعلي            │
│         │                                                           │
│  6. ranking/                   ← ترتيب النتائج وتعيين الرتب        │
│         │                                                           │
│  7. evaluation/                ← حساب P@K, Recall, MAP, nDCG       │
│         │                                                           │
│  8. ui/                        ← عرض النتائج (معلق)               │
└────────────────────────────────────────────────────────────────────┘
```

**الأجزاء الحقيقية (تعمل الآن):**
- SearchEngine Router ✅
- RankingService + ScoreRanker ✅
- EvaluationService (P@K, Recall, MAP, nDCG) ✅
- Pipeline orchestration ✅
- Contract validation ✅

**الأجزاء في وضع Stub (تنتظر التنفيذ):**
- Preprocessing → ريما
- Indexing + TF-IDF retrieval → يزن
- BM25 / Embeddings / Hybrid → يحيى
- RAG → أحمد
- UI → يزن
- Query refinement → مفتوح

---

## 4) العقود المشتركة وكيفية استخدامها

### القاعدة الأساسية
**لا تُعرِّف هذه الأنواع من جديد في أي مكان.** استورد فقط من `utils/schemas.py`.

```python
from utils.schemas import Document, Query, SearchResult
```

### `Document`
```python
@dataclass
class Document:
    doc_id: str          # معرف فريد للوثيقة
    text: str            # النص الكامل
    title: str | None    # العنوان (اختياري)
```

### `Query`
```python
@dataclass
class Query:
    query_id: str   # معرف فريد للاستعلام
    text: str       # نص الاستعلام
```

### `SearchResult`
```python
@dataclass
class SearchResult:
    doc_id: str    # معرف الوثيقة المسترجعة
    score: float   # درجة الملاءمة
    rank: int      # الرتبة (تبدأ من 1)
    model: str     # اسم النموذج الذي أعاد هذه النتيجة
```

### أنواع مساعدة
```python
Tokens    = list[str]
Qrels     = dict[str, dict[str, int]]    # {query_id: {doc_id: relevance}}
RunResults = dict[str, list[SearchResult]] # {query_id: [SearchResult, ...]}
```

### عقد المُسترجع — **مجمد ولا يتغير**
```python
def search(
    self,
    query_text: str,
    top_k: int = 10,
    **kwargs,
) -> list[SearchResult]:
    ...
```
كل من يكتب مُسترجعاً **يجب** أن يرث من `BaseRetriever` في `retrieval/base.py` ويُنفّذ هذا التوقيع تماماً.

---

## 5) استخدام SearchEngine

### ما هو SearchEngine؟
**راوتر/سجل — ليس خوارزمية استرجاع.** يوجه فقط الطلبات إلى المُسترجع المناسب.

### كيفية تسجيل المُسترجعات
```python
from search_engine.search_service import SearchEngine
from retrieval.tfidf_retriever import TfidfRetriever

engine = SearchEngine()
engine.register("tfidf", TfidfRetriever())
engine.register("bm25", BM25Retriever())
```

### كيفية البحث
```python
results = engine.search("ما هو الفائدة غير المسيطرة؟", model="tfidf", top_k=10)
```

### الأخطاء الممكنة
| الخطأ | السبب |
|---|---|
| `EmptyRegistryError` | البحث بدون تسجيل أي مُسترجع |
| `RetrieverNotFoundError` | طلب نموذج غير مسجل |
| `InvalidRetrieverError` | تسجيل كائن لا يحقق بروتوكول `Retriever` |

### ما لا يجب فعله
- ❌ لا تضع منطق الاسترجاع داخل SearchEngine
- ❌ لا تستدعي `ir_datasets` أو تحمّل البيانات داخله
- ❌ لا تفترض أن نموذجاً معيناً دائماً مسجل

---

## 6) استخدام خدمة الترتيب

### لماذا الترتيب خدمة منفصلة؟
المُسترجع يعيد درجات خام قد تكون غير مرتبة أو برتب خاطئة. `RankingService` يحوّل الناتج إلى قائمة مرتبة مستقرة وجاهزة للتقييم.

### كيفية الاستخدام
```python
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker

ranking_service = RankingService(ranker=ScoreRanker())
ranked_results = ranking_service.rank(raw_retrieval_results)
```

### ضمانات `ScoreRanker`
- الترتيب تنازلي حسب الـ `score`
- تعادل الدرجات يُكسر حتمياً بالـ `doc_id`
- لا يتغير المدخل في المكان (`immutable`)
- القائمة الفارغة تُعيد قائمة فارغة

### للمستقبل: `FusionRanker`
عند دمج BM25 مع التضمينات، استخدم:
```python
from ranking.fusion_ranker import FusionRanker

fusion = FusionRanker(strategy="rrf")  # أو "weighted"
ranked = fusion.rank(
    [],
    result_lists={"bm25": bm25_results, "embedding": embedding_results}
)
```
الدوال `fuse_weighted()` و `fuse_rrf()` لا تزال `NotImplementedError`.

---

## 7) استخدام خدمة التقييم

### المقاييس المدعومة

| المقياس | الدالة | الوصف |
|---|---|---|
| Precision@K | `precision_at_k()` | نسبة النتائج الصحيحة في أعلى K |
| Recall@K | `recall_at_k()` | نسبة الوثائق الصحيحة المسترجعة |
| MAP | `average_precision()` | متوسط الدقة على الترتيب |
| nDCG@K | `ndcg_at_k()` | مكسب مخفض مع دعم الملاءمة المتدرجة |

### كيفية الاستخدام
```python
from evaluation.evaluation_service import EvaluationService

service = EvaluationService()

# تقييم بسيط
metrics = service.evaluate(run_results, qrels, k=10)
# النتيجة: {"precision_at_k": 0.5, "recall_at_k": 0.4, "map_at_k": 0.45, "ndcg_at_k": 0.51}

# تقييم مفصل
report = service.evaluate_detailed(run_results, qrels, k=10)
report.per_query    # نتائج لكل استعلام
report.aggregated   # المتوسطات
```

### هيكل المدخلات
```python
run_results = {
    "query_id_1": [SearchResult(...), SearchResult(...), ...],
    "query_id_2": [...],
}
qrels = {
    "query_id_1": {"doc_a": 1, "doc_b": 0, "doc_c": 1},
}
```

### مخرجات `EvaluationReport`
```python
report.aggregated = {
    "precision_at_k": float,
    "recall_at_k":    float,
    "map_at_k":       float,
    "ndcg_at_k":      float,
}
```

---

## 8) استخدام محمّل البيانات

### القاعدة الأساسية
**لا يحق لأي وحدة تحميل مجموعة البيانات مباشرة.** كل الوصول يمر عبر `dataset/loader.py`.

### الدوال المتاحة حالياً

| الدالة | الحالة | الاستخدام |
|---|---|---|
| `load_dataset(name?)` | ✅ تعمل | يعيد كائن `ir_datasets` |
| `peek_first_samples(name?)` | ✅ تعمل | يعيد أول doc/query/qrel |
| `load_documents(name?, limit?)` | ⏳ معلق | `NotImplementedError` |
| `load_queries(name?, limit?)` | ⏳ معلق | `NotImplementedError` |
| `load_qrels(name?)` | ⏳ معلق | `NotImplementedError` |
| `iter_documents(name?)` | ⏳ معلق | `NotImplementedError` |
| `iter_queries(name?)` | ⏳ معلق | `NotImplementedError` |

### ملاحظة مهمة
`load_dataset()` يؤخر استيراد `ir_datasets` حتى لحظة الاستدعاء، لذلك لا يؤثر على الاستيراد عند التحقق من العقود.

---

## 9) مسؤوليات أعضاء الفريق

### محمد — التكامل والبنية الأساسية

**الملفات المخصصة:**
- `search_engine/` ✅ مكتمل
- `evaluation/` ✅ مكتمل
- `main.py` ✅ مكتمل
- `pipeline/search_pipeline.py` ✅ مكتمل
- `utils/contract_validation.py` ✅ مكتمل

**المهام التالية:**
- تنفيذ `dataset/loader.py` (دوال تحميل الوثائق والاستعلامات والـ qrels)
- تسجيل جميع المُسترجعين في `main.py` عند اكتمال التنفيذ
- تشغيل التجارب الكاملة ومقارنة النماذج

**العقد الواجب الالتزام به:**
- `EvaluationService.evaluate(run_results, qrels, k)` → `dict[str, float]`
- `SearchEngine.register(name, retriever)` لكل نموذج

---

### ريما — المعالجة المسبقة للنصوص

**الملف المخصص:** `preprocessing/text_preprocessor.py`

**ما يجب تنفيذه في `TextPreprocessor.preprocess(text)`:**
- تنظيف النص (إزالة علامات الترقيم والأرقام وغيرها)
- التحويل إلى حروف صغيرة
- التقطيع (Tokenization)
- إزالة كلمات الإيقاف (Stop Words)
- التجذيع أو الاشتقاق (Stemming / Lemmatization)

**كيفية الربط بالنظام:**
```python
# في pipeline/search_pipeline.py
preprocessor = TextPreprocessor()
tokens = preprocessor.preprocess(document.text)
```

**العقد الواجب الالتزام به:**
```python
def preprocess(self, text: str) -> Tokens:
    # Tokens = list[str]
```

**ملاحظة:** يجب تطبيق نفس خطوات المعالجة على الوثائق وعلى الاستعلامات بالتساوي.

---

### يزن — TF-IDF والفهرسة وواجهة المستخدم

**الملفات المخصصة:**
- `indexing/tfidf_index.py` — بناء وحفظ وتحميل الفهرس
- `retrieval/tfidf_retriever.py` — تنفيذ البحث
- `ui/app.py` — واجهة المستخدم

**ما يجب تنفيذه:**

في `TfidfIndex`:
```python
def build(self, documents, tokenized_docs): ...
def save(self, path): ...
def load(self, path): ...
def get_document_vector(self, doc_id): ...
```

في `TfidfRetriever.search()`:
```python
def search(self, query_text: str, top_k: int = 10, **kwargs) -> list[SearchResult]:
    # 1. معالجة الاستعلام
    # 2. حساب تشابه جيب التمام
    # 3. إعادة أعلى top_k نتائج كـ SearchResult
```

في `ui/app.py`:
```python
def main():
    # واجهة Streamlit أو Flask أو Python بسيطة
```

**العقد الواجب الالتزام به:**
- `TfidfIndex` يرث من `BaseIndexer` (`indexing/base_index.py`)
- `TfidfRetriever` يرث من `BaseRetriever` (`retrieval/base.py`)
- يجب تسجيل المُسترجع في `SearchEngine` بالاسم `"tfidf"`

---

### يحيى — BM25 والتضمينات والاسترجاع الهجين

**الملفات المخصصة:**
- `indexing/bm25_index.py` + `retrieval/bm25_retriever.py`
- `retrieval/embedding_retriever.py`
- `retrieval/hybrid_retriever.py`

**ما يجب تنفيذه:**

في `BM25Retriever.search()`:
```python
def search(self, query_text: str, top_k: int = 10, **kwargs) -> list[SearchResult]:
    # استخدم مكتبة rank-bm25
    # معاملات BM25 في config.BM25_PARAMS: {"k1": 1.5, "b": 0.75}
```

في `EmbeddingRetriever.search()`:
```python
def search(self, query_text: str, top_k: int = 10, **kwargs) -> list[SearchResult]:
    # استخدم sentence-transformers
    # النموذج في config.EMBEDDING_MODEL_NAME
```

في `HybridRetriever.search()`:
```python
def search(self, query_text: str, top_k: int = 10, **kwargs) -> list[SearchResult]:
    # ادمج نتائج BM25 مع نتائج التضمينات
    # استخدم FusionRanker من ranking/fusion_ranker.py
```

**العقد الواجب الالتزام به:**
- الثلاثة ترث من `BaseRetriever`
- `BM25Index` يرث من `BaseIndexer`
- اسم التسجيل في `SearchEngine`: `"bm25"`, `"embedding"`, `"hybrid"`

---

### أحمد — الميزة الإضافية (RAG)

**الملف المخصص:** `extra_features/rag/rag_service.py`

**ما يجب تنفيذه في `RAGService`:**
```python
def retrieve(self, query_text: str, top_k: int = 10) -> list[SearchResult]:
    # استخدم أحد المُسترجعين الجاهزين للحصول على الوثائق

def generate(self, query_text: str, context_documents: list[Document]) -> str:
    # أنشئ إجابة بالاعتماد على الوثائق المسترجعة
    # استخدم نموذج لغوي (مثل GPT أو نموذج مفتوح المصدر)

def answer(self, query_text: str, top_k: int = 10) -> str:
    # دمج retrieve + generate في خطوة واحدة
```

**اشتراط مهم:** يجب أن يكون `RAGService` قابلاً للاختبار **بشكل مستقل** دون الحاجة إلى تشغيل النظام الكامل.

**العقد الواجب الالتزام به:**
- استورد `Document` و `SearchResult` فقط من `utils/schemas.py`
- لا تعدّل ملفات أعضاء الفريق الآخرين

---

## 10) قواعد التطوير الجماعي من الآن فصاعداً

### القواعد الصارمة

1. **لا تُعرِّف `Document` أو `Query` أو `SearchResult` في ملفك.** استورد فقط من `utils/schemas.py`.

2. **لا تُعدّل** `utils/schemas.py` أو `retrieval/base.py` أو `search_engine/` بدون تنسيق مع محمد.

3. **كل مُسترجع يجب أن يرث من `BaseRetriever`** وينفذ التوقيع المجمد تماماً.

4. **لا تحمّل البيانات مباشرة** في وحدتك — استخدم `dataset/loader.py` فقط.

5. **اختبر وحدتك بشكل مستقل** قبل التكامل. يمكنك استخدام `StubRetriever` لاختبار التكامل.

6. **استخدم `config.py`** للمسارات وأسماء النماذج والمعاملات — لا تضع قيماً ثابتة في الكود.

7. **لا تُغيّر التوقيع العام لأي دالة في الملفات المشتركة** دون إعلام الفريق.

8. **اجعل الاستيراد آمناً** — لا تضع كوداً ثقيلاً ينفّذ عند الاستيراد.

### نموذج التكامل الصحيح
```python
# بعد تنفيذ TfidfRetriever مثلاً:
from search_engine.search_service import SearchEngine
from retrieval.tfidf_retriever import TfidfRetriever

engine = SearchEngine()
engine.register("tfidf", TfidfRetriever())  # هكذا يُسجَّل النموذج
```

---

## 11) جدول الحالة الحالية

| المكون | الملف / المسار | الحالة | المسؤول | ملاحظات |
|---|---|---|---|---|
| عقود البيانات | `utils/schemas.py` | ✅ مكتمل | محمد | مجمدة — لا تُعدَّل |
| التحقق من العقود | `utils/contract_validation.py` | ✅ مكتمل | محمد | يتحقق تلقائياً عند `python main.py` |
| الإعدادات المركزية | `config.py` | ✅ مكتمل | محمد | يشمل المسارات والمعاملات |
| محرك البحث | `search_engine/` | ✅ مكتمل | محمد | راوتر فقط — لا خوارزميات |
| خط الأنابيب | `pipeline/` | ✅ مكتمل | محمد | يعمل بـ Stubs حالياً |
| خدمة الترتيب | `ranking/` | ✅ مكتمل | محمد | ScoreRanker يعمل، Fusion معلق |
| خدمة التقييم | `evaluation/` | ✅ مكتمل | محمد | P@K, Recall, MAP, nDCG تعمل |
| تحميل البيانات | `dataset/loader.py` | ⚠️ جزئي | محمد | `load_documents/queries/qrels` معلقة |
| المعالجة المسبقة | `preprocessing/` | ⏳ Stub | ريما | الواجهة جاهزة |
| فهرس TF-IDF | `indexing/tfidf_index.py` | ⏳ Stub | يزن | يرث من `BaseIndexer` |
| فهرس BM25 | `indexing/bm25_index.py` | ⏳ Stub | يحيى | يرث من `BaseIndexer` |
| مسترجع TF-IDF | `retrieval/tfidf_retriever.py` | ⏳ Stub | يزن | يرث من `BaseRetriever` |
| مسترجع BM25 | `retrieval/bm25_retriever.py` | ⏳ Stub | يحيى | يرث من `BaseRetriever` |
| مسترجع Embeddings | `retrieval/embedding_retriever.py` | ⏳ Stub | يحيى | يرث من `BaseRetriever` |
| مسترجع Hybrid | `retrieval/hybrid_retriever.py` | ⏳ Stub | يحيى | يرث من `BaseRetriever` |
| تحسين الاستعلام | `query_refinement/` | ⏳ Stub | — | `PassthroughQueryRefiner` يعمل |
| واجهة المستخدم | `ui/app.py` | ⏳ Stub | يزن | Streamlit / Flask |
| RAG | `extra_features/rag/` | ⏳ Stub | أحمد | مستقل عن النظام |
| دمج Fusion | `ranking/fusion_ranker.py` | ⏳ Stub جزئي | يحيى | `fuse_weighted`, `fuse_rrf` معلقتان |
| نقطة الدخول | `main.py` | ✅ مكتمل | محمد | يعمل بـ Stubs |

**رموز الحالة:**
- ✅ مكتمل ويعمل
- ⚠️ جزئي (بعض الدوال تعمل وبعضها معلق)
- ⏳ Stub (الهيكل والواجهة جاهزان — التنفيذ الفعلي معلق)

---

## 12) الخطوات التالية بالترتيب

| الأولوية | الخطوة | المسؤول | الاعتماديات |
|---|---|---|---|
| 1 | تنفيذ `TextPreprocessor.preprocess()` | ريما | لا اعتماديات — مستقل |
| 2 | تنفيذ `load_documents()` و `load_queries()` و `load_qrels()` | محمد | `ir_datasets` مثبت |
| 3 | تنفيذ `TfidfIndex.build()` + `TfidfRetriever.search()` | يزن | يعتمد على المعالجة المسبقة |
| 4 | تنفيذ `BM25Index.build()` + `BM25Retriever.search()` | يحيى | يعتمد على المعالجة المسبقة |
| 5 | تنفيذ `EmbeddingRetriever.search()` | يحيى | يحتاج Sentence Transformers |
| 6 | تنفيذ `HybridRetriever.search()` + `FusionRanker` | يحيى | يعتمد على BM25 + Embeddings |
| 7 | بناء واجهة المستخدم | يزن | يحتاج نموذجاً واحداً على الأقل |
| 8 | تنفيذ `RAGService` | أحمد | مستقل — يمكن البدء الآن |
| 9 | التكامل النهائي وتشغيل التجارب | محمد | يعتمد على كل ما سبق |
| 10 | مقارنة النماذج وتوليد التقارير | محمد | `EvaluationService` جاهز |

---

## ملحق: كيفية تشغيل المشروع

```bash
# تثبيت الاعتماديات
pip install -r requirements.txt

# تشغيل فحص البنية والعقود
python main.py
```

المخرج المتوقع عند النجاح:
```
IR Project — contract validation
All day-1 contracts validated.

IR Project — SearchEngine router
SearchEngine router: 3 result(s) via model 'tfidf'

IR Project — Ranking service
RankingService: 3 result(s) ranked

IR Project — Evaluation service
EvaluationService: 4 metric(s) computed
  precision_at_k: 0.5000
  recall_at_k: 0.5000
  map_at_k: 0.5000
  ndcg_at_k: 0.6131

Pipeline completed successfully.
```

---

> **هذا التقرير مُستخرج من الكود الفعلي. أي تناقض بينه وبين الكود → الكود هو المرجع.**
> للمزيد من التفاصيل راجع: [`TEAM_HANDOFF.md`](TEAM_HANDOFF.md) و [`PROJECT_SPEC.md`](PROJECT_SPEC.md)
