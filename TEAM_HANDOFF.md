# Team Handoff — Day 1 Frozen Contracts

This document freezes the integration contracts for parallel development.
Refer to [PROJECT_SPEC.md](PROJECT_SPEC.md) for the full project specification.

---

## 1) Final Data Contracts

Defined once in [`utils/schemas.py`](utils/schemas.py). **Do not redefine elsewhere.**

### Document

```python
@dataclass
class Document:
    doc_id: str
    text: str
    title: str | None = None
```

### SearchResult

```python
@dataclass
class SearchResult:
    doc_id: str
    score: float
    rank: int
    model: str
```

### Query (shared, unchanged)

```python
@dataclass
class Query:
    query_id: str
    text: str
```

---

## 2) Frozen Retriever Method Contract

Defined in [`retrieval/base.py`](retrieval/base.py). **Every retriever must implement exactly:**

```python
def search(
    self,
    query_text: str,
    top_k: int = 10,
    **kwargs,
) -> list[SearchResult]:
    ...
```

Applies to:

| Retriever | File |
|---|---|
| TF-IDF | `retrieval/tfidf_retriever.py` |
| BM25 | `retrieval/bm25_retriever.py` |
| Embeddings | `retrieval/embedding_retriever.py` |
| Hybrid | `retrieval/hybrid_retriever.py` |

The `SearchEngine` in `search_engine/search_service.py` delegates to this signature.
Do not change it without team coordination.

---

## 3) Module Ownership

| Team Member | Owned Modules | Responsibility |
|---|---|---|
| **ريما** | `preprocessing/` | Text cleaning, tokenization, stopwords, stemming/lemmatization |
| **يزن** | `indexing/`, `retrieval/tfidf_retriever.py` | Inverted index, TF-IDF indexing, TF-IDF retrieval, baseline UI |
| **يحيى** | `retrieval/bm25_retriever.py`, `retrieval/embedding_retriever.py`, `retrieval/hybrid_retriever.py` | BM25, embeddings, hybrid retrieval |
| **أحمد** | `extra_features/rag/` | RAG extra feature (independently testable) |
| **محمد** | `search_engine/`, `evaluation/`, `main.py` | Search engine core, evaluation pipeline, system integration |

### Shared (read-only for most members)

| Module | Purpose |
|---|---|
| `utils/schemas.py` | Frozen data contracts — import only, do not redefine |
| `retrieval/base.py` | Frozen retriever interface — extend, do not alter signature |
| `config.py` | Project-wide constants |
| `dataset/` | Dataset loading entry point |
| `pipeline/` | End-to-end orchestration (owned by integration lead) |
| `query_refinement/` | Query refinement stubs |
| `ranking/` | Ranking placeholder |
| `ui/` | UI entry point stub |

---

## 4) Integration Rules

1. **Implement only inside your assigned module** unless coordinated with the team.
2. **Import shared contracts** from `utils/schemas.py` — never duplicate `Document`, `Query`, or `SearchResult`.
3. **Follow the frozen retriever signature** — `search(query_text, top_k=10, **kwargs) -> list[SearchResult]`.
4. **Do not modify** `utils/schemas.py`, `retrieval/base.py`, or `search_engine/` without محمد's approval.
5. **Test your module independently** before integrating into the pipeline.
6. **Do not implement real IR logic** in shared/integration modules during day 1.

---

## 5) Contract Validation

Run from project root:

```bash
python main.py
```

`main.py` runs lightweight contract checks before the pipeline sanity check.
Validation helpers live in [`utils/contract_validation.py`](utils/contract_validation.py).

---

## 6) Architecture Flow (unchanged)

```
Dataset Loader → Preprocessing → Query Refinement → Search Engine
    → Retriever → Ranking → Evaluation → UI
```

Each owned module plugs into this flow via the frozen contracts above.
