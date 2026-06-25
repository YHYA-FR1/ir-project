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

### Shared / integration (current state)

| Module | Purpose |
|---|---|
| `utils/schemas.py` | Frozen data contracts — import only |
| `runtime/` | **Production orchestration** — `EngineRuntime`, `build_retriever`, cache |
| `pipeline/` | Stub demo pipeline + PRF orchestration |
| `benchmark/`, `analysis/` | Research runners (separate CLI flags) |
| `ui/` | Standalone web UI (delegates to runtime) |
| `query_refinement/` | Multi-phase query refinement service |
| `ranking/` | Score ranking; hybrid fusion is in `retrieval/` |

---

## 4) Integration Rules

1. **Implement only inside your assigned module** unless coordinated with the team.
2. **Import shared contracts** from `utils/schemas.py` — never duplicate types.
3. **Follow the frozen retriever signature** — `search(query_text, top_k=10, **kwargs)`.
4. **Production runs go through `runtime/`** — do not wire retrievers manually in `main.py`.
5. **Test your module independently** before integrating.
6. **Architecture reference:** see [`ARCHITECTURE.md`](ARCHITECTURE.md) for service ownership and diagrams.

---

## 5) Contract Validation

Run from project root:

```bash
python main.py --mode stub
```

Validation helpers live in [`utils/contract_validation.py`](utils/contract_validation.py).

---

## 6) Architecture Flow (unchanged)

```
Dataset Loader → Preprocessing → Query Refinement → Search Engine
    → Retriever → Ranking → Evaluation → UI
```

Each owned module plugs into this flow via the frozen contracts above.
