# Hybrid Retrieval — Modes, Fusion, and UI Integration

This document describes how `HybridRetriever` combines BM25 and embedding retrieval,
how to select parallel vs. serial mode, and how fusion strategies work internally.

**Owner:** Yahya (`retrieval/hybrid_retriever.py`)

---

## 1. Quick usage

Retrievers must be injected (no dataset loading inside `HybridRetriever`):

```python
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever, HybridConfig

bm25 = BM25Retriever(documents)
embedding = EmbeddingRetriever(documents)

# Explicit mode (recommended for UI)
parallel = HybridRetriever(bm25, embedding, mode="parallel")
serial = HybridRetriever(bm25, embedding, mode="serial")

# Default (backward compatible — same as mode="parallel")
hybrid = HybridRetriever(bm25, embedding)

# Config bundle (UI-friendly)
cfg = HybridConfig(mode="serial", fusion_strategy="rrf", candidate_factor=3)
hybrid = HybridRetriever.from_config(bm25, embedding, cfg)
```

Per-query overrides still work:

```python
hybrid.search("query", top_k=10, mode="serial")
hybrid.search("query", top_k=10, fusion_strategy="weighted", weights={"bm25": 0.6, "embedding": 0.4})
```

---

## 2. Parallel vs. serial modes

### Parallel (`mode="parallel"`) — default

```mermaid
flowchart LR
  Q[query_text] --> BM25[BM25Retriever.search]
  Q --> EMB[EmbeddingRetriever.search]
  BM25 --> FUSE[fuse_rrf or fuse_weighted]
  EMB --> FUSE
  FUSE --> OUT["SearchResult list model=hybrid"]
```

1. BM25 and embedding retrievers run **independently** on the full corpus.
2. Each returns up to `candidate_k` results (default: `candidate_k = top_k`).
3. Lists are merged via the configured fusion strategy (`rrf` or `weighted`).
4. Output is trimmed to `top_k` with `model="hybrid"`.

**When to use:** Best general-purpose hybrid; both lexical and semantic signals
contribute on equal footing.

### Serial (`mode="serial"`)

```mermaid
flowchart LR
  Q[query_text] --> S1["Stage 1 e.g. BM25 candidate_k docs"]
  S1 --> POOL[candidate doc_ids]
  Q --> S2["Stage 2 e.g. Embedding scores all docs"]
  S2 --> FILTER[keep only candidate_ids]
  FILTER --> OUT["SearchResult list model=hybrid"]
```

1. **Stage 1** (default: BM25) retrieves `candidate_k = top_k * candidate_factor` documents.
2. **Stage 2** (default: embedding) scores the corpus; only docs in the stage-1 pool are kept.
3. Stage-2 ordering defines the final ranking (no score fusion in serial mode).
4. Output is trimmed to `top_k` with `model="hybrid"`.

**When to use:** Narrow a large corpus with a fast sparse retriever, then rerank
with a slower dense model on a smaller candidate set.

**Knobs:**

| Parameter | Default | Description |
|---|---|---|
| `stage1` | `"bm25"` | First-stage model name |
| `stage2` | `"embedding"` | Second-stage model name |
| `candidate_factor` | `3` | `candidate_k = top_k * candidate_factor` |
| `candidate_k` | computed | Override candidate pool size per search |

---

## 3. Fusion strategies (parallel mode only)

Fusion logic is owned exclusively by `hybrid_retriever.py` (`fuse_rrf`,
`fuse_weighted`). `HybridRetriever._fuse()` calls those helpers directly.

`ranking/fusion_ranker.py` (`FusionRanker`) is a **deprecated shim** that
delegates to the same helpers for backward-compatible imports only. New code
should not use `FusionRanker`.

### Reciprocal Rank Fusion (RRF) — default

**Formula:** for each document `d` appearing in any retriever list:

```
RRF(d) = sum over lists L:  1 / (k + rank_L(d))
```

- Default `k = 60` (override via `rrf_k` search kwarg or `HybridConfig.rrf_k`).
- Uses **rank positions only**, not raw score magnitudes.
- Documents ranked highly in **both** lists get the largest fused scores.
- Ties break deterministically on `doc_id`.

**When to use:** Default choice; robust when BM25 and embedding scores are on
incomparable scales (typical case).

**Limitations:**

- Ignores score magnitude (a doc at rank 1 with score 0.01 vs 100 treated the same).
- Large `k` dampens differences between ranks; small `k` amplifies top ranks.
- Documents appearing in only one list can still rank highly if their rank is good.

### Weighted fusion

**Formula:**

1. Min-max normalize each model's scores to [0, 1] per list.
2. Combine: `fused(d) = sum_m weight_m * normalized_m(d)`
3. Default weights: equal (`1 / num_models`) if `weights` omitted.

**When to use:** When you trust raw score scales or have tuned per-model weights
(e.g. favor BM25 for keyword-heavy queries).

**Limitations:**

- Sensitive to score distribution and outliers within each list.
- If all scores in a list are equal, normalization assigns 1.0 to every doc in that list.
- Requires sensible weights; no automatic calibration.

---

## 4. UI integration

The web dashboard exposes hybrid controls when the **Hybrid** model is selected:

- **Pipeline mode:** Parallel | Serial (`#hybridModeControl`)
- **Fusion strategy:** RRF | Weighted (parallel mode only)
- **Candidate factor:** serial-mode slider (`candidate_k = top_k × factor`)
- **Documentation:** sidebar link → `GET /api/docs/hybrid` (markdown from this file)

Backend wiring:

- `IndexRequest` / `POST /api/index` accept `hybrid_mode`, `fusion_strategy`, `hybrid_candidate_factor`, `rrf_k`
- `HybridRetriever.from_config(HybridConfig(...))` is used at index build time
- `/api/status` returns active hybrid settings for stale-index detection

Constants for validation:

```python
HybridRetriever.SUPPORTED_MODES           # ("parallel", "serial")
HybridRetriever.SUPPORTED_FUSION_STRATEGIES  # ("rrf", "weighted")
HybridRetriever.DEFAULT_MODE              # "parallel"
HybridRetriever.DEFAULT_FUSION_STRATEGY   # "rrf"
```

CLI (`main.py`) also accepts `--hybrid-mode` and `--hybrid-fusion` when `--model hybrid`.

---

## 5. Output contract

All modes return `list[SearchResult]` with:

- `doc_id: str`
- `score: float` (Python float, not numpy)
- `rank: int` (contiguous from 1)
- `model: str` — always `"hybrid"`

---

## 6. Backward compatibility

| Behavior | Status |
|---|---|
| `HybridRetriever(bm25, emb)` without `mode` | Same as `mode="parallel"` |
| `search(..., mode=...)` per-call override | Supported |
| Existing fusion defaults (`rrf`) | Unchanged |
| `SearchResult` format | Unchanged |
| Ranking order for default parallel+rrf | Unchanged |

---

## 7. Related files

| File | Role |
|---|---|
| `retrieval/hybrid_retriever.py` | Canonical fusion owner (`fuse_rrf`, `fuse_weighted`, `HybridRetriever`) |
| `ranking/fusion_ranker.py` | Deprecated shim — delegates to `hybrid_retriever` |
| `retrieval/bm25_retriever.py` | Sparse sub-retriever |
| `retrieval/embedding_retriever.py` | Dense sub-retriever |
| `tests/test_hybrid_retriever.py` | Core hybrid tests |
| `tests/test_hybrid_modes.py` | Mode selector & config tests |
| `tests/test_hybrid_fusion_contract.py` | Frozen fusion contract & determinism |
| `retrieval/hybrid_contract.py` | Frozen owner metadata and validation helpers |
| `retrieval/hybrid_smoke.py` | CLI smoke: `python -m retrieval.hybrid_smoke` |

---

## 8. Frozen scientific contract

This section is the authoritative justification for reviewers. **Do not duplicate
fusion logic outside `hybrid_retriever.py`.**

### Single fusion owner

| Role | Module | Status |
|---|---|---|
| **Canonical** | `retrieval/hybrid_retriever.py` (`fuse_rrf`, `fuse_weighted`, `HybridRetriever._fuse`) | Active |
| **Deprecated shim** | `ranking/fusion_ranker.py` (`FusionRanker`) | Delegates only; do not extend |
| **Not fusion** | `ranking/score_ranker.py` | Post-retrieval rank normalization only |

Contract constants live in `retrieval/hybrid_contract.py` (`HYBRID_FUSION_VERSION`).

### Parallel vs serial (distinct pipelines)

| Mode | BM25 | Embedding | Combines scores? |
|---|---|---|---|
| **parallel** | Full corpus search | Full corpus search | **Yes** — RRF or weighted fusion |
| **serial** | Stage 1: candidate pool | Stage 2: rerank candidates only | **No** — stage-2 ordering only |

Serial mode is a **two-stage retrieve-then-rerank** pipeline, not a hidden fusion.
It never calls `_fuse()` or averages BM25/embedding scores.

### Why RRF is scientifically valid (default)

RRF uses **rank positions only**:

```
RRF(d) = Σ 1/(k + rank_L(d))
```

- BM25 scores (unbounded positives) and cosine similarities ([0,1] or similar)
  are **incomparable**; RRF avoids mixing them directly.
- Documents strong in both lists accumulate mass without scale calibration.
- Deterministic tie-break on `doc_id`.
- Invariant to monotonic score rescaling within each list (validated in tests).

This is **not** an arithmetic mean of raw retriever scores.

### Why weighted fusion is valid (optional)

1. Min-max normalize **each list independently** to [0, 1].
2. Combine: `fused(d) = Σ weight_m × normalized_m(d)` (default equal weights).

Raw BM25 and embedding scores are never added directly. Equal weights produce a
**weighted sum of normalized scores**, not `(bm25 + embedding) / 2` on raw values.

### Determinism & stability

- Fixed sort keys: `(-score, doc_id)` after fusion.
- Repeated `search()` calls with identical inputs return identical `SearchResult` lists.
- `python -m retrieval.hybrid_smoke` runs the frozen contract checks.

### Validation commands

```bash
python -m retrieval.hybrid_smoke
python -m pytest tests/test_hybrid_fusion_contract.py tests/test_hybrid_retriever.py -q
```
