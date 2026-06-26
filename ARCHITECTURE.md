# IR System — SOA Architecture (Code-Aligned)

> **Source of truth:** the repository code (June 2026).  
> **Companion docs:** [`PROJECT_BUILD_STATUS.md`](PROJECT_BUILD_STATUS.md) (build audit), [`TEAM_HANDOFF.md`](TEAM_HANDOFF.md) (frozen contracts).

---

## 1. Executive summary

The project is a **Service-Oriented Architecture (SOA)** information retrieval stack over **beir/webis-touche2020/v2**. Four retrieval models (TF-IDF, BM25, Embeddings, Hybrid) share frozen contracts in `utils/schemas.py`. Production execution is owned by **`runtime/`**; research tooling is split across **`benchmark/`**, **`analysis/`**, and a standalone **`ui/`** entry point.

| Layer | Status | Owner |
|-------|--------|-------|
| Preprocessing | Implemented | `preprocessing/` |
| Indexing + retrieval | Implemented (4 models) | `indexing/`, `retrieval/` |
| Search routing | Implemented | `search_engine/` |
| Query refinement | Phase 1 default; phases 2–4 optional | `query_refinement/` |
| Ranking | Implemented | `ranking/` |
| Evaluation | Implemented | `evaluation/` |
| Runtime orchestration | Implemented (3 modes) | `runtime/` |
| Benchmark / ablation | Implemented | `benchmark/` |
| Error analysis | Implemented | `analysis/` |
| UI | Implemented (standalone + RAG chat) | `ui/` |
| RAG | Implemented (optional layer) | `rag/`, `runtime/rag_runtime.py` |

---

## 2. Entry points

| Command | Orchestrator | Purpose |
|---------|--------------|---------|
| `python main.py` | `EngineRuntime` | Integrated IR run (default) |
| `python main.py --mode stub` | `EngineRuntime` | Contract validation + stub demo |
| `python main.py --mode evaluation` | `EngineRuntime` | Larger slice + metric export |
| `python main.py --benchmark` | `benchmark.runner` | Baseline vs enhanced, all models |
| `python main.py --ablation` | `benchmark.ablation_runner` | 5-stage refinement ladder |
| `python main.py --error-analysis` | `analysis.runner` | Per-query diagnostics |
| `python -m ui` | `ui.services.IRWebService` | Interactive web dashboard + RAG chat (`/rag`) |
| `python main.py --rag-eval` | `benchmark.rag_evaluation` | Baseline vs RAG retrieval metrics |
| `streamlit run ui/app.py` | Legacy Streamlit UI | Alternate UI |

`main.py` contains **no retrieval logic** — it parses CLI args and delegates.

---

## 3. SOA service map

### 3.1 Preprocessing service

| Role | Primary modules |
|------|-----------------|
| Profile routing (lexical / embedding / stub) | `preprocessing/preprocessing_manager.py` |
| Text normalization & tokenization | `preprocessing/text_preprocessor.py` |
| Symmetry & mode validation | `preprocessing/validation.py`, `preprocessing/diagnostics.py` |

**API:** `create_preprocessing_manager(mode)` → `PreprocessingManager` with `.lexical`, `.embedding`, `.hybrid_bundle()`.

**Consumed by:** `runtime.engine_runtime.build_retriever()`, `benchmark/`, `analysis/`, `ui/` (via runtime).

---

### 3.2 Retrieval service

| Component | Modules | Notes |
|-----------|---------|-------|
| Contracts | `retrieval/base.py` | Frozen `search(query_text, top_k) -> list[SearchResult]` |
| TF-IDF | `indexing/tfidf_index.py`, `retrieval/tfidf_retriever.py` | Inverted index + cosine similarity |
| BM25 | `indexing/bm25_index.py`, `retrieval/bm25_retriever.py` | `rank_bm25` |
| Embeddings | `retrieval/embedding_retriever.py` | In-memory vectors; `save()`/`load_cached()` |
| Hybrid | `retrieval/hybrid_retriever.py` | **Canonical fusion owner** (`fuse_rrf`, `fuse_weighted`) |
| Index cache | `indexing/index_cache.py`, `indexing/retriever_cache.py` | Paths from `config.TFIDF_MODEL_DIR`, etc. |
| Stub (demo only) | `retrieval/stub_retriever.py` | Used in `stub` mode / UI demo |

**Factory:** `runtime.engine_runtime.build_retriever()` — tries disk cache, rebuilds on miss.

---

### 3.3 Search engine (router)

| Module | Role |
|--------|------|
| `search_engine/search_service.py` | `SearchEngine` registry; routes `model` → retriever |

No ranking, fusion, or evaluation inside the router.

---

### 3.4 Query refinement service

| Module | Role |
|--------|------|
| `query_refinement/service.py` | `QueryRefinementService` — phase orchestration |
| `query_refinement/refinement_config.py` | `RefinementConfig` flags |
| `query_refinement/rule_based.py` | Phase 1 (spell, synonyms, rewrite) — **on by default** |
| `query_refinement/wordnet_expander.py` | Phase 2 (optional) |
| `query_refinement/embedding_expander.py` | Phase 4 (optional) |
| `query_refinement/prf_expander.py` | Phase 3 PRF expansion (optional) |
| `pipeline/prf_orchestration.py` | **PRF retrieval owner** (two-pass search when PRF enabled) |

**Factory:** `create_query_refiner(RefinementConfig)` in `query_refinement/query_refiner.py`.

---

### 3.5 Ranking service

| Module | Role |
|--------|------|
| `ranking/score_ranker.py` | Descending score sort; deterministic tie-break |
| `ranking/ranking_service.py` | DI façade over rankers |
| `ranking/fusion_ranker.py` | **Deprecated shim** → delegates to `hybrid_retriever` |

Fusion for hybrid parallel mode is **not** in `ranking/` — see `retrieval/hybrid_retriever.py`.

---

### 3.6 Evaluation service

| Module | Role |
|--------|------|
| `evaluation/evaluation_service.py` | `EvaluationService.evaluate()` |
| `evaluation/precision.py`, `recall.py`, `map.py`, `ndcg.py` | Metric implementations |
| `evaluation/report.py` | `EvaluationReport`, `RuntimeEvaluationArtifact` (disk export) |

**Metrics:** `precision_at_k`, `recall_at_k`, `map_at_k`, `ndcg_at_k`.

---

### 3.7 Dataset loader

| Module | Role |
|--------|------|
| `dataset/loader.py` | Sole data access: `load_documents`, `load_queries`, `load_qrels` |

---

## 4. Orchestration ownership

### 4.1 Runtime-owned (`runtime/`)

**Canonical production path** for `stub`, `integrated`, and `evaluation` modes.

```
main.py
  └── EngineRuntime.run()
        ├── validate_all_contracts()          [stub only]
        ├── load_documents / queries / qrels  [integrated/evaluation]
        ├── create_preprocessing_manager()
        ├── build_retriever()               [cache-aware factory]
        ├── SearchEngine
        ├── refinement_config_for_runtime()  [maps RuntimeConfig.enable_prf]
        ├── create_query_refiner()
        ├── resolve_prf_runtime_state()    [explicit active / skipped / off]
        ├── per-query: execute_query_search()
        │     └── orchestrate_prf_search()  [only when pipeline_active + context]
        ├── RankingService(ScoreRanker)
        └── EvaluationService
              └── RuntimeEvaluationArtifact.save()  [evaluation mode only]
```

| File | Responsibility |
|------|----------------|
| `runtime/engine_runtime.py` | `EngineRuntime`, `build_retriever`, `execute_query_search` |
| `runtime/runtime_mode.py` | `RuntimeConfig` (`enable_prf` default **False**), mode defaults |
| `runtime/prf_mode.py` | PRF toggle resolution, model support, context build, status metadata |
| `runtime/interactive_search.py` | Single-query path for UI (reuses runtime factory) |

**PRF mode:** opt-in via `RuntimeConfig.enable_prf` or CLI `--enable-prf`. When enabled, only lexical models in `prf_enabled_models` (default `tfidf`, `bm25`) activate `pipeline/prf_orchestration.py`. Unsupported models log an explicit skip message — never silent activation.

`pipeline/search_pipeline.py` is used **only in stub mode** (`create_default_pipeline()`). Integrated/evaluation bypass it and use `EngineRuntime._run_real_pipeline()` directly.

---

### 4.2 Benchmark-owned (`benchmark/`)

**Not** invoked by default `main.py` run. Activated via `--benchmark` or `python -m benchmark`.

```
BenchmarkRunner
  ├── load corpus (shared slice)
  ├── for each model × condition (baseline | enhanced):
  │     ├── build_retriever()
  │     ├── query loop + RankingService
  │     └── EvaluationService
  └── ComparisonTable.save() → results/metrics/
```

| File | Responsibility |
|------|----------------|
| `benchmark/runner.py` | `BenchmarkRunner`, `run_benchmark` |
| `benchmark/comparison.py` | Table + MD/CSV/JSON export |
| `benchmark/enhancements.py` | Enhanced condition providers (RAG stub → no-op) |
| `benchmark/config.py` | `BenchmarkConfig` (`enable_prf` default **False**) |

---

### 4.3 Ablation-owned (`benchmark/ablation_*`)

Activated via `--ablation`. Studies **five refinement stages** across all models.

| File | Responsibility |
|------|----------------|
| `benchmark/ablation_runner.py` | `AblationRunner`, `run_ablation_study` |
| `benchmark/ablation_pipeline.py` | Per-query execution per condition |
| `benchmark/ablation_config.py` | Condition → `RefinementConfig` mapping |
| `benchmark/ablation_report.py` | Deltas, findings, artifact export |

---

### 4.4 Analysis-owned (`analysis/`)

Activated via `--error-analysis`. Per-query diagnostics over ablation conditions.

| File | Responsibility |
|------|----------------|
| `analysis/runner.py` | `ErrorAnalysisRunner`, `run_error_analysis` |
| `analysis/error_analysis.py` | Per-query metrics, deltas, failure reasons |
| `analysis/query_taxonomy.py` | Query classification |
| `analysis/failure_clusters.py` | Failure grouping |
| `analysis/diagnostics_report.py` | MD/CSV/JSON export |

---

### 4.5 UI-owned (`ui/`)

**Standalone** — not started by `main.py`. Uses runtime layer for real retrieval.

```
ui/api.py  →  ui/services.IRWebService
                  ├── build_indexed_session()  → runtime.build_retriever()
                  └── run_interactive_search() → runtime.interactive_search
```

| File | Responsibility |
|------|----------------|
| `ui/api.py` | FastAPI routes |
| `ui/services.py` | Session state, index build, search |
| `ui/static/` | Dashboard (HTML/JS/CSS) |
| `ui/app.py` | Legacy Streamlit entry |

---

## 5. Architecture diagrams

### 5.1 Layered SOA (static)

```mermaid
flowchart TB
  subgraph entry [Entry Points]
    MAIN[main.py]
    UI[ui/]
    BENCH[benchmark/]
    ANAL[analysis/]
  end

  subgraph runtime_layer [Runtime Layer — production owner]
    ER[EngineRuntime]
    BR[build_retriever]
    IS[interactive_search]
  end

  subgraph services [SOA Services]
    DS[dataset/loader]
    PP[preprocessing/]
    SE[search_engine/]
    RT[retrieval/ + indexing/]
    QR[query_refinement/]
    PRF[pipeline/prf_orchestration]
    RK[ranking/]
    EV[evaluation/]
  end

  MAIN --> ER
  UI --> IS
  BENCH --> BR
  ANAL --> BR

  ER --> DS
  ER --> PP
  ER --> BR
  ER --> SE
  ER --> QR
  ER --> PRF
  ER --> RK
  ER --> EV

  BR --> RT
  SE --> RT
  IS --> BR
  IS --> QR
```

### 5.2 Integrated / evaluation query path

```mermaid
sequenceDiagram
  participant RT as EngineRuntime
  participant DS as dataset.loader
  participant PP as PreprocessingManager
  participant BR as build_retriever
  participant SE as SearchEngine
  participant QR as QueryRefiner
  participant PRF as prf_orchestration
  participant RK as RankingService
  participant EV as EvaluationService

  RT->>DS: load_documents, queries, qrels
  RT->>PP: create_preprocessing_manager
  RT->>BR: build (try cache → else fit)
  RT->>SE: register retriever
  loop each query
    alt PRF enabled
      RT->>PRF: orchestrate_prf_search
      PRF->>SE: search (pass 1 / 2)
    else standard
      RT->>QR: refine
      RT->>SE: search
    end
    RT->>RK: rank
  end
  RT->>EV: evaluate(run_results, qrels)
```

### 5.3 Hybrid parallel fusion (retrieval-owned)

```mermaid
flowchart LR
  Q[query] --> BM25[BM25Retriever]
  Q --> EMB[EmbeddingRetriever]
  BM25 --> FUSE[fuse_rrf / fuse_weighted]
  EMB --> FUSE
  FUSE --> OUT[SearchResult list model=hybrid]
```

---

## 6. Configuration & persistence

| Concern | Config keys / paths |
|---------|---------------------|
| Dataset default | `config.DATASET_NAME` |
| Model names | `config.MODEL_NAMES` |
| BM25 params | `config.BM25_PARAMS` |
| Hybrid params | `config.HYBRID_PARAMS` |
| Query refinement | `config.QUERY_REFINEMENT` |
| RAG | `config.RAG`, `RuntimeConfig.enable_rag` |
| TF-IDF index cache | `config.TFIDF_MODEL_DIR` |
| BM25 index cache | `config.BM25_MODEL_DIR` |
| Embedding cache | `config.EMBEDDINGS_MODEL_DIR` |
| Evaluation artifacts | `config.METRICS_DIR` |
| Cache versioning | `config.INDEX_CACHE_VERSION` |

Runtime flags: `RuntimeConfig.use_index_cache`, `invalidate_index_cache`.

---

## 7. RAG service (optional enhancement)

RAG does **not** replace `SearchEngine`. It retrieves through the existing router, then generates an answer via an LLM provider.

RAG supports **chunk-level** retrieval (default) via a dedicated vector index, or **document-level** fallback through `SearchEngine`.

```mermaid
flowchart TB
  U[User question] --> RS[RAGService]
  RS --> MODE{retrieval_mode}
  MODE -->|chunk| CR[ChunkRetriever]
  CR --> VS[Vector Store]
  MODE -->|document| SE[SearchEngine]
  SE --> R[TF-IDF / BM25 / Embedding / Hybrid]
  VS --> TOP[Top-K chunks]
  R --> TOPD[Top-K documents]
  TOP --> CB[ContextBuilder]
  TOPD --> CB
  CB --> PB[PromptBuilder]
  PB --> LLM[LLMProvider Ollama or Mock]
  LLM --> ANS[Answer + citations]
```

| Module | Role |
|--------|------|
| `rag/chunking.py` | Indexing-time chunk split + overlap |
| `rag/chunk_embedder.py` | Sentence-transformer encoding per chunk |
| `rag/vector_store.py` | Chunk vector store (numpy / optional FAISS) |
| `rag/chunk_retriever.py` | Semantic search over indexed chunks |
| `indexing/rag_chunk_cache.py` | Persist / warm-load chunk indexes |
| `rag/rag_service.py` | Orchestrates retrieve → context → generate |
| `rag/llm_provider.py` | `OllamaProvider`, `MockLLMProvider` |
| `rag/context_builder.py` | Bounded context + snippets |
| `rag/prompt_builder.py` | Grounded prompt template |
| `rag/models.py` | `RAGResponse`, `ChatSession`, `RAGConfig` |
| `runtime/rag_runtime.py` | UI/runtime bridge; optional `execute_query_search` for enhanced retrieval |
| `ui/static/chat.html` | Dedicated RAG chat interface |
| `benchmark/rag_evaluation.py` | Baseline vs RAG metrics + coverage |

**Modes (independent):**

1. **Standard Search** (`/`) — basic retrieval
2. **Enhanced Search** (`/`) — query refinement pipeline
3. **RAG Chat** (`/rag`) — retrieve + generate answer with citations

---

## 8. What is intentionally NOT built

| Component | Evidence |
|-----------|----------|
| RAG as a retriever model | RAG composes `SearchEngine` + LLM; not in `MODEL_NAMES` |
| Separate embedding index layer | Document vectors in `EmbeddingRetriever`; chunk vectors in `rag/vector_store` |
| `FusionRanker` as fusion owner | Deprecated; real logic in `hybrid_retriever.py` |
| UI in `main.py` | UI is a separate process (`python -m ui`) |
| Complex agent / tool loops | RAG uses lightweight `ChatSession` memory only |

---

## 9. Contract validation

`utils/contract_validation.py` — run automatically in stub mode. Covers retriever signature, SearchEngine wiring, ranking immutability, evaluation math, query refinement, fusion architecture, index cache roundtrip, UI/runtime wiring smoke checks.

---

## 10. Document maintenance

When code changes, update this file and [`PROJECT_BUILD_STATUS.md`](PROJECT_BUILD_STATUS.md) together. [`PROJECT_STATUS_REPORT.md`](PROJECT_STATUS_REPORT.md) is the Arabic team-facing report — its status tables must stay aligned with this document.
