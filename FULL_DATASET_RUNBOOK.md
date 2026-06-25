# Full-dataset execution runbook

This runbook documents the canonical commands for BEIR/NQ full-corpus execution.
The official dataset is **never split**: corpus loading uses `ir_datasets` streaming
with optional `limit` caps only for controlled experiments.

## Prerequisites

- Python environment with project dependencies installed (`pip install -r requirements.txt`).
- BEIR/NQ available via `ir_datasets` (downloads on first use).
- For PostgreSQL document preview (UI full text by `doc_id`):

```bash
export IR_DOCUMENT_STORE_ENABLED=1
export IR_DOCUMENT_STORE_DATABASE_URL=postgresql://localhost:5432/ir_project
```

Optional tuning:

```bash
export IR_EMBEDDING_ENCODE_BATCH_SIZE=256   # embedding encode batch size
export IR_DOCUMENT_STORE_BATCH_SIZE=500       # Postgres upsert batch size
export IR_INDEX_CACHE_COMPRESSLEVEL=6         # gzip level for lexical caches
```

## Dataset scope (official, no split)

| Item | Value |
|------|-------|
| Dataset | `beir/nq` |
| Documents | 2,681,468 (full corpus) |
| Queries | 3,452 (official test split) |
| Qrels | Full official table (always loaded for evaluation) |

Evaluation uses **official test qrels only** via `evaluation.integrity.run_official_evaluation`.
Synthetic/internal query IDs (`web_query`, `ui_query`, etc.) are rejected.

## 1. Smoke checks (fast validation)

```bash
python main.py --smoke
```

Runs evaluation-integrity and index-cache smoke checks. Document-store smoke runs
when `IR_DOCUMENT_STORE_ENABLED=1`.

Individual modules:

```bash
python -m evaluation.smoke
python -m indexing.smoke
python -m dataset.document_store.smoke   # requires Postgres
```

## 2. PostgreSQL document ingestion (full corpus)

Ingest the **entire official corpus** without splitting (batched streaming upsert):

```bash
# Via main entry point
python main.py --ingest-documents

# Or canonical module
python -m dataset.document_store.ingest
```

Smoke/debug cap (does not split — only limits how many docs are ingested):

```bash
python main.py --ingest-documents --ingest-limit 1000
```

Re-ingest when rows already exist:

```bash
python main.py --ingest-documents --ingest-force
```

## 3. Index build — cold start (build caches once)

Build indexes and persist to disk under `models/`. Skips query loop and evaluation:

```bash
python main.py --mode evaluation --model bm25 --doc-limit full --build-index-only
python main.py --mode evaluation --model tfidf --doc-limit full --build-index-only
python main.py --mode evaluation --model embedding --doc-limit full --build-index-only
```

Force rebuild (invalidate stale cache):

```bash
# Set invalidate_index_cache via RuntimeConfig programmatically, or delete cache dir under models/
```

Telemetry logs `cache_mode=cold` on first build.

## 4. Index build — warm start (reuse caches)

Same command **without** `--build-index-only` reuses valid on-disk caches:

```bash
python main.py --mode evaluation --model bm25 --doc-limit full --query-limit full
```

Warm start logs `cache_mode=warm` when metadata + artifact checksums match.

## 5. Controlled subset evaluation (fast iteration)

```bash
# Integrated mode defaults: 1,000 docs / 20 queries
python main.py --mode integrated --model bm25

# Medium-range pre-full test (100k docs, all 3,452 queries)
python main.py --mode evaluation --model bm25 --doc-limit 100000 --query-limit full
```

## 6. Full evaluation run

```bash
python main.py --mode evaluation --model bm25 --doc-limit full --query-limit full
python main.py --mode evaluation --model hybrid --doc-limit full --query-limit full
```

Artifacts (metrics JSON/CSV/MD) are saved to `results/metrics/` in evaluation mode.

Recommended workflow:

1. Cold start: `--build-index-only` for each model (or hybrid components).
2. Warm start: full evaluation run reuses caches.
3. Ingest documents to Postgres for UI full-text preview.
4. Launch UI: `python -m ui` → index subset or full corpus as needed.

## 7. Benchmark, ablation, error analysis

```bash
python main.py --benchmark --benchmark-doc-limit 1000 --benchmark-query-limit 50
python main.py --ablation --ablation-doc-limit 1000 --ablation-query-limit 50
python main.py --error-analysis --error-analysis-doc-limit 500 --error-analysis-query-limit 30
python -m benchmark --scaling   # infrastructure scaling probe
```

All benchmark/ablation paths use `run_official_evaluation` (official qrels only).

## 8. UI full-text preview

```bash
python -m ui
# Open http://127.0.0.1:8080
```

Top-k results resolve document text via in-memory index first, then PostgreSQL
`get_by_id(doc_id, dataset_name=...)`. Enable the document store before ingesting.

## Architecture guarantees

- **One runtime orchestrator**: `runtime/engine_runtime.py` (`EngineRuntime`).
- **One cache path**: `indexing/retriever_cache.py` + `indexing/index_cache.py`.
- **One document store**: `dataset/document_store/repository.py`.
- **One evaluation integrity gate**: `evaluation/integrity.py`.
- **No retrieval logic in UI**: `ui/services.py` delegates to `runtime/interactive_search.py`.

## Operational notes

- Full 2.68M-doc embedding encoding is batched (`IR_EMBEDDING_ENCODE_BATCH_SIZE`).
  First cold build is compute-heavy; warm start loads `vectors.npz` from disk.
- TF-IDF/BM25 full-corpus builds require sufficient RAM for sklearn/rank_bm25.
- A true full-corpus run requires provisioned Postgres (for UI preview), disk space
  for caches, and adequate compute. This runbook documents the path; execute on
  infrastructure sized for your hardware.
