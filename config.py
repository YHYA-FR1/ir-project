"""Project-wide configuration and constants."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Dataset — sole supported corpus for this project
DATASET_NAME = "beir/webis-touche2020/v2"
DEFAULT_TOP_K = 10

# Superseded datasets — used only for one-time artifact purge via --purge-legacy-dataset.
LEGACY_DATASET_NAMES: tuple[str, ...] = ("beir/nq", "beir/scifact")

# ── Full-run profile (STEP 1 — configuration only; does not auto-run) ──
FULL = True

# beir/webis-touche2020/v2 test split — full evaluation scope when FULL is enabled
FULL_DOC_COUNT = 382_545
FULL_QUERY_LIMIT = 49
FULL_DOC_LIMIT: int | None = None  # None → entire corpus (FULL_DOC_COUNT)

# Official evaluation splits exposed by ir_datasets (single test split per BEIR corpus).
OFFICIAL_EVALUATION_SPLITS: dict[str, dict[str, str]] = {
    "beir/webis-touche2020/v2": {
        "split": "test",
        "query_source": "ir_datasets:beir/webis-touche2020/v2:queries_iter",
        "qrel_source": "ir_datasets:beir/webis-touche2020/v2:qrels_iter",
        "description": (
            "BEIR Touché 2020 v2 official test queries and qrels (argument retrieval). "
            "beir/webis-touche2020/v2 exposes one evaluation split; "
            "training/dev splits are not loaded."
        ),
    },
}

# Scaling checkpoints (infrastructure probe + extended validation)
SCALING_DOC_CHECKPOINTS: tuple[int, ...] = (
    1_000,
    10_000,
    50_000,
    100_000,
    250_000,
    FULL_DOC_COUNT,
)

# Medium-range pre-full test for STEP 3
MEDIUM_DOC_LIMIT = 100_000
MEDIUM_QUERY_LIMIT = FULL_QUERY_LIMIT

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"

# Model persistence paths
MODELS_DIR = PROJECT_ROOT / "models"
TFIDF_MODEL_DIR = MODELS_DIR / "tfidf"
BM25_MODEL_DIR = MODELS_DIR / "bm25"
EMBEDDINGS_MODEL_DIR = MODELS_DIR / "embeddings"
RAG_CHUNK_INDEX_DIR = MODELS_DIR / "rag_chunks"
MODELS_CACHE_DIR = MODELS_DIR / "cache"

# Evaluation artifact paths
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"

# Logs
LOGS_DIR = PROJECT_ROOT / "logs"

# Retrieval model names
MODEL_NAMES = {
    "tfidf": "tfidf",
    "bm25": "bm25",
    "embedding": "embedding",
    "hybrid": "hybrid",
}

# Model parameters (placeholders)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_ENCODE_BATCH_SIZE = int(os.environ.get("IR_EMBEDDING_ENCODE_BATCH_SIZE", "256"))

# PostgreSQL document store (optional — UI full-text preview by doc_id)
DOCUMENT_STORE_ENABLED = os.environ.get("IR_DOCUMENT_STORE_ENABLED", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
DOCUMENT_STORE_DATABASE_URL = os.environ.get(
    "IR_DOCUMENT_STORE_DATABASE_URL",
    "postgresql://localhost:5432/ir_project",
)
DOCUMENT_STORE_TABLE_NAME = os.environ.get("IR_DOCUMENT_STORE_TABLE_NAME", "ir_documents")
DOCUMENT_STORE_BATCH_SIZE = int(os.environ.get("IR_DOCUMENT_STORE_BATCH_SIZE", "500"))

# On-disk index cache (bump when serialized index formats or key schema change).
INDEX_CACHE_VERSION = 3
INDEX_ARTIFACT_FORMAT_VERSION = 1
INDEX_CACHE_COMPRESSLEVEL = int(os.environ.get("IR_INDEX_CACHE_COMPRESSLEVEL", "6"))

BM25_PARAMS = {
    "k1": 1.5,
    "b": 0.75,
}

# Hybrid retrieval defaults (CLI runtime + docs reference)
HYBRID_PARAMS = {
    "mode": "parallel",
    "fusion_strategy": "rrf",
    "candidate_factor": 3,
    "rrf_k": 60,
}

# Advanced query refinement toggles (overridable per RuntimeConfig / UI enhanced mode)
ENABLE_WORDNET_EXPANSION = True
ENABLE_EMBEDDING_EXPANSION = True
ENABLE_PRF = True

# Query refinement: Phase 1 (static) + Phase 2 (WordNet) + Phase 4 (embedding) + Phase 3 (PRF)
QUERY_REFINEMENT = {
    "enable_spell_correction": True,
    "enable_synonym_expansion": False,
    "enable_wordnet_expansion": ENABLE_WORDNET_EXPANSION,
    "enable_embedding_expansion": ENABLE_EMBEDDING_EXPANSION,
    "enable_prf": ENABLE_PRF,
    "synonym_source": "wordnet",
    "enable_rewriting": False,
    "max_expansions": 2,
    "max_expansions_per_token": 1,
    "lowercase": True,
    "prf_top_k": 10,
    "prf_expansion_size": 5,
    "prf_alpha": 0.7,
    "prf_beta": 0.3,
    "prf_min_term_frequency": 2,
    "prf_min_idf": 1.0,
    "prf_max_query_growth_ratio": 1.5,
    "prf_enabled_models": ("tfidf", "bm25", "hybrid"),
    "prf_fallback_to_original": True,
    "prf_rerun_search": False,
    "prf_reject_without_improvement": False,
    "embedding_expansion_size": 3,
    "embedding_neighbor_pool": 20,
    "embedding_max_query_growth_ratio": 1.5,
    "embedding_min_relative_similarity": 0.7,
    "embedding_fallback_to_original": True,
}

# RAG (Retrieval-Augmented Generation) — optional layer on top of SearchEngine
ENABLE_RAG = False
RAG_PROVIDER = "ollama"
RAG_MODEL = "llama3.2:1b"
RAG_TOP_K = 5
RAG_MAX_CONTEXT_CHUNKS = 3
RAG_MAX_CONTEXT_LENGTH = 2000
RAG_CHUNK_SIZE = 600
RAG_CHUNK_OVERLAP = 64
RAG_MAX_TOKENS = 256
RAG_RETRIEVAL_MODE = "chunk"  # "chunk" (vector store) | "document" (SearchEngine)
RAG_VECTOR_STORE = "numpy"  # "numpy" | "faiss" (optional faiss-cpu)
RAG_CHUNK_EMBEDDING_MODEL = EMBEDDING_MODEL_NAME

RAG = {
    "enabled": ENABLE_RAG,
    "provider": RAG_PROVIDER,
    "model": RAG_MODEL,
    "top_k": RAG_TOP_K,
    "max_context_chunks": RAG_MAX_CONTEXT_CHUNKS,
    "max_context_length": RAG_MAX_CONTEXT_LENGTH,
    "chunk_size": RAG_CHUNK_SIZE,
    "chunk_overlap": RAG_CHUNK_OVERLAP,
    "max_tokens": RAG_MAX_TOKENS,
    "retrieval_mode": RAG_RETRIEVAL_MODE,
    "vector_store": RAG_VECTOR_STORE,
    "chunk_embedding_model": RAG_CHUNK_EMBEDDING_MODEL,
    "chunk_index_dir": str(RAG_CHUNK_INDEX_DIR),
    "ollama_base_url": "http://localhost:11434",
    "include_conversation_history": True,
    "max_history_messages": 6,
    "default_use_mock_llm": False,
}
