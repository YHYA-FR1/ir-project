"""Project-wide configuration and constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Dataset
DATASET_NAME = "beir/nq"
DEFAULT_TOP_K = 10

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

# Level-2 query refinement (deterministic; optional WordNet synonyms)
QUERY_REFINEMENT = {
    "enable_spell_correction": True,
    "enable_synonym_expansion": False,
    "synonym_source": "static",
    "enable_rewriting": True,
    "max_expansions": 2,
    "lowercase": True,
}
