"""Runtime mode definitions and configuration for the IR system.

RuntimeMode is the single source of truth for which components are active.
Each mode is mutually exclusive and controls all pipeline behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import config

RuntimeMode = Literal["stub", "integrated", "evaluation"]

def _evaluation_doc_limit() -> int | None:
    """Mode default for evaluation: FULL profile or conservative slice."""
    if config.FULL:
        return config.FULL_DOC_LIMIT
    return 5000


def _evaluation_query_limit() -> int | None:
    """Mode default for evaluation: FULL profile or conservative slice."""
    if config.FULL:
        return config.FULL_QUERY_LIMIT
    return 100


# Mode-specific defaults for data limits.
_DEFAULT_DOC_LIMITS: dict[str, int | None] = {
    "stub": None,        # no real corpus — stub data only
    "integrated": 1000,  # limited real corpus for fast iteration
    "evaluation": _evaluation_doc_limit(),
}
_DEFAULT_QUERY_LIMITS: dict[str, int | None] = {
    "stub": None,
    "integrated": 20,
    "evaluation": _evaluation_query_limit(),
}


@dataclass
class RuntimeConfig:
    """All knobs for a single runtime execution.

    Defaults are mode-appropriate: override only for experiments.
    """

    mode: RuntimeMode
    model: str = config.MODEL_NAMES["tfidf"]
    doc_limit: int | None = None    # None → use mode default
    query_limit: int | None = None  # None → use mode default
    top_k: int = config.DEFAULT_TOP_K
    dataset_name: str = config.DATASET_NAME
    verbose: bool = True
    hybrid_mode: str = config.HYBRID_PARAMS["mode"]
    hybrid_fusion: str = config.HYBRID_PARAMS["fusion_strategy"]
    hybrid_candidate_factor: int = config.HYBRID_PARAMS["candidate_factor"]
    hybrid_rrf_k: int = config.HYBRID_PARAMS["rrf_k"]
    bm25_k1: float = config.BM25_PARAMS["k1"]
    bm25_b: float = config.BM25_PARAMS["b"]
    output_dir: Path | None = None
    use_index_cache: bool = True
    invalidate_index_cache: bool = False
    # Advanced refinement (opt-in via RuntimeConfig or UI enhanced mode).
    enable_wordnet_expansion: bool = config.ENABLE_WORDNET_EXPANSION
    enable_embedding_expansion: bool = config.ENABLE_EMBEDDING_EXPANSION
    enable_prf: bool = config.ENABLE_PRF
    # RAG (optional answer generation layer — does not replace retrieval).
    enable_rag: bool = config.ENABLE_RAG
    rag_provider: str = config.RAG_PROVIDER
    rag_model: str = config.RAG_MODEL
    rag_top_k: int = config.RAG_TOP_K
    rag_max_context_chunks: int = config.RAG_MAX_CONTEXT_CHUNKS
    rag_max_context_length: int = config.RAG_MAX_CONTEXT_LENGTH
    rag_ollama_base_url: str = config.RAG.get("ollama_base_url", "http://localhost:11434")
    rag_retrieval_mode: str = config.RAG_RETRIEVAL_MODE
    rag_chunk_overlap: int = config.RAG_CHUNK_OVERLAP

    def effective_doc_limit(self) -> int | None:
        """Return the active document limit (user override, else mode default)."""
        if self.doc_limit is not None:
            return self.doc_limit
        return _DEFAULT_DOC_LIMITS.get(self.mode)

    def effective_query_limit(self) -> int | None:
        """Return the active query limit (user override, else mode default)."""
        if self.query_limit is not None:
            return self.query_limit
        return _DEFAULT_QUERY_LIMITS.get(self.mode)


def full_runtime_config(**overrides: object) -> RuntimeConfig:
    """Build an evaluation ``RuntimeConfig`` from the FULL profile in ``config.py``."""
    defaults: dict[str, object] = {
        "mode": "evaluation",
        "doc_limit": config.FULL_DOC_LIMIT,
        "query_limit": config.FULL_QUERY_LIMIT,
    }
    defaults.update(overrides)
    return RuntimeConfig(**defaults)  # type: ignore[arg-type]


def medium_runtime_config(**overrides: object) -> RuntimeConfig:
    """Build an evaluation config for the STEP 3 medium-range test."""
    defaults: dict[str, object] = {
        "mode": "evaluation",
        "doc_limit": config.MEDIUM_DOC_LIMIT,
        "query_limit": config.MEDIUM_QUERY_LIMIT,
    }
    defaults.update(overrides)
    return RuntimeConfig(**defaults)  # type: ignore[arg-type]
