"""Build refinement runtime contexts for interactive and batch execution."""

from __future__ import annotations

from typing import Any

from preprocessing.preprocessing_manager import PreprocessingManager
from query_refinement.embedding_adapter import build_embedding_expansion_context
from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.refinement_config import RefinementConfig
from query_refinement.runtime_context import RefinementRuntimeContext
from runtime.prf_mode import build_prf_context_for_model
from utils.schemas import Document


def resolve_embedding_encoder_retriever(
    retriever: Any | None,
    engine: Any | None = None,
) -> Any | None:
    """Pick an encoder for Phase 4 expansion (primary, hybrid leg, or registry)."""
    if retriever is not None and hasattr(retriever, "_encode"):
        return retriever

    if retriever is not None:
        hybrid_emb = getattr(retriever, "_embedding_retriever", None)
        if hybrid_emb is not None and hasattr(hybrid_emb, "_encode"):
            return hybrid_emb

    if engine is not None:
        try:
            import config as app_config

            emb_name = app_config.MODEL_NAMES.get("embedding", "embedding")
            if hasattr(engine, "is_registered") and engine.is_registered(emb_name):
                candidate = engine.get_retriever(emb_name)
                if hasattr(candidate, "_encode"):
                    return candidate
        except Exception:
            return None

    return None


def build_embedding_context_for_corpus(
    documents: dict[str, Document],
    preprocessing: PreprocessingManager,
    *,
    retriever: Any | None = None,
    engine: Any | None = None,
) -> EmbeddingExpansionContext:
    """Build corpus vocabulary + encoder for Phase 4 semantic expansion."""
    from retrieval.embedding_retriever import EmbeddingRetriever

    encoder_retriever = resolve_embedding_encoder_retriever(retriever, engine=engine)
    if encoder_retriever is not None:
        encode = encoder_retriever._encode
    else:
        emb_retriever = EmbeddingRetriever(
            list(documents.values()),
            text_profile=preprocessing.embedding,
        )
        encode = emb_retriever._encode

    profile = preprocessing.embedding
    return build_embedding_expansion_context(
        documents=documents,
        encode=encode,
        prepare_query=profile.process_query,
        prepare_term=profile.process_document,
    )


def resolve_prf_retriever(retriever: Any) -> Any:
    """Use the lexical leg of hybrid retrievers for PRF IDF / feedback wiring."""
    bm25 = getattr(retriever, "_bm25_retriever", None)
    return bm25 if bm25 is not None else retriever


def build_refinement_runtime_context(
    *,
    refinement_config: RefinementConfig,
    model_name: str,
    retriever: Any,
    documents: dict[str, Document],
    preprocessing: PreprocessingManager,
    engine: Any | None = None,
) -> tuple[Any | None, Any | None]:
    """Return ``(runtime_context, prf_context)`` for ``execute_enhanced_query``."""
    embedding_context = None
    if refinement_config.embedding_expansion_enabled():
        try:
            embedding_context = build_embedding_context_for_corpus(
                documents,
                preprocessing,
                retriever=retriever,
                engine=engine,
            )
        except Exception:
            embedding_context = None

    prf_context = None
    if refinement_config.prf_expansion_enabled():
        prf_context = build_prf_context_for_model(
            model_name=model_name,
            retriever=resolve_prf_retriever(retriever),
            documents=documents,
            preprocessing=preprocessing,
        )

    if embedding_context is None and prf_context is None:
        return None, prf_context

    return (
        RefinementRuntimeContext(embedding=embedding_context, prf=prf_context),
        prf_context,
    )
