"""Benchmark-only adapters for ablation refinement contexts (no retrieval changes)."""



from __future__ import annotations



from dataclasses import replace

from typing import Any



from preprocessing.preprocessing_manager import PreprocessingManager

from query_refinement.embedding_adapter import build_embedding_expansion_context

from query_refinement.embedding_context import EmbeddingExpansionContext

from runtime.prf_mode import assess_prf_support, build_prf_context_for_model

from utils.schemas import Document



__all__ = [

    "assess_prf_support",

    "build_embedding_context_for_corpus",

    "build_prf_context_for_model",

    "merge_runtime_context",

    "prf_context_with_feedback",

]





def build_embedding_context_for_corpus(

    documents: dict[str, Document],

    preprocessing: PreprocessingManager,

) -> EmbeddingExpansionContext:

    """Build corpus vocabulary + encoder for Phase 4 (reuses embedding stack)."""

    from retrieval.embedding_retriever import EmbeddingRetriever



    emb_retriever = EmbeddingRetriever(

        list(documents.values()),

        text_profile=preprocessing.embedding,

    )

    profile = preprocessing.embedding

    return build_embedding_expansion_context(

        documents=documents,

        encode=emb_retriever._encode,

        prepare_query=profile.process_query,

        prepare_term=profile.process_document,

    )





def merge_runtime_context(

    *,

    embedding: EmbeddingExpansionContext | None,

    prf: Any | None,

) -> Any:

    """Build composite runtime context when any phase needs external data."""

    if embedding is None and prf is None:

        return None

    from query_refinement.runtime_context import RefinementRuntimeContext



    return RefinementRuntimeContext(embedding=embedding, prf=prf)





def prf_context_with_feedback(

    prf_context: Any,

    feedback_documents: list[Any],

) -> Any:

    """Return a copy of PRF context with pipeline-supplied feedback."""

    return replace(prf_context, feedback_documents=feedback_documents)

