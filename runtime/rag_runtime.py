"""Runtime bridge between indexed sessions and the RAG service."""

from __future__ import annotations

from typing import Any

from indexing.rag_chunk_cache import build_rag_chunk_store
from query_refinement.query_refiner import create_query_refiner
from rag.chunk_retriever import ChunkRetriever
from rag.llm_provider import LLMProvider, create_llm_provider
from rag.models import ChatMessage, ChatSession, RAGConfig, RAGResponse
from rag.rag_service import RAGService, create_rag_service
from rag.vector_store import ChunkVectorStore
from runtime.interactive_search import IndexedSession, refinement_config_for_search
from runtime.interactive_search import RefinementOptions, SearchMode
from runtime.engine_runtime import execute_query_search
from runtime.prf_mode import apply_prf_support_to_config, resolve_prf_runtime_state
from runtime.refinement_context import build_refinement_runtime_context
from runtime.runtime_mode import RuntimeConfig
from utils.schemas import Query, SearchResult


def rag_config_from_runtime(cfg: RuntimeConfig) -> RAGConfig:
    """Map ``RuntimeConfig`` RAG fields onto ``RAGConfig``."""
    import config as project_config

    return RAGConfig(
        enabled=cfg.enable_rag,
        provider=cfg.rag_provider,
        model=cfg.rag_model,
        top_k=cfg.rag_top_k,
        max_context_chunks=cfg.rag_max_context_chunks,
        max_context_length=cfg.rag_max_context_length,
        chunk_size=project_config.RAG.get("chunk_size", 800),
        chunk_overlap=getattr(cfg, "rag_chunk_overlap", project_config.RAG_CHUNK_OVERLAP),
        max_tokens=project_config.RAG.get("max_tokens", 256),
        retrieval_mode=getattr(
            cfg,
            "rag_retrieval_mode",
            project_config.RAG_RETRIEVAL_MODE,
        ),
        ollama_base_url=cfg.rag_ollama_base_url,
    )


def build_rag_chunk_index_for_session(
    session: IndexedSession,
    *,
    force_rebuild: bool = False,
    use_hash_encoder: bool = False,
) -> dict[str, Any]:
    """Chunk, embed, and persist the corpus for chunk-level RAG retrieval."""
    store, telemetry = build_rag_chunk_store(
        session.documents,
        dataset_name=session.runtime_cfg.dataset_name,
        force_rebuild=force_rebuild,
        use_hash_encoder=use_hash_encoder,
    )
    session.chunk_vector_store = store
    return telemetry


def get_chunk_vector_store(session: IndexedSession) -> ChunkVectorStore | None:
    if session.chunk_vector_store is not None and session.chunk_vector_store.is_ready():
        return session.chunk_vector_store
    store, _ = build_rag_chunk_store(
        session.documents,
        dataset_name=session.runtime_cfg.dataset_name,
    )
    if store.is_ready():
        session.chunk_vector_store = store
        return store
    return None


def _resolve_chunk_retriever(session: IndexedSession) -> ChunkRetriever | None:
    store = get_chunk_vector_store(session)
    if store is None:
        return None
    return ChunkRetriever(store)


def build_rag_service_for_session(
    session: IndexedSession,
    *,
    runtime_cfg: RuntimeConfig | None = None,
    rag_config: RAGConfig | None = None,
    llm_provider: LLMProvider | None = None,
    retriever_model: str | None = None,
    search_mode: SearchMode = "basic",
    refinement_options: RefinementOptions | None = None,
) -> RAGService:
    """Create a ``RAGService`` bound to an indexed UI/runtime session."""
    model = retriever_model or session.runtime_cfg.model
    rag_cfg = rag_config or (
        rag_config_from_runtime(runtime_cfg)
        if runtime_cfg is not None
        else RAGConfig.from_project_config()
    )
    provider = llm_provider or create_llm_provider(
        rag_cfg.provider,
        model=rag_cfg.model,
        base_url=rag_cfg.ollama_base_url,
        max_tokens=rag_cfg.max_tokens,
    )

    chunk_retriever = None
    if rag_cfg.retrieval_mode == "chunk":
        chunk_retriever = _resolve_chunk_retriever(session)
        if chunk_retriever is None:
            raise RuntimeError(
                "RAG chunk index is not ready. Build the RAG chunk index first."
            )

    return create_rag_service(
        engine=session.engine,
        model=model,
        documents=session.doc_map,
        config=rag_cfg,
        llm_provider=provider,
        search_fn=_make_search_fn(
            session,
            model=model,
            search_mode=search_mode,
            refinement_options=refinement_options or RefinementOptions(),
        )
        if rag_cfg.retrieval_mode == "document"
        else None,
        chunk_retriever=chunk_retriever,
    )


def run_rag_chat(
    session: IndexedSession,
    *,
    question: str,
    chat_session: ChatSession,
    rag_config: RAGConfig,
    llm_provider: LLMProvider | None = None,
    search_mode: SearchMode = "basic",
    refinement_options: RefinementOptions | None = None,
    use_runtime_search: bool = True,
) -> RAGResponse:
    """Execute one RAG chat turn with optional conversational history."""
    model = chat_session.retriever_model or session.runtime_cfg.model
    provider = llm_provider or create_llm_provider(
        rag_config.provider,
        model=rag_config.model,
        base_url=rag_config.ollama_base_url,
        max_tokens=rag_config.max_tokens,
    )

    service = build_rag_service_for_session(
        session,
        rag_config=rag_config,
        llm_provider=provider,
        retriever_model=model,
        search_mode=search_mode if use_runtime_search else "basic",
        refinement_options=refinement_options,
    )

    history = chat_session.recent_messages(rag_config.max_history_messages)
    response = service.answer(
        question,
        top_k=rag_config.top_k,
        history=history,
    )
    chat_session.add_user_message(question)
    chat_session.add_assistant_message(
        response.answer,
        sources=response.sources,
        metadata={
            "model": model,
            "provider": response.provider,
            "retrieval_mode": rag_config.retrieval_mode,
        },
    )
    return response


def _make_search_fn(
    session: IndexedSession,
    *,
    model: str,
    search_mode: SearchMode,
    refinement_options: RefinementOptions,
) -> Any:
    """Return a search callable that reuses ``execute_query_search`` when enhanced."""

    def _search(query_text: str, top_k: int) -> list[SearchResult]:
        if search_mode == "basic":
            return session.engine.search(query_text, model=model, top_k=top_k)

        refinement_cfg = refinement_config_for_search(search_mode, refinement_options)
        refinement_cfg, prf_state = apply_prf_support_to_config(
            refinement_cfg,
            model,
            session.preprocessing,
        )
        refiner = create_query_refiner(refinement_cfg)

        runtime_context = None
        prf_context = None
        active_retriever = session.engine.get_retriever(model)
        if (
            refinement_cfg.embedding_expansion_enabled()
            or refinement_cfg.prf_expansion_enabled()
        ):
            runtime_context, prf_context = build_refinement_runtime_context(
                refinement_config=refinement_cfg,
                model_name=model,
                retriever=active_retriever,
                documents=session.doc_map,
                preprocessing=session.preprocessing,
                engine=session.engine,
            )

        return execute_query_search(
            Query(query_id="rag_query", text=query_text),
            model=model,
            top_k=top_k,
            engine=session.engine,
            query_refiner=refiner,
            ranker=session.ranker,
            retriever=active_retriever,
            prf_context=prf_context,
            prf_state=prf_state,
            runtime_context=runtime_context,
            preprocessing=session.preprocessing,
            documents=session.doc_map,
        )

    return _search
