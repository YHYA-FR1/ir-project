"""Runtime integration tests for RAG."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from rag.llm_provider import MockLLMProvider
from rag.models import ChatSession, RAGConfig
from runtime.interactive_search import RefinementOptions, build_indexed_session
from runtime.rag_runtime import build_rag_service_for_session, run_rag_chat
from runtime.runtime_mode import RuntimeConfig


def test_build_rag_service_for_session(mock_documents) -> None:
    cfg = RuntimeConfig(mode="integrated", model="bm25")
    session = build_indexed_session(cfg, mock_documents)
    service = build_rag_service_for_session(
        session,
        rag_config=RAGConfig(provider="mock", top_k=3, retrieval_mode="document"),
        llm_provider=MockLLMProvider(),
    )
    results = service.retrieve("python programming", top_k=3)
    assert results
    assert all(result.model == "bm25" for result in results)


def test_run_rag_chat_updates_session(mock_documents) -> None:
    cfg = RuntimeConfig(mode="integrated", model="tfidf", enable_rag=True)
    session = build_indexed_session(cfg, mock_documents)
    chat = ChatSession(retriever_model="tfidf")
    response = run_rag_chat(
        session,
        question="python programming language",
        chat_session=chat,
        rag_config=RAGConfig(provider="mock", top_k=3, retrieval_mode="document"),
        llm_provider=MockLLMProvider(),
    )
    assert response.answer
    assert len(chat.messages) == 2
    assert chat.messages[0].role == "user"
    assert chat.messages[1].role == "assistant"


def test_rag_config_from_runtime_fields() -> None:
    from runtime.rag_runtime import rag_config_from_runtime

    cfg = RuntimeConfig(
        mode="integrated",
        enable_rag=True,
        rag_provider="mock",
        rag_model="llama3.2:1b",
        rag_top_k=5,
        rag_max_context_chunks=3,
        rag_max_context_length=2000,
    )
    rag_cfg = rag_config_from_runtime(cfg)
    assert rag_cfg.enabled is True
    assert rag_cfg.top_k == 5
    assert rag_cfg.max_context_chunks == 3


def test_rag_works_with_non_primary_retriever(mock_documents) -> None:
    """Index built with tfidf should still allow RAG chat with bm25."""
    cfg = RuntimeConfig(mode="integrated", model="tfidf")
    session = build_indexed_session(cfg, mock_documents)
    assert "bm25" in session.engine.available_models

    chat = ChatSession(retriever_model="bm25")
    response = run_rag_chat(
        session,
        question="python programming language",
        chat_session=chat,
        rag_config=RAGConfig(provider="mock", top_k=3, retrieval_mode="document"),
        llm_provider=MockLLMProvider(),
    )
    assert response.answer
    assert all(result.model == "bm25" for result in response.retrieved_results)


def test_build_rag_service_chunk_mode(mock_documents) -> None:
    from indexing.rag_chunk_cache import build_rag_chunk_store
    from rag.chunk_embedder import create_chunk_encoder

    cfg = RuntimeConfig(mode="integrated", model="bm25")
    session = build_indexed_session(cfg, mock_documents)
    hash_encoder = create_chunk_encoder(use_hash_encoder=True)
    store, _ = build_rag_chunk_store(
        session.documents,
        dataset_name=cfg.dataset_name,
        encoder=hash_encoder,
        force_rebuild=True,
    )
    session.chunk_vector_store = store

    with patch(
        "rag.chunk_retriever.create_chunk_encoder",
        return_value=hash_encoder,
    ):
        service = build_rag_service_for_session(
            session,
            rag_config=RAGConfig(provider="mock", top_k=2, retrieval_mode="chunk"),
            llm_provider=MockLLMProvider(),
        )
        results = service.retrieve("python programming", top_k=2)
    assert results
    assert all(result.model == "rag_chunk" for result in results)


def test_enhanced_search_fn_path(mock_documents) -> None:
    cfg = RuntimeConfig(mode="integrated", model="bm25")
    session = build_indexed_session(cfg, mock_documents)
    chat = ChatSession(retriever_model="bm25")
    response = run_rag_chat(
        session,
        question="java enterprise",
        chat_session=chat,
        rag_config=RAGConfig(provider="mock", top_k=2, retrieval_mode="document"),
        llm_provider=MockLLMProvider(),
        search_mode="enhanced",
        refinement_options=RefinementOptions(spell_correction=True),
    )
    assert response.retrieved_count >= 0
