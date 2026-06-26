"""Unit tests for the RAG service layer."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag.context_builder import (
    build_context_block,
    build_snippet,
    build_sources,
    chunk_document_text,
    context_contains_document_text,
)
from rag.llm_provider import MockLLMProvider, create_llm_provider
from rag.models import ChatSession, RAGConfig
from rag.prompt_builder import build_rag_prompt
from rag.rag_service import RAGService
from search_engine.search_service import SearchEngine
from utils.schemas import Document, SearchResult


@pytest.fixture
def rag_documents() -> dict[str, Document]:
    return {
        "d1": Document(doc_id="d1", title="Python", text="Python is a programming language."),
        "d2": Document(doc_id="d2", title="Java", text="Java is used for enterprise software."),
    }


@pytest.fixture
def mock_search_results() -> list[SearchResult]:
    return [
        SearchResult(doc_id="d1", score=1.2, rank=1, model="tfidf"),
        SearchResult(doc_id="d2", score=0.8, rank=2, model="tfidf"),
    ]


def test_mock_provider_generates_answer() -> None:
    provider = MockLLMProvider()
    prompt = build_rag_prompt("What is Python?", "Context:\n[1] Python is a language.")
    answer = provider.generate_answer(prompt)
    assert "answer" in answer.lower() or "python" in answer.lower()


def test_create_llm_provider_mock() -> None:
    provider = create_llm_provider("mock")
    assert provider.provider_name == "mock"
    assert provider.is_available()


def test_context_builder_limits_chunks(rag_documents, mock_search_results) -> None:
    config = RAGConfig(max_context_chunks=1, max_context_length=500)
    block, sources = build_context_block(mock_search_results, rag_documents, config=config)
    assert "[1]" in block
    assert "Python is a programming language" in block
    assert len(sources) >= 1


def test_chunk_document_text_splits_long_passages() -> None:
    long_text = "Word. " * 300
    chunks = chunk_document_text(long_text, max_chars=120)
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_context_block_uses_document_text_not_ids_only(rag_documents) -> None:
    results = [
        SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf"),
    ]
    config = RAGConfig(max_context_chunks=3, max_context_length=4000, chunk_size=200)
    block, _ = build_context_block(results, rag_documents, config=config)

    assert "Doc d1" in block  # citation uses human-readable doc label
    assert context_contains_document_text(block, rag_documents["d1"])
    assert "programming language" in block
    assert "doc_id=" not in block
    # Must not be IDs alone
    assert len(block) > 80


def test_rag_prompt_receives_chunked_context(rag_documents) -> None:
    results = [SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf")]
    block, _ = build_context_block(
        results,
        rag_documents,
        config=RAGConfig(max_context_chunks=2, chunk_size=100),
    )
    prompt = build_rag_prompt("What is Python?", block)
    assert "Context:" in prompt
    assert "Python is a programming language" in prompt


def test_build_sources_and_snippet(rag_documents, mock_search_results) -> None:
    sources = build_sources(mock_search_results, rag_documents)
    assert len(sources) == 2
    assert "Python" in build_snippet(rag_documents["d1"])


def test_rag_service_retrieve_uses_search_fn(mock_search_results) -> None:
    service = RAGService(
        model="tfidf",
        documents={},
        search_fn=lambda q, k: mock_search_results,
        llm_provider=MockLLMProvider(),
        config=RAGConfig(retrieval_mode="document"),
    )
    results = service.retrieve("python", top_k=2)
    assert len(results) == 2


def test_rag_service_answer_returns_sources(
    rag_documents,
    mock_search_results,
) -> None:
    service = RAGService(
        model="tfidf",
        documents=rag_documents,
        search_fn=lambda q, k: mock_search_results,
        llm_provider=MockLLMProvider(),
        config=RAGConfig(top_k=2, max_context_chunks=2, retrieval_mode="document"),
    )
    response = service.answer("Tell me about Python")
    assert response.answer
    assert response.sources
    assert response.sources[0].doc_id == "d1"


def test_rag_service_uses_search_engine(rag_documents, mock_search_results) -> None:
    engine = MagicMock(spec=SearchEngine)
    engine.search.return_value = mock_search_results
    service = RAGService(
        engine=engine,
        model="tfidf",
        documents=rag_documents,
        llm_provider=MockLLMProvider(),
        config=RAGConfig(retrieval_mode="document"),
    )
    service.retrieve("python", top_k=2)
    engine.search.assert_called_once_with("python", model="tfidf", top_k=2)


def test_rag_service_empty_query() -> None:
    service = RAGService(
        model="tfidf",
        documents={},
        search_fn=lambda q, k: [],
        llm_provider=MockLLMProvider(),
        config=RAGConfig(retrieval_mode="document"),
    )
    response = service.answer("   ")
    assert "empty" in response.metadata.get("status", "")
