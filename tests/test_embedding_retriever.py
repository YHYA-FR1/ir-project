"""Tests for EmbeddingRetriever."""

from __future__ import annotations

from retrieval.embedding_retriever import EmbeddingRetriever
from utils.contract_validation import validate_retriever_contract
from utils.schemas import SearchResult


def test_search_with_fake_encoder(mock_documents, fake_encoder) -> None:
    retriever = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    results = retriever.search("python software", top_k=3)

    assert isinstance(results, list)
    assert len(results) <= 3
    assert all(isinstance(item, SearchResult) for item in results)
    assert results[0].doc_id == "doc_python"


def test_ranks_and_scores_are_valid(mock_documents, fake_encoder) -> None:
    retriever = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    results = retriever.search("music concert", top_k=4)

    ranks = [result.rank for result in results]
    assert ranks == list(range(1, len(results) + 1))
    assert all(isinstance(result.score, float) for result in results)
    assert all(result.model == "embedding" for result in results)


def test_top_k_is_respected(mock_documents, fake_encoder) -> None:
    retriever = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    results = retriever.search("cooking recipes", top_k=2)

    assert len(results) == 2


def test_passes_contract_validation(mock_documents, fake_encoder) -> None:
    retriever = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    validate_retriever_contract(retriever)
