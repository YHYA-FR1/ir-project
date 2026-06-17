"""Tests for BM25Retriever."""

from __future__ import annotations

from retrieval.bm25_retriever import BM25Retriever
from utils.contract_validation import validate_retriever_contract
from utils.schemas import SearchResult


def test_search_returns_search_results(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    results = retriever.search("python programming", top_k=3)

    assert isinstance(results, list)
    assert len(results) <= 3
    assert all(isinstance(item, SearchResult) for item in results)


def test_ranks_are_contiguous_and_scores_are_float(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    results = retriever.search("java enterprise", top_k=4)

    ranks = [result.rank for result in results]
    assert ranks == list(range(1, len(results) + 1))
    assert all(isinstance(result.score, float) for result in results)
    assert all(result.model == "bm25" for result in results)


def test_unique_query_term_ranks_matching_document_first(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    results = retriever.search("football championship", top_k=3)

    assert results
    assert results[0].doc_id == "doc_football"


def test_empty_query_returns_empty_list(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    results = retriever.search("   ", top_k=5)

    assert results == []


def test_no_match_query_does_not_crash(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    results = retriever.search("zzzznonexistent", top_k=5)

    assert isinstance(results, list)
    assert len(results) <= 5


def test_passes_contract_validation(mock_documents) -> None:
    retriever = BM25Retriever(mock_documents)
    validate_retriever_contract(retriever)
