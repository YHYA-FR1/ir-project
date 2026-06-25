"""Frozen hybrid fusion contract tests."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_contract import (
    CANONICAL_FUSION_FUNCTIONS,
    DEFAULT_FUSION_STRATEGY,
    FUSION_OWNER_MODULE,
    SERIAL_MODE_USES_SCORE_FUSION,
    SUPPORTED_FUSION_STRATEGIES,
    SUPPORTED_HYBRID_MODES,
    assert_canonical_fusion_owner,
    assert_hybrid_retriever_routes_fusion,
    run_hybrid_fusion_contract_checks,
    verify_not_raw_score_average,
    verify_rrf_is_rank_based,
    verify_weighted_normalizes_per_list,
)
from retrieval.hybrid_retriever import HybridRetriever, fuse_rrf, fuse_weighted
from utils.schemas import SearchResult


def _build_hybrid(mock_documents, fake_encoder, **kwargs) -> HybridRetriever:
    bm25 = BM25Retriever(mock_documents)
    embedding = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    return HybridRetriever(bm25, embedding, **kwargs)


def test_frozen_contract_constants() -> None:
    assert FUSION_OWNER_MODULE == "retrieval.hybrid_retriever"
    assert CANONICAL_FUSION_FUNCTIONS == ("fuse_rrf", "fuse_weighted")
    assert SUPPORTED_HYBRID_MODES == ("parallel", "serial")
    assert SUPPORTED_FUSION_STRATEGIES == ("rrf", "weighted")
    assert DEFAULT_FUSION_STRATEGY == "rrf"
    assert SERIAL_MODE_USES_SCORE_FUSION is False


def test_assert_canonical_fusion_owner() -> None:
    assert_canonical_fusion_owner()
    assert_hybrid_retriever_routes_fusion()


def test_all_contract_smoke_checks_pass() -> None:
    results = run_hybrid_fusion_contract_checks()
    assert all(ok for _, ok, _ in results), results


def test_hybrid_search_is_deterministic(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder, fusion_strategy="rrf")
    query = "python programming language"
    first = hybrid.search(query, top_k=5, mode="parallel")
    second = hybrid.search(query, top_k=5, mode="parallel")
    assert [(r.doc_id, r.rank, r.score) for r in first] == [
        (r.doc_id, r.rank, r.score) for r in second
    ]


def test_fusion_helpers_are_deterministic() -> None:
    result_lists = {
        "bm25": [
            SearchResult(doc_id="a", score=3.0, rank=1, model="bm25"),
            SearchResult(doc_id="b", score=2.0, rank=2, model="bm25"),
        ],
        "embedding": [
            SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
            SearchResult(doc_id="c", score=0.8, rank=2, model="embedding"),
        ],
    }
    first = fuse_rrf(result_lists, model_name="hybrid")
    second = fuse_rrf(result_lists, model_name="hybrid")
    assert first == second

    weighted_first = fuse_weighted(result_lists, model_name="hybrid")
    weighted_second = fuse_weighted(result_lists, model_name="hybrid")
    assert weighted_first == weighted_second


def test_rrf_ignores_raw_score_scale() -> None:
    result_lists = {
        "bm25": [
            SearchResult(doc_id="a", score=1000.0, rank=1, model="bm25"),
            SearchResult(doc_id="b", score=10.0, rank=2, model="bm25"),
        ],
        "embedding": [
            SearchResult(doc_id="b", score=0.99, rank=1, model="embedding"),
            SearchResult(doc_id="c", score=0.01, rank=2, model="embedding"),
        ],
    }
    assert verify_rrf_is_rank_based(result_lists)


def test_weighted_fusion_normalizes_before_combining() -> None:
    result_lists = {
        "bm25": [
            SearchResult(doc_id="a", score=100.0, rank=1, model="bm25"),
            SearchResult(doc_id="b", score=1.0, rank=2, model="bm25"),
        ],
        "embedding": [
            SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
            SearchResult(doc_id="c", score=0.1, rank=2, model="embedding"),
        ],
    }
    assert verify_weighted_normalizes_per_list(result_lists)


def test_rrf_is_not_naive_score_average() -> None:
    result_lists = {
        "bm25": [SearchResult(doc_id="x", score=50.0, rank=1, model="bm25")],
        "embedding": [SearchResult(doc_id="x", score=0.2, rank=1, model="embedding")],
    }
    fused = fuse_rrf(result_lists, model_name="hybrid")[0]
    assert verify_not_raw_score_average(50.0, 0.2, fused.score)


def test_serial_mode_does_not_invoke_fuse(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder, mode="serial")
    with patch.object(
        HybridRetriever,
        "_fuse",
        side_effect=AssertionError("serial mode must not call _fuse"),
    ):
        results = hybrid.search("music guitar", top_k=2, mode="serial")
    assert results


def test_parallel_and_serial_are_distinct(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    query = "football championship match"
    parallel = hybrid.search(query, top_k=3, mode="parallel", fusion_strategy="rrf")
    serial = hybrid.search(query, top_k=3, mode="serial")
    assert parallel  # parallel path returns ranked hybrid results
    stage1_ids = {
        r.doc_id
        for r in BM25Retriever(mock_documents).search(
            query,
            top_k=3 * hybrid.candidate_factor,
        )
    }
    assert all(result.doc_id in stage1_ids for result in serial)


def test_hybrid_retriever_uses_canonical_fuse_rrf_by_default(
    mock_documents,
    fake_encoder,
) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    with patch(
        "retrieval.hybrid_retriever.fuse_rrf",
        wraps=fuse_rrf,
    ) as mock_rrf:
        hybrid.search("python", top_k=3, mode="parallel", fusion_strategy="rrf")
        mock_rrf.assert_called_once()


def test_invalid_fusion_strategy_rejected_at_search_time(
    mock_documents,
    fake_encoder,
) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    with pytest.raises(ValueError, match="Unknown fusion strategy"):
        hybrid.search("python", top_k=3, mode="parallel", fusion_strategy="average")
