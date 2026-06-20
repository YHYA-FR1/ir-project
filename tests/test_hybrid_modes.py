"""Tests for explicit hybrid mode selection and HybridConfig interface."""

from __future__ import annotations

import pytest

from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridConfig, HybridRetriever


def _build_retrievers(mock_documents, fake_encoder):
    bm25 = BM25Retriever(mock_documents)
    embedding = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    return bm25, embedding


def test_explicit_mode_parallel_routes_parallel(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    hybrid = HybridRetriever(bm25, embedding, mode="parallel")

    assert hybrid.mode == "parallel"
    results = hybrid.search("python programming", top_k=3)
    assert results
    assert all(result.model == "hybrid" for result in results)


def test_explicit_mode_serial_routes_serial(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    hybrid = HybridRetriever(bm25, embedding, mode="serial")

    assert hybrid.mode == "serial"
    results = hybrid.search("music guitar", top_k=2)
    assert results
    assert all(result.model == "hybrid" for result in results)


def test_default_mode_is_parallel_and_output_unchanged(
    mock_documents,
    fake_encoder,
) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)

    default_hybrid = HybridRetriever(bm25, embedding)
    explicit_parallel = HybridRetriever(bm25, embedding, mode="parallel")

    assert default_hybrid.mode == HybridRetriever.DEFAULT_MODE
    query = "football championship"
    top_k = 3

    default_results = default_hybrid.search(query, top_k=top_k)
    parallel_results = explicit_parallel.search(query, top_k=top_k)

    assert [(r.doc_id, r.rank, r.score) for r in default_results] == [
        (r.doc_id, r.rank, r.score) for r in parallel_results
    ]


def test_per_search_mode_override_still_works(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    hybrid = HybridRetriever(bm25, embedding, mode="parallel")

    parallel_results = hybrid.search("python programming", top_k=3, mode="parallel")
    serial_results = hybrid.search("python programming", top_k=3, mode="serial")

    assert parallel_results
    assert serial_results
    assert hybrid.mode == "parallel"


def test_invalid_mode_raises_at_construction(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    with pytest.raises(ValueError, match="Unknown hybrid mode"):
        HybridRetriever(bm25, embedding, mode="invalid")


def test_invalid_fusion_strategy_raises_at_construction(
    mock_documents,
    fake_encoder,
) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    with pytest.raises(ValueError, match="Unknown fusion strategy"):
        HybridRetriever(bm25, embedding, fusion_strategy="invalid")


def test_supported_modes_exposed() -> None:
    assert HybridRetriever.SUPPORTED_MODES == ("parallel", "serial")
    assert HybridRetriever.SUPPORTED_FUSION_STRATEGIES == ("rrf", "weighted")
    assert HybridRetriever.DEFAULT_MODE == "parallel"
    assert HybridRetriever.DEFAULT_FUSION_STRATEGY == "rrf"


def test_from_config_builds_equivalent_retriever(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)

    direct = HybridRetriever(
        bm25,
        embedding,
        mode="parallel",
        fusion_strategy="rrf",
        candidate_factor=3,
    )
    from_cfg = HybridRetriever.from_config(
        bm25,
        embedding,
        HybridConfig(mode="parallel", fusion_strategy="rrf", candidate_factor=3),
    )

    assert direct.mode == from_cfg.mode
    assert direct.fusion_strategy == from_cfg.fusion_strategy
    assert direct.candidate_factor == from_cfg.candidate_factor

    query = "cooking recipes"
    assert [
        (r.doc_id, r.rank, r.score) for r in direct.search(query, top_k=2)
    ] == [
        (r.doc_id, r.rank, r.score) for r in from_cfg.search(query, top_k=2)
    ]


def test_mode_property_readonly(mock_documents, fake_encoder) -> None:
    bm25, embedding = _build_retrievers(mock_documents, fake_encoder)
    hybrid = HybridRetriever(bm25, embedding, mode="serial")

    assert hybrid.mode == "serial"
    assert hybrid.fusion_strategy == "rrf"
    assert hybrid.candidate_factor == 3

    with pytest.raises(AttributeError):
        hybrid.mode = "parallel"  # type: ignore[misc]
