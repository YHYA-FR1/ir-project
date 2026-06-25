"""Tests for HybridRetriever."""

from __future__ import annotations

from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever, fuse_rrf, fuse_weighted
from utils.contract_validation import validate_retriever_contract
from utils.schemas import SearchResult


def _build_hybrid(mock_documents, fake_encoder, **kwargs) -> HybridRetriever:
    bm25 = BM25Retriever(mock_documents)
    embedding = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    return HybridRetriever(bm25, embedding, **kwargs)


def test_parallel_rrf_fusion(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder, fusion_strategy="rrf")
    results = hybrid.search("python programming", top_k=3, mode="parallel")

    assert results
    assert len(results) <= 3
    assert all(result.model == "hybrid" for result in results)
    assert len({result.doc_id for result in results}) == len(results)
    assert [result.rank for result in results] == list(range(1, len(results) + 1))


def test_parallel_weighted_fusion(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder, fusion_strategy="weighted")
    results = hybrid.search("football match", top_k=3, mode="parallel")

    assert results
    assert all(result.model == "hybrid" for result in results)


def test_serial_mode_limits_candidates(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    stage1_results = BM25Retriever(mock_documents).search("music guitar", top_k=6)
    candidate_ids = {result.doc_id for result in stage1_results}

    results = hybrid.search(
        "music guitar",
        top_k=2,
        mode="serial",
        stage1="bm25",
        stage2="embedding",
        candidate_k=6,
    )

    assert results
    assert all(result.doc_id in candidate_ids for result in results)
    assert all(result.model == "hybrid" for result in results)


def test_fuse_rrf_helper() -> None:
    bm25_results = [
        SearchResult(doc_id="a", score=3.0, rank=1, model="bm25"),
        SearchResult(doc_id="b", score=2.0, rank=2, model="bm25"),
    ]
    embedding_results = [
        SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
        SearchResult(doc_id="c", score=0.8, rank=2, model="embedding"),
    ]

    fused = fuse_rrf(
        {"bm25": bm25_results, "embedding": embedding_results},
        model_name="hybrid",
    )

    assert fused[0].doc_id == "b"
    assert fused[0].model == "hybrid"


def test_fuse_weighted_helper() -> None:
    bm25_results = [
        SearchResult(doc_id="a", score=10.0, rank=1, model="bm25"),
        SearchResult(doc_id="b", score=1.0, rank=2, model="bm25"),
    ]
    embedding_results = [
        SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
        SearchResult(doc_id="c", score=0.1, rank=2, model="embedding"),
    ]

    fused = fuse_weighted(
        {"bm25": bm25_results, "embedding": embedding_results},
        model_name="hybrid",
    )

    assert {result.doc_id for result in fused} == {"a", "b", "c"}
    assert all(result.model == "hybrid" for result in fused)


def test_fusion_ranker_shim_matches_canonical_helpers() -> None:
    bm25_results = [
        SearchResult(doc_id="a", score=3.0, rank=1, model="bm25"),
        SearchResult(doc_id="b", score=2.0, rank=2, model="bm25"),
    ]
    embedding_results = [
        SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
        SearchResult(doc_id="c", score=0.8, rank=2, model="embedding"),
    ]
    result_lists = {"bm25": bm25_results, "embedding": embedding_results}

    from ranking.fusion_ranker import FusionRanker

    assert FusionRanker(strategy="rrf").fuse_rrf(result_lists, model_name="hybrid") == fuse_rrf(
        result_lists,
        model_name="hybrid",
    )
    assert FusionRanker(strategy="weighted").fuse_weighted(
        result_lists,
        model_name="hybrid",
    ) == fuse_weighted(result_lists, model_name="hybrid")


def test_parallel_passes_contract_validation(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    validate_retriever_contract(hybrid)


def test_serial_passes_contract_validation(mock_documents, fake_encoder) -> None:
    hybrid = _build_hybrid(mock_documents, fake_encoder)
    validate_retriever_contract(
        _SerialModeWrapper(hybrid),
    )


class _SerialModeWrapper:
    """Adapter so contract validation exercises serial hybrid mode."""

    def __init__(self, hybrid: HybridRetriever) -> None:
        self._hybrid = hybrid
        self.model_name = hybrid.model_name

    def search(self, query_text: str, top_k: int = 10, **kwargs):
        return self._hybrid.search(
            query_text,
            top_k=top_k,
            mode="serial",
            stage1="bm25",
            stage2="embedding",
            **kwargs,
        )
