"""SearchEngine integration tests for Yahya retrievers."""

from __future__ import annotations

import config
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever
from search_engine.search_service import SearchEngine
from utils.schemas import SearchResult


def test_search_engine_routes_all_yahya_retrievers(mock_documents, fake_encoder) -> None:
    bm25 = BM25Retriever(mock_documents)
    embedding = EmbeddingRetriever(mock_documents, encoder=fake_encoder)
    hybrid = HybridRetriever(bm25, embedding)

    engine = SearchEngine(
        retrievers={
            config.MODEL_NAMES["bm25"]: bm25,
            config.MODEL_NAMES["embedding"]: embedding,
            config.MODEL_NAMES["hybrid"]: hybrid,
        }
    )

    bm25_results = engine.search("python language", model="bm25", top_k=2)
    embedding_results = engine.search("python language", model="embedding", top_k=2)
    hybrid_results = engine.search(
        "python language",
        model="hybrid",
        top_k=2,
        mode="parallel",
    )

    for results, expected_model in (
        (bm25_results, "bm25"),
        (embedding_results, "embedding"),
        (hybrid_results, "hybrid"),
    ):
        assert isinstance(results, list)
        assert len(results) <= 2
        assert all(isinstance(item, SearchResult) for item in results)
        assert all(item.model == expected_model for item in results)
        assert all(isinstance(item.score, float) for item in results)
