"""Hybrid retriever stub combining sparse and dense models."""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import BaseRetriever
from utils.schemas import SearchResult


class HybridRetriever(BaseRetriever):
    """Stub hybrid retriever. Implementation pending."""

    model_name = config.MODEL_NAMES["hybrid"]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search by combining BM25 and embedding scores."""
        raise NotImplementedError("Hybrid retrieval is not implemented yet.")
