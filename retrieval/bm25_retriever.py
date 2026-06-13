"""BM25 retriever stub."""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import BaseRetriever
from utils.schemas import SearchResult


class BM25Retriever(BaseRetriever):
    """Stub BM25 retriever. Implementation pending."""

    model_name = config.MODEL_NAMES["bm25"]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using the BM25 ranking function."""
        raise NotImplementedError("BM25 retrieval is not implemented yet.")
