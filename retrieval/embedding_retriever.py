"""Embedding-based retriever stub."""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import BaseRetriever
from utils.schemas import SearchResult


class EmbeddingRetriever(BaseRetriever):
    """Stub embedding retriever. Implementation pending."""

    model_name = config.MODEL_NAMES["embedding"]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using dense embeddings and similarity."""
        raise NotImplementedError("Embedding retrieval is not implemented yet.")
