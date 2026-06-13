"""TF-IDF retriever stub."""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import BaseRetriever
from utils.schemas import SearchResult


class TfidfRetriever(BaseRetriever):
    """Stub TF-IDF retriever. Implementation pending."""

    model_name = config.MODEL_NAMES["tfidf"]

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Search using the TF-IDF vector space model."""
        raise NotImplementedError("TF-IDF retrieval is not implemented yet.")
