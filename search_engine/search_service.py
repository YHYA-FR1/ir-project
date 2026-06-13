"""Central search engine that orchestrates all retrievers."""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import BaseRetriever
from utils.schemas import Query, SearchResult


class SearchEngine:
    """Framework-agnostic orchestration layer for retrieval services.

    Receives retriever instances via dependency injection and routes
    search requests to the appropriate model. Query refinement can be
    inserted before delegation without changing retriever contracts.
    """

    def __init__(
        self,
        retrievers: dict[str, BaseRetriever],
        default_model: str = config.MODEL_NAMES["tfidf"],
    ) -> None:
        self._retrievers = retrievers
        self._default_model = default_model

    @property
    def available_models(self) -> list[str]:
        """Return names of registered retrieval models."""
        return list(self._retrievers.keys())

    def search(
        self,
        query: str | Query,
        model: str = config.MODEL_NAMES["tfidf"],
        top_k: int = config.DEFAULT_TOP_K,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Route a search request to the selected retriever."""
        query_text = query.text if isinstance(query, Query) else query
        retriever = self._get_retriever(model)
        return retriever.search(query_text, top_k=top_k, **kwargs)

    def _get_retriever(self, model: str) -> BaseRetriever:
        """Resolve a retriever by model name."""
        if model not in self._retrievers:
            available = ", ".join(self._retrievers.keys())
            raise ValueError(
                f"Unknown model '{model}'. Available models: {available}"
            )
        return self._retrievers[model]
