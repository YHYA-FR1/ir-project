"""Central search engine router and retriever registry.

SearchEngine is a router/registry, not a retrieval algorithm.
It delegates all search work to registered Retriever implementations.
"""

from __future__ import annotations

from typing import Any

import config
from retrieval.base import Retriever
from utils.schemas import Query, SearchResult


class SearchEngineError(Exception):
    """Base exception for SearchEngine errors."""


class RetrieverNotFoundError(SearchEngineError, KeyError):
    """Raised when the requested model is not registered."""


class InvalidRetrieverError(SearchEngineError, TypeError):
    """Raised when a retriever name or object is invalid."""


class EmptyRegistryError(SearchEngineError):
    """Raised when search is called with no registered retrievers."""


class SearchEngine:
    """Framework-agnostic router that delegates search to registered retrievers.

    Receives retriever instances via dependency injection and routes
    search requests to the appropriate model. Query refinement can be
    inserted upstream without changing retriever contracts.
    """

    def __init__(
        self,
        retrievers: dict[str, Retriever] | None = None,
        default_model: str = config.MODEL_NAMES["tfidf"],
    ) -> None:
        self._retrievers: dict[str, Retriever] = {}
        self._default_model = default_model

        if retrievers:
            for name, retriever in retrievers.items():
                self.register(name, retriever)

    @property
    def available_models(self) -> list[str]:
        """Return names of registered retrieval models."""
        return list(self._retrievers.keys())

    def register(self, name: str, retriever: Retriever) -> None:
        """Register a retriever under the given model name."""
        if not name or not isinstance(name, str):
            raise InvalidRetrieverError(
                f"Retriever name must be a non-empty string, got {name!r}"
            )
        if not isinstance(retriever, Retriever):
            raise InvalidRetrieverError(
                f"Object {type(retriever).__name__!r} does not satisfy the "
                f"Retriever protocol"
            )
        self._retrievers[name] = retriever

    def unregister(self, name: str) -> None:
        """Remove a retriever from the registry."""
        if name not in self._retrievers:
            raise RetrieverNotFoundError(
                f"Cannot unregister unknown model '{name}'. "
                f"Available models: {', '.join(self.available_models) or 'none'}"
            )
        del self._retrievers[name]

    def is_registered(self, name: str) -> bool:
        """Return True if a retriever is registered under the given name."""
        return name in self._retrievers

    def get_retriever(self, model: str) -> Retriever:
        """Return the retriever registered for ``model``."""
        return self._get_retriever(model)

    def search(
        self,
        query: str | Query,
        model: str = config.MODEL_NAMES["tfidf"],
        top_k: int = config.DEFAULT_TOP_K,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Route a search request to the selected retriever."""
        if not self._retrievers:
            raise EmptyRegistryError(
                "Cannot search: no retrievers registered. "
                "Use register(name, retriever) to add retrievers."
            )

        query_text = query.text if isinstance(query, Query) else query
        retriever = self._get_retriever(model)
        return retriever.search(query_text, top_k=top_k, **kwargs)

    def _get_retriever(self, model: str) -> Retriever:
        """Resolve a retriever by model name."""
        if model not in self._retrievers:
            available = ", ".join(self._retrievers.keys()) or "none"
            raise RetrieverNotFoundError(
                f"Unknown model '{model}'. Available models: {available}"
            )
        return self._retrievers[model]


def create_search_engine(
    retrievers: dict[str, Retriever] | None = None,
) -> SearchEngine:
    """Create a SearchEngine and optionally register retrievers from outside.

    The engine never instantiates concrete retriever classes internally.
    Callers inject TF-IDF, BM25, embedding, and hybrid retrievers here.
    """
    return SearchEngine(retrievers=retrievers)
