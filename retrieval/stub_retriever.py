"""Pipeline stub retriever for end-to-end sanity checks."""

from __future__ import annotations

from typing import Any

from retrieval.base import BaseRetriever
from utils.schemas import SearchResult


class StubRetriever(BaseRetriever):
    """Returns placeholder ranked results without real retrieval logic."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[SearchResult]:
        """Return mock ranked results for pipeline verification."""
        return [
            SearchResult(
                doc_id=f"stub_doc_{index + 1}",
                score=float(top_k - index),
                rank=index + 1,
                model=self.model_name,
            )
            for index in range(min(top_k, 3))
        ]
