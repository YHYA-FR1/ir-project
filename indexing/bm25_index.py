"""BM25 index stub."""

from __future__ import annotations

from pathlib import Path

from indexing.base_index import BaseIndexer
from utils.schemas import Document, Tokens


class BM25Index(BaseIndexer):
    """Stub BM25 index. Implementation pending."""

    def build(self, documents: list[Document], tokenized_docs: list[Tokens]) -> None:
        """Build the BM25 index from documents."""
        raise NotImplementedError("BM25 indexing is not implemented yet.")

    def save(self, path: Path) -> None:
        """Persist the BM25 index to disk."""
        raise NotImplementedError("BM25 index save is not implemented yet.")

    def load(self, path: Path) -> None:
        """Load a previously saved BM25 index from disk."""
        raise NotImplementedError("BM25 index load is not implemented yet.")

    def get_scores(self, query_tokens: Tokens) -> dict[str, float]:
        """Return BM25 scores for all indexed documents."""
        raise NotImplementedError("BM25 scoring is not implemented yet.")
