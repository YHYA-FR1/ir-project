"""TF-IDF inverted index stub."""

from __future__ import annotations

from pathlib import Path

from indexing.base_index import BaseIndexer
from utils.schemas import Document, Tokens


class TfidfIndex(BaseIndexer):
    """Stub TF-IDF index. Implementation pending."""

    def build(self, documents: list[Document], tokenized_docs: list[Tokens]) -> None:
        """Build the TF-IDF inverted index from documents."""
        raise NotImplementedError("TF-IDF indexing is not implemented yet.")

    def save(self, path: Path) -> None:
        """Persist the TF-IDF index to disk."""
        raise NotImplementedError("TF-IDF index save is not implemented yet.")

    def load(self, path: Path) -> None:
        """Load a previously saved TF-IDF index from disk."""
        raise NotImplementedError("TF-IDF index load is not implemented yet.")

    def get_document_vector(self, doc_id: str) -> list[float]:
        """Return the TF-IDF vector for a document."""
        raise NotImplementedError("TF-IDF document vectors are not implemented yet.")
