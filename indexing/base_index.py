"""Base index interface for all indexing services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from utils.schemas import Document, Tokens


class BaseIndexer(ABC):
    """Abstract base class that all indexers must implement."""

    @abstractmethod
    def build(self, documents: list[Document], tokenized_docs: list[Tokens]) -> None:
        """Build the index from documents and their tokenized representations."""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the index to disk."""
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load a previously saved index from disk."""
        raise NotImplementedError
