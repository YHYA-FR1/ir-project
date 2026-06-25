"""BM25 index backed by rank_bm25.BM25Okapi."""

from __future__ import annotations

from pathlib import Path

from rank_bm25 import BM25Okapi

import config
from indexing.artifact_io import (
    artifact_exists,
    load_compressed_pickle,
    save_compressed_pickle,
)
from indexing.base_index import BaseIndexer
from utils.schemas import Document, Tokens

BM25_ARTIFACT_STEM = "bm25_index"


class BM25Index(BaseIndexer):
    """BM25 index that scores tokenized documents against tokenized queries."""

    def __init__(
        self,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self._k1 = k1 if k1 is not None else config.BM25_PARAMS["k1"]
        self._b = b if b is not None else config.BM25_PARAMS["b"]
        self._doc_ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    @property
    def doc_ids(self) -> list[str]:
        """Return indexed document identifiers in corpus order."""
        return list(self._doc_ids)

    def build(self, documents: list[Document], tokenized_docs: list[Tokens]) -> None:
        """Build the BM25 index from documents and their tokenized representations."""
        if len(documents) != len(tokenized_docs):
            raise ValueError(
                "documents and tokenized_docs must have the same length: "
                f"{len(documents)} != {len(tokenized_docs)}"
            )
        if not documents:
            self._doc_ids = []
            self._bm25 = None
            return

        self._doc_ids = [doc.doc_id for doc in documents]
        self._bm25 = BM25Okapi(tokenized_docs, k1=self._k1, b=self._b)

    def get_scores(self, query_tokens: Tokens) -> dict[str, float]:
        """Return BM25 scores for all indexed documents."""
        if self._bm25 is None or not self._doc_ids:
            return {}

        raw_scores = self._bm25.get_scores(query_tokens)
        return {
            doc_id: float(score)
            for doc_id, score in zip(self._doc_ids, raw_scores)
        }

    def save(self, path: Path) -> None:
        """Persist the BM25 index to disk as a compressed artifact."""
        path = Path(path)
        if path.suffix == ".pkl":
            artifact_base = path.with_suffix("")
        elif path.name.endswith(".pkl.gz"):
            artifact_base = path.with_suffix("").with_suffix("")
        else:
            artifact_base = path / BM25_ARTIFACT_STEM

        payload = {
            "k1": self._k1,
            "b": self._b,
            "doc_ids": self._doc_ids,
            "bm25": self._bm25,
        }
        save_compressed_pickle(artifact_base, payload)

    def load(self, path: Path) -> None:
        """Load a previously saved BM25 index from disk."""
        path = Path(path)
        if path.suffix == ".pkl":
            payload = load_compressed_pickle(path.with_suffix(""), legacy_path=path)
        elif path.name.endswith(".pkl.gz"):
            payload = load_compressed_pickle(path.with_suffix("").with_suffix(""))
        else:
            if not artifact_exists(path, stem=BM25_ARTIFACT_STEM):
                raise FileNotFoundError(f"BM25 cache artifact missing at {path}")
            payload = load_compressed_pickle(path / BM25_ARTIFACT_STEM)

        self._k1 = payload["k1"]
        self._b = payload["b"]
        self._doc_ids = payload["doc_ids"]
        self._bm25 = payload["bm25"]
