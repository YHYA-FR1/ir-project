"""TF-IDF index implementation with inverted index support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from indexing.artifact_io import (
    artifact_exists,
    load_compressed_pickle,
    save_compressed_pickle,
)
from indexing.base_index import BaseIndexer
from utils.schemas import Document, Tokens

TFIDF_ARTIFACT_STEM = "tfidf_index"

TFIDF_VECTORIZER_FINGERPRINT = "identity_analyzer|lowercase=False|norm=l2"


def _identity_token_analyzer(tokens: list[str]) -> list[str]:
    """Pass-through analyzer for pre-tokenized TF-IDF input."""
    return tokens


class TfidfIndex(BaseIndexer):
    """TF-IDF index backed by scikit-learn sparse vectors."""

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.inverted_index: dict[str, dict[str, int]] = {}
        self.vocabulary: dict[str, int] = {}
        self.document_vectors: Any = None
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_id_to_pos: dict[str, int] = {}
        self.is_built: bool = False

    def build(self, documents: list[Document], tokenized_docs: list[Tokens]) -> None:
        """Build the TF-IDF inverted index from documents."""
        if len(documents) != len(tokenized_docs):
            raise ValueError("documents and tokenized_docs must have the same length")

        self.doc_ids = [document.doc_id for document in documents]
        self._doc_id_to_pos = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.inverted_index = {}

        for doc_id, tokens in zip(self.doc_ids, tokenized_docs):
            term_freq: dict[str, int] = {}
            for token in tokens:
                term_freq[token] = term_freq.get(token, 0) + 1
            for term, freq in term_freq.items():
                postings = self.inverted_index.setdefault(term, {})
                postings[doc_id] = freq

        self._vectorizer = TfidfVectorizer(
            analyzer=_identity_token_analyzer,
            lowercase=False,
            token_pattern=None,
            norm="l2",
        )
        self.document_vectors = self._vectorizer.fit_transform(tokenized_docs)
        self.vocabulary = dict(self._vectorizer.vocabulary_)
        self.is_built = True

    def save(self, path: Path) -> None:
        """Persist the TF-IDF index to disk as a compressed artifact."""
        if not self.is_built:
            raise ValueError("Cannot save an index before build() is called")

        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_ids": self.doc_ids,
            "inverted_index": self.inverted_index,
            "vocabulary": self.vocabulary,
            "document_vectors": self.document_vectors,
            "vectorizer": self._vectorizer,
        }
        save_compressed_pickle(path / TFIDF_ARTIFACT_STEM, payload)

    def load(self, path: Path) -> None:
        """Load a previously saved TF-IDF index from disk."""
        if not artifact_exists(path, stem=TFIDF_ARTIFACT_STEM):
            raise FileNotFoundError(f"TF-IDF cache artifact missing under {path}")

        payload = load_compressed_pickle(path / TFIDF_ARTIFACT_STEM)

        self.doc_ids = payload["doc_ids"]
        self.inverted_index = payload["inverted_index"]
        self.vocabulary = payload["vocabulary"]
        self.document_vectors = payload["document_vectors"]
        self._vectorizer = payload["vectorizer"]
        self._doc_id_to_pos = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        self.is_built = True

    def get_document_vector(self, doc_id: str) -> list[float]:
        """Return the TF-IDF vector for a document."""
        if not self.is_built or self.document_vectors is None:
            raise ValueError("Index is not built yet")
        if doc_id not in self._doc_id_to_pos:
            raise KeyError(f"Unknown document id: {doc_id}")

        position = self._doc_id_to_pos[doc_id]
        return self.document_vectors.getrow(position).toarray().ravel().tolist()

    def transform_query(self, query_tokens: Tokens) -> Any:
        """Vectorize a preprocessed query using the fitted TF-IDF vocabulary."""
        if self._vectorizer is None or not self.is_built:
            raise ValueError("Index is not built yet")
        return self._vectorizer.transform([query_tokens])
