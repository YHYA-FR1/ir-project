"""Shared fixtures for retrieval layer tests."""

from __future__ import annotations

import numpy as np
import pytest

from utils.schemas import Document, Tokens


@pytest.fixture
def mock_documents() -> list[Document]:
    """Deterministic corpus with clearly separable topics."""
    return [
        Document(
            doc_id="doc_python",
            text="python programming language software development",
            title="Python",
        ),
        Document(
            doc_id="doc_java",
            text="java programming language enterprise applications",
            title="Java",
        ),
        Document(
            doc_id="doc_football",
            text="football soccer world cup championship match",
            title="Football",
        ),
        Document(
            doc_id="doc_basketball",
            text="basketball nba championship court game",
            title="Basketball",
        ),
        Document(
            doc_id="doc_cooking",
            text="cooking recipes kitchen baking food preparation",
            title="Cooking",
        ),
        Document(
            doc_id="doc_music",
            text="music guitar piano concert melody rhythm",
            title="Music",
        ),
    ]


@pytest.fixture
def mock_tokenized_docs(mock_documents: list[Document]) -> list[Tokens]:
    return [doc.text.lower().split() for doc in mock_documents]


class FakeEmbeddingEncoder:
    """Offline encoder that maps topic keywords to orthogonal unit vectors."""

    _TOPIC_VECTORS = {
        "python": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "java": np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "football": np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "basketball": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        "cooking": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "music": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    }

    def __call__(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            matched = False
            for keyword, vector in self._TOPIC_VECTORS.items():
                if keyword in lowered:
                    vectors.append(vector)
                    matched = True
                    break
            if not matched:
                vectors.append(np.zeros(len(next(iter(self._TOPIC_VECTORS.values())))))
        return np.asarray(vectors, dtype=float)


@pytest.fixture
def fake_encoder() -> FakeEmbeddingEncoder:
    return FakeEmbeddingEncoder()
