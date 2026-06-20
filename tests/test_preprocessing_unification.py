"""Ensure CLI/runtime TF-IDF paths share the same preprocessing profile."""

from __future__ import annotations

import pytest

import config
from preprocessing.preprocessing_manager import create_preprocessing_manager
from runtime.engine_runtime import _build_retriever
from utils.schemas import Document


SAMPLE_TEXT = "The investors expressed interest in minority stock ownership."


@pytest.fixture
def sample_documents() -> list[Document]:
    return [
        Document(doc_id="doc1", text=SAMPLE_TEXT, title=None),
        Document(
            doc_id="doc2",
            text="Accounting standards require full consolidation of subsidiaries.",
            title=None,
        ),
    ]


def test_integrated_manager_uses_lexical_full_profile() -> None:
    manager = create_preprocessing_manager("integrated")
    assert manager.lexical.profile_name == "lexical_full"
    assert manager.embedding.profile_name == "embedding_light"


def test_tfidf_cli_and_runtime_share_lexical_profile(sample_documents: list[Document]) -> None:
    manager = create_preprocessing_manager("integrated")
    profile = manager.lexical

    cli_tokens = profile.process_query("investors minority interest")
    runtime_retriever = _build_retriever(config.MODEL_NAMES["tfidf"], sample_documents, manager)
    runtime_tokens = runtime_retriever.text_profile.process_query("investors minority interest")

    assert cli_tokens == runtime_tokens
    assert cli_tokens  # non-empty after full lexical pipeline


def test_document_and_query_symmetry_under_lexical_full() -> None:
    manager = create_preprocessing_manager("integrated")
    doc_tokens = manager.lexical.process_document(SAMPLE_TEXT)
    query_tokens = manager.lexical.process_query(SAMPLE_TEXT)
    assert doc_tokens == query_tokens
