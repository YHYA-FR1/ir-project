"""Validation helpers for preprocessing wiring across runtime modes."""

from __future__ import annotations

import config
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from preprocessing.text_preprocessor import (
    PlaceholderTextPreprocessor,
    TextPreprocessor,
    create_preprocessor,
)
from utils.schemas import Document, Query

_SAMPLE_DOC = (
    "The documents are being indexed for Information Retrieval search."
)
_SAMPLE_QUERY = "What is information retrieval in search systems?"


def validate_preprocessing_for_mode(mode: str) -> None:
    """Verify the correct preprocessor is selected and applied consistently.

    Raises ValueError on mismatch. Safe to call from runtime or contract checks.
    """
    preprocessor = create_preprocessor(mode)

    if mode == "stub":
        if not isinstance(preprocessor, PlaceholderTextPreprocessor):
            raise ValueError("stub mode must use PlaceholderTextPreprocessor")
    elif mode in ("integrated", "evaluation"):
        if not isinstance(preprocessor, TextPreprocessor):
            raise ValueError(f"{mode} mode must use TextPreprocessor")
        if isinstance(preprocessor, PlaceholderTextPreprocessor):
            raise ValueError(
                f"PlaceholderTextPreprocessor must not be used in {mode} mode"
            )
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    doc = Document(doc_id="val_doc", text=_SAMPLE_DOC)
    query = Query(query_id="val_q", text=_SAMPLE_QUERY)

    doc_tokens = preprocessor.preprocess(doc.text)
    query_tokens = preprocessor.preprocess(query.text)

    if not isinstance(doc_tokens, list) or not isinstance(query_tokens, list):
        raise TypeError("preprocess() must return list[str] tokens")

    if mode in ("integrated", "evaluation"):
        if "the" in doc_tokens or "is" in query_tokens:
            raise ValueError(
                "TextPreprocessor should remove common English stopwords"
            )
        if not doc_tokens or not query_tokens:
            raise ValueError("TextPreprocessor returned empty tokens for sample input")

        if preprocessor.preprocess(doc.text) != doc_tokens:
            raise ValueError("TextPreprocessor output is not deterministic")

    if mode == "stub":
        if "the" not in doc_tokens:
            raise ValueError(
                "PlaceholderTextPreprocessor should not remove stopwords"
            )


def validate_preprocessing_symmetry(preprocessing: PreprocessingManager) -> None:
    """Verify each profile applies identical logic to documents and queries."""
    doc = Document(doc_id="sym_doc", text=_SAMPLE_DOC)
    query = Query(query_id="sym_q", text=_SAMPLE_QUERY)

    lexical_doc = preprocessing.lexical.process_document(doc.text)
    lexical_query = preprocessing.lexical.process_query(query.text)
    if lexical_doc != preprocessing.lexical.process_document(doc.text):
        raise ValueError("lexical_full document processing is not deterministic")
    if lexical_query != preprocessing.lexical.process_query(query.text):
        raise ValueError("lexical_full query processing is not deterministic")

    emb_doc = preprocessing.embedding.process_document(doc.text)
    emb_query = preprocessing.embedding.process_query(query.text)
    if emb_doc != preprocessing.embedding.process_document(doc.text):
        raise ValueError("embedding_light document processing is not deterministic")
    if emb_query != preprocessing.embedding.process_query(query.text):
        raise ValueError("embedding_light query processing is not deterministic")

    if preprocessing.runtime_mode != "stub":
        if preprocessing.lexical.profile_name != "lexical_full":
            raise ValueError("integrated/evaluation must use lexical_full profile")
        if preprocessing.embedding.profile_name != "embedding_light":
            raise ValueError("integrated/evaluation must use embedding_light profile")
        if "the" in lexical_doc:
            raise ValueError("lexical_full should remove stopwords from documents")
        if "the" not in emb_doc.split():
            raise ValueError("embedding_light should preserve stopwords in documents")
    else:
        if preprocessing.lexical.profile_name != "stub_placeholder":
            raise ValueError("stub mode must use stub_placeholder profile")


def validate_preprocessing_consistency() -> None:
    """Verify integrated and evaluation managers share the same profile behavior."""
    integrated = create_preprocessing_manager("integrated")
    evaluation = create_preprocessing_manager("evaluation")

    doc_tokens_int = integrated.lexical.process_document(_SAMPLE_DOC)
    doc_tokens_eval = evaluation.lexical.process_document(_SAMPLE_DOC)
    query_tokens_int = integrated.lexical.process_query(_SAMPLE_QUERY)
    query_tokens_eval = evaluation.lexical.process_query(_SAMPLE_QUERY)

    if doc_tokens_int != doc_tokens_eval:
        raise ValueError("Document preprocessing differs between integrated and evaluation")
    if query_tokens_int != query_tokens_eval:
        raise ValueError("Query preprocessing differs between integrated and evaluation")

    emb_doc_int = integrated.embedding.process_document(_SAMPLE_DOC)
    emb_doc_eval = evaluation.embedding.process_document(_SAMPLE_DOC)
    if emb_doc_int != emb_doc_eval:
        raise ValueError("Embedding document preprocessing differs across modes")


def validate_profile_routing() -> None:
    """Verify model-to-profile routing is explicit and correct."""
    manager = create_preprocessing_manager("evaluation")

    for model in (config.MODEL_NAMES["tfidf"], config.MODEL_NAMES["bm25"]):
        profile = manager.profile_for_model(model)
        if profile.profile_name != "lexical_full":
            raise ValueError(f"{model} must route to lexical_full")

    emb_profile = manager.profile_for_model(config.MODEL_NAMES["embedding"])
    if emb_profile.profile_name != "embedding_light":
        raise ValueError("embedding must route to embedding_light")

    bundle = manager.hybrid_bundle()
    if bundle.lexical_profile_name != "lexical_full":
        raise ValueError("hybrid lexical side must use lexical_full")
    if bundle.embedding_profile_name != "embedding_light":
        raise ValueError("hybrid embedding side must use embedding_light")
