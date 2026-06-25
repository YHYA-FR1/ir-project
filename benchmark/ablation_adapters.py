"""Benchmark-only adapters — re-export shared refinement context builders."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from preprocessing.preprocessing_manager import PreprocessingManager
from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.runtime_context import RefinementRuntimeContext
from runtime.prf_mode import assess_prf_support, build_prf_context_for_model
from runtime.refinement_context import build_embedding_context_for_corpus
from utils.schemas import Document

__all__ = [
    "assess_prf_support",
    "build_embedding_context_for_corpus",
    "build_prf_context_for_model",
    "merge_runtime_context",
    "prf_context_with_feedback",
]


def merge_runtime_context(
    *,
    embedding: EmbeddingExpansionContext | None,
    prf: Any | None,
) -> RefinementRuntimeContext:
    return RefinementRuntimeContext(embedding=embedding, prf=prf)


def prf_context_with_feedback(prf_context: Any, feedback_documents: list[Any]) -> Any:
    return replace(prf_context, feedback_documents=feedback_documents)
