"""Composite runtime context for stacked refinement phases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from query_refinement.embedding_context import EmbeddingExpansionContext
from query_refinement.prf_context import PRFContext


@dataclass
class RefinementRuntimeContext:
    """Optional contexts for phases that need external data (not retrieval)."""

    embedding: EmbeddingExpansionContext | None = None
    prf: PRFContext | None = None


def resolve_embedding_context(context: Any | None) -> EmbeddingExpansionContext | None:
    if isinstance(context, EmbeddingExpansionContext):
        return context
    if isinstance(context, RefinementRuntimeContext):
        return context.embedding
    if isinstance(context, dict):
        value = context.get("embedding")
        if isinstance(value, EmbeddingExpansionContext):
            return value
    return None


def resolve_prf_context(context: Any | None) -> PRFContext | None:
    if isinstance(context, PRFContext):
        return context
    if isinstance(context, RefinementRuntimeContext):
        return context.prf
    if isinstance(context, dict):
        value = context.get("prf")
        if isinstance(value, PRFContext):
            return value
    return None
