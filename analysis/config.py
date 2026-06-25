"""Configuration for query-level error analysis and failure clustering."""

from __future__ import annotations

from dataclasses import dataclass, field

import config
from benchmark.ablation_config import (
    DEFAULT_ABLATION_CONDITIONS,
    AblationConditionName,
)

# Minimum MAP delta to treat as a meaningful improvement (conservative).
MEANINGFUL_MAP_DELTA = 0.01
UNCHANGED_METRIC_EPSILON = 1e-9


@dataclass
class ErrorAnalysisConfig:
    """Controlled settings for reproducible per-query diagnostics."""

    dataset_name: str = config.DATASET_NAME
    doc_limit: int = 500
    query_limit: int = 30
    top_k: int = config.DEFAULT_TOP_K
    models: list[str] = field(default_factory=lambda: ["bm25", "tfidf"])
    conditions: list[AblationConditionName] = field(
        default_factory=lambda: list(DEFAULT_ABLATION_CONDITIONS)
    )
    output_dir: str | None = None
    seed: int = 42
    verbose: bool = True
    meaningful_map_delta: float = MEANINGFUL_MAP_DELTA
