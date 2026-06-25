"""Benchmark configuration for reproducible model comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import config

BenchmarkCondition = Literal["baseline", "enhanced"]

DEFAULT_MODELS: list[str] = list(config.MODEL_NAMES.values())
DEFAULT_CONDITIONS: list[BenchmarkCondition] = ["baseline", "enhanced"]


@dataclass
class BenchmarkConfig:
    """Controlled settings for a reproducible benchmark run."""

    dataset_name: str = config.DATASET_NAME
    doc_limit: int = 1000
    query_limit: int = 50
    top_k: int = config.DEFAULT_TOP_K
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    conditions: list[BenchmarkCondition] = field(
        default_factory=lambda: list(DEFAULT_CONDITIONS)
    )
    enable_extra_features: bool = True
    enable_prf: bool = False
    output_dir: Path = field(default_factory=lambda: config.METRICS_DIR)
    seed: int | None = 42
    verbose: bool = True

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        for model in self.models:
            if model not in config.MODEL_NAMES.values():
                raise ValueError(
                    f"Unknown model {model!r}. "
                    f"Valid: {list(config.MODEL_NAMES.values())}"
                )
