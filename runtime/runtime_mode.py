"""Runtime mode definitions and configuration for the IR system.

RuntimeMode is the single source of truth for which components are active.
Each mode is mutually exclusive and controls all pipeline behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import config

RuntimeMode = Literal["stub", "integrated", "evaluation"]

# Mode-specific defaults for data limits.
_DEFAULT_DOC_LIMITS: dict[str, int | None] = {
    "stub": None,        # no real corpus — stub data only
    "integrated": 1000,  # limited real corpus for fast iteration
    "evaluation": 5000,  # larger slice for meaningful IR metrics
}
_DEFAULT_QUERY_LIMITS: dict[str, int | None] = {
    "stub": None,
    "integrated": 20,
    "evaluation": 100,
}


@dataclass
class RuntimeConfig:
    """All knobs for a single runtime execution.

    Defaults are mode-appropriate: override only for experiments.
    """

    mode: RuntimeMode
    model: str = config.MODEL_NAMES["tfidf"]
    doc_limit: int | None = None    # None → use mode default
    query_limit: int | None = None  # None → use mode default
    top_k: int = config.DEFAULT_TOP_K
    dataset_name: str = config.DATASET_NAME
    verbose: bool = True
    hybrid_mode: str = config.HYBRID_PARAMS["mode"]
    hybrid_fusion: str = config.HYBRID_PARAMS["fusion_strategy"]
    hybrid_candidate_factor: int = config.HYBRID_PARAMS["candidate_factor"]
    hybrid_rrf_k: int = config.HYBRID_PARAMS["rrf_k"]

    def effective_doc_limit(self) -> int | None:
        """Return the active document limit (user override, else mode default)."""
        if self.doc_limit is not None:
            return self.doc_limit
        return _DEFAULT_DOC_LIMITS.get(self.mode)

    def effective_query_limit(self) -> int | None:
        """Return the active query limit (user override, else mode default)."""
        if self.query_limit is not None:
            return self.query_limit
        return _DEFAULT_QUERY_LIMITS.get(self.mode)
