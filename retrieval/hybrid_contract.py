"""Frozen hybrid retrieval contract and validation helpers.

Hybrid result fusion has a single canonical owner: ``retrieval.hybrid_retriever``.
Do not implement parallel-mode fusion elsewhere.
"""

from __future__ import annotations

import inspect

from utils.schemas import SearchResult

# Frozen architecture identifiers (bump HYBRID_FUSION_VERSION if formulas change).
HYBRID_FUSION_VERSION = 1
FUSION_OWNER_MODULE = "retrieval.hybrid_retriever"
DEPRECATED_FUSION_SHIM = "ranking.fusion_ranker.FusionRanker"
CANONICAL_FUSION_FUNCTIONS = ("fuse_rrf", "fuse_weighted")
SUPPORTED_HYBRID_MODES = ("parallel", "serial")
SUPPORTED_FUSION_STRATEGIES = ("rrf", "weighted")
DEFAULT_FUSION_STRATEGY = "rrf"
SERIAL_MODE_USES_SCORE_FUSION = False


class HybridFusionContractError(RuntimeError):
    """Raised when hybrid fusion drifts from the canonical contract."""


def assert_canonical_fusion_owner() -> None:
    """Verify fusion helpers live in the canonical module and shim delegates."""
    from ranking.fusion_ranker import FusionRanker
    from retrieval import hybrid_retriever

    for name in CANONICAL_FUSION_FUNCTIONS:
        if not hasattr(hybrid_retriever, name):
            raise HybridFusionContractError(
                f"Missing canonical fusion function {name!r} in {FUSION_OWNER_MODULE}"
            )

    sample = {
        "bm25": [SearchResult(doc_id="a", score=1.0, rank=1, model="bm25")],
        "embedding": [SearchResult(doc_id="b", score=0.5, rank=1, model="embedding")],
    }
    canonical_rrf = hybrid_retriever.fuse_rrf(sample, model_name="hybrid")
    shim_rrf = FusionRanker(strategy="rrf").fuse_rrf(sample, model_name="hybrid")
    if canonical_rrf != shim_rrf:
        raise HybridFusionContractError(
            f"{DEPRECATED_FUSION_SHIM} must delegate to {FUSION_OWNER_MODULE}.fuse_rrf"
        )

    canonical_weighted = hybrid_retriever.fuse_weighted(sample, model_name="hybrid")
    shim_weighted = FusionRanker(strategy="weighted").fuse_weighted(
        sample,
        model_name="hybrid",
    )
    if canonical_weighted != shim_weighted:
        raise HybridFusionContractError(
            f"{DEPRECATED_FUSION_SHIM} must delegate to "
            f"{FUSION_OWNER_MODULE}.fuse_weighted"
        )


def assert_hybrid_retriever_routes_fusion() -> None:
    """Verify HybridRetriever parallel mode calls in-module fusion helpers."""
    from retrieval.hybrid_retriever import HybridRetriever

    fuse_source = inspect.getsource(HybridRetriever._fuse)
    if "fuse_rrf(" not in fuse_source or "fuse_weighted(" not in fuse_source:
        raise HybridFusionContractError(
            "HybridRetriever._fuse must call fuse_rrf / fuse_weighted directly"
        )

    serial_source = inspect.getsource(HybridRetriever._search_serial)
    if "_fuse(" in serial_source:
        raise HybridFusionContractError(
            "Serial hybrid mode must not call score fusion (_fuse)"
        )


def verify_rrf_is_rank_based(result_lists: dict[str, list[SearchResult]]) -> bool:
    """RRF output depends on ranks, not raw score magnitudes."""
    from retrieval.hybrid_retriever import fuse_rrf

    baseline = fuse_rrf(result_lists, model_name="hybrid")
    scaled_lists: dict[str, list[SearchResult]] = {}
    for model_name, results in result_lists.items():
        scaled_lists[model_name] = [
            SearchResult(
                doc_id=result.doc_id,
                score=float(result.score * 1000.0),
                rank=result.rank,
                model=result.model,
            )
            for result in results
        ]
    scaled = fuse_rrf(scaled_lists, model_name="hybrid")
    return [(r.doc_id, r.rank, round(r.score, 12)) for r in baseline] == [
        (r.doc_id, r.rank, round(r.score, 12)) for r in scaled
    ]


def verify_weighted_normalizes_per_list(
    result_lists: dict[str, list[SearchResult]],
) -> bool:
    """Weighted fusion min-max normalizes each list before combining."""
    from retrieval.hybrid_retriever import fuse_weighted

    baseline = fuse_weighted(result_lists, model_name="hybrid")
    scaled_lists: dict[str, list[SearchResult]] = {}
    for model_name, results in result_lists.items():
        scaled_lists[model_name] = [
            SearchResult(
                doc_id=result.doc_id,
                score=float(result.score * 50.0 + 10.0),
                rank=result.rank,
                model=result.model,
            )
            for result in results
        ]
    scaled = fuse_weighted(scaled_lists, model_name="hybrid")
    return [(r.doc_id, r.rank, round(r.score, 12)) for r in baseline] == [
        (r.doc_id, r.rank, round(r.score, 12)) for r in scaled
    ]


def verify_not_raw_score_average(
    bm25_score: float,
    embedding_score: float,
    fused_score: float,
    *,
    tolerance: float = 1e-9,
) -> bool:
    """Fused score must not equal a naive arithmetic mean of incomparable raw scores."""
    naive_mean = (bm25_score + embedding_score) / 2.0
    return abs(fused_score - naive_mean) > tolerance


def run_hybrid_fusion_contract_checks() -> list[tuple[str, bool, str]]:
    """Return named contract check results for smoke reporting."""
    results: list[tuple[str, bool, str]] = []

    try:
        assert_canonical_fusion_owner()
        results.append(("canonical fusion owner", True, FUSION_OWNER_MODULE))
    except HybridFusionContractError as exc:
        results.append(("canonical fusion owner", False, str(exc)))

    try:
        assert_hybrid_retriever_routes_fusion()
        results.append(
            (
                "parallel routes _fuse; serial skips fusion",
                True,
                f"serial fusion disabled={SERIAL_MODE_USES_SCORE_FUSION}",
            )
        )
    except HybridFusionContractError as exc:
        results.append(("parallel routes _fuse; serial skips fusion", False, str(exc)))

    sample_lists = {
        "bm25": [
            SearchResult(doc_id="a", score=100.0, rank=1, model="bm25"),
            SearchResult(doc_id="b", score=1.0, rank=2, model="bm25"),
        ],
        "embedding": [
            SearchResult(doc_id="b", score=0.9, rank=1, model="embedding"),
            SearchResult(doc_id="c", score=0.1, rank=2, model="embedding"),
        ],
    }

    rank_ok = verify_rrf_is_rank_based(sample_lists)
    results.append(
        (
            "RRF is rank-based (scale invariant)",
            rank_ok,
            "RRF ignores raw score magnitudes",
        )
    )

    weighted_ok = verify_weighted_normalizes_per_list(sample_lists)
    results.append(
        (
            "weighted fusion normalizes per list",
            weighted_ok,
            "Per-list min-max before weighted sum",
        )
    )

    from retrieval.hybrid_retriever import fuse_rrf

    fused_b = next(r for r in fuse_rrf(sample_lists, model_name="hybrid") if r.doc_id == "b")
    not_mean = verify_not_raw_score_average(1.0, 0.9, fused_b.score)
    results.append(
        (
            "fusion is not naive raw-score average",
            not_mean,
            f"doc b fused={fused_b.score:.6f}, naive_mean=0.950000",
        )
    )

    return results
