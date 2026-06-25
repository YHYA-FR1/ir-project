"""Validation helpers to keep evaluation tied to official dataset qrels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
from utils.schemas import Qrels, Query, RunResults

# Query IDs used by interactive/CLI paths — must never enter metric computation.
BLOCKED_SYNTHETIC_QUERY_IDS: frozenset[str] = frozenset(
    {
        "web_query",
        "ui_query",
        "cli_query",
        "preview",
        "query",
        "empty",
        "q_refine",
    }
)
BLOCKED_QUERY_ID_PREFIXES: tuple[str, ...] = ("__", "stub_", "synthetic_", "internal_")


class EvaluationIntegrityError(ValueError):
    """Raised when evaluation inputs would leak non-official queries or qrels."""


@dataclass(frozen=True)
class OfficialEvaluationReport:
    """Explicit provenance for an official evaluation run."""

    dataset_name: str
    documents_count: int
    queries_in_batch: int
    queries_evaluated: int
    queries_with_qrels: int
    qrel_query_count: int
    qrel_judgment_count: int
    official_test_only: bool
    evaluation_split: str
    query_source: str
    qrel_source: str
    split_description: str
    excluded_without_qrels: tuple[str, ...] = ()
    rejected_non_official_query_ids: tuple[str, ...] = ()
    rejected_synthetic_query_ids: tuple[str, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "documents_count": self.documents_count,
            "queries_in_batch": self.queries_in_batch,
            "queries_evaluated": self.queries_evaluated,
            "queries_with_qrels": self.queries_with_qrels,
            "qrel_query_count": self.qrel_query_count,
            "qrel_judgment_count": self.qrel_judgment_count,
            "official_test_only": self.official_test_only,
            "evaluation_split": self.evaluation_split,
            "query_source": self.query_source,
            "qrel_source": self.qrel_source,
            "split_description": self.split_description,
            "excluded_without_qrels": list(self.excluded_without_qrels),
            "rejected_non_official_query_ids": list(self.rejected_non_official_query_ids),
            "rejected_synthetic_query_ids": list(self.rejected_synthetic_query_ids),
        }


@dataclass(frozen=True)
class OfficialEvaluationBundle:
    """Filtered run results and qrels safe for metric computation."""

    run_results: RunResults
    qrels: Qrels
    report: OfficialEvaluationReport


def get_evaluation_split_info(dataset_name: str) -> dict[str, str]:
    """Return documented official split metadata for a dataset."""
    known = config.OFFICIAL_EVALUATION_SPLITS.get(dataset_name)
    if known is not None:
        return dict(known)

    return {
        "split": "official",
        "query_source": f"ir_datasets:{dataset_name}:queries_iter",
        "qrel_source": f"ir_datasets:{dataset_name}:qrels_iter",
        "description": (
            f"Official queries and qrels streamed from ir_datasets for {dataset_name}. "
            "Only dataset-provided qrels_iter output is accepted for evaluation."
        ),
    }


def is_synthetic_query_id(query_id: str) -> bool:
    normalized = str(query_id)
    if normalized in BLOCKED_SYNTHETIC_QUERY_IDS:
        return True
    return any(normalized.startswith(prefix) for prefix in BLOCKED_QUERY_ID_PREFIXES)


def validate_official_query_ids(
    query_ids: set[str],
    official_query_ids: set[str],
    *,
    dataset_name: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Detect synthetic and non-official query IDs."""
    synthetic = tuple(
        sorted(qid for qid in query_ids if is_synthetic_query_id(qid))
    )
    non_official = tuple(
        sorted(qid for qid in query_ids if qid not in official_query_ids)
    )
    if synthetic:
        raise EvaluationIntegrityError(
            f"Synthetic/internal query IDs cannot be evaluated on {dataset_name}: "
            f"{', '.join(synthetic)}"
        )
    if non_official:
        raise EvaluationIntegrityError(
            f"Query IDs are not part of the official {dataset_name} query set: "
            f"{', '.join(non_official[:5])}"
            f"{'...' if len(non_official) > 5 else ''}"
        )
    return synthetic, non_official


def prepare_official_evaluation(
    *,
    dataset_name: str,
    queries: list[Query],
    qrels: Qrels,
    run_results: RunResults,
    documents_count: int,
    official_query_ids: set[str] | None = None,
) -> OfficialEvaluationBundle:
    """Filter and validate evaluation inputs against official dataset qrels."""
    from dataset.loader import count_qrel_judgments, load_official_query_id_set

    split_info = get_evaluation_split_info(dataset_name)
    official_ids = (
        official_query_ids
        if official_query_ids is not None
        else load_official_query_id_set(dataset_name)
    )

    batch_ids = {query.query_id for query in queries}
    run_ids = set(run_results.keys())

    validate_official_query_ids(batch_ids, official_ids, dataset_name=dataset_name)
    validate_official_query_ids(run_ids, official_ids, dataset_name=dataset_name)

    if not run_ids <= batch_ids:
        extras = sorted(run_ids - batch_ids)
        raise EvaluationIntegrityError(
            "Run results contain query IDs outside the official dataset query batch: "
            f"{', '.join(extras[:5])}"
        )

    orphan_qrel_ids = sorted(set(qrels.keys()) - official_ids)
    if orphan_qrel_ids:
        raise EvaluationIntegrityError(
            f"Qrels contain query IDs absent from official {dataset_name} queries "
            f"({len(orphan_qrel_ids)} orphan groups)."
        )

    excluded_without_qrels = tuple(sorted(run_ids - set(qrels.keys())))
    judged_ids = sorted(run_ids & set(qrels.keys()))

    filtered_run_results = {qid: run_results[qid] for qid in judged_ids}
    filtered_qrels = {qid: qrels[qid] for qid in judged_ids}

    report = OfficialEvaluationReport(
        dataset_name=dataset_name,
        documents_count=documents_count,
        queries_in_batch=len(batch_ids),
        queries_evaluated=len(run_ids),
        queries_with_qrels=len(judged_ids),
        qrel_query_count=len(qrels),
        qrel_judgment_count=count_qrel_judgments(qrels),
        official_test_only=True,
        evaluation_split=split_info["split"],
        query_source=split_info["query_source"],
        qrel_source=split_info["qrel_source"],
        split_description=split_info["description"],
        excluded_without_qrels=excluded_without_qrels,
    )
    return OfficialEvaluationBundle(
        run_results=filtered_run_results,
        qrels=filtered_qrels,
        report=report,
    )


def run_official_evaluation(
    evaluator: Any,
    *,
    dataset_name: str,
    queries: list[Query],
    qrels: Qrels,
    run_results: RunResults,
    documents_count: int,
    k: int,
    official_query_ids: set[str] | None = None,
) -> tuple[dict[str, float], OfficialEvaluationReport]:
    """Validate inputs and compute metrics using official qrels only."""
    bundle = prepare_official_evaluation(
        dataset_name=dataset_name,
        queries=queries,
        qrels=qrels,
        run_results=run_results,
        documents_count=documents_count,
        official_query_ids=official_query_ids,
    )
    metrics = evaluator.evaluate(bundle.run_results, bundle.qrels, k=k)
    return metrics, bundle.report
