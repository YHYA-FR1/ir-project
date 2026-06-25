"""Smoke checks for official evaluation integrity."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import config
from evaluation.evaluation_service import EvaluationService
from evaluation.integrity import (
    EvaluationIntegrityError,
    is_synthetic_query_id,
    prepare_official_evaluation,
    validate_official_query_ids,
)
from utils.schemas import Document, Qrels, Query, SearchResult


@dataclass
class SmokeCheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class SmokeReport:
    results: list[SmokeCheckResult] = field(default_factory=list)

    def add(self, result: SmokeCheckResult) -> None:
        self.results.append(result)

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.results)

    def render(self) -> str:
        lines = ["## Evaluation Integrity Smoke Report", ""]
        for result in self.results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"- **{result.name}**: {status} — {result.detail}")
        lines.append("")
        passed = sum(1 for result in self.results if result.passed)
        lines.append(f"**Summary: {passed}/{len(self.results)} checks passed**")
        return "\n".join(lines)


def _sample_queries() -> list[Query]:
    return [
        Query(query_id="q1", text="alpha"),
        Query(query_id="q2", text="beta"),
    ]


def _sample_qrels() -> Qrels:
    return {
        "q1": {"d1": 1},
        "q2": {"d2": 1},
    }


def _sample_run_results() -> dict[str, list[SearchResult]]:
    return {
        "q1": [SearchResult(doc_id="d1", score=1.0, rank=1, model="tfidf")],
        "q2": [SearchResult(doc_id="d2", score=0.8, rank=1, model="tfidf")],
    }


def run_smoke_checks() -> SmokeReport:
    report = SmokeReport()
    official_ids = {"q1", "q2", "q3"}
    queries = _sample_queries()
    qrels = _sample_qrels()
    run_results = _sample_run_results()

    try:
        validate_official_query_ids(
            {q.query_id for q in queries},
            official_ids,
            dataset_name=config.DATASET_NAME,
        )
        report.add(
            SmokeCheckResult(
                "official query id subset",
                True,
                "Evaluation query IDs are a subset of the official query set.",
            )
        )
    except EvaluationIntegrityError as exc:
        report.add(
            SmokeCheckResult("official query id subset", False, str(exc))
        )

    try:
        validate_official_query_ids(
            {"web_query"},
            official_ids,
            dataset_name=config.DATASET_NAME,
        )
        report.add(
            SmokeCheckResult(
                "synthetic query rejection",
                False,
                "Synthetic query ID was not rejected.",
            )
        )
    except EvaluationIntegrityError:
        report.add(
            SmokeCheckResult(
                "synthetic query rejection",
                True,
                "Synthetic/internal query IDs are rejected.",
            )
        )

    try:
        bundle = prepare_official_evaluation(
            dataset_name=config.DATASET_NAME,
            queries=queries,
            qrels=qrels,
            run_results=run_results,
            documents_count=10,
            official_query_ids=official_ids,
        )
        aligned = set(bundle.run_results.keys()) == set(bundle.qrels.keys())
        report.add(
            SmokeCheckResult(
                "qrel alignment",
                aligned,
                "Filtered run results and qrels share the same query IDs.",
            )
        )
        report.add(
            SmokeCheckResult(
                "official test only flag",
                bundle.report.official_test_only,
                f"Split={bundle.report.evaluation_split!r}.",
            )
        )
    except EvaluationIntegrityError as exc:
        report.add(SmokeCheckResult("qrel alignment", False, str(exc)))

    evaluator = EvaluationService()
    metrics = evaluator.evaluate(
        {"q1": run_results["q1"]},
        {"q_extra": {"d9": 1}},
        k=1,
    )
    report.add(
        SmokeCheckResult(
            "intersection-only scoring",
            metrics["precision_at_k"] == 0.0,
            "Queries present only in qrels are not scored without run results.",
        )
    )

    report.add(
        SmokeCheckResult(
            "synthetic id detector",
            is_synthetic_query_id("internal_run"),
            "Internal query prefixes are detected.",
        )
    )
    return report


def main() -> int:
    report = run_smoke_checks()
    print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
