"""Typed structures for evaluation reporting."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


@dataclass
class QueryMetrics:
    """Per-query metric scores."""

    query_id: str
    precision_at_k: float
    recall_at_k: float
    map_score: float
    ndcg_at_k: float


@dataclass
class EvaluationReport:
    """Aggregated evaluation output for a retrieval run."""

    per_query: dict[str, QueryMetrics] = field(default_factory=dict)
    aggregated: dict[str, float] = field(default_factory=dict)
    k: int = 10
    run_metadata: dict[str, str] = field(default_factory=dict)


_METRIC_COLUMNS: tuple[str, ...] = (
    "precision_at_k",
    "recall_at_k",
    "map_at_k",
    "ndcg_at_k",
)


@dataclass
class RuntimeEvaluationArtifact:
    """Disk-exportable runtime evaluation summary (evaluation mode)."""

    metadata: dict[str, Any]
    metrics: dict[str, float]
    document_enrichment: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def from_runtime_run(
        cls,
        *,
        mode: str,
        dataset_name: str,
        model: str,
        doc_limit: int | None,
        query_limit: int | None,
        top_k: int,
        documents_indexed: int,
        queries_evaluated: int,
        queries_with_qrels: int,
        failed_queries: int,
        metrics: dict[str, float],
        timestamp: str | None = None,
        telemetry: dict[str, Any] | None = None,
        enable_prf: bool = False,
        evaluation_provenance: dict[str, Any] | None = None,
        document_enrichment: dict[str, dict[str, str]] | None = None,
    ) -> RuntimeEvaluationArtifact:
        """Build an artifact from a completed ``EngineRuntime`` evaluation run."""
        stamp = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta: dict[str, Any] = {
            "mode": mode,
            "dataset_name": dataset_name,
            "model": model,
            "doc_limit": doc_limit,
            "query_limit": query_limit,
            "top_k": top_k,
            "documents_indexed": documents_indexed,
            "queries_evaluated": queries_evaluated,
            "queries_with_qrels": queries_with_qrels,
            "failed_queries": failed_queries,
            "timestamp": stamp,
            "enable_prf": enable_prf,
        }
        if evaluation_provenance:
            meta["evaluation_provenance"] = dict(evaluation_provenance)
        if telemetry:
            meta["telemetry"] = dict(telemetry)
        return cls(
            metadata=meta,
            metrics=dict(metrics),
            document_enrichment=dict(document_enrichment or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "metadata": dict(self.metadata),
            "metrics": {name: float(self.metrics[name]) for name in _METRIC_COLUMNS},
        }
        if self.document_enrichment:
            payload["document_enrichment"] = self.document_enrichment
        return payload

    def to_markdown(self) -> str:
        meta = self.metadata
        lines = [
            "## IR Runtime Evaluation",
            "",
            f"Generated: {meta.get('timestamp', 'n/a')}",
            f"Mode: {meta.get('mode', 'n/a')}",
            f"Dataset: {meta.get('dataset_name', config.DATASET_NAME)}",
            f"Model: {meta.get('model', 'n/a')}",
            (
                f"doc_limit={meta.get('doc_limit')}, "
                f"query_limit={meta.get('query_limit')}, "
                f"top_k={meta.get('top_k')}"
            ),
            f"documents_indexed={meta.get('documents_indexed')}, "
            f"queries_evaluated={meta.get('queries_evaluated')}, "
            f"queries_with_qrels={meta.get('queries_with_qrels')}, "
            f"failed_queries={meta.get('failed_queries')}",
        ]
        provenance = meta.get("evaluation_provenance")
        if provenance:
            lines.extend(
                [
                    "",
                    "### Evaluation provenance",
                    "",
                    f"- official_test_only: {provenance.get('official_test_only')}",
                    f"- evaluation_split: {provenance.get('evaluation_split')}",
                    f"- qrel_query_count: {provenance.get('qrel_query_count')}",
                    f"- qrel_judgment_count: {provenance.get('qrel_judgment_count')}",
                    f"- query_source: {provenance.get('query_source')}",
                    f"- qrel_source: {provenance.get('qrel_source')}",
                    f"- split_description: {provenance.get('split_description')}",
                ]
            )
            excluded = provenance.get("excluded_without_qrels") or []
            if excluded:
                lines.append(
                    f"- excluded_without_qrels: {len(excluded)} queries omitted"
                )
        telemetry = meta.get("telemetry")
        if telemetry:
            lines.extend(
                [
                    "",
                    "### Telemetry",
                    "",
                    "| key | value |",
                    "| --- | --- |",
                ]
            )
            for key, value in telemetry.items():
                if isinstance(value, float):
                    lines.append(f"| {key} | {value:.4f} |")
                else:
                    lines.append(f"| {key} | {value} |")
        lines.extend(
            [
                "",
                "### Metrics",
                "",
                "| metric | value |",
                "| --- | --- |",
            ]
        )
        for name in _METRIC_COLUMNS:
            value = self.metrics.get(name, 0.0)
            lines.append(f"| {name} | {float(value):.4f} |")
        return "\n".join(lines)

    def to_csv(self) -> str:
        headers = [
            "mode",
            "dataset_name",
            "model",
            "doc_limit",
            "query_limit",
            "top_k",
            "documents_indexed",
            "queries_evaluated",
            "queries_with_qrels",
            "failed_queries",
            "timestamp",
            *_METRIC_COLUMNS,
        ]
        row: dict[str, Any] = {
            **self.metadata,
            **{name: float(self.metrics.get(name, 0.0)) for name in _METRIC_COLUMNS},
        }
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=headers)
        writer.writeheader()
        writer.writerow({key: row.get(key) for key in headers})
        return buffer.getvalue()

    def save(self, output_dir: Path, prefix: str = "evaluation") -> dict[str, Path]:
        """Write markdown, CSV, and JSON artifacts to *output_dir*."""
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base = f"{prefix}_{stamp}"

        md_path = output_dir / f"{base}.md"
        csv_path = output_dir / f"{base}.csv"
        json_path = output_dir / f"{base}.json"

        md_path.write_text(self.to_markdown(), encoding="utf-8")
        csv_path.write_text(self.to_csv(), encoding="utf-8")
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )

        return {"markdown": md_path, "csv": csv_path, "json": json_path}
