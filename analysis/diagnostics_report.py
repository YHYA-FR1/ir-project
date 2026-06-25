"""Export query diagnostics and failure clusters to disk."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from analysis.error_analysis import (
    ConditionDeltaSummary,
    QueryBestConditionSummary,
    QueryConditionDiagnostic,
    StageAttributionSummary,
)
from analysis.failure_clusters import FailureCluster


@dataclass
class ErrorAnalysisReport:
    """Full error-analysis output."""

    records: list[QueryConditionDiagnostic] = field(default_factory=list)
    best_conditions: list[QueryBestConditionSummary] = field(default_factory=list)
    condition_summaries: list[ConditionDeltaSummary] = field(default_factory=list)
    stage_attributions: list[StageAttributionSummary] = field(default_factory=list)
    failure_clusters: list[FailureCluster] = field(default_factory=list)
    taxonomy: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "taxonomy": self.taxonomy,
            "condition_summaries": [item.to_dict() for item in self.condition_summaries],
            "stage_attributions": [item.to_dict() for item in self.stage_attributions],
            "best_conditions": [item.to_dict() for item in self.best_conditions],
            "failure_clusters": [item.to_dict() for item in self.failure_clusters],
            "records": [item.to_dict() for item in self.records],
        }

    def to_markdown(self) -> str:
        meta = self.metadata
        lines = [
            "# Query Error Analysis Report",
            "",
            f"Generated: {meta.get('timestamp', 'n/a')}",
            f"Dataset: {meta.get('dataset_name', config.DATASET_NAME)}",
            f"doc_limit={meta.get('doc_limit')}, query_limit={meta.get('query_limit')}, "
            f"top_k={meta.get('top_k')}, seed={meta.get('seed')}",
            "",
            "## Overall Summary",
            "",
        ]

        for summary in self.condition_summaries:
            lines.append(
                f"- **{summary.model} / {summary.condition}**: "
                f"improved={summary.queries_improved}, "
                f"degraded={summary.queries_degraded}, "
                f"unchanged={summary.queries_unchanged}, "
                f"avg ΔMAP={summary.avg_delta_map:+.4f}"
            )

        lines.extend(["", "## Stage Attribution", ""])
        for item in self.stage_attributions:
            lines.append(
                f"- **{item.model} / {item.stage}**: "
                f"improved={len(item.improved_query_ids)}, harmed={len(item.harmed_query_ids)}"
            )

        lines.extend(["", "## Failure Clusters", ""])
        if self.failure_clusters:
            for cluster in self.failure_clusters:
                lines.append(
                    f"### {cluster.label} (`{cluster.cluster_id}`) — "
                    f"{len(cluster.members)} queries"
                )
                lines.append(cluster.description)
                for member in cluster.members[:15]:
                    lines.append(f"- {member['model']} / {member['query_id']}")
                if len(cluster.members) > 15:
                    lines.append(f"- … and {len(cluster.members) - 15} more")
                lines.append("")
        else:
            lines.append("_No failure clusters assigned._")

        lines.extend(["", "## Top Improved Queries (by MAP vs baseline)", ""])
        improved = sorted(
            self.best_conditions,
            key=lambda item: (-item.delta_map, item.query_id),
        )[:10]
        for item in improved:
            if item.delta_map <= 0:
                continue
            lines.append(
                f"- {item.model}/{item.query_id}: ΔMAP={item.delta_map:+.4f} "
                f"(best={item.best_condition})"
            )

        lines.extend(["", "## Top Degraded Queries (by MAP vs baseline)", ""])
        degraded = sorted(
            self.best_conditions,
            key=lambda item: (item.delta_map, item.query_id),
        )[:10]
        for item in degraded:
            if item.delta_map >= 0:
                continue
            lines.append(
                f"- {item.model}/{item.query_id}: ΔMAP={item.delta_map:+.4f} "
                f"(best={item.best_condition})"
            )

        lines.extend(["", "## Actionable Observations", ""])
        for note in meta.get("observations", []):
            lines.append(f"- {note}")

        lines.extend(["", "## Per-Query Diagnostics (sample)", ""])
        for record in self.records[:20]:
            lines.append(
                f"- `{record.model}` `{record.condition}` `{record.query_id}`: "
                f"MAP={record.map_score:.4f}, ΔMAP={record.delta_map:+.4f}, "
                f"overlap={record.qrel_overlap}"
            )
            if record.failure_reasons:
                lines.append(f"  - reasons: {', '.join(record.failure_reasons)}")

        return "\n".join(lines)

    def to_csv(self) -> str:
        headers = [
            "model",
            "condition",
            "query_id",
            "original_query",
            "refined_query",
            "precision_at_k",
            "recall_at_k",
            "map_score",
            "ndcg_at_k",
            "delta_precision_at_k",
            "delta_recall_at_k",
            "delta_map",
            "delta_ndcg_at_k",
            "qrel_overlap",
            "relevant_count",
            "retrieved_doc_ids",
            "failure_reasons",
        ]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=headers)
        writer.writeheader()
        for record in self.records:
            writer.writerow(
                {
                    "model": record.model,
                    "condition": record.condition,
                    "query_id": record.query_id,
                    "original_query": record.original_query,
                    "refined_query": record.refined_query,
                    "precision_at_k": f"{record.precision_at_k:.6f}",
                    "recall_at_k": f"{record.recall_at_k:.6f}",
                    "map_score": f"{record.map_score:.6f}",
                    "ndcg_at_k": f"{record.ndcg_at_k:.6f}",
                    "delta_precision_at_k": f"{record.delta_precision_at_k:.6f}",
                    "delta_recall_at_k": f"{record.delta_recall_at_k:.6f}",
                    "delta_map": f"{record.delta_map:.6f}",
                    "delta_ndcg_at_k": f"{record.delta_ndcg_at_k:.6f}",
                    "qrel_overlap": record.qrel_overlap,
                    "relevant_count": record.relevant_count,
                    "retrieved_doc_ids": "|".join(record.retrieved_doc_ids),
                    "failure_reasons": "|".join(record.failure_reasons),
                }
            )
        return buffer.getvalue()

    def save(self, output_dir: Path, prefix: str = "error_analysis") -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base = f"{prefix}_{stamp}"

        md_path = output_dir / f"{base}.md"
        csv_path = output_dir / f"{base}.csv"
        json_path = output_dir / f"{base}.json"

        md_path.write_text(self.to_markdown(), encoding="utf-8")
        csv_path.write_text(self.to_csv(), encoding="utf-8")
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"markdown": md_path, "csv": csv_path, "json": json_path}
