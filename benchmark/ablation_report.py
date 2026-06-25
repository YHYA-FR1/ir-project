"""Ablation report generation, deltas, and export."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import config
from benchmark.ablation_config import ABLATION_STAGE_ORDER, AblationConditionName

_METRIC_KEYS = ("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k")
AblationRunStatus = Literal["success", "partial", "unsupported", "failed"]


@dataclass
class AblationRow:
    """Metrics for one model under one ablation condition."""

    condition: AblationConditionName
    model: str
    precision_at_k: float
    recall_at_k: float
    map_at_k: float
    ndcg_at_k: float
    query_count: int
    doc_count: int
    status: AblationRunStatus
    notes: str = ""
    enabled_phases: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    failed_queries: int = 0

    def metrics_dict(self) -> dict[str, float]:
        return {
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "map_at_k": self.map_at_k,
            "ndcg_at_k": self.ndcg_at_k,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AblationDelta:
    """Metric delta between two ablation conditions for one model."""

    model: str
    from_condition: AblationConditionName
    to_condition: AblationConditionName
    precision_at_k_delta: float
    recall_at_k_delta: float
    map_at_k_delta: float
    ndcg_at_k_delta: float
    comparison_label: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AblationFinding:
    """Honest interpretation of one stage transition for one model."""

    model: str
    transition: str
    improved_metrics: list[str]
    degraded_metrics: list[str]
    unchanged_metrics: list[str]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AblationReport:
    """Full ablation study output."""

    rows: list[AblationRow] = field(default_factory=list)
    deltas: list[AblationDelta] = field(default_factory=list)
    findings: list[AblationFinding] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "rows": [row.to_dict() for row in self.rows],
            "deltas": [delta.to_dict() for delta in self.deltas],
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def best_condition_per_model(self) -> dict[str, AblationConditionName]:
        """Return the condition with highest MAP per model (successful runs only)."""
        best: dict[str, tuple[float, AblationConditionName]] = {}
        for row in self.rows:
            if row.status not in ("success", "partial"):
                continue
            current = best.get(row.model)
            if current is None or row.map_at_k > current[0]:
                best[row.model] = (row.map_at_k, row.condition)
        return {model: cond for model, (_, cond) in best.items()}

    def to_markdown(self) -> str:
        meta = self.metadata
        lines = [
            "# Query Refinement Ablation Study",
            "",
            f"Generated: {meta.get('timestamp', 'n/a')}",
            f"Dataset: {meta.get('dataset_name', config.DATASET_NAME)}",
            f"doc_limit={meta.get('doc_limit')}, "
            f"query_limit={meta.get('query_limit')}, top_k={meta.get('top_k')}",
            f"seed={meta.get('seed')}",
            "",
            "## Results",
            "",
            "| condition | model | precision_at_k | recall_at_k | map_at_k | ndcg_at_k | "
            "query_count | doc_count | status | notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in self.rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row.condition,
                        row.model,
                        f"{row.precision_at_k:.4f}",
                        f"{row.recall_at_k:.4f}",
                        f"{row.map_at_k:.4f}",
                        f"{row.ndcg_at_k:.4f}",
                        str(row.query_count),
                        str(row.doc_count),
                        row.status,
                        row.notes.replace("|", "/"),
                    ]
                )
                + " |"
            )

        lines.extend(["", "## Stage Deltas", ""])
        if self.deltas:
            lines.append(
                "| model | transition | ΔP@k | ΔR@k | ΔMAP | ΔnDCG |",
            )
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for delta in self.deltas:
                lines.append(
                    f"| {delta.model} | {delta.comparison_label} | "
                    f"{delta.precision_at_k_delta:+.4f} | "
                    f"{delta.recall_at_k_delta:+.4f} | "
                    f"{delta.map_at_k_delta:+.4f} | "
                    f"{delta.ndcg_at_k_delta:+.4f} |"
                )
        else:
            lines.append("_No deltas computed._")

        lines.extend(["", "## Honest Findings", ""])
        if self.findings:
            for finding in self.findings:
                lines.append(f"### {finding.model}: {finding.transition}")
                lines.append(finding.summary)
                if finding.improved_metrics:
                    lines.append(f"- Improved: {', '.join(finding.improved_metrics)}")
                if finding.degraded_metrics:
                    lines.append(f"- Degraded: {', '.join(finding.degraded_metrics)}")
                if finding.unchanged_metrics:
                    lines.append(f"- Unchanged: {', '.join(finding.unchanged_metrics)}")
                lines.append("")
        else:
            lines.append("_No findings generated._")

        best = self.best_condition_per_model()
        if best:
            lines.extend(["## Best Condition per Model (by MAP)", ""])
            for model, condition in sorted(best.items()):
                lines.append(f"- **{model}**: `{condition}`")

        return "\n".join(lines)

    def to_csv(self) -> str:
        headers = [
            "condition",
            "model",
            "precision_at_k",
            "recall_at_k",
            "map_at_k",
            "ndcg_at_k",
            "query_count",
            "doc_count",
            "status",
            "notes",
            "enabled_phases",
        ]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=headers)
        writer.writeheader()
        for row in self.rows:
            payload = row.to_dict()
            payload["enabled_phases"] = ",".join(row.enabled_phases)
            writer.writerow({key: payload[key] for key in headers})
        return buffer.getvalue()

    def save(self, output_dir: Path, prefix: str = "ablation") -> dict[str, Path]:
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


def compute_stage_deltas(rows: list[AblationRow]) -> list[AblationDelta]:
    """Compute sequential stage deltas and baseline deltas per model."""
    by_model: dict[str, dict[AblationConditionName, AblationRow]] = {}
    for row in rows:
        if row.status == "failed":
            continue
        by_model.setdefault(row.model, {})[row.condition] = row

    deltas: list[AblationDelta] = []
    for model, condition_rows in sorted(by_model.items()):
        ordered = [name for name in ABLATION_STAGE_ORDER if name in condition_rows]
        for index in range(1, len(ordered)):
            prev_name = ordered[index - 1]
            curr_name = ordered[index]
            prev_row = condition_rows[prev_name]
            curr_row = condition_rows[curr_name]
            deltas.append(
                _make_delta(
                    model,
                    prev_row,
                    curr_row,
                    comparison_label=f"{curr_name} − {prev_name}",
                )
            )
        if "baseline" in condition_rows:
            baseline = condition_rows["baseline"]
            for name in ordered:
                if name == "baseline":
                    continue
                deltas.append(
                    _make_delta(
                        model,
                        baseline,
                        condition_rows[name],
                        comparison_label=f"{name} − baseline",
                    )
                )
    return deltas


def _make_delta(
    model: str,
    from_row: AblationRow,
    to_row: AblationRow,
    *,
    comparison_label: str,
) -> AblationDelta:
    from_metrics = from_row.metrics_dict()
    to_metrics = to_row.metrics_dict()
    return AblationDelta(
        model=model,
        from_condition=from_row.condition,
        to_condition=to_row.condition,
        precision_at_k_delta=to_metrics["precision_at_k"] - from_metrics["precision_at_k"],
        recall_at_k_delta=to_metrics["recall_at_k"] - from_metrics["recall_at_k"],
        map_at_k_delta=to_metrics["map_at_k"] - from_metrics["map_at_k"],
        ndcg_at_k_delta=to_metrics["ndcg_at_k"] - from_metrics["ndcg_at_k"],
        comparison_label=comparison_label,
    )


def _is_sequential_stage_delta(delta: AblationDelta) -> bool:
    """True when *to_condition* is the immediate next stage after *from_condition*."""
    try:
        from_index = ABLATION_STAGE_ORDER.index(delta.from_condition)
        to_index = ABLATION_STAGE_ORDER.index(delta.to_condition)
    except ValueError:
        return False
    return to_index == from_index + 1


def generate_honest_findings(
    rows: list[AblationRow],
    deltas: list[AblationDelta],
) -> list[AblationFinding]:
    """Produce stage-transition summaries without overstating improvements."""
    findings: list[AblationFinding] = []
    stage_deltas = [delta for delta in deltas if _is_sequential_stage_delta(delta)]

    for delta in stage_deltas:
        improved: list[str] = []
        degraded: list[str] = []
        unchanged: list[str] = []
        for key, label in (
            ("precision_at_k_delta", "P@k"),
            ("recall_at_k_delta", "R@k"),
            ("map_at_k_delta", "MAP"),
            ("ndcg_at_k_delta", "nDCG"),
        ):
            value = getattr(delta, key)
            if abs(value) < 1e-9:
                unchanged.append(label)
            elif value > 0:
                improved.append(f"{label} ({value:+.4f})")
            else:
                degraded.append(f"{label} ({value:+.4f})")

        if improved and not degraded:
            summary = (
                f"**{delta.comparison_label}** shows improvement on all changed metrics."
            )
        elif degraded and not improved:
            summary = (
                f"**{delta.comparison_label}** does **not** improve retrieval; "
                "metrics decreased or noise was introduced."
            )
        elif improved and degraded:
            summary = (
                f"**{delta.comparison_label}** is mixed: some metrics improved, "
                "others degraded."
            )
        else:
            summary = f"**{delta.comparison_label}** produced no measurable metric change."

        to_row = next(
            (r for r in rows if r.model == delta.model and r.condition == delta.to_condition),
            None,
        )
        if to_row is not None and to_row.status == "partial":
            summary += f" Note: run was partial ({to_row.notes})."
        if to_row is not None and to_row.status == "unsupported":
            summary += f" Note: condition unsupported ({to_row.notes})."

        findings.append(
            AblationFinding(
                model=delta.model,
                transition=delta.comparison_label,
                improved_metrics=improved,
                degraded_metrics=degraded,
                unchanged_metrics=unchanged,
                summary=summary,
            )
        )
    return findings


def metrics_are_valid(metrics: dict[str, float]) -> bool:
    if set(metrics.keys()) != set(_METRIC_KEYS):
        return False
    return all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in metrics.values())
