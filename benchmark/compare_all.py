"""Aggregate full-scale evaluation artifacts into a comparative report."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


@dataclass
class ComparativeRow:
    model: str
    enable_prf: bool
    documents_indexed: int
    queries_evaluated: int
    map_at_k: float
    ndcg_at_k: float
    recall_at_k: float
    precision_at_k: float
    indexing_seconds: float | None = None
    ram_after_index_mb: float | None = None
    query_latency_avg_ms: float | None = None
    query_latency_p95_ms: float | None = None
    timestamp: str = ""
    source_file: str = ""


@dataclass
class ComparativeReport:
    rows: list[ComparativeRow] = field(default_factory=list)
    scaling_rows: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)


def _load_evaluation_artifacts(metrics_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for path in sorted(metrics_dir.glob("evaluation_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        payload["_source"] = str(path)
        artifacts.append(payload)
    return artifacts


def _load_scaling_artifacts(metrics_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(metrics_dir.glob("scaling_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for result in payload.get("results", []):
            result = dict(result)
            result["_source"] = str(path)
            rows.append(result)
    return rows


def _is_full_scale(meta: dict[str, Any]) -> bool:
    docs = meta.get("documents_indexed")
    queries = meta.get("queries_evaluated")
    doc_limit = meta.get("doc_limit")
    query_limit = meta.get("query_limit")
    if docs is not None and docs >= config.FULL_DOC_COUNT * 0.95:
        return True
    if doc_limit is None and query_limit == config.FULL_QUERY_LIMIT:
        return True
    if queries is not None and queries >= config.FULL_QUERY_LIMIT:
        return docs is not None and docs >= 1_000_000
    return False


def _artifact_to_row(payload: dict[str, Any]) -> ComparativeRow:
    meta = payload.get("metadata", {})
    metrics = payload.get("metrics", {})
    telemetry = meta.get("telemetry", {})
    return ComparativeRow(
        model=str(meta.get("model", "unknown")),
        enable_prf=bool(meta.get("enable_prf", False)),
        documents_indexed=int(meta.get("documents_indexed", 0)),
        queries_evaluated=int(meta.get("queries_evaluated", 0)),
        map_at_k=float(metrics.get("map_at_k", 0.0)),
        ndcg_at_k=float(metrics.get("ndcg_at_k", 0.0)),
        recall_at_k=float(metrics.get("recall_at_k", 0.0)),
        precision_at_k=float(metrics.get("precision_at_k", 0.0)),
        indexing_seconds=telemetry.get("indexing_seconds"),
        ram_after_index_mb=telemetry.get("ram_after_index_mb"),
        query_latency_avg_ms=telemetry.get("query_latency_avg_ms"),
        query_latency_p95_ms=telemetry.get("query_latency_p95_ms"),
        timestamp=str(meta.get("timestamp", "")),
        source_file=str(payload.get("_source", "")),
    )


def _latest_per_model(rows: list[ComparativeRow]) -> list[ComparativeRow]:
    """Keep the newest artifact per (model, enable_prf) pair."""
    best: dict[tuple[str, bool], ComparativeRow] = {}
    for row in rows:
        key = (row.model, row.enable_prf)
        current = best.get(key)
        if current is None or row.timestamp > current.timestamp:
            best[key] = row
    return sorted(best.values(), key=lambda r: (r.model, r.enable_prf))


def _to_markdown(report: ComparativeReport) -> str:
    meta = report.metadata
    lines = [
        "# Comparative Full-Scale Report",
        "",
        f"- **generated**: {meta.get('timestamp')}",
        f"- **dataset**: {meta.get('dataset_name')}",
        f"- **full doc target**: {config.FULL_DOC_COUNT:,}",
        f"- **full query target**: {config.FULL_QUERY_LIMIT:,}",
        "",
        "## Model Comparison (latest full-scale runs)",
        "",
        "| model | PRF | docs | queries | MAP | nDCG | Recall | "
        "index (s) | RAM (MB) | avg latency (ms) | p95 (ms) |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]
    for row in report.rows:
        lines.append(
            f"| {row.model} | {'yes' if row.enable_prf else 'no'} | "
            f"{row.documents_indexed:,} | {row.queries_evaluated:,} | "
            f"{row.map_at_k:.4f} | {row.ndcg_at_k:.4f} | {row.recall_at_k:.4f} | "
            f"{row.indexing_seconds or 'n/a'} | {row.ram_after_index_mb or 'n/a'} | "
            f"{row.query_latency_avg_ms or 'n/a'} | {row.query_latency_p95_ms or 'n/a'} |"
        )

    if report.scaling_rows:
        lines.extend(
            [
                "",
                "## Scaling Latency Curve",
                "",
                "| docs | model | index (s) | RAM (MB) | avg latency (ms) | p95 (ms) |",
                "| ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sorted(report.scaling_rows, key=lambda r: r.get("doc_limit", 0)):
            lines.append(
                f"| {row.get('doc_limit', 0):,} | {row.get('model', 'n/a')} | "
                f"{row.get('indexing_seconds', 'n/a')} | {row.get('ram_after_index_mb', 'n/a')} | "
                f"{row.get('avg_query_latency_ms', 'n/a')} | {row.get('p95_query_latency_ms', 'n/a')} |"
            )
    lines.append("")
    return "\n".join(lines)


def generate_comparative_report(
    *,
    metrics_dir: Path | None = None,
    output_dir: Path | None = None,
    full_scale_only: bool = True,
    verbose: bool = True,
) -> ComparativeReport:
    """Scan evaluation + scaling artifacts and write a comparative report."""
    in_dir = Path(metrics_dir or config.METRICS_DIR)
    out_dir = Path(output_dir or config.METRICS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifacts = _load_evaluation_artifacts(in_dir)
    rows: list[ComparativeRow] = []
    for payload in artifacts:
        meta = payload.get("metadata", {})
        if full_scale_only and not _is_full_scale(meta):
            continue
        rows.append(_artifact_to_row(payload))

    report = ComparativeReport(
        rows=_latest_per_model(rows),
        scaling_rows=_load_scaling_artifacts(in_dir),
        metadata={
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_name": config.DATASET_NAME,
            "artifacts_scanned": len(artifacts),
            "full_scale_rows": len(rows),
        },
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"comparative_{stamp}.md"
    json_path = out_dir / f"comparative_{stamp}.json"
    md_path.write_text(_to_markdown(report), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "metadata": report.metadata,
                "rows": [row.__dict__ for row in report.rows],
                "scaling_rows": report.scaling_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report.artifact_paths = {"markdown": md_path, "json": json_path}

    if verbose:
        print("=== Comparative Report ===")
        print(_to_markdown(report))
        print("Artifacts saved:")
        for label, path in report.artifact_paths.items():
            print(f"  {label}: {path}")

    return report
