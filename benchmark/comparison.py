"""Comparison table generation and export for benchmark results."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


@dataclass
class BenchmarkRow:
    """Single row in the model comparison table."""

    model: str
    mode: str
    precision_at_k: float
    recall_at_k: float
    map_at_k: float
    ndcg_at_k: float
    query_count: int
    doc_count: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonTable:
    """Aggregated benchmark comparison across models and conditions."""

    rows: list[BenchmarkRow] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, row: BenchmarkRow) -> None:
        self.rows.append(row)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "rows": [row.to_dict() for row in self.rows],
        }

    def to_markdown(self) -> str:
        headers = [
            "model",
            "mode",
            "precision_at_k",
            "recall_at_k",
            "map_at_k",
            "ndcg_at_k",
            "query_count",
            "doc_count",
            "notes",
        ]
        lines = [
            "## IR Benchmark Comparison",
            "",
            f"Generated: {self.metadata.get('timestamp', 'n/a')}",
            f"Dataset: {self.metadata.get('dataset_name', config.DATASET_NAME)}",
            f"doc_limit={self.metadata.get('doc_limit')}, "
            f"query_limit={self.metadata.get('query_limit')}, "
            f"top_k={self.metadata.get('top_k')}",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in self.rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row.model,
                        row.mode,
                        f"{row.precision_at_k:.4f}",
                        f"{row.recall_at_k:.4f}",
                        f"{row.map_at_k:.4f}",
                        f"{row.ndcg_at_k:.4f}",
                        str(row.query_count),
                        str(row.doc_count),
                        row.notes.replace("|", "/"),
                    ]
                )
                + " |"
            )
        return "\n".join(lines)

    def to_csv(self) -> str:
        headers = [
            "model",
            "mode",
            "precision_at_k",
            "recall_at_k",
            "map_at_k",
            "ndcg_at_k",
            "query_count",
            "doc_count",
            "notes",
        ]
        import io

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=headers)
        writer.writeheader()
        for row in self.rows:
            writer.writerow(row.to_dict())
        return buffer.getvalue()

    def save(self, output_dir: Path, prefix: str = "benchmark") -> dict[str, Path]:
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
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        return {"markdown": md_path, "csv": csv_path, "json": json_path}
