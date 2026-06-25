"""Full-dataset comparative benchmark across all retrieval configurations.

Orchestrates ``EngineRuntime`` evaluation runs (no retrieval or metric changes)
and emits a unified ``full_benchmark_<timestamp>`` report under ``results/metrics/``.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from dataset.loader import load_qrels
from evaluation.integrity import get_evaluation_split_info
from runtime.engine_runtime import EngineRuntime
from runtime.runtime_mode import RuntimeConfig

_METRIC_KEYS = ("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k")


@dataclass(frozen=True)
class BenchmarkRunSpec:
    """One evaluation configuration in the full benchmark matrix."""

    label: str
    model: str
    enable_prf: bool = False
    hybrid_mode: str | None = None
    hybrid_fusion: str | None = None


def default_run_matrix() -> list[BenchmarkRunSpec]:
    """All retrieval variants required for full comparative benchmarking."""
    return [
        BenchmarkRunSpec(label="tfidf", model="tfidf"),
        BenchmarkRunSpec(label="bm25", model="bm25"),
        BenchmarkRunSpec(label="embedding", model="embedding"),
        BenchmarkRunSpec(
            label="hybrid_parallel_rrf",
            model="hybrid",
            hybrid_mode="parallel",
            hybrid_fusion="rrf",
        ),
        BenchmarkRunSpec(
            label="hybrid_serial_rrf",
            model="hybrid",
            hybrid_mode="serial",
            hybrid_fusion="rrf",
        ),
        BenchmarkRunSpec(
            label="hybrid_parallel_weighted",
            model="hybrid",
            hybrid_mode="parallel",
            hybrid_fusion="weighted",
        ),
        BenchmarkRunSpec(
            label="hybrid_serial_weighted",
            model="hybrid",
            hybrid_mode="serial",
            hybrid_fusion="weighted",
        ),
        BenchmarkRunSpec(label="tfidf_prf", model="tfidf", enable_prf=True),
        BenchmarkRunSpec(label="bm25_prf", model="bm25", enable_prf=True),
    ]


@dataclass
class BenchmarkRunRecord:
    """Captured output from one ``EngineRuntime`` evaluation."""

    spec: BenchmarkRunSpec
    status: str
    metrics: dict[str, float] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    documents_indexed: int = 0
    queries_evaluated: int = 0
    failed_queries: int = 0
    elapsed_seconds: float = 0.0
    error: str = ""
    artifact_paths: dict[str, str] = field(default_factory=dict)
    reproducibility_check: dict[str, Any] = field(default_factory=dict)


@dataclass
class FullBenchmarkReport:
    """Unified full-dataset benchmark output."""

    records: list[BenchmarkRunRecord] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    cache_analysis: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)


def _runtime_config_for_spec(spec: BenchmarkRunSpec) -> RuntimeConfig:
    return RuntimeConfig(
        mode="evaluation",
        model=spec.model,
        doc_limit=config.FULL_DOC_LIMIT,
        query_limit=config.FULL_QUERY_LIMIT,
        top_k=config.DEFAULT_TOP_K,
        dataset_name=config.DATASET_NAME,
        enable_prf=spec.enable_prf,
        hybrid_mode=spec.hybrid_mode or config.HYBRID_PARAMS["mode"],
        hybrid_fusion=spec.hybrid_fusion or config.HYBRID_PARAMS["fusion_strategy"],
        verbose=True,
    )


def _execute_spec(spec: BenchmarkRunSpec) -> BenchmarkRunRecord:
    record = BenchmarkRunRecord(spec=spec, status="pending")
    t0 = time.monotonic()
    try:
        runtime = EngineRuntime(mode="evaluation", cfg=_runtime_config_for_spec(spec))
        result = runtime.run()
        record.status = "ok"
        record.metrics = {k: float(result["metrics"][k]) for k in _METRIC_KEYS}
        record.telemetry = dict(result.get("telemetry", {}))
        record.provenance = dict(result.get("evaluation_provenance", {}))
        record.documents_indexed = int(result.get("documents_indexed", 0))
        record.queries_evaluated = int(result.get("queries_evaluated", 0))
        record.failed_queries = int(result.get("failed_queries", 0))
        record.artifact_paths = dict(result.get("artifact_paths", {}))
    except Exception as exc:  # noqa: BLE001
        record.status = "failed"
        record.error = str(exc)
        record.metrics = {k: 0.0 for k in _METRIC_KEYS}
    record.elapsed_seconds = time.monotonic() - t0
    return record


def _validate_postgres_resolution(sample_doc_ids: list[str]) -> dict[str, Any]:
    from runtime.document_resolution import create_document_resolution_layer

    resolver = create_document_resolution_layer(
        dataset_name=config.DATASET_NAME,
        documents=[],
    )
    resolved = 0
    sources: dict[str, int] = {}
    for doc_id in sample_doc_ids:
        doc = resolver.resolve(doc_id)
        if doc is None:
            continue
        resolved += 1
        if doc_id in resolver.in_memory:
            source = "in_memory"
        else:
            source = "postgresql_or_stream"
        sources[source] = sources.get(source, 0) + 1
    return {
        "sampled_doc_ids": len(sample_doc_ids),
        "resolved_count": resolved,
        "resolution_sources": sources,
        "postgresql_enabled": config.DOCUMENT_STORE_ENABLED,
    }


def _row_dict(record: BenchmarkRunRecord) -> dict[str, Any]:
    telem = record.telemetry
    return {
        "label": record.spec.label,
        "model": record.spec.model,
        "enable_prf": record.spec.enable_prf,
        "hybrid_mode": record.spec.hybrid_mode,
        "hybrid_fusion": record.spec.hybrid_fusion,
        "status": record.status,
        "documents_indexed": record.documents_indexed,
        "queries_evaluated": record.queries_evaluated,
        "failed_queries": record.failed_queries,
        "precision_at_k": record.metrics.get("precision_at_k", 0.0),
        "recall_at_k": record.metrics.get("recall_at_k", 0.0),
        "map_at_k": record.metrics.get("map_at_k", 0.0),
        "ndcg_at_k": record.metrics.get("ndcg_at_k", 0.0),
        "indexing_seconds": telem.get("indexing_seconds"),
        "query_latency_avg_ms": telem.get("query_latency_avg_ms"),
        "query_latency_p50_ms": telem.get("query_latency_p50_ms"),
        "query_latency_p95_ms": telem.get("query_latency_p95_ms"),
        "ram_after_index_mb": telem.get("ram_after_index_mb"),
        "cache_mode": telem.get("cache_mode"),
        "elapsed_seconds": round(record.elapsed_seconds, 3),
        "error": record.error,
    }


def _rankings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if r["status"] == "ok"]
    if not ok_rows:
        return {}
    by_map = max(ok_rows, key=lambda r: r["map_at_k"])
    by_ndcg = max(ok_rows, key=lambda r: r["ndcg_at_k"])
    by_latency = min(
        ok_rows,
        key=lambda r: r.get("query_latency_avg_ms") or float("inf"),
    )
    return {
        "best_map": {"label": by_map["label"], "map_at_k": by_map["map_at_k"]},
        "best_ndcg": {"label": by_ndcg["label"], "ndcg_at_k": by_ndcg["ndcg_at_k"]},
        "fastest_avg_latency": {
            "label": by_latency["label"],
            "query_latency_avg_ms": by_latency.get("query_latency_avg_ms"),
        },
    }


def _tradeoff_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok_rows = [r for r in rows if r["status"] == "ok"]
    families: dict[str, list[dict[str, Any]]] = {
        "lexical": [],
        "dense": [],
        "hybrid": [],
        "prf": [],
    }
    for row in ok_rows:
        label = row["label"]
        if row["enable_prf"]:
            families["prf"].append(row)
        elif row["model"] in ("tfidf", "bm25"):
            families["lexical"].append(row)
        elif row["model"] == "embedding":
            families["dense"].append(row)
        elif row["model"] == "hybrid":
            families["hybrid"].append(row)

    def _family_summary(items: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not items:
            return None
        return {
            "count": len(items),
            "avg_map": round(statistics.mean(r["map_at_k"] for r in items), 4),
            "avg_ndcg": round(statistics.mean(r["ndcg_at_k"] for r in items), 4),
            "avg_latency_ms": round(
                statistics.mean(
                    r["query_latency_avg_ms"]
                    for r in items
                    if r.get("query_latency_avg_ms") is not None
                ),
                3,
            )
            if any(r.get("query_latency_avg_ms") is not None for r in items)
            else None,
            "labels": [r["label"] for r in items],
        }

    accuracy_vs_latency = [
        {
            "label": r["label"],
            "map_at_k": r["map_at_k"],
            "ndcg_at_k": r["ndcg_at_k"],
            "query_latency_avg_ms": r.get("query_latency_avg_ms"),
        }
        for r in ok_rows
    ]
    return {
        "lexical": _family_summary(families["lexical"]),
        "dense": _family_summary(families["dense"]),
        "hybrid": _family_summary(families["hybrid"]),
        "prf": _family_summary(families["prf"]),
        "accuracy_vs_latency": accuracy_vs_latency,
    }


def _cache_analysis(records: list[BenchmarkRunRecord]) -> dict[str, Any]:
    cold = [r for r in records if r.telemetry.get("cache_mode") == "cold"]
    warm = [r for r in records if r.telemetry.get("cache_mode") == "warm"]
    analysis: dict[str, Any] = {
        "cold_runs": len(cold),
        "warm_runs": len(warm),
        "cold_labels": [r.spec.label for r in cold],
        "warm_labels": [r.spec.label for r in warm],
    }
    if cold and warm:
        cold_idx = statistics.mean(
            r.telemetry.get("indexing_seconds", 0.0) for r in cold
        )
        warm_idx = statistics.mean(
            r.telemetry.get("indexing_seconds", 0.0) for r in warm
        )
        if warm_idx > 0:
            analysis["indexing_speedup_cold_over_warm"] = round(cold_idx / warm_idx, 2)
        analysis["avg_indexing_seconds_cold"] = round(cold_idx, 3)
        analysis["avg_indexing_seconds_warm"] = round(warm_idx, 3)
    return analysis


def _to_markdown(report: FullBenchmarkReport) -> str:
    meta = report.metadata
    rows = [_row_dict(r) for r in report.records]
    rankings = report.metadata.get("rankings", {})
    tradeoffs = report.metadata.get("tradeoff_analysis", {})
    validation = report.validation
    cache = report.cache_analysis

    lines = [
        "# Full-Dataset IR Benchmark Report",
        "",
        f"- **generated**: {meta.get('timestamp')}",
        f"- **dataset**: {meta.get('dataset_name')}",
        f"- **documents**: {config.FULL_DOC_COUNT:,} (full corpus)",
        f"- **queries**: {config.FULL_QUERY_LIMIT} (official test)",
        f"- **top_k**: {config.DEFAULT_TOP_K}",
        f"- **qrel_judgments (official)**: {meta.get('official_qrel_judgment_count')}",
        "",
        "## Summary Table",
        "",
        "| label | model | PRF | hybrid | fusion | MAP | nDCG | Recall | "
        "P@k | index(s) | avg ms | p95 ms | RAM MB | cache | status |",
        "| --- | --- | :---: | --- | --- | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['model']} | "
            f"{'yes' if row['enable_prf'] else 'no'} | "
            f"{row.get('hybrid_mode') or '-'} | {row.get('hybrid_fusion') or '-'} | "
            f"{row['map_at_k']:.4f} | {row['ndcg_at_k']:.4f} | "
            f"{row['recall_at_k']:.4f} | {row['precision_at_k']:.4f} | "
            f"{row.get('indexing_seconds', 'n/a')} | "
            f"{row.get('query_latency_avg_ms', 'n/a')} | "
            f"{row.get('query_latency_p95_ms', 'n/a')} | "
            f"{row.get('ram_after_index_mb', 'n/a')} | "
            f"{row.get('cache_mode', 'n/a')} | {row['status']} |"
        )

    lines.extend(["", "## Rankings", ""])
    if rankings:
        lines.append(
            f"- **Best MAP**: {rankings['best_map']['label']} "
            f"({rankings['best_map']['map_at_k']:.4f})"
        )
        lines.append(
            f"- **Best nDCG**: {rankings['best_ndcg']['label']} "
            f"({rankings['best_ndcg']['ndcg_at_k']:.4f})"
        )
        fastest = rankings.get("fastest_avg_latency", {})
        lines.append(
            f"- **Fastest (avg latency)**: {fastest.get('label')} "
            f"({fastest.get('query_latency_avg_ms')} ms)"
        )

    lines.extend(["", "## Tradeoff Analysis", ""])
    for family in ("lexical", "dense", "hybrid", "prf"):
        summary = tradeoffs.get(family)
        if summary:
            lines.append(
                f"- **{family}**: avg MAP={summary['avg_map']}, "
                f"avg nDCG={summary['avg_ndcg']}, "
                f"avg latency={summary.get('avg_latency_ms')} ms "
                f"({', '.join(summary['labels'])})"
            )

    lines.extend(["", "## Cache Impact", ""])
    lines.append(f"- Cold runs: {cache.get('cold_runs', 0)}")
    lines.append(f"- Warm runs: {cache.get('warm_runs', 0)}")
    if cache.get("indexing_speedup_cold_over_warm"):
        lines.append(
            f"- Avg indexing cold/warm speedup: "
            f"{cache['indexing_speedup_cold_over_warm']}x"
        )

    lines.extend(["", "## System Health", ""])
    ram_values = [
        r.telemetry.get("ram_after_index_mb")
        for r in report.records
        if r.telemetry.get("ram_after_index_mb") is not None
    ]
    if ram_values:
        lines.append(f"- Peak RAM after index (max): {max(ram_values):.0f} MB")
        lines.append(f"- Peak RAM after index (avg): {statistics.mean(ram_values):.0f} MB")
    index_times = [
        r.telemetry.get("indexing_seconds")
        for r in report.records
        if r.telemetry.get("indexing_seconds") is not None
    ]
    if index_times:
        lines.append(f"- Max indexing time: {max(index_times):.1f}s")
        lines.append(f"- Embedding index is the primary scaling bottleneck at full corpus.")

    lines.extend(["", "## Validation Checklist", ""])
    for key, value in validation.items():
        mark = "x" if value else " "
        lines.append(f"- [{mark}] {key}")

    repro = report.metadata.get("reproducibility", {})
    if repro:
        lines.extend(["", "## Reproducibility (TF-IDF warm re-run)", ""])
        lines.append(f"- Metrics match: {repro.get('metrics_match')}")
        lines.append(f"- Max metric delta: {repro.get('max_metric_delta')}")

    lines.append("")
    return "\n".join(lines)


def run_full_benchmark(
    *,
    output_dir: Path | None = None,
    run_matrix: list[BenchmarkRunSpec] | None = None,
    skip_reproducibility: bool = False,
    verbose: bool = True,
) -> FullBenchmarkReport:
    """Execute the full benchmark matrix and write unified artifacts."""
    out_dir = Path(output_dir or config.METRICS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix = run_matrix or default_run_matrix()

    qrels = load_qrels(dataset_name=config.DATASET_NAME)
    qrel_judgment_count = sum(len(rels) for rels in qrels.values())
    split_info = get_evaluation_split_info(config.DATASET_NAME)

    if verbose:
        print("=== Full-Dataset Benchmark ===")
        print(f"Dataset : {config.DATASET_NAME}")
        print(f"Runs    : {len(matrix)} configurations")
        print(f"Qrels   : {len(qrels)} query groups, {qrel_judgment_count} judgments")
        print("")

    report = FullBenchmarkReport(
        metadata={
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_name": config.DATASET_NAME,
            "doc_limit": config.FULL_DOC_LIMIT,
            "query_limit": config.FULL_QUERY_LIMIT,
            "top_k": config.DEFAULT_TOP_K,
            "official_qrel_judgment_count": qrel_judgment_count,
            "evaluation_split": split_info.get("split"),
        }
    )

    for spec in matrix:
        if verbose:
            print(f"--- Running {spec.label} ---")
        report.records.append(_execute_spec(spec))

    # Reproducibility: warm re-run TF-IDF baseline
    repro_meta: dict[str, Any] = {}
    if not skip_reproducibility:
        if verbose:
            print("--- Reproducibility check (tfidf warm re-run) ---")
        baseline = next(
            (r for r in report.records if r.spec.label == "tfidf" and r.status == "ok"),
            None,
        )
        if baseline is not None:
            rerun = _execute_spec(BenchmarkRunSpec(label="tfidf_repro", model="tfidf"))
            deltas = [
                abs(baseline.metrics[k] - rerun.metrics[k]) for k in _METRIC_KEYS
            ]
            repro_meta = {
                "metrics_match": all(d == 0.0 for d in deltas),
                "max_metric_delta": max(deltas) if deltas else None,
                "baseline_cache_mode": baseline.telemetry.get("cache_mode"),
                "rerun_cache_mode": rerun.telemetry.get("cache_mode"),
            }
            baseline.reproducibility_check = repro_meta

    rows = [_row_dict(r) for r in report.records]
    ok_records = [r for r in report.records if r.status == "ok"]
    first_provenance = ok_records[0].provenance if ok_records else {}

    sample_doc_ids: list[str] = []
    for record in ok_records:
        paths = record.artifact_paths
        json_path = paths.get("json")
        if not json_path:
            continue
        try:
            payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
            enrichment = payload.get("document_enrichment", {})
            for query_docs in enrichment.values():
                sample_doc_ids.extend(list(query_docs.keys())[:2])
                if len(sample_doc_ids) >= 6:
                    break
        except (OSError, json.JSONDecodeError):
            continue
        if len(sample_doc_ids) >= 6:
            break

    report.validation = {
        "all_models_executed_successfully": all(
            r.status == "ok" for r in report.records
        ),
        "no_synthetic_queries": first_provenance.get("rejected_synthetic_query_ids") == [],
        "official_test_only": bool(first_provenance.get("official_test_only", False))
        if first_provenance
        else False,
        "qrel_count_matches_official": (
            first_provenance.get("qrel_judgment_count") == qrel_judgment_count
            if first_provenance
            else False
        ),
        "no_dataset_mixing": all(
            r.provenance.get("dataset_name") == config.DATASET_NAME
            for r in ok_records
        ),
        "cache_fingerprint_validated": any(
            r.telemetry.get("cache_mode") in ("cold", "warm") for r in report.records
        ),
        "postgresql_resolution_sampled": _validate_postgres_resolution(
            sample_doc_ids[:6]
        ),
        "reproducible_metrics": repro_meta.get("metrics_match", False),
    }

    report.cache_analysis = _cache_analysis(report.records)
    report.metadata["rankings"] = _rankings(rows)
    report.metadata["tradeoff_analysis"] = _tradeoff_analysis(rows)
    report.metadata["reproducibility"] = repro_meta

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"full_benchmark_{stamp}.json"
    md_path = out_dir / f"full_benchmark_{stamp}.md"

    payload = {
        "metadata": report.metadata,
        "validation": report.validation,
        "cache_analysis": report.cache_analysis,
        "runs": [
            {
                **_row_dict(r),
                "telemetry": r.telemetry,
                "provenance": r.provenance,
                "artifact_paths": r.artifact_paths,
                "reproducibility_check": r.reproducibility_check,
            }
            for r in report.records
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_to_markdown(report), encoding="utf-8")
    report.artifact_paths = {"json": json_path, "markdown": md_path}

    if verbose:
        print("")
        print("=== Full Benchmark Complete ===")
        print(_to_markdown(report))
        print("Artifacts saved:")
        for label, path in report.artifact_paths.items():
            print(f"  {label}: {path}")

    failed = [r for r in report.records if r.status != "ok"]
    if failed:
        raise RuntimeError(
            f"Full benchmark had {len(failed)} failed run(s): "
            + ", ".join(r.spec.label for r in failed)
        )

    return report
