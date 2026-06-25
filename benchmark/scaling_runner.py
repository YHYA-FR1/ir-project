"""Document-scaling probe — indexing time, RAM, and query latency per checkpoint."""

from __future__ import annotations

import gc
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

import config
from dataset.loader import load_documents, load_queries
from preprocessing.preprocessing_manager import create_preprocessing_manager
from runtime.engine_runtime import build_retriever
from search_engine.search_service import SearchEngine


@dataclass
class ScalingCheckpointResult:
    """Metrics for one doc-limit checkpoint."""

    doc_limit: int
    doc_count: int
    query_count: int
    model: str
    load_documents_seconds: float
    indexing_seconds: float
    ram_before_mb: float
    ram_after_load_mb: float
    ram_after_index_mb: float
    avg_query_latency_ms: float
    p50_query_latency_ms: float
    p95_query_latency_ms: float
    total_query_seconds: float
    query_latencies_ms: list[float] = field(repr=False, default_factory=list)


@dataclass
class ScalingReport:
    """Full scaling run across all checkpoints."""

    results: list[ScalingCheckpointResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def run_scaling_checkpoint(
    *,
    doc_limit: int,
    query_limit: int,
    model: str = "tfidf",
    top_k: int = config.DEFAULT_TOP_K,
    dataset_name: str = config.DATASET_NAME,
    use_index_cache: bool = False,
    verbose: bool = True,
) -> ScalingCheckpointResult:
    """Measure load, index build, and per-query latency at one corpus size."""
    gc.collect()
    ram_before = _rss_mb()

    if verbose:
        print(f"\n--- Scaling checkpoint: {doc_limit:,} docs ---")

    t0 = time.monotonic()
    documents = load_documents(limit=doc_limit, dataset_name=dataset_name)
    queries = load_queries(limit=query_limit, dataset_name=dataset_name)
    load_seconds = time.monotonic() - t0
    ram_after_load = _rss_mb()

    if verbose:
        print(
            f"  Loaded {len(documents):,} docs, {len(queries)} queries "
            f"({load_seconds:.1f}s, RAM {ram_after_load:.0f} MB)"
        )

    preprocessing = create_preprocessing_manager("evaluation")

    t0 = time.monotonic()
    retriever = build_retriever(
        model,
        documents,
        preprocessing,
        dataset_name=dataset_name if use_index_cache else None,
        use_index_cache=use_index_cache,
    )
    indexing_seconds = time.monotonic() - t0
    ram_after_index = _rss_mb()

    if verbose:
        print(
            f"  Indexed ({indexing_seconds:.1f}s, RAM {ram_after_index:.0f} MB)"
        )

    engine = SearchEngine(retrievers={model: retriever})
    latencies_ms: list[float] = []
    t_queries = time.monotonic()

    for query in queries:
        t_q = time.monotonic()
        engine.search(query.text, model=model, top_k=top_k)
        latencies_ms.append((time.monotonic() - t_q) * 1000.0)

    total_query_seconds = time.monotonic() - t_queries
    avg_ms = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p50_ms = _percentile(latencies_ms, 50.0)
    p95_ms = _percentile(latencies_ms, 95.0)

    if verbose:
        print(
            f"  Queries: avg={avg_ms:.1f}ms p50={p50_ms:.1f}ms p95={p95_ms:.1f}ms "
            f"({total_query_seconds:.1f}s total)"
        )

    del engine, retriever, documents, queries, preprocessing
    gc.collect()

    return ScalingCheckpointResult(
        doc_limit=doc_limit,
        doc_count=doc_limit,
        query_count=len(latencies_ms),
        model=model,
        load_documents_seconds=load_seconds,
        indexing_seconds=indexing_seconds,
        ram_before_mb=ram_before,
        ram_after_load_mb=ram_after_load,
        ram_after_index_mb=ram_after_index,
        avg_query_latency_ms=avg_ms,
        p50_query_latency_ms=p50_ms,
        p95_query_latency_ms=p95_ms,
        total_query_seconds=total_query_seconds,
        query_latencies_ms=latencies_ms,
    )


def _to_markdown(report: ScalingReport) -> str:
    meta = report.metadata
    lines = [
        "# Benchmark Scaling Test",
        "",
        f"- **timestamp**: {meta.get('timestamp')}",
        f"- **dataset**: {meta.get('dataset_name')}",
        f"- **model**: {meta.get('model')}",
        f"- **query_limit**: {meta.get('query_limit')}",
        f"- **top_k**: {meta.get('top_k')}",
        f"- **index_cache**: {meta.get('use_index_cache')}",
        "",
        "| docs | load (s) | index (s) | RAM before (MB) | RAM after load (MB) | "
        "RAM after index (MB) | avg latency (ms) | p50 (ms) | p95 (ms) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.results:
        lines.append(
            f"| {row.doc_limit:,} | {row.load_documents_seconds:.1f} | "
            f"{row.indexing_seconds:.1f} | {row.ram_before_mb:.0f} | "
            f"{row.ram_after_load_mb:.0f} | {row.ram_after_index_mb:.0f} | "
            f"{row.avg_query_latency_ms:.1f} | {row.p50_query_latency_ms:.1f} | "
            f"{row.p95_query_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_scaling_study(
    *,
    doc_checkpoints: tuple[int, ...] | None = None,
    query_limit: int = 20,
    model: str = "tfidf",
    top_k: int = config.DEFAULT_TOP_K,
    dataset_name: str = config.DATASET_NAME,
    use_index_cache: bool = False,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> ScalingReport:
    """Run scaling probes at each doc checkpoint and save artifacts."""
    checkpoints = doc_checkpoints or config.SCALING_DOC_CHECKPOINTS
    out_dir = Path(output_dir or config.METRICS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report = ScalingReport(
        metadata={
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_name": dataset_name,
            "model": model,
            "query_limit": query_limit,
            "top_k": top_k,
            "use_index_cache": use_index_cache,
            "doc_checkpoints": list(checkpoints),
        }
    )

    if verbose:
        print("=== Benchmark Scaling Test ===")
        print(f"Dataset  : {dataset_name}")
        print(f"Model    : {model}")
        print(f"Queries  : {query_limit} per checkpoint")
        print(f"Checkpoints: {', '.join(f'{n:,}' for n in checkpoints)}")

    for doc_limit in checkpoints:
        result = run_scaling_checkpoint(
            doc_limit=doc_limit,
            query_limit=query_limit,
            model=model,
            top_k=top_k,
            dataset_name=dataset_name,
            use_index_cache=use_index_cache,
            verbose=verbose,
        )
        result.doc_count = min(doc_limit, result.doc_count)
        report.results.append(result)

    md_path = out_dir / f"scaling_{stamp}.md"
    json_path = out_dir / f"scaling_{stamp}.json"

    md_path.write_text(_to_markdown(report), encoding="utf-8")

    import json

    payload = {
        "metadata": report.metadata,
        "results": [
            {k: v for k, v in asdict(r).items() if k != "query_latencies_ms"}
            for r in report.results
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    report.artifact_paths = {"markdown": md_path, "json": json_path}

    if verbose:
        print("\n=== Scaling Summary ===")
        print(_to_markdown(report))
        print("Artifacts saved:")
        for label, path in report.artifact_paths.items():
            print(f"  {label}: {path}")

    return report
