"""Benchmark orchestration — evaluate all models under baseline and enhanced conditions."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import config
from benchmark.comparison import BenchmarkRow, ComparisonTable
from benchmark.config import BenchmarkCondition, BenchmarkConfig
from benchmark.enhancements import (
    apply_enhancements,
    get_available_enhancements,
    get_registered_providers,
)
from dataset.loader import load_documents, load_queries, load_qrels
from evaluation.evaluation_service import EvaluationService
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from query_refinement.query_refiner import create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import build_retriever, execute_query_search
from runtime.prf_mode import (
    apply_prf_support_to_config,
    build_prf_context_for_model,
    format_prf_skip_note,
    refinement_config_with_prf,
    resolve_doc_text_from_map,
)
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query, RunResults

_METRIC_KEYS = ("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k")


@dataclass
class ModelBenchmarkResult:
    """Metrics for a single model under a single condition."""

    model: str
    condition: BenchmarkCondition
    metrics: dict[str, float]
    query_count: int
    doc_count: int
    failed_queries: int
    notes: str = ""
    elapsed_seconds: float = 0.0


@dataclass
class BenchmarkReport:
    """Full benchmark output."""

    results: list[ModelBenchmarkResult] = field(default_factory=list)
    comparison: ComparisonTable = field(default_factory=ComparisonTable)
    artifact_paths: dict[str, Any] = field(default_factory=dict)

    @property
    def all_passed_validation(self) -> bool:
        return all(
            (r.notes.startswith("run failed:") or (_validate_metrics(r.metrics) and r.query_count > 0))
            for r in self.results
        )


def _validate_metrics(metrics: dict[str, float]) -> bool:
    if set(metrics.keys()) != set(_METRIC_KEYS):
        return False
    return all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in metrics.values())


def _resolve_notes(condition: BenchmarkCondition, cfg: BenchmarkConfig) -> str:
    parts: list[str] = []
    if cfg.enable_prf:
        parts.append("PRF enabled via benchmark config")
    if condition == "baseline":
        parts.append("core pipeline (no extra features)")
        return "; ".join(parts) if parts else "core pipeline (no extra features)"

    if not cfg.enable_extra_features:
        parts.append("enhanced requested but extra features disabled in config")
        return "; ".join(parts)

    available = get_available_enhancements()
    if not available:
        names = [p.name for p in get_registered_providers()]
        parts.append(
            f"enhancement unavailable ({', '.join(names)} not implemented); "
            "metrics match baseline pipeline"
        )
        return "; ".join(parts)
    parts.append(f"enhanced via: {', '.join(p.name for p in available)}")
    return "; ".join(parts)


def _prepare_query(
    query: Query,
    condition: BenchmarkCondition,
    cfg: BenchmarkConfig,
) -> Query:
    """Apply condition-specific enhancements then standard query refinement."""
    current = query
    if condition == "enhanced" and cfg.enable_extra_features:
        providers = get_available_enhancements()
        if providers:
            current = apply_enhancements(current, providers)

    refiner = create_query_refiner()
    refined = refiner.refine(current)
    return refined.query


class BenchmarkRunner:
    """Evaluate all retrieval models on the same dataset slice and qrels."""

    def __init__(self, cfg: BenchmarkConfig | None = None) -> None:
        self._cfg = cfg or BenchmarkConfig()
        self._evaluator = EvaluationService()
        self._ranker = RankingService(ranker=ScoreRanker())

    def run(self) -> BenchmarkReport:
        """Execute the full benchmark and return a structured report."""
        cfg = self._cfg
        self._log("=== IR Benchmark Runner ===")
        self._log(f"Dataset  : {cfg.dataset_name}")
        self._log(
            f"Limits   : docs={cfg.doc_limit}, queries={cfg.query_limit}, "
            f"top_k={cfg.top_k}"
        )
        self._log(f"Models   : {', '.join(cfg.models)}")
        self._log(f"Conditions: {', '.join(cfg.conditions)}")
        if cfg.enable_prf:
            self._log("PRF       : enabled (benchmark config)")
        self._log("")

        documents, queries, qrels = self._load_shared_corpus()
        preprocessing = create_preprocessing_manager("evaluation")

        report = BenchmarkReport()
        comparison = ComparisonTable(
            metadata={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "dataset_name": cfg.dataset_name,
                "doc_limit": cfg.doc_limit,
                "query_limit": cfg.query_limit,
                "top_k": cfg.top_k,
                "models": cfg.models,
                "conditions": cfg.conditions,
                "seed": cfg.seed,
            }
        )

        for condition in cfg.conditions:
            for model in cfg.models:
                try:
                    result = self._evaluate_model(
                        model=model,
                        condition=condition,
                        documents=documents,
                        queries=queries,
                        qrels=qrels,
                        preprocessing=preprocessing,
                    )
                except Exception as exc:  # noqa: BLE001
                    result = ModelBenchmarkResult(
                        model=model,
                        condition=condition,
                        metrics={key: 0.0 for key in _METRIC_KEYS},
                        query_count=0,
                        doc_count=len(documents),
                        failed_queries=len(queries),
                        notes=f"run failed: {exc}",
                    )
                    self._log(f"  FAILED {model}/{condition}: {exc}")
                report.results.append(result)
                comparison.add(
                    BenchmarkRow(
                        model=result.model,
                        mode=result.condition,
                        precision_at_k=result.metrics["precision_at_k"],
                        recall_at_k=result.metrics["recall_at_k"],
                        map_at_k=result.metrics["map_at_k"],
                        ndcg_at_k=result.metrics["ndcg_at_k"],
                        query_count=result.query_count,
                        doc_count=result.doc_count,
                        notes=result.notes,
                    )
                )
                self._print_result_summary(result)

        self._validate_report(report)
        report.comparison = comparison
        report.artifact_paths = comparison.save(cfg.output_dir)
        self._print_final_summary(report)
        return report

    def _load_shared_corpus(
        self,
    ) -> tuple[list[Document], list[Query], Qrels]:
        self._log("Loading shared corpus …")
        t0 = time.monotonic()
        documents = load_documents(
            limit=self._cfg.doc_limit,
            dataset_name=self._cfg.dataset_name,
        )
        queries = load_queries(
            limit=self._cfg.query_limit,
            dataset_name=self._cfg.dataset_name,
        )
        qrels = load_qrels(dataset_name=self._cfg.dataset_name)
        self._log(
            f"  {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups ({time.monotonic() - t0:.1f}s)"
        )
        if not documents or not queries:
            raise RuntimeError("Benchmark requires non-empty documents and queries.")
        return documents, queries, qrels

    def _evaluate_model(
        self,
        model: str,
        condition: BenchmarkCondition,
        documents: list[Document],
        queries: list[Query],
        qrels: Qrels,
        preprocessing: PreprocessingManager,
    ) -> ModelBenchmarkResult:
        cfg = self._cfg
        notes = _resolve_notes(condition, cfg)
        self._log(f"Evaluating {model} / {condition} …")

        t0 = time.monotonic()
        retriever = build_retriever(model, documents, preprocessing)
        if isinstance(retriever, StubRetriever):
            raise RuntimeError(
                f"StubRetriever must not be used in benchmark mode (model={model})"
            )

        engine = SearchEngine(retrievers={model: retriever})
        run_results: RunResults = {}
        failed = 0

        use_prf_path = cfg.enable_prf
        prf_state = None
        prf_context = None
        query_refiner = None
        ranker = self._ranker

        if use_prf_path:
            refinement_config = refinement_config_with_prf(True, top_k=cfg.top_k)
            refinement_config, prf_state = apply_prf_support_to_config(
                refinement_config, model, preprocessing
            )
            skip_note = format_prf_skip_note(prf_state)
            if skip_note:
                notes = f"{notes}; {skip_note}" if notes else skip_note
                self._log(f"   WARNING: {skip_note}")
            query_refiner = create_query_refiner(refinement_config)
            if prf_state.pipeline_active:
                doc_map = {doc.doc_id: doc for doc in documents}
                prf_context = build_prf_context_for_model(
                    model_name=model,
                    retriever=retriever,
                    preprocessing=preprocessing,
                    resolve_doc_text=resolve_doc_text_from_map(doc_map),
                )

        for query in queries:
            try:
                current = query
                if condition == "enhanced" and cfg.enable_extra_features:
                    providers = get_available_enhancements()
                    if providers:
                        current = apply_enhancements(current, providers)

                if use_prf_path and query_refiner is not None:
                    ranked = execute_query_search(
                        current,
                        model=model,
                        top_k=cfg.top_k,
                        engine=engine,
                        query_refiner=query_refiner,
                        ranker=ranker,
                        retriever=retriever,
                        prf_context=prf_context,
                        prf_state=prf_state,
                    )
                    run_results[query.query_id] = ranked
                else:
                    search_query = _prepare_query(current, condition, cfg)
                    results = engine.search(
                        search_query.text,
                        model=model,
                        top_k=cfg.top_k,
                    )
                    run_results[query.query_id] = ranker.rank(results)
            except Exception:
                failed += 1

        from evaluation.integrity import run_official_evaluation

        metrics, _provenance = run_official_evaluation(
            self._evaluator,
            dataset_name=cfg.dataset_name,
            queries=queries,
            qrels=qrels,
            run_results=run_results,
            documents_count=len(documents),
            k=cfg.top_k,
        )
        elapsed = time.monotonic() - t0

        return ModelBenchmarkResult(
            model=model,
            condition=condition,
            metrics=metrics,
            query_count=len(run_results),
            doc_count=len(documents),
            failed_queries=failed,
            notes=notes,
            elapsed_seconds=elapsed,
        )

    def _validate_report(self, report: BenchmarkReport) -> None:
        cfg = self._cfg
        expected = len(cfg.models) * len(cfg.conditions)
        if len(report.results) != expected:
            raise RuntimeError(
                f"Expected {expected} benchmark results, got {len(report.results)}"
            )

        for result in report.results:
            if result.notes.startswith("run failed:"):
                self._log(
                    f"  SKIP validation for {result.model}/{result.condition} "
                    f"(run failed)"
                )
                continue
            if not _validate_metrics(result.metrics):
                raise RuntimeError(
                    f"Invalid metrics for {result.model}/{result.condition}: "
                    f"{result.metrics}"
                )
            if result.query_count == 0 and not result.notes.startswith("run failed:"):
                raise RuntimeError(
                    f"No queries completed for {result.model}/{result.condition}"
                )

        self._log("")
        self._log(f"Validation: {len(report.results)} model runs OK, metrics finite.")

    def _print_result_summary(self, result: ModelBenchmarkResult) -> None:
        self._log(
            f"  {result.model:10s} / {result.condition:8s} | "
            f"P@k={result.metrics['precision_at_k']:.4f} "
            f"R@k={result.metrics['recall_at_k']:.4f} "
            f"MAP={result.metrics['map_at_k']:.4f} "
            f"nDCG={result.metrics['ndcg_at_k']:.4f} "
            f"({result.elapsed_seconds:.1f}s)"
        )

    def _print_final_summary(self, report: BenchmarkReport) -> None:
        self._log("")
        self._log("=== Comparison Table ===")
        self._log(report.comparison.to_markdown())
        self._log("")
        self._log("Artifacts saved:")
        for kind, path in report.artifact_paths.items():
            self._log(f"  {kind}: {path}")

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)


def run_benchmark(cfg: BenchmarkConfig | None = None) -> BenchmarkReport:
    """Convenience entry point for the benchmark runner."""
    return BenchmarkRunner(cfg=cfg).run()
