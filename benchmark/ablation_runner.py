"""Ablation study runner — compare refinement stages with fair, isolated evaluation."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from benchmark.ablation_adapters import (
    build_embedding_context_for_corpus,
    merge_runtime_context,
)
from benchmark.ablation_config import (
    AblationCondition,
    AblationStudyConfig,
    all_ablation_conditions,
)
from benchmark.ablation_pipeline import execute_ablation_query
from benchmark.ablation_report import (
    AblationReport,
    AblationRow,
    compute_stage_deltas,
    generate_honest_findings,
    metrics_are_valid,
)
from runtime.prf_mode import (
    apply_prf_support_to_config,
    build_prf_context_for_model,
    format_prf_skip_note,
    resolve_doc_text_from_map,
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
from runtime.engine_runtime import build_retriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query, RunResults

_METRIC_KEYS = ("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k")


class AblationRunner:
    """Run the five-condition ablation study across retrieval models."""

    def __init__(self, cfg: AblationStudyConfig | None = None) -> None:
        self._cfg = cfg or AblationStudyConfig(
            dataset_name=config.DATASET_NAME,
            models=list(config.MODEL_NAMES.values()),
        )
        self._evaluator = EvaluationService()
        self._ranker = RankingService(ranker=ScoreRanker())

    def run(self) -> AblationReport:
        cfg = self._cfg
        conditions = cfg.resolved_conditions()
        models = cfg.models or list(config.MODEL_NAMES.values())
        output_dir = Path(cfg.output_dir or config.METRICS_DIR)

        self._log("=== Query Refinement Ablation Study ===")
        self._log(f"Dataset  : {cfg.dataset_name}")
        self._log(
            f"Limits   : docs={cfg.doc_limit}, queries={cfg.query_limit}, "
            f"top_k={cfg.top_k}"
        )
        self._log(f"Models   : {', '.join(models)}")
        self._log(f"Conditions: {', '.join(c.name for c in conditions)}")
        self._log("")

        documents, queries, qrels = self._load_shared_corpus()
        query_ids = tuple(q.query_id for q in queries)
        preprocessing = create_preprocessing_manager("evaluation")
        doc_map = {doc.doc_id: doc for doc in documents}

        report = AblationReport(
            metadata={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "study_type": "query_refinement_ablation",
                "dataset_name": cfg.dataset_name,
                "doc_limit": cfg.doc_limit,
                "query_limit": cfg.query_limit,
                "top_k": cfg.top_k,
                "seed": cfg.seed,
                "models": models,
                "conditions": [c.name for c in conditions],
                "query_ids": list(query_ids),
                "doc_count": len(documents),
                "qrel_query_count": len(qrels),
            }
        )

        for model in models:
            self._log(f"--- Model: {model} ---")
            retriever = self._build_model_retriever(model, documents, preprocessing)
            engine = SearchEngine(retrievers={model: retriever})
            search = lambda text, k, eng=engine, m=model: eng.search(text, model=m, top_k=k)

            embedding_context = None
            if any(c.enable_embedding for c in conditions):
                try:
                    embedding_context = build_embedding_context_for_corpus(
                        doc_map, preprocessing
                    )
                except Exception as exc:  # noqa: BLE001
                    self._log(f"  WARNING: embedding context build failed: {exc}")

            for condition in conditions:
                result = self._evaluate_condition(
                    condition=condition,
                    model=model,
                    retriever=retriever,
                    search=search,
                    documents=documents,
                    doc_map=doc_map,
                    queries=queries,
                    qrels=qrels,
                    preprocessing=preprocessing,
                    embedding_context=embedding_context,
                )
                report.rows.append(result)
                self._print_row_summary(result)

        report.deltas = compute_stage_deltas(report.rows)
        report.findings = generate_honest_findings(report.rows, report.deltas)
        self._validate_report(report, queries, qrels, cfg.top_k)
        report.artifact_paths = report.save(output_dir)
        self._print_final_summary(report)
        return report

    def _load_shared_corpus(
        self,
    ) -> tuple[list[Document], list[Query], Qrels]:
        cfg = self._cfg
        self._log("Loading shared corpus (single load for all conditions) …")
        t0 = time.monotonic()
        documents = load_documents(
            limit=cfg.doc_limit,
            dataset_name=cfg.dataset_name,
        )
        queries = load_queries(
            limit=cfg.query_limit,
            dataset_name=cfg.dataset_name,
        )
        qrels = load_qrels(dataset_name=cfg.dataset_name)
        self._log(
            f"  {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups ({time.monotonic() - t0:.1f}s)"
        )
        if not documents or not queries:
            raise RuntimeError("Ablation study requires non-empty documents and queries.")
        return documents, queries, qrels

    def _build_model_retriever(
        self,
        model: str,
        documents: list[Document],
        preprocessing: PreprocessingManager,
    ) -> Any:
        retriever = build_retriever(model, documents, preprocessing)
        if isinstance(retriever, StubRetriever):
            raise RuntimeError(
                f"StubRetriever must not be used in ablation mode (model={model})"
            )
        return retriever

    def _evaluate_condition(
        self,
        *,
        condition: AblationCondition,
        model: str,
        retriever: Any,
        search: Any,
        documents: list[Document],
        doc_map: dict[str, Document],
        queries: list[Query],
        qrels: Qrels,
        preprocessing: PreprocessingManager,
        embedding_context: Any | None,
    ) -> AblationRow:
        cfg = self._cfg
        notes: list[str] = [condition.description]
        status: str = "success"

        refinement_config = condition.to_refinement_config(top_k=cfg.top_k)
        refinement_config, prf_state = apply_prf_support_to_config(
            refinement_config, model, preprocessing
        )

        if condition.enable_prf and not prf_state.pipeline_active:
            skip_note = format_prf_skip_note(prf_state)
            if skip_note:
                notes.append(skip_note)
            status = "partial"

        if condition.enable_embedding and embedding_context is None:
            notes.append("Embedding expansion unavailable: context build failed")
            refinement_config = replace(
                refinement_config,
                enable_embedding_expansion=False,
            )
            if condition.enable_embedding:
                status = "partial" if status == "success" else status

        refiner = create_query_refiner(refinement_config)

        runtime_context = None
        prf_context = None
        if refinement_config.embedding_expansion_enabled() and embedding_context is not None:
            runtime_context = merge_runtime_context(
                embedding=embedding_context,
                prf=None,
            )
        if refinement_config.prf_expansion_enabled():
            prf_context = build_prf_context_for_model(
                model_name=model,
                retriever=retriever,
                preprocessing=preprocessing,
                resolve_doc_text=resolve_doc_text_from_map(doc_map),
            )
            if runtime_context is None:
                runtime_context = merge_runtime_context(embedding=None, prf=prf_context)

        self._log(f"  Evaluating {condition.name} …")
        t0 = time.monotonic()
        run_results: RunResults = {}
        failed = 0

        for query in queries:
            try:
                outcome = execute_ablation_query(
                    query,
                    condition=condition,
                    refiner=refiner,
                    search=search,
                    top_k=cfg.top_k,
                    runtime_context=runtime_context,
                    prf_context=prf_context,
                )
                run_results[query.query_id] = self._ranker.rank(outcome.ranked_results)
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

        if failed == len(queries):
            return AblationRow(
                condition=condition.name,
                model=model,
                precision_at_k=0.0,
                recall_at_k=0.0,
                map_at_k=0.0,
                ndcg_at_k=0.0,
                query_count=0,
                doc_count=len(documents),
                status="failed",
                notes="; ".join(notes) + f"; all {len(queries)} queries failed",
                enabled_phases=list(condition.enabled_phases()),
                elapsed_seconds=elapsed,
                failed_queries=failed,
            )

        if failed:
            notes.append(f"{failed} queries failed")

        return AblationRow(
            condition=condition.name,
            model=model,
            precision_at_k=metrics["precision_at_k"],
            recall_at_k=metrics["recall_at_k"],
            map_at_k=metrics["map_at_k"],
            ndcg_at_k=metrics["ndcg_at_k"],
            query_count=len(run_results),
            doc_count=len(documents),
            status=status,  # type: ignore[arg-type]
            notes="; ".join(notes),
            enabled_phases=list(condition.enabled_phases()),
            elapsed_seconds=elapsed,
            failed_queries=failed,
        )

    def _validate_report(
        self,
        report: AblationReport,
        queries: list[Query],
        qrels: Qrels,
        top_k: int,
    ) -> None:
        cfg = self._cfg
        expected = len(cfg.models or list(config.MODEL_NAMES.values())) * len(
            cfg.resolved_conditions()
        )
        if len(report.rows) != expected:
            raise RuntimeError(
                f"Expected {expected} ablation rows, got {len(report.rows)}"
            )

        query_ids = {q.query_id for q in queries}
        if set(report.metadata.get("query_ids", [])) != query_ids:
            raise RuntimeError("Ablation metadata query_ids must match loaded queries")

        if report.metadata.get("top_k") != top_k:
            raise RuntimeError("Ablation top_k metadata mismatch")

        if report.metadata.get("qrel_query_count") != len(qrels):
            raise RuntimeError("Ablation qrels count metadata mismatch")

        for row in report.rows:
            if row.status == "failed":
                self._log(f"  SKIP validation for {row.model}/{row.condition} (failed)")
                continue
            if not metrics_are_valid(row.metrics_dict()):
                raise RuntimeError(
                    f"Invalid metrics for {row.model}/{row.condition}: "
                    f"{row.metrics_dict()}"
                )

        self._log("")
        self._log(f"Validation: {len(report.rows)} condition runs recorded.")

    def _print_row_summary(self, row: AblationRow) -> None:
        self._log(
            f"  {row.model:10s} / {row.condition:28s} | "
            f"P@k={row.precision_at_k:.4f} "
            f"R@k={row.recall_at_k:.4f} "
            f"MAP={row.map_at_k:.4f} "
            f"nDCG={row.ndcg_at_k:.4f} "
            f"[{row.status}] ({row.elapsed_seconds:.1f}s)"
        )

    def _print_final_summary(self, report: AblationReport) -> None:
        self._log("")
        self._log("=== Ablation Summary ===")
        self._log(report.to_markdown())
        self._log("")
        self._log("Artifacts saved:")
        for kind, path in report.artifact_paths.items():
            self._log(f"  {kind}: {path}")

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)


def run_ablation_study(cfg: AblationStudyConfig | None = None) -> AblationReport:
    """Convenience entry point for the ablation runner."""
    return AblationRunner(cfg=cfg).run()
