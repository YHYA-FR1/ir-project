"""Orchestrate per-query error analysis across ablation conditions."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from analysis.config import ErrorAnalysisConfig
from analysis.diagnostics_report import ErrorAnalysisReport
from analysis.error_analysis import (
    QueryConditionDiagnostic,
    attach_baseline_deltas,
    build_per_query_cluster_input,
    summarize_best_conditions,
    summarize_condition_deltas,
    summarize_stage_attribution,
    top_movers,
    _relevant_doc_ids,
    _qrel_overlap,
)
from analysis.failure_clusters import build_cluster_index
from analysis.query_taxonomy import classify_query_profile
from benchmark.ablation_adapters import (
    build_embedding_context_for_corpus,
    merge_runtime_context,
)
from benchmark.ablation_config import AblationCondition, all_ablation_conditions
from benchmark.ablation_pipeline import execute_ablation_query
from runtime.prf_mode import apply_prf_support_to_config, build_prf_context_for_model, format_prf_skip_note, resolve_doc_text_from_map
from dataset.loader import load_documents, load_queries, load_qrels
from evaluation.evaluation_service import EvaluationService
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.query_refiner import create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import build_retriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query


class ErrorAnalysisRunner:
    """Collect per-query diagnostics for all ablation conditions."""

    def __init__(self, cfg: ErrorAnalysisConfig | None = None) -> None:
        self._cfg = cfg or ErrorAnalysisConfig()
        self._evaluator = EvaluationService()
        self._ranker = RankingService(ranker=ScoreRanker())

    def run(self) -> ErrorAnalysisReport:
        cfg = self._cfg
        conditions = all_ablation_conditions(cfg.conditions)
        models = cfg.models or list(config.MODEL_NAMES.values())
        output_dir = Path(cfg.output_dir or config.METRICS_DIR)

        self._log("=== Query Error Analysis ===")
        self._log(f"Dataset  : {cfg.dataset_name}")
        self._log(
            f"Limits   : docs={cfg.doc_limit}, queries={cfg.query_limit}, "
            f"top_k={cfg.top_k}"
        )
        self._log(f"Models   : {', '.join(models)}")
        self._log("")

        documents, queries, qrels = self._load_corpus()
        preprocessing = create_preprocessing_manager("evaluation")
        from runtime.document_resolution import create_document_resolution_layer
        from runtime.result_enrichment import build_document_text_index

        document_resolver = create_document_resolution_layer(
            dataset_name=cfg.dataset_name,
            documents=documents,
        )
        doc_map = document_resolver.in_memory_map()

        records: list[QueryConditionDiagnostic] = []
        taxonomy: dict[str, list[str]] = {}

        for query in queries:
            for tag in classify_query_profile(query.text):
                taxonomy.setdefault(tag, [])
                if query.query_id not in taxonomy[tag]:
                    taxonomy[tag].append(query.query_id)
        for tag in taxonomy:
            taxonomy[tag] = sorted(taxonomy[tag])

        for model in models:
            self._log(f"--- Model: {model} ---")
            retriever = build_retriever(model, documents, preprocessing)
            if isinstance(retriever, StubRetriever):
                raise RuntimeError(f"StubRetriever not allowed (model={model})")

            engine = SearchEngine(retrievers={model: retriever})
            search = lambda text, k, eng=engine, m=model: eng.search(text, model=m, top_k=k)

            embedding_context = None
            if any(c.enable_embedding for c in conditions):
                try:
                    embedding_context = build_embedding_context_for_corpus(
                        doc_map, preprocessing
                    )
                except Exception as exc:  # noqa: BLE001
                    self._log(f"  WARNING: embedding context failed: {exc}")

            for condition in conditions:
                batch = self._collect_condition_diagnostics(
                    condition=condition,
                    model=model,
                    retriever=retriever,
                    search=search,
                    queries=queries,
                    qrels=qrels,
                    doc_map=doc_map,
                    preprocessing=preprocessing,
                    embedding_context=embedding_context,
                )
                records.extend(batch)
                self._log(f"  {condition.name}: {len(batch)} query records")

        records = attach_baseline_deltas(
            records, meaningful_delta=cfg.meaningful_map_delta
        )
        best_conditions = summarize_best_conditions(
            records, meaningful_delta=cfg.meaningful_map_delta
        )
        condition_summaries = summarize_condition_deltas(
            records, meaningful_delta=cfg.meaningful_map_delta
        )
        stage_attributions = summarize_stage_attribution(
            records, meaningful_delta=cfg.meaningful_map_delta
        )
        cluster_assignments = build_per_query_cluster_input(records)
        failure_clusters = build_cluster_index(cluster_assignments)

        improved, degraded = top_movers(best_conditions, limit=5)
        observations = self._build_observations(
            condition_summaries, stage_attributions, failure_clusters
        )

        all_doc_ids: set[str] = set()
        for record in records:
            all_doc_ids.update(record.retrieved_doc_ids)
            all_doc_ids.update(record.relevant_doc_ids)
        document_text_index = build_document_text_index(
            all_doc_ids,
            document_resolver,
        )

        report = ErrorAnalysisReport(
            records=records,
            best_conditions=best_conditions,
            condition_summaries=condition_summaries,
            stage_attributions=stage_attributions,
            failure_clusters=failure_clusters,
            taxonomy=taxonomy,
            metadata={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "study_type": "query_error_analysis",
                "dataset_name": cfg.dataset_name,
                "doc_limit": cfg.doc_limit,
                "query_limit": cfg.query_limit,
                "top_k": cfg.top_k,
                "seed": cfg.seed,
                "models": models,
                "conditions": [c.name for c in conditions],
                "query_ids": sorted(q.query_id for q in queries),
                "observations": observations,
                "top_improved": [item.to_dict() for item in improved],
                "top_degraded": [item.to_dict() for item in degraded],
                "document_text_index": document_text_index,
                "document_resolver": {
                    "dataset_name": cfg.dataset_name,
                    "in_memory_docs": len(documents),
                    "postgresql_enabled": config.DOCUMENT_STORE_ENABLED,
                },
            },
        )
        self._validate_report(report, queries, qrels, cfg.top_k)
        report.artifact_paths = report.save(output_dir)
        self._print_summary(report)
        return report

    def _load_corpus(
        self,
    ) -> tuple[list[Document], list[Query], Qrels]:
        cfg = self._cfg
        self._log("Loading corpus …")
        t0 = time.monotonic()
        documents = load_documents(
            limit=cfg.doc_limit, dataset_name=cfg.dataset_name
        )
        queries = load_queries(
            limit=cfg.query_limit, dataset_name=cfg.dataset_name
        )
        qrels = load_qrels(dataset_name=cfg.dataset_name)
        self._log(
            f"  {len(documents)} docs, {len(queries)} queries "
            f"({time.monotonic() - t0:.1f}s)"
        )
        if not documents or not queries:
            raise RuntimeError("Error analysis requires non-empty documents and queries.")
        return documents, queries, qrels

    def _collect_condition_diagnostics(
        self,
        *,
        condition: AblationCondition,
        model: str,
        retriever: Any,
        search: Any,
        queries: list[Query],
        qrels: Qrels,
        doc_map: dict[str, Document],
        preprocessing: Any,
        embedding_context: Any | None,
    ) -> list[QueryConditionDiagnostic]:
        cfg = self._cfg
        refinement_config = condition.to_refinement_config(top_k=cfg.top_k)

        refinement_config, prf_state = apply_prf_support_to_config(
            refinement_config, model, preprocessing
        )
        if condition.enable_prf and not prf_state.pipeline_active:
            skip_note = format_prf_skip_note(prf_state)
            if skip_note and cfg.verbose:
                self._log(f"    PRF skipped: {skip_note}")

        if condition.enable_embedding and embedding_context is None:
            refinement_config = replace(
                refinement_config, enable_embedding_expansion=False
            )

        refiner = create_query_refiner(refinement_config)

        runtime_context = None
        prf_context = None
        if refinement_config.embedding_expansion_enabled() and embedding_context is not None:
            runtime_context = merge_runtime_context(
                embedding=embedding_context, prf=None
            )
        if refinement_config.prf_expansion_enabled():
            prf_context = build_prf_context_for_model(
                model_name=model,
                retriever=retriever,
                preprocessing=preprocessing,
                resolve_doc_text=resolve_doc_text_from_map(doc_map),
            )

        diagnostics: list[QueryConditionDiagnostic] = []
        for query in queries:
            qrels_for_query = qrels.get(query.query_id, {})
            relevant = _relevant_doc_ids(qrels_for_query)
            relevant_set = set(relevant)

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
                ranked = self._ranker.rank(outcome.ranked_results)
            except Exception:
                continue

            refined_text = (
                outcome.refined.query.text
                if outcome.refined is not None
                else query.text
            )
            metadata: dict[str, Any] = {}
            if outcome.refined is not None:
                metadata = dict(outcome.refined.metadata)

            retrieved_ids = [result.doc_id for result in ranked]
            run_results = {query.query_id: ranked}
            eval_report = self._evaluator.evaluate_detailed(
                run_results,
                {query.query_id: qrels_for_query},
                k=cfg.top_k,
            )
            metrics = eval_report.per_query.get(query.query_id)
            if metrics is None:
                continue

            diagnostics.append(
                QueryConditionDiagnostic(
                    query_id=query.query_id,
                    original_query=query.text,
                    refined_query=refined_text,
                    model=model,
                    condition=condition.name,
                    retrieved_doc_ids=retrieved_ids,
                    relevant_doc_ids=relevant,
                    qrel_overlap=_qrel_overlap(retrieved_ids, relevant_set),
                    relevant_count=len(relevant),
                    precision_at_k=metrics.precision_at_k,
                    recall_at_k=metrics.recall_at_k,
                    map_score=metrics.map_score,
                    ndcg_at_k=metrics.ndcg_at_k,
                    refinement_metadata=metadata,
                )
            )
        return diagnostics

    def _build_observations(
        self,
        condition_summaries: list[Any],
        stage_attributions: list[Any],
        failure_clusters: list[Any],
    ) -> list[str]:
        observations: list[str] = []
        for summary in condition_summaries:
            if summary.queries_improved > summary.queries_degraded:
                observations.append(
                    f"{summary.model}/{summary.condition} helped more queries "
                    f"than it harmed (ΔMAP avg {summary.avg_delta_map:+.4f})."
                )
            elif summary.queries_degraded > summary.queries_improved:
                observations.append(
                    f"{summary.model}/{summary.condition} harmed more queries "
                    f"than it helped (ΔMAP avg {summary.avg_delta_map:+.4f})."
                )
            else:
                observations.append(
                    f"{summary.model}/{summary.condition} showed no clear net gain "
                    f"(avg ΔMAP {summary.avg_delta_map:+.4f})."
                )

        for attr in stage_attributions:
            if attr.improved_query_ids and not attr.harmed_query_ids:
                observations.append(
                    f"Stage '{attr.stage}' on {attr.model} improved queries without "
                    "observed harms in this sample."
                )
            if attr.harmed_query_ids and len(attr.harmed_query_ids) > len(
                attr.improved_query_ids
            ):
                observations.append(
                    f"Stage '{attr.stage}' on {attr.model} may introduce noise for "
                    f"{len(attr.harmed_query_ids)} queries."
                )

        for cluster in failure_clusters[:5]:
            observations.append(
                f"Cluster '{cluster.label}' contains {len(cluster.members)} cases."
            )
        return observations

    def _validate_report(
        self,
        report: ErrorAnalysisReport,
        queries: list[Query],
        qrels: Qrels,
        top_k: int,
    ) -> None:
        if not report.records:
            raise RuntimeError("Error analysis produced no per-query records")

        query_ids = {q.query_id for q in queries}
        if set(report.metadata.get("query_ids", [])) != query_ids:
            raise RuntimeError("Analysis query_ids must match loaded queries")

        if report.metadata.get("top_k") != top_k:
            raise RuntimeError("Analysis top_k metadata mismatch")

        for record in report.records:
            for value in (
                record.precision_at_k,
                record.recall_at_k,
                record.map_score,
                record.ndcg_at_k,
            ):
                if not (0.0 <= value <= 1.0):
                    raise RuntimeError(f"Invalid metric value: {value}")

        self._log(f"Validation: {len(report.records)} diagnostics OK.")

    def _print_summary(self, report: ErrorAnalysisReport) -> None:
        self._log("")
        self._log("=== Error Analysis Summary ===")
        for summary in report.condition_summaries:
            self._log(
                f"  {summary.model}/{summary.condition}: "
                f"+{summary.queries_improved} / -{summary.queries_degraded} / "
                f"={summary.queries_unchanged} queries, "
                f"avg ΔMAP={summary.avg_delta_map:+.4f}"
            )
        self._log("")
        self._log("Artifacts saved:")
        for kind, path in report.artifact_paths.items():
            self._log(f"  {kind}: {path}")

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)


def run_error_analysis(cfg: ErrorAnalysisConfig | None = None) -> ErrorAnalysisReport:
    """Convenience entry point for error analysis."""
    return ErrorAnalysisRunner(cfg=cfg).run()
