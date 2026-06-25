"""Refinement-stage evaluation — compare isolated expansion arms vs full pipeline."""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import config
from evaluation.evaluation_service import EvaluationService
from pipeline.refinement_execution import execute_enhanced_query
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from query_refinement.query_refiner import create_query_refiner
from query_refinement.refinement_config import RefinementConfig
from query_refinement.runtime_context import RefinementRuntimeContext
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import build_retriever
from runtime.prf_mode import (
    apply_prf_support_to_config,
    build_prf_context_for_model,
    format_prf_skip_note,
    should_run_prf_orchestration,
)
from runtime.refinement_context import (
    build_embedding_context_for_corpus,
    resolve_prf_retriever,
)
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query, RunResults

RefinementEvalConditionName = Literal[
    "baseline",
    "wordnet_only",
    "embedding_only",
    "prf_only",
    "full_pipeline",
]

DEFAULT_REFINEMENT_EVAL_CONDITIONS: tuple[RefinementEvalConditionName, ...] = (
    "baseline",
    "wordnet_only",
    "embedding_only",
    "prf_only",
    "full_pipeline",
)

_METRIC_KEYS = ("precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k")


@dataclass(frozen=True)
class RefinementEvalCondition:
    """One evaluation arm: which refinement stages are active."""

    name: RefinementEvalConditionName
    enable_rule_based: bool
    enable_wordnet: bool
    enable_embedding: bool
    enable_prf: bool
    description: str = ""

    @staticmethod
    def baseline() -> RefinementEvalCondition:
        return RefinementEvalCondition(
            name="baseline",
            enable_rule_based=False,
            enable_wordnet=False,
            enable_embedding=False,
            enable_prf=False,
            description="Baseline retrieval (raw queries)",
        )

    @staticmethod
    def wordnet_only() -> RefinementEvalCondition:
        return RefinementEvalCondition(
            name="wordnet_only",
            enable_rule_based=False,
            enable_wordnet=True,
            enable_embedding=False,
            enable_prf=False,
            description="WordNet expansion only",
        )

    @staticmethod
    def embedding_only() -> RefinementEvalCondition:
        return RefinementEvalCondition(
            name="embedding_only",
            enable_rule_based=False,
            enable_wordnet=False,
            enable_embedding=True,
            enable_prf=False,
            description="Embedding semantic expansion only",
        )

    @staticmethod
    def prf_only() -> RefinementEvalCondition:
        return RefinementEvalCondition(
            name="prf_only",
            enable_rule_based=False,
            enable_wordnet=False,
            enable_embedding=False,
            enable_prf=True,
            description="PRF expansion only (two-pass retrieval)",
        )

    @staticmethod
    def full_pipeline() -> RefinementEvalCondition:
        return RefinementEvalCondition(
            name="full_pipeline",
            enable_rule_based=True,
            enable_wordnet=True,
            enable_embedding=True,
            enable_prf=True,
            description="Full refinement pipeline (rule-based → WordNet → embedding → PRF)",
        )

    def to_refinement_config(self, *, top_k: int = 10) -> RefinementConfig:
        synonym_source: Literal["static", "wordnet", "both"] = "static"
        if self.enable_wordnet and self.enable_rule_based:
            synonym_source = "both"
        elif self.enable_wordnet:
            synonym_source = "wordnet"

        return RefinementConfig(
            enable_spell_correction=self.enable_rule_based,
            enable_synonym_expansion=self.enable_rule_based,
            enable_wordnet_expansion=self.enable_wordnet,
            enable_embedding_expansion=self.enable_embedding,
            enable_prf=self.enable_prf,
            synonym_source=synonym_source,
            enable_rewriting=self.enable_rule_based,
            lowercase=True,
            prf_top_k=top_k,
        )


def get_refinement_eval_condition(name: RefinementEvalConditionName) -> RefinementEvalCondition:
    factories = {
        "baseline": RefinementEvalCondition.baseline,
        "wordnet_only": RefinementEvalCondition.wordnet_only,
        "embedding_only": RefinementEvalCondition.embedding_only,
        "prf_only": RefinementEvalCondition.prf_only,
        "full_pipeline": RefinementEvalCondition.full_pipeline,
    }
    return factories[name]()


def all_refinement_eval_conditions(
    names: list[RefinementEvalConditionName] | None = None,
) -> list[RefinementEvalCondition]:
    selected = names or list(DEFAULT_REFINEMENT_EVAL_CONDITIONS)
    return [get_refinement_eval_condition(name) for name in selected]


@dataclass
class RefinementEvalStudyConfig:
    """Controlled settings for refinement-stage comparison."""

    dataset_name: str
    doc_limit: int = 1000
    query_limit: int = 50
    top_k: int = 10
    models: list[str] = field(default_factory=list)
    conditions: list[RefinementEvalConditionName] = field(
        default_factory=lambda: list(DEFAULT_REFINEMENT_EVAL_CONDITIONS)
    )
    output_dir: str | None = None
    verbose: bool = True

    def resolved_conditions(self) -> list[RefinementEvalCondition]:
        return all_refinement_eval_conditions(self.conditions)


@dataclass
class RefinementEvalRow:
    condition: RefinementEvalConditionName
    model: str
    precision_at_k: float
    recall_at_k: float
    map_at_k: float
    ndcg_at_k: float
    query_count: int
    doc_count: int
    status: str
    notes: str = ""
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
class RefinementEvalReport:
    metadata: dict[str, Any] = field(default_factory=dict)
    rows: list[RefinementEvalRow] = field(default_factory=list)
    artifact_paths: dict[str, str] = field(default_factory=dict)

    def save(self, output_dir: Path) -> dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"refinement_eval_{stamp}.json"
        csv_path = output_dir / f"refinement_eval_{stamp}.csv"

        payload = {
            "metadata": self.metadata,
            "rows": [row.to_dict() for row in self.rows],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer,
            fieldnames=[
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
                "elapsed_seconds",
                "failed_queries",
            ],
        )
        writer.writeheader()
        for row in self.rows:
            writer.writerow(row.to_dict())
        csv_path.write_text(buffer.getvalue(), encoding="utf-8")

        return {"json": str(json_path), "csv": str(csv_path)}


class RefinementEvaluationRunner:
    """Compare baseline vs isolated stages vs full refinement pipeline."""

    def __init__(self, cfg: RefinementEvalStudyConfig | None = None) -> None:
        self._cfg = cfg or RefinementEvalStudyConfig(
            dataset_name=config.DATASET_NAME,
            models=list(config.MODEL_NAMES.values()),
        )
        self._evaluator = EvaluationService()
        self._ranker = RankingService(ranker=ScoreRanker())

    def run(self) -> RefinementEvalReport:
        cfg = self._cfg
        conditions = cfg.resolved_conditions()
        models = cfg.models or list(config.MODEL_NAMES.values())
        output_dir = Path(cfg.output_dir or config.METRICS_DIR)

        self._log("=== Refinement Stage Evaluation ===")
        self._log(f"Dataset  : {cfg.dataset_name}")
        self._log(
            f"Limits   : docs={cfg.doc_limit}, queries={cfg.query_limit}, "
            f"top_k={cfg.top_k}"
        )
        self._log(f"Models   : {', '.join(models)}")
        self._log(f"Conditions: {', '.join(c.name for c in conditions)}")
        self._log("")

        documents, queries, qrels = self._load_shared_corpus()
        preprocessing = create_preprocessing_manager("evaluation")
        doc_map = {doc.doc_id: doc for doc in documents}

        report = RefinementEvalReport(
            metadata={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "study_type": "refinement_stage_evaluation",
                "dataset_name": cfg.dataset_name,
                "doc_limit": cfg.doc_limit,
                "query_limit": cfg.query_limit,
                "top_k": cfg.top_k,
                "models": models,
                "conditions": [c.name for c in conditions],
                "query_ids": [q.query_id for q in queries],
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
            if any(c.enable_embedding or c.name == "full_pipeline" for c in conditions):
                try:
                    embedding_context = build_embedding_context_for_corpus(
                        doc_map,
                        preprocessing,
                        retriever=retriever,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._log(f"  WARNING: embedding context build failed: {exc}")

            for condition in conditions:
                row = self._evaluate_condition(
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
                report.rows.append(row)
                self._print_row_summary(row)

        report.artifact_paths = report.save(output_dir)
        self._print_final_summary(report)
        return report

    def _load_shared_corpus(self) -> tuple[list[Document], list[Query], Qrels]:
        from dataset.loader import load_documents, load_queries, load_qrels

        cfg = self._cfg
        self._log("Loading shared corpus …")
        t0 = time.monotonic()
        documents = load_documents(limit=cfg.doc_limit, dataset_name=cfg.dataset_name)
        queries = load_queries(limit=cfg.query_limit, dataset_name=cfg.dataset_name)
        qrels = load_qrels(dataset_name=cfg.dataset_name)
        self._log(
            f"  {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups ({time.monotonic() - t0:.1f}s)"
        )
        if not documents or not queries:
            raise RuntimeError("Refinement evaluation requires non-empty documents and queries.")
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
                f"StubRetriever must not be used in refinement evaluation (model={model})"
            )
        return retriever

    def _evaluate_condition(
        self,
        *,
        condition: RefinementEvalCondition,
        model: str,
        retriever: Any,
        search: Any,
        documents: list[Document],
        doc_map: dict[str, Document],
        queries: list[Query],
        qrels: Qrels,
        preprocessing: PreprocessingManager,
        embedding_context: Any | None,
    ) -> RefinementEvalRow:
        cfg = self._cfg
        notes: list[str] = [condition.description]
        status = "success"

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
                status = "partial"

        refiner = create_query_refiner(refinement_config)

        runtime_context = None
        prf_context = None
        if refinement_config.embedding_expansion_enabled() and embedding_context is not None:
            runtime_context = RefinementRuntimeContext(embedding=embedding_context, prf=None)
        if refinement_config.prf_expansion_enabled():
            prf_context = build_prf_context_for_model(
                model_name=model,
                retriever=resolve_prf_retriever(retriever),
                documents=doc_map,
                preprocessing=preprocessing,
            )
            if runtime_context is None:
                runtime_context = RefinementRuntimeContext(embedding=None, prf=prf_context)
            else:
                runtime_context = RefinementRuntimeContext(
                    embedding=runtime_context.embedding,
                    prf=prf_context,
                )

        prf_active = should_run_prf_orchestration(prf_state, prf_context)

        self._log(f"  Evaluating {condition.name} …")
        t0 = time.monotonic()
        run_results: RunResults = {}
        failed = 0

        for query in queries:
            try:
                outcome = execute_enhanced_query(
                    query,
                    refiner=refiner,
                    search=search,
                    top_k=cfg.top_k,
                    runtime_context=runtime_context,
                    prf_context=prf_context,
                    prf_pipeline_active=prf_active,
                )
                run_results[query.query_id] = self._ranker.rank(outcome.ranked_results)
            except Exception:
                failed += 1

        eval_qrels = {qid: qrels[qid] for qid in run_results if qid in qrels}
        metrics = self._evaluator.evaluate(run_results, eval_qrels, k=cfg.top_k)
        elapsed = time.monotonic() - t0

        if failed == len(queries):
            return RefinementEvalRow(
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
                elapsed_seconds=elapsed,
                failed_queries=failed,
            )

        if failed:
            notes.append(f"{failed} queries failed")

        return RefinementEvalRow(
            condition=condition.name,
            model=model,
            precision_at_k=metrics["precision_at_k"],
            recall_at_k=metrics["recall_at_k"],
            map_at_k=metrics["map_at_k"],
            ndcg_at_k=metrics["ndcg_at_k"],
            query_count=len(run_results),
            doc_count=len(documents),
            status=status,
            notes="; ".join(notes),
            elapsed_seconds=elapsed,
            failed_queries=failed,
        )

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)

    def _print_row_summary(self, row: RefinementEvalRow) -> None:
        if not self._cfg.verbose:
            return
        self._log(
            f"    {row.condition:16s} P@{self._cfg.top_k}={row.precision_at_k:.4f} "
            f"R={row.recall_at_k:.4f} MAP={row.map_at_k:.4f} nDCG={row.ndcg_at_k:.4f} "
            f"({row.status})"
        )

    def _print_final_summary(self, report: RefinementEvalReport) -> None:
        if not self._cfg.verbose:
            return
        self._log("")
        self._log("=== Refinement Evaluation Complete ===")
        for path_key, path in report.artifact_paths.items():
            self._log(f"  {path_key}: {path}")


def run_refinement_evaluation(cfg: RefinementEvalStudyConfig) -> RefinementEvalReport:
    """Entry point for ``main.py --refinement-eval``."""
    return RefinementEvaluationRunner(cfg).run()
