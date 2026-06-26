"""Compare baseline retrieval vs RAG-augmented retrieval evaluation."""

from __future__ import annotations

import csv
import io
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import config
from evaluation.evaluation_service import EvaluationService
from preprocessing.preprocessing_manager import create_preprocessing_manager
from rag.llm_provider import MockLLMProvider
from rag.models import RAGConfig
from rag.rag_service import create_rag_service
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import build_retriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Qrels, Query, RunResults

RAGEvalConditionName = Literal["baseline_retrieval", "rag_retrieval"]

_METRIC_KEYS = (
    "precision_at_k",
    "recall_at_k",
    "map_at_k",
    "ndcg_at_k",
    "answer_coverage",
    "citation_coverage",
)


@dataclass
class RAGEvalStudyConfig:
    dataset_name: str
    doc_limit: int = 1000
    query_limit: int = 50
    top_k: int = 10
    model: str = "bm25"
    output_dir: str | None = None
    verbose: bool = True


@dataclass
class RAGEvalRow:
    condition: RAGEvalConditionName
    model: str
    precision_at_k: float
    recall_at_k: float
    map_at_k: float
    ndcg_at_k: float
    answer_coverage: float
    citation_coverage: float
    query_count: int
    doc_count: int
    status: str
    notes: str = ""
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGEvalReport:
    metadata: dict[str, Any] = field(default_factory=dict)
    rows: list[RAGEvalRow] = field(default_factory=list)
    artifact_paths: dict[str, str] = field(default_factory=dict)

    def save(self, output_dir: Path) -> dict[str, str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        json_path = output_dir / f"rag_eval_{stamp}.json"
        csv_path = output_dir / f"rag_eval_{stamp}.csv"

        payload = {
            "metadata": self.metadata,
            "rows": [row.to_dict() for row in self.rows],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(RAGEvalRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in self.rows:
            writer.writerow(row.to_dict())
        csv_path.write_text(buffer.getvalue(), encoding="utf-8")
        return {"json": str(json_path), "csv": str(csv_path)}


class RAGEvaluationRunner:
    """Evaluate retrieval metrics for baseline vs RAG retrieval paths."""

    def __init__(self, cfg: RAGEvalStudyConfig | None = None) -> None:
        self._cfg = cfg or RAGEvalStudyConfig(dataset_name=config.DATASET_NAME)
        self._evaluator = EvaluationService()
        self._ranker = RankingService(ranker=ScoreRanker())

    def run(self) -> RAGEvalReport:
        cfg = self._cfg
        output_dir = Path(cfg.output_dir or config.METRICS_DIR)

        self._log("=== RAG Evaluation (Baseline vs RAG Retrieval) ===")
        documents, queries, qrels = self._load_corpus()
        doc_map = {doc.doc_id: doc for doc in documents}
        preprocessing = create_preprocessing_manager("evaluation")
        retriever = build_retriever(cfg.model, documents, preprocessing)
        if isinstance(retriever, StubRetriever):
            raise RuntimeError("RAG evaluation requires a real retriever.")
        engine = SearchEngine(retrievers={cfg.model: retriever})

        rag_service = create_rag_service(
            engine=engine,
            model=cfg.model,
            documents=doc_map,
            config=RAGConfig.from_project_config({"top_k": cfg.top_k, "provider": "mock"}),
            llm_provider=MockLLMProvider(),
        )

        report = RAGEvalReport(
            metadata={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "study_type": "rag_evaluation",
                "dataset_name": cfg.dataset_name,
                "doc_limit": cfg.doc_limit,
                "query_limit": cfg.query_limit,
                "top_k": cfg.top_k,
                "model": cfg.model,
            }
        )

        for condition in ("baseline_retrieval", "rag_retrieval"):
            row = self._evaluate_condition(
                condition=condition,
                model=cfg.model,
                engine=engine,
                rag_service=rag_service,
                queries=queries,
                qrels=qrels,
                documents=documents,
            )
            report.rows.append(row)
            self._print_row(row)

        report.artifact_paths = report.save(output_dir)
        return report

    def _evaluate_condition(
        self,
        *,
        condition: RAGEvalConditionName,
        model: str,
        engine: SearchEngine,
        rag_service: Any,
        queries: list[Query],
        qrels: Qrels,
        documents: list[Document],
    ) -> RAGEvalRow:
        cfg = self._cfg
        t0 = time.monotonic()
        run_results: RunResults = {}
        answers = 0
        citations = 0

        for query in queries:
            if condition == "baseline_retrieval":
                results = engine.search(query.text, model=model, top_k=cfg.top_k)
            else:
                response = rag_service.answer(query.text, top_k=cfg.top_k)
                results = rag_service.retrieve(query.text, top_k=cfg.top_k)
                if response.answer.strip():
                    answers += 1
                if response.sources:
                    citations += 1
                if _answer_cites_sources(response.answer, response.sources):
                    pass  # counted via sources presence

            run_results[query.query_id] = self._ranker.rank(results)

        eval_qrels = {qid: qrels[qid] for qid in run_results if qid in qrels}
        metrics = self._evaluator.evaluate(run_results, eval_qrels, k=cfg.top_k)
        elapsed = time.monotonic() - t0
        total = len(queries) or 1

        return RAGEvalRow(
            condition=condition,
            model=model,
            precision_at_k=metrics["precision_at_k"],
            recall_at_k=metrics["recall_at_k"],
            map_at_k=metrics["map_at_k"],
            ndcg_at_k=metrics["ndcg_at_k"],
            answer_coverage=0.0 if condition == "baseline_retrieval" else answers / total,
            citation_coverage=0.0 if condition == "baseline_retrieval" else citations / total,
            query_count=len(run_results),
            doc_count=len(documents),
            status="success",
            notes="RAG path uses same retrieval ranking with mock LLM answers.",
            elapsed_seconds=elapsed,
        )

    def _load_corpus(self) -> tuple[list[Document], list[Query], Qrels]:
        from dataset.loader import load_documents, load_queries, load_qrels

        cfg = self._cfg
        documents = load_documents(limit=cfg.doc_limit, dataset_name=cfg.dataset_name)
        queries = load_queries(limit=cfg.query_limit, dataset_name=cfg.dataset_name)
        qrels = load_qrels(dataset_name=cfg.dataset_name)
        if not documents or not queries:
            raise RuntimeError("RAG evaluation requires non-empty documents and queries.")
        return documents, queries, qrels

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)

    def _print_row(self, row: RAGEvalRow) -> None:
        if not self._cfg.verbose:
            return
        self._log(
            f"  {row.condition:18s} P@K={row.precision_at_k:.4f} MAP={row.map_at_k:.4f} "
            f"answer_cov={row.answer_coverage:.2f} cite_cov={row.citation_coverage:.2f}"
        )


def _answer_cites_sources(answer: str, sources: list[Any]) -> bool:
    for source in sources:
        doc_id = getattr(source, "doc_id", None) or source.get("doc_id")
        if doc_id and str(doc_id) in answer:
            return True
        if re.search(r"\[\d+\]", answer):
            return True
    return bool(sources)


def run_rag_evaluation(cfg: RAGEvalStudyConfig) -> RAGEvalReport:
    return RAGEvaluationRunner(cfg).run()
