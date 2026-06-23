"""Single orchestration point for the entire IR system.

EngineRuntime is the ONLY way the system should be executed.
All three modes share the same component interfaces and the same
SearchEngine-as-router contract.  Nothing outside this module should
wire retrievers, evaluators, or query refiners together for production use.

Execution modes
---------------
stub        Contract validation + single-sample stub demo.
            Uses StubRetriever and PlaceholderTextPreprocessor.
            No real BEIR/NQ data is required.
integrated  Real retrievers on a limited BEIR/NQ slice (1 000 docs / 20 queries).
            Fast, suitable for development iteration.
evaluation  Real retrievers on a larger BEIR/NQ slice (5 000 docs / 100 queries).
            Produces stable IR metrics.
"""

from __future__ import annotations

import math
import time
from typing import Any

import config
from dataset.loader import load_documents, load_queries, load_qrels
from evaluation.evaluation_service import EvaluationService
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from query_refinement.query_refiner import create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from runtime.runtime_mode import RuntimeConfig, RuntimeMode
from search_engine.search_service import SearchEngine
from utils.schemas import Document, RunResults, SearchResult


# ---------------------------------------------------------------------------
# Internal retriever factory
# ---------------------------------------------------------------------------

def _build_retriever(
    model_name: str,
    documents: list[Document],
    preprocessing: PreprocessingManager,
    *,
    hybrid_mode: str | None = None,
    hybrid_fusion: str | None = None,
    hybrid_candidate_factor: int | None = None,
    hybrid_rrf_k: int | None = None,
) -> Any:
    """Instantiate and fit the requested retriever on the provided corpus.

    All retrievers receive explicit preprocessing profiles from the manager.
    Raises ValueError for unknown model names.
    """
    if model_name == config.MODEL_NAMES["tfidf"]:
        from retrieval.tfidf_retriever import TfidfRetriever

        profile = preprocessing.lexical
        tokenized = [profile.process_document(d.text) for d in documents]
        retriever = TfidfRetriever(text_profile=profile)
        retriever.fit(documents, tokenized)
        return retriever

    if model_name == config.MODEL_NAMES["bm25"]:
        from retrieval.bm25_retriever import BM25Retriever

        return BM25Retriever(documents, text_profile=preprocessing.lexical)

    if model_name == config.MODEL_NAMES["embedding"]:
        from retrieval.embedding_retriever import EmbeddingRetriever

        return EmbeddingRetriever(documents, text_profile=preprocessing.embedding)

    if model_name == config.MODEL_NAMES["hybrid"]:
        from retrieval.bm25_retriever import BM25Retriever
        from retrieval.embedding_retriever import EmbeddingRetriever
        from retrieval.hybrid_retriever import HybridConfig, HybridRetriever

        bundle = preprocessing.hybrid_bundle()
        bm25 = BM25Retriever(documents, text_profile=bundle.lexical)
        emb = EmbeddingRetriever(documents, text_profile=bundle.embedding)
        hybrid_cfg = HybridConfig(
            mode=hybrid_mode or config.HYBRID_PARAMS["mode"],
            fusion_strategy=hybrid_fusion or config.HYBRID_PARAMS["fusion_strategy"],
            candidate_factor=hybrid_candidate_factor or config.HYBRID_PARAMS["candidate_factor"],
            rrf_k=hybrid_rrf_k or config.HYBRID_PARAMS["rrf_k"],
        )
        return HybridRetriever.from_config(bm25, emb, hybrid_cfg)

    raise ValueError(
        f"Unknown model {model_name!r}. "
        f"Valid names: {list(config.MODEL_NAMES.values())}"
    )


# Public alias for benchmark and external orchestration layers.
build_retriever = _build_retriever


# ---------------------------------------------------------------------------
# EngineRuntime
# ---------------------------------------------------------------------------

class EngineRuntime:
    """Unified orchestrator for the IR system.

    One instance per execution.  Call ``run()`` to execute the full pipeline
    for the configured mode.  The return value is a structured result dict
    that evaluation or CI tooling can inspect programmatically.
    """

    def __init__(
        self,
        mode: RuntimeMode,
        cfg: RuntimeConfig | None = None,
    ) -> None:
        self._mode = mode
        self._cfg = cfg or RuntimeConfig(mode=mode)
        self._validate_config()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Execute the full pipeline for the configured mode and return results."""
        if self._mode == "stub":
            return self._run_stub()
        return self._run_real_pipeline()

    # ------------------------------------------------------------------
    # Mode dispatch
    # ------------------------------------------------------------------

    def _run_stub(self) -> dict[str, Any]:
        """Stub mode: contract validation + single-sample demo via stub pipeline."""
        from pipeline.search_pipeline import create_default_pipeline
        from utils.contract_validation import validate_all_contracts

        self._log("=== IR System — Stub Mode ===")
        self._log("Running contract validation …")
        validate_all_contracts()
        self._log("All contracts validated.")
        self._log("")

        self._log("Running stub pipeline (single sample query) …")
        pipeline = create_default_pipeline(
            model=self._cfg.model,
            top_k=self._cfg.top_k,
        )
        result = pipeline.run()

        self._log("")
        self._log("Stub pipeline completed.")
        self._log(f"  Model: {result.model}")
        self._log(f"  Ranked results: {len(result.ranked_results)}")
        self._log(f"  Metrics: {result.metrics}")

        return {
            "mode": "stub",
            "contracts_validated": True,
            "model": result.model,
            "ranked_results": len(result.ranked_results),
            "metrics": result.metrics,
        }

    def _run_real_pipeline(self) -> dict[str, Any]:
        """Integrated / evaluation mode: real BEIR/NQ data through real retrievers."""
        dataset_name = self._cfg.dataset_name
        doc_limit = self._cfg.effective_doc_limit()
        query_limit = self._cfg.effective_query_limit()
        model = self._cfg.model
        top_k = self._cfg.top_k

        self._log(f"=== IR System — {self._mode.title()} Mode ===")
        self._log(f"Dataset  : {dataset_name}")
        self._log(f"Model    : {model}")
        self._log(
            f"Limits   : docs={doc_limit or 'all'}, "
            f"queries={query_limit or 'all'}, top_k={top_k}"
        )
        self._log("")

        # ── 1. Dataset ────────────────────────────────────────────────
        self._log("1. Loading dataset …")
        t0 = time.monotonic()
        documents = load_documents(limit=doc_limit, dataset_name=dataset_name)
        queries = load_queries(limit=query_limit, dataset_name=dataset_name)
        qrels = load_qrels(dataset_name=dataset_name)
        self._log(
            f"   {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups  ({time.monotonic() - t0:.1f}s)"
        )

        if not documents:
            raise RuntimeError("No documents loaded — cannot run pipeline.")
        if not queries:
            raise RuntimeError("No queries loaded — cannot run pipeline.")

        # ── 2. Preprocessing ───────────────────────────────────────────
        preprocessing = create_preprocessing_manager(self._mode)
        self._log(
            f"   Preprocessing: {type(preprocessing.lexical).__name__} "
            f"(profile={preprocessing.lexical.profile_name})"
        )
        from preprocessing.validation import (
            validate_preprocessing_for_mode,
            validate_preprocessing_symmetry,
        )

        # ── 3. Retriever + SearchEngine ───────────────────────────────
        self._log(f"2. Building retriever ({model}) …")
        t0 = time.monotonic()
        retriever = _build_retriever(
            model,
            documents,
            preprocessing,
            hybrid_mode=self._cfg.hybrid_mode,
            hybrid_fusion=self._cfg.hybrid_fusion,
            hybrid_candidate_factor=self._cfg.hybrid_candidate_factor,
            hybrid_rrf_k=self._cfg.hybrid_rrf_k,
        )
        self._validate_no_stub_leakage(retriever)
        engine = SearchEngine(retrievers={model: retriever})
        self._log(f"   Retriever ready ({time.monotonic() - t0:.1f}s)")

        # ── 4. Support services ───────────────────────────────────────
        query_refiner = create_query_refiner()
        ranker = RankingService(ranker=ScoreRanker())
        evaluator = EvaluationService()
        self._validate_preprocessor_for_mode(preprocessing)
        self._validate_all_stages_present(
            preprocessing, query_refiner, engine, ranker, evaluator
        )

        # ── 5. Multi-query pipeline ───────────────────────────────────
        self._log(f"3. Running pipeline on {len(queries)} queries …")
        run_results: RunResults = {}
        failed: list[str] = []

        for query in queries:
            try:
                refined = query_refiner.refine(query)
                results = engine.search(
                    refined.query.text,
                    model=model,
                    top_k=top_k,
                )
                ranked = ranker.rank(results)
                run_results[query.query_id] = ranked
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{query.query_id}: {exc}")

        if failed:
            self._log(f"   WARNING: {len(failed)} queries failed:")
            for msg in failed[:5]:
                self._log(f"     {msg}")

        self._log(f"   Completed {len(run_results)}/{len(queries)} queries via SearchEngine.")

        # ── 6. Evaluation ─────────────────────────────────────────────
        self._log("4. Evaluating …")
        eval_qrels = {qid: qrels[qid] for qid in run_results if qid in qrels}
        covered = len(eval_qrels)
        metrics = evaluator.evaluate(run_results, eval_qrels, k=top_k)

        # ── 7. Report ─────────────────────────────────────────────────
        self._log("")
        self._log("=== Results ===")
        self._log(f"  Queries with qrels : {covered}/{len(run_results)}")
        for name, value in metrics.items():
            self._log(f"  {name:25s}: {value:.4f}")
        self._log("")

        return {
            "mode": self._mode,
            "dataset": dataset_name,
            "model": model,
            "documents_indexed": len(documents),
            "queries_evaluated": len(run_results),
            "queries_with_qrels": covered,
            "failed_queries": len(failed),
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Fail fast if the runtime is misconfigured."""
        valid_modes = ("stub", "integrated", "evaluation")
        if self._mode not in valid_modes:
            raise ValueError(
                f"Invalid mode {self._mode!r}. Valid modes: {valid_modes}"
            )
        valid_models = set(config.MODEL_NAMES.values())
        if self._cfg.model not in valid_models:
            raise ValueError(
                f"Unknown model {self._cfg.model!r}. Valid models: {sorted(valid_models)}"
            )

    def _validate_preprocessor_for_mode(self, preprocessing: PreprocessingManager) -> None:
        """Ensure real modes use lexical_full and stub mode uses stub_placeholder."""
        if self._mode == "stub":
            if preprocessing.lexical.profile_name != "stub_placeholder":
                raise RuntimeError("stub mode must use stub_placeholder profile")
            return

        if preprocessing.lexical.profile_name != "lexical_full":
            raise RuntimeError(
                f"Real modes must use lexical_full profile, got "
                f"{preprocessing.lexical.profile_name!r}"
            )
        if preprocessing.embedding.profile_name != "embedding_light":
            raise RuntimeError(
                f"Real modes must use embedding_light profile, got "
                f"{preprocessing.embedding.profile_name!r}"
            )

    def _validate_no_stub_leakage(self, retriever: Any) -> None:
        """Prevent StubRetriever from being used in integrated / evaluation mode."""
        if self._mode == "stub":
            return
        from retrieval.stub_retriever import StubRetriever

        if isinstance(retriever, StubRetriever):
            raise RuntimeError(
                f"StubRetriever cannot be used in {self._mode!r} mode. "
                "Real retrievers built from BEIR/NQ data are required. "
                "Use RuntimeMode='stub' for contract tests only."
            )

    def _validate_all_stages_present(self, *components: Any) -> None:
        """Ensure every pipeline stage was successfully instantiated."""
        for component in components:
            if component is None:
                raise RuntimeError(
                    "A required pipeline stage is None. "
                    "Ensure all services are correctly constructed before run()."
                )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)
