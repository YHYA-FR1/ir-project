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

PRF (pseudo-relevance feedback) is opt-in via ``RuntimeConfig.enable_prf`` (default
off). When enabled, the runtime resolves model support explicitly and routes lexical
models through ``pipeline/prf_orchestration``; unsupported models are logged and
skipped — never silently activated.
"""

from __future__ import annotations

import math
import statistics
import time
from pathlib import Path
from typing import Any

import psutil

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
from runtime.prf_mode import (
    build_prf_context_for_model,
    format_prf_skip_note,
    format_prf_status_line,
    refinement_config_for_runtime,
    resolve_prf_runtime_state,
    should_run_prf_orchestration,
)
from runtime.runtime_mode import RuntimeConfig, RuntimeMode
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, RunResults, SearchResult


# ---------------------------------------------------------------------------
# Internal retriever factory
# ---------------------------------------------------------------------------

def _build_retriever(
    model_name: str,
    documents: list[Document],
    preprocessing: PreprocessingManager,
    *,
    dataset_name: str | None = None,
    use_index_cache: bool = True,
    invalidate_index_cache: bool = False,
    hybrid_mode: str | None = None,
    hybrid_fusion: str | None = None,
    hybrid_candidate_factor: int | None = None,
    hybrid_rrf_k: int | None = None,
    bm25_k1: float | None = None,
    bm25_b: float | None = None,
    log: Any | None = None,
) -> Any:
    """Instantiate and fit the requested retriever on the provided corpus.

    When ``dataset_name`` is provided, tries to load a cached index first and
    saves after a successful rebuild. Missing or invalid cache falls back safely.
    """
    from indexing.retriever_cache import (
        build_bm25_retriever,
        build_embedding_retriever,
        build_tfidf_retriever,
    )

    resolved_k1 = bm25_k1 if bm25_k1 is not None else config.BM25_PARAMS["k1"]
    resolved_b = bm25_b if bm25_b is not None else config.BM25_PARAMS["b"]
    cache_dataset = dataset_name if use_index_cache else None

    if model_name == config.MODEL_NAMES["tfidf"]:
        return build_tfidf_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
        )

    if model_name == config.MODEL_NAMES["bm25"]:
        return build_bm25_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            k1=resolved_k1,
            b=resolved_b,
            log=log,
        )

    if model_name == config.MODEL_NAMES["embedding"]:
        return build_embedding_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
        )

    if model_name == config.MODEL_NAMES["hybrid"]:
        from retrieval.hybrid_retriever import HybridConfig, HybridRetriever

        bundle = preprocessing.hybrid_bundle()
        bm25 = build_bm25_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            k1=resolved_k1,
            b=resolved_b,
            log=log,
        )
        emb = build_embedding_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
        )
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


def execute_query_search(
    query: Query,
    *,
    model: str,
    top_k: int,
    engine: SearchEngine,
    query_refiner: Any,
    ranker: RankingService,
    retriever: Any,
    prf_context: Any | None = None,
    prf_state: Any | None = None,
) -> list[SearchResult]:
    """Run one query through the same refine/search/PRF path as ``EngineRuntime``."""
    from pipeline.prf_orchestration import orchestrate_prf_search

    refiner_config = query_refiner.config
    if prf_state is None:
        from preprocessing.preprocessing_manager import create_preprocessing_manager

        preprocessing = create_preprocessing_manager("integrated")
        prf_state = resolve_prf_runtime_state(refiner_config, model, preprocessing)

    prf_active = should_run_prf_orchestration(prf_state, prf_context)

    if prf_active:
        orchestrated = orchestrate_prf_search(
            query,
            query_refiner=query_refiner,
            retriever=retriever,
            prf_context=prf_context,
            top_k=top_k,
            search=lambda text, k: engine.search(text, model=model, top_k=k),
        )
        return ranker.rank(orchestrated.final_results)

    refined = query_refiner.refine(query)
    results = engine.search(refined.query.text, model=model, top_k=top_k)
    return ranker.rank(results)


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
        self._log(f"PRF toggle: enable_prf={self._cfg.enable_prf}")
        self._log("")

        # ── 1. Dataset ────────────────────────────────────────────────
        self._log("1. Loading dataset …")
        t0 = time.monotonic()
        ram_before_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        documents = load_documents(limit=doc_limit, dataset_name=dataset_name)
        queries = load_queries(limit=query_limit, dataset_name=dataset_name)
        qrels = load_qrels(dataset_name=dataset_name)
        load_documents_seconds = time.monotonic() - t0
        ram_after_load_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        self._log(
            f"   {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups  ({load_documents_seconds:.1f}s)"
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
            dataset_name=dataset_name,
            use_index_cache=self._cfg.use_index_cache,
            invalidate_index_cache=self._cfg.invalidate_index_cache,
            hybrid_mode=self._cfg.hybrid_mode,
            hybrid_fusion=self._cfg.hybrid_fusion,
            hybrid_candidate_factor=self._cfg.hybrid_candidate_factor,
            hybrid_rrf_k=self._cfg.hybrid_rrf_k,
            bm25_k1=self._cfg.bm25_k1,
            bm25_b=self._cfg.bm25_b,
            log=self._log if self._cfg.use_index_cache else None,
        )
        self._validate_no_stub_leakage(retriever)
        engine = SearchEngine(retrievers={model: retriever})
        indexing_seconds = time.monotonic() - t0
        ram_after_index_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        self._log(f"   Retriever ready ({indexing_seconds:.1f}s, RAM {ram_after_index_mb:.0f} MB)")

        # ── 4. Support services ───────────────────────────────────────
        refinement_config = refinement_config_for_runtime(self._cfg)
        query_refiner = create_query_refiner(refinement_config)
        prf_state = resolve_prf_runtime_state(refinement_config, model, preprocessing)
        self._log(format_prf_status_line(prf_state))
        skip_note = format_prf_skip_note(prf_state)
        if skip_note:
            self._log(f"   WARNING: {skip_note}")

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
        doc_map = {doc.doc_id: doc for doc in documents}

        prf_context = None
        if prf_state.pipeline_active:
            prf_context = build_prf_context_for_model(
                model_name=model,
                retriever=retriever,
                documents=doc_map,
                preprocessing=preprocessing,
            )

        query_latencies_ms: list[float] = []
        t_queries = time.monotonic()

        for query in queries:
            try:
                t_q = time.monotonic()
                ranked = execute_query_search(
                    query,
                    model=model,
                    top_k=top_k,
                    engine=engine,
                    query_refiner=query_refiner,
                    ranker=ranker,
                    retriever=retriever,
                    prf_context=prf_context,
                    prf_state=prf_state,
                )
                query_latencies_ms.append((time.monotonic() - t_q) * 1000.0)
                run_results[query.query_id] = ranked
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{query.query_id}: {exc}")

        total_query_seconds = time.monotonic() - t_queries
        if query_latencies_ms:
            avg_latency_ms = statistics.mean(query_latencies_ms)
            sorted_latencies = sorted(query_latencies_ms)
            p50_latency_ms = sorted_latencies[len(sorted_latencies) // 2]
            p95_idx = min(int(len(sorted_latencies) * 0.95), len(sorted_latencies) - 1)
            p95_latency_ms = sorted_latencies[p95_idx]
            self._log(
                f"   Query latency: avg={avg_latency_ms:.1f}ms "
                f"p50={p50_latency_ms:.1f}ms p95={p95_latency_ms:.1f}ms "
                f"({total_query_seconds:.1f}s total)"
            )
        else:
            avg_latency_ms = p50_latency_ms = p95_latency_ms = 0.0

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

        result: dict[str, Any] = {
            "mode": self._mode,
            "dataset": dataset_name,
            "model": model,
            "documents_indexed": len(documents),
            "queries_evaluated": len(run_results),
            "queries_with_qrels": covered,
            "failed_queries": len(failed),
            "metrics": metrics,
            "doc_limit": doc_limit,
            "query_limit": query_limit,
            "top_k": top_k,
            "enable_prf": self._cfg.enable_prf,
            "prf": prf_state.to_metadata(),
        }

        if self._mode == "evaluation":
            from datetime import datetime, timezone

            from evaluation.report import RuntimeEvaluationArtifact

            export_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            telemetry = {
                "load_documents_seconds": round(load_documents_seconds, 3),
                "indexing_seconds": round(indexing_seconds, 3),
                "total_query_seconds": round(total_query_seconds, 3),
                "ram_before_mb": round(ram_before_mb, 1),
                "ram_after_load_mb": round(ram_after_load_mb, 1),
                "ram_after_index_mb": round(ram_after_index_mb, 1),
                "query_latency_avg_ms": round(avg_latency_ms, 3),
                "query_latency_p50_ms": round(p50_latency_ms, 3),
                "query_latency_p95_ms": round(p95_latency_ms, 3),
            }
            artifact = RuntimeEvaluationArtifact.from_runtime_run(
                mode=self._mode,
                dataset_name=dataset_name,
                model=model,
                doc_limit=doc_limit,
                query_limit=query_limit,
                top_k=top_k,
                documents_indexed=len(documents),
                queries_evaluated=len(run_results),
                queries_with_qrels=covered,
                failed_queries=len(failed),
                metrics=metrics,
                timestamp=export_stamp,
                telemetry=telemetry,
                enable_prf=self._cfg.enable_prf,
            )
            output_dir = Path(self._cfg.output_dir or config.METRICS_DIR)
            artifact_paths = artifact.save(output_dir)
            result["artifact_paths"] = {
                label: str(path) for label, path in artifact_paths.items()
            }
            self._log("Artifacts saved:")
            for label, path in artifact_paths.items():
                self._log(f"  {label}: {path}")
            self._log("")

        return result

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
