"""Single orchestration point for the entire IR system.

EngineRuntime is the ONLY way the system should be executed.
All three modes share the same component interfaces and the same
SearchEngine-as-router contract.  Nothing outside this module should
wire retrievers, evaluators, or query refiners together for production use.

Execution modes
---------------
stub        Contract validation + single-sample stub demo.
            Uses StubRetriever and PlaceholderTextPreprocessor.
            No real dataset download is required.
integrated  Real retrievers on a limited Touché 2020 v2 slice (1 000 docs / 20 queries).
            Fast, suitable for development iteration.
evaluation  Real retrievers on a larger Touché 2020 v2 slice (full corpus / all queries).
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
from typing import Any, Callable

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
    resolve_doc_text_from_resolver,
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
    cache_telemetry: dict[str, Any] | None = None,
    runtime_cfg: RuntimeConfig | None = None,
    preprocessing_mode: str = "integrated",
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
    resolved_hybrid_mode = hybrid_mode or config.HYBRID_PARAMS["mode"]
    resolved_hybrid_fusion = hybrid_fusion or config.HYBRID_PARAMS["fusion_strategy"]
    resolved_candidate_factor = (
        hybrid_candidate_factor or config.HYBRID_PARAMS["candidate_factor"]
    )
    resolved_rrf_k = hybrid_rrf_k or config.HYBRID_PARAMS["rrf_k"]
    enable_prf = bool(runtime_cfg.enable_prf) if runtime_cfg is not None else False

    cache_kwargs = {
        "preprocessing_mode": preprocessing_mode,
        "runtime_cfg": runtime_cfg,
        "enable_prf": enable_prf,
        "hybrid_mode": resolved_hybrid_mode if model_name == config.MODEL_NAMES["hybrid"] else None,
        "hybrid_fusion": resolved_hybrid_fusion if model_name == config.MODEL_NAMES["hybrid"] else None,
        "hybrid_candidate_factor": (
            resolved_candidate_factor if model_name == config.MODEL_NAMES["hybrid"] else None
        ),
        "hybrid_rrf_k": resolved_rrf_k if model_name == config.MODEL_NAMES["hybrid"] else None,
    }

    def _finalize_cache_telemetry(component_modes: dict[str, str]) -> None:
        if cache_telemetry is None or not component_modes:
            return
        for label, mode in component_modes.items():
            cache_telemetry[f"{label}_cache_mode"] = mode
        modes = list(component_modes.values())
        if any(mode == "cold" for mode in modes):
            cache_telemetry["cache_mode"] = "cold"
        elif modes and all(mode == "warm" for mode in modes):
            cache_telemetry["cache_mode"] = "warm"

    def _merge_component_telemetry(component: dict[str, Any], *, prefix: str = "") -> None:
        if cache_telemetry is None:
            return
        for key, value in component.items():
            if key == "cache_mode":
                continue
            dest = f"{prefix}{key}" if prefix else key
            cache_telemetry[dest] = value

    def _log_phase_timings(telemetry: dict[str, Any] | None) -> None:
        if telemetry is None or log is None:
            return
        phases = telemetry.get("phase_timings_seconds")
        if not isinstance(phases, dict) or not phases:
            return
        for name, seconds in phases.items():
            log(f"   phase {name}: {seconds:.3f}s")

    if model_name == config.MODEL_NAMES["tfidf"]:
        component_telemetry: dict[str, str] = {}
        retriever = build_tfidf_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
            telemetry=component_telemetry,
            **cache_kwargs,
        )
        _finalize_cache_telemetry({"tfidf": component_telemetry.get("cache_mode", "cold")})
        return retriever

    if model_name == config.MODEL_NAMES["bm25"]:
        component_telemetry = {}
        retriever = build_bm25_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            k1=resolved_k1,
            b=resolved_b,
            log=log,
            telemetry=component_telemetry,
            **cache_kwargs,
        )
        _finalize_cache_telemetry({"bm25": component_telemetry.get("cache_mode", "cold")})
        _merge_component_telemetry(component_telemetry)
        _log_phase_timings(component_telemetry)
        return retriever

    if model_name == config.MODEL_NAMES["embedding"]:
        component_telemetry = {}
        retriever = build_embedding_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
            telemetry=component_telemetry,
            **cache_kwargs,
        )
        _finalize_cache_telemetry(
            {"embedding": component_telemetry.get("cache_mode", "cold")}
        )
        return retriever

    if model_name == config.MODEL_NAMES["hybrid"]:
        from retrieval.hybrid_retriever import HybridConfig, HybridRetriever

        preprocessing.hybrid_bundle()
        bm25_telemetry: dict[str, Any] = {}
        emb_telemetry: dict[str, str] = {}
        bm25 = build_bm25_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            k1=resolved_k1,
            b=resolved_b,
            log=log,
            telemetry=bm25_telemetry,
            **cache_kwargs,
        )
        emb = build_embedding_retriever(
            documents,
            preprocessing,
            dataset_name=cache_dataset,
            use_cache=use_index_cache,
            invalidate_cache_flag=invalidate_index_cache,
            log=log,
            telemetry=emb_telemetry,
            **cache_kwargs,
        )
        _finalize_cache_telemetry(
            {
                "bm25": bm25_telemetry.get("cache_mode", "cold"),
                "embedding": emb_telemetry.get("cache_mode", "cold"),
            }
        )
        _merge_component_telemetry(bm25_telemetry, prefix="bm25_")
        _log_phase_timings(bm25_telemetry)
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


def _process_rss_mb() -> float:
    """Return current process RSS in MiB (0.0 when psutil is unavailable)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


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
    runtime_context: Any | None = None,
    preprocessing: Any | None = None,
    documents: dict[str, Any] | None = None,
    log_refinement: Callable[[list[str]], None] | None = None,
) -> list[SearchResult]:
    """Run one query through the enhanced refinement + retrieval path."""
    from pipeline.refinement_execution import execute_enhanced_query
    from query_refinement.refinement_logging import format_refinement_log_lines

    refiner_config = query_refiner.config
    if prf_state is None:
        from preprocessing.preprocessing_manager import create_preprocessing_manager

        preprocessing = preprocessing or create_preprocessing_manager("integrated")
        prf_state = resolve_prf_runtime_state(refiner_config, model, preprocessing)

    if (
        runtime_context is None
        and documents is not None
        and preprocessing is not None
        and (
            refiner_config.embedding_expansion_enabled()
            or refiner_config.prf_expansion_enabled()
        )
    ):
        from runtime.refinement_context import build_refinement_runtime_context

        runtime_context, built_prf = build_refinement_runtime_context(
            refinement_config=refiner_config,
            model_name=model,
            retriever=retriever,
            documents=documents,
            preprocessing=preprocessing,
            engine=engine,
        )
        if prf_context is None:
            prf_context = built_prf

    prf_active = should_run_prf_orchestration(prf_state, prf_context)

    outcome = execute_enhanced_query(
        query,
        refiner=query_refiner,
        search=lambda text, k: engine.search(text, model=model, top_k=k),
        top_k=top_k,
        runtime_context=runtime_context,
        prf_context=prf_context,
        prf_pipeline_active=prf_active,
    )

    if log_refinement is not None and outcome.refinement_trace:
        log_refinement(format_refinement_log_lines(outcome.refinement_trace))

    return ranker.rank(outcome.ranked_results)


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
        """Integrated / evaluation mode: real Touché 2020 v2 data through real retrievers."""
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
        if self._cfg.build_only:
            self._log("Build-only: index/cache build will skip query loop and evaluation.")
        self._log("")

        # ── 1. Dataset ────────────────────────────────────────────────
        self._log("1. Loading dataset …")
        t0 = time.monotonic()
        ram_before_mb = _process_rss_mb()
        documents = load_documents(limit=doc_limit, dataset_name=dataset_name)
        queries = load_queries(limit=query_limit, dataset_name=dataset_name)
        qrels = load_qrels(dataset_name=dataset_name)
        load_documents_seconds = time.monotonic() - t0
        ram_after_load_mb = _process_rss_mb()
        self._log(
            f"   {len(documents)} docs, {len(queries)} queries, "
            f"{len(qrels)} qrel groups  ({load_documents_seconds:.1f}s)"
        )

        if not documents:
            raise RuntimeError("No documents loaded — cannot run pipeline.")
        if not self._cfg.build_only and not queries:
            raise RuntimeError("No queries loaded — cannot run pipeline.")

        from runtime.document_resolution import create_document_resolution_layer

        document_resolver = create_document_resolution_layer(
            dataset_name=dataset_name,
            documents=documents,
        )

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
        cache_telemetry: dict[str, Any] = {}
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
            cache_telemetry=cache_telemetry,
            runtime_cfg=self._cfg,
            preprocessing_mode=self._mode,
        )
        self._validate_no_stub_leakage(retriever)
        indexing_seconds = time.monotonic() - t0
        ram_after_index_mb = _process_rss_mb()
        self._log(f"   Retriever ready ({indexing_seconds:.1f}s, RAM {ram_after_index_mb:.0f} MB)")

        if self._cfg.build_only:
            telemetry = self._build_runtime_telemetry(
                dataset_name=dataset_name,
                document_count=len(documents),
                query_count=len(queries),
                qrel_count=len(qrels),
                cache_telemetry=cache_telemetry,
                load_documents_seconds=load_documents_seconds,
                indexing_seconds=indexing_seconds,
                ram_before_mb=ram_before_mb,
                ram_after_load_mb=ram_after_load_mb,
                ram_after_index_mb=ram_after_index_mb,
            )
            self._log_telemetry_summary(telemetry)
            return {
                "mode": self._mode,
                "build_only": True,
                "dataset": dataset_name,
                "model": model,
                "documents_indexed": len(documents),
                "doc_limit": doc_limit,
                "query_limit": query_limit,
                "use_index_cache": self._cfg.use_index_cache,
                "telemetry": telemetry,
            }

        engine = SearchEngine(retrievers={model: retriever})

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

        prf_context = None
        runtime_context = None
        if (
            refinement_config.embedding_expansion_enabled()
            or refinement_config.prf_expansion_enabled()
        ):
            from runtime.refinement_context import build_refinement_runtime_context

            runtime_context, prf_context = build_refinement_runtime_context(
                refinement_config=refinement_config,
                model_name=model,
                retriever=retriever,
                documents=doc_map,
                preprocessing=preprocessing,
                engine=engine,
            )
        if prf_state.pipeline_active and prf_context is None:
            prf_context = build_prf_context_for_model(
                model_name=model,
                retriever=retriever,
                preprocessing=preprocessing,
                resolve_doc_text=resolve_doc_text_from_resolver(document_resolver),
            )

        any_advanced = any(
            (
                refinement_config.wordnet_expansion_enabled(),
                refinement_config.embedding_expansion_enabled(),
                refinement_config.prf_expansion_enabled(),
            )
        )
        logged_refinement_sample = False

        query_latencies_ms: list[float] = []
        t_queries = time.monotonic()

        for query in queries:
            try:
                t_q = time.monotonic()

                def _log_refinement(lines: list[str]) -> None:
                    nonlocal logged_refinement_sample
                    if not self._cfg.verbose or not any_advanced:
                        return
                    if logged_refinement_sample and len(queries) > 1:
                        return
                    logged_refinement_sample = True
                    self._log(f"   Refinement trace ({query.query_id}):")
                    for line in lines:
                        self._log(line)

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
                    runtime_context=runtime_context,
                    preprocessing=preprocessing,
                    documents=doc_map,
                    log_refinement=_log_refinement,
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
        self._log("4. Evaluating (official dataset qrels only) …")
        from evaluation.integrity import run_official_evaluation

        metrics, provenance = run_official_evaluation(
            evaluator,
            dataset_name=dataset_name,
            queries=queries,
            qrels=qrels,
            run_results=run_results,
            documents_count=len(documents),
            k=top_k,
        )
        covered = provenance.queries_with_qrels
        if provenance.excluded_without_qrels:
            self._log(
                f"   Excluded {len(provenance.excluded_without_qrels)} queries "
                "without official qrels"
            )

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
            "evaluation_provenance": provenance.to_metadata(),
            "document_resolver": {
                "dataset_name": dataset_name,
                "in_memory_docs": len(documents),
                "postgresql_enabled": config.DOCUMENT_STORE_ENABLED,
            },
        }

        telemetry = self._build_runtime_telemetry(
            dataset_name=dataset_name,
            document_count=len(documents),
            query_count=len(queries),
            qrel_count=len(qrels),
            cache_telemetry=cache_telemetry,
            load_documents_seconds=load_documents_seconds,
            indexing_seconds=indexing_seconds,
            total_query_seconds=total_query_seconds,
            ram_before_mb=ram_before_mb,
            ram_after_load_mb=ram_after_load_mb,
            ram_after_index_mb=ram_after_index_mb,
            avg_latency_ms=avg_latency_ms,
            p50_latency_ms=p50_latency_ms,
            p95_latency_ms=p95_latency_ms,
        )
        result["telemetry"] = telemetry
        self._log_telemetry_summary(telemetry)

        if self._mode == "evaluation":
            from datetime import datetime, timezone

            from evaluation.report import RuntimeEvaluationArtifact
            from runtime.result_enrichment import build_run_result_document_index

            export_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            document_enrichment = build_run_result_document_index(
                run_results,
                document_resolver,
            )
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
                evaluation_provenance=provenance.to_metadata(),
                document_enrichment=document_enrichment,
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
                "Real retrievers built from the canonical dataset are required. "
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

    def _dataset_provenance_metadata(self, dataset_name: str) -> dict[str, str]:
        split_info = config.OFFICIAL_EVALUATION_SPLITS.get(dataset_name, {})
        return {
            "dataset": dataset_name,
            "evaluation_split": split_info.get("split", "unknown"),
            "query_source": split_info.get("query_source", ""),
            "qrel_source": split_info.get("qrel_source", ""),
        }

    def _build_runtime_telemetry(
        self,
        *,
        dataset_name: str,
        document_count: int,
        query_count: int,
        qrel_count: int,
        cache_telemetry: dict[str, str],
        load_documents_seconds: float,
        indexing_seconds: float,
        ram_before_mb: float,
        ram_after_load_mb: float,
        ram_after_index_mb: float,
        total_query_seconds: float = 0.0,
        avg_latency_ms: float = 0.0,
        p50_latency_ms: float = 0.0,
        p95_latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        telemetry: dict[str, Any] = {
            "document_count": document_count,
            "query_count": query_count,
            "qrel_count": qrel_count,
            "load_documents_seconds": round(load_documents_seconds, 3),
            "indexing_seconds": round(indexing_seconds, 3),
            "total_query_seconds": round(total_query_seconds, 3),
            "ram_before_mb": round(ram_before_mb, 1),
            "ram_after_load_mb": round(ram_after_load_mb, 1),
            "ram_after_index_mb": round(ram_after_index_mb, 1),
            "query_latency_avg_ms": round(avg_latency_ms, 3),
            "query_latency_p50_ms": round(p50_latency_ms, 3),
            "query_latency_p95_ms": round(p95_latency_ms, 3),
            "use_index_cache": self._cfg.use_index_cache,
            "cache_mode": (
                "disabled"
                if not self._cfg.use_index_cache
                else cache_telemetry.get("cache_mode", "unknown")
            ),
            "dataset_provenance": self._dataset_provenance_metadata(dataset_name),
        }
        for key, value in cache_telemetry.items():
            if key != "cache_mode":
                telemetry[key] = value
        return telemetry

    def _log_telemetry_summary(self, telemetry: dict[str, Any]) -> None:
        provenance = telemetry.get("dataset_provenance", {})
        self._log(
            f"   Telemetry: docs={telemetry.get('document_count')} "
            f"queries={telemetry.get('query_count')} "
            f"qrels={telemetry.get('qrel_count')} "
            f"cache={telemetry.get('cache_mode')} "
            f"split={provenance.get('evaluation_split', 'unknown')}"
        )

    def _log(self, message: str) -> None:
        if self._cfg.verbose:
            print(message)
