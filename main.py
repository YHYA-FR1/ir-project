"""IR system entry point — single source of truth for execution.

Usage
-----
python main.py                   # integrated mode (default)
python main.py --mode stub       # contract validation + stub demo
python main.py --mode integrated # real retrievers, 1 000 docs, 20 queries
python main.py --mode evaluation # real retrievers, 5 000 docs, 100 queries
python main.py --mode integrated --model bm25 --doc-limit 500
python main.py --mode evaluation --model tfidf --doc-limit full --query-limit full
python main.py --mode evaluation --model bm25 --doc-limit full --query-limit full
python main.py --compare-all
python -m benchmark --scaling

Switching --mode changes ALL system components simultaneously.
No logic, no stubs, and no demos live here — see runtime/ for orchestration.
"""

from __future__ import annotations

import argparse

from runtime.engine_runtime import EngineRuntime
from runtime.runtime_mode import RuntimeConfig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IR system — unified runtime entry point.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["stub", "integrated", "evaluation"],
        default="integrated",
        help="Execution mode: stub (demo), integrated (real/limited), evaluation (real/full).",
    )
    parser.add_argument(
        "--model",
        choices=["tfidf", "bm25", "embedding", "hybrid"],
        default="tfidf",
        help="Retrieval model to use in integrated / evaluation mode.",
    )
    parser.add_argument(
        "--doc-limit",
        default=None,
        metavar="N|full",
        help="Document limit, or 'full' for entire corpus (~382k).",
    )
    parser.add_argument(
        "--query-limit",
        default=None,
        metavar="N|full",
        help="Query limit, or 'full' for all test queries (49).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        metavar="K",
        help="Number of documents to retrieve per query.",
    )
    parser.add_argument(
        "--enable-prf",
        action="store_true",
        help="Enable PRF query refinement (lexical + hybrid models; default off).",
    )
    parser.add_argument(
        "--enable-wordnet",
        action="store_true",
        help="Enable WordNet query expansion in integrated / evaluation mode.",
    )
    parser.add_argument(
        "--enable-embedding",
        action="store_true",
        help="Ingest the official dataset corpus into PostgreSQL (no retrieval run).",
    )
    parser.add_argument(
        "--ingest-limit",
        type=int,
        default=None,
        metavar="N",
        help="Optional document cap for PostgreSQL ingestion (full corpus when omitted).",
    )
    parser.add_argument(
        "--ingest-force",
        action="store_true",
        help="Re-ingest documents even when the dataset is already stored.",
    )
    parser.add_argument(
        "--purge-legacy-dataset",
        action="store_true",
        help="Remove on-disk caches and evaluation artifacts for superseded datasets.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run integrity, index-cache, and document-store smoke checks.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full model comparison benchmark (all models, baseline vs enhanced).",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Aggregate full-scale evaluation artifacts into a comparative report.",
    )
    parser.add_argument(
        "--full-benchmark",
        action="store_true",
        help="Run full-corpus evaluation across all retrieval configurations.",
    )
    parser.add_argument(
        "--benchmark-doc-limit",
        default="1000",
        metavar="N|full",
        help="Document limit when --benchmark is set.",
    )
    parser.add_argument(
        "--benchmark-query-limit",
        default="50",
        metavar="N|full",
        help="Query limit when --benchmark is set.",
    )
    parser.add_argument(
        "--hybrid-mode",
        choices=["parallel", "serial"],
        default=None,
        help="Hybrid pipeline mode (only when --model hybrid).",
    )
    parser.add_argument(
        "--hybrid-fusion",
        choices=["rrf", "weighted"],
        default=None,
        help="Hybrid fusion strategy for parallel mode (only when --model hybrid).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run query-refinement ablation study (five conditions, all models).",
    )
    parser.add_argument(
        "--ablation-doc-limit",
        type=int,
        default=1000,
        metavar="N",
        help="Document limit when --ablation is set.",
    )
    parser.add_argument(
        "--ablation-query-limit",
        type=int,
        default=50,
        metavar="N",
        help="Query limit when --ablation is set.",
    )
    parser.add_argument(
        "--refinement-eval",
        action="store_true",
        help=(
            "Compare baseline vs WordNet-only vs embedding-only vs PRF-only "
            "vs full refinement pipeline."
        ),
    )
    parser.add_argument(
        "--refinement-eval-doc-limit",
        type=int,
        default=1000,
        metavar="N",
        help="Document limit when --refinement-eval is set.",
    )
    parser.add_argument(
        "--refinement-eval-query-limit",
        type=int,
        default=50,
        metavar="N",
        help="Query limit when --refinement-eval is set.",
    )
    parser.add_argument(
        "--rag-eval",
        action="store_true",
        help="Compare baseline retrieval vs RAG retrieval (IR metrics + coverage).",
    )
    parser.add_argument(
        "--rag-eval-doc-limit",
        type=int,
        default=1000,
        metavar="N",
        help="Document limit when --rag-eval is set.",
    )
    parser.add_argument(
        "--rag-eval-query-limit",
        type=int,
        default=50,
        metavar="N",
        help="Query limit when --rag-eval is set.",
    )
    parser.add_argument(
        "--rag-eval-model",
        choices=["tfidf", "bm25", "embedding", "hybrid"],
        default="bm25",
        help="Retriever model when --rag-eval is set.",
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Run per-query error analysis across refinement ablation conditions.",
    )
    parser.add_argument(
        "--error-analysis-doc-limit",
        type=int,
        default=500,
        metavar="N",
        help="Document limit when --error-analysis is set.",
    )
    parser.add_argument(
        "--error-analysis-query-limit",
        type=int,
        default=30,
        metavar="N",
        help="Query limit when --error-analysis is set.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    import config
    from utils.limit_parsing import parse_doc_limit, parse_query_limit

    doc_limit = parse_doc_limit(args.doc_limit)
    query_limit = parse_query_limit(args.query_limit)
    benchmark_doc_limit = parse_doc_limit(args.benchmark_doc_limit)
    benchmark_query_limit = parse_query_limit(args.benchmark_query_limit)

    if args.full_benchmark:
        from benchmark.full_benchmark_runner import run_full_benchmark

        run_full_benchmark()
    elif args.compare_all:
        from benchmark.compare_all import generate_comparative_report

        generate_comparative_report()
    elif args.purge_legacy_dataset:
        from dataset.migration import purge_legacy_dataset_artifacts

        report = purge_legacy_dataset_artifacts()
        print("Legacy dataset purge complete.")
        for key, value in report.to_dict().items():
            print(f"  {key}: {value}")
        if report.errors:
            raise SystemExit(1)
    elif args.smoke:
        from dataset.smoke import run_smoke_checks as run_dataset_smoke
        from evaluation.smoke import run_smoke_checks as run_eval_smoke
        from indexing.smoke import run_smoke_checks as run_index_smoke

        reports = [
            ("dataset migration", run_dataset_smoke()),
            ("evaluation integrity", run_eval_smoke()),
            ("index cache", run_index_smoke()),
        ]
        if config.DOCUMENT_STORE_ENABLED:
            from dataset.document_store.smoke import run_smoke_checks as run_store_smoke

            reports.append(
                (
                    "document store",
                    run_store_smoke(dataset_name=config.DATASET_NAME),
                )
            )
        else:
            print("Document store smoke skipped (IR_DOCUMENT_STORE_ENABLED is off).")

        exit_code = 0
        for label, report in reports:
            print(report.render())
            print("")
            if not report.passed:
                exit_code = 1
        raise SystemExit(exit_code)
    elif args.ingest_documents:
        from dataset.document_store.ingest import ingest_documents

        report = ingest_documents(
            limit=args.ingest_limit,
            force=args.ingest_force,
        )
        if report.skipped_existing:
            print(
                f"Dataset {report.dataset_name!r} already loaded "
                f"({report.total_in_store} documents). Use --ingest-force to re-ingest."
            )
        else:
            print(
                f"Ingested {report.inserted} documents for {report.dataset_name!r}; "
                f"total in store: {report.total_in_store}."
            )
    elif args.error_analysis:
        from analysis.config import ErrorAnalysisConfig
        from analysis.runner import run_error_analysis

        analysis_cfg = ErrorAnalysisConfig(
            dataset_name=config.DATASET_NAME,
            doc_limit=args.error_analysis_doc_limit,
            query_limit=args.error_analysis_query_limit,
            top_k=args.top_k,
            models=list(config.MODEL_NAMES.values()),
        )
        run_error_analysis(analysis_cfg)
    elif args.ablation:
        from benchmark.ablation_config import AblationStudyConfig
        from benchmark.ablation_runner import run_ablation_study

        ablation_cfg = AblationStudyConfig(
            dataset_name=config.DATASET_NAME,
            doc_limit=args.ablation_doc_limit,
            query_limit=args.ablation_query_limit,
            top_k=args.top_k,
            models=list(config.MODEL_NAMES.values()),
        )
        run_ablation_study(ablation_cfg)
    elif args.refinement_eval:
        from benchmark.refinement_evaluation import (
            RefinementEvalStudyConfig,
            run_refinement_evaluation,
        )

        eval_cfg = RefinementEvalStudyConfig(
            dataset_name=config.DATASET_NAME,
            doc_limit=args.refinement_eval_doc_limit,
            query_limit=args.refinement_eval_query_limit,
            top_k=args.top_k,
            models=list(config.MODEL_NAMES.values()),
        )
        run_refinement_evaluation(eval_cfg)
    elif args.rag_eval:
        from benchmark.rag_evaluation import RAGEvalStudyConfig, run_rag_evaluation

        rag_eval_cfg = RAGEvalStudyConfig(
            dataset_name=config.DATASET_NAME,
            doc_limit=args.rag_eval_doc_limit,
            query_limit=args.rag_eval_query_limit,
            top_k=args.top_k,
            model=config.MODEL_NAMES.get(args.rag_eval_model, args.rag_eval_model),
        )
        run_rag_evaluation(rag_eval_cfg)
    elif args.benchmark:
        from benchmark.config import BenchmarkConfig
        from benchmark.runner import run_benchmark

        bench_cfg = BenchmarkConfig(
            doc_limit=benchmark_doc_limit if benchmark_doc_limit is not None else config.FULL_DOC_COUNT,
            query_limit=benchmark_query_limit if benchmark_query_limit is not None else config.FULL_QUERY_LIMIT,
            top_k=args.top_k,
            enable_prf=args.enable_prf,
        )
        run_benchmark(bench_cfg)
    else:
        cfg = RuntimeConfig(
            mode=args.mode,
            model=config.MODEL_NAMES.get(args.model, args.model),
            doc_limit=doc_limit,
            query_limit=query_limit,
            top_k=args.top_k,
            enable_prf=args.enable_prf,
            enable_wordnet_expansion=args.enable_wordnet,
            enable_embedding_expansion=args.enable_embedding,
            hybrid_mode=args.hybrid_mode or config.HYBRID_PARAMS["mode"],
            hybrid_fusion=args.hybrid_fusion or config.HYBRID_PARAMS["fusion_strategy"],
        )

        runtime = EngineRuntime(mode=args.mode, cfg=cfg)
        runtime.run()
