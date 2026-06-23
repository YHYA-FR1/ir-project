"""IR system entry point — single source of truth for execution.

Usage
-----
python main.py                   # integrated mode (default)
python main.py --mode stub       # contract validation + stub demo
python main.py --mode integrated # real retrievers, 1 000 docs, 20 queries
python main.py --mode evaluation # real retrievers, 5 000 docs, 100 queries
python main.py --mode integrated --model bm25 --doc-limit 500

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
        type=int,
        default=None,
        metavar="N",
        help="Override default document limit for the selected mode.",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=None,
        metavar="N",
        help="Override default query limit for the selected mode.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        metavar="K",
        help="Number of documents to retrieve per query.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full model comparison benchmark (all models, baseline vs enhanced).",
    )
    parser.add_argument(
        "--benchmark-doc-limit",
        type=int,
        default=1000,
        metavar="N",
        help="Document limit when --benchmark is set.",
    )
    parser.add_argument(
        "--benchmark-query-limit",
        type=int,
        default=50,
        metavar="N",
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
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    import config

    if args.benchmark:
        from benchmark.config import BenchmarkConfig
        from benchmark.runner import run_benchmark

        bench_cfg = BenchmarkConfig(
            doc_limit=args.benchmark_doc_limit,
            query_limit=args.benchmark_query_limit,
            top_k=args.top_k,
        )
        run_benchmark(bench_cfg)
    else:
        cfg = RuntimeConfig(
            mode=args.mode,
            model=config.MODEL_NAMES.get(args.model, args.model),
            doc_limit=args.doc_limit,
            query_limit=args.query_limit,
            top_k=args.top_k,
            hybrid_mode=args.hybrid_mode or config.HYBRID_PARAMS["mode"],
            hybrid_fusion=args.hybrid_fusion or config.HYBRID_PARAMS["fusion_strategy"],
        )

        runtime = EngineRuntime(mode=args.mode, cfg=cfg)
        runtime.run()
