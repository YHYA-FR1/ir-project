"""CLI entry point: python -m benchmark"""

from __future__ import annotations

import argparse
from pathlib import Path

import config
from benchmark.config import BenchmarkConfig
from benchmark.runner import run_benchmark


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run IR retrieval benchmark across all models and conditions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default=config.DATASET_NAME,
        help="Dataset name (ir_datasets identifier).",
    )
    parser.add_argument(
        "--doc-limit",
        type=int,
        default=1000,
        metavar="N",
        help="Maximum documents to index.",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=50,
        metavar="N",
        help="Maximum queries to evaluate.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        metavar="K",
        help="Retrieval cutoff for metrics.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(config.MODEL_NAMES.values()),
        choices=list(config.MODEL_NAMES.values()),
        help="Retrieval models to benchmark.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["baseline", "enhanced"],
        choices=["baseline", "enhanced"],
        help="Evaluation conditions to compare.",
    )
    parser.add_argument(
        "--no-extra-features",
        action="store_true",
        help="Disable extra-feature path in enhanced condition.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.METRICS_DIR,
        help="Directory for markdown/CSV/JSON artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed recorded in metadata (determinism aid).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = BenchmarkConfig(
        dataset_name=args.dataset,
        doc_limit=args.doc_limit,
        query_limit=args.query_limit,
        top_k=args.top_k,
        models=args.models,
        conditions=args.conditions,
        enable_extra_features=not args.no_extra_features,
        output_dir=args.output_dir,
        seed=args.seed,
        verbose=not args.quiet,
    )
    report = run_benchmark(cfg)
    if not report.all_passed_validation:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
