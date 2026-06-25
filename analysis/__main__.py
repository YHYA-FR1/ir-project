"""CLI entry point: python -m analysis"""

from __future__ import annotations

import argparse
from pathlib import Path

import config
from analysis.config import ErrorAnalysisConfig
from analysis.runner import run_error_analysis


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run per-query error analysis across refinement ablation conditions.",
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
        default=500,
        metavar="N",
        help="Maximum documents to index.",
    )
    parser.add_argument(
        "--query-limit",
        type=int,
        default=30,
        metavar="N",
        help="Maximum queries to analyze.",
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
        default=["bm25", "tfidf"],
        choices=list(config.MODEL_NAMES.values()),
        help="Retrieval models to analyze.",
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
        help="Random seed recorded in metadata.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal progress output.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = ErrorAnalysisConfig(
        dataset_name=args.dataset,
        doc_limit=args.doc_limit,
        query_limit=args.query_limit,
        top_k=args.top_k,
        models=args.models,
        output_dir=str(args.output_dir),
        seed=args.seed,
        verbose=not args.quiet,
    )
    report = run_error_analysis(cfg)
    if not report.records:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
