"""Bulk ingestion CLI for the PostgreSQL document store."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.repository import IngestReport, PostgreSQLDocumentStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest the official IR dataset corpus into PostgreSQL.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset name (defaults to config.DATASET_NAME).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap for smoke/debug ingestion (full corpus when omitted).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ingest even when documents for the dataset are already stored.",
    )
    return parser


def ingest_documents(
    *,
    dataset_name: str | None = None,
    limit: int | None = None,
    force: bool = False,
) -> IngestReport:
    """Programmatic entry point used by CLI and smoke checks."""
    settings = replace(DocumentStoreConfig.from_project_config(), enabled=True)
    store = PostgreSQLDocumentStore(settings)
    return store.ingest_from_dataset(
        dataset_name=dataset_name,
        limit=limit,
        skip_if_loaded=not force,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    report = ingest_documents(
        dataset_name=args.dataset,
        limit=args.limit,
        force=args.force,
    )
    if report.skipped_existing:
        print(
            f"Dataset {report.dataset_name!r} already loaded "
            f"({report.total_in_store} documents). Use --force to re-ingest."
        )
    else:
        print(
            f"Ingested {report.inserted} documents for {report.dataset_name!r}; "
            f"total in store: {report.total_in_store}."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
