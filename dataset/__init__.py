"""Dataset loading service — single source of truth for dataset access."""

from dataset.loader import (
    DatasetLoadError,
    DatasetSamples,
    clear_dataset_cache,
    iter_documents,
    iter_queries,
    load_dataset,
    load_documents,
    load_qrels,
    load_qrels_debug,
    load_queries,
    peek_first_samples,
)

__all__ = [
    "DatasetLoadError",
    "DatasetSamples",
    "clear_dataset_cache",
    "iter_documents",
    "iter_queries",
    "load_dataset",
    "load_documents",
    "load_qrels",
    "load_qrels_debug",
    "load_queries",
    "peek_first_samples",
]
