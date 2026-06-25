"""Dataset loading service — single source of truth for dataset access."""

from dataset.loader import (
    DatasetLoadError,
    DatasetSamples,
    clear_dataset_cache,
    count_qrel_judgments,
    download_dataset,
    get_dataset_evaluation_info,
    iter_documents,
    iter_queries,
    load_dataset,
    load_documents,
    load_official_query_id_set,
    load_qrels,
    load_qrels_debug,
    load_queries,
    peek_first_samples,
)

__all__ = [
    "DatasetLoadError",
    "DatasetSamples",
    "clear_dataset_cache",
    "count_qrel_judgments",
    "download_dataset",
    "get_dataset_evaluation_info",
    "iter_documents",
    "iter_queries",
    "load_dataset",
    "load_documents",
    "load_official_query_id_set",
    "load_qrels",
    "load_qrels_debug",
    "load_queries",
    "peek_first_samples",
]
