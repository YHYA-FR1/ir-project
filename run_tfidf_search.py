"""Simple CLI runner for TF-IDF search experiments.

Uses the same preprocessing and query-refinement path as runtime/UI:
  PreprocessingManager (lexical_full) -> QueryRefiner -> TfidfRetriever

Usage:
    python run_tfidf_search.py --limit 2000 --query "what is information retrieval"
"""

from __future__ import annotations

import argparse
from textwrap import shorten

import config
from dataset.loader import load_documents
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.query_refiner import create_query_refiner
from runtime.engine_runtime import _build_retriever
from utils.schemas import Query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TF-IDF search quickly.")
    parser.add_argument(
        "--limit",
        type=int,
        default=2000,
        help="How many documents to load for indexing.",
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query text.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DEFAULT_TOP_K,
        help="Number of top results to return.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=config.DATASET_NAME,
        help="Dataset name for ir_datasets.load().",
    )
    parser.add_argument(
        "--no-refine",
        action="store_true",
        help="Skip query refinement (spell correction / expansion).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading documents (limit={args.limit}) from '{args.dataset}'...")
    documents = load_documents(dataset_name=args.dataset, limit=args.limit)
    if not documents:
        print("No documents loaded.")
        return

    preprocessing = create_preprocessing_manager("integrated")
    profile_name = preprocessing.profile_label_for_model(config.MODEL_NAMES["tfidf"])
    print(f"Preprocessing profile: {profile_name}")

    retriever = _build_retriever(config.MODEL_NAMES["tfidf"], documents, preprocessing)

    search_query = args.query
    if not args.no_refine:
        refiner = create_query_refiner()
        refinement = refiner.refine(Query(query_id="cli_query", text=args.query))
        search_query = refinement.query.text
        print()
        print(f"Original query: {args.query}")
        print("Query refinement:")
        if refinement.changed:
            step_names = ", ".join(
                step.name for step in refinement.steps if step.before != step.after
            )
            print(f"  Applied: {step_names or 'unknown'}")
        else:
            print("  Applied: none")
        for step in refinement.steps:
            if step.before != step.after:
                print(f"  - {step.name}: {step.before!r} -> {step.after!r}")
        print(f"Final query used for search: {search_query}")
    else:
        print()
        print(f"Query: {args.query}")
        print("Query refinement: disabled")

    results = retriever.search(search_query, top_k=args.top_k)
    if not results:
        print("No results found.")
        return

    doc_map = {document.doc_id: document for document in documents}
    print()
    print(f"Indexed docs: {len(documents)}")
    print(f"Top-{args.top_k} results:")

    for result in results:
        document = doc_map.get(result.doc_id)
        preview = ""
        if document is not None:
            preview = shorten(document.text.replace("\n", " "), width=160, placeholder="...")
        print(
            f"[{result.rank}] doc_id={result.doc_id} "
            f"score={result.score:.4f} model={result.model}"
        )
        if preview:
            safe_preview = preview.encode("cp1256", errors="replace").decode("cp1256")
            print(f"    {safe_preview}")


if __name__ == "__main__":
    main()
