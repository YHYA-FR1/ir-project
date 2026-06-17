"""Simple CLI runner for TF-IDF search experiments.

Usage:
    python run_tfidf_search.py --limit 2000 --query "what is information retrieval"
"""

from __future__ import annotations

import argparse
from textwrap import shorten

import config
from dataset.loader import load_documents
from preprocessing.text_preprocessor import PlaceholderTextPreprocessor
from retrieval.tfidf_retriever import TfidfRetriever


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading documents (limit={args.limit}) from '{args.dataset}'...")
    documents = load_documents(dataset_name=args.dataset, limit=args.limit)
    if not documents:
        print("No documents loaded.")
        return

    preprocessor = PlaceholderTextPreprocessor()
    tokenized_docs = [preprocessor.preprocess(document.text) for document in documents]

    retriever = TfidfRetriever(preprocessor=preprocessor)
    retriever.fit(documents, tokenized_docs)

    results = retriever.search(args.query, top_k=args.top_k)
    if not results:
        print("No results found.")
        return

    doc_map = {document.doc_id: document for document in documents}
    print()
    print(f"Query: {args.query}")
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
            print(f"    {preview}")


if __name__ == "__main__":
    main()
