"""Explore Touché 2020 v2 samples via the centralized dataset loader."""

from __future__ import annotations

from dataset.loader import load_dataset, load_documents, load_queries, load_qrels


def main() -> None:
    dataset = load_dataset()
    print(dataset)

    print("\nFirst 3 documents:")
    for doc in load_documents(limit=3):
        print("=" * 80)
        print("ID:", doc.doc_id)
        print("TEXT:", doc.text[:300])

    print("\nFirst 3 queries:")
    for query in load_queries(limit=3):
        print(query)

    print("\nFirst 3 qrel judgments (debug preview only):")
    from dataset.loader import load_qrels_debug

    qrels = load_qrels_debug(limit=3)
    for query_id, judgments in list(qrels.items())[:3]:
        print(query_id, judgments)


if __name__ == "__main__":
    main()
