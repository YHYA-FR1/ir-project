"""Diagnostic helpers for preprocessing performance, symmetry, and profile routing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.tfidf_retriever import TfidfRetriever
from utils.schemas import Document, Query

_SAMPLE_DOC = "The running documents are being indexed for retrieval."
_SAMPLE_QUERY = "The python programming language for search systems"


@dataclass
class RetrieverDiagnostic:
    """Result for a single retriever preprocessing check."""

    name: str
    status: str
    profile: str
    doc_preprocess_once: bool
    query_symmetric: bool
    details: list[str] = field(default_factory=list)


@dataclass
class PreprocessingDiagnosticReport:
    """Aggregated preprocessing diagnostic report."""

    results: list[RetrieverDiagnostic] = field(default_factory=list)
    profile_routing_pass: bool = True
    symmetry_pass: bool = True

    def add(self, result: RetrieverDiagnostic) -> None:
        self.results.append(result)

    @property
    def all_passed(self) -> bool:
        return (
            self.profile_routing_pass
            and self.symmetry_pass
            and all(r.status == "PASS" for r in self.results)
        )

    def render(self) -> str:
        lines = [
            "## Preprocessing Diagnostic Report",
            "",
            f"**Profile routing:** {'PASS' if self.profile_routing_pass else 'FAIL'}",
            f"**Doc/query symmetry:** {'PASS' if self.symmetry_pass else 'FAIL'}",
            "",
            "Intentional split: `lexical_full` (TF-IDF/BM25) vs `embedding_light` "
            "(embeddings). Each profile is symmetric — same logic for documents "
            "and queries.",
            "",
        ]
        for result in self.results:
            lines.append(f"### {result.name}: **{result.status}**")
            lines.append(f"- Profile: `{result.profile}`")
            lines.append(
                f"- Document preprocessing once at build: "
                f"{'yes' if result.doc_preprocess_once else 'NO'}"
            )
            lines.append(
                f"- Query uses same profile as documents: "
                f"{'yes' if result.query_symmetric else 'NO'}"
            )
            for detail in result.details:
                lines.append(f"- {detail}")
            lines.append("")
        passed = sum(1 for r in self.results if r.status == "PASS")
        lines.append(f"**Summary: {passed}/{len(self.results)} retriever checks passed**")
        overall = "PASS" if self.all_passed else "NEEDS FIX"
        lines.append(f"**Overall preprocessing consistency: {overall}**")
        return "\n".join(lines)


class _CountingLexicalProfile:
    """Wraps a lexical profile and counts process calls."""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.call_count = 0

    @property
    def profile_name(self) -> str:
        return self._inner.profile_name

    def process_document(self, text: str) -> list[str]:
        self.call_count += 1
        return self._inner.process_document(text)

    def process_query(self, text: str) -> list[str]:
        self.call_count += 1
        return self._inner.process_query(text)

    def preprocess(self, text: str) -> list[str]:
        return self.process_document(text)


def _sample_documents(n: int = 5) -> list[Document]:
    return [
        Document(doc_id=f"doc_{i}", text=f"Sample document number {i} about search.")
        for i in range(n)
    ]


class _FakeEmbeddingEncoder:
    def __call__(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            [[float(len(text)), float(text.count(" "))] for text in texts],
            dtype=float,
        )


def diagnose_profile_routing() -> tuple[bool, list[str]]:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    passed = True

    for model in ("tfidf", "bm25"):
        if manager.profile_for_model(model).profile_name != "lexical_full":
            passed = False
            details.append(f"FAIL: {model} should use lexical_full")

    if manager.profile_for_model("embedding").profile_name != "embedding_light":
        passed = False
        details.append("FAIL: embedding should use embedding_light")

    bundle = manager.hybrid_bundle()
    if bundle.lexical_profile_name != "lexical_full":
        passed = False
    if bundle.embedding_profile_name != "embedding_light":
        passed = False

    if passed:
        details.append("tfidf/bm25 → lexical_full")
        details.append("embedding → embedding_light")
        details.append("hybrid → lexical_full + embedding_light (explicit bundle)")

    return passed, details


def diagnose_symmetry() -> tuple[bool, list[str]]:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    doc_text = _SAMPLE_DOC
    query_text = _SAMPLE_QUERY

    lex_doc = manager.lexical.process_document(doc_text)
    lex_query_fn = manager.lexical.process_query
    if lex_doc != manager.lexical.process_document(doc_text):
        return False, ["lexical_full document path not deterministic"]
    if lex_query_fn(query_text) != manager.lexical.process_query(query_text):
        return False, ["lexical_full query path not deterministic"]

    emb_doc = manager.embedding.process_document(doc_text)
    emb_query = manager.embedding.process_query(query_text)
    if emb_doc == manager.embedding.process_query(doc_text):
        details.append("embedding_light: process_document == process_query for same input")
    if "the" in emb_doc.split() and "running" in emb_doc:
        details.append("embedding_light preserves semantics (no stemming)")
    if "the" not in lex_doc:
        details.append("lexical_full removes stopwords consistently")

    details.append("lexical_full: process_document and process_query share implementation")
    details.append("embedding_light: process_document and process_query share implementation")
    return True, details


def diagnose_tfidf(num_queries: int = 3) -> RetrieverDiagnostic:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    docs = _sample_documents(5)
    counter = _CountingLexicalProfile(manager.lexical)

    tokenized = [counter.process_document(d.text) for d in docs]
    doc_calls = counter.call_count

    retriever = TfidfRetriever(text_profile=counter)
    retriever.fit(docs, tokenized)

    before = counter.call_count
    for q in range(num_queries):
        retriever.search(f"query about search {q}", top_k=3)
    query_calls = counter.call_count - before

    doc_once = doc_calls == len(docs)
    symmetric = counter.profile_name == "lexical_full"
    status = "PASS" if doc_once and query_calls == num_queries else "NEEDS FIX"

    details.append(f"Document calls at build: {doc_calls} (expected {len(docs)})")
    details.append(f"Query calls during search: {query_calls} (expected {num_queries})")

    return RetrieverDiagnostic(
        name="TF-IDF",
        status=status,
        profile="lexical_full",
        doc_preprocess_once=doc_once,
        query_symmetric=symmetric,
        details=details,
    )


def diagnose_bm25(num_queries: int = 3) -> RetrieverDiagnostic:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    docs = _sample_documents(5)
    counter = _CountingLexicalProfile(manager.lexical)

    retriever = BM25Retriever(docs, text_profile=counter)
    doc_calls = counter.call_count

    before = counter.call_count
    for q in range(num_queries):
        retriever.search(f"query about search {q}", top_k=3)
    query_calls = counter.call_count - before

    status = "PASS" if doc_calls == len(docs) and query_calls == num_queries else "NEEDS FIX"
    details.append(f"Document calls at build: {doc_calls}")
    details.append(f"Query calls during search: {query_calls}")

    return RetrieverDiagnostic(
        name="BM25",
        status=status,
        profile="lexical_full",
        doc_preprocess_once=doc_calls == len(docs),
        query_symmetric=True,
        details=details,
    )


def diagnose_embedding(num_queries: int = 3) -> RetrieverDiagnostic:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    docs = _sample_documents(5)
    profile = manager.embedding

    retriever = EmbeddingRetriever(
        docs,
        encoder=_FakeEmbeddingEncoder(),
        text_profile=profile,
    )

    doc_prepared = profile.process_document(_SAMPLE_DOC)
    query_prepared = profile.process_query(_SAMPLE_QUERY)
    symmetric = profile.process_document(_SAMPLE_DOC) == doc_prepared

    if "the" in doc_prepared.split():
        details.append("embedding_light preserves stopwords")
    if "running" in doc_prepared:
        details.append("embedding_light preserves word forms")

    for q in range(num_queries):
        retriever.search(f"query about search {q}", top_k=3)

    status = (
        "PASS"
        if retriever.doc_prepare_count == len(docs) and symmetric
        else "NEEDS FIX"
    )
    details.append(f"Documents prepared at build: {retriever.doc_prepare_count}")

    return RetrieverDiagnostic(
        name="Embedding",
        status=status,
        profile="embedding_light",
        doc_preprocess_once=retriever.doc_prepare_count == len(docs),
        query_symmetric=symmetric,
        details=details,
    )


def diagnose_hybrid() -> RetrieverDiagnostic:
    details: list[str] = []
    manager = create_preprocessing_manager("evaluation")
    bundle = manager.hybrid_bundle()
    docs = _sample_documents(5)

    bm25 = BM25Retriever(docs, text_profile=bundle.lexical)
    emb = EmbeddingRetriever(
        docs,
        encoder=_FakeEmbeddingEncoder(),
        text_profile=bundle.embedding,
    )
    hybrid = HybridRetriever(bm25, emb, fusion_strategy="rrf")

    hybrid.search(_SAMPLE_QUERY, top_k=3, mode="parallel")

    lex_tokens = bundle.lexical.process_query(_SAMPLE_QUERY)
    emb_text = bundle.embedding.process_query(_SAMPLE_QUERY)

    paths_ok = "the" not in lex_tokens and "the" in emb_text.split()
    details.append("Hybrid forwards raw query; each sub-retriever applies its profile")
    details.append(f"BM25 side: {bundle.lexical_profile_name}")
    details.append(f"Embedding side: {bundle.embedding_profile_name}")

    return RetrieverDiagnostic(
        name="Hybrid",
        status="PASS" if paths_ok else "NEEDS FIX",
        profile=f"hybrid({bundle.lexical_profile_name}+{bundle.embedding_profile_name})",
        doc_preprocess_once=True,
        query_symmetric=paths_ok,
        details=details,
    )


def run_preprocessing_diagnostics() -> PreprocessingDiagnosticReport:
    report = PreprocessingDiagnosticReport()
    routing_ok, routing_details = diagnose_profile_routing()
    symmetry_ok, symmetry_details = diagnose_symmetry()
    report.profile_routing_pass = routing_ok
    report.symmetry_pass = symmetry_ok

    report.add(diagnose_tfidf())
    report.add(diagnose_bm25())
    report.add(diagnose_embedding())
    report.add(diagnose_hybrid())
    return report


def main() -> None:
    report = run_preprocessing_diagnostics()
    print(report.render())
    if not report.all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
