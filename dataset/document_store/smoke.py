"""Smoke checks for the PostgreSQL document store."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace

from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.factory import reset_document_store_cache
from dataset.document_store.repository import PostgreSQLDocumentStore
from ui.services import _serialize_result
from utils.schemas import Document, SearchResult

import config


@dataclass
class SmokeCheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class SmokeReport:
    results: list[SmokeCheckResult] = field(default_factory=list)

    def add(self, result: SmokeCheckResult) -> None:
        self.results.append(result)

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.results)

    def render(self) -> str:
        lines = ["## Document Store Smoke Report", ""]
        for result in self.results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"- **{result.name}**: {status} — {result.detail}")
        lines.append("")
        passed = sum(1 for result in self.results if result.passed)
        lines.append(f"**Summary: {passed}/{len(self.results)} checks passed**")
        return "\n".join(lines)


def _check_roundtrip(store: PostgreSQLDocumentStore, dataset_name: str) -> SmokeCheckResult:
    sample = Document(
        doc_id="__smoke_roundtrip__",
        title="Smoke Test",
        text="Full original document body for roundtrip validation.",
    )
    try:
        store.upsert_documents([sample], dataset_name=dataset_name)
        loaded = store.get_by_id(sample.doc_id, dataset_name=dataset_name)
        if loaded is None or loaded.text != sample.text:
            return SmokeCheckResult(
                "insert/read roundtrip",
                False,
                "Stored document could not be read back with identical content.",
            )
        return SmokeCheckResult(
            "insert/read roundtrip",
            True,
            "Insert and read by doc_id returned full content.",
        )
    except Exception as exc:
        return SmokeCheckResult("insert/read roundtrip", False, str(exc))


def _check_top_k_display(store: PostgreSQLDocumentStore, dataset_name: str) -> SmokeCheckResult:
    sample = Document(
        doc_id="__smoke_topk__",
        title="Top-K Preview",
        text="This passage must appear in serialized top-k search output.",
    )
    try:
        store.upsert_documents([sample], dataset_name=dataset_name)
        resolve = lambda doc_id: store.get_by_id(doc_id, dataset_name=dataset_name)
        payload = _serialize_result(
            SearchResult(doc_id=sample.doc_id, score=0.9, rank=1, model="tfidf"),
            resolve,
            query_text="passage",
        )
        if payload["full_text"] != sample.text:
            return SmokeCheckResult(
                "top-k display fetch",
                False,
                "Serialized result did not include full document text.",
            )
        return SmokeCheckResult(
            "top-k display fetch",
            True,
            "Top-k serialization resolved full_text from the document store.",
        )
    except Exception as exc:
        return SmokeCheckResult("top-k display fetch", False, str(exc))


def run_smoke_checks(*, dataset_name: str | None = None) -> SmokeReport:
    reset_document_store_cache()
    report = SmokeReport()
    resolved_dataset = dataset_name or config.DATASET_NAME
    settings = replace(DocumentStoreConfig.from_project_config(), enabled=True)
    try:
        store = PostgreSQLDocumentStore(settings)
        store.initialize()
    except Exception as exc:
        report.add(
            SmokeCheckResult(
                "store availability",
                False,
                f"Document store is not available: {exc}",
            )
        )
        return report

    report.add(
        SmokeCheckResult(
            "store availability",
            True,
            f"Connected to table {store.settings.table_name!r}.",
        )
    )
    report.add(
        SmokeCheckResult(
            "canonical dataset scope",
            resolved_dataset == config.DATASET_NAME,
            f"Smoke checks run against dataset {resolved_dataset!r}.",
        )
    )
    report.add(_check_roundtrip(store, resolved_dataset))
    report.add(_check_top_k_display(store, resolved_dataset))
    return report


def main() -> int:
    report = run_smoke_checks()
    print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
