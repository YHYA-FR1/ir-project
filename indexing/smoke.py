"""Smoke checks for on-disk index cache warm/cold behaviour."""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import config
from indexing.index_cache import cache_is_valid, cache_path_for_key
from indexing.retriever_cache import build_tfidf_retriever, make_cache_key
from preprocessing.preprocessing_manager import create_preprocessing_manager
from utils.schemas import Document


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
        lines = ["## Index Cache Smoke Report", ""]
        for result in self.results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"- **{result.name}**: {status} — {result.detail}")
        lines.append("")
        passed = sum(1 for result in self.results if result.passed)
        lines.append(f"**Summary: {passed}/{len(self.results)} checks passed**")
        return "\n".join(lines)


def _sample_documents() -> list[Document]:
    return [
        Document(doc_id="d1", text="alpha retrieval smoke test document"),
        Document(doc_id="d2", text="beta lexical indexing validation corpus"),
        Document(doc_id="d3", text="gamma cache warm start roundtrip sample"),
    ]


def _with_temp_tfidf_root(action: Any) -> SmokeCheckResult:
    original_root = config.TFIDF_MODEL_DIR
    with tempfile.TemporaryDirectory() as tmp:
        config.TFIDF_MODEL_DIR = Path(tmp) / "tfidf"
        try:
            return action()
        finally:
            config.TFIDF_MODEL_DIR = original_root


def _check_cache_roundtrip() -> SmokeCheckResult:
    def _run() -> SmokeCheckResult:
        documents = _sample_documents()
        preprocessing = create_preprocessing_manager("integrated")
        dataset_name = "__index_smoke__"
        key = make_cache_key(
            model=config.MODEL_NAMES["tfidf"],
            dataset_name=dataset_name,
            documents=documents,
            preprocessing=preprocessing,
        )
        cache_path = cache_path_for_key(key)

        try:
            telemetry: dict[str, str] = {}
            retriever = build_tfidf_retriever(
                documents,
                preprocessing,
                dataset_name=dataset_name,
                use_cache=True,
                invalidate_cache_flag=False,
                telemetry=telemetry,
            )
            if telemetry.get("cache_mode") != "cold":
                return SmokeCheckResult(
                    "cache save roundtrip",
                    False,
                    f"Expected cold start on first build, got {telemetry.get('cache_mode')!r}.",
                )
            if not cache_is_valid(cache_path, key):
                return SmokeCheckResult(
                    "cache save roundtrip",
                    False,
                    "Cache metadata or artifacts failed validation after cold build.",
                )

            results = retriever.search("alpha retrieval", top_k=2)
            if not results:
                return SmokeCheckResult(
                    "cache save roundtrip",
                    False,
                    "Retriever returned no results after cold build.",
                )

            warm_telemetry: dict[str, str] = {}
            warm_retriever = build_tfidf_retriever(
                documents,
                preprocessing,
                dataset_name=dataset_name,
                use_cache=True,
                invalidate_cache_flag=False,
                telemetry=warm_telemetry,
            )
            if warm_telemetry.get("cache_mode") != "warm":
                return SmokeCheckResult(
                    "cache save roundtrip",
                    False,
                    (
                        "Expected warm start on second build, got "
                        f"{warm_telemetry.get('cache_mode')!r}."
                    ),
                )

            warm_results = warm_retriever.search("alpha retrieval", top_k=2)
            if [r.doc_id for r in warm_results] != [r.doc_id for r in results]:
                return SmokeCheckResult(
                    "cache save roundtrip",
                    False,
                    "Warm-start retriever produced different rankings than cold build.",
                )

            return SmokeCheckResult(
                "cache save roundtrip",
                True,
                "Cold build persisted cache; warm start loaded identical rankings.",
            )
        except Exception as exc:
            return SmokeCheckResult("cache save roundtrip", False, str(exc))

    return _with_temp_tfidf_root(_run)


def _check_warm_start_skips_fit() -> SmokeCheckResult:
    def _run() -> SmokeCheckResult:
        documents = _sample_documents()
        preprocessing = create_preprocessing_manager("integrated")
        dataset_name = "__index_smoke_fit__"

        try:
            build_tfidf_retriever(
                documents,
                preprocessing,
                dataset_name=dataset_name,
                use_cache=True,
                invalidate_cache_flag=False,
            )

            telemetry: dict[str, str] = {}
            with patch("retrieval.tfidf_retriever.TfidfRetriever.fit") as mock_fit:
                build_tfidf_retriever(
                    documents,
                    preprocessing,
                    dataset_name=dataset_name,
                    use_cache=True,
                    invalidate_cache_flag=False,
                    telemetry=telemetry,
                )
                if mock_fit.called:
                    return SmokeCheckResult(
                        "warm start skips rebuild",
                        False,
                        "TfidfRetriever.fit was called during warm start.",
                    )

            if telemetry.get("cache_mode") != "warm":
                return SmokeCheckResult(
                    "warm start skips rebuild",
                    False,
                    f"Expected warm cache mode, got {telemetry.get('cache_mode')!r}.",
                )
            return SmokeCheckResult(
                "warm start skips rebuild",
                True,
                "Warm start loaded cache without invoking TfidfRetriever.fit.",
            )
        except Exception as exc:
            return SmokeCheckResult("warm start skips rebuild", False, str(exc))

    return _with_temp_tfidf_root(_run)


def _check_bm25_warm_start_skips_tokenization() -> SmokeCheckResult:
    def _run() -> SmokeCheckResult:
        documents = _sample_documents()
        preprocessing = create_preprocessing_manager("integrated")
        dataset_name = "__index_smoke_bm25__"

        try:
            from indexing.retriever_cache import build_bm25_retriever

            build_bm25_retriever(
                documents,
                preprocessing,
                dataset_name=dataset_name,
                use_cache=True,
                invalidate_cache_flag=False,
                k1=config.BM25_PARAMS["k1"],
                b=config.BM25_PARAMS["b"],
            )

            telemetry: dict[str, str] = {}
            with patch("retrieval.bm25_retriever.BM25Retriever._tokenize_documents") as mock_tok:
                with patch("indexing.bm25_index.BM25Index.build") as mock_build:
                    build_bm25_retriever(
                        documents,
                        preprocessing,
                        dataset_name=dataset_name,
                        use_cache=True,
                        invalidate_cache_flag=False,
                        k1=config.BM25_PARAMS["k1"],
                        b=config.BM25_PARAMS["b"],
                        telemetry=telemetry,
                    )
                    if mock_tok.called:
                        return SmokeCheckResult(
                            "bm25 warm start skips tokenization",
                            False,
                            "BM25Retriever._tokenize_documents was called during warm start.",
                        )
                    if mock_build.called:
                        return SmokeCheckResult(
                            "bm25 warm start skips tokenization",
                            False,
                            "BM25Index.build was called during warm start.",
                        )

            if telemetry.get("cache_mode") != "warm":
                return SmokeCheckResult(
                    "bm25 warm start skips tokenization",
                    False,
                    f"Expected warm cache mode, got {telemetry.get('cache_mode')!r}.",
                )
            return SmokeCheckResult(
                "bm25 warm start skips tokenization",
                True,
                "Warm start loaded cache without corpus tokenization or index rebuild.",
            )
        except Exception as exc:
            return SmokeCheckResult("bm25 warm start skips tokenization", False, str(exc))

    original_root = config.BM25_MODEL_DIR
    with tempfile.TemporaryDirectory() as tmp:
        config.BM25_MODEL_DIR = Path(tmp) / "bm25"
        try:
            return _run()
        finally:
            config.BM25_MODEL_DIR = original_root


def run_smoke_checks() -> SmokeReport:
    report = SmokeReport()
    report.add(_check_cache_roundtrip())
    report.add(_check_warm_start_skips_fit())
    report.add(_check_bm25_warm_start_skips_tokenization())
    return report


def main() -> int:
    report = run_smoke_checks()
    print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
