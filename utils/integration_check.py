"""Full-system integration and algorithm validation on the canonical IR dataset.

Read-only checks — does not modify core algorithms. Produces a structured
PASS/FAIL report for dataset, retrievers, router, ranking, evaluation, and E2E.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import config
from dataset.loader import load_documents, load_queries, load_qrels
from evaluation.evaluation_service import EvaluationService
from query_refinement.query_refiner import create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.embedding_retriever import EmbeddingRetriever
from search_engine.search_service import (
    EmptyRegistryError,
    RetrieverNotFoundError,
    SearchEngine,
)
from utils.schemas import Document, Qrels, Query, SearchResult

# Conservative limits for repeatable integration runs on the canonical dataset.
DOC_LIMIT = 1000
QUERY_LIMIT = 20
TOP_K = 10


class _FakeEmbeddingEncoder:
    """Offline encoder for integration checks (no model download)."""

    _TOPIC_VECTORS = {
        "python": np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "java": np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "football": np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "basketball": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        "cooking": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "music": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "search": np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
        "information": np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0]),
        "retrieval": np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0]),
    }

    def __call__(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            matched = False
            for keyword, vector in self._TOPIC_VECTORS.items():
                if keyword in lowered:
                    vectors.append(vector)
                    matched = True
                    break
            if not matched:
                vectors.append(np.zeros(len(next(iter(self._TOPIC_VECTORS.values())))))
        return np.asarray(vectors, dtype=float)


@dataclass
class CheckResult:
    name: str
    passed: bool
    reason: str
    issues: list[str] = field(default_factory=list)


@dataclass
class IntegrationReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def render(self) -> str:
        lines = ["## Integration Report", ""]
        for result in self.results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"### {result.name}: **{status}**")
            lines.append(f"- {result.reason}")
            if result.issues:
                for issue in result.issues:
                    lines.append(f"- Issue: {issue}")
            lines.append("")
        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        lines.append(f"**Summary: {passed}/{total} checks passed**")
        return "\n".join(lines)


def _scores_descending(results: list[SearchResult]) -> bool:
    for i in range(len(results) - 1):
        if results[i].score < results[i + 1].score:
            return False
        if results[i].score == results[i + 1].score:
            if results[i].doc_id > results[i + 1].doc_id:
                return False
    return True


def _ranks_sequential(results: list[SearchResult]) -> bool:
    return [r.rank for r in results] == list(range(1, len(results) + 1))


def _finite_scores(results: list[SearchResult]) -> bool:
    return all(math.isfinite(r.score) for r in results)


def _doc_ids_in_corpus(results: list[SearchResult], doc_ids: set[str]) -> bool:
    return all(r.doc_id in doc_ids for r in results)


def _validate_dataset(report: IntegrationReport) -> tuple[list[Document], list[Query], Qrels]:
    issues: list[str] = []
    try:
        documents = load_documents(limit=DOC_LIMIT)
        queries = load_queries(limit=QUERY_LIMIT)
        qrels = load_qrels()
    except Exception as exc:
        report.add(
            CheckResult(
                "Dataset validation",
                False,
                f"Failed to load {config.DATASET_NAME} dataset components.",
                [str(exc)],
            )
        )
        return [], [], {}

    if not documents:
        issues.append("load_documents() returned empty list")
    if not queries:
        issues.append("load_queries() returned empty list")
    if not qrels:
        issues.append("load_qrels() returned empty dict")

    doc_ids = {d.doc_id for d in documents}
    query_ids = {q.query_id for q in queries}

    for doc in documents[:5]:
        if not doc.doc_id or not doc.text.strip():
            issues.append(f"Invalid document record: doc_id={doc.doc_id!r}")
            break

    for query in queries[:5]:
        if not query.query_id or not query.text.strip():
            issues.append(f"Invalid query record: query_id={query.query_id!r}")
            break

    # Sample qrel alignment (full qrels table is large)
    sample_qids = list(qrels.keys())[:200]
    orphan_qrels = sum(1 for qid in sample_qids if qid not in query_ids)
    if orphan_qrels > 0:
        issues.append(
            f"{orphan_qrels}/{len(sample_qids)} sampled qrel query_ids "
            "not in limited query slice (expected for partial query load)"
        )

    eval_queries = queries[:QUERY_LIMIT]
    eval_qids = {q.query_id for q in eval_queries}
    missing_qrels = [q.query_id for q in eval_queries if q.query_id not in qrels]
    if missing_qrels:
        issues.append(
            f"{len(missing_qrels)} evaluation queries lack qrels entries"
        )

    # Check qrel doc_ids exist in loaded document slice (sample)
    missing_docs = 0
    checked = 0
    for qid in eval_qids:
        for doc_id in list(qrels.get(qid, {}).keys())[:5]:
            checked += 1
            if doc_id not in doc_ids:
                missing_docs += 1
    if checked and missing_docs == checked:
        issues.append(
            "All sampled qrel doc_ids missing from document slice — "
            "increase DOC_LIMIT for corpus overlap"
        )

    passed = not any(
        i.startswith("load_") or "Invalid" in i or "lack qrels" in i
        for i in issues
    )
    report.add(
        CheckResult(
            "Dataset validation",
            passed,
            (
                f"Loaded {len(documents)} docs, {len(queries)} queries, "
                f"{len(qrels)} qrel query groups from {config.DATASET_NAME}."
            ),
            issues,
        )
    )
    return documents, queries, qrels


def _build_retrievers(
    documents: list[Document],
) -> dict[str, Any]:
    from preprocessing.preprocessing_manager import create_preprocessing_manager
    from runtime.engine_runtime import build_retriever

    manager = create_preprocessing_manager("evaluation")
    return {
        config.MODEL_NAMES["tfidf"]: build_retriever(
            config.MODEL_NAMES["tfidf"], documents, manager
        ),
        config.MODEL_NAMES["bm25"]: build_retriever(
            config.MODEL_NAMES["bm25"], documents, manager
        ),
        config.MODEL_NAMES["embedding"]: EmbeddingRetriever(
            documents,
            encoder=_FakeEmbeddingEncoder(),
            text_profile=manager.embedding,
        ),
        config.MODEL_NAMES["hybrid"]: build_retriever(
            config.MODEL_NAMES["hybrid"], documents, manager
        ),
    }


def _validate_retriever(
    name: str,
    retriever: Any,
    doc_ids: set[str],
    query_text: str,
) -> CheckResult:
    issues: list[str] = []
    try:
        r1 = retriever.search(query_text, top_k=TOP_K)
        r2 = retriever.search(query_text, top_k=TOP_K)
    except Exception as exc:
        return CheckResult(name, False, f"Search raised {type(exc).__name__}", [str(exc)])

    if not isinstance(r1, list):
        issues.append("search() did not return a list")
    elif r1:
        if not _ranks_sequential(r1):
            issues.append("Ranks are not sequential starting at 1")
        if not _scores_descending(r1):
            issues.append("Scores are not in descending order")
        if not _finite_scores(r1):
            issues.append("Non-finite scores detected")
        if not _doc_ids_in_corpus(r1, doc_ids):
            issues.append("Returned doc_id not in indexed corpus")
        if any(r.model != retriever.model_name for r in r1):
            issues.append(f"model field != {retriever.model_name!r}")
        if len(r1) > TOP_K:
            issues.append(f"Returned more than top_k={TOP_K} results")

    if r1 != [
        SearchResult(doc_id=r.doc_id, score=r.score, rank=r.rank, model=r.model)
        for r in r2
    ]:
        issues.append("Repeated search is not deterministic")

    empty = retriever.search("   ", top_k=TOP_K)
    if name == "BM25 correctness" and empty:
        issues.append("Empty query should return [] for BM25")

    return CheckResult(
        name,
        not issues,
        f"Isolated search on dataset slice: {len(r1)} results for sample query.",
        issues,
    )


def _validate_router(retrievers: dict[str, Any], query_text: str) -> CheckResult:
    issues: list[str] = []
    engine = SearchEngine(retrievers=retrievers)

    for model_name, retriever in retrievers.items():
        routed = engine.search(query_text, model=model_name, top_k=5)
        direct = retriever.search(query_text, top_k=5)
        if [r.doc_id for r in routed] != [r.doc_id for r in direct]:
            issues.append(f"Router result differs from direct call for model={model_name}")
        if routed and routed[0].model != model_name:
            issues.append(f"Wrong model tag for routed search: {model_name}")

    try:
        engine.search(query_text, model="nonexistent")
    except RetrieverNotFoundError:
        pass
    else:
        issues.append("Missing model should raise RetrieverNotFoundError")

    empty_engine = SearchEngine()
    try:
        empty_engine.search(query_text)
    except EmptyRegistryError:
        pass
    else:
        issues.append("Empty registry should raise EmptyRegistryError")

    # kwargs passthrough (TF-IDF accepts query_tokens)
    tfidf = retrievers[config.MODEL_NAMES["tfidf"]]
    tokens = ["test", "query"]
    kwargs_result = engine.search(
        "ignored",
        model="tfidf",
        top_k=3,
        query_tokens=tokens,
    )
    direct_kwargs = tfidf.search("ignored", top_k=3, query_tokens=tokens)
    if [r.doc_id for r in kwargs_result] != [r.doc_id for r in direct_kwargs]:
        issues.append("**kwargs not forwarded correctly through router")

    return CheckResult(
        "Router correctness",
        not issues,
        f"SearchEngine routes all {len(retrievers)} models correctly.",
        issues,
    )


def _validate_ranking(sample_results: list[SearchResult]) -> CheckResult:
    issues: list[str] = []
    shuffled = [
        SearchResult(doc_id=r.doc_id, score=r.score, rank=99, model=r.model)
        for r in reversed(sample_results)
    ]
    original_ranks = [r.rank for r in shuffled]

    ranked = RankingService(ranker=ScoreRanker()).rank(shuffled)
    if original_ranks == [r.rank for r in shuffled]:
        pass
    else:
        issues.append("Ranking mutated input in place")

    if ranked and not _ranks_sequential(ranked):
        issues.append("Ranking output ranks not sequential")
    if ranked and not _scores_descending(ranked):
        issues.append("Ranking output not sorted by score desc")

    if RankingService(ranker=ScoreRanker()).rank([]) != []:
        issues.append("Empty ranking input not handled safely")

    return CheckResult(
        "Ranking correctness",
        not issues,
        "RankingService produces sequential ranks without mutating input.",
        issues,
    )


def _validate_evaluation(
    run_results: dict[str, list[SearchResult]],
    qrels: Qrels,
) -> CheckResult:
    issues: list[str] = []
    service = EvaluationService()

    m1 = service.evaluate(run_results, qrels, k=TOP_K)
    m2 = service.evaluate(run_results, qrels, k=TOP_K)

    expected_keys = {"precision_at_k", "recall_at_k", "map_at_k", "ndcg_at_k"}
    if set(m1.keys()) != expected_keys:
        issues.append(f"Unexpected metric keys: {set(m1.keys())}")

    if m1 != m2:
        issues.append("Metrics not stable across repeated runs")

    for key, value in m1.items():
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            issues.append(f"Metric {key}={value} out of expected [0,1] range")

    # Zero-relevance query handling
    zero_qrels: Qrels = {qid: {} for qid in run_results}
    zero_metrics = service.evaluate(run_results, zero_qrels, k=TOP_K)
    if any(v != 0.0 for v in zero_metrics.values()):
        issues.append("Zero-relevance qrels should yield zero metrics")

    # Manual sanity: perfect retrieval for one query
    if run_results:
        qid = next(iter(run_results))
        rel_docs = list(qrels.get(qid, {}).keys())
        if rel_docs:
            perfect = {
                qid: [
                    SearchResult(doc_id=d, score=1.0, rank=i + 1, model="test")
                    for i, d in enumerate(rel_docs[:TOP_K])
                ]
            }
            perfect_qrels = {qid: {d: 1 for d in rel_docs[:TOP_K]}}
            pm = service.evaluate(perfect, perfect_qrels, k=TOP_K)
            if pm["precision_at_k"] < 1.0 or pm["recall_at_k"] < 1.0:
                issues.append("Perfect retrieval sanity check failed")

    return CheckResult(
        "Evaluation correctness",
        not issues,
        f"Evaluation on {len(run_results)} queries; metrics stable and in range.",
        issues,
    )


def _validate_logical_consistency(retrievers: dict[str, Any], query_text: str) -> CheckResult:
    issues: list[str] = []
    tfidf = retrievers["tfidf"].search(query_text, top_k=TOP_K)
    bm25 = retrievers["bm25"].search(query_text, top_k=TOP_K)
    emb = retrievers["embedding"].search(query_text, top_k=TOP_K)
    hybrid = retrievers["hybrid"].search(query_text, top_k=TOP_K, mode="parallel")

    if [r.doc_id for r in tfidf] == [r.doc_id for r in bm25] and tfidf and bm25:
        issues.append("TF-IDF and BM25 produced identical rankings (unexpected)")

    if [r.doc_id for r in tfidf] == [r.doc_id for r in emb] and tfidf and emb:
        issues.append("TF-IDF and Embeddings produced identical rankings")

    hybrid_ids = {r.doc_id for r in hybrid}
    bm25_ids = {r.doc_id for r in bm25}
    emb_ids = {r.doc_id for r in emb}
    if hybrid and hybrid_ids <= bm25_ids | emb_ids:
        pass  # hybrid draws from component candidates
    elif hybrid:
        issues.append("Hybrid results contain doc_ids outside BM25|Embedding union")

    if hybrid and all(r.model == "hybrid" for r in hybrid):
        pass
    else:
        issues.append("Hybrid retriever does not tag results as hybrid")

    return CheckResult(
        "Logical consistency",
        not issues,
        "Retrieval models produce distinct signals; hybrid combines sources.",
        issues,
    )


def _validate_e2e(
    documents: list[Document],
    queries: list[Query],
    qrels: Qrels,
    retrievers: dict[str, Any],
) -> CheckResult:
    issues: list[str] = []
    refiner = create_query_refiner()
    engine = SearchEngine(retrievers=retrievers)
    ranker = RankingService(ranker=ScoreRanker())
    evaluator = EvaluationService()

    run_results: dict[str, list[SearchResult]] = {}
    processed = 0

    for query in queries[:QUERY_LIMIT]:
        try:
            refined = refiner.refine(query)
            if refined.original.text != query.text:
                issues.append(f"Query refinement mutated original for {query.query_id}")
            results = engine.search(refined.query.text, model="tfidf", top_k=TOP_K)
            ranked = ranker.rank(results)
            run_results[query.query_id] = ranked
            processed += 1
        except Exception as exc:
            issues.append(f"Pipeline failed on {query.query_id}: {exc}")

    if processed < QUERY_LIMIT:
        issues.append(f"Only {processed}/{QUERY_LIMIT} queries completed")

    eval_qrels = {qid: qrels[qid] for qid in run_results if qid in qrels}
    from evaluation.integrity import prepare_official_evaluation

    bundle = prepare_official_evaluation(
        dataset_name=config.DATASET_NAME,
        queries=queries[:QUERY_LIMIT],
        qrels=qrels,
        run_results=run_results,
        documents_count=len(documents),
    )
    metrics = evaluator.evaluate(bundle.run_results, bundle.qrels, k=TOP_K)

    if not isinstance(metrics, dict):
        issues.append("Evaluation did not return dict")

    # Verify no direct retriever bypass — all results via router model tag
    for qid, results in run_results.items():
        if results and any(r.model != "tfidf" for r in results):
            issues.append(f"Unexpected model tag in E2E results for {qid}")

    return CheckResult(
        "End-to-end status",
        not issues,
        (
            f"Pipeline completed for {processed} queries; "
            f"P@10={metrics.get('precision_at_k', 0):.4f}."
        ),
        issues,
    )


def run_integration_check() -> IntegrationReport:
    report = IntegrationReport()
    documents, queries, qrels = _validate_dataset(report)
    if not documents or not queries:
        return report

    doc_ids = {d.doc_id for d in documents}
    sample_query = queries[0].text

    try:
        retrievers = _build_retrievers(documents)
    except Exception as exc:
        report.add(
            CheckResult(
                "Retriever build",
                False,
                "Failed to build retrievers on dataset slice.",
                [str(exc)],
            )
        )
        return report

    for label, key in [
        ("TF-IDF correctness", "tfidf"),
        ("BM25 correctness", "bm25"),
        ("Embeddings correctness", "embedding"),
        ("Hybrid correctness", "hybrid"),
    ]:
        report.add(
            _validate_retriever(
                label,
                retrievers[config.MODEL_NAMES[key]],
                doc_ids,
                sample_query,
            )
        )

    report.add(_validate_router(retrievers, sample_query))

    sample_results = retrievers[config.MODEL_NAMES["tfidf"]].search(
        sample_query, top_k=TOP_K
    )
    report.add(_validate_ranking(sample_results))

    # Build run results for evaluation from all retrievers on eval queries
    eval_run: dict[str, list[SearchResult]] = {}
    for query in queries[:QUERY_LIMIT]:
        eval_run[query.query_id] = retrievers[config.MODEL_NAMES["bm25"]].search(
            query.text, top_k=TOP_K
        )
    eval_qrels = {qid: qrels[qid] for qid in eval_run if qid in qrels}
    from evaluation.integrity import prepare_official_evaluation

    bundle = prepare_official_evaluation(
        dataset_name=config.DATASET_NAME,
        queries=queries[:QUERY_LIMIT],
        qrels=qrels,
        run_results=eval_run,
        documents_count=len(documents),
    )
    report.add(_validate_evaluation(bundle.run_results, bundle.qrels))

    report.add(_validate_logical_consistency(retrievers, sample_query))
    report.add(_validate_e2e(documents, queries, qrels, retrievers))

    return report


def main() -> int:
    report = run_integration_check()
    print(report.render())
    return 0 if all(r.passed for r in report.results) else 1


if __name__ == "__main__":
    sys.exit(main())
