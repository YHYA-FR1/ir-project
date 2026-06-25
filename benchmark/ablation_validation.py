"""Validation and reproducibility checks for the ablation study layer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from benchmark.ablation_config import (
    ABLATION_STAGE_ORDER,
    AblationCondition,
    AblationStudyConfig,
    all_ablation_conditions,
    get_ablation_condition,
)
from benchmark.ablation_report import (
    AblationRow,
    compute_stage_deltas,
    generate_honest_findings,
    metrics_are_valid,
)
from benchmark.ablation_runner import AblationRunner
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.refinement_config import RefinementConfig
from retrieval.bm25_retriever import BM25Retriever
from retrieval.embedding_retriever import EmbeddingRetriever
from utils.schemas import Document, Query


def _tiny_corpus() -> tuple[list[Document], list[Query], dict[str, dict[str, int]]]:
    documents = [
        Document("d1", "information retrieval vector space model ranking"),
        Document("d2", "query expansion pseudo relevance feedback retrieval"),
        Document("d3", "bm25 probabilistic ranking lexical retrieval"),
        Document("d4", "semantic embedding nearest neighbor expansion"),
    ]
    queries = [
        Query("q1", "retrieval ranking feedback"),
        Query("q2", "query expansion embedding"),
    ]
    qrels = {
        "q1": {"d1": 1, "d2": 1},
        "q2": {"d2": 1, "d4": 1},
    }
    return documents, queries, qrels


class _TinyEncoder:
    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = sum(ord(c) for c in text) % 997
            rows.append(
                np.array([(seed * (i + 1)) % 101 / 101.0 for i in range(8)], dtype=float)
            )
        return np.stack(rows)


def validate_ablation_condition_definitions() -> None:
    """Each named condition must map to explicit, distinct phase flags."""
    conditions = all_ablation_conditions()
    if len(conditions) != 5:
        raise ValueError("Ablation study must define exactly five conditions")

    names = [c.name for c in conditions]
    if names != list(ABLATION_STAGE_ORDER):
        raise ValueError("Ablation conditions must follow ABLATION_STAGE_ORDER")

    baseline = get_ablation_condition("baseline")
    if any(
        (
            baseline.enable_rule_based,
            baseline.enable_wordnet,
            baseline.enable_embedding,
            baseline.enable_prf,
        )
    ):
        raise ValueError("Baseline must disable all refinement phases")

    full = get_ablation_condition("rule_wordnet_embedding_prf")
    if not all(
        (
            full.enable_rule_based,
            full.enable_wordnet,
            full.enable_embedding,
            full.enable_prf,
        )
    ):
        raise ValueError("Full-stack condition must enable all phases")

    configs = {c.name: c.to_refinement_config() for c in conditions}
    if configs["baseline"].enable_spell_correction:
        raise ValueError("Baseline RefinementConfig must not enable spell correction")
    if not configs["rule_based"].enable_spell_correction:
        raise ValueError("Rule-based condition must enable spell correction")


def validate_ablation_config_isolation() -> None:
    """Distinct conditions must produce distinct RefinementConfig objects."""
    configs = [
        c.to_refinement_config(top_k=10) for c in all_ablation_conditions()
    ]
    signatures = [
        (
            cfg.enable_spell_correction,
            cfg.enable_synonym_expansion,
            cfg.enable_wordnet_expansion,
            cfg.enable_embedding_expansion,
            cfg.enable_prf,
            cfg.synonym_source,
        )
        for cfg in configs
    ]
    if len(set(signatures)) != len(signatures):
        raise ValueError("Ablation conditions must map to unique refinement configs")


def validate_ablation_delta_computation() -> None:
    """Stage deltas must be numeric and finite."""
    rows = [
        AblationRow(
            condition="baseline",
            model="tfidf",
            precision_at_k=0.1,
            recall_at_k=0.2,
            map_at_k=0.15,
            ndcg_at_k=0.12,
            query_count=10,
            doc_count=100,
            status="success",
        ),
        AblationRow(
            condition="rule_based",
            model="tfidf",
            precision_at_k=0.15,
            recall_at_k=0.25,
            map_at_k=0.18,
            ndcg_at_k=0.14,
            query_count=10,
            doc_count=100,
            status="success",
        ),
    ]
    deltas = compute_stage_deltas(rows)
    if not deltas:
        raise ValueError("Delta computation must produce at least one delta")
    if not math.isfinite(deltas[0].map_at_k_delta):
        raise ValueError("Delta values must be finite")

    findings = generate_honest_findings(rows, deltas)
    if not findings:
        raise ValueError("Honest findings must be generated from deltas")


def validate_ablation_metrics_shape() -> None:
    metrics = {
        "precision_at_k": 0.5,
        "recall_at_k": 0.4,
        "map_at_k": 0.45,
        "ndcg_at_k": 0.42,
    }
    if not metrics_are_valid(metrics):
        raise ValueError("Valid metrics must pass metrics_are_valid")
    bad = dict(metrics)
    bad["map_at_k"] = float("nan")
    if metrics_are_valid(bad):
        raise ValueError("NaN metrics must fail validation")


def validate_ablation_tiny_corpus_run() -> None:
    """Run a minimal ablation on an in-memory corpus (no dataset download)."""
    documents, queries, qrels = _tiny_corpus()
    preprocessing = create_preprocessing_manager("evaluation")

    class _TinyAblationRunner(AblationRunner):
        def _load_shared_corpus(self) -> tuple[list[Document], list[Query], Any]:
            return documents, queries, qrels

        def _build_model_retriever(
            self,
            model: str,
            docs: list[Document],
            prep: Any,
        ) -> Any:
            if model == "bm25":
                return BM25Retriever(docs, text_profile=prep.lexical)
            if model == "embedding":
                return EmbeddingRetriever(
                    docs,
                    encoder=_TinyEncoder(),
                    text_profile=prep.embedding,
                )
            raise ValueError(f"tiny ablation supports bm25/embedding only, got {model}")

    cfg = AblationStudyConfig(
        dataset_name="tiny/local",
        doc_limit=len(documents),
        query_limit=len(queries),
        top_k=3,
        models=["bm25", "embedding"],
        conditions=list(ABLATION_STAGE_ORDER),
        verbose=False,
    )
    report = _TinyAblationRunner(cfg).run()

    if len(report.rows) != 10:
        raise ValueError(f"Expected 10 ablation rows, got {len(report.rows)}")

    query_sets = {tuple(report.metadata.get("query_ids", []))}
    if len(query_sets) != 1:
        raise ValueError("All conditions must share the same query id set")

    if report.metadata.get("top_k") != 3:
        raise ValueError("Ablation must record fixed top_k in metadata")

    for row in report.rows:
        if row.status == "failed":
            raise ValueError(f"Tiny ablation row must not fail: {row.model}/{row.condition}")
        if not metrics_are_valid(row.metrics_dict()):
            raise ValueError(f"Invalid metrics in tiny ablation: {row.model}/{row.condition}")

    prf_partial = [
        r
        for r in report.rows
        if r.condition == "rule_wordnet_embedding_prf" and r.model == "embedding"
    ]
    if not prf_partial:
        raise ValueError("Expected PRF full-stack row for embedding model")
    if prf_partial[0].status != "partial":
        raise ValueError(
            "PRF full-stack on embedding model must be partial (PRF unsupported)"
        )
    if "PRF unsupported" not in prf_partial[0].notes:
        raise ValueError("Partial PRF row must document unsupported PRF")

    if not report.deltas:
        raise ValueError("Tiny ablation must compute deltas")
    if not report.artifact_paths:
        raise ValueError("Tiny ablation must export artifacts")


def validate_ablation_determinism() -> None:
    """Repeated tiny runs must produce identical metrics."""
    documents, queries, qrels = _tiny_corpus()
    preprocessing = create_preprocessing_manager("evaluation")
    bm25 = BM25Retriever(documents, text_profile=preprocessing.lexical)

    from benchmark.ablation_pipeline import execute_ablation_query
    from query_refinement.query_refiner import create_query_refiner

    condition = AblationCondition.baseline()
    refiner = create_query_refiner(condition.to_refinement_config(top_k=3))
    query = queries[0]
    search = lambda text, k: bm25.search(text, top_k=k)

    first = execute_ablation_query(
        query,
        condition=condition,
        refiner=refiner,
        search=search,
        top_k=3,
    )
    second = execute_ablation_query(
        query,
        condition=condition,
        refiner=refiner,
        search=search,
        top_k=3,
    )
    if [r.doc_id for r in first.ranked_results] != [r.doc_id for r in second.ranked_results]:
        raise ValueError("Ablation query execution must be deterministic")


def validate_ablation() -> None:
    """Run all ablation validation checks."""
    validate_ablation_condition_definitions()
    validate_ablation_config_isolation()
    validate_ablation_delta_computation()
    validate_ablation_metrics_shape()
    validate_ablation_determinism()
    validate_ablation_tiny_corpus_run()


if __name__ == "__main__":
    validate_ablation()
    print("Ablation validation: PASS")
