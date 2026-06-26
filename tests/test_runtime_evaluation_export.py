"""Tests for runtime evaluation artifact export."""

from __future__ import annotations

import json
from pathlib import Path

import config
from evaluation.report import RuntimeEvaluationArtifact


def test_runtime_evaluation_artifact_save_writes_json_csv_markdown(tmp_path: Path) -> None:
    metrics = {
        "precision_at_k": 0.42,
        "recall_at_k": 0.31,
        "map_at_k": 0.28,
        "ndcg_at_k": 0.55,
    }
    artifact = RuntimeEvaluationArtifact.from_runtime_run(
        mode="evaluation",
        dataset_name=config.DATASET_NAME,
        model="bm25",
        doc_limit=5000,
        query_limit=100,
        top_k=10,
        documents_indexed=5000,
        queries_evaluated=100,
        queries_with_qrels=95,
        failed_queries=0,
        metrics=metrics,
        timestamp="2026-06-24T12:00:00Z",
    )

    paths = artifact.save(tmp_path, prefix="evaluation_test")

    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["markdown"].exists()

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["metadata"]["mode"] == "evaluation"
    assert payload["metadata"]["dataset_name"] == config.DATASET_NAME
    assert payload["metadata"]["model"] == "bm25"
    assert payload["metadata"]["doc_limit"] == 5000
    assert payload["metadata"]["query_limit"] == 100
    assert payload["metadata"]["top_k"] == 10
    assert payload["metadata"]["timestamp"] == "2026-06-24T12:00:00Z"
    assert payload["metrics"] == metrics

    markdown = paths["markdown"].read_text(encoding="utf-8")
    assert "precision_at_k" in markdown
    assert "0.4200" in markdown

    csv_text = paths["csv"].read_text(encoding="utf-8")
    assert "bm25" in csv_text
    assert "0.42" in csv_text


def test_runtime_evaluation_artifact_to_dict_is_deterministic() -> None:
    artifact = RuntimeEvaluationArtifact.from_runtime_run(
        mode="evaluation",
        dataset_name=config.DATASET_NAME,
        model="tfidf",
        doc_limit=100,
        query_limit=20,
        top_k=5,
        documents_indexed=100,
        queries_evaluated=20,
        queries_with_qrels=18,
        failed_queries=1,
        metrics={
            "precision_at_k": 0.1,
            "recall_at_k": 0.2,
            "map_at_k": 0.3,
            "ndcg_at_k": 0.4,
        },
        timestamp="2026-01-01T00:00:00Z",
    )
    first = json.dumps(artifact.to_dict(), sort_keys=True)
    second = json.dumps(artifact.to_dict(), sort_keys=True)
    assert first == second
