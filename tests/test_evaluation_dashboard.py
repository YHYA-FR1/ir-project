"""Tests for evaluation dashboard data loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ui.evaluation_dashboard import (
    build_comparison_table,
    build_dashboard_payload,
    build_ndcg_bar_chart,
    build_prf_impact_chart,
    load_all_evaluation_results,
)


def test_load_all_evaluation_results_returns_dataframe(tmp_path: Path) -> None:
    payload = {
        "metadata": {
            "model": "bm25",
            "enable_prf": False,
            "documents_indexed": 382545,
            "queries_evaluated": 49,
            "query_limit": 49,
            "doc_limit": None,
            "dataset_name": "beir/webis-touche2020/v2",
            "timestamp": "2026-06-26T09:00:42Z",
            "telemetry": {"query_latency_avg_ms": 1417.429},
        },
        "metrics": {
            "precision_at_k": 0.32,
            "recall_at_k": 0.21,
            "map_at_k": 0.1314,
            "ndcg_at_k": 0.3440,
        },
    }
    (tmp_path / "evaluation_test.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    frame = load_all_evaluation_results(metrics_dir=tmp_path)
    assert len(frame) == 1
    assert frame.iloc[0]["model"] == "bm25"
    assert frame.iloc[0]["ndcg_at_k"] == pytest.approx(0.3440)


def test_load_all_evaluation_results_csv_fallback(tmp_path: Path) -> None:
    csv_text = (
        "mode,dataset_name,model,doc_limit,query_limit,top_k,"
        "documents_indexed,queries_evaluated,queries_with_qrels,"
        "failed_queries,timestamp,precision_at_k,recall_at_k,map_at_k,ndcg_at_k\n"
        "evaluation,beir/webis-touche2020/v2,tfidf,,49,10,382545,49,49,0,"
        "2026-06-25T21:15:29Z,0.19,0.11,0.057,0.188\n"
    )
    (tmp_path / "evaluation_only.csv").write_text(csv_text, encoding="utf-8")

    frame = load_all_evaluation_results(metrics_dir=tmp_path)
    assert len(frame) == 1
    assert frame.iloc[0]["model"] == "tfidf"


def test_comparison_table_sorted_by_ndcg(tmp_path: Path) -> None:
    for model, ndcg, stamp in (
        ("tfidf", 0.18, "2026-06-26T08:00:00Z"),
        ("bm25", 0.35, "2026-06-26T09:00:00Z"),
    ):
        payload = {
            "metadata": {
                "model": model,
                "enable_prf": False,
                "documents_indexed": 382545,
                "queries_evaluated": 49,
                "query_limit": 49,
                "timestamp": stamp,
            },
            "metrics": {
                "precision_at_k": 0.2,
                "recall_at_k": 0.2,
                "map_at_k": 0.1,
                "ndcg_at_k": ndcg,
            },
        }
        (tmp_path / f"evaluation_{model}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    frame = load_all_evaluation_results(metrics_dir=tmp_path)
    table = build_comparison_table(frame)
    assert table[0]["model_key"] == "bm25"
    assert table[0]["ndcg_at_10"] == pytest.approx(0.35)


def test_prf_impact_chart_requires_paired_runs(tmp_path: Path) -> None:
    for enable_prf, ndcg in ((False, 0.34), (True, 0.35)):
        payload = {
            "metadata": {
                "model": "bm25",
                "enable_prf": enable_prf,
                "documents_indexed": 382545,
                "queries_evaluated": 49,
                "query_limit": 49,
                "timestamp": f"2026-06-26T09:0{int(enable_prf)}:00Z",
            },
            "metrics": {
                "precision_at_k": 0.3,
                "recall_at_k": 0.2,
                "map_at_k": 0.13,
                "ndcg_at_k": ndcg,
            },
        }
        (tmp_path / f"evaluation_bm25_prf_{enable_prf}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    frame = load_all_evaluation_results(metrics_dir=tmp_path)
    chart = build_prf_impact_chart(frame)
    assert chart is not None
    assert "data" in chart


def test_build_dashboard_payload_on_real_metrics_dir() -> None:
    from pathlib import Path

    import config

    if not Path(config.METRICS_DIR).exists():
        pytest.skip("metrics dir missing")

    payload = build_dashboard_payload()
    assert "overview" in payload
    assert "table" in payload
    assert "charts" in payload
    if payload["overview"]["run_count"] > 0:
        chart = build_ndcg_bar_chart(load_all_evaluation_results())
        assert chart is not None
