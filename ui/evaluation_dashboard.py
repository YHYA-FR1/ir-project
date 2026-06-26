"""Load saved evaluation artifacts and build dashboard visualizations.

Read-only: scans ``results/metrics/`` and never reruns evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None  # type: ignore[assignment]
    make_subplots = None  # type: ignore[assignment,misc]


MODEL_COLORS: dict[str, str] = {
    "tfidf": "#2563eb",
    "bm25": "#16a34a",
    "embedding": "#ea580c",
    "hybrid": "#9333ea",
}

MODEL_LABELS: dict[str, str] = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "embedding": "Embedding",
    "hybrid": "Hybrid",
}

_METRIC_COLUMNS = (
    "precision_at_k",
    "recall_at_k",
    "map_at_k",
    "ndcg_at_k",
)


def _require_pandas() -> Any:
    if pd is None:
        raise RuntimeError("pandas is required for the evaluation dashboard (pip install pandas)")
    return pd


def _require_plotly() -> Any:
    if go is None:
        raise RuntimeError("plotly is required for the evaluation dashboard (pip install plotly)")
    return go


def _is_full_scale(meta: dict[str, Any]) -> bool:
    docs = meta.get("documents_indexed")
    queries = meta.get("queries_evaluated")
    doc_limit = meta.get("doc_limit")
    query_limit = meta.get("query_limit")
    if docs is not None and docs >= config.FULL_DOC_COUNT * 0.95:
        return True
    if doc_limit is None and query_limit == config.FULL_QUERY_LIMIT:
        return True
    if queries is not None and queries >= config.FULL_QUERY_LIMIT:
        return docs is not None and docs >= 1_000_000
    return False


def _fusion_type(meta: dict[str, Any], telemetry: dict[str, Any]) -> str | None:
    for key in ("fusion_strategy", "hybrid_fusion", "fusion_type"):
        value = meta.get(key) or telemetry.get(key)
        if value:
            return str(value)
    return None


def _hybrid_mode(meta: dict[str, Any], telemetry: dict[str, Any]) -> str | None:
    value = meta.get("hybrid_mode") or telemetry.get("hybrid_mode")
    return str(value) if value else None


def _display_label(
    model: str,
    *,
    enable_prf: bool,
    hybrid_mode: str | None,
    fusion_type: str | None,
    run_label: str | None = None,
) -> str:
    if run_label:
        return run_label.replace("_", " ").title()
    base = MODEL_LABELS.get(model, model.upper())
    if model == "hybrid" and hybrid_mode and fusion_type:
        mode = hybrid_mode.title()
        fusion = fusion_type.upper() if fusion_type == "rrf" else fusion_type.title()
        base = f"Hybrid ({mode} {fusion})"
    if enable_prf:
        base = f"{base} +PRF"
    return base


def _base_row(
    *,
    model: str,
    enable_prf: bool = False,
    hybrid_mode: str | None = None,
    fusion_type: str | None = None,
    map_at_k: float = 0.0,
    ndcg_at_k: float = 0.0,
    precision_at_k: float = 0.0,
    recall_at_k: float = 0.0,
    query_latency_avg_ms: float | None = None,
    timestamp: str = "",
    source_file: str = "",
    source_kind: str = "evaluation_json",
    documents_indexed: int | None = None,
    queries_evaluated: int | None = None,
    dataset_name: str | None = None,
    top_k: int | None = None,
    run_label: str | None = None,
    full_scale: bool = False,
) -> dict[str, Any]:
    return {
        "model": model,
        "hybrid_mode": hybrid_mode,
        "fusion_type": fusion_type,
        "enable_prf": bool(enable_prf),
        "map_at_k": float(map_at_k),
        "ndcg_at_k": float(ndcg_at_k),
        "precision_at_k": float(precision_at_k),
        "recall_at_k": float(recall_at_k),
        "query_latency_avg_ms": (
            float(query_latency_avg_ms) if query_latency_avg_ms is not None else None
        ),
        "timestamp": timestamp,
        "source_file": source_file,
        "source_kind": source_kind,
        "documents_indexed": documents_indexed,
        "queries_evaluated": queries_evaluated,
        "dataset_name": dataset_name,
        "top_k": top_k,
        "run_label": run_label,
        "display_label": _display_label(
            model,
            enable_prf=enable_prf,
            hybrid_mode=hybrid_mode,
            fusion_type=fusion_type,
            run_label=run_label,
        ),
        "full_scale": full_scale,
    }


def _row_from_evaluation_json(payload: dict[str, Any], source: str) -> dict[str, Any]:
    meta = payload.get("metadata", {})
    metrics = payload.get("metrics", {})
    telemetry = meta.get("telemetry", {}) or {}
    return _base_row(
        model=str(meta.get("model", "unknown")),
        enable_prf=bool(meta.get("enable_prf", False)),
        hybrid_mode=_hybrid_mode(meta, telemetry),
        fusion_type=_fusion_type(meta, telemetry),
        map_at_k=float(metrics.get("map_at_k", 0.0)),
        ndcg_at_k=float(metrics.get("ndcg_at_k", 0.0)),
        precision_at_k=float(metrics.get("precision_at_k", 0.0)),
        recall_at_k=float(metrics.get("recall_at_k", 0.0)),
        query_latency_avg_ms=telemetry.get("query_latency_avg_ms"),
        timestamp=str(meta.get("timestamp", "")),
        source_file=source,
        source_kind="evaluation_json",
        documents_indexed=meta.get("documents_indexed"),
        queries_evaluated=meta.get("queries_evaluated"),
        dataset_name=meta.get("dataset_name"),
        top_k=meta.get("top_k"),
        full_scale=_is_full_scale(meta),
    )


def _row_from_evaluation_csv(row: dict[str, str], source: str) -> dict[str, Any]:
    def _float(key: str) -> float:
        raw = row.get(key, "")
        return float(raw) if raw not in ("", None) else 0.0

    def _int(key: str) -> int | None:
        raw = row.get(key, "")
        if raw in ("", None):
            return None
        return int(float(raw))

    meta = {
        "documents_indexed": _int("documents_indexed"),
        "queries_evaluated": _int("queries_evaluated"),
        "doc_limit": row.get("doc_limit") or None,
        "query_limit": _int("query_limit"),
    }
    return _base_row(
        model=str(row.get("model", "unknown")),
        enable_prf=str(row.get("enable_prf", "")).lower() in ("1", "true", "yes"),
        map_at_k=_float("map_at_k"),
        ndcg_at_k=_float("ndcg_at_k"),
        precision_at_k=_float("precision_at_k"),
        recall_at_k=_float("recall_at_k"),
        timestamp=str(row.get("timestamp", "")),
        source_file=source,
        source_kind="evaluation_csv",
        documents_indexed=meta["documents_indexed"],
        queries_evaluated=meta["queries_evaluated"],
        dataset_name=row.get("dataset_name"),
        top_k=_int("top_k"),
        full_scale=_is_full_scale(meta),
    )


def _row_from_comparative(row: dict[str, Any], source: str) -> dict[str, Any]:
    return _base_row(
        model=str(row.get("model", "unknown")),
        enable_prf=bool(row.get("enable_prf", False)),
        map_at_k=float(row.get("map_at_k", 0.0)),
        ndcg_at_k=float(row.get("ndcg_at_k", 0.0)),
        precision_at_k=float(row.get("precision_at_k", 0.0)),
        recall_at_k=float(row.get("recall_at_k", 0.0)),
        query_latency_avg_ms=row.get("query_latency_avg_ms"),
        timestamp=str(row.get("timestamp", "")),
        source_file=str(row.get("source_file") or source),
        source_kind="comparative",
        documents_indexed=row.get("documents_indexed"),
        queries_evaluated=row.get("queries_evaluated"),
        full_scale=True,
    )


def _row_from_full_benchmark(run: dict[str, Any], source: str) -> dict[str, Any]:
    if run.get("status") not in (None, "ok"):
        return {}
    spec = run.get("spec") or {}
    telemetry = run.get("telemetry") or {}
    metrics = run.get("metrics") or run
    model = str(spec.get("model") or run.get("model", "unknown"))
    hybrid_mode = spec.get("hybrid_mode") or run.get("hybrid_mode")
    fusion_type = spec.get("hybrid_fusion") or run.get("hybrid_fusion")
    return _base_row(
        model=model,
        enable_prf=bool(spec.get("enable_prf", run.get("enable_prf", False))),
        hybrid_mode=str(hybrid_mode) if hybrid_mode else None,
        fusion_type=str(fusion_type) if fusion_type else None,
        map_at_k=float(metrics.get("map_at_k", 0.0)),
        ndcg_at_k=float(metrics.get("ndcg_at_k", 0.0)),
        precision_at_k=float(metrics.get("precision_at_k", 0.0)),
        recall_at_k=float(metrics.get("recall_at_k", 0.0)),
        query_latency_avg_ms=telemetry.get("query_latency_avg_ms")
        or run.get("query_latency_avg_ms"),
        timestamp=str(run.get("timestamp", "")),
        source_file=source,
        source_kind="full_benchmark",
        documents_indexed=run.get("documents_indexed"),
        queries_evaluated=run.get("queries_evaluated"),
        run_label=str(spec.get("label") or run.get("label") or ""),
        full_scale=True,
    )


def _dedupe_latest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = (
            row["model"],
            row["enable_prf"],
            row.get("hybrid_mode") or "",
            row.get("fusion_type") or "",
        )
        current = best.get(key)
        if current is None or str(row.get("timestamp", "")) > str(current.get("timestamp", "")):
            best[key] = row
    return list(best.values())


def _prefer_full_scale_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if any(row.get("full_scale") for row in rows):
        return [row for row in rows if row.get("full_scale")]
    return rows


def load_all_evaluation_results(
    metrics_dir: Path | None = None,
) -> "pd.DataFrame":
    """Scan metrics artifacts and normalize into a single DataFrame."""
    pandas = _require_pandas()
    root = Path(metrics_dir or config.METRICS_DIR)
    rows: list[dict[str, Any]] = []
    json_stems: set[str] = set()

    for path in sorted(root.glob("evaluation_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        json_stems.add(path.stem)
        rows.append(_row_from_evaluation_json(payload, str(path)))

    for path in sorted(root.glob("evaluation_*.csv")):
        if path.stem in json_stems:
            continue
        try:
            frame = pandas.read_csv(path)
        except (OSError, ValueError):
            continue
        for _, series in frame.iterrows():
            rows.append(_row_from_evaluation_csv(series.to_dict(), str(path)))

    for path in sorted(root.glob("comparative_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for item in payload.get("rows", []):
            rows.append(_row_from_comparative(item, str(path)))

    for path in sorted(root.glob("full_benchmark_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for run in payload.get("runs", []):
            row = _row_from_full_benchmark(run, str(path))
            if row:
                rows.append(row)

    if not rows:
        return pandas.DataFrame(
            columns=[
                "model",
                "hybrid_mode",
                "fusion_type",
                "enable_prf",
                "display_label",
                *_METRIC_COLUMNS,
                "query_latency_avg_ms",
                "timestamp",
                "source_file",
                "source_kind",
            ]
        )

    deduped = _dedupe_latest(rows)
    filtered = _prefer_full_scale_rows(deduped)
    frame = pandas.DataFrame(filtered)
    frame = frame.sort_values("ndcg_at_k", ascending=False).reset_index(drop=True)
    return frame


def _color_for_row(row: dict[str, Any]) -> str:
    return MODEL_COLORS.get(str(row.get("model", "")), "#64748b")


def _fig_to_dict(fig: Any) -> dict[str, Any]:
    return json.loads(fig.to_json())


def build_comparison_table(df: "pd.DataFrame") -> list[dict[str, Any]]:
    """Rows for the model comparison table, sorted by NDCG descending."""
    if df.empty:
        return []
    table: list[dict[str, Any]] = []
    for _, row in df.sort_values("ndcg_at_k", ascending=False).iterrows():
        latency = row.get("query_latency_avg_ms")
        latency_value = None
        if latency is not None and latency == latency:
            latency_value = round(float(latency), 2)
        table.append(
            {
                "model": row["display_label"],
                "model_key": row["model"],
                "map_at_10": round(float(row["map_at_k"]), 4),
                "ndcg_at_10": round(float(row["ndcg_at_k"]), 4),
                "precision_at_10": round(float(row["precision_at_k"]), 4),
                "recall_at_10": round(float(row["recall_at_k"]), 4),
                "query_latency_avg_ms": latency_value,
                "enable_prf": bool(row["enable_prf"]),
            }
        )
    return table


def build_map_bar_chart(df: "pd.DataFrame") -> dict[str, Any] | None:
    plotly_go = _require_plotly()
    if df.empty:
        return None
    ordered = df.sort_values("map_at_k", ascending=True)
    labels = ordered["display_label"].tolist()
    colors = [_color_for_row(row) for _, row in ordered.iterrows()]
    fig = plotly_go.Figure(
        data=[
            plotly_go.Bar(
                x=labels,
                y=ordered["map_at_k"],
                marker_color=colors,
                text=[f"{v:.4f}" for v in ordered["map_at_k"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="MAP@10 by Model",
        xaxis_title="Model",
        yaxis_title="MAP@10",
        template="plotly_white",
        height=420,
        margin=dict(t=60, b=120),
    )
    return _fig_to_dict(fig)


def build_ndcg_bar_chart(df: "pd.DataFrame") -> dict[str, Any] | None:
    plotly_go = _require_plotly()
    if df.empty:
        return None
    ordered = df.sort_values("ndcg_at_k", ascending=True)
    labels = ordered["display_label"].tolist()
    colors = []
    for _, row in ordered.iterrows():
        color = _color_for_row(row)
        if row["model"] == "bm25" and not row["enable_prf"]:
            color = MODEL_COLORS["bm25"]
        colors.append(color)

    baseline = ordered[
        (ordered["model"] == "bm25") & (~ordered["enable_prf"])
    ]
    baseline_ndcg = float(baseline["ndcg_at_k"].iloc[0]) if not baseline.empty else None

    fig = plotly_go.Figure(
        data=[
            plotly_go.Bar(
                x=labels,
                y=ordered["ndcg_at_k"],
                marker_color=colors,
                text=[f"{v:.4f}" for v in ordered["ndcg_at_k"]],
                textposition="outside",
            )
        ]
    )
    if baseline_ndcg is not None:
        fig.add_hline(
            y=baseline_ndcg,
            line_dash="dash",
            line_color=MODEL_COLORS["bm25"],
            annotation_text=f"BM25 baseline ({baseline_ndcg:.4f})",
            annotation_position="top left",
        )
    fig.update_layout(
        title="NDCG@10 by Model (BM25 baseline highlighted)",
        xaxis_title="Model",
        yaxis_title="NDCG@10",
        template="plotly_white",
        height=420,
        margin=dict(t=60, b=120),
    )
    return _fig_to_dict(fig)


def build_prf_impact_chart(df: "pd.DataFrame") -> dict[str, Any] | None:
    plotly_go = _require_plotly()
    prf_models = ("tfidf", "bm25")
    subset = df[df["model"].isin(prf_models)]
    if subset.empty:
        return None
    has_prf = subset.groupby("model")["enable_prf"].nunique()
    if not any(count > 1 for count in has_prf):
        return None

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAP@10", "NDCG@10"),
    )
    for col_idx, metric in enumerate(("map_at_k", "ndcg_at_k"), start=1):
        for model in prf_models:
            model_rows = subset[subset["model"] == model]
            no_prf = model_rows[~model_rows["enable_prf"]]
            with_prf = model_rows[model_rows["enable_prf"]]
            if no_prf.empty and with_prf.empty:
                continue
            x = [MODEL_LABELS[model]]
            fig.add_trace(
                plotly_go.Bar(
                    name="No PRF",
                    x=x,
                    y=[float(no_prf[metric].iloc[0])] if not no_prf.empty else [0.0],
                    marker_color=MODEL_COLORS[model],
                    opacity=0.55,
                    legendgroup="no_prf",
                    showlegend=col_idx == 1,
                ),
                row=1,
                col=col_idx,
            )
            fig.add_trace(
                plotly_go.Bar(
                    name="With PRF",
                    x=x,
                    y=[float(with_prf[metric].iloc[0])] if not with_prf.empty else [0.0],
                    marker_color=MODEL_COLORS[model],
                    opacity=1.0,
                    legendgroup="with_prf",
                    showlegend=col_idx == 1,
                ),
                row=1,
                col=col_idx,
            )
    fig.update_layout(
        title="PRF Impact (Before vs After)",
        barmode="group",
        template="plotly_white",
        height=420,
    )
    return _fig_to_dict(fig)


def build_tradeoff_scatter(df: "pd.DataFrame", *, metric: str = "ndcg_at_k") -> dict[str, Any] | None:
    plotly_go = _require_plotly()
    plot_df = df[df["query_latency_avg_ms"].notna()].copy()
    if plot_df.empty:
        return None
    metric_label = "NDCG@10" if metric == "ndcg_at_k" else "MAP@10"
    fig = plotly_go.Figure()
    for model in ("tfidf", "bm25", "embedding", "hybrid"):
        points = plot_df[plot_df["model"] == model]
        if points.empty:
            continue
        fig.add_trace(
            plotly_go.Scatter(
                x=points["query_latency_avg_ms"],
                y=points[metric],
                mode="markers+text",
                name=MODEL_LABELS.get(model, model),
                marker=dict(size=12, color=MODEL_COLORS.get(model, "#64748b")),
                text=points["display_label"],
                textposition="top center",
            )
        )
    fig.update_layout(
        title=f"Latency vs Quality Tradeoff ({metric_label})",
        xaxis_title="Avg query latency (ms)",
        yaxis_title=metric_label,
        template="plotly_white",
        height=460,
        margin=dict(t=60, b=60),
    )
    return _fig_to_dict(fig)


def build_hybrid_ablation_chart(df: "pd.DataFrame") -> dict[str, Any] | None:
    plotly_go = _require_plotly()
    hybrid = df[(df["model"] == "hybrid") & df["hybrid_mode"].notna() & df["fusion_type"].notna()]
    if hybrid.empty or len(hybrid) < 2:
        return None

    def _variant_label(row: Any) -> str:
        mode = str(row["hybrid_mode"]).title()
        fusion = str(row["fusion_type"]).upper()
        if fusion != "RRF":
            fusion = str(row["fusion_type"]).title()
        return f"{mode} {fusion}"

    hybrid = hybrid.copy()
    hybrid["variant"] = hybrid.apply(_variant_label, axis=1)
    order = ["Parallel RRF", "Serial RRF", "Parallel Weighted", "Serial Weighted"]
    hybrid["variant"] = pd.Categorical(hybrid["variant"], categories=order, ordered=True)
    hybrid = hybrid.sort_values("variant")

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("MAP@10", "NDCG@10", "Latency (ms)"),
    )
    fig.add_trace(
        plotly_go.Bar(
            x=hybrid["variant"],
            y=hybrid["map_at_k"],
            marker_color=MODEL_COLORS["hybrid"],
            name="MAP@10",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        plotly_go.Bar(
            x=hybrid["variant"],
            y=hybrid["ndcg_at_k"],
            marker_color=MODEL_COLORS["hybrid"],
            opacity=0.85,
            name="NDCG@10",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        plotly_go.Bar(
            x=hybrid["variant"],
            y=hybrid["query_latency_avg_ms"],
            marker_color="#a855f7",
            name="Latency",
            showlegend=False,
        ),
        row=1,
        col=3,
    )
    fig.update_layout(
        title="Hybrid Ablation Comparison",
        template="plotly_white",
        height=420,
        margin=dict(t=60, b=100),
    )
    return _fig_to_dict(fig)


def build_dashboard_payload(metrics_dir: Path | None = None) -> dict[str, Any]:
    """Full dashboard payload for API and Streamlit."""
    frame = load_all_evaluation_results(metrics_dir=metrics_dir)
    overview: dict[str, Any] = {
        "run_count": int(len(frame)),
        "dataset_name": None,
        "best_ndcg": None,
        "bm25_baseline_ndcg": None,
    }
    if not frame.empty:
        best = frame.sort_values("ndcg_at_k", ascending=False).iloc[0]
        overview["best_ndcg"] = {
            "model": best["display_label"],
            "ndcg_at_10": round(float(best["ndcg_at_k"]), 4),
            "map_at_10": round(float(best["map_at_k"]), 4),
        }
        overview["dataset_name"] = best.get("dataset_name")
        bm25 = frame[(frame["model"] == "bm25") & (~frame["enable_prf"])]
        if not bm25.empty:
            overview["bm25_baseline_ndcg"] = round(float(bm25.iloc[0]["ndcg_at_k"]), 4)

    return {
        "metadata": {
            "metrics_dir": str(metrics_dir or config.METRICS_DIR),
            "models_found": sorted(frame["model"].unique().tolist()) if not frame.empty else [],
        },
        "overview": overview,
        "table": build_comparison_table(frame),
        "charts": {
            "map_bar": build_map_bar_chart(frame),
            "ndcg_bar": build_ndcg_bar_chart(frame),
            "prf_impact": build_prf_impact_chart(frame),
            "tradeoff_ndcg": build_tradeoff_scatter(frame, metric="ndcg_at_k"),
            "tradeoff_map": build_tradeoff_scatter(frame, metric="map_at_k"),
            "hybrid_ablation": build_hybrid_ablation_chart(frame),
        },
    }
