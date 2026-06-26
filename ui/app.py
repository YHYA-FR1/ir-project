"""Streamlit search UI (legacy) for the IR system.

For the modern web dashboard, use::

    python -m ui
    # or: uvicorn ui.api:app --reload --port 8000

Then open http://localhost:8000

Launch Streamlit (legacy)::
    streamlit run ui/app.py
"""
from __future__ import annotations

from typing import Any

import config
from dataset.loader import DatasetLoadError, load_documents, load_queries, load_qrels
from evaluation.evaluation_service import EvaluationService
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.query_refiner import QueryRefinerService, create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import _build_retriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, SearchResult


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "documents": None,
        "doc_map": {},
        "engine": None,
        "active_model": config.MODEL_NAMES["tfidf"],
        "indexed_model": None,
        "indexed_doc_limit": None,
        "use_stub": False,
        "preprocessing_profile": None,
        "query_refiner": create_query_refiner(),
        "ranking_service": RankingService(ranker=ScoreRanker()),
        "evaluator": EvaluationService(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _index_corpus(
    model: str,
    doc_limit: int,
    use_stub: bool,
) -> tuple[int, str]:
    """Load documents and register a retriever with SearchEngine."""
    preprocessor = create_preprocessing_manager("integrated")

    if use_stub:
        retriever = StubRetriever(model_name=model)
        st.session_state.documents = []
        st.session_state.doc_map = {}
    else:
        documents = load_documents(limit=doc_limit, dataset_name=config.DATASET_NAME)
        if not documents:
            raise DatasetLoadError("No documents returned from the dataset loader.")

        retriever = _build_retriever(model, documents, preprocessor)
        st.session_state.documents = documents
        st.session_state.doc_map = {doc.doc_id: doc for doc in documents}

    st.session_state.engine = SearchEngine(retrievers={model: retriever})
    st.session_state.active_model = model
    st.session_state.indexed_model = model
    st.session_state.indexed_doc_limit = doc_limit if not use_stub else 0
    st.session_state.use_stub = use_stub
    st.session_state.preprocessing_profile = (
        preprocessor.profile_label_for_model(model) if not use_stub else "stub_placeholder"
    )

    count = len(st.session_state.documents)
    mode = "stub demo" if use_stub else config.DATASET_NAME
    return count, mode


def _run_search(
    query_text: str,
    model: str,
    top_k: int,
    refine: bool,
    query_refiner: QueryRefinerService,
    ranking_service: RankingService,
) -> tuple[str, list[SearchResult], list[str]]:
    """Refine (optional), search via SearchEngine, and rank results."""
    notes: list[str] = []
    search_query = query_text

    if refine and query_text.strip():
        refinement = query_refiner.refine(Query(query_id="ui_query", text=query_text))
        search_query = refinement.query.text
        if refinement.changed:
            step_names = ", ".join(step.name for step in refinement.steps)
            notes.append(f"Refined: {query_text!r} → {search_query!r} ({step_names})")
        else:
            notes.append("Query refinement: no changes")

    engine: SearchEngine | None = st.session_state.engine
    if engine is None:
        raise RuntimeError("Index the corpus before searching.")

    results = engine.search(search_query, model=model, top_k=top_k)
    ranked = ranking_service.rank(results)
    return search_query, ranked, notes


def _run_batch_evaluation(model: str, query_limit: int, top_k: int) -> dict[str, Any]:
    """Evaluate the active index on a query slice with full qrels."""
    engine: SearchEngine | None = st.session_state.engine
    if engine is None:
        raise RuntimeError("Index the corpus before evaluation.")

    queries = load_queries(limit=query_limit, dataset_name=config.DATASET_NAME)
    qrels = load_qrels(dataset_name=config.DATASET_NAME)
    refiner: QueryRefinerService = st.session_state.query_refiner
    ranker: RankingService = st.session_state.ranking_service
    evaluator: EvaluationService = st.session_state.evaluator

    run_results: dict[str, list[SearchResult]] = {}
    for query in queries:
        refined = refiner.refine(query)
        results = engine.search(refined.query.text, model=model, top_k=top_k)
        run_results[query.query_id] = ranker.rank(results)

    from evaluation.integrity import run_official_evaluation

    metrics, provenance = run_official_evaluation(
        evaluator,
        dataset_name=config.DATASET_NAME,
        queries=queries,
        qrels=qrels,
        run_results=run_results,
        documents_count=len(st.session_state.get("documents", [])),
        k=top_k,
    )
    return {
        "queries_run": len(run_results),
        "queries_with_qrels": provenance.queries_with_qrels,
        "metrics": metrics,
        "evaluation_provenance": provenance.to_metadata(),
    }


def _render_result_card(result: SearchResult, doc_map: dict[str, Document]) -> None:
    doc = doc_map.get(result.doc_id)
    title = doc.title if doc and doc.title else result.doc_id
    preview = doc.text.replace("\n", " ")[:400] if doc else "(stub — no document text)"

    st.markdown(f"**#{result.rank}** · `{result.doc_id}` · score `{result.score:.4f}`")
    if doc and doc.title:
        st.caption(title)
    st.write(preview)
    st.divider()


def _render_search_tab() -> None:
    st.subheader("بحث")
    st.caption("استعلام نصي عبر SearchEngine → Retriever → RankingService")

    if st.session_state.engine is None:
        st.info("حمّل الفهرس من الشريط الجانبي أولاً.")
        return

    model = st.session_state.active_model
    stub = st.session_state.use_stub
    doc_count = len(st.session_state.documents)
    if stub:
        st.warning("وضع العرض التجريبي (StubRetriever) — النتائج وهمية.")
    else:
        profile = st.session_state.preprocessing_profile or "n/a"
        st.success(
            f"فهرس جاهز: {doc_count:,} وثيقة · نموذج `{model}` · ملف `{profile}`"
        )

    query_text = st.text_input("الاستعلام", placeholder="what is information retrieval")
    col_a, col_b = st.columns(2)
    with col_a:
        top_k = st.number_input("Top-K", min_value=1, max_value=50, value=config.DEFAULT_TOP_K)
    with col_b:
        refine = st.checkbox("تحسين الاستعلام", value=True)

    if st.button("بحث", type="primary", use_container_width=True):
        if not query_text.strip():
            st.error("أدخل نص استعلام.")
            return

        with st.spinner("جاري الاسترجاع …"):
            try:
                final_query, ranked, notes = _run_search(
                    query_text,
                    model,
                    int(top_k),
                    refine,
                    st.session_state.query_refiner,
                    st.session_state.ranking_service,
                )
            except Exception as exc:
                st.error(f"فشل البحث: {exc}")
                return

        for note in notes:
            st.caption(note)

        st.markdown(f"**الاستعلام المُرسَل:** `{final_query}`")
        st.markdown(f"**النتائج:** {len(ranked)}")

        if not ranked:
            st.warning("لا توجد نتائج.")
            return

        for result in ranked:
            _render_result_card(result, st.session_state.doc_map)


def _render_evaluation_dashboard_tab() -> None:
    """Read-only dashboard over saved ``results/metrics`` artifacts."""
    import streamlit as st

    st.subheader("📊 Evaluation Analysis Dashboard")
    st.caption("Loads saved evaluation JSON/CSV from results/metrics — no re-run.")

    try:
        from ui.evaluation_dashboard import build_dashboard_payload, load_all_evaluation_results
    except ImportError as exc:
        st.error(f"Dashboard dependencies missing: {exc}")
        return

    try:
        payload = build_dashboard_payload()
        frame = load_all_evaluation_results()
    except RuntimeError as exc:
        st.error(str(exc))
        return

    overview = payload.get("overview", {})
    if overview.get("run_count", 0) == 0:
        st.info("No evaluation artifacts found under results/metrics/.")
        return

    c1, c2, c3, c4 = st.columns(4)
    best = overview.get("best_ndcg") or {}
    c1.metric("Runs loaded", overview.get("run_count", 0))
    c2.metric("Best NDCG@10", f"{best.get('ndcg_at_10', 0):.4f}")
    c3.metric("BM25 baseline NDCG@10", overview.get("bm25_baseline_ndcg") or "—")
    c4.metric("Dataset", overview.get("dataset_name") or "—")

    import json

    import plotly.io as pio

    dash_tabs = st.tabs(
        ["Overview", "Model Comparison", "PRF Analysis", "Hybrid Analysis", "Tradeoff Analysis"]
    )

    charts = payload.get("charts", {})

    with dash_tabs[0]:
        col_a, col_b = st.columns(2)
        with col_a:
            if charts.get("map_bar"):
                st.plotly_chart(
                    pio.from_json(json.dumps(charts["map_bar"])),
                    use_container_width=True,
                )
        with col_b:
            if charts.get("ndcg_bar"):
                st.plotly_chart(
                    pio.from_json(json.dumps(charts["ndcg_bar"])),
                    use_container_width=True,
                )

    with dash_tabs[1]:
        st.dataframe(
            frame.sort_values("ndcg_at_k", ascending=False)[
                [
                    "display_label",
                    "map_at_k",
                    "ndcg_at_k",
                    "precision_at_k",
                    "recall_at_k",
                    "query_latency_avg_ms",
                ]
            ].rename(
                columns={
                    "display_label": "Model",
                    "map_at_k": "MAP@10",
                    "ndcg_at_k": "NDCG@10",
                    "precision_at_k": "Precision@10",
                    "recall_at_k": "Recall@10",
                    "query_latency_avg_ms": "Avg latency (ms)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if charts.get("map_bar"):
                st.plotly_chart(
                    pio.from_json(json.dumps(charts["map_bar"])),
                    use_container_width=True,
                )
        with col_b:
            if charts.get("ndcg_bar"):
                st.plotly_chart(
                    pio.from_json(json.dumps(charts["ndcg_bar"])),
                    use_container_width=True,
                )

    with dash_tabs[2]:
        if charts.get("prf_impact"):
            st.plotly_chart(
                pio.from_json(json.dumps(charts["prf_impact"])),
                use_container_width=True,
            )
        else:
            st.info("No paired PRF / non-PRF TF-IDF or BM25 runs found.")

    with dash_tabs[3]:
        if charts.get("hybrid_ablation"):
            st.plotly_chart(
                pio.from_json(json.dumps(charts["hybrid_ablation"])),
                use_container_width=True,
            )
        else:
            st.info("Hybrid ablation data not available (need hybrid_mode + fusion_type).")

    with dash_tabs[4]:
        metric = st.radio("Quality metric", ["NDCG@10", "MAP@10"], horizontal=True)
        chart_key = "tradeoff_ndcg" if metric == "NDCG@10" else "tradeoff_map"
        if charts.get(chart_key):
            st.plotly_chart(
                pio.from_json(json.dumps(charts[chart_key])),
                use_container_width=True,
            )
        else:
            st.info("Latency telemetry not found in saved artifacts.")


def _render_evaluation_tab() -> None:
    st.subheader("تقييم سريع")
    st.caption("تشغيل مقاييس Precision@K · Recall · MAP · nDCG على شريحة استعلامات")

    if st.session_state.engine is None or st.session_state.use_stub:
        st.info("يتطلب فهرساً حقيقياً (ليس وضع stub).")
        return

    model = st.session_state.active_model
    query_limit = st.number_input("عدد الاستعلامات", min_value=5, max_value=200, value=20)
    top_k = st.number_input("Top-K للتقييم", min_value=1, max_value=50, value=config.DEFAULT_TOP_K, key="eval_top_k")

    if st.button("تشغيل التقييم", use_container_width=True):
        with st.spinner("جاري التقييم …"):
            try:
                summary = _run_batch_evaluation(model, int(query_limit), int(top_k))
            except Exception as exc:
                st.error(f"فشل التقييم: {exc}")
                return

        st.write(
            f"استعلامات: **{summary['queries_run']}** · "
            f"مع qrels: **{summary['queries_with_qrels']}**"
        )
        metrics = summary["metrics"]
        cols = st.columns(4)
        labels = [
            ("Precision@K", "precision_at_k"),
            ("Recall@K", "recall_at_k"),
            ("MAP", "map_at_k"),
            ("nDCG@K", "ndcg_at_k"),
        ]
        for col, (label, key) in zip(cols, labels):
            col.metric(label, f"{metrics.get(key, 0.0):.4f}")


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("الإعدادات")
        st.caption(f"Dataset: `{config.DATASET_NAME}`")

        model_key = st.selectbox(
            "نموذج الاسترجاع",
            options=list(config.MODEL_NAMES.keys()),
            format_func=lambda k: k.upper(),
            index=0,
        )
        model = config.MODEL_NAMES[model_key]

        use_stub = st.checkbox("وضع stub (بدون بيانات)", value=False)
        doc_limit = st.number_input(
            "حد الوثائق",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100,
            disabled=use_stub,
        )

        if st.button("تحميل / بناء الفهرس", type="primary", use_container_width=True):
            with st.spinner("جاري التحميل والفهرسة …"):
                try:
                    count, mode = _index_corpus(model, int(doc_limit), use_stub)
                except DatasetLoadError as exc:
                    st.error(str(exc))
                    st.caption("ثبّت ir_datasets أو فعّل وضع stub.")
                except Exception as exc:
                    st.error(f"فشل الفهرسة: {exc}")
                else:
                    if use_stub:
                        st.success(f"Stub جاهز · نموذج `{model}`")
                    else:
                        st.success(f"{count:,} وثيقة من {mode}")

        if st.session_state.indexed_model:
            st.divider()
            st.markdown("**الفهرس النشط**")
            st.write(f"Model: `{st.session_state.indexed_model}`")
            if st.session_state.use_stub:
                st.write("Mode: stub")
                st.write("Preprocessing: stub_placeholder")
            else:
                st.write(f"Docs: {len(st.session_state.documents or []):,}")
                st.write(
                    f"Preprocessing: `{st.session_state.preprocessing_profile or 'n/a'}`"
                )


def main() -> None:
    """Launch the Streamlit application."""
    import streamlit as st

    global st  # noqa: PLW0603 — session helpers reference module-level st
    st.set_page_config(
        page_title="IR Search",
        page_icon="🔍",
        layout="wide",
    )

    _init_session_state()
    _render_sidebar()

    st.title("نظام استرجاع المعلومات")
    st.caption("Touché 2020 v2 · TF-IDF · BM25 · Embeddings · Hybrid")

    tab_search, tab_eval, tab_dashboard = st.tabs(["بحث", "تقييم", "📊 Evaluation Dashboard"])

    with tab_search:
        _render_search_tab()

    with tab_eval:
        _render_evaluation_tab()

    with tab_dashboard:
        _render_evaluation_dashboard_tab()


if __name__ == "__main__":
    main()
