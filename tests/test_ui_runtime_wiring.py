"""Smoke tests that UI settings flow through the runtime layer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import config
from runtime.interactive_search import (
    RefinementOptions,
    build_indexed_session,
    refinement_config_for_search,
    runtime_config_from_index_settings,
)
from runtime.runtime_mode import RuntimeConfig
from ui.services import IRWebService, IndexRequest, SearchRequest
from utils.schemas import Document


def test_runtime_config_from_index_settings_maps_dataset_and_bm25() -> None:
    cfg = runtime_config_from_index_settings(
        dataset=config.DATASET_NAME,
        model="bm25",
        doc_limit=250,
        bm25_k1=2.0,
        bm25_b=0.4,
        hybrid_mode="parallel",
        fusion_strategy="rrf",
        hybrid_candidate_factor=3,
        rrf_k=60,
    )
    assert cfg.dataset_name == config.DATASET_NAME
    assert cfg.model == "bm25"
    assert cfg.doc_limit == 250
    assert cfg.bm25_k1 == 2.0
    assert cfg.bm25_b == 0.4


def test_refinement_config_basic_honors_phase1_toggles() -> None:
    cfg = refinement_config_for_search(
        "basic",
        RefinementOptions(spell_correction=True, enable_prf=True),
    )
    assert cfg.enable_spell_correction
    assert not cfg.enable_prf
    assert not cfg.wordnet_expansion_enabled()


def test_refinement_config_enhanced_passes_prf_toggle() -> None:
    cfg = refinement_config_for_search(
        "enhanced",
        RefinementOptions(spell_correction=True, enable_prf=True),
    )
    assert cfg.enable_spell_correction
    assert cfg.enable_prf


def test_refinement_config_enhanced_passes_wordnet_and_embedding() -> None:
    cfg = refinement_config_for_search(
        "enhanced",
        RefinementOptions(enable_wordnet=True, enable_embedding=True),
    )
    assert cfg.wordnet_expansion_enabled()
    assert cfg.embedding_expansion_enabled()


def test_build_indexed_session_uses_bm25_params(mock_documents) -> None:
    cfg = RuntimeConfig(
        mode="integrated",
        model="bm25",
        bm25_k1=2.2,
        bm25_b=0.55,
    )
    session = build_indexed_session(cfg, mock_documents)
    assert session.retriever._index._k1 == 2.2
    assert session.retriever._index._b == 0.55


def test_ir_web_service_stub_index_and_basic_search() -> None:
    service = IRWebService()
    state = service.build_index(
        IndexRequest(dataset=config.DATASET_NAME, model="tfidf", use_stub=True, doc_limit=100)
    )
    assert state.use_stub
    assert state.doc_count == 3

    result = service.search(SearchRequest(query="information retrieval", top_k=3))
    assert result["total"] > 0
    assert result["search_mode"] == "basic"


@patch("ui.services.load_queries", return_value=[])
@patch("ui.services.load_documents")
@patch("ui.services.build_indexed_session")
def test_ir_web_service_real_index_uses_runtime_session(
    mock_build_session: MagicMock,
    mock_load_documents: MagicMock,
    _mock_load_queries: MagicMock,
) -> None:
    docs = [
        Document(doc_id="d1", text="alpha beta"),
        Document(doc_id="d2", text="gamma delta"),
    ]
    mock_load_documents.return_value = docs

    session = MagicMock()
    session.preprocessing_profile = "lexical_full + embedding_light"
    session.engine = MagicMock()
    mock_build_session.return_value = session

    service = IRWebService()
    state = service.build_index(
        IndexRequest(
            dataset=config.DATASET_NAME,
            model="bm25",
            doc_limit=50,
            bm25_k1=1.8,
            bm25_b=0.6,
            use_stub=False,
        )
    )

    mock_load_documents.assert_called_once_with(
        dataset_name=config.DATASET_NAME,
        limit=50,
    )
    runtime_cfg = mock_build_session.call_args[0][0]
    assert isinstance(runtime_cfg, RuntimeConfig)
    assert runtime_cfg.dataset_name == config.DATASET_NAME
    assert runtime_cfg.bm25_k1 == 1.8
    assert runtime_cfg.bm25_b == 0.6
    assert state.dataset == config.DATASET_NAME


@patch("ui.services.run_interactive_search")
def test_ir_web_service_search_uses_runtime_enriched_results(
    mock_run_search: MagicMock,
) -> None:
    from utils.schemas import SearchResult

    service = IRWebService()
    service._session = MagicMock()
    service._state = MagicMock()
    service._state.model = "bm25"
    service._state.use_stub = False
    service._state.dataset = config.DATASET_NAME
    mock_run_search.return_value = (
        [SearchResult(doc_id="remote_doc", score=1.0, rank=1, model="bm25")],
        {
            "query": "test",
            "search_query": "test",
            "refinement": None,
            "search_mode": "basic",
            "enable_prf": False,
            "model": "bm25",
            "enriched_results": [
                {
                    "rank": 1,
                    "doc_id": "remote_doc",
                    "score": 1.0,
                    "model": "bm25",
                    "title": "Remote",
                    "full_text": "Full remote document body.",
                    "text_resolved": True,
                    "resolution_source": "postgresql_or_stream",
                }
            ],
            "runtime_settings": None,
        },
    )

    payload = service.search(SearchRequest(query="test", top_k=1))
    assert payload["results"][0]["full_text"] == "Full remote document body."

    mock_run_search.assert_called_once()
    assert payload["enable_prf"] is False
