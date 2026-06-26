"""Tests for advanced query refinement pipeline (WordNet, embedding, PRF, e2e)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from benchmark.refinement_evaluation import (
    RefinementEvalCondition,
    all_refinement_eval_conditions,
)
from pipeline.refinement_execution import execute_enhanced_query
from preprocessing.preprocessing_manager import create_preprocessing_manager
from query_refinement.embedding_adapter import build_embedding_expansion_context
from query_refinement.embedding_expander import SemanticQueryExpander
from query_refinement.prf_context import PRFContext
from query_refinement.query_refiner import create_query_refiner
from query_refinement.refinement_config import RefinementConfig
from query_refinement.refinement_logging import (
    build_refinement_trace,
    enrich_trace_expansion_stages,
)
from query_refinement.runtime_context import RefinementRuntimeContext
from query_refinement.wordnet_expander import WordNetQueryExpander, WordNetResource
from retrieval.tfidf_retriever import TfidfRetriever
from runtime.interactive_search import RefinementOptions, refinement_config_for_search
from runtime.prf_mode import (
    apply_prf_support_to_config,
    build_prf_context_for_model,
    resolve_prf_runtime_state,
    should_run_prf_orchestration,
)
from runtime.runtime_mode import RuntimeConfig
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query


@dataclass
class _FakeLemma:
    _name: str

    def name(self) -> str:
        return self._name


@dataclass
class _FakeSynset:
    _name: str
    _lemmas: list[_FakeLemma]
    _hypernyms: list["_FakeSynset"] = None  # type: ignore[assignment]
    _hyponyms: list["_FakeSynset"] = None  # type: ignore[assignment]

    def name(self) -> str:
        return self._name

    def lemmas(self) -> list[_FakeLemma]:
        return self._lemmas

    def hypernyms(self) -> list["_FakeSynset"]:
        return self._hypernyms or []

    def hyponyms(self) -> list["_FakeSynset"]:
        return self._hyponyms or []


class _FakeWordNet:
    def synsets(self, name: str) -> list[_FakeSynset]:
        if name == "python":
            return [
                _FakeSynset(
                    "python.n.01",
                    [_FakeLemma("python"), _FakeLemma("serpent")],
                )
            ]
        return []


def test_wordnet_expansion_appends_synonym(mock_documents) -> None:
    WordNetResource.reset_for_tests()
    config = RefinementConfig(enable_wordnet_expansion=True, max_expansions=2)
    expander = WordNetQueryExpander(config=config)

    with patch.object(WordNetResource, "get", return_value=_FakeWordNet()):
        result = expander.expand(Query(query_id="q1", text="python programming"))

    assert "serpent" in result.query.text
    assert any(step.name == "wordnet_expansion" for step in result.steps)


def test_embedding_expansion_selects_neighbor(
    mock_documents,
    fake_encoder,
) -> None:
    doc_map = {doc.doc_id: doc for doc in mock_documents}
    context = build_embedding_expansion_context(
        documents=doc_map,
        encode=fake_encoder,
    )
    config = RefinementConfig(
        enable_embedding_expansion=True,
        embedding_expansion_size=1,
        embedding_neighbor_pool=10,
        embedding_min_relative_similarity=0.0,
        embedding_max_query_growth_ratio=3.0,
    )
    expander = SemanticQueryExpander(config=config)
    result = expander.expand_text("cooking food", context)

    assert result.applied, result.notes
    assert result.selected_terms
    assert result.expanded_text != "python language"


def test_prf_orchestration_runs_two_pass_search(mock_documents) -> None:
    preprocessing = create_preprocessing_manager("integrated")
    retriever = TfidfRetriever(text_profile=preprocessing.lexical)
    retriever.fit(
        mock_documents,
        [preprocessing.lexical.process_document(doc.text) for doc in mock_documents],
    )
    engine = SearchEngine(retrievers={"tfidf": retriever})
    doc_map = {doc.doc_id: doc for doc in mock_documents}

    refinement_config = RefinementConfig(enable_prf=True, prf_top_k=3)
    refinement_config, prf_state = apply_prf_support_to_config(
        refinement_config, "tfidf", preprocessing
    )
    prf_context = build_prf_context_for_model(
        model_name="tfidf",
        retriever=retriever,
        documents=doc_map,
        preprocessing=preprocessing,
    )
    assert should_run_prf_orchestration(prf_state, prf_context)

    refiner = create_query_refiner(refinement_config)
    query = Query(query_id="q1", text="python programming")
    outcome = execute_enhanced_query(
        query,
        refiner=refiner,
        search=lambda text, k: engine.search(text, model="tfidf", top_k=k),
        top_k=3,
        runtime_context=RefinementRuntimeContext(embedding=None, prf=prf_context),
        prf_context=prf_context,
        prf_pipeline_active=True,
    )

    assert outcome.ranked_results
    assert outcome.metadata.get("prf_pipeline_active") is True
    assert outcome.refinement_trace["original"] == "python programming"


def test_execute_enhanced_query_without_prf(mock_documents) -> None:
    preprocessing = create_preprocessing_manager("integrated")
    retriever = TfidfRetriever(text_profile=preprocessing.lexical)
    retriever.fit(
        mock_documents,
        [preprocessing.lexical.process_document(doc.text) for doc in mock_documents],
    )
    engine = SearchEngine(retrievers={"tfidf": retriever})

    config = RefinementConfig(
        enable_spell_correction=True,
        enable_wordnet_expansion=False,
        enable_prf=False,
    )
    refiner = create_query_refiner(config)
    query = Query(query_id="q1", text="python programming")

    outcome = execute_enhanced_query(
        query,
        refiner=refiner,
        search=lambda text, k: engine.search(text, model="tfidf", top_k=k),
        top_k=3,
        prf_pipeline_active=False,
    )

    assert len(outcome.ranked_results) <= 3
    assert outcome.refinement_trace["final"]
    assert outcome.metadata.get("prf_pipeline_active") is False


def test_refinement_trace_propagates_stage_text() -> None:
    from query_refinement.base import ExpandedQuery, RefinementStep

    pre = ExpandedQuery(
        original=Query(query_id="q", text="python"),
        query=Query(query_id="q", text="python serpent"),
        steps=[
            RefinementStep(
                name="wordnet_expansion",
                before="python",
                after="python serpent",
            )
        ],
    )
    final = ExpandedQuery(
        original=Query(query_id="q", text="python"),
        query=Query(query_id="q", text="python serpent java"),
        steps=[
            RefinementStep(
                name="wordnet_expansion",
                before="python",
                after="python serpent",
            ),
            RefinementStep(
                name="embedding_semantic_expansion",
                before="python serpent",
                after="python serpent java",
            ),
        ],
    )
    trace = build_refinement_trace("python", pre_refined=pre, final_refined=final)

    assert trace["after_wordnet"] == "python serpent"
    assert trace["after_embedding"] == "python serpent java"
    assert trace["final"] == "python serpent java"


def test_enrich_trace_shows_only_enabled_stages() -> None:
    from query_refinement.refinement_config import RefinementConfig

    trace = build_refinement_trace("teh serach", pre_refined=None)
    cfg = RefinementConfig(
        enable_spell_correction=True,
        enable_synonym_expansion=False,
        enable_rewriting=False,
        enable_wordnet_expansion=False,
        enable_embedding_expansion=False,
        enable_prf=False,
    )
    enriched = enrich_trace_expansion_stages(trace, cfg)
    assert len(enriched["expansion_stages"]) == 1
    assert enriched["expansion_stages"][0]["label"] == "Spell Correction"
    assert enriched["expansion_stages"][0]["changed"] is False


def test_refinement_config_enhanced_enables_wordnet_and_embedding() -> None:
    cfg = refinement_config_for_search(
        "enhanced",
        RefinementOptions(
            enable_wordnet=True,
            enable_embedding=True,
            enable_prf=True,
        ),
    )
    assert cfg.wordnet_expansion_enabled()
    assert cfg.embedding_expansion_enabled()
    assert cfg.prf_expansion_enabled()


def test_refinement_options_defaults_enable_full_pipeline() -> None:
    cfg = refinement_config_for_search("enhanced", RefinementOptions())
    assert cfg.enable_spell_correction
    assert not cfg.enable_rewriting
    assert not cfg.static_expansion_enabled()
    assert cfg.wordnet_expansion_enabled()
    assert cfg.embedding_expansion_enabled()
    assert cfg.prf_expansion_enabled()
    assert cfg.synonym_source == "wordnet"


def test_resolve_embedding_encoder_uses_registered_embedding_retriever() -> None:
    from runtime.refinement_context import resolve_embedding_encoder_retriever
    from retrieval.bm25_retriever import BM25Retriever
    from retrieval.embedding_retriever import EmbeddingRetriever
    from search_engine.search_service import SearchEngine

    docs = [
        Document(doc_id="d1", title="t", text="alpha beta"),
        Document(doc_id="d2", title="t", text="gamma delta"),
    ]
    preprocessing = create_preprocessing_manager("integrated")
    bm25 = BM25Retriever(docs, text_profile=preprocessing.lexical)
    embedding = EmbeddingRetriever(docs, text_profile=preprocessing.embedding)
    engine = SearchEngine(
        retrievers={"bm25": bm25, "embedding": embedding},
        default_model="bm25",
    )

    resolved = resolve_embedding_encoder_retriever(bm25, engine=engine)
    assert resolved is embedding


def test_refinement_config_basic_disables_advanced_stages() -> None:
    cfg = refinement_config_for_search(
        "basic",
        RefinementOptions(
            enable_wordnet=True,
            enable_embedding=True,
            enable_prf=True,
        ),
    )
    assert not cfg.wordnet_expansion_enabled()
    assert not cfg.embedding_expansion_enabled()
    assert not cfg.prf_expansion_enabled()


def test_runtime_config_maps_refinement_flags() -> None:
    from runtime.prf_mode import refinement_config_for_runtime

    cfg = RuntimeConfig(
        mode="integrated",
        enable_wordnet_expansion=True,
        enable_embedding_expansion=True,
        enable_prf=True,
    )
    refinement = refinement_config_for_runtime(cfg)
    assert refinement.wordnet_expansion_enabled()
    assert refinement.embedding_expansion_enabled()
    assert refinement.prf_expansion_enabled()


def test_refinement_eval_conditions_cover_five_arms() -> None:
    conditions = all_refinement_eval_conditions()
    names = {c.name for c in conditions}
    assert names == {
        "baseline",
        "wordnet_only",
        "embedding_only",
        "prf_only",
        "full_pipeline",
    }

    wordnet_cfg = RefinementEvalCondition.wordnet_only().to_refinement_config()
    assert wordnet_cfg.wordnet_expansion_enabled()
    assert not wordnet_cfg.prf_expansion_enabled()

    full_cfg = RefinementEvalCondition.full_pipeline().to_refinement_config()
    assert full_cfg.wordnet_expansion_enabled()
    assert full_cfg.embedding_expansion_enabled()
    assert full_cfg.prf_expansion_enabled()


def test_hybrid_prf_runtime_state_active() -> None:
    preprocessing = create_preprocessing_manager("integrated")
    refinement = RefinementConfig(
        enable_prf=True,
        prf_enabled_models=("tfidf", "bm25", "hybrid"),
    )
    state = resolve_prf_runtime_state(refinement, "hybrid", preprocessing)
    assert state.model_supported
    assert state.pipeline_active
