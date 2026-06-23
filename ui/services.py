"""Backend service layer for the IR web application."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any

import config
from dataset.loader import DatasetLoadError, load_documents, load_queries
from preprocessing.preprocessing_manager import (
    PreprocessingManager,
    create_preprocessing_manager,
)
from query_refinement.query_refiner import QueryRefinerService, RefinementConfig, create_query_refiner
from ranking.ranking_service import RankingService
from ranking.score_ranker import ScoreRanker
from retrieval.stub_retriever import StubRetriever
from runtime.engine_runtime import _build_retriever
from search_engine.search_service import SearchEngine
from utils.schemas import Document, Query, SearchResult


AVAILABLE_DATASETS: dict[str, dict[str, str]] = {
    "beir/nq": {
        "id": "beir/nq",
        "label": "Natural Questions (BEIR/NQ)",
        "description": "Open-domain QA passages from Google Natural Questions.",
    },
    "beir/scifact": {
        "id": "beir/scifact",
        "label": "SciFact (BEIR)",
        "description": "Scientific claim verification corpus with biomedical abstracts.",
    },
}

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "tfidf": {
        "id": "tfidf",
        "label": "TF-IDF",
        "description": "Vector space model with cosine similarity over term weights.",
        "icon": "layers",
    },
    "bm25": {
        "id": "bm25",
        "label": "BM25",
        "description": "Probabilistic lexical ranking with length normalization.",
        "icon": "bar-chart",
    },
    "embedding": {
        "id": "embedding",
        "label": "Embedding",
        "description": "Dense semantic retrieval via sentence embeddings.",
        "icon": "cpu",
    },
    "hybrid": {
        "id": "hybrid",
        "label": "Hybrid",
        "description": "BM25 + embeddings with configurable parallel/serial pipeline and fusion.",
        "icon": "git-merge",
    },
}

# Demo-only corpus: used ONLY when IndexRequest.use_stub=True (sidebar "Demo mode").
# Real searches load documents from the dataset via dataset.loader.load_documents().
STUB_DEMO_DOCUMENTS: list[Document] = [
    Document(
        doc_id="stub_doc_1",
        title="Introduction to Information Retrieval",
        text=(
            "Information retrieval (IR) is the process of obtaining information "
            "from a collection of resources. Machine learning techniques are widely "
            "used in modern retrieval systems for ranking, query expansion, and "
            "semantic search across large document collections."
        ),
    ),
    Document(
        doc_id="stub_doc_2",
        title="TF-IDF and Vector Space Models",
        text=(
            "The TF-IDF weighting scheme combines term frequency with inverse "
            "document frequency to score document relevance. Vector space models "
            "represent queries and documents as weighted term vectors and rank "
            "results using cosine similarity."
        ),
    ),
    Document(
        doc_id="stub_doc_3",
        title="Neural and Hybrid Retrieval",
        text=(
            "Deep learning and neural networks enable dense embedding retrieval "
            "that captures semantic similarity beyond lexical overlap. Hybrid "
            "systems combine BM25 with embedding models using fusion strategies "
            "such as reciprocal rank fusion for improved natural language processing tasks."
        ),
    ),
]


@dataclass
class RefinementOptions:
    """UI-controlled query refinement toggles."""

    spell_correction: bool = True
    synonym_expansion: bool = False
    query_suggestions: bool = False
    query_reformulation: bool = True


@dataclass
class IndexRequest:
    dataset: str
    model: str
    doc_limit: int = 1000
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    use_stub: bool = False
    hybrid_mode: str = config.HYBRID_PARAMS["mode"]
    fusion_strategy: str = config.HYBRID_PARAMS["fusion_strategy"]
    hybrid_candidate_factor: int = config.HYBRID_PARAMS["candidate_factor"]
    rrf_k: int = config.HYBRID_PARAMS["rrf_k"]


@dataclass
class SearchRequest:
    query: str
    top_k: int = 10
    search_mode: str = "basic"  # basic | enhanced
    refinement: RefinementOptions = field(default_factory=RefinementOptions)


@dataclass
class IndexedState:
    dataset: str
    model: str
    doc_limit: int
    doc_count: int
    query_count: int
    preprocessing_profile: str
    use_stub: bool
    bm25_k1: float | None = None
    bm25_b: float | None = None
    hybrid_mode: str | None = None
    fusion_strategy: str | None = None
    hybrid_candidate_factor: int | None = None
    rrf_k: int | None = None


class IRWebService:
    """In-memory session that wires UI requests to IR backend components."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._documents: list[Document] = []
        self._doc_map: dict[str, Document] = {}
        self._engine: SearchEngine | None = None
        self._active_model: str = config.MODEL_NAMES["tfidf"]
        self._state: IndexedState | None = None
        self._ranker = RankingService(ranker=ScoreRanker())

    def _resolve_document(self, doc_id: str) -> Document | None:
        """Look up a document by id with normalized string matching."""
        doc = self._doc_map.get(doc_id)
        if doc is not None:
            return doc
        normalized = str(doc_id)
        for candidate in self._documents:
            if str(candidate.doc_id) == normalized:
                return candidate
        return None

    @property
    def is_indexed(self) -> bool:
        return self._engine is not None

    def get_status(self) -> dict[str, Any]:
        if not self.is_indexed or self._state is None:
            return {"indexed": False}
        return {
            "indexed": True,
            "dataset": self._state.dataset,
            "model": self._state.model,
            "doc_limit": self._state.doc_limit,
            "doc_count": self._state.doc_count,
            "query_count": self._state.query_count,
            "preprocessing_profile": self._state.preprocessing_profile,
            "use_stub": self._state.use_stub,
            "bm25_k1": self._state.bm25_k1,
            "bm25_b": self._state.bm25_b,
            "hybrid_mode": self._state.hybrid_mode,
            "fusion_strategy": self._state.fusion_strategy,
            "hybrid_candidate_factor": self._state.hybrid_candidate_factor,
            "rrf_k": self._state.rrf_k,
        }

    def get_dataset_stats(self, dataset: str, doc_limit: int = 1000) -> dict[str, Any]:
        meta = AVAILABLE_DATASETS.get(dataset, {"id": dataset, "label": dataset})
        try:
            documents = load_documents(dataset_name=dataset, limit=doc_limit)
            queries = load_queries(dataset_name=dataset, limit=10_000)
            doc_count = len(documents)
            query_count = len(queries)
            available = True
            error = None
        except DatasetLoadError as exc:
            doc_count = 0
            query_count = 0
            available = False
            error = str(exc)

        return {
            **meta,
            "doc_count": doc_count,
            "query_count": query_count,
            "doc_limit": doc_limit,
            "available": available,
            "error": error,
        }

    def build_index(self, request: IndexRequest) -> IndexedState:
        with self._lock:
            request = _normalize_index_request(request)
            preprocessing = create_preprocessing_manager("integrated")

            if request.use_stub:
                model_key = _resolve_model_key(request.model)
                engine_model = _engine_model_name(model_key)
                retriever = StubRetriever(model_name=engine_model)
                self._documents = list(STUB_DEMO_DOCUMENTS)
                self._doc_map = {doc.doc_id: doc for doc in self._documents}
                profile = "stub_placeholder"
                hybrid_mode = request.hybrid_mode if model_key == "hybrid" else None
                hybrid_fusion = request.fusion_strategy if model_key == "hybrid" else None
                hybrid_candidate_factor = (
                    request.hybrid_candidate_factor if model_key == "hybrid" else None
                )
                rrf_k = request.rrf_k if model_key == "hybrid" else None
                bm25_k1 = request.bm25_k1 if model_key in ("bm25", "hybrid") else None
                bm25_b = request.bm25_b if model_key in ("bm25", "hybrid") else None
            else:
                documents = load_documents(
                    dataset_name=request.dataset,
                    limit=request.doc_limit,
                )
                if not documents:
                    raise DatasetLoadError("No documents returned from the dataset loader.")

                retriever, profile, hybrid_mode, hybrid_fusion, hybrid_candidate_factor, rrf_k, bm25_k1, bm25_b = (
                    _build_retriever_for_ui(
                        model_id=request.model,
                        documents=documents,
                        preprocessing=preprocessing,
                        bm25_k1=request.bm25_k1,
                        bm25_b=request.bm25_b,
                        hybrid_mode=request.hybrid_mode,
                        fusion_strategy=request.fusion_strategy,
                        hybrid_candidate_factor=request.hybrid_candidate_factor,
                        rrf_k=request.rrf_k,
                    )
                )
                self._documents = documents
                self._doc_map = {doc.doc_id: doc for doc in documents}

            model_key = _resolve_model_key(request.model)
            engine_model = _engine_model_name(model_key)
            self._engine = SearchEngine(retrievers={engine_model: retriever})
            self._active_model = engine_model

            query_count = 0
            if not request.use_stub:
                try:
                    query_count = len(
                        load_queries(dataset_name=request.dataset, limit=10_000)
                    )
                except DatasetLoadError:
                    query_count = 0

            self._state = IndexedState(
                dataset=request.dataset,
                model=request.model,
                doc_limit=request.doc_limit,
                doc_count=len(self._documents),
                query_count=query_count,
                preprocessing_profile=profile,
                use_stub=request.use_stub,
                bm25_k1=bm25_k1,
                bm25_b=bm25_b,
                hybrid_mode=hybrid_mode,
                fusion_strategy=hybrid_fusion,
                hybrid_candidate_factor=hybrid_candidate_factor,
                rrf_k=rrf_k,
            )
            return self._state

    def preview_refinement(
        self,
        query: str,
        search_mode: str,
        options: RefinementOptions,
    ) -> dict[str, Any]:
        if search_mode != "enhanced" or not query.strip():
            return {
                "original": query,
                "refined": query,
                "changed": False,
                "steps": [],
            }

        refiner = _create_refiner(options)
        result = refiner.refine(Query(query_id="preview", text=query))
        return {
            "original": result.original.text,
            "refined": result.query.text,
            "changed": result.changed,
            "steps": [
                {"name": step.name, "before": step.before, "after": step.after}
                for step in result.steps
                if step.before != step.after
            ],
        }

    def search(self, request: SearchRequest) -> dict[str, Any]:
        if self._engine is None:
            raise RuntimeError("Index not built. Build the index before searching.")

        original_query = request.query.strip()
        if not original_query:
            raise ValueError("Query text is required.")

        refinement_payload: dict[str, Any] | None = None
        search_query = original_query

        if request.search_mode == "enhanced":
            refiner = _create_refiner(request.refinement)
            refinement = refiner.refine(Query(query_id="web_query", text=original_query))
            search_query = refinement.query.text
            refinement_payload = {
                "original": refinement.original.text,
                "refined": refinement.query.text,
                "changed": refinement.changed,
                "steps": [
                    {"name": step.name, "before": step.before, "after": step.after}
                    for step in refinement.steps
                    if step.before != step.after
                ],
            }

        raw_results = self._engine.search(
            search_query,
            model=self._active_model,
            top_k=request.top_k,
        )
        ranked = self._ranker.rank(raw_results)
        display_model = self._state.model if self._state else self._active_model

        payload: dict[str, Any] = {
            "query": original_query,
            "search_query": search_query,
            "refinement": refinement_payload,
            "total": len(ranked),
            "results": [
                _serialize_result(
                    r,
                    self._resolve_document,
                    search_query,
                    display_model=display_model,
                )
                for r in ranked
            ],
            "model": display_model,
            "use_stub": self._state.use_stub if self._state else False,
            "dataset": self._state.dataset if self._state else None,
        }
        if self._state and _resolve_model_key(self._state.model) == "hybrid":
            payload["hybrid"] = {
                "mode": self._state.hybrid_mode,
                "fusion_strategy": self._state.fusion_strategy,
                "candidate_factor": self._state.hybrid_candidate_factor,
                "rrf_k": self._state.rrf_k,
            }
        return payload


def _normalize_index_request(request: IndexRequest) -> IndexRequest:
    """Map legacy hybrid model ids and validate hybrid settings."""
    from dataclasses import replace

    from retrieval.hybrid_retriever import HybridRetriever

    model = request.model
    hybrid_mode = request.hybrid_mode
    if model == "hybrid-parallel":
        model = "hybrid"
        hybrid_mode = "parallel"
    elif model == "hybrid-sequential":
        model = "hybrid"
        hybrid_mode = "serial"

    if model == "hybrid":
        if hybrid_mode not in HybridRetriever.SUPPORTED_MODES:
            raise ValueError(
                f"Unknown hybrid mode {hybrid_mode!r}. "
                f"Valid: {list(HybridRetriever.SUPPORTED_MODES)}"
            )
        if request.fusion_strategy not in HybridRetriever.SUPPORTED_FUSION_STRATEGIES:
            raise ValueError(
                f"Unknown fusion strategy {request.fusion_strategy!r}. "
                f"Valid: {list(HybridRetriever.SUPPORTED_FUSION_STRATEGIES)}"
            )
        if request.hybrid_candidate_factor < 1:
            raise ValueError("hybrid_candidate_factor must be >= 1")

    return replace(request, model=model, hybrid_mode=hybrid_mode)


def _resolve_model_key(model_id: str) -> str:
    if model_id.startswith("hybrid"):
        return "hybrid"
    return model_id


def _engine_model_name(model_key: str) -> str:
    return config.MODEL_NAMES.get(model_key, model_key)


def _build_retriever_for_ui(
    model_id: str,
    documents: list[Document],
    preprocessing: PreprocessingManager,
    bm25_k1: float,
    bm25_b: float,
    hybrid_mode: str = config.HYBRID_PARAMS["mode"],
    fusion_strategy: str = config.HYBRID_PARAMS["fusion_strategy"],
    hybrid_candidate_factor: int = config.HYBRID_PARAMS["candidate_factor"],
    rrf_k: int = config.HYBRID_PARAMS["rrf_k"],
) -> tuple[Any, str, str | None, str | None, int | None, int | None, float | None, float | None]:
    """Build retriever with UI-specific model variants."""
    if model_id == "tfidf":
        retriever = _build_retriever(config.MODEL_NAMES["tfidf"], documents, preprocessing)
        return retriever, preprocessing.profile_label_for_model("tfidf"), None, None, None, None, None, None

    if model_id == "bm25":
        from retrieval.bm25_retriever import BM25Retriever

        retriever = BM25Retriever(
            documents,
            text_profile=preprocessing.lexical,
            k1=bm25_k1,
            b=bm25_b,
        )
        return retriever, preprocessing.profile_label_for_model("bm25"), None, None, None, None, bm25_k1, bm25_b

    if model_id == "embedding":
        retriever = _build_retriever(config.MODEL_NAMES["embedding"], documents, preprocessing)
        return retriever, preprocessing.profile_label_for_model("embedding"), None, None, None, None, None, None

    if model_id == "hybrid":
        from retrieval.bm25_retriever import BM25Retriever
        from retrieval.embedding_retriever import EmbeddingRetriever
        from retrieval.hybrid_retriever import HybridConfig, HybridRetriever

        bundle = preprocessing.hybrid_bundle()
        bm25 = BM25Retriever(
            documents,
            text_profile=bundle.lexical,
            k1=bm25_k1,
            b=bm25_b,
        )
        emb = EmbeddingRetriever(documents, text_profile=bundle.embedding)
        hybrid_cfg = HybridConfig(
            mode=hybrid_mode,
            fusion_strategy=fusion_strategy,
            candidate_factor=hybrid_candidate_factor,
            rrf_k=rrf_k,
        )
        retriever = HybridRetriever.from_config(bm25, emb, hybrid_cfg)
        profile = preprocessing.profile_label_for_model("hybrid")
        return (
            retriever,
            profile,
            hybrid_mode,
            fusion_strategy,
            hybrid_candidate_factor,
            rrf_k,
            bm25_k1,
            bm25_b,
        )

    raise ValueError(f"Unknown model {model_id!r}")


def _create_refiner(options: RefinementOptions) -> QueryRefinerService:
    return create_query_refiner(
        RefinementConfig(
            enable_spell_correction=options.spell_correction,
            enable_synonym_expansion=options.synonym_expansion,
            synonym_source=config.QUERY_REFINEMENT.get("synonym_source", "static"),
            enable_rewriting=options.query_reformulation,
            max_expansions=config.QUERY_REFINEMENT.get("max_expansions", 2),
            lowercase=config.QUERY_REFINEMENT.get("lowercase", True),
        )
    )


def _serialize_result(
    result: SearchResult,
    resolve_document: Any,
    query_text: str,
    display_model: str | None = None,
) -> dict[str, Any]:
    doc = resolve_document(result.doc_id)
    full_text = doc.text if doc else ""
    title = doc.title if doc and doc.title else result.doc_id
    snippet = _build_snippet(full_text, query_text)
    score_pct = _score_to_percentage(result.score, result.model)
    relevance = _relevance_level(score_pct)

    return {
        "rank": result.rank,
        "doc_id": result.doc_id,
        "score": round(result.score, 4),
        "score_percentage": score_pct,
        "relevance_level": relevance,
        "model": display_model or result.model,
        "title": title,
        "snippet": snippet,
        "snippet_plain": _strip_html(snippet),
        "full_text": full_text,
    }


def _build_snippet(text: str, query: str, max_len: int = 280) -> str:
    if not text:
        return "<em>Document text not found for this result. Rebuild the index and try again.</em>"

    normalized = re.sub(r"\s+", " ", text).strip()
    tokens = re.findall(r"\w+", query.lower())
    if not tokens:
        excerpt = normalized[:max_len]
        return f"...{excerpt}..." if len(normalized) > max_len else excerpt

    lower_text = normalized.lower()
    best_pos = -1
    for token in tokens:
        pos = lower_text.find(token)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos

    if best_pos == -1:
        start = 0
    else:
        start = max(0, best_pos - 80)
    end = min(len(normalized), start + max_len)
    excerpt = normalized[start:end]
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(normalized):
        excerpt = excerpt + "..."

    highlighted = excerpt
    for token in sorted(set(tokens), key=len, reverse=True):
        if len(token) < 2:
            continue
        pattern = re.compile(re.escape(token), re.IGNORECASE)
        highlighted = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", highlighted)
    return highlighted


def _strip_html(text: str) -> str:
    return re.sub(r"</?mark>", "", text)


def _score_to_percentage(score: float, model: str) -> int:
    if model == config.MODEL_NAMES.get("bm25"):
        # BM25 scores are unbounded; compress for display.
        pct = min(100, int(100 * (1 - 1 / (1 + max(score, 0) / 5))))
    else:
        pct = min(100, max(0, int(round(score * 100))))
    return pct


def _relevance_level(pct: int) -> str:
    if pct >= 70:
        return "high"
    if pct >= 35:
        return "medium"
    return "low"


# Module-level singleton for the web server process.
ir_service = IRWebService()
