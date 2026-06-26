"""Backend service layer for the IR web application."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any

import config
from dataset.loader import DatasetLoadError, load_documents, load_queries
from retrieval.stub_retriever import StubRetriever
from runtime.interactive_search import (
    IndexedSession,
    RefinementOptions,
    build_indexed_session,
    preview_refinement as runtime_preview_refinement,
    run_interactive_search,
    runtime_config_from_index_settings,
)
from runtime.runtime_mode import RuntimeConfig
from utils.doc_display import display_doc_number, display_title, passage_number
from utils.schemas import Document, SearchResult


AVAILABLE_DATASETS: dict[str, dict[str, str]] = {
    config.DATASET_NAME: {
        "id": config.DATASET_NAME,
        "label": "Touché 2020 v2 (BEIR)",
        "description": (
            "Argument retrieval corpus from the Touché 2020 shared task "
            "(args.me passages with official test qrels)."
        ),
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
class IndexRequest:
    dataset: str
    model: str
    doc_limit: int = config.FULL_DOC_COUNT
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
    """In-memory session that wires UI requests to the runtime layer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: IndexedSession | None = None
        self._stub_engine_model: str | None = None
        self._stub_documents: list[Document] = []
        self._stub_doc_map: dict[str, Document] = {}
        self._engine_holder: Any = None
        self._state: IndexedState | None = None
        self._runtime_cfg: RuntimeConfig | None = None
        self._chat_sessions: dict[str, Any] = {}

    def _resolve_document(self, doc_id: str) -> Document | None:
        if self._session is not None:
            doc = self._session.doc_map.get(doc_id)
            if doc is not None:
                return doc
            documents = self._session.documents
        else:
            doc = self._stub_doc_map.get(doc_id)
            if doc is not None:
                return doc
            documents = self._stub_documents

        normalized = str(doc_id)
        for candidate in documents:
            if str(candidate.doc_id) == normalized:
                return candidate
        return None

    @property
    def is_indexed(self) -> bool:
        return self._session is not None or self._stub_engine_model is not None

    def get_status(self) -> dict[str, Any]:
        if not self.is_indexed or self._state is None:
            return {"indexed": False}
        engine = self._session.engine if self._session is not None else self._engine_holder
        available_models = engine.available_models if engine is not None else []
        return {
            "indexed": True,
            "dataset": self._state.dataset,
            "model": self._state.model,
            "available_models": available_models,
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

    def get_dataset_stats(self, dataset: str, doc_limit: int | None = None) -> dict[str, Any]:
        meta = AVAILABLE_DATASETS.get(dataset, {"id": dataset, "label": dataset})
        limit = doc_limit if doc_limit is not None else config.FULL_DOC_COUNT
        if dataset == config.DATASET_NAME:
            return {
                **meta,
                "doc_count": config.FULL_DOC_COUNT,
                "query_count": config.FULL_QUERY_LIMIT,
                "doc_limit": limit,
                "available": True,
                "error": None,
            }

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
            model_key = _resolve_model_key(request.model)
            engine_model = _engine_model_name(model_key)

            if request.use_stub:
                from search_engine.search_service import SearchEngine

                self._session = None
                self._stub_engine_model = engine_model
                self._runtime_cfg = None
                documents = list(STUB_DEMO_DOCUMENTS)
                self._stub_documents = documents
                self._stub_doc_map = {doc.doc_id: doc for doc in documents}
                profile = "stub_placeholder"
                hybrid_mode = request.hybrid_mode if model_key == "hybrid" else None
                hybrid_fusion = request.fusion_strategy if model_key == "hybrid" else None
                hybrid_candidate_factor = (
                    request.hybrid_candidate_factor if model_key == "hybrid" else None
                )
                rrf_k = request.rrf_k if model_key == "hybrid" else None
                bm25_k1 = request.bm25_k1 if model_key in ("bm25", "hybrid") else None
                bm25_b = request.bm25_b if model_key in ("bm25", "hybrid") else None
                self._engine_holder = SearchEngine(
                    retrievers={
                        model_name: StubRetriever(model_name=model_name)
                        for model_name in config.MODEL_NAMES.values()
                    }
                )
            else:
                documents = load_documents(
                    dataset_name=request.dataset,
                    limit=request.doc_limit,
                )
                if not documents:
                    raise DatasetLoadError("No documents returned from the dataset loader.")

                runtime_cfg = runtime_config_from_index_settings(
                    dataset=request.dataset,
                    model=engine_model,
                    doc_limit=request.doc_limit,
                    bm25_k1=request.bm25_k1,
                    bm25_b=request.bm25_b,
                    hybrid_mode=request.hybrid_mode,
                    fusion_strategy=request.fusion_strategy,
                    hybrid_candidate_factor=request.hybrid_candidate_factor,
                    rrf_k=request.rrf_k,
                )
                session = build_indexed_session(runtime_cfg, documents)
                self._session = session
                self._stub_engine_model = None
                self._stub_documents = []
                self._stub_doc_map = {}
                self._runtime_cfg = runtime_cfg
                self._engine_holder = session.engine
                profile = session.preprocessing_profile
                hybrid_mode = runtime_cfg.hybrid_mode if model_key == "hybrid" else None
                hybrid_fusion = (
                    runtime_cfg.hybrid_fusion if model_key == "hybrid" else None
                )
                hybrid_candidate_factor = (
                    runtime_cfg.hybrid_candidate_factor
                    if model_key == "hybrid"
                    else None
                )
                rrf_k = runtime_cfg.hybrid_rrf_k if model_key == "hybrid" else None
                bm25_k1 = (
                    runtime_cfg.bm25_k1 if model_key in ("bm25", "hybrid") else None
                )
                bm25_b = runtime_cfg.bm25_b if model_key in ("bm25", "hybrid") else None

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
                doc_count=len(documents),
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
            from query_refinement.spell_corrector import warm_spell_lexicon

            warm_spell_lexicon()
            return self._state

    def preview_refinement(
        self,
        query: str,
        search_mode: str,
        options: RefinementOptions,
    ) -> dict[str, Any]:
        return runtime_preview_refinement(
            query,
            search_mode,
            options,
            session=self._session,
        )

    def search(self, request: SearchRequest) -> dict[str, Any]:
        if self._session is None and self._stub_engine_model is None:
            raise RuntimeError("Index not built. Build the index before searching.")

        original_query = request.query.strip()
        if not original_query:
            raise ValueError("Query text is required.")

        if self._session is not None:
            ranked, meta = run_interactive_search(
                self._session,
                original_query,
                top_k=request.top_k,
                search_mode=request.search_mode,
                refinement_options=request.refinement,
            )
            display_model = self._state.model if self._state else meta["model"]
            enriched = meta.get("enriched_results") or []
        else:
            ranked, meta = _run_stub_search(
                self._engine_holder,
                self._stub_engine_model,
                original_query,
                request,
            )
            display_model = self._state.model if self._state else self._stub_engine_model

        if self._session is not None:
            serialized_results = [
                _presentation_from_enriched(
                    item,
                    meta["search_query"],
                    display_model=display_model,
                )
                for item in enriched
            ]
        else:
            serialized_results = [
                _serialize_result(
                    r,
                    lambda doc_id: _resolve_stub_document(doc_id, self._stub_doc_map),
                    meta["search_query"],
                    display_model=display_model,
                )
                for r in ranked
            ]

        payload: dict[str, Any] = {
            "query": meta["query"],
            "search_query": meta["search_query"],
            "refinement": meta["refinement"],
            "search_mode": meta["search_mode"],
            "enable_prf": meta.get("enable_prf", False),
            "total": len(serialized_results),
            "results": serialized_results,
            "model": display_model,
            "use_stub": self._state.use_stub if self._state else False,
            "dataset": self._state.dataset if self._state else None,
            "runtime_settings": meta.get("runtime_settings"),
        }
        if self._state and _resolve_model_key(self._state.model) == "hybrid":
            payload["hybrid"] = {
                "mode": self._state.hybrid_mode,
                "fusion_strategy": self._state.fusion_strategy,
                "candidate_factor": self._state.hybrid_candidate_factor,
                "rrf_k": self._state.rrf_k,
            }
        return payload

    # ------------------------------------------------------------------
    # RAG chat (optional layer — independent from standard search)
    # ------------------------------------------------------------------

    def get_rag_config(self) -> dict[str, Any]:
        from rag.llm_provider import OllamaProvider

        rag_cfg = config.RAG
        ollama = OllamaProvider(
            model=rag_cfg.get("model", config.RAG_MODEL),
            base_url=rag_cfg.get("ollama_base_url", "http://localhost:11434"),
        )
        chunk_store = (
            self._session.chunk_vector_store
            if self._session is not None
            else None
        )
        chunk_count = chunk_store.chunk_count if chunk_store is not None else 0
        rag_chunk_ready = chunk_store is not None and chunk_store.is_ready()
        return {
            "enabled": config.ENABLE_RAG,
            "provider": rag_cfg.get("provider", config.RAG_PROVIDER),
            "model": rag_cfg.get("model", config.RAG_MODEL),
            "top_k": rag_cfg.get("top_k", config.RAG_TOP_K),
            "max_context_chunks": rag_cfg.get("max_context_chunks", config.RAG_MAX_CONTEXT_CHUNKS),
            "max_context_length": rag_cfg.get("max_context_length", config.RAG_MAX_CONTEXT_LENGTH),
            "chunk_size": rag_cfg.get("chunk_size", config.RAG_CHUNK_SIZE),
            "chunk_overlap": rag_cfg.get("chunk_overlap", config.RAG_CHUNK_OVERLAP),
            "retrieval_mode": rag_cfg.get("retrieval_mode", config.RAG_RETRIEVAL_MODE),
            "vector_store": rag_cfg.get("vector_store", config.RAG_VECTOR_STORE),
            "chunk_embedding_model": rag_cfg.get(
                "chunk_embedding_model",
                config.RAG_CHUNK_EMBEDDING_MODEL,
            ),
            "max_tokens": rag_cfg.get("max_tokens", config.RAG_MAX_TOKENS),
            "ollama_available": ollama.is_available(),
            "ollama_base_url": rag_cfg.get("ollama_base_url", "http://localhost:11434"),
            "rag_chunk_index_ready": rag_chunk_ready,
            "rag_chunk_count": chunk_count,
            "available_retrievers": (
                self._session.engine.available_models
                if self._session is not None
                else (
                    self._engine_holder.available_models
                    if self._engine_holder is not None
                    else list(config.MODEL_NAMES.values())
                )
            ),
            "pipeline": [
                "chunk_index",
                "embedding",
                "vector_store",
                "chunk_retrieval",
                "context_builder",
                "llm",
            ],
            "models": list(MODEL_CATALOG.values()),
            "indexed": self.is_indexed,
        }

    def build_rag_chunk_index(self, *, force_rebuild: bool = False) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Index not built. Build the standard index first.")
        from runtime.rag_runtime import build_rag_chunk_index_for_session

        with self._lock:
            telemetry = build_rag_chunk_index_for_session(
                self._session,
                force_rebuild=force_rebuild,
            )
        return {
            "status": "ready",
            "rag_chunk_index_ready": True,
            **telemetry,
        }

    def _resolve_llm_provider(self, rag_cfg: Any, *, use_mock_llm: bool) -> Any:
        from rag.llm_provider import create_llm_provider

        if use_mock_llm:
            return create_llm_provider("mock")

        provider = create_llm_provider(
            rag_cfg.provider,
            model=rag_cfg.model,
            base_url=rag_cfg.ollama_base_url,
            max_tokens=getattr(rag_cfg, "max_tokens", config.RAG_MAX_TOKENS),
        )
        if not provider.is_available():
            raise RuntimeError(
                "Ollama is not reachable. Start the server (ollama serve) and pull the model "
                f"({rag_cfg.model!r}: ollama pull {rag_cfg.model})."
            )
        return provider

    def create_chat_session(self, *, retriever_model: str | None = None) -> dict[str, Any]:
        from rag.models import ChatSession

        model = retriever_model or (self._state.model if self._state else "tfidf")
        session = ChatSession(retriever_model=model)
        if not hasattr(self, "_chat_sessions"):
            self._chat_sessions: dict[str, Any] = {}
        self._chat_sessions[session.session_id] = session
        return session.to_dict()

    def get_chat_session(self, session_id: str) -> dict[str, Any]:
        session = self._get_chat_session(session_id)
        return session.to_dict()

    def clear_chat_session(self, session_id: str) -> dict[str, Any]:
        session = self._get_chat_session(session_id)
        session.clear()
        return session.to_dict()

    def rag_chat(
        self,
        *,
        session_id: str,
        message: str,
        retriever_model: str | None = None,
        use_mock_llm: bool = False,
        search_mode: str = "basic",
        refinement: RefinementOptions | None = None,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
    ) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Index not built. Build the index before using RAG chat.")

        from rag.llm_provider import create_llm_provider
        from rag.models import RAGConfig
        from runtime.rag_runtime import rag_config_from_runtime, run_rag_chat

        chat_session = self._get_chat_session(session_id)
        if retriever_model:
            chat_session.retriever_model = retriever_model

        runtime_cfg = self._runtime_cfg or RuntimeConfig(mode="integrated")
        rag_cfg = rag_config_from_runtime(runtime_cfg)
        if top_k is not None:
            rag_cfg.top_k = top_k
        if retrieval_mode in ("chunk", "document"):
            rag_cfg.retrieval_mode = retrieval_mode

        llm = self._resolve_llm_provider(rag_cfg, use_mock_llm=use_mock_llm)

        response = run_rag_chat(
            self._session,
            question=message,
            chat_session=chat_session,
            rag_config=rag_cfg,
            llm_provider=llm,
            search_mode="enhanced" if search_mode == "enhanced" else "basic",
            refinement_options=refinement or RefinementOptions(),
        )

        results = [
            _serialize_result(
                result,
                self._resolve_document,
                message,
                display_model=chat_session.retriever_model,
            )
            for result in response.retrieved_results
        ]

        return {
            "session_id": chat_session.session_id,
            "question": message,
            "answer": response.answer,
            "sources": [source.to_dict() for source in response.sources],
            "retrieved_documents": results,
            "model": chat_session.retriever_model,
            "provider": response.provider,
            "retrieved_count": response.retrieved_count,
            "llm_mode": "mock" if use_mock_llm else rag_cfg.provider,
            "context_metadata": response.metadata,
            "messages": chat_session.to_dict()["messages"],
        }

    def rag_chat_stream(
        self,
        *,
        session_id: str,
        message: str,
        retriever_model: str | None = None,
        use_mock_llm: bool = False,
        top_k: int | None = None,
        retrieval_mode: str | None = None,
    ):
        if self._session is None:
            raise RuntimeError("Index not built. Build the index before using RAG chat.")

        from runtime.rag_runtime import build_rag_service_for_session, rag_config_from_runtime

        chat_session = self._get_chat_session(session_id)
        if retriever_model:
            chat_session.retriever_model = retriever_model

        runtime_cfg = self._runtime_cfg or RuntimeConfig(mode="integrated")
        rag_cfg = rag_config_from_runtime(runtime_cfg)
        if top_k is not None:
            rag_cfg.top_k = top_k
        if retrieval_mode in ("chunk", "document"):
            rag_cfg.retrieval_mode = retrieval_mode

        llm = self._resolve_llm_provider(rag_cfg, use_mock_llm=use_mock_llm)
        model = chat_session.retriever_model
        service = build_rag_service_for_session(
            self._session,
            rag_config=rag_cfg,
            llm_provider=llm,
            retriever_model=model,
        )

        chat_session.add_user_message(message)
        results = service.retrieve(message, top_k=rag_cfg.top_k)
        history = chat_session.recent_messages(rag_cfg.max_history_messages)

        def token_generator():
            from rag.context_builder import build_sources

            tokens: list[str] = []
            for token in service.stream_generate(
                message,
                ranked_results=results,
                history=history[:-1],
            ):
                tokens.append(token)
                yield token
            answer = "".join(tokens).strip()
            sources = build_sources(results, self._session.doc_map)
            chat_session.add_assistant_message(answer, sources=sources)

        return token_generator()

    def _get_chat_session(self, session_id: str):
        if not hasattr(self, "_chat_sessions"):
            self._chat_sessions = {}
        session = self._chat_sessions.get(session_id)
        if session is None:
            from rag.models import ChatSession

            session = ChatSession(session_id=session_id)
            self._chat_sessions[session_id] = session
        return session


def _run_stub_search(
    engine: Any,
    model_name: str,
    original_query: str,
    request: SearchRequest,
) -> tuple[list[SearchResult], dict[str, Any]]:
    """Demo stub path — uses ``StubRetriever`` only, not the runtime corpus builder."""
    from ranking.ranking_service import RankingService
    from ranking.score_ranker import ScoreRanker
    from utils.schemas import Query

    from runtime.interactive_search import refinement_config_for_search
    from query_refinement.query_refiner import create_query_refiner

    refinement_cfg = refinement_config_for_search(
        request.search_mode,
        request.refinement,
    )
    refiner = create_query_refiner(refinement_cfg)
    search_query = original_query
    refinement_payload = None

    if request.search_mode == "enhanced":
        refined = refiner.refine(Query(query_id="web_query", text=original_query))
        search_query = refined.query.text
        refinement_payload = {
            "original": refined.original.text,
            "refined": refined.query.text,
            "changed": refined.changed,
            "steps": [
                {"name": step.name, "before": step.before, "after": step.after}
                for step in refined.steps
                if step.before != step.after
            ],
        }

    raw_results = engine.search(search_query, model=model_name, top_k=request.top_k)
    ranked = RankingService(ranker=ScoreRanker()).rank(raw_results)
    meta = {
        "query": original_query,
        "search_query": search_query,
        "refinement": refinement_payload,
        "search_mode": request.search_mode,
        "enable_prf": False,
        "runtime_settings": None,
    }
    return ranked, meta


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


def _resolve_stub_document(doc_id: str, stub_map: dict[str, Document]) -> Document | None:
    return stub_map.get(doc_id)


def _presentation_from_enriched(
    enriched: dict[str, Any],
    query_text: str,
    display_model: str | None = None,
) -> dict[str, Any]:
    """Map runtime-enriched search rows to UI presentation fields."""
    full_text = str(enriched.get("full_text", ""))
    doc_id = str(enriched.get("doc_id", ""))
    title = str(
        enriched.get("title")
        or display_title(title=None, text=full_text or None, doc_id=doc_id)
    )
    doc_label = str(enriched.get("doc_label") or display_doc_number(doc_id))
    doc_number = enriched.get("doc_number", passage_number(doc_id))
    model_name = display_model or str(enriched.get("model", ""))
    score = float(enriched.get("score", 0.0))
    snippet = _build_snippet(full_text, query_text)
    score_pct = _score_to_percentage(score, model_name)
    relevance = _relevance_level(score_pct)
    return {
        "rank": enriched.get("rank"),
        "doc_id": doc_id,
        "doc_number": doc_number,
        "doc_label": doc_label,
        "score": score,
        "score_percentage": score_pct,
        "relevance_level": relevance,
        "model": model_name,
        "title": title,
        "snippet": snippet,
        "snippet_plain": _strip_html(snippet),
        "full_text": full_text,
        "text_resolved": enriched.get("text_resolved", bool(full_text)),
        "resolution_source": enriched.get("resolution_source"),
    }


def _serialize_result(
    result: SearchResult,
    resolve_document: Any,
    query_text: str,
    display_model: str | None = None,
) -> dict[str, Any]:
    doc = resolve_document(result.doc_id)
    full_text = doc.text if doc else ""
    title = display_title(
        title=doc.title if doc else None,
        text=full_text or None,
        doc_id=result.doc_id,
    )
    doc_label = display_doc_number(result.doc_id)
    doc_number = passage_number(result.doc_id)
    snippet = _build_snippet(full_text, query_text)
    score_pct = _score_to_percentage(result.score, result.model)
    relevance = _relevance_level(score_pct)

    return {
        "rank": result.rank,
        "doc_id": result.doc_id,
        "doc_number": doc_number,
        "doc_label": doc_label,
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


ir_service = IRWebService()
