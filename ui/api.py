"""FastAPI backend for the IR System web dashboard.

Launch
------
    uvicorn ui.api:app --reload --port 8000

Or::

    python -m ui
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
from dataset.loader import DatasetLoadError
from ui.evaluation_dashboard import build_dashboard_payload, load_all_evaluation_results
from ui.services import (
    AVAILABLE_DATASETS,
    MODEL_CATALOG,
    IndexRequest,
    IRWebService,
    RefinementOptions,
    SearchRequest,
    ir_service,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Information Retrieval System",
    description="University-level academic search engine API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RefinementOptionsPayload(BaseModel):
    spell_correction: bool = True
    enable_wordnet: bool = True
    enable_embedding: bool = True
    enable_prf: bool = True


class IndexPayload(BaseModel):
    dataset: str = config.DATASET_NAME
    model: str = "tfidf"
    doc_limit: int = Field(default=config.FULL_DOC_COUNT, ge=100, le=config.FULL_DOC_COUNT)
    bm25_k1: float = Field(default=1.5, ge=0.5, le=3.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    hybrid_mode: Literal["parallel", "serial"] = "parallel"
    fusion_strategy: Literal["rrf", "weighted"] = "rrf"
    hybrid_candidate_factor: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1, le=200)


class SearchPayload(BaseModel):
    query: str
    top_k: int = Field(default=10, ge=1, le=50)
    search_mode: Literal["basic", "enhanced"] = "basic"
    refinement: RefinementOptionsPayload = Field(default_factory=RefinementOptionsPayload)


class RefinePayload(BaseModel):
    query: str
    search_mode: Literal["basic", "enhanced"] = "enhanced"
    refinement: RefinementOptionsPayload = Field(default_factory=RefinementOptionsPayload)


class RAGSessionPayload(BaseModel):
    retriever_model: str = "tfidf"


class RAGChatPayload(BaseModel):
    session_id: str
    message: str
    retriever_model: str | None = None
    use_mock_llm: bool = False
    search_mode: Literal["basic", "enhanced"] = "basic"
    retrieval_mode: Literal["chunk", "document"] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    stream: bool = False
    refinement: RefinementOptionsPayload = Field(default_factory=RefinementOptionsPayload)


class RAGIndexPayload(BaseModel):
    force_rebuild: bool = False


def _refinement_from_payload(payload: RefinementOptionsPayload) -> RefinementOptions:
    return RefinementOptions(
        spell_correction=payload.spell_correction,
        enable_wordnet=payload.enable_wordnet,
        enable_embedding=payload.enable_embedding,
        enable_prf=payload.enable_prf,
    )


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/rag")
@app.get("/chat")
async def rag_chat_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "chat.html")


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    from query_refinement.spell_corrector import EnglishLexicon, warm_spell_lexicon
    from retrieval.hybrid_retriever import HybridConfig, HybridRetriever

    warm_spell_lexicon()
    hybrid_defaults = HybridConfig()
    return {
        "datasets": list(AVAILABLE_DATASETS.values()),
        "models": list(MODEL_CATALOG.values()),
        "default_top_k": 10,
        "full_doc_count": config.FULL_DOC_COUNT,
        "full_query_count": config.FULL_QUERY_LIMIT,
        "spell_lexicon_ready": EnglishLexicon.is_ready(),
        "bm25_defaults": {"k1": 1.5, "b": 0.75},
        "prf_supported_models": list(config.QUERY_REFINEMENT.get("prf_enabled_models", ("tfidf", "bm25"))),
        "rag": {
            "enabled": config.ENABLE_RAG,
            "provider": config.RAG_PROVIDER,
            "model": config.RAG_MODEL,
            "top_k": config.RAG_TOP_K,
            "chat_url": "/rag",
        },
        "hybrid_options": {
            "modes": list(HybridRetriever.SUPPORTED_MODES),
            "fusion_strategies": list(HybridRetriever.SUPPORTED_FUSION_STRATEGIES),
            "defaults": {
                "mode": HybridRetriever.DEFAULT_MODE,
                "fusion_strategy": HybridRetriever.DEFAULT_FUSION_STRATEGY,
                "candidate_factor": hybrid_defaults.candidate_factor,
                "rrf_k": hybrid_defaults.rrf_k,
            },
        },
    }


@app.get("/api/docs/hybrid")
async def hybrid_docs() -> dict[str, str]:
    doc_path = Path(__file__).resolve().parent.parent / "retrieval" / "HYBRID_RETRIEVAL.md"
    return {"markdown": doc_path.read_text(encoding="utf-8")}


@app.get("/api/datasets/{dataset_id:path}/stats")
async def dataset_stats(
    dataset_id: str,
    doc_limit: int = config.FULL_DOC_COUNT,
) -> dict[str, Any]:
    return ir_service.get_dataset_stats(dataset_id, doc_limit=doc_limit)


@app.get("/api/status")
async def status() -> dict[str, Any]:
    return ir_service.get_status()


def _friendly_build_error(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError):
        mod = exc.name or str(exc)
        install_hints = {
            "sentence_transformers": "pip install --user sentence-transformers",
            "rank_bm25": "pip install --user rank-bm25",
            "ir_datasets": "pip install --user ir_datasets",
        }
        for key, cmd in install_hints.items():
            if key in mod:
                return f"Missing Python package: {mod}. Install it with: {cmd}"
    return str(exc)


@app.post("/api/index")
async def build_index(payload: IndexPayload) -> dict[str, Any]:
    try:
        state = ir_service.build_index(
            IndexRequest(
                dataset=payload.dataset,
                model=payload.model,
                doc_limit=payload.doc_limit,
                bm25_k1=payload.bm25_k1,
                bm25_b=payload.bm25_b,
                hybrid_mode=payload.hybrid_mode,
                fusion_strategy=payload.fusion_strategy,
                hybrid_candidate_factor=payload.hybrid_candidate_factor,
                rrf_k=payload.rrf_k,
            )
        )
    except DatasetLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=400, detail=_friendly_build_error(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=_friendly_build_error(exc)) from exc

    return {
        "message": "Index built successfully",
        "dataset": state.dataset,
        "model": state.model,
        "doc_count": state.doc_count,
        "query_count": state.query_count,
        "preprocessing_profile": state.preprocessing_profile,
        "use_stub": state.use_stub,
        "hybrid_mode": state.hybrid_mode,
        "fusion_strategy": state.fusion_strategy,
        "hybrid_candidate_factor": state.hybrid_candidate_factor,
        "rrf_k": state.rrf_k,
    }


@app.post("/api/refine")
async def refine_query(payload: RefinePayload) -> dict[str, Any]:
    return ir_service.preview_refinement(
        query=payload.query,
        search_mode=payload.search_mode,
        options=_refinement_from_payload(payload.refinement),
    )


@app.get("/api/evaluation/dashboard")
async def evaluation_dashboard() -> dict[str, Any]:
    """Read-only evaluation analysis dashboard (saved artifacts only)."""
    try:
        return build_dashboard_payload()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/evaluation/results")
async def evaluation_results() -> dict[str, Any]:
    """Normalized evaluation rows as JSON records."""
    try:
        frame = load_all_evaluation_results()
        return {
            "count": int(len(frame)),
            "rows": frame.to_dict(orient="records"),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search")
async def search(payload: SearchPayload) -> dict[str, Any]:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query text is required.")

    try:
        return ir_service.search(
            SearchRequest(
                query=payload.query,
                top_k=payload.top_k,
                search_mode=payload.search_mode,
                refinement=_refinement_from_payload(payload.refinement),
            )
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/rag/config")
async def rag_config() -> dict[str, Any]:
    return ir_service.get_rag_config()


@app.post("/api/rag/index")
async def build_rag_index(payload: RAGIndexPayload) -> dict[str, Any]:
    try:
        return ir_service.build_rag_chunk_index(force_rebuild=payload.force_rebuild)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/rag/sessions")
async def create_rag_session(payload: RAGSessionPayload) -> dict[str, Any]:
    return ir_service.create_chat_session(retriever_model=payload.retriever_model)


@app.get("/api/rag/sessions/{session_id}")
async def get_rag_session(session_id: str) -> dict[str, Any]:
    try:
        return ir_service.get_chat_session(session_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/rag/sessions/{session_id}")
async def clear_rag_session(session_id: str) -> dict[str, Any]:
    return ir_service.clear_chat_session(session_id)


@app.post("/api/rag/chat")
async def rag_chat(payload: RAGChatPayload) -> dict[str, Any]:
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message text is required.")
    try:
        return ir_service.rag_chat(
            session_id=payload.session_id,
            message=payload.message,
            retriever_model=payload.retriever_model,
            use_mock_llm=payload.use_mock_llm,
            search_mode=payload.search_mode,
            refinement=_refinement_from_payload(payload.refinement),
            top_k=payload.top_k,
            retrieval_mode=payload.retrieval_mode,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/rag/chat/stream")
async def rag_chat_stream(payload: RAGChatPayload):
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Message text is required.")
    try:
        generator = ir_service.rag_chat_stream(
            session_id=payload.session_id,
            message=payload.message,
            retriever_model=payload.retriever_model,
            use_mock_llm=payload.use_mock_llm,
            top_k=payload.top_k,
            retrieval_mode=payload.retrieval_mode,
        )
        return StreamingResponse(generator, media_type="text/plain; charset=utf-8")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
