"""FastAPI wrapper for the Vietnamese legal RAG service."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from src.api_schemas import HealthResponse, QueryRequest, QueryResponse
from src.rag_service import LegalRAGService


logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("legal_rag.api")
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.getenv("API_CONFIG_PATH", "configs/config.yaml"))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = PROJECT_ROOT / CONFIG_PATH
try:
    REQUEST_TIMEOUT_SECONDS = max(1.0, float(os.getenv("API_REQUEST_TIMEOUT_SECONDS", "180")))
except ValueError:
    REQUEST_TIMEOUT_SECONDS = 180.0


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the service once per process and release it during shutdown."""
    application.state.service = None
    application.state.load_error = None
    application.state.model_load_count = 0
    application.state.loaded_at = ""
    application.state.service_lock = threading.Lock()

    try:
        service = await run_in_threadpool(LegalRAGService.from_config, CONFIG_PATH)
    except Exception as exc:  # Keep health available when model/VRAM initialization fails.
        application.state.load_error = str(exc)
        logger.exception("Could not initialize LegalRAGService")
    else:
        application.state.service = service
        application.state.model_load_count = 1
        application.state.loaded_at = datetime.now(timezone.utc).isoformat()
        logger.info("LegalRAGService loaded from %s", CONFIG_PATH)

    try:
        yield
    finally:
        service = application.state.service
        if service is not None:
            try:
                await run_in_threadpool(service.unload)
            except Exception:
                logger.exception("Error while unloading LegalRAGService")
            application.state.service = None


app = FastAPI(
    title="Vietnamese Legal RAG API",
    version="1.0.0",
    description="Hybrid BM25S/FAISS legal retrieval with reranking and cited answers.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "templates" / "index.html", media_type="text/html")


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Use 400 for malformed JSON and 422 for valid JSON that violates the schema."""
    del request
    errors = exc.errors()
    if any(error.get("type") == "json_invalid" for error in errors):
        return JSONResponse(status_code=400, content={"detail": "Malformed JSON request body"})
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    service_loaded = app.state.service is not None
    if not service_loaded:
        raise HTTPException(status_code=503, detail="RAG service is unavailable")
    return HealthResponse(
        status="ok",
        service_loaded=True,
        model_load_count=app.state.model_load_count,
        loaded_at=app.state.loaded_at,
    )


def _response_from_service(raw: dict[str, Any]) -> QueryResponse:
    trace = raw.get("trace") or {}
    warnings: list[str] = []
    missing = raw.get("missing_citations") or []
    unused = raw.get("unused_citations") or []
    if missing:
        warnings.append("missing_citations: " + ", ".join(str(item) for item in missing))
    if unused:
        warnings.append("unused_citations: " + ", ".join(str(item) for item in unused))

    return QueryResponse(
        answer=raw["answer"],
        citations=raw.get("citations", {}),
        query_info=raw.get("query_info", {}),
        warnings=warnings,
        latency_ms=float(trace.get("total_ms", 0.0)),
    )


def _run_query(payload: QueryRequest) -> QueryResponse:
    service = app.state.service
    if service is None:
        raise RuntimeError("RAG service is unavailable")
    # The shared model is loaded once and only one GPU generation runs at a time.
    with app.state.service_lock:
        raw = service.answer(payload.query, top_k=payload.top_k, mode=payload.mode)
    return _response_from_service(raw)


def _sse_event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_query(payload: QueryRequest) -> AsyncIterator[str]:
    yield _sse_event("retrieval", {"status": "started"})
    try:
        response = await asyncio.wait_for(
            run_in_threadpool(_run_query, payload), timeout=REQUEST_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        yield _sse_event(
            "error", {"status": 504, "detail": "RAG request timed out; see server logs"}
        )
        return
    except Exception:
        logger.exception("Streaming RAG request failed")
        yield _sse_event(
            "error", {"status": 500, "detail": "RAG inference failed; see server logs"}
        )
        return

    yield _sse_event("answer", response.model_dump(mode="json"))
    yield _sse_event("done", {"status": "completed", "latency_ms": response.latency_ms})


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> QueryResponse | StreamingResponse:
    if app.state.service is None:
        raise HTTPException(status_code=503, detail="RAG service is unavailable")

    if payload.stream:
        return StreamingResponse(
            _stream_query(payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        response = await asyncio.wait_for(
            run_in_threadpool(_run_query, payload), timeout=REQUEST_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"RAG request exceeded {REQUEST_TIMEOUT_SECONDS:g} seconds",
        ) from exc
    except Exception as exc:
        logger.exception("RAG inference failed")
        raise HTTPException(
            status_code=500,
            detail="RAG inference failed (check server logs for model or VRAM errors)",
        ) from exc

    # The service trace excludes HTTP overhead; use it as the API's stable latency contract.
    return response

