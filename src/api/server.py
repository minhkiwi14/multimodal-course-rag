"""FastAPI application factory and ASGI entry point.

Run locally (loopback only, single worker because local Qdrant is single-process):

    python -m api.server
    # or: uvicorn --factory api.server:create_app --host 127.0.0.1 --port 8000
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api import __version__
from api.config import Settings, get_settings
from api.jobs import IngestionJobManager
from api.ollama import OllamaProbe
from api.routes_chat import router as chat_router
from api.routes_dashboard import router as dashboard_router
from api.routes_health import router as health_router
from api.routes_ingest import router as ingest_router
from api.routes_sources import router as sources_router
from api.state import RagState, create_rag_state

logger = logging.getLogger("api")

StateFactory = Callable[[Settings], RagState]


def create_app(settings: Settings | None = None, state_factory: StateFactory | None = None,
               ollama_probe: OllamaProbe | None = None) -> FastAPI:
    """Build the app; collaborators are injectable so tests never load the real index."""
    settings = settings or get_settings()
    state_factory = state_factory or create_rag_state

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.rag, app.state.rag_error = None, None
        if settings.warmup_on_startup:
            try:
                # Loading ONNX + Qdrant blocks for seconds; keep the event loop free.
                app.state.rag = await asyncio.to_thread(state_factory, settings)
            except Exception as error:
                # Start anyway so /api/health can explain the failure instead of crash-looping.
                app.state.rag_error = f"{type(error).__name__}: {error}"
                logger.exception("Failed to initialise RAG state")
        else:
            app.state.rag_error = "Warm-up disabled (RAG_WARMUP_ON_STARTUP=false)"
        try:
            yield
        finally:
            app.state.job_manager.shutdown()
            if app.state.rag is not None:
                app.state.rag.close()

    app = FastAPI(title="Course Materials RAG API", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.settings = settings
    app.state.ollama_probe = ollama_probe or OllamaProbe(
        settings.ollama_base_url, settings.ollama_timeout_seconds)
    app.state.job_manager = IngestionJobManager()

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Request-ID", "X-Process-Time-Ms"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Attach a correlation ID and server timing to every response for tracing/debugging."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info("%s %s -> %d (%.1f ms) [%s]", request.method, request.url.path,
                    response.status_code, elapsed_ms, request_id)
        return response

    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(chat_router)
    app.include_router(dashboard_router)
    app.include_router(sources_router)
    return app


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # workers=1 on purpose: local on-disk Qdrant cannot be opened by multiple processes.
    uvicorn.run(create_app(settings), host=settings.host,
                port=settings.port, workers=1)


if __name__ == "__main__":
    main()
