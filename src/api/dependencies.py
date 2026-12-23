"""FastAPI dependency providers (injected per request, overridable in tests)."""

from fastapi import HTTPException, Request, status

from api.config import Settings
from api.jobs import IngestionJobManager
from api.ollama import OllamaProbe
from api.state import RagState


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_ollama_probe(request: Request) -> OllamaProbe:
    return request.app.state.ollama_probe


def get_job_manager(request: Request) -> IngestionJobManager:
    return request.app.state.job_manager


def get_optional_rag_state(request: Request) -> RagState | None:
    return getattr(request.app.state, "rag", None)


def get_rag_state(request: Request) -> RagState:
    """Require the warm index; respond 503 (not 500) while it is unavailable."""
    state = get_optional_rag_state(request)
    if state is None:
        reason = getattr(request.app.state, "rag_error",
                         None) or "Index is not loaded"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=reason)
    return state
