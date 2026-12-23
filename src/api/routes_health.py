"""Health, readiness, and corpus metadata endpoints."""

import httpx
from fastapi import APIRouter, Depends, Request, Response, status
from starlette.concurrency import run_in_threadpool

from api import __version__
from api.config import Settings
from api.dependencies import (
    get_ollama_probe,
    get_optional_rag_state,
    get_rag_state,
    get_settings_dep,
)
from api.ollama import OllamaProbe
from api.schemas import (
    CourseCount,
    CoursesResponse,
    ErrorResponse,
    HealthResponse,
    IndexStatus,
    LivenessResponse,
    OllamaStatus,
)
from api.state import RagState

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health/live", response_model=LivenessResponse, summary="Liveness probe")
async def liveness() -> LivenessResponse:
    """Process is up; never touches the index or Ollama (cheap for load balancers)."""
    return LivenessResponse()


async def _index_status(request: Request, state: RagState | None) -> IndexStatus:
    if state is None:
        detail = getattr(request.app.state, "rag_error",
                         None) or "Index is not loaded"
        return IndexStatus(status="unavailable", detail=detail)
    try:
        points = await run_in_threadpool(state.point_count)
    except Exception as error:  # Qdrant closed/corrupted at runtime
        return IndexStatus(status="unavailable", storage_mode=state.storage_mode, detail=f"{type(error).__name__}: {error}")
    expected = state.checkpoint.get("processed")
    return IndexStatus(status="ok" if points == expected else "degraded", storage_mode=state.storage_mode,
                       points=points, expected_points=expected, startup_seconds=state.startup_seconds,
                       detail=None if points == expected else "Point count differs from the index checkpoint")


async def _ollama_status(settings: Settings, probe: OllamaProbe) -> OllamaStatus:
    required = sorted({settings.default_model, settings.verifier_model})
    try:
        installed = await probe.installed_models()
    except (httpx.HTTPError, ValueError) as error:
        return OllamaStatus(status="unavailable", base_url=settings.ollama_base_url, required_models=required,
                            missing_models=required, detail=f"Cannot reach Ollama: {type(error).__name__}")
    missing = [model for model in required if model not in installed]
    return OllamaStatus(status="degraded" if missing else "ok", base_url=settings.ollama_base_url,
                        installed_models=installed, required_models=required, missing_models=missing,
                        detail=f"Missing models: {', '.join(missing)}" if missing else None)


@router.get("/health", response_model=HealthResponse, summary="Readiness and dependency health",
            responses={503: {"model": HealthResponse, "description": "Index unavailable"}})
async def health(request: Request, response: Response,
                 settings: Settings = Depends(get_settings_dep),
                 probe: OllamaProbe = Depends(get_ollama_probe),
                 state: RagState | None = Depends(get_optional_rag_state)) -> HealthResponse:
    """`ok` when index and Ollama are ready; `degraded` (200) when only Ollama is missing,
    since retrieval and dashboards still work; `unavailable` (503) when the index is not loaded."""
    index = await _index_status(request, state)
    ollama = await _ollama_status(settings, probe)
    if index.status == "unavailable":
        overall = "unavailable"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    elif index.status == "ok" and ollama.status == "ok":
        overall = "ok"
    else:
        overall = "degraded"
    return HealthResponse(status=overall, version=__version__, index=index, ollama=ollama)


@router.get("/courses", response_model=CoursesResponse, summary="Indexed courses and chunk counts",
            responses={503: {"model": ErrorResponse}})
async def courses(state: RagState = Depends(get_rag_state)) -> CoursesResponse:
    counts = await run_in_threadpool(state.course_counts)
    items = [CourseCount(course=course, chunks=chunks)
             for course, chunks in counts.items()]
    return CoursesResponse(total_courses=len(items), total_chunks=sum(counts.values()), courses=items)
