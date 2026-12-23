"""Streaming (SSE) and JSON question-answering endpoints backed by the warm RAG state."""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from api.config import Settings
from api.dependencies import get_rag_state, get_settings_dep
from api.routes_sources import build_asset_url
from api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    RetrieveRequest,
    RetrieveResponse,
    RoutingInfo,
    SourceItem,
    TopCourseCandidate,
)
from api.state import RagState
from ask_materials import (
    answer_cache_key,
    answer_from_sources,
    load_cached_answer,
    save_cached_answer,
    source_label,
)
from guardrails import (
    GuardrailAuditLog,
    check_input_guardrails,
    check_retrieval_guardrails,
    clean_pdf_glyphs,
)
from mcp_web_search import WebSearchError, search_web_via_mcp
from observability import TraceSession
from retrieval_strategy import search

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])

EventEmitter = Callable[[str, dict[str, Any]], None]


class _CallbackProgress:
    """Progress sink compatible with ask_materials/citation_verifier that emits status events."""

    def __init__(self, emit: EventEmitter | None = None) -> None:
        self._emit = emit

    def update(self, message: str) -> None:
        if self._emit is not None:
            self._emit("status", {"message": message})


def _serialize_source(source: dict[str, Any]) -> SourceItem:
    raw_asset_type = str(source.get("asset_type") or "text").lower()
    asset_type = raw_asset_type if raw_asset_type in (
        "text", "table", "image") else "text"
    raw_source_type = str(source.get("source_type") or "course").lower()
    source_type = raw_source_type if raw_source_type in (
        "course", "web") else "course"
    asset_path = source.get("asset_path")
    caption = source.get("caption")
    url = source.get("url")
    title = source.get("title")
    return SourceItem(
        number=int(source.get("number", 0)),
        course=str(source.get("course") or ""),
        relative_path=str(source.get("relative_path") or ""),
        unit_type=source.get("unit_type"),
        unit_number=source.get("unit_number"),
        score=round(float(source.get("score") or 0.0), 4),
        rerank_score=round(float(source["rerank_score"]), 4) if source.get("rerank_score") is not None else None,
        label=source_label(source),
        text=clean_pdf_glyphs(str(source.get("text") or "")),
        asset_type=asset_type,  # type: ignore[arg-type]
        source_type=source_type,  # type: ignore[arg-type]
        caption=str(caption).strip() if caption else None,
        asset_path=str(asset_path) if asset_path else None,
        asset_url=build_asset_url(str(asset_path)) if asset_path else None,
        url=str(url) if url else None,
        title=str(title) if title else None,
    )


def _serialize_routing(route_info: dict[str, Any]) -> RoutingInfo:
    top_courses = [
        TopCourseCandidate(course=str(c["course"]), share=float(
            c["share"]), hits=int(c["hits"]))
        for c in route_info.get("top_courses", [])
    ]
    return RoutingInfo(
        route_mode=str(route_info.get("route_mode", "unfiltered")),
        requested_course=route_info.get("requested_course"),
        routed_course=route_info.get("routed_course"),
        confidence=route_info.get("confidence"),
        margin=route_info.get("margin"),
        top_courses=top_courses,
    )


def _summarize_stage_timings(spans: list[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for span in spans:
        name = str(span.get("name", ""))
        dur = span.get("duration_ms")
        if name and isinstance(dur, (int, float)):
            totals[name] = round(totals.get(name, 0.0) + float(dur), 2)
    return totals


def _dedupe_warnings(groups: list[list[str]]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for group in groups:
        for item in group:
            if item and item not in seen:
                seen.add(item)
                merged.append(item)
    return merged


def _fetch_web_sources(
    question: str,
    *,
    max_results: int,
    settings: Settings,
    notify: Callable[[str, dict[str, Any]], None],
    audit: GuardrailAuditLog,
    status_message: str,
    audit_rule: str,
    audit_reason: str,
    web_warnings: list[str],
) -> list[dict[str, Any]]:
    notify("status", {"message": status_message})
    try:
        web_sources = search_web_via_mcp(
            question,
            max_results=max_results,
            server_url=settings.web_search_mcp_url,
            timeout_seconds=settings.web_search_timeout_seconds,
        )
    except WebSearchError as web_err:
        logger.warning("MCP web search fallback failed (%s): %s", audit_rule, web_err)
        web_warnings.append(f"MCP Web Search unavailable: {web_err}")
        return []

    if web_sources:
        audit.record(
            "retrieval",
            audit_rule,
            "fallback",
            audit_reason,
            hits=len(web_sources),
        )
    return web_sources


def _execute_ask(
    req: AskRequest,
    settings: Settings,
    state: RagState,
    emit: EventEmitter | None = None,
) -> AskResponse:
    """Run the full online RAG pipeline synchronously, optionally pushing live events via ``emit``."""
    started = time.perf_counter()
    notify = emit or (lambda _event, _payload: None)
    model_name = req.model or settings.default_model
    verifier_model = req.verifier_model or settings.verifier_model
    audit = GuardrailAuditLog(
        log_file=settings.guardrails_log_file, persist=True)
    progress = _CallbackProgress(emit)

    with TraceSession(enabled=req.trace, output_dir=settings.traces_dir) as tracing:
        # 1. Input guardrails (bounds, regex + Tier 1A semantic intent, academic integrity, off-topic, PII redaction)
        notify("status", {"message": "Checking input guardrails"})
        input_gate = check_input_guardrails(
            req.question, audit=audit, embedding=state.embedding)
        if not input_gate["allowed"]:
            notify("guardrail", {
                "allowed": False,
                "answer_kind": input_gate["answer_kind"],
                "warnings": input_gate["warnings"],
            })
            return AskResponse(
                answer=input_gate["answer"],
                answer_kind=input_gate["answer_kind"],
                warnings=input_gate["warnings"],
                routing=None,
                sources=[],
                verification_enabled=False,
                cache_hit=False,
                trace_id=tracing.trace_id if req.trace else None,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                stage_timings_ms=_summarize_stage_timings(tracing.spans),
            )
        if input_gate["warnings"]:
            notify("guardrail", {"allowed": True,
                   "warnings": input_gate["warnings"]})
        safe_question = input_gate["question"]

        # 2. Course-free routing + hybrid retrieval (hold read lock ONLY during Qdrant search)
        notify(
            "status", {"message": "Embedding question and searching course materials"})
        route_info: dict[str, Any] = {}
        from course_routing import extract_course_from_question, normalize_course_code
        effective_req_course = normalize_course_code(req.course) or (
            extract_course_from_question(safe_question) if req.auto_route else None
        )
        course_values = state.resolve_course_values(effective_req_course) if effective_req_course else None
        with state.lock.read():
            sources = search(
                state.client,
                state.embedding,
                safe_question,
                req.course,
                req.top_k,
                auto_route=req.auto_route,
                hybrid_rerank=True,
                route_info=route_info,
                reranker=state.reranker,
                course_values=course_values,
            )

        routing = _serialize_routing(route_info) if route_info else None
        if routing is not None:
            notify("routing", routing.model_dump())

        source_items = [_serialize_source(s) for s in sources]
        initial_course_source_items = list(source_items)
        notify("sources", {"sources": [s.model_dump() for s in source_items]})

        used_web_search = False
        web_warnings: list[str] = []

        # 2b. Optional MCP Web Search Fallback (only if explicitly enabled AND course retrieval failed/abstained)
        if req.allow_web_search:
            needs_web = not sources
            if not needs_web:
                pre_gate = check_retrieval_guardrails(
                    safe_question,
                    sources,
                    min_score=req.min_score,
                    exclude_solutions=req.exclude_solutions,
                    route_info=route_info or None,
                )
                needs_web = not pre_gate["allowed"]

            if needs_web:
                web_sources = _fetch_web_sources(
                    safe_question,
                    max_results=min(req.top_k, 5),
                    settings=settings,
                    notify=notify,
                    audit=audit,
                    status_message="No strong course match; searching the web via MCP (open-websearch)...",
                    audit_rule="mcp_web_search_fallback",
                    audit_reason="Local course retrieval had low relevance; fetched web sources via MCP.",
                    web_warnings=web_warnings,
                )
                if web_sources:
                    used_web_search = True
                    sources = web_sources
                    source_items = [_serialize_source(s) for s in sources]
                    notify("sources", {"sources": [
                           s.model_dump() for s in source_items]})
                    web_warnings.append(
                        "Answered via MCP Web Search (outside your course materials) — verify external sources."
                    )

        if not sources:
            return AskResponse(
                answer="No passages found for that question and course filter.",
                answer_kind="no_results",
                warnings=_dedupe_warnings(
                    [input_gate["warnings"], web_warnings]),
                routing=routing,
                sources=[],
                verification_enabled=False,
                cache_hit=False,
                used_web_search=False,
                trace_id=tracing.trace_id if req.trace else None,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                stage_timings_ms=_summarize_stage_timings(tracing.spans),
            )

        # 3. Optional verified-answer cache lookup (never cache external web search results)
        cache_key = (
            answer_cache_key(
                safe_question,
                req.course,
                req.top_k,
                model_name,
                verifier_model,
                sources,
                routed_course=route_info.get("routed_course"),
            )
            if (req.use_cache and not req.no_verify and not used_web_search)
            else None
        )
        cached = load_cached_answer(
            cache_key, cache_file=settings.answer_cache_file) if cache_key else None
        if cached is not None:
            notify(
                "status", {"message": "Loaded verified answer from local cache"})
            return AskResponse(
                answer=cached["answer"],
                answer_kind=cached.get("answer_kind", "generated"),
                warnings=_dedupe_warnings(
                    [input_gate["warnings"], cached.get("warnings", [])]),
                routing=routing,
                sources=source_items,
                verification_enabled=bool(
                    cached.get("verification_enabled", True)),
                cache_hit=True,
                used_web_search=False,
                trace_id=tracing.trace_id if req.trace else None,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                stage_timings_ms=_summarize_stage_timings(tracing.spans),
            )

        # 4. Streamed generation + output guardrails + 1x repair loop
        notify("status", {"message": f"Generating answer with {model_name}"})
        on_token = (lambda delta: notify(
            "token", {"delta": delta})) if emit is not None else None
        on_draft = (lambda draft: notify(
            "draft", {"draft": draft})) if emit is not None else None

        result = answer_from_sources(
            safe_question,
            sources,
            model_name,
            verifier_model,
            progress,
            no_verify=req.no_verify,
            stream_tokens=emit is not None,
            on_optimistic_draft=on_draft,
            min_score=0.0 if used_web_search else req.min_score,
            exclude_solutions=False if used_web_search else req.exclude_solutions,
            audit=audit,
            cross_check_nli=req.cross_check_nli,
            route_info=None if used_web_search else (route_info or None),
            on_token=on_token,
        )

        # 4b. Corrective RAG (CRAG) Fallback: if local retrieval passed similarity
        # gating (e.g., partial keyword overlap like "TCP"), but the citation verifier
        # withheld the answer because local slides could not substantiate the claims,
        # fall back to MCP Web Search once and re-verify against web sources.
        if (
            req.allow_web_search
            and not used_web_search
            and result.get("answer_kind") == "withheld"
        ):
            web_sources = _fetch_web_sources(
                safe_question,
                max_results=min(req.top_k, 5),
                settings=settings,
                notify=notify,
                audit=audit,
                status_message=(
                    "Course materials could not verify every claim; "
                    "falling back to MCP Web Search (open-websearch)..."
                ),
                audit_rule="mcp_web_search_crag_fallback",
                audit_reason=(
                    "Local course retrieval passed similarity gating, but citation "
                    "verification withheld the answer; fetched web sources via MCP."
                ),
                web_warnings=web_warnings,
            )
            if web_sources:
                used_web_search = True
                sources = web_sources
                source_items = [_serialize_source(s) for s in sources]
                notify("sources", {"sources": [
                       s.model_dump() for s in source_items]})
                web_warnings.append(
                    "Course materials lacked sufficient evidence; answered via MCP Web Search (CRAG fallback) — verify external sources."
                )
                if emit is not None:
                    notify("draft", {"draft": ""})
                notify("status", {
                       "message": f"Re-generating and verifying answer from web sources with {model_name}"})
                result = answer_from_sources(
                    safe_question,
                    sources,
                    model_name,
                    verifier_model,
                    progress,
                    no_verify=req.no_verify,
                    stream_tokens=emit is not None,
                    on_optimistic_draft=on_draft,
                    min_score=0.0,
                    exclude_solutions=False,
                    audit=audit,
                    cross_check_nli=req.cross_check_nli,
                    route_info=None,
                    on_token=on_token,
                )

        if cache_key and not req.no_verify and not used_web_search:
            save_cached_answer(cache_key, result,
                               cache_file=settings.answer_cache_file)

        warnings = _dedupe_warnings(
            [input_gate["warnings"], web_warnings, result.get("warnings", [])])
        return AskResponse(
            answer=result["answer"],
            answer_kind=result["answer_kind"],
            warnings=warnings,
            routing=routing,
            sources=source_items,
            course_sources=initial_course_source_items if used_web_search else [],
            verification_enabled=bool(result.get(
                "verification_enabled", not req.no_verify)),
            cache_hit=False,
            used_web_search=used_web_search,
            trace_id=tracing.trace_id if req.trace else None,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            stage_timings_ms=_summarize_stage_timings(tracing.spans),
        )


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _execute_retrieve(
    req: RetrieveRequest,
    settings: Settings,
    state: RagState,
) -> RetrieveResponse:
    started = time.perf_counter()
    audit = GuardrailAuditLog(
        log_file=settings.guardrails_log_file, persist=True)
    input_gate = check_input_guardrails(
        req.query, audit=audit, embedding=state.embedding)
    if not input_gate["allowed"]:
        return RetrieveResponse(
            allowed=False,
            answer_kind=input_gate["answer_kind"],
            warnings=list(input_gate["warnings"]),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    safe_q = input_gate["question"]
    route_info: dict[str, Any] = {}
    from course_routing import extract_course_from_question, normalize_course_code
    effective_req_course = normalize_course_code(req.course) or (
        extract_course_from_question(safe_q) if req.auto_route else None
    )
    course_values = state.resolve_course_values(effective_req_course) if effective_req_course else None
    with state.lock.read():
        hits = search(
            state.client,
            state.embedding,
            safe_q,
            req.course,
            req.top_k,
            auto_route=req.auto_route if req.course is None else False,
            hybrid_rerank=True,
            route_info=route_info,
            reranker=state.reranker,
            course_values=course_values,
        )
    gate = check_retrieval_guardrails(
        safe_q,
        hits,
        min_score=req.min_score,
        exclude_solutions=req.exclude_solutions,
        audit=audit,
        route_info=route_info,
    )
    filtered_hits = gate.get("sources") if gate.get(
        "sources") is not None else hits
    return RetrieveResponse(
        allowed=bool(gate["allowed"]),
        answer_kind="retrieved_only" if gate["allowed"] else str(
            gate["answer_kind"]),
        warnings=_dedupe_warnings([input_gate["warnings"], gate["warnings"]]),
        routing=_serialize_routing(route_info),
        sources=[_serialize_source(s) for s in filtered_hits],
        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
    )


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve ranked course passages without invoking the LLM (used by MCP servers & tooling)",
    responses={503: {"model": ErrorResponse}},
)
async def retrieve_json(
    req: RetrieveRequest,
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
) -> RetrieveResponse:
    return await run_in_threadpool(_execute_retrieve, req, settings, state)


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a course question and receive a verified JSON response",
    responses={502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def ask_json(
    req: AskRequest,
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
) -> AskResponse:
    try:
        return await run_in_threadpool(_execute_ask, req, settings, state, None)
    except RuntimeError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error


@router.post(
    "/ask/stream",
    summary="Ask a course question with real-time Server-Sent Events (SSE) streaming",
    responses={503: {"model": ErrorResponse}},
)
async def ask_stream(
    req: AskRequest,
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    def emit(event: str, payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, payload))

    def worker() -> None:
        try:
            response = _execute_ask(req, settings, state, emit=emit)
            emit("final", response.model_dump())
        except Exception as error:
            logger.exception("Streaming /api/ask/stream failed")
            emit("error", {"detail": str(error),
                 "error_type": type(error).__name__})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    worker_future = loop.run_in_executor(None, worker)

    async def event_generator():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event, payload = item
                yield _format_sse(event, payload)
        finally:
            if not worker_future.done():
                # Allow worker to finish cleanly without raising unhandled future exceptions.
                worker_future.add_done_callback(
                    lambda fut: fut.exception() if not fut.cancelled() else None)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
