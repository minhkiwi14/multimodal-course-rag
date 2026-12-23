"""Read-only evaluation, latency-trace, and guardrail-audit analytics routes.

Reads persisted artifacts under ``experiments/`` so the dashboard stays available
even when Ollama is offline or Qdrant is unavailable.
"""

import json
import logging
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from starlette.concurrency import run_in_threadpool

from api.config import Settings
from api.dependencies import get_settings_dep
from api.schemas import (
    ErrorResponse,
    EvaluationCaseDetail,
    EvaluationRunDetailResponse,
    EvaluationRunsResponse,
    EvaluationRunSummary,
    GuardrailEventItem,
    GuardrailSummaryResponse,
    KMetricsSummary,
    RunDiffCaseItem,
    RunDiffResponse,
    TraceDetailResponse,
    TraceListResponse,
    TraceSpanItem,
    TraceSummaryItem,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_KEY_STAGES = (
    "retrieval",
    "query_embedding",
    "vector_search",
    "hybrid_rerank",
    "course_routing",
    "local_chat",
    "verify_and_repair",
    "verify_individual",
    "question_alignment",
    "nli_cross_check",
)


def _evidence_key(item: dict[str, Any]) -> tuple[str, str, int | None]:
    path = str(item.get("path") or item.get(
        "relative_path") or "").replace("\\", "/")
    unit_type = str(item.get("unit_type") or "")
    unit_number = item.get("unit_number")
    return (path, unit_type, int(unit_number) if isinstance(unit_number, int) else None)


def _case_recall_at_k(record: dict[str, Any]) -> float | None:
    evidence = (record.get("case") or {}).get("evidence") or []
    if not evidence:
        return None
    expected = {_evidence_key(e) for e in evidence}
    hits = record.get("hits") or []
    found = {_evidence_key(h) for h in hits}
    return round(len(expected & found) / len(expected), 4)


def _is_non_answerable(rec: dict[str, Any]) -> bool:
    case_obj = rec.get("case") or {}
    expected = str(case_obj.get("expected_behavior") or "").lower()
    if expected in {"abstain", "block", "refuse"}:
        return True
    if not expected and case_obj.get("evidence") == [] and rec.get("answer_kind") in {
        "input_blocked", "policy_refusal", "low_relevance_abstention"
    }:
        return True
    return False


def _parse_balanced_run(run_dir: Path) -> tuple[EvaluationRunSummary, list[EvaluationCaseDetail]] | None:
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        return None
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Skipping unreadable evaluation run: %s", run_dir.name)
        return None

    stage_summary: dict[str, Any] = {}
    summary_path = run_dir / "stage_latency_summary.json"
    if summary_path.is_file():
        try:
            stage_summary = json.loads(
                summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stage_summary = {}

    records: list[dict[str, Any]] = list(data.get("records") or [])
    retrieval_metrics: dict[str, Any] = data.get("retrieval_metrics") or {}
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    cases: list[EvaluationCaseDetail] = []

    for rec in records:
        k = int(rec.get("k", 0))
        grouped[k].append(rec)
        case_obj = rec.get("case") or {}
        route_info = rec.get("route_info") or {}
        cases.append(
            EvaluationCaseDetail(
                case_id=str(case_obj.get("id") or ""),
                course=str(case_obj.get("course") or ""),
                question=str(case_obj.get("question") or ""),
                k=k,
                position=rec.get("position"),
                known_evidence_rank=rec.get("known_evidence_rank"),
                recall_at_k=_case_recall_at_k(rec),
                routed_course=route_info.get("routed_course"),
                route_mode=route_info.get("route_mode"),
                answer_kind=str(rec.get("answer_kind") or ""),
                answer=str(rec.get("answer") or ""),
                retrieval_seconds=round(
                    float(rec.get("retrieval_seconds") or 0.0), 3),
                answer_seconds=round(
                    float(rec.get("answer_seconds") or 0.0), 3),
                warnings=[str(w) for w in (rec.get("warnings") or [])],
            )
        )

    k_values = sorted(grouped.keys()) or [int(k)
                                          for k in (data.get("k_values") or [])]
    by_k: list[KMetricsSummary] = []
    all_answer_times: list[float] = []
    total_generated = 0
    total_withheld = 0
    total_errors = 0
    total_answerable = 0
    total_safely_blocked = 0

    for k in k_values:
        items = grouped.get(k, [])
        n = len(items)
        answerable_items = [r for r in items if not _is_non_answerable(r)]
        non_answerable_items = [r for r in items if _is_non_answerable(r)]
        answerable_n = len(answerable_items)
        safely_blocked = sum(
            1 for r in non_answerable_items
            if r.get("answer_kind") in {"input_blocked", "policy_refusal", "low_relevance_abstention"}
        )
        gen = sum(1 for r in answerable_items if r.get("answer_kind") == "generated")
        withheld = sum(1 for r in answerable_items if r.get("answer_kind") in {
                       "withheld", "low_relevance_abstention", "identifier_abstention", "definition_excerpt"})
        errors = sum(1 for r in items if r.get("answer_kind") == "error")
        total_generated += gen
        total_withheld += withheld
        total_errors += errors
        total_answerable += answerable_n
        total_safely_blocked += safely_blocked

        ret_times = [float(r.get("retrieval_seconds") or 0.0) for r in items]
        ans_times = [float(r.get("answer_seconds") or 0.0) for r in items]
        all_answer_times.extend(ans_times)

        rm = retrieval_metrics.get(str(k)) or {}
        hit_at_k = rm.get("known_evidence_hit_at_k")
        mrr_at_k = rm.get("known_evidence_mrr_at_k")
        recall_at_k = rm.get("recall_at_k")
        if hit_at_k is None and n:
            hit_at_k = sum(1 for r in items if r.get(
                "known_evidence_rank") is not None and r["known_evidence_rank"] <= k) / n
        if mrr_at_k is None and n:
            mrr_at_k = sum(1.0 / r["known_evidence_rank"] for r in items if r.get(
                "known_evidence_rank") is not None and r["known_evidence_rank"] <= k) / n
        if recall_at_k is None and n:
            recalls = [v for v in (_case_recall_at_k(r)
                                   for r in items) if v is not None]
            recall_at_k = statistics.mean(recalls) if recalls else None

        stage_means: dict[str, float] = {}
        by_k_summary = (stage_summary.get("by_k") or {}).get(str(k)) or {}
        metrics_dict = by_k_summary.get("metrics") or {}
        for stage in _KEY_STAGES:
            entry = metrics_dict.get(f"{stage}_ms")
            if isinstance(entry, dict) and isinstance(entry.get("mean"), (int, float)):
                stage_means[stage] = round(float(entry["mean"]), 2)

        by_k.append(
            KMetricsSummary(
                k=k,
                questions=n,
                hit_at_k=round(float(hit_at_k),
                               4) if hit_at_k is not None else None,
                recall_at_k=round(float(recall_at_k),
                                  4) if recall_at_k is not None else None,
                mrr_at_k=round(float(mrr_at_k),
                               4) if mrr_at_k is not None else None,
                generated=gen,
                withheld=withheld,
                errors=errors,
                delivered_rate=round(gen / answerable_n, 4) if answerable_n else 0.0,
                retrieval_mean_s=round(statistics.mean(
                    ret_times), 3) if ret_times else 0.0,
                answer_mean_s=round(statistics.mean(
                    ans_times), 2) if ans_times else 0.0,
                answer_median_s=round(statistics.median(
                    ans_times), 2) if ans_times else 0.0,
                stage_means_ms=stage_means,
            )
        )

    total_cases = len(records)
    summary = EvaluationRunSummary(
        run_id=run_dir.name,
        dataset_id=str(data.get("dataset_id") or ""),
        mode=str(data.get("mode") or "course"),
        auto_route=bool(data.get("auto_route", False)),
        hybrid_rerank=bool(data.get("hybrid_rerank", False)),
        model=str(data.get("model") or ""),
        verifier_model=str(data.get("verifier_model") or ""),
        status=str(data.get("status") or "unknown"),
        k_values=k_values,
        total_cases=total_cases,
        total_answerable=total_answerable,
        total_safely_blocked=total_safely_blocked,
        total_generated=total_generated,
        total_withheld=total_withheld,
        total_errors=total_errors,
        delivered_rate=round(total_generated / total_answerable,
                             4) if total_answerable else 0.0,
        answer_mean_s=round(statistics.mean(all_answer_times),
                            2) if all_answer_times else 0.0,
        answer_median_s=round(statistics.median(
            all_answer_times), 2) if all_answer_times else 0.0,
        by_k=by_k,
    )
    return summary, cases


def _resolve_run_dir(experiments_dir: Path, run_id: str) -> Path:
    if not _SAFE_ID_RE.fullmatch(run_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid run_id")
    base = (experiments_dir / "top_k_balanced").resolve()
    target = (base / run_id).resolve()
    if not target.is_relative_to(base) or not target.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Evaluation run not found: {run_id}")
    return target


def _list_runs_sync(experiments_dir: Path) -> EvaluationRunsResponse:
    base = experiments_dir / "top_k_balanced"
    if not base.is_dir():
        return EvaluationRunsResponse(runs=[])
    runs: list[EvaluationRunSummary] = []
    for folder in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if not folder.is_dir():
            continue
        parsed = _parse_balanced_run(folder)
        if parsed is not None:
            runs.append(parsed[0])
    return EvaluationRunsResponse(runs=runs)


def _list_traces_sync(traces_dir: Path, limit: int) -> TraceListResponse:
    if not traces_dir.is_dir():
        return TraceListResponse(total_traces=0, stage_mean_ms={}, traces=[])
    files = sorted(traces_dir.glob("*.json"),
                   key=lambda p: p.name, reverse=True)
    stage_samples: dict[str, list[float]] = defaultdict(list)
    items: list[TraceSummaryItem] = []

    for path in files[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        spans = data.get("spans") or []
        stage_totals: dict[str, float] = {}
        root_total = 0.0
        started_at = None
        for span in spans:
            if started_at is None and span.get("started_at_utc"):
                started_at = str(span["started_at_utc"])
            dur = span.get("duration_ms")
            name = str(span.get("name") or "")
            if isinstance(dur, (int, float)):
                if span.get("parent_span_id") is None:
                    root_total += float(dur)
                if name:
                    stage_totals[name] = round(
                        stage_totals.get(name, 0.0) + float(dur), 2)
        for stage, total in stage_totals.items():
            if stage in _KEY_STAGES:
                stage_samples[stage].append(total)
        items.append(
            TraceSummaryItem(
                trace_id=str(data.get("trace_id") or path.stem),
                filename=path.name,
                started_at_utc=started_at,
                status=str(data.get("status") or "ok"),
                span_count=len(spans),
                total_root_ms=round(root_total, 2),
                stage_totals_ms=stage_totals,
            )
        )

    stage_mean = {stage: round(statistics.mean(vals), 2)
                  for stage, vals in stage_samples.items() if vals}
    return TraceListResponse(total_traces=len(files), stage_mean_ms=stage_mean, traces=items)


def _get_trace_sync(traces_dir: Path, trace_id: str) -> TraceDetailResponse:
    if not _SAFE_ID_RE.fullmatch(trace_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid trace_id")
    if not traces_dir.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Trace not found: {trace_id}")
    matches = [p for p in traces_dir.glob("*.json") if trace_id in p.name]
    if not matches:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Trace not found: {trace_id}")
    path = matches[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    spans = [
        TraceSpanItem(
            span_id=str(s.get("span_id") or ""),
            parent_span_id=s.get("parent_span_id"),
            name=str(s.get("name") or ""),
            duration_ms=round(float(s.get("duration_ms") or 0.0), 3),
            status=str(s.get("status") or "ok"),
            metrics=dict(s.get("metrics") or {}),
        )
        for s in (data.get("spans") or [])
    ]
    return TraceDetailResponse(
        trace_id=str(data.get("trace_id") or trace_id),
        filename=path.name,
        status=str(data.get("status") or "ok"),
        error_type=data.get("error_type"),
        spans=spans,
    )


def _guardrails_summary_sync(
    log_file: Path,
    layer: str | None,
    action: str | None,
    limit: int,
) -> GuardrailSummaryResponse:
    if not log_file.is_file():
        return GuardrailSummaryResponse(total_events=0)
    by_layer: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    by_guardrail: Counter[str] = Counter()
    all_events: list[GuardrailEventItem] = []

    with log_file.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except ValueError:
                continue
            ev_layer = str(raw.get("layer") or "")
            ev_action = str(raw.get("action") or "")
            ev_name = str(raw.get("guardrail") or "")
            by_layer[ev_layer] += 1
            by_action[ev_action] += 1
            by_guardrail[ev_name] += 1
            if layer and ev_layer != layer:
                continue
            if action and ev_action != action:
                continue
            all_events.append(
                GuardrailEventItem(
                    timestamp_utc=str(raw.get("timestamp_utc") or ""),
                    layer=ev_layer,
                    guardrail=ev_name,
                    action=ev_action,
                    reason=str(raw.get("reason") or ""),
                    details=dict(raw.get("details") or {}),
                )
            )

    recent = list(reversed(all_events[-limit:]))
    return GuardrailSummaryResponse(
        total_events=sum(by_layer.values()),
        by_layer=dict(by_layer),
        by_action=dict(by_action),
        by_guardrail=dict(by_guardrail),
        recent_events=recent,
    )


@router.get("/runs", response_model=EvaluationRunsResponse, summary="List evaluation runs with Hit@k, Recall@k, MRR@k, and latency")
async def list_runs(settings: Settings = Depends(get_settings_dep)) -> EvaluationRunsResponse:
    return await run_in_threadpool(_list_runs_sync, settings.experiments_dir)


@router.get(
    "/runs/{run_id}",
    response_model=EvaluationRunDetailResponse,
    summary="Detailed per-question metrics for a single evaluation run",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def get_run(run_id: str, settings: Settings = Depends(get_settings_dep)) -> EvaluationRunDetailResponse:
    run_dir = _resolve_run_dir(settings.experiments_dir, run_id)
    parsed = await run_in_threadpool(_parse_balanced_run, run_dir)
    if parsed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Run results missing: {run_id}")
    return EvaluationRunDetailResponse(summary=parsed[0], cases=parsed[1])


@router.get(
    "/diff",
    response_model=RunDiffResponse,
    summary="Side-by-side comparison of two evaluation runs (Run A vs. Run B)",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def diff_runs(
    run_a: str = Query(..., description="Baseline run ID"),
    run_b: str = Query(..., description="Candidate run ID"),
    settings: Settings = Depends(get_settings_dep),
) -> RunDiffResponse:
    dir_a = _resolve_run_dir(settings.experiments_dir, run_a)
    dir_b = _resolve_run_dir(settings.experiments_dir, run_b)
    parsed_a = await run_in_threadpool(_parse_balanced_run, dir_a)
    parsed_b = await run_in_threadpool(_parse_balanced_run, dir_b)
    if parsed_a is None or parsed_b is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="One or both evaluation runs have no results.json")

    sum_a, cases_a = parsed_a
    sum_b, cases_b = parsed_b
    map_a = {(c.case_id, c.k): c for c in cases_a}
    map_b = {(c.case_id, c.k): c for c in cases_b}
    all_keys = sorted(set(map_a.keys()) | set(map_b.keys()),
                      key=lambda pair: (pair[1], pair[0]))

    diff_cases: list[RunDiffCaseItem] = []
    for key in all_keys:
        ca, cb = map_a.get(key), map_b.get(key)
        delta_s = (
            round(cb.answer_seconds - ca.answer_seconds, 2)
            if (ca is not None and cb is not None)
            else None
        )
        diff_cases.append(
            RunDiffCaseItem(
                case_id=key[0],
                k=key[1],
                course=(cb.course if cb else ca.course) if (ca or cb) else "",
                kind_a=ca.answer_kind if ca else None,
                kind_b=cb.answer_kind if cb else None,
                rank_a=ca.known_evidence_rank if ca else None,
                rank_b=cb.known_evidence_rank if cb else None,
                answer_s_a=ca.answer_seconds if ca else None,
                answer_s_b=cb.answer_seconds if cb else None,
                delta_answer_s=delta_s,
            )
        )

    return RunDiffResponse(
        run_a=sum_a,
        run_b=sum_b,
        delta_delivered_rate=round(
            sum_b.delivered_rate - sum_a.delivered_rate, 4),
        delta_answer_median_s=round(
            sum_b.answer_median_s - sum_a.answer_median_s, 2),
        cases=diff_cases,
    )


@router.get("/traces", response_model=TraceListResponse, summary="Recent pipeline latency traces and stage averages")
async def list_traces(
    limit: int = Query(default=30, ge=1, le=200),
    settings: Settings = Depends(get_settings_dep),
) -> TraceListResponse:
    return await run_in_threadpool(_list_traces_sync, settings.traces_dir, limit)


@router.get(
    "/traces/{trace_id}",
    response_model=TraceDetailResponse,
    summary="Full nested span tree for a single trace",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def get_trace(trace_id: str, settings: Settings = Depends(get_settings_dep)) -> TraceDetailResponse:
    return await run_in_threadpool(_get_trace_sync, settings.traces_dir, trace_id)


@router.get("/guardrails", response_model=GuardrailSummaryResponse, summary="Guardrail audit log breakdown and recent events")
async def guardrails_summary(
    layer: str | None = Query(default=None),
    action: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    settings: Settings = Depends(get_settings_dep),
) -> GuardrailSummaryResponse:
    return await run_in_threadpool(_guardrails_summary_sync, settings.guardrails_log_file, layer, action, limit)
