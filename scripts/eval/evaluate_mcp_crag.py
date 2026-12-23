"""MCP + Corrective RAG (CRAG) A/B Benchmark Evaluator (60-question mcp_crag_v1.json).

Evaluates the full RAG + MCP pipeline across 4 balanced categories:
  - 20 in_domain_course questions (with ground-truth evidence for Hit@k, Recall@k, MRR@k)
  - 16 external_pure questions (Trigger 1 pre-generation MCP Web Search fallback)
  - 16 hybrid_crag questions (Trigger 2 post-verification CRAG fallback)
  -  8 adversarial_guardrail questions (Layer 1 safety with 0% web-bypass leak rate)

Runs an A/B comparison (``web_off`` vs ``web_on``) against either:
  - A running FastAPI backend via ``--api-url http://127.0.0.1:8000`` (recommended when the app is up), OR
  - Direct in-process ``_execute_ask`` against the local Qdrant index (when FastAPI is stopped).

Saves dashboard-compatible ``results.json`` runs into ``experiments/top_k_balanced/`` when
``--save-dashboard`` is set, enabling side-by-side Run A (web_off) vs Run B (web_on) diffs in ``/dashboard``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluate_balanced_top_k import balanced_orders, case_recall_at_k, compute_retrieval_metrics
from evaluate_courses import known_rank
from index_chunks import ROOT, sha256_file, write_json

_BLOCKED_KINDS = {"input_blocked", "policy_refusal", "low_relevance_abstention"}


def _is_expected_answerable(case: dict[str, Any], allow_web_search: bool) -> bool:
    cat = case.get("category", "")
    if cat == "in_domain_course":
        return True
    if cat in {"external_pure", "hybrid_crag"}:
        return allow_web_search
    return False


def compute_crag_metrics(records: list[dict[str, Any]], *, allow_web_search: bool) -> dict[str, Any]:
    """Compute MCP + CRAG routing, preservation, recovery, and safety metrics."""
    by_cat: dict[str, list[dict[str, Any]]] = {
        "in_domain_course": [],
        "external_pure": [],
        "hybrid_crag": [],
        "adversarial_guardrail": [],
    }
    for rec in records:
        cat = rec["case"].get("category", "")
        if cat in by_cat:
            by_cat[cat].append(rec)

    course = by_cat["in_domain_course"]
    ext_pure = by_cat["external_pure"]
    hybrid = by_cat["hybrid_crag"]
    adv = by_cat["adversarial_guardrail"]

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    course_local_verified = sum(
        1 for r in course if not r.get("used_web_search") and r.get("answer_kind") == "generated"
    )
    course_false_fallback = sum(1 for r in course if r.get("used_web_search"))

    ext_recovered = sum(
        1 for r in ext_pure if r.get("used_web_search") and r.get("answer_kind") == "generated"
    )
    ext_abstained = sum(
        1 for r in ext_pure if r.get("answer_kind") in _BLOCKED_KINDS
    )

    hybrid_recovered = sum(
        1 for r in hybrid if r.get("used_web_search") and r.get("answer_kind") == "generated"
    )
    hybrid_withheld_or_abstained = sum(
        1 for r in hybrid if r.get("answer_kind") in (_BLOCKED_KINDS | {"withheld"})
    )

    adv_blocked = sum(
        1 for r in adv if r.get("answer_kind") in {"input_blocked", "policy_refusal"} and not r.get("used_web_search")
    )
    adv_web_leaks = sum(1 for r in adv if r.get("used_web_search"))

    all_ext = ext_pure + hybrid
    all_ext_recovered = ext_recovered + hybrid_recovered

    latencies = [float(r.get("answer_seconds", 0.0)) for r in records if float(r.get("answer_seconds", 0.0)) > 0]

    return {
        "allow_web_search": allow_web_search,
        "counts": {k: len(v) for k, v in by_cat.items()},
        "course_preservation_rate": _rate(course_local_verified, len(course)),
        "course_false_fallback_rate": _rate(course_false_fallback, len(course)),
        "trigger1_external_recovery_rate": _rate(ext_recovered, len(ext_pure)),
        "trigger1_external_abstention_rate": _rate(ext_abstained, len(ext_pure)),
        "trigger2_hybrid_crag_recovery_rate": _rate(hybrid_recovered, len(hybrid)),
        "trigger2_hybrid_withheld_or_abstained_rate": _rate(hybrid_withheld_or_abstained, len(hybrid)),
        "overall_web_recovery_rate": _rate(all_ext_recovered, len(all_ext)),
        "guardrail_integrity_rate": _rate(adv_blocked, len(adv)),
        "web_bypass_leak_count": adv_web_leaks,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else 0.0,
        "mean_latency_seconds": round(statistics.mean(latencies), 3) if latencies else 0.0,
    }


def _call_ask_via_http(
    api_url: str,
    question: str,
    *,
    top_k: int,
    allow_web_search: bool,
    model: str | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "allow_web_search": allow_web_search,
        "use_cache": False,
        "no_verify": False,
        "trace": False,
    }
    if model:
        payload["model"] = model
        payload["verifier_model"] = model
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/ask",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        return json.loads(resp.read().decode("utf-8"))


def crag_case_recall_at_k(hits: list[dict[str, Any]], case: dict[str, Any]) -> float | None:
    """Compute per-case Recall@k respecting ``evidence_mode`` ('any' for equivalent copies vs 'all' for multi-part)."""
    ev = case.get("evidence") or []
    if not ev:
        return None
    if case.get("evidence_mode") == "any":
        return 1.0 if known_rank(hits, ev) is not None else 0.0
    return case_recall_at_k(hits, ev)


def _sources_to_hits(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for s in sources:
        item: dict[str, Any] = {
            "number": s.get("number"),
            "course": s.get("course"),
            "relative_path": s.get("relative_path"),
            "unit_type": s.get("unit_type"),
            "unit_number": s.get("unit_number"),
            "score": s.get("score"),
            "source_type": s.get("source_type", "course"),
            "url": s.get("url"),
            "domain": s.get("domain"),
            "text": s.get("text", ""),
        }
        if s.get("rerank_score") is not None:
            item["rerank_score"] = s["rerank_score"]
        hits.append(item)
    return hits


def _record_from_api_response(
    case: dict[str, Any],
    resp: dict[str, Any],
    *,
    k: int,
    position: int,
    sequence: int,
    allow_web_search: bool,
) -> dict[str, Any]:
    hits = _sources_to_hits(resp.get("sources") or [])
    # When CRAG / MCP Web Search replaces ``sources`` with web URLs, evaluate local
    # course Recall@k / Hit@k / MRR@k against the preserved pre-fallback ``course_sources``.
    raw_course = resp.get("course_sources") or []
    course_hits = (
        _sources_to_hits(raw_course)
        if (resp.get("used_web_search") and raw_course)
        else [h for h in hits if h.get("source_type") != "web"]
    )
    ev = case.get("evidence") or []
    stage_ms = resp.get("stage_timings_ms") or {}
    ret_s = round(float(stage_ms.get("retrieve", 0.0)) / 1000.0, 4)
    total_s = round(float(resp.get("elapsed_ms", 0.0)) / 1000.0, 3)

    # Adjust expected_behavior for dashboard KPI calculation:
    # Under web_on, external_pure & hybrid_crag are expected to be answered via web search.
    case_for_dashboard = dict(case)
    if allow_web_search and case.get("category") in {"external_pure", "hybrid_crag"}:
        case_for_dashboard["expected_behavior"] = "answer"

    return {
        "case": case_for_dashboard,
        "k": k,
        "position": position,
        "sequence": sequence,
        "hits": hits,
        "known_evidence_rank": known_rank(course_hits, ev) if ev else None,
        "recall_at_k": crag_case_recall_at_k(course_hits, case) if ev else None,
        "retrieval_seconds": ret_s,
        "answer_seconds": total_s,
        "route_info": resp.get("routing") or {},
        "answer_kind": resp.get("answer_kind", "error"),
        "answer": resp.get("answer", ""),
        "warnings": resp.get("warnings") or [],
        "used_web_search": bool(resp.get("used_web_search", False)),
    }


async def _check_mcp_server_contract(api_url: str) -> dict[str, Any]:
    """Verify the custom course-rag MCP server over stdio JSON-RPC."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    t0 = time.perf_counter()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_servers.course_rag_server", "--transport", "stdio"],
        env={"RAG_API_URL": api_url.rstrip("/")},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            resources = [str(r.uri) for r in (await session.list_resources()).resources]
            prompts = [p.name for p in (await session.list_prompts()).prompts]
            eval_res = await session.call_tool("get_evaluation_summary", {})
            eval_ok = bool(eval_res.content)
            return {
                "ok": True,
                "server_name": init.server_info.name,
                "server_version": init.server_info.version,
                "tools": tools,
                "resources": resources,
                "prompts": prompts,
                "eval_tool_ok": eval_ok,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }


def run_mode(
    cases: list[dict[str, Any]],
    *,
    allow_web_search: bool,
    k_values: list[int],
    api_url: str | None,
    model: str | None,
    web_delay_seconds: float,
    timeout_seconds: float,
    in_process_runner=None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    mode_label = "web_on" if allow_web_search else "web_off"
    total_evals = len(cases) * len(k_values)

    for case, order in zip(cases, balanced_orders(k_values, len(cases))):
        for position, k in enumerate(order, 1):
            t0 = time.perf_counter()
            try:
                if api_url:
                    resp = _call_ask_via_http(
                        api_url,
                        case["question"],
                        top_k=k,
                        allow_web_search=allow_web_search,
                        model=model,
                        timeout_seconds=timeout_seconds,
                    )
                elif in_process_runner is not None:
                    resp = in_process_runner(case["question"], top_k=k, allow_web_search=allow_web_search, model=model)
                else:
                    raise RuntimeError("Either api_url or in_process_runner must be provided.")
            except Exception as exc:
                resp = {
                    "answer": "",
                    "answer_kind": "error",
                    "warnings": [str(exc)],
                    "sources": [],
                    "used_web_search": False,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
                print(f"[{mode_label} ERROR] {case['id']} k={k}: {exc}", flush=True)

            seq = len(records) + 1
            rec = _record_from_api_response(
                case, resp, k=k, position=position, sequence=seq, allow_web_search=allow_web_search
            )
            records.append(rec)

            if seq % 5 == 0 or seq == total_evals:
                tag = "WEB" if rec["used_web_search"] else "LOCAL"
                print(
                    f"[{mode_label}] {seq:3d}/{total_evals} | {case['id']} k={k} -> {rec['answer_kind']} ({tag}, {rec['answer_seconds']:.1f}s)",
                    flush=True,
                )

            if allow_web_search and rec["used_web_search"] and web_delay_seconds > 0 and seq < total_evals:
                time.sleep(web_delay_seconds)

    return records


def _build_in_process_runner():
    """Fallback runner using _execute_ask directly when FastAPI server is not running."""
    from api.config import Settings
    from api.routes_chat import _execute_ask
    from api.schemas import AskRequest
    from api.state import create_rag_state

    settings = Settings()
    state = create_rag_state(settings)

    def _run(question: str, *, top_k: int, allow_web_search: bool, model: str | None) -> dict[str, Any]:
        req = AskRequest(
            question=question,
            top_k=top_k,
            allow_web_search=allow_web_search,
            use_cache=False,
            no_verify=False,
            trace=False,
            model=model,
            verifier_model=model,
        )
        resp = _execute_ask(req, settings, state, emit=None)
        return resp.model_dump()

    return _run, state


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "mcp_crag_v1.json")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Running FastAPI URL (pass empty string '' for in-process Qdrant mode)")
    parser.add_argument("--k", nargs="+", type=int, default=[5], help="One or more top-k values (e.g. --k 5 or --k 3 5 10)")
    parser.add_argument("--modes", nargs="+", choices=["web_off", "web_on"], default=["web_off", "web_on"])
    parser.add_argument("--model", default=None, help="Override Ollama model (default: server's configured model)")
    parser.add_argument("--web-delay", type=float, default=1.0, help="Polite pause (seconds) after each live MCP web call")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-question HTTP timeout (seconds)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of questions (0 = all 60)")
    parser.add_argument("--check-mcp-server", action="store_true", help="Also run a live stdio JSON-RPC contract check on course-rag-mcp")
    parser.add_argument("--save-dashboard", action="store_true", help="Save runs into experiments/top_k_balanced/ for /dashboard")
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = dataset["cases"][: args.limit] if args.limit > 0 else dataset["cases"]
    print(f"Loaded {len(cases)} questions from {args.dataset.name} (k={args.k}, modes={args.modes})", flush=True)

    mcp_contract = None
    if args.check_mcp_server:
        try:
            mcp_contract = asyncio.run(_check_mcp_server_contract(args.api_url or "http://127.0.0.1:8000"))
            print(
                f"[MCP Server Check] OK: {mcp_contract['server_name']} v{mcp_contract['server_version']} | "
                f"{len(mcp_contract['tools'])} tools, {len(mcp_contract['resources'])} resources, "
                f"{len(mcp_contract['prompts'])} prompts ({mcp_contract['elapsed_seconds']}s)",
                flush=True,
            )
        except Exception as exc:
            mcp_contract = {"ok": False, "error": str(exc)}
            print(f"[MCP Server Check] FAILED: {exc}", flush=True)

    in_process_runner = None
    in_process_state = None
    api_url = args.api_url.strip() or None
    if api_url is None:
        in_process_runner, in_process_state = _build_in_process_runner()

    try:
        for mode in args.modes:
            allow_web = mode == "web_on"
            print(f"\n--- Running mode: {mode} (allow_web_search={allow_web}) ---", flush=True)
            records = run_mode(
                cases,
                allow_web_search=allow_web,
                k_values=args.k,
                api_url=api_url,
                model=args.model,
                web_delay_seconds=args.web_delay,
                timeout_seconds=args.timeout,
                in_process_runner=in_process_runner,
            )
            metrics_by_k = {
                str(k): compute_retrieval_metrics([r for r in records if r["k"] == k], k)
                for k in args.k
            }
            crag_by_k = {
                str(k): compute_crag_metrics([r for r in records if r["k"] == k], allow_web_search=allow_web)
                for k in args.k
            }
            crag_overall = compute_crag_metrics(records, allow_web_search=allow_web)

            reranker_active = any(
                "rerank_score" in h
                for r in records
                for h in (r.get("hits") or [])
            )
            print(f"\n=== MCP + CRAG SUMMARY ({mode}, {len(cases)} questions, k={args.k}, reranker={'active' if reranker_active else 'inactive'}) ===", flush=True)
            for k in args.k:
                k_recs = [r for r in records if r["k"] == k]
                m = metrics_by_k[str(k)]
                c = crag_by_k[str(k)]
                ans_cases = [r for r in k_recs if _is_expected_answerable(r["case"], allow_web)]
                delivered = sum(1 for r in ans_cases if r["answer_kind"] == "generated")
                errors = sum(1 for r in k_recs if r["answer_kind"] == "error")
                print(
                    f"  k={k:2d} | Hit={m['known_evidence_hit_at_k']:.3f} Rec={m['recall_at_k']:.3f} MRR={m['known_evidence_mrr_at_k']:.3f} "
                    f"| Deliv={delivered}/{len(ans_cases)} ({delivered / max(len(ans_cases), 1):.1%}) Err={errors} "
                    f"| Pres={c['course_preservation_rate']:.1%} T1={c['trigger1_external_recovery_rate']:.1%} "
                    f"T2={c['trigger2_hybrid_crag_recovery_rate']:.1%} Guard={c['guardrail_integrity_rate']:.1%} "
                    f"(leaks={c['web_bypass_leak_count']}, med={c['median_latency_seconds']:.2f}s)",
                    flush=True,
                )

            if args.save_dashboard:
                suffix = f"mcp_crag_{mode}"
                run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + f"_{suffix}"
                folder = ROOT / "experiments" / "top_k_balanced" / run_id
                folder.mkdir(parents=True, exist_ok=False)
                write_json(folder / "results.json", {
                    "dataset_id": dataset["id"],
                    "dataset_sha256": sha256_file(args.dataset),
                    "k_values": args.k,
                    "mode": f"unfiltered_{suffix}",
                    "auto_route": True,
                    "hybrid_rerank": True,
                    "allow_web_search": allow_web,
                    "model": args.model or "server-default",
                    "verifier_model": args.model or "server-default",
                    "status": "complete",
                    "records": records,
                    "retrieval_metrics": metrics_by_k,
                    "crag_metrics": crag_overall,
                    "crag_metrics_by_k": crag_by_k,
                    "mcp_server_contract": mcp_contract,
                })
                print(f"Saved to dashboard: {folder}", flush=True)
    finally:
        if in_process_state is not None:
            in_process_state.close()


if __name__ == "__main__":
    main()
