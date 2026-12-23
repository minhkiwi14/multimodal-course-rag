"""Custom Course Materials RAG MCP Server (Task #5).

Exposes the NUS Course Materials RAG system over standard Model Context Protocol (JSON-RPC 2.0)
using the official ``mcp`` Python SDK (``MCPServer``). Supports both:
  - ``stdio`` transport (default) for local MCP Hosts (Claude Desktop, Cursor, VS Code, Antigravity)
  - ``streamable-http`` transport (``--transport streamable-http --port 8002``) for Docker / Kubernetes

Primitives exposed:
  Tools (4):
    - ``search_course_materials`` — Guardrailed hybrid semantic + lexical retrieval (~20 ms via local FastAPI)
    - ``ask_course_assistant``    — Full citation-verified answer generation via local FastAPI + Ollama
    - ``list_courses``            — Indexed course catalog and chunk counts
    - ``get_evaluation_summary``  — Read-only observability benchmark metrics from ``experiments/``
  Resources (2):
    - ``rag://courses``           — JSON course catalog
    - ``rag://evaluation/latest`` — Latest evaluation benchmark summary JSON
  Prompts (2):
    - ``exam_revision_sheet``     — Structured study guide template grounded in lecture slides
    - ``compare_course_concepts`` — Structured side-by-side comparison table template
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from api.routes_dashboard import _list_runs_sync
from paths import REPO_ROOT

# Critical for stdio transport: all logs MUST go to stderr, never stdout.
logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("course_rag_mcp")


def _default_api_url() -> str:
    return os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _default_experiments_dir() -> Path:
    env = os.environ.get("RAG_EXPERIMENTS_DIR")
    return Path(env) if env else REPO_ROOT / "experiments"


def _http_request(
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute a JSON HTTP call against the local FastAPI RAG backend with clear error reporting."""
    try:
        if client is not None:
            resp = client.request(method, url, json=json_body, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as owned:
                resp = owned.request(method, url, json=json_body)
        resp.raise_for_status()
        return dict(resp.json())
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Cannot reach CourseRAG FastAPI backend at {url}. Start it with `python -m api.server`."
        ) from exc
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            detail = str(exc.response.json().get("detail", ""))
        except Exception:
            detail = exc.response.text[:200]
        raise RuntimeError(
            f"CourseRAG API error {exc.response.status_code}: {detail}") from exc


def create_course_rag_server(
    *,
    api_base_url: str | None = None,
    experiments_dir: Path | None = None,
    http_client: httpx.Client | None = None,
) -> MCPServer:
    """Factory creating a configured ``MCPServer`` instance (injectable for unit testing)."""
    base_url = (api_base_url or _default_api_url()).rstrip("/")
    exp_dir = Path(
        experiments_dir) if experiments_dir is not None else _default_experiments_dir()

    server = MCPServer(
        name="course-rag",
        title="NUS Course Materials RAG",
        description=(
            "Search and query indexed NUS course slides, lecture notes, atomic tables, and "
            "composited original diagrams with citation verification and evaluation observability."
        ),
        instructions=(
            "Use `search_course_materials` for fast retrieval of grounded passages, tables, and figure "
            "metadata from indexed NUS course materials. Use `ask_course_assistant` when you want a "
            "citation-verified answer generated locally. Always cite source numbers and filenames."
        ),
        version="0.1.0",
    )

    def _fetch_courses_dict() -> dict[str, Any]:
        return _http_request("GET", f"{base_url}/api/courses", timeout=10.0, client=http_client)

    def _fetch_eval_summary_dict(run_id: str | None = None) -> dict[str, Any]:
        runs = _list_runs_sync(exp_dir).runs
        if not runs:
            return {"found": False, "message": f"No evaluation runs found under {exp_dir / 'top_k_balanced'}."}
        selected = None
        if run_id:
            selected = next((r for r in runs if r.run_id == run_id), None)
            if selected is None:
                return {
                    "found": False,
                    "message": f"Run '{run_id}' not found.",
                    "available_runs": [r.run_id for r in runs[:10]],
                }
        else:
            selected = runs[0]
        return {"found": True, "summary": selected.model_dump(), "total_saved_runs": len(runs)}

    # ------------------------------------------------------------------
    # Tools (4)
    # ------------------------------------------------------------------
    @server.tool(
        name="search_course_materials",
        description=(
            "Search indexed NUS course slides and notes using hybrid semantic + lexical retrieval "
            "with automatic course routing and guardrails. Returns ranked passages, scores, and "
            "multimodal asset metadata (tables and original figure captions/URLs)."
        ),
    )
    def search_course_materials(
        query: str,
        course: str | None = None,
        top_k: int = 5,
        exclude_solutions: bool = False,
    ) -> str:
        top_k = max(1, min(int(top_k), 10))
        payload = {
            "query": query,
            "course": course.strip().upper() if course else None,
            "auto_route": course is None,
            "top_k": top_k,
            "exclude_solutions": exclude_solutions,
        }
        data = _http_request("POST", f"{base_url}/api/retrieve",
                             json_body=payload, timeout=30.0, client=http_client)
        return json.dumps(data, ensure_ascii=False, indent=2)

    @server.tool(
        name="ask_course_assistant",
        description=(
            "Ask a question and receive a citation-verified answer generated from NUS course materials "
            "by the local Ollama LLM, along with retrieved sources, routing info, and warnings."
        ),
    )
    def ask_course_assistant(
        question: str,
        course: str | None = None,
        top_k: int = 5,
    ) -> str:
        top_k = max(1, min(int(top_k), 10))
        payload = {
            "question": question,
            "course": course.strip().upper() if course else None,
            "auto_route": course is None,
            "top_k": top_k,
            "use_cache": True,
            "trace": True,
        }
        data = _http_request(
            "POST", f"{base_url}/api/ask", json_body=payload, timeout=180.0, client=http_client)
        return json.dumps(data, ensure_ascii=False, indent=2)

    @server.tool(
        name="list_courses",
        description="List all indexed NUS courses and their chunk counts in the CourseRAG vector index.",
    )
    def list_courses() -> str:
        return json.dumps(_fetch_courses_dict(), ensure_ascii=False, indent=2)

    @server.tool(
        name="get_evaluation_summary",
        description=(
            "Return evaluation metrics (Hit@k, Recall@k, MRR@k, Delivered Verified %, and latency) "
            "for the latest saved benchmark run or a specific run_id from experiments/top_k_balanced/."
        ),
    )
    def get_evaluation_summary(run_id: str | None = None) -> str:
        return json.dumps(_fetch_eval_summary_dict(run_id), ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Resources (2)
    # ------------------------------------------------------------------
    @server.resource(
        "rag://courses",
        name="indexed_courses",
        description="JSON catalog of all indexed NUS courses and chunk counts.",
        mime_type="application/json",
    )
    def courses_resource() -> str:
        return json.dumps(_fetch_courses_dict(), ensure_ascii=False, indent=2)

    @server.resource(
        "rag://evaluation/latest",
        name="latest_evaluation_summary",
        description="Summary metrics of the most recent evaluation benchmark run.",
        mime_type="application/json",
    )
    def latest_evaluation_resource() -> str:
        return json.dumps(_fetch_eval_summary_dict(None), ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Prompts (2)
    # ------------------------------------------------------------------
    @server.prompt(
        name="exam_revision_sheet",
        description="Generate a concise, cited exam revision sheet for a specific NUS course topic.",
    )
    def exam_revision_sheet(course: str, topic: str) -> str:
        course_code = course.strip().upper()
        return (
            f"Create a concise exam revision sheet for {course_code} on the topic: '{topic}'.\n"
            f"1. Call `search_course_materials(query='{topic}', course='{course_code}', top_k=8)` first.\n"
            "2. Summarize key definitions, formal theorems/formulas (in LaTeX), and common pitfalls strictly "
            "from the retrieved course passages.\n"
            "3. Cite every claim with its `[n]` source number and include a References list with exact filenames and page numbers."
        )

    @server.prompt(
        name="compare_course_concepts",
        description="Compare two course concepts in a structured Markdown table grounded in lecture slides.",
    )
    def compare_course_concepts(concept_a: str, concept_b: str, course: str | None = None) -> str:
        scope = f" within {course.strip().upper()}" if course else ""
        course_arg = f", course='{course.strip().upper()}'" if course else ""
        return (
            f"Compare '{concept_a}' and '{concept_b}'{scope} using retrieved course materials.\n"
            f"1. Call `search_course_materials(query='{concept_a} vs {concept_b}'{course_arg}, top_k=8)`.\n"
            "2. Present a Markdown comparison table covering definition, mechanism, tradeoffs, and use cases.\n"
            "3. Cite every table cell with `[n]` referencing the exact retrieved slide/page."
        )

    return server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the custom NUS Course Materials RAG MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode: 'stdio' for local hosts (default), 'streamable-http' for Docker/K8s.",
    )
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind host for streamable-http transport.")
    parser.add_argument("--port", type=int, default=8002,
                        help="Bind port for streamable-http transport.")
    parser.add_argument("--api-url", default=None,
                        help="Override CourseRAG FastAPI URL (default: http://127.0.0.1:8000).")
    args = parser.parse_args()

    server = create_course_rag_server(api_base_url=args.api_url)
    if args.transport == "streamable-http":
        logger.info(
            "Starting CourseRAG MCP server over streamable-http at http://%s:%d/mcp", args.host, args.port)
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
