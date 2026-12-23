"""MCP Client Bridge for external Web Search via ``aas-ee/open-websearch`` (Task #4A).

Connects to any MCP-compliant Web Search server exposing the ``search`` tool:
  - **Streamable HTTP** (recommended for fast reuse / Docker / K8s): set ``RAG_WEB_SEARCH_MCP_URL``
    (e.g. ``http://127.0.0.1:3000/mcp`` while running ``PORT=3000 MODE=http npx -y open-websearch@latest``).
  - **Local ``stdio`` subprocess** (zero setup): spawns ``npx -y open-websearch@latest`` with
    ``MODE=stdio`` so it never conflicts on port 3000.

Normalizes returned web results into the exact RAG source dict schema used by
``ask_materials.py`` and ``citation_verifier.py`` so web-sourced answers undergo the
same strict citation verification as local course materials.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WINDOWS_NODE_DIR = Path(r"C:\Program Files\nodejs")


class WebSearchError(RuntimeError):
    """Raised when the MCP Web Search server cannot be reached or returns an invalid payload."""


def _clean_text(value: Any, max_chars: int = 1000) -> str:
    raw = html.unescape(str(value or ""))
    no_tags = _HTML_TAG_RE.sub(" ", raw)
    cleaned = _WS_RE.sub(" ", no_tags).strip()
    return cleaned[:max_chars]


def _extract_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _parse_raw_results(raw_payload: Any) -> list[dict[str, Any]]:
    """Parse ``open-websearch`` tool output (JSON list, dict wrapper, or text JSON)."""
    data = raw_payload
    if isinstance(raw_payload, str):
        text = raw_payload.strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []

    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("results", "items", "data", "organic", "web"):
            val = data.get(key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, dict)]
        if data.get("url") or data.get("link"):
            return [data]
    return []


def normalize_web_results(
    raw_payload: Any,
    *,
    max_results: int = 5,
    max_chars: int = 1000,
) -> list[dict[str, Any]]:
    """Convert raw MCP web-search results into uniform, citation-verifiable RAG source dicts."""
    items = _parse_raw_results(raw_payload)
    seen_urls: set[str] = set()
    sources: list[dict[str, Any]] = []

    for item in items:
        url = str(item.get("url") or item.get("link") or "").strip()
        if not url or not url.startswith(("http://", "https://")):
            continue
        url_key = url.rstrip("/").lower()
        if url_key in seen_urls:
            continue
        seen_urls.add(url_key)

        title = _clean_text(item.get("title") or item.get(
            "name") or url, max_chars=220)
        snippet = _clean_text(
            item.get("description") or item.get("snippet") or item.get(
                "content") or item.get("body") or "",
            max_chars=max_chars,
        )
        if not snippet and not title:
            continue

        domain = _extract_domain(url)
        engine = str(item.get("engine") or item.get("source") or "web").strip()
        idx = len(sources) + 1
        body = f"{title}\nSource: {domain or url}\n{snippet}" if snippet else f"{title}\nSource: {domain or url}"

        sources.append({
            "number": idx,
            "course": "WEB",
            "relative_path": url,
            "unit_type": "web",
            "unit_number": None,
            "score": round(max(0.50, 1.0 - (idx - 1) * 0.04), 4),
            "source_type": "web",
            "asset_type": "text",
            "title": title,
            "url": url,
            "domain": domain,
            "engine": engine,
            "text": body[: max_chars + 260],
        })
        if len(sources) >= max_results:
            break

    return sources


def _resolve_npx_command(custom_command: str | None = None) -> tuple[str, dict[str, str]]:
    env = dict(os.environ)
    if _WINDOWS_NODE_DIR.is_dir() and str(_WINDOWS_NODE_DIR) not in env.get("PATH", ""):
        env["PATH"] = f"{env.get('PATH', '')};{_WINDOWS_NODE_DIR}"

    if custom_command:
        return custom_command, env

    for candidate in ("npx.cmd", "npx"):
        found = shutil.which(candidate, path=env.get("PATH"))
        if found:
            return found, env
    raise WebSearchError(
        "Node.js `npx` was not found on PATH. Install Node.js or set RAG_WEB_SEARCH_MCP_URL "
        "to a running open-websearch Streamable HTTP server."
    )


def _extract_mcp_text(call_result: Any) -> str:
    content = getattr(call_result, "content", None) or []
    parts: list[str] = []
    for block in content:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts)


async def search_web_via_mcp_async(
    query: str,
    *,
    max_results: int = 5,
    engines: list[str] | None = None,
    server_url: str | None = None,
    stdio_command: str | None = None,
    stdio_args: list[str] | None = None,
    timeout_seconds: float = 25.0,
) -> list[dict[str, Any]]:
    """Execute ``search`` on an MCP Web Search server over Streamable HTTP or local stdio."""
    clean_query = (query or "").strip()
    if not clean_query:
        return []

    limit = max(1, min(int(max_results), 10))
    chosen_engines = engines or [os.environ.get(
        "RAG_WEB_SEARCH_ENGINE", "duckduckgo")]
    resolved_url = (server_url or os.environ.get(
        "RAG_WEB_SEARCH_MCP_URL") or "").strip() or None
    tool_args = {"query": clean_query,
                 "limit": limit, "engines": chosen_engines}

    async def _call_session(session: ClientSession) -> str:
        await session.initialize()
        result = await session.call_tool("search", tool_args)
        if getattr(result, "is_error", False) or getattr(result, "isError", False):
            raise WebSearchError(
                f"MCP web search tool returned error: {_extract_mcp_text(result)[:240]}")
        return _extract_mcp_text(result)

    async def _run() -> str:
        if resolved_url:
            async with streamable_http_client(resolved_url) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    return await _call_session(session)

        cmd, env = _resolve_npx_command(stdio_command)
        env["MODE"] = "stdio"
        env["DEFAULT_SEARCH_ENGINE"] = chosen_engines[0]
        params = StdioServerParameters(
            command=cmd,
            args=stdio_args if stdio_args is not None else [
                "-y", "open-websearch@latest"],
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                return await _call_session(session)

    try:
        raw_text = await asyncio.wait_for(_run(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise WebSearchError(
            f"MCP web search timed out after {timeout_seconds:.0f}s.") from exc
    except WebSearchError:
        raise
    except Exception as exc:
        raise WebSearchError(f"MCP web search failed: {exc}") from exc

    return normalize_web_results(raw_text, max_results=limit)


def search_web_via_mcp(
    query: str,
    *,
    max_results: int = 5,
    engines: list[str] | None = None,
    server_url: str | None = None,
    stdio_command: str | None = None,
    stdio_args: list[str] | None = None,
    timeout_seconds: float = 25.0,
) -> list[dict[str, Any]]:
    """Synchronous wrapper around ``search_web_via_mcp_async`` for FastAPI threadpool workers."""
    return asyncio.run(
        search_web_via_mcp_async(
            query,
            max_results=max_results,
            engines=engines,
            server_url=server_url,
            stdio_command=stdio_command,
            stdio_args=stdio_args,
            timeout_seconds=timeout_seconds,
        )
    )
