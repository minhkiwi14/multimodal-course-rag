# Course Materials RAG — Custom MCP Server Setup Guide

The custom MCP server ([course_rag_server.py](../src/mcp_servers/course_rag_server.py)) exposes your NUS Course Materials RAG system over standard **Model Context Protocol (JSON-RPC 2.0)** using the official Python `mcp` SDK (`MCPServer`).

## Capabilities Exposed

- **Tools (4):**
  - `search_course_materials(query, course=None, top_k=5, exclude_solutions=False)` — Guardrailed hybrid retrieval (~20 ms) returning passages, scores, and multimodal figure/table metadata.
  - `ask_course_assistant(question, course=None, top_k=5)` — Full citation-verified answer via local Ollama.
  - `list_courses()` — Indexed course catalog and chunk counts.
  - `get_evaluation_summary(run_id=None)` — Dashboard evaluation metrics from `experiments/top_k_balanced/` (works even when FastAPI is offline).
- **Resources (2):** `rag://courses`, `rag://evaluation/latest`
- **Prompts (2):** `exam_revision_sheet(course, topic)`, `compare_course_concepts(concept_a, concept_b, course=None)`

---

## 1. Local `stdio` Mode (Claude Desktop / Cursor / VS Code / Antigravity)

Start your FastAPI backend (`python -m api.server`) so the MCP server can share the warm in-memory Qdrant + `bge-small` index without file-lock conflicts. Then add this to your MCP host config (`claude_desktop_config.json` or `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "course-rag": {
      "command": "E:/Projects/RAG/.venv-gpu/Scripts/python.exe",
      "args": ["-m", "mcp_servers.course_rag_server"],
      "env": {
        "RAG_API_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

*(No API key or open port is required for local `stdio` transport.)*

---

## 2. Streamable HTTP Mode (Docker / Kubernetes / Remote Clients)

```powershell
python -m mcp_servers.course_rag_server --transport streamable-http --host 0.0.0.0 --port 8002
```

Endpoint: `http://<host>:8002/mcp` (set `RAG_API_URL=http://rag-api:8000` inside Docker Compose / Kubernetes).
