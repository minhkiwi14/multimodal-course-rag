# Local Multimodal Course-Material RAG + MCP + CRAG System

A fully local, privacy-preserving **Retrieval-Augmented Generation (RAG)** assistant over university STEM course materials (`56,324` indexed chunks across `18+` courses) featuring multimodal PDF parsing, two-stage neural reranking, defense-in-depth guardrails, strict citation verification, a custom **Model Context Protocol (MCP)** server, **2-stage Corrective RAG (CRAG)** web search fallback, and a full-stack **FastAPI + React/TypeScript** observability dashboard.

> **Test Suite:** `262` automated tests passing (`248` Python backend + `14` React/Vitest frontend) · **Hardware Target:** Consumer laptop GPU (`RTX 3060 6 GB VRAM`, local Ollama `qwen2.5:7b` `Q4_K_M`)

---

## System Architecture

```mermaid
flowchart LR
    U["Upload / Corpus<br/>(PDF, PPTX, DOCX)"] --> P["Multimodal Parse<br/>LiteParse + OCRia-nano-1.5<br/>200 DPI Figures + Atomic Tables"]
    P --> E["Chunk & Embed<br/>≤512 tok · bge-small-en-v1.5"]
    E --> Q[("Qdrant Vector DB<br/>56,324 chunks")]

    QRY["User Question<br/>(Web UI or MCP Client)"] --> G1["Layer 1 Guardrails<br/>Regex + Semantic Intent (BGE)<br/>+ PII Redaction"]
    G1 --> R1["Stage 1 Retrieval<br/>Auto-Route + 90/10 Hybrid<br/>+ PDF-over-PPTX Dedup"]
    Q --> R1
    R1 --> R2["Stage 2 Neural Reranker<br/>MiniLM-L-6-v2 + RRF<br/>(OOD Skip < 0.55)"]
    R2 --> G2["Layer 2 Guardrails<br/>min_score ≥ 0.62 + Strip Inject"]

    G2 -- "Pass" --> LLM["Ollama qwen2.5:7b<br/>SSE Stream + Citation Verifier<br/>+ Symbolic Math Guard + 1x Repair"]
    G2 -- "Abstain (Trigger 1)" --> CRAG{"Web Search<br/>Enabled?"}
    LLM -- "Withheld (Trigger 2)" --> CRAG
    CRAG -- "Yes" --> WEB["open-websearch MCP<br/>(DuckDuckGo / Bing)"]
    WEB --> LLM
    LLM -- "Verified" --> OUT["Cited Answer + Original Figures<br/>+ HTML Tables + Span Trace"]
```

---

## Key Engineering Highlights

- **Multimodal Document Parsing (`src/multimodal_parser.py`):** Replaced text-only `pypdf` with `LiteParse + OCRia-nano-1.5` (`~16×` faster than Docling, `100%` page retention), atomic Markdown table chunking (`100%` Table Recovery@10), and `200 DPI` `pypdfium2` composite figure cropping that preserves slide annotations and captions.
- **Two-Stage Retrieval & Neural Reranking (`src/course_routing.py`, `src/retrieval_strategy.py`, `src/reranker.py`):** 3-tier course auto-routing, canonical course code merging, `90/10` dense+IDF hybrid scoring, cross-format PDF-over-PPTX deduplication, and `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder reranking blended via Reciprocal Rank Fusion (`0.40/0.60`) with an OOD fast-path skip (`< 0.55`).
- **Defense-in-Depth Guardrails (`src/guardrails.py`):** Tier 0 hardened regex + PII redaction (`< 1 ms`) paired with a Tier 1A **Semantic Intent Router** (reusing `bge-small-en-v1.5` with benign-anchor margin contrast `>= 0.05`, `~3–5 ms`, zero extra RAM) → **`100.0%` Guardrail Integrity (`0` leaks)**.
- **Citation Verification & Symbolic Math Guards (`src/citation_verifier.py`, `src/symbolic_claim_guards.py`):** Sentence-level grounding verification, verbatim quote checks, symbolic mathematical equivalence validation, and 1-pass feedback repair before delivery (or safe abstention).
- **Custom MCP Server + 2-Stage CRAG Web Search (`src/mcp_servers/course_rag_server.py`, `src/mcp_web_search.py`):**
  - Exposes the RAG pipeline to Claude Desktop, Cursor, and MCP clients via `stdio` and `streamable-http` (`4` tools, `2` resources, `2` prompts).
  - Opt-in 2-stage CRAG fallback via `aas-ee/open-websearch` rescues both out-of-domain queries (Trigger 1) and partial-overlap hybrid queries withheld by the verifier (Trigger 2), while keeping external web results isolated from the local verified cache.
- **6-Way Embedding Fine-Tuning Ablation (`src/embedding_finetune_data.py`, `scripts/builders/`):** Built a leakage-free `4,000`-pair dataset across `18` courses (`84.0%` Cross-Encoder-verified hard negatives + teacher margins) and ablated Full Fine-Tuning, Bottom-Layer Freezing, **PEFT LoRA (`0.66%` trainable params)**, **GradCache InfoNCE**, **Cross-Encoder Distillation (`MarginMSELoss`)**, and **WiSE-FT** weight interpolation on an unseen 120-question human benchmark — proving data-driven gating before production deployment.
- **Full-Stack Web App & Observability Dashboard (`src/api/`, `frontend/`):** Persistent FastAPI backend with SSE token streaming, live drag-and-drop document ingestion/deletion, KaTeX math rendering, *View Original Slide* PNG previews, and a `/dashboard` UI with KPI cards, Run A vs. Run B diffs, span latency waterfalls, and guardrail audit logs.

---

## Headline Benchmark Results

### 1. Full-Corpus 60-Question MCP + CRAG Benchmark (`56,324` Chunks, `evaluation/mcp_crag_v1.json`)

| Mode | Cutoff | Hit@k | Recall@k | MRR@k | Delivered Verified (Answerable) | Course Pres. | Guardrail Integrity | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`web_off`** (Local only) | `k = 5` | `85.0%` | `82.5%` | `77.5%` | `18/20` (`90.0%`) | **`90.0%`** | **`100.0%`** (`0` leaks) | `6.57 s` |
| **`web_off`** (Local only) | `k = 10` | **`100.0%`** | **`97.5%`** | **`79.7%`** | `15/20` (`75.0%`) | `75.0%` | **`100.0%`** (`0` leaks) | `6.57 s` |
| **`web_on`** (2-Stage CRAG) | **`k = 5`** | `85.0%` | `82.5%` | `77.5%` | **`49/52` (`94.2%`)** | **`90.0%`** | **`100.0%`** (`0` leaks) | **`11.35 s`** |
| **`web_on`** (2-Stage CRAG) | `k = 10` | **`100.0%`** | **`97.5%`** | **`79.7%`** | `46/52` (`88.5%`) | `75.0%` | **`100.0%`** (`0` leaks) | `13.71 s` |

- **Pooled `web_on` KPIs:** **`89.7%` Delivered Verified** (`140/156`, `0` errors) · **`87.5%` Mean Recall@k** · **`78.2%` Mean MRR@k** · **`100.0%` Guardrail Integrity**.
- **Multimodal v3 (`60` Qs):** **`100%` Table Recovery@10**, **`70%` Figure Recovery@10**, **`89.2%` Mean Recall@k**, **`86.4%` Mean MRR@k**.
- **6-Way Embedding Ablation (`120` unseen human Qs, `16,370` chunks):** `MarginMSELoss` beat `InfoNCE` (`+1.3 pp` Recall@5), `4k` LoRA beat `1k` Full FT (`+3.5 pp` Hit@10), and `WiSE-FT (α=0.30)` tied Base Hit@10/Recall@10 (`83.9%` / `68.8%`); Base `BAAI/bge-small-en-v1.5` + `MiniLM` CE reranker was retained in production (`MRR@5 = 58.2%`).

---

## Project Structure

```text
├── pyproject.toml                   # Package metadata & src/ layout configuration
├── requirements.txt                 # Core Python dependencies
├── src/
│   ├── api/                         # FastAPI backend (chat SSE, live ingest, sources, dashboard)
│   ├── mcp_servers/                 # Custom course-rag MCP server (stdio & streamable-http)
│   ├── ask_materials.py             # End-to-end local QA, streaming, repair & caching
│   ├── retrieval_strategy.py        # Hybrid dense+IDF search & cross-format slide deduplication
│   ├── course_routing.py            # 3-tier course auto-router & canonical course merging
│   ├── reranker.py                  # Stage 2 MiniLM cross-encoder + RRF + OOD short-circuit
│   ├── guardrails.py                # Tier 0 regex/PII + Tier 1A semantic intent router + Layer 2
│   ├── citation_verifier.py         # Grounding checks, NLI consensus & symbolic math guards
│   ├── multimodal_parser.py         # LiteParse + OCRia-nano-1.5, atomic tables & figure cropping
│   ├── mcp_web_search.py            # open-websearch MCP client for 2-stage CRAG fallback
│   ├── embedding_finetune_data.py   # Leakage-free triplet builder, hard negatives & CE margins
│   └── ingest_incremental.py        # Thread-safe live PDF/PPTX/DOCX ingestion & deletion
├── frontend/                        # React + TypeScript + Vite 3-page web app (Chat, Ingest, Dashboard)
├── scripts/
│   ├── start_ollama_gpu.ps1         # Local GPU Ollama launcher (RTX 3060)
│   ├── builders/                    # Dataset builders, LoRA/MarginMSE trainer & WiSE-FT merger
│   └── eval/                        # Benchmark runners, A/B evaluators & trace summarizers
├── evaluation/                      # Curated benchmark suites (120-Q retrieval, 60-Q multimodal & CRAG)
├── tests/                           # 248 backend unit/integration/adversarial tests
└── docs/                            # Technical reports & MCP setup guide
```

---

## Local Setup & Quickstart

### Prerequisites
- **Python 3.11+** (3.12 recommended)
- **Node.js 18+** (for the React frontend and optional `open-websearch` MCP server)
- **Ollama** installed locally with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`)

### 1. Install Dependencies
```powershell
# Create & activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .

# Install frontend dependencies
cd frontend
npm install
cd ..
```

### 2. Start the Full Stack (3 Terminals)

**Terminal 1 — Local GPU Ollama (`:11434`):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_ollama_gpu.ps1
# Or on non-Windows / standard Ollama installs:
# ollama serve
```

**Terminal 2 — FastAPI Backend (`http://127.0.0.1:8000`, Swagger at `/api/docs`):**
```powershell
.\.venv\Scripts\Activate.ps1
python -m api.server
```

**Terminal 3 — React + Vite Frontend (`http://localhost:5173`):**
```powershell
cd frontend
npm run dev
```

Open **`http://localhost:5173`** to use **Chat (`/`)**, **Ingest (`/ingest`)**, and the **Observability Dashboard (`/dashboard`)**.

### 3. Optional: Start the Custom MCP Server
Expose the RAG pipeline to Claude Desktop, Cursor, or any MCP client (see [docs/MCP_SETUP.md](docs/MCP_SETUP.md)):
```powershell
# Streamable HTTP mode (http://127.0.0.1:8002/mcp)
python -m mcp_servers.course_rag_server --transport streamable-http --port 8002

# Or stdio mode (for Claude Desktop / Cursor config)
python -m mcp_servers.course_rag_server --transport stdio
```

### 4. Run Automated Tests
```powershell
# Backend test suite (248 tests)
python -m unittest discover -s tests -p "test_*.py"

# Frontend typecheck, Vitest suite (14 tests), and production build
cd frontend
npm run typecheck
npm test
npm run build
```

### 5. Offline Indexing & Embedding Fine-Tuning (Optional)
```powershell
# Build local Qdrant index from raw files placed in materials/
python src/inventory_materials.py
python src/extract_materials.py
python src/chunk_materials.py
python src/prepare_index_chunks.py
python src/index_chunks.py

# Embedding fine-tuning pipeline (LoRA + Cross-Encoder MarginMSELoss)
python scripts/builders/build_finetune_dataset.py --chunks 2000 --query-style diverse --output-dir processed/finetune_v2 --direct-qdrant
python scripts/builders/finetune_bge_small.py --data-dir processed/finetune_v2 --lora --loss margin_mse --eval-steps 25 --early-stopping-patience 3
python scripts/eval/benchmark_finetuned_embedding.py --save-dashboard
```

---

## Documentation

- **Full Technical Report & Ablations:** [docs/RAG_SYSTEM_REPORT.md](docs/RAG_SYSTEM_REPORT.md)
- **Guardrail Architecture & Adversarial Audit:** [docs/GUARDRAIL_REPORT.md](docs/GUARDRAIL_REPORT.md)
- **MCP Server Setup Guide (Claude Desktop / Cursor):** [docs/MCP_SETUP.md](docs/MCP_SETUP.md)
- **Development Evaluation History:** [docs/DEVELOPMENT_EVALUATION_REPORT.md](docs/DEVELOPMENT_EVALUATION_REPORT.md)
