# Course Materials RAG Pipeline

A fully local, privacy-preserving Retrieval-Augmented Generation (RAG) assistant over university course materials (`Y1S1`–`Y4S1`) with automatic course routing, hybrid dense+lexical reranking, layered guardrails, citation verification, and span-level observability.

## Project Structure

```text
├── pyproject.toml                  # PEP 621 project metadata & src/ layout config
├── README.md                       # Project overview & quickstart
├── requirements.txt                # Core dependencies
├── requirements-vector.txt         # Vector indexing dependencies
├── src/                            # Core RAG pipeline library (offline + online + guardrails)
│   └── api/                        # Persistent FastAPI backend (config, warm state, routes)
├── frontend/                       # React + TypeScript + Vite 3-page web app (Light/Dark)
├── scripts/                        # Runtime launcher, model downloaders, eval & dataset builders
│   ├── start_ollama_gpu.ps1        # Local Vulkan 29/29 GPU Ollama launcher
│   ├── eval/                       # Evaluation, scoring & trace summarization scripts
│   └── builders/                   # Development/claim-pair dataset builders
├── tests/                          # Unit & adversarial test suite (167 tests)
├── docs/                           # Consolidated reports & archived design notes
│   ├── RAG_SYSTEM_REPORT.md        # Main end-to-end technical report
│   ├── GUARDRAIL_REPORT.md         # Guardrail design & adversarial audit
│   ├── MENTOR_REVIEW_CHEATSHEET.md # Quick presentation talking points
│   └── archive/                    # Historical stage & evaluation notes
├── evaluation/                     # Evaluation datasets (dev & frozen held-out)
├── experiments/                    # Evaluation runs, traces, audit logs & verified cache
├── indexes/                        # Local Qdrant vector store (56,245 chunks)
├── materials/                      # Raw course materials
├── models/                         # Local Ollama runtime, GGUF models, ONNX embedder & NLI
└── processed/                      # Extracted documents & chunked JSONLs
```

## Quickstart

Activate the project virtual environment (`.venv-gpu`):

```powershell
.\.venv-gpu\Scripts\Activate.ps1
```

Start the local GPU-offloaded Ollama runtime and ask a question (no `--course` required):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_ollama_gpu.ps1
python src/ask_materials.py "What is the Big-O notation?" --model qwen2.5:7b --trace
```

Start the persistent FastAPI backend (`http://127.0.0.1:8000`, Swagger UI at `/api/docs`):

```powershell
python -m api.server
```

Start the React + TypeScript + Vite frontend (`http://127.0.0.1:5173`):

```powershell
cd frontend
npm run dev
```

Run the full test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Offline Preparation Pipeline

To rebuild the pipeline from raw course materials:

```powershell
python src/inventory_materials.py
python src/extract_materials.py
python src/chunk_materials.py
python src/inventory_materials.py --output processed/inventory_refined
python src/prepare_index_chunks.py
python src/index_chunks.py --device directml --gpu-id 1
```

## Documentation

- **End-to-End System Report:** [docs/RAG_SYSTEM_REPORT.md](docs/RAG_SYSTEM_REPORT.md)
- **Guardrail Audit Report:** [docs/GUARDRAIL_REPORT.md](docs/GUARDRAIL_REPORT.md)
- **Mentor Review Cheatsheet:** [docs/MENTOR_REVIEW_CHEATSHEET.md](docs/MENTOR_REVIEW_CHEATSHEET.md)
- **Archived Stage Docs:** `docs/archive/` (`INVENTORY.md`, `EXTRACTION.md`, `CHUNKING.md`, `INDEXING.md`, `ANSWERING.md`, `TOP_K_OBSERVABILITY.md`, etc.)
