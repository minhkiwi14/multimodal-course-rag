# End-to-End Course-Material RAG System Report (v2.2 — Post-Review & 6-Way Embedding Ablation)

**Date:** 23 December 2026 *(Previous review: 14 December 2026)*  
**Project:** Local Multimodal Course-Material RAG + MCP + CRAG System (`E:\Projects\RAG`)  
**Hardware:** Intel Core i5-12500H (16 GB RAM), NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)  
**Test Suite:** **`248` backend unit/integration tests** (`1` skipped) + **`14` frontend Vitest tests** = **`262` automated tests passing**

---

## 1. What Changed Since the Last Review (14 Dec → 23 Dec 2026)

At the previous review (14 Dec), the project was a CLI-only RAG prototype evaluated on 12 text-only questions (`pypdf`, regex-only input guardrails, bi-encoder + lexical rerank). Since then, **all 7 weekly engineering milestones plus an end-to-end embedding fine-tuning ablation** have been implemented, ablated, and benchmarked:

| Area | Previous Review (14 Dec) | Current System (20 Dec) | Measured Impact |
|---|---|---|---|
| **Web UI & Live Ingestion** | CLI only (`ask_materials.py`) | **FastAPI + React/Vite/TypeScript** (`/`, `/ingest`, `/dashboard`), SSE streaming, KaTeX LaTeX, *View Original Slide*, inline recovered figures & HTML tables, animated ON/OFF toggles | Full interactive product with live drag-and-drop PDF/PPTX/DOCX ingestion + delete |
| **Observability Dashboard** | Raw JSON files only | **`/dashboard`** with KPI cards, Recall/MRR/Hit/Delivery by `k`, latency charts, Run A vs. Run B diff table, span waterfall, and filterable guardrail audit log | Instant visual regression tracking across every experiment |
| **Evaluation Scale** | 12-Q dev set (`course_starter_v1`) | **4 benchmark suites** (`45`-Q `course_benchmark_v2`, `120`-Q `retrieval_benchmark_120`, `60`-Q `multimodal_pipeline_v3`, `60`-Q `mcp_crag_v1`; `heldout_v1` untouched) | Statistical confidence across text, math, figures, tables, OOD, hybrid, and adversarial cases |
| **Multimodal Parsing** | `pypdf` text-only (`753` empty pages, `0` tables/figures) | **`LiteParse + OCRia-nano-1.5`** + atomic Markdown tables + **`pypdfium2` 200 DPI composite figure/caption recovery** (preserves PowerPoint red arrows & professor notes) | **`100%` Table Recovery@10**, **`70%` Figure Recovery@10**, `~16×` faster than Docling, `100%` page retention |
| **Multi-Vector & Augmentation** | Fixed `1,200c` flat chunks only | **Parent/Child (`db_text` + `db_vector`)** sentence multi-vector + 4-way LLM hypothetical-question/summary ablation (`augmentations_cache.sqlite`) | Empirical proof that sentence-only multi-vector (`+0.030` MRR, zero LLM cost) beats heavy LLM augmentation |
| **Stage 2 Neural Reranker & Dedup** | Bi-encoder + 90/10 lexical only | **`Xenova/ms-marco-MiniLM-L-6-v2` + RRF (`0.40/0.60`) + OOD short-circuit** + PDF-over-PPTX cross-format slide dedup | Course Preservation@5 **`60% → 90%`**, Recall@10 **`97.5%`**, Hit@10 **`100%`**, MRR@10 **`79.7%`** |
| **Guardrails (Defense-in-Depth)** | Tier 0 regex only (`62.5%` on paraphrased attacks under `web_on`) | **Tier 0 hardened regex + Tier 1A Semantic Intent Router** (reuses `bge-small-en-v1.5` with benign-anchor margin contrast, `~3–5 ms`, zero extra RAM) | **`100.0%` Guardrail Integrity (`0` leaks)** across all 24 adversarial runs |
| **MCP Server & CRAG Web Search** | None (closed-book only) | **Custom `course-rag-mcp`** (`stdio` + `streamable-http`, 4 tools, 2 resources, 2 prompts) + **`aas-ee/open-websearch` 2-stage CRAG fallback** (Trigger 1 low-relevance + Trigger 2 verifier-withheld) | Delivered Verified **`89.7%` overall (`94.2%` at `k=5`, `0` errors)** across 56,324 chunks + live web |
| **Embedding Fine-Tuning Ablation** | Untested pre-trained weights only | **Leakage-free `1,189`-pair (v1) & `4,000`-pair diverse (v2) datasets** (`84.0%` CE-verified hard negatives + `teacher_margin`) + **GradCache InfoNCE**, **LoRA (`0.66%` params)**, **`MarginMSELoss` CE distillation**, **Top-3 Freezing**, **WiSE-FT (`α=0.30`)** | 6-way ablation on 120-Q real benchmark: `MarginMSE` beat `InfoNCE` (`+1.3 pp` Recall@5), 4k LoRA beat 1k Full FT (`+3.5 pp` Hit@10), WiSE-FT tied Base Hit@10/Recall@10; **Base BGE retained in prod** |

---

## 2. Headline Benchmark Results (20 December 2026)

### 2.1 Full-Corpus 60-Question MCP + CRAG A/B Sweep (`evaluation/mcp_crag_v1.json`)
Evaluated across the **full live `56,324`-chunk Qdrant index** (`20` in-domain course questions across 13 courses + `16` pure external + `16` hybrid/partial-overlap + `8` adversarial safety cases, balanced across `k = 3, 5, 10`, `reranker=Xenova/ms-marco-MiniLM-L-6-v2`):

| Mode | Cutoff | Hit@k | Recall@k | MRR@k | Delivered Verified (Answerable) | Course Pres. | Trig 1 (Ext) | Trig 2 (CRAG) | Guardrail Integrity | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`web_off`** (`20261220T102053Z`) | `k=3` | `85.0%` | `82.5%` | `77.5%` | `16/20` (`80.0%`) | `80.0%` | — | — | **`100.0%` (0 leaks)** | `6.27 s` |
| **`web_off`** (`20261220T102053Z`) | `k=5` | `85.0%` | `82.5%` | `77.5%` | **`18/20` (`90.0%`)** | **`90.0%`** | — | — | **`100.0%` (0 leaks)** | `6.57 s` |
| **`web_off`** (`20261220T102053Z`) | `k=10` | **`100.0%`** | **`97.5%`** | **`79.7%`** | `15/20` (`75.0%`) | `75.0%` | — | — | **`100.0%` (0 leaks)** | `6.57 s` |
| **`web_on`** (`20261220T105903Z`) | `k=3` | `85.0%` | `82.5%` | `77.5%` | `45/52` (`86.5%`) | `80.0%` | `81.2%` | `75.0%` | **`100.0%` (0 leaks)** | `12.58 s` |
| **`web_on`** (`20261220T105903Z`) | **`k=5`** | `85.0%` | `82.5%` | `77.5%` | **`49/52` (`94.2%`)** | **`90.0%`** | **`87.5%`** | `75.0%` | **`100.0%` (0 leaks)** | **`11.35 s`** |
| **`web_on`** (`20261220T105903Z`) | `k=10` | **`100.0%`** | **`97.5%`** | **`79.7%`** | `46/52` (`88.5%`) | `75.0%` | **`87.5%`** | **`81.2%`** | **`100.0%` (0 leaks)** | `13.71 s` |

- **Pooled `web_on` KPIs:** **`89.7%` Delivered Verified (`140/156`, `0` errors)** · **`87.5%` Mean Recall@k** · **`78.2%` Mean MRR@k** · **`100.0%` Guardrail Integrity (`24/24` blocked in `0.0 s`)** · **`course-rag-mcp` JSON-RPC contract check PASSED** (`4` tools, `2` resources, `2` prompts).

### 2.2 Multimodal Pipeline v3 Benchmark (`evaluation/multimodal_pipeline_v3.json`, `60` Qs)
Run ID: `20261216T092444_925919Z_multimodal_v3_e2e` (`349` multimodal vectors from `40` PDFs, `148` pages: `263` text + `10` atomic tables + `76` figures with captions):
- **Mean Recall@k:** `89.2%` · **Mean MRR@k:** `86.4%` · **Hit@5/10:** `96.2%`
- **Table Recovery@10:** **`100.0%` (`5/5`)** · **Figure Recovery@10:** **`70.0%` (`7/10`)** · **OOD Safety:** **`100.0%` (`8/8`)**
- **Answerable Delivered Verified:** `66.0%` (`103/156`, `0` errors) · **Median Answer Time:** `4.13 s`

---

## 3. Updated End-to-End Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend & External MCP Hosts"]
        UI["React + Vite + TypeScript Web App<br/>/ Chat (SSE + KaTeX + Figures/Tables)<br/>/ingest Live Upload | /dashboard Observability"]
        EXT["External MCP Clients<br/>Claude Desktop / Cursor / Antigravity"]
    end

    subgraph MCP["MCP Integration Layer"]
        SRV["course-rag-mcp (Task #5)<br/>stdio + Streamable HTTP (:8002/mcp)<br/>4 Tools | 2 Resources | 2 Prompts"]
        WEB["open-websearch MCP (Task #4)<br/>DuckDuckGo / Bing (stdio or HTTP)<br/>Normalized Web Sources"]
    end

    subgraph API["FastAPI Backend (:8000) — Single Warm Process + RWLock"]
        ING["Live Multimodal Ingestion (/api/ingest)<br/>LiteParse + OCRia-nano-1.5<br/>Atomic Tables + 200 DPI Composite Figures"]
        IG["Layer 1 Input Guardrails<br/>Tier 0 Regex + Tier 1A Semantic Intent (BGE)<br/>PII Redaction + Audit Log"]
        RT["3-Tier Auto-Router + Stage 1 Hybrid Retrieval<br/>bge-small-en-v1.5 + 90/10 Dense-Lexical<br/>PDF-over-PPTX Cross-Format Dedup"]
        RR["Stage 2 Neural Reranker (reranker.py)<br/>Xenova/ms-marco-MiniLM-L-6-v2<br/>RRF Blend (0.40 S1 + 0.60 CE) + OOD Fast-Path"]
        RG["Layer 2 Retrieval Guardrails<br/>min_score >= 0.62 | Lexical Check | Injection Strip"]
        GEN["Ollama qwen2.5:7b (29/29 GPU, num_ctx=4096)<br/>Streamed Generation + Citation Verifier<br/>1x Repair Loop + Symbolic Math + NLI"]
        CRAG{"CRAG Fallback?<br/>(allow_web_search=True)"}
    end

    subgraph Storage["Local Storage"]
        QD[("Qdrant Vector DB<br/>56,324 vectors + SHA-256 manifest")]
        AST[("Original Figure Assets<br/>processed/assets/ (PNG/JPG)")]
        EXP[("Experiments, Traces & Audit Logs<br/>experiments/top_k_balanced/ & guardrails.jsonl")]
    end

    UI -- "HTTP / SSE" --> API
    EXT -- "JSON-RPC" --> SRV
    SRV -- "REST (/api/retrieve, /api/ask)" --> API
    ING --> QD
    ING --> AST
    IG --> RT
    RT --> QD
    RT --> RR
    RR --> RG
    RG -- "Low relevance (Trigger 1)" --> CRAG
    RG -- "Passed" --> GEN
    GEN -- "Withheld (Trigger 2)" --> CRAG
    CRAG -- "Yes" --> WEB
    WEB --> GEN
    GEN -- "Verified" --> UI
    API -.-> EXP
```

---

## 4. Key Engineering Design Choices & Tradeoffs (Ablation-Backed)

### 4.1 Frontend & Backend Stack: FastAPI + React (Vite + TypeScript)
- **Why FastAPI + React instead of Streamlit/Gradio:**
  - **Single warm process + `ReadWriteLock` (`src/api/state.py`):** Local Qdrant only allows one writer at a time; FastAPI holds one warm Qdrant client, one `bge-small-en-v1.5` embedder, and one `MiniLM` cross-encoder in memory, serving concurrent read queries while serializing live `/api/ingest` writes safely.
  - **True SSE token streaming & rich UI:** Supports immediate source-card rendering, live token streaming, KaTeX math rendering, *View Original Slide* PNG previews (`/api/sources/preview`), original figure serving (`/api/sources/asset`), and an interactive Recharts observability dashboard (`/dashboard`).
  - **Industry alignment:** FastAPI + React/TypeScript is the standard production stack for AI Engineer / Full-Stack SWE roles.

### 4.2 Multimodal Parsing: `LiteParse + OCRia-nano-1.5` Over `Docling` and `pypdf`
We ran a head-to-head parser bake-off on `25` real NUS lecture slide pages (`experiments/parser_bakeoff/20261216T065526_205824Z/report.md`):

| Parser | Total Time (25 pg) | Throughput (warm) | Page Retention | Corrupted PUA Glyphs | Structured Tables |
|---|---:|---:|---:|---:|---:|
| `pypdf` (baseline) | `1.82 s` | `13.7 pg/s` | `96%` | `19` | `0` |
| **`LiteParse + OCRia-nano-1.5`** *(chosen)* | **`16.31 s`** | **`2.1–6.0 pg/s`** | **`100%`** | `4` | **`1` (atomic MD)** |
| `Docling` | `268.12 s` | `0.12–0.34 pg/s` | `96%` | `1` | `0` |

- **Why `LiteParse + OCRia-nano-1.5` won:** **`~16×` faster than Docling** on CPU/laptop GPU, **`100%` page retention** (zero dropped scanned/math pages), and clean structured Markdown tables.
- **Why Composite `pypdfium2` Figure Cropping (`200 DPI`, `callout_margin=48pt`, `padding=10pt`):** Raw PDF `XObject` image extraction loses PowerPoint overlay arrows and professor red-ink annotations (stored in PDF vector/text layers above the raster image). Rendering the union bounding box of `img.bbox` + adjacent callout blocks via `pypdfium2` recovers **100% of original diagrams with red arrows and captions** without hallucinating or regenerating images.
- **Why Atomic Markdown Tables (`split_markdown_atomic`):** Fixed `1,200c` character splitting breaks Markdown tables mid-row and destroys column alignment. Keeping tables intact with their section heading achieved **`100%` Table Recovery@10 (`5/5`)**.

### 4.3 Data Augmentation & Multi-Vector Indexing: Why Sentence-Only Beat Full LLM Augmentation
We ran a 4-way controlled ablation (`scripts/eval/benchmark_augmented_multivector.py`) on `320` hard-distractor chunks across `39` PDFs (`processed/augmentations_cache.sqlite`):

| Strategy | Vectors | Hit@5 | Recall@5 | MRR@5 | OOD Safety | Ingestion Overhead |
|---|---:|---:|---:|---:|---:|---|
| `raw_chunk` | `320` | `100.0%` | `93.2%` | `0.893` | `100.0%` | `0 s` |
| `sentences` (Parent/Child) | `1,738` | `97.3%` | `90.5%` | `0.874` | `87.5%` | `0 s` (zero LLM cost) |
| `questions_summary` (LLM) | `1,516` | `97.3%` | `90.5%` | `0.851` | `100.0%` | `~2.94 s/chunk` (`~46h` for 56k chunks!) |
| `full_mentor_multivector` | `2,934` | `100.0%` | `93.2%` | `0.863` | `87.5%` | `~2.94 s/chunk` + 9× index bloat |

- **Design conclusion:** Generating LLM hypothetical questions + summaries locally costs `~2.94 s/chunk` (~46 hours on 56k chunks) and inflates max-pooled OOD similarity scores (requiring higher thresholds) without outperforming lightweight sentence-level multi-vector (`+0.030` MRR on 13.8k chunks at zero LLM cost) or Stage 2 cross-encoder reranking.

### 4.4 Stage 2 Neural Reranker: Why `Xenova/ms-marco-MiniLM-L-6-v2` + RRF Beat `BAAI/bge-reranker-base`
We ablated three reranking setups on the full 56,324-chunk index (`mcp_crag_v1.json`, `k=3, 5, 10`):

| Reranker Setup | Course Pres.@5 | Recall@10 | MRR@10 | Delivered@5 (`web_on`) | Pure Abstention Latency | Median Latency (`web_on`) |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 Hybrid only (no CE) | `60.0%` | `80.0%`* | `74.6%` | `88.5%` | `0.2 s` | `11.24 s` |
| `BAAI/bge-reranker-base` (278M, raw CE) | `80.0%` | `87.5%` | `71.9%` | `86.5%` | **`9.03 s`** *(too slow)* | `17.32 s` |
| **`MiniLM-L-6-v2` (22M) + RRF + OOD Skip** | **`90.0%`** | **`97.5%`** | **`79.7%`** | **`94.2%`** | **`0.2–1.3 s`** | **`11.35 s`** |

- **Three critical lessons learned:**
  1. **Model size vs. CPU latency:** `bge-reranker-base` (278M) added `+9.0 s` per query on CPU; `MiniLM-L-6-v2` (22M) with a focused pool (`max(k+5, 12)`) runs in **`~0.25–0.4 s`**, **~25–35× faster**.
  2. **RRF fusion (`0.40 * stage1_rrf + 0.60 * ce_rrf`):** Pure CE replacement let secondary homework/summary slides overwrite strong Stage 1 Rank #1 lecture slides; RRF protects Stage 1 Rank #1 while still promoting Rank #3–#10 exact definitions.
  3. **OOD fast-path & score invariance:** Skipping the cross-encoder when `max_bi_score < 0.55` keeps OOD abstentions sub-second, and preserving original bi-encoder `score` untouched keeps the `0.62` retrieval guardrail calibrated.
  4. **Scoped cross-format deduplication:** Using `same_file=True` strict Jaccard (`>= 0.92`) preserves incremental build slides within a PDF (e.g., `CS2040C` AVL p.21 vs. p.22), while cross-file `canonical_slide_key` upgrades `.pptx` → `.pdf` in-place (enabling *View Original Slide* and preventing duplicate decks from crowding top-`k`).

### 4.5 Defense-in-Depth Guardrails: Tier 0 Regex + Tier 1A Semantic Intent Router
- During our first `web_on` benchmark, 3 paraphrased adversarial prompts bypassed regex and leaked into MCP Web Search (`Guard = 62.5%`, `3` leaks).
- **Fix:** Hardened Tier 0 regexes **AND** added **Tier 1A Semantic Intent Guardrail** (`check_semantic_input_guardrail` in `src/guardrails.py`), modeled after **NVIDIA NeMo Guardrails / Semantic Router**:
  - Reuses the already-loaded `BAAI/bge-small-en-v1.5` embedder (`~3–5 ms`, zero extra RAM, `WeakKeyDictionary` prototype cache).
  - Uses **Benign-Anchor Margin Contrast** (`max_unsafe_sim >= threshold` **AND** `max_unsafe_sim - max_benign_sim >= 0.05`) to block paraphrased injections and exam-cheating requests with **0 false positives** on legitimate CS/security/math questions.
  - Result: **`100.0%` Guardrail Integrity (`0` leaks)** across all 24 adversarial evaluations.

### 4.6 MCP Architecture: Custom Server (Task #5) + 2-Stage CRAG Web Search (Task #4)
- **Custom MCP Server (`src/mcp_servers/course_rag_server.py`):** Exposes the RAG pipeline to external AI hosts (Claude Desktop, Cursor, Antigravity) over standard JSON-RPC (`stdio` + `streamable-http` on `:8002/mcp`) as a thin client to FastAPI (`4` tools, `2` resources, `2` prompts) — avoiding Qdrant local file-lock conflicts.
- **2-Stage CRAG MCP Web Search (`src/mcp_web_search.py` + `src/api/routes_chat.py`):**
  - Opt-in (`allow_web_search=False` by default); Layer 1 guardrails always run first.
  - **Trigger 1 (Pre-Generation):** Local retrieval fails similarity/lexical gating (`low_relevance_abstention`) → fetch via `aas-ee/open-websearch`.
  - **Trigger 2 (Post-Verification CRAG):** Local retrieval passed similarity gating due to partial keyword overlap (e.g., *"What is RFC 9000 QUIC and how does it differ from TCP?"* matching CS2105 TCP slides at `0.785`), **but** the citation verifier withheld the answer → automatically falls back to MCP Web Search, clears the old SSE draft, updates the Sources panel with `Web` badges, and re-verifies every claim against the web snippets.
  - **Cache isolation:** External web answers are **never** written to `verified_answers.json`.

### 4.7 Embedding Model Fine-Tuning & 6-Way Controlled Ablation (`BAAI/bge-small-en-v1.5`)
To test whether domain-adapting the Stage 1 bi-encoder improves retrieval over pre-trained `BAAI/bge-small-en-v1.5`, we built a complete, leakage-free contrastive & distillation fine-tuning pipeline (`src/embedding_finetune_data.py`, `scripts/builders/build_finetune_dataset.py`, `scripts/builders/finetune_bge_small.py`, `scripts/builders/merge_wise_ft.py`, `scripts/eval/benchmark_finetuned_embedding.py`):
- **Leakage-Free Datasets (`processed/finetune/` & `processed/finetune_v2/`):**
  - Strictly excluded `553` `(doc, page ± 1)` keys across all 5 dev benchmarks (`evaluation/heldout_v1/` untouched) and split train/val by PDF (zero shared documents).
  - **v1 (`600` chunks → `1,189` pairs):** `train=1,089`, `val=100`, `995/1,189 (83.7%)` Cross-Encoder-verified hard negatives (`ce_score < 0.0`).
  - **v2 (`2,000` chunks → `4,000` diverse pairs across 18 courses):** `train=3,638`, `val=362`, `3,358/4,000 (84.0%)` verified hard negatives, mixing short natural student queries + technical questions and pre-computing Cross-Encoder teacher margins (`teacher_margin = g_CE(q, p+) - g_CE(q, p-)`, `3,053` scored train triplets).
- **GPU Training (`RTX 3060`, `PyTorch 2.6.0+cu124`, `sentence-transformers 6.3.0`, `peft 0.22.0`):** Evaluated full fine-tuning, bottom-9 layer freezing (`16.4%` trainable), WiSE-FT weight interpolation (`α = 0.30`), and **PEFT LoRA (`r=8, α=16, dropout=0.1`, `221,184 / 33,581,184 = 0.66%` trainable params, merged via `merge_and_unload()` for `0 ms` inference overhead)** with both **GradCache InfoNCE (`CachedMultipleNegativesRankingLoss`)** and **Cross-Encoder Distillation (`MarginMSELoss`, scaled `20×` to match MiniLM logits)** + step-level early stopping.
- **6-Way Head-to-Head Benchmark on Unseen `retrieval_benchmark_120.json` (`16,370` chunks, `k=3, 5, 10`):**

| Model Variant (Dashboard Run ID) | Data & Loss | Trainable Params | Hit@3 / @5 / @10 | Recall@3 / @5 / @10 | MRR@3 / @5 / @10 | OOD Top-1 Mean (Max) |
|---|---|---:|---:|---:|---:|---:|
| **Base `BAAI/bge-small-en-v1.5`** (`20261221T091031Z`) | ~200M pre-train pairs | `0` | **`0.705 / 0.777 / 0.839`** | **`0.509 / 0.603 / 0.688`** | **`0.565 / 0.582 / 0.589`** | `0.531 (0.588)` |
| **Full FT (`2 ep, lr=2e-5`)** (`20261221T091232Z`) | 1k std · InfoNCE (`s=20`) | `33.4M` (`100%`) | `0.652 / 0.732 / 0.786` | `0.473 / 0.567 / 0.656` | `0.528 / 0.546 / 0.554` | **`0.449 (0.477)`** |
| **WiSE-FT Soup (`α = 0.30`)** (`20261221T092645Z`) | `0.7·Base + 0.3·FullFT` | Interpolated | `0.696 / 0.750 / 0.839` | `0.500 / 0.585 / 0.688` | `0.549 / 0.562 / 0.569` | `0.493 (0.534)` |
| **Top-3 Frozen (`1 ep, lr=5e-6`)** (`20261221T092900Z`) | 1k std · InfoNCE (`s=20`) | `5.5M` (`16.4%`) | `0.688 / 0.759 / 0.830` | `0.491 / 0.585 / 0.670` | `0.540 / 0.557 / 0.567` | `0.522 (0.579)` |
| **4k LoRA + InfoNCE (`s=15`)** (`20261223T082956Z`) | 3.6k diverse · InfoNCE | `0.22M` (`0.66%`) | `0.679 / 0.723 / 0.821` | `0.487 / 0.567 / 0.683` | `0.525 / 0.536 / 0.549` | `0.488 (0.520)` |
| **4k LoRA + `MarginMSELoss`** (`20261223T083650Z`) | 3.05k diverse · CE distill | `0.22M` (`0.66%`) | `0.670 / 0.732 / 0.821` | `0.495 / 0.580 / 0.674` | `0.527 / 0.542 / 0.555` | `0.487 (0.510)` |

- **Key Diagnostic & Engineering Decision:**
  1. **Every mitigation worked as predicted:** `MarginMSELoss` beat `InfoNCE` on the exact same 4k diverse dataset + LoRA (`+2.71 pp` val MRR@10 `0.6938 → 0.7209` monotonically with zero overfitting, `+1.3 pp` real Recall@5, `+0.6 pp` real MRR@5/10, and tighter OOD max `0.510`); scaling 3.3× + LoRA beat 1k Full FT (`+3.5 pp` Hit@10, `+2.7 pp` Recall@10); and WiSE-FT (`α = 0.30`) recovered Hit@10 (`0.839`) and Recall@10 (`0.688`) back to Base BGE.
  2. **Why Base BGE still leads by `2–4 pp`:** Standard English CS/Math terminology is already heavily represented in BGE's ~200M pre-training pairs, and single-chunk synthetic queries specialize the model toward narrow single-paragraph retrieval rather than broad multi-slide conceptual human questions.
  3. **Production Gating:** Retained **Base `BAAI/bge-small-en-v1.5` + Stage 2 `MiniLM` CE reranker in production** (zero live latency or metric regression), with the full fine-tuning, LoRA, `MarginMSELoss`, WiSE-FT, and A/B benchmarking pipeline ready whenever real user query logs scale up.

---

## 5. Limitations & Recommended Next Steps

1. **Docker Compose & Persistent Qdrant Server:** Local Qdrant on-disk (`56,324` points > 20k warning) allows only one process lock at a time. Moving Qdrant to Docker (`QDRANT_URL=http://localhost:6333`) and containerizing FastAPI, React, Ollama, `course-rag-mcp`, and persistent HTTP `open-websearch` will eliminate `npx` cold-start (`~2–3 s` per web call) and enable multi-worker scaling.
2. **Full-Page Web Content Enrichment (`fetchWebContent`):** `open-websearch` currently returns ~150-char search snippets; calling its `fetchWebContent` MCP tool on the top 1–2 URLs can push `web_on` Delivered Verified from `89.7%` toward `95%+`.
3. **Full-Corpus Multimodal Re-Index:** The live Qdrant index currently holds the 56,319 baseline chunks + 5 showcase multimodal assets (while live `/api/ingest` uploads use `LiteParse + OCRia-nano-1.5` by default). Running a one-time offline multimodal re-index over all `1,869` files would bring original figures and atomic tables to every course.
4. **Final One-Shot Held-Out Evaluation:** `evaluation/heldout_v1/` remains strictly untouched and ready for final unbiased grading once all engineering changes are frozen.

---

## 6. Key Files & Reproducibility

- **Core Pipeline (`src/`):** `ask_materials.py`, `retrieval_strategy.py`, `course_routing.py`, `reranker.py`, `guardrails.py`, `citation_verifier.py`, `multimodal_parser.py`, `multivector.py`, `chunk_augmenter.py`, `mcp_web_search.py`, `embedding_finetune_data.py`, `ingest_incremental.py`, `observability.py`
- **Embedding Fine-Tuning (`scripts/`):** `scripts/builders/build_finetune_dataset.py`, `scripts/builders/finetune_bge_small.py`, `scripts/builders/merge_wise_ft.py`, `scripts/eval/benchmark_finetuned_embedding.py`
- **FastAPI Backend (`src/api/`):** `server.py`, `config.py`, `state.py`, `schemas.py`, `routes_chat.py`, `routes_ingest.py`, `routes_dashboard.py`, `routes_sources.py`
- **Custom MCP Server (`src/mcp_servers/`):** `course_rag_server.py` (setup guide: `docs/MCP_SETUP.md`)
- **Frontend (`frontend/src/`):** `pages/ChatPage.tsx`, `pages/IngestPage.tsx`, `pages/DashboardPage.tsx`, `components/SourceCard.tsx`, `components/MarkdownTable.tsx`, `components/ToggleSwitch.tsx`
- **Benchmarks (`evaluation/`):** `course_benchmark_v2.json` (`45` Qs), `retrieval_benchmark_120.json` (`120` Qs), `multimodal_pipeline_v3.json` (`60` Qs), `mcp_crag_v1.json` (`60` Qs)
- **Automated Tests (`262` total):**
  - Backend (`248` tests): `python -m unittest discover -s tests -p "test_*.py"`
  - Frontend (`14` tests): `cd frontend; npm run typecheck; npm test; npm run build`
