# Top-k evaluation and observability

## Theory

RAG takes a question through query embedding, vector search and passage selection, answer generation, and citation/relevance checks. Top-k is the maximum number of retrieved passages passed to answer generation. Increasing it can find more supporting evidence but can also add unrelated information, lengthen prompts, and increase checking time. In this project a source-selection heuristic may narrow those k passages before generation, so retrieved k is not always the number actually shown to the model.

Evaluate the layers separately:

1. **Retrieval**: compare the retrieved paths/pages with known evidence. Known-page hit@k is the fraction of questions with at least one labeled page in the returned k. Reciprocal rank is 1/rank of the first labeled page, or 0 if absent; MRR@k averages it. A hit does not show that every needed passage was found or that its text was correctly extracted. Labels are incomplete, so this is not full recall or precision.
2. **Generation**: independently review the delivered answer for correctness and completeness; a retrieval hit does not guarantee an answer. Score withheld answers as 0 for completeness, not as false statements, and report errors and abstentions separately.
3. **Citation checking**: check whether each factual claim is supported by the cited page and whether it fully answers the question. An LLM verifier is fallible; inspect the original PDF, especially mathematical notation.
4. **Latency and behavior**: record timings and failures per stage and observe the effect of k. Compare per-case values and multiple repeated runs; a single cold-start timing or one question is not a performance benchmark.

Use the development set to select candidate k values, then evaluate the chosen configuration once on the separate frozen held-out set. More retrieval hits alone do not prove better answers, and tuning on the held-out set would compromise its use as an independent check. Use a deliberate criterion (e.g., acceptable correctness and citation support, then smallest k that meets those targets within a latency budget) rather than declaring a universal best k.

Observability connects measurements to what happened. A trace groups one run; each span records a named stage, start time, duration, parent span, success/error status, and summarized inputs/outputs. A request can involve several subqueries and retries, so there may be multiple spans of the same kind. This implementation writes local JSON, not OpenTelemetry format and not an online dashboard. OpenTelemetry uses analogous traces and spans; this prototype can be replaced by an exporter later. JSON trace files do not automatically aggregate p50/p95 or model token use.

## Commands

Activate the existing environment from the project folder:

```powershell
.\.venv-gpu\Scripts\Activate.ps1
python evaluate_top_k.py --k 1 3 5 10 --trace
```

This runs actual search separately for each k because the candidate-pool size depends on k. It records all hits and known-page metrics in a new `experiments/top_k/<timestamp>/results.json`, and stores a trace under that run. It does not call the answer model or score answers. The run order and first model/index warmup can affect latency comparisons.

For a smaller answer comparison, after choosing candidates:

```powershell
python evaluate_top_k.py --k 5 10 --answers --trace
```

This may take tens of minutes with the local verifier. It uses the same interactive generation path for each case and k and creates `answer_review_k5.csv` and `answer_review_k10.csv`; fill in correctness and citation columns against the references and actual source pages. Then summarize each file with `python score_course_review.py <path-to-review.csv>`. Compare answer correctness, withheld/error counts, citation support and timings, not hit rate alone. The `results.json` contains questions, references, retrieved text and drafts, regardless of trace settings.

To observe one ordinary question:

```powershell
python ask_materials.py "What is Big O notation?" --course CS2040C --model qwen2.5:7b --trace
```

Open the printed `experiments/traces/...json` path. Look at `spans`: `retrieve` includes model loading and index checks; `retrieval` contains `query_embedding` and `vector_search`; `answer_from_sources` contains generation and verification spans. Parent durations include their child durations, so do not sum overlapping times. `duration_ms` is elapsed wall-clock time; it includes local model calls and possible waits. Trace status reports exceptions, not whether an answer is true. Use the existing answer warning and, in evaluation output, `answer_trace` to inspect verification decisions.

By default `--trace` stores text lengths and SHA-256 hashes, container counts/keys, primitive values, stage names and timings. Hashes are not anonymous for predictable text. The trace is written locally and is not sent to an external service. To record actual text in trace stage inputs/outputs, explicitly use `--trace-content` (which also enables tracing):

```powershell
python ask_materials.py "What is Big O notation?" --course CS2040C --model qwen2.5:7b --trace-content
```

Content traces can contain questions, course passages, answers and source paths. Protect and delete them according to your needs. Object instances such as the embedding client and Qdrant point objects are represented by their type rather than serialized; no network or system-wide telemetry is collected. Trace storage is opt-in and outside `materials/`.

## Balanced comparison and additional stage tracing

The balanced development-only evaluator rotates each question through k=3, 5, 10 in cyclic order; on a 12-question set each k appears four times in each position. Retrieval and generation are interleaved by question, so the same k is not always measured first or last. This controls position balance within this one run, but does not eliminate model warm-up, question order, drift or the need for repeated trials.

```powershell
python evaluate_balanced_top_k.py --dataset evaluation/course_starter_v1.json --k 3 5 10
python summarize_balanced_top_k.py experiments/top_k_balanced/<run-folder>
```

The evaluator saves `results.json` and a redacted `trace_checkpoint.json` after each completed case; its final trace is written under `traces/`. The summarizer can read a checkpoint for a partial run, but incomplete results must not be presented as a complete balanced comparison. Review the generated `answer_review_k*.csv` files against the cited evidence, and score them separately. The held-out set is not accepted by this evaluator.

Online spans include query-model loading, index validation and count checking, definition matching, evidence selection, query embedding, vector search, local generation and verification. Parent spans include children. Qdrant client opening and all internal selection/formatting work are not individually measured.

The offline inventory, extraction, chunking, token-safe preparation and indexing commands accept opt-in `--trace` or `--trace-content`. Indexing records model load, embedding batches and vector upsert batches as children of the overall indexing span. For example, `python index_chunks.py --device directml --gpu-id 0 --trace` will trace an actual indexing operation. Do not rerun a full preparation/indexing pipeline just to collect timings without accounting for its output and resumable index behavior. A top-k query experiment does not measure historical offline processing latency. All traces are written outside `materials/`; content tracing can store course text.
