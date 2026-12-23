"""Leakage-free training dataset & hard-negative mining pipeline for embedding fine-tuning.

Generates ``(query, positive, hard_negative)`` triplets for fine-tuning ``BAAI/bge-small-en-v1.5``
on university course materials while strictly preventing data leakage:
  1. Excludes all evidence pages (+-neighbor_window) from every dev/eval benchmark JSON
     (and NEVER reads or accesses ``evaluation/heldout_v1/``).
  2. Uses stratified round-robin sampling across courses with a per-document cap.
  3. Generates self-contained student questions via local Ollama (cached in SQLite).
  4. Mines hard negatives via bi-encoder similarity + Cross-Encoder false-negative filtering
     (``Xenova/ms-marco-MiniLM-L-6-v2``, keeping confusing near-misses with ``ce_score < 0.0``).
  5. Splits ``train`` and ``val`` strictly by **document** (zero slide-deck overlap).
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from course_routing import normalize_course_code
from guardrails import clean_pdf_glyphs
from retrieval_strategy import low_information, near_duplicate, signature

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Explicit allowlist of dev/eval benchmark JSONs to exclude from training.
# NEVER include or read `evaluation/heldout_v1/`.
DEV_BENCHMARK_FILES = (
    "course_starter_v1.json",
    "course_benchmark_v2.json",
    "retrieval_benchmark_120.json",
    "multimodal_pipeline_v3.json",
    "mcp_crag_v1.json",
)

DEFAULT_TARGET_COURSES = (
    "CS1231S", "MA1521", "CS2100", "MA1522", "CS2030", "CS2040C",
    "CS2105", "CS2106", "CS2107", "CS3235", "MA3220", "CS4243",
    "CS4248", "DSA2101", "PC1201", "ST2334", "MA2104", "MA2108",
)


def _norm_path(path_str: str | None) -> str:
    return str(path_str or "").replace("\\", "/").strip().casefold()


def collect_eval_exclusions(
    eval_dir: Path,
    *,
    neighbor_window: int = 1,
    benchmark_files: tuple[str, ...] = DEV_BENCHMARK_FILES,
) -> set[tuple[str, int]]:
    """Collect (normalized_relative_path, page) pairs (+-neighbor_window) from dev benchmarks.

    Never touches ``evaluation/heldout_v1/``.
    """
    excluded: set[tuple[str, int]] = set()
    for fname in benchmark_files:
        fpath = eval_dir / fname
        if not fpath.is_file():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        for case in data.get("cases", []):
            for ev in case.get("evidence", []):
                rel = _norm_path(ev.get("path"))
                unit = ev.get("unit_number")
                if not rel or unit is None:
                    continue
                base_unit = int(unit)
                for offset in range(-neighbor_window, neighbor_window + 1):
                    if base_unit + offset >= 1:
                        excluded.add((rel, base_unit + offset))
    return excluded


def is_eligible_training_chunk(
    chunk: dict[str, Any],
    excluded_pages: set[tuple[str, int]],
    *,
    min_chars: int = 180,
    max_chars: int = 1400,
) -> bool:
    """Return True if a chunk is substantive, clean, and strictly outside eval evidence pages."""
    text = clean_pdf_glyphs(str(chunk.get("text") or "")).strip()
    if len(text) < min_chars or len(text) > max_chars:
        return False
    if low_information(text):
        return False
    labels = str(chunk.get("labels") or "").casefold()
    if "exam" in labels:
        return False
    rel = _norm_path(chunk.get("relative_path"))
    unit = chunk.get("unit_number")
    if unit is not None and (rel, int(unit)) in excluded_pages:
        return False
    return True


def stratified_sample_chunks(
    chunks: list[dict[str, Any]],
    excluded_pages: set[tuple[str, int]],
    *,
    total_chunks: int = 600,
    max_per_doc: int = 8,
    seed: int = 42,
    target_courses: tuple[str, ...] | None = DEFAULT_TARGET_COURSES,
) -> list[dict[str, Any]]:
    """Round-robin stratified sample of eligible chunks across courses with a per-doc cap."""
    rng = random.Random(seed)
    allowed = {normalize_course_code(
        c) for c in target_courses} if target_courses else None

    by_course: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        course = normalize_course_code(chunk.get("course"))
        if not course:
            continue
        if allowed is not None and course not in allowed:
            continue
        if not is_eligible_training_chunk(chunk, excluded_pages):
            continue
        by_course[course].append(chunk)

    for course_list in by_course.values():
        rng.shuffle(course_list)

    course_order = sorted(by_course.keys())
    cursors = {c: 0 for c in course_order}
    doc_counts: dict[str, int] = defaultdict(int)
    selected: list[dict[str, Any]] = []

    while len(selected) < total_chunks:
        progressed = False
        for course in course_order:
            if len(selected) >= total_chunks:
                break
            pool = by_course[course]
            while cursors[course] < len(pool):
                cand = pool[cursors[course]]
                cursors[course] += 1
                doc_key = _norm_path(cand.get("relative_path"))
                if doc_counts[doc_key] >= max_per_doc:
                    continue
                doc_counts[doc_key] += 1
                selected.append(cand)
                progressed = True
                break
        if not progressed:
            break

    return selected


def _parse_questions_json(raw: str, max_questions: int) -> list[str]:
    text = (raw or "").strip()
    # Extract JSON object or array even if wrapped in markdown fences
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if match:
        try:
            parsed = json.loads(match.group(1))
            items = parsed.get("questions", []) if isinstance(
                parsed, dict) else parsed
            if isinstance(items, list):
                cleaned = [
                    " ".join(str(q).split()).strip()
                    for q in items
                    if isinstance(q, str) and len(str(q).strip()) >= 12
                ]
                return cleaned[:max_questions]
        except json.JSONDecodeError:
            pass
    # Fallback: line-by-line question extraction
    lines = []
    for line in text.splitlines():
        q = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
        if len(q) >= 12 and q.endswith("?"):
            lines.append(q)
    return lines[:max_questions]


def generate_training_questions(
    chunk: dict[str, Any],
    *,
    model: str = "qwen2.5:7b",
    num_questions: int = 2,
    timeout: float = 30.0,
    query_style: str = "standard",
    chat_fn: Callable[[dict[str, Any]], str] | None = None,
) -> list[str]:
    """Generate realistic, self-contained student questions answerable directly from ``chunk``.

    ``query_style="diverse"`` mixes short natural student conceptual/comparison queries with
    specific technical queries to reduce synthetic-to-human query distribution shift.
    """
    course = normalize_course_code(chunk.get("course")) or "course"
    passage = clean_pdf_glyphs(str(chunk.get("text") or "")).strip()[:1200]
    if query_style == "diverse":
        style_rules = (
            "- Make Question 1 a SHORT, natural student search or conceptual/comparison question "
            "(6 to 14 words, paraphrased in your own words without copying long phrases verbatim).\n"
            "- Make Question 2 (and any additional questions) a focused technical/mechanism/why-or-how question.\n"
        )
        temp = 0.35
    else:
        style_rules = "- Include specific technical terms, formulas, or algorithm names from the excerpt.\n"
        temp = 0.2

    prompt = (
        f"You are creating retrieval training queries for university {course} lecture notes.\n"
        f"Read the excerpt below and write exactly {num_questions} distinct, self-contained student questions "
        f"that can be answered directly from this excerpt.\n"
        "Rules:\n"
        "- Do NOT say 'according to the slide', 'in this excerpt', or reference page numbers.\n"
        f"{style_rules}"
        "- Return ONLY valid JSON: {\"questions\": [\"question 1?\", \"question 2?\"]}\n\n"
        f"Excerpt:\n{passage}"
    )
    body = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": temp, "num_ctx": 4096, "num_predict": 220},
        "messages": [
            {"role": "system", "content": "Return compact JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    if chat_fn is None:
        from ask_materials import local_chat
        raw = local_chat(body, timeout=timeout)
    else:
        raw = chat_fn(body)
    return _parse_questions_json(raw, max_questions=num_questions)


class QuestionCache:
    """Resumable SQLite cache for LLM-generated training questions."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS training_questions (
                chunk_id TEXT NOT NULL,
                model TEXT NOT NULL,
                num_questions INTEGER NOT NULL,
                questions_json TEXT NOT NULL,
                PRIMARY KEY (chunk_id, model, num_questions)
            )
            """
        )
        self._conn.commit()

    def get(self, chunk_id: str, model: str, num_questions: int) -> list[str] | None:
        row = self._conn.execute(
            "SELECT questions_json FROM training_questions WHERE chunk_id=? AND model=? AND num_questions=?",
            (chunk_id, model, num_questions),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, chunk_id: str, model: str, num_questions: int, questions: list[str]) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO training_questions (chunk_id, model, num_questions, questions_json)
            VALUES (?, ?, ?, ?)
            """,
            (chunk_id, model, num_questions, json.dumps(
                questions, ensure_ascii=False)),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def mine_hard_negative(
    query: str,
    positive_chunk: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    reranker: Any = None,
    min_bi: float = 0.62,
    max_bi: float = 0.90,
    max_ce: float = 0.0,
) -> dict[str, Any] | None:
    """Select one true hard negative: high bi-encoder similarity, verified non-answer by CE.

    Filters out the positive chunk itself, adjacent pages (+-1) in the same file, and
    near-duplicate slides across formats. When ``reranker`` is provided, requires
    ``ce_score < max_ce`` to prevent false negatives.
    """
    pos_id = str(positive_chunk.get("chunk_id") or "")
    pos_path = _norm_path(positive_chunk.get("relative_path"))
    pos_unit = positive_chunk.get("unit_number")
    pos_sig = signature(clean_pdf_glyphs(
        str(positive_chunk.get("text") or "")))

    filtered: list[dict[str, Any]] = []
    for cand in candidates:
        if pos_id and str(cand.get("chunk_id") or "") == pos_id:
            continue
        c_path = _norm_path(cand.get("relative_path"))
        c_unit = cand.get("unit_number")
        if c_path == pos_path and pos_unit is not None and c_unit is not None:
            if abs(int(c_unit) - int(pos_unit)) <= 1:
                continue
        c_text = clean_pdf_glyphs(str(cand.get("text") or "")).strip()
        if len(c_text) < 80 or low_information(c_text):
            continue
        if near_duplicate(pos_sig, signature(c_text), same_file=(c_path == pos_path)):
            continue
        bi_score = float(cand.get("score") or 0.0)
        if min_bi <= bi_score <= max_bi:
            filtered.append(cand)

    if not filtered:
        return None

    # Sort descending by bi-encoder similarity (hardest distractors first)
    filtered.sort(key=lambda c: float(c.get("score") or 0.0), reverse=True)
    shortlist = filtered[:8]

    if reranker is None:
        return shortlist[0]

    docs = [clean_pdf_glyphs(str(c.get("text") or "")) for c in shortlist]
    ce_scores = [float(s) for s in reranker.rerank(query, docs)]
    for cand, ce in zip(shortlist, ce_scores):
        if ce < max_ce:
            picked = dict(cand)
            picked["ce_score"] = round(ce, 4)
            return picked
    return None


def compute_teacher_margin(
    query: str,
    positive_text: str,
    negative_ce_score: float | None,
    reranker: Any,
) -> tuple[float | None, float | None]:
    """Compute ``(positive_ce_score, teacher_margin)`` where ``teacher_margin = g_CE(q, p+) - g_CE(q, p-)``.

    Used for Cross-Encoder distillation via ``MarginMSELoss``.
    """
    if reranker is None:
        return None, None
    cleaned_pos = clean_pdf_glyphs(str(positive_text or "")).strip()
    if not cleaned_pos:
        return None, None
    pos_ce = float(next(reranker.rerank(query, [cleaned_pos])))
    margin = round(pos_ce - float(negative_ce_score), 4) if negative_ce_score is not None else None
    return round(pos_ce, 4), margin


def split_by_document(
    examples: list[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split training examples strictly by ``positive_path`` so zero documents overlap."""
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_doc[_norm_path(ex.get("positive_path"))].append(ex)

    docs = sorted(by_doc.keys())
    rng = random.Random(seed)
    rng.shuffle(docs)

    n_val_docs = max(1, int(round(len(docs) * val_ratio))
                     ) if len(docs) >= 2 else 0
    val_docs = set(docs[:n_val_docs])

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []
    for doc, items in by_doc.items():
        if doc in val_docs:
            val_out.extend(items)
        else:
            train_out.extend(items)
    return train_out, val_out
