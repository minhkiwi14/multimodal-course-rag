"""LLM-based chunk augmentation: generates K hypothetical questions + 1 summary per parent chunk.

Implements the mentor's multi-representation indexing strategy:
  1 parent chunk (1,200 chars in db_text) ->
    - chunk embedding
    - sentence embeddings
    - K hypothetical question embeddings  (generated here)
    - 1 concise summary embedding         (generated here)
all pointing back via ``parent_id`` to the original parent chunk.

Uses a single structured-JSON Ollama call per chunk and caches results on disk
(SQLite) so interrupted runs resume instantly without re-calling the LLM.
"""

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from ask_materials import DEFAULT_NUM_CTX, local_chat
from guardrails import clean_pdf_glyphs
from multivector import strip_trailing_page_footer
from retrieval_strategy import low_information

logger = logging.getLogger(__name__)

_AUGMENT_SYSTEM = (
    "You are an academic indexing assistant. Given a university course passage, "
    "return a JSON object with:\n"
    "1. 'summary': one concise 1-2 sentence summary capturing the key concepts, definitions, or formulas.\n"
    "2. 'questions': a list of distinct, specific student questions that this passage directly answers.\n"
    "Base everything strictly on the passage. Do not invent external facts."
)


class AugmentationCache:
    """Persistent SQLite cache for LLM-generated chunk summaries and hypothetical questions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS augmentations (
                cache_key TEXT PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                model TEXT NOT NULL,
                k_questions INTEGER NOT NULL,
                summary TEXT NOT NULL,
                questions_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "AugmentationCache":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    @staticmethod
    def make_key(chunk_id: str, text: str, model: str, k_questions: int) -> str:
        raw = json.dumps([chunk_id, hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], model, k_questions])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT summary, questions_json FROM augmentations WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {"summary": str(row[0]), "questions": list(json.loads(row[1]))}

    def put(self, key: str, chunk_id: str, model: str, k_questions: int, summary: str, questions: list[str]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO augmentations (cache_key, chunk_id, model, k_questions, summary, questions_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, chunk_id, model, k_questions, summary, json.dumps(questions, ensure_ascii=False)),
            )


def augment_chunk(
    record: dict[str, Any],
    model_name: str = "qwen2.5:7b",
    k_questions: int = 3,
    cache: AugmentationCache | None = None,
) -> dict[str, Any]:
    """Generate ``summary`` and up to ``k_questions`` hypothetical questions for one parent chunk."""
    chunk_id = str(record.get("chunk_id") or record.get("parent_id") or "")
    cleaned = strip_trailing_page_footer(clean_pdf_glyphs(str(record.get("text") or "")))
    if not cleaned or low_information(cleaned):
        return {"summary": "", "questions": [], "cached": False, "skipped": True}

    cache_key = AugmentationCache.make_key(chunk_id, cleaned, model_name, k_questions)
    if cache is not None:
        hit = cache.get(cache_key)
        if hit is not None:
            return {**hit, "cached": True, "skipped": False}

    course = str(record.get("course") or "").strip().upper()
    course_line = f"Course: {course}\n" if course else ""
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "questions"],
        "additionalProperties": False,
    }
    body = {
        "model": model_name,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": DEFAULT_NUM_CTX, "num_predict": 260},
        "messages": [
            {"role": "system", "content": _AUGMENT_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"{course_line}Generate 1 concise summary and exactly {k_questions} specific student questions "
                    f"answered by this passage:\n\n{cleaned[:1400]}"
                ),
            },
        ],
    }

    try:
        raw = local_chat(body)
        parsed = json.loads(raw)
        summary = str(parsed.get("summary") or "").strip()[:450]
        raw_qs = parsed.get("questions") if isinstance(parsed.get("questions"), list) else []
        seen: set[str] = set()
        questions: list[str] = []
        for q in raw_qs:
            q_str = str(q).strip()
            if len(q_str) >= 10 and q_str.casefold() not in seen:
                seen.add(q_str.casefold())
                questions.append(q_str[:240])
            if len(questions) >= k_questions:
                break
    except Exception as error:
        logger.warning("Chunk augmentation failed for %s: %s", chunk_id[:12], error)
        return {"summary": "", "questions": [], "cached": False, "skipped": False, "error": str(error)}

    if cache is not None and (summary or questions):
        cache.put(cache_key, chunk_id, model_name, k_questions, summary, questions)
    return {"summary": summary, "questions": questions, "cached": False, "skipped": False}
