"""Contextual metadata augmentation and multi-vector child representation builders.

Turns each parent chunk (stored in db_text) into 1 or more child search texts
(indexed in db_vector), all pointing back via ``parent_id``:
  1. ``chunk``    — Contextual metadata header + cleaned parent text
  2. ``sentence`` — Contextual metadata header + individual sentence / bullet clause
  3. ``question`` — (Step 2 ready) Hypothetical user question generated for the chunk
  4. ``summary``  — (Step 2 ready) Concise chunk summary
"""

import re
from pathlib import Path
from typing import Any

from guardrails import clean_pdf_glyphs

_FOOTER_PAGE_RE = re.compile(
    r"\n\s*(?:page\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?\s*$", re.I)
_BULLET_RE = re.compile(r"^\s*[•●▪■❖\-*]+\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|\n+")
_NOISE_HEADING_RE = re.compile(
    r"^(?:©|copyright|\d+(?:\s*/\s*\d+)?$|page\s+\d+|lecture\s+\d+\s*[-–])", re.I)


def strip_trailing_page_footer(text: str) -> str:
    """Remove redundant standalone slide/page numbers extracted at the end of PDF chunks."""
    return _FOOTER_PAGE_RE.sub("", (text or "").rstrip()).strip()


def extract_heading(text: str) -> str:
    """Heuristically extract the first meaningful slide/section heading from a chunk."""
    for raw_line in (text or "").splitlines()[:5]:
        line = _BULLET_RE.sub("", clean_pdf_glyphs(raw_line)).strip()
        if len(line) < 4 or len(line) > 95:
            continue
        if _NOISE_HEADING_RE.match(line):
            continue
        if sum(ch.isalpha() for ch in line) < 3:
            continue
        return re.sub(r"\s+", " ", line)
    return ""


def build_contextual_header(record: dict[str, Any]) -> str:
    """Build a zero-LLM-cost contextual metadata prefix (Anthropic Contextual Retrieval style)."""
    parts: list[str] = []
    course = str(record.get("course") or "").strip().upper()
    if course:
        parts.append(f"Course: {course}")
    rel_path = str(record.get("relative_path") or "").replace("\\", "/")
    if rel_path:
        stem = Path(rel_path).stem.replace("+", " ").replace("_", " ")
        stem = re.sub(r"\s+", " ", stem).strip()
        if stem:
            parts.append(f"Document: {stem[:70]}")
    unit_type = record.get("unit_type")
    unit_number = record.get("unit_number")
    if unit_type and unit_number is not None:
        parts.append(f"{str(unit_type).title()} {unit_number}")
    heading = extract_heading(str(record.get("text") or ""))
    if heading:
        parts.append(f"Topic: {heading}")
    return " | ".join(parts)


def split_sentences(text: str, min_chars: int = 28, max_sentences: int = 6) -> list[str]:
    """Split a chunk into meaningful sentences/bullet clauses for fine-grained child vectors."""
    cleaned = strip_trailing_page_footer(clean_pdf_glyphs(text))
    if not cleaned:
        return []
    raw_parts = [
        re.sub(r"\s+", " ", _BULLET_RE.sub("", part)).strip()
        for part in _SENTENCE_SPLIT_RE.split(cleaned)
    ]
    merged: list[str] = []
    carry = ""
    for part in raw_parts:
        if not part or len(part) < 4:
            continue
        candidate = f"{carry} {part}".strip() if carry else part
        if len(candidate) < min_chars:
            carry = candidate
            continue
        merged.append(candidate[:400])
        carry = ""
    if carry and (not merged or len(carry) >= 16):
        if merged and len(merged[-1]) + len(carry) < 320:
            merged[-1] = f"{merged[-1]} {carry}"
        elif len(carry) >= 16:
            merged.append(carry[:400])

    # Keep up to max_sentences evenly distributed across the chunk
    if len(merged) <= max_sentences:
        return merged
    step = len(merged) / max_sentences
    return [merged[int(i * step)] for i in range(max_sentences)]


def build_child_representations(
    parent: dict[str, Any],
    use_contextual_header: bool = True,
    include_sentences: bool = True,
    max_sentences: int = 6,
    questions: list[str] | None = None,
    summary: str | None = None,
) -> list[dict[str, Any]]:
    """Produce lightweight child vector records all pointing back to ``parent_id``."""
    parent_id = str(parent.get("parent_id") or parent.get("chunk_id") or "")
    if not parent_id:
        raise ValueError("Parent record requires parent_id or chunk_id")

    raw_text = strip_trailing_page_footer(
        clean_pdf_glyphs(str(parent.get("text") or "")))
    header = build_contextual_header(parent) if use_contextual_header else ""
    base_payload = {
        "parent_id": parent_id,
        "course": str(parent.get("course") or ""),
        "relative_path": str(parent.get("relative_path") or ""),
        "unit_type": parent.get("unit_type"),
        "unit_number": parent.get("unit_number"),
        "asset_type": str(parent.get("asset_type") or "text"),
    }

    def _with_header(body: str) -> str:
        return f"{header}\n{body}" if header else body

    children: list[dict[str, Any]] = [
        {
            **base_payload,
            "child_id": f"{parent_id}:chunk:0",
            "rep_type": "chunk",
            "embed_text": _with_header(raw_text),
        }
    ]

    if include_sentences:
        sentences = split_sentences(raw_text, max_sentences=max_sentences)
        # Skip redundant single sentence when the whole chunk is already 1 short sentence
        if len(sentences) >= 2:
            for idx, sent in enumerate(sentences):
                children.append({
                    **base_payload,
                    "child_id": f"{parent_id}:sentence:{idx}",
                    "rep_type": "sentence",
                    "embed_text": _with_header(sent),
                })

    for idx, q in enumerate(questions or []):
        q_clean = q.strip()
        if q_clean:
            children.append({
                **base_payload,
                "child_id": f"{parent_id}:question:{idx}",
                "rep_type": "question",
                "embed_text": _with_header(q_clean),
            })

    if summary and summary.strip():
        children.append({
            **base_payload,
            "child_id": f"{parent_id}:summary:0",
            "rep_type": "summary",
            "embed_text": _with_header(summary.strip()),
        })

    caption = str(parent.get("caption") or "").strip()
    if caption and base_payload["asset_type"] in ("image", "table"):
        children.append({
            **base_payload,
            "child_id": f"{parent_id}:caption:0",
            "rep_type": "caption",
            "embed_text": _with_header(caption),
        })

    return children
