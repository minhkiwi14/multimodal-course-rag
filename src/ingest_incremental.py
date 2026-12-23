"""Incremental single-document ingestion into the existing Qdrant collection.

Reuses the exact offline extraction, character chunking, tokenizer-exact safety
splitting, and deterministic UUIDv5 point-ID logic so uploaded files produce
payloads identical in schema to the base 56,245-chunk index.
"""

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import models
from tokenizers import Tokenizer

from chunk_materials import make_chunks
from extract_materials import extract_file
from index_chunks import DIMENSIONS, ROOT, TOKEN_LIMIT, point_id, write_json
from multimodal_parser import parse_pdf_multimodal
from observability import traced
from prepare_index_chunks import split_chunk

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".pptx", ".docx", ".txt", ".md"})
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
UPLOADS_MANIFEST_NAME = "uploads_manifest.json"
_COURSE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,19}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_ALLOWED_DOC_TYPES = frozenset(
    {"lecture", "tutorial", "assignment", "notes", "reading", "other"})

ProgressCallback = Callable[[str, float, str], None]


class IngestionError(ValueError):
    """Raised when an uploaded file fails validation or produces no indexable text."""


class DuplicateDocumentError(IngestionError):
    """Raised when the same uploaded document is already indexed and replace=False."""


@dataclass
class IngestMetadata:
    course: str
    year: str = ""
    semester: str = ""
    doc_type: str = "notes"

    def normalized(self) -> "IngestMetadata":
        from course_routing import normalize_course_code

        course = normalize_course_code(self.course)
        if not _COURSE_RE.fullmatch(course):
            raise IngestionError(
                "Course code must be 2–20 alphanumeric characters (e.g., CS2040C)")
        year = self.year.strip().upper()
        if year and not re.fullmatch(r"Y[1-9]", year):
            raise IngestionError("Year must look like Y1–Y9 or be left blank")
        semester = self.semester.strip().upper()
        if semester and not re.fullmatch(r"S[1-4]|ST[1-2]", semester):
            raise IngestionError(
                "Semester must look like S1, S2, ST1, or be left blank")
        doc_type = self.doc_type.strip().lower() or "notes"
        if doc_type not in _ALLOWED_DOC_TYPES:
            raise IngestionError(
                f"doc_type must be one of: {', '.join(sorted(_ALLOWED_DOC_TYPES))}")
        return IngestMetadata(course=course, year=year, semester=semester, doc_type=doc_type)


@dataclass
class IngestResult:
    file_id: str
    filename: str
    relative_path: str
    course: str
    year: str
    semester: str
    doc_type: str
    sha256: str
    size_bytes: int
    units_extracted: int
    empty_units: int
    chunks_created: int
    split_chunks: int
    elapsed_seconds: float
    warnings: list[str] = field(default_factory=list)
    ingested_at_utc: str = ""


def sanitize_filename(filename: str) -> str:
    """Return a safe basename with a supported extension, blocking path traversal."""
    raw = (filename or "").replace("\\", "/").strip()
    if not raw or "/" in raw and Path(raw).name != raw:
        raw = Path(raw).name
    if not raw or raw in {".", ".."} or ".." in raw:
        raise IngestionError("Invalid filename")
    ext = Path(raw).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestionError(
            f"Unsupported file type '{ext or '(none)'}'; supported: {allowed}")
    stem = _SAFE_FILENAME_RE.sub(
        "_", Path(raw).stem).strip(" ._") or "document"
    return f"{stem[:120]}{ext}"


def _build_tokenizer(embedding: Any) -> Tokenizer:
    """Clone the embedding model's tokenizer with truncation/padding disabled for exact counting."""
    raw_tokenizer = getattr(
        getattr(embedding, "model", None), "tokenizer", None)
    if raw_tokenizer is not None and hasattr(raw_tokenizer, "to_str"):
        tokenizer = Tokenizer.from_str(raw_tokenizer.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    if hasattr(embedding, "tokenizer"):
        return embedding.tokenizer
    raise RuntimeError(
        "Embedding model does not expose a compatible tokenizer")


def load_uploads_manifest(index_dir: Path) -> list[dict]:
    path = index_dir / UPLOADS_MANIFEST_NAME
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("files", [])) if isinstance(data, dict) else []


def save_uploads_manifest(index_dir: Path, files: list[dict]) -> None:
    write_json(index_dir / UPLOADS_MANIFEST_NAME, {"files": files})


def _update_checkpoint_count(index_dir: Path, checkpoint: dict, new_count: int) -> None:
    checkpoint["processed"] = new_count
    checkpoint["complete"] = True
    checkpoint_path = index_dir / "checkpoint.json"
    if checkpoint_path.parent.exists():
        write_json(checkpoint_path, checkpoint)


def _embed_texts(embedding: Any, texts: list[str], batch_size: int = 16) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for vec in embedding.embed(batch, batch_size=batch_size):
            as_list = vec.tolist() if hasattr(vec, "tolist") else list(vec)
            if len(as_list) != DIMENSIONS:
                raise RuntimeError(
                    f"Expected {DIMENSIONS}-d vector, got {len(as_list)}-d")
            vectors.append(as_list)
    return vectors


@traced("incremental_ingest")
def ingest_document(
    file_path: Path,
    relative_path: str,
    metadata: IngestMetadata,
    state: Any,
    index_dir: Path,
    replace: bool = False,
    on_progress: ProgressCallback | None = None,
) -> IngestResult:
    """Run the 5-stage pipeline (validate -> extract -> chunk -> token-split -> embed & upsert).

    All CPU/embedding work executes outside ``state.lock.write()``; the exclusive lock is held
    only for the fast Qdrant upsert and atomic manifest/checkpoint updates.
    """
    started = time.perf_counter()
    meta = metadata.normalized()
    progress = on_progress or (lambda _step, _pct, _msg: None)

    progress("validating", 0.05, f"Validating {file_path.name}")
    if not file_path.is_file():
        raise IngestionError(f"Uploaded file not found: {file_path.name}")
    data = file_path.read_bytes()
    if not data:
        raise IngestionError("Uploaded file is empty")
    file_sha256 = hashlib.sha256(data).hexdigest()
    file_id = file_sha256[:16]

    existing_manifest = load_uploads_manifest(index_dir)
    existing_same = [f for f in existing_manifest if f["relative_path"]
                     == relative_path or f["file_id"] == file_id]
    if existing_same and not replace:
        raise DuplicateDocumentError(
            f"Document '{relative_path}' is already indexed (file_id={existing_same[0]['file_id']}); pass replace=true to re-ingest."
        )

    # Stage 2: Extract text units
    progress("extracting", 0.20, f"Extracting text from {file_path.name}")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    extracted_units: list[dict] = []
    warnings: list[str] = []
    empty_units = 0
    base_meta = {
        "relative_path": relative_path,
        "year": meta.year,
        "semester": meta.semester,
        "course": meta.course,
        "labels": meta.doc_type,
        "flags": "uploaded",
    }
    try:
        for unit_type, unit_number, text, error in extract_file(file_path):
            if error:
                warnings.append(f"{unit_type} {unit_number}: {error}")
                continue
            if not text.strip():
                empty_units += 1
                continue
            extracted_units.append(
                {**base_meta, "unit_type": unit_type, "unit_number": unit_number, "text": text})
    except Exception as error:
        raise IngestionError(
            f"Extraction failed for {file_path.name}: {error}") from error

    if not extracted_units and file_path.suffix.lower() != ".pdf":
        raise IngestionError(
            f"No extractable text found in {file_path.name} (scanned image PDF or empty file)")
    if empty_units:
        warnings.append(
            f"{empty_units} empty page(s)/slide(s) skipped (no OCR enabled).")

    # Stage 3a: Unit-scoped character chunking (1200 chars / 150 overlap)
    progress("chunking", 0.40,
             f"Chunking {len(extracted_units)} extracted unit(s)")
    stage1_chunks: list[dict] = []
    for unit in extracted_units:
        stage1_chunks.extend(make_chunks(
            unit, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP))

    # Stage 3a-mm: Multimodal PDF enrichment (atomic tables + composited original figures + OCR rescue)
    if file_path.suffix.lower() == ".pdf":
        try:
            assets_root = ROOT / "processed" / "assets"
            mm = parse_pdf_multimodal(
                file_path,
                course=meta.course,
                relative_path=relative_path,
                assets_root=assets_root,
                repo_root=ROOT,
                year=meta.year,
                semester=meta.semester,
                composite_crop=True,
            )
            mm_parents = mm.get("parents", [])
            if not stage1_chunks and mm_parents:
                # Scanned/image-only PDF rescued by OCRia-nano-1.5
                for p in mm_parents:
                    stage1_chunks.append({**p, "labels": meta.doc_type, "flags": "uploaded"})
            else:
                for p in mm_parents:
                    if p.get("asset_type") in ("table", "image"):
                        stage1_chunks.append({**p, "labels": meta.doc_type, "flags": "uploaded"})
        except Exception as mm_error:
            logger.warning("Multimodal PDF enrichment skipped for %s: %s", file_path.name, mm_error)

    if not stage1_chunks:
        raise IngestionError(
            f"No extractable text found in {file_path.name} (scanned image PDF or empty file)")

    # Stage 3b: Tokenizer-exact safety splitting (<= 512 tokens)
    progress("splitting", 0.55,
             f"Checking {len(stage1_chunks)} chunk(s) against {TOKEN_LIMIT}-token limit")
    tokenizer = _build_tokenizer(state.embedding)
    final_chunks: list[dict] = []
    split_count = 0
    for chunk in stage1_chunks:
        pieces = list(split_chunk(chunk, tokenizer))
        if len(pieces) > 1:
            split_count += 1
        final_chunks.extend(pieces)

    # Stage 4: Local embedding (outside the write lock)
    progress("embedding", 0.75, f"Embedding {len(final_chunks)} chunk(s)")
    vectors = _embed_texts(state.embedding, [c["text"] for c in final_chunks])
    points = [
        models.PointStruct(id=point_id(
            chunk["chunk_id"]), vector=vec, payload=chunk)
        for chunk, vec in zip(final_chunks, vectors)
    ]
    point_ids = [str(p.id) for p in points]

    # Stage 5: Exclusive write lock -> replace old (if any), upsert, update checkpoint & manifest
    progress("upserting", 0.90,
             f"Upserting {len(points)} vector(s) into Qdrant")
    ingested_at = datetime.now(timezone.utc).isoformat()
    with state.lock.write():
        manifest = load_uploads_manifest(index_dir)
        to_replace = [f for f in manifest if f["relative_path"]
                      == relative_path or f["file_id"] == file_id]
        if to_replace and not replace:
            raise DuplicateDocumentError(
                f"Document '{relative_path}' was already indexed.")
        old_ids = [
            pid for entry in to_replace for pid in entry.get("point_ids", [])]
        if old_ids:
            state.client.delete(
                collection_name=state.collection,
                points_selector=models.PointIdsList(points=old_ids),
                wait=True,
            )
        state.client.upsert(collection_name=state.collection,
                            points=points, wait=True)
        new_total = state.client.count(state.collection, exact=True).count
        _update_checkpoint_count(index_dir, state.checkpoint, new_total)
        remaining = [f for f in manifest if f not in to_replace]
        remaining.append({
            "file_id": file_id,
            "filename": file_path.name,
            "relative_path": relative_path,
            "course": meta.course,
            "year": meta.year,
            "semester": meta.semester,
            "doc_type": meta.doc_type,
            "sha256": file_sha256,
            "size_bytes": len(data),
            "units_extracted": len(extracted_units),
            "empty_units": empty_units,
            "chunks_created": len(final_chunks),
            "split_chunks": split_count,
            "point_ids": point_ids,
            "warnings": warnings,
            "ingested_at_utc": ingested_at,
        })
        save_uploads_manifest(index_dir, remaining)

    elapsed = round(time.perf_counter() - started, 3)
    progress("completed", 1.0,
             f"Indexed {len(final_chunks)} chunks in {elapsed:.2f} s")
    logger.info("Ingested %s (%s): %d chunks (%d split) in %.2f s",
                relative_path, meta.course, len(final_chunks), split_count, elapsed)
    return IngestResult(
        file_id=file_id,
        filename=file_path.name,
        relative_path=relative_path,
        course=meta.course,
        year=meta.year,
        semester=meta.semester,
        doc_type=meta.doc_type,
        sha256=file_sha256,
        size_bytes=len(data),
        units_extracted=len(extracted_units),
        empty_units=empty_units,
        chunks_created=len(final_chunks),
        split_chunks=split_count,
        elapsed_seconds=elapsed,
        warnings=warnings,
        ingested_at_utc=ingested_at,
    )


def delete_uploaded_document(file_id: str, state: Any, index_dir: Path, uploads_root: Path) -> dict | None:
    """Remove an uploaded document's vectors, manifest record, and stored file."""
    with state.lock.write():
        manifest = load_uploads_manifest(index_dir)
        target = next(
            (entry for entry in manifest if entry["file_id"] == file_id), None)
        if target is None:
            return None
        point_ids = target.get("point_ids", [])
        if point_ids:
            state.client.delete(
                collection_name=state.collection,
                points_selector=models.PointIdsList(points=point_ids),
                wait=True,
            )
        new_total = state.client.count(state.collection, exact=True).count
        _update_checkpoint_count(index_dir, state.checkpoint, new_total)
        remaining = [
            entry for entry in manifest if entry["file_id"] != file_id]
        save_uploads_manifest(index_dir, remaining)

    # Remove the stored upload file safely (strictly inside uploads_root)
    rel = Path(target["relative_path"])
    parts = rel.parts[1:] if rel.parts and rel.parts[0] == "uploads" else rel.parts
    disk_path = (uploads_root / Path(*parts)).resolve() if parts else None
    if disk_path is not None and disk_path.is_relative_to(uploads_root.resolve()) and disk_path.is_file():
        disk_path.unlink()
    logger.info("Deleted uploaded document %s (%d vectors removed)",
                target["relative_path"], len(point_ids))
    return target
