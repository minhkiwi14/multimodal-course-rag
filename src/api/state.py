"""Process-wide warm resources shared by every API route.

Local on-disk Qdrant allows only ONE process to open ``storage.sqlite`` at a time,
and loading it cold takes ~15 s. The API therefore owns exactly one embedding
model and one Qdrant client for its whole lifetime, guarded by a readers-writer
lock: many concurrent searches may read, while ingestion (upsert/delete) writes
exclusively.
"""

import logging
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from api.config import Settings

logger = logging.getLogger(__name__)


class ReadWriteLock:
    """Writer-preferring readers-writer lock (readers share, writers are exclusive)."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer_active = False
        self._writers_waiting = 0
        self.write_generation = 0

    @contextmanager
    def read(self) -> Generator[None, None, None]:
        with self._condition:
            # Writer preference prevents ingestion from starving behind a stream of queries.
            while self._writer_active or self._writers_waiting:
                self._condition.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextmanager
    def write(self) -> Generator[None, None, None]:
        with self._condition:
            self._writers_waiting += 1
            try:
                while self._writer_active or self._readers:
                    self._condition.wait()
            finally:
                self._writers_waiting -= 1
            self._writer_active = True
        try:
            yield
        finally:
            with self._condition:
                self._writer_active = False
                self.write_generation += 1
                self._condition.notify_all()


@dataclass
class RagState:
    """Warm resources plus metadata collected at startup."""

    embedding: Any
    client: Any
    checkpoint: dict
    collection: str
    storage_mode: str  # "local" (on-disk) or "server" (QDRANT_URL)
    startup_seconds: float
    reranker: Any = None
    lock: ReadWriteLock = field(default_factory=ReadWriteLock)
    _course_cache_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _course_cache: tuple[int, int, dict[str, int], dict[str, list[str]]] | None = field(default=None, repr=False)

    def invalidate_course_cache(self) -> None:
        """Manually drop the cached course counts & alias map."""
        with self._course_cache_lock:
            self._course_cache = None

    def _get_course_facets(self, limit: int = 500) -> tuple[dict[str, int], dict[str, list[str]]]:
        """Return (counts, aliases), cached across reads and auto-invalidated on any write lock."""
        gen = self.lock.write_generation
        with self._course_cache_lock:
            if self._course_cache is not None and self._course_cache[0] == gen and self._course_cache[1] == limit:
                return dict(self._course_cache[2]), {k: list(v) for k, v in self._course_cache[3].items()}

        from course_routing import normalize_course_code

        with self.lock.read():
            gen_during_read = self.lock.write_generation
            hits = self.client.facet(
                self.collection, key="course", limit=limit, exact=True).hits

        totals: dict[str, int] = {}
        aliases: dict[str, list[str]] = {}
        for hit in hits:
            raw = str(hit.value)
            canon = normalize_course_code(raw)
            if not canon:
                continue
            totals[canon] = totals.get(canon, 0) + int(hit.count)
            aliases.setdefault(canon, []).append(raw)

        counts_sorted = dict(sorted(totals.items()))
        aliases_sorted = {k: sorted(set(v)) for k, v in sorted(aliases.items())}
        with self._course_cache_lock:
            self._course_cache = (gen_during_read, limit, counts_sorted, aliases_sorted)
        return dict(counts_sorted), {k: list(v) for k, v in aliases_sorted.items()}

    def point_count(self) -> int:
        with self.lock.read():
            return self.client.count(self.collection, exact=True).count

    def course_aliases(self, limit: int = 500) -> dict[str, list[str]]:
        """Map canonical course codes (e.g. 'CS2100') to all raw Qdrant facet values (e.g. ['CS2100', 'CS2100 (LabTA)'])."""
        _, aliases = self._get_course_facets(limit=limit)
        return aliases

    def resolve_course_values(self, course: str | None) -> list[str] | None:
        """Return all raw Qdrant `course` values matching a requested canonical course code."""
        from course_routing import normalize_course_code

        canon = normalize_course_code(course)
        if not canon:
            return None
        if not hasattr(self.client, "facet"):
            return [canon]
        try:
            aliases = self.course_aliases()
        except Exception:
            return [canon]
        return aliases.get(canon) or [canon]

    def course_counts(self, limit: int = 500) -> dict[str, int]:
        """Chunk count per canonical course, merging annotated variants (e.g. 'CS2100 (LabTA)' -> 'CS2100')."""
        counts, _ = self._get_course_facets(limit=limit)
        return counts

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # pragma: no cover - best-effort shutdown
            logger.exception("Failed to close Qdrant client cleanly")


def create_rag_state(settings: Settings) -> RagState:
    """Load the embedding model, verify the index manifest, and open Qdrant once."""
    # Imported lazily so tests and tooling can build the app without loading ONNX/Qdrant.
    from ask_materials import check_index, load_query_embedding_model, open_qdrant_client
    from index_chunks import COLLECTION

    started = time.perf_counter()
    embedding = load_query_embedding_model()
    checkpoint = check_index(settings.index_dir, embedding)
    client = open_qdrant_client(
        settings.index_dir, qdrant_url=settings.qdrant_url)
    try:
        count = client.count(COLLECTION, exact=True).count
        if count != checkpoint["processed"]:
            raise RuntimeError(
                f"Index point count {count} does not match checkpoint {checkpoint['processed']}")
    except Exception:
        client.close()
        raise
    reranker = None
    if settings.enable_reranker:
        try:
            from reranker import load_cross_encoder
            reranker = load_cross_encoder(settings.reranker_model)
        except Exception:
            logger.warning(
                "Cross-encoder reranker (%s) unavailable; continuing with Stage 1 hybrid ranking",
                settings.reranker_model,
                exc_info=True,
            )

    elapsed = round(time.perf_counter() - started, 3)
    logger.info("RAG state ready: %d points in %.1f s (reranker=%s)", count, elapsed,
                settings.reranker_model if reranker is not None else "disabled")
    return RagState(embedding=embedding, client=client, checkpoint=checkpoint, collection=COLLECTION,
                    storage_mode="server" if settings.qdrant_url else "local", startup_seconds=elapsed,
                    reranker=reranker)
