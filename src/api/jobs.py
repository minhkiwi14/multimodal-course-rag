"""Thread-safe background job manager for asynchronous document ingestion."""

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ingest_incremental import (
    DuplicateDocumentError,
    IngestionError,
    IngestMetadata,
    IngestResult,
    ingest_document,
)

logger = logging.getLogger(__name__)


@dataclass
class JobRecord:
    job_id: str
    filename: str
    relative_path: str
    course: str
    status: str = "queued"  # queued | running | completed | failed
    # queued | validating | extracting | chunking | splitting | embedding | upserting | completed | failed
    step: str = "queued"
    progress: float = 0.0
    message: str = "Queued for ingestion"
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat())
    result: IngestResult | None = None
    error: str | None = None


class IngestionJobManager:
    """Serializes ingestion jobs on a single worker thread and tracks live progress."""

    def __init__(self, max_jobs: int = 100) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._max_jobs = max_jobs
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rag-ingest")

    def submit(
        self,
        file_path: Path,
        relative_path: str,
        metadata: IngestMetadata,
        state: Any,
        index_dir: Path,
        replace: bool = False,
    ) -> JobRecord:
        job_id = uuid.uuid4().hex[:16]
        record = JobRecord(
            job_id=job_id,
            filename=file_path.name,
            relative_path=relative_path,
            course=metadata.course,
        )
        with self._lock:
            self._jobs[job_id] = record
            self._order.append(job_id)
            while len(self._order) > self._max_jobs:
                oldest = self._order.pop(0)
                self._jobs.pop(oldest, None)

        self._executor.submit(self._run_job, job_id, file_path,
                              relative_path, metadata, state, index_dir, replace)
        return record

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            for key, value in changes.items():
                setattr(rec, key, value)
            rec.updated_at_utc = datetime.now(timezone.utc).isoformat()

    def _run_job(
        self,
        job_id: str,
        file_path: Path,
        relative_path: str,
        metadata: IngestMetadata,
        state: Any,
        index_dir: Path,
        replace: bool,
    ) -> None:
        self._update(job_id, status="running", step="validating",
                     progress=0.05, message="Starting ingestion")

        def on_progress(step: str, pct: float, message: str) -> None:
            self._update(job_id, status="running" if step != "completed" else "completed",
                         step=step, progress=pct, message=message)

        try:
            result = ingest_document(
                file_path=file_path,
                relative_path=relative_path,
                metadata=metadata,
                state=state,
                index_dir=index_dir,
                replace=replace,
                on_progress=on_progress,
            )
            self._update(job_id, status="completed", step="completed", progress=1.0,
                         message=f"Indexed {result.chunks_created} chunks in {result.elapsed_seconds:.2f} s",
                         result=result, error=None)
        except (DuplicateDocumentError, IngestionError) as error:
            logger.warning(
                "Ingestion job %s failed validation: %s", job_id, error)
            self._update(job_id, status="failed", step="failed",
                         message=str(error), error=str(error))
        except Exception as error:
            logger.exception("Ingestion job %s crashed", job_id)
            msg = f"{type(error).__name__}: {error}"
            self._update(job_id, status="failed",
                         step="failed", message=msg, error=msg)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 30) -> list[JobRecord]:
        with self._lock:
            ids = list(reversed(self._order[-limit:]))
            return [self._jobs[jid] for jid in ids if jid in self._jobs]

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
