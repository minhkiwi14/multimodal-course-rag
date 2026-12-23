"""Live incremental document ingestion, job tracking, and corpus management routes."""

import hashlib
from dataclasses import asdict

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from api.config import Settings
from api.dependencies import get_job_manager, get_rag_state, get_settings_dep
from api.jobs import IngestionJobManager, JobRecord
from api.schemas import (
    CorpusSummaryResponse,
    CourseCount,
    DeleteDocumentResponse,
    ErrorResponse,
    IngestJobAccepted,
    IngestJobListResponse,
    IngestJobStatus,
    IngestResultSummary,
    UploadedDocumentInfo,
)
from api.state import RagState
from ingest_incremental import (
    IngestionError,
    IngestMetadata,
    delete_uploaded_document,
    load_uploads_manifest,
    sanitize_filename,
)

router = APIRouter(prefix="/api/ingest", tags=["ingestion"])


def _serialize_job(record: JobRecord) -> IngestJobStatus:
    result_summary = IngestResultSummary(
        **asdict(record.result)) if record.result is not None else None
    return IngestJobStatus(
        job_id=record.job_id,
        filename=record.filename,
        relative_path=record.relative_path,
        course=record.course,
        status=record.status,
        step=record.step,
        progress=record.progress,
        message=record.message,
        created_at_utc=record.created_at_utc,
        updated_at_utc=record.updated_at_utc,
        result=result_summary,
        error=record.error,
    )


@router.post(
    "/upload",
    response_model=IngestJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and asynchronously ingest a course document",
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def upload_document(
    file: UploadFile = File(...),
    course: str = Form(...),
    year: str = Form(default=""),
    semester: str = Form(default=""),
    doc_type: str = Form(default="notes"),
    replace: bool = Form(default=False),
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
    jobs: IngestionJobManager = Depends(get_job_manager),
) -> IngestJobAccepted:
    try:
        meta = IngestMetadata(course=course, year=year,
                              semester=semester, doc_type=doc_type).normalized()
        safe_name = sanitize_filename(file.filename or "")
    except IngestionError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error

    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty")
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds the {settings.max_upload_mb} MB safety limit",
        )

    relative_path = f"uploads/{meta.course}/{safe_name}"
    file_id = hashlib.sha256(raw).hexdigest()[:16]
    existing = load_uploads_manifest(settings.index_dir)
    duplicate = next(
        (item for item in existing if item["relative_path"]
         == relative_path or item["file_id"] == file_id),
        None,
    )
    if duplicate and not replace:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{relative_path}' is already indexed (file_id={duplicate['file_id']}); set replace=true to overwrite.",
        )

    dest_dir = (settings.uploads_dir / meta.course).resolve()
    uploads_root = settings.uploads_dir.resolve()
    if not dest_dir.is_relative_to(uploads_root):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Invalid upload destination")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (dest_dir / safe_name).resolve()
    if not dest_path.is_relative_to(uploads_root):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload filename")
    dest_path.write_bytes(raw)

    record = jobs.submit(
        file_path=dest_path,
        relative_path=relative_path,
        metadata=meta,
        state=state,
        index_dir=settings.index_dir,
        replace=replace,
    )
    return IngestJobAccepted(
        job_id=record.job_id,
        status=record.status,
        filename=record.filename,
        relative_path=record.relative_path,
        course=record.course,
    )


@router.get("/jobs", response_model=IngestJobListResponse, summary="List recent ingestion jobs")
async def list_jobs(jobs: IngestionJobManager = Depends(get_job_manager)) -> IngestJobListResponse:
    return IngestJobListResponse(jobs=[_serialize_job(rec) for rec in jobs.list_recent()])


@router.get(
    "/jobs/{job_id}",
    response_model=IngestJobStatus,
    summary="Get live status of an ingestion job",
    responses={404: {"model": ErrorResponse}},
)
async def get_job(job_id: str, jobs: IngestionJobManager = Depends(get_job_manager)) -> IngestJobStatus:
    record = jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Job not found: {job_id}")
    return _serialize_job(record)


@router.get(
    "/corpus",
    response_model=CorpusSummaryResponse,
    summary="Corpus statistics and uploaded document registry",
    responses={503: {"model": ErrorResponse}},
)
async def corpus_summary(
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
) -> CorpusSummaryResponse:
    counts = await run_in_threadpool(state.course_counts)
    courses = [CourseCount(course=course, chunks=chunks)
               for course, chunks in counts.items()]
    manifest = load_uploads_manifest(settings.index_dir)
    uploaded = [
        UploadedDocumentInfo(
            **{k: v for k, v in item.items() if k in UploadedDocumentInfo.model_fields})
        for item in reversed(manifest)
    ]
    return CorpusSummaryResponse(
        total_chunks=sum(counts.values()),
        total_courses=len(courses),
        uploaded_files_count=len(uploaded),
        courses=courses,
        uploaded_files=uploaded,
    )


@router.delete(
    "/files/{file_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an uploaded document and its Qdrant vectors",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def delete_file(
    file_id: str,
    settings: Settings = Depends(get_settings_dep),
    state: RagState = Depends(get_rag_state),
) -> DeleteDocumentResponse:
    removed = await run_in_threadpool(
        delete_uploaded_document, file_id, state, settings.index_dir, settings.uploads_dir
    )
    if removed is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"Uploaded file not found: {file_id}")
    return DeleteDocumentResponse(
        deleted=True,
        file_id=removed["file_id"],
        relative_path=removed["relative_path"],
        vectors_removed=len(removed.get("point_ids", [])),
    )
