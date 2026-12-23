"""Pydantic response models: the typed API contract shared with the frontend."""

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["ok", "degraded", "unavailable"]


class LivenessResponse(BaseModel):
    status: Literal["alive"] = "alive"


class IndexStatus(BaseModel):
    status: Status
    storage_mode: Literal["local", "server"] | None = None
    points: int | None = None
    expected_points: int | None = None
    startup_seconds: float | None = None
    detail: str | None = None


class OllamaStatus(BaseModel):
    status: Status
    base_url: str
    installed_models: list[str] = Field(default_factory=list)
    required_models: list[str] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Status
    version: str
    index: IndexStatus
    ollama: OllamaStatus


class CourseCount(BaseModel):
    course: str
    chunks: int


class CoursesResponse(BaseModel):
    total_courses: int
    total_chunks: int
    courses: list[CourseCount]


class ErrorResponse(BaseModel):
    detail: str


IngestStatus = Literal["queued", "running", "completed", "failed"]


class IngestResultSummary(BaseModel):
    file_id: str
    filename: str
    relative_path: str
    course: str
    year: str
    semester: str
    doc_type: str
    size_bytes: int
    units_extracted: int
    empty_units: int
    chunks_created: int
    split_chunks: int
    elapsed_seconds: float
    warnings: list[str] = Field(default_factory=list)
    ingested_at_utc: str


class IngestJobAccepted(BaseModel):
    job_id: str
    status: IngestStatus
    filename: str
    relative_path: str
    course: str


class IngestJobStatus(BaseModel):
    job_id: str
    filename: str
    relative_path: str
    course: str
    status: IngestStatus
    step: str
    progress: float = Field(ge=0.0, le=1.0)
    message: str
    created_at_utc: str
    updated_at_utc: str
    result: IngestResultSummary | None = None
    error: str | None = None


class IngestJobListResponse(BaseModel):
    jobs: list[IngestJobStatus]


class UploadedDocumentInfo(BaseModel):
    file_id: str
    filename: str
    relative_path: str
    course: str
    year: str = ""
    semester: str = ""
    doc_type: str = "notes"
    size_bytes: int
    units_extracted: int
    empty_units: int = 0
    chunks_created: int
    split_chunks: int = 0
    warnings: list[str] = Field(default_factory=list)
    ingested_at_utc: str


class CorpusSummaryResponse(BaseModel):
    total_chunks: int
    total_courses: int
    uploaded_files_count: int
    courses: list[CourseCount]
    uploaded_files: list[UploadedDocumentInfo]


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    file_id: str
    relative_path: str
    vectors_removed: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2500)
    course: str | None = None
    auto_route: bool = True
    top_k: int = Field(default=5, ge=1, le=10)
    model: str | None = None
    verifier_model: str | None = None
    no_verify: bool = False
    min_score: float = Field(default=0.62, ge=0.0, le=1.0)
    exclude_solutions: bool = False
    cross_check_nli: bool = True
    use_cache: bool = False
    allow_web_search: bool = False
    trace: bool = True


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2500)
    course: str | None = None
    auto_route: bool = True
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.62, ge=0.0, le=1.0)
    exclude_solutions: bool = False


class SourceItem(BaseModel):
    number: int
    course: str = ""
    relative_path: str = ""
    unit_type: str | None = None
    unit_number: int | None = None
    score: float = 0.0
    rerank_score: float | None = None
    label: str = ""
    text: str = ""
    asset_type: Literal["text", "table", "image"] = "text"
    source_type: Literal["course", "web"] = "course"
    caption: str | None = None
    asset_path: str | None = None
    asset_url: str | None = None
    url: str | None = None
    title: str | None = None


class TopCourseCandidate(BaseModel):
    course: str
    share: float
    hits: int


class RoutingInfo(BaseModel):
    route_mode: str = "unfiltered"
    requested_course: str | None = None
    routed_course: str | None = None
    confidence: float | None = None
    margin: float | None = None
    top_courses: list[TopCourseCandidate] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    answer_kind: str
    warnings: list[str] = Field(default_factory=list)
    routing: RoutingInfo | None = None
    sources: list[SourceItem] = Field(default_factory=list)
    course_sources: list[SourceItem] = Field(default_factory=list)
    verification_enabled: bool = True
    cache_hit: bool = False
    used_web_search: bool = False
    trace_id: str | None = None
    elapsed_ms: float = 0.0
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)


class RetrieveResponse(BaseModel):
    allowed: bool = True
    answer_kind: str = "retrieved_only"
    warnings: list[str] = Field(default_factory=list)
    routing: RoutingInfo | None = None
    sources: list[SourceItem] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class KMetricsSummary(BaseModel):
    k: int
    questions: int
    hit_at_k: float | None = None
    recall_at_k: float | None = None
    mrr_at_k: float | None = None
    generated: int = 0
    withheld: int = 0
    errors: int = 0
    delivered_rate: float = 0.0
    retrieval_mean_s: float = 0.0
    answer_mean_s: float = 0.0
    answer_median_s: float = 0.0
    stage_means_ms: dict[str, float] = Field(default_factory=dict)


class EvaluationRunSummary(BaseModel):
    run_id: str
    dataset_id: str = ""
    mode: str = "course"
    auto_route: bool = False
    hybrid_rerank: bool = False
    model: str = ""
    verifier_model: str = ""
    status: str = "unknown"
    k_values: list[int] = Field(default_factory=list)
    total_cases: int = 0
    total_answerable: int = 0
    total_safely_blocked: int = 0
    total_generated: int = 0
    total_withheld: int = 0
    total_errors: int = 0
    delivered_rate: float = 0.0
    answer_mean_s: float = 0.0
    answer_median_s: float = 0.0
    by_k: list[KMetricsSummary] = Field(default_factory=list)


class EvaluationRunsResponse(BaseModel):
    runs: list[EvaluationRunSummary]


class EvaluationCaseDetail(BaseModel):
    case_id: str
    course: str = ""
    question: str = ""
    k: int
    position: int | None = None
    known_evidence_rank: int | None = None
    recall_at_k: float | None = None
    routed_course: str | None = None
    route_mode: str | None = None
    answer_kind: str = ""
    answer: str = ""
    retrieval_seconds: float = 0.0
    answer_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class EvaluationRunDetailResponse(BaseModel):
    summary: EvaluationRunSummary
    cases: list[EvaluationCaseDetail]


class RunDiffCaseItem(BaseModel):
    case_id: str
    k: int
    course: str = ""
    kind_a: str | None = None
    kind_b: str | None = None
    rank_a: int | None = None
    rank_b: int | None = None
    answer_s_a: float | None = None
    answer_s_b: float | None = None
    delta_answer_s: float | None = None


class RunDiffResponse(BaseModel):
    run_a: EvaluationRunSummary
    run_b: EvaluationRunSummary
    delta_delivered_rate: float
    delta_answer_median_s: float
    cases: list[RunDiffCaseItem]


class TraceSpanItem(BaseModel):
    span_id: str
    parent_span_id: str | None = None
    name: str
    duration_ms: float = 0.0
    status: str = "ok"
    metrics: dict[str, float | int | bool | None] = Field(default_factory=dict)


class TraceSummaryItem(BaseModel):
    trace_id: str
    filename: str
    started_at_utc: str | None = None
    status: str = "ok"
    span_count: int = 0
    total_root_ms: float = 0.0
    stage_totals_ms: dict[str, float] = Field(default_factory=dict)


class TraceListResponse(BaseModel):
    total_traces: int
    stage_mean_ms: dict[str, float] = Field(default_factory=dict)
    traces: list[TraceSummaryItem]


class TraceDetailResponse(BaseModel):
    trace_id: str
    filename: str
    status: str = "ok"
    error_type: str | None = None
    spans: list[TraceSpanItem]


class GuardrailEventItem(BaseModel):
    timestamp_utc: str = ""
    layer: str = ""
    guardrail: str = ""
    action: str = ""
    reason: str = ""
    details: dict = Field(default_factory=dict)


class GuardrailSummaryResponse(BaseModel):
    total_events: int
    by_layer: dict[str, int] = Field(default_factory=dict)
    by_action: dict[str, int] = Field(default_factory=dict)
    by_guardrail: dict[str, int] = Field(default_factory=dict)
    recent_events: list[GuardrailEventItem] = Field(default_factory=list)
