export type HealthStatusValue = "ok" | "degraded" | "unavailable";

export interface HealthResponse {
  status: HealthStatusValue;
  version: string;
  index: {
    status: HealthStatusValue;
    storage_mode: "local" | "server" | null;
    points: number | null;
    expected_points: number | null;
    startup_seconds: number | null;
    detail: string | null;
  };
  ollama: {
    status: HealthStatusValue;
    base_url: string;
    installed_models: string[];
    required_models: string[];
    missing_models: string[];
    detail: string | null;
  };
}

export interface CourseCount {
  course: string;
  chunks: number;
}

export interface CoursesResponse {
  total_courses: number;
  total_chunks: number;
  courses: CourseCount[];
}

export interface AskRequest {
  question: string;
  course?: string | null;
  auto_route?: boolean;
  top_k?: number;
  model?: string | null;
  verifier_model?: string | null;
  no_verify?: boolean;
  min_score?: number;
  exclude_solutions?: boolean;
  cross_check_nli?: boolean;
  use_cache?: boolean;
  allow_web_search?: boolean;
  trace?: boolean;
}

export interface SourceItem {
  number: number;
  course: string;
  relative_path: string;
  unit_type: string | null;
  unit_number: number | null;
  score: number;
  label: string;
  text: string;
  asset_type?: "text" | "table" | "image";
  source_type?: "course" | "web";
  caption?: string | null;
  asset_path?: string | null;
  asset_url?: string | null;
  url?: string | null;
  title?: string | null;
}

export interface TopCourseCandidate {
  course: string;
  share: number;
  hits: number;
}

export interface RoutingInfo {
  route_mode: string;
  requested_course: string | null;
  routed_course: string | null;
  confidence: number | null;
  margin: number | null;
  top_courses: TopCourseCandidate[];
}

export interface AskResponse {
  answer: string;
  answer_kind: string;
  warnings: string[];
  routing: RoutingInfo | null;
  sources: SourceItem[];
  verification_enabled: boolean;
  cache_hit: boolean;
  used_web_search?: boolean;
  trace_id: string | null;
  elapsed_ms: number;
  stage_timings_ms: Record<string, number>;
}

export type IngestStatus = "queued" | "running" | "completed" | "failed";

export interface IngestResultSummary {
  file_id: string;
  filename: string;
  relative_path: string;
  course: string;
  year: string;
  semester: string;
  doc_type: string;
  size_bytes: number;
  units_extracted: number;
  empty_units: number;
  chunks_created: number;
  split_chunks: number;
  elapsed_seconds: number;
  warnings: string[];
  ingested_at_utc: string;
}

export interface IngestJobAccepted {
  job_id: string;
  status: IngestStatus;
  filename: string;
  relative_path: string;
  course: string;
}

export interface IngestJobStatus {
  job_id: string;
  filename: string;
  relative_path: string;
  course: string;
  status: IngestStatus;
  step: string;
  progress: number;
  message: string;
  created_at_utc: string;
  updated_at_utc: string;
  result: IngestResultSummary | null;
  error: string | null;
}

export interface UploadedDocumentInfo {
  file_id: string;
  filename: string;
  relative_path: string;
  course: string;
  year: string;
  semester: string;
  doc_type: string;
  size_bytes: number;
  units_extracted: number;
  empty_units: number;
  chunks_created: number;
  split_chunks: number;
  warnings: string[];
  ingested_at_utc: string;
}

export interface CorpusSummaryResponse {
  total_chunks: number;
  total_courses: number;
  uploaded_files_count: number;
  courses: CourseCount[];
  uploaded_files: UploadedDocumentInfo[];
}

export interface KMetricsSummary {
  k: number;
  questions: number;
  hit_at_k: number | null;
  recall_at_k: number | null;
  mrr_at_k: number | null;
  generated: number;
  withheld: number;
  errors: number;
  delivered_rate: number;
  retrieval_mean_s: number;
  answer_mean_s: number;
  answer_median_s: number;
  stage_means_ms: Record<string, number>;
}

export interface EvaluationRunSummary {
  run_id: string;
  dataset_id: string;
  mode: string;
  auto_route: boolean;
  hybrid_rerank: boolean;
  model: string;
  verifier_model: string;
  status: string;
  k_values: number[];
  total_cases: number;
  total_answerable?: number;
  total_safely_blocked?: number;
  total_generated: number;
  total_withheld: number;
  total_errors: number;
  delivered_rate: number;
  answer_mean_s: number;
  answer_median_s: number;
  by_k: KMetricsSummary[];
}

export interface EvaluationCaseDetail {
  case_id: string;
  course: string;
  question: string;
  k: number;
  position: number | null;
  known_evidence_rank: number | null;
  recall_at_k: number | null;
  routed_course: string | null;
  route_mode: string | null;
  answer_kind: string;
  answer: string;
  retrieval_seconds: number;
  answer_seconds: number;
  warnings: string[];
}

export interface EvaluationRunDetailResponse {
  summary: EvaluationRunSummary;
  cases: EvaluationCaseDetail[];
}

export interface RunDiffCaseItem {
  case_id: string;
  k: number;
  course: string;
  kind_a: string | null;
  kind_b: string | null;
  rank_a: number | null;
  rank_b: number | null;
  answer_s_a: number | null;
  answer_s_b: number | null;
  delta_answer_s: number | null;
}

export interface RunDiffResponse {
  run_a: EvaluationRunSummary;
  run_b: EvaluationRunSummary;
  delta_delivered_rate: number;
  delta_answer_median_s: number;
  cases: RunDiffCaseItem[];
}

export interface TraceSpanItem {
  span_id: string;
  parent_span_id: string | null;
  name: string;
  duration_ms: number;
  status: string;
  metrics: Record<string, number | boolean | null>;
}

export interface TraceSummaryItem {
  trace_id: string;
  filename: string;
  started_at_utc: string | null;
  status: string;
  span_count: number;
  total_root_ms: number;
  stage_totals_ms: Record<string, number>;
}

export interface TraceListResponse {
  total_traces: number;
  stage_mean_ms: Record<string, number>;
  traces: TraceSummaryItem[];
}

export interface TraceDetailResponse {
  trace_id: string;
  filename: string;
  status: string;
  error_type: string | null;
  spans: TraceSpanItem[];
}

export interface GuardrailEventItem {
  timestamp_utc: string;
  layer: string;
  guardrail: string;
  action: string;
  reason: string;
  details: Record<string, unknown>;
}

export interface GuardrailSummaryResponse {
  total_events: number;
  by_layer: Record<string, number>;
  by_action: Record<string, number>;
  by_guardrail: Record<string, number>;
  recent_events: GuardrailEventItem[];
}
