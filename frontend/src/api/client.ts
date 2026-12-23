import type {
  AskRequest,
  AskResponse,
  CorpusSummaryResponse,
  CoursesResponse,
  EvaluationRunDetailResponse,
  EvaluationRunSummary,
  GuardrailSummaryResponse,
  HealthResponse,
  IngestJobAccepted,
  IngestJobStatus,
  RoutingInfo,
  RunDiffResponse,
  SourceItem,
  TraceDetailResponse,
  TraceListResponse,
} from "./types";

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export interface SseFrame {
  event: string;
  data: Record<string, unknown>;
}

/** Incrementally parses Server-Sent Events blocks from a chunked text buffer. */
export function extractSseFrames(buffer: string): { frames: SseFrame[]; remainder: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const frames: SseFrame[] = [];

  for (const block of blocks) {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length > 0) {
      try {
        frames.push({ event: eventName, data: JSON.parse(dataLines.join("\n")) });
      } catch {
        // ignore malformed frame
      }
    }
  }
  return { frames, remainder };
}

export interface AskStreamCallbacks {
  onStatus?: (message: string) => void;
  onGuardrail?: (payload: { allowed?: boolean; answer_kind?: string; warnings?: string[] }) => void;
  onRouting?: (routing: RoutingInfo) => void;
  onSources?: (sources: SourceItem[]) => void;
  onToken?: (delta: string) => void;
  onDraft?: (draft: string) => void;
  onFinal?: (response: AskResponse) => void;
  onError?: (detail: string) => void;
}

export async function streamAsk(
  request: AskRequest,
  callbacks: AskStreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });

  if (!response.ok || !response.body) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // ignore
    }
    callbacks.onError?.(detail);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatch = (frame: SseFrame) => {
    switch (frame.event) {
      case "status":
        callbacks.onStatus?.(String(frame.data.message ?? ""));
        break;
      case "guardrail":
        callbacks.onGuardrail?.(frame.data as { allowed?: boolean; answer_kind?: string; warnings?: string[] });
        break;
      case "routing":
        callbacks.onRouting?.(frame.data as unknown as RoutingInfo);
        break;
      case "sources":
        callbacks.onSources?.((frame.data.sources as SourceItem[]) ?? []);
        break;
      case "token":
        callbacks.onToken?.(String(frame.data.delta ?? ""));
        break;
      case "draft":
        callbacks.onDraft?.(String(frame.data.draft ?? ""));
        break;
      case "final":
        callbacks.onFinal?.(frame.data as unknown as AskResponse);
        break;
      case "error":
        callbacks.onError?.(String(frame.data.detail ?? "Streaming error"));
        break;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const { frames, remainder } = extractSseFrames(buffer);
    buffer = remainder;
    for (const frame of frames) dispatch(frame);
  }
  if (buffer.trim()) {
    const { frames } = extractSseFrames(buffer + "\n\n");
    for (const frame of frames) dispatch(frame);
  }
}

export const api = {
  getHealth: () => jsonRequest<HealthResponse>("/api/health"),
  getCourses: () => jsonRequest<CoursesResponse>("/api/courses"),

  // Ingestion
  uploadDocument: (formData: FormData) =>
    jsonRequest<IngestJobAccepted>("/api/ingest/upload", { method: "POST", body: formData }),
  listJobs: () => jsonRequest<{ jobs: IngestJobStatus[] }>("/api/ingest/jobs"),
  getJob: (jobId: string) => jsonRequest<IngestJobStatus>(`/api/ingest/jobs/${encodeURIComponent(jobId)}`),
  getCorpus: () => jsonRequest<CorpusSummaryResponse>("/api/ingest/corpus"),
  deleteUploadedFile: (fileId: string) =>
    jsonRequest<{ deleted: boolean; file_id: string; vectors_removed: number }>(
      `/api/ingest/files/${encodeURIComponent(fileId)}`,
      { method: "DELETE" },
    ),

  // Dashboard
  listRuns: () => jsonRequest<{ runs: EvaluationRunSummary[] }>("/api/dashboard/runs"),
  getRun: (runId: string) => jsonRequest<EvaluationRunDetailResponse>(`/api/dashboard/runs/${encodeURIComponent(runId)}`),
  diffRuns: (runA: string, runB: string) =>
    jsonRequest<RunDiffResponse>(
      `/api/dashboard/diff?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`,
    ),
  listTraces: (limit = 30) => jsonRequest<TraceListResponse>(`/api/dashboard/traces?limit=${limit}`),
  getTrace: (traceId: string) => jsonRequest<TraceDetailResponse>(`/api/dashboard/traces/${encodeURIComponent(traceId)}`),
  getGuardrails: (params?: { layer?: string; action?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.layer) qs.set("layer", params.layer);
    if (params?.action) qs.set("action", params.action);
    if (params?.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return jsonRequest<GuardrailSummaryResponse>(`/api/dashboard/guardrails${suffix}`);
  },
};
