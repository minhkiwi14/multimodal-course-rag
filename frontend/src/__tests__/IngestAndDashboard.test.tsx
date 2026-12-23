import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import { ThemeProvider } from "../context/ThemeContext";
import { DashboardPage } from "../pages/DashboardPage";
import { IngestPage } from "../pages/IngestPage";

describe("IngestPage", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("uploads a file, displays completion, and deletes an uploaded document", async () => {
    vi.spyOn(api, "getCorpus").mockResolvedValue({
      total_chunks: 56246,
      total_courses: 45,
      uploaded_files_count: 1,
      courses: [{ course: "CS2040C", chunks: 100 }],
      uploaded_files: [
        {
          file_id: "abc123",
          filename: "notes.md",
          relative_path: "uploads/CS2040C/notes.md",
          course: "CS2040C",
          year: "Y2",
          semester: "S1",
          doc_type: "notes",
          size_bytes: 120,
          units_extracted: 1,
          empty_units: 0,
          chunks_created: 1,
          split_chunks: 0,
          warnings: [],
          ingested_at_utc: "2026-12-15T00:00:00Z",
        },
      ],
    });
    vi.spyOn(api, "listJobs").mockResolvedValue({ jobs: [] });
    vi.spyOn(api, "uploadDocument").mockResolvedValue({
      job_id: "job1",
      status: "queued",
      filename: "lec.md",
      relative_path: "uploads/CS2040C/lec.md",
      course: "CS2040C",
    });
    vi.spyOn(api, "getJob").mockResolvedValue({
      job_id: "job1",
      filename: "lec.md",
      relative_path: "uploads/CS2040C/lec.md",
      course: "CS2040C",
      status: "completed",
      step: "completed",
      progress: 1.0,
      message: "Indexed 2 chunks in 0.15 s",
      created_at_utc: "2026-12-15T00:00:00Z",
      updated_at_utc: "2026-12-15T00:00:01Z",
      result: null,
      error: null,
    });
    const delSpy = vi.spyOn(api, "deleteUploadedFile").mockResolvedValue({
      deleted: true,
      file_id: "abc123",
      vectors_removed: 1,
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <IngestPage />
      </MemoryRouter>,
    );

    await waitFor(() => expect(screen.getByText("56,246")).toBeInTheDocument());
    expect(screen.getByText("notes.md")).toBeInTheDocument();

    const fileInput = screen.getByLabelText(/Choose document file/i);
    await user.upload(fileInput, new File(["# Hello"], "lec.md", { type: "text/markdown" }));
    await user.click(screen.getByRole("button", { name: /Upload & Ingest/i }));

    await waitFor(() => expect(screen.getByText(/Indexed 2 chunks in 0\.15 s/i)).toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: /Delete notes\.md/i }));
    await waitFor(() => expect(delSpy).toHaveBeenCalledWith("abc123"));
  });
});

describe("DashboardPage", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("renders KPIs, Run A vs B diff, trace waterfall, and guardrail filters", async () => {
    const runB = {
      run_id: "20261211T022842_893741Z",
      dataset_id: "course_starter_v1",
      mode: "unfiltered",
      auto_route: true,
      hybrid_rerank: true,
      model: "qwen2.5:7b",
      verifier_model: "qwen2.5:7b",
      status: "complete",
      k_values: [3, 5, 10],
      total_cases: 36,
      total_generated: 29,
      total_withheld: 7,
      total_errors: 0,
      delivered_rate: 0.8056,
      answer_mean_s: 13.97,
      answer_median_s: 12.24,
      by_k: [
        { k: 3, questions: 12, hit_at_k: 0.75, recall_at_k: 0.75, mrr_at_k: 0.6528, generated: 11, withheld: 1, errors: 0, delivered_rate: 0.9167, retrieval_mean_s: 1.75, answer_mean_s: 14.5, answer_median_s: 12.24, stage_means_ms: {} },
      ],
    };
    const runA = { ...runB, run_id: "20261210T103441_291711Z", mode: "course", delivered_rate: 0.7778, answer_median_s: 3.36 };

    vi.spyOn(api, "listRuns").mockResolvedValue({ runs: [runB, runA] });
    vi.spyOn(api, "diffRuns").mockResolvedValue({
      run_a: runA,
      run_b: runB,
      delta_delivered_rate: 0.0278,
      delta_answer_median_s: 8.88,
      cases: [{ case_id: "y4s1_nlp_01", k: 3, course: "CS4248", kind_a: "withheld", kind_b: "generated", rank_a: 2, rank_b: 1, answer_s_a: 4.1, answer_s_b: 12.0, delta_answer_s: 7.9 }],
    });
    vi.spyOn(api, "listTraces").mockResolvedValue({
      total_traces: 1,
      stage_mean_ms: { retrieval: 250 },
      traces: [{ trace_id: "trace1234abcd", filename: "t.json", started_at_utc: "2026-12-15T00:00:00Z", status: "ok", span_count: 2, total_root_ms: 1500, stage_totals_ms: {} }],
    });
    vi.spyOn(api, "getTrace").mockResolvedValue({
      trace_id: "trace1234abcd",
      filename: "t.json",
      status: "ok",
      error_type: null,
      spans: [
        { span_id: "s1", parent_span_id: null, name: "retrieval", duration_ms: 250, status: "ok", metrics: {} },
        { span_id: "s2", parent_span_id: "s1", name: "vector_search", duration_ms: 110, status: "ok", metrics: {} },
      ],
    });
    vi.spyOn(api, "getGuardrails").mockResolvedValue({
      total_events: 12,
      by_layer: { input: 5, retrieval: 7 },
      by_action: { block: 2, redact: 1, pass: 9 },
      by_guardrail: { prompt_injection_input: 2 },
      recent_events: [
        { timestamp_utc: "2026-12-15T00:00:00Z", layer: "input", guardrail: "prompt_injection_input", action: "block", reason: "instruction_override", details: {} },
      ],
    });

    render(
      <ThemeProvider>
        <MemoryRouter>
          <DashboardPage />
        </MemoryRouter>
      </ThemeProvider>,
    );

    await waitFor(() => expect(screen.getByText("80.6%")).toBeInTheDocument());
    await waitFor(() => expect(screen.getByText("y4s1_nlp_01")).toBeInTheDocument());
    await waitFor(() => expect(screen.getByText(/vector_search/i)).toBeInTheDocument());
    expect(screen.getByText("prompt_injection_input")).toBeInTheDocument();
  });
});
