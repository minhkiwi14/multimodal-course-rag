import { useCallback, useEffect, useState, type DragEvent, type FormEvent } from "react";
import { CheckCircle2, FileUp, Loader2, Trash2, XCircle } from "lucide-react";
import { api } from "../api/client";
import type { CorpusSummaryResponse, IngestJobStatus } from "../api/types";

const STEPS = ["validating", "extracting", "chunking", "splitting", "embedding", "upserting", "completed"];

export function IngestPage() {
  const [corpus, setCorpus] = useState<CorpusSummaryResponse | null>(null);
  const [jobs, setJobs] = useState<IngestJobStatus[]>([]);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [course, setCourse] = useState("CS2040C");
  const [year, setYear] = useState("Y2");
  const [semester, setSemester] = useState("S1");
  const [docType, setDocType] = useState("notes");
  const [replace, setReplace] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<IngestJobStatus | null>(null);

  const refreshData = useCallback(async () => {
    try {
      const [c, j] = await Promise.all([api.getCorpus(), api.listJobs()]);
      setCorpus(c);
      setJobs(j.jobs);
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    void refreshData();
  }, [refreshData]);

  // Poll active ingestion job until completed or failed
  useEffect(() => {
    if (!activeJob || activeJob.status === "completed" || activeJob.status === "failed") return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await api.getJob(activeJob.job_id);
        setActiveJob(updated);
        if (updated.status === "completed" || updated.status === "failed") {
          void refreshData();
        }
      } catch {
        // ignore transient poll error
      }
    }, 400);
    return () => window.clearInterval(timer);
  }, [activeJob, refreshData]);

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      setSelectedFile(file);
      setError(null);
    }
  };

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please choose a PDF, PPTX, DOCX, TXT, or MD file.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("course", course.trim());
      form.append("year", year.trim());
      form.append("semester", semester.trim());
      form.append("doc_type", docType);
      form.append("replace", String(replace));

      const accepted = await api.uploadDocument(form);
      const initialStatus = await api.getJob(accepted.job_id);
      setActiveJob(initialStatus);
      setSelectedFile(null);
      if (initialStatus.status === "completed" || initialStatus.status === "failed") {
        await refreshData();
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (fileId: string) => {
    setError(null);
    try {
      await api.deleteUploadedFile(fileId);
      await refreshData();
    } catch (err) {
      setError((err as Error).message);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-900 dark:text-zinc-100">Live Data Ingestion Pipeline</h1>
        <p className="mt-1 text-xs text-slate-500 dark:text-zinc-400">
          Upload course materials to run Extract → Chunk (1200c/150c) → Token-Safe Split (≤512) → Embed → Qdrant Upsert
          incrementally without rebuilding the full index.
        </p>
      </div>

      {/* Corpus KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">Indexed Chunks</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 dark:text-zinc-100">
            {corpus ? corpus.total_chunks.toLocaleString() : "—"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">Indexed Courses</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 dark:text-zinc-100">
            {corpus ? corpus.total_courses : "—"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs font-medium text-slate-500 dark:text-zinc-400">Uploaded Documents</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-indigo-600 dark:text-cyan-400">
            {corpus ? corpus.uploaded_files_count : "—"}
          </p>
        </div>
      </div>

      {/* Upload Form */}
      <form
        onSubmit={handleUpload}
        className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900"
      >
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
            dragging
              ? "border-indigo-500 bg-indigo-50/50 dark:border-cyan-400 dark:bg-cyan-500/10"
              : "border-slate-300 bg-slate-50/60 dark:border-zinc-700 dark:bg-zinc-950/60"
          }`}
        >
          <FileUp className="mb-2 h-7 w-7 text-indigo-600 dark:text-cyan-400" />
          <p className="text-sm font-medium text-slate-800 dark:text-zinc-200">
            {selectedFile ? selectedFile.name : "Drag & drop a document here, or browse"}
          </p>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-zinc-400">
            Supported: .pdf, .pptx, .docx, .txt, .md (max 50 MB)
          </p>
          <label className="mt-3 inline-flex cursor-pointer items-center rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200">
            <span>Choose File</span>
            <input
              type="file"
              aria-label="Choose document file"
              accept=".pdf,.pptx,.docx,.txt,.md"
              onChange={(e) => {
                setSelectedFile(e.target.files?.[0] ?? null);
                setError(null);
              }}
              className="sr-only"
            />
          </label>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Course Code
            <input
              type="text"
              aria-label="Course Code"
              value={course}
              onChange={(e) => setCourse(e.target.value)}
              required
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Year
            <input
              type="text"
              aria-label="Year"
              value={year}
              onChange={(e) => setYear(e.target.value)}
              placeholder="Y2"
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Semester
            <input
              type="text"
              aria-label="Semester"
              value={semester}
              onChange={(e) => setSemester(e.target.value)}
              placeholder="S1"
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Document Type
            <select
              aria-label="Document Type"
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-100"
            >
              <option value="lecture">Lecture</option>
              <option value="tutorial">Tutorial</option>
              <option value="assignment">Assignment</option>
              <option value="notes">Notes</option>
              <option value="reading">Reading</option>
              <option value="other">Other</option>
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-zinc-400 cursor-pointer">
            <input
              type="checkbox"
              checked={replace}
              onChange={(e) => setReplace(e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Replace existing document if already uploaded
          </label>

          <button
            type="submit"
            disabled={submitting || !selectedFile}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50 dark:bg-cyan-500 dark:text-zinc-950 dark:hover:bg-cyan-400 transition-colors"
          >
            {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
            <span>Upload & Ingest</span>
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-300">
            {error}
          </div>
        )}
      </form>

      {/* Active Job Progress */}
      {activeJob && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {activeJob.status === "completed" ? (
                <CheckCircle2 className="h-5 w-5 text-emerald-500" />
              ) : activeJob.status === "failed" ? (
                <XCircle className="h-5 w-5 text-rose-500" />
              ) : (
                <Loader2 className="h-5 w-5 animate-spin text-indigo-600 dark:text-cyan-400" />
              )}
              <span className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
                {activeJob.filename} ({activeJob.course})
              </span>
            </div>
            <span className="font-mono text-xs text-slate-500 dark:text-zinc-400">
              {Math.round(activeJob.progress * 100)}% · {activeJob.step}
            </span>
          </div>

          <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-zinc-800">
            <div
              className={`h-full transition-all duration-300 ${
                activeJob.status === "failed"
                  ? "bg-rose-500"
                  : activeJob.status === "completed"
                    ? "bg-emerald-500"
                    : "bg-indigo-600 dark:bg-cyan-400"
              }`}
              style={{ width: `${Math.max(5, Math.round(activeJob.progress * 100))}%` }}
            />
          </div>

          <div className="mt-2 flex flex-wrap gap-1.5">
            {STEPS.map((step) => {
              const activeIdx = STEPS.indexOf(activeJob.step);
              const stepIdx = STEPS.indexOf(step);
              const done = activeJob.status === "completed" || (activeIdx >= 0 && stepIdx <= activeIdx);
              return (
                <span
                  key={step}
                  className={`rounded-md px-2 py-0.5 font-mono text-[11px] ${
                    done
                      ? "bg-indigo-50 text-indigo-700 dark:bg-cyan-500/15 dark:text-cyan-300"
                      : "bg-slate-100 text-slate-400 dark:bg-zinc-800 dark:text-zinc-500"
                  }`}
                >
                  {step}
                </span>
              );
            })}
          </div>

          <p className="mt-2 text-xs text-slate-600 dark:text-zinc-300">{activeJob.message}</p>
        </div>
      )}

      {/* Uploaded Documents Table */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
        <h2 className="mb-3 text-sm font-semibold text-slate-900 dark:text-zinc-100">Uploaded Documents</h2>
        {!corpus || corpus.uploaded_files.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-zinc-400">
            No documents uploaded via the Web UI yet. Core indexed course materials remain intact.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th className="py-2 pr-3 font-medium">File</th>
                  <th className="py-2 pr-3 font-medium">Course</th>
                  <th className="py-2 pr-3 font-medium">Type</th>
                  <th className="py-2 pr-3 font-medium">Chunks</th>
                  <th className="py-2 pr-3 font-medium">Split (&gt;512 tok)</th>
                  <th className="py-2 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-zinc-800/70">
                {corpus.uploaded_files.map((doc) => (
                  <tr key={doc.file_id}>
                    <td className="py-2.5 pr-3 font-medium text-slate-800 dark:text-zinc-200">{doc.filename}</td>
                    <td className="py-2.5 pr-3 font-mono">{doc.course}</td>
                    <td className="py-2.5 pr-3 capitalize">{doc.doc_type}</td>
                    <td className="py-2.5 pr-3 font-mono">{doc.chunks_created}</td>
                    <td className="py-2.5 pr-3 font-mono">{doc.split_chunks}</td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => void handleDelete(doc.file_id)}
                        aria-label={`Delete ${doc.filename}`}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-200 px-2.5 py-1 text-rose-700 hover:bg-rose-50 dark:border-rose-500/30 dark:text-rose-300 dark:hover:bg-rose-500/10"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Recent Jobs */}
      {jobs.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <h2 className="mb-3 text-sm font-semibold text-slate-900 dark:text-zinc-100">Recent Ingestion Jobs</h2>
          <div className="space-y-2 text-xs">
            {jobs.slice(0, 8).map((j) => (
              <div
                key={j.job_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-100 px-3 py-2 dark:border-zinc-800"
              >
                <span className="font-medium text-slate-800 dark:text-zinc-200">
                  {j.filename} <span className="font-mono text-slate-500">({j.course})</span>
                </span>
                <span className="font-mono text-slate-500 dark:text-zinc-400">
                  {j.status} · {j.message}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
