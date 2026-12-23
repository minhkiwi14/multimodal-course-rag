import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import type {
  EvaluationRunSummary,
  GuardrailSummaryResponse,
  RunDiffResponse,
  TraceDetailResponse,
  TraceListResponse,
} from "../api/types";
import { useTheme } from "../context/ThemeContext";

function pct(value: number | null | undefined): string {
  if (value == null) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export function DashboardPage() {
  const { theme } = useTheme();
  const [searchParams] = useSearchParams();
  const [runs, setRuns] = useState<EvaluationRunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [compareRunId, setCompareRunId] = useState<string>("");
  const [diff, setDiff] = useState<RunDiffResponse | null>(null);
  const [traces, setTraces] = useState<TraceListResponse | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<TraceDetailResponse | null>(null);
  const [guardrails, setGuardrails] = useState<GuardrailSummaryResponse | null>(null);
  const [grLayer, setGrLayer] = useState("");
  const [grAction, setGrAction] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.listRuns(), api.listTraces(20), api.getGuardrails({ limit: 40 })])
      .then(([runRes, traceRes, grRes]) => {
        setRuns(runRes.runs);
        if (runRes.runs[0]) setSelectedRunId(runRes.runs[0].run_id);
        if (runRes.runs[1]) setCompareRunId(runRes.runs[1].run_id);
        setTraces(traceRes);
        setGuardrails(grRes);
        const queryTrace = searchParams.get("trace") || traceRes.traces[0]?.trace_id;
        if (queryTrace) {
          api.getTrace(queryTrace).then(setSelectedTrace).catch(() => {});
        }
      })
      .catch((err) => setError((err as Error).message));
  }, [searchParams]);

  useEffect(() => {
    if (!selectedRunId || !compareRunId || selectedRunId === compareRunId) {
      setDiff(null);
      return;
    }
    api.diffRuns(compareRunId, selectedRunId).then(setDiff).catch(() => setDiff(null));
  }, [selectedRunId, compareRunId]);

  useEffect(() => {
    api
      .getGuardrails({ layer: grLayer || undefined, action: grAction || undefined, limit: 40 })
      .then(setGuardrails)
      .catch(() => {});
  }, [grLayer, grAction]);

  const activeRun = runs.find((r) => r.run_id === selectedRunId) ?? runs[0] ?? null;

  const kChartData = (activeRun?.by_k ?? []).map((row) => ({
    k: `k=${row.k}`,
    Hit: row.hit_at_k != null ? Number((row.hit_at_k * 100).toFixed(1)) : 0,
    Recall: row.recall_at_k != null ? Number((row.recall_at_k * 100).toFixed(1)) : 0,
    MRR: row.mrr_at_k != null ? Number((row.mrr_at_k * 100).toFixed(1)) : 0,
    Delivered: Number((row.delivered_rate * 100).toFixed(1)),
    MeanLatency: row.answer_mean_s,
    MedianLatency: row.answer_median_s,
  }));

  const avgRecall =
    activeRun && activeRun.by_k.length
      ? activeRun.by_k.reduce((acc, row) => acc + (row.recall_at_k ?? 0), 0) / activeRun.by_k.length
      : null;
  const avgMrr =
    activeRun && activeRun.by_k.length
      ? activeRun.by_k.reduce((acc, row) => acc + (row.mrr_at_k ?? 0), 0) / activeRun.by_k.length
      : null;

  const gridColor = theme === "dark" ? "#27272a" : "#e2e8f0";
  const axisColor = theme === "dark" ? "#a1a1aa" : "#64748b";
  const tooltipStyle = {
    backgroundColor: theme === "dark" ? "#18181b" : "#ffffff",
    borderColor: theme === "dark" ? "#3f3f46" : "#e2e8f0",
    color: theme === "dark" ? "#f4f4f5" : "#0f172a",
    borderRadius: "0.75rem",
    fontSize: "12px",
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 dark:text-zinc-100">
            Evaluation &amp; Observability Dashboard
          </h1>
          <p className="mt-1 text-xs text-slate-500 dark:text-zinc-400">
            Track Hit@k, Recall@k, MRR@k, stage latency waterfalls, Run A vs. Run B diffs, and guardrail audit events.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Run
            <select
              aria-label="Primary evaluation run"
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
            >
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} ({r.mode})
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-zinc-400">
            Baseline (Diff)
            <select
              aria-label="Baseline comparison run"
              value={compareRunId}
              onChange={(e) => setCompareRunId(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200"
            >
              <option value="">None</option>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} ({r.mode})
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* KPI Row */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-slate-500 dark:text-zinc-400">Delivered Verified (Answerable)</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-emerald-600 dark:text-emerald-400">
            {activeRun
              ? activeRun.model.startsWith("retrieve-only")
                ? "N/A"
                : pct(activeRun.delivered_rate)
              : "—"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {activeRun
              ? activeRun.model.startsWith("retrieve-only")
                ? "retrieve-only benchmark"
                : `${activeRun.total_generated}/${activeRun.total_answerable ?? activeRun.total_cases} answerable` +
                  (activeRun.total_safely_blocked ? ` · ${activeRun.total_safely_blocked} blocked` : "") +
                  ` · ${activeRun.total_errors} err`
              : ""}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-slate-500 dark:text-zinc-400">Mean Recall@k</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-indigo-600 dark:text-cyan-400">{pct(avgRecall)}</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-slate-500 dark:text-zinc-400">Mean MRR@k</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-indigo-600 dark:text-cyan-400">{pct(avgMrr)}</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-slate-500 dark:text-zinc-400">Median Answer Time</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 dark:text-zinc-100">
            {activeRun ? `${activeRun.answer_median_s.toFixed(2)} s` : "—"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {activeRun ? `mean ${activeRun.answer_mean_s.toFixed(2)} s` : ""}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-zinc-800 dark:bg-zinc-900">
          <p className="text-xs text-slate-500 dark:text-zinc-400">Guardrail Events</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-slate-900 dark:text-zinc-100">
            {guardrails ? guardrails.total_events : "—"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {guardrails ? `${guardrails.by_action.block ?? 0} blocked · ${guardrails.by_action.redact ?? 0} redacted` : ""}
          </p>
        </div>
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <h2 className="mb-4 text-sm font-semibold text-slate-900 dark:text-zinc-100">
            Retrieval &amp; Delivery Quality by top-k (%)
          </h2>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={kChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                <XAxis dataKey="k" stroke={axisColor} fontSize={12} />
                <YAxis domain={[0, 100]} stroke={axisColor} fontSize={12} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="Hit" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="MRR" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Delivered" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <h2 className="mb-4 text-sm font-semibold text-slate-900 dark:text-zinc-100">
            Answer Stage Latency by top-k (seconds)
          </h2>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={kChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                <XAxis dataKey="k" stroke={axisColor} fontSize={12} />
                <YAxis stroke={axisColor} fontSize={12} />
                <Tooltip contentStyle={tooltipStyle} />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="MeanLatency" name="Mean (s)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="MedianLatency" name="Median (s)" fill="#06b6d4" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Run A vs Run B Diff */}
      {diff && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
              Run Diff: {diff.run_a.run_id} → {diff.run_b.run_id}
            </h2>
            <div className="flex gap-3 font-mono text-xs">
              <span className={diff.delta_delivered_rate >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600"}>
                Δ Delivered: {(diff.delta_delivered_rate * 100 >= 0 ? "+" : "") + (diff.delta_delivered_rate * 100).toFixed(1)}%
              </span>
              <span className={diff.delta_answer_median_s <= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600"}>
                Δ Median: {(diff.delta_answer_median_s >= 0 ? "+" : "") + diff.delta_answer_median_s.toFixed(2)} s
              </span>
            </div>
          </div>

          <div className="max-h-64 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th className="py-2 pr-3">Case</th>
                  <th className="py-2 pr-3">k</th>
                  <th className="py-2 pr-3">Outcome (A → B)</th>
                  <th className="py-2 pr-3">Rank (A → B)</th>
                  <th className="py-2 text-right">Δ Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-zinc-800/70">
                {diff.cases.slice(0, 24).map((c) => (
                  <tr key={`${c.case_id}-${c.k}`}>
                    <td className="py-1.5 pr-3 font-mono">{c.case_id}</td>
                    <td className="py-1.5 pr-3 font-mono">{c.k}</td>
                    <td className="py-1.5 pr-3">
                      {c.kind_a ?? "—"} → <span className="font-medium">{c.kind_b ?? "—"}</span>
                    </td>
                    <td className="py-1.5 pr-3 font-mono">
                      {c.rank_a ?? "—"} → {c.rank_b ?? "—"}
                    </td>
                    <td className="py-1.5 text-right font-mono">
                      {c.delta_answer_s != null ? `${c.delta_answer_s >= 0 ? "+" : ""}${c.delta_answer_s.toFixed(2)}s` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Trace Waterfall & Guardrail Audit */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Trace Waterfall */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-3 flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
              Trace Span Waterfall ({traces?.total_traces ?? 0} total)
            </h2>
            {traces && traces.traces.length > 0 && (
              <select
                aria-label="Select trace"
                value={selectedTrace?.trace_id ?? ""}
                onChange={(e) => {
                  if (e.target.value) {
                    api.getTrace(e.target.value).then(setSelectedTrace).catch(() => {});
                  }
                }}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] dark:border-zinc-700 dark:bg-zinc-950"
              >
                {traces.traces.map((t) => (
                  <option key={t.trace_id} value={t.trace_id}>
                    {t.trace_id.slice(0, 10)} ({(t.total_root_ms / 1000).toFixed(2)}s)
                  </option>
                ))}
              </select>
            )}
          </div>

          {!selectedTrace ? (
            <p className="text-xs text-slate-500 dark:text-zinc-400">No traces recorded yet.</p>
          ) : (
            <div className="max-h-72 space-y-2 overflow-auto pr-1">
              {selectedTrace.spans.map((span) => {
                const maxMs = Math.max(...selectedTrace.spans.map((s) => s.duration_ms), 1);
                const widthPct = Math.max(3, Math.round((span.duration_ms / maxMs) * 100));
                const isChild = span.parent_span_id !== null;
                return (
                  <div key={span.span_id} className={isChild ? "pl-4" : ""}>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-mono text-slate-700 dark:text-zinc-300">
                        {isChild ? "↳ " : ""}
                        {span.name}
                      </span>
                      <span className="font-mono text-slate-500 dark:text-zinc-400">
                        {span.duration_ms.toFixed(1)} ms
                      </span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full rounded-full bg-slate-100 dark:bg-zinc-800">
                      <div
                        className={`h-full rounded-full ${
                          isChild ? "bg-indigo-400 dark:bg-cyan-500/70" : "bg-indigo-600 dark:bg-cyan-400"
                        }`}
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Guardrail Audit */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">Guardrail Audit Log</h2>
            <div className="flex gap-2">
              <select
                aria-label="Filter guardrail layer"
                value={grLayer}
                onChange={(e) => setGrLayer(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs dark:border-zinc-700 dark:bg-zinc-950"
              >
                <option value="">All layers</option>
                <option value="input">input</option>
                <option value="retrieval">retrieval</option>
                <option value="output">output</option>
              </select>
              <select
                aria-label="Filter guardrail action"
                value={grAction}
                onChange={(e) => setGrAction(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs dark:border-zinc-700 dark:bg-zinc-950"
              >
                <option value="">All actions</option>
                <option value="pass">pass</option>
                <option value="block">block</option>
                <option value="redact">redact</option>
                <option value="route">route</option>
                <option value="sanitize">sanitize</option>
              </select>
            </div>
          </div>

          <div className="max-h-72 space-y-1.5 overflow-auto text-xs">
            {(guardrails?.recent_events ?? []).map((ev, idx) => (
              <div
                key={`${ev.timestamp_utc}-${idx}`}
                className="flex items-center justify-between gap-2 rounded-lg border border-slate-100 px-3 py-2 dark:border-zinc-800"
              >
                <div className="min-w-0">
                  <span className="font-mono font-medium text-slate-800 dark:text-zinc-200">{ev.guardrail}</span>
                  <span className="ml-2 text-slate-500 dark:text-zinc-400">{ev.reason}</span>
                </div>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                    ev.action === "block"
                      ? "bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300"
                      : ev.action === "redact"
                        ? "bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300"
                        : "bg-slate-100 text-slate-600 dark:bg-zinc-800 dark:text-zinc-300"
                  }`}
                >
                  {ev.layer}:{ev.action}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
