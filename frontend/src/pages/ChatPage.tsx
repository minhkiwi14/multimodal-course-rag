import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Compass,
  Globe,
  Loader2,
  Send,
  ShieldAlert,
  Sparkles,
  Zap,
} from "lucide-react";
import { api, streamAsk } from "../api/client";
import type { CourseCount, RoutingInfo, SourceItem } from "../api/types";
import { MarkdownTableText } from "../components/MarkdownTable";
import { SourceCard } from "../components/SourceCard";
import { ToggleSwitch } from "../components/ToggleSwitch";

interface ChatTurn {
  id: string;
  question: string;
  statusMessage: string;
  phase: "streaming" | "verifying" | "done" | "error";
  answer: string;
  answerKind: string;
  warnings: string[];
  routing: RoutingInfo | null;
  sources: SourceItem[];
  cacheHit: boolean;
  usedWebSearch: boolean;
  traceId: string | null;
  elapsedMs: number | null;
  errorDetail: string | null;
}

const STARTER_PROMPTS = [
  "What is the Big-O notation?",
  "Compare TCP and UDP on reliability, flow control, and congestion control.",
  "What is the standard form of a first-order linear ordinary differential equation?",
  "What kind of machine translation evaluation metric is BLEU?",
];

export function ChatPage() {
  const [courses, setCourses] = useState<CourseCount[]>([]);
  const [question, setQuestion] = useState("");
  const [selectedCourse, setSelectedCourse] = useState("");
  const [topK, setTopK] = useState(5);
  const [excludeSolutions, setExcludeSolutions] = useState(false);
  const [useCache, setUseCache] = useState(true);
  const [allowWebSearch, setAllowWebSearch] = useState(false);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [highlightedSource, setHighlightedSource] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    api
      .getCourses()
      .then((res) => setCourses(res.courses))
      .catch(() => setCourses([]));
    return () => abortRef.current?.abort();
  }, []);

  const activeTurn = turns.find((t) => t.id === activeTurnId) ?? turns[turns.length - 1] ?? null;

  const updateTurn = (id: string, patch: (prev: ChatTurn) => ChatTurn) => {
    setTurns((prev) => prev.map((t) => (t.id === id ? patch(t) : t)));
  };

  const submitQuestion = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || busy) return;

    const id = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
    const initial: ChatTurn = {
      id,
      question: trimmed,
      statusMessage: "Starting request...",
      phase: "streaming",
      answer: "",
      answerKind: "",
      warnings: [],
      routing: null,
      sources: [],
      cacheHit: false,
      usedWebSearch: false,
      traceId: null,
      elapsedMs: null,
      errorDetail: null,
    };
    setTurns((prev) => [...prev, initial]);
    setActiveTurnId(id);
    setHighlightedSource(null);
    setQuestion("");
    setBusy(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAsk(
        {
          question: trimmed,
          course: selectedCourse || null,
          auto_route: !selectedCourse,
          top_k: topK,
          exclude_solutions: excludeSolutions,
          use_cache: useCache,
          allow_web_search: allowWebSearch,
          trace: true,
        },
        {
          onStatus: (message) => updateTurn(id, (t) => ({ ...t, statusMessage: message })),
          onGuardrail: (payload) =>
            updateTurn(id, (t) => ({
              ...t,
              warnings: payload.warnings?.length ? payload.warnings : t.warnings,
            })),
          onRouting: (routing) => updateTurn(id, (t) => ({ ...t, routing })),
          onSources: (sources) => updateTurn(id, (t) => ({ ...t, sources })),
          onToken: (delta) => updateTurn(id, (t) => ({ ...t, answer: t.answer + delta })),
          onDraft: (draft) =>
            updateTurn(id, (t) => ({
              ...t,
              phase: "verifying",
              answer: draft,
              statusMessage: "Verifying citations against retrieved passages...",
            })),
          onFinal: (final) =>
            updateTurn(id, (t) => ({
              ...t,
              phase: "done",
              answer: final.answer,
              answerKind: final.answer_kind,
              warnings: final.warnings,
              routing: final.routing ?? t.routing,
              sources: final.sources.length ? final.sources : t.sources,
              cacheHit: final.cache_hit,
              usedWebSearch: Boolean(final.used_web_search),
              traceId: final.trace_id,
              elapsedMs: final.elapsed_ms,
              statusMessage: "",
            })),
          onError: (detail) =>
            updateTurn(id, (t) => ({
              ...t,
              phase: "error",
              errorDetail: detail,
              statusMessage: "",
            })),
        },
        controller.signal,
      );
    } catch (error) {
      if ((error as Error).name !== "AbortError") {
        updateTurn(id, (t) => ({
          ...t,
          phase: "error",
          errorDetail: (error as Error).message || "Request failed",
          statusMessage: "",
        }));
      }
    } finally {
      setBusy(false);
      abortRef.current = null;
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(question);
  };

  const selectCitation = (turnId: string, num: number) => {
    setActiveTurnId(turnId);
    setHighlightedSource(num);
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: Chat Stream & Controls */}
      <section className="flex flex-col gap-4 lg:col-span-8">
        {/* Controls Bar */}
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900">
          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-zinc-400">
            <span>Course</span>
            <select
              aria-label="Course filter"
              value={selectedCourse}
              onChange={(e) => setSelectedCourse(e.target.value)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              <option value="">Auto-Route (All Courses)</option>
              {courses.map((c) => (
                <option key={c.course} value={c.course}>
                  {c.course} ({c.chunks.toLocaleString()})
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-zinc-400">
            <span>top-k</span>
            <select
              aria-label="top-k"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs font-medium text-slate-800 dark:border-zinc-700 dark:bg-zinc-950 dark:text-zinc-200"
            >
              {[3, 5, 10].map((k) => (
                <option key={k} value={k}>
                  k = {k}
                </option>
              ))}
            </select>
          </label>

          <ToggleSwitch
            checked={excludeSolutions}
            onChange={setExcludeSolutions}
            ariaLabel="Exclude solutions"
            label="Exclude solutions"
            accent="indigo"
          />

          <ToggleSwitch
            checked={useCache}
            onChange={setUseCache}
            ariaLabel="Verified cache"
            label="Verified cache"
            accent="emerald"
          />

          <ToggleSwitch
            checked={allowWebSearch}
            onChange={setAllowWebSearch}
            ariaLabel="Web Search Fallback (MCP)"
            title="If no strong course material matches (or verification withholds), search the web via MCP (open-websearch)"
            accent="sky"
            label={
              <>
                <Globe className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                <span>Web Search (MCP)</span>
              </>
            }
          />
        </div>

        {/* Conversation Feed */}
        <div className="flex min-h-[420px] flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-5 dark:border-zinc-800 dark:bg-zinc-900">
          {turns.length === 0 ? (
            <div className="my-auto flex flex-col items-center justify-center py-8 text-center">
              <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 dark:bg-cyan-500/15 dark:text-cyan-400">
                <Sparkles className="h-5 w-5" />
              </div>
              <h1 className="text-lg font-semibold text-slate-900 dark:text-zinc-100">
                Ask anything from your indexed course materials
              </h1>
              <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-zinc-400">
                No course code required — CourseRAG auto-routes across all courses, streams cited answers locally, and
                verifies every claim against your slides.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {STARTER_PROMPTS.map((sample) => (
                  <button
                    key={sample}
                    type="button"
                    onClick={() => void submitQuestion(sample)}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 hover:border-indigo-300 hover:bg-indigo-50/60 dark:border-zinc-800 dark:bg-zinc-950 dark:text-zinc-300 dark:hover:border-cyan-500/50 transition-colors"
                  >
                    {sample}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            turns.map((turn) => {
              const isSelected = activeTurn?.id === turn.id;
              return (
                <article
                  key={turn.id}
                  onClick={() => setActiveTurnId(turn.id)}
                  className={`flex flex-col gap-2.5 rounded-xl border p-4 transition-colors ${
                    isSelected
                      ? "border-indigo-200 bg-slate-50/70 dark:border-cyan-500/40 dark:bg-zinc-950/70"
                      : "border-slate-100 bg-slate-50/30 dark:border-zinc-800/70 dark:bg-zinc-950/30"
                  }`}
                >
                  {/* User prompt */}
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-sm font-semibold text-slate-900 dark:text-zinc-100">{turn.question}</p>
                    {turn.routing?.routed_course && (
                      <span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-medium text-indigo-700 dark:bg-cyan-500/15 dark:text-cyan-300">
                        <Compass className="h-3 w-3" />
                        {turn.routing.routed_course} · {turn.routing.route_mode}
                      </span>
                    )}
                  </div>

                  {/* Status / Verification Badge */}
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    {turn.phase === "streaming" && (
                      <span className="inline-flex items-center gap-1.5 text-indigo-600 dark:text-cyan-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        {turn.statusMessage || "Generating..."}
                      </span>
                    )}
                    {turn.phase === "verifying" && (
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-0.5 font-medium text-amber-700 dark:bg-amber-500/15 dark:text-amber-300">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        Verifying citations against retrieved passages...
                      </span>
                    )}
                    {turn.phase === "done" && turn.answerKind === "generated" && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 font-medium text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Citations Verified
                      </span>
                    )}
                    {turn.phase === "done" &&
                      (turn.answerKind === "input_blocked" || turn.answerKind === "policy_refusal") && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 font-medium text-rose-700 dark:bg-rose-500/15 dark:text-rose-300">
                          <ShieldAlert className="h-3.5 w-3.5" />
                          Guardrail Blocked ({turn.answerKind})
                        </span>
                      )}
                    {turn.phase === "done" &&
                      turn.answerKind !== "generated" &&
                      turn.answerKind !== "input_blocked" &&
                      turn.answerKind !== "policy_refusal" && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 font-medium text-amber-700 dark:bg-amber-500/15 dark:text-amber-300">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          {turn.answerKind || "Withheld"}
                        </span>
                      )}
                    {turn.cacheHit && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-sky-50 px-2 py-0.5 font-medium text-sky-700 dark:bg-sky-500/15 dark:text-sky-300">
                        <Zap className="h-3 w-3" />
                        Verified Cache Hit
                      </span>
                    )}
                    {turn.usedWebSearch && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-sky-100 px-2.5 py-0.5 font-medium text-sky-700 dark:bg-sky-500/20 dark:text-sky-300">
                        <Globe className="h-3 w-3" />
                        MCP Web Search
                      </span>
                    )}
                  </div>

                  {/* Answer body */}
                  {turn.errorDetail ? (
                    <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-300">
                      Error: {turn.errorDetail}
                    </div>
                  ) : (
                    turn.answer && (
                      <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800 dark:text-zinc-200">
                        <MarkdownTableText text={turn.answer} onSelectCitation={(n) => selectCitation(turn.id, n)} />
                      </div>
                    )
                  )}

                  {/* Recovered original figures paired with captions */}
                  {turn.sources.some((s) => s.asset_type === "image" && s.asset_url) && (
                    <div className="grid gap-3 pt-1 sm:grid-cols-2">
                      {turn.sources
                        .filter((s) => s.asset_type === "image" && s.asset_url)
                        .slice(0, 2)
                        .map((fig) => (
                          <figure
                            key={`fig-${turn.id}-${fig.number}`}
                            className="overflow-hidden rounded-lg border border-violet-200 bg-white p-2 dark:border-violet-500/30 dark:bg-zinc-950"
                          >
                            <a href={fig.asset_url!} target="_blank" rel="noreferrer" title="Open full-resolution figure">
                              <img
                                src={fig.asset_url!}
                                alt={fig.caption || `Original figure [${fig.number}]`}
                                loading="lazy"
                                className="max-h-56 w-full rounded object-contain"
                              />
                            </a>
                            <figcaption className="mt-1.5 flex items-start justify-between gap-2 border-t border-slate-100 pt-1.5 text-[11px] text-slate-600 dark:border-zinc-800 dark:text-zinc-300">
                              <span className="font-medium">{fig.caption || fig.label}</span>
                              <button
                                type="button"
                                onClick={() => selectCitation(turn.id, fig.number)}
                                className="shrink-0 rounded bg-indigo-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-700 hover:bg-indigo-200 dark:bg-cyan-500/20 dark:text-cyan-300"
                              >
                                [{fig.number}]
                              </button>
                            </figcaption>
                          </figure>
                        ))}
                    </div>
                  )}

                  {/* Warnings */}
                  {turn.warnings.length > 0 && (
                    <div className="space-y-1 rounded-lg border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-xs text-amber-800 dark:border-amber-500/25 dark:bg-amber-500/10 dark:text-amber-200">
                      {turn.warnings.map((w, i) => (
                        <p key={i}>• {w}</p>
                      ))}
                    </div>
                  )}

                  {/* Footer telemetry */}
                  {turn.phase === "done" && (
                    <div className="flex flex-wrap items-center gap-3 pt-1 text-[11px] text-slate-500 dark:text-zinc-400">
                      {turn.elapsedMs != null && (
                        <span className="inline-flex items-center gap-1 font-mono">
                          <Clock className="h-3 w-3" />
                          {(turn.elapsedMs / 1000).toFixed(2)} s
                        </span>
                      )}
                      <span>{turn.sources.length} source(s)</span>
                      {turn.traceId && (
                        <Link
                          to={`/dashboard?trace=${encodeURIComponent(turn.traceId)}`}
                          className="font-mono text-indigo-600 hover:underline dark:text-cyan-400"
                        >
                          trace:{turn.traceId.slice(0, 8)}
                        </Link>
                      )}
                    </div>
                  )}
                </article>
              );
            })
          )}
        </div>

        {/* Input Form */}
        <form onSubmit={handleSubmit} className="flex gap-2">
          <input
            type="text"
            aria-label="Ask a course question"
            placeholder="Ask a question about your lectures, slides, or notes..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            disabled={busy}
            className="flex-1 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-100 dark:placeholder:text-zinc-500 dark:focus:border-cyan-400"
          />
          <button
            type="submit"
            disabled={busy || !question.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50 dark:bg-cyan-500 dark:text-zinc-950 dark:hover:bg-cyan-400 transition-colors"
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            <span>Ask</span>
          </button>
        </form>
      </section>

      {/* Right: Retrieved Sources Panel */}
      <aside className="flex flex-col gap-3 lg:col-span-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-zinc-100">
            Retrieved Sources {activeTurn ? `(${activeTurn.sources.length})` : ""}
          </h2>
          {highlightedSource != null && (
            <button
              type="button"
              onClick={() => setHighlightedSource(null)}
              className="text-xs text-indigo-600 hover:underline dark:text-cyan-400"
            >
              Clear highlight
            </button>
          )}
        </div>

        {!activeTurn || activeTurn.sources.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-white/60 p-6 text-center text-xs text-slate-500 dark:border-zinc-800 dark:bg-zinc-900/50 dark:text-zinc-400">
            Retrieved lecture slides and citations will appear here immediately after Qdrant search.
          </div>
        ) : (
          <div className="flex flex-col gap-2.5">
            {activeTurn.sources.map((src) => (
              <SourceCard key={`${activeTurn.id}-${src.number}`} source={src} highlighted={highlightedSource === src.number} />
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}
