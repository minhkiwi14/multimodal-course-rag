import { useState } from "react";
import { ChevronDown, ChevronUp, ExternalLink, Eye, EyeOff, FileText, Globe, Image as ImageIcon, Table2 } from "lucide-react";
import type { SourceItem } from "../api/types";
import { MarkdownTableText } from "./MarkdownTable";

interface SourceCardProps {
  source: SourceItem;
  highlighted?: boolean;
}

export function SourceCard({ source, highlighted = false }: SourceCardProps) {
  const [expanded, setExpanded] = useState(highlighted);
  const [showSlide, setShowSlide] = useState(false);
  const [slideError, setSlideError] = useState(false);
  const [assetError, setAssetError] = useState(false);
  const isOpen = expanded || highlighted;
  const assetType = source.asset_type || "text";
  const isWebSource = source.source_type === "web";
  const isImageAsset = !isWebSource && assetType === "image" && Boolean(source.asset_url);
  const isTableAsset = !isWebSource && assetType === "table";

  const shortFile = isWebSource
    ? source.title || source.url || source.relative_path
    : source.relative_path.split("/").pop() || source.relative_path;
  const location = isWebSource
    ? (() => {
        try {
          return new URL(source.url || source.relative_path).hostname.replace(/^www\./, "");
        } catch {
          return "web";
        }
      })()
    : source.unit_type && source.unit_number != null
      ? `${source.unit_type} ${source.unit_number}`
      : source.unit_type || "document";

  const canPreviewPdf =
    !isWebSource &&
    source.relative_path.toLowerCase().endsWith(".pdf") &&
    typeof source.unit_number === "number" &&
    source.unit_number >= 1;

  const previewUrl = canPreviewPdf
    ? `/api/sources/preview?path=${encodeURIComponent(source.relative_path)}&page=${source.unit_number}`
    : null;

  return (
    <div
      id={`source-card-${source.number}`}
      data-highlighted={highlighted ? "true" : "false"}
      className={`rounded-xl border transition-all ${
        highlighted
          ? "border-indigo-500 bg-indigo-50/50 ring-2 ring-indigo-500/20 dark:border-cyan-400 dark:bg-cyan-500/10 dark:ring-cyan-400/20"
          : "border-slate-200 bg-white hover:border-slate-300 dark:border-zinc-800 dark:bg-zinc-900 dark:hover:border-zinc-700"
      }`}
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left"
      >
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-indigo-600 text-xs font-semibold text-white dark:bg-cyan-500 dark:text-zinc-950">
            {source.number}
          </span>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-700 dark:bg-zinc-800 dark:text-zinc-300">
                {source.course || "GENERAL"}
              </span>
              <span className="truncate text-xs font-medium text-slate-800 dark:text-zinc-200" title={source.url || source.relative_path}>
                {shortFile}
              </span>
              {isWebSource && (
                <span className="inline-flex shrink-0 items-center gap-1 rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-medium text-sky-700 dark:bg-sky-500/20 dark:text-sky-300">
                  <Globe className="h-2.5 w-2.5" />
                  Web
                </span>
              )}
              {isImageAsset && (
                <span className="inline-flex shrink-0 items-center gap-1 rounded bg-violet-100 px-1.5 py-0.5 text-[10px] font-medium text-violet-700 dark:bg-violet-500/20 dark:text-violet-300">
                  <ImageIcon className="h-2.5 w-2.5" />
                  Figure
                </span>
              )}
              {isTableAsset && (
                <span className="inline-flex shrink-0 items-center gap-1 rounded bg-teal-100 px-1.5 py-0.5 text-[10px] font-medium text-teal-700 dark:bg-teal-500/20 dark:text-teal-300">
                  <Table2 className="h-2.5 w-2.5" />
                  Table
                </span>
              )}
            </div>
            <div className="mt-0.5 flex items-center gap-2 text-[11px] text-slate-500 dark:text-zinc-400">
              <FileText className="h-3 w-3 shrink-0" />
              <span>{location}</span>
              <span>·</span>
              <span className="font-mono">score {source.score.toFixed(3)}</span>
            </div>
          </div>
        </div>
        {isOpen ? (
          <ChevronUp className="h-4 w-4 shrink-0 text-slate-400" />
        ) : (
          <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
        )}
      </button>

      {isOpen && (
        <div className="border-t border-slate-100 px-3.5 py-2.5 dark:border-zinc-800">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            {isWebSource && (source.url || source.relative_path) ? (
              <a
                href={source.url || source.relative_path}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 font-mono text-[11px] text-sky-600 hover:underline dark:text-sky-400 break-all"
              >
                <ExternalLink className="h-3 w-3 shrink-0" />
                <span>{source.url || source.relative_path}</span>
              </a>
            ) : (
              <p className="font-mono text-[11px] text-slate-400 dark:text-zinc-500 break-all">
                {source.relative_path}
              </p>
            )}
            {previewUrl && (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setSlideError(false);
                    setShowSlide((prev) => !prev);
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-indigo-200 bg-indigo-50 px-2 py-1 text-[11px] font-medium text-indigo-700 hover:bg-indigo-100 dark:border-cyan-500/30 dark:bg-cyan-500/15 dark:text-cyan-300 dark:hover:bg-cyan-500/25 transition-colors"
                >
                  {showSlide ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
                  <span>{showSlide ? "Hide Original Slide" : "View Original Slide"}</span>
                </button>
                <a
                  href={previewUrl}
                  target="_blank"
                  rel="noreferrer"
                  title="Open slide image in new tab"
                  className="inline-flex items-center justify-center rounded-md border border-slate-200 p-1 text-slate-500 hover:bg-slate-100 dark:border-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-800"
                >
                  <ExternalLink className="h-3 w-3" />
                </a>
              </div>
            )}
          </div>

          {showSlide && previewUrl && (
            <div className="mb-2.5 overflow-hidden rounded-lg border border-slate-200 bg-white p-1.5 dark:border-zinc-700">
              {slideError ? (
                <p className="p-2 text-xs text-rose-600">
                  Could not load slide preview. Restart the FastAPI server (`python -m api.server`) if it was started before this feature was added.
                </p>
              ) : (
                <img
                  src={previewUrl}
                  alt={`Original slide preview: ${shortFile} page ${source.unit_number}`}
                  loading="lazy"
                  onError={() => setSlideError(true)}
                  className="w-full rounded object-contain"
                />
              )}
            </div>
          )}

          {isImageAsset && source.asset_url && (
            <figure className="mb-2.5 overflow-hidden rounded-lg border border-violet-200 bg-white p-2 dark:border-violet-500/30 dark:bg-zinc-950">
              {assetError ? (
                <p className="p-2 text-xs text-rose-600">
                  Could not load recovered figure asset.
                </p>
              ) : (
                <a href={source.asset_url} target="_blank" rel="noreferrer" title="Open full-resolution figure">
                  <img
                    src={source.asset_url}
                    alt={source.caption || `Recovered figure from ${shortFile}`}
                    loading="lazy"
                    onError={() => setAssetError(true)}
                    className="max-h-72 w-full rounded object-contain"
                  />
                </a>
              )}
              {source.caption && (
                <figcaption className="mt-1.5 border-t border-slate-100 pt-1.5 text-[11px] font-medium text-slate-600 dark:border-zinc-800 dark:text-zinc-300">
                  {source.caption}
                </figcaption>
              )}
            </figure>
          )}

          <div className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700 dark:text-zinc-300">
            <MarkdownTableText text={source.text} />
          </div>
        </div>
      )}
    </div>
  );
}
