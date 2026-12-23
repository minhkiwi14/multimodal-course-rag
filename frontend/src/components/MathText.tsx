import katex from "katex";
import "katex/dist/katex.min.css";

interface MathTextProps {
  text: string;
  onSelectCitation?: (num: number) => void;
}

type Segment =
  | { kind: "text"; value: string }
  | { kind: "math"; value: string; display: boolean };

// Matches $$...$$, \[...\], \(...\), or single-line $...$ (avoiding literal prices like $100).
const MATH_REGEX =
  /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<!\\)\$([^\s$][^$\n]*?[^\s$]|\S)\$(?!\d)/g;

export function splitMathSegments(input: string): Segment[] {
  const segments: Segment[] = [];
  let cursor = 0;
  let match: RegExpExecArray | null;
  MATH_REGEX.lastIndex = 0;

  while ((match = MATH_REGEX.exec(input)) !== null) {
    if (match.index > cursor) {
      segments.push({ kind: "text", value: input.slice(cursor, match.index) });
    }
    const displayExpr = match[1] ?? match[2];
    const inlineExpr = match[3] ?? match[4];
    if (displayExpr !== undefined) {
      segments.push({ kind: "math", value: displayExpr.trim(), display: true });
    } else if (inlineExpr !== undefined) {
      segments.push({ kind: "math", value: inlineExpr.trim(), display: false });
    }
    cursor = MATH_REGEX.lastIndex;
  }

  if (cursor < input.length) {
    segments.push({ kind: "text", value: input.slice(cursor) });
  }
  return segments;
}

function renderPlainWithCitations(text: string, keyPrefix: string, onSelectCitation?: (num: number) => void) {
  if (!onSelectCitation) return <span key={keyPrefix}>{text}</span>;
  const parts = text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+(?:\s*,\s*\d+)*)\]$/);
    if (!match) return <span key={`${keyPrefix}-${idx}`}>{part}</span>;
    const nums = match[1].split(",").map((s) => Number(s.trim()));
    return (
      <span key={`${keyPrefix}-${idx}`} className="inline-flex items-center gap-0.5 mx-0.5 align-baseline">
        {nums.map((n) => (
          <button
            key={n}
            type="button"
            onClick={() => onSelectCitation(n)}
            className="inline-flex items-center rounded bg-indigo-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 hover:bg-indigo-200 dark:bg-cyan-500/20 dark:text-cyan-300 dark:hover:bg-cyan-500/30 transition-colors"
            title={`Jump to source [${n}]`}
          >
            [{n}]
          </button>
        ))}
      </span>
    );
  });
}

export function MathText({ text, onSelectCitation }: MathTextProps) {
  const segments = splitMathSegments(text);
  return (
    <>
      {segments.map((seg, idx) => {
        if (seg.kind === "text") {
          return renderPlainWithCitations(seg.value, `t-${idx}`, onSelectCitation);
        }
        const html = katex.renderToString(seg.value, {
          displayMode: seg.display,
          throwOnError: false,
          strict: false,
        });
        if (seg.display) {
          return (
            <div
              key={`m-${idx}`}
              className="my-2 overflow-x-auto py-1"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        }
        return (
          <span
            key={`m-${idx}`}
            className="mx-0.5 inline-block align-baseline"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      })}
    </>
  );
}
