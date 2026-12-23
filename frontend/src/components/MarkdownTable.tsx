import { MathText } from "./MathText";

interface MarkdownTableTextProps {
  text: string;
  onSelectCitation?: (num: number) => void;
}

export type MarkdownBlock =
  | { kind: "text"; value: string }
  | { kind: "table"; headers: string[]; rows: string[][] };

const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/;

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return trimmed.split("|").map((cell) => cell.trim());
}

export function parseMarkdownBlocks(input: string): MarkdownBlock[] {
  if (!input) return [];
  const lines = input.split(/\r?\n/);
  const blocks: MarkdownBlock[] = [];
  let textBuf: string[] = [];

  const flushText = () => {
    if (textBuf.length > 0) {
      blocks.push({ kind: "text", value: textBuf.join("\n") });
      textBuf = [];
    }
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (
      i + 1 < lines.length &&
      line.includes("|") &&
      TABLE_SEP_RE.test(lines[i + 1])
    ) {
      flushText();
      const headers = splitTableRow(line);
      const rows: string[][] = [];
      let j = i + 2;
      while (j < lines.length && lines[j].includes("|") && lines[j].trim().length > 0) {
        rows.push(splitTableRow(lines[j]));
        j += 1;
      }
      blocks.push({ kind: "table", headers, rows });
      i = j;
      continue;
    }
    textBuf.push(line);
    i += 1;
  }
  flushText();
  return blocks;
}

export function MarkdownTableText({ text, onSelectCitation }: MarkdownTableTextProps) {
  const blocks = parseMarkdownBlocks(text);
  if (blocks.length === 1 && blocks[0].kind === "text") {
    return <MathText text={blocks[0].value} onSelectCitation={onSelectCitation} />;
  }

  return (
    <div className="space-y-2">
      {blocks.map((block, idx) => {
        if (block.kind === "text") {
          const cleaned = block.value.replace(/^\n+|\n+$/g, "");
          if (!cleaned) return null;
          return (
            <div key={`p-${idx}`} className="whitespace-pre-wrap">
              <MathText text={cleaned} onSelectCitation={onSelectCitation} />
            </div>
          );
        }

        return (
          <div
            key={`tbl-${idx}`}
            className="overflow-x-auto rounded-lg border border-slate-200 dark:border-zinc-700"
          >
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs dark:divide-zinc-700">
              <thead className="bg-slate-50 dark:bg-zinc-800/80">
                <tr>
                  {block.headers.map((header, hIdx) => (
                    <th
                      key={hIdx}
                      className="px-2.5 py-1.5 font-semibold text-slate-700 dark:text-zinc-200"
                    >
                      <MathText text={header} onSelectCitation={onSelectCitation} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white dark:divide-zinc-800 dark:bg-zinc-900/60">
                {block.rows.map((row, rIdx) => (
                  <tr key={rIdx} className="hover:bg-slate-50/70 dark:hover:bg-zinc-800/40">
                    {block.headers.map((_, cIdx) => (
                      <td key={cIdx} className="px-2.5 py-1.5 text-slate-700 dark:text-zinc-300">
                        <MathText text={row[cIdx] ?? ""} onSelectCitation={onSelectCitation} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
    </div>
  );
}
