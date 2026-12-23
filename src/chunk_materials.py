"""Split extracted source units into overlapping, traceable chunks."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from observability import cli_trace, traced
from progress import Progress

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "processed" / "extracted" / "documents.jsonl"
OUTPUT = ROOT / "processed" / "chunks"


def spans(text, size, overlap):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(
            "Chunk size must be positive and overlap must be between 0 and size - 1")
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            minimum = start + max(overlap + 1, size // 2)
            boundary = max(text.rfind("\n", minimum, end),
                           text.rfind(" ", minimum, end))
            if boundary >= minimum:
                end = boundary + 1
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = end - overlap


def make_chunks(record, size, overlap):
    text = record["text"]
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    for index, (start, end) in enumerate(spans(text, size, overlap)):
        metadata = {key: value for key,
                    value in record.items() if key != "text"}
        chunk_text = text[start:end]
        identity = json.dumps(
            [metadata, index, start, end, chunk_text], ensure_ascii=False, sort_keys=True)
        yield {**metadata, "chunk_id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
               "chunk_index": index, "start_char": start, "end_char": end, "text": chunk_text}


@traced("chunking")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1200,
                        help="maximum characters per chunk (default: 1200)")
    parser.add_argument("--overlap", type=int, default=150,
                        help="overlapping characters (default: 150)")
    args = parser.parse_args()
    if args.size <= 0 or not 0 <= args.overlap < args.size:
        parser.error(
            "size must be positive and overlap must be between 0 and size - 1")
    if not INPUT.is_file():
        parser.error(
            f"extraction output not found: {INPUT}; run extraction first")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT / "chunks.jsonl.tmp"
    counts = Counter()
    with Progress("chunking") as progress:
        with INPUT.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as output:
            for line_number, line in enumerate(source, 1):
                try:
                    record = json.loads(line)
                    for chunk in make_chunks(record, args.size, args.overlap):
                        output.write(json.dumps(
                            chunk, ensure_ascii=False) + "\n")
                        counts["chunks"] += 1
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"Invalid extraction record on line {line_number}: {error}") from error
                counts["source_units"] += 1
                if line_number % 100 == 0:
                    progress.update(
                        f"{line_number:,} units processed; {counts['chunks']:,} chunks; {record.get('relative_path', '')}")
        os.replace(temporary, OUTPUT / "chunks.jsonl")
        summary = {"source_units": counts["source_units"], "chunks": counts["chunks"],
                   "chunk_size_characters": args.size, "overlap_characters": args.overlap}
        (OUTPUT / "summary.json").write_text(json.dumps(summary,
                                                        indent=2) + "\n", encoding="utf-8")
        progress.update(
            f"{counts['source_units']:,} units processed; {counts['chunks']:,} chunks")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with cli_trace():
        main()
