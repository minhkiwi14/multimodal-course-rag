"""Filter old chunks against a refined inventory and split over-limit text."""

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from fastembed import TextEmbedding
from tokenizers import Tokenizer

from index_chunks import CACHE, MODEL, ROOT, TOKEN_LIMIT, write_json
from observability import cli_trace, traced
from progress import Progress

OLD_INVENTORY = ROOT / "processed" / "inventory" / "files.csv"
NEW_INVENTORY = ROOT / "processed" / "inventory_refined" / "files.csv"
OLD_CHUNKS = ROOT / "processed" / "chunks" / "chunks.jsonl"
EXTRACTED = ROOT / "processed" / "extracted" / "documents.jsonl"
OUTPUT = ROOT / "processed" / "chunks_refined"


def load_inventory(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["relative_path"]: row for row in csv.DictReader(handle)}


def token_safe_parts(text, tokenizer, limit=TOKEN_LIMIT):
    """Split recursively and verify actual token counts, retaining every character."""
    pending = [(0, len(text))]
    while pending:
        start, end = pending.pop()
        piece = text[start:end]
        count = len(tokenizer.encode(piece).ids)
        if count <= limit:
            yield start, end, count
            continue
        if end - start < 2:
            raise ValueError("Cannot split text into model-safe pieces")
        middle = (start + end) // 2
        candidates = [i for i in (text.rfind(" ", start + 1, middle), text.rfind("\n", start + 1, middle)) if i > start]
        cut = max(candidates) + 1 if candidates and max(candidates) >= start + (end - start) // 4 else middle
        pending.extend([(cut, end), (start, cut)])


def split_chunk(record, tokenizer):
    text = record["text"]
    if record["end_char"] - record["start_char"] != len(text):
        raise ValueError(f"Invalid chunk offsets: {record['chunk_id']}")
    parts = list(token_safe_parts(text, tokenizer))
    if len(parts) == 1:
        yield record
        return
    for index, (start, end, _) in enumerate(parts):
        piece = {**record, "parent_chunk_id": record["chunk_id"], "segment_index": index,
                 "start_char": record["start_char"] + start, "end_char": record["start_char"] + end,
                 "text": text[start:end]}
        identity = json.dumps([record["chunk_id"], start, end, piece["text"]], ensure_ascii=False)
        piece["chunk_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        yield piece


@traced("prepare_index_chunks")
def main():
    with Progress("prepare chunks") as progress:
        old, new = load_inventory(OLD_INVENTORY), load_inventory(NEW_INVENTORY)
        allowed = {path for path, row in new.items() if row["decision"] == "include"}
        new_sources = [path for path in allowed if path not in old or old[path]["decision"] != "include"]
        if new_sources:
            raise RuntimeError(f"{len(new_sources)} newly included files require extraction before rebuilding")
        extraction_time = EXTRACTED.stat().st_mtime
        for path in allowed:
            source = ROOT / "materials" / path
            stat = source.stat()
            if old[path]["size_bytes"] != str(stat.st_size) or stat.st_mtime > extraction_time:
                raise RuntimeError(f"Source has changed since extraction: {path}; rerun extraction and chunking")
        progress.update("Loading tokenizer and filtering chunks")
        model = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=1, local_files_only=True)
        tokenizer = Tokenizer.from_str(model.model.tokenizer.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        OUTPUT.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        with OLD_CHUNKS.open(encoding="utf-8") as source, (OUTPUT / "chunks.jsonl.tmp").open("w", encoding="utf-8") as output:
            for line in source:
                record = json.loads(line)
                counts["input_chunks"] += 1
                if record["relative_path"] not in allowed:
                    counts["excluded_chunks"] += 1
                    continue
                pieces = list(split_chunk(record, tokenizer))
                counts["split_original_chunks"] += len(pieces) > 1
                for piece in pieces:
                    output.write(json.dumps(piece, ensure_ascii=False) + "\n")
                    counts["output_chunks"] += 1
                if counts["input_chunks"] % 100 == 0:
                    progress.update(f"{counts['input_chunks']:,} input chunks checked; {counts['output_chunks']:,} prepared; {counts['split_original_chunks']:,} split")
        os.replace(OUTPUT / "chunks.jsonl.tmp", OUTPUT / "chunks.jsonl")
        summary = dict(counts)
        summary.update({"included_files": len(allowed), "token_limit": TOKEN_LIMIT,
                        "note": "Reused extracted text after size and modification-time checks; no source content hashes were available."})
        write_json(OUTPUT / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with cli_trace():
        main()
