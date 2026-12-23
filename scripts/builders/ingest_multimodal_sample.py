"""Idempotently ingest multimodal figure & atomic table assets into the live Qdrant index.

Parses selected NUS course PDF pages using ``multimodal_parser.parse_pdf_multimodal()``
(LiteParse + OCRia-nano-1.5 + composite pypdfium2 figure cropping), saves original/composited
figures to ``processed/assets/``, upserts ONLY the extracted ``image`` and ``table`` parents
into the live Qdrant ``chunks`` collection (preserving all existing text chunks untouched),
and updates ``checkpoint.json`` so ``/api/health`` stays green.

Note: Local Qdrant allows one writer process at a time. Stop ``python -m api.server``
before running this script, then restart ``python -m api.server`` afterward.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient, models

from ask_materials import load_query_embedding_model
from index_chunks import COLLECTION, INDEX, ROOT, point_id, write_json
from multimodal_parser import parse_pdf_multimodal
from parent_store import ParentStore

DEFAULT_TARGETS: list[tuple[str, str, str]] = [
    ("CS2105", "Y2S1/CS2105/Lecture Slides/Lec_4&5_Transport_Layer.pdf", "18-25"),
    ("CS2100", "Y1S2/CS2100/Lecture Slides/Lect22_Cache1_full.pdf", "25-29"),
]


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--materials", type=Path, default=ROOT / "materials")
    parser.add_argument("--assets-dir", type=Path,
                        default=ROOT / "processed" / "assets")
    parser.add_argument("--parent-db", type=Path, default=ROOT /
                        "processed" / "parents_multimodal.sqlite")
    parser.add_argument("--course", help="Process all PDFs in a course folder under materials/ (e.g. CS2105)")
    parser.add_argument("--pdf", help="Process one specific relative PDF path under materials/")
    parser.add_argument("--pages", help="Optional 1-based page range (e.g. '18-25' or '21,28')")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    targets: list[tuple[str, str, str | None]] = []
    if args.pdf:
        rel = args.pdf.replace("\\", "/").lstrip("/")
        course = (args.course or (rel.split("/")[1] if len(rel.split("/")) > 1 else "GENERAL")).upper()
        targets.append((course, rel, args.pages))
    elif args.course:
        course = args.course.strip().upper()
        for pdf_file in sorted(args.materials.rglob("*.pdf")):
            rel = pdf_file.relative_to(args.materials).as_posix()
            if f"/{course}/" in f"/{rel}":
                targets.append((course, rel, args.pages))
        if not targets:
            print(f"No PDFs found for course {course} under {args.materials}")
            return
    else:
        targets = list(DEFAULT_TARGETS)

    multimodal_parents: list[dict] = []
    with ParentStore(args.parent_db) as store:
        for course, rel, pages in targets:
            pdf_path = args.materials / rel
            if not pdf_path.exists():
                print(f"SKIP missing PDF: {pdf_path}")
                continue
            out = parse_pdf_multimodal(
                pdf_path,
                course=course,
                relative_path=rel,
                assets_root=args.assets_dir,
                repo_root=ROOT,
                target_pages=pages,
                composite_crop=True,
                render_dpi=args.dpi,
                parent_store=store,
            )
            added = [p for p in out["parents"]
                     if p["asset_type"] in ("image", "table")]
            multimodal_parents.extend(added)
            print(
                f"Parsed {course} | {rel} (pages {pages}): "
                f"{out['table_count']} table(s), {out['image_count']} figure(s) "
                f"(skipped {out['skipped_decorative_images']} decorative)",
                flush=True,
            )
            for p in added:
                print(
                    f"  + [{p['asset_type'].upper()} p.{p['unit_number']}] caption={p['caption']!r} | asset={p['asset_path']}")

    if not multimodal_parents:
        print("No multimodal table or figure assets found to upsert.")
        return

    print(
        f"\nEmbedding {len(multimodal_parents)} multimodal asset(s) with BAAI/bge-small-en-v1.5...", flush=True)
    embedder = load_query_embedding_model()
    vectors = [v.tolist() for v in embedder.embed([p["text"]
                                                   for p in multimodal_parents])]
    points = [
        models.PointStruct(id=point_id(p["parent_id"]), vector=vec, payload=p)
        for p, vec in zip(multimodal_parents, vectors)
    ]

    try:
        with closing(QdrantClient(path=str(args.index / "qdrant"))) as client:
            before = client.count(COLLECTION, exact=True).count
            client.upsert(collection_name=COLLECTION, points=points, wait=True)
            after = client.count(COLLECTION, exact=True).count
    except RuntimeError as exc:
        if "already accessed by another instance" in str(exc):
            print(
                "\nERROR: Local Qdrant is currently locked by another process (likely `python -m api.server`).\n"
                "Stop `python -m api.server` (Ctrl+C), re-run this script, and then restart `python -m api.server`.",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        raise

    checkpoint_path = args.index / "checkpoint.json"
    if checkpoint_path.exists():
        cp = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        cp["processed"] = after
        write_json(checkpoint_path, cp)

    print(
        f"\nDone! Live Qdrant `{COLLECTION}` points: {before:,} -> {after:,} (checkpoint updated).")
    print("Restart `python -m api.server` (and refresh the Chat UI) to query these figures & tables live!")


if __name__ == "__main__":
    main()
