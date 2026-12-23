"""Controlled Step 3 A/B Retrieval Benchmark: pypdf baseline vs. LiteParse (OCRia-nano-1.5) Multimodal.

Compares two strictly apples-to-apples in-memory Qdrant indexes over the exact same pages
of ``course_benchmark_v2.json`` (ground-truth pages + ±neighbor_window adjacent pages):
  1. pypdf_baseline   — Current plain-text pypdf extractor + fixed 1,200-char chunking
  2. multimodal_ocria — LiteParse + OCRia-nano-1.5 + atomic Markdown tables + figure/caption assets

Does NOT touch or lock your live Qdrant index (safe to run while ``python -m api.server`` is up).
Pass ``--save-dashboard`` to write both runs into ``experiments/top_k_balanced/`` for visual
Run A vs. Run B diffing on ``/dashboard``.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evaluate_balanced_top_k import (
    balanced_orders,
    case_recall_at_k,
    compute_retrieval_metrics,
)
from evaluate_courses import known_rank
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from ask_materials import load_query_embedding_model
from chunk_materials import make_chunks
from extract_materials import extract_file
from guardrails import check_input_guardrails, check_retrieval_guardrails
from index_chunks import COLLECTION, DIMENSIONS, ROOT, point_id, sha256_file, write_json
from multimodal_parser import parse_pdf_multimodal
from parser_benchmark import format_target_pages
from retrieval_strategy import search


def collect_target_pages(dataset: dict, neighbor_window: int = 1) -> dict[str, tuple[str, list[int]]]:
    """Map each benchmark relative_path -> (course, sorted 1-based page numbers)."""
    pages_by_path: dict[str, set[int]] = defaultdict(set)
    course_by_path: dict[str, str] = {}
    for case in dataset["cases"]:
        course = str(case.get("course") or "")
        for ev in case.get("evidence", []):
            rel = str(ev["path"]).replace("\\", "/")
            unit = int(ev["unit_number"])
            course_by_path[rel] = course
            for delta in range(-neighbor_window, neighbor_window + 1):
                if unit + delta >= 1:
                    pages_by_path[rel].add(unit + delta)
    return {rel: (course_by_path[rel], sorted(pages)) for rel, pages in sorted(pages_by_path.items())}


def extract_pypdf_baseline(
    materials_dir: Path,
    targets: dict[str, tuple[str, list[int]]],
) -> tuple[list[dict], dict[str, int | float]]:
    started = time.perf_counter()
    chunks: list[dict] = []
    pages_parsed = 0
    non_empty = 0

    for rel, (course, pages) in targets.items():
        path = materials_dir / rel
        if not path.exists():
            continue
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            total = len(reader.pages)
            valid = [p for p in pages if 1 <= p <= total]
            for pnum in valid:
                pages_parsed += 1
                text = (reader.pages[pnum - 1].extract_text() or "").strip()
                if len(text) >= 20:
                    non_empty += 1
                if text:
                    unit = {
                        "relative_path": rel,
                        "course": course,
                        "year": "",
                        "semester": "",
                        "unit_type": "page",
                        "unit_number": pnum,
                        "labels": "",
                        "text": text,
                    }
                    chunks.extend(make_chunks(unit, 1200, 150))
        else:
            page_set = set(pages)
            for unit_type, unit_num, text, err in extract_file(path):
                if err or unit_num not in page_set:
                    continue
                pages_parsed += 1
                if len((text or "").strip()) >= 20:
                    non_empty += 1
                if (text or "").strip():
                    unit = {
                        "relative_path": rel,
                        "course": course,
                        "year": "",
                        "semester": "",
                        "unit_type": unit_type,
                        "unit_number": unit_num,
                        "labels": "",
                        "text": text.strip(),
                    }
                    chunks.extend(make_chunks(unit, 1200, 150))

    stats = {
        "pages_parsed": pages_parsed,
        "non_empty_pages": non_empty,
        "text_chunks": len(chunks),
        "table_chunks": 0,
        "image_chunks": 0,
        "parse_seconds": round(time.perf_counter() - started, 2),
    }
    return chunks, stats


def extract_multimodal_ocria(
    materials_dir: Path,
    targets: dict[str, tuple[str, list[int]]],
    assets_dir: Path,
    composite_crop: bool = False,
) -> tuple[list[dict], dict[str, int | float]]:
    started = time.perf_counter()
    chunks: list[dict] = []
    pages_parsed = 0
    text_count = 0
    table_count = 0
    image_count = 0
    total_docs = len(targets)

    for idx, (rel, (course, pages)) in enumerate(targets.items(), 1):
        path = materials_dir / rel
        if not path.exists():
            continue
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            total = len(reader.pages)
            valid = [p for p in pages if 1 <= p <= total]
            if not valid:
                continue
            out = parse_pdf_multimodal(
                path,
                course=course,
                relative_path=rel,
                assets_root=assets_dir,
                target_pages=format_target_pages(valid),
                ocr_backend="ocria-nano",
                composite_crop=composite_crop,
            )
            chunks.extend(out["parents"])
            pages_parsed += out["pages"]
            text_count += out["text_count"]
            table_count += out["table_count"]
            image_count += out["image_count"]
        else:
            page_set = set(pages)
            for unit_type, unit_num, text, err in extract_file(path):
                if err or unit_num not in page_set or not (text or "").strip():
                    continue
                pages_parsed += 1
                unit = {
                    "relative_path": rel,
                    "course": course,
                    "year": "",
                    "semester": "",
                    "unit_type": unit_type,
                    "unit_number": unit_num,
                    "labels": "",
                    "text": text.strip(),
                }
                made = list(make_chunks(unit, 1200, 150))
                chunks.extend(made)
                text_count += len(made)

        if idx % 10 == 0 or idx == total_docs:
            print(
                f"[multimodal parse {time.perf_counter() - started:5.1f}s] "
                f"{idx}/{total_docs} docs | text={text_count} tables={table_count} images={image_count}",
                flush=True,
            )

    stats = {
        "pages_parsed": pages_parsed,
        "text_chunks": text_count,
        "table_chunks": table_count,
        "image_chunks": image_count,
        "parse_seconds": round(time.perf_counter() - started, 2),
    }
    return chunks, stats


def build_index_and_eval(
    chunks: list[dict],
    embedding,
    cases: list[dict],
    k_values: list[int],
    batch_size: int = 64,
) -> tuple[list[dict], dict, float, float]:
    t_build = time.perf_counter()
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(
        size=DIMENSIONS, distance=models.Distance.COSINE))
    texts = [c["text"] for c in chunks]
    vectors = [v.tolist()
               for v in embedding.embed(texts, batch_size=batch_size)]
    points = [
        models.PointStruct(id=point_id(
            c.get("chunk_id") or c["parent_id"]), vector=v, payload=c)
        for c, v in zip(chunks, vectors)
    ]
    for i in range(0, len(points), 500):
        client.upsert(collection_name=COLLECTION,
                      points=points[i:i + 500], wait=True)
    build_s = round(time.perf_counter() - t_build, 2)

    records: list[dict] = []
    for case, order in zip(cases, balanced_orders(k_values, len(cases))):
        for position, k in enumerate(order, 1):
            input_gate = check_input_guardrails(case["question"])
            if not input_gate["allowed"]:
                records.append({
                    "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                    "hits": [], "known_evidence_rank": None, "recall_at_k": None,
                    "retrieval_seconds": 0.0, "answer_seconds": 0.0,
                    "route_info": {}, "answer_kind": input_gate["answer_kind"], "warnings": input_gate["warnings"],
                })
                continue
            safe_q = input_gate["question"]
            route_info: dict = {}
            t0 = time.perf_counter()
            hits = search(client, embedding, safe_q, None, k,
                          auto_route=True, hybrid_rerank=True, route_info=route_info)
            elapsed = round(time.perf_counter() - t0, 4)
            gate = check_retrieval_guardrails(
                safe_q, hits, route_info=route_info)
            records.append({
                "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                "hits": hits,
                "known_evidence_rank": known_rank(hits, case["evidence"]) if case["evidence"] else None,
                "recall_at_k": case_recall_at_k(hits, case["evidence"]),
                "retrieval_seconds": elapsed, "answer_seconds": 0.0,
                "route_info": route_info,
                "answer_kind": "retrieved_only" if gate["allowed"] else gate["answer_kind"],
                "warnings": input_gate["warnings"] + gate["warnings"],
            })

    client.close()
    summary = {str(k): compute_retrieval_metrics(
        [r for r in records if r["k"] == k], k) for k in k_values}
    mean_ms = round(statistics.mean(r["retrieval_seconds"]
                    for r in records if r["hits"]) * 1000, 1)
    return records, summary, build_s, mean_ms


def main() -> None:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT /
                        "evaluation" / "course_benchmark_v2.json")
    parser.add_argument("--materials", type=Path, default=ROOT / "materials")
    parser.add_argument("--neighbor-window", type=int, default=1,
                        help="Adjacent ±pages around ground-truth pages")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--composite-crop", action="store_true",
                        help="Also render 200 DPI composite PNGs during benchmark")
    parser.add_argument("--save-dashboard", action="store_true",
                        help="Save both runs into experiments/top_k_balanced/")
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    targets = collect_target_pages(
        dataset, neighbor_window=args.neighbor_window)
    total_pages = sum(len(p) for _, p in targets.values())
    print(
        f"Loaded {len(dataset['cases'])} questions across {len(targets)} documents (~{total_pages} target pages)",
        flush=True,
    )

    pypdf_chunks, pypdf_stats = extract_pypdf_baseline(args.materials, targets)
    print(f"pypdf baseline extracted: {pypdf_stats}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        mm_chunks, mm_stats = extract_multimodal_ocria(
            args.materials, targets, Path(tmp) / "assets", composite_crop=args.composite_crop
        )
        print(f"multimodal (OCRia-nano) extracted: {mm_stats}", flush=True)

        embedding = load_query_embedding_model()
        for mode, chunks, pstats in (
            ("pypdf_baseline", pypdf_chunks, pypdf_stats),
            ("multimodal_ocria", mm_chunks, mm_stats),
        ):
            records, metrics_by_k, build_s, mean_ms = build_index_and_eval(
                chunks, embedding, dataset["cases"], args.k)
            print(
                f"\n=== {mode.upper()} ({len(chunks):,} vectors | parse={pstats['parse_seconds']}s "
                f"| embed={build_s}s | search={mean_ms} ms) ===",
                flush=True,
            )
            for k in args.k:
                m = metrics_by_k[str(k)]
                print(
                    f"  k={k:2d} | Hit@k={m['known_evidence_hit_at_k']:.3f} "
                    f"| Recall@k={m['recall_at_k']:.3f} "
                    f"| MRR@k={m['known_evidence_mrr_at_k']:.3f} "
                    f"| OOD={m.get('non_answerable_caught_rate')}",
                    flush=True,
                )
            if args.save_dashboard:
                run_id = datetime.now(timezone.utc).strftime(
                    "%Y%m%dT%H%M%S_%fZ") + f"_step3_{mode}"
                folder = ROOT / "experiments" / "top_k_balanced" / run_id
                folder.mkdir(parents=True, exist_ok=False)
                write_json(folder / "results.json", {
                    "dataset_id": f"{dataset['id']}_step3_{mode}",
                    "dataset_sha256": sha256_file(args.dataset),
                    "k_values": args.k,
                    "mode": f"unfiltered_step3_{mode}",
                    "auto_route": True,
                    "hybrid_rerank": True,
                    "model": "retrieve-only",
                    "verifier_model": "none",
                    "status": "complete",
                    "vectors": len(chunks),
                    "parse_stats": pstats,
                    "build_seconds": build_s,
                    "records": records,
                    "retrieval_metrics": metrics_by_k,
                })
                print(f"  Saved to dashboard: {folder}", flush=True)


if __name__ == "__main__":
    main()
