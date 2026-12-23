"""Build leakage-free (query, positive, hard_negative) triplets for BGE-small fine-tuning.

Usage (while Ollama is running on 127.0.0.1:11434 and FastAPI on 127.0.0.1:8000):
    python scripts/builders/build_finetune_dataset.py --chunks 600 --questions-per-chunk 2

Outputs:
    processed/finetune/train.jsonl
    processed/finetune/val.jsonl
    processed/finetune/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from course_routing import normalize_course_code
from embedding_finetune_data import (
    QuestionCache,
    collect_eval_exclusions,
    compute_teacher_margin,
    generate_training_questions,
    mine_hard_negative,
    split_by_document,
    stratified_sample_chunks,
)
from guardrails import clean_pdf_glyphs
from index_chunks import COLLECTION, INDEX, ROOT, write_json
from reranker import load_cross_encoder


def _load_chunks_jsonl(path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def _retrieve_via_api(api_url: str, query: str, *, top_k: int = 10, timeout: float = 30.0) -> list[dict[str, Any]]:
    body = json.dumps({
        "query": query,
        "top_k": min(int(top_k), 10),
        "auto_route": True,
        "min_score": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/retrieve",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("sources") or []


def _retrieve_via_qdrant(client, embedding, query: str, *, top_k: int = 20) -> list[dict[str, Any]]:
    vec = next(embedding.query_embed(query)).tolist()
    pts = client.query_points(
        collection_name=COLLECTION,
        query=vec,
        limit=top_k,
        with_payload=True,
    ).points
    return [{"score": float(p.score), **(p.payload or {})} for p in pts]


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-file", type=Path, default=ROOT /
                        "processed" / "chunks_refined" / "chunks.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "evaluation")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "processed" / "finetune")
    parser.add_argument("--cache-db", type=Path, default=ROOT /
                        "processed" / "finetune_questions_cache.sqlite")
    parser.add_argument("--chunks", type=int, default=600,
                        help="Number of stratified chunks to sample")
    parser.add_argument("--max-per-doc", type=int, default=20)
    parser.add_argument("--questions-per-chunk", type=int, default=2)
    parser.add_argument("--query-style", choices=("diverse", "standard"), default="diverse",
                        help="Prompt style for synthetic student questions")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="Per-chunk Ollama timeout in seconds")
    parser.add_argument("--no-teacher-margin", action="store_true",
                        help="Skip computing positive_ce_score / teacher_margin for MarginMSELoss")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000",
                        help="Running FastAPI URL for hard-negative retrieval (or 'none' / --direct-qdrant for direct local Qdrant)")
    parser.add_argument("--direct-qdrant", action="store_true",
                        help="Open local Qdrant directly instead of calling --api-url")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    excluded = collect_eval_exclusions(args.eval_dir, neighbor_window=1)
    print(
        f"Loaded {len(excluded):,} excluded (doc, page+-1) eval keys (heldout_v1 untouched)", flush=True)

    all_chunks = _load_chunks_jsonl(args.chunks_file)
    sampled = stratified_sample_chunks(
        all_chunks,
        excluded,
        total_chunks=args.chunks,
        max_per_doc=args.max_per_doc,
        seed=args.seed,
    )
    course_dist = Counter(normalize_course_code(c.get("course"))
                          for c in sampled)
    print(f"Sampled {len(sampled)} eligible chunks across {len(course_dist)} courses: {dict(sorted(course_dist.items()))}", flush=True)

    # Step 1: Generate student questions (resumable via SQLite cache)
    cache = QuestionCache(args.cache_db)
    cache_model_key = args.model if args.query_style == "standard" else f"{args.model}::{args.query_style}"
    pairs: list[tuple[str, dict[str, Any]]] = []
    cache_hits = 0
    generated_calls = 0
    try:
        for idx, chunk in enumerate(sampled, 1):
            cid = str(chunk.get("chunk_id") or "")
            cached = cache.get(cid, cache_model_key, args.questions_per_chunk)
            if cached is not None:
                qs = cached
                cache_hits += 1
            else:
                try:
                    qs = generate_training_questions(
                        chunk,
                        model=args.model,
                        num_questions=args.questions_per_chunk,
                        timeout=args.timeout,
                        query_style=args.query_style,
                    )
                    cache.put(cid, cache_model_key, args.questions_per_chunk, qs)
                    generated_calls += 1
                except Exception as exc:
                    print(
                        f"[WARN] Question gen failed for {cid[:12]}: {exc}", flush=True)
                    qs = []
            for q in qs:
                pairs.append((q, chunk))
            if idx % 50 == 0 or idx == len(sampled):
                print(
                    f"[questions {time.perf_counter() - t0:6.1f}s] {idx}/{len(sampled)} chunks | "
                    f"{len(pairs)} pairs (cached={cache_hits}, llm={generated_calls})",
                    flush=True,
                )
    finally:
        cache.close()

    # Step 2: Mine Cross-Encoder-verified hard negatives
    print(
        f"\nMining Cross-Encoder-filtered hard negatives for {len(pairs)} pairs...", flush=True)
    reranker = load_cross_encoder()
    raw_url = (args.api_url or "").strip()
    api_url = None if (
        args.direct_qdrant or not raw_url or raw_url.lower() == "none") else raw_url

    direct_client = None
    direct_embedding = None
    if api_url is None:
        from qdrant_client import QdrantClient
        from ask_materials import load_query_embedding_model

        direct_embedding = load_query_embedding_model()
        direct_client = QdrantClient(path=str(INDEX / "qdrant"))

    examples: list[dict[str, Any]] = []
    hard_neg_count = 0
    try:
        for idx, (query, pos_chunk) in enumerate(pairs, 1):
            try:
                if api_url:
                    cands = _retrieve_via_api(api_url, query, top_k=20)
                else:
                    cands = _retrieve_via_qdrant(
                        direct_client, direct_embedding, query, top_k=20)
            except Exception as exc:
                print(
                    f"[WARN] Hard-neg retrieval failed ({idx}): {exc}", flush=True)
                cands = []

            hn = mine_hard_negative(query, pos_chunk, cands, reranker=reranker)
            if hn is not None:
                hard_neg_count += 1

            pos_text = clean_pdf_glyphs(str(pos_chunk.get("text") or "")).strip()
            neg_ce = hn.get("ce_score") if hn else None
            pos_ce, teacher_margin = (None, None)
            if not args.no_teacher_margin and hn is not None:
                pos_ce, teacher_margin = compute_teacher_margin(query, pos_text, neg_ce, reranker)

            examples.append({
                "query": query,
                "positive": pos_text,
                "negative": clean_pdf_glyphs(str(hn.get("text") or "")).strip() if hn else None,
                "course": normalize_course_code(pos_chunk.get("course")),
                "positive_chunk_id": pos_chunk.get("chunk_id"),
                "positive_path": pos_chunk.get("relative_path"),
                "positive_unit": pos_chunk.get("unit_number"),
                "negative_path": hn.get("relative_path") if hn else None,
                "positive_ce_score": pos_ce,
                "negative_ce_score": neg_ce,
                "teacher_margin": teacher_margin,
            })

            if idx % 100 == 0 or idx == len(pairs):
                print(
                    f"[hard-neg {time.perf_counter() - t0:6.1f}s] {idx}/{len(pairs)} | "
                    f"with_hard_neg={hard_neg_count} ({hard_neg_count / max(idx, 1):.1%})",
                    flush=True,
                )
    finally:
        if direct_client is not None:
            direct_client.close()

    # Step 3: Strict document-level train/val split
    train_rows, val_rows = split_by_document(
        examples, val_ratio=args.val_ratio, seed=args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fname, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (args.output_dir / fname).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "query_style": args.query_style,
        "seed": args.seed,
        "sampled_chunks": len(sampled),
        "total_examples": len(examples),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "hard_negative_count": hard_neg_count,
        "hard_negative_rate": round(hard_neg_count / max(len(examples), 1), 4),
        "excluded_eval_keys": len(excluded),
        "courses": dict(sorted(course_dist.items())),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(
        f"\nDataset ready in {args.output_dir}: train={len(train_rows)}, val={len(val_rows)}, hard_neg={hard_neg_count}/{len(examples)}", flush=True)


if __name__ == "__main__":
    main()
