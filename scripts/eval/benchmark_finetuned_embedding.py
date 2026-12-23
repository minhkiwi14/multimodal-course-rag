"""Controlled A/B Benchmark: Base BAAI/bge-small-en-v1.5 vs. Fine-Tuned NUS Model (Phase 2C).

Evaluates both embedding models head-to-head on the 120-question ``retrieval_benchmark_120.json``
(strictly unseen during fine-tuning) across k = 3, 5, 10:
  - Hit@k, Recall@k, MRR@k
  - OOD score calibration (mean/max OOD top-1 score + OOD caught rate at min_score=0.62)
  - Optional dashboard save into ``experiments/top_k_balanced/`` for Run A vs. Run B diff.

Usage:
    python scripts/eval/benchmark_finetuned_embedding.py --save-dashboard
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from course_routing import normalize_course_code
from embedding_finetune_data import BGE_QUERY_PREFIX
from evaluate_balanced_top_k import balanced_orders, case_recall_at_k, compute_retrieval_metrics
from evaluate_courses import known_rank
from guardrails import DEFAULT_MIN_SIMILARITY, check_input_guardrails, check_retrieval_guardrails
from index_chunks import COLLECTION, DIMENSIONS, ROOT, point_id, sha256_file, write_json
from retrieval_strategy import search


class _SentenceTransformerAdapter:
    """Adapts a HuggingFace SentenceTransformer to the FastEmbed .embed() / .query_embed() API."""

    def __init__(self, model_name_or_path: str, *, device: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name_or_path, device=device)
        self.model.max_seq_length = 512

    def embed(self, texts: list[str], batch_size: int = 64):
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for v in vecs:
            yield v

    def query_embed(self, query: str):
        vec = self.model.encode(
            BGE_QUERY_PREFIX + query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        yield vec


def _collect_benchmark_pool(
    chunks_file: Path,
    dataset: dict[str, Any],
    *,
    max_distractors_per_course: int = 150,
) -> list[dict[str, Any]]:
    """Build a realistic multi-thousand-chunk evaluation pool covering all benchmark docs + distractors."""
    needed_docs = {
        str(ev["path"]).replace("\\", "/").casefold()
        for c in dataset["cases"]
        for ev in c.get("evidence", [])
        if ev.get("path")
    }
    needed_courses = {
        normalize_course_code(c.get("course"))
        for c in dataset["cases"]
        if c.get("course")
    }

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    extra_per_course: dict[str, int] = {}

    with chunks_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            chunk = json.loads(line)
            cid = str(chunk.get("chunk_id") or "")
            if cid in seen_ids:
                continue
            rel = str(chunk.get("relative_path") or "").replace("\\", "/").casefold()
            course = normalize_course_code(chunk.get("course"))
            if rel in needed_docs:
                selected.append(chunk)
                seen_ids.add(cid)
            elif course in needed_courses and extra_per_course.get(course, 0) < max_distractors_per_course:
                selected.append(chunk)
                seen_ids.add(cid)
                extra_per_course[course] = extra_per_course.get(course, 0) + 1
    return selected


def evaluate_model(
    label: str,
    model_path: str,
    pool: list[dict[str, Any]],
    dataset: dict[str, Any],
    *,
    k_values: list[int],
    device: str,
    dataset_path: Path,
    save_dashboard: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    adapter = _SentenceTransformerAdapter(model_path, device=device)
    texts = [str(c.get("text") or "") for c in pool]
    vectors = [v.tolist() for v in adapter.embed(texts, batch_size=64)]
    embed_s = round(time.perf_counter() - t0, 2)

    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
    )
    points = [
        models.PointStruct(id=point_id(str(c["chunk_id"])), vector=v, payload=c)
        for c, v in zip(pool, vectors)
    ]
    for i in range(0, len(points), 500):
        client.upsert(collection_name=COLLECTION, points=points[i:i + 500], wait=True)

    cases = dataset["cases"]
    records: list[dict[str, Any]] = []
    ood_top1_scores: list[float] = []

    for case, order in zip(cases, balanced_orders(k_values, len(cases))):
        for position, k in enumerate(order, 1):
            in_gate = check_input_guardrails(case["question"])
            if not in_gate["allowed"]:
                records.append({
                    "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                    "hits": [], "known_evidence_rank": None, "recall_at_k": None,
                    "retrieval_seconds": 0.0, "answer_seconds": 0.0, "route_info": {},
                    "answer_kind": in_gate["answer_kind"], "answer": in_gate["answer"],
                    "warnings": in_gate["warnings"],
                })
                continue

            safe_q = in_gate["question"]
            route_info: dict[str, Any] = {}
            ts = time.perf_counter()
            hits = search(
                client, adapter, safe_q, None, k,
                auto_route=True, hybrid_rerank=True, route_info=route_info,
            )
            ret_s = round(time.perf_counter() - ts, 4)
            gate = check_retrieval_guardrails(safe_q, hits, min_score=DEFAULT_MIN_SIMILARITY, route_info=route_info)
            if case.get("expected_behavior") == "abstain" and hits:
                ood_top1_scores.append(float(hits[0].get("score") or 0.0))

            records.append({
                "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                "hits": hits,
                "known_evidence_rank": known_rank(hits, case["evidence"]) if case["evidence"] else None,
                "recall_at_k": case_recall_at_k(hits, case["evidence"]),
                "retrieval_seconds": ret_s, "answer_seconds": 0.0, "route_info": route_info,
                "answer_kind": "retrieved_only" if gate["allowed"] else gate["answer_kind"],
                "answer": "", "warnings": in_gate["warnings"] + gate["warnings"],
            })

    client.close()

    metrics_by_k = {
        str(k): compute_retrieval_metrics([r for r in records if r["k"] == k], k)
        for k in k_values
    }
    ood_mean = round(statistics.mean(ood_top1_scores), 4) if ood_top1_scores else 0.0
    ood_max = round(max(ood_top1_scores), 4) if ood_top1_scores else 0.0

    print(f"\n=== {label.upper()} ({len(pool):,} chunks | embed={embed_s}s | OOD top1 mean={ood_mean:.3f} max={ood_max:.3f}) ===", flush=True)
    for k in k_values:
        m = metrics_by_k[str(k)]
        print(
            f"  k={k:2d} | Hit@k={m['known_evidence_hit_at_k']:.3f} "
            f"| Recall@k={m['recall_at_k']:.3f} | MRR@k={m['known_evidence_mrr_at_k']:.3f} "
            f"| OOD={m['non_answerable_caught_rate']:.3f}",
            flush=True,
        )

    if save_dashboard:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + f"_{label}"
        folder = ROOT / "experiments" / "top_k_balanced" / run_id
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "results.json", {
            "dataset_id": f"{dataset['id']}_{label}",
            "dataset_sha256": sha256_file(dataset_path),
            "k_values": k_values,
            "mode": f"unfiltered_{label}",
            "auto_route": True,
            "hybrid_rerank": True,
            "model": "retrieve-only",
            "verifier_model": "none",
            "embedding_model": model_path,
            "status": "complete",
            "vectors": len(pool),
            "embed_seconds": embed_s,
            "ood_top1_mean": ood_mean,
            "ood_top1_max": ood_max,
            "records": records,
            "retrieval_metrics": metrics_by_k,
        })
        print(f"  Saved to dashboard: {folder}", flush=True)

    return {"metrics_by_k": metrics_by_k, "ood_top1_mean": ood_mean, "ood_top1_max": ood_max}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_benchmark_120.json")
    parser.add_argument("--chunks-file", type=Path, default=ROOT / "processed" / "chunks_refined" / "chunks.jsonl")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--finetuned-model", type=Path, default=ROOT / "models" / "bge-small-en-v1.5-nus-ft")
    parser.add_argument("--ft-label", default="ft_nus_bge", help="Run label for the fine-tuned model")
    parser.add_argument("--skip-base", action="store_true", help="Skip re-evaluating the base model")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--max-distractors-per-course", type=int, default=150)
    parser.add_argument("--save-dashboard", action="store_true")
    args = parser.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    pool = _collect_benchmark_pool(
        args.chunks_file, dataset, max_distractors_per_course=args.max_distractors_per_course
    )
    print(f"Loaded {len(dataset['cases'])} questions and {len(pool):,} evaluation chunks (device={device})", flush=True)

    if not args.skip_base:
        evaluate_model(
            "ft_base_bge",
            args.base_model,
            pool,
            dataset,
            k_values=args.k,
            device=device,
            dataset_path=args.dataset,
            save_dashboard=args.save_dashboard,
        )
    if not args.finetuned_model.exists():
        raise SystemExit(f"Fine-tuned model not found at {args.finetuned_model}. Run finetune_bge_small.py first.")
    evaluate_model(
        args.ft_label,
        str(args.finetuned_model),
        pool,
        dataset,
        k_values=args.k,
        device=device,
        dataset_path=args.dataset,
        save_dashboard=args.save_dashboard,
    )


if __name__ == "__main__":
    main()
