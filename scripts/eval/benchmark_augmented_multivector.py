"""Controlled 4-way A/B retrieval ablation for LLM-Augmented Multi-Vector Indexing (Step 2):

  1. raw_chunk               — Baseline: raw chunk text only (current production indexing)
  2. sentences               — db_text + db_vector: chunk + sentence child vectors
  3. questions_summary       — db_text + db_vector: chunk + K hypothetical questions + 1 summary
  4. full_mentor_multivector — db_text + db_vector: chunk + sentences + K questions + 1 summary

Uses a focused hard-distractor corpus for ``course_benchmark_v2.json`` (ground-truth evidence
pages + ±2 adjacent slides in the same lecture decks + same-deck distractors up to --max-chunks)
so local Ollama ``qwen2.5:7b`` augments all parent chunks in ~4-6 minutes (with persistent SQLite
caching in ``processed/augmentations_cache.sqlite``). All four strategies use ``use_contextual_header=False``
based on Step 1's finding that naive filename headers diluted MRR on 384-d ``bge-small``.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from qdrant_client import QdrantClient, models

from ask_materials import load_query_embedding_model
from chunk_augmenter import AugmentationCache, augment_chunk
from evaluate_balanced_top_k import balanced_orders, case_recall_at_k, compute_retrieval_metrics
from evaluate_courses import known_rank
from guardrails import check_input_guardrails, check_retrieval_guardrails
from index_chunks import COLLECTION, DIMENSIONS, INPUT, ROOT, load_index_embedding, point_id, sha256_file, write_json
from multivector import build_child_representations
from multivector_retrieval import search_multivector
from parent_store import ParentStore
from retrieval_strategy import search

MODES = ("raw_chunk", "sentences", "questions_summary", "full_mentor_multivector")


def load_hard_distractor_corpus(
    dataset_path: Path,
    chunks_jsonl: Path,
    max_chunks: int = 320,
    neighbor_window: int = 2,
) -> tuple[dict, list[dict]]:
    """Select ground-truth pages + adjacent-page hard distractors + same-deck distractors."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    exact_targets: set[tuple[str, int]] = set()
    neighbor_targets: set[tuple[str, int]] = set()
    target_paths: set[str] = set()
    for case in cases:
        for ev in case.get("evidence", []):
            path = ev["path"]
            unit = int(ev["unit_number"])
            target_paths.add(path)
            exact_targets.add((path, unit))
            for delta in range(-neighbor_window, neighbor_window + 1):
                if delta != 0 and unit + delta >= 1:
                    neighbor_targets.add((path, unit + delta))

    tier_exact: list[dict] = []
    tier_neighbor: list[dict] = []
    tier_deck: list[dict] = []

    with chunks_jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            rel = rec.get("relative_path")
            if rel not in target_paths:
                continue
            key = (rel, int(rec.get("unit_number") or 0))
            if key in exact_targets:
                tier_exact.append(rec)
            elif key in neighbor_targets:
                tier_neighbor.append(rec)
            else:
                tier_deck.append(rec)

    selected = list(tier_exact)
    seen_ids = {c["chunk_id"] for c in selected}

    for rec in tier_neighbor:
        if len(selected) >= max_chunks:
            break
        if rec["chunk_id"] not in seen_ids:
            selected.append(rec)
            seen_ids.add(rec["chunk_id"])

    remaining = max_chunks - len(selected)
    if remaining > 0 and tier_deck:
        step = max(1, len(tier_deck) // remaining)
        for rec in tier_deck[::step]:
            if len(selected) >= max_chunks:
                break
            if rec["chunk_id"] not in seen_ids:
                selected.append(rec)
                seen_ids.add(rec["chunk_id"])

    return dataset, selected


def augment_corpus(
    chunks: list[dict],
    model_name: str,
    k_questions: int,
    cache_path: Path,
) -> tuple[dict[str, dict], dict[str, int | float]]:
    """Run LLM augmentation across all parent chunks with persistent SQLite caching."""
    started = time.perf_counter()
    augmentations: dict[str, dict] = {}
    stats: dict[str, int | float] = {"total": len(chunks), "generated": 0, "cached": 0, "skipped": 0, "failed": 0}

    with AugmentationCache(cache_path) as cache:
        for idx, rec in enumerate(chunks, 1):
            res = augment_chunk(rec, model_name=model_name, k_questions=k_questions, cache=cache)
            augmentations[rec["chunk_id"]] = res
            if res.get("skipped"):
                stats["skipped"] += 1
            elif res.get("cached"):
                stats["cached"] += 1
            elif res.get("error"):
                stats["failed"] += 1
            else:
                stats["generated"] += 1

            if idx % 25 == 0 or idx == len(chunks):
                elapsed = time.perf_counter() - started
                print(
                    f"[augment {elapsed:5.1f}s] {idx}/{len(chunks)} "
                    f"(gen={stats['generated']}, cached={stats['cached']}, skip={stats['skipped']}, err={stats['failed']})",
                    flush=True,
                )

    stats["seconds"] = round(time.perf_counter() - started, 2)
    return augmentations, stats


def build_in_memory_index(
    chunks: list[dict],
    augmentations: dict[str, dict],
    embedding,
    mode: str,
    batch_size: int = 64,
) -> tuple[QdrantClient, int, float]:
    started = time.perf_counter()
    client = QdrantClient(":memory:")
    col = COLLECTION if mode == "raw_chunk" else "chunks_multivector"
    client.create_collection(col, vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE))

    if mode == "raw_chunk":
        texts = [c["text"] for c in chunks]
        vectors = [v.tolist() for v in embedding.embed(texts, batch_size=batch_size)]
        points = [models.PointStruct(id=point_id(c["chunk_id"]), vector=v, payload=c) for c, v in zip(chunks, vectors)]
        for i in range(0, len(points), 500):
            client.upsert(collection_name=col, points=points[i:i + 500], wait=True)
        return client, len(points), round(time.perf_counter() - started, 2)

    include_sentences = mode in ("sentences", "full_mentor_multivector")
    include_llm = mode in ("questions_summary", "full_mentor_multivector")

    children: list[dict] = []
    for parent in chunks:
        aug = augmentations.get(parent["chunk_id"], {}) if include_llm else {}
        children.extend(
            build_child_representations(
                parent,
                use_contextual_header=False,
                include_sentences=include_sentences,
                max_sentences=5,
                summary=aug.get("summary") or None,
                questions=aug.get("questions") or None,
            )
        )

    texts = [ch["embed_text"] for ch in children]
    vectors = [v.tolist() for v in embedding.embed(texts, batch_size=batch_size)]
    points = [
        models.PointStruct(
            id=point_id(ch["child_id"]),
            vector=v,
            payload={k: val for k, val in ch.items() if k != "embed_text"},
        )
        for ch, v in zip(children, vectors)
    ]
    for i in range(0, len(points), 500):
        client.upsert(collection_name=col, points=points[i:i + 500], wait=True)
    return client, len(points), round(time.perf_counter() - started, 2)


def run_eval(
    client: QdrantClient,
    parent_store: ParentStore,
    embedding,
    cases: list[dict],
    mode: str,
    k_values: list[int],
) -> tuple[list[dict], dict]:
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
            if mode == "raw_chunk":
                hits = search(client, embedding, safe_q, None, k, auto_route=True, hybrid_rerank=True, route_info=route_info)
            else:
                hits = search_multivector(
                    client, parent_store, embedding, safe_q, None, k,
                    collection="chunks_multivector", auto_route=True, hybrid_rerank=True, route_info=route_info,
                )
            elapsed = round(time.perf_counter() - t0, 4)
            gate = check_retrieval_guardrails(safe_q, hits, route_info=route_info)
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
    summary = {str(k): compute_retrieval_metrics([r for r in records if r["k"] == k], k) for k in k_values}
    return records, summary


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "course_benchmark_v2.json")
    parser.add_argument("--max-chunks", type=int, default=320)
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--k-questions", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=ROOT / "processed" / "augmentations_cache.sqlite")
    parser.add_argument("--device", choices=("auto", "cpu", "directml"), default="auto")
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--save-dashboard", action="store_true")
    args = parser.parse_args()

    dataset, chunks = load_hard_distractor_corpus(args.dataset, INPUT, max_chunks=args.max_chunks)
    print(
        f"Loaded {len(dataset['cases'])} questions and {len(chunks):,} hard-distractor parent chunks "
        f"across {len({c['relative_path'] for c in chunks})} PDFs",
        flush=True,
    )

    augmentations, aug_stats = augment_corpus(chunks, args.model, args.k_questions, args.cache)
    print(f"Augmentation complete: {aug_stats}", flush=True)

    use_dml = args.device == "directml" or (args.device == "auto" and "DmlExecutionProvider" in ort.get_available_providers())
    if use_dml:
        try:
            embedding = load_index_embedding([("DmlExecutionProvider", {"device_id": args.gpu_id}), "CPUExecutionProvider"], 4)
            print(f"Using DirectML GPU adapter {args.gpu_id}", flush=True)
        except Exception:
            embedding = load_query_embedding_model()
            print("Fallback to CPU embedding model", flush=True)
    else:
        embedding = load_query_embedding_model()
        print("Using CPU embedding model", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        with ParentStore(Path(tmp) / "parents.sqlite") as store:
            store.upsert_parents(chunks)
            for mode in MODES:
                client, n_vecs, build_s = build_in_memory_index(chunks, augmentations, embedding, mode)
                records, metrics_by_k = run_eval(client, store, embedding, dataset["cases"], mode, args.k)
                ret_ms = round(statistics.mean(r["retrieval_seconds"] for r in records if r["hits"]) * 1000, 1)
                print(f"\n=== {mode.upper()} ({n_vecs:,} vectors, built in {build_s}s, search {ret_ms} ms) ===", flush=True)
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
                    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + f"_step2_{mode}"
                    folder = ROOT / "experiments" / "top_k_balanced" / run_id
                    folder.mkdir(parents=True, exist_ok=False)
                    write_json(folder / "results.json", {
                        "dataset_id": f"{dataset['id']}_step2_{mode}",
                        "dataset_sha256": sha256_file(args.dataset),
                        "k_values": args.k,
                        "mode": f"unfiltered_step2_{mode}",
                        "auto_route": True,
                        "hybrid_rerank": True,
                        "model": f"retrieve-only (aug={args.model})",
                        "verifier_model": "none",
                        "status": "complete",
                        "parent_chunks": len(chunks),
                        "vectors": n_vecs,
                        "build_seconds": build_s,
                        "augmentation_stats": aug_stats if mode in ("questions_summary", "full_mentor_multivector") else None,
                        "records": records,
                        "retrieval_metrics": metrics_by_k,
                    })
                    print(f"  Saved to dashboard: {folder}", flush=True)
                client.close()


if __name__ == "__main__":
    main()
