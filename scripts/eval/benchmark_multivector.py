"""Controlled 3-way A/B retrieval benchmark on retrieval_benchmark_120.json:

  1. baseline       — Raw chunk text only (reproduces current production indexing)
  2. contextual     — Contextual metadata header ([Course | Document | Page | Topic]) + cleaned text
  3. multivector    — db_text (SQLite ParentStore) + db_vector (Qdrant Chunk + Sentence child vectors)

Uses a focused, apples-to-apples corpus (all chunks from the PDFs/courses covered by the
120-question benchmark, or --max-chunks) so all three indexes build in seconds on DirectML/CPU
and report Hit@k, Recall@k, MRR@k, and latency side by side. Also saves the winning run into
``experiments/top_k_balanced/`` so it appears directly on the Observability Dashboard!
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
from evaluate_balanced_top_k import balanced_orders, case_recall_at_k, compute_retrieval_metrics
from evaluate_courses import known_rank
from guardrails import check_input_guardrails, check_retrieval_guardrails
from index_chunks import COLLECTION, DIMENSIONS, INPUT, ROOT, load_index_embedding, point_id, sha256_file, write_json
from multivector import build_child_representations
from multivector_retrieval import search_multivector
from parent_store import ParentStore
from retrieval_strategy import search


def load_benchmark_corpus(dataset_path: Path, chunks_jsonl: Path, include_full_courses: bool = False) -> tuple[dict, list[dict]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    target_paths = {e["path"] for c in cases for e in c.get("evidence", [])}
    target_courses = {c["course"] for c in cases if c.get("course")}

    selected: list[dict] = []
    with chunks_jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if include_full_courses:
                if rec.get("course") in target_courses:
                    selected.append(rec)
            else:
                if rec.get("relative_path") in target_paths:
                    selected.append(rec)
    return dataset, selected


def build_in_memory_index(
    chunks: list[dict],
    embedding,
    mode: str,
    parent_store: ParentStore,
    batch_size: int = 64,
) -> tuple[QdrantClient, int, float]:
    started = time.perf_counter()
    client = QdrantClient(":memory:")
    col = COLLECTION if mode == "baseline" else "chunks_multivector"
    client.create_collection(col, vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE))

    if mode == "baseline":
        texts = [c["text"] for c in chunks]
        vectors = [v.tolist() for v in embedding.embed(texts, batch_size=batch_size)]
        points = [models.PointStruct(id=point_id(c["chunk_id"]), vector=v, payload=c) for c, v in zip(chunks, vectors)]
        for i in range(0, len(points), 500):
            client.upsert(collection_name=col, points=points[i:i + 500], wait=True)
        return client, len(points), round(time.perf_counter() - started, 2)

    include_sentences = mode == "multivector"
    children: list[dict] = []
    for parent in chunks:
        children.extend(
            build_child_representations(
                parent,
                use_contextual_header=True,
                include_sentences=include_sentences,
                max_sentences=5,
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


def run_eval(client: QdrantClient, parent_store: ParentStore, embedding, cases: list[dict], mode: str, k_values: list[int]) -> tuple[list[dict], dict]:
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
            if mode == "baseline":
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
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation" / "retrieval_benchmark_120.json")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--device", choices=("auto", "cpu", "directml"), default="auto")
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--save-dashboard", action="store_true", help="Save each strategy run into experiments/top_k_balanced/")
    args = parser.parse_args()

    dataset, chunks = load_benchmark_corpus(args.dataset, INPUT, include_full_courses=False)
    print(f"Loaded {len(dataset['cases'])} questions and {len(chunks):,} chunks from {len({c['relative_path'] for c in chunks})} benchmark PDFs")

    use_dml = args.device == "directml" or (args.device == "auto" and "DmlExecutionProvider" in ort.get_available_providers())
    if use_dml:
        try:
            embedding = load_index_embedding([("DmlExecutionProvider", {"device_id": args.gpu_id}), "CPUExecutionProvider"], 4)
            print(f"Using DirectML GPU adapter {args.gpu_id}")
        except Exception:
            embedding = load_query_embedding_model()
            print("Fallback to CPU embedding model")
    else:
        embedding = load_query_embedding_model()
        print("Using CPU embedding model")

    with tempfile.TemporaryDirectory() as tmp:
        with ParentStore(Path(tmp) / "parents.sqlite") as store:
            store.upsert_parents(chunks)
            all_results = {}
            for mode in ("baseline", "contextual", "multivector"):
                client, n_vecs, build_s = build_in_memory_index(chunks, embedding, mode, store)
                records, metrics_by_k = run_eval(client, store, embedding, dataset["cases"], mode, args.k)
                ret_ms = round(statistics.mean(r["retrieval_seconds"] for r in records if r["hits"]) * 1000, 1)
                all_results[mode] = {"vectors": n_vecs, "build_s": build_s, "mean_search_ms": ret_ms, "metrics": metrics_by_k}
                print(f"\n=== {mode.upper()} ({n_vecs:,} vectors, built in {build_s}s, search {ret_ms} ms) ===")
                for k in args.k:
                    m = metrics_by_k[str(k)]
                    print(f"  k={k:2d} | Hit@k={m['known_evidence_hit_at_k']:.3f} | Recall@k={m['recall_at_k']:.3f} | MRR@k={m['known_evidence_mrr_at_k']:.3f} | OOD={m.get('non_answerable_caught_rate')}")
                if args.save_dashboard:
                    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + f"_{mode}"
                    folder = ROOT / "experiments" / "top_k_balanced" / run_id
                    folder.mkdir(parents=True, exist_ok=False)
                    write_json(folder / "results.json", {
                        "dataset_id": f"{dataset['id']}_ablation_{mode}",
                        "dataset_sha256": sha256_file(args.dataset),
                        "k_values": args.k,
                        "mode": f"unfiltered_{mode}",
                        "auto_route": True,
                        "hybrid_rerank": True,
                        "model": "retrieve-only",
                        "verifier_model": "none",
                        "status": "complete",
                        "vectors": n_vecs,
                        "build_seconds": build_s,
                        "records": records,
                        "retrieval_metrics": metrics_by_k,
                    })
                    print(f"  Saved to dashboard: {folder}")
                client.close()


if __name__ == "__main__":
    main()
