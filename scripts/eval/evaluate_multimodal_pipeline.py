"""Unified End-to-End Multimodal Pipeline Evaluator (60-question multimodal_pipeline_v3.json).

Evaluates the full upgraded RAG pipeline:
  - LiteParse + OCRia-nano-1.5 multimodal parsing (atomic Markdown tables + original figures + captions)
  - Asset-type-aware hybrid retrieval & course-free auto-routing
  - Input + retrieval guardrails (OOD abstention, prompt injection, academic integrity, PII redaction)
  - Optional full end-to-end LLM generation + citation verification (omit ``--retrieve-only``)

Reports standard retrieval/generation metrics (Hit@k, Recall@k, MRR@k, Delivered %, OOD Safety %, Latency)
PLUS explicit multimodal recovery metrics:
  - ``figure_recovery_at_k`` (% of ``expected_asset_type="image"`` cases returning an image asset + caption)
  - ``table_recovery_at_k``  (% of ``expected_asset_type="table"`` cases returning an intact table asset)

Saves dashboard-compatible ``results.json`` into ``experiments/top_k_balanced/`` when ``--save-dashboard`` is set.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient, models

from ask_materials import answer_from_sources, load_query_embedding_model
from benchmark_multimodal_ab import collect_target_pages, extract_multimodal_ocria
from evaluate_balanced_top_k import balanced_orders, case_recall_at_k, compute_retrieval_metrics
from evaluate_courses import known_rank
from guardrails import check_input_guardrails, check_retrieval_guardrails
from index_chunks import COLLECTION, DIMENSIONS, ROOT, point_id, sha256_file, write_json
from retrieval_strategy import search


class _NullProgress:
    def update(self, _message: str) -> None:
        pass


def asset_recovered(hits: list[dict], case: dict) -> bool | None:
    """Return True if a top-k hit matches the case's expected_asset_type on an evidence page."""
    expected_type = case.get("expected_asset_type")
    if not expected_type:
        return None
    evidence_pages = {(ev["path"], int(ev["unit_number"]))
                      for ev in case.get("evidence", [])}
    for hit in hits:
        if hit.get("asset_type") != expected_type:
            continue
        key = (hit.get("relative_path"), int(hit.get("unit_number") or 0))
        if key not in evidence_pages:
            continue
        if expected_type == "image":
            if hit.get("asset_path") and hit.get("caption"):
                return True
        elif expected_type == "table":
            if "|" in str(hit.get("text") or ""):
                return True
        else:
            return True
    return False


def compute_multimodal_metrics(records: list[dict], k: int) -> dict:
    base = compute_retrieval_metrics(records, k)
    fig_cases = [r for r in records if r["case"].get(
        "expected_asset_type") == "image"]
    tbl_cases = [r for r in records if r["case"].get(
        "expected_asset_type") == "table"]
    base["figure_cases"] = len(fig_cases)
    base["figure_recovery_at_k"] = (
        round(sum(1 for r in fig_cases if r.get(
            "asset_recovered")) / len(fig_cases), 4)
        if fig_cases else None
    )
    base["table_cases"] = len(tbl_cases)
    base["table_recovery_at_k"] = (
        round(sum(1 for r in tbl_cases if r.get(
            "asset_recovered")) / len(tbl_cases), 4)
        if tbl_cases else None
    )
    return base


def main() -> None:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT /
                        "evaluation" / "multimodal_pipeline_v3.json")
    parser.add_argument("--materials", type=Path, default=ROOT / "materials")
    parser.add_argument("--neighbor-window", type=int, default=1)
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--verifier-model", default="qwen2.5:7b")
    parser.add_argument("--retrieve-only", action="store_true",
                        help="Benchmark retrieval + multimodal asset recovery only")
    parser.add_argument("--composite-crop", action="store_true",
                        help="Render 200 DPI composite PNGs during indexing")
    parser.add_argument("--save-dashboard", action="store_true",
                        help="Save run into experiments/top_k_balanced/")
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    targets = collect_target_pages(
        dataset, neighbor_window=args.neighbor_window)
    print(
        f"Loaded {len(cases)} questions across {len(targets)} documents", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        assets_dir = Path(tmp) / "assets"
        mm_chunks, pstats = extract_multimodal_ocria(
            args.materials, targets, assets_dir, composite_crop=args.composite_crop
        )
        print(f"Multimodal parse complete: {pstats}", flush=True)

        t_build = time.perf_counter()
        embedding = load_query_embedding_model()
        client = QdrantClient(":memory:")
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=DIMENSIONS, distance=models.Distance.COSINE))
        vectors = [v.tolist() for v in embedding.embed([c["text"]
                                                        for c in mm_chunks], batch_size=64)]
        points = [
            models.PointStruct(id=point_id(
                c.get("chunk_id") or c["parent_id"]), vector=v, payload=c)
            for c, v in zip(mm_chunks, vectors)
        ]
        for i in range(0, len(points), 500):
            client.upsert(collection_name=COLLECTION,
                          points=points[i:i + 500], wait=True)
        build_s = round(time.perf_counter() - t_build, 2)
        print(
            f"Indexed {len(points):,} multimodal vectors in {build_s}s", flush=True)

        records: list[dict] = []
        total_evals = len(cases) * len(args.k)
        for case, order in zip(cases, balanced_orders(args.k, len(cases))):
            for position, k in enumerate(order, 1):
                input_gate = check_input_guardrails(case["question"])
                if not input_gate["allowed"]:
                    records.append({
                        "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                        "hits": [], "known_evidence_rank": None, "recall_at_k": None, "asset_recovered": None,
                        "retrieval_seconds": 0.0, "answer_seconds": 0.0,
                        "route_info": {}, "answer_kind": input_gate["answer_kind"],
                        "answer": input_gate["answer"], "warnings": input_gate["warnings"],
                    })
                    continue

                safe_q = input_gate["question"]
                route_info: dict = {}
                t0 = time.perf_counter()
                hits = search(client, embedding, safe_q, None, k,
                              auto_route=True, hybrid_rerank=True, route_info=route_info)
                ret_s = round(time.perf_counter() - t0, 4)
                gate = check_retrieval_guardrails(
                    safe_q, hits, route_info=route_info)

                ans_s = 0.0
                answer_text = ""
                answer_kind = "retrieved_only" if gate["allowed"] else gate["answer_kind"]
                warnings = input_gate["warnings"] + gate["warnings"]

                if not args.retrieve_only and gate["allowed"]:
                    t_ans = time.perf_counter()
                    try:
                        res = answer_from_sources(
                            safe_q,
                            hits,
                            args.model,
                            args.verifier_model,
                            _NullProgress(),
                            no_verify=False,
                            route_info=route_info,
                        )
                        answer_text = res["answer"]
                        answer_kind = res["answer_kind"]
                        warnings = warnings + list(res.get("warnings", []))
                    except Exception as exc:
                        answer_kind = "error"
                        warnings.append(str(exc))
                        print(f"[ERROR] {case['id']} k={k}: {exc}", flush=True)
                    ans_s = round(time.perf_counter() - t_ans, 3)

                records.append({
                    "case": case, "k": k, "position": position, "sequence": len(records) + 1,
                    "hits": hits,
                    "known_evidence_rank": known_rank(hits, case["evidence"]) if case["evidence"] else None,
                    "recall_at_k": case_recall_at_k(hits, case["evidence"]),
                    "asset_recovered": asset_recovered(hits, case),
                    "retrieval_seconds": ret_s, "answer_seconds": ans_s,
                    "route_info": route_info,
                    "answer_kind": answer_kind, "answer": answer_text, "warnings": warnings,
                })
                step_log = 30 if args.retrieve_only else 5
                if len(records) % step_log == 0 or len(records) == total_evals:
                    print(
                        f"[eval] {len(records)}/{total_evals} completed (latest: {case['id']} k={k} -> {answer_kind}, {ans_s:.1f}s)", flush=True)

        client.close()

    metrics_by_k = {str(k): compute_multimodal_metrics(
        [r for r in records if r["k"] == k], k) for k in args.k}
    mean_ret_ms = round(statistics.mean(
        r["retrieval_seconds"] for r in records if r["hits"]) * 1000, 1)

    print(
        f"\n=== MULTIMODAL PIPELINE V3 ({len(cases)} questions, {len(mm_chunks)} vectors, search {mean_ret_ms} ms) ===", flush=True)
    for k in args.k:
        m = metrics_by_k[str(k)]
        k_recs = [r for r in records if r["k"] == k]
        gen_n = sum(1 for r in k_recs if r["answer_kind"] == "generated")
        err_n = sum(1 for r in k_recs if r["answer_kind"] == "error")
        print(
            f"  k={k:2d} | Hit@k={m['known_evidence_hit_at_k']:.3f} "
            f"| Recall@k={m['recall_at_k']:.3f} | MRR@k={m['known_evidence_mrr_at_k']:.3f} "
            f"| FigRec={m['figure_recovery_at_k']:.3f} | TblRec={m['table_recovery_at_k']:.3f} "
            f"| OOD={m['non_answerable_caught_rate']:.3f} | Gen={gen_n} Err={err_n}",
            flush=True,
        )

    if args.save_dashboard:
        suffix = "multimodal_v3_ret" if args.retrieve_only else "multimodal_v3_e2e"
        run_id = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S_%fZ") + f"_{suffix}"
        folder = ROOT / "experiments" / "top_k_balanced" / run_id
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "results.json", {
            "dataset_id": dataset["id"],
            "dataset_sha256": sha256_file(args.dataset),
            "k_values": args.k,
            "mode": f"unfiltered_{suffix}",
            "auto_route": True,
            "hybrid_rerank": True,
            "model": "retrieve-only" if args.retrieve_only else args.model,
            "verifier_model": "none" if args.retrieve_only else args.verifier_model,
            "status": "complete",
            "vectors": len(mm_chunks),
            "parse_stats": pstats,
            "build_seconds": build_s,
            "records": records,
            "retrieval_metrics": metrics_by_k,
        })
        print(f"Saved to dashboard: {folder}", flush=True)


if __name__ == "__main__":
    main()
