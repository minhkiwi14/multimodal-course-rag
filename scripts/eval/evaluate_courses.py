"""Run the starter evaluation, separating known-evidence retrieval and answer review."""

import argparse
import csv
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from ask_materials import CACHE, COLLECTION, INDEX, MODEL, check_index, identifier_abstention
from experiment_big_o import generate_trial, installed_models
from index_chunks import ROOT, sha256_file, write_json
from grounding_checks import safe_answer
from progress import Progress
from retrieval_strategy import search
from paths import resolve_code_file

DATASET = ROOT / "evaluation" / "course_starter_v1.json"
RUNS = ROOT / "experiments" / "course_starter"


def evidence_key(item):
    return (item.get("path", item.get("relative_path")), item["unit_type"], item["unit_number"])


def known_rank(hits, evidence):
    known = {evidence_key(item) for item in evidence}
    return next((i for i, hit in enumerate(hits, 1) if evidence_key(hit) in known), None)


def retrieval_metrics(records, k=5):
    ranks = [record["known_evidence_rank"] for record in records]
    return {"questions": len(ranks), "known_evidence_hit_at_5": sum(rank is not None and rank <= k for rank in ranks) / len(ranks) if ranks else None,
            "known_evidence_mrr_at_5": sum(1 / rank for rank in ranks if rank is not None and rank <= k) / len(ranks) if ranks else None}


def write_review(path, records):
    fields = ["id", "course", "question", "reference_answer", "generated_answer", "correctness_0_1_2", "citation_support", "notes"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({"id": record["case"]["id"], "course": record["case"]["course"],
                             "question": record["case"]["question"], "reference_answer": record["case"]["reference_answer"],
                             "generated_answer": record.get("answer", ""), "correctness_0_1_2": "",
                             "citation_support": "", "notes": ""})


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("course", "unfiltered"), default="course")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation cases must have unique IDs")
    with Progress("course evaluation") as progress:
        progress.update("Loading local embedding model and checking index")
        model = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=4, local_files_only=True)
        checkpoint = check_index(INDEX, model)
        digests = installed_models() if not args.retrieve_only else {}
        if not args.retrieve_only and args.model not in digests:
            raise RuntimeError(f"Local model not installed: {args.model}")
        run_dir = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir.mkdir(parents=True, exist_ok=False)
        output = run_dir / "results.json"
        result = {"dataset_id": dataset["id"], "dataset_sha256": sha256_file(DATASET),
                  "index_manifest_sha256": sha256_file(INDEX / "manifest.json"), "mode": args.mode,
                  "evaluation_code_sha256": sha256_file(resolve_code_file("evaluate_courses.py")),
                  "query_code_sha256": sha256_file(resolve_code_file("ask_materials.py")),
                  "retrieval_code_sha256": sha256_file(resolve_code_file("retrieval_strategy.py")),
                  "grounding_code_sha256": sha256_file(resolve_code_file("grounding_checks.py")),
                  "generation_code_sha256": sha256_file(resolve_code_file("experiment_big_o.py")),
                  "top_k": 5, "model": None if args.retrieve_only else args.model,
                  "model_digest": digests.get(args.model), "generation_settings": {"temperature": 0, "num_ctx": 4096, "num_predict": 512, "num_gpu": 0},
                  "status": "running", "cases": []}
        write_json(output, result)
        try:
            with closing(QdrantClient(path=str(INDEX / "qdrant"))) as client:
                if client.count(COLLECTION, exact=True).count != checkpoint["processed"]:
                    raise RuntimeError("Index count does not match its checkpoint")
                for i, case in enumerate(cases, 1):
                    progress.update(f"Retrieval {i}/{len(cases)}: {case['id']}")
                    start = time.perf_counter()
                    hits = search(client, model, case["question"], case["course"] if args.mode == "course" else None, 5)
                    record = {"case": case, "hits": hits, "known_evidence_rank": known_rank(hits, case["evidence"]),
                              "query_seconds": round(time.perf_counter() - start, 3)}
                    result["cases"].append(record)
                    write_json(output, result)
            result["retrieval_metrics"] = retrieval_metrics(result["cases"])
            write_json(output, result)
            if not args.retrieve_only:
                for i, record in enumerate(result["cases"], 1):
                    progress.update(f"Answer {i}/{len(cases)}: {record['case']['id']}")
                    start = time.perf_counter()
                    try:
                        if not record["hits"]:
                            raise ValueError("No passages retrieved")
                        abstention = identifier_abstention(record["case"]["question"], record["hits"])
                        trial = ({"answer": abstention, "done_reason": "identifier_guard", "output_tokens": 0, "prompt_tokens": 0}
                                 if abstention else generate_trial(record["case"]["question"], record["hits"], args.model))
                        record.update(trial)
                        if not trial["answer"] or trial["done_reason"] == "length":
                            record["answer_warning"] = "Empty or truncated answer; do not score as a complete response."
                        else:
                            record["raw_answer"] = trial["answer"]
                            record["answer"], quotes = safe_answer(record["case"]["question"], record["hits"], trial["answer"])
                            record["quote_guard"] = {"triggered": bool(quotes), "unmatched_quotes": quotes}
                    except Exception as error:
                        record["answer_error"] = f"{type(error).__name__}: {error}"
                    record["generation_seconds"] = round(time.perf_counter() - start, 3)
                    write_json(output, result)
                write_review(run_dir / "answer_review.csv", result["cases"])
            result["status"] = "complete_with_answer_warnings" if any("answer_error" in item or "answer_warning" in item for item in result["cases"]) else "complete"
        except (Exception, KeyboardInterrupt) as error:
            result["status"] = "failed"
            result["error"] = f"{type(error).__name__}: {error}"
            write_json(output, result)
            raise
        write_json(output, result)
        print("Results:", output)
        print(json.dumps(result["retrieval_metrics"], indent=2))
        if not args.retrieve_only:
            print("Answer review:", run_dir / "answer_review.csv")


if __name__ == "__main__":
    main()
