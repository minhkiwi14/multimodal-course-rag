"""Evaluate the current interactive answer path on the course development set."""

import argparse
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from ask_materials import CACHE, COLLECTION, INDEX, MODEL, answer_from_sources, check_index
from evaluate_courses import DATASET, RUNS, known_rank, retrieval_metrics, write_review
from experiment_big_o import installed_models
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from retrieval_strategy import search
from paths import resolve_code_file


class CaseProgress:
    def __init__(self, progress, label):
        self.progress = progress
        self.label = label

    def update(self, message):
        self.progress.update(f"{self.label}: {message}")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--verifier-model", default="qwen2.5:7b")
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation cases must have unique IDs")
    with Progress("pipeline evaluation") as progress:
        progress.update("Checking local models and loading query embeddings")
        installed = installed_models()
        for name in {args.model, args.verifier_model}:
            if name not in installed:
                raise RuntimeError(f"Local model not installed: {name}")
        embedding = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=4, local_files_only=True)
        checkpoint = check_index(INDEX, embedding)
        folder = RUNS / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        output = folder / "results.json"
        code_files = ["evaluate_pipeline.py", "evaluate_courses.py", "ask_materials.py", "retrieval_strategy.py", "evidence_selection.py", "citation_verifier.py", "citation_utils.py", "grounding_checks.py", "condition_coverage.py", "alignment_guards.py", "index_chunks.py"]
        result = {"dataset_id": dataset["id"], "dataset_sha256": sha256_file(DATASET),
                  "index_manifest_sha256": sha256_file(INDEX / "manifest.json"),
                  "code_sha256": {name: sha256_file(resolve_code_file(name)) for name in code_files},
                  "mode": "course", "top_k": 5, "model": args.model, "model_digest": installed[args.model],
                  "verifier_model": args.verifier_model, "verifier_model_digest": installed[args.verifier_model],
                  "generation_settings": "Current interactive path; Ollama configured device; see recorded code hashes.",
                  "status": "running", "cases": []}
        write_json(output, result)
        try:
            with closing(QdrantClient(path=str(INDEX / "qdrant"))) as client:
                if client.count(COLLECTION, exact=True).count != checkpoint["processed"]:
                    raise RuntimeError("Index count does not match its checkpoint")
                for i, case in enumerate(cases, 1):
                    progress.update(f"Retrieval {i}/{len(cases)}: {case['id']}")
                    started = time.perf_counter()
                    hits = search(client, embedding, case["question"], case["course"], 5)
                    result["cases"].append({"case": case, "hits": hits,
                                            "known_evidence_rank": known_rank(hits, case["evidence"]),
                                            "query_seconds": round(time.perf_counter() - started, 3)})
                    write_json(output, result)
            result["retrieval_metrics"] = retrieval_metrics(result["cases"])
            write_json(output, result)
            for i, record in enumerate(result["cases"], 1):
                progress.update(f"Answer {i}/{len(cases)}: {record['case']['id']}")
                started = time.perf_counter()
                try:
                    if not record["hits"]:
                        raise ValueError("No passages retrieved")
                    case_progress = CaseProgress(progress, f"Answer {i}/{len(cases)} ({record['case']['id']})")
                    trace = []
                    record["trace"] = trace
                    result_value = answer_from_sources(record["case"]["question"], record["hits"], args.model, args.verifier_model, case_progress, trace=trace)
                    record.update(result_value)
                except Exception as error:
                    record["answer_kind"] = "error"
                    record["answer_error"] = f"{type(error).__name__}: {error}"
                record["generation_seconds"] = round(time.perf_counter() - started, 3)
                write_json(output, result)
            result["status"] = "complete_with_answer_warnings" if any(item.get("answer_kind") in {"error", "withheld", "definition_excerpt"} or item.get("warnings") for item in result["cases"]) else "complete"
            write_review(folder / "answer_review.csv", result["cases"])
        except (Exception, KeyboardInterrupt) as error:
            result["status"] = "failed"
            result["error"] = f"{type(error).__name__}: {error}"
            write_json(output, result)
            raise
        write_json(output, result)
        print("Results:", output)
        print(json.dumps(result["retrieval_metrics"], indent=2))
        print("Answer review:", folder / "answer_review.csv")


if __name__ == "__main__":
    main()
